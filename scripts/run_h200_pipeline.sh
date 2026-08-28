#!/usr/bin/env bash
# ==============================================================================
# EviHarness Phase 3C Turnkey GPU Pipeline (1x H200 / A800-80GB / RTX PRO 6000 / 5090)
#
# Idempotent & resumable via `--resume` and SQLite caches.
# Usage:
#   export EVI_DATA_ROOT=/path/to/browsecomp_plus
#   export DEEPSEEK_API_KEY=sk-...
#   bash scripts/run_h200_pipeline.sh                  # run all stages
#   STAGE=2 bash scripts/run_h200_pipeline.sh          # run only Stage 2 (LoRA S1 + SearchJev)
#   GPU_TIER=5090_awq bash scripts/run_h200_pipeline.sh # use AWQ 4-bit Qwen3-32B Judge on 32GB/48GB GPU
# ==============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

PYTHON_BIN="${PYTHON_BIN:-python3}"
STAGE="${STAGE:-all}"
GPU_TIER="${GPU_TIER:-h200}"          # h200 | a800 | pro6000 | 5090_awq | 4090_no32b
RERANKER_CHOICE="${RERANKER_CHOICE:-bge_reranker}"   # bge_reranker (BAAI/bge-reranker-v2-m3) or qwen3_reranker (Qwen/Qwen3-Reranker-4B)
RERANKER_MODEL="${RERANKER_MODEL:-BAAI/bge-reranker-v2-m3}"
S1_BASE_MODEL="${S1_BASE_MODEL:-Qwen/Qwen3-4B}"
SEARCHJEV_MODEL="${SEARCHJEV_MODEL:-SearchJev/SearchJev-0.8B}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3-14B}"
WORKERS="${WORKERS:-6}"
DEV_MAX_USD="${DEV_MAX_USD:-1.50}"
EVAL_MAX_USD="${EVAL_MAX_USD:-2.50}"

echo "============================================================"
echo "[EviHarness Phase 3C] PROJECT_DIR = $PROJECT_DIR"
echo "[EviHarness Phase 3C] STAGE       = $STAGE | GPU_TIER = $GPU_TIER"
echo "[EviHarness Phase 3C] EVI_DATA_ROOT = ${EVI_DATA_ROOT:-<from configs/default.json>}"
echo "[EviHarness Phase 3C] RERANKER    = $RERANKER_CHOICE ($RERANKER_MODEL)"
echo "============================================================"

should_run() {
  [[ "$STAGE" == "all" || "$STAGE" == "$1" ]]
}

# ------------------------------------------------------------------------------
# Stage 0: Preflight Check (CUDA, VRAM, disk, packages, data paths, unit tests)
# ------------------------------------------------------------------------------
if should_run "0"; then
  echo -e "\n>>> [Stage 0] Preflight Environment & Unit Test Check..."
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
  "$PYTHON_BIN" - <<'PY'
import os, torch
from evi_harness.config import load_config
cfg = load_config()
print("CUDA available:", torch.cuda.is_available(), "Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
for name, p in [
    ("decrypted_dataset", cfg.decrypted_dataset),
    ("passage_bm25_index", cfg.passage_bm25_index),
    ("doc_bm25_index", cfg.doc_bm25_index),
    ("dense_index_dir", cfg.dense_index_dir),
    ("qwen3_embed_model", cfg.data_root / "models" / "Qwen3-Embedding-0.6B"),
]:
    print(f"  {name:22s}: {'OK' if p.exists() else 'MISSING'} -> {p}")
assert torch.cuda.is_available(), "CUDA GPU is required for Phase 3C!"
assert cfg.decrypted_dataset.exists(), f"Missing dataset: {cfg.decrypted_dataset}"
assert cfg.passage_bm25_index.exists(), f"Missing BM25 index: {cfg.passage_bm25_index}"
PY
  "$PYTHON_BIN" -m pytest -q
fi

# ------------------------------------------------------------------------------
# Stage 1: Train LoRA S1 Calibrator (1,297 dev100 pairs) + Eval Official SearchJev-0.8B
#          Runs BEFORE dev100/eval200 so our freshly trained local 30ms LoRA S1 can be used live!
# ------------------------------------------------------------------------------
if should_run "1"; then
  echo -e "\n>>> [Stage 1] Training LoRA Calibrated S1 ($S1_BASE_MODEL) & Evaluating Official $SEARCHJEV_MODEL..."
  "$PYTHON_BIN" scripts/train_s1_calibrator.py \
    --mode all \
    --base-model "$S1_BASE_MODEL" \
    --searchjev-model "$SEARCHJEV_MODEL" \
    --epochs 3 \
    --batch-size 4 \
    --grad-accum 4 \
    --lora-r 16
fi

# ------------------------------------------------------------------------------
# Stage 2: dev100 Full Upgrade — Hybrid RRF + Cross-Encoder + Local 30ms LoRA S1
#          Targets the 18 remaining delivery_truncation queries from Phase 3B-v2.
# ------------------------------------------------------------------------------
if should_run "2"; then
  echo -e "\n>>> [Stage 2] Running dev100 Upgrade (Hybrid RRF + Cross-Encoder + Local LoRA S1)..."
  LORA_ADAPTER="${PROJECT_DIR}/artifacts/models/s1_lora_qwen3/adapter"

  # 2a. PSA-DSL + Hybrid RRF + Cross-Encoder (no S1 stop ablation)
  "$PYTHON_BIN" scripts/run_experiment.py \
    --mode psa_dsl \
    --split dev100 \
    --tier balanced \
    --backend deepseek \
    --retriever hybrid_rrf \
    --reranker "$RERANKER_CHOICE" \
    --reranker-model "$RERANKER_MODEL" \
    --allow-paid-api \
    --max-usd "$DEV_MAX_USD" \
    --workers "$WORKERS" \
    --run-id dev100_psa_dsl_h200 \
    --resume

  # 2b. Full EviHarness (PSA-DSL + Hybrid RRF + Cross-Encoder + Local 30ms LoRA S1)
  "$PYTHON_BIN" scripts/run_experiment.py \
    --mode evi_harness_dsl \
    --split dev100 \
    --tier balanced \
    --backend deepseek \
    --retriever hybrid_rrf \
    --reranker "$RERANKER_CHOICE" \
    --reranker-model "$RERANKER_MODEL" \
    --s1-backend lora_local \
    --s1-model-path "$S1_BASE_MODEL" \
    --s1-lora-path "$LORA_ADAPTER" \
    --allow-paid-api \
    --max-usd "$DEV_MAX_USD" \
    --workers "$WORKERS" \
    --run-id dev100_evi_dsl_h200 \
    --resume
fi

# ------------------------------------------------------------------------------
# Stage 3: Blind Holdout Test on Frozen eval200 (Zero Leakage vs dev100)
#          Compares: B1 Baseline vs Full EviHarness (balanced) vs EviHarness (fast)
# ------------------------------------------------------------------------------
if should_run "3"; then
  echo -e "\n>>> [Stage 3] Running Frozen Blind Test eval200 (3-way Pareto comparison)..."
  LORA_ADAPTER="${PROJECT_DIR}/artifacts/models/s1_lora_qwen3/adapter"

  # 3a. Strong Baseline B1 (BM25 Fixed Top-5)
  "$PYTHON_BIN" scripts/run_experiment.py \
    --mode b1_query_only \
    --split eval200 \
    --tier balanced \
    --backend deepseek \
    --retriever bm25 \
    --allow-paid-api \
    --max-usd "$EVAL_MAX_USD" \
    --workers "$WORKERS" \
    --run-id eval200_b1 \
    --resume

  # 3b. Full EviHarness Balanced (Hybrid RRF + Cross-Encoder + Local LoRA S1)
  "$PYTHON_BIN" scripts/run_experiment.py \
    --mode evi_harness_dsl \
    --split eval200 \
    --tier balanced \
    --backend deepseek \
    --retriever hybrid_rrf \
    --reranker "$RERANKER_CHOICE" \
    --reranker-model "$RERANKER_MODEL" \
    --s1-backend lora_local \
    --s1-model-path "$S1_BASE_MODEL" \
    --s1-lora-path "$LORA_ADAPTER" \
    --allow-paid-api \
    --max-usd "$EVAL_MAX_USD" \
    --workers "$WORKERS" \
    --run-id eval200_evi_dsl_bal_h200 \
    --resume

  # 3c. Full EviHarness Fast Tier (Low-Cost Pareto Point)
  "$PYTHON_BIN" scripts/run_experiment.py \
    --mode evi_harness_dsl \
    --split eval200 \
    --tier fast \
    --backend deepseek \
    --retriever hybrid_rrf \
    --reranker "$RERANKER_CHOICE" \
    --reranker-model "$RERANKER_MODEL" \
    --s1-backend lora_local \
    --s1-model-path "$S1_BASE_MODEL" \
    --s1-lora-path "$LORA_ADAPTER" \
    --allow-paid-api \
    --max-usd "$EVAL_MAX_USD" \
    --workers "$WORKERS" \
    --run-id eval200_evi_dsl_fast_h200 \
    --resume
fi

# ------------------------------------------------------------------------------
# Stage 4: Official ACL 2026 BrowseComp-Plus Qwen3-32B Judge (+ DeepSeek Cross-Check)
# ------------------------------------------------------------------------------
if should_run "4"; then
  echo -e "\n>>> [Stage 4] Running Official Judge Evaluation..."
  ALL_RUNS=(dev100_b1 dev100_evi_dsl_bal_v2 dev100_psa_dsl_h200 dev100_evi_dsl_h200 eval200_b1 eval200_evi_dsl_bal_h200 eval200_evi_dsl_fast_h200)
  EXISTING_RUNS=()
  for r in "${ALL_RUNS[@]}"; do
    if [[ -f "${PROJECT_DIR}/artifacts/runs/${r}/traces.jsonl" ]]; then
      EXISTING_RUNS+=("$r")
    fi
  done

  # Fast DeepSeek judge first (for Cohen's Kappa agreement check; cached for existing dev100 runs)
  "$PYTHON_BIN" scripts/judge_run.py \
    --run-ids "${EXISTING_RUNS[@]}" \
    --allow-paid-api \
    --max-usd 0.40 \
    --workers 8

  # Official BrowseComp-Plus Qwen3-32B Judge (skipped only on 4090_no32b tier)
  if [[ "$GPU_TIER" == "4090_no32b" ]]; then
    echo "[Stage 4] GPU_TIER=4090_no32b: skipping local Qwen3-32B Judge (DeepSeek Judge complete)."
  elif [[ "$GPU_TIER" == "5090_awq" ]]; then
    "$PYTHON_BIN" scripts/judge_qwen3_32b.py \
      --run-ids "${EXISTING_RUNS[@]}" \
      --judge-backend vllm_offline \
      --model "Qwen/Qwen3-14B-AWQ" \
      --quantization awq
  else
    "$PYTHON_BIN" scripts/judge_qwen3_32b.py \
      --run-ids "${EXISTING_RUNS[@]}" \
      --judge-backend vllm_offline \
      --model "$JUDGE_MODEL"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 5: Final Statistical Significance (McNemar + Bootstrap 95% CI) & Pareto Plots
# ------------------------------------------------------------------------------
if should_run "5"; then
  echo -e "\n>>> [Stage 5] Computing Final McNemar/Bootstrap Stats & Pareto Frontiers..."
  if [[ -f "${PROJECT_DIR}/artifacts/runs/dev100_evi_dsl_h200/judged_report.json" ]]; then
    "$PYTHON_BIN" scripts/phase3b_stats_and_pareto.py \
      --baseline dev100_b1 \
      --run-ids dev100_b1 dev100_evi_dsl_bal_v2 dev100_psa_dsl_h200 dev100_evi_dsl_h200 \
      --out-dir artifacts/phase3c_h200/dev100
  fi
  if [[ -f "${PROJECT_DIR}/artifacts/runs/eval200_evi_dsl_bal_h200/judged_report.json" ]]; then
    "$PYTHON_BIN" scripts/phase3b_stats_and_pareto.py \
      --baseline eval200_b1 \
      --run-ids eval200_b1 eval200_evi_dsl_bal_h200 eval200_evi_dsl_fast_h200 \
      --out-dir artifacts/phase3c_h200/eval200
  fi
  echo "============================================================"
  echo "[EviHarness Phase 3C] ALL STAGES COMPLETE! Artifacts saved under artifacts/phase3c_h200/ & artifacts/runs/"
  echo "============================================================"
fi
