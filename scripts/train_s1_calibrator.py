#!/usr/bin/env python3
"""Phase 3C System-1 Calibrator Trainer & Evaluator (Zero-GPU Tabular CV + H200 LoRA S1 + SearchJev-0.8B).

Enforces strict Query-Level Grouped splitting (zero leakage across turns of the same query_id).

Modes:
- `--mode tabular`: Runs 5-fold query-grouped CV on Mac/CPU using 11 zero-latency turn features,
  compares Heuristic vs LogisticRegression+TempScale vs GradientBoosting+TempScale, and writes
  a stdlib-deployable JSON model (`artifacts/models/s1_tabular_calibrator.json`).
- `--mode lora`: Fine-tunes a PEFT LoRA adapter on a causal LM (default `Qwen/Qwen3-1.7B`) using
  SearchJev-style direct Yes/No option-logit BCEWithLogitsLoss + held-out Temperature Scaling.
- `--mode eval_searchjev`: Evaluates official CUDA `SearchJev/SearchJev-0.8B` on the exact same
  held-out validation queries for apples-to-apples calibration comparison.
"""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evi_harness.config import PROJECT_ROOT, load_config
from evi_harness.control import (
    TABULAR_S1_FEATURE_NAMES,
    HeuristicFeatureS1Scorer,
    LocalOptionLogitS1Scorer,
    SearchJevLocalS1Scorer,
    apply_temperature_scaling,
    extract_turn_s1_features,
    format_s1_option_prompt,
)
from evi_harness.data.browsecomp import normalize_doc_id
from evi_harness.eval.calibration import compute_calibration_metrics, fit_temperature
from evi_harness.schemas import Passage


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _dedupe_turn_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate identical (query_id, delivered_passage_ids) turn states across runs."""
    seen = set()
    kept: List[Dict[str, Any]] = []
    for r in rows:
        pids = tuple(r.get("delivered_passage_ids", []))
        if not pids:
            continue
        key = (str(r["query_id"]), pids)
        if key in seen:
            continue
        seen.add(key)
        kept.append(r)
    return kept


def _compute_auroc(probs: Sequence[float], labels: Sequence[int]) -> float:
    pos = [p for p, y in zip(probs, labels) if y == 1]
    neg = [p for p, y in zip(probs, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for pp in pos:
        for pn in neg:
            if pp > pn:
                wins += 1.0
            elif pp == pn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def _resolve_passages_for_rows(
    rows: Sequence[Dict[str, Any]],
    passage_index_dir: Path,
    doc_index_dir: Optional[Path] = None,
    custom_text_map: Optional[Dict[str, str]] = None,
) -> List[List[Passage]]:
    """Hydrate delivered_passage_ids into Passage objects using local Lucene index (or test map)."""
    text_cache: Dict[str, str] = dict(custom_text_map or {})
    p_searcher = None
    d_searcher = None

    def _fetch(pid: str) -> str:
        nonlocal p_searcher, d_searcher
        if pid in text_cache:
            return text_cache[pid]
        if custom_text_map is not None:
            return ""
        if p_searcher is None and passage_index_dir.exists():
            from pyserini.search.lucene import LuceneSearcher

            p_searcher = LuceneSearcher(str(passage_index_dir))
        txt = ""
        if p_searcher is not None:
            doc = p_searcher.doc(pid)
            if doc is not None:
                raw = doc.raw() or ""
                if raw.startswith("{"):
                    try:
                        txt = str(json.loads(raw).get("contents", raw))
                    except json.JSONDecodeError:
                        txt = raw
                else:
                    txt = raw
        if not txt and doc_index_dir is not None and doc_index_dir.exists():
            if d_searcher is None:
                from pyserini.search.lucene import LuceneSearcher

                d_searcher = LuceneSearcher(str(doc_index_dir))
            doc = d_searcher.doc(normalize_doc_id(pid))
            if doc is not None:
                raw = doc.raw() or ""
                if raw.startswith("{"):
                    try:
                        txt = str(json.loads(raw).get("contents", raw))[:1800]
                    except json.JSONDecodeError:
                        txt = raw[:1800]
                else:
                    txt = raw[:1800]
        text_cache[pid] = txt
        return txt

    hydrated: List[List[Passage]] = []
    for r in rows:
        # Fast path: pre-hydrated passages embedded directly in JSONL (no Pyserini/Java needed on GPU server)
        if r.get("passages"):
            ps = [
                Passage(
                    passage_id=str(p.get("passage_id", f"p{idx}")),
                    doc_id=normalize_doc_id(str(p.get("doc_id", p.get("passage_id", f"p{idx}")))),
                    text=str(p.get("text", "")),
                    score=float(p.get("score", round(max(0.15, 0.85 - 0.06 * (idx - 1)), 4))),
                    rank=int(p.get("rank", idx)),
                )
                for idx, p in enumerate(r["passages"], start=1)
            ]
            hydrated.append(ps)
            continue
        pids = list(r.get("delivered_passage_ids", []))
        ps: List[Passage] = []
        for rank, pid in enumerate(pids, start=1):
            proxy_score = round(max(0.15, 0.85 - 0.06 * (rank - 1)), 4)
            ps.append(
                Passage(
                    passage_id=str(pid),
                    doc_id=normalize_doc_id(str(pid)),
                    text=_fetch(str(pid)),
                    score=proxy_score,
                    rank=rank,
                )
            )
        hydrated.append(ps)
    return hydrated


def make_grouped_train_val_indices(
    rows: Sequence[Dict[str, Any]],
    *,
    val_ratio: float = 0.25,
    seed: int = 20260715,
) -> Tuple[List[int], List[int]]:
    """Deterministic query-grouped train/val split stratified by whether query has any positive turn."""
    q_has_pos: Dict[str, int] = {}
    for r in rows:
        qid = str(r["query_id"])
        q_has_pos[qid] = max(q_has_pos.get(qid, 0), int(r["label_sufficient"]))

    pos_qids = sorted(q for q, y in q_has_pos.items() if y == 1)
    neg_qids = sorted(q for q, y in q_has_pos.items() if y == 0)

    rng = np.random.default_rng(seed)
    rng.shuffle(pos_qids)
    rng.shuffle(neg_qids)

    n_val_pos = max(1, int(round(len(pos_qids) * val_ratio))) if pos_qids else 0
    n_val_neg = max(1, int(round(len(neg_qids) * val_ratio))) if neg_qids else 0
    val_qids = set(pos_qids[:n_val_pos]) | set(neg_qids[:n_val_neg])

    train_idx = [i for i, r in enumerate(rows) if str(r["query_id"]) not in val_qids]
    val_idx = [i for i, r in enumerate(rows) if str(r["query_id"]) in val_qids]
    return train_idx, val_idx


def run_tabular_cv_and_export(
    rows: Sequence[Dict[str, Any]],
    hydrated_passages: Sequence[List[Passage]],
    *,
    out_model_path: Path,
    out_report_path: Path,
    n_splits: int = 5,
    seed: int = 20260715,
) -> Dict[str, Any]:
    """Train & 5-fold query-grouped CV evaluate zero-GPU calibrated tabular S1 models."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(
        [extract_turn_s1_features(r["question"], ps) for r, ps in zip(rows, hydrated_passages)],
        dtype=np.float64,
    )
    y = np.asarray([int(r["label_sufficient"]) for r in rows], dtype=np.int64)
    groups = np.asarray([str(r["query_id"]) for r in rows])

    # Baseline 1: existing HeuristicFeatureS1Scorer
    heur = HeuristicFeatureS1Scorer()
    heur_probs = [heur.score_sufficiency(r["question"], ps) for r, ps in zip(rows, hydrated_passages)]
    heur_cal = compute_calibration_metrics(heur_probs, y.tolist())

    # Baseline 2: DeepSeek API S1 logged probabilities (on turns where non-zero)
    api_mask = [i for i, r in enumerate(rows) if float(r.get("s1_api_confidence") or 0.0) > 0.0]
    api_metrics = None
    if api_mask:
        api_probs = [float(rows[i]["s1_api_confidence"]) for i in api_mask]
        api_y = [int(y[i]) for i in api_mask]
        api_cal = compute_calibration_metrics(api_probs, api_y)
        api_metrics = {
            "n_turns": len(api_mask),
            "auroc": _compute_auroc(api_probs, api_y),
            **asdict(api_cal),
        }

    unique_groups = len(set(groups.tolist()))
    k_folds = max(2, min(n_splits, unique_groups))
    sgkf = StratifiedGroupKFold(n_splits=k_folds, shuffle=True, random_state=seed)

    oof_lr_raw = np.zeros(len(rows), dtype=np.float64)
    oof_lr_cal = np.zeros(len(rows), dtype=np.float64)
    oof_gbdt_raw = np.zeros(len(rows), dtype=np.float64)
    oof_gbdt_cal = np.zeros(len(rows), dtype=np.float64)

    for tr_idx, va_idx in sgkf.split(X, y, groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_va = scaler.transform(X[va_idx])

        lr = LogisticRegression(C=0.5, max_iter=500, random_state=seed)
        lr.fit(X_tr, y[tr_idx])
        p_tr_lr = lr.predict_proba(X_tr)[:, 1]
        p_va_lr = lr.predict_proba(X_va)[:, 1]
        t_lr = fit_temperature(p_tr_lr.tolist(), y[tr_idx].tolist())
        oof_lr_raw[va_idx] = p_va_lr
        oof_lr_cal[va_idx] = [apply_temperature_scaling(float(p), t_lr) for p in p_va_lr]

        gbdt = GradientBoostingClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed
        )
        gbdt.fit(X[tr_idx], y[tr_idx])
        p_tr_gb = gbdt.predict_proba(X[tr_idx])[:, 1]
        p_va_gb = gbdt.predict_proba(X[va_idx])[:, 1]
        t_gb = fit_temperature(p_tr_gb.tolist(), y[tr_idx].tolist())
        oof_gbdt_raw[va_idx] = p_va_gb
        oof_gbdt_cal[va_idx] = [apply_temperature_scaling(float(p), t_gb) for p in p_va_gb]

    # Fit final deployable LogisticRegression + post-hoc temperature on OOF predictions
    final_scaler = StandardScaler()
    X_all = final_scaler.fit_transform(X)
    final_lr = LogisticRegression(C=0.5, max_iter=500, random_state=seed)
    final_lr.fit(X_all, y)
    oof_temp = fit_temperature(oof_lr_raw.tolist(), y.tolist())

    artifact = {
        "model_type": "logistic_regression_temp_scaled",
        "feature_names": list(TABULAR_S1_FEATURE_NAMES),
        "scaler_mean": [round(float(v), 8) for v in final_scaler.mean_.tolist()],
        "scaler_scale": [round(float(v), 8) for v in final_scaler.scale_.tolist()],
        "weights": [round(float(v), 8) for v in final_lr.coef_[0].tolist()],
        "bias": round(float(final_lr.intercept_[0]), 8),
        "temperature": round(float(oof_temp), 4),
        "train_samples": int(len(rows)),
        "unique_queries": int(unique_groups),
        "positive_rate": round(float(y.mean()), 4),
    }
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    out_model_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Feature importance ranking (standardized |weight|)
    feat_weights = sorted(
        zip(TABULAR_S1_FEATURE_NAMES, final_lr.coef_[0].tolist()),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )

    report = {
        "dataset_stats": {
            "deduped_turns": int(len(rows)),
            "unique_queries": int(unique_groups),
            "positive_turns": int(y.sum()),
            "positive_rate": round(float(y.mean()), 4),
            "cv_folds": int(k_folds),
        },
        "models": {
            "heuristic_baseline": {
                "auroc": _compute_auroc(heur_probs, y.tolist()),
                **asdict(heur_cal),
            },
            "deepseek_api_s1_logged": api_metrics,
            "tabular_logreg_raw_oof": {
                "auroc": _compute_auroc(oof_lr_raw.tolist(), y.tolist()),
                **asdict(compute_calibration_metrics(oof_lr_raw.tolist(), y.tolist())),
            },
            "tabular_logreg_calibrated_oof": {
                "auroc": _compute_auroc(oof_lr_cal.tolist(), y.tolist()),
                "oof_fitted_temperature": round(float(oof_temp), 4),
                **asdict(compute_calibration_metrics(oof_lr_cal.tolist(), y.tolist())),
            },
            "tabular_gbdt_calibrated_oof": {
                "auroc": _compute_auroc(oof_gbdt_cal.tolist(), y.tolist()),
                **asdict(compute_calibration_metrics(oof_gbdt_cal.tolist(), y.tolist())),
            },
        },
        "top_features_by_abs_weight": [
            {"feature": f, "weight": round(float(w), 4)} for f, w in feat_weights
        ],
        "saved_model_path": str(out_model_path),
    }
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def run_lora_s1_training(
    rows: Sequence[Dict[str, Any]],
    hydrated_passages: Sequence[List[Passage]],
    *,
    base_model: str,
    out_dir: Path,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 4,
    grad_accum: int = 4,
    max_length: int = 1280,
    lora_r: int = 16,
    seed: int = 20260715,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """H200/CUDA LoRA fine-tuning of Yes/No option-logit S1 verifier with BCEWithLogitsLoss + Temp Scaling."""
    train_idx, val_idx = make_grouped_train_val_indices(rows, val_ratio=0.25, seed=seed)
    pos_cnt = sum(int(rows[i]["label_sufficient"]) for i in train_idx)
    neg_cnt = len(train_idx) - pos_cnt

    if dry_run:
        return {
            "status": "dry_run_ok",
            "base_model": base_model,
            "train_turns": len(train_idx),
            "val_turns": len(val_idx),
            "train_pos": pos_cnt,
            "train_neg": neg_cnt,
            "sample_prompt_messages": format_s1_option_prompt(
                rows[train_idx[0]]["question"], hydrated_passages[train_idx[0]]
            )
            if train_idx
            else [],
        }

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError("LoRA S1 training requires a CUDA GPU (run on H200 / AutoDL, or use --dry-run / --mode tabular).")

    torch.manual_seed(seed)
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    def _build_prompt(i: int) -> str:
        msgs = format_s1_option_prompt(rows[i]["question"], hydrated_passages[i])
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    train_prompts = [_build_prompt(i) for i in train_idx]
    train_labels = [int(rows[i]["label_sufficient"]) for i in train_idx]
    val_prompts = [_build_prompt(i) for i in val_idx]
    val_labels = [int(rows[i]["label_sufficient"]) for i in val_idx]

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype).to(device)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    pos_weight = torch.tensor([max(1.0, neg_cnt / max(1, pos_cnt))], device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train_prompts) / (batch_size * grad_accum)))
    total_steps = steps_per_epoch * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )

    def _eval_split(prompts: Sequence[str], labels: Sequence[int]) -> Tuple[List[float], float]:
        model.eval()
        probs: List[float] = []
        with torch.no_grad():
            for i in range(0, len(prompts), batch_size * 2):
                batch_txt = list(prompts[i : i + batch_size * 2])
                inp = tokenizer(
                    batch_txt, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
                ).to(device)
                out = model(**inp)
                logits_yn = out.logits[:, -1, [yes_id, no_id]].float()
                p_yes = torch.softmax(logits_yn, dim=-1)[:, 0].cpu().tolist()
                probs.extend(float(x) for x in p_yes)
        cal = compute_calibration_metrics(probs, list(labels))
        return probs, cal.brier_score

    # Zero-shot pre-training baseline on held-out val
    pre_probs, _ = _eval_split(val_prompts, val_labels)
    pre_cal = compute_calibration_metrics(pre_probs, val_labels)
    pre_auroc = _compute_auroc(pre_probs, val_labels)

    rng = np.random.default_rng(seed)
    best_brier = float("inf")
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    history: List[Dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_prompts)).tolist()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad()

        for step_i, start in enumerate(range(0, len(order), batch_size), start=1):
            idxs = order[start : start + batch_size]
            batch_txt = [train_prompts[k] for k in idxs]
            batch_y = torch.tensor([train_labels[k] for k in idxs], device=device, dtype=torch.float32)
            inp = tokenizer(
                batch_txt, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            out = model(**inp)
            # Option logit difference: z = logit("Yes") - logit("No") -> sigmoid(z) == softmax([Yes, No])[0]
            logits_diff = out.logits[:, -1, yes_id].float() - out.logits[:, -1, no_id].float()
            loss = F.binary_cross_entropy_with_logits(logits_diff, batch_y, pos_weight=pos_weight)
            (loss / grad_accum).backward()
            running_loss += float(loss.item())
            n_batches += 1

            if step_i % grad_accum == 0 or start + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_probs, val_brier = _eval_split(val_prompts, val_labels)
        val_cal = compute_calibration_metrics(val_probs, val_labels)
        val_auroc = _compute_auroc(val_probs, val_labels)
        ep_row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 4),
            "val_auroc": val_auroc,
            **asdict(val_cal),
        }
        history.append(ep_row)
        print(f"[LoRA S1] Epoch {epoch}/{epochs}: {json.dumps(ep_row)}", flush=True)
        if val_brier < best_brier:
            best_brier = val_brier
            model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))

    # Post-hoc temperature scaling on held-out validation predictions from best checkpoint
    best_scorer = LocalOptionLogitS1Scorer(
        model_path=base_model,
        lora_adapter_path=str(adapter_dir),
        device=device,
        temperature=1.0,
        max_length=max_length,
    )
    val_raw_probs = [
        best_scorer.score_sufficiency(rows[i]["question"], hydrated_passages[i]) for i in val_idx
    ]
    best_temp = fit_temperature(val_raw_probs, val_labels)
    val_cal_probs = [apply_temperature_scaling(p, best_temp) for p in val_raw_probs]

    cal_payload = {
        "base_model": base_model,
        "temperature": round(float(best_temp), 4),
        "noul": {"temperature": round(float(best_temp), 4)},
    }
    (adapter_dir / "calibration.json").write_text(
        json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "base_model": base_model,
        "adapter_dir": str(adapter_dir),
        "train_turns": len(train_idx),
        "val_turns": len(val_idx),
        "zero_shot_val": {"auroc": pre_auroc, **asdict(pre_cal)},
        "lora_raw_val": {
            "auroc": _compute_auroc(val_raw_probs, val_labels),
            **asdict(compute_calibration_metrics(val_raw_probs, val_labels)),
        },
        "lora_temp_scaled_val": {
            "temperature": round(float(best_temp), 4),
            "auroc": _compute_auroc(val_cal_probs, val_labels),
            **asdict(compute_calibration_metrics(val_cal_probs, val_labels)),
        },
        "history": history,
    }
    (out_dir / "lora_s1_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def run_eval_searchjev(
    rows: Sequence[Dict[str, Any]],
    hydrated_passages: Sequence[List[Passage]],
    *,
    model_dir: str,
    base_model: Optional[str] = None,
    out_report_path: Path,
    seed: int = 20260715,
) -> Dict[str, Any]:
    """Evaluate official CUDA SearchJev-0.8B on the exact same held-out grouped validation split."""
    _, val_idx = make_grouped_train_val_indices(rows, val_ratio=0.25, seed=seed)
    val_labels = [int(rows[i]["label_sufficient"]) for i in val_idx]
    scorer = SearchJevLocalS1Scorer(
        model_dir=model_dir, base_model=base_model, device="cuda", temperature=0.8831
    )
    probs = [scorer.score_sufficiency(rows[i]["question"], hydrated_passages[i]) for i in val_idx]
    cal = compute_calibration_metrics(probs, val_labels)
    report = {
        "model_dir": model_dir,
        "val_turns": len(val_idx),
        "temperature": 0.8831,
        "auroc": _compute_auroc(probs, val_labels),
        **asdict(cal),
    }
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & calibrate EviHarness System-1 verifiers (Tabular / LoRA / SearchJev).")
    parser.add_argument(
        "--pairs-jsonl",
        default=str(PROJECT_ROOT / "artifacts" / "phase3" / "v2" / "s1_dev100_train_pairs.jsonl"),
    )
    parser.add_argument("--mode", default="tabular", choices=["tabular", "lora", "eval_searchjev", "all"])
    parser.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--searchjev-model", default="SearchJev/SearchJev-0.8B")
    parser.add_argument("--searchjev-base-model", default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "artifacts" / "models"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    raw_rows = _load_jsonl(Path(args.pairs_jsonl))
    rows = _dedupe_turn_rows(raw_rows)
    print(f"Loaded {len(raw_rows)} raw rows -> {len(rows)} unique (query_id, delivered_passages) states.")

    hydrated = _resolve_passages_for_rows(rows, cfg.passage_bm25_index, cfg.doc_bm25_index)
    out_dir = Path(args.out_dir)

    results: Dict[str, Any] = {}
    if args.mode in ("tabular", "all"):
        results["tabular"] = run_tabular_cv_and_export(
            rows,
            hydrated,
            out_model_path=out_dir / "s1_tabular_calibrator.json",
            out_report_path=PROJECT_ROOT / "artifacts" / "phase3" / "s1_tabular_cv_report.json",
        )
    if args.mode in ("lora", "all"):
        results["lora"] = run_lora_s1_training(
            rows,
            hydrated,
            base_model=args.base_model,
            out_dir=out_dir / "s1_lora_qwen3",
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            dry_run=args.dry_run,
        )
    if args.mode in ("eval_searchjev", "all") and not args.dry_run:
        results["searchjev"] = run_eval_searchjev(
            rows,
            hydrated,
            model_dir=args.searchjev_model,
            base_model=args.searchjev_base_model,
            out_report_path=PROJECT_ROOT / "artifacts" / "phase3" / "searchjev_0.8b_val_report.json",
        )

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
