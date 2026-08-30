# EviHarness

**Multi-Hop Search Agent Evidence Supply & Calibrated Early-Stopping Router**  
*多跳搜索 Agent 精准证据供给与自训早停路由系统*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

Under a fixed backbone LLM (`DeepSeek-V4-Flash` API), multi-hop search agents suffer from two coupled bottlenecks verified empirically on the offline `BrowseComp-Plus` benchmark (100,195 local web documents; frozen non-overlapping splits `dev100` and blind `eval200`):

1. **Evidence Supply Bottleneck**: Pure BM25 misses all ground-truth evidence on **33.5% (67/200)** of blind `eval200` queries; meanwhile, forwarding only Top-5 passages per turn silently truncates **65.1% (41/63)** of ground-truth evidence already retrieved within Top-50.
2. **Early-Stopping Bottleneck**: Fixed turn budgets waste API spend and inject late-turn noise into context on easy queries while prematurely cutting off complex multi-hop queries; self-auditing with the backbone LLM incurs token cost inversion, whereas zero-shot small models exhibit severe overconfidence.

**EviHarness** decouples large-pool retrieval from compact context delivery and introduces a two-stage calibrated early-stopping router trained via zero-leakage trajectory splits.

---

## Architecture

```
Multi-Hop Query (BrowseComp-Plus: 100k local web docs, frozen dev100 / eval200)
   │
   ▼  Stage 1 · Two-Stage Evidence Supply
      BM25 + Dense Semantic Retrieval (Hybrid RRF) ──► Local Top-50 Candidate Pool
      ──► Pool Deduplication & Merging ──► Cross-Encoder Reranker + BM25 Top-2 Anchor ──► Clean Top-8
   │
   ▼  Stage 2 · Two-Level Calibrated Early-Stopping Router
      Level 1: Fast Relevance Rule Gate (filters 72%+ clearly insufficient early turns at 0.1ms)
      Level 2: Qwen3-4B (LoRA) Single-Step Forward Scorer (<25ms) + Temperature Calibration
               + Subgoal Coverage Guard & Non-Search Rerank-Turn Stall Isolation
      ├── Insufficient ──► Next search turn (balanced / fast budget tiers)
      └── Sufficient   ──► Backbone LLM (DeepSeek-V4-Flash API) generates final cited answer
```

---

## Key Experimental Results

All online comparisons hold the retrieval/reranking base and `DeepSeek-V4-Flash` API backbone strictly constant, compute API cost strictly on uncached nominal pricing (`nominal_api_usd`), and cross-validate answers using an independent third-party judge (`Qwen3-14B`, agreement `>80%`). Local GPU stages (cross-encoder reranking, `Qwen3-4B` LoRA S1 fine-tuning, and independent `Qwen3-14B` judging) run on a single rented cloud H200 GPU (~8–12 GPU-hours total).

| Evaluation Dimension | Baseline | EviHarness | Improvement |
| :--- | :--- | :--- | :--- |
| **Blind Full-Run Miss Rate (`eval200`)** | Pure BM25: `33.5%` (`67/200`) | **Hybrid RRF + Rerank: `1.5%` (`3/200`)** | **`−95.5%`** |
| **Router Calibration Error (`ECE` ↓)** | Open-source `SearchJev-0.8B`: `0.152` | **Fine-tuned `Qwen3-4B` (LoRA) + TempScale: `0.058`** | **`−62%`** |
| **Online Cost-Quality (`balanced`)** | Fixed No-Stop (`5.55` turns) | **`4.56` turns, `−20%` API cost, `+2%` Acc** | **Turns `−18%`, Cost `−20%`, Acc `+2%`** |
| **Low-Budget Tier (`fast`)** | Fixed No-Stop | **`2.96` turns** | **Cost `−45%`** |
| **Scarce-Evidence Subset (`dev100`, 66 queries)** | Pure BM25 Top-5: `42.4%` | **Fixed Stall Guard + Anchor: `50.0%`** | **`+7.6%` (Premature stops `−66.7%`)** |

---

## Repository Structure

```text
EviHarness/
├── configs/
│   ├── default.json              # Unified benchmark & budget-tier configuration
│   └── splits/                   # Frozen non-overlapping splits (smoke10 / dev100 / eval200)
├── src/evi_harness/
│   ├── retrieval/                # BM25, dense embeddings, Hybrid RRF, cross-encoder reranker
│   ├── workspace/                # Local candidate pool, AST-validated programmatic filtering
│   ├── control/                  # Budget tiers, rule gate, calibrated LoRA S1 router & stall guard
│   ├── eval/                     # Delivery-gap probe, calibration (ECE/TempScale), DAG & claim audit
│   ├── llm/                      # Backbone client with dual-track nominal/actual cost accounting
│   └── harness.py                # Main multi-hop execution loop
├── scripts/                      # Probes, LoRA router training, paired experiments & cross-judge eval
└── tests/                        # 38 unit & integration tests (offline, ~1s runtime)
```

---

## Quick Start

```bash
# 1. Install in editable mode
pip install -e .

# 2. Run the full offline test suite (38 tests, zero API cost)
pytest -q

# 3. Run zero-cost delivery gap probe on BrowseComp-Plus
export EVI_DATA_ROOT=/path/to/browsecomp_plus
python3 scripts/phase0_delivery_gap_probe.py --split dev100
```

---

## License

Released under the [MIT License](LICENSE).
