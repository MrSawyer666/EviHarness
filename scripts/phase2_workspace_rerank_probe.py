#!/usr/bin/env python3
"""Zero-API-cost Phase 2 empirical test: measure how much of dev100's 65.08%
Evidence-Delivery Gap is recovered by CandidateWorkspace (dedupe + local neural rerank).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

from evi_harness.cache import ToolCache
from evi_harness.config import PROJECT_ROOT, load_config
from evi_harness.data import load_browsecomp_examples, load_split_query_ids
from evi_harness.retrieval import (
    CachedRetriever,
    LexicalHybridReranker,
    PyseriniPassageBM25Retriever,
    Qwen3EmbeddingReranker,
)
from evi_harness.telemetry import StageTimer, summarize_percentiles
from evi_harness.workspace import CandidateWorkspace


def _eval_strategy(
    name: str,
    examples,
    cached_pools: Dict[str, List],
    *,
    reranker=None,
    apply_dedupe: bool = False,
    context_ks=(5, 8),
) -> Dict:
    ev_recall: Dict[int, List[float]] = {k: [] for k in context_ks}
    gold_recall: Dict[int, List[float]] = {k: [] for k in context_ks}
    any_hit: Dict[int, int] = {k: 0 for k in context_ks}
    recovered_from_gap_5: Dict[int, int] = {k: 0 for k in context_ks}
    latencies: List[float] = []

    total_gap_docs_50 = 0

    for ex in examples:
        pool = cached_pools[ex.query_id]
        ev_set: Set[str] = set(ex.evidence_docids)
        gold_set: Set[str] = set(ex.gold_docids)

        raw_top5 = {p.doc_id for p in pool[:5]}
        raw_top50 = {p.doc_id for p in pool[:50]}
        gap_docs = (ev_set & raw_top50) - raw_top5
        total_gap_docs_50 += len(gap_docs)

        timer = StageTimer()
        with timer.measure():
            ws = CandidateWorkspace()
            ws.ingest(pool[:50])
            current = ws.all_passages
            if apply_dedupe:
                current, _ = ws.dedupe(current, jaccard_threshold=0.80, max_per_doc=2)
            if reranker is not None:
                current, _ = ws.rerank(
                    subgoal_query=ex.query,
                    candidates=current,
                    batch_scorer=reranker.score_batch,
                    top_k=max(context_ks),
                )
        latencies.append(timer.elapsed_ms)

        for k in context_ks:
            delivered_docs = {p.doc_id for p in current[:k]}
            ev_hits = len(ev_set & delivered_docs)
            gold_hits = len(gold_set & delivered_docs)
            ev_recall[k].append(ev_hits / len(ev_set) if ev_set else 0.0)
            gold_recall[k].append(gold_hits / len(gold_set) if gold_set else 0.0)
            if ev_hits > 0:
                any_hit[k] += 1
            recovered_from_gap_5[k] += len(gap_docs & delivered_docs)

    n = len(examples)
    return {
        "strategy": name,
        "num_queries": n,
        "mean_evidence_recall_at_k": {str(k): round(sum(ev_recall[k]) / n, 4) for k in context_ks},
        "mean_gold_recall_at_k": {str(k): round(sum(gold_recall[k]) / n, 4) for k in context_ks},
        "any_evidence_hit_rate_at_k": {str(k): round(any_hit[k] / n, 4) for k in context_ks},
        "gap_docs_in_top50_total": total_gap_docs_50,
        "gap_docs_recovered_at_k": {str(k): recovered_from_gap_5[k] for k in context_ks},
        "gap_recovery_rate_at_k": {
            str(k): round(recovered_from_gap_5[k] / total_gap_docs_50, 4) if total_gap_docs_50 else 0.0
            for k in context_ks
        },
        "workspace_latency_ms": summarize_percentiles(latencies),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Workspace Dedupe + Local Qwen3-Embedding Reranker on dev100.")
    parser.add_argument("--split", default="dev100", choices=["smoke10", "dev100", "eval200"])
    parser.add_argument("--skip-neural", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    qids = set(load_split_query_ids(cfg.splits_dir, args.split))
    examples = load_browsecomp_examples(cfg.decrypted_dataset, allowed_query_ids=qids)

    # Pull Top-100 from deterministic SQLite cache (falls back to Pyserini if cache cold)
    cached_pools: Dict[str, List] = {}
    with ToolCache(cfg.cache_db_path) as cache:
        base = PyseriniPassageBM25Retriever(cfg.passage_bm25_index)
        retriever = CachedRetriever(base, cache)
        for ex in examples:
            cached_pools[ex.query_id] = retriever.search(ex.query, top_k=100).passages

    results = []
    results.append(_eval_strategy("raw_bm25_top_k", examples, cached_pools, apply_dedupe=False, reranker=None))
    results.append(
        _eval_strategy(
            "workspace_dedupe_only",
            examples,
            cached_pools,
            apply_dedupe=True,
            reranker=None,
        )
    )
    results.append(
        _eval_strategy(
            "workspace_dedupe_lexical_rerank",
            examples,
            cached_pools,
            apply_dedupe=True,
            reranker=LexicalHybridReranker(),
        )
    )

    if not args.skip_neural:
        model_path = cfg.data_root / "models" / "Qwen3-Embedding-0.6B"
        neural = Qwen3EmbeddingReranker(
            model_path,
            batch_size=32,
            max_length=256,
            vector_cache_db=cfg.cache_db_path.parent / "embedding_cache.sqlite",
        )
        try:
            results.append(
                _eval_strategy(
                    f"workspace_dedupe_{neural.name}_rrf_mps",
                    examples,
                    cached_pools,
                    apply_dedupe=True,
                    reranker=neural,
                )
            )
        finally:
            neural.close()

    out_dir = PROJECT_ROOT / "artifacts" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"workspace_rerank_ablation_{args.split}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved report to: {out_path}")


if __name__ == "__main__":
    main()
