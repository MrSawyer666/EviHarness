#!/usr/bin/env python3
"""Zero-API-cost Phase 3C-Prep probe: Compare BM25 vs Prebuilt Dense (Qwen3-Embedding-0.6B) vs Hybrid RRF on dev100."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from evi_harness.cache import ToolCache
from evi_harness.config import PROJECT_ROOT, load_config
from evi_harness.data import load_browsecomp_examples, load_split_query_ids
from evi_harness.eval import evaluate_delivery_gap
from evi_harness.retrieval import (
    CachedRetriever,
    HybridRRFRetriever,
    PyseriniPassageBM25Retriever,
    Qwen3DenseRetriever,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-cost BM25 vs Dense vs Hybrid RRF retrieval probe.")
    parser.add_argument("--split", default="dev100", choices=["smoke10", "dev100", "eval200"])
    parser.add_argument("--rrf-k", type=float, default=60.0)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    args = parser.parse_args()

    cfg = load_config()
    qids = load_split_query_ids(cfg.splits_dir, args.split)
    ex_map = {ex.query_id: ex for ex in load_browsecomp_examples(cfg.decrypted_dataset, allowed_query_ids=set(qids))}
    examples = [ex_map[qid] for qid in qids if qid in ex_map]

    out_dir = PROJECT_ROOT / "artifacts" / "phase3c_prep"
    out_dir.mkdir(parents=True, exist_ok=True)

    with ToolCache(cfg.cache_db_path) as cache:
        bm25 = CachedRetriever(PyseriniPassageBM25Retriever(cfg.passage_bm25_index), cache)
        dense_raw = Qwen3DenseRetriever(
            cfg.dense_index_dir,
            model_path=cfg.data_root / "models" / "Qwen3-Embedding-0.6B",
            doc_bm25_index=cfg.doc_bm25_index,
        )
        print(f"Loaded prebuilt Qwen3-Embedding-0.6B dense index: {dense_raw.corpus_size} docs.", flush=True)
        dense = CachedRetriever(dense_raw, cache)
        hybrid = HybridRRFRetriever(
            bm25,
            dense,
            rrf_k=args.rrf_k,
            bm25_weight=args.bm25_weight,
            dense_weight=args.dense_weight,
        )

        k_values = (5, 8, 10, 20, 50)
        res_bm25 = evaluate_delivery_gap(examples, bm25, split_name=args.split, k_values=k_values)
        res_dense = evaluate_delivery_gap(examples, dense, split_name=args.split, k_values=k_values)
        res_hybrid = evaluate_delivery_gap(examples, hybrid, split_name=args.split, k_values=k_values)

        report: Dict[str, Any] = {
            "split": args.split,
            "num_queries": len(examples),
            "dense_corpus_docs": dense_raw.corpus_size,
            "rrf_k": args.rrf_k,
            "bm25_weight": args.bm25_weight,
            "dense_weight": args.dense_weight,
            "bm25_only": res_bm25.to_dict(include_per_query=False),
            "dense_only_qwen3_0.6b": res_dense.to_dict(include_per_query=False),
            "hybrid_bm25_dense_rrf": res_hybrid.to_dict(include_per_query=False),
        }

        out_path = out_dir / f"hybrid_retrieval_probe_{args.split}.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # Concise Markdown summary table
        lines: List[str] = [
            f"# Phase 3C-Prep Zero-Cost Hybrid Retrieval Probe ({args.split}, N={len(examples)})",
            "",
            "| Channel | EvRecall@5 | EvRecall@8 | EvRecall@20 | EvRecall@50 | GoldRecall@5 | GoldRecall@8 | GoldRecall@50 | Gap@5-vs-50 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, key in [
            ("BM25 Passage Only", "bm25_only"),
            ("Dense Only (`Qwen3-Embedding-0.6B`)", "dense_only_qwen3_0.6b"),
            ("**Hybrid RRF (`BM25 + Dense`)**", "hybrid_bm25_dense_rrf"),
        ]:
            d = report[key]
            er = {int(k): v for k, v in d["mean_evidence_recall_at_k"].items()}
            gr = {int(k): v for k, v in d["mean_gold_recall_at_k"].items()}
            lines.append(
                f"| {label} | {er[5]*100:.2f}% | {er[8]*100:.2f}% | {er[20]*100:.2f}% | "
                f"{er[50]*100:.2f}% | {gr[5]*100:.2f}% | {gr[8]*100:.2f}% | {gr[50]*100:.2f}% | "
                f"{d['evidence_delivery_gap_rate_top50']*100:.2f}% |"
            )
        md_path = out_dir / f"hybrid_retrieval_probe_{args.split}.md"
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        print(f"\nSaved full JSON to: {out_path}")


if __name__ == "__main__":
    main()
