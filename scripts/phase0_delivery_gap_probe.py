#!/usr/bin/env python3
"""Zero-API-cost Phase 0 empirical probe: measure real Evidence-Delivery Gap on BrowseComp-Plus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evi_harness.cache import ToolCache
from evi_harness.config import PROJECT_ROOT, load_config
from evi_harness.data import load_browsecomp_examples, load_split_query_ids
from evi_harness.eval import evaluate_delivery_gap
from evi_harness.retrieval import CachedRetriever, PyseriniPassageBM25Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure real Evidence-Delivery Gap using local BM25 index.")
    parser.add_argument("--split", default="dev100", choices=["smoke10", "dev100", "eval200", "all"])
    parser.add_argument("--verify-replay", action="store_true", help="Run a second pass to verify 100% SQLite replay.")
    args = parser.parse_args()

    cfg = load_config()
    allowed_ids = None
    if args.split != "all":
        allowed_ids = set(load_split_query_ids(cfg.splits_dir, args.split))

    examples = load_browsecomp_examples(cfg.decrypted_dataset, allowed_query_ids=allowed_ids)
    out_dir = PROJECT_ROOT / "artifacts" / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    with ToolCache(cfg.cache_db_path) as cache:
        base_retriever = PyseriniPassageBM25Retriever(cfg.passage_bm25_index)
        retriever = CachedRetriever(base_retriever, cache)

        cold_summary = evaluate_delivery_gap(
            examples=examples,
            retriever=retriever,
            split_name=args.split,
            k_values=(5, 10, 20, 50, 100),
        )
        result_payload = {"cold_or_initial_pass": cold_summary.to_dict(include_per_query=False)}

        if args.verify_replay:
            warm_summary = evaluate_delivery_gap(
                examples=examples,
                retriever=retriever,
                split_name=args.split,
                k_values=(5, 10, 20, 50, 100),
            )
            result_payload["warm_replay_pass"] = warm_summary.to_dict(include_per_query=False)

        full_report_path = out_dir / f"delivery_gap_{args.split}.json"
        full_report_path.write_text(
            json.dumps(
                {
                    **result_payload,
                    "per_query": cold_summary.to_dict(include_per_query=True)["per_query"],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result_payload, indent=2, ensure_ascii=False))
        print(f"\nSaved full per-query report to: {full_report_path}")


if __name__ == "__main__":
    main()
