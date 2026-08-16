#!/usr/bin/env python3
"""Phase 3A diagnostic: compute turn-level S1 calibration (ECE/Brier/AURC) and
verify zero-leakage Temporal Cutoff (cutoff_year) enforcement on cached dev100 pools.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from typing import Dict, List

from evi_harness.cache import ToolCache
from evi_harness.config import PROJECT_ROOT, load_config
from evi_harness.data import load_browsecomp_examples, load_split_query_ids
from evi_harness.eval import compute_calibration_metrics, fit_temperature
from evi_harness.retrieval import CachedRetriever, PyseriniPassageBM25Retriever
from evi_harness.telemetry import load_traces_jsonl
from evi_harness.workspace import CandidateWorkspace


def evaluate_run_s1_calibration(run_id: str) -> Dict:
    cfg = load_config()
    run_dir = cfg.runs_dir / run_id
    traces = load_traces_jsonl(run_dir / "traces.jsonl")
    judged = json.loads((run_dir / "judged_report.json").read_text(encoding="utf-8"))
    correct_by_qid = {str(r["query_id"]): bool(r["correct"]) for r in judged["per_query"]}
    exs = {e.query_id: e for e in load_browsecomp_examples(cfg.decrypted_dataset)}

    probs: List[float] = []
    # Ground-truth turn sufficiency proxy: answer was ultimately correct AND >=1 ground-truth evidence doc was already delivered by this turn
    labels: List[int] = []

    for tr in traces:
        qid = str(tr["query_id"])
        ev_set = set(exs[qid].evidence_docids)
        seen_del = set()
        for turn in tr.get("turns", []):
            for pid in turn.get("delivered_passage_ids", []):
                doc = pid.split("_")[2] if pid.startswith("browsecomp_plus_") else pid
                seen_del.add(doc)
            dec = turn.get("decision") or {}
            p = dec.get("s1_confidence")
            if p is None:
                continue
            probs.append(float(p))
            has_ev = len(ev_set & seen_del) > 0
            # Positive sufficiency label: evidence delivered & query actually solvable/correct
            labels.append(1 if (has_ev and correct_by_qid.get(qid, False)) else 0)

    rep = compute_calibration_metrics(probs, labels, n_bins=5)
    t_opt = fit_temperature(probs, labels)
    return {
        "run_id": run_id,
        "num_s1_scored_turns": len(probs),
        "positive_turns": sum(labels),
        "raw_calibration": asdict(rep),
        "recommended_dev_temperature": t_opt,
    }


def evaluate_temporal_cutoff(split: str = "dev100", cutoff_year: int = 2023) -> Dict:
    cfg = load_config()
    qids = set(load_split_query_ids(cfg.splits_dir, split))
    examples = load_browsecomp_examples(cfg.decrypted_dataset, allowed_query_ids=qids)

    total_passages = 0
    future_passages_before = 0
    future_passages_after = 0
    queries_with_future_blocked = 0

    with ToolCache(cfg.cache_db_path) as cache:
        ret = CachedRetriever(PyseriniPassageBM25Retriever(cfg.passage_bm25_index), cache)
        for ex in examples:
            passages = ret.search(ex.query, top_k=50).passages
            total_passages += len(passages)
            fut_before = sum(1 for p in passages if p.extracted_years and max(p.extracted_years) > cutoff_year)
            future_passages_before += fut_before
            if fut_before > 0:
                queries_with_future_blocked += 1

            ws = CandidateWorkspace(cutoff_year=cutoff_year)
            ws.ingest(passages)
            kept, _ = ws.filter(enable_drop_guard=True)
            fut_after = sum(1 for p in kept if p.extracted_years and max(p.extracted_years) > cutoff_year)
            future_passages_after += fut_after

    return {
        "split": split,
        "cutoff_year": cutoff_year,
        "num_queries": len(examples),
        "total_passages_scanned": total_passages,
        "future_passages_before_filter": future_passages_before,
        "future_passages_after_filter_and_drop_guard": future_passages_after,
        "temporal_leakage_rate_after": round(future_passages_after / max(1, total_passages), 6),
        "queries_with_future_passages_blocked": queries_with_future_blocked,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-ids", nargs="+", required=True)
    parser.add_argument("--cutoff-split", default="dev100")
    parser.add_argument("--cutoff-year", type=int, default=2023)
    args = parser.parse_args()

    out = {
        "s1_calibration": [evaluate_run_s1_calibration(rid) for rid in args.run_ids],
        "temporal_cutoff_audit": evaluate_temporal_cutoff(args.cutoff_split, args.cutoff_year),
    }
    out_path = PROJECT_ROOT / "artifacts" / "phase3" / "phase3a_calibration_and_cutoff.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
