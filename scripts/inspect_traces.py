#!/usr/bin/env python3
"""Compact CLI inspector for comparing per-query trajectories across runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evi_harness.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-ids", nargs="+", required=True)
    args = parser.parse_args()

    cfg = load_config()
    reports = {}
    for rid in args.run_ids:
        p = cfg.runs_dir / rid / "judged_report.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        reports[rid] = {str(row["query_id"]): row for row in data["per_query"]}

    qids = list(reports[args.run_ids[0]].keys())
    for qid in qids:
        row0 = reports[args.run_ids[0]][qid]
        print(f"\n=== QID {qid} | Gold: {row0['gold_answer']} ===")
        for rid in args.run_ids:
            r = reports[rid].get(qid)
            if not r:
                continue
            print(
                f"  {rid:18s} | ok={str(r['correct']):5s} | cat={r['failure_category']:28s} | "
                f"turns={r['turns']} searches={r['searches']} | ev_ret={r['ev_retrieved']} ev_del={r['ev_delivered']} | "
                f"pred={r['pred_answer'][:60]}"
            )


if __name__ == "__main__":
    main()
