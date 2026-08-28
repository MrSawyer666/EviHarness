#!/usr/bin/env python3
"""Generate a clean Markdown ablation table & failure attribution summary from judged runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from evi_harness.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-ids", nargs="+", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config()
    rows: List[Dict[str, Any]] = []
    for rid in args.run_ids:
        rep = json.loads((cfg.runs_dir / rid / "judged_report.json").read_text(encoding="utf-8"))
        rows.append(rep["summary"])

    lines = [
        "| Run ID | Mode | Judge Acc | Ev Delivered | Mean Searches | Mean Turns | Tokens (In/Out) | Nominal USD | Failure Breakdown |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for s in rows:
        cats = s.get("audit_summary", {}).get("category_counts", {})
        cat_str = ", ".join(f"{k}:{v}" for k, v in sorted(cats.items()))
        tok_str = f"{s['total_prompt_tokens']:,} / {s['total_completion_tokens']:,}"
        nom_usd = s.get("nominal_api_usd", s["total_estimated_usd"])
        lines.append(
            f"| `{s['run_id']}` | `{s['mode']}` | **{s['judge_correct']} ({s['judge_accuracy']*100:.1f}%)** "
            f"| {s['any_ev_delivered_rate']*100:.1f}% | {s['mean_search_calls']:.2f} | {s['mean_turns']:.2f} "
            f"| {tok_str} | ${nom_usd:.4f} | {cat_str} |"
        )

    table = "\n".join(lines) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
