#!/usr/bin/env python3
"""Phase 3B statistical significance (McNemar + Paired Bootstrap 95% CI),
difficulty-bucket slice analysis, SVG Pareto Frontier plot, and H200 S1 dataset export.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Sequence, Tuple

from evi_harness.config import PROJECT_ROOT, load_config
from evi_harness.data import load_browsecomp_examples
from evi_harness.telemetry import load_traces_jsonl


def mcnemar_exact_pvalue(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> Dict[str, Any]:
    """Two-sided exact binomial McNemar test on discordant pairs."""
    b_only = sum(1 for a, b in zip(a_ok, b_ok) if (not a) and b)
    a_only = sum(1 for a, b in zip(a_ok, b_ok) if a and (not b))
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "discordant": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    # Exact two-sided binomial p-value with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    p_val = min(1.0, 2.0 * tail)
    return {
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "discordant": n,
        "p_value": round(p_val, 4),
    }


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 20260715,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI for mean(B - A)."""
    n = len(vals_a)
    if n == 0:
        return {"delta_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = [float(b) - float(a) for a, b in zip(vals_a, vals_b)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(s / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[int(0.975 * n_boot)]
    return {
        "delta_mean": round(obs, 5),
        "ci_low": round(lo, 5),
        "ci_high": round(hi, 5),
    }


def _bucket(num_ev: int) -> str:
    if num_ev <= 3:
        return "low_ev_1_3"
    if num_ev <= 6:
        return "mid_ev_4_6"
    return "high_ev_7plus"


def render_pareto_svg(points: Sequence[Dict[str, Any]], out_path: Path) -> None:
    """Pure stdlib publication-clean SVG scatter chart: Judge Accuracy (%) vs Nominal USD."""
    w, h = 760, 440
    ml, mr, mt, mb = 78, 45, 50, 68
    pw, ph = w - ml - mr, h - mt - mb

    xs = [float(p["nominal_usd"]) for p in points]
    ys = [float(p["judge_accuracy"]) * 100.0 for p in points]
    x_min, x_max = 0.0, max(xs) * 1.18 if xs else 1.0
    y_min, y_max = 0.0, min(100.0, max(ys) * 1.25 + 5.0) if ys else 100.0

    def sx(x: float) -> float:
        return ml + (x - x_min) / max(1e-9, x_max - x_min) * pw

    def sy(y: float) -> float:
        return mt + ph - (y - y_min) / max(1e-9, y_max - y_min) * ph

    colors = ["#64748b", "#2563eb", "#16a34a", "#ea580c", "#9333ea"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2}" y="28" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="16" font-weight="bold" fill="#0f172a">EviHarness dev100 Quality-Cost Pareto Frontier</text>',
    ]

    # Grid lines
    for i in range(5):
        yv = y_min + (y_max - y_min) * i / 4.0
        yp = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{w-mr}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#475569">{yv:.0f}%</text>')
    for i in range(5):
        xv = x_min + (x_max - x_min) * i / 4.0
        xp = sx(xv)
        lines.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{xp:.1f}" y="{mt+ph+20}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#475569">${xv:.2f}</text>')

    # Axes
    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.5"/>')
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="#334155" stroke-width="1.5"/>')
    lines.append(f'<text x="{ml+pw/2}" y="{h-18}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#1e293b">Total Nominal API Cost on dev100 (USD, lower is better)</text>')
    lines.append(f'<text x="20" y="{mt+ph/2}" text-anchor="middle" transform="rotate(-90 20 {mt+ph/2})" font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#1e293b">Judge Accuracy (%)</text>')

    # Points + labels
    for idx, p in enumerate(points):
        cx, cy = sx(float(p["nominal_usd"])), sy(float(p["judge_accuracy"]) * 100.0)
        col = colors[idx % len(colors)]
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
        lbl = f'{p["run_id"]} ({p["judge_accuracy"]*100:.1f}%, ${p["nominal_usd"]:.3f}, {p["mean_searches"]:.2f} srch)'
        dy = -14 if idx % 2 == 0 else 20
        lines.append(f'<text x="{cx:.1f}" y="{cy+dy:.1f}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" font-weight="bold" fill="{col}">{lbl}</text>')

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_s1_training_pairs(
    run_ids: Sequence[str],
    out_path: Path,
    examples_by_id: Dict[str, Any],
) -> int:
    """Export turn-level (state, signals, label_sufficient) dataset for Phase 3C H200 S1 fine-tuning."""
    cfg = load_config()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for rid in run_ids:
            run_dir = cfg.runs_dir / rid
            traces = load_traces_jsonl(run_dir / "traces.jsonl")
            judged = json.loads((run_dir / "judged_report.json").read_text(encoding="utf-8"))
            ok_map = {str(r["query_id"]): bool(r["correct"]) for r in judged["per_query"]}
            for tr in traces:
                qid = str(tr["query_id"])
                ex = examples_by_id[qid]
                ev_set = set(ex.evidence_docids)
                seen_del = set()
                for turn in tr.get("turns", []):
                    for pid in turn.get("delivered_passage_ids", []):
                        doc = pid.split("_")[2] if pid.startswith("browsecomp_plus_") else pid
                        seen_del.add(doc)
                    dec = turn.get("decision") or {}
                    ev_hit = len(ev_set & seen_del)
                    label = 1 if (ev_hit > 0 and ok_map.get(qid, False)) else 0
                    row = {
                        "run_id": rid,
                        "query_id": qid,
                        "turn_idx": turn["turn_idx"],
                        "question": ex.query,
                        "delivered_passage_ids": turn.get("delivered_passage_ids", []),
                        "s1_api_confidence": dec.get("s1_confidence"),
                        "subgoal_coverage": dec.get("subgoal_coverage"),
                        "novelty_ratio": dec.get("novelty_ratio"),
                        "ev_delivered_count": ev_hit,
                        "ev_total_count": len(ev_set),
                        "final_answer_correct": ok_map.get(qid, False),
                        "label_sufficient": label,
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--run-ids", nargs="+", required=True)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "artifacts" / "phase3"))
    args = parser.parse_args()

    cfg = load_config()
    examples_by_id = {ex.query_id: ex for ex in load_browsecomp_examples(cfg.decrypted_dataset)}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = {}
    for rid in args.run_ids:
        reports[rid] = json.loads((cfg.runs_dir / rid / "judged_report.json").read_text(encoding="utf-8"))

    base_per_q = {str(r["query_id"]): r for r in reports[args.baseline]["per_query"]}
    qids = sorted(base_per_q.keys())

    # Paired stats vs baseline
    paired_stats: Dict[str, Any] = {}
    pareto_points: List[Dict[str, Any]] = []
    bucket_breakdown: Dict[str, Dict[str, Any]] = {}

    for rid in args.run_ids:
        s = reports[rid]["summary"]
        per_q = {str(r["query_id"]): r for r in reports[rid]["per_query"]}
        pareto_points.append(
            {
                "run_id": rid,
                "mode": s["mode"],
                "tier": s["tier"],
                "judge_accuracy": s["judge_accuracy"],
                "nominal_usd": s.get("nominal_api_usd", s["total_estimated_usd"]),
                "mean_searches": s["mean_search_calls"],
                "mean_turns": s["mean_turns"],
                "any_ev_delivered_rate": s["any_ev_delivered_rate"],
            }
        )

        # Bucket slice accuracy & searches
        buckets: Dict[str, List[Dict[str, Any]]] = {"low_ev_1_3": [], "mid_ev_4_6": [], "high_ev_7plus": []}
        for qid in qids:
            b = _bucket(len(examples_by_id[qid].evidence_docids))
            buckets[b].append(per_q[qid])
        bucket_breakdown[rid] = {
            b: {
                "n": len(rows),
                "acc": round(sum(1 for r in rows if r["correct"]) / max(1, len(rows)), 4),
                "mean_searches": round(sum(r["searches"] for r in rows) / max(1, len(rows)), 2),
                "mean_turns": round(sum(r["turns"] for r in rows) / max(1, len(rows)), 2),
            }
            for b, rows in buckets.items()
        }

        if rid == args.baseline:
            continue
        a_ok = [bool(base_per_q[q]["correct"]) for q in qids]
        b_ok = [bool(per_q[q]["correct"]) for q in qids]
        a_srch = [float(base_per_q[q]["searches"]) for q in qids]
        b_srch = [float(per_q[q]["searches"]) for q in qids]
        a_turn = [float(base_per_q[q]["turns"]) for q in qids]
        b_turn = [float(per_q[q]["turns"]) for q in qids]
        paired_stats[f"{rid}_vs_{args.baseline}"] = {
            "mcnemar_accuracy": mcnemar_exact_pvalue(a_ok, b_ok),
            "bootstrap_acc_delta": paired_bootstrap_ci([float(x) for x in a_ok], [float(x) for x in b_ok]),
            "bootstrap_searches_delta": paired_bootstrap_ci(a_srch, b_srch),
            "bootstrap_turns_delta": paired_bootstrap_ci(a_turn, b_turn),
        }

    svg_path = out_dir / "dev100_pareto.svg"
    render_pareto_svg(pareto_points, svg_path)

    s1_train_path = out_dir / "s1_dev100_train_pairs.jsonl"
    n_pairs = export_s1_training_pairs(
        [rid for rid in args.run_ids if rid != args.baseline], s1_train_path, examples_by_id
    )

    payload = {
        "baseline": args.baseline,
        "num_paired_queries": len(qids),
        "pareto_points": pareto_points,
        "paired_significance_vs_baseline": paired_stats,
        "difficulty_bucket_breakdown": bucket_breakdown,
        "exported_s1_train_pairs": {"path": str(s1_train_path), "count": n_pairs},
        "pareto_svg": str(svg_path),
    }
    out_json = out_dir / "dev100_stats_and_pareto.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
