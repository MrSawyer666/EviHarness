#!/usr/bin/env python3
"""Independent LLM-as-a-Judge evaluator + comparison table generator for EviHarness runs.

Uses BrowseComp-Plus style strict factual equivalence grading, cached in SQLite
for deterministic zero-cost re-evaluation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from evi_harness.cache import ToolCache
from evi_harness.config import PROJECT_ROOT, BudgetGuardConfig, load_config
from evi_harness.data import load_browsecomp_examples
from evi_harness.env import load_dotenv_file
from evi_harness.eval import build_evidential_graph_and_audit, summarize_audit_records
from evi_harness.harness import parse_agent_json
from evi_harness.llm import OpenAICompatibleLLMClient
from evi_harness.schemas import ControlDecision, LatencyBreakdown, RunTrace, TurnTrace, WorkspaceOpRecord
from evi_harness.telemetry import load_traces_jsonl


JUDGE_SYSTEM_PROMPT = """You are a strict factual grading judge for BrowseComp-Plus benchmark answers.
Compare the Predicted Answer against the Ground Truth Answer for the given Question.
Mark correct=true ONLY if the Predicted Answer unambiguously identifies the exact same entity/fact as the Ground Truth Answer (minor formatting, articles, or title variants are acceptable; vague, hedging, or wrong entities are false).
Return ONLY valid JSON:
{"correct": true/false, "reason": "<one short sentence>"}"""


def _reconstruct_trace(row: Dict[str, Any]) -> RunTrace:
    turns: List[TurnTrace] = []
    for t in row.get("turns", []):
        ops = [WorkspaceOpRecord(**op) for op in t.get("workspace_ops", [])]
        dec = ControlDecision(**t["decision"]) if t.get("decision") else None
        lat = LatencyBreakdown(**t.get("latency", {}))
        turns.append(
            TurnTrace(
                turn_idx=int(t["turn_idx"]),
                query_issued=t.get("query_issued", ""),
                cache_hit=bool(t.get("cache_hit", False)),
                retrieved_passage_ids=list(t.get("retrieved_passage_ids", [])),
                retrieved_doc_ids=list(t.get("retrieved_doc_ids", [])),
                delivered_passage_ids=list(t.get("delivered_passage_ids", [])),
                workspace_ops=ops,
                dsl_code=t.get("dsl_code"),
                dsl_line_traces=list(t.get("dsl_line_traces", [])),
                decision=dec,
                latency=lat,
                prompt_tokens=int(t.get("prompt_tokens", 0)),
                completion_tokens=int(t.get("completion_tokens", 0)),
                estimated_usd=float(t.get("estimated_usd", 0.0)),
            )
        )
    return RunTrace(
        run_id=row["run_id"],
        query_id=str(row["query_id"]),
        query=row["query"],
        tier=row["tier"],
        policy_name=row["policy_name"],
        cutoff_year=row.get("cutoff_year"),
        status=row.get("status", "completed"),
        final_answer=row.get("final_answer", ""),
        citations=list(row.get("citations", [])),
        turns=turns,
        tool_call_counts=dict(row.get("tool_call_counts", {})),
        retrieved_docids=list(row.get("retrieved_docids", [])),
        delivered_docids=list(row.get("delivered_docids", [])),
        total_latency=LatencyBreakdown(**row.get("total_latency", {})),
        total_prompt_tokens=int(row.get("total_prompt_tokens", 0)),
        total_completion_tokens=int(row.get("total_completion_tokens", 0)),
        total_estimated_usd=float(row.get("total_estimated_usd", 0.0)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge one or more run directories and build comparison table.")
    parser.add_argument("--run-ids", nargs="+", required=True)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--max-usd", type=float, default=0.50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    load_dotenv_file(PROJECT_ROOT / ".env")
    cfg = load_config()
    examples_by_id = {ex.query_id: ex for ex in load_browsecomp_examples(cfg.decrypted_dataset)}

    comparison: List[Dict[str, Any]] = []
    with ToolCache(cfg.cache_db_path) as cache:
        judge = OpenAICompatibleLLMClient(
            model=args.model,
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            api_key_env="DEEPSEEK_API_KEY",
            guard=BudgetGuardConfig(
                allow_paid_remote_api=bool(args.allow_paid_api),
                max_usd_per_run=float(args.max_usd),
            ),
            cache=cache,
            is_paid_remote=True,
        )

        for run_id in args.run_ids:
            run_dir = cfg.runs_dir / run_id
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            tier_cfg = cfg.get_tier(summary["tier"])
            raw_traces = load_traces_jsonl(run_dir / "traces.jsonl")
            traces = [_reconstruct_trace(r) for r in raw_traces]

            per_q_judgments = []
            audits = []
            correct_cnt = 0
            ev_delivered_any = 0
            ev_retrieved_any = 0

            def _grade_one(tr: RunTrace) -> Tuple[RunTrace, bool, str]:
                ex = examples_by_id[tr.query_id]
                prompt = (
                    f"Question: {ex.query}\n"
                    f"Ground Truth Answer: {ex.answer}\n"
                    f"Predicted Answer: {tr.final_answer}\n"
                    "Grade strictly as JSON."
                )
                resp = judge.chat(
                    [
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=120,
                    json_mode=True,
                )
                parsed = parse_agent_json(resp.content)
                return tr, bool(parsed.get("correct", False)), str(parsed.get("reason", ""))

            with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
                graded = list(pool.map(_grade_one, traces))

            for tr, is_correct, reason in graded:
                ex = examples_by_id[tr.query_id]
                if is_correct:
                    correct_cnt += 1

                audit = build_evidential_graph_and_audit(
                    tr, ex, is_correct=is_correct, max_turns_allowed=tier_cfg.max_turns
                )
                if audit.evidence_retrieved_count > 0:
                    ev_retrieved_any += 1
                if audit.evidence_delivered_count > 0:
                    ev_delivered_any += 1
                audits.append(audit)
                per_q_judgments.append(
                    {
                        "query_id": tr.query_id,
                        "gold_answer": ex.answer,
                        "pred_answer": tr.final_answer,
                        "correct": is_correct,
                        "reason": reason,
                        "failure_category": audit.failure_category,
                        "turns": len(tr.turns),
                        "searches": tr.tool_call_counts.get("search", 0),
                        "ev_retrieved": f"{audit.evidence_retrieved_count}/{audit.evidence_total_count}",
                        "ev_delivered": f"{audit.evidence_delivered_count}/{audit.evidence_total_count}",
                        "est_usd": tr.total_estimated_usd,
                    }
                )

            n = max(1, len(traces))
            judged_summary = {
                "run_id": run_id,
                "mode": summary["mode"],
                "tier": summary["tier"],
                "num_queries": len(traces),
                "judge_accuracy": round(correct_cnt / n, 4),
                "judge_correct": f"{correct_cnt}/{len(traces)}",
                "any_ev_retrieved_rate": round(ev_retrieved_any / n, 4),
                "any_ev_delivered_rate": round(ev_delivered_any / n, 4),
                "mean_search_calls": summary["mean_search_calls"],
                "mean_turns": summary["mean_turns"],
                "total_prompt_tokens": summary["total_prompt_tokens"],
                "total_completion_tokens": summary["total_completion_tokens"],
                "nominal_api_usd": summary.get("nominal_api_usd", summary["total_estimated_usd"]),
                "actual_billed_usd": summary.get("actual_billed_usd", summary["total_estimated_usd"]),
                "total_estimated_usd": summary["total_estimated_usd"],
                "p50_retrieval_ms": summary["latency_retrieval_ms"]["p50"],
                "p50_workspace_ms": summary["latency_workspace_ms"]["p50"],
                "p50_s1_gate_ms": summary["latency_s1_gate_ms"]["p50"],
                "p50_s2_llm_ms": summary["latency_s2_llm_ms"]["p50"],
                "audit_summary": summarize_audit_records(audits),
            }
            (run_dir / "judged_report.json").write_text(
                json.dumps(
                    {"summary": judged_summary, "per_query": per_q_judgments},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            comparison.append(judged_summary)

        print(json.dumps({"judge_spent_usd": round(judge.spent_usd, 5), "comparison": comparison}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
