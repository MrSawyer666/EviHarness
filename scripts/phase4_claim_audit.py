#!/usr/bin/env python3
"""Phase 4 Zero-Cost Claim-Level SearchAtlas Grounding Audit across real dev100 runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from evi_harness.config import PROJECT_ROOT, load_config
from evi_harness.data import load_browsecomp_examples
from evi_harness.data.browsecomp import normalize_doc_id
from evi_harness.eval import build_evidential_graph_and_audit, summarize_audit_records
from evi_harness.schemas import (
    ControlDecision,
    LatencyBreakdown,
    RunTrace,
    TurnTrace,
    WorkspaceOpRecord,
)
from evi_harness.telemetry import load_traces_jsonl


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
    parser = argparse.ArgumentParser(description="Run zero-cost Claim-level grounding audit across runs.")
    parser.add_argument(
        "--run-ids",
        nargs="+",
        default=["dev100_b1", "dev100_psa_dsl_v2", "dev100_evi_dsl_bal_v2", "dev100_evi_dsl_fast"],
    )
    args = parser.parse_args()

    cfg = load_config()
    examples_by_id = {ex.query_id: ex for ex in load_browsecomp_examples(cfg.decrypted_dataset)}

    from pyserini.search.lucene import LuceneSearcher

    p_searcher = LuceneSearcher(str(cfg.passage_bm25_index))
    d_searcher = LuceneSearcher(str(cfg.doc_bm25_index)) if cfg.doc_bm25_index.exists() else None
    text_cache: Dict[str, str] = {}

    def _fetch_passage(pid: str) -> str:
        if pid in text_cache:
            return text_cache[pid]
        txt = ""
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
        if not txt and d_searcher is not None:
            dd = d_searcher.doc(normalize_doc_id(pid))
            if dd is not None:
                raw = dd.raw() or ""
                if raw.startswith("{"):
                    try:
                        txt = str(json.loads(raw).get("contents", raw))[:2400]
                    except json.JSONDecodeError:
                        txt = raw[:2400]
                else:
                    txt = raw[:2400]
        text_cache[pid] = txt
        return txt

    out_dir = PROJECT_ROOT / "artifacts" / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    cross_run_summary: Dict[str, Any] = {}

    for run_id in args.run_ids:
        run_dir = cfg.runs_dir / run_id
        if not (run_dir / "traces.jsonl").exists():
            print(f"[SKIP] Missing traces for {run_id}")
            continue
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        tier_cfg = cfg.get_tier(summary["tier"])
        judged_map: Dict[str, bool] = {}
        jpath = run_dir / "judged_report.json"
        if jpath.exists():
            jdata = json.loads(jpath.read_text(encoding="utf-8"))
            judged_map = {str(r["query_id"]): bool(r["correct"]) for r in jdata.get("per_query", [])}

        traces = [_reconstruct_trace(r) for r in load_traces_jsonl(run_dir / "traces.jsonl")]
        records = []
        for tr in traces:
            ex = examples_by_id[tr.query_id]
            doc_texts: Dict[str, str] = {}
            for turn in tr.turns:
                for pid in turn.delivered_passage_ids:
                    nd = normalize_doc_id(pid)
                    txt = _fetch_passage(pid)
                    if txt:
                        doc_texts[nd] = (doc_texts.get(nd, "") + "\n" + txt).strip()
            rec = build_evidential_graph_and_audit(
                tr,
                ex,
                is_correct=judged_map.get(tr.query_id),
                max_turns_allowed=tier_cfg.max_turns,
                delivered_doc_texts=doc_texts,
            )
            records.append(rec)

        (run_dir / "claim_audits.json").write_text(
            json.dumps([r.to_dict() for r in records], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        run_sum = summarize_audit_records(records)
        # Also slice claim support rate by Judge Correct vs Wrong
        corr_recs = [r for r in records if r.is_correct is True and r.claim_support_rate is not None]
        wrong_recs = [r for r in records if r.is_correct is False and r.claim_support_rate is not None]
        run_sum["claim_support_when_judge_correct"] = (
            round(sum(float(r.claim_support_rate or 0.0) for r in corr_recs) / len(corr_recs), 4)
            if corr_recs
            else None
        )
        run_sum["claim_support_when_judge_wrong"] = (
            round(sum(float(r.claim_support_rate or 0.0) for r in wrong_recs) / len(wrong_recs), 4)
            if wrong_recs
            else None
        )
        cross_run_summary[run_id] = run_sum

    summary_path = out_dir / "dev100_claim_audit_summary.json"
    summary_path.write_text(
        json.dumps(cross_run_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(cross_run_summary, indent=2, ensure_ascii=False))
    print(f"\nSaved Claim-level audit summary to: {summary_path}")


if __name__ == "__main__":
    main()
