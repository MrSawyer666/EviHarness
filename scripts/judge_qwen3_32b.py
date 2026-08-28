#!/usr/bin/env python3
"""Official ACL 2026 BrowseComp-Plus Qwen3-32B Judge Evaluator + Cross-Judge Agreement Report.

Supports 3 execution backends:
- `vllm_offline`: High-throughput offline batch grading with vLLM directly on H200 / A800 / RTX PRO 6000.
- `openai_compat`: Queries a running local `vllm serve Qwen/Qwen3-32B` endpoint (e.g., http://127.0.0.1:8000/v1).
- `mock`: Deterministic offline mock backend for Mac unit tests without 32B weights.

Uses the official BrowseComp-Plus structured grading template and computes Cohen's Kappa + % agreement
against existing `judged_report.json` (DeepSeek Judge) when available.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evi_harness.config import load_config
from evi_harness.data import load_browsecomp_examples
from evi_harness.eval import build_evidential_graph_and_audit, summarize_audit_records
from evi_harness.schemas import (
    ControlDecision,
    LatencyBreakdown,
    RunTrace,
    TurnTrace,
    WorkspaceOpRecord,
)
from evi_harness.telemetry import load_traces_jsonl


OFFICIAL_GRADER_TEMPLATE = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available."""


_CORRECT_RE = re.compile(r"correct\s*:\s*\**\s*(yes|no)\b", re.IGNORECASE)
_EXTRACT_RE = re.compile(r"extracted_final_answer\s*:\s*(.+)", re.IGNORECASE)
_REASON_RE = re.compile(r"reasoning\s*:\s*(.+?)(?=\ncorrect\s*:|\Z)", re.IGNORECASE | re.DOTALL)


def parse_official_judge_output(raw_text: str) -> Dict[str, Any]:
    """Parse BrowseComp-Plus Qwen3-32B official judge output (strips <think>...</think> if present)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    m_corr = _CORRECT_RE.search(cleaned)
    correct = (m_corr.group(1).lower() == "yes") if m_corr else False
    m_ext = _EXTRACT_RE.search(cleaned)
    extracted = m_ext.group(1).strip() if m_ext else ""
    m_rsn = _REASON_RE.search(cleaned)
    reason = " ".join(m_rsn.group(1).strip().split())[:240] if m_rsn else cleaned[:200]
    return {
        "correct": correct,
        "extracted_final_answer": extracted,
        "reason": reason,
        "parse_matched": m_corr is not None,
    }


def compute_cohens_kappa(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, Any]:
    """Compute exact agreement rate and Cohen's Kappa between two binary judges."""
    n = min(len(a), len(b))
    if n == 0:
        return {"n": 0, "agreement_rate": 0.0, "cohens_kappa": 0.0}
    tp = sum(1 for x, y in zip(a, b) if x and y)
    tn = sum(1 for x, y in zip(a, b) if (not x) and (not y))
    fp = sum(1 for x, y in zip(a, b) if (not x) and y)
    fn = sum(1 for x, y in zip(a, b) if x and (not y))
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    return {
        "n": n,
        "both_correct": tp,
        "both_wrong": tn,
        "only_other_correct": fp,
        "only_qwen32b_correct": fn,
        "agreement_rate": round(po, 4),
        "cohens_kappa": round(kappa, 4),
    }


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


def _grade_batch_vllm_offline(
    prompts: Sequence[str],
    *,
    model: str,
    tensor_parallel_size: int = 1,
    quantization: Optional[str] = None,
    max_model_len: int = 8192,
) -> List[str]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model)
    formatted: List[str] = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:
            formatted.append(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        except TypeError:
            formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    llm_kwargs: Dict[str, Any] = {
        "model": model,
        "tensor_parallel_size": tensor_parallel_size,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.90,
    }
    if quantization:
        llm_kwargs["quantization"] = quantization

    llm = LLM(**llm_kwargs)
    params = SamplingParams(temperature=0.0, max_tokens=256)
    outputs = llm.generate(formatted, params)
    return [o.outputs[0].text for o in outputs]


def _grade_batch_openai_compat(
    prompts: Sequence[str],
    *,
    base_url: str,
    model: str,
    api_key: str = "EMPTY",
    workers: int = 8,
) -> List[str]:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=120.0)

    def _one(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=256,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return resp.choices[0].message.content or ""

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(_one, prompts))


def _grade_batch_mock(
    items: Sequence[Tuple[str, str]],
) -> List[str]:
    outs: List[str] = []
    for pred, gold in items:
        ok = bool(pred.strip()) and (gold.strip().lower() in pred.strip().lower())
        outs.append(
            f"extracted_final_answer: {pred.strip() or 'None'}\n"
            f"reasoning: Mock lexical match check.\n"
            f"correct: {'yes' if ok else 'no'}\n"
            f"confidence: 100%"
        )
    return outs


def main() -> None:
    parser = argparse.ArgumentParser(description="Official BrowseComp-Plus Qwen3-32B Judge evaluator.")
    parser.add_argument("--run-ids", nargs="+", required=True)
    parser.add_argument(
        "--judge-backend",
        default="vllm_offline",
        choices=["vllm_offline", "openai_compat", "mock"],
    )
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--quantization", default=None, help="Optional vLLM quantization (e.g., awq for 32GB/48GB GPUs).")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gold-map", default=None, help="Optional lightweight JSON mapping query_id -> {query,answer,evidence_docids,gold_docids}.")
    parser.add_argument("--runs-dir", default=None, help="Optional override directory containing <run_id>/traces.jsonl.")
    args = parser.parse_args()

    cfg = load_config()
    runs_dir = Path(args.runs_dir) if args.runs_dir else cfg.runs_dir
    if args.gold_map:
        from evi_harness.schemas import BenchmarkExample

        raw_gm = json.loads(Path(args.gold_map).read_text(encoding="utf-8"))
        examples_by_id = {
            str(qid): BenchmarkExample(
                query_id=str(qid),
                query=str(v["query"]),
                answer=str(v["answer"]),
                evidence_docids=list(v.get("evidence_docids", [])),
                gold_docids=list(v.get("gold_docids", [])),
            )
            for qid, v in raw_gm.items()
        }
    else:
        examples_by_id = {ex.query_id: ex for ex in load_browsecomp_examples(cfg.decrypted_dataset)}

    # Gather all grading prompts across requested runs so vLLM loads Qwen3-32B only ONCE!
    run_bundles: List[Tuple[str, Path, Dict[str, Any], List[RunTrace]]] = []
    flat_prompts: List[str] = []
    flat_mock_pairs: List[Tuple[str, str]] = []

    for run_id in args.run_ids:
        run_dir = runs_dir / run_id
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        traces = [_reconstruct_trace(r) for r in load_traces_jsonl(run_dir / "traces.jsonl")]
        run_bundles.append((run_id, run_dir, summary, traces))
        for tr in traces:
            ex = examples_by_id[tr.query_id]
            flat_prompts.append(
                OFFICIAL_GRADER_TEMPLATE.format(
                    question=ex.query,
                    response=tr.final_answer,
                    correct_answer=ex.answer,
                )
            )
            flat_mock_pairs.append((tr.final_answer, ex.answer))

    if args.judge_backend == "vllm_offline":
        flat_raw = _grade_batch_vllm_offline(
            flat_prompts,
            model=args.model,
            tensor_parallel_size=args.tp,
            quantization=args.quantization,
        )
    elif args.judge_backend == "openai_compat":
        flat_raw = _grade_batch_openai_compat(
            flat_prompts, base_url=args.base_url, model=args.model, workers=args.workers
        )
    else:
        flat_raw = _grade_batch_mock(flat_mock_pairs)

    cursor = 0
    comparison: List[Dict[str, Any]] = []
    for run_id, run_dir, summary, traces in run_bundles:
        tier_cfg = cfg.get_tier(summary["tier"])
        raw_slice = flat_raw[cursor : cursor + len(traces)]
        cursor += len(traces)

        per_q: List[Dict[str, Any]] = []
        audits = []
        correct_cnt = 0
        ev_ret_any = 0
        ev_del_any = 0

        for tr, raw_out in zip(traces, raw_slice):
            ex = examples_by_id[tr.query_id]
            parsed = parse_official_judge_output(raw_out)
            is_correct = bool(parsed["correct"])
            if is_correct:
                correct_cnt += 1
            audit = build_evidential_graph_and_audit(
                tr, ex, is_correct=is_correct, max_turns_allowed=tier_cfg.max_turns
            )
            if audit.evidence_retrieved_count > 0:
                ev_ret_any += 1
            if audit.evidence_delivered_count > 0:
                ev_del_any += 1
            audits.append(audit)
            per_q.append(
                {
                    "query_id": tr.query_id,
                    "gold_answer": ex.answer,
                    "pred_answer": tr.final_answer,
                    "extracted_final_answer": parsed["extracted_final_answer"],
                    "correct": is_correct,
                    "reason": parsed["reason"],
                    "parse_matched": parsed["parse_matched"],
                    "failure_category": audit.failure_category,
                    "turns": len(tr.turns),
                    "searches": tr.tool_call_counts.get("search", 0),
                }
            )

        # Cross-agreement against DeepSeek judge_run.py if present
        agreement = None
        ds_path = run_dir / "judged_report.json"
        if ds_path.exists():
            ds_data = json.loads(ds_path.read_text(encoding="utf-8"))
            ds_map = {str(r["query_id"]): bool(r["correct"]) for r in ds_data.get("per_query", [])}
            shared = [(bool(r["correct"]), ds_map[r["query_id"]]) for r in per_q if r["query_id"] in ds_map]
            if shared:
                agreement = compute_cohens_kappa([x[0] for x in shared], [x[1] for x in shared])

        n = max(1, len(traces))
        judged_summary = {
            "run_id": run_id,
            "judge_model": args.model,
            "judge_backend": args.judge_backend,
            "mode": summary["mode"],
            "tier": summary["tier"],
            "num_queries": len(traces),
            "judge_accuracy": round(correct_cnt / n, 4),
            "judge_correct": f"{correct_cnt}/{len(traces)}",
            "any_ev_retrieved_rate": round(ev_ret_any / n, 4),
            "any_ev_delivered_rate": round(ev_del_any / n, 4),
            "mean_search_calls": summary["mean_search_calls"],
            "mean_turns": summary["mean_turns"],
            "nominal_api_usd": summary.get("nominal_api_usd", summary["total_estimated_usd"]),
            "agreement_vs_deepseek_judge": agreement,
            "audit_summary": summarize_audit_records(audits),
        }
        out_path = run_dir / "judged_qwen3_32b_report.json"
        out_path.write_text(
            json.dumps({"summary": judged_summary, "per_query": per_q}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        comparison.append(judged_summary)

    print(json.dumps({"official_qwen3_32b_comparison": comparison}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
