#!/usr/bin/env python3
"""Unified experiment runner for EviHarness across all 6 comparable modes with --resume & budget guard."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import threading
import time
from typing import Dict, List

from evi_harness.cache import ToolCache
from evi_harness.config import PROJECT_ROOT, BudgetGuardConfig, load_config
from evi_harness.control import (
    CascadedCalibratedS1Scorer,
    HeuristicFeatureS1Scorer,
    LocalOptionLogitS1Scorer,
    LogprobCalibratedS1Scorer,
    RemoteCalibratedS1Scorer,
    SearchJevLocalS1Scorer,
    TabularCalibratedS1Scorer,
)
from evi_harness.data import load_browsecomp_examples, load_split_query_ids
from evi_harness.env import load_dotenv_file
from evi_harness.eval import (
    build_evidential_graph_and_audit,
    export_browsecomp_run,
    summarize_audit_records,
)
from evi_harness.harness import SearchHarness
from evi_harness.llm import MockLLMClient, OpenAICompatibleLLMClient, estimate_cost_usd
from evi_harness.retrieval import (
    CachedRetriever,
    CrossEncoderReranker,
    HybridRRFRetriever,
    LexicalHybridReranker,
    PyseriniPassageBM25Retriever,
    Qwen3DenseRetriever,
    Qwen3EmbeddingReranker,
    RemoteCrossEncoderReranker,
)
from evi_harness.schemas import (
    ControlDecision,
    LatencyBreakdown,
    RunTrace,
    TurnTrace,
    WorkspaceOpRecord,
)
from evi_harness.telemetry import append_trace_jsonl, load_traces_jsonl, summarize_percentiles


def _simple_answer_match(pred: str, gold: str) -> bool:
    p = pred.strip().lower()
    g = gold.strip().lower()
    if not p or not g:
        return False
    return g in p or p in g


def _reconstruct_trace(row: Dict) -> RunTrace:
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
    parser = argparse.ArgumentParser(description="Run EviHarness experiments with --resume & strict budget guard.")
    parser.add_argument("--mode", required=True, choices=list(SearchHarness.VALID_MODES))
    parser.add_argument("--split", default="smoke10", choices=["smoke10", "dev100", "eval200"])
    parser.add_argument("--tier", default="balanced", choices=["fast", "balanced", "deep"])
    parser.add_argument("--backend", default="mock", choices=["mock", "deepseek"])
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid_rrf"])
    parser.add_argument(
        "--reranker",
        default="lexical",
        choices=["lexical", "qwen3_mps", "bge_reranker", "qwen3_reranker", "cross_encoder", "remote_ce"],
    )
    parser.add_argument("--reranker-model", default=None, help="Override HF/local path or tag for Cross-Encoder reranker.")
    parser.add_argument("--remote-ce-url", default="http://127.0.0.1:18101/rerank")
    parser.add_argument(
        "--s1-backend",
        default="cascaded",
        choices=["heuristic", "logprob", "cascaded", "tabular_cal", "lora_local", "searchjev_local", "remote_s1"],
    )
    parser.add_argument("--remote-s1-url", default="http://127.0.0.1:18101/score_s1")
    parser.add_argument("--s1-model-path", default="Qwen/Qwen3-1.7B", help="Base LM path for lora_local or SearchJev dir.")
    parser.add_argument("--s1-lora-path", default=None, help="PEFT LoRA adapter dir for lora_local S1.")
    parser.add_argument(
        "--s1-tabular-path",
        default=str(PROJECT_ROOT / "artifacts" / "models" / "s1_tabular_calibrator.json"),
        help="Trained JSON model path for tabular_cal S1.",
    )
    parser.add_argument("--s1-temp", type=float, default=1.15)
    parser.add_argument("--s1-min-top1", type=float, default=0.66)
    parser.add_argument("--cutoff-year", type=int, default=None)
    parser.add_argument("--allow-paid-api", action="store_true", help="Explicit opt-in required for paid API.")
    parser.add_argument("--max-usd", type=float, default=0.0, help="Hard USD cap for this run.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true", help="Resume an existing run_id skipping completed query_ids.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent query workers (use 1 for MPS neural reranker, 4 for BM25/API).")
    args = parser.parse_args()
    load_dotenv_file(PROJECT_ROOT / ".env")

    cfg = load_config()
    tier = cfg.get_tier(args.tier)
    split_qids = load_split_query_ids(cfg.splits_dir, args.split)
    ex_map = {ex.query_id: ex for ex in load_browsecomp_examples(cfg.decrypted_dataset, allowed_query_ids=set(split_qids))}
    examples = [ex_map[qid] for qid in split_qids if qid in ex_map]

    run_id = args.run_id or f"{args.mode}_{args.split}_{args.tier}_{int(time.time())}"
    run_dir = cfg.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    traces_path = run_dir / "traces.jsonl"

    existing_by_qid: Dict[str, RunTrace] = {}
    if args.resume and traces_path.exists():
        for row in load_traces_jsonl(traces_path):
            tr = _reconstruct_trace(row)
            existing_by_qid[tr.query_id] = tr
        print(f"Resuming run_id={run_id}: loaded {len(existing_by_qid)} completed queries.")
    elif traces_path.exists() and not args.resume:
        traces_path.unlink()

    reranker_obj = None
    with ToolCache(cfg.cache_db_path) as cache:
        if args.retriever == "bm25":
            base_ret = PyseriniPassageBM25Retriever(cfg.passage_bm25_index)
            retriever = CachedRetriever(base_ret, cache)
        elif args.retriever == "dense":
            dense_ret = Qwen3DenseRetriever(
                cfg.dense_index_dir,
                model_path=cfg.data_root / "models" / "Qwen3-Embedding-0.6B",
                doc_bm25_index=cfg.doc_bm25_index,
            )
            retriever = CachedRetriever(dense_ret, cache)
        else:
            bm25_cached = CachedRetriever(PyseriniPassageBM25Retriever(cfg.passage_bm25_index), cache)
            dense_cached = CachedRetriever(
                Qwen3DenseRetriever(
                    cfg.dense_index_dir,
                    model_path=cfg.data_root / "models" / "Qwen3-Embedding-0.6B",
                    doc_bm25_index=cfg.doc_bm25_index,
                ),
                cache,
            )
            retriever = HybridRRFRetriever(bm25_cached, dense_cached)

        if args.backend == "mock":
            if args.mode in ("psa_dsl", "evi_harness_dsl"):
                llm = MockLLMClient(
                    [
                        json.dumps({"action": "program", "code": "h = retrieve('key entity event')\ndeliver(dedupe(h), k=5)"}),
                        json.dumps({"action": "answer", "answer": "mock answer", "citations": []}),
                    ]
                )
            else:
                llm = MockLLMClient(
                    [
                        json.dumps({"action": "search", "query": "key entity event"}),
                        json.dumps({"action": "answer", "answer": "mock answer", "citations": []}),
                    ]
                )
        else:
            guard = BudgetGuardConfig(
                allow_paid_remote_api=bool(args.allow_paid_api),
                max_usd_per_run=float(args.max_usd),
            )
            llm = OpenAICompatibleLLMClient(
                model=args.model,
                base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                api_key_env="DEEPSEEK_API_KEY",
                guard=guard,
                cache=cache,
                is_paid_remote=True,
            )

        batch_reranker = None
        if args.mode in ("psa_workspace", "evi_harness_full", "psa_dsl", "evi_harness_dsl"):
            if args.reranker == "qwen3_mps":
                vec_cache_path = cfg.cache_db_path.parent / "embedding_cache.sqlite"
                reranker_obj = Qwen3EmbeddingReranker(
                    cfg.data_root / "models" / "Qwen3-Embedding-0.6B",
                    vector_cache_db=vec_cache_path,
                )
                batch_reranker = reranker_obj.score_batch
            elif args.reranker == "remote_ce":
                ce_cache_path = cfg.cache_db_path.parent / "ce_score_cache.sqlite"
                reranker_obj = RemoteCrossEncoderReranker(
                    endpoint_url=args.remote_ce_url,
                    model_tag=args.reranker_model or "Qwen3-Reranker-4B",
                    score_cache_db=ce_cache_path,
                )
                batch_reranker = reranker_obj.score_batch
            elif args.reranker in ("bge_reranker", "qwen3_reranker", "cross_encoder"):
                default_ce = (
                    "Qwen/Qwen3-Reranker-4B"
                    if args.reranker == "qwen3_reranker"
                    else "BAAI/bge-reranker-v2-m3"
                )
                ce_model = args.reranker_model or default_ce
                ce_cache_path = cfg.cache_db_path.parent / "ce_score_cache.sqlite"
                reranker_obj = CrossEncoderReranker(
                    model_name_or_path=ce_model,
                    score_cache_db=ce_cache_path,
                )
                batch_reranker = reranker_obj.score_batch
            else:
                batch_reranker = LexicalHybridReranker().score_batch

        s1_scorer = None
        if args.mode in ("evi_harness_full", "evi_harness_dsl"):
            if args.s1_backend == "heuristic" or (args.backend == "mock" and args.s1_backend in ("logprob", "cascaded")):
                s1_scorer = HeuristicFeatureS1Scorer()
            elif args.s1_backend == "tabular_cal":
                s1_scorer = TabularCalibratedS1Scorer(args.s1_tabular_path)
            elif args.s1_backend == "lora_local":
                s1_scorer = LocalOptionLogitS1Scorer(
                    model_path=args.s1_model_path,
                    lora_adapter_path=args.s1_lora_path,
                )
            elif args.s1_backend == "remote_s1":
                s1_scorer = RemoteCalibratedS1Scorer(endpoint_url=args.remote_s1_url)
            elif args.s1_backend == "searchjev_local":
                s1_scorer = SearchJevLocalS1Scorer(
                    model_dir=args.s1_model_path,
                )
            elif args.s1_backend == "cascaded":
                tier1 = LogprobCalibratedS1Scorer(
                    llm=llm, temperature=args.s1_temp, max_passages=5, max_chars_per_passage=480
                )
                s1_scorer = CascadedCalibratedS1Scorer(
                    tier1,
                    min_top1_score_to_verify=args.s1_min_top1,
                    min_top3_mean_to_verify=max(0.45, args.s1_min_top1 - 0.08),
                )
            else:
                s1_scorer = LogprobCalibratedS1Scorer(llm=llm, temperature=args.s1_temp)

        harness = SearchHarness(
            retriever=retriever,
            llm=llm,
            mode=args.mode,
            batch_rerank_scorer=batch_reranker,
            s1_scorer=s1_scorer,
        )

        traces_by_qid: Dict[str, RunTrace] = {}
        write_lock = threading.Lock()
        done_counter = [0]

        def _process_one(ex) -> RunTrace:
            if ex.query_id in existing_by_qid:
                tr = existing_by_qid[ex.query_id]
                em = _simple_answer_match(tr.final_answer, ex.answer)
                with write_lock:
                    done_counter[0] += 1
                    print(
                        f"[{done_counter[0]}/{len(examples)}] qid={ex.query_id} [RESUMED] turns={len(tr.turns)} em={em}",
                        flush=True,
                    )
                return tr
            tr = harness.run_example(
                ex,
                run_id=run_id,
                tier=tier,
                cutoff_year=args.cutoff_year,
            )
            em = _simple_answer_match(tr.final_answer, ex.answer)
            with write_lock:
                append_trace_jsonl(traces_path, tr)
                done_counter[0] += 1
                print(
                    f"[{done_counter[0]}/{len(examples)}] qid={ex.query_id} turns={len(tr.turns)} "
                    f"searches={tr.tool_call_counts.get('search', 0)} "
                    f"dsl={tr.tool_call_counts.get('dsl_program', 0)} "
                    f"usd=${tr.total_estimated_usd:.4f} em={em}",
                    flush=True,
                )
            return tr

        try:
            n_workers = max(1, int(args.workers))
            if n_workers == 1:
                for ex in examples:
                    traces_by_qid[ex.query_id] = _process_one(ex)
            else:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    fut_map = {pool.submit(_process_one, ex): ex.query_id for ex in examples}
                    for fut in as_completed(fut_map):
                        qid = fut_map[fut]
                        traces_by_qid[qid] = fut.result()
        finally:
            if reranker_obj is not None:
                reranker_obj.close()

        traces: List[RunTrace] = [traces_by_qid[ex.query_id] for ex in examples]
        audits = []
        heuristic_em_hits = 0
        for ex, trace in zip(examples, traces):
            em = _simple_answer_match(trace.final_answer, ex.answer)
            if em:
                heuristic_em_hits += 1
            audits.append(
                build_evidential_graph_and_audit(
                    trace,
                    ex,
                    is_correct=em if args.backend != "mock" else None,
                    max_turns_allowed=tier.max_turns,
                )
            )

        export_browsecomp_run(traces, run_dir / "browsecomp_official")

        total_p_tok = sum(t.total_prompt_tokens for t in traces)
        total_c_tok = sum(t.total_completion_tokens for t in traces)
        model_name = args.model if args.backend != "mock" else "mock"
        summary = {
            "run_id": run_id,
            "mode": args.mode,
            "split": args.split,
            "tier": args.tier,
            "backend": args.backend,
            "model": model_name,
            "retriever": args.retriever,
            "reranker": args.reranker,
            "s1_backend": args.s1_backend,
            "num_queries": len(traces),
            "heuristic_substring_em": round(heuristic_em_hits / max(1, len(traces)), 4),
            "mean_search_calls": round(
                sum(t.tool_call_counts.get("search", 0) for t in traces) / max(1, len(traces)), 2
            ),
            "mean_dsl_programs": round(
                sum(t.tool_call_counts.get("dsl_program", 0) for t in traces) / max(1, len(traces)), 2
            ),
            "mean_turns": round(sum(len(t.turns) for t in traces) / max(1, len(traces)), 2),
            "total_prompt_tokens": total_p_tok,
            "total_completion_tokens": total_c_tok,
            "nominal_api_usd": round(estimate_cost_usd(model_name, total_p_tok, total_c_tok), 5)
            if args.backend != "mock"
            else 0.0,
            "actual_billed_usd": round(sum(t.total_estimated_usd for t in traces), 5),
            "total_estimated_usd": round(sum(t.total_estimated_usd for t in traces), 5),
            "latency_retrieval_ms": summarize_percentiles([t.total_latency.retrieval_ms for t in traces]),
            "latency_workspace_ms": summarize_percentiles([t.total_latency.workspace_ms for t in traces]),
            "latency_s1_gate_ms": summarize_percentiles([t.total_latency.s1_gate_ms for t in traces]),
            "latency_s2_llm_ms": summarize_percentiles([t.total_latency.s2_llm_ms for t in traces]),
            "s1_cascade_stats": {
                "tier0_skips": getattr(s1_scorer, "tier0_skips", 0),
                "tier1_calls": getattr(s1_scorer, "tier1_calls", 0),
            },
            "audit_summary": summarize_audit_records(audits),
            "note": "heuristic_substring_em is a fast proxy only; run judge_run.py or official BrowseComp-Plus Qwen3-32B Judge.",
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (run_dir / "audits.json").write_text(
            json.dumps([a.to_dict() for a in audits], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print("\n=== RUN SUMMARY ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
