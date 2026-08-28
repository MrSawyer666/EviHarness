#!/usr/bin/env python3
"""Interactive EviHarness Inspector, Visual DAG & Live Sandbox UI (Streamlit).

Run (when streamlit is installed):
    PYTHONPATH=src streamlit run scripts/demo_app.py

For zero-dependency instant browser viewing without installing Streamlit, run:
    PYTHONPATH=src python scripts/export_interactive_dashboard.py
and open `artifacts/phase4/evi_harness_dashboard.html` in Chrome!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from evi_harness.cache import ToolCache
from evi_harness.config import PROJECT_ROOT, load_config
from evi_harness.control import HeuristicFeatureS1Scorer, TabularCalibratedS1Scorer
from evi_harness.data import load_browsecomp_examples, load_split_query_ids
from evi_harness.eval import build_evidential_graph_and_audit
from evi_harness.eval.dag_svg import render_evidential_dag_svg
from evi_harness.harness import SearchHarness
from evi_harness.llm import MockLLMClient
from evi_harness.retrieval import (
    CachedRetriever,
    HybridRRFRetriever,
    LexicalHybridReranker,
    PyseriniPassageBM25Retriever,
    Qwen3DenseRetriever,
)

RUNS_DIR = PROJECT_ROOT / "artifacts" / "runs"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    st.set_page_config(page_title="EviHarness Inspector & DAG Workbench", layout="wide")
    st.title("EviHarness: Evidence-Workspace & Calibrated-Control Workbench")
    st.caption(
        "Anchors: BrowseComp-Plus + Programmatic Search Agents (AST DSL) + SearchJev Calibrated S1/S2 + SearchAtlas Claim-Level Audit"
    )

    tab_pareto, tab_dag, tab_claims, tab_live = st.tabs(
        [
            "1. Cross-Run Pareto & Buckets",
            "2. Visual Evidential DAG & DSL",
            "3. Claim-Level Grounding Audit",
            "4. Live Zero-Cost Sandbox",
        ]
    )

    run_dirs = (
        sorted(
            [d for d in RUNS_DIR.iterdir() if d.is_dir() and (d / "summary.json").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if RUNS_DIR.exists()
        else []
    )

    with tab_pareto:
        st.subheader("dev100 Quality-Cost-Latency Pareto Overview")
        rows = []
        for rd in run_dirs:
            s = _load_json(rd / "summary.json")
            jp = rd / "judged_report.json"
            j_sum = _load_json(jp)["summary"] if jp.exists() else {}
            rows.append(
                {
                    "run_id": rd.name,
                    "mode": s.get("mode"),
                    "tier": s.get("tier"),
                    "n": s.get("num_queries"),
                    "judge_acc": j_sum.get("judge_accuracy"),
                    "ev_delivered": j_sum.get("any_ev_delivered_rate"),
                    "mean_searches": s.get("mean_search_calls"),
                    "mean_turns": s.get("mean_turns"),
                    "nominal_usd": s.get("nominal_api_usd", s.get("total_estimated_usd")),
                }
            )
        if rows:
            st.dataframe(rows, use_container_width=True)
        svg_path = PROJECT_ROOT / "artifacts" / "phase3" / "v2" / "dev100_pareto.svg"
        if svg_path.exists():
            st.markdown(svg_path.read_text(encoding="utf-8"), unsafe_allow_html=True)

    with tab_dag:
        if not run_dirs:
            st.info("No runs found under artifacts/runs/.")
        else:
            selected_name = st.selectbox("Select Run", [d.name for d in run_dirs], key="dag_run")
            run_dir = RUNS_DIR / selected_name
            summary = _load_json(run_dir / "summary.json")
            traces = _load_jsonl(run_dir / "traces.jsonl") if (run_dir / "traces.jsonl").exists() else []
            claim_path = run_dir / "claim_audits.json"
            audits = (
                _load_json(claim_path)
                if claim_path.exists()
                else (_load_json(run_dir / "audits.json") if (run_dir / "audits.json").exists() else [])
            )
            audit_by_qid = {str(a["query_id"]): a for a in audits}

            cats = sorted({a.get("failure_category", "unknown") for a in audits})
            cat_filter = st.selectbox("Filter Failure Category", ["ALL"] + cats)
            filtered_qids = [
                str(t["query_id"])
                for t in traces
                if cat_filter == "ALL"
                or audit_by_qid.get(str(t["query_id"]), {}).get("failure_category") == cat_filter
            ]
            if not filtered_qids:
                st.warning("No queries match this filter.")
            else:
                chosen_qid = st.selectbox("Inspect Query ID", filtered_qids)
                trace = next(t for t in traces if str(t["query_id"]) == chosen_qid)
                audit = audit_by_qid.get(chosen_qid)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Failure Category", audit["failure_category"] if audit else "N/A")
                c2.metric(
                    "Evidence Delivered",
                    f"{audit['evidence_delivered_count']}/{audit['evidence_total_count']}" if audit else "N/A",
                )
                c3.metric(
                    "Claim Support",
                    f"{audit['claim_support_rate']*100:.0f}%"
                    if audit and audit.get("claim_support_rate") is not None
                    else "N/A",
                )
                c4.metric("Turns / Searches", f"{len(trace.get('turns', []))} / {trace.get('tool_call_counts', {}).get('search', 0)}")

                st.markdown(f"**Question:** {trace['query']}")
                st.markdown(f"**Final Answer:** `{trace['final_answer']}` | **Citations:** `{trace.get('citations', [])}`")

                if audit:
                    st.subheader("Evidential Query Graph (Layered SVG DAG)")
                    st.markdown(render_evidential_dag_svg(audit), unsafe_allow_html=True)

                    if audit.get("claims"):
                        st.subheader("Atomic Claim Grounding Breakdown")
                        st.dataframe(audit["claims"], use_container_width=True)

                for turn in trace.get("turns", []):
                    with st.expander(
                        f"Turn {turn['turn_idx']} | Query: {turn['query_issued'] or '[Final Answer]'} | Cache={turn['cache_hit']}",
                        expanded=False,
                    ):
                        if turn.get("dsl_code"):
                            st.code(turn["dsl_code"], language="python")
                            if turn.get("dsl_line_traces"):
                                st.dataframe(turn["dsl_line_traces"], use_container_width=True)
                        if turn.get("decision"):
                            st.json(turn["decision"])
                        st.write("Latency (ms):", turn.get("latency"))

    with tab_claims:
        claim_sum_path = PROJECT_ROOT / "artifacts" / "phase4" / "dev100_claim_audit_summary.json"
        if claim_sum_path.exists():
            st.subheader("Cross-Run Claim-Level Grounding Summary")
            st.json(_load_json(claim_sum_path))
        else:
            st.info("Run `PYTHONPATH=src python scripts/phase4_claim_audit.py` first.")

    with tab_live:
        st.subheader("Live Zero-API-Cost Sandbox (BM25 / Hybrid RRF + WorkspaceDSL + Calibrated S1)")
        cfg = load_config()
        qids = load_split_query_ids(cfg.splits_dir, "smoke10")
        ex_map = {ex.query_id: ex for ex in load_browsecomp_examples(cfg.decrypted_dataset, allowed_query_ids=set(qids))}
        sel_q = st.selectbox("Select smoke10 benchmark query", qids)
        ret_choice = st.radio("Retriever", ["bm25", "hybrid_rrf"], horizontal=True)
        if st.button("Run Zero-Cost Sandbox Trace"):
            ex = ex_map[sel_q]
            with ToolCache(cfg.cache_db_path) as cache:
                bm25 = CachedRetriever(PyseriniPassageBM25Retriever(cfg.passage_bm25_index), cache)
                if ret_choice == "hybrid_rrf":
                    dense = CachedRetriever(
                        Qwen3DenseRetriever(
                            cfg.dense_index_dir,
                            model_path=cfg.data_root / "models" / "Qwen3-Embedding-0.6B",
                            doc_bm25_index=cfg.doc_bm25_index,
                        ),
                        cache,
                    )
                    retriever = HybridRRFRetriever(bm25, dense)
                else:
                    retriever = bm25
                tab_path = PROJECT_ROOT / "artifacts" / "models" / "s1_tabular_calibrator.json"
                s1 = TabularCalibratedS1Scorer(tab_path) if tab_path.exists() else HeuristicFeatureS1Scorer()
                q_short = " ".join(ex.query.split()[:10]).replace("'", "")
                mock_llm = MockLLMClient(
                    [
                        json.dumps({"action": "program", "code": f"h = retrieve('{q_short}')\ndeliver(rerank(dedupe(h), '{q_short}'), k=5)"}),
                        json.dumps({"action": "answer", "answer": ex.answer, "citations": ex.evidence_docids[:1]}),
                    ]
                )
                harness = SearchHarness(
                    retriever=retriever,
                    llm=mock_llm,
                    mode="evi_harness_dsl",
                    batch_rerank_scorer=LexicalHybridReranker().score_batch,
                    s1_scorer=s1,
                )
                tr = harness.run_example(ex, run_id="live_sandbox", tier=cfg.get_tier("balanced"))
                aud = build_evidential_graph_and_audit(tr, ex, is_correct=True, max_turns_allowed=6)
                st.success(f"Completed in {tr.total_latency.total_ms:.1f} ms | Evidence delivered: {aud.evidence_delivered_count}/{aud.evidence_total_count}")
                st.markdown(render_evidential_dag_svg(aud.to_dict()), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
