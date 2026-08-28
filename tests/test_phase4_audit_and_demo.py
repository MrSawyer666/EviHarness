from __future__ import annotations

from evi_harness.eval import (
    audit_claims_against_passages,
    build_evidential_graph_and_audit,
    decompose_claims,
    summarize_audit_records,
)
from evi_harness.eval.dag_svg import render_evidential_dag_svg
from evi_harness.schemas import BenchmarkExample, ControlDecision, RunTrace, TurnTrace


def test_decompose_claims_handles_short_entity_and_multi_sentence():
    assert decompose_claims('"heroes"') == ['"heroes"']
    multi = "1. Tebello Snowy Moshoeshoe worked in Lesotho [doc=101]. He later directed the museum in 2014."
    parts = decompose_claims(multi)
    assert len(parts) == 2
    assert "Tebello Snowy Moshoeshoe" in parts[0]
    assert "2014" in parts[1]


def test_claim_grounding_detects_supported_cited_uncited_and_unsupported():
    docs = {
        "101": "Marie Curie won the Nobel Prize in Physics in 1903 alongside Pierre Curie.",
        "202": "She later won the Nobel Prize in Chemistry in 1911 for discovering polonium and radium.",
    }
    answer = (
        "Marie Curie won the Nobel Prize in Physics in 1903. "
        "She also won the Chemistry Nobel in 1911. "
        "She founded Mars Orbital Academy in 2049."
    )
    claims = audit_claims_against_passages(answer, docs, citations=["101"])
    assert len(claims) == 3
    assert claims[0].status == "supported_cited"
    assert claims[0].supported is True
    assert "101" in claims[0].supporting_doc_ids

    assert claims[1].status == "supported_uncited"
    assert claims[1].supported is True
    assert "202" in claims[1].supporting_doc_ids

    assert claims[2].status == "unsupported_parametric"
    assert claims[2].supported is False
    assert "2049" in claims[2].missing_tokens


def test_build_evidential_graph_includes_claim_nodes_and_renders_valid_svg():
    ex = BenchmarkExample(
        query_id="q99",
        query="Who discovered radium in 1898?",
        answer="Marie Curie",
        evidence_docids=["101"],
        gold_docids=["101"],
    )
    trace = RunTrace(
        run_id="test_run",
        query_id="q99",
        query=ex.query,
        tier="balanced",
        policy_name="evi_harness_dsl",
        final_answer="Marie Curie discovered radium in 1898.",
        citations=["101"],
        turns=[
            TurnTrace(
                turn_idx=1,
                query_issued="radium 1898 discoverer",
                cache_hit=False,
                retrieved_passage_ids=["browsecomp_plus_101_1", "browsecomp_plus_202_1"],
                retrieved_doc_ids=["101", "202"],
                delivered_passage_ids=["browsecomp_plus_101_1"],
                decision=ControlDecision(action="stop", reason="high conf", s1_confidence=0.91),
            )
        ],
        retrieved_docids=["101", "202"],
        delivered_docids=["101"],
    )
    rec = build_evidential_graph_and_audit(
        trace,
        ex,
        is_correct=True,
        max_turns_allowed=6,
        delivered_doc_texts={"101": "In 1898, Marie Curie and Pierre Curie discovered radium."},
    )
    assert rec.failure_category == "success_grounded"
    assert rec.claim_support_rate == 1.0
    assert rec.citation_alignment_rate == 1.0
    assert any(n.node_type == "claim" for n in rec.nodes)
    assert any(e.edge_type == "supports_claim" for e in rec.edges)

    summary = summarize_audit_records([rec])
    assert summary["claim_grounding_summary"]["claim_support_rate_micro"] == 1.0

    svg = render_evidential_dag_svg(rec.to_dict())
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "Marie Curie" in svg
