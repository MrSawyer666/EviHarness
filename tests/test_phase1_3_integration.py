from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest

from evi_harness.cache import ToolCache
from evi_harness.config import BudgetGuardConfig, BudgetTierConfig
from evi_harness.control import (
    CalibratedBudgetRouter,
    CascadedCalibratedS1Scorer,
    HeuristicFeatureS1Scorer,
    LogprobCalibratedS1Scorer,
    apply_temperature_scaling,
)
from evi_harness.eval import (
    build_evidential_graph_and_audit,
    compute_calibration_metrics,
    fit_temperature,
    summarize_audit_records,
)
from evi_harness.harness import SearchHarness, parse_agent_json
from evi_harness.llm import BudgetGuardExceededError, MockLLMClient, OpenAICompatibleLLMClient, estimate_cost_usd
from evi_harness.retrieval import BaseRetriever, LexicalHybridReranker, RetrievalResult
from evi_harness.schemas import BenchmarkExample, Passage


class _RichStubRetriever(BaseRetriever):
    name = "rich_stub"

    def __init__(self) -> None:
        self._passages = [
            Passage(f"browsecomp_plus_90{i}_1", f"90{i}", f"Noise passage {i} from 2022.", 12.0 - i * 0.2, i, extracted_years=[2022])
            for i in range(1, 10)
        ] + [
            Passage(
                "browsecomp_plus_5412_1",
                "5412",
                "Queen Arwa University held a three-day solidarity event in 2002 and is in Sanaa.",
                7.5,
                10,
                extracted_years=[2002],
            ),
            Passage(
                "browsecomp_plus_9999_1",
                "9999",
                "Future 2026 article about Queen Arwa University.",
                14.0,
                11,
                extracted_years=[2026],
            ),
        ]

    def search(self, query: str, top_k: int = 50) -> RetrievalResult:
        ordered = sorted(self._passages, key=lambda p: p.score, reverse=True)
        return RetrievalResult(passages=ordered[:top_k], latency_ms=5.0, cache_hit=False)


def _tier() -> BudgetTierConfig:
    return BudgetTierConfig(
        name="balanced",
        max_turns=4,
        retrieve_k=50,
        context_k=5,
        s1_stop_threshold=0.80,
        s1_continue_threshold=0.30,
        require_all_subgoals_covered=True,
    )


def test_parse_agent_json_handles_fenced_and_raw() -> None:
    raw = '```json\n{"action": "search", "query": "hello"}\n```'
    assert parse_agent_json(raw)["query"] == "hello"
    assert parse_agent_json("plain text answer")["action"] == "answer"


def test_openai_compatible_client_blocks_without_opt_in_and_replays_cache(tmp_path: Path) -> None:
    with ToolCache(tmp_path / "llm.sqlite") as cache:
        client = OpenAICompatibleLLMClient(
            model="deepseek-v4-flash",
            api_key="dummy",
            guard=BudgetGuardConfig(allow_paid_remote_api=False, max_usd_per_run=0.0),
            cache=cache,
        )
        with pytest.raises(BudgetGuardExceededError):
            client.chat([{"role": "user", "content": "hi"}])

        # Pre-populate cache -> replay succeeds with zero cost even when remote is blocked!
        payload = {
            "model": "deepseek-v4-flash",
            "base_url": "https://api.deepseek.com",
            "messages": [{"role": "user", "content": "cached"}],
            "temperature": 0.0,
            "max_tokens": 512,
            "json_mode": False,
            "return_yes_no_prob": False,
        }
        cache.set("llm_chat", payload, {"content": "from-cache", "prompt_tokens": 5, "completion_tokens": 2, "model": "deepseek-v4-flash"})
        resp = client.chat([{"role": "user", "content": "cached"}])
        assert resp.cache_hit is True
        assert resp.content == "from-cache"
        assert resp.estimated_usd == 0.0
    assert estimate_cost_usd("deepseek-chat", 1_000_000, 1_000_000) == pytest.approx(0.70)


def test_search_harness_all_four_modes_and_audit() -> None:
    ex = BenchmarkExample(
        query_id="769",
        query="Which university held a 2002 three-day solidarity event?",
        answer="Queen Arwa University",
        evidence_docids=["5412"],
        gold_docids=["5412"],
    )
    ret = _RichStubRetriever()

    # Mode 1: B1 Query-only (fixed Top-5 misses rank-10 doc 5412!)
    llm_b1 = MockLLMClient(
        [
            json.dumps({"action": "search", "query": "university 2002 event"}),
            json.dumps({"action": "answer", "answer": "Unknown University", "citations": ["901"]}),
        ]
    )
    h_b1 = SearchHarness(retriever=ret, llm=llm_b1, mode="b1_query_only")
    t_b1 = h_b1.run_example(ex, run_id="t1", tier=_tier())
    assert "5412" not in t_b1.delivered_docids
    audit_b1 = build_evidential_graph_and_audit(t_b1, ex, is_correct=False, max_turns_allowed=4)
    assert audit_b1.failure_category == "premature_stop"

    # Mode 2: B2 Heuristic Stagnation stops after 2 zero-novelty turns
    llm_b2 = MockLLMClient([json.dumps({"action": "search", "query": "repeat query"})] * 5 + [json.dumps({"answer": "Wrong", "citations": []})])
    h_b2 = SearchHarness(retriever=ret, llm=llm_b2, mode="b2_heuristic_stop")
    t_b2 = h_b2.run_example(ex, run_id="t2", tier=_tier())
    assert len(t_b2.turns) == 3  # turn 1 novelty=1.0, turn 2 novelty=0.0, turn 3 novelty=0.0 -> stop

    # Mode 3: PSA Workspace pulls hidden doc 5412 out of Top-50 AND blocks 2026 future doc 9999 via cutoff_year=2024!
    llm_psa = MockLLMClient(
        [
            json.dumps(
                {
                    "action": "search",
                    "query": "university 2002 solidarity event",
                    "subgoals": [{"id": "sg1", "description": "2002 solidarity", "keywords": ["solidarity", "2002"]}],
                    "workspace_ops": {
                        "rerank_query": "Queen Arwa University 2002 solidarity event",
                        "focus_terms": ["solidarity"],
                    },
                }
            ),
            json.dumps({"action": "answer", "answer": "Queen Arwa University", "citations": ["5412"]}),
        ]
    )
    h_psa = SearchHarness(
        retriever=ret,
        llm=llm_psa,
        mode="psa_workspace",
        batch_rerank_scorer=LexicalHybridReranker().score_batch,
    )
    t_psa = h_psa.run_example(ex, run_id="t3", tier=_tier(), cutoff_year=2024)
    assert "5412" in t_psa.delivered_docids
    assert "9999" not in t_psa.delivered_docids  # Future 2026 doc filtered out!
    audit_psa = build_evidential_graph_and_audit(t_psa, ex, is_correct=True, max_turns_allowed=4)
    assert audit_psa.failure_category == "success_grounded"
    assert summarize_audit_records([audit_b1, audit_psa])["total_audited"] == 2

    # Mode 4: Full Calibrated EviHarness
    llm_full = MockLLMClient(
        [
            json.dumps(
                {
                    "action": "search",
                    "query": "university 2002 solidarity event",
                    "workspace_ops": {"rerank_query": "2002 solidarity event"},
                }
            ),
            json.dumps({"answer": "Queen Arwa University", "citations": ["5412"]}),
        ]
    )
    s1 = LogprobCalibratedS1Scorer(MockLLMClient(["YES"]), temperature=1.0)
    h_full = SearchHarness(
        retriever=ret,
        llm=llm_full,
        mode="evi_harness_full",
        batch_rerank_scorer=LexicalHybridReranker().score_batch,
        s1_scorer=s1,
    )
    t_full = h_full.run_example(ex, run_id="t4", tier=_tier(), cutoff_year=2024)
    assert t_full.tool_call_counts["s1_gate"] == 1
    assert t_full.turns[0].decision is not None
    assert t_full.turns[0].decision.action == "stop"
    assert t_full.final_answer == "Queen Arwa University"


def test_calibration_metrics_and_temperature_scaling() -> None:
    probs = [0.95, 0.90, 0.85, 0.20, 0.10, 0.05]
    labels = [1, 1, 1, 0, 0, 0]
    rep = compute_calibration_metrics(probs, labels, n_bins=5)
    assert rep.accuracy == 1.0
    assert rep.aurc == 0.0
    assert rep.ece < 0.20

    # Overconfident miscalibrated predictions should fit T > 1.0
    overconf = [0.99, 0.99, 0.99, 0.99, 0.01, 0.01]
    noisy_y = [1, 1, 0, 1, 0, 1]
    t_opt = fit_temperature(overconf, noisy_y)
    assert t_opt > 1.0
    assert apply_temperature_scaling(0.99, t_opt) < 0.99
    assert HeuristicFeatureS1Scorer().score_sufficiency("university", []) == 0.0


def test_cascaded_s1_short_circuit_and_stagnation_exit() -> None:
    tier1_mock = MockLLMClient(["YES"])
    tier1 = LogprobCalibratedS1Scorer(tier1_mock, temperature=1.0)
    cascaded = CascadedCalibratedS1Scorer(
        tier1, min_top1_score_to_verify=0.60, min_top3_mean_to_verify=0.50
    )

    weak_passages = [
        Passage("p1", "d1", "weak noise", 0.35, 1),
        Passage("p2", "d2", "more noise", 0.30, 2),
    ]
    p_weak = cascaded.score_sufficiency("who?", weak_passages)
    assert p_weak <= 0.30
    assert cascaded.tier0_skips == 1
    assert cascaded.tier1_calls == 0
    assert len(tier1_mock.call_history) == 0  # Zero Tier-1 LLM call!

    strong_passages = [Passage("p3", "d3", "exact answer", 0.78, 1)]
    p_strong = cascaded.score_sufficiency("who?", strong_passages)
    assert p_strong > 0.70
    assert cascaded.tier1_calls == 1
    assert len(tier1_mock.call_history) == 1

    # Dual-condition stagnation exit triggers on repeated low novelty + weak S1 after min_turn
    router = CalibratedBudgetRouter(
        cascaded, stagnation_min_novelty=0.15, stagnation_patience=2, min_turn_for_stagnation_stop=3
    )
    tcfg = _tier()
    d2 = router.decide(question="who?", turn_idx=2, tier=tcfg, delivered_passages=weak_passages, novelty_ratio=0.05, subgoal_coverage=1.0)
    assert d2.action == "continue"
    d3 = router.decide(question="who?", turn_idx=3, tier=tcfg, delivered_passages=weak_passages, novelty_ratio=0.02, subgoal_coverage=1.0)
    assert d3.action == "stop"
    assert "stagnation" in d3.reason.lower()

