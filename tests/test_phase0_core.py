from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence

import pytest

from evi_harness.cache import ToolCache
from evi_harness.config import BudgetGuardConfig, BudgetTierConfig, load_config
from evi_harness.control import CalibratedBudgetRouter, HeuristicStagnationController
from evi_harness.data import create_frozen_splits, normalize_doc_id
from evi_harness.eval import evaluate_delivery_gap, export_browsecomp_run, to_browsecomp_record
from evi_harness.llm import BaseLLMClient, BudgetGuardExceededError, LLMResponse, MockLLMClient
from evi_harness.retrieval import BaseRetriever, CachedRetriever, RetrievalResult, extract_years
from evi_harness.schemas import BenchmarkExample, Passage, RunTrace
from evi_harness.workspace import CandidateWorkspace, SubgoalSpec


class _StubRetriever(BaseRetriever):
    name = "stub"

    def __init__(self, passages: List[Passage]) -> None:
        self._passages = passages
        self.call_count = 0

    def search(self, query: str, top_k: int = 50) -> RetrievalResult:
        self.call_count += 1
        return RetrievalResult(passages=self._passages[:top_k], latency_ms=12.5, cache_hit=False)


class _StubS1Scorer:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def score_sufficiency(self, question: str, passages: Sequence[Passage]) -> float:
        return self.prob


class _DummyPaidClient(BaseLLMClient):
    def __init__(self, guard: BudgetGuardConfig) -> None:
        super().__init__(guard=guard, is_paid_remote=True)

    def chat(self, messages, *, temperature=0.0, max_tokens=512) -> LLMResponse:
        self._check_budget(0.05)
        self.spent_usd += 0.05
        return LLMResponse(content="paid-ok", estimated_usd=0.05)


def test_config_loads_and_defaults_to_zero_silent_spend() -> None:
    cfg = load_config()
    assert cfg.budget_guard.allow_paid_remote_api is False
    assert cfg.budget_guard.max_usd_per_run == 0.0
    assert set(cfg.budget_tiers.keys()) == {"fast", "balanced", "deep"}


def test_budget_guard_blocks_unauthorized_paid_call() -> None:
    client = _DummyPaidClient(BudgetGuardConfig(allow_paid_remote_api=False, max_usd_per_run=0.0))
    with pytest.raises(BudgetGuardExceededError):
        client.chat([{"role": "user", "content": "hi"}])

    capped = _DummyPaidClient(BudgetGuardConfig(allow_paid_remote_api=True, max_usd_per_run=0.06))
    assert capped.chat([{"role": "user", "content": "1"}]).content == "paid-ok"
    with pytest.raises(BudgetGuardExceededError):
        capped.chat([{"role": "user", "content": "2"}])


def test_mock_llm_client_is_zero_cost() -> None:
    client = MockLLMClient(["answer A"])
    resp = client.chat([{"role": "user", "content": "test"}])
    assert resp.content == "answer A"
    assert resp.estimated_usd == 0.0


def test_normalize_doc_id_and_extract_years() -> None:
    assert normalize_doc_id("browsecomp_plus_86190_12") == "86190"
    assert normalize_doc_id("41759") == "41759"
    assert extract_years("Founded in 2019, acquired in 2024 and updated 2026.") == [2019, 2024, 2026]


def test_sqlite_cache_deterministic_replay(tmp_path: Path) -> None:
    passages = [
        Passage(passage_id="p1", doc_id="d1", text="Munich battery 2023", score=10.0, rank=1),
        Passage(passage_id="p2", doc_id="d2", text="Sensor firm 2021", score=8.0, rank=2),
    ]
    stub = _StubRetriever(passages)
    with ToolCache(tmp_path / "cache.sqlite") as cache:
        cached = CachedRetriever(stub, cache)
        r1 = cached.search("battery munich", top_k=5)
        r2 = cached.search("battery munich", top_k=5)
        assert r1.cache_hit is False
        assert r2.cache_hit is True
        assert stub.call_count == 1
        assert [p.passage_id for p in r2.passages] == ["p1", "p2"]
        assert cache.stats.hits == 1
        assert cache.stats.misses == 1


def test_frozen_splits_are_disjoint_and_deterministic(tmp_path: Path) -> None:
    examples = [
        BenchmarkExample(
            query_id=str(i),
            query=f"q{i}",
            answer=f"a{i}",
            evidence_docids=[f"d{j}" for j in range((i % 8) + 1)],
            gold_docids=[f"d0"],
        )
        for i in range(40)
    ]
    s1 = create_frozen_splits(examples, tmp_path / "s1", seed=42, smoke_n=5, dev_n=15, eval_n=20)
    s2 = create_frozen_splits(examples, tmp_path / "s2", seed=42, smoke_n=5, dev_n=15, eval_n=20)
    assert s1 == s2
    assert set(s1["smoke10"]).issubset(set(s1["dev100"]))
    assert set(s1["dev100"]).isdisjoint(set(s1["eval200"]))


def test_workspace_five_primitives_drop_guard_and_temporal_cutoff() -> None:
    subgoals = [
        SubgoalSpec("sg1", "sensor acquisition", required_keywords=["sensor", "acquired"]),
        SubgoalSpec("sg2", "munich battery", required_keywords=["munich", "battery"]),
    ]
    ws = CandidateWorkspace(subgoals=subgoals, cutoff_year=2024, drop_rate_warn_threshold=0.75, recovery_top_n=1)
    raw_passages = [
        Passage("p1", "100", "Sensor startup acquired by EuroCorp in 2021.", 12.0, 1, extracted_years=[2021]),
        Passage("p2", "100", "Sensor startup acquired by EuroCorp in 2021.", 11.5, 2, extracted_years=[2021]),
        Passage("p3", "200", "Future 2026 press release about Munich battery lead investor.", 15.0, 3, extracted_years=[2026]),
        Passage("p4", "300", "In 2023 a Munich solid-state battery firm raised Series A.", 9.5, 4, extracted_years=[2023]),
    ]
    new_p, novelty, _ = ws.ingest(raw_passages)
    assert len(new_p) == 4
    assert novelty > 0.5
    assert ws.subgoal_coverage_ratio() == 1.0

    # Strict lexical filter triggers drop_guard, but must NOT recover 2026 temporal-violating passage p3!
    kept, op = ws.filter(must_include_all=["nonexistent_exact_phrase"])
    assert op.warning is not None
    assert "p3" not in [p.passage_id for p in kept]
    assert "p1" in op.recovered_top_dropped_ids

    # Dedupe collapses identical text p1/p2
    deduped, _ = ws.dedupe(raw_passages, jaccard_threshold=0.85, max_per_doc=2)
    assert len([p for p in deduped if p.doc_id == "100"]) == 1

    # Rerank + extract
    reranked, _ = ws.rerank("munich solid state battery series a", candidates=deduped, top_k=2)
    assert reranked[0].passage_id == "p4"
    extracted, _ = ws.extract(reranked, focus_terms=["battery"], max_chars_per_passage=40)
    assert len(extracted[0].text) <= 40


def test_b2_stagnation_and_calibrated_budget_router() -> None:
    tier = BudgetTierConfig(
        name="balanced",
        max_turns=6,
        retrieve_k=50,
        context_k=8,
        s1_stop_threshold=0.85,
        s1_continue_threshold=0.35,
        require_all_subgoals_covered=True,
    )
    b2 = HeuristicStagnationController(min_novelty=0.20, stagnation_patience=2)
    d1 = b2.decide(question="q", turn_idx=1, tier=tier, delivered_passages=[], novelty_ratio=0.10, subgoal_coverage=1.0)
    d2 = b2.decide(question="q", turn_idx=2, tier=tier, delivered_passages=[], novelty_ratio=0.05, subgoal_coverage=1.0)
    assert d1.action == "continue"
    assert d2.action == "stop"

    # High S1 confidence blocked when subgoal_coverage < 1.0
    router_high = CalibratedBudgetRouter(_StubS1Scorer(0.92))
    blocked = router_high.decide(question="q", turn_idx=2, tier=tier, delivered_passages=[], novelty_ratio=0.5, subgoal_coverage=0.5)
    assert blocked.action == "continue"
    allowed = router_high.decide(question="q", turn_idx=2, tier=tier, delivered_passages=[], novelty_ratio=0.5, subgoal_coverage=1.0)
    assert allowed.action == "stop"

    # Gray zone escalates to S2
    router_gray = CalibratedBudgetRouter(_StubS1Scorer(0.60))
    gray = router_gray.decide(question="q", turn_idx=2, tier=tier, delivered_passages=[], novelty_ratio=0.5, subgoal_coverage=1.0)
    assert gray.action == "escalate_s2"
    assert gray.escalated_to_s2 is True


def test_browsecomp_official_export_and_delivery_gap(tmp_path: Path) -> None:
    trace = RunTrace(
        run_id="r1",
        query_id="769",
        query="test q",
        tier="balanced",
        policy_name="test",
        final_answer="Queen Arwa University",
        tool_call_counts={"search": 2},
        retrieved_docids=["5412", "82002", "5412"],
    )
    rec = to_browsecomp_record(trace)
    assert rec["query_id"] == "769"
    assert rec["retrieved_docids"] == ["5412", "82002"]
    assert rec["result"][0]["type"] == "output_text"
    paths = export_browsecomp_run([trace], tmp_path / "runs")
    assert len(paths) == 1
    assert json.loads(paths[0].read_text(encoding="utf-8"))["status"] == "completed"

    # Delivery gap: doc "ev2" sits at rank 8 (missed by top-5, present in top-10/50)
    passages = [
        Passage(f"p{i}", "ev1" if i == 1 else ("ev2" if i == 8 else f"neg{i}"), "txt", 10.0 - i * 0.1, i)
        for i in range(1, 15)
    ]
    ex = BenchmarkExample("q1", "query", "ans", evidence_docids=["ev1", "ev2"], gold_docids=["ev1"])
    summary = evaluate_delivery_gap([ex], _StubRetriever(passages), split_name="unit", k_values=(5, 10, 50))
    assert summary.mean_evidence_recall_at_k[5] == 0.5
    assert summary.mean_evidence_recall_at_k[10] == 1.0
    assert summary.evidence_delivery_gap_rate_top50 == 0.5
    assert summary.queries_with_gap_5_to_50 == 1
