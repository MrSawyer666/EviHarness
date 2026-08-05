from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pytest

from evi_harness.config import BudgetTierConfig
from evi_harness.control import HeuristicFeatureS1Scorer
from evi_harness.harness import SearchHarness
from evi_harness.llm import MockLLMClient
from evi_harness.retrieval import BaseRetriever, LexicalHybridReranker, RetrievalResult
from evi_harness.retrieval.reranker import _SQLiteVectorStore
from evi_harness.schemas import BenchmarkExample, Passage
from evi_harness.workspace import (
    CandidateWorkspace,
    DSLExecutionError,
    DSLSecurityError,
    WorkspaceDSLExecutor,
)


class _MultiHopStubRetriever(BaseRetriever):
    name = "multihop_stub"

    def __init__(self) -> None:
        self._docs = {
            "sensor": [
                Passage("p_s1", "doc_bridge", "SensorCo was acquired by EuroGroup in 2021; CTO left for Munich.", 11.0, 1, extracted_years=[2021]),
                Passage("p_s2", "doc_noise1", "Generic sensor calibration manual 2020.", 12.0, 2, extracted_years=[2020]),
                Passage("p_s3", "doc_future", "2026 forecast on sensor market.", 15.0, 3, extracted_years=[2026]),
            ],
            "battery": [
                Passage("p_b1", "doc_bridge", "Munich solid-state battery startup founded by former SensorCo CTO; led by AlphaVentures.", 10.5, 1, extracted_years=[2023]),
                Passage("p_b2", "doc_noise2", "Berlin battery conference schedule 2022.", 13.0, 2, extracted_years=[2022]),
            ],
        }

    def search(self, query: str, top_k: int = 50) -> RetrievalResult:
        q = query.lower()
        if "battery" in q or "munich" in q:
            return RetrievalResult(passages=self._docs["battery"][:top_k], latency_ms=3.0, cache_hit=False)
        return RetrievalResult(passages=self._docs["sensor"][:top_k], latency_ms=3.0, cache_hit=False)


def test_dsl_multi_hop_composable_algebra_and_cross_turn_persistence() -> None:
    ws = CandidateWorkspace(cutoff_year=2024)
    exe = WorkspaceDSLExecutor(
        workspace=ws,
        retriever=_MultiHopStubRetriever(),
        batch_rerank_scorer=LexicalHybridReranker().score_batch,
    )

    # Turn 1: retrieve two branches, filter cutoff, intersect on shared parent doc (`doc_bridge`)!
    prog1 = """
a = retrieve('sensor acquired 2021', k=10)
b = retrieve('munich battery startup', k=10)
a_clean = filter(a, max_year=2024)
bridge = a_clean & b
top = rerank(bridge, 'Munich battery lead investor', k=5)
deliver(extract(top, focus=['AlphaVentures'], max_chars=500), k=4)
""".strip()
    r1 = exe.execute(prog1)
    assert r1.ok is True, r1.error
    assert len(r1.queries_issued) == 2
    assert len(r1.line_traces) == 6
    # Future 2026 doc filtered out; doc_bridge preserved via `&` doc-bridged intersection!
    assert {p.doc_id for p in r1.delivered} == {"doc_bridge"}
    assert "doc_future" not in {p.doc_id for p in r1.delivered}
    assert r1.variable_summary["bridge"] == 2

    # Turn 2: reference Turn-1 variable `bridge` + inspect full document + union with unseen!
    prog2 = """
full = inspect('doc_bridge', max_chars=2000)
rest = group_by_doc(unseen, max_per_doc=1)
deliver(full | rest, k=4)
""".strip()
    r2 = exe.execute(prog2)
    assert r2.ok is True, r2.error
    assert r2.queries_issued == []  # Zero new retrieval calls!
    assert r2.delivered[0].doc_id == "doc_bridge"
    assert r2.delivered[0].metadata.get("inspected") is True


@pytest.mark.parametrize(
    "malicious_code",
    [
        "import os\nos.system('id')",
        "x = __import__('os')",
        "x = ().__class__.__base__.__subclasses__()",
        "x = open('/etc/passwd')",
        "for i in range(10):\n    x = pool",
        "while True:\n    x = pool",
        "f = lambda x: x",
        "pool = []",
        "x = pool.append(1)",
        "\n".join(f"v{i} = pool" for i in range(12)),  # exceeds max_statements=10
    ],
)
def test_dsl_security_sandbox_blocks_all_escape_attempts(malicious_code: str) -> None:
    ws = CandidateWorkspace()
    exe = WorkspaceDSLExecutor(workspace=ws, retriever=_MultiHopStubRetriever())
    with pytest.raises((DSLSecurityError, DSLExecutionError)):
        exe.validate_ast(malicious_code)
    # Also verify execute() fails gracefully without raising uncaught exceptions
    res = exe.execute(malicious_code)
    assert res.ok is False
    assert res.error is not None


def test_harness_evi_harness_dsl_mode_end_to_end() -> None:
    ex = BenchmarkExample(
        query_id="mh1",
        query="Who led the Munich battery startup founded by SensorCo's former CTO?",
        answer="AlphaVentures",
        evidence_docids=["doc_bridge"],
        gold_docids=["doc_bridge"],
    )
    llm = MockLLMClient(
        [
            json.dumps(
                {
                    "action": "program",
                    "subgoals": [{"id": "sg1", "description": "lead investor", "keywords": ["AlphaVentures"]}],
                    "code": "a = retrieve('sensor')\nb = retrieve('munich battery')\ndeliver(a & b, k=4)",
                }
            ),
            json.dumps({"action": "answer", "answer": "AlphaVentures", "citations": ["doc_bridge"]}),
        ]
    )
    tier = BudgetTierConfig("balanced", 4, 20, 4, 0.90, 0.30, True)
    h = SearchHarness(
        retriever=_MultiHopStubRetriever(),
        llm=llm,
        mode="evi_harness_dsl",
        batch_rerank_scorer=LexicalHybridReranker().score_batch,
        s1_scorer=HeuristicFeatureS1Scorer(),
    )
    tr = h.run_example(ex, run_id="dsl_unit", tier=tier, cutoff_year=2024)
    assert tr.final_answer == "AlphaVentures"
    assert tr.tool_call_counts["dsl_program"] == 1
    assert tr.tool_call_counts["search"] == 2
    assert tr.turns[0].dsl_code is not None
    assert len(tr.turns[0].dsl_line_traces) == 3
    assert "doc_bridge" in tr.delivered_docids


def test_sqlite_fp16_vector_store_roundtrip(tmp_path: Path) -> None:
    store = _SQLiteVectorStore(tmp_path / "emb.sqlite")
    vec = np.linspace(-1.0, 1.0, 1024, dtype=np.float32)
    vec = vec / np.linalg.norm(vec)
    store.put_many({"k1": vec})
    loaded = store.get_many(["k1", "missing"])
    assert "k1" in loaded and "missing" not in loaded
    assert store.hits == 1 and store.misses == 1
    assert np.allclose(loaded["k1"], vec, atol=1e-3)
    store.close()


def test_bug_b_workspace_only_turns_never_trigger_retrieval_stagnation() -> None:
    from evi_harness.control import CalibratedBudgetRouter

    class _LowScorer:
        def score_sufficiency(self, question, passages):
            return 0.10

    router = CalibratedBudgetRouter(
        _LowScorer(),
        stagnation_min_novelty=0.15,
        stagnation_patience=2,
        min_turn_for_stagnation_stop=3,
    )
    tier = BudgetTierConfig("balanced", 6, 50, 8, 0.85, 0.35, True)
    # 3 consecutive workspace_only turns (did_search=False, novelty=0.0) must NEVER stop!
    for t in (2, 3, 4):
        dec = router.decide(
            question="q",
            turn_idx=t,
            tier=tier,
            delivered_passages=[],
            novelty_ratio=0.0,
            subgoal_coverage=1.0,
            did_search=False,
        )
        assert dec.action == "continue"

    # Now 2 real search turns with low novelty trigger calibrated stagnation exit
    d4 = router.decide(question="q", turn_idx=4, tier=tier, delivered_passages=[], novelty_ratio=0.05, subgoal_coverage=1.0, did_search=True)
    assert d4.action == "continue"
    d5 = router.decide(question="q", turn_idx=5, tier=tier, delivered_passages=[], novelty_ratio=0.02, subgoal_coverage=1.0, did_search=True)
    assert d5.action == "stop"
    assert "stagnation" in d5.reason.lower()


def test_bug_c_deliver_pins_bm25_anchors_without_violating_cutoff() -> None:
    ws = CandidateWorkspace(cutoff_year=2024)
    passages = [
        Passage("p_bm25_top", "d_exact", "Exact BM25 anchor 2022", 25.0, 1, extracted_years=[2022]),
        Passage("p_future", "d_fut", "Future 2026 leak", 30.0, 2, extracted_years=[2026]),
    ] + [
        Passage(f"p_sem_{i}", f"d_sem_{i}", f"Semantic doc {i} 2021", 8.0 - i * 0.1, i + 2, extracted_years=[2021])
        for i in range(1, 8)
    ]
    ws.ingest(passages)
    exe = WorkspaceDSLExecutor(
        workspace=ws,
        retriever=_MultiHopStubRetriever(),
        # Adversarial reranker puts BM25 top hit dead last!
        batch_rerank_scorer=lambda q, ps: [0.01 if p.passage_id == "p_bm25_top" else 0.90 for p in ps],
    )
    res = exe.execute("c = filter(pool, max_year=2024)\ntop = rerank(c, 'query', k=8)\ndeliver(top, k=4)")
    assert res.ok is True
    delivered_ids = [p.passage_id for p in res.delivered]
    assert "p_bm25_top" in delivered_ids  # Pinned despite low rerank score!
    assert "p_future" not in delivered_ids  # Temporal cutoff strictly preserved!

