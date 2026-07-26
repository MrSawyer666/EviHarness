from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import sys
import numpy as np

from evi_harness.config import load_config
from evi_harness.control import (
    TabularCalibratedS1Scorer,
    extract_turn_s1_features,
    format_s1_option_prompt,
)
from evi_harness.retrieval import (
    BaseRetriever,
    CrossEncoderReranker,
    HybridRRFRetriever,
    Qwen3DenseRetriever,
    RetrievalResult,
    extract_best_passage_window,
)
from evi_harness.schemas import Passage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from judge_qwen3_32b import compute_cohens_kappa, parse_official_judge_output  # noqa: E402
from train_s1_calibrator import (  # noqa: E402
    make_grouped_train_val_indices,
    run_lora_s1_training,
    run_tabular_cv_and_export,
)


class _StaticRetriever(BaseRetriever):
    def __init__(self, name: str, passages: list[Passage]) -> None:
        self.name = name
        self._passages = passages

    def search(self, query: str, top_k: int = 50) -> RetrievalResult:
        return RetrievalResult(passages=self._passages[:top_k], latency_ms=0.5, cache_hit=False)


def test_extract_best_passage_window_preserves_header_and_hits_query():
    header = "---\ntitle: Lunar Mission Report\ndate: 2019-07-20\n---\n"
    filler = "unrelated boilerplate sentence. " * 120
    needle = "The target spacecraft Chandrayaan-2 launched in July 2019 from Sriharikota. "
    doc = header + filler + needle + filler
    win = extract_best_passage_window(doc, "Chandrayaan-2 Sriharikota launch", max_chars=900, stride=250)
    assert "title: Lunar Mission Report" in win
    assert "Chandrayaan-2" in win
    assert len(win) <= 950


def test_qwen3_dense_and_hybrid_rrf_fusion(tmp_path: Path):
    # Create two tiny mock dense shards matching official BrowseComp-Plus format (ndarray, list[doc_id])
    vecs1 = np.array([[1.0, 0.0, 0.0], [0.2, 0.98, 0.0]], dtype=np.float32)
    vecs2 = np.array([[0.8, 0.6, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    with (tmp_path / "corpus.shard1_of_2.pkl").open("wb") as f:
        pickle.dump((vecs1, ["101", "102"]), f)
    with (tmp_path / "corpus.shard2_of_2.pkl").open("wb") as f:
        pickle.dump((vecs2, ["103", "104"]), f)

    docs = {
        "101": "Doc 101 exact semantic match about quantum optics in 2021.",
        "102": "Doc 102 unrelated gardening notes.",
        "103": "Doc 103 partial hybrid match about optics.",
        "104": "Doc 104 unrelated sports.",
    }
    dense = Qwen3DenseRetriever(
        tmp_path,
        doc_text_lookup=lambda did: docs.get(did, ""),
        query_encoder=lambda q: np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    assert dense.corpus_size == 4
    dres = dense.search("quantum optics", top_k=3)
    assert [p.doc_id for p in dres.passages] == ["101", "103", "102"]
    assert dres.passages[0].extracted_years == [2021]

    # BM25 ranks 103 first, 102 second, misses 101; Hybrid RRF should promote dual-hit 103 #1 and inject dense-only 101!
    bm25_hits = [
        Passage(passage_id="browsecomp_plus_103_2", doc_id="103", text="BM25 chunk of 103", score=15.0, rank=1),
        Passage(passage_id="browsecomp_plus_102_1", doc_id="102", text="BM25 chunk of 102", score=10.0, rank=2),
    ]
    hybrid = HybridRRFRetriever(_StaticRetriever("bm25", bm25_hits), dense, rrf_k=60.0)
    hres = hybrid.search("quantum optics", top_k=3)
    assert hres.passages[0].doc_id == "103"
    assert hres.passages[0].passage_id == "browsecomp_plus_103_2"  # preserves granular BM25 chunk on overlap
    assert "101" in [p.doc_id for p in hres.passages]  # injects dense-only semantic hit


def test_cross_encoder_reranker_scoring_and_sqlite_cache(tmp_path: Path):
    calls = {"count": 0}

    def fake_scorer(q: str, texts):
        calls["count"] += len(texts)
        return [0.95 if "gold_signal" in t else 0.08 for t in texts]

    cache_db = tmp_path / "ce_cache.sqlite"
    reranker = CrossEncoderReranker(
        model_name_or_path="BAAI/bge-reranker-v2-m3",
        score_cache_db=cache_db,
        custom_pair_scorer=fake_scorer,
        ce_weight=0.80,
    )
    assert reranker.arch == "seq_cls"
    assert CrossEncoderReranker._resolve_arch("auto", "Qwen/Qwen3-Reranker-4B") == "qwen3_yesno"

    passages = [
        Passage(passage_id="p1", doc_id="1", text="distractor text", score=20.0, rank=1),
        Passage(passage_id="p2", doc_id="2", text="contains gold_signal answer", score=5.0, rank=2),
    ]
    s1 = reranker.score_batch("who won?", passages)
    assert s1[1] > s1[0]
    assert calls["count"] == 2

    # Second call with same query & passages must hit SQLite cache (zero new model calls!)
    s2 = reranker.score_batch("who won?", passages)
    assert s2 == s1
    assert calls["count"] == 2
    reranker.close()


def test_grouped_split_zero_query_leakage_and_tabular_s1_roundtrip(tmp_path: Path):
    rows = []
    hydrated = []
    for q_idx in range(12):
        qid = f"q{q_idx}"
        is_pos_q = 1 if q_idx % 2 == 0 else 0
        for t in (1, 2):
            label = 1 if (is_pos_q and t == 2) else 0
            q_txt = "Which Nobel physicist discovered AlphaParticle in 1922?"
            p_txt = (
                "AlphaParticle was discovered in 1922 by Nobel physicist ExampleName."
                if label == 1
                else "Unrelated article about cooking recipes."
            )
            ps = [Passage(passage_id=f"{qid}_p{t}", doc_id=f"d{q_idx}", text=p_txt, score=0.88 if label else 0.25, rank=1)]
            rows.append(
                {
                    "query_id": qid,
                    "turn_idx": t,
                    "question": q_txt,
                    "delivered_passage_ids": [f"{qid}_p{t}"],
                    "s1_api_confidence": 0.85 if label else 0.15,
                    "label_sufficient": label,
                }
            )
            hydrated.append(ps)

    tr_idx, va_idx = make_grouped_train_val_indices(rows, val_ratio=0.25, seed=42)
    tr_qids = {rows[i]["query_id"] for i in tr_idx}
    va_qids = {rows[i]["query_id"] for i in va_idx}
    assert tr_qids.isdisjoint(va_qids)
    assert len(tr_qids) + len(va_qids) == 12

    model_path = tmp_path / "s1_tab.json"
    rep_path = tmp_path / "s1_rep.json"
    report = run_tabular_cv_and_export(
        rows, hydrated, out_model_path=model_path, out_report_path=rep_path, n_splits=3
    )
    assert model_path.exists() and rep_path.exists()
    assert report["models"]["tabular_logreg_calibrated_oof"]["auroc"] > 0.85

    # Load deployable stdlib TabularCalibratedS1Scorer and verify positive > negative
    scorer = TabularCalibratedS1Scorer(model_path)
    p_pos = scorer.score_sufficiency(rows[1]["question"], hydrated[1])
    p_neg = scorer.score_sufficiency(rows[2]["question"], hydrated[2])
    assert 0.0 <= p_neg < p_pos <= 1.0

    # Also verify LoRA dry-run prompt generation works cleanly without CUDA
    dry = run_lora_s1_training(
        rows, hydrated, base_model="Qwen/Qwen3-1.7B", out_dir=tmp_path / "lora", dry_run=True
    )
    assert dry["status"] == "dry_run_ok"
    assert len(dry["sample_prompt_messages"]) == 2
    assert len(extract_turn_s1_features(rows[0]["question"], hydrated[0])) == 11
    assert len(format_s1_option_prompt(rows[0]["question"], hydrated[0])) == 2


def test_official_qwen3_32b_judge_parser_and_kappa():
    raw_yes = (
        "<think>Let me verify whether Marie Curie matches.</think>\n"
        "extracted_final_answer: Marie Curie\n"
        "reasoning: Matches the ground truth entity exactly.\n"
        "correct: yes\n"
        "confidence: 95%"
    )
    p_yes = parse_official_judge_output(raw_yes)
    assert p_yes["correct"] is True
    assert p_yes["parse_matched"] is True
    assert p_yes["extracted_final_answer"] == "Marie Curie"

    raw_no = "extracted_final_answer: Pierre Curie\nreasoning: Different person.\ncorrect: **no**\nconfidence: 100%"
    p_no = parse_official_judge_output(raw_no)
    assert p_no["correct"] is False
    assert p_no["parse_matched"] is True

    kap = compute_cohens_kappa([True, True, False, False], [True, True, False, True])
    assert kap["agreement_rate"] == 0.75
    assert kap["cohens_kappa"] == 0.5


def test_config_env_rerooting_for_h200_portability(monkeypatch, tmp_path: Path):
    fake_root = tmp_path / "h200_data"
    monkeypatch.setenv("EVI_DATA_ROOT", str(fake_root))
    cfg = load_config()
    assert cfg.data_root == fake_root
    assert cfg.decrypted_dataset == fake_root / "data" / "browsecomp_plus_decrypted.jsonl"
    assert cfg.passage_bm25_index == fake_root / "indexes" / "index.bm25.passage"
    assert cfg.doc_bm25_index == fake_root / "indexes" / "bm25"
    assert cfg.dense_index_dir == fake_root / "downloads" / "indexes" / "qwen3-embedding-0.6b"
