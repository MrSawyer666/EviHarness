from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence, Set

from evi_harness.retrieval.base import BaseRetriever
from evi_harness.schemas import BenchmarkExample
from evi_harness.telemetry import summarize_percentiles


@dataclass
class PerQueryDeliveryGap:
    query_id: str
    num_evidence_docs: int
    num_gold_docs: int
    evidence_hits_at_k: Dict[int, int]
    gold_hits_at_k: Dict[int, int]
    missed_in_top5_but_in_top50: List[str]
    missed_in_top5_but_in_top100: List[str]
    latency_ms: float
    cache_hit: bool


@dataclass
class DeliveryGapSummary:
    split_name: str
    retriever_name: str
    num_queries: int
    k_values: List[int]
    mean_evidence_recall_at_k: Dict[int, float]
    mean_gold_recall_at_k: Dict[int, float]
    any_evidence_hit_rate_at_k: Dict[int, float]
    queries_with_gap_5_to_50: int
    queries_with_gap_5_to_100: int
    gap_ratio_5_to_50: float
    gap_ratio_5_to_100: float
    evidence_docs_in_top50_total: int
    evidence_docs_dropped_by_top5_cutoff: int
    evidence_delivery_gap_rate_top50: float
    latency_ms_stats: Dict[str, float]
    cache_hits: int
    per_query: List[PerQueryDeliveryGap] = field(default_factory=list)

    def to_dict(self, include_per_query: bool = True) -> Dict:
        d = asdict(self)
        if not include_per_query:
            d.pop("per_query", None)
        return d


def _unique_doc_ids_at_k(doc_ids: Sequence[str], k: int) -> Set[str]:
    return set(doc_ids[:k])


def evaluate_delivery_gap(
    examples: Sequence[BenchmarkExample],
    retriever: BaseRetriever,
    *,
    split_name: str = "custom",
    k_values: Sequence[int] = (5, 10, 20, 50, 100),
) -> DeliveryGapSummary:
    """Measure real retrieval recall and Evidence-Delivery Gap at zero LLM cost.

    Specifically quantifies how many ground-truth evidence documents ALREADY
    enter the candidate pool (Top-50 / Top-100) yet are silently truncated by
    a standard fixed Top-5 delivery interface.
    """
    ks = sorted(set(int(k) for k in k_values))
    max_k = max(ks)

    per_query: List[PerQueryDeliveryGap] = []
    ev_recalls: Dict[int, List[float]] = {k: [] for k in ks}
    gold_recalls: Dict[int, List[float]] = {k: [] for k in ks}
    any_ev_hits: Dict[int, int] = {k: 0 for k in ks}
    latencies: List[float] = []
    cache_hits = 0

    total_ev_in_50 = 0
    total_ev_dropped_5_to_50 = 0
    q_gap_5_50 = 0
    q_gap_5_100 = 0

    for ex in examples:
        res = retriever.search(ex.query, top_k=max_k)
        latencies.append(res.latency_ms)
        if res.cache_hit:
            cache_hits += 1

        ranked_doc_ids = [p.doc_id for p in res.passages]
        ev_set = set(ex.evidence_docids)
        gold_set = set(ex.gold_docids)

        ev_hits_k: Dict[int, int] = {}
        gold_hits_k: Dict[int, int] = {}
        for k in ks:
            top_docs = _unique_doc_ids_at_k(ranked_doc_ids, k)
            ev_hit = len(ev_set & top_docs)
            gold_hit = len(gold_set & top_docs)
            ev_hits_k[k] = ev_hit
            gold_hits_k[k] = gold_hit
            ev_recalls[k].append(ev_hit / len(ev_set) if ev_set else 0.0)
            gold_recalls[k].append(gold_hit / len(gold_set) if gold_set else 0.0)
            if ev_hit > 0:
                any_ev_hits[k] += 1

        top5_docs = _unique_doc_ids_at_k(ranked_doc_ids, 5)
        top50_docs = _unique_doc_ids_at_k(ranked_doc_ids, min(50, max_k))
        top100_docs = _unique_doc_ids_at_k(ranked_doc_ids, min(100, max_k))

        in_50_ev = ev_set & top50_docs
        missed_5_50 = sorted(in_50_ev - top5_docs)
        missed_5_100 = sorted((ev_set & top100_docs) - top5_docs)

        total_ev_in_50 += len(in_50_ev)
        total_ev_dropped_5_to_50 += len(missed_5_50)
        if missed_5_50:
            q_gap_5_50 += 1
        if missed_5_100:
            q_gap_5_100 += 1

        per_query.append(
            PerQueryDeliveryGap(
                query_id=ex.query_id,
                num_evidence_docs=len(ev_set),
                num_gold_docs=len(gold_set),
                evidence_hits_at_k=ev_hits_k,
                gold_hits_at_k=gold_hits_k,
                missed_in_top5_but_in_top50=missed_5_50,
                missed_in_top5_but_in_top100=missed_5_100,
                latency_ms=round(res.latency_ms, 2),
                cache_hit=res.cache_hit,
            )
        )

    n = len(examples)
    return DeliveryGapSummary(
        split_name=split_name,
        retriever_name=retriever.name,
        num_queries=n,
        k_values=ks,
        mean_evidence_recall_at_k={
            k: round(sum(ev_recalls[k]) / n, 4) if n else 0.0 for k in ks
        },
        mean_gold_recall_at_k={
            k: round(sum(gold_recalls[k]) / n, 4) if n else 0.0 for k in ks
        },
        any_evidence_hit_rate_at_k={
            k: round(any_ev_hits[k] / n, 4) if n else 0.0 for k in ks
        },
        queries_with_gap_5_to_50=q_gap_5_50,
        queries_with_gap_5_to_100=q_gap_5_100,
        gap_ratio_5_to_50=round(q_gap_5_50 / n, 4) if n else 0.0,
        gap_ratio_5_to_100=round(q_gap_5_100 / n, 4) if n else 0.0,
        evidence_docs_in_top50_total=total_ev_in_50,
        evidence_docs_dropped_by_top5_cutoff=total_ev_dropped_5_to_50,
        evidence_delivery_gap_rate_top50=(
            round(total_ev_dropped_5_to_50 / total_ev_in_50, 4)
            if total_ev_in_50 > 0
            else 0.0
        ),
        latency_ms_stats=summarize_percentiles(latencies),
        cache_hits=cache_hits,
        per_query=per_query,
    )
