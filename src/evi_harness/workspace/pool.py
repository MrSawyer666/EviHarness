from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from evi_harness.schemas import Passage, WorkspaceOpRecord
from evi_harness.telemetry import StageTimer


_TOKEN_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]+")


def _tokenize(text: str) -> Set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class SubgoalSpec:
    """Atomic evidence constraint used for programmatic coverage tracking."""

    subgoal_id: str
    description: str
    required_keywords: List[str] = field(default_factory=list)
    matched_passage_ids: List[str] = field(default_factory=list)

    @property
    def is_covered(self) -> bool:
        return len(self.matched_passage_ids) > 0


class CandidateWorkspace:
    """Persistent candidate workspace implementing PSA's 5 primitives:
    retrieve (ingest), filter, rerank, extract, dedupe.

    Engineering additions beyond base PSA:
    1. Silent-recall-loss guard on `filter` (drop-rate warning + top dropped recovery).
    2. Temporal cutoff filtering (`cutoff_year`) to prevent future evidence leakage.
    3. Programmatic novelty & subgoal coverage accounting for downstream stop control.
    """

    def __init__(
        self,
        subgoals: Optional[Sequence[SubgoalSpec]] = None,
        cutoff_year: Optional[int] = None,
        drop_rate_warn_threshold: float = 0.85,
        recovery_top_n: int = 2,
    ) -> None:
        self._pool: Dict[str, Passage] = {}
        self._seen_doc_ids: Set[str] = set()
        self.subgoals: List[SubgoalSpec] = list(subgoals or [])
        self.cutoff_year = cutoff_year
        self.drop_rate_warn_threshold = drop_rate_warn_threshold
        self.recovery_top_n = recovery_top_n
        self.op_history: List[WorkspaceOpRecord] = []

    @property
    def size(self) -> int:
        return len(self._pool)

    @property
    def all_passages(self) -> List[Passage]:
        return sorted(self._pool.values(), key=lambda p: p.score, reverse=True)

    @property
    def seen_doc_ids(self) -> Set[str]:
        return set(self._seen_doc_ids)

    def ingest(self, passages: Sequence[Passage]) -> Tuple[List[Passage], float, WorkspaceOpRecord]:
        """Ingest retrieved passages into persistent workspace; returns (new_passages, novelty_ratio, op)."""
        timer = StageTimer()
        new_passages: List[Passage] = []
        new_doc_hits = 0
        with timer.measure():
            for p in passages:
                if p.doc_id not in self._seen_doc_ids:
                    new_doc_hits += 1
                    self._seen_doc_ids.add(p.doc_id)
                existing = self._pool.get(p.passage_id)
                if existing is None:
                    self._pool[p.passage_id] = p
                    new_passages.append(p)
                elif p.score > existing.score:
                    self._pool[p.passage_id] = p

            self._update_subgoal_coverage(new_passages)
            novelty_ratio = (new_doc_hits / len(passages)) if passages else 0.0

        op = WorkspaceOpRecord(
            op_name="retrieve_ingest",
            params={"incoming_count": len(passages)},
            input_count=len(passages),
            output_count=len(self._pool),
            dropped_count=len(passages) - len(new_passages),
            drop_rate=round(1.0 - (len(new_passages) / len(passages)), 4) if passages else 0.0,
            latency_ms=round(timer.elapsed_ms, 3),
        )
        self.op_history.append(op)
        return new_passages, novelty_ratio, op

    def filter(
        self,
        candidates: Optional[Sequence[Passage]] = None,
        must_include_any: Optional[Sequence[str]] = None,
        must_include_all: Optional[Sequence[str]] = None,
        exclude_terms: Optional[Sequence[str]] = None,
        max_year: Optional[int] = None,
        min_score: Optional[float] = None,
        enable_drop_guard: bool = True,
    ) -> Tuple[List[Passage], WorkspaceOpRecord]:
        """Filter candidate passages with silent-drop protection & temporal cutoff."""
        timer = StageTimer()
        source = list(candidates) if candidates is not None else self.all_passages
        effective_max_year = max_year if max_year is not None else self.cutoff_year

        kept: List[Passage] = []
        dropped: List[Passage] = []

        with timer.measure():
            any_terms = [t.lower() for t in (must_include_any or []) if t.strip()]
            all_terms = [t.lower() for t in (must_include_all or []) if t.strip()]
            excl_terms = [t.lower() for t in (exclude_terms or []) if t.strip()]

            for p in source:
                lower = p.text.lower()
                ok = True
                if min_score is not None and p.score < min_score:
                    ok = False
                if ok and any_terms and not any(t in lower for t in any_terms):
                    ok = False
                if ok and all_terms and not all(t in lower for t in all_terms):
                    ok = False
                if ok and excl_terms and any(t in lower for t in excl_terms):
                    ok = False
                if ok and effective_max_year is not None and p.extracted_years:
                    if max(p.extracted_years) > effective_max_year:
                        ok = False

                if ok:
                    kept.append(p)
                else:
                    dropped.append(p)

            in_cnt = len(source)
            drop_cnt = len(dropped)
            drop_rate = (drop_cnt / in_cnt) if in_cnt > 0 else 0.0
            warning: Optional[str] = None
            recovered_ids: List[str] = []

            if enable_drop_guard and in_cnt > 0 and drop_rate >= self.drop_rate_warn_threshold:
                # Never recover temporal-cutoff violations; only recover lexical over-filtering
                eligible_dropped = [
                    p
                    for p in sorted(dropped, key=lambda x: x.score, reverse=True)
                    if effective_max_year is None
                    or not p.extracted_years
                    or max(p.extracted_years) <= effective_max_year
                ]
                recovered = eligible_dropped[: self.recovery_top_n]
                recovered_ids = [p.passage_id for p in recovered]
                kept.extend(recovered)
                warning = (
                    f"High filter drop_rate={drop_rate:.2%} ({drop_cnt}/{in_cnt}); "
                    f"recovered {len(recovered)} top-scoring non-temporal-violating passage(s)."
                )

        op = WorkspaceOpRecord(
            op_name="filter",
            params={
                "must_include_any": list(must_include_any or []),
                "must_include_all": list(must_include_all or []),
                "exclude_terms": list(exclude_terms or []),
                "max_year": effective_max_year,
                "min_score": min_score,
            },
            input_count=len(source),
            output_count=len(kept),
            dropped_count=len(dropped),
            drop_rate=round(drop_rate, 4),
            warning=warning,
            recovered_top_dropped_ids=recovered_ids,
            latency_ms=round(timer.elapsed_ms, 3),
        )
        self.op_history.append(op)
        return kept, op

    def dedupe(
        self,
        candidates: Optional[Sequence[Passage]] = None,
        jaccard_threshold: float = 0.80,
        max_per_doc: int = 2,
    ) -> Tuple[List[Passage], WorkspaceOpRecord]:
        """Deduplicate near-identical passages and cap passages per parent doc."""
        timer = StageTimer()
        source = sorted(
            list(candidates) if candidates is not None else self.all_passages,
            key=lambda p: p.score,
            reverse=True,
        )
        kept: List[Passage] = []
        kept_tokens: List[Set[str]] = []
        doc_counts: Dict[str, int] = {}

        with timer.measure():
            for p in source:
                if doc_counts.get(p.doc_id, 0) >= max_per_doc:
                    continue
                toks = _tokenize(p.text)
                if any(_jaccard(toks, prev) >= jaccard_threshold for prev in kept_tokens):
                    continue
                kept.append(p)
                kept_tokens.append(toks)
                doc_counts[p.doc_id] = doc_counts.get(p.doc_id, 0) + 1

        in_cnt = len(source)
        drop_cnt = in_cnt - len(kept)
        op = WorkspaceOpRecord(
            op_name="dedupe",
            params={"jaccard_threshold": jaccard_threshold, "max_per_doc": max_per_doc},
            input_count=in_cnt,
            output_count=len(kept),
            dropped_count=drop_cnt,
            drop_rate=round(drop_cnt / in_cnt, 4) if in_cnt else 0.0,
            latency_ms=round(timer.elapsed_ms, 3),
        )
        self.op_history.append(op)
        return kept, op

    def rerank(
        self,
        subgoal_query: str,
        candidates: Optional[Sequence[Passage]] = None,
        scorer: Optional[Callable[[str, Passage], float]] = None,
        batch_scorer: Optional[Callable[[str, Sequence[Passage]], Sequence[float]]] = None,
        top_k: int = 10,
    ) -> Tuple[List[Passage], WorkspaceOpRecord]:
        """Rerank candidates against a focused subgoal query using a pluggable scorer.

        Supports fast vectorized `batch_scorer` (e.g., Qwen3EmbeddingReranker on MPS)
        or per-passage `scorer`, defaulting to lexical-overlap + BM25 fusion.
        """
        timer = StageTimer()
        source = list(candidates) if candidates is not None else self.all_passages
        q_tokens = _tokenize(subgoal_query)

        def _default_score(q: str, p: Passage) -> float:
            p_tokens = _tokenize(p.text)
            overlap = len(q_tokens & p_tokens) / max(1, len(q_tokens))
            return 0.65 * overlap + 0.35 * (p.score / (p.score + 10.0) if p.score > 0 else 0.0)

        with timer.measure():
            if batch_scorer is not None:
                raw_scores = list(batch_scorer(subgoal_query, source))
                scored = list(zip(raw_scores, source))
            else:
                fn = scorer or _default_score
                scored = [(fn(subgoal_query, p), p) for p in source]
            scored.sort(key=lambda item: item[0], reverse=True)
            reranked: List[Passage] = []
            for rank, (new_score, p) in enumerate(scored[:top_k], start=1):
                reranked.append(
                    Passage(
                        passage_id=p.passage_id,
                        doc_id=p.doc_id,
                        text=p.text,
                        score=round(float(new_score), 6),
                        rank=rank,
                        source_query=p.source_query,
                        extracted_years=list(p.extracted_years),
                        metadata={**p.metadata, "rerank_query": subgoal_query},
                    )
                )

        op = WorkspaceOpRecord(
            op_name="rerank",
            params={"subgoal_query": subgoal_query, "top_k": top_k},
            input_count=len(source),
            output_count=len(reranked),
            dropped_count=max(0, len(source) - len(reranked)),
            drop_rate=round(max(0, len(source) - len(reranked)) / len(source), 4)
            if source
            else 0.0,
            latency_ms=round(timer.elapsed_ms, 3),
        )
        self.op_history.append(op)
        return reranked, op

    def extract(
        self,
        candidates: Sequence[Passage],
        focus_terms: Optional[Sequence[str]] = None,
        max_chars_per_passage: int = 800,
    ) -> Tuple[List[Passage], WorkspaceOpRecord]:
        """Extract focused high-density snippets around focus_terms to save context tokens."""
        timer = StageTimer()
        terms = [t.lower() for t in (focus_terms or []) if t.strip()]
        extracted: List[Passage] = []

        with timer.measure():
            for p in candidates:
                text = p.text
                if len(text) > max_chars_per_passage:
                    idx = -1
                    lower = text.lower()
                    for t in terms:
                        pos = lower.find(t)
                        if pos != -1:
                            idx = pos
                            break
                    if idx == -1:
                        snippet = text[:max_chars_per_passage]
                    else:
                        half = max_chars_per_passage // 2
                        start = max(0, idx - half)
                        end = min(len(text), start + max_chars_per_passage)
                        snippet = text[start:end]
                else:
                    snippet = text
                extracted.append(
                    Passage(
                        passage_id=p.passage_id,
                        doc_id=p.doc_id,
                        text=snippet,
                        score=p.score,
                        rank=p.rank,
                        source_query=p.source_query,
                        extracted_years=list(p.extracted_years),
                        metadata={**p.metadata, "extracted": True},
                    )
                )

        op = WorkspaceOpRecord(
            op_name="extract",
            params={
                "focus_terms": list(focus_terms or []),
                "max_chars_per_passage": max_chars_per_passage,
            },
            input_count=len(candidates),
            output_count=len(extracted),
            latency_ms=round(timer.elapsed_ms, 3),
        )
        self.op_history.append(op)
        return extracted, op

    def set_subgoals(self, subgoals: Sequence[SubgoalSpec]) -> None:
        self.subgoals = list(subgoals)
        self._update_subgoal_coverage(self._pool.values())

    def _update_subgoal_coverage(self, passages: Iterable[Passage]) -> None:
        if not self.subgoals:
            return
        for p in passages:
            lower = p.text.lower()
            for sg in self.subgoals:
                kws = [kw.lower().strip() for kw in sg.required_keywords if kw.strip()]
                if not kws:
                    continue
                hits = sum(1 for kw in kws if kw in lower)
                needed = max(1, (len(kws) + 1) // 2)
                if hits >= needed and p.passage_id not in sg.matched_passage_ids:
                    sg.matched_passage_ids.append(p.passage_id)

    def subgoal_coverage_ratio(self) -> float:
        if not self.subgoals:
            return 1.0
        covered = sum(1 for sg in self.subgoals if sg.is_covered)
        return covered / len(self.subgoals)

    def uncovered_subgoals(self) -> List[SubgoalSpec]:
        return [sg for sg in self.subgoals if not sg.is_covered]
