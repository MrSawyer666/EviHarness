from __future__ import annotations

import json
from pathlib import Path
import re
from typing import List, Optional

from evi_harness.cache import ToolCache
from evi_harness.data.browsecomp import normalize_doc_id
from evi_harness.retrieval.base import BaseRetriever, RetrievalResult
from evi_harness.schemas import Passage
from evi_harness.telemetry import StageTimer


_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")


def extract_years(text: str) -> List[int]:
    years = sorted({int(m.group(1)) for m in _YEAR_RE.finditer(text)})
    return years


class PyseriniPassageBM25Retriever(BaseRetriever):
    """Passage-level BM25 retriever backed by a local Lucene/Pyserini index."""

    name = "pyserini_passage_bm25"

    def __init__(
        self,
        index_dir: str | Path,
        k1: Optional[float] = None,
        b: Optional[float] = None,
    ) -> None:
        from pyserini.search.lucene import LuceneSearcher

        self.index_dir = Path(index_dir)
        if not self.index_dir.exists():
            raise FileNotFoundError(f"BM25 index directory not found: {self.index_dir}")
        self._searcher = LuceneSearcher(str(self.index_dir))
        if k1 is not None and b is not None:
            self._searcher.set_bm25(k1, b)

    def search(self, query: str, top_k: int = 50) -> RetrievalResult:
        timer = StageTimer()
        with timer.measure():
            hits = self._searcher.search(query, k=top_k)
            passages: List[Passage] = []
            for rank, hit in enumerate(hits, start=1):
                doc = self._searcher.doc(hit.docid)
                raw = doc.raw() if doc is not None else ""
                text = raw
                if raw.startswith("{"):
                    try:
                        parsed = json.loads(raw)
                        text = str(parsed.get("contents", raw))
                    except json.JSONDecodeError:
                        text = raw
                passages.append(
                    Passage(
                        passage_id=str(hit.docid),
                        doc_id=normalize_doc_id(hit.docid),
                        text=text,
                        score=float(hit.score),
                        rank=rank,
                        source_query=query,
                        extracted_years=extract_years(text),
                    )
                )
        return RetrievalResult(
            passages=passages,
            latency_ms=timer.elapsed_ms,
            cache_hit=False,
        )


class CachedRetriever(BaseRetriever):
    """Deterministic SQLite-cached wrapper around any BaseRetriever."""

    def __init__(
        self,
        inner: BaseRetriever,
        cache: ToolCache,
        namespace: Optional[str] = None,
    ) -> None:
        self.inner = inner
        self.cache = cache
        self.name = f"cached_{inner.name}"
        self.namespace = namespace or f"retrieval:{inner.name}"

    def search(self, query: str, top_k: int = 50) -> RetrievalResult:
        payload = {"query": query.strip(), "top_k": int(top_k)}
        timer = StageTimer()
        with timer.measure():
            cached = self.cache.get(self.namespace, payload)
        if cached is not None:
            passages = [Passage.from_dict(item) for item in cached]
            return RetrievalResult(
                passages=passages,
                latency_ms=timer.elapsed_ms,
                cache_hit=True,
            )

        res = self.inner.search(query, top_k=top_k)
        self.cache.set(self.namespace, payload, [p.to_dict() for p in res.passages])
        return res
