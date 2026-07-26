from __future__ import annotations

import json
from pathlib import Path
import pickle
import re
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from evi_harness.data.browsecomp import normalize_doc_id
from evi_harness.retrieval.base import BaseRetriever, RetrievalResult
from evi_harness.retrieval.pyserini_bm25 import extract_years
from evi_harness.schemas import Passage
from evi_harness.telemetry import StageTimer


_WORD_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]{2,}")
_QWEN3_QUERY_INSTRUCT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def extract_best_passage_window(
    doc_text: str,
    query: str,
    *,
    max_chars: int = 1800,
    stride: int = 600,
) -> str:
    """Extract the most query-relevant window from a full document while preserving YAML title/date header."""
    if len(doc_text) <= max_chars:
        return doc_text

    header = ""
    body = doc_text
    if doc_text.startswith("---"):
        end_hdr = doc_text.find("\n---", 3)
        if 0 < end_hdr < 500:
            header = doc_text[: end_hdr + 4].strip() + "\n"
            body = doc_text[end_hdr + 4 :].lstrip()

    budget = max(300, max_chars - len(header))
    if len(body) <= budget:
        return header + body

    q_terms = {w for w in _WORD_RE.findall(query.lower()) if len(w) > 2}
    if not q_terms:
        return header + body[:budget]

    best_start = 0
    best_hits = -1
    step = max(200, min(stride, budget // 2))
    # Limit scanning on huge documents to keep latency under 1 ms
    scan_limit = min(len(body), 32000)
    for start in range(0, max(1, scan_limit - budget + 1), step):
        window_l = body[start : start + budget].lower()
        hits = sum(1 for w in q_terms if w in window_l)
        if hits > best_hits:
            best_hits = hits
            best_start = start
            if hits == len(q_terms):
                break
    return header + body[best_start : best_start + budget]


class Qwen3DenseRetriever(BaseRetriever):
    """Dense retriever over prebuilt BrowseComp-Plus Qwen3-Embedding shards (4 x ~25K docs).

    Loads official Tevatron/browsecomp-plus-indexes pickle shards (`(np.ndarray[N, D], list[doc_id])`),
    L2-normalizes once at load time, encodes queries with Qwen3-Embedding (or a custom injected
    encoder for unit tests), and fetches full text via Lucene doc-level index or an injected text map.
    """

    name = "qwen3_dense_0.6b"

    def __init__(
        self,
        dense_index_dir: str | Path,
        *,
        model_path: Optional[str | Path] = None,
        doc_bm25_index: Optional[str | Path] = None,
        doc_text_lookup: Optional[Callable[[str], str]] = None,
        query_encoder: Optional[Callable[[str], np.ndarray]] = None,
        device: Optional[str] = None,
        max_length: int = 256,
        window_chars: int = 1800,
    ) -> None:
        self.dense_index_dir = Path(dense_index_dir)
        self.model_path = Path(model_path) if model_path is not None else None
        self.doc_bm25_index = Path(doc_bm25_index) if doc_bm25_index is not None else None
        self._doc_text_lookup = doc_text_lookup
        self._query_encoder = query_encoder
        self.device = device
        self.max_length = max_length
        self.window_chars = window_chars

        self._lock = threading.Lock()
        self._doc_ids: List[str] = []
        self._matrix: Optional[np.ndarray] = None  # [N, D] L2-normalized float32
        self._searcher = None
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._q_cache: Dict[str, np.ndarray] = {}

        self._load_shards()

    def _load_shards(self) -> None:
        if not self.dense_index_dir.exists():
            raise FileNotFoundError(f"Dense index directory not found: {self.dense_index_dir}")
        shard_paths = sorted(self.dense_index_dir.glob("*.pkl"))
        if not shard_paths:
            raise FileNotFoundError(f"No .pkl dense index shards found in {self.dense_index_dir}")

        mats: List[np.ndarray] = []
        ids: List[str] = []
        for sp in shard_paths:
            with sp.open("rb") as f:
                arr, docids = pickle.load(f)
            arr = np.asarray(arr, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            arr = arr / norms
            mats.append(arr)
            ids.extend(normalize_doc_id(d) for d in docids)

        self._matrix = np.concatenate(mats, axis=0)
        self._doc_ids = ids

    def _ensure_doc_searcher(self) -> None:
        if self._doc_text_lookup is not None or self._searcher is not None:
            return
        if self.doc_bm25_index is None or not self.doc_bm25_index.exists():
            raise FileNotFoundError(
                f"Document-level BM25 index required for dense text lookup: {self.doc_bm25_index}"
            )
        from pyserini.search.lucene import LuceneSearcher

        self._searcher = LuceneSearcher(str(self.doc_bm25_index))

    def _get_doc_text(self, doc_id: str) -> str:
        if self._doc_text_lookup is not None:
            return self._doc_text_lookup(doc_id)
        self._ensure_doc_searcher()
        doc = self._searcher.doc(doc_id)  # type: ignore[union-attr]
        if doc is None:
            return ""
        raw = doc.raw() or ""
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
                return str(parsed.get("contents", raw))
            except json.JSONDecodeError:
                return raw
        return raw

    def _ensure_encoder(self) -> None:
        if self._query_encoder is not None or self._model is not None:
            return
        if self.model_path is None:
            raise ValueError("Either model_path or query_encoder must be provided to Qwen3DenseRetriever.")
        import torch
        from transformers import AutoModel, AutoTokenizer

        dev = self.device
        if dev is None:
            # Prefer CUDA when available; on macOS default to CPU to avoid PyTorch MPS + Pyserini JVM teardown SIGABRT
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = dev
        self._torch = torch
        local_only = self.model_path.exists()
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), padding_side="left", local_files_only=local_only
        )
        dtype = torch.float16 if dev in ("cuda", "mps") else torch.float32
        self._model = AutoModel.from_pretrained(
            str(self.model_path), torch_dtype=dtype, local_files_only=local_only
        ).to(dev)
        self._model.eval()

    def _encode_query(self, query: str) -> np.ndarray:
        if query in self._q_cache:
            return self._q_cache[query]
        if self._query_encoder is not None:
            vec = np.asarray(self._query_encoder(query), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm
            self._q_cache[query] = vec
            return vec

        self._ensure_encoder()
        torch = self._torch
        text = f"{_QWEN3_QUERY_INSTRUCT}{query}"
        with torch.no_grad():
            batch = self._tokenizer(
                [text],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            out = self._model(**batch)
            mask = batch["attention_mask"]
            if mask[:, -1].sum() == mask.shape[0]:
                emb = out.last_hidden_state[:, -1]
            else:
                seq_lens = mask.sum(dim=1) - 1
                emb = out.last_hidden_state[torch.arange(1, device=out.last_hidden_state.device), seq_lens]
            emb = torch.nn.functional.normalize(emb.float(), p=2, dim=1)
            vec = emb[0].cpu().numpy().astype(np.float32)
        self._q_cache[query] = vec
        return vec

    @property
    def corpus_size(self) -> int:
        return len(self._doc_ids)

    def search(self, query: str, top_k: int = 50) -> RetrievalResult:
        timer = StageTimer()
        with timer.measure():
            with self._lock:
                q_vec = self._encode_query(query)
                assert self._matrix is not None
                scores = self._matrix @ q_vec  # [N]
                k = min(max(1, int(top_k)), len(self._doc_ids))
                if k < len(scores):
                    part_idx = np.argpartition(scores, -k)[-k:]
                    top_idx = part_idx[np.argsort(scores[part_idx])[::-1]]
                else:
                    top_idx = np.argsort(scores)[::-1]

            passages: List[Passage] = []
            for rank, idx in enumerate(top_idx, start=1):
                doc_id = self._doc_ids[int(idx)]
                raw_text = self._get_doc_text(doc_id)
                snippet = extract_best_passage_window(raw_text, query, max_chars=self.window_chars)
                passages.append(
                    Passage(
                        passage_id=f"dense_{doc_id}",
                        doc_id=doc_id,
                        text=snippet,
                        score=float(scores[int(idx)]),
                        rank=rank,
                        source_query=query,
                        extracted_years=extract_years(snippet),
                    )
                )
        return RetrievalResult(passages=passages, latency_ms=timer.elapsed_ms, cache_hit=False)


class HybridRRFRetriever(BaseRetriever):
    """Dual-channel BM25 (passage-level) + Dense (doc-level) Reciprocal Rank Fusion retriever.

    - Fuses BM25 and Dense hits by normalized `doc_id` with RRF:
        rrf(d) = bm25_weight / (rrf_k + rank_bm25(d)) + dense_weight / (rrf_k + rank_dense(d))
    - When a document is retrieved by BOTH channels, keeps the granular BM25 passage text
      (exact matching chunk) while promoting it with the combined dual-channel RRF score.
    - When a document is retrieved ONLY by Dense, injects its best query-matched window into
      the candidate pool so semantic matches missed by BM25 enter Top-K directly.
    """

    name = "hybrid_bm25_dense_rrf"

    def __init__(
        self,
        bm25_retriever: BaseRetriever,
        dense_retriever: BaseRetriever,
        *,
        rrf_k: float = 60.0,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.25,
        score_scale: float = 600.0,
    ) -> None:
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.rrf_k = float(rrf_k)
        self.bm25_weight = float(bm25_weight)
        self.dense_weight = float(dense_weight)
        self.score_scale = float(score_scale)
        self.name = f"hybrid_rrf_{bm25_retriever.name}_{dense_retriever.name}"

    def search(self, query: str, top_k: int = 50) -> RetrievalResult:
        timer = StageTimer()
        with timer.measure():
            bm25_res = self.bm25.search(query, top_k=top_k)
            dense_res = self.dense.search(query, top_k=top_k)

            # Best BM25 rank & passage per normalized doc_id (preserve first/highest chunk)
            bm25_best_rank: Dict[str, int] = {}
            bm25_best_passage: Dict[str, Passage] = {}
            for r, p in enumerate(bm25_res.passages, start=1):
                if p.doc_id not in bm25_best_rank:
                    bm25_best_rank[p.doc_id] = r
                    bm25_best_passage[p.doc_id] = p

            dense_best_rank: Dict[str, int] = {}
            dense_best_passage: Dict[str, Passage] = {}
            for r, p in enumerate(dense_res.passages, start=1):
                if p.doc_id not in dense_best_rank:
                    dense_best_rank[p.doc_id] = r
                    dense_best_passage[p.doc_id] = p

            all_doc_ids = list(dict.fromkeys(list(bm25_best_rank.keys()) + list(dense_best_rank.keys())))
            fused_items: List[Tuple[float, Passage]] = []
            for did in all_doc_ids:
                rrf = 0.0
                if did in bm25_best_rank:
                    rrf += self.bm25_weight / (self.rrf_k + bm25_best_rank[did])
                if did in dense_best_rank:
                    rrf += self.dense_weight / (self.rrf_k + dense_best_rank[did])
                # Prefer granular BM25 chunk when available, else dense snippet
                src = bm25_best_passage[did] if did in bm25_best_passage else dense_best_passage[did]
                fused_items.append(
                    (
                        rrf * self.score_scale,
                        Passage(
                            passage_id=src.passage_id,
                            doc_id=src.doc_id,
                            text=src.text,
                            score=round(rrf * self.score_scale, 6),
                            rank=0,
                            source_query=query,
                            extracted_years=list(src.extracted_years),
                        ),
                    )
                )

            fused_items.sort(key=lambda x: x[0], reverse=True)
            passages: List[Passage] = []
            for rank, (_, p) in enumerate(fused_items[:top_k], start=1):
                p.rank = rank
                passages.append(p)

        return RetrievalResult(
            passages=passages,
            latency_ms=timer.elapsed_ms,
            cache_hit=bool(bm25_res.cache_hit and dense_res.cache_hit),
        )
