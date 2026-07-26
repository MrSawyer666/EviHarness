from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Sequence, Set

from evi_harness.schemas import Passage


_TOKEN_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]+")


def _tok(text: str) -> Set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class BaseBatchReranker(ABC):
    name: str = "base_reranker"

    @abstractmethod
    def score_batch(self, query: str, passages: Sequence[Passage]) -> List[float]:
        """Return relevance scores aligned 1:1 with passages."""


class LexicalHybridReranker(BaseBatchReranker):
    """Zero-GPU fast lexical overlap + normalized BM25 fusion reranker."""

    name = "lexical_hybrid"

    def __init__(self, lexical_weight: float = 0.65) -> None:
        self.lexical_weight = lexical_weight

    def score_batch(self, query: str, passages: Sequence[Passage]) -> List[float]:
        q_tokens = _tok(query)
        scores: List[float] = []
        for p in passages:
            p_tokens = _tok(p.text)
            overlap = len(q_tokens & p_tokens) / max(1, len(q_tokens))
            bm25_norm = (p.score / (p.score + 10.0)) if p.score > 0 else 0.0
            scores.append(self.lexical_weight * overlap + (1.0 - self.lexical_weight) * bm25_norm)
        return scores


class _SQLiteVectorStore:
    """Compact FP16 SQLite vector cache so each passage is encoded at most once across runs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embedding_cache (
                cache_key TEXT PRIMARY KEY,
                dim INTEGER NOT NULL,
                vec_fp16 BLOB NOT NULL
            )
            """
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    def get_many(self, keys: Sequence[str]):
        import numpy as np

        if not keys:
            return {}
        found: Dict[str, Any] = {}
        with self._lock:
            for i in range(0, len(keys), 400):
                chunk = list(keys[i : i + 400])
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT cache_key, dim, vec_fp16 FROM embedding_cache WHERE cache_key IN ({placeholders})",
                    chunk,
                ).fetchall()
                for k, dim, blob in rows:
                    arr = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
                    if arr.shape[0] == dim:
                        found[k] = arr
            self.hits += len(found)
            self.misses += len(keys) - len(found)
        return found

    def put_many(self, items: Dict[str, Any]) -> None:
        import numpy as np

        if not items:
            return
        rows = []
        for k, vec in items.items():
            arr = np.asarray(vec, dtype=np.float16)
            rows.append((k, int(arr.shape[0]), arr.tobytes()))
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embedding_cache (cache_key, dim, vec_fp16) VALUES (?, ?, ?)",
                rows,
            )
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class Qwen3EmbeddingReranker(BaseBatchReranker):
    """Local neural dense reranker backed by cached Qwen3-Embedding-0.6B (MPS / CUDA / CPU).

    Features:
    - Qwen3-Embedding instruction formatting + last-token pooling + L2 normalization.
    - Two-level passage embedding cache (in-memory dict + optional persistent SQLite FP16 store),
      encoding each passage at most once across turns and across repeated experiment runs.
    """

    name = "qwen3_embedding_0.6b"

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: Optional[str] = None,
        batch_size: int = 32,
        max_length: int = 256,
        bm25_fusion_weight: float = 0.25,
        max_neural_candidates: int = 65,
        vector_cache_db: Optional[str | Path] = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Local embedding model not found: {self.model_path}")
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.bm25_fusion_weight = bm25_fusion_weight
        self.max_neural_candidates = max_neural_candidates

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), padding_side="left", local_files_only=True
        )
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        self._model = AutoModel.from_pretrained(
            str(self.model_path), torch_dtype=dtype, local_files_only=True
        ).to(device)
        self._model.eval()
        self._passage_vec_cache: Dict[str, Any] = {}
        self._query_vec_cache: Dict[str, Any] = {}
        self._mps_lock = threading.Lock()
        self._vec_store = _SQLiteVectorStore(vector_cache_db) if vector_cache_db is not None else None

    def _cache_key(self, passage_id: str) -> str:
        return f"{self.name}:L{self.max_length}:{passage_id}"

    def _last_token_pool(self, last_hidden_states, attention_mask):
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            self._torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths,
        ]

    def _encode(self, texts: Sequence[str]):
        torch = self._torch
        all_vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                chunk = list(texts[i : i + self.batch_size])
                batch = self._tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self._model(**batch)
                emb = self._last_token_pool(out.last_hidden_state, batch["attention_mask"])
                emb = torch.nn.functional.normalize(emb.float(), p=2, dim=1)
                all_vecs.append(emb.cpu())
        return torch.cat(all_vecs, dim=0)

    def score_batch(self, query: str, passages: Sequence[Passage]) -> List[float]:
        if not passages:
            return []
        torch = self._torch
        instruct_q = f"Instruct: Given a complex research query, retrieve relevant evidence passages.\nQuery: {query}"

        # Serialize MPS forward + cache updates so outer ThreadPool workers overlap HTTP I/O cleanly
        with self._mps_lock:
            if instruct_q in self._query_vec_cache:
                q_vec = self._query_vec_cache[instruct_q]
            else:
                q_vec = self._encode([instruct_q])  # [1, D]
                self._query_vec_cache[instruct_q] = q_vec

            n = len(passages)
            if n > self.max_neural_candidates:
                top_idxs = sorted(range(n), key=lambda i: passages[i].score, reverse=True)[
                    : self.max_neural_candidates
                ]
            else:
                top_idxs = list(range(n))
            active_passages = [passages[i] for i in top_idxs]

            unloaded_pids = [p.passage_id for p in active_passages if p.passage_id not in self._passage_vec_cache]
            if unloaded_pids and self._vec_store is not None:
                key_to_pid = {self._cache_key(pid): pid for pid in dict.fromkeys(unloaded_pids)}
                loaded = self._vec_store.get_many(list(key_to_pid.keys()))
                for k, arr in loaded.items():
                    self._passage_vec_cache[key_to_pid[k]] = torch.from_numpy(arr.copy())

            missing_indices: List[int] = []
            missing_texts: List[str] = []
            seen_missing: Set[str] = set()
            for idx, p in enumerate(active_passages):
                if p.passage_id not in self._passage_vec_cache and p.passage_id not in seen_missing:
                    seen_missing.add(p.passage_id)
                    missing_indices.append(idx)
                    missing_texts.append(p.text[:1800])

            if missing_texts:
                new_vecs = self._encode(missing_texts)
                to_persist: Dict[str, Any] = {}
                for idx, vec in zip(missing_indices, new_vecs):
                    pid = active_passages[idx].passage_id
                    self._passage_vec_cache[pid] = vec
                    if self._vec_store is not None:
                        to_persist[self._cache_key(pid)] = vec.numpy()
                if self._vec_store is not None and to_persist:
                    self._vec_store.put_many(to_persist)

            p_vecs = torch.stack([self._passage_vec_cache[p.passage_id] for p in active_passages], dim=0)
            sims = (p_vecs @ q_vec.T).squeeze(-1).tolist()

        if isinstance(sims, float):
            sims = [sims]

        # Hybrid RRF (BM25 rank + Qwen3-Embedding dense rank) blended with cosine similarity.
        # Protects exact-match BM25 top hits while lifting hidden semantic passages from ranks 6-50.
        bm25_order = sorted(range(len(active_passages)), key=lambda i: active_passages[i].score, reverse=True)
        dense_order = sorted(range(len(active_passages)), key=lambda i: sims[i], reverse=True)
        bm25_rank = {idx: r for r, idx in enumerate(bm25_order, start=1)}
        dense_rank = {idx: r for r, idx in enumerate(dense_order, start=1)}
        rrf_k = 12.0
        max_rrf = 2.0 / (rrf_k + 1.0)

        w_rrf = 0.50
        fused: List[float] = [
            0.15 * ((p.score / (p.score + 10.0)) if p.score > 0 else 0.0) for p in passages
        ]
        for local_i, (orig_i, sim) in enumerate(zip(top_idxs, sims)):
            rrf_raw = (1.0 / (rrf_k + bm25_rank[local_i])) + (1.0 / (rrf_k + dense_rank[local_i]))
            rrf_norm = rrf_raw / max_rrf  # normalized into (0, 1]
            cos_clamped = min(1.0, max(0.0, float(sim)))
            fused[orig_i] = (1.0 - w_rrf) * cos_clamped + w_rrf * rrf_norm
        return fused

    def close(self) -> None:
        if self._vec_store is not None:
            self._vec_store.close()
