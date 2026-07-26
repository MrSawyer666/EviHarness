from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sqlite3
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from evi_harness.retrieval.reranker import BaseBatchReranker
from evi_harness.schemas import Passage


_QWEN3_RERANKER_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
_QWEN3_RERANKER_INSTRUCT = (
    "Given a complex multi-hop research query, judge whether the passage contains relevant evidence."
)


class _SQLitePairScoreCache:
    """Thread-safe SQLite WAL cache for expensive (query, passage) cross-encoder relevance scores."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ce_score_cache (
                cache_key TEXT PRIMARY KEY,
                score REAL NOT NULL
            )
            """
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(model_tag: str, query: str, passage_id: str) -> str:
        q_hash = hashlib.sha256(query.strip().encode("utf-8")).hexdigest()[:24]
        return f"{model_tag}:{q_hash}:{passage_id}"

    def get_many(self, keys: Sequence[str]) -> Dict[str, float]:
        if not keys:
            return {}
        found: Dict[str, float] = {}
        with self._lock:
            for i in range(0, len(keys), 400):
                chunk = list(keys[i : i + 400])
                ph = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT cache_key, score FROM ce_score_cache WHERE cache_key IN ({ph})",
                    chunk,
                ).fetchall()
                for k, v in rows:
                    found[str(k)] = float(v)
            self.hits += len(found)
            self.misses += len(keys) - len(found)
        return found

    def put_many(self, items: Dict[str, float]) -> None:
        if not items:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO ce_score_cache (cache_key, score) VALUES (?, ?)",
                [(k, float(v)) for k, v in items.items()],
            )
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class CrossEncoderReranker(BaseBatchReranker):
    """Production CUDA/MPS/CPU Cross-Encoder reranker targeting Phase 3C delivery_truncation.

    Supports both:
    - `seq_cls` architecture (e.g., `BAAI/bge-reranker-v2-m3`, `ms-marco-MiniLM`):
      AutoModelForSequenceClassification -> sigmoid(logit).
    - `qwen3_yesno` architecture (e.g., `Qwen/Qwen3-Reranker-0.6B`, `Qwen/Qwen3-Reranker-4B`):
      AutoModelForCausalLM -> softmax([logit("yes"), logit("no")])[yes].

    Blends calibrated cross-encoder probability with retrieval RRF rank (`ce_weight * p_ce + (1-ce_weight) * rrf_norm`)
    and caches raw `(query, passage_id)` scores in SQLite WAL for zero-cost threshold sweeps and replay.
    """

    def __init__(
        self,
        model_name_or_path: str | Path = "BAAI/bge-reranker-v2-m3",
        *,
        arch: str = "auto",
        device: Optional[str] = None,
        batch_size: int = 32,
        max_length: int = 512,
        max_candidates: int = 65,
        ce_weight: float = 0.75,
        score_cache_db: Optional[str | Path] = None,
        custom_pair_scorer: Optional[Callable[[str, Sequence[str]], List[float]]] = None,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.arch = self._resolve_arch(arch, self.model_name_or_path)
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.max_candidates = int(max_candidates)
        self.ce_weight = float(ce_weight)
        self._custom_pair_scorer = custom_pair_scorer
        self.name = f"cross_encoder:{Path(self.model_name_or_path).name}"

        self._lock = threading.Lock()
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._yes_id: int = 0
        self._no_id: int = 0
        self._cache = _SQLitePairScoreCache(score_cache_db) if score_cache_db is not None else None

    @staticmethod
    def _resolve_arch(arch: str, model_name: str) -> str:
        if arch != "auto":
            return arch
        low = model_name.lower()
        if "qwen3-reranker" in low or "qwen_reranker" in low:
            return "qwen3_yesno"
        return "seq_cls"

    def _ensure_loaded(self) -> None:
        if self._custom_pair_scorer is not None or self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        dev = self.device
        if dev is None:
            if torch.cuda.is_available():
                dev = "cuda"
            elif torch.backends.mps.is_available():
                dev = "mps"
            else:
                dev = "cpu"
        self.device = dev
        self._torch = torch
        local_only = Path(self.model_name_or_path).exists()

        if dev == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif dev == "mps":
            dtype = torch.float16
        else:
            dtype = torch.float32

        if self.arch == "qwen3_yesno":
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path, padding_side="left", local_files_only=local_only
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path, torch_dtype=dtype, local_files_only=local_only
            ).to(dev)
            self._yes_id = self._tokenizer.convert_tokens_to_ids("yes")
            self._no_id = self._tokenizer.convert_tokens_to_ids("no")
            if self._yes_id is None or self._yes_id < 0:
                self._yes_id = self._tokenizer.encode("yes", add_special_tokens=False)[0]
            if self._no_id is None or self._no_id < 0:
                self._no_id = self._tokenizer.encode("no", add_special_tokens=False)[0]
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path, local_files_only=local_only
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name_or_path, torch_dtype=dtype, local_files_only=local_only
            ).to(dev)
        self._model.eval()

    def _score_pairs_raw(self, query: str, doc_texts: Sequence[str]) -> List[float]:
        if not doc_texts:
            return []
        if self._custom_pair_scorer is not None:
            return [min(1.0, max(0.0, float(s))) for s in self._custom_pair_scorer(query, doc_texts)]

        self._ensure_loaded()
        torch = self._torch
        probs: List[float] = []

        with torch.no_grad():
            for i in range(0, len(doc_texts), self.batch_size):
                chunk = list(doc_texts[i : i + self.batch_size])
                if self.arch == "qwen3_yesno":
                    prompts = [
                        (
                            f"<|im_start|>system\n{_QWEN3_RERANKER_SYSTEM}<|im_end|>\n"
                            f"<|im_start|>user\n<Instruct>: {_QWEN3_RERANKER_INSTRUCT}\n"
                            f"<Query>: {query}\n<Document>: {txt[:1800]}<|im_end|>\n"
                            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        )
                        for txt in chunk
                    ]
                    batch = self._tokenizer(
                        prompts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    out = self._model(**batch)
                    logits = out.logits[:, -1, [self._yes_id, self._no_id]].float()
                    p_yes = torch.softmax(logits, dim=-1)[:, 0].cpu().tolist()
                    probs.extend(float(x) for x in p_yes)
                else:
                    pairs: List[Tuple[str, str]] = [(query, txt[:2000]) for txt in chunk]
                    batch = self._tokenizer(
                        pairs,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    out = self._model(**batch)
                    logits = out.logits
                    if logits.ndim == 2 and logits.shape[-1] == 1:
                        logits = logits.squeeze(-1)
                    elif logits.ndim == 2 and logits.shape[-1] >= 2:
                        logits = logits[:, -1] - logits[:, 0]
                    p_yes = torch.sigmoid(logits.float()).cpu().tolist()
                    if isinstance(p_yes, float):
                        p_yes = [p_yes]
                    probs.extend(float(x) for x in p_yes)
        return probs

    def score_batch(self, query: str, passages: Sequence[Passage]) -> List[float]:
        if not passages:
            return []
        n = len(passages)
        if n > self.max_candidates:
            top_idxs = sorted(range(n), key=lambda i: passages[i].score, reverse=True)[: self.max_candidates]
        else:
            top_idxs = list(range(n))
        active = [passages[i] for i in top_idxs]

        model_tag = f"{self.name}:L{self.max_length}"
        cache_keys = [_SQLitePairScoreCache.make_key(model_tag, query, p.passage_id) for p in active]
        cached_map: Dict[str, float] = {}
        if self._cache is not None:
            cached_map = self._cache.get_many(cache_keys)

        miss_pos: List[int] = []
        miss_texts: List[str] = []
        for idx, (k, p) in enumerate(zip(cache_keys, active)):
            if k not in cached_map:
                miss_pos.append(idx)
                miss_texts.append(p.text)

        if miss_texts:
            with self._lock:
                computed = self._score_pairs_raw(query, miss_texts)
            to_put: Dict[str, float] = {}
            for pos, val in zip(miss_pos, computed):
                cached_map[cache_keys[pos]] = val
                to_put[cache_keys[pos]] = val
            if self._cache is not None and to_put:
                self._cache.put_many(to_put)

        ce_probs = [cached_map[k] for k in cache_keys]

        # Blend Cross-Encoder probability with retrieval+CE RRF rank to preserve exact-match stability
        ret_order = sorted(range(len(active)), key=lambda i: active[i].score, reverse=True)
        ce_order = sorted(range(len(active)), key=lambda i: ce_probs[i], reverse=True)
        ret_rank = {idx: r for r, idx in enumerate(ret_order, start=1)}
        ce_rank = {idx: r for r, idx in enumerate(ce_order, start=1)}
        rrf_k = 12.0
        max_rrf = 2.0 / (rrf_k + 1.0)

        fused: List[float] = [
            0.12 * ((p.score / (p.score + 10.0)) if p.score > 0 else 0.0) for p in passages
        ]
        for local_i, (orig_i, ce_p) in enumerate(zip(top_idxs, ce_probs)):
            rrf_raw = (1.0 / (rrf_k + ret_rank[local_i])) + (1.0 / (rrf_k + ce_rank[local_i]))
            rrf_norm = rrf_raw / max_rrf
            ce_clamped = min(1.0, max(0.0, float(ce_p)))
            fused[orig_i] = self.ce_weight * ce_clamped + (1.0 - self.ce_weight) * rrf_norm
        return fused

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()


class RemoteCrossEncoderReranker(CrossEncoderReranker):
    """Cross-Encoder reranker backed by a remote H200 HTTP microservice (via SSH tunnel).

    Keeps Pyserini indexes, SQLite caches, and API access on the local host while offloading
    BF16 Cross-Encoder scoring (`Qwen3-Reranker-4B` / `BGE-Reranker-v2-m3`) to H200.
    """

    def __init__(
        self,
        endpoint_url: str,
        *,
        model_tag: str = "remote_ce",
        ce_weight: float = 0.75,
        max_candidates: int = 65,
        score_cache_db: Optional[str | Path] = None,
        timeout_sec: float = 90.0,
    ) -> None:
        import urllib.request
        import json as _json

        self.endpoint_url = endpoint_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)

        def _remote_call(query: str, texts: Sequence[str]) -> List[float]:
            body = _json.dumps({"query": query, "texts": list(texts)}).encode("utf-8")
            req = urllib.request.Request(
                self.endpoint_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = _json.loads(resp.read().decode("utf-8"))
            return [float(x) for x in data["scores"]]

        super().__init__(
            model_name_or_path=model_tag,
            arch="seq_cls",
            max_candidates=max_candidates,
            ce_weight=ce_weight,
            score_cache_db=score_cache_db,
            custom_pair_scorer=_remote_call,
        )
        self.name = f"remote_ce:{model_tag}"
