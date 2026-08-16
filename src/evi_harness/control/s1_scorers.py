from __future__ import annotations

import json
import math
from pathlib import Path
import re
import threading
from typing import Dict, List, Optional, Sequence, Tuple

from evi_harness.llm.client import BaseLLMClient
from evi_harness.schemas import Passage


_CONTENT_WORD_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]{4,}")
_ENTITY_WORD_RE = re.compile(r"\b[A-Z][a-zA-Z0-9\-]{2,}\b")
_YEAR_TOKEN_RE = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")

TABULAR_S1_FEATURE_NAMES: Tuple[str, ...] = (
    "n_passages_norm",
    "unique_doc_ratio",
    "top1_score_sig",
    "top3_mean_sig",
    "score_gap_sig",
    "q_token_cov_top3",
    "q_token_cov_all",
    "q_entity_cov_top3",
    "q_entity_cov_all",
    "q_year_cov_all",
    "max_single_passage_cov",
)


def apply_temperature_scaling(prob: float, temperature: float = 1.0) -> float:
    """Apply logit temperature scaling to calibrate probability estimates."""
    t = max(0.05, float(temperature))
    p = min(1.0 - 1e-6, max(1e-6, float(prob)))
    logit = math.log(p / (1.0 - p))
    scaled = logit / t
    return 1.0 / (1.0 + math.exp(-scaled))


def extract_turn_s1_features(question: str, passages: Sequence[Passage]) -> List[float]:
    """Deterministic, zero-latency feature vector shared identically by offline S1 training and online inference."""
    if not passages:
        return [0.0] * len(TABULAR_S1_FEATURE_NAMES)

    n = len(passages)
    n_norm = min(n, 16) / 16.0
    unique_doc_ratio = len({p.doc_id for p in passages}) / max(1, n)

    scores = [max(0.0, float(p.score)) for p in passages[:3]]
    top1 = max(scores)
    top3_mean = sum(scores) / len(scores)
    # Scores can be in [0, 1] (neural reranker) or [0, 30+] (BM25/RRF); squash smoothly
    top1_sig = top1 if top1 <= 1.0 else (top1 / (top1 + 10.0))
    top3_sig = top3_mean if top3_mean <= 1.0 else (top3_mean / (top3_mean + 10.0))
    score_gap = max(0.0, top1_sig - top3_sig)

    q_words = set(_CONTENT_WORD_RE.findall(question.lower()))
    q_entities = {w.lower() for w in _ENTITY_WORD_RE.findall(question)}
    q_years = set(_YEAR_TOKEN_RE.findall(question))

    top3_text = " ".join(p.text.lower() for p in passages[:3])
    all_text = " ".join(p.text.lower() for p in passages[:16])

    q_cov_top3 = (sum(1 for w in q_words if w in top3_text) / len(q_words)) if q_words else 0.0
    q_cov_all = (sum(1 for w in q_words if w in all_text) / len(q_words)) if q_words else 0.0
    ent_cov_top3 = (sum(1 for e in q_entities if e in top3_text) / len(q_entities)) if q_entities else q_cov_top3
    ent_cov_all = (sum(1 for e in q_entities if e in all_text) / len(q_entities)) if q_entities else q_cov_all
    year_cov_all = (sum(1 for y in q_years if y in all_text) / len(q_years)) if q_years else 0.5

    max_single_cov = 0.0
    if q_words:
        for p in passages[:8]:
            pl = p.text.lower()
            c = sum(1 for w in q_words if w in pl) / len(q_words)
            if c > max_single_cov:
                max_single_cov = c

    return [
        round(n_norm, 6),
        round(unique_doc_ratio, 6),
        round(top1_sig, 6),
        round(top3_sig, 6),
        round(score_gap, 6),
        round(q_cov_top3, 6),
        round(q_cov_all, 6),
        round(ent_cov_top3, 6),
        round(ent_cov_all, 6),
        round(year_cov_all, 6),
        round(max_single_cov, 6),
    ]


class HeuristicFeatureS1Scorer:
    """Zero-cost deterministic S1 scorer based on lexical coverage & passage score density."""

    def __init__(self) -> None:
        self.last_usage: Tuple[int, int, float] = (0, 0, 0.0)
        self.last_tier_used: str = "tier0_heuristic"

    def score_sufficiency(self, question: str, passages: Sequence[Passage]) -> float:
        self.last_usage = (0, 0, 0.0)
        if not passages:
            return 0.0
        q_words = {w.lower() for w in question.split() if len(w) > 3}
        joined = " ".join(p.text.lower() for p in passages[:6])
        hit = sum(1 for w in q_words if w in joined)
        cov = hit / max(1, len(q_words))
        top_score = max(p.score for p in passages[:3])
        score_sig = top_score / (top_score + 8.0) if top_score > 0 else 0.0
        return min(0.99, max(0.01, 0.7 * cov + 0.3 * score_sig))


class TabularCalibratedS1Scorer:
    """Zero-GPU (<0.1ms, $0) calibrated logistic S1 classifier loaded from a trained JSON artifact.

    Trained via `scripts/train_s1_calibrator.py --mode tabular` using query-grouped CV + temperature scaling.
    Requires only Python stdlib math at inference time (zero sklearn/PyTorch runtime overhead).
    """

    def __init__(self, artifact_path: str | Path) -> None:
        self.artifact_path = Path(artifact_path)
        payload = json.loads(self.artifact_path.read_text(encoding="utf-8"))
        self.feature_names: List[str] = list(payload["feature_names"])
        self.mean: List[float] = [float(x) for x in payload["scaler_mean"]]
        self.scale: List[float] = [max(1e-8, float(x)) for x in payload["scaler_scale"]]
        self.weights: List[float] = [float(x) for x in payload["weights"]]
        self.bias: float = float(payload["bias"])
        self.temperature: float = float(payload.get("temperature", 1.0))
        self.last_usage: Tuple[int, int, float] = (0, 0, 0.0)
        self.last_tier_used: str = "tabular_calibrated_s1"

    def score_sufficiency(self, question: str, passages: Sequence[Passage]) -> float:
        self.last_usage = (0, 0, 0.0)
        if not passages:
            return 0.0
        feats = extract_turn_s1_features(question, passages)
        z = self.bias
        for x, m, s, w in zip(feats, self.mean, self.scale, self.weights):
            z += ((x - m) / s) * w
        z = max(-30.0, min(30.0, z))
        raw_p = 1.0 / (1.0 + math.exp(-z))
        return apply_temperature_scaling(raw_p, self.temperature)


class LogprobCalibratedS1Scorer:
    """System-1 calibrated sufficiency scorer backed by first-token YES/NO logprobs + temperature scaling."""

    SYSTEM_PROMPT = (
        "You are a calibrated search-stopping verifier (System-1). "
        "Given a research question and the retrieved evidence passages, answer ONLY 'YES' if the exact "
        "target entity or answer can now be confidently identified from the passages, otherwise 'NO'."
    )

    def __init__(
        self,
        llm: BaseLLMClient,
        temperature: float = 1.15,
        max_passages: int = 5,
        max_chars_per_passage: int = 480,
    ) -> None:
        self.llm = llm
        self.temperature = temperature
        self.max_passages = max_passages
        self.max_chars_per_passage = max_chars_per_passage
        self.last_usage: Tuple[int, int, float] = (0, 0, 0.0)
        self.last_tier_used: str = "tier1_logprob"

    def score_sufficiency(self, question: str, passages: Sequence[Passage]) -> float:
        self.last_usage = (0, 0, 0.0)
        if not passages:
            return 0.0
        evidence_text = "\n".join(
            f"[{i}] (doc={p.doc_id}) {p.text[: self.max_chars_per_passage].replace(chr(10), ' ')}"
            for i, p in enumerate(passages[: self.max_passages], start=1)
        )
        resp = self.llm.chat(
            [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\nPassages:\n{evidence_text}\n\n"
                        "Can the answer be confidently identified now (YES/NO)?"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=2,
            return_yes_no_prob=True,
        )
        self.last_usage = (resp.prompt_tokens, resp.completion_tokens, resp.estimated_usd)
        if resp.yes_prob is not None:
            raw_p = resp.yes_prob
        else:
            raw_p = 0.80 if resp.content.strip().upper().startswith("YES") else 0.20
        return apply_temperature_scaling(raw_p, self.temperature)


class CascadedCalibratedS1Scorer:
    """Two-tier Cascaded System-1 Gate eliminating unnecessary remote verifier calls.

    - Tier-0 Fast Gate (0.1 ms, $0): inspects already-computed semantic rerank scores
      (`top1_score`, `top3_mean`). When candidates clearly lack semantic support,
      short-circuits directly with low confidence and skips Tier-1 completely.
    - Tier-1 Compact Verifier: invokes `LogprobCalibratedS1Scorer`, `LocalOptionLogitS1Scorer`,
      or CUDA `SearchJevLocalS1Scorer` ONLY when Tier-0 detects promising evidence candidates.
    """

    def __init__(
        self,
        tier1_scorer: object,
        *,
        min_top1_score_to_verify: float = 0.56,
        min_top3_mean_to_verify: float = 0.48,
    ) -> None:
        self.tier1_scorer = tier1_scorer
        self.min_top1_score_to_verify = min_top1_score_to_verify
        self.min_top3_mean_to_verify = min_top3_mean_to_verify
        self.last_usage: Tuple[int, int, float] = (0, 0, 0.0)
        self.last_tier_used: str = "tier0_skip"
        self.tier0_skips: int = 0
        self.tier1_calls: int = 0

    def score_sufficiency(self, question: str, passages: Sequence[Passage]) -> float:
        self.last_usage = (0, 0, 0.0)
        if not passages:
            self.last_tier_used = "tier0_empty"
            self.tier0_skips += 1
            return 0.0

        scores = [float(p.score) for p in passages[:3]]
        top1 = max(scores)
        top3_mean = sum(scores) / len(scores)

        # Tier-0 zero-cost short-circuit when neural rerank scores are weak
        if top1 < self.min_top1_score_to_verify and top3_mean < self.min_top3_mean_to_verify:
            self.last_tier_used = "tier0_skip"
            self.tier0_skips += 1
            return round(min(0.28, max(0.05, top1 * 0.45)), 4)

        self.last_tier_used = "tier1_verified"
        self.tier1_calls += 1
        prob = float(self.tier1_scorer.score_sufficiency(question, passages))  # type: ignore[attr-defined]
        self.last_usage = getattr(self.tier1_scorer, "last_usage", (0, 0, 0.0))
        return prob


def format_s1_option_prompt(
    question: str,
    passages: Sequence[Passage],
    *,
    max_passages: int = 5,
    max_chars_per_passage: int = 480,
) -> List[Dict[str, str]]:
    """Canonical System-1 Yes/No prompt shared identically between LoRA training and inference."""
    ev = "\n".join(
        f"[{i}] (doc={p.doc_id}) {p.text[:max_chars_per_passage].replace(chr(10), ' ')}"
        for i, p in enumerate(passages[:max_passages], start=1)
    )
    return [
        {
            "role": "system",
            "content": (
                "Decide if the retrieved passages suffice to identify the exact target answer. "
                "Reply only Yes or No."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {question}\n\nPassages:\n{ev}\n\nSufficient? (Yes/No)",
        },
    ]


class LocalOptionLogitS1Scorer:
    """Single-forward-pass Option-Logit System-1 scorer for local/LoRA-finetuned causal LMs (CUDA / MPS).

    Implements SearchJev's zero-autoregressive-decoding logit scoring over Yes/No tokens.
    Supports optional PEFT LoRA adapter + automatic `calibration.json` temperature loading.
    """

    def __init__(
        self,
        model_path: str,
        *,
        lora_adapter_path: Optional[str] = None,
        device: Optional[str] = None,
        temperature: Optional[float] = None,
        max_length: int = 1280,
    ) -> None:
        self.model_path = model_path
        self.lora_adapter_path = lora_adapter_path
        self.device = device
        self.max_length = max_length
        self.temperature = float(temperature) if temperature is not None else self._read_calibration_temp()
        self.last_usage: Tuple[int, int, float] = (0, 0, 0.0)
        self.last_tier_used: str = "lora_option_logit_s1" if lora_adapter_path else "local_option_logit"
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._yes_id = 0
        self._no_id = 0

    def _read_calibration_temp(self) -> float:
        search_dirs = [self.lora_adapter_path, self.model_path]
        for d in search_dirs:
            if not d:
                continue
            cal_file = Path(d) / "calibration.json"
            if cal_file.exists():
                try:
                    data = json.loads(cal_file.read_text(encoding="utf-8"))
                    if "temperature" in data:
                        return float(data["temperature"])
                    if "noul" in data and isinstance(data["noul"], dict) and "temperature" in data["noul"]:
                        return float(data["noul"]["temperature"])
                except Exception:
                    pass
        return 1.0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self.device
        if dev is None:
            dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = dev
        self._torch = torch
        local_only = Path(self.model_path).exists()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=local_only)
        if dev == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif dev == "mps":
            dtype = torch.float16
        else:
            dtype = torch.float32
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_path, torch_dtype=dtype, local_files_only=local_only
        ).to(dev)
        if self.lora_adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(base_model, self.lora_adapter_path)
            self._model = model.merge_and_unload()
        else:
            self._model = base_model
        self._model.eval()
        self._yes_id = self._tokenizer.encode("Yes", add_special_tokens=False)[0]
        self._no_id = self._tokenizer.encode("No", add_special_tokens=False)[0]

    def score_sufficiency(self, question: str, passages: Sequence[Passage]) -> float:
        self.last_usage = (0, 0, 0.0)
        if not passages:
            return 0.0
        with self._lock:
            self._ensure_loaded()
            torch = self._torch
            msgs = format_s1_option_prompt(question, passages)
            try:
                prompt = self._tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt = self._tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = self._tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=self.max_length
            ).to(self.device)
            with torch.no_grad():
                out = self._model(**inp)
            logits = out.logits[0, -1, [self._yes_id, self._no_id]].float()
            raw_p = float(torch.softmax(logits, dim=-1)[0].item())
        return apply_temperature_scaling(raw_p, self.temperature)


class SearchJevLocalS1Scorer:
    """CUDA drop-in adapter for official EvoScientist/Search_Jev (`SearchJev/SearchJev-0.8B`).

    Requires a CUDA GPU (e.g., 1x H200) due to Qwen3.5-0.8B linear-attention kernels.
    Default noul temperature=0.8831 matches official SearchJev/SearchJev-0.8B calibration.json.
    Tries official `training.inference.JEVPredictor` first, then falls back cleanly to
    `transformers + peft` single-forward-pass Yes/No option logit scoring.
    """

    def __init__(
        self,
        model_dir: str = "SearchJev/SearchJev-0.8B",
        device: str = "cuda",
        temperature: float = 0.8831,
        base_model: Optional[str] = None,
    ) -> None:
        self.model_dir = model_dir
        self.base_model = base_model
        self.device = device
        self.temperature = temperature
        self.last_usage: Tuple[int, int, float] = (0, 0, 0.0)
        self.last_tier_used: str = "searchjev_0.8b_cuda"
        self._lock = threading.Lock()
        self._predictor: Optional[object] = None
        self._fallback_scorer: Optional[LocalOptionLogitS1Scorer] = None

    def _ensure_loaded(self) -> None:
        if self._predictor is not None or self._fallback_scorer is not None:
            return
        try:
            from training.inference import JEVPredictor  # Provided by EvoScientist/Search_Jev

            self._predictor = JEVPredictor(self.model_dir, device=self.device, merge_lora=True)
            return
        except ImportError:
            pass

        # Fallback: inspect adapter_config.json if model_dir is a LoRA repo/dir
        adapter_cfg = Path(self.model_dir) / "adapter_config.json"
        base = self.base_model
        if base is None and adapter_cfg.exists():
            try:
                base = json.loads(adapter_cfg.read_text(encoding="utf-8")).get("base_model_name_or_path")
            except Exception:
                base = None
        if base:
            self._fallback_scorer = LocalOptionLogitS1Scorer(
                model_path=base,
                lora_adapter_path=self.model_dir,
                device=self.device,
                temperature=self.temperature,
            )
        else:
            self._fallback_scorer = LocalOptionLogitS1Scorer(
                model_path=self.model_dir,
                device=self.device,
                temperature=self.temperature,
            )

    def score_sufficiency(self, question: str, passages: Sequence[Passage]) -> float:
        self.last_usage = (0, 0, 0.0)
        if not passages:
            return 0.0
        with self._lock:
            self._ensure_loaded()
            if self._fallback_scorer is not None:
                return self._fallback_scorer.score_sufficiency(question, passages)
            docs = [p.text[:1000] for p in passages[:6]]
            res = self._predictor.decide(  # type: ignore[attr-defined]
                state={"question": question, "documents": docs},
                question="Is the evidence sufficient to answer the question now?",
                question_type="noul",
            )
        probs = getattr(res, "probabilities", {}) or {}
        yes_p = float(probs.get("yes", probs.get("YES", getattr(res, "confidence", 0.5))))
        return apply_temperature_scaling(yes_p, self.temperature)


class RemoteCalibratedS1Scorer:
    """Zero-API-cost System-1 scorer offloading single-pass LoRA/SearchJev inference to H200 via HTTP."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        timeout_sec: float = 30.0,
        tier_tag: str = "h200_lora_s1",
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.last_usage: Tuple[int, int, float] = (0, 0, 0.0)
        self.last_tier_used: str = tier_tag

    def score_sufficiency(self, question: str, passages: Sequence[Passage]) -> float:
        import urllib.request

        self.last_usage = (0, 0, 0.0)
        if not passages:
            return 0.0
        payload = {
            "question": question,
            "passages": [
                {"doc_id": p.doc_id, "text": p.text[:600], "score": float(p.score)}
                for p in passages[:6]
            ],
        }
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return min(1.0, max(0.0, float(data.get("prob", 0.5))))
