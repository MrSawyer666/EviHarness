from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evi_harness.cache import ToolCache
from evi_harness.config import BudgetGuardConfig
from evi_harness.telemetry import StageTimer


class BudgetGuardExceededError(RuntimeError):
    """Raised whenever a paid remote LLM call violates the user's budget guard."""


# Approximate official pricing in USD per 1M tokens (conservative upper estimates for guard safety).
# DeepSeek official API pricing is typically even cheaper on cache hits.
DEFAULT_MODEL_PRICING_USD_PER_1M: Dict[str, Tuple[float, float]] = {
    "deepseek-v4-flash": (0.30, 1.20),   # (input $/1M, output $/1M) peak uncached upper bound
    "deepseek-flash": (0.30, 1.20),      # V4.1-Flash canonical alias
    "deepseek-v4-pro": (1.32, 3.96),
    "deepseek-chat": (0.28, 0.42),       # legacy compatibility alias
    "deepseek-reasoner": (0.55, 2.19),
    "gpt-4o-mini": (0.15, 0.60),
    "qwen-plus": (0.40, 1.20),
}


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing_table: Optional[Dict[str, Tuple[float, float]]] = None,
) -> float:
    table = pricing_table or DEFAULT_MODEL_PRICING_USD_PER_1M
    in_price, out_price = table.get(model, (0.50, 1.50))
    return (prompt_tokens / 1_000_000.0) * in_price + (completion_tokens / 1_000_000.0) * out_price


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_usd: float = 0.0
    latency_ms: float = 0.0
    model: str = "mock"
    cache_hit: bool = False
    yes_prob: Optional[float] = None
    raw_logprobs: Optional[Dict[str, float]] = None


class BaseLLMClient(ABC):
    """Budget-guarded LLM interface enforcing the Zero-Silent-Spend invariant."""

    def __init__(self, guard: Optional[BudgetGuardConfig] = None, is_paid_remote: bool = False) -> None:
        self.guard = guard or BudgetGuardConfig(allow_paid_remote_api=False, max_usd_per_run=0.0)
        self.is_paid_remote = is_paid_remote
        self.spent_usd: float = 0.0
        self._budget_lock = threading.Lock()

    def _check_budget(self, projected_usd: float = 0.0) -> None:
        with self._budget_lock:
            if self.is_paid_remote and not self.guard.allow_paid_remote_api:
                raise BudgetGuardExceededError(
                    "Paid remote LLM API call blocked: allow_paid_remote_api is False. "
                    "Obtain explicit user confirmation and budget limit before enabling."
                )
            if self.is_paid_remote and (self.spent_usd + projected_usd > self.guard.max_usd_per_run):
                raise BudgetGuardExceededError(
                    f"Projected spend (${self.spent_usd + projected_usd:.4f}) exceeds "
                    f"max_usd_per_run (${self.guard.max_usd_per_run:.4f})."
                )

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
        return_yes_no_prob: bool = False,
    ) -> LLMResponse:
        """Execute a chat completion under budget supervision."""


class MockLLMClient(BaseLLMClient):
    """Deterministic zero-cost client for unit tests and offline harness verification."""

    def __init__(self, scripted_replies: Optional[Sequence[str]] = None) -> None:
        super().__init__(
            guard=BudgetGuardConfig(allow_paid_remote_api=False, max_usd_per_run=0.0),
            is_paid_remote=False,
        )
        self._replies = list(scripted_replies or ["[MOCK_RESPONSE]"])
        self._idx = 0
        self.call_history: List[List[Dict[str, str]]] = []

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
        return_yes_no_prob: bool = False,
    ) -> LLMResponse:
        self._check_budget(0.0)
        self.call_history.append(messages)
        reply = self._replies[min(self._idx, len(self._replies) - 1)]
        self._idx += 1
        prompt_tokens = sum(len(m.get("content", "").split()) for m in messages)
        completion_tokens = len(reply.split())
        yes_prob = 0.85 if reply.strip().upper().startswith("YES") else 0.20
        return LLMResponse(
            content=reply,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_usd=0.0,
            latency_ms=0.1,
            model="mock-deterministic",
            cache_hit=False,
            yes_prob=yes_prob if return_yes_no_prob else None,
        )


def _extract_yes_no_prob(choice_logprobs: Any) -> Tuple[Optional[float], Dict[str, float]]:
    """Compute normalized P(YES) from first-token top_logprobs when available."""
    if not choice_logprobs or not getattr(choice_logprobs, "content", None):
        return None, {}
    first_tok = choice_logprobs.content[0]
    top = getattr(first_tok, "top_logprobs", None) or []
    probs: Dict[str, float] = {}
    yes_mass = 0.0
    no_mass = 0.0
    for item in top:
        tok = str(getattr(item, "token", "")).strip().upper()
        lp = float(getattr(item, "logprob", -100.0))
        p = math.exp(lp)
        probs[tok] = probs.get(tok, 0.0) + p
        if tok in {"YES", "Y", "TRUE", "SUFFICIENT"}:
            yes_mass += p
        elif tok in {"NO", "N", "FALSE", "INSUFFICIENT"}:
            no_mass += p
    total = yes_mass + no_mass
    if total <= 1e-12:
        return None, probs
    return yes_mass / total, probs


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Budget-guarded, SQLite-cached OpenAI-compatible client (DeepSeek / Qwen / OpenAI)."""

    def __init__(
        self,
        *,
        model: str = "deepseek-v4-flash",
        base_url: str = "https://api.deepseek.com",
        api_key: Optional[str] = None,
        api_key_env: str = "DEEPSEEK_API_KEY",
        guard: Optional[BudgetGuardConfig] = None,
        cache: Optional[ToolCache] = None,
        timeout_seconds: float = 60.0,
        is_paid_remote: bool = True,
    ) -> None:
        super().__init__(guard=guard, is_paid_remote=is_paid_remote)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key or os.environ.get(api_key_env, "")
        self.cache = cache
        self.timeout_seconds = timeout_seconds
        self._client: Any = None

    def _get_sdk_client(self) -> Any:
        with self._budget_lock:
            if self._client is None:
                if not self._api_key:
                    raise RuntimeError(
                        "Missing API key. Set DEEPSEEK_API_KEY in environment or pass api_key explicitly."
                    )
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=self._api_key,
                    base_url=self.base_url,
                    timeout=self.timeout_seconds,
                )
            return self._client

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
        return_yes_no_prob: bool = False,
    ) -> LLMResponse:
        cache_payload = {
            "model": self.model,
            "base_url": self.base_url,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "json_mode": json_mode,
            "return_yes_no_prob": return_yes_no_prob,
        }
        if self.cache is not None:
            timer = StageTimer()
            with timer.measure():
                cached = self.cache.get("llm_chat", cache_payload)
            if cached is not None:
                return LLMResponse(
                    content=cached["content"],
                    prompt_tokens=int(cached.get("prompt_tokens", 0)),
                    completion_tokens=int(cached.get("completion_tokens", 0)),
                    estimated_usd=0.0,  # Zero marginal spend on deterministic replay
                    latency_ms=round(timer.elapsed_ms, 3),
                    model=cached.get("model", self.model),
                    cache_hit=True,
                    yes_prob=cached.get("yes_prob"),
                    raw_logprobs=cached.get("raw_logprobs"),
                )

        # Conservative pre-flight spend estimate before touching network
        approx_in_tokens = sum(max(1, len(m.get("content", "")) // 3) for m in messages)
        projected = estimate_cost_usd(self.model, approx_in_tokens, max_tokens)
        self._check_budget(projected)

        client = self._get_sdk_client()
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if return_yes_no_prob:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 5

        timer = StageTimer()
        with timer.measure():
            last_err: Optional[Exception] = None
            for attempt in range(4):
                try:
                    resp = client.chat.completions.create(**kwargs)
                    last_err = None
                    break
                except Exception as exc:  # retry transient network/5xx/rate errors
                    last_err = exc
                    if attempt < 3:
                        time.sleep(1.5 * (2 ** attempt))
            if last_err is not None:
                raise last_err

        choice = resp.choices[0]
        content = choice.message.content or ""
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", approx_in_tokens) or 0)
        c_tok = int(getattr(usage, "completion_tokens", max(1, len(content) // 3)) or 0)
        usd = estimate_cost_usd(self.model, p_tok, c_tok)
        with self._budget_lock:
            self.spent_usd += usd

        yes_prob: Optional[float] = None
        raw_lp: Optional[Dict[str, float]] = None
        if return_yes_no_prob:
            yes_prob, raw_lp = _extract_yes_no_prob(getattr(choice, "logprobs", None))

        if self.cache is not None:
            self.cache.set(
                "llm_chat",
                cache_payload,
                {
                    "content": content,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "model": self.model,
                    "yes_prob": yes_prob,
                    "raw_logprobs": raw_lp,
                },
            )

        return LLMResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            estimated_usd=round(usd, 6),
            latency_ms=round(timer.elapsed_ms, 2),
            model=self.model,
            cache_hit=False,
            yes_prob=yes_prob,
            raw_logprobs=raw_lp,
        )
