from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

from evi_harness.schemas import Passage


@dataclass
class RetrievalResult:
    passages: List[Passage]
    latency_ms: float
    cache_hit: bool = False


class BaseRetriever(ABC):
    name: str = "base"

    @abstractmethod
    def search(self, query: str, top_k: int = 50) -> RetrievalResult:
        """Retrieve top_k candidate passages for query."""
