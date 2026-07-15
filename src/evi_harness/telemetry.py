from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import time
from typing import Dict, Iterator, List

from evi_harness.schemas import RunTrace


class StageTimer:
    """Lightweight monotonic millisecond timer for split-latency accounting."""

    def __init__(self) -> None:
        self.elapsed_ms: float = 0.0

    @contextmanager
    def measure(self) -> Iterator["StageTimer"]:
        t0 = time.perf_counter()
        try:
            yield self
        finally:
            self.elapsed_ms = (time.perf_counter() - t0) * 1000.0


def append_trace_jsonl(path: str | Path, trace: RunTrace) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")


def load_traces_jsonl(path: str | Path) -> List[Dict]:
    in_path = Path(path)
    records: List[Dict] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def summarize_percentiles(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round((n - 1) * p))))
        return round(ordered[idx], 2)

    return {
        "count": n,
        "mean": round(sum(ordered) / n, 2),
        "p50": _pct(0.50),
        "p95": _pct(0.95),
        "max": round(ordered[-1], 2),
    }
