from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple

from evi_harness.control.s1_scorers import apply_temperature_scaling


@dataclass
class CalibrationReport:
    count: int
    ece: float
    brier_score: float
    aurc: float
    accuracy: float
    mean_confidence: float


def compute_calibration_metrics(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> CalibrationReport:
    """Compute ECE, Brier Score, and AURC (Area Under Risk-Coverage Curve)."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have the same length")
    n = len(probs)
    if n == 0:
        return CalibrationReport(0, 0.0, 0.0, 0.0, 0.0, 0.0)

    clamped = [min(1.0, max(0.0, float(p))) for p in probs]
    ys = [1 if int(y) > 0 else 0 for y in labels]

    # Brier & accuracy
    brier = sum((p - y) ** 2 for p, y in zip(clamped, ys)) / n
    acc = sum(1 for p, y in zip(clamped, ys) if (p >= 0.5) == (y == 1)) / n

    # ECE across equal-width bins
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i
            for i, p in enumerate(clamped)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not idxs:
            continue
        bin_conf = sum(clamped[i] for i in idxs) / len(idxs)
        bin_acc = sum(ys[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(bin_conf - bin_acc)

    # AURC: sort by prediction confidence max(p, 1-p) descending; count misclassification risk
    ranked: List[Tuple[float, int]] = sorted(
        ((max(p, 1.0 - p), int((p >= 0.5) != (y == 1))) for p, y in zip(clamped, ys)),
        key=lambda item: item[0],
        reverse=True,
    )
    errors = 0
    risks: List[float] = []
    for k, (_, is_err) in enumerate(ranked, start=1):
        errors += is_err
        risks.append(errors / k)
    aurc = sum(risks) / n

    return CalibrationReport(
        count=n,
        ece=round(ece, 4),
        brier_score=round(brier, 4),
        aurc=round(aurc, 4),
        accuracy=round(acc, 4),
        mean_confidence=round(sum(clamped) / n, 4),
    )


def fit_temperature(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Grid-search optimal scalar temperature T minimizing NLL on dev split."""
    if not probs:
        return 1.0
    best_t = 1.0
    best_nll = float("inf")
    for step in range(5, 301, 5):  # T in [0.25, 15.0]
        t = step / 20.0
        nll = 0.0
        for p, y in zip(probs, labels):
            q = apply_temperature_scaling(p, t)
            q = min(1.0 - 1e-7, max(1e-7, q))
            nll += -(math.log(q) if y else math.log(1.0 - q))
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return round(best_t, 3)
