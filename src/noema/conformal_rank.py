"""Exact bounded split-conformal rank, independent of the tensor runtime."""
from fractions import Fraction
import math
from typing import Iterable


def bounded_conformal_threshold(scores: Iterable[float], alpha: float) -> float:
    """Use the kth order statistic, or full score support when k > n."""
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between zero and one")
    values = sorted(float(score) for score in scores)
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in values):
        raise ValueError("nonconformity scores must be finite and in [0,1]")
    n = len(values)
    k = math.ceil((n + 1) * (1 - Fraction(str(alpha))))
    # A score of 1 is the full prediction set for 1 - class probability.
    return 1.0 if k > n else values[k - 1]
