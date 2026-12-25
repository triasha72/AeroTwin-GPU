"""Scalar metrics with explicit behavior for degenerate targets."""

import math
from collections.abc import Sequence


def relative_l2(prediction: Sequence[float], target: Sequence[float]) -> float:
    """Compute ||prediction-target||₂ / ||target||₂; zero target is undefined."""
    if not prediction or len(prediction) != len(target):
        raise ValueError("Inputs must be nonempty and have identical lengths")
    if any(not math.isfinite(v) for v in (*prediction, *target)):
        raise ValueError("Inputs must be finite")
    norm = math.hypot(*target)
    if norm == 0:
        raise ValueError("Relative L2 is undefined for a zero-norm target")
    return math.hypot(*(p - t for p, t in zip(prediction, target, strict=True))) / norm
