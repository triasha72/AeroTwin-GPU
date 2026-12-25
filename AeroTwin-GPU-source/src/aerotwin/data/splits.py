"""Deterministic group-disjoint dataset partitioning."""

import random
from collections.abc import Iterable


def split_groups(groups: Iterable[str], seed: int = 42) -> dict[str, list[str]]:
    """Approximate 70/15/15 split by unique simulation ID, never by time frame."""
    ids = sorted(set(groups))
    if len(ids) < 3 or any(not value.strip() for value in ids):
        raise ValueError("At least three distinct nonempty simulation IDs are required")
    random.Random(seed).shuffle(ids)
    n_val = max(1, round(0.15 * len(ids)))
    n_test = max(1, round(0.15 * len(ids)))
    return {
        "train": ids[: -n_val - n_test],
        "validation": ids[-n_val - n_test : -n_test],
        "test": ids[-n_test:],
    }
