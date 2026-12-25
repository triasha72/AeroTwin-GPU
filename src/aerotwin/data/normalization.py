"""Streaming, population channel statistics fit only on training trajectories."""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aerotwin.data.manifest import verify_manifest
from aerotwin.data.splits import split_groups
from aerotwin.data.validation import iter_frames


def make_splits(manifest: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """Split by physical simulation group before windows or normalization."""
    trajectories = [t for source in manifest["sources"] for t in source["trajectories"]]
    groups = split_groups([t["group"] for t in trajectories], seed)
    return {
        "seed": seed,
        "groups": groups,
        "trajectories": {
            part: [t["id"] for t in trajectories if t["group"] in ids]
            for part, ids in groups.items()
        },
    }


def fit_normalization(
    root: Path, manifest: dict[str, Any], splits: dict[str, Any], chunk_frames: int = 4
) -> dict[str, Any]:
    """Compute FP64 channel means/stds via merged centered moments."""
    verify_manifest(root, manifest)
    if make_splits(manifest, splits["seed"]) != splits:
        raise ValueError("Splits must match the deterministic group split")
    train = set(splits["trajectories"]["train"])
    count = 0
    channels = manifest["sources"][0]["channels"]
    mean = np.zeros(len(channels), dtype=np.float64)
    m2 = np.zeros_like(mean)
    for source in manifest["sources"]:
        for trajectory in source["trajectories"]:
            if trajectory["id"] not in train:
                continue
            for chunk in iter_frames(root, source, trajectory["index"], chunk_frames):
                points = chunk.reshape(-1, len(channels))
                if not np.isfinite(points).all():
                    raise ValueError(f"Nonfinite training data in {trajectory['id']}")
                n = points.shape[0]
                batch_mean = points.mean(axis=0)
                delta = batch_mean - mean
                m2 += ((points - batch_mean) ** 2).sum(axis=0) + delta**2 * count * n / (count + n)
                mean += delta * n / (count + n)
                count += n
    if not count or not np.isfinite(mean).all() or not np.isfinite(m2).all():
        raise ValueError("Invalid or empty training statistics")
    std = np.sqrt(np.maximum(m2 / count, 0))
    return {
        "channels": channels,
        "count_per_channel": count,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "scale": np.where(std == 0, 1.0, std).tolist(),
        "constant_channels": [
            name for name, value in zip(channels, std, strict=True) if value == 0
        ],
        "fit_trajectories": sorted(train),
    }


def normalize(values: NDArray[np.float64], stats: dict[str, Any]) -> NDArray[np.float64]:
    """Apply stored channel statistics; never refit on evaluation data."""
    mean = np.asarray(stats["mean"], dtype=np.float64)
    scale = np.asarray(stats["scale"], dtype=np.float64)
    if (
        values.ndim < 1
        or mean.ndim != 1
        or scale.shape != mean.shape
        or values.shape[-1] != len(mean)
        or not np.isfinite(values).all()
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid values or normalization statistics")
    result: NDArray[np.float64] = (values - mean) / scale
    return result
