"""Frame-chunked validation and canonical channel-last trajectory reads."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from aerotwin.data.manifest import source_path, verify_manifest


def iter_frames(
    root: Path, source: dict[str, Any], index: int, chunk_frames: int = 4
) -> Iterator[NDArray[np.float64]]:
    """Read one trajectory in canonical (time, y, x, channel) order."""
    if chunk_frames <= 0:
        raise ValueError("chunk_frames must be positive")
    axes = source["axes"]
    if not 0 <= index < len(source["group_ids"]):
        raise ValueError("Trajectory index out of range")
    with h5py.File(source_path(root, source["path"]), "r") as handle:
        field = handle[source["field_key"]]
        time_count = source["shape"][axes.index("t")]
        remaining = [axis for axis in axes if axis != "b"]
        permutation = [remaining.index(axis) for axis in "tyxc"]
        for start in range(0, time_count, chunk_frames):
            selection: list[int | slice] = [slice(None)] * len(axes)
            if "b" in axes:
                selection[axes.index("b")] = index
            selection[axes.index("t")] = slice(start, min(start + chunk_frames, time_count))
            array = np.asarray(field[tuple(selection)], dtype=np.float64)
            yield np.transpose(array, permutation)


def validate_data(root: Path, manifest: dict[str, Any], chunk_frames: int = 4) -> dict[str, int]:
    """Scan every declared trajectory; fail closed on missing/nonfinite values."""
    verify_manifest(root, manifest)
    count = frames = values = 0
    for source in manifest["sources"]:
        for trajectory in source["trajectories"]:
            if "time_key" in source:
                with h5py.File(source_path(root, source["path"]), "r") as handle:
                    coordinates = handle[source["time_key"]]
                    time = np.asarray(
                        coordinates[:]
                        if coordinates.ndim == 1
                        else coordinates[trajectory["index"], :],
                        dtype=np.float64,
                    )
                    if not np.isfinite(time).all() or not (np.diff(time) > 0).all():
                        raise ValueError(f"Invalid time coordinates in {trajectory['id']}")
            count += 1
            for chunk in iter_frames(root, source, trajectory["index"], chunk_frames):
                if not np.isfinite(chunk).all():
                    raise ValueError(f"Nonfinite data in trajectory {trajectory['id']}")
                frames += chunk.shape[0]
                values += chunk.size
    return {"trajectories": count, "frames": frames, "values": values}
