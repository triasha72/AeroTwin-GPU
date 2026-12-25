"""Inspect HDF5 metadata without reading field arrays."""

from pathlib import Path
from typing import Any

import h5py


def inspect_hdf5(path: Path) -> list[dict[str, Any]]:
    """Return dataset paths, shapes, dtypes and storage chunks."""
    datasets: list[dict[str, Any]] = []
    with h5py.File(path, "r") as handle:

        def visit(name: str, item: Any) -> None:
            if isinstance(item, h5py.Dataset):
                datasets.append(
                    {
                        "key": name,
                        "shape": list(item.shape) if item.shape is not None else None,
                        "dtype": str(item.dtype),
                        "chunks": list(item.chunks) if item.chunks else None,
                    }
                )

        handle.visititems(visit)
    return datasets


def inspect_metadata(path: Path) -> dict[str, Any]:
    """Include a bounded preview of root attributes such as config/latestIndex."""
    with h5py.File(path, "r") as handle:
        attributes = {str(key): str(value)[:4096] for key, value in handle.attrs.items()}
    return {"datasets": inspect_hdf5(path), "root_attributes_preview": attributes}
