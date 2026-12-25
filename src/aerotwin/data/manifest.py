"""Explicit, checksum-backed source and trajectory manifest."""

import hashlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def source_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not relative:
        raise ValueError("Source paths must be relative to the data root")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Source path escapes the data root")
    return resolved


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strings(value: Any, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(f"{label} must be a nonempty list of nonempty strings")
    return list(value)


def build_manifest(root: Path, specification: dict[str, Any]) -> dict[str, Any]:
    """Validate explicit metadata and record a portable source inventory.

    Each source maps one dataset to named axes. Group IDs are provided by the
    caller after confirming simulation identities; equal IDs always stay together.
    """
    if not isinstance(specification.get("sources"), list) or not specification["sources"]:
        raise ValueError("Specify at least one source")
    result: list[dict[str, Any]] = []
    known_sources: set[str] = set()
    known_digests: set[tuple[str, str]] = set()
    common: tuple[Any, ...] | None = None
    for source in specification["sources"]:
        if not isinstance(source, dict):
            raise ValueError("Each source must be an object")
        for name in (
            "id",
            "path",
            "source_url",
            "version",
            "license",
            "field_key",
            "boundary_conditions",
            "time_description",
        ):
            if not isinstance(source.get(name), str) or not source[name].strip():
                raise ValueError(f"Missing or invalid source {name}")
        if any(
            "REPLACE:" in str(source.get(name, ""))
            for name in (
                "version",
                "license",
                "units",
                "boundary_conditions",
                "time_description",
                "group_ids",
            )
        ):
            raise ValueError("Replace example metadata placeholders with verified information")
        if source["id"] in known_sources or ":" in source["id"]:
            raise ValueError("Source IDs must be unique and cannot contain ':'")
        known_sources.add(source["id"])
        axes = _strings(source.get("axes"), "axes")
        required = set("tyxc") | ({"b"} if len(axes) == 5 else set())
        if len(axes) not in (4, 5) or set(axes) != required or len(set(axes)) != len(axes):
            raise ValueError("Use exactly t,y,x,c with optional b trajectory axis")
        channels = _strings(source.get("channels"), "channels")
        units = _strings(source.get("units"), "units")
        if len(set(channels)) != len(channels) or len(units) != len(channels):
            raise ValueError("Channel names must be unique, with one unit per channel")
        path = source_path(root, source["path"])
        checksum = sha256_file(path)
        identity = (checksum, source["field_key"])
        if identity in known_digests:
            raise ValueError("Duplicate file contents and field key")
        known_digests.add(identity)
        with h5py.File(path, "r") as handle:
            field = handle[source["field_key"]]
            if not isinstance(field, h5py.Dataset) or field.shape is None:
                raise ValueError("field_key must identify a non-null HDF5 dataset")
            shape = tuple(int(n) for n in field.shape)
            dtype = str(field.dtype)
            if not np.issubdtype(field.dtype, np.number) or np.issubdtype(
                field.dtype, np.complexfloating
            ):
                raise ValueError("Field must have a real numeric dtype")
        if len(shape) != len(axes) or any(n <= 0 for n in shape):
            raise ValueError("Field rank/shape does not match axes")
        if shape[axes.index("c")] != len(channels):
            raise ValueError("Channel count does not match field shape")
        if shape[axes.index("t")] < 2:
            raise ValueError("At least two time steps are required")
        groups = _strings(source.get("group_ids"), "group_ids")
        n_trajectories = shape[axes.index("b")] if "b" in axes else 1
        if len(groups) != n_trajectories:
            raise ValueError("Provide one group ID per trajectory, in file order")
        optional: dict[str, Any] = {}
        if "time_key" in source:
            time_key = source["time_key"]
            if not isinstance(time_key, str) or not time_key.strip():
                raise ValueError("time_key must be a nonempty string")
            with h5py.File(path, "r") as handle:
                times = handle[time_key]
                nt = shape[axes.index("t")]
                if not isinstance(times, h5py.Dataset) or times.shape not in (
                    (nt,),
                    (n_trajectories, nt),
                ):
                    raise ValueError("Time dataset must have shape (t,) or (b,t)")
                if not np.issubdtype(times.dtype, np.number) or np.issubdtype(
                    times.dtype, np.complexfloating
                ):
                    raise ValueError("Time coordinates must be real numeric values")
            optional["time_key"] = time_key
        if "completion_attribute" in source:
            attribute = source["completion_attribute"]
            if not isinstance(attribute, str) or not attribute.strip():
                raise ValueError("completion_attribute must be a nonempty string")
            with h5py.File(path, "r") as handle:
                value = handle.attrs.get(attribute)
                if not isinstance(value, (int, np.integer)) or int(value) != (
                    shape[axes.index("t")] - 1
                ):
                    raise ValueError("Completion attribute does not match last time index")
            optional["completion_attribute"] = attribute
        signature = (
            tuple(channels),
            tuple(units),
            shape[axes.index("y")],
            shape[axes.index("x")],
            source["boundary_conditions"],
        )
        if common is None:
            common = signature
        elif common != signature:
            raise ValueError("Sources must share channel semantics, grid and boundary description")
        result.append(
            {
                **{
                    key: source[key]
                    for key in (
                        "id",
                        "path",
                        "source_url",
                        "version",
                        "license",
                        "field_key",
                        "boundary_conditions",
                        "time_description",
                    )
                },
                **optional,
                "axes": axes,
                "channels": channels,
                "units": units,
                "group_ids": groups,
                "shape": list(shape),
                "dtype": dtype,
                "sha256": checksum,
                "size_bytes": path.stat().st_size,
                "trajectories": [
                    {"id": f"{source['id']}:{i}", "index": i, "group": group}
                    for i, group in enumerate(groups)
                ],
            }
        )
    return {"schema_version": 1, "sources": result}


def verify_manifest(root: Path, manifest: dict[str, Any]) -> None:
    """Rebuild from source metadata and reject changed or edited inventory."""
    if manifest.get("schema_version") != 1 or build_manifest(root, manifest) != manifest:
        raise ValueError("Manifest does not match current source contents or metadata")
