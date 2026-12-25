"""Tiny synthetic HDF5 fixtures; not PDEBench measurements."""

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from aerotwin.data.inspection import inspect_hdf5
from aerotwin.data.manifest import build_manifest, verify_manifest
from aerotwin.data.normalization import fit_normalization, make_splits, normalize
from aerotwin.data.validation import iter_frames, validate_data


@pytest.fixture
def fixture(tmp_path: Path):
    # Non-square grid catches accidental x/y transposition. Channel 1 is constant.
    canonical = np.zeros((6, 4, 3, 2, 2), dtype=np.float64)
    for i in range(6):
        canonical[i, ..., 0] = np.arange(24).reshape(4, 3, 2) + i * 100
    canonical[..., 1] = 7
    with h5py.File(tmp_path / "fixture.h5", "w") as f:
        f["velocity"] = canonical.transpose(0, 1, 3, 2, 4)
        f["t"] = np.broadcast_to(np.arange(4), (6, 4))
    spec = {
        "sources": [
            {
                "id": "sample",
                "path": "fixture.h5",
                "field_key": "velocity",
                "axes": ["b", "t", "x", "y", "c"],
                "channels": ["u", "v"],
                "units": ["synthetic", "synthetic"],
                "source_url": "synthetic fixture",
                "version": "test",
                "license": "test only",
                "boundary_conditions": "synthetic",
                "time_description": "synthetic",
                "group_ids": ["a", "a", "b", "c", "d", "e"],
            }
        ]
    }
    return canonical, spec


def test_inspection_manifest_and_read(tmp_path, fixture):
    expected, spec = fixture
    inventory = inspect_hdf5(tmp_path / "fixture.h5")
    assert {row["key"] for row in inventory} == {"velocity", "t"}
    manifest = build_manifest(tmp_path, spec)
    assert manifest["sources"][0]["shape"] == [6, 4, 2, 3, 2]
    assert len(manifest["sources"][0]["sha256"]) == 64
    verify_manifest(tmp_path, manifest)
    actual = np.concatenate(list(iter_frames(tmp_path, manifest["sources"][0], 1, 3)))
    np.testing.assert_array_equal(actual, expected[1])
    assert validate_data(tmp_path, manifest, 2) == {"trajectories": 6, "frames": 24, "values": 288}


def test_group_split_and_train_only_stats(tmp_path, fixture):
    expected, spec = fixture
    manifest = build_manifest(tmp_path, spec)
    splits = make_splits(manifest, 42)
    assert make_splits(manifest, 42) == splits
    members = splits["trajectories"]
    assert len(set.union(*(set(v) for v in members.values()))) == 6
    assert sum(map(len, members.values())) == 6
    assert any({"sample:0", "sample:1"} <= set(part) for part in members.values())
    stats = fit_normalization(tmp_path, manifest, splits, 3)
    ids = [int(i.split(":")[1]) for i in members["train"]]
    training = expected[ids].reshape(-1, 2)
    np.testing.assert_allclose(stats["mean"], training.mean(axis=0))
    np.testing.assert_allclose(stats["std"], training.std(axis=0))
    assert stats["count_per_channel"] == len(training)
    assert stats["constant_channels"] == ["v"]
    assert stats["scale"][1] == 1.0
    normalized = normalize(training, stats)
    np.testing.assert_allclose(normalized.mean(axis=0), [0, 0], atol=1e-12)
    np.testing.assert_allclose(normalized.std(axis=0), [1, 0])
    assert stats["fit_trajectories"] == sorted(members["train"])


def test_reject_corruption_and_nonfinite(tmp_path, fixture):
    _, spec = fixture
    manifest = build_manifest(tmp_path, spec)
    with h5py.File(tmp_path / "fixture.h5", "r+") as f:
        f["velocity"][0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Manifest"):
        verify_manifest(tmp_path, manifest)
    changed = build_manifest(tmp_path, spec)
    with pytest.raises(ValueError, match="Nonfinite"):
        validate_data(tmp_path, changed)


def test_invalid_group_and_axes(tmp_path, fixture):
    _, spec = fixture
    source = spec["sources"][0]
    source["group_ids"] = ["only-one"] * 6
    manifest = build_manifest(tmp_path, spec)
    with pytest.raises(ValueError, match="three"):
        make_splits(manifest)
    source["axes"] = ["b", "t", "x", "x", "c"]
    with pytest.raises(ValueError, match="axes|Use exactly"):
        build_manifest(tmp_path, spec)


def test_reject_duplicate_content(tmp_path, fixture):
    _, spec = fixture
    spec["sources"].append({**spec["sources"][0], "id": "duplicate"})
    with pytest.raises(ValueError, match="Duplicate"):
        build_manifest(tmp_path, spec)


def test_reject_split_tampering(tmp_path, fixture):
    _, spec = fixture
    manifest = build_manifest(tmp_path, spec)
    splits = make_splits(manifest)
    splits["trajectories"]["train"].append(splits["trajectories"]["test"][0])
    with pytest.raises(ValueError, match="Splits"):
        fit_normalization(tmp_path, manifest, splits)


def test_cli_prepare(tmp_path, fixture):
    _, spec = fixture
    specification = tmp_path / "spec.json"
    specification.write_text(json.dumps(spec))
    output = tmp_path / "prepared"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "aerotwin.data",
            "prepare",
            "--root",
            str(tmp_path),
            "--spec",
            str(specification),
            "--output",
            str(output),
            "--chunk-frames",
            "2",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert {p.name for p in output.iterdir()} == {
        "manifest.json",
        "validation.json",
        "splits.json",
        "normalization.json",
    }
    assert json.loads((output / "validation.json").read_text())["trajectories"] == 6


def test_single_trajectory_file_layout(tmp_path, fixture):
    expected, spec = fixture
    with h5py.File(tmp_path / "single.h5", "w") as f:
        f["velocity"] = expected[0]
    src = {
        **spec["sources"][0],
        "path": "single.h5",
        "axes": ["t", "y", "x", "c"],
        "group_ids": ["one"],
    }
    manifest = build_manifest(tmp_path, {"sources": [src]})
    actual = np.concatenate(list(iter_frames(tmp_path, manifest["sources"][0], 0)))
    np.testing.assert_array_equal(actual, expected[0])


def test_reject_path_escape(tmp_path, fixture):
    _, spec = fixture
    spec["sources"][0]["path"] = "../outside.h5"
    with pytest.raises(ValueError, match="escapes"):
        build_manifest(tmp_path, spec)


def test_time_and_completion_validation(tmp_path, fixture):
    _, spec = fixture
    spec["sources"][0]["time_key"] = "t"
    spec["sources"][0]["completion_attribute"] = "latestIndex"
    with h5py.File(tmp_path / "fixture.h5", "r+") as f:
        f.attrs["latestIndex"] = 2
    with pytest.raises(ValueError, match="Completion"):
        build_manifest(tmp_path, spec)
    with h5py.File(tmp_path / "fixture.h5", "r+") as f:
        f.attrs["latestIndex"] = 3
        f["t"][0, 1] = 0
    manifest = build_manifest(tmp_path, spec)
    with pytest.raises(ValueError, match="Invalid time"):
        validate_data(tmp_path, manifest)
    with h5py.File(tmp_path / "fixture.h5", "r+") as f:
        f["t"][0, 1] = 1
    assert validate_data(tmp_path, build_manifest(tmp_path, spec))["trajectories"] == 6
