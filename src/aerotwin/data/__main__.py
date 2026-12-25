"""CLI for HDF5 inventory and reproducible data preparation."""

import argparse
import json
from pathlib import Path
from typing import Any

from aerotwin.data.inspection import inspect_metadata
from aerotwin.data.manifest import build_manifest
from aerotwin.data.normalization import fit_normalization, make_splits
from aerotwin.data.validation import validate_data


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="List HDF5 datasets without loading arrays")
    inspect.add_argument("path", type=Path)
    prepare = commands.add_parser("prepare", help="Validate, split and fit train-only statistics")
    prepare.add_argument("--root", type=Path, required=True)
    prepare.add_argument("--spec", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--chunk-frames", type=int, default=4)
    args = parser.parse_args()
    if args.command == "inspect":
        print(json.dumps(inspect_metadata(args.path), indent=2))
        return
    if args.output.exists():
        parser.error("Output directory already exists; choose a fresh path")
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    manifest = build_manifest(args.root, spec)
    report = validate_data(args.root, manifest, args.chunk_frames)
    splits = make_splits(manifest, args.seed)
    stats = fit_normalization(args.root, manifest, splits, args.chunk_frames)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("manifest", manifest),
        ("validation", report),
        ("splits", splits),
        ("normalization", stats),
    ):
        _write(args.output / f"{name}.json", value)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
