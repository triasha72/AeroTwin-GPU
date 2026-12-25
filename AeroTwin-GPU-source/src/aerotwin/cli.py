"""Dependency-free numerical smoke test; not an ML benchmark."""

import argparse
import json

from aerotwin.evaluation.metrics import relative_l2
from aerotwin.physics.stencil import laplacian_periodic, manufactured_case


def smoke(grid: int) -> dict[str, str | int | float]:
    field, exact, dx = manufactured_case(grid)
    result = laplacian_periodic(field, dx, dx)
    return {
        "experiment": "manufactured_periodic_laplacian_cpu",
        "grid": grid,
        "relative_l2": relative_l2(
            [p for row in result for p in row], [t for row in exact for t in row]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(smoke(args.grid), indent=2))


if __name__ == "__main__":
    main()
