"""Reference periodic finite differences on uniform, endpoint-excluded grids."""

import math
from collections.abc import Sequence

Field = Sequence[Sequence[float]]


def _shape(field: Field) -> tuple[int, int]:
    ny = len(field)
    nx = len(field[0]) if ny else 0
    if ny < 3 or nx < 3 or any(len(row) != nx for row in field):
        raise ValueError("Field must be rectangular with at least 3 points per axis")
    if any(not math.isfinite(value) for row in field for value in row):
        raise ValueError("Field must contain finite values")
    return ny, nx


def laplacian_periodic(field: Field, dx: float, dy: float) -> list[list[float]]:
    """Second-order centered Laplacian, array order [y][x]."""
    ny, nx = _shape(field)
    if not all(math.isfinite(step) and step > 0 for step in (dx, dy)):
        raise ValueError("Grid spacings must be finite and positive")
    return [
        [
            (field[y][(x + 1) % nx] - 2 * field[y][x] + field[y][(x - 1) % nx]) / dx**2
            + (field[(y + 1) % ny][x] - 2 * field[y][x] + field[(y - 1) % ny][x]) / dy**2
            for x in range(nx)
        ]
        for y in range(ny)
    ]


def manufactured_case(n: int) -> tuple[list[list[float]], list[list[float]], float]:
    """Analytical periodic field sin(x) cos(y) and its exact Laplacian."""
    if n < 3:
        raise ValueError("Grid must have at least 3 points per axis")
    step = 2 * math.pi / n
    field = [[math.sin(x * step) * math.cos(y * step) for x in range(n)] for y in range(n)]
    return field, [[-2 * value for value in row] for row in field], step
