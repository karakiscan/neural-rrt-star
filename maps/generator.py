"""Random 64x64 occupancy-grid generator.

All maps follow the convention in common/config.py: uint8, 1 = obstacle,
(row, col) indexing.

Map kinds:
    "shapes"  random rectangles and circles, 10-30% obstacle density (Step 1)
    "maze"    hook for later
    "narrow"  hook for later (narrow-passage maps)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from common.config import MAP_DTYPE, MAP_SIZE, OBSTACLE
from common.utils import empty_map

DENSITY_RANGE: Tuple[float, float] = (0.10, 0.30)
RECT_SIDE_RANGE: Tuple[int, int] = (4, 16)    # rectangle side length, cells
CIRCLE_RADIUS_RANGE: Tuple[int, int] = (3, 8)  # circle radius, cells


def _add_rectangle(grid: np.ndarray, rng: np.random.Generator) -> None:
    size = grid.shape[0]
    h = rng.integers(RECT_SIDE_RANGE[0], RECT_SIDE_RANGE[1] + 1)
    w = rng.integers(RECT_SIDE_RANGE[0], RECT_SIDE_RANGE[1] + 1)
    r0 = rng.integers(0, size - h + 1)
    c0 = rng.integers(0, size - w + 1)
    grid[r0:r0 + h, c0:c0 + w] = OBSTACLE


def _add_circle(grid: np.ndarray, rng: np.random.Generator) -> None:
    size = grid.shape[0]
    rad = rng.integers(CIRCLE_RADIUS_RANGE[0], CIRCLE_RADIUS_RANGE[1] + 1)
    cr, cc = rng.integers(0, size, size=2)
    rows, cols = np.ogrid[:size, :size]
    # cell centres at (r + 0.5, c + 0.5)
    mask = (rows + 0.5 - (cr + 0.5)) ** 2 + (cols + 0.5 - (cc + 0.5)) ** 2 <= rad ** 2
    grid[mask] = OBSTACLE


def shapes_map(rng: np.random.Generator, size: int = MAP_SIZE,
               density_range: Tuple[float, float] = DENSITY_RANGE) -> np.ndarray:
    """Add random rectangles and circles until a random target density is reached."""
    grid = empty_map(size)
    target = rng.uniform(*density_range)
    while grid.mean() < target:
        if rng.random() < 0.5:
            _add_rectangle(grid, rng)
        else:
            _add_circle(grid, rng)
    # The last shape can overshoot; if it went past the upper bound, start over.
    if grid.mean() > density_range[1]:
        return shapes_map(rng, size, density_range)
    return grid


def maze_map(rng: np.random.Generator, size: int = MAP_SIZE) -> np.ndarray:
    raise NotImplementedError("maze maps come later")


def narrow_passage_map(rng: np.random.Generator, size: int = MAP_SIZE) -> np.ndarray:
    raise NotImplementedError("narrow-passage maps come later")


GENERATORS = {
    "shapes": shapes_map,
    "maze": maze_map,
    "narrow": narrow_passage_map,
}


def generate_map(kind: str, rng: np.random.Generator, size: int = MAP_SIZE) -> np.ndarray:
    grid = GENERATORS[kind](rng, size)
    assert grid.dtype == MAP_DTYPE
    return grid
