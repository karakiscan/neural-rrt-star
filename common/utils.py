"""Shared helpers: seeding, map creation/validation, plotting."""

from __future__ import annotations

import os
import random
from typing import Iterable, Optional, Tuple

import numpy as np

from common.config import DEFAULT_SEED, FREE, MAP_DTYPE, MAP_SIZE, OBSTACLE

Point = Tuple[float, float]  # (row, col)


def set_seed(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Seed Python, NumPy and (if installed) PyTorch. Returns a NumPy Generator."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)


def empty_map(size: int = MAP_SIZE) -> np.ndarray:
    """Return a size x size map with no obstacles."""
    return np.full((size, size), FREE, dtype=MAP_DTYPE)


def validate_map(grid: np.ndarray) -> None:
    """Raise ValueError if grid breaks the map convention."""
    if not isinstance(grid, np.ndarray) or grid.ndim != 2:
        raise ValueError("map must be a 2D numpy array")
    if grid.dtype != MAP_DTYPE:
        raise ValueError(f"map dtype must be {np.dtype(MAP_DTYPE)}, got {grid.dtype}")
    if not np.isin(grid, (FREE, OBSTACLE)).all():
        raise ValueError("map values must be 0 (free) or 1 (obstacle)")


def in_bounds(grid: np.ndarray, p: Point) -> bool:
    r, c = p
    return 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]


def is_free(grid: np.ndarray, p: Point) -> bool:
    """True if point p (row, col) is inside the map and on a free cell."""
    if not in_bounds(grid, p):
        return False
    return grid[int(p[0]), int(p[1])] == FREE


def plot_map(
    grid: np.ndarray,
    start: Optional[Point] = None,
    goal: Optional[Point] = None,
    path: Optional[Iterable[Point]] = None,
    title: str = "",
    ax=None,
):
    """Plot a map with optional start, goal and path. Returns the axes.

    Obstacles are black, free space is white. Points are (row, col); we use
    imshow with origin='upper', so row 0 is at the top.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(grid, cmap="gray_r", vmin=0, vmax=1, origin="upper",
              extent=(0, grid.shape[1], grid.shape[0], 0))
    if path is not None:
        pts = np.asarray(list(path), dtype=float)
        if len(pts):
            ax.plot(pts[:, 1], pts[:, 0], "-", color="tab:blue", lw=2, label="path")
    if start is not None:
        ax.plot(start[1], start[0], "o", color="tab:green", ms=8, label="start")
    if goal is not None:
        ax.plot(goal[1], goal[0], "*", color="tab:red", ms=12, label="goal")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    if title:
        ax.set_title(title)
    if start is not None or goal is not None or path is not None:
        ax.legend(loc="upper right", fontsize=8)
    return ax
