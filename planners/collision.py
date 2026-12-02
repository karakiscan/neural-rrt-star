"""Collision checks for continuous points on an occupancy grid.

Points are continuous (row, col) floats; the point (r, c) lies in cell
(floor(r), floor(c)). A segment is checked with a Bresenham-style line over the
cells between its two end cells. As in maps/astar.py, a diagonal step between
two cells is only allowed when both cells it squeezes between are free, so a
segment can never slip through the corner where two obstacles touch.
"""

from __future__ import annotations

import numpy as np

from common.config import FREE


def bresenham(r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
    """Cells on the line from (r0, c0) to (r1, c1), inclusive, as an (n, 2) int array.

    Takes max(|dr|, |dc|) unit steps along the major axis and rounds the minor
    axis, which is what Bresenham's algorithm produces.
    """
    n = max(abs(r1 - r0), abs(c1 - c0))
    if n == 0:
        return np.array([[r0, c0]], dtype=np.int64)
    t = np.arange(n + 1) / n
    rows = np.floor(r0 + t * (r1 - r0) + 0.5).astype(np.int64)
    cols = np.floor(c0 + t * (c1 - c0) + 0.5).astype(np.int64)
    return np.stack([rows, cols], axis=1)


def point_free(grid: np.ndarray, p) -> bool:
    r, c = int(np.floor(p[0])), int(np.floor(p[1]))
    h, w = grid.shape
    return 0 <= r < h and 0 <= c < w and grid[r, c] == FREE


def segment_free(grid: np.ndarray, p0, p1) -> bool:
    """True if the straight segment p0 -> p1 stays on free cells."""
    r0, c0 = int(np.floor(p0[0])), int(np.floor(p0[1]))
    r1, c1 = int(np.floor(p1[0])), int(np.floor(p1[1]))
    cells = bresenham(r0, c0, r1, c1)
    h, w = grid.shape
    if (cells.min() < 0) or (cells[:, 0].max() >= h) or (cells[:, 1].max() >= w):
        return False
    if (grid[cells[:, 0], cells[:, 1]] != FREE).any():
        return False
    # Diagonal steps: both side cells must be free (no corner cutting).
    d = np.diff(cells, axis=0)
    diag = (d[:, 0] != 0) & (d[:, 1] != 0)
    if diag.any():
        prev = cells[:-1][diag]
        step = d[diag]
        if (grid[prev[:, 0] + step[:, 0], prev[:, 1]] != FREE).any():
            return False
        if (grid[prev[:, 0], prev[:, 1] + step[:, 1]] != FREE).any():
            return False
    return True
