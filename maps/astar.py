"""8-connected A* on an occupancy grid, Euclidean step cost.

Moves: 4 straight (cost 1) and 4 diagonal (cost sqrt(2)). A diagonal move is
only allowed when both straight cells it passes between are free, so a path
never squeezes through the corner where two obstacles touch.

The heuristic is the octile distance, which is admissible and consistent for
these moves, so the returned path length is optimal on the 8-connected grid.
"""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np

from common.config import FREE

Cell = Tuple[int, int]  # (row, col)

SQRT2 = math.sqrt(2.0)
MOVES = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2)]


def octile(a: Cell, b: Cell) -> float:
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (dr + dc) + (SQRT2 - 2.0) * min(dr, dc)


def astar(grid: np.ndarray, start: Cell, goal: Cell) -> Tuple[Optional[List[Cell]], float]:
    """Return (path, length). path is a list of (row, col) cells from start to
    goal, or None (with length inf) if the goal can't be reached."""
    h, w = grid.shape
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    if grid[start] != FREE or grid[goal] != FREE:
        return None, math.inf

    free = grid == FREE
    g = np.full((h, w), np.inf)
    parent = np.full((h, w, 2), -1, dtype=np.int32)
    closed = np.zeros((h, w), dtype=bool)
    g[start] = 0.0
    heap = [(octile(start, goal), 0.0, start)]

    while heap:
        _, gc, cur = heapq.heappop(heap)
        if closed[cur]:
            continue
        if cur == goal:
            break
        closed[cur] = True
        r, c = cur
        for dr, dc, cost in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or not free[nr, nc] or closed[nr, nc]:
                continue
            if dr and dc and not (free[r + dr, c] and free[r, c + dc]):
                continue  # no corner cutting
            ng = gc + cost
            if ng < g[nr, nc]:
                g[nr, nc] = ng
                parent[nr, nc] = (r, c)
                heapq.heappush(heap, (ng + octile((nr, nc), goal), ng, (nr, nc)))
    else:
        return None, math.inf

    path = [goal]
    while path[-1] != start:
        pr, pc = parent[path[-1]]
        path.append((int(pr), int(pc)))
    path.reverse()
    return path, float(g[goal])


def path_length(path: List[Cell]) -> float:
    pts = np.asarray(path, dtype=float)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
