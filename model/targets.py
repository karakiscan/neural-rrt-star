"""Training targets and evaluation helpers built on grid distances.

The dataset's path_masks hold the one path A* happened to return. On an
8-connected grid there are usually many equally short paths, and on some maps
going round an obstacle on the left or on the right costs almost the same. A
single path as the target then punishes the network for marking an equally good
route. near_optimal_mask instead marks every free cell that lies on *some* path
at most (1 + slack) times the optimal length:

    d_start(c) + d_goal(c) <= (1 + slack) * L*

where d_start / d_goal are shortest distances on the same 8-connected,
no-corner-cutting grid A* uses (maps/astar.py).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from common.config import FREE

SQRT2 = float(np.sqrt(2.0))


def grid_graph(free: np.ndarray):
    """Sparse graph of the free cells with A*'s moves and costs (no corner cutting)."""
    h, w = free.shape
    idx = np.arange(h * w).reshape(h, w)
    rows, cols, costs = [], [], []
    for dr, dc, cost in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, SQRT2), (1, -1, SQRT2)):
        r0, r1 = max(0, -dr), h - max(0, dr)
        c0, c1 = max(0, -dc), w - max(0, dc)
        a = free[r0:r1, c0:c1]
        b = free[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        ok = a & b
        if dr and dc:  # both straight cells next to the diagonal must be free
            ok &= free[r0 + dr:r1 + dr, c0:c1] & free[r0:r1, c0 + dc:c1 + dc]
        src = idx[r0:r1, c0:c1][ok]
        dst = idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc][ok]
        rows.append(src)
        cols.append(dst)
        costs.append(np.full(len(src), cost))
    r, c, d = np.concatenate(rows), np.concatenate(cols), np.concatenate(costs)
    return coo_matrix((d, (r, c)), shape=(h * w, h * w)).tocsr()


def distances(free: np.ndarray, start, goal) -> tuple[np.ndarray, np.ndarray]:
    """Shortest 8-connected distances from start and from goal to every cell (inf if unreachable)."""
    h, w = free.shape
    s = int(start[0]) * w + int(start[1])
    g = int(goal[0]) * w + int(goal[1])
    d = dijkstra(grid_graph(free), directed=False, indices=[s, g])
    return d[0].reshape(h, w), d[1].reshape(h, w)


def near_optimal_mask(grid: np.ndarray, start, goal, slack: float = 0.02) -> np.ndarray:
    """uint8 mask of cells on some path no longer than (1 + slack) x optimal."""
    ds, dg = distances(grid == FREE, start, goal)
    opt = ds[int(goal[0]), int(goal[1])]
    if not np.isfinite(opt):
        return np.zeros(grid.shape, np.uint8)
    return (ds + dg <= opt * (1 + slack) + 1e-6).astype(np.uint8)


def heat_connected(grid: np.ndarray, heat: np.ndarray, start, goal, threshold: float) -> bool:
    """True if start and goal lie in one 8-connected region of free cells with heat > threshold."""
    region = (heat > threshold) & (grid == FREE)
    s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    region[s] = region[g] = True  # the endpoints themselves always count
    labels, _ = ndimage.label(region, structure=np.ones((3, 3)))
    return bool(labels[s] == labels[g])


def band_path_ratio(grid: np.ndarray, heat: np.ndarray, start, goal, opt_len: float,
                    threshold: float = 0.05) -> float:
    """Length of the shortest path that stays inside the heat band (heat > threshold),
    divided by the optimal length. 1.0: the band contains an optimal path;
    inf: the band does not connect start and goal."""
    band = (heat > threshold) & (grid == FREE)
    s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    band[s] = band[g] = True
    ds, _ = distances(band, s, g)
    return float(ds[g] / opt_len)
