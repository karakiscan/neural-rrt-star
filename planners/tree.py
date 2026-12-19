"""Tree storage, nearest-node search and the result record shared by RRT and RRT*."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree


class NodeIndex:
    """Growing set of 2D points with fast nearest / radius queries.

    A cKDTree can't take inserts, so we keep a KD-tree over the first `n_built`
    points and brute-force the few points added since. The KD-tree is rebuilt
    once that tail grows past ~25% of the tree, so each query stays fast and
    rebuilds cost O(n log n) amortised.
    """

    def __init__(self, capacity: int = 1024):
        self.pts = np.empty((capacity, 2))
        self.n = 0
        self.kd: Optional[cKDTree] = None
        self.n_built = 0

    def add(self, p) -> int:
        if self.n == len(self.pts):
            self.pts = np.concatenate([self.pts, np.empty_like(self.pts)])
        self.pts[self.n] = p
        self.n += 1
        if self.n - self.n_built > max(32, self.n_built // 4):
            self.kd = cKDTree(self.pts[:self.n])
            self.n_built = self.n
        return self.n - 1

    def nearest(self, p) -> int:
        best_i, best_d = -1, math.inf
        if self.kd is not None:
            best_d, best_i = self.kd.query(p)
        if self.n > self.n_built:
            tail = self.pts[self.n_built:self.n]
            d = np.hypot(tail[:, 0] - p[0], tail[:, 1] - p[1])
            j = int(np.argmin(d))
            if d[j] < best_d:
                best_i, best_d = self.n_built + j, d[j]
        return int(best_i)

    def within(self, p, radius: float) -> np.ndarray:
        idx = []
        if self.kd is not None:
            idx = self.kd.query_ball_point(p, radius)
        if self.n > self.n_built:
            tail = self.pts[self.n_built:self.n]
            d = np.hypot(tail[:, 0] - p[0], tail[:, 1] - p[1])
            idx = list(idx) + list(self.n_built + np.nonzero(d <= radius)[0])
        return np.asarray(idx, dtype=np.int64)


@dataclass
class PlanResult:
    """Everything a planner run produces; experiments log these fields."""
    success: bool
    path: Optional[np.ndarray]            # (k, 2) continuous (row, col) points, start -> goal
    cost: float                           # length of `path` (inf if none)
    nodes: np.ndarray                     # (n, 2) tree node positions
    parents: np.ndarray                   # (n,) parent index, -1 for the root
    iterations: int                       # iterations actually run
    first_solution_iter: Optional[int]    # 1-based iteration of the first solution
    first_solution_time: Optional[float]  # seconds until the first solution
    total_time: float
    cost_history: np.ndarray              # best cost after each iteration (inf before a solution)
    node_history: np.ndarray              # node count after each iteration
    info: dict = field(default_factory=dict)
    growth: Optional["TreeGrowth"] = None  # per-iteration tree history (record_growth=True only)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def summary(self) -> str:
        if not self.success:
            return f"no path after {self.iterations} it, {self.n_nodes} nodes, {self.total_time:.2f} s"
        return (f"cost {self.cost:.2f} | first solution at it {self.first_solution_iter} "
                f"({self.first_solution_time * 1000:.0f} ms) | {self.iterations} it, "
                f"{self.n_nodes} nodes, {self.total_time:.2f} s")


@dataclass
class TreeGrowth:
    """Compact log of how the tree grew, enough to rebuild it at any iteration.

    Instead of a copy of the tree per iteration we keep the events: when each
    node was added and to which parent, every rewire, and the best goal node
    after each iteration. Replaying them gives the exact tree the planner had.
    """
    node_iter: np.ndarray        # (n,) iteration that added each node (0 for the root)
    first_parent: np.ndarray     # (n,) parent each node got when it was added (-1 for the root)
    rewires: np.ndarray          # (k, 3) rows of (iteration, node, new parent), in order
    best_node: np.ndarray        # (iterations,) best goal node after each iteration, -1 if none

    def snapshots(self, iterations: Sequence[int]) -> Iterator[Tuple[int, np.ndarray, int]]:
        """For each iteration in `iterations` (ascending, 1-based) yield
        (n_nodes, parents, best_node) of the tree after that iteration.
        `parents` is reused between yields; copy it if you keep it."""
        parents = self.first_parent.copy()
        n_total = len(parents)
        # parents of nodes not added yet stay at first_parent and are ignored
        rw = 0
        for it in iterations:
            if not 1 <= it <= len(self.best_node):
                raise ValueError(f"iteration {it} outside 1..{len(self.best_node)}")
            while rw < len(self.rewires) and self.rewires[rw, 0] <= it:
                _, node, parent = self.rewires[rw]
                parents[node] = parent
                rw += 1
            n = int(np.searchsorted(self.node_iter, it, side="right")) if n_total else 0
            yield n, parents[:n], int(self.best_node[it - 1])


def steer(p_from: np.ndarray, p_to: np.ndarray, step: float) -> np.ndarray:
    """Move from p_from toward p_to by at most `step`."""
    d = p_to - p_from
    n = math.hypot(d[0], d[1])
    return p_to.copy() if n <= step else p_from + d * (step / n)


def extract_path(nodes: np.ndarray, parents: List[int], last: int, goal: np.ndarray) -> np.ndarray:
    """Follow parents from `last` back to the root, then append the goal."""
    out = [goal]
    i = last
    while i != -1:
        out.append(nodes[i])
        i = parents[i]
    return np.array(out[::-1])
