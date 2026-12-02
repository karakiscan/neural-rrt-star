"""Plain RRT (LaValle, 1998): the warm-up before RRT*.

Grows a tree from the start by sampling a point, finding the nearest node and
stepping toward the sample. Stops at the first solution: a node within
`step_size` of the goal with a free straight line to it.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from planners.collision import point_free, segment_free
from planners.samplers import UniformSampler
from planners.tree import NodeIndex, PlanResult, extract_path, steer


class RRT:
    def __init__(self, grid: np.ndarray, step_size: float = 3.0, goal_bias: float = 0.05,
                 max_iters: int = 5000, sampler=None):
        self.grid = grid
        self.step = step_size
        self.goal_bias = goal_bias
        self.max_iters = max_iters
        self.sampler = sampler if sampler is not None else UniformSampler(grid)

    def plan(self, start, goal, rng: Optional[np.random.Generator] = None) -> PlanResult:
        rng = rng if rng is not None else np.random.default_rng()
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        if not (point_free(self.grid, start) and point_free(self.grid, goal)):
            raise ValueError("start and goal must be on free cells")
        index = NodeIndex()
        index.add(start)
        parents, costs = [-1], [0.0]
        cost_hist, node_hist = [], []
        t0 = time.perf_counter()
        found, it = None, 0

        for it in range(1, self.max_iters + 1):
            q = goal if rng.random() < self.goal_bias else self.sampler.sample(rng)
            near = index.nearest(q)
            new = steer(index.pts[near], q, self.step)
            if segment_free(self.grid, index.pts[near], new):
                i = index.add(new)
                parents.append(near)
                costs.append(costs[near] + math.dist(index.pts[near], new))
                d_goal = math.dist(new, goal)
                if d_goal <= self.step and segment_free(self.grid, new, goal):
                    found = (i, costs[i] + d_goal)
            cost_hist.append(found[1] if found else math.inf)
            node_hist.append(index.n)
            if found:
                break

        total = time.perf_counter() - t0
        nodes = index.pts[:index.n].copy()
        path = extract_path(nodes, parents, found[0], goal) if found else None
        return PlanResult(
            success=found is not None, path=path, cost=found[1] if found else math.inf,
            nodes=nodes, parents=np.array(parents), iterations=it,
            first_solution_iter=it if found else None,
            first_solution_time=total if found else None, total_time=total,
            cost_history=np.array(cost_hist), node_history=np.array(node_hist),
            info=dict(planner="RRT", step_size=self.step, goal_bias=self.goal_bias),
        )
