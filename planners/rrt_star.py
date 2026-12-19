"""RRT* (Karaman & Frazzoli, 2011), the classic baseline.

Same loop as RRT, plus two steps for every new node:
  * choose parent: among the nodes within radius r, connect the new node to the
    one that gives it the lowest cost-to-come (with a free straight line);
  * rewire: for each nearby node, if going through the new node is cheaper,
    make the new node its parent (and update the costs of its subtree).

r shrinks as the tree grows: r = min(gamma * sqrt(log n / n), max_radius),
with gamma from the free area, so the path cost keeps improving with more
iterations. RRT* keeps running after the first solution and records the best
cost after every iteration.

The sampler is pluggable (planners/samplers.py). Neural RRT* is this class with
a heat-map sampler passed in.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from common.config import FREE
from planners.collision import point_free, segment_free
from planners.samplers import UniformSampler
from planners.tree import NodeIndex, PlanResult, TreeGrowth, extract_path, steer


class RRTStar:
    def __init__(self, grid: np.ndarray, step_size: float = 3.0, goal_bias: float = 0.05,
                 max_iters: int = 3000, max_radius: float = 8.0, gamma_scale: float = 1.0,
                 sampler=None, stop_at_first: bool = False, record_growth: bool = False):
        self.grid = grid
        self.step = step_size
        self.goal_bias = goal_bias
        self.max_iters = max_iters
        self.max_radius = max_radius
        self.sampler = sampler if sampler is not None else UniformSampler(grid)
        self.stop_at_first = stop_at_first
        self.record_growth = record_growth  # log tree growth for animations (common/viz.py)
        free_area = float((grid == FREE).sum())
        # gamma > gamma* = 2 (1 + 1/d)^(1/d) (free_area / unit_ball)^(1/d), d = 2
        self.gamma = gamma_scale * 2.0 * math.sqrt(1.5) * math.sqrt(free_area / math.pi)

    def radius(self, n: int) -> float:
        if n < 2:
            return self.max_radius
        return min(self.gamma * math.sqrt(math.log(n) / n), self.max_radius)

    def plan(self, start, goal, rng: Optional[np.random.Generator] = None) -> PlanResult:
        rng = rng if rng is not None else np.random.default_rng()
        grid = self.grid
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        if not (point_free(grid, start) and point_free(grid, goal)):
            raise ValueError("start and goal must be on free cells")

        index = NodeIndex()
        index.add(start)
        parents, costs, children = [-1], [0.0], [[]]
        goal_nodes = []  # nodes with a free straight line to the goal within step_size
        cost_hist, node_hist = [], []
        rec = self.record_growth
        node_iter, first_parent, rewires, best_hist = [0], [-1], [], []  # record_growth only
        best_cost, best_node = math.inf, -1
        first_it = first_t = None
        # Samplers may optionally implement set_solution(cost) to hear about better paths.
        on_solution = getattr(self.sampler, "set_solution", None)
        t0 = time.perf_counter()
        it = 0

        for it in range(1, self.max_iters + 1):
            q = goal if rng.random() < self.goal_bias else self.sampler.sample(rng)
            nearest = index.nearest(q)
            new = steer(index.pts[nearest], q, self.step)
            if segment_free(grid, index.pts[nearest], new):
                pts = index.pts  # may be reallocated by add(); re-read after
                near = index.within(new, self.radius(index.n + 1))
                d_near = np.hypot(pts[near, 0] - new[0], pts[near, 1] - new[1])
                via = np.asarray(costs)[near] + d_near

                # Choose parent: cheapest nearby node with a free line (nearest is a fallback).
                parent, parent_cost = nearest, costs[nearest] + math.dist(pts[nearest], new)
                for k in np.argsort(via):
                    if via[k] >= parent_cost:
                        break
                    if segment_free(grid, pts[near[k]], new):
                        parent, parent_cost = int(near[k]), float(via[k])
                        break

                i = index.add(new)
                parents.append(parent)
                costs.append(parent_cost)
                children.append([])
                children[parent].append(i)
                if rec:
                    node_iter.append(it)
                    first_parent.append(parent)

                # Rewire: route nearby nodes through the new node when that is cheaper.
                for j, dj in zip(near, d_near):
                    j = int(j)
                    if j == parent:
                        continue
                    c_new = parent_cost + dj
                    if c_new + 1e-9 < costs[j] and segment_free(grid, new, index.pts[j]):
                        children[parents[j]].remove(j)
                        parents[j] = i
                        children[i].append(j)
                        if rec:
                            rewires.append((it, j, i))
                        delta = c_new - costs[j]
                        stack = [j]
                        while stack:  # push the cost change down the subtree
                            m = stack.pop()
                            costs[m] += delta
                            stack.extend(children[m])

                d_goal = math.dist(new, goal)
                if d_goal <= self.step and segment_free(grid, new, goal):
                    goal_nodes.append(i)

            if goal_nodes:
                g = np.asarray(goal_nodes)
                tot = np.asarray(costs)[g] + np.hypot(index.pts[g, 0] - goal[0],
                                                      index.pts[g, 1] - goal[1])
                k = int(np.argmin(tot))
                if float(tot[k]) < best_cost and on_solution is not None:
                    on_solution(float(tot[k]))  # e.g. informed sampling shrinks its ellipse
                best_cost, best_node = float(tot[k]), int(g[k])
                if first_it is None:
                    first_it, first_t = it, time.perf_counter() - t0
            cost_hist.append(best_cost)
            node_hist.append(index.n)
            if rec:
                best_hist.append(best_node)
            if first_it is not None and self.stop_at_first:
                break

        total = time.perf_counter() - t0
        nodes = index.pts[:index.n].copy()
        found = best_node >= 0
        growth = None
        if rec:
            growth = TreeGrowth(node_iter=np.array(node_iter), first_parent=np.array(first_parent),
                                rewires=np.array(rewires, dtype=np.int64).reshape(-1, 3),
                                best_node=np.array(best_hist, dtype=np.int64))
        return PlanResult(
            success=found,
            path=extract_path(nodes, parents, best_node, goal) if found else None,
            cost=best_cost, nodes=nodes, parents=np.array(parents), iterations=it,
            first_solution_iter=first_it, first_solution_time=first_t, total_time=total,
            cost_history=np.array(cost_hist), node_history=np.array(node_hist),
            info=dict(planner="RRT*", step_size=self.step, goal_bias=self.goal_bias,
                      max_radius=self.max_radius, gamma=self.gamma),
            growth=growth,
        )
