"""Pluggable samplers for RRT / RRT*.

A sampler is any object with `sample(rng) -> np.ndarray` returning a
continuous (row, col) point. The planner applies goal biasing on top, so a
sampler only has to describe where *it* wants to look.

Neural RRT* will add a HeatmapSampler here that draws from the CNN output; the
planners don't need to change for that.
"""

from __future__ import annotations

import numpy as np

from common.config import FREE


class UniformSampler:
    """Uniform over the whole map (the classic RRT / RRT* sampler)."""

    def __init__(self, grid: np.ndarray):
        self.h, self.w = grid.shape

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.random(2) * (self.h, self.w)


class FreeSpaceSampler:
    """Uniform over free cells only (a random free cell plus a random offset inside it)."""

    def __init__(self, grid: np.ndarray):
        self.cells = np.argwhere(grid == FREE).astype(float)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return self.cells[rng.integers(len(self.cells))] + rng.random(2)


class CellWeightSampler:
    """Sample a cell with probability proportional to a weight map, then a random
    point inside it. A heat map from the CNN plugs in here as `weights`."""

    def __init__(self, weights: np.ndarray):
        w = np.clip(np.asarray(weights, dtype=float), 0, None).ravel()
        if w.sum() <= 0:
            raise ValueError("weights must have a positive sum")
        self.cdf = np.cumsum(w / w.sum())
        self.shape = np.asarray(weights).shape

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        i = min(int(np.searchsorted(self.cdf, rng.random(), side="right")), len(self.cdf) - 1)
        r, c = divmod(i, self.shape[1])
        return np.array([r, c], dtype=float) + rng.random(2)


class InformedSampler:
    """Informed RRT* sampling (Gammell et al., 2014).

    Before a solution exists it defers to `base`. Once the planner reports a
    path of cost c (via set_solution), it samples uniformly inside the ellipse
    with foci start and goal and major axis c: only points there can lie on a
    path shorter than c. Points outside the map are rejected and redrawn.
    """

    def __init__(self, grid: np.ndarray, start, goal, base=None, max_tries: int = 100):
        self.h, self.w = grid.shape
        self.start, self.goal = np.asarray(start, float), np.asarray(goal, float)
        self.base = base if base is not None else UniformSampler(grid)
        self.c_min = float(np.linalg.norm(self.goal - self.start))
        self.centre = (self.start + self.goal) / 2
        d = (self.goal - self.start) / max(self.c_min, 1e-12)
        self.rot = np.array([[d[0], -d[1]], [d[1], d[0]]])  # first axis along start -> goal
        self.c_best = np.inf
        self.max_tries = max_tries

    def set_solution(self, cost: float) -> None:
        self.c_best = min(self.c_best, cost)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        if not np.isfinite(self.c_best):
            return self.base.sample(rng)
        a = self.c_best / 2
        b = np.sqrt(max(self.c_best ** 2 - self.c_min ** 2, 0.0)) / 2
        for _ in range(self.max_tries):
            r, th = np.sqrt(rng.random()), 2 * np.pi * rng.random()  # uniform in unit disc
            p = self.centre + self.rot @ np.array([a * r * np.cos(th), b * r * np.sin(th)])
            if 0 <= p[0] < self.h and 0 <= p[1] < self.w:
                return p
        return self.base.sample(rng)


class MixtureSampler:
    """With probability `p_guided` use `guided`, otherwise `fallback`.
    Neural RRT* = MixtureSampler(CellWeightSampler(heatmap), UniformSampler(grid), 0.5)."""

    def __init__(self, guided, fallback, p_guided: float = 0.5):
        self.guided, self.fallback, self.p = guided, fallback, p_guided

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return (self.guided if rng.random() < self.p else self.fallback).sample(rng)
