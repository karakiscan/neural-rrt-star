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


class MixtureSampler:
    """With probability `p_guided` use `guided`, otherwise `fallback`.
    Neural RRT* = MixtureSampler(CellWeightSampler(heatmap), UniformSampler(grid), 0.5)."""

    def __init__(self, guided, fallback, p_guided: float = 0.5):
        self.guided, self.fallback, self.p = guided, fallback, p_guided

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return (self.guided if rng.random() < self.p else self.fallback).sample(rng)
