"""Neural RRT* and Informed RRT*, both as RRT* with a different sampler.

Neural RRT* (Wang et al., 2020): a predictor gives a heat map of where the
optimal path probably is. Each sample comes from the heat map with probability
mu, otherwise uniformly from the whole map. The uniform part keeps the planner
probabilistically complete even when the heat map is wrong.

    planner = NeuralRRTStar(grid, predictor=my_cnn, mu=0.5)      # Neural RRT*
    planner = RRTStar(grid)                                      # plain RRT*
    planner = InformedRRTStar(grid)                              # Informed RRT*

`predictor` is anything with predict_heatmap(grid, start, goal) (see
model/heatmap.py); Emir's CNN plugs in there with no change to the planner.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from common.config import FREE
from planners.rrt_star import RRTStar
from planners.samplers import CellWeightSampler, InformedSampler, MixtureSampler, UniformSampler


def heatmap_sampler(grid: np.ndarray, heatmap: np.ndarray, mu: float = 0.5):
    """Mixture of heat-map sampling (prob. mu) and uniform sampling (1 - mu)."""
    uniform = UniformSampler(grid)
    w = np.clip(heatmap, 0, None) * (grid == FREE)
    if mu <= 0 or w.sum() <= 0:
        return uniform
    return MixtureSampler(CellWeightSampler(w), uniform, mu)


class NeuralRRTStar(RRTStar):
    def __init__(self, grid: np.ndarray, predictor, mu: float = 0.5, **kw):
        super().__init__(grid, **kw)
        self.predictor = predictor
        self.mu = mu

    def plan(self, start, goal, rng: Optional[np.random.Generator] = None):
        t0 = time.perf_counter()
        heat = self.predictor.predict_heatmap(self.grid, start, goal)
        t_pred = time.perf_counter() - t0
        self.sampler = heatmap_sampler(self.grid, heat, self.mu)
        res = super().plan(start, goal, rng)
        res.info.update(planner=f"Neural RRT* ({type(self.predictor).__name__})", mu=self.mu,
                        predict_time_s=t_pred, heatmap=heat)
        return res


class InformedRRTStar(RRTStar):
    def plan(self, start, goal, rng: Optional[np.random.Generator] = None):
        self.sampler = InformedSampler(self.grid, start, goal)
        res = super().plan(start, goal, rng)
        res.info.update(planner="Informed RRT*")
        return res
