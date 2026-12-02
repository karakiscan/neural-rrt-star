"""Heat-map predictors: the interface Neural RRT* uses, plus stand-ins.

Any predictor implements

    predict_heatmap(grid, start, goal) -> np.ndarray of shape grid.shape, float in [0, 1]

where grid is the uint8 map (1 = obstacle) and start / goal are (row, col) cells
or points. High values mark where the optimal path probably goes. Emir's CNN
will be one more class with this method (it builds the 3-channel input
map / start / goal, runs the U-Net and returns the sigmoid output).

Stand-ins until the CNN exists:
    OracleHeatmap    blurred, dilated A* path: the best a CNN could hope for
    MirroredHeatmap  the oracle flipped left-right: confidently wrong, to show
                     that the uniform part of the sampler keeps planning working
    UniformHeatmap   all free cells equal: Neural RRT* then behaves like RRT*
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy import ndimage

from common.config import FREE
from maps.astar import astar


class HeatmapPredictor(Protocol):
    def predict_heatmap(self, grid: np.ndarray, start, goal) -> np.ndarray: ...


def _cell(p):
    return int(np.floor(p[0])), int(np.floor(p[1]))


def path_mask_to_heatmap(mask: np.ndarray, dilate: int = 2, sigma: float = 1.5) -> np.ndarray:
    """Widen a 0/1 path mask and blur it into a [0, 1] heat map."""
    m = ndimage.binary_dilation(mask.astype(bool), iterations=dilate) if dilate > 0 else mask
    h = ndimage.gaussian_filter(m.astype(float), sigma) if sigma > 0 else m.astype(float)
    return h / h.max() if h.max() > 0 else h


class OracleHeatmap:
    """Runs A* and returns its blurred, dilated path. Uses the answer, so it is
    an upper bound for what a learned model can do, not a fair method."""

    def __init__(self, dilate: int = 2, sigma: float = 1.5):
        self.dilate, self.sigma = dilate, sigma

    def predict_heatmap(self, grid, start, goal) -> np.ndarray:
        path, _ = astar(grid, _cell(start), _cell(goal))
        mask = np.zeros(grid.shape, dtype=np.uint8)
        if path is not None:
            r, c = np.asarray(path).T
            mask[r, c] = 1
        heat = path_mask_to_heatmap(mask, self.dilate, self.sigma)
        heat[grid != FREE] = 0.0
        return heat


class MirroredHeatmap(OracleHeatmap):
    """The oracle flipped left-right: points the planner at the wrong region."""

    def predict_heatmap(self, grid, start, goal) -> np.ndarray:
        heat = np.fliplr(super().predict_heatmap(grid, start, goal)).copy()
        heat[grid != FREE] = 0.0
        return heat


class UniformHeatmap:
    def predict_heatmap(self, grid, start, goal) -> np.ndarray:
        return (grid == FREE).astype(float)
