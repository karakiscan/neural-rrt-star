"""Checks for heat-map predictors, Neural RRT* and Informed RRT*.

    .venv\\Scripts\\python -m tests.test_step3
"""

import numpy as np

from common.utils import empty_map
from model.heatmap import MirroredHeatmap, OracleHeatmap, UniformHeatmap
from planners.neural_rrt_star import InformedRRTStar, NeuralRRTStar, heatmap_sampler
from planners.samplers import InformedSampler, UniformSampler


def check_heatmaps() -> None:
    g = empty_map()
    g[:50, 30:34] = 1
    s, t = (10, 10), (10, 55)
    for pred in (OracleHeatmap(), MirroredHeatmap(), UniformHeatmap()):
        h = pred.predict_heatmap(g, s, t)
        assert h.shape == g.shape and h.min() >= 0 and h.max() <= 1
        assert (h[g == 1] == 0).all(), "no heat on obstacles"
    h = OracleHeatmap().predict_heatmap(g, s, t)
    assert h[s] > 0.5 and h[t] > 0.5 and h[50:53, 32].max() > 0.5  # path goes round the wall end
    assert h[60:, :5].max() < 0.1  # far from the path
    print("Heat-map checks passed")


def check_samplers() -> None:
    rng = np.random.default_rng(0)
    g = empty_map()
    s, t = np.array([20.0, 10.0]), np.array([40.0, 50.0])
    inf = InformedSampler(g, s, t)
    inf.set_solution(60.0)
    p = np.array([inf.sample(rng) for _ in range(2000)])
    d = np.linalg.norm(p - s, axis=1) + np.linalg.norm(p - t, axis=1)
    assert (d <= 60.0 + 1e-9).all(), "informed samples must lie inside the ellipse"
    assert (p >= 0).all() and (p < 64).all()
    # zero heat map falls back to uniform sampling instead of crashing
    assert isinstance(heatmap_sampler(g, np.zeros((64, 64)), 0.5), UniformSampler)
    print("Sampler checks passed")


def check_planners() -> None:
    g = empty_map()
    g[:50, 30:34] = 1
    s, t = np.array([10.5, 10.5]), np.array([10.5, 55.5])
    for planner in (NeuralRRTStar(g, OracleHeatmap(), mu=0.5, max_iters=1500),
                    NeuralRRTStar(g, MirroredHeatmap(), mu=0.5, max_iters=1500),
                    InformedRRTStar(g, max_iters=1500)):
        r = planner.plan(s, t, np.random.default_rng(3))
        assert r.success, r.info["planner"]
        h = r.cost_history[np.isfinite(r.cost_history)]
        assert (np.diff(h) <= 1e-9).all()
        print(f"  {r.info['planner']:<36} {r.summary()}")
    print("Planner checks passed")


if __name__ == "__main__":
    check_heatmaps()
    check_samplers()
    check_planners()
    print("All Step 3 checks passed")
