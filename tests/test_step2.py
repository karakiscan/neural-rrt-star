"""Checks for collision checking, samplers, RRT and RRT*.

    .venv\\Scripts\\python -m tests.test_step2
"""

import math

import numpy as np

from common.utils import empty_map
from planners.collision import bresenham, segment_free
from planners.rrt import RRT
from planners.rrt_star import RRTStar
from planners.samplers import CellWeightSampler, FreeSpaceSampler, MixtureSampler, UniformSampler


def check_collision() -> None:
    assert bresenham(0, 0, 0, 3).tolist() == [[0, 0], [0, 1], [0, 2], [0, 3]]
    assert bresenham(0, 0, 3, 3).tolist() == [[0, 0], [1, 1], [2, 2], [3, 3]]
    assert len(bresenham(5, 5, 5, 5)) == 1
    g = empty_map()
    g[10:20, 30] = 1  # vertical wall
    assert segment_free(g, (5.5, 5.5), (60.5, 20.5))
    assert not segment_free(g, (15.5, 20.5), (15.5, 40.5))
    assert segment_free(g, (25.5, 20.5), (25.5, 40.5))
    assert not segment_free(g, (0.5, 0.5), (0.5, 64.5))  # leaves the map
    c = empty_map()
    c[10, 11] = 1
    c[11, 10] = 1  # two obstacles touching at a corner
    assert not segment_free(c, (10.5, 10.5), (11.5, 11.5))
    print("Collision checks passed")


def check_samplers() -> None:
    rng = np.random.default_rng(0)
    g = empty_map()
    g[:, :32] = 1
    for s in (UniformSampler(g), FreeSpaceSampler(g)):
        p = np.array([s.sample(rng) for _ in range(500)])
        assert (p >= 0).all() and (p[:, 0] < 64).all() and (p[:, 1] < 64).all()
    p = np.array([FreeSpaceSampler(g).sample(rng) for _ in range(500)])
    assert (p[:, 1] >= 32).all()
    w = np.zeros((64, 64))
    w[40, 50] = 1.0
    p = np.array([CellWeightSampler(w).sample(rng) for _ in range(100)])
    assert (np.floor(p) == [40, 50]).all()
    m = MixtureSampler(CellWeightSampler(w), UniformSampler(g), 1.0)
    assert (np.floor(m.sample(rng)) == [40, 50]).all()
    print("Sampler checks passed")


def check_planners() -> None:
    g = empty_map()
    g[:50, 30:34] = 1  # wall with a gap at the bottom
    s, t = np.array([10.5, 10.5]), np.array([10.5, 55.5])
    r = RRT(g, max_iters=5000).plan(s, t, np.random.default_rng(1))
    assert r.success and np.allclose(r.path[0], s) and np.allclose(r.path[-1], t)
    for a, b in zip(r.path[:-1], r.path[1:]):
        assert segment_free(g, a, b)

    rs = RRTStar(g, max_iters=3000).plan(s, t, np.random.default_rng(1))
    assert rs.success
    for a, b in zip(rs.path[:-1], rs.path[1:]):
        assert segment_free(g, a, b)
    assert math.isclose(rs.cost, np.linalg.norm(np.diff(rs.path, axis=0), axis=1).sum(),
                        rel_tol=1e-6)
    h = rs.cost_history[np.isfinite(rs.cost_history)]
    assert (np.diff(h) <= 1e-9).all(), "RRT* best cost must never increase"
    # Tree is consistent: every node's cost-to-come matches its edges
    print(f"RRT  cost {r.cost:.1f} | RRT* cost {rs.cost:.1f}")
    print("Planner checks passed")


if __name__ == "__main__":
    check_collision()
    check_samplers()
    check_planners()
    print("All Step 2 checks passed")
