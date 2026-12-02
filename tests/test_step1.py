"""Checks for the map generator, A* and dataset sampling.

    .venv\\Scripts\\python -m tests.test_step1
"""

import math

import numpy as np

from common.utils import empty_map, validate_map
from maps.astar import astar, path_length
from maps.dataset import MIN_START_GOAL_DIST, make_sample
from maps.generator import DENSITY_RANGE, generate_map


def check_astar() -> None:
    g = empty_map()
    path, L = astar(g, (0, 0), (63, 63))
    assert math.isclose(L, 63 * math.sqrt(2)), L
    path, L = astar(g, (0, 0), (0, 10))
    assert math.isclose(L, 10.0) and len(path) == 11

    # Wall with one gap: path has to go through the gap
    w = empty_map()
    w[:, 32] = 1
    w[60, 32] = 0
    path, L = astar(w, (5, 5), (5, 60))
    assert (60, 32) in path
    assert math.isclose(L, path_length(path))

    # Fully blocked
    w[60, 32] = 1
    path, L = astar(w, (5, 5), (5, 60))
    assert path is None and L == math.inf

    # No corner cutting: two obstacles touching at a corner block the diagonal
    c = empty_map(4)
    c[0, 1] = 1
    c[1, 0] = 1
    path, _ = astar(c, (0, 0), (1, 1))
    assert path is None
    print("A* checks passed")


def check_generator() -> None:
    rng = np.random.default_rng(0)
    dens = []
    for _ in range(200):
        m = generate_map("shapes", rng)
        validate_map(m)
        dens.append(m.mean())
    assert min(dens) >= DENSITY_RANGE[0] and max(dens) <= DENSITY_RANGE[1]
    print(f"Generator checks passed (density {min(dens):.2f}-{max(dens):.2f})")


def check_samples() -> None:
    for i in range(50):
        s = make_sample("train", i)
        st, go = np.array(s["start"]), np.array(s["goal"])
        assert s["map"][tuple(st)] == 0 and s["map"][tuple(go)] == 0
        assert np.linalg.norm(st - go) >= MIN_START_GOAL_DIST
        assert s["path"][0] == s["start"] and s["path"][-1] == s["goal"]
        assert all(s["map"][p] == 0 for p in s["path"])
        assert math.isclose(s["opt_len"], path_length(s["path"]), rel_tol=1e-9)
    # Same seed gives the same sample; different split gives a different map
    a, b = make_sample("train", 7), make_sample("train", 7)
    assert np.array_equal(a["map"], b["map"]) and a["start"] == b["start"]
    assert not np.array_equal(a["map"], make_sample("test", 7)["map"])
    assert not np.array_equal(a["map"], make_sample("val", 7)["map"])
    print("Sample checks passed")


if __name__ == "__main__":
    check_astar()
    check_generator()
    check_samples()
    print("All Step 1 checks passed")
