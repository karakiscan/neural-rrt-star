"""Checks for the heat-map fixes: near-optimal targets, TTA and the trust check.

    .venv\\Scripts\\python -m tests.test_step5
"""

import tempfile
from pathlib import Path

import numpy as np

from common.utils import empty_map
from maps.astar import astar
from maps.dataset import build_split
from model.heatmap import CNNHeatmap, OracleHeatmap
from model.targets import band_path_ratio, distances, heat_connected, near_optimal_mask
from model.train import main as train_main
from planners.neural_rrt_star import NeuralRRTStar


def check_distances_match_astar() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = (rng.random((64, 64)) < 0.25).astype(np.uint8)
        free = np.argwhere(g == 0)
        s, t = map(tuple, free[rng.choice(len(free), 2, replace=False)])
        _, length = astar(g, s, t)
        ds, dg = distances(g == 0, s, t)
        assert np.isclose(ds[t], length) or (np.isinf(ds[t]) and np.isinf(length))
        assert np.isclose(dg[s], ds[t]) or np.isinf(ds[t])
    print("Distance checks passed (match A*)")


def check_near_optimal_mask() -> None:
    g = empty_map()
    g[21:44, 20:44] = 1  # block centred on the start row: round the top or the bottom costs the same
    s, t = (32, 5), (32, 58)
    path, _ = astar(g, s, t)
    m = near_optimal_mask(g, s, t, slack=0.0)
    assert all(m[r, c] for r, c in path), "the A* path is always inside"
    assert m[20, 32] and m[44, 32], "both sides of the block are marked"
    assert m[g == 1].sum() == 0
    assert near_optimal_mask(g, s, t, 0.05).sum() > m.sum()
    print("Near-optimal mask checks passed")


def check_connectivity_helpers() -> None:
    g = empty_map()
    s, t = (10, 5), (10, 58)
    heat = OracleHeatmap(dilate=0, sigma=0).predict_heatmap(g, s, t)
    assert heat_connected(g, heat, s, t, 0.05)
    assert np.isclose(band_path_ratio(g, heat, s, t, 53.0), 1.0)
    cut = heat.copy()
    cut[:, 30] = 0
    assert not heat_connected(g, cut, s, t, 0.05)
    assert np.isinf(band_path_ratio(g, cut, s, t, 53.0))
    print("Connectivity checks passed")


def check_tta_and_fallback() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for split, n in (("train", 32), ("val", 8)):
            build_split(split, n, out=tmp / f"{split}_t.npz")
        out = tmp / "run"
        train_main(["--data-dir", str(tmp), "--tag", "t", "--out-dir", str(out), "--epochs", "1",
                    "--batch-size", "16", "--base", "8", "--device", "cpu",
                    "--target", "near_optimal", "--workers", "1"])
        g = empty_map()
        g[:50, 30:34] = 1
        s, t = (10.5, 10.5), (10.5, 55.5)
        plain, tta = CNNHeatmap(out / "best.pt"), CNNHeatmap(out / "best.pt", tta=True)
        h8 = tta.predict_heatmap(g, s, t)
        assert h8.shape == g.shape and 0 <= h8.min() and h8.max() <= 1 and (h8[g == 1] == 0).all()
        # The TTA average covers all 8 orientations, so mirroring the problem mirrors
        # the answer exactly (the plain network only does this approximately).
        sc, tc = (10, 10), (40, 55)
        sm, tm = (10, 63 - 10), (40, 63 - 55)
        assert np.allclose(np.fliplr(tta.predict_heatmap(g, sc, tc)),
                           tta.predict_heatmap(np.fliplr(g).copy(), sm, tm), atol=1e-5)

        # trust check: a heat map that cuts start from goal makes the planner fall back
        class Cut:
            def predict_heatmap(self, grid, start, goal):
                h = OracleHeatmap().predict_heatmap(grid, start, goal)
                h[:, 31:35] = 0
                return h
        r = NeuralRRTStar(g, Cut(), mu=0.5, fallback_mu=0.0, max_iters=1500).plan(
            np.array(s), np.array(t), np.random.default_rng(3))
        assert r.success and r.info["heat_connected"] is False and r.info["mu"] == 0.0
        r = NeuralRRTStar(g, OracleHeatmap(), mu=0.5, fallback_mu=0.0, max_iters=300).plan(
            np.array(s), np.array(t), np.random.default_rng(3))
        assert r.info["heat_connected"] is True and r.info["mu"] == 0.5
    print("TTA / trust-check checks passed")


if __name__ == "__main__":
    check_distances_match_astar()
    check_near_optimal_mask()
    check_connectivity_helpers()
    check_tta_and_fallback()
    print("All Step 5 checks passed")
