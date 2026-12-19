"""Checks for tree-growth recording and the side-by-side animation.

    .venv\\Scripts\\python -m tests.test_step6
"""

import tempfile
from pathlib import Path

import matplotlib
import numpy as np

from common.utils import empty_map
from model.heatmap import OracleHeatmap
from planners.neural_rrt_star import NeuralRRTStar
from planners.rrt_star import RRTStar


def _problem():
    g = empty_map()
    g[:50, 30:34] = 1
    return g, np.array([10.5, 10.5]), np.array([10.5, 55.5])


def _path_cost(nodes, parents, best, goal):
    pts = [goal]
    while best != -1:
        pts.append(nodes[best])
        best = parents[best]
    pts = np.array(pts)
    return float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))


def check_recording_is_off_by_default() -> None:
    g, s, t = _problem()
    plain = RRTStar(g, max_iters=800).plan(s, t, np.random.default_rng(5))
    rec = RRTStar(g, max_iters=800, record_growth=True).plan(s, t, np.random.default_rng(5))
    assert plain.growth is None and rec.growth is not None
    # recording must not change what the planner does
    assert np.array_equal(plain.nodes, rec.nodes) and np.array_equal(plain.parents, rec.parents)
    assert np.array_equal(plain.cost_history, rec.cost_history)
    print("Recording off by default, and does not change the run")


def check_replay_matches_planner() -> None:
    g, s, t = _problem()
    for planner in (RRTStar(g, max_iters=1500, record_growth=True),
                    NeuralRRTStar(g, OracleHeatmap(), mu=0.5, max_iters=1500, record_growth=True)):
        r = planner.plan(s, t, np.random.default_rng(3))
        gr = r.growth
        assert len(gr.node_iter) == r.n_nodes and len(gr.best_node) == r.iterations
        assert len(gr.rewires) > 0, "RRT* should rewire on this map"
        its = list(range(1, r.iterations + 1, 37)) + [r.iterations]
        for it, (n, parents, best) in zip(its, gr.snapshots(its)):
            assert n == r.node_history[it - 1]
            assert (parents[1:] >= 0).all() and (parents[1:] < n).all()
            if best < 0:
                assert np.isinf(r.cost_history[it - 1])
            else:  # the replayed tree gives the cost the planner reported then
                c = _path_cost(r.nodes[:n], parents, best, t)
                assert np.isclose(c, r.cost_history[it - 1]), (it, c, r.cost_history[it - 1])
        assert np.array_equal(parents, r.parents), "final replay must equal the final tree"
        print(f"  {r.info['planner']:<36} {len(gr.rewires)} rewires replayed")
    print("Replay checks passed")


def check_animation() -> None:
    matplotlib.use("Agg")
    from common.viz import animate_growth
    g, s, t = _problem()
    rs = [RRTStar(g, max_iters=300, record_growth=True).plan(s, t, np.random.default_rng(1)),
          NeuralRRTStar(g, OracleHeatmap(), max_iters=300, record_growth=True)
          .plan(s, t, np.random.default_rng(1))]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "growth.gif"
        animate_growth(g, rs, s, t, out, frames=4, fps=4, hold_s=0.5, dpi=40)
        assert out.stat().st_size > 0
    try:
        animate_growth(g, [RRTStar(g, max_iters=50).plan(s, t, np.random.default_rng(1))], s, t, "x.gif")
        raise AssertionError("expected ValueError without record_growth")
    except ValueError:
        pass
    print("Animation check passed")


if __name__ == "__main__":
    check_recording_is_off_by_default()
    check_replay_matches_planner()
    check_animation()
    print("All Step 6 checks passed")
