r"""Side-by-side animation of tree growth: RRT* vs Neural RRT* on the same map.

Both planners get the same map, start, goal, iteration budget and seed. Every
frame shows both trees after the same number of iterations, the best path found
so far (blue) and the A* path (orange, dashed). Neural RRT* also shows its heat map.

    .venv\Scripts\python -m experiments.animate_growth                         # oracle heat map
    .venv\Scripts\python -m experiments.animate_growth --index 11 --iters 2000 --out outputs/growth_7.mp4
    .venv\Scripts\python -m experiments.animate_growth --cnn runs/unet_near/best.pt --tta
    .venv\Scripts\python -m experiments.animate_growth --informed              # adds Informed RRT*

The default, test map 38, is one where the difference is easy to see. Without --cnn the heat map is the OracleHeatmap stand-in (blurred A* path), so
this runs without a trained checkpoint. The map is test sample --index, rebuilt
from its seed (no data/ folder needed). Output: outputs/tree_growth.gif by
default; a .mp4 name writes a video with ffmpeg.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, default=38, help="test sample index (map, start, goal)")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--mu", type=float, default=0.75, help="share of samples from the heat map")
    ap.add_argument("--cnn", help="U-Net checkpoint; default is the oracle stand-in heat map")
    ap.add_argument("--tta", action="store_true", help="CNN test-time augmentation (8 symmetries)")
    ap.add_argument("--informed", action="store_true", help="also animate Informed RRT*")
    ap.add_argument("--seed", type=int, default=412, help="planner seed, same for every planner")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--dpi", type=int, default=72)
    ap.add_argument("--out", default=None, help="output .gif or .mp4 (default outputs/tree_growth.gif)")
    args = ap.parse_args(argv)
    matplotlib.use("Agg")

    from common.config import OUTPUT_DIR
    from common.utils import set_seed
    from common.viz import animate_growth
    from maps.dataset import make_sample
    from model.heatmap import CNNHeatmap, OracleHeatmap
    from planners.neural_rrt_star import InformedRRTStar, NeuralRRTStar
    from planners.rrt_star import RRTStar

    set_seed()
    d = make_sample(args.split, args.index)
    grid = d["map"]
    start, goal = np.asarray(d["start"]) + 0.5, np.asarray(d["goal"]) + 0.5
    ref = np.asarray(d["path"], float) + 0.5
    ref[0], ref[-1] = start, goal

    if args.cnn:
        predictor = CNNHeatmap(args.cnn, tta=args.tta)
        neural = f"Neural RRT* (CNN{'+TTA' if args.tta else ''})"
    else:
        predictor = OracleHeatmap()
        neural = "Neural RRT* (oracle heat map)"

    kw = dict(max_iters=args.iters, record_growth=True)
    planners = [("RRT*", RRTStar(grid, **kw))]
    if args.informed:
        planners.append(("Informed RRT*", InformedRRTStar(grid, **kw)))
    planners.append((neural, NeuralRRTStar(grid, predictor, mu=args.mu, **kw)))

    results = []
    for name, planner in planners:
        res = planner.plan(start, goal, np.random.default_rng(args.seed))
        print(f"{name:<32} {res.summary()}")
        results.append(res)

    out = Path(args.out) if args.out else OUTPUT_DIR / "tree_growth.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    animate_growth(grid, results, start, goal, out, titles=[n for n, _ in planners],
                   ref_path=ref, ref_cost=float(d["opt_len"]), frames=args.frames, fps=args.fps,
                   dpi=args.dpi, suptitle=f"{args.split} map {args.index}, seed {args.seed}, "
                                          f"{args.iters} iterations, mu = {args.mu}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
