r"""Score heat maps on test maps with metrics that matter for sampling.

    .venv\Scripts\python -m experiments.eval_heatmaps --model base=runs/unet/best.pt --tta
    .venv\Scripts\python -m experiments.eval_heatmaps --model a=runs/a/best.pt --model b=runs/b/best.pt --tta --show-maps 933 152

Each --model NAME=CHECKPOINT is scored as is and, with --tta, also with 8-way
test-time augmentation. Metrics (mean over maps unless noted):

  A* cov       share of the A* path's cells with heat > 0.5 (strict: one path only)
  connected    heat > 0.05 links start and goal through free cells
  band = opt   the heat > 0.05 band contains a path of optimal length
  band/opt     length of the shortest path inside the band / optimal (median; inf if cut)
  mass on 2%   share of the heat (= of the guided samples) on cells of some path
               at most 2% longer than optimal
  band cells   number of cells with heat > 0.05 (how wide the band is)

Writes outputs/eval_heatmaps.csv and, with --show-maps, outputs/eval_heatmaps_maps.png.
"""

import argparse
import csv

import matplotlib
import numpy as np

BAND = 0.05


def score(grid, heat, start, goal, path_mask, opt_len, good):
    from model.targets import band_path_ratio, heat_connected

    ratio = band_path_ratio(grid, heat, start, goal, opt_len, BAND)
    return dict(astar_cov=float((heat[path_mask] > 0.5).mean()),
                connected=bool(heat_connected(grid, heat, start, goal, BAND)),
                band_opt=bool(ratio <= 1 + 1e-6),
                band_ratio=ratio,
                mass_good=float(heat[good].sum() / max(heat.sum(), 1e-12)),
                band_cells=int((heat > BAND).sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="NAME=CHECKPOINT, repeatable")
    ap.add_argument("--tta", action="store_true", help="also score each model with 8-way TTA")
    ap.add_argument("--data", default="data/test.npz")
    ap.add_argument("--n", type=int, default=None, help="only the first N maps")
    ap.add_argument("--show-maps", type=int, nargs="*", default=[], help="map indices to draw")
    args = ap.parse_args()
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common.config import OUTPUT_DIR
    from common.utils import set_seed
    from common.viz import plot_planner
    from maps.dataset import load_split
    from model.heatmap import CNNHeatmap
    from model.targets import near_optimal_mask

    set_seed()
    d = load_split(args.data)
    n = min(args.n or len(d["maps"]), len(d["maps"]))
    variants = []
    for spec in args.model:
        name, ckpt = spec.split("=", 1)
        variants.append((name, CNNHeatmap(ckpt)))
        if args.tta:
            variants.append((f"{name}+TTA", CNNHeatmap(ckpt, tta=True)))

    good = [near_optimal_mask(d["maps"][i], d["starts"][i], d["goals"][i], 0.02).astype(bool)
            for i in range(n)]
    rows = []
    for name, pred in variants:
        for i in range(n):
            g, s, t = d["maps"][i], d["starts"][i], d["goals"][i]
            heat = pred.predict_heatmap(g, s, t)
            rows.append(dict(model=name, map_index=i, **score(g, heat, s, t, d["path_masks"][i].astype(bool),
                                                               float(d["opt_lens"][i]), good[i])))
        print(f"  {name}: {n} maps done", flush=True)

    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_DIR / "eval_heatmaps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{n} test maps, band = heat > {BAND}")
    print(f"{'model':<22} {'A* cov':>7} {'connected':>10} {'band = opt':>11} {'band/opt':>9} "
          f"{'mass on 2%':>11} {'band cells':>11}")
    for name, _ in variants:
        rs = [r for r in rows if r["model"] == name]
        col = lambda k: np.array([r[k] for r in rs], float)  # noqa: E731
        print(f"{name:<22} {col('astar_cov').mean():>7.3f} {col('connected').mean():>10.1%} "
              f"{col('band_opt').mean():>11.1%} {np.median(col('band_ratio')):>9.3f} "
              f"{col('mass_good').mean():>11.1%} {col('band_cells').mean():>11.0f}")

    if args.show_maps:
        idx = [i for i in args.show_maps if i < n]
        fig, axes = plt.subplots(len(idx), len(variants), figsize=(3.6 * len(variants), 3.8 * len(idx)),
                                 squeeze=False)
        for r, i in enumerate(idx):
            g, s, t = d["maps"][i], d["starts"][i], d["goals"][i]
            path = d["paths"][i][:d["path_cells"][i]] + 0.5
            for c, (name, pred) in enumerate(variants):
                heat = pred.predict_heatmap(g, s, t)
                sc = score(g, heat, s, t, d["path_masks"][i].astype(bool), float(d["opt_lens"][i]), good[i])
                plot_planner(g, s + 0.5, t + 0.5, ref_path=path, heatmap=np.where(heat > BAND, heat, 0),
                             ax=axes[r, c], legend=False,
                             title=f"#{i} {name}\nband/opt {sc['band_ratio']:.3f}, "
                                   f"mass on 2% {sc['mass_good']:.0%}")
                axes[r, c].title.set_fontsize(9)
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "eval_heatmaps_maps.png", dpi=90)
        print(f"Saved {OUTPUT_DIR / 'eval_heatmaps_maps.png'}")
    print(f"Saved {OUTPUT_DIR / 'eval_heatmaps.csv'}")


if __name__ == "__main__":
    main()
