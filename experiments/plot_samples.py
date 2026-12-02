"""Plot random samples from a dataset file for a visual check.

    .venv\\Scripts\\python -m experiments.plot_samples data/train.npz --n 20 --show
"""

import argparse
from pathlib import Path

import matplotlib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from common.config import OUTPUT_DIR
    from common.utils import plot_map
    from maps.dataset import load_split

    d = load_split(args.file)
    n_total = len(d["maps"])
    idx = np.sort(np.random.default_rng(args.seed).choice(n_total, min(args.n, n_total), replace=False))
    cols = 5
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    for ax, i in zip(axes.flat, idx):
        path = d["paths"][i, :d["path_cells"][i]] + 0.5  # draw through cell centres
        plot_map(d["maps"][i], tuple(d["starts"][i] + 0.5), tuple(d["goals"][i] + 0.5), path,
                 title=f"#{i}  len {d['opt_lens'][i]:.1f}  dens {d['maps'][i].mean():.2f}", ax=ax)
        ax.get_legend().remove()
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(labelsize=6)
        ax.title.set_fontsize(8)
    for ax in axes.flat[len(idx):]:
        ax.axis("off")
    fig.suptitle(f"{Path(args.file).name}: {len(idx)} random samples "
                 f"(green = start, red = goal, blue = A* path)")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    out = OUTPUT_DIR / f"samples_{Path(args.file).stem}.png"
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
