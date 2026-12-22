r"""Compare RRT*, Informed RRT* and Neural RRT* (stand-in heat maps and, with --cnn, the U-Net).

Same 10 test maps as experiments/rrt_star_check.py, each planner run several
times per map with different seeds.

    .venv\Scripts\python -m experiments.compare_planners --maps 10 --repeats 3 --iters 3000 --show
    .venv\Scripts\python -m experiments.compare_planners --maps 100 --repeats 5 --cnn runs/unet/best.pt
    .venv\Scripts\python -m experiments.compare_planners --cnn A=runs/a/best.pt --cnn B=runs/b/best.pt --tta --fallback-mu 0

--cnn NAME=CHECKPOINT (repeatable) adds "Neural RRT* (NAME)"; with --tta also
"(NAME+TTA)"; with --fallback-mu also "(NAME+TTA+check)", which switches to
fallback_mu when the heat map does not connect start and goal.

Writes outputs/compare_planners.csv and figures in outputs/. Neural RRT* uses
mu = 0.75 (75% of the samples from the heat map) unless --mu is given.
"""

import argparse
import csv
import os

import matplotlib
import numpy as np

PLANNERS = ["RRT*", "Informed RRT*", "Neural RRT* (oracle)", "Neural RRT* (mirrored)"]
COLORS = {"RRT*": "tab:blue", "Informed RRT*": "tab:purple",
          "Neural RRT* (oracle)": "tab:green", "Neural RRT* (mirrored)": "tab:red"}
EXTRA_COLORS = ["tab:olive", "tab:cyan", "tab:brown", "tab:pink", "tab:gray", "gold", "navy", "lime"]

_cnn = {}  # one loaded U-Net per (checkpoint, tta) per worker process


def color(name, planners):
    if name in COLORS:
        return COLORS[name]
    extra = [p for p in planners if p not in COLORS]
    return EXTRA_COLORS[extra.index(name) % len(EXTRA_COLORS)]


def cnn_specs(cnn_args, tta, fallback_mu):
    """{planner name: (checkpoint, tta, fallback_mu)} for the --cnn variants."""
    specs = {}
    for k, arg in enumerate(cnn_args or []):
        name, ckpt = arg.split("=", 1) if "=" in arg else ("CNN" if k == 0 else f"CNN{k + 1}", arg)
        specs[f"Neural RRT* ({name})"] = (ckpt, False, None)
        if tta:
            specs[f"Neural RRT* ({name}+TTA)"] = (ckpt, True, None)
        if fallback_mu is not None:
            specs[f"Neural RRT* ({name}{'+TTA' if tta else ''}+check)"] = (ckpt, tta, fallback_mu)
    return specs


def make_planner(name, grid, iters, mu, cnn=None):
    from model.heatmap import CNNHeatmap, MirroredHeatmap, OracleHeatmap
    from planners.neural_rrt_star import InformedRRTStar, NeuralRRTStar
    from planners.rrt_star import RRTStar
    if name == "RRT*":
        return RRTStar(grid, max_iters=iters)
    if name == "Informed RRT*":
        return InformedRRTStar(grid, max_iters=iters)
    if name == "Neural RRT* (oracle)":
        return NeuralRRTStar(grid, OracleHeatmap(), mu=mu, max_iters=iters)
    if name == "Neural RRT* (mirrored)":
        return NeuralRRTStar(grid, MirroredHeatmap(), mu=mu, max_iters=iters)
    if cnn and name in cnn:
        ckpt, tta, fallback_mu = cnn[name]
        if (ckpt, tta) not in _cnn:
            import torch
            torch.set_num_threads(1)  # workers already run in parallel
            _cnn[ckpt, tta] = CNNHeatmap(ckpt, tta=tta)
        return NeuralRRTStar(grid, _cnn[ckpt, tta], mu=mu, fallback_mu=fallback_mu, max_iters=iters)
    raise ValueError(name)


def run_one(job):
    data_path, i, name, rep, iters, mu, seed, cnn = job
    from maps.dataset import load_split
    d = _cache.get(data_path)
    if d is None:
        d = _cache[data_path] = load_split(data_path)
    grid = d["maps"][i]
    start, goal = d["starts"][i] + 0.5, d["goals"][i] + 0.5
    rng = np.random.default_rng([seed, int(i), rep])  # same seed for every planner
    res = make_planner(name, grid, iters, mu, cnn).plan(start, goal, rng)
    return dict(map_index=int(i), planner=name, rep=rep, astar_len=float(d["opt_lens"][i]),
                success=res.success, first_iter=res.first_solution_iter,
                first_time_s=res.first_solution_time, final_cost=res.cost,
                nodes=res.n_nodes, time_s=res.total_time,
                predict_time_s=res.info.get("predict_time_s", 0.0),
                heat_connected=res.info.get("heat_connected"), mu_used=res.info.get("mu"),
                cost_history=res.cost_history)


_cache = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/test.npz")
    ap.add_argument("--maps", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--mu", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=412)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--cnn", action="append", default=None,
                    help="[NAME=]CHECKPOINT of a trained U-Net, repeatable; adds Neural RRT* with it")
    ap.add_argument("--tta", action="store_true", help="also run each --cnn with 8-way TTA")
    ap.add_argument("--fallback-mu", type=float, default=None,
                    help="also run each --cnn with the trust check (mu -> this value on cut heat maps)")
    ap.add_argument("--skip", action="append", default=[], help="planner to leave out, e.g. 'Neural RRT* (mirrored)'")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    cnn = cnn_specs(args.cnn, args.tta, args.fallback_mu)
    planners = [p for p in PLANNERS + list(cnn) if p not in args.skip]
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common.config import OUTPUT_DIR
    from common.utils import set_seed
    from common.viz import plot_result
    from maps.dataset import load_split

    set_seed(args.seed)
    d = load_split(args.data)
    idx = np.sort(np.random.default_rng(args.seed).choice(len(d["maps"]), args.maps, replace=False))
    jobs = [(args.data, int(i), name, rep, args.iters, args.mu, args.seed, cnn)
            for i in idx for rep in range(args.repeats) for name in planners]
    print(f"{len(jobs)} runs: {args.maps} maps x {args.repeats} repeats x {len(planners)} planners, "
          f"{args.iters} iterations each, mu = {args.mu}, {args.workers} workers", flush=True)

    from multiprocessing import Pool
    results = []
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2), 1):
            results.append(r)
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} runs done", flush=True)

    # ---- CSV
    checkpoints = [c for c in (100, 250, 500, 1000, 2000, 3000, 5000) if c <= args.iters]
    OUTPUT_DIR.mkdir(exist_ok=True)
    rows = []
    for r in results:
        row = {k: v for k, v in r.items() if k != "cost_history"}
        for c in checkpoints:
            row[f"cost_at_{c}"] = float(r["cost_history"][c - 1])
        rows.append(row)
    rows.sort(key=lambda x: (x["map_index"], x["rep"], planners.index(x["planner"])))
    with open(OUTPUT_DIR / "compare_planners.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- Summary table
    print(f"\n{'planner':<32} {'solved':>7} {'1st it (med)':>13} {'1st ms (med)':>13} "
          + " ".join(f"{'@' + str(c):>7}" for c in checkpoints) + "   (path / A*, median)")
    summary = {}
    for name in planners:
        rs = [r for r in results if r["planner"] == name]
        firsts = np.array([r["first_iter"] if r["success"] else np.inf for r in rs], float)
        ftimes = np.array([1000 * r["first_time_s"] if r["success"] else np.inf for r in rs])
        ratio = np.array([r["cost_history"] / r["astar_len"] for r in rs])
        med = {c: np.median(ratio[:, c - 1]) for c in checkpoints}
        summary[name] = (firsts, ratio)
        print(f"{name:<32} {sum(r['success'] for r in rs):>3}/{len(rs):<3} {np.median(firsts):>13.0f} "
              f"{np.median(ftimes):>13.0f} " + " ".join(f"{med[c]:>7.3f}" for c in checkpoints))
    print("(path / A* at an iteration is inf if fewer than half of the runs had a path by then)")

    # ---- Figure 1: path length vs iterations
    its = np.arange(1, args.iters + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in planners:
        ratio = summary[name][1]
        med = np.median(ratio, axis=0)
        with np.errstate(invalid="ignore"):  # inf before a path exists
            q1, q3 = np.percentile(ratio, 25, axis=0), np.percentile(ratio, 75, axis=0)
        ax.plot(its, med, color=color(name, planners), lw=2.2, label=name)
        ax.fill_between(its, q1, q3, color=color(name, planners), alpha=0.12)
    ax.axhline(1.0, color="tab:orange", ls="--", lw=1.2, label="A* (8-connected)")
    ax.set_xscale("log")
    ax.set_ylim(0.88, 1.35)
    ax.set_xlabel("iteration")
    ax.set_ylabel("path length / A* length (median, IQR shaded)")
    ax.set_title(f"Path length vs iterations, {args.maps} maps x {args.repeats} runs, mu = {args.mu}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "compare_cost_vs_iters.png", dpi=120)

    # ---- Figure 2: iterations to first path
    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    ax2.boxplot([summary[n][0][np.isfinite(summary[n][0])] for n in planners], showfliers=True)
    ax2.set_xticks(range(1, len(planners) + 1), [n.replace(" (", "\n(") for n in planners])
    ax2.set_yscale("log")
    ax2.set_ylabel("iterations to first path")
    ax2.set_title("Iterations until the first path is found")
    fig2.tight_layout()
    fig2.savefig(OUTPUT_DIR / "compare_first_path.png", dpi=120)

    # ---- Figure 3: trees with heat maps on two maps
    show_maps = idx[:2]
    fig3, axes = plt.subplots(len(show_maps), len(planners), figsize=(4.2 * len(planners), 4.4 * len(show_maps)))
    for row, i in enumerate(show_maps):
        grid = d["maps"][i]
        start, goal = d["starts"][i] + 0.5, d["goals"][i] + 0.5
        ref = d["paths"][i, :d["path_cells"][i]] + 0.5
        for col, name in enumerate(planners):
            rng = np.random.default_rng([args.seed, int(i), 0])
            res = make_planner(name, grid, min(args.iters, 1000), args.mu, cnn).plan(start, goal, rng)
            plot_result(grid, res, start, goal, ref_path=ref, ax=axes[row, col], legend=False,
                        heatmap=(None if res.info.get("heatmap") is None else
                                 np.where(res.info["heatmap"] > 0.05, res.info["heatmap"], 0)),
                        title=f"{name}\nmap #{i}: 1st path @ it {res.first_solution_iter}, "
                              f"cost {res.cost:.1f} (A* {d['opt_lens'][i]:.1f})")
            axes[row, col].title.set_fontsize(9)
    fig3.suptitle("After 1000 iterations (heat map in yellow/red, tree cyan, path blue, A* orange dashed)")
    fig3.tight_layout()
    fig3.savefig(OUTPUT_DIR / "compare_trees.png", dpi=105)
    print(f"\nSaved {OUTPUT_DIR / 'compare_planners.csv'} and 3 figures in {OUTPUT_DIR}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
