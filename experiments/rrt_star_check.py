r"""Step 2 done-criterion check: RRT and RRT* on 10 test maps.

Done when RRT* finds a path on all 10 maps and its path length approaches the
A* length as iterations grow.

    .venv\Scripts\python -m experiments.rrt_star_check --maps 10 --iters 4000 --show

Writes outputs/rrt_star_check.csv and three figures in outputs/.

Note: A* moves on the 8-connected grid, RRT* moves in continuous space, so
RRT* can end up slightly *shorter* than A* (ratio a bit below 1.0). That is
expected: 8-connected paths can't take arbitrary angles.
"""

import argparse
import csv
import time

import matplotlib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/test.npz")
    ap.add_argument("--maps", type=int, default=10)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=412)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from common.config import OUTPUT_DIR
    from common.utils import set_seed
    from common.viz import plot_planner, plot_result
    from maps.dataset import load_split
    from planners.rrt import RRT
    from planners.rrt_star import RRTStar

    set_seed(args.seed)
    d = load_split(args.data)
    idx = np.sort(np.random.default_rng(args.seed).choice(len(d["maps"]), args.maps, replace=False))
    checkpoints = [c for c in (100, 250, 500, 1000, 2000, 4000, 8000) if c <= args.iters]
    if args.iters not in checkpoints:
        checkpoints.append(args.iters)

    rows, runs = [], []
    print(f"{'map':>5} {'A*':>6} | {'RRT':>6} {'it':>5} | {'RRT* 1st':>8} {'it':>5} {'ms':>5} | "
          + " ".join(f"{c:>6}" for c in checkpoints) + " | nodes   time")
    for k, i in enumerate(idx):
        grid = d["maps"][i]
        start = d["starts"][i] + 0.5
        goal = d["goals"][i] + 0.5
        a_len = float(d["opt_lens"][i])
        ref = d["paths"][i, :d["path_cells"][i]] + 0.5
        rng = np.random.default_rng([args.seed, int(i)])

        rrt = RRT(grid, max_iters=args.iters).plan(start, goal, rng)
        rs = RRTStar(grid, max_iters=args.iters).plan(start, goal, rng)
        runs.append((i, grid, start, goal, ref, a_len, rrt, rs))

        at = {c: float(rs.cost_history[c - 1]) for c in checkpoints}
        print(f"{i:>5} {a_len:6.1f} | {rrt.cost:6.1f} {rrt.iterations:5d} | "
              f"{rs.cost_history[rs.first_solution_iter - 1] if rs.success else float('inf'):8.1f} "
              f"{rs.first_solution_iter or -1:5d} {1000 * (rs.first_solution_time or 0):5.0f} | "
              + " ".join(f"{at[c]:6.1f}" for c in checkpoints)
              + f" | {rs.n_nodes:5d} {rs.total_time:5.1f}s", flush=True)
        rows.append(dict(
            map_index=int(i), astar_len=a_len,
            rrt_success=rrt.success, rrt_cost=rrt.cost, rrt_iters=rrt.iterations,
            rrt_time_s=rrt.total_time, rrt_nodes=rrt.n_nodes,
            rrtstar_success=rs.success,
            rrtstar_first_iter=rs.first_solution_iter, rrtstar_first_time_s=rs.first_solution_time,
            rrtstar_first_cost=float(rs.cost_history[rs.first_solution_iter - 1]) if rs.success else np.inf,
            rrtstar_final_cost=rs.cost, rrtstar_nodes=rs.n_nodes, rrtstar_time_s=rs.total_time,
            **{f"rrtstar_cost_at_{c}": at[c] for c in checkpoints},
        ))

    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_DIR / "rrt_star_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- Summary / done criterion
    ok = sum(r["rrtstar_success"] for r in rows)
    ratios = {c: np.array([r[f"rrtstar_cost_at_{c}"] / r["astar_len"] for r in rows]) for c in checkpoints}
    first_ratio = np.array([r["rrtstar_first_cost"] / r["astar_len"] for r in rows])
    rrt_ratio = np.array([r["rrt_cost"] / r["astar_len"] for r in rows])
    print(f"\nRRT* found a path on {ok}/{len(rows)} maps")
    print(f"RRT  path / A*: median {np.median(rrt_ratio):.3f}")
    print(f"RRT* path / A* at first solution: median {np.median(first_ratio):.3f}")
    for c in checkpoints:
        fin = ratios[c][np.isfinite(ratios[c])]
        print(f"RRT* path / A* after {c:5d} it: median {np.median(fin):.3f}, "
              f"worst {fin.max():.3f}  ({len(fin)}/{len(rows)} solved)")

    # ---- Figure 1: trees on all maps
    cols = 5
    nrow = int(np.ceil(len(runs) / cols))
    fig, axes = plt.subplots(nrow, cols, figsize=(3.3 * cols, 3.5 * nrow))
    for ax, (i, grid, s, g, ref, a_len, rrt, rs) in zip(axes.flat, runs):
        plot_result(grid, rs, s, g, ref_path=ref, ax=ax, legend=False,
                    title=f"#{i}  RRT* {rs.cost:.1f} / A* {a_len:.1f}")
        ax.title.set_fontsize(9)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(runs):]:
        ax.axis("off")
    fig.suptitle(f"RRT* after {args.iters} iterations (cyan = tree, blue = RRT* path, "
                 f"orange dashed = A*)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "rrt_star_trees.png", dpi=110)

    # ---- Figure 2: convergence of path length to A*
    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    its = np.arange(1, args.iters + 1)
    curves = []
    for (i, *_rest, rs) in runs:
        a_len = _rest[4]
        c = rs.cost_history / a_len
        curves.append(c)
        ax2.plot(its, c, color="tab:blue", alpha=0.25, lw=1)
    curves = np.array(curves)
    with np.errstate(all="ignore"):
        med = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan
                        for col in curves.T])
    ax2.plot(its, med, color="tab:blue", lw=2.5, label="RRT* median over maps")
    ax2.axhline(1.0, color="tab:orange", ls="--", label="A* (8-connected optimum)")
    ax2.axhline(np.median(rrt_ratio), color="tab:red", ls=":", label="RRT median (first path)")
    ax2.set_xscale("log")
    ax2.set_xlabel("iteration")
    ax2.set_ylabel("path length / A* length")
    ax2.set_ylim(0.85, max(1.6, np.nanmax(med) + 0.05))
    ax2.set_title(f"RRT* path length vs iterations on {len(runs)} test maps")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(OUTPUT_DIR / "rrt_star_convergence.png", dpi=120)

    # ---- Figure 3: RRT vs RRT* early vs late on the first map
    i, grid, s, g, ref, a_len, rrt, _ = runs[0]
    rng = np.random.default_rng([args.seed, int(i), 1])
    early = RRTStar(grid, max_iters=min(500, args.iters)).plan(s, g, rng)
    fig3, ax3 = plt.subplots(1, 3, figsize=(15, 5.2))
    plot_result(grid, rrt, s, g, ref_path=ref, ax=ax3[0],
                title=f"RRT (stops at first path): {rrt.cost:.1f}")
    plot_result(grid, early, s, g, ref_path=ref, ax=ax3[1],
                title=f"RRT* after {early.iterations} it: {early.cost:.1f}")
    plot_result(grid, runs[0][7], s, g, ref_path=ref, ax=ax3[2],
                title=f"RRT* after {args.iters} it: {runs[0][7].cost:.1f}  (A* {a_len:.1f})")
    fig3.tight_layout()
    fig3.savefig(OUTPUT_DIR / "rrt_vs_rrt_star.png", dpi=110)
    print(f"\nSaved {OUTPUT_DIR / 'rrt_star_check.csv'} and 3 figures in {OUTPUT_DIR}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
