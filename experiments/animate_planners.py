r"""Side-by-side simulation of RRT* and Neural RRT* (U-Net) on the same test map.

Both planners get the same random seed, iteration budget and map. Each frame
shows the two trees at the same iteration, the best path so far, and below
them the path cost / A* cost over iterations, so you can see where each
planner finds its first path and how fast it improves. Costs are divided by
the 8-connected A* length, so values below 1 are normal: the planners move at
any angle, A* only in 8 directions. Trees come from RRTStar(record_growth=True).

    python -m experiments.animate_planners --cnn runs/unet/best.pt --index 0 7 42
    python -m experiments.animate_planners --cnn runs/unet/best.pt --index 933 --iters 2000 --mp4

Writes outputs/sim_map{index}.gif (or .mp4 with --mp4) and a still of the last
frame, outputs/sim_map{index}.png.
"""

import argparse
import os

import matplotlib
import numpy as np


def run(planner_cls, grid, start, goal, frames, seed, **kw):
    """Plan with record_growth on and return (result, {iteration: snapshot},
    first-path iteration). Snapshots are (nodes, parents, best_node, best_cost)."""
    res = planner_cls(grid, record_growth=True, **kw).plan(start, goal, np.random.default_rng(seed))
    first = res.first_solution_iter
    its = sorted(set(int(f) for f in frames if f <= res.iterations) | ({first} if first else set()))
    snaps = {}
    for it, (n, parents, best) in zip(its, res.growth.snapshots(its)):
        snaps[it] = (res.nodes[:n], parents.copy(), best, float(res.cost_history[it - 1]))
    return res, snaps, first


def latest(snaps, it):
    """Snapshot with the largest iteration <= it (None before the first one)."""
    keys = [k for k in snaps if k <= it]
    return snaps[max(keys)] if keys else None


def animate(d, i, cnn, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection

    from planners.neural_rrt_star import NeuralRRTStar
    from planners.rrt_star import RRTStar
    from planners.tree import extract_path

    grid = d["maps"][i]
    start, goal = d["starts"][i] + 0.5, d["goals"][i] + 0.5
    opt = float(d["opt_lens"][i])
    astar = d["paths"][i][: d["path_cells"][i]] + 0.5
    # Denser frames early on, where the first path is usually found.
    frames = np.unique(np.geomspace(1, args.iters, args.frames).astype(int))
    seed = [args.seed, int(i)]

    runs = {
        "RRT*": run(RRTStar, grid, start, goal, frames, seed, max_iters=args.iters),
        "Neural RRT* (U-Net)": run(NeuralRRTStar, grid, start, goal, frames, seed,
                                    predictor=cnn, mu=args.mu, max_iters=args.iters),
    }
    heat = runs["Neural RRT* (U-Net)"][0].info["heatmap"]
    ticks = sorted(set(frames) | {f for _, _, f in runs.values() if f})
    ticks += [ticks[-1]] * int(args.fps * 2)  # hold the last frame for ~2 s

    fig = plt.figure(figsize=(11, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.15], hspace=0.28, wspace=0.08)
    axes = [fig.add_subplot(gs[0, k]) for k in range(2)]
    cost_ax = fig.add_subplot(gs[1, :])
    h, w = grid.shape
    art = []
    for ax, (name, (res, snaps, first)) in zip(axes, runs.items()):
        ax.imshow(grid, cmap="gray_r", vmin=0, vmax=1, extent=(0, w, h, 0))
        if name != "RRT*":
            ax.imshow(np.ma.masked_where(heat <= 0.05, heat), cmap="autumn_r", alpha=0.45,
                      extent=(0, w, h, 0))
        ax.plot(astar[:, 1], astar[:, 0], "--", color="tab:orange", lw=1.4, label="A* (8-connected grid)")
        edges = LineCollection([], colors="tab:cyan", linewidths=0.6, alpha=0.85)
        ax.add_collection(edges)
        path, = ax.plot([], [], "-", color="tab:blue", lw=2.4, label="best path")
        ax.plot(start[1], start[0], "o", color="tab:green", ms=9)
        ax.plot(goal[1], goal[0], "*", color="tab:red", ms=14)
        ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_xticks([]); ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=7)
        art.append((ax, name, res, snaps, first, edges, path))

    colors = {"RRT*": "tab:blue", "Neural RRT* (U-Net)": "tab:red"}
    its = np.arange(1, args.iters + 1)
    for _, name, res, _, first, _, _ in art:
        ratio = res.cost_history / opt
        cost_ax.plot(its[: len(ratio)], ratio, color=colors[name], lw=1.6, label=name)
        if first:
            cost_ax.axvline(first, color=colors[name], ls=":", lw=1)
    cost_ax.axhline(1.0, color="tab:orange", ls="--", lw=1, label="A* (8-connected grid)")
    cost_ax.set_xlim(0, args.iters); cost_ax.set_ylim(0.85, 1.6)
    cost_ax.set_xlabel("iteration"); cost_ax.set_ylabel("path cost / A*")
    cost_ax.legend(loc="upper right", fontsize=8); cost_ax.grid(alpha=0.3)
    now = cost_ax.axvline(1, color="k", lw=1)

    def draw(t):
        for ax, name, res, snaps, first, edges, path in art:
            snap = latest(snaps, t)
            title = f"{name}\niteration {t}"
            if snap is None:
                edges.set_segments([]); path.set_data([], [])
            else:
                nodes, parents, best, cost = snap
                child = np.nonzero(parents >= 0)[0]
                edges.set_segments(np.stack([nodes[parents[child]][:, ::-1],
                                             nodes[child][:, ::-1]], axis=1))
                if best >= 0:
                    p = extract_path(nodes, list(parents), best, goal)
                    path.set_data(p[:, 1], p[:, 0])
                    title += f"  |  cost / A* = {cost / opt:.3f}"
                else:
                    path.set_data([], [])
                    title += "  |  no path yet"
                title += f"  |  {len(nodes)} nodes"
            if first:
                title += f"\nfirst path at iteration {first}" if t >= first else "\n "
            else:
                title += "\nno path found"
            ax.set_title(title, fontsize=10)
        now.set_xdata([t, t])
        return []

    fig.suptitle(f"Test map #{i}   (same seed, mu = {args.mu})", fontsize=13)
    anim = FuncAnimation(fig, draw, frames=ticks, interval=1000 / args.fps, blit=False)
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.join(args.out_dir, f"sim_map{i}")
    if args.mp4:
        anim.save(base + ".mp4", writer=FFMpegWriter(fps=args.fps), dpi=args.dpi)
    else:
        anim.save(base + ".gif", writer=PillowWriter(fps=args.fps), dpi=args.dpi)
    draw(ticks[-1]); fig.savefig(base + ".png", dpi=args.dpi * 1.5, bbox_inches="tight")
    plt.close(fig)

    out = {}
    for _, name, res, _, first, _, _ in art:
        out[name] = (first, res.cost / opt if res.success else float("inf"))
    return base, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", required=True, help="checkpoint of the trained U-Net (best.pt)")
    ap.add_argument("--data", default="data/test.npz")
    ap.add_argument("--index", type=int, nargs="+", default=[0, 1, 2], help="test map indices")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--mu", type=float, default=0.75)
    ap.add_argument("--tta", action="store_true", help="8-way test-time augmentation for the U-Net")
    ap.add_argument("--frames", type=int, default=70, help="tree snapshots per run")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--dpi", type=int, default=80)
    ap.add_argument("--mp4", action="store_true", help="write .mp4 (needs ffmpeg) instead of .gif")
    ap.add_argument("--seed", type=int, default=412)
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    from common.utils import set_seed
    from maps.dataset import load_split
    from model.heatmap import CNNHeatmap

    set_seed()
    matplotlib.use("Agg")
    d = load_split(args.data)
    cnn = CNNHeatmap(args.cnn, tta=args.tta)
    print(f"{'map':>5}  {'planner':<22} {'first path (iter)':>17} {'final cost / A*':>16}")
    for i in args.index:
        base, out = animate(d, i, cnn, args)
        for name, (first, ratio) in out.items():
            print(f"{i:>5}  {name:<22} {first if first else '-':>17} {ratio:>16.3f}")
        print(f"       -> {base}{'.mp4' if args.mp4 else '.gif'}")


if __name__ == "__main__":
    main()
