"""Shared plotting for maps, planner trees and paths.

All points are continuous (row, col); a cell (r, c) spans [r, r+1) x [c, c+1),
so A* cell paths are drawn through cell centres (+0.5).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def plot_planner(grid: np.ndarray, start=None, goal=None, nodes: Optional[np.ndarray] = None,
                 parents: Optional[np.ndarray] = None, path: Optional[np.ndarray] = None,
                 ref_path: Optional[np.ndarray] = None, title: str = "", ax=None,
                 heatmap: Optional[np.ndarray] = None, legend: bool = True):
    """Draw the map, and optionally a heat map, the tree, the planner path and a
    reference (A*) path. Returns the axes."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    h, w = grid.shape
    ext = (0, w, h, 0)
    ax.imshow(grid, cmap="gray_r", vmin=0, vmax=1, origin="upper", extent=ext)
    if heatmap is not None:
        ax.imshow(np.ma.masked_where(heatmap <= 0, heatmap), cmap="autumn_r", alpha=0.6,
                  origin="upper", extent=ext)
    if nodes is not None and parents is not None and len(nodes) > 1:
        child = np.nonzero(parents >= 0)[0]
        segs = np.stack([nodes[parents[child]][:, ::-1], nodes[child][:, ::-1]], axis=1)
        ax.add_collection(LineCollection(segs, colors="tab:cyan", linewidths=0.5, alpha=0.8))
        ax.plot(nodes[:, 1], nodes[:, 0], ".", color="tab:cyan", ms=1.5)
    if ref_path is not None:
        ax.plot(ref_path[:, 1], ref_path[:, 0], "--", color="tab:orange", lw=1.8, label="A*")
    if path is not None:
        ax.plot(path[:, 1], path[:, 0], "-", color="tab:blue", lw=2.2, label="planner")
    if start is not None:
        ax.plot(start[1], start[0], "o", color="tab:green", ms=8, label="start")
    if goal is not None:
        ax.plot(goal[1], goal[0], "*", color="tab:red", ms=13, label="goal")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    if title:
        ax.set_title(title)
    if legend and (path is not None or ref_path is not None):
        ax.legend(loc="upper right", fontsize=7)
    return ax


def plot_result(grid, result, start, goal, ref_path=None, title=None, ax=None, **kw):
    """plot_planner for a planners.tree.PlanResult."""
    if title is None:
        title = f"{result.info.get('planner', '')}  " + (
            f"cost {result.cost:.1f}, {result.n_nodes} nodes" if result.success else "no path")
    return plot_planner(grid, start, goal, result.nodes, result.parents, result.path,
                        ref_path, title, ax, **kw)


def _tree_segments(nodes: np.ndarray, parents: np.ndarray) -> np.ndarray:
    child = np.nonzero(parents >= 0)[0]
    return np.stack([nodes[parents[child]][:, ::-1], nodes[child][:, ::-1]], axis=1)


def _path_at(nodes: np.ndarray, parents: np.ndarray, best: int, goal) -> Optional[np.ndarray]:
    if best < 0:
        return None
    out = [np.asarray(goal, float)]
    while best != -1:
        out.append(nodes[best])
        best = parents[best]
    return np.array(out[::-1])


def animate_growth(grid: np.ndarray, results, start, goal, out_path, titles=None,
                   ref_path: Optional[np.ndarray] = None, ref_cost: Optional[float] = None,
                   heatmaps=None, frames: int = 100, fps: int = 12, hold_s: float = 2.0,
                   dpi: int = 80, suptitle: str = ""):
    """Side-by-side animation of how each planner's tree grows on the same map.

    `results` are PlanResults from planners run with record_growth=True. Frame k
    shows every tree as it was after the same iteration, with the best path found
    so far. Writes a GIF (Pillow) or, for .mp4, a video (ffmpeg). Returns out_path.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection

    if any(r.growth is None for r in results):
        raise ValueError("run the planners with record_growth=True")
    n_it = max(len(r.growth.best_node) for r in results)
    its = np.unique(np.linspace(1, n_it, max(2, frames)).round().astype(int))
    its = np.concatenate([its, np.full(int(round(hold_s * fps)), n_it)])  # pause on the end
    titles = titles or [r.info.get("planner", "") for r in results]
    heatmaps = heatmaps or [r.info.get("heatmap") for r in results]

    k = len(results)
    fig, axes = plt.subplots(1, k, figsize=(4.6 * k, 5.0), squeeze=False)
    axes = axes[0]
    artists = []
    for ax, r, title, heat in zip(axes, results, titles, heatmaps):
        plot_planner(grid, start, goal, ref_path=ref_path, ax=ax, heatmap=heat, legend=False)
        ax.set_title(title, fontsize=11, pad=18)
        ax.set_xticks([])
        ax.set_yticks([])
        lc = LineCollection([], colors="tab:cyan", linewidths=0.6, alpha=0.9)
        ax.add_collection(lc)
        (dots,) = ax.plot([], [], ".", color="tab:cyan", ms=1.5)
        (path_line,) = ax.plot([], [], "-", color="navy", lw=2.6)
        label = ax.text(0.5, 1.01, "", transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=9, family="monospace")
        # each result replays its own events; a run that stopped early keeps its last tree
        last = len(r.growth.best_node)
        snaps = [(n, p.copy(), b) for n, p, b in r.growth.snapshots([min(i, last) for i in its])]
        artists.append((r, lc, dots, path_line, label, snaps))
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="tab:cyan", lw=1, label="tree"),
               Line2D([], [], color="navy", lw=2.6, label="best path so far")]
    if ref_path is not None:
        handles.append(Line2D([], [], color="tab:orange", ls="--", lw=1.8, label="A*"))
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95 if suptitle else 1))

    def update(f):
        out = []
        for r, lc, dots, path_line, label, snaps in artists:
            n, parents, best = snaps[f]
            nodes = r.nodes[:n]
            lc.set_segments(_tree_segments(nodes, parents) if n > 1 else [])
            dots.set_data(nodes[:, 1], nodes[:, 0])
            path = _path_at(nodes, parents, best, goal)
            if path is None:
                path_line.set_data([], [])
                status = "no path yet"
            else:
                path_line.set_data(path[:, 1], path[:, 0])
                cost = float(np.sum(np.hypot(*np.diff(path, axis=0).T)))
                status = f"path/A* {cost / ref_cost:.3f}" if ref_cost else f"cost {cost:.1f}"
            label.set_text(f"it {its[f]:>5}  {n:>5} nodes  {status}")
            out += [lc, dots, path_line, label]
        return out

    anim = FuncAnimation(fig, update, frames=len(its), blit=False)
    out_path = str(out_path)
    writer = FFMpegWriter(fps=fps) if out_path.lower().endswith(".mp4") else PillowWriter(fps=fps)
    anim.save(out_path, writer=writer, dpi=dpi)
    plt.close(fig)
    return out_path
