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
