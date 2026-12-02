"""Build (map, start, goal, optimal path) samples and save them as .npz.

Each sample has its own map. A sample's map comes from a seed that depends on
(split, index), so train and test never share a map seed, and any sample can be
regenerated exactly from its seed.

Start/goal pairs are drawn from the same 4-connected free region. With the
no-corner-cutting rule in maps/astar.py, 8-connected movement reaches exactly
the 4-connected region, so every kept pair is connected and A* always succeeds.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy import ndimage

from common.config import DEFAULT_SEED, FREE, MAP_SIZE
from maps.astar import astar
from maps.generator import generate_map

SPLIT_IDS = {"train": 0, "test": 1, "val": 2}
MIN_START_GOAL_DIST = 20.0  # cells; keeps problems from being trivial
MAX_PAIR_TRIES = 50


def sample_seed(split: str, index: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([DEFAULT_SEED, SPLIT_IDS[split], index])


def sample_start_goal(grid: np.ndarray, rng: np.random.Generator,
                      min_dist: float = MIN_START_GOAL_DIST):
    """Pick start and goal on free cells in the same connected region, at least
    min_dist apart. Returns (start, goal) or None if no such pair was found."""
    labels, n = ndimage.label(grid == FREE)  # 4-connected
    if n == 0:
        return None
    free_cells = np.argwhere(labels > 0)
    for _ in range(MAX_PAIR_TRIES):
        s = free_cells[rng.integers(len(free_cells))]
        region = np.argwhere(labels == labels[tuple(s)])
        far = region[np.linalg.norm(region - s, axis=1) >= min_dist]
        if len(far):
            g = far[rng.integers(len(far))]
            return (int(s[0]), int(s[1])), (int(g[0]), int(g[1]))
    return None


def make_sample(split: str, index: int, kind: str = "shapes",
                size: int = MAP_SIZE) -> Dict:
    rng = np.random.default_rng(sample_seed(split, index))
    while True:  # resample the map in the rare case no valid pair exists
        grid = generate_map(kind, rng, size)
        pair = sample_start_goal(grid, rng)
        if pair is None:
            continue
        start, goal = pair
        path, length = astar(grid, start, goal)
        if path is None:  # should not happen, see module docstring
            continue
        mask = np.zeros_like(grid)
        rows, cols = np.asarray(path).T
        mask[rows, cols] = 1
        return dict(map=grid, start=start, goal=goal, path=path,
                    path_mask=mask, opt_len=length)


def _make(args):
    return make_sample(*args)


def build_split(split: str, n: int, kind: str = "shapes", workers: int = 1,
                out: Optional[Path] = None, log_every: int = 1000) -> Dict[str, np.ndarray]:
    """Generate n samples for one split and optionally save them to out (.npz)."""
    jobs = [(split, i, kind) for i in range(n)]
    t0 = time.perf_counter()
    samples = []
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for s in pool.imap(_make, jobs, chunksize=64):
                samples.append(s)
                if len(samples) % log_every == 0:
                    _progress(split, len(samples), n, t0)
    else:
        for job in jobs:
            samples.append(_make(job))
            if len(samples) % log_every == 0:
                _progress(split, len(samples), n, t0)
    print(f"[{split}] {n} samples in {time.perf_counter() - t0:.1f} s")

    max_len = max(len(s["path"]) for s in samples)
    paths = np.full((n, max_len, 2), -1, dtype=np.int16)
    for i, s in enumerate(samples):
        paths[i, :len(s["path"])] = s["path"]
    data = dict(
        maps=np.stack([s["map"] for s in samples]),
        starts=np.array([s["start"] for s in samples], dtype=np.int16),
        goals=np.array([s["goal"] for s in samples], dtype=np.int16),
        path_masks=np.stack([s["path_mask"] for s in samples]),
        opt_lens=np.array([s["opt_len"] for s in samples], dtype=np.float32),
        paths=paths,  # padded with -1
        path_cells=np.array([len(s["path"]) for s in samples], dtype=np.int16),
        sample_ids=np.arange(n, dtype=np.int32),
        split=np.array(split),
        kind=np.array(kind),
    )
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **data)
        print(f"[{split}] saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return data


def _progress(split, done, n, t0):
    el = time.perf_counter() - t0
    eta = el / done * (n - done)
    print(f"[{split}] {done}/{n}  {el:.0f} s elapsed, ~{eta:.0f} s left", flush=True)


def load_split(path) -> Dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
