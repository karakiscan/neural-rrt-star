"""Step 0 smoke test: check the environment and the map convention, then plot.

Run from the repo root:
    .venv\\Scripts\\python -m tests.smoke_test          (saves the plot)
    .venv\\Scripts\\python -m tests.smoke_test --show   (also opens a plot window)
"""

import sys

import matplotlib

SHOW = "--show" in sys.argv
if not SHOW:
    matplotlib.use("Agg")  # write to file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import scipy
import torch

from common.config import MAP_SIZE, OUTPUT_DIR
from common.utils import empty_map, is_free, plot_map, set_seed, validate_map


def main() -> None:
    print(f"numpy {np.__version__} | scipy {scipy.__version__} | "
          f"matplotlib {matplotlib.__version__} | torch {torch.__version__}")

    # Seeding gives identical draws
    a = set_seed().random(3)
    b = set_seed().random(3)
    assert np.allclose(a, b), "seeding is not reproducible"
    t1 = (set_seed(), torch.rand(3))[1]
    t2 = (set_seed(), torch.rand(3))[1]
    assert torch.equal(t1, t2), "torch seeding is not reproducible"

    # Map convention
    grid = empty_map()
    validate_map(grid)
    assert grid.shape == (MAP_SIZE, MAP_SIZE) and grid.dtype == np.uint8
    assert grid.sum() == 0
    start, goal = (5.0, 5.0), (58.0, 58.0)
    assert is_free(grid, start) and is_free(grid, goal)
    assert not is_free(grid, (-1, 0)) and not is_free(grid, (0, MAP_SIZE))

    # A small obstacle to check orientation: rows 20-29, cols 40-49
    demo = grid.copy()
    demo[20:30, 40:50] = 1
    validate_map(demo)
    assert not is_free(demo, (25, 45)) and is_free(demo, (45, 25))

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    plot_map(grid, start, goal, path=[start, goal], title="Empty 64x64 map", ax=axes[0])
    plot_map(demo, start, goal, title="Block at rows 20-29, cols 40-49", ax=axes[1])
    fig.tight_layout()
    out = OUTPUT_DIR / "smoke_test.png"
    fig.savefig(out, dpi=120)
    print(f"All checks passed. Plot saved to {out}")
    if SHOW:
        plt.show()


if __name__ == "__main__":
    main()
