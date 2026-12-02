"""Project-wide constants and conventions.

Map convention (used by every module in this repo):
    * A map is a 2D numpy array of dtype uint8 with shape (H, W).
    * 0 = free cell, 1 = obstacle cell.
    * Points are (row, col) pairs. row grows downward, col grows rightward.
      Continuous points use floats in the same frame; cell (r, c) covers
      [r, r+1) x [c, c+1).
    * Default map size is 64 x 64.
"""

from pathlib import Path

import numpy as np

# Map convention
MAP_SIZE: int = 64
MAP_DTYPE = np.uint8
FREE: int = 0
OBSTACLE: int = 1

# Reproducibility
DEFAULT_SEED: int = 412

# Paths
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
OUTPUT_DIR: Path = ROOT_DIR / "outputs"
DATA_DIR: Path = ROOT_DIR / "data"
