# Neural RRT* on 2D grid maps (MCE412)

Course project by Can and Emir. We implement Neural RRT* (Wang et al., 2020),
where a neural network predicts a promising region of the map and RRT* samples
from it, and compare it against a from-scratch RRT* baseline on 64x64 2D
occupancy grids.

## Layout

| Folder         | Contents                                                       |
|----------------|----------------------------------------------------------------|
| `common/`      | Shared config (`config.py`) and helpers (`utils.py`)           |
| `maps/`        | Map generation and loading                                     |
| `planners/`    | RRT* baseline and Neural RRT*                                  |
| `model/`       | The neural network that predicts the promising region          |
| `experiments/` | Scripts that run the planners and collect metrics              |
| `notebooks/`   | Jupyter / Colab notebooks (training runs on Colab)             |
| `tests/`       | Smoke test and other checks                                    |
| `outputs/`     | Generated plots and results (not committed)                    |

## Conventions

* A map is a `numpy.uint8` array of shape `(H, W)`, default `64 x 64`.
* `0` = free, `1` = obstacle.
* Points are `(row, col)`. Row grows downward, col grows rightward. Cell
  `(r, c)` covers `[r, r+1) x [c, c+1)`.
* Call `common.utils.set_seed()` at the start of every script. The default
  seed is `412` (in `common/config.py`); it seeds Python, NumPy and PyTorch.

## Setup (Windows, PowerShell)

```powershell
py -3 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv\Scripts\python -m pip install -r requirements.txt
```

On Colab, `pip install -r requirements.txt` is enough (it has GPU torch already).

## Smoke test

Run from the repo root:

```powershell
.venv\Scripts\python -m tests.smoke_test
```

It checks the seeding and the map convention, then writes
`outputs/smoke_test.png`.
