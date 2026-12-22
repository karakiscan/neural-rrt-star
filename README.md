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

## Dataset (Step 1)

```powershell
.venv\Scripts\python -m tests.test_step1
.venv\Scripts\python -m experiments.make_dataset --workers 6
.venv\Scripts\python -m experiments.plot_samples data/train.npz --n 20 --show
```

Builds `data/train.npz` (12,000), `data/val.npz` (1,500) and `data/test.npz`
(1,500): random rectangle/circle maps at 10-30% density, start and goal at least
20 cells apart in the same free region, and the optimal 8-connected A* path.
Every sample's map comes from its own seed, so no map is shared between splits
and the files can be rebuilt exactly (about 30 s), which is why `data/` is not
in git.

## Planners (Step 2)

```powershell
.venv\Scripts\python -m tests.test_step2
.venv\Scripts\python -m experiments.rrt_star_check --maps 10 --iters 4000 --show
```

* `planners/rrt.py`: plain RRT, stops at the first path.
* `planners/rrt_star.py`: RRT* with choose-parent and rewire, shrinking
  radius `min(gamma * sqrt(log n / n), 8)`, keeps improving until `max_iters`.
* `planners/collision.py`: Bresenham line collision check (no corner cutting).
* `planners/tree.py`: nearest-node search with `scipy.spatial.cKDTree`, and
  `PlanResult` (path, cost, first-solution iteration and time, cost per
  iteration, node count).
* `planners/samplers.py`: pluggable samplers. `UniformSampler` for RRT*;
  `CellWeightSampler` + `MixtureSampler` are ready for the CNN heat map.
* `common/viz.py`: `plot_planner` / `plot_result` draw map, tree and paths.

## Neural RRT* (stand-in heat map) and Informed RRT*

```powershell
.venv\Scripts\python -m tests.test_step3
.venv\Scripts\python -m experiments.compare_planners --maps 10 --repeats 5 --iters 3000 --show
```

* `model/heatmap.py`: the heat-map interface
  `predict_heatmap(grid, start, goal) -> (64, 64) array in [0, 1]`. The CNN
  implements this method. Until then there are stand-ins: `OracleHeatmap`
  (blurred, dilated A* path), `MirroredHeatmap` (the oracle flipped
  left-right, deliberately wrong) and `UniformHeatmap`.
* `planners/neural_rrt_star.py`:
  * `NeuralRRTStar(grid, predictor, mu=0.75)` is RRT* where a fraction `mu` of
    the samples comes from the heat map and the rest is uniform.
  * `InformedRRTStar(grid)` samples inside the start/goal ellipse once it has
    a path.
* Switching planners is a one-line change: `RRTStar(grid)`,
  `InformedRRTStar(grid)` or `NeuralRRTStar(grid, predictor)`.

## U-Net heat map (Step 4)

```powershell
.venv\Scripts\python -m tests.test_step4
.venv\Scripts\python -m model.train --tag small --epochs 3 --base 8   # quick local run
```

Full training runs on Colab: open `notebooks/train_unet.ipynb`, pick a T4 GPU
runtime and run all cells. It builds the dataset, trains, saves
`best.pt` + `history.csv` to Google Drive, plots the training curves and
overlays predicted heat maps on A* paths for test maps.

* `model/unet.py`: `UNet` (4 levels, 64x64 -> 4x4, max-pool keeps the one-cell
  start/goal marks) and `encode_inputs` (map / start / goal -> 3 channels).
* `model/losses.py`: weighted BCE (`pos_weight = sqrt(neg / pos)`) + Dice.
* `model/train.py`: AdamW + cosine LR, rotation/mirror augmentation (8
  symmetries), mixed precision on GPU; keeps the checkpoint with the lowest
  validation loss.
* `model/heatmap.py`: `CNNHeatmap("runs/unet/best.pt")` is the predictor:
  `NeuralRRTStar(grid, CNNHeatmap(...), mu=0.75)`.

Checkpoints (`*.pt`) and `runs/` are not in git.

## Heat-map fixes (Step 5)

```powershell
.venv\Scripts\python -m tests.test_step5
.venv\Scripts\python -m model.train --target near_optimal --out-dir runs/unet_near
.venv\Scripts\python -m experiments.eval_heatmaps --model astar=runs/unet/best.pt --model near=runs/unet_near/best.pt --tta --show-maps 933 152
.venv\Scripts\python -m experiments.compare_planners --cnn near=runs/unet_near/best.pt --tta --fallback-mu 0
```

* **Near-optimal target** (`model/targets.py`, `--target near_optimal`): train on
  every cell of some path at most `--slack` (default 2%) longer than optimal,
  instead of the one path A* returned. On an 8-connected grid there are many
  equally short paths (on average ~4.6x as many cells as one A* path), and
  near-equal detours round an obstacle on either side; the single-path target
  punishes the network for marking those.
* **TTA** (`CNNHeatmap(ckpt, tta=True)`): average the network over the 8
  rotations/mirrors of the map (one batch of 8). Where it is unsure which side of
  an obstacle to take, the average marks both.
* **Trust check** (`NeuralRRTStar(..., fallback_mu=0.0)`): if the heat band
  (heat > 0.05) does not connect start and goal, use `fallback_mu` for that run;
  with 0 the planner is plain RRT* there, so a bad heat map cannot make it worse.
* `experiments/eval_heatmaps.py` scores heat maps by what matters for sampling:
  is start linked to goal, does the band contain an optimal path, how much of
  the heat lies on near-optimal cells.

## Tree-growth animations (Step 6)

```powershell
.venv\Scripts\python -m tests.test_step6
.venv\Scripts\python -m experiments.animate_growth                                  # outputs/tree_growth.gif
.venv\Scripts\python -m experiments.animate_growth --index 11 --out outputs/growth_11.mp4
.venv\Scripts\python -m experiments.animate_growth --cnn runs/unet_near/best.pt --tta --informed
```

![RRT* vs Neural RRT* tree growth](docs/tree_growth.gif)

RRT* and Neural RRT* side by side on the same test map, start, goal, iteration
budget and seed. Each frame shows both trees after the same iteration, the best
path so far (navy) and the A* path (orange). Without `--cnn` the heat map is the
`OracleHeatmap` stand-in; `--cnn CHECKPOINT [--tta]` uses the U-Net instead, and
`--informed` adds Informed RRT* as a third panel. A `.mp4` output name writes a
video with ffmpeg; anything else writes a GIF.

* `RRTStar(..., record_growth=True)` (and so `NeuralRRTStar` / `InformedRRTStar`)
  fills `PlanResult.growth`, a `TreeGrowth` event log: when each node was added
  and to which parent, every rewire, and the best goal node after each
  iteration. It is off by default, and turning it on does not change the run.
* `TreeGrowth.snapshots(iterations)` replays the log and gives the exact tree at
  those iterations, rewires included.
* `common/viz.py`: `animate_growth(grid, results, start, goal, out_path, ...)`
  draws any number of recorded runs side by side with `FuncAnimation`.

## RRT* vs. Neural RRT* simulation with cost curve

`experiments/animate_planners.py` runs RRT* and Neural RRT* (U-Net) on the same
test map with the same seed and saves an animation of both trees growing, with
the best path and the path cost / A* over iterations:

```
python -m experiments.animate_planners --cnn runs/unet/best.pt --index 1247 667 42 --iters 1500
```

It writes `outputs/sim_map{i}.gif` (`--mp4` for video) and a still of the last
frame. For the statistics, compare only these two planners with
`compare_planners --cnn U-Net=runs/unet/best.pt --skip "Informed RRT*"
--skip "Neural RRT* (oracle)" --skip "Neural RRT* (mirrored)"`. Both are in the
Colab notebook. Costs are relative to the 8-connected A* length, so values a
little below 1 are expected (the planners move at any angle).

It is built on `record_growth` / `TreeGrowth` above and adds a path cost / A*
panel below the two trees, with the first-path iterations marked.

The report table (paired RRT* vs Neural RRT* runs: success rate, first-path
iteration and time, path length / A* at each checkpoint, share of runs where
Neural RRT* was faster, Wilcoxon signed-rank p-value) comes from the CSV:

```
python -m experiments.report_table
```

## Limitations

- **Equal-length paths.** On an 8-connected grid there are often many shortest
  paths of the same length, and A* returns one of them. The U-Net is trained on
  that one path, so where two routes are (nearly) equally short, e.g. around
  either side of an obstacle, it can split its heat between both branches,
  leave a gap in the band, or pick the side A* did not. We tried a near-optimal
  training target (`--target near_optimal`) and test-time augmentation; they
  did not give a clear improvement, so the results use the plain A* target.
  The uniform quarter of the samples (mu = 0.75) lets the planner still find
  a path when the heat map is wrong.
- **Coverage underestimates quality.** "A* path coverage" counts a correct band
  around an equally short path as a miss.
- **Small, synthetic, static maps.** 64x64 2D grids from one generator, a point
  robot and no moving obstacles; other map styles or sizes would need new
  training data.
- **Iterations vs wall-clock time.** The U-Net runs once per query (a few ms on
  a CPU). On these small maps RRT* finds its first path in about as long, so
  fewer iterations do not always mean less time; the gain should grow with
  harder maps and more expensive collision checks.
- **Few tuned settings.** Only mu was compared (0, 0.25, 0.5, 0.75, 0.9 on 100
  validation maps x 3 runs; 0.75 had the lowest mean iterations to the first
  path). Its gain over 0.5 is small. Step size and iteration budget were not
  tuned, and the planners are pure Python, so absolute times are only comparable
  within this project.
