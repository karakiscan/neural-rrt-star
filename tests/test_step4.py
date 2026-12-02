"""Checks for the U-Net, its training loop and the CNN heat-map predictor.

    .venv\\Scripts\\python -m tests.test_step4

Uses tiny networks and a tiny dataset, so it runs on CPU in well under a minute.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch

from common.utils import empty_map, set_seed
from maps.dataset import build_split
from model.heatmap import CNNHeatmap
from model.losses import BCEDiceLoss, confusion_counts, pos_weight_from_targets
from model.train import d4_augment, main as train_main
from model.unet import UNet, encode_inputs
from planners.neural_rrt_star import NeuralRRTStar


def check_encoding_and_shapes() -> None:
    g = empty_map()
    g[0, 0] = 1
    x = encode_inputs(g[None], np.array([[3.7, 5.2]]), np.array([[60, 61]]))
    assert x.shape == (1, 3, 64, 64) and x.dtype == np.float32
    assert x[0, 0, 0, 0] == 1 and x[0, 0].sum() == 1
    assert x[0, 1, 3, 5] == 1 and x[0, 1].sum() == 1  # (row, col), floored
    assert x[0, 2, 60, 61] == 1 and x[0, 2].sum() == 1
    assert UNet(base=8)(torch.zeros(2, 3, 64, 64)).shape == (2, 1, 64, 64)
    print("Encoding / shape checks passed")


def check_loss_and_augment() -> None:
    y = torch.zeros(1, 1, 10, 10)
    y[0, 0, 0, :4] = 1  # 4 positives, 96 negatives
    assert abs(pos_weight_from_targets(y) - (96 / 4) ** 0.5) < 1e-6
    logits = torch.full_like(y, -10.0)
    logits[0, 0, 0, :2] = 10.0
    logits[0, 0, 5, 5] = 10.0
    assert confusion_counts(logits, y) == (2, 1, 2)
    x = torch.zeros(1, 3, 64, 64)
    x[0, 1, 5, 9] = 1
    for _ in range(20):  # input and target must be transformed together
        xa, ya = d4_augment(x, x[:, 1:2].clone())
        assert torch.equal(xa[:, 1:2], ya)
    print("Loss / augmentation checks passed")


def check_can_overfit() -> None:
    """If loss and backprop are wired correctly, the net memorises 4 samples."""
    set_seed()
    x, y = torch.zeros(4, 3, 64, 64), torch.zeros(4, 1, 64, 64)
    for i in range(4):
        r = 10 + 12 * i
        x[i, 1, r, 5] = x[i, 2, r, 58] = 1
        y[i, 0, r, 5:59] = 1
    model, loss_fn = UNet(base=8), BCEDiceLoss(pos_weight=5.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(150):
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.25 * losses[0], (losses[0], losses[-1])
    print(f"Overfit check passed (loss {losses[0]:.3f} -> {losses[-1]:.3f})")


def check_train_and_plan() -> None:
    """Train 2 epochs on a tiny real dataset, then plan with the CNN predictor."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for split, n in (("train", 48), ("val", 16)):
            build_split(split, n, out=tmp / f"{split}_t.npz")
        out = tmp / "run"
        train_main(["--data-dir", str(tmp), "--tag", "t", "--out-dir", str(out), "--epochs", "2",
                    "--batch-size", "16", "--base", "8", "--device", "cpu"])
        assert (out / "best.pt").exists()
        assert len((out / "history.csv").read_text().splitlines()) == 3
        cnn = CNNHeatmap(out / "best.pt")

        g = empty_map()
        g[:50, 30:34] = 1
        s, t = (10.5, 10.5), (10.5, 55.5)
        h = cnn.predict_heatmap(g, s, t)
        assert h.shape == g.shape and h.min() >= 0 and h.max() <= 1
        assert (h[g == 1] == 0).all(), "no heat on obstacles"
        r = NeuralRRTStar(g, cnn, mu=0.5, max_iters=1500).plan(np.array(s), np.array(t),
                                                               np.random.default_rng(3))
        assert r.success
        print(f"  {r.info['planner']:<36} {r.summary()}")
    print("Train + plan check passed")


if __name__ == "__main__":
    check_encoding_and_shapes()
    check_loss_and_augment()
    check_can_overfit()
    check_train_and_plan()
    print("All Step 4 checks passed")
