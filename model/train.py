r"""Train the U-Net on data/{train,val}.npz. Runs on Colab (GPU) or locally (CPU).

    python -m model.train --epochs 40 --out-dir runs/unet
    python -m model.train --tag small --epochs 3 --base 8        # quick local check
    python -m model.train --target near_optimal --out-dir runs/unet_near_optimal

Writes <out-dir>/best.pt (lowest validation loss) and <out-dir>/history.csv
(loss and metrics per epoch, for the report's training curves).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from common.config import DATA_DIR
from common.utils import set_seed
from maps.dataset import load_split
from model.losses import BCEDiceLoss, confusion_counts, pos_weight_from_targets
from model.targets import near_optimal_mask
from model.unet import UNet, encode_inputs


def _near_optimal(job):
    return near_optimal_mask(*job)


def load_tensors(path: Path, target: str = "astar", slack: float = 0.02,
                 workers: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """inputs (N, 3, H, W) uint8 and target masks (N, 1, H, W) uint8.

    target "astar": the one A* path stored in the dataset.
    target "near_optimal": every cell on some path at most (1 + slack) x the
    optimal length (model/targets.py), so equally good routes are all marked.
    """
    d = load_split(path)
    x = encode_inputs(d["maps"], d["starts"], d["goals"]).astype(np.uint8)  # all values are 0/1
    if target == "astar":
        y = d["path_masks"]
    elif target == "near_optimal":
        jobs = [(g, s, t, slack) for g, s, t in zip(d["maps"], d["starts"], d["goals"])]
        if workers > 1:
            from multiprocessing import Pool
            with Pool(workers) as pool:
                y = np.stack(pool.map(_near_optimal, jobs, chunksize=256))
        else:
            y = np.stack([_near_optimal(j) for j in jobs])
    else:
        raise ValueError(f"unknown target {target!r}")
    return torch.from_numpy(x), torch.from_numpy(y.astype(np.uint8)[:, None])


def d4_augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Random 90-degree rotation + mirror (the 8 symmetries of the square).

    On an 8-connected grid a shortest path stays a shortest path under these
    transforms, so every transformed sample is still a valid sample.
    """
    k = int(torch.randint(4, (1,)))
    if k:
        x, y = torch.rot90(x, k, dims=(-2, -1)), torch.rot90(y, k, dims=(-2, -1))
    if torch.rand(1).item() < 0.5:
        x, y = torch.flip(x, dims=(-1,)), torch.flip(y, dims=(-1,))
    return x, y


def run_epoch(model, x_all, y_all, loss_fn, *, batch_size: int, device: torch.device,
              optimizer=None, scaler=None, augment: bool = False) -> dict:
    """Trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    n = x_all.shape[0]
    order = torch.randperm(n, device=x_all.device) if training else torch.arange(n, device=x_all.device)
    use_amp = device.type == "cuda"

    loss_sum, tp, fp, fn = 0.0, 0, 0, 0
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        x, y = x_all[idx].float(), y_all[idx].float()
        if augment:
            x, y = d4_augment(x, y)
        with torch.set_grad_enabled(training), \
                torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = loss_fn(logits, y)
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        loss_sum += loss.item() * len(idx)
        a, b, c = confusion_counts(logits, y)
        tp, fp, fn = tp + a, fp + b, fn + c

    return dict(loss=loss_sum / n,
                precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1),  # share of A* path cells with p > 0.5
                dice=2 * tp / max(2 * tp + fp + fn, 1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--tag", default="", help="dataset suffix, e.g. 'small' for data/train_small.npz")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/unet"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--base", type=int, default=32, help="channels at the first level")
    ap.add_argument("--depth", type=int, default=4, help="number of encoder levels")
    ap.add_argument("--pos-weight", type=float, default=None,
                    help="BCE weight of path cells; default sqrt(negatives / positives)")
    ap.add_argument("--dice-weight", type=float, default=1.0)
    ap.add_argument("--no-augment", action="store_true", help="turn off rotation/mirror augmentation")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training samples")
    ap.add_argument("--target", choices=["astar", "near_optimal"], default="astar",
                    help="astar: the dataset's single A* path; near_optimal: all paths within --slack")
    ap.add_argument("--slack", type=float, default=0.02,
                    help="near_optimal: allowed excess length, 0.02 = up to 2%% longer than optimal")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="processes for building near_optimal targets")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    args = ap.parse_args(argv)

    set_seed()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sfx = f"_{args.tag}" if args.tag else ""
    x_tr, y_tr = load_tensors(args.data_dir / f"train{sfx}.npz", args.target, args.slack, args.workers)
    x_va, y_va = load_tensors(args.data_dir / f"val{sfx}.npz", args.target, args.slack, args.workers)
    if args.limit:
        x_tr, y_tr = x_tr[:args.limit], y_tr[:args.limit]
    pos_weight = args.pos_weight if args.pos_weight is not None else pos_weight_from_targets(y_tr)
    # The whole dataset is small (12k x 4 x 64 x 64 bytes), so it lives on the device.
    x_tr, y_tr, x_va, y_va = (t.to(device) for t in (x_tr, y_tr, x_va, y_va))

    model = UNet(base=args.base, depth=args.depth).to(device)
    loss_fn = BCEDiceLoss(pos_weight, args.dice_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"target={args.target}" + (f" (slack {args.slack})" if args.target != "astar" else "")
          + f"  device={device}  train={len(x_tr)}  val={len(x_va)}  "
          f"params={n_params / 1e6:.2f}M  pos_weight={pos_weight:.2f}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    best = math.inf
    with open(args.out_dir / "history.csv", "w", newline="") as fh:
        hist = csv.writer(fh)
        hist.writerow(["epoch", "lr", "train_loss", "val_loss", "val_precision", "val_recall",
                       "val_dice", "seconds"])
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            lr = optimizer.param_groups[0]["lr"]
            tr = run_epoch(model, x_tr, y_tr, loss_fn, batch_size=args.batch_size, device=device,
                           optimizer=optimizer, scaler=scaler, augment=not args.no_augment)
            va = run_epoch(model, x_va, y_va, loss_fn, batch_size=args.batch_size, device=device)
            scheduler.step()
            secs = time.time() - t0
            improved = va["loss"] < best
            if improved:
                best = va["loss"]
                torch.save(dict(model=model.state_dict(), config=model.config, epoch=epoch,
                                val=va, pos_weight=pos_weight, args=run_args),
                           args.out_dir / "best.pt")
            hist.writerow([epoch, f"{lr:.6f}", f"{tr['loss']:.5f}", f"{va['loss']:.5f}",
                           f"{va['precision']:.4f}", f"{va['recall']:.4f}", f"{va['dice']:.4f}",
                           f"{secs:.1f}"])
            fh.flush()
            print(f"epoch {epoch:3d}/{args.epochs}  train {tr['loss']:.4f}  val {va['loss']:.4f}  "
                  f"recall {va['recall']:.3f}  dice {va['dice']:.3f}  ({secs:.1f} s)"
                  + ("  *" if improved else ""), flush=True)
    print(f"best val loss {best:.4f} -> {args.out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
