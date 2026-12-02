"""Generate the train/test datasets.

Small trial run (from the repo root):
    .venv\\Scripts\\python -m experiments.make_dataset --train 200 --test 50 --tag small

Full run:
    .venv\\Scripts\\python -m experiments.make_dataset --train 15000 --test 500 --workers 6

Writes data/train[_tag].npz and data/test[_tag].npz, then checks that no test
map also appears in the train set.
"""

import argparse
import os

import numpy as np

from common.config import DATA_DIR
from common.utils import set_seed
from maps.dataset import build_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=15000)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--kind", default="shapes")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--tag", default="", help="suffix for file names, e.g. 'small'")
    args = ap.parse_args()

    set_seed()
    sfx = f"_{args.tag}" if args.tag else ""
    print(f"Building {args.train} train + {args.test} test '{args.kind}' samples "
          f"with {args.workers} worker(s)")
    train = build_split("train", args.train, args.kind, args.workers,
                        DATA_DIR / f"train{sfx}.npz")
    test = build_split("test", args.test, args.kind, args.workers,
                       DATA_DIR / f"test{sfx}.npz")

    # Train and test must not share maps.
    train_hashes = {m.tobytes() for m in train["maps"]}
    overlap = sum(m.tobytes() in train_hashes for m in test["maps"])
    print(f"Test maps also in train: {overlap}")
    assert overlap == 0

    for name, d in (("train", train), ("test", test)):
        dens = d["maps"].mean(axis=(1, 2))
        print(f"[{name}] density {dens.min():.2f}-{dens.max():.2f} (mean {dens.mean():.2f}), "
              f"optimal length {d['opt_lens'].min():.1f}-{d['opt_lens'].max():.1f} "
              f"(mean {d['opt_lens'].mean():.1f})")


if __name__ == "__main__":
    main()
