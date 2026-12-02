r"""Generate the train/val/test datasets (80/10/10 by default).

Small trial run (from the repo root):
    .venv\Scripts\python -m experiments.make_dataset --train 400 --val 50 --test 50 --tag small

Full run:
    .venv\Scripts\python -m experiments.make_dataset --train 12000 --val 1500 --test 1500 --workers 6

Writes data/{train,val,test}[_tag].npz, then checks that no map appears in
more than one split.
"""

import argparse
import os

from common.config import DATA_DIR
from common.utils import set_seed
from maps.dataset import build_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=12000)
    ap.add_argument("--val", type=int, default=1500)
    ap.add_argument("--test", type=int, default=1500)
    ap.add_argument("--kind", default="shapes")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--tag", default="", help="suffix for file names, e.g. 'small'")
    args = ap.parse_args()

    set_seed()
    sfx = f"_{args.tag}" if args.tag else ""
    sizes = {"train": args.train, "val": args.val, "test": args.test}
    print(f"Building {sizes} '{args.kind}' samples with {args.workers} worker(s)", flush=True)
    data = {split: build_split(split, n, args.kind, args.workers, DATA_DIR / f"{split}{sfx}.npz")
            for split, n in sizes.items()}

    # No map may appear in two splits.
    hashes = {split: {m.tobytes() for m in d["maps"]} for split, d in data.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = len(hashes[a] & hashes[b])
        print(f"Maps shared by {a} and {b}: {overlap}", flush=True)
        assert overlap == 0

    for name, d in data.items():
        dens = d["maps"].mean(axis=(1, 2))
        print(f"[{name}] n={len(d['maps'])}  density {dens.min():.2f}-{dens.max():.2f} "
              f"(mean {dens.mean():.2f}), optimal length {d['opt_lens'].min():.1f}-"
              f"{d['opt_lens'].max():.1f} (mean {d['opt_lens'].mean():.1f})", flush=True)


if __name__ == "__main__":
    main()
