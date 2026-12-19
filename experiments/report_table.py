r"""Report table: RRT* vs Neural RRT* (U-Net), from outputs/compare_planners.csv.

Run compare_planners first (RRT* and one --cnn model), then:

    python -m experiments.report_table
    python -m experiments.report_table --neural "Neural RRT* (U-Net)"

Both planners ran on the same maps with the same seeds, so runs are compared in
pairs (same map, same repeat). Writes outputs/report_table.md and prints it.
"""

import argparse
import csv
import math

import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["success"] = r["success"] == "True"
        for k, v in list(r.items()):
            if k in ("planner", "success", "heat_connected"):
                continue
            try:
                r[k] = float(v) if v not in ("", "None") else math.nan
            except ValueError:
                pass
    return rows


def fmt(x, nd=0):
    return "-" if not np.isfinite(x) else f"{x:,.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/compare_planners.csv")
    ap.add_argument("--base", default="RRT*")
    ap.add_argument("--neural", default=None, help="planner name; default: the first Neural RRT* (...)")
    ap.add_argument("--out", default="outputs/report_table.md")
    args = ap.parse_args()

    from scipy.stats import wilcoxon

    rows = load(args.csv)
    names = list(dict.fromkeys(r["planner"] for r in rows))
    neural = args.neural or next(n for n in names if n.startswith("Neural RRT*")
                                 and n not in ("Neural RRT* (oracle)", "Neural RRT* (mirrored)"))
    key = lambda r: (int(r["map_index"]), int(r["rep"]))
    by = {n: {key(r): r for r in rows if r["planner"] == n} for n in (args.base, neural)}
    pairs = sorted(set(by[args.base]) & set(by[neural]))
    B = [by[args.base][k] for k in pairs]
    N = [by[neural][k] for k in pairs]
    maps = len({k[0] for k in pairs})
    checkpoints = sorted(int(c[8:]) for c in rows[0] if c.startswith("cost_at_"))

    def col(rs, f):
        return np.array([f(r) for r in rs], float)

    first = lambda r: r["first_iter"] if r["success"] else np.inf
    t_first = lambda r: 1000 * (r["first_time_s"] + r["predict_time_s"]) if r["success"] else np.inf
    fb, fn = col(B, first), col(N, first)
    tb, tn = col(B, t_first), col(N, t_first)
    both = np.isfinite(fb) & np.isfinite(fn)

    lines = [f"**{args.base} vs {neural}**: {maps} test maps x {len(pairs) // max(maps, 1)} seeds "
             f"= {len(pairs)} paired runs, {checkpoints[-1]} iterations each.", "",
             f"| Metric | {args.base} | {neural} | Change |", "|---|---:|---:|---:|"]

    def row(name, b, n, change=""):
        lines.append(f"| {name} | {b} | {n} | {change} |")

    sb, sn = sum(r["success"] for r in B), sum(r["success"] for r in N)
    row("Runs with a path", f"{sb}/{len(B)} ({100 * sb / len(B):.1f}%)",
        f"{sn}/{len(N)} ({100 * sn / len(N):.1f}%)")
    mb, mn = np.median(fb), np.median(fn)
    row("First path, iteration (median)", fmt(mb), fmt(mn), f"{100 * (mn - mb) / mb:+.1f}%")
    ab, an = fb[both].mean(), fn[both].mean()
    row("First path, iteration (mean, runs solved by both)", fmt(ab), fmt(an),
        f"{100 * (an - ab) / ab:+.1f}%")
    qb, qn = np.median(tb), np.median(tn)
    row("First path, time in ms (median, incl. U-Net)", fmt(qb, 1), fmt(qn, 1),
        f"{100 * (qn - qb) / qb:+.1f}%")
    pred = np.nanmedian(col(N, lambda r: 1000 * r["predict_time_s"]))
    row("U-Net prediction time, ms (median)", "-", fmt(pred, 1))
    for c in checkpoints:
        cb = np.median(col(B, lambda r: r[f"cost_at_{c}"] / r["astar_len"]))
        cn = np.median(col(N, lambda r: r[f"cost_at_{c}"] / r["astar_len"]))
        ch = f"{100 * (cn - cb) / cb:+.1f}%" if np.isfinite(cb) and np.isfinite(cn) else ""
        row(f"Path length / A* at iteration {c} (median)", fmt(cb, 3), fmt(cn, 3), ch)

    win = (fn < fb).sum(); tie = (fn == fb).sum(); lose = (fn > fb).sum()
    p = wilcoxon(fn[both], fb[both]).pvalue if both.sum() > 0 else math.nan
    lines += ["",
              f"Paired runs where {neural} found its first path earlier: {win}/{len(pairs)} "
              f"({100 * win / len(pairs):.1f}%), same iteration: {tie}, later: {lose}.",
              f"Wilcoxon signed-rank test on first-path iterations (runs solved by both): p = {p:.2g}.",
              "",
              "Path length is divided by the 8-connected A* length; values slightly below 1 are "
              "expected because the planners move at any angle. Medians are over all runs "
              "(a run without a path yet counts as infinite)."]
    text = "\n".join(lines)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
