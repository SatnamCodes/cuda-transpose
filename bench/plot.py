#!/usr/bin/env python3
"""Benchmark every kernel over a sweep of square sizes and plot the results.

Usage:  make && python3 bench/plot.py [--runs 3] [--sizes 256 512 ... 8192]
Writes: results/results.csv   long-form: size, kernel, run, GB/s
        results/sweep.png     line plot, bandwidth vs matrix size
        results/bandwidth.png bar chart at the largest size
"""
import argparse
import csv
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LINE = re.compile(r"^(\S+)\s+([\d.]+) ms\s+([\d.]+) GB/s")
L2_BYTES = 32 * 2**20  # RTX 4060 Laptop L2 cache
ORDER = ["naive", "tiled", "padded", "coarsened", "cublas", "pytorch"]
OURS = 4  # first OURS entries of ORDER are our kernels
PEAK = 256.0  # GB/s: 128-bit GDDR6 @ 16 Gbps


def commands(size):
    bins = sorted(p for p in (ROOT / "build").iterdir() if p.is_file())
    if not bins:
        raise SystemExit("no binaries in build/ - run `make` first")
    cmds = [[str(b), str(size)] for b in bins]
    cmds.append([sys.executable, str(ROOT / "bench/torch_transpose.py"), str(size)])
    return cmds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="runs of each binary per size")
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--bar-size", type=int, default=4096, help="size for the bar chart")
    ap.add_argument("--replot", action="store_true", help="redraw from results/results.csv")
    args = ap.parse_args()

    rows = []  # (size, kernel, run, GB/s)
    if args.replot:
        with open(ROOT / "results/results.csv") as f:
            rows = [(int(r["size"]), r["kernel"], int(r["run"]), float(r["GBps"])) for r in csv.DictReader(f)]
        args.sizes = sorted({r[0] for r in rows})
        args.runs = max(r[2] for r in rows) + 1
    for size in [] if args.replot else args.sizes:
        for run in range(args.runs):
            for cmd in commands(size):
                out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
                if "WRONG" in out:
                    raise SystemExit(f"{cmd} failed verification:\n{out}")
                for line in out.splitlines():
                    if m := LINE.match(line):
                        rows.append((size, m[1], run, float(m[3])))
        print(f"size {size} done", file=sys.stderr)

    (ROOT / "results").mkdir(exist_ok=True)
    if not args.replot:
        with open(ROOT / "results/results.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["size", "kernel", "run", "GBps"])
            w.writerows(rows)

    # Median per (kernel, size). memcpy is measured by every binary; pool it.
    samples = defaultdict(list)
    for size, k, _, g in rows:
        samples[k, size].append(g)
    med = {key: statistics.median(v) for key, v in samples.items()}
    kernels = [k for k in ORDER if any(kk == k for kk, _ in med)]
    sizes = args.sizes
    roof = [med["memcpy", s] for s in sizes]

    # --- line plot: bandwidth vs size ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(PEAK, color="r", ls=":", label=f"DRAM peak {PEAK:.0f} GB/s")
    ax.plot(sizes, roof, "k--", label="memcpy")
    for k in kernels:
        ax.plot(sizes, [med[k, s] for s in sizes], "o-", label=k)
    l2_n = (L2_BYTES / 8) ** 0.5  # in + out = 2*n*n*4 bytes fills L2
    ax.axvspan(sizes[0] / 1.2, l2_n, color="0.92", zorder=0)
    ax.text(sizes[0], ax.get_ylim()[1] * 0.97, "in + out fit in L2", ha="left", va="top", color="0.4")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlabel("Matrix size N (N x N, fp32)")
    ax.set_ylabel("Effective bandwidth (GB/s)")
    ax.set_title(f"Transpose bandwidth vs size, median of {args.runs} runs")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "results/sweep.png", dpi=150)

    # --- bar chart at one DRAM-bound size ---
    s = args.bar_size if args.bar_size in sizes else sizes[-1]
    vals = [med[k, s] for k in kernels]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(kernels, vals, color=["#4C72B0"] * OURS + ["#888888"] * (len(kernels) - OURS))
    ax.axhline(PEAK, color="r", ls=":")
    ax.text(-0.4, PEAK, f"DRAM peak {PEAK:.0f} GB/s", va="bottom", color="r")
    ax.axhline(med["memcpy", s], ls="--", color="gray")
    ax.text(len(kernels) - 0.5, med["memcpy", s], f"memcpy {med['memcpy', s]:.0f} GB/s",
            ha="right", va="bottom", color="gray")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v / 2, f"{v:.0f}\n({100 * v / PEAK:.0f}%)",
                ha="center", va="center", color="white")
    ax.set_ylabel("Effective bandwidth (GB/s)")
    ax.set_title(f"{s}x{s} fp32 transpose (ours in blue, libraries in gray)")
    ax.set_ylim(0, PEAK * 1.12)
    ax.set_xlabel("bar labels: % of DRAM peak")
    fig.tight_layout()
    fig.savefig(ROOT / "results/bandwidth.png", dpi=150)

    # --- summary table ---
    print("kernel  " + "".join(f"{s:>8}" for s in sizes))
    for k in ["memcpy"] + kernels:
        print(f"{k:<8}" + "".join(f"{med[k, s]:8.1f}" for s in sizes))


if __name__ == "__main__":
    main()
