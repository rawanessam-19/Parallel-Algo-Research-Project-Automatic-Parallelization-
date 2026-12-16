"""plot_performance.py - figures and summary tables for the Phase 2 paper.

Reads the raw CSVs written by tools/run_benchmarks.c (results/benchmarks/benchmarks_<tag>.csv)
and results/benchmarks/ablation.csv, and writes:
  results/figures/*.pdf / *.png      figures used in the paper
  results/summary/summary_all.csv            one row per (dataset, version) with both speedups

Speedup is reported against two baselines:
  scalar     = bin/sequential (auto-vectorization disabled)
  vectorized = bin/auto_vec   (same source, compiler SIMD on)  <- the fair one
Error bars are one standard deviation over the timed repetitions; for ratios
the relative errors of numerator and denominator are combined.

Run from the project root:  python tools/plot_performance.py
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
BENCH = RES / "benchmarks"
SUMMARY = RES / "summary"
FIG.mkdir(parents=True, exist_ok=True)
SUMMARY.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "lines.linewidth": 1.2, "lines.markersize": 4,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL_W = 3.45  # IEEE single column width in inches

FAMILIES = [  # (label, prefix, colour, marker)
    ("GCC auto-parallel", "auto_parallel_", "#1f77b4", "o"),
    ("OpenMP", "openmp_", "#2ca02c", "s"),
    ("MPI", "mpi_", "#d62728", "^"),
    ("ISPC+OpenMP", "ispc_omp_", "#9467bd", "D"),
]


def load(tag):
    rows = {}
    with open(BENCH / f"benchmarks_{tag}.csv", newline="") as f:
        for r in csv.DictReader(f):
            for k in r:
                if k not in ("impl",):
                    r[k] = float(r[k])
            rows[r["impl"]] = r
    return rows


def ratio(a, sa, b, sb):
    """a/b and its 1-sigma error."""
    q = a / b
    return q, q * math.sqrt((sa / a) ** 2 + (sb / b) ** 2)


def family_points(rows, prefix, base):
    """worker counts, speedups and errors for one family, vs `base` row."""
    w, s, e = [], [], []
    if prefix == "ispc_omp_" and "ispc" in rows:   # ISPC on one core = 1 worker
        q, d = ratio(base["total_mean"], base["total_std"], rows["ispc"]["total_mean"], rows["ispc"]["total_std"])
        w.append(1); s.append(q); e.append(d)
    if prefix == "auto_parallel_" and "auto_vec" in rows:  # 1 worker = auto_vec
        w.append(1); s.append(1.0 if base is rows["auto_vec"] else rows["sequential"]["total_mean"] / rows["auto_vec"]["total_mean"]); e.append(0)
    for name, r in sorted(rows.items(), key=lambda kv: kv[1]["workers"]):
        if name.startswith(prefix):
            q, d = ratio(base["total_mean"], base["total_std"], r["total_mean"], r["total_std"])
            w.append(int(r["workers"])); s.append(q); e.append(d)
    return w, s, e


def fig_scaling(tags, titles, fname):
    fig, axes = plt.subplots(1, len(tags), figsize=(COL_W * 2, 2.3), sharey=False)
    for ax, tag, title in zip(axes, tags, titles):
        rows = load(tag)
        base = rows["auto_vec"]
        for label, prefix, col, mk in FAMILIES:
            w, s, e = family_points(rows, prefix, base)
            if w:
                ax.errorbar(w, s, yerr=e, label=label, color=col, marker=mk, capsize=2)
        ax.plot([1, 8], [1, 8], ls=":", color="grey", lw=0.8, label="linear")
        ax.axhline(1, color="black", lw=0.6)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xlabel("Threads / processes")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Speedup vs. vectorized seq.")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{fname}.{ext}", dpi=300)
    plt.close(fig)


def fig_breakdown(tags, titles, fname):
    """Stacked bars: background, threshold, communication, per version."""
    order = ["sequential", "auto_vec", "auto_parallel_8", "openmp_8", "mpi_1", "mpi_4", "mpi_8", "ispc", "ispc_omp_8"]
    labels = ["Seq.\nscalar", "Auto-\nvec", "Auto-\npar 8", "OMP 8", "MPI 1", "MPI 4", "MPI 8", "ISPC", "ISPC+\nOMP 8"]
    fig, axes = plt.subplots(1, len(tags), figsize=(COL_W * 2, 2.2))
    for ax, tag, title in zip(axes, tags, titles):
        rows = load(tag)
        bg = [rows[o]["bg_mean"] * 1e3 for o in order]
        th = [rows[o]["thr_mean"] * 1e3 for o in order]
        cm = [rows[o]["comm_mean"] * 1e3 for o in order]
        x = range(len(order))
        ax.bar(x, bg, color="#8c564b", label="Background")
        ax.bar(x, th, bottom=bg, color="#1f77b4", label="Classification")
        ax.bar(x, cm, bottom=[a + b for a, b in zip(bg, th)], color="#ff7f0e", label="MPI scatter+gather")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_ylabel("Time per run (ms)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(a + b + c for a, b, c in zip(bg, th, cm)) * 1.08)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{fname}.{ext}", dpi=300)
    plt.close(fig)


def fig_size_sweep(fname):
    """Fixed M=50, K=100; only the resolution changes (1x, 2x, 4x)."""
    tags = ["highway_s1", "highway_s2", "highway_s4"]
    px = []
    data = {k: [] for k in ["auto_parallel_8", "openmp_8", "mpi_8", "ispc", "ispc_omp_8"]}
    errs = {k: [] for k in data}
    for t in tags:
        rows = load(t)
        px.append(rows["sequential"]["w"] * rows["sequential"]["h"] / 1e6)
        base = rows["auto_vec"]
        for k in data:
            q, d = ratio(base["total_mean"], base["total_std"], rows[k]["total_mean"], rows[k]["total_std"])
            data[k].append(q); errs[k].append(d)
    names = {"auto_parallel_8": ("GCC auto-par (8)", "#1f77b4", "o"), "openmp_8": ("OpenMP (8)", "#2ca02c", "s"),
             "mpi_8": ("MPI (8)", "#d62728", "^"), "ispc": ("ISPC (1 core)", "#e377c2", "v"),
             "ispc_omp_8": ("ISPC+OpenMP (8)", "#9467bd", "D")}
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    for k, (lab, col, mk) in names.items():
        ax.errorbar(px, data[k], yerr=errs[k], label=lab, color=col, marker=mk, capsize=2)
    ax.axhline(1, color="black", lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(px)
    ax.set_xticklabels(["320x240", "640x480", "1280x960"])
    ax.set_xlabel("Frame size (M = 50, K = 100 fixed)")
    ax.set_ylabel("Speedup vs. vectorized seq.")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=6.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{fname}.{ext}", dpi=300)
    plt.close(fig)


def summary():
    out = SUMMARY / "summary_all.csv"
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["dataset", "impl", "workers", "total_ms", "std_ms", "speedup_vs_scalar",
                     "speedup_vs_vectorized", "efficiency_vs_own_1_worker"])
        for p in sorted(BENCH.glob("benchmarks_*.csv")):
            tag = p.stem.replace("benchmarks_", "")
            rows = load(tag)
            seq, vec = rows["sequential"], rows["auto_vec"]
            for name, r in rows.items():
                fam = name.rsplit("_", 1)[0] if name[-1].isdigit() else name
                one = rows.get(fam + "_1") or (vec if fam == "auto_parallel" else rows.get("ispc") if fam == "ispc_omp" else r)
                eff = (one["total_mean"] / r["total_mean"]) / r["workers"]
                wr.writerow([tag, name, int(r["workers"]), f"{r['total_mean']*1e3:.3f}", f"{r['total_std']*1e3:.3f}",
                             f"{seq['total_mean']/r['total_mean']:.2f}", f"{vec['total_mean']/r['total_mean']:.2f}",
                             f"{eff:.2f}"])
    print("wrote", out)


if __name__ == "__main__":
    summary()
    fig_scaling(["highway_x1", "highway_x4", "pedestrians_x1"],
                ["(a) Highway 320x240", "(b) Highway 1280x960", "(c) Pedestrians 360x240"],
                "fig_scaling")
    fig_breakdown(["highway_x1", "highway_x4"], ["(a) Highway 320x240, M=100, K=1000", "(b) Highway 1280x960, M=50, K=100"], "fig_breakdown")
    fig_size_sweep("fig_size_sweep")
    print("figures in", FIG)
