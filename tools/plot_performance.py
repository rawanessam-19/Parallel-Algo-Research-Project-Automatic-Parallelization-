
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)


def load_summary(dataset):
    candidates = []

    # Only read summary CSV files, not raw benchmark CSV files.
    for path in RESULTS.rglob(f"summary_{dataset}.csv"):
        try:
            with path.open("r", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                required = {"impl", "workers", "total_mean_s", "speedup"}

                if not reader.fieldnames or not required.issubset(reader.fieldnames):
                    continue

                rows = list(reader)

            if rows:
                candidates.append((path.stat().st_mtime, path, rows))

        except (OSError, csv.Error, UnicodeError):
            continue

    if not candidates:
        raise FileNotFoundError(
            f"No valid summary CSV found for {dataset}"
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, path, rows = candidates[0]

    print("Using summary:", path.name)

    return {
        row["impl"]: {
            "time": float(row["total_mean_s"]),
            "speedup": float(row["speedup"]),
        }
        for row in rows
    }


# Load latest x1 and x4 summary results
x1 = load_summary("highway_x1")
x4 = load_summary("highway_x4")

implementations = [name for name in x1 if name in x4]

if not implementations:
    raise ValueError("No common implementations found in x1 and x4 summaries.")

labels = {
    "sequential": "Sequential",
    "auto_vec": "Auto-vectorized",
    "auto_parallel_2": "Auto-parallel (2)",
    "auto_parallel_4": "Auto-parallel (4)",
    "openmp_1": "OpenMP (1)",
    "openmp_2": "OpenMP (2)",
    "openmp_4": "OpenMP (4)",
    "mpi_1": "MPI (1)",
    "mpi_2": "MPI (2)",
    "mpi_4": "MPI (4)",
    "ispc": "ISPC",
}

names = [labels.get(name, name) for name in implementations]
positions = np.arange(len(implementations))
width = 0.38


# Graph 1: Execution time comparison
fig, ax = plt.subplots(figsize=(13, 6))

ax.bar(
    positions - width / 2,
    [x1[n]["time"] for n in implementations],
    width,
    label="x1"
)

ax.bar(
    positions + width / 2,
    [x4[n]["time"] for n in implementations],
    width,
    label="x4"
)

ax.set_title("Execution Time Comparison")
ax.set_ylabel("Mean execution time (seconds)")
ax.set_xticks(positions)
ax.set_xticklabels(names, rotation=35, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(OUTPUT / "execution_time_comparison.png", dpi=300)
plt.close(fig)


# Graph 2: Speedup comparison
fig, ax = plt.subplots(figsize=(13, 6))

ax.bar(
    positions - width / 2,
    [x1[n]["speedup"] for n in implementations],
    width,
    label="x1"
)

ax.bar(
    positions + width / 2,
    [x4[n]["speedup"] for n in implementations],
    width,
    label="x4"
)

ax.axhline(1, linestyle="--", linewidth=1, label="Sequential baseline")
ax.set_title("Speedup Comparison")
ax.set_ylabel("Speedup relative to sequential")
ax.set_xticks(positions)
ax.set_xticklabels(names, rotation=35, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(OUTPUT / "speedup_comparison.png", dpi=300)
plt.close(fig)


# Graph 3: MPI scaling
fig, ax = plt.subplots(figsize=(8, 5))

for dataset, data in [("x1", x1), ("x4", x4)]:
    workers = []
    times = []

    for count in [1, 2, 4]:
        key = f"mpi_{count}"

        if key in data:
            workers.append(count)
            times.append(data[key]["time"])

    if workers:
        ax.plot(workers, times, marker="o", label=dataset)

ax.set_title("MPI Scaling")
ax.set_xlabel("MPI processes")
ax.set_ylabel("Mean execution time (seconds)")
ax.set_xticks([1, 2, 4])
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(OUTPUT / "mpi_scaling_total_time.png", dpi=300)
plt.close(fig)


# Confirm generated files
print("\nAll three graphs generated successfully:")

for filename in [
    "execution_time_comparison.png",
    "speedup_comparison.png",
    "mpi_scaling_total_time.png",
]:
    path = OUTPUT / filename

    if path.exists():
        print(f"[OK] {path}")
    else:
        print(f"[ERROR] Missing: {path}")
