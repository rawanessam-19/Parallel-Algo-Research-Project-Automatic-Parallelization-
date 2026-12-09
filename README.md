# CSE355 Phase II – Parallel Background Subtraction (code + commands)

All commands are run from the **project root** (the folder that contains `src/`, `datasets/`, `Makefile`).
Recommended environment: **WSL2 Ubuntu** (or any Linux): `sudo apt install build-essential openmpi-bin libopenmpi-dev ispc python3-pip`
and `pip install numpy pillow pandas matplotlib`.

## 1. Files and where they go

| File | Purpose |
|---|---|
| `Makefile` | builds every version into `bin/` |
| `src/common.h` | shared timing / data loading / result printing |
| `src/sequential.c` | sequential reference (also built as the auto-vectorization version) – **replaces your old file** |
| `src/openmp.c` | OpenMP version (threads set with `-t`) |
| `src/auto_parallel.c` | compiler auto-parallelization (GCC `-ftree-parallelize-loops`), no pragmas |
| `src/mpi.c` | MPI version (scatter / compute / gather, comm time measured separately) |
| `src/ispc_kernel.ispc`, `src/ispc_main.c` | optional ISPC (SIMD) version |
| `tools/prepare_data.py` | CDnet frames -> one grayscale `.bin` file (optional upscaling) |
| `tools/compare_masks.py` | counts mismatching pixels between two mask files |
| `tools/run_benchmarks.py` | runs all versions / worker counts, writes CSV; `--check` = correctness |
| `tools/analyze.py` | speedup, efficiency, stage tables + figures |

Generated (not source): `data/*.bin`, `bin/*`, `build/*` (compiler reports), `results/benchmarks_*.csv`,
`results/summary_*.csv`, `results/correctness_*.csv`, `results/figures/*.png`, `results/masks/*.bin`.

## 2. Algorithm used (same in every version)

`sum[i] = Σ_j train[j][i]` (integers) and `mask = 255 if |cur·M − sum| > T·M else 0`.
This equals `|cur − mean| > T` exactly, but with integers only, so **all masks must be pixel-identical**
(no floating-point ordering issues).

## 3. Prepare the data (once per size)

```bash
python tools/prepare_data.py --seq datasets/baseline/highway --out data/highway_x1.bin --train 100 --frames 1000 --scale 1
python tools/prepare_data.py --seq datasets/baseline/highway --out data/highway_x4.bin --train 50  --frames 100  --scale 4
# optional, big (~0.5 GB RAM):
python tools/prepare_data.py --seq datasets/baseline/highway --out data/highway_x8.bin --train 50  --frames 50   --scale 8
```
Training frames = first M frames (before `temporalROI`), test frames = frames from the start of `temporalROI`.

## 4. Build

```bash
make all PAR_THREADS="2 4 8"     # sequential, auto_vec, auto_par (one exe per N), openmp, mpi
make ispc                        # optional
make profile                     # gprof build -> bin/sequential_pg
```
Compiler reports for the paper: `build/auto_vec.vec.txt` (auto-vectorized loops) and
`build/auto_parallel_N.parloops2.txt` (lines `SUCCESS: may be parallelized` / `FAILED: <reason>`).
`make auto_par` also prints a summary of SUCCESS / FAILED counts.

## 5. Run one version manually

```bash
bin/sequential   data/highway_x1.bin -r 10 -T 30
bin/auto_vec     data/highway_x1.bin -r 10 -T 30
bin/auto_parallel_4 data/highway_x1.bin -r 10 -T 30
bin/openmp       data/highway_x1.bin -t 4 -r 10 -T 30
mpirun -np 4 bin/mpi data/highway_x1.bin -r 10 -T 30
bin/ispc_bin     data/highway_x1.bin -r 10 -T 30
```
Each run does 1 warm-up + `-r` timed repetitions and prints mean ± std per stage.

## 6. Correctness (do this first)

```bash
python tools/run_benchmarks.py --data data/highway_x1.bin --tag highway_x1 --threads 1 2 4 8 --check
```
Prints "mismatching pixels: 0 … pixel-identical" for every version -> `results/correctness_highway_x1.csv`.

## 7. Benchmarks + figures

Use thread/process counts up to your **physical** core count (e.g. `--threads 1 2 4 6` on a 6-core CPU).
```bash
python tools/run_benchmarks.py --data data/highway_x1.bin --tag highway_x1 --threads 1 2 4 8 --reps 10
python tools/run_benchmarks.py --data data/highway_x4.bin --tag highway_x4 --threads 1 2 4 8 --reps 10
python tools/analyze.py --tag highway_x1
python tools/analyze.py --tag highway_x4
```
If MPI complains about too few slots add `--mpi-extra="--oversubscribe"` (but then don't report those points).
On MS-MPI use `--mpirun mpiexec --np-flag -n`.

## 8. Profiling (paper section: identifying hotspots)

```bash
# gprof (sequential only)
make profile && ./bin/sequential_pg data/highway_x1.bin -r 3 && gprof bin/sequential_pg gmon.out > results/gprof_sequential.txt
# perf (Linux; native Linux/VM – default WSL2 kernels often lack perf)
perf stat -e cycles,instructions,cache-references,cache-misses ./bin/sequential data/highway_x4.bin -r 3
perf stat -e cycles,instructions,cache-references,cache-misses ./bin/openmp data/highway_x4.bin -t 4 -r 3
perf record -g ./bin/sequential data/highway_x4.bin -r 3 && perf report
```
Intel VTune (only on Intel CPUs): `vtune -collect hotspots -- ./bin/sequential data/highway_x4.bin -r 3`.

## 9. Windows without WSL (OpenMP only, MSVC "x64 Native Tools" prompt)

```bat
cl /O2 /openmp src\openmp.c /Fe:bin\openmp.exe
cl /O2 src\sequential.c /Fe:bin\sequential.exe
bin\openmp.exe data\highway_x1.bin -t 4 -r 10
```
GCC-only features (auto-parallelization reports, gprof) and `perf` need WSL2 / Linux / MSYS2.

## 10. Hardware to record in the paper
`lscpu` (CPU model, cores), `free -h`, `gcc --version`, `mpirun --version`, `ispc --version`, OS.
