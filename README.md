# CSE444 Research Project: Automatic Parallelization of Background Subtraction

Team 8: Rawan Essam Hussein (23P0309), Ahmed Mohamed Elshahed (23P0088)

We take a sequential C implementation of frame-averaging background subtraction and compare compiler-driven parallelization (GCC auto-vectorization and `-ftree-parallelize-loops`) with explicit OpenMP, MPI, ISPC and ISPC+OpenMP versions. Every version is checked pixel by pixel against the sequential output.

- Phase I proposal: `docs/phase1/Phase_I_Research_Proposal_Background_Subtraction.pdf`
- **Phase II paper: `docs/phase2/phase2_paper.pdf`** (LaTeX source in `docs/phase2/`)
- Phase III presentation: `docs/phase3/Phase_3_presentation.pptx`

## Main results (AMD Ryzen 7 7435HS laptop, 8 cores, AVX2, WSL2 Ubuntu 24.04, GCC 13.3, `-O3 -march=native`)

Speedup over the **vectorized** sequential build (mean of 30 runs). Full tables in `results/summary/summary_all.csv`.

| Version | Highway 320x240 | Highway 1280x960 | Pedestrians 360x240 |
|---|---:|---:|---:|
| GCC auto-parallel, 8 threads | 2.90x | 5.69x | 2.64x |
| OpenMP, 8 threads | 2.76x | 5.70x | 2.54x |
| MPI, 8 processes | 0.65x | 2.84x | 0.55x |
| ISPC, 1 core | 1.79x | 4.14x | 1.51x |
| ISPC + OpenMP, 8 threads | 3.14x | 13.74x | 2.75x |

All 16 configurations produced bit-identical masks on all 6 datasets (96 comparisons, 0 mismatching pixels; see `results/logs/log_*.txt`).

All files in `results/benchmarks/`, `results/logs/` and `results/summary/` come from the Ryzen laptop run used in the paper. `results/i5_rerun/` holds a later rerun on a 4-core Intel i5-1035G1 laptop, which is not used in the paper. Its `mpi_8` rows are not valid: Open MPI refused `--bind-to core` with 8 ranks on 4 cores. `tools/run_benchmarks.c` now uses `--bind-to core:overload-allowed`, which also runs on smaller machines.

## How it works

1. **Background:** for each pixel, add up its value over the M training frames.
2. **Classification:** a pixel in a test frame is foreground if `|pixel - mean| > T`.

We multiply both sides by M and use the sum instead of the mean (`|pixel*M - sum| > T*M`), so everything stays in integers and every version should give exactly the same mask.

How each version does it:

- **auto_vec:** the same file as sequential, with GCC vectorization turned on.
- **auto_parallel:** GCC creates the threads. We only keep the loops simple and mark the arrays `__restrict`. The thread count is fixed when compiling, so there is one program per count.
- **OpenMP:** the pixels are split between threads with `#pragma omp`.
- **MPI:** rank 0 loads the data and sends each rank its pixels from every frame, each rank computes on its own part, then rank 0 collects the masks.
- **ISPC:** `foreach` puts one pixel in each SIMD lane. `ispc_omp` also gives each OpenMP thread its own block of pixels.
- **Loop swap (`-DINTERCHANGE`):** goes frame by frame instead of pixel by pixel in the background step, so memory is read in order. It is in both `sequential.c` and `auto_parallel.c`, and `make ablation` builds it as `sequential_ic`, `auto_vec_ic` and `auto_parallel_4_ic`. On Highway 1280x960, one vectorized core goes from 181.2 ms to 29.5 ms (6.1x), see `results/benchmarks/ablation.csv`.

## Project layout

| Path | Contents |
|---|---|
| `include/common.h` | Shared timer, data loader, command-line options and CSV reporting |
| `src/sequential.c` | Sequential reference (also built as `auto_vec`); `-DINTERCHANGE` selects the swapped background loop. Can also save the masks as PNGs |
| `src/auto_parallel.c` | Same kernels with no pragmas, for `-ftree-parallelize-loops`; also has `-DINTERCHANGE` |
| `src/openmp.c` | Explicit OpenMP version |
| `src/mpi.c` | MPI version (block distribution with `MPI_Type_vector`) |
| `src/ispc_kernel.ispc`, `src/ispc_main.c` | ISPC kernels; driver builds `ispc` (1 core) and `ispc_omp` (ISPC + OpenMP) |
| `src/image_io.c`, `include/image_io.h`, `include/stb_*.h` | Image loading and saving (stb_image, stb_image_write) |
| `tools/prepare_data.c` | CDnet frames to binary dataset |
| `tools/run_benchmarks.c` | Runs every version, checks correctness, writes CSVs |
| `tools/compare_masks.c` | Counts mismatching pixels between two mask files |
| `tools/plot_performance.py` | Builds `results/summary/summary_all.csv` and the figures in `results/figures/` |
| `scripts/run_all.sh` | The full experiment used for the paper |
| `scripts/profile_gprof.sh` | gprof profile of the sequential code (x1 and x4) |
| `scripts/profile_perf_vtune.sh` | perf and VTune profiles |
| `scripts/export_visualizations.sh` | Saves the mean background and the masks of every dataset as PNGs |
| `results/benchmarks/` | Raw timing CSVs per dataset, plus `ablation.csv` |
| `results/summary/` | Speedup and efficiency per dataset, and `summary_all.csv` |
| `results/logs/` | Console log of each benchmark run (with the correctness check) and `machine.txt` |
| `results/profiling/` | gprof, perf and VTune outputs |
| `results/compiler_reports/` | GCC vectorization reports and `parloops` dumps |
| `results/figures/` | Figures generated by `plot_performance.py` (copied to `docs/phase2/figures/` for LaTeX) |
| `results/visualizations/` | PNGs from `export_visualizations.sh`, one folder per dataset |
| `results/i5_rerun/` | Rerun on the 4-core i5 laptop (not used in the paper) |
| `docs/phase1/` | Phase I proposal |
| `docs/phase2/` | Phase II paper (LaTeX + PDF) |
| `docs/phase3/` | Phase III presentation |
| `datasets/baseline/` | CDnet 2014 input frames (highway, office, pedestrians, PETS2006) |

Generated, not committed: `bin/` (executables), `build/` (objects and raw compiler dumps), `data/` (binary datasets from `make data`), `results/masks/` (output masks used for the correctness check).

## How to reproduce

Needs GCC with OpenMP, an MPI implementation, ISPC 1.32 (optional) and Python 3 with matplotlib. On Windows, use WSL2 or MSYS2.

```sh
make all ablation        # build every version (ISPC=/path/to/ispc if not on PATH)
make data                # build data/*.bin from datasets/baseline/{highway,pedestrians}
sh scripts/run_all.sh    # 30 reps, 1,2,4,8 workers, correctness check, ablation
bash scripts/export_visualizations.sh   # background and mask PNGs in results/visualizations/
sh scripts/profile_gprof.sh        # gprof profiles (results/profiling/gprof_laptop_*.txt)
sh scripts/profile_perf_vtune.sh   # perf and VTune profiles
python3 tools/plot_performance.py
cd docs/phase2 && pdflatex phase2_paper.tex && pdflatex phase2_paper.tex
```

If a script fails with a syntax error after cloning on Windows, it has Windows line endings. Fix it with `sed -i 's/\r$//' scripts/*.sh`.

The Makefile also has `make <version>` for one version (`sequential`, `auto_vec`, `auto_par`, `openmp`, `mpi`, `ispc`, `ispc_omp`), `make profile` for the gprof build, `make bench` to build and run everything, and `make clean`, which deletes all of `bin/` and `build/`.

### Running one version

```sh
bin/sequential data/highway_x1.bin -r 10 -T 30
bin/auto_parallel_4 data/highway_x1.bin -r 10 -T 30
bin/openmp data/highway_x1.bin -t 4 -r 10 -T 30
mpirun -np 4 bin/mpi data/highway_x1.bin -r 10 -T 30      # MS-MPI: mpiexec -n 4 bin\mpi.exe ...
bin/ispc_omp data/highway_x1.bin -t 4 -r 10 -T 30
```

| Option | Meaning | Default |
|---|---|---:|
| `-r` | Timed repetitions (one extra warm-up run is not counted) | 10 |
| `-T` | Threshold | 30 |
| `-t` | Threads, for `openmp` and `ispc_omp` | 1 |
| `-o` | Save the masks to a file | off |

Each program prints one CSV line on stdout and a readable summary on stderr. Set `EXPORT_VISUALIZATIONS=1` when running `bin/sequential` to also save PNGs.

To compare two saved mask files: `bin/compare_masks a.bin b.bin` (returns 0 if they are the same).

### Running the benchmark on one dataset

```sh
bin/run_benchmarks data/highway_x1.bin highway_x1 30 1,2,4 --check -T 30
```

The arguments are the data file, a name for the output files, the repetitions and the thread counts. `--check` compares the masks with the sequential ones first. Paths can't have spaces in them. It writes `results/benchmarks/benchmarks_<name>.csv` and `results/summary/summary_<name>.csv`.

On Windows with MS-MPI the runner calls `mpiexec -n`. Use `ARCH=` (empty) to build for generic x86-64 instead of the host CPU.

## Datasets

| Name | Scene | Resolution | M (training) | K (test) |
|---|---|---|---:|---:|
| highway_x1 | highway | 320x240 | 100 | 1000 |
| highway_x4 | highway | 1280x960 | 50 | 100 |
| pedestrians_x1 | pedestrians | 360x240 | 100 | 800 |
| highway_s1 / s2 / s4 | highway | 320x240 / 640x480 / 1280x960 | 50 | 100 |

Each `.bin` file has the width, height, M and K as int32, then the M training frames and K test frames, one byte per pixel. To build one: `bin/prepare_data <scene folder> <out.bin> M K scale`.

The `s1`-`s4` sets keep M and K fixed so that only the resolution changes. Test frames start at each scene's temporal ROI. The x1 and x4 files match the SHA-256 hashes of our Phase I data:
`16ff8b99...b7ec98` (x1) and `eb74abbc...790f1a` (x4).

## Profiling

- `results/profiling/gprof_laptop_x1.txt`, `gprof_laptop_x4.txt` (laptop, used in the paper): `classify` takes 88% / 39% of the time, `estimate_background` 12% / 59%. `gprof_sequential_*.txt` are the same runs from an earlier Linux VM.
- `results/profiling/perf_*.txt` (laptop): perf sampling gives the same split as gprof; hardware counters show IPC 3.53 vs 1.82 and L1-D miss rate 6.4% vs 18.2% (small vs large frames). `perf_annotate_estimate_background_x4.txt` shows 91% of stage-1 samples stalled on the strided load. Re-run with `sh scripts/profile_perf_vtune.sh` (also runs VTune if installed; run `source /opt/intel/oneapi/vtune/latest/env/vars.sh` first).
- `results/profiling/vtune_*.txt` (laptop, user-mode sampling since the CPU is AMD): hotspots agree with perf on the small frames; on the large frames the VTune collector slows the strided stage 1 (150 -> 386 ms), so its percentages there are only a ranking. The threading analysis of OpenMP with 8 threads shows zero spin/sync overhead. (Gprof needs long runs: we used `-r 100` and `-r 50`; with the default 10 reps it collects too few samples.) Re-run with `sh scripts/profile_gprof.sh`.
- `results/compiler_reports/`: GCC vectorization reports and the `parloops` dump (3 loops "SUCCESS: may be parallelized").

## Notes on the measurements

- Speedups are reported against both the scalar build (`-fno-tree-vectorize`) and the vectorized build. The vectorized one is the fair baseline; the scalar one mixes SIMD and multicore gains.
- MPI time includes scatter and gather of the data every run; the CSVs keep computation and communication in separate columns.
- All versions use the same timer (`now_s()` in `common.h`).
