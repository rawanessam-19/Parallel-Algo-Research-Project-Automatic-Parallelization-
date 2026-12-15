# CSE355 Research Project: Automatic Parallelization of Background Subtraction

Team 8: Rawan Essam Hussein (23P0309), Ahmed Mohamed Elshahed (23P0088)

We take a sequential C implementation of frame-averaging background subtraction and compare compiler-driven parallelization (GCC auto-vectorization and `-ftree-parallelize-loops`) with explicit OpenMP, MPI, ISPC and ISPC+OpenMP versions. Every version is checked pixel by pixel against the sequential output.

- Phase I proposal: `docs/Phase_I_Research_Proposal_Background_Subtraction.pdf`
- **Phase II paper: `paper/phase2_paper.pdf`** (LaTeX source in `paper/`)

## Main results (AMD Ryzen 7 7435HS laptop, 8 cores, AVX2, WSL2 Ubuntu 24.04, GCC 13.3, `-O3 -march=native`)

Speedup over the **vectorized** sequential build (mean of 30 runs). Full tables in `results/summary_all.csv`.

| Version | Highway 320x240 | Highway 1280x960 | Pedestrians 360x240 |
|---|---:|---:|---:|
| GCC auto-parallel, 8 threads | 2.90x | 5.69x | 2.64x |
| OpenMP, 8 threads | 2.76x | 5.70x | 2.54x |
| MPI, 8 processes | 0.65x | 2.84x | 0.55x |
| ISPC, 1 core | 1.79x | 4.14x | 1.51x |
| ISPC + OpenMP, 8 threads | 3.14x | 13.74x | 2.75x |

All 16 configurations produced bit-identical masks on all 6 datasets (96 comparisons, 0 mismatching pixels; see `results/log_*.txt`).

## Project layout

| Path | Contents |
|---|---|
| `include/common.h` | Shared timer, data loader, command-line options and CSV reporting |
| `src/sequential.c` | Sequential reference (also built as `auto_vec`); `-DINTERCHANGE` selects the interchanged background loop |
| `src/auto_parallel.c` | Same kernels with no pragmas, for `-ftree-parallelize-loops` |
| `src/openmp.c` | Explicit OpenMP version |
| `src/mpi.c` | MPI version (block distribution with `MPI_Type_vector`) |
| `src/ispc_kernel.ispc`, `src/ispc_main.c` | ISPC kernels; driver builds `ispc` (1 core) and `ispc_omp` (ISPC + OpenMP) |
| `src/image_io.c`, `include/image_io.h`, `include/stb_*.h` | Image loading (stb_image) |
| `tools/prepare_data.c` | CDnet frames to binary dataset |
| `tools/run_benchmarks.c` | Runs every version, checks correctness, writes CSVs |
| `tools/compare_masks.c` | Counts mismatching pixels between two mask files |
| `tools/plot_performance.py` | Builds `results/summary_all.csv` and the paper figures |
| `scripts/run_all.sh` | The full experiment used for the paper |
| `results/` | Raw CSVs, logs, machine info, profiling, compiler reports, figures |
| `paper/` | Phase II paper (LaTeX + PDF) |

## How to reproduce

Needs GCC with OpenMP, an MPI implementation, ISPC 1.32 (optional) and Python 3 with matplotlib. On Windows, use WSL2 or MSYS2.

```sh
make all ablation        # build every version (ISPC=/path/to/ispc if not on PATH)
make data                # build data/*.bin from datasets/baseline/{highway,pedestrians}
sh scripts/run_all.sh    # 30 reps, 1,2,4 workers, correctness check, ablation
python3 tools/plot_performance.py
cd paper && pdflatex phase2_paper.tex && pdflatex phase2_paper.tex
```

A single dataset can be run with, for example:

```sh
bin/run_benchmarks data/highway_x1.bin highway_x1 30 1,2,4 --check -T 30
```

On Windows with MS-MPI the runner calls `mpiexec -n`. Use `ARCH=` (empty) to build for generic x86-64 instead of the host CPU.

## Datasets

| Name | Scene | Resolution | M (training) | K (test) |
|---|---|---|---:|---:|
| highway_x1 | highway | 320x240 | 100 | 1000 |
| highway_x4 | highway | 1280x960 | 50 | 100 |
| pedestrians_x1 | pedestrians | 360x240 | 100 | 800 |
| highway_s1 / s2 / s4 | highway | 320x240 / 640x480 / 1280x960 | 50 | 100 |

The `s1`-`s4` sets keep M and K fixed so that only the resolution changes. Test frames start at each scene's temporal ROI. The x1 and x4 files match the SHA-256 hashes of our Phase I data:
`16ff8b99...b7ec98` (x1) and `eb74abbc...790f1a` (x4).

## Profiling

- `results/profiling/gprof_laptop_x1.txt`, `gprof_laptop_x4.txt` (laptop, used in the paper): `classify` takes 88% / 39% of the time, `estimate_background` 12% / 59%. `gprof_sequential_*.txt` are the same runs from an earlier Linux VM.
- `results/profiling/perf_*.txt` (laptop): perf sampling gives the same split as gprof; hardware counters show IPC 3.53 vs 1.82 and L1-D miss rate 6.4% vs 18.2% (small vs large frames). `perf_annotate_estimate_background_x4.txt` shows 91% of stage-1 samples stalled on the strided load. Re-run with `sh scripts/profile_perf_vtune.sh` (also runs VTune if installed; run `source /opt/intel/oneapi/vtune/latest/env/vars.sh` first).
- `results/profiling/vtune_*.txt` (laptop, user-mode sampling since the CPU is AMD): hotspots agree with perf on the small frames; on the large frames the VTune collector slows the strided stage 1 (150 -> 386 ms), so its percentages there are only a ranking. The threading analysis of OpenMP with 8 threads shows zero spin/sync overhead. (Gprof needs long runs: we used `-r 100` and `-r 50`; with the default 10 reps it collects too few samples.)
- `results/profiling/cachegrind_avx2_orig.txt` vs `cachegrind_avx2_ic.txt`: the original background loop misses L1 on every read; the interchanged loop cuts instructions 10.5x and L1 misses 21x. Cachegrind is a simulator, so it was run once on a separate Linux machine; Valgrind does not support AVX-512, so these builds use `-march=x86-64-v3`.
- `results/compiler_reports/`: GCC vectorization reports and the `parloops` dump (3 loops "SUCCESS: may be parallelized").

## Notes on the measurements

- Speedups are reported against both the scalar build (`-fno-tree-vectorize`) and the vectorized build. The vectorized one is the fair baseline; the scalar one mixes SIMD and multicore gains.
- MPI time includes scatter and gather of the data every run; the CSVs keep computation and communication in separate columns.
- All versions use the same timer (`now_s()` in `common.h`).
- A rerun on a 4-core Linux VM (Intel Xeon, AVX-512) and an earlier round with MSYS2 GCC and MS-MPI on Windows gave the same ranking of the models.
