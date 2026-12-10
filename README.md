# CSE444 Research Project — Automatic Parallelization for Background Subtraction

This project evaluates compiler-assisted and explicit parallelization techniques for a background-subtraction workload. The implementations are written in C, with an ISPC SIMD kernel, and are benchmarked on the `highway_x1` and `highway_x4` datasets.

> **Environment used for the reported experiments:** Windows 10/11, PowerShell, GCC/MSYS2 UCRT64, MS-MPI, and ISPC 1.32.0. Commands below are PowerShell commands unless otherwise stated. Run them from the project root.

## 1. Project structure

| Path | Purpose |
|---|---|
| `include/common.h` | Shared algorithm/data definitions and benchmark support |
| `src/sequential.c` | Sequential reference implementation |
| `src/auto_parallel.c` | GCC loop auto-parallelization build (no OpenMP pragmas in the source) |
| `src/openmp.c` | Explicit OpenMP implementation |
| `src/mpi.c` | MPI implementation (scatter, compute, gather) |
| `src/ispc_kernel.ispc`, `src/ispc_main.c` | ISPC SIMD kernel and C driver |
| `include/image_io.h`, `include/stb_image.h`, `include/stb_image_write.h` | Image I/O interface and STB headers |
| `src/image_io.c` | Image I/O wrapper implementation |
| `tools/prepare_data.c` | Dataset preparation using the image I/O wrapper |
| `tools/plot_performance.py` | Generates performance comparison figures from summary CSV files |
| `bin/` | Compiled executables |
| `build/` | Compiler reports and ISPC build outputs |
| `data/` | Prepared binary datasets |
| `results/` | Benchmark CSVs, summaries, profiling outputs, and figures |

Generated files in `bin/`, `build/`, `data/`, and `results/` are experiment outputs, not source code.

## 2. Algorithm

For each pixel position `i`, the training frames are accumulated:

```text
sum[i] = Σ train[j][i]
mask[i] = 255 if abs(cur[i] * M - sum[i]) > T * M, otherwise 0
```

Here, `M` is the number of training frames and `T` is the threshold. The integer formulation avoids floating-point reduction-order differences. Correctness is evaluated by comparing output masks pixel by pixel.

## 3. Datasets

| Dataset | Resolution | Training frames (M) | Test frames (K) | Scale |
|---|---:|---:|---:|---:|
| `highway_x1` | 320 × 240 | 100 | 1000 | 1× |
| `highway_x4` | 1280 × 960 | 50 | 100 | 4× |

**Comparison caveat:** x1 and x4 do not differ only in image resolution. Their training-frame counts and test-frame counts also differ. Therefore, performance differences between these datasets cannot be attributed to resolution alone.

## 4. Implementations and build environment

The tested implementations are:

- Sequential reference, compiled with vectorization disabled for the scalar baseline.
- GCC auto-vectorized version.
- GCC auto-parallelized versions configured for 2, 4, and 8 loop workers.
- OpenMP versions using 1, 2, and 4 threads.
- MPI versions using 1, 2, and 4 processes.
- ISPC SIMD implementation.

The project was built successfully with GCC/MSYS2, MS-MPI, and ISPC 1.32.0. The ISPC link emitted a `.drectve` warning, but the executable was produced and ran successfully.

Example build commands used in the Windows environment:

```powershell
# Sequential scalar baseline
gcc -O3 -std=gnu99 -Iinclude -fno-tree-vectorize src\sequential.c -o bin\sequential.exe -lm

# Auto-vectorized build
gcc -O3 -std=gnu99 -Iinclude -fopt-info-vec src\sequential.c -o bin\auto_vec.exe -lm 2> build\auto_vec.vec.txt

# GCC auto-parallelization builds
foreach ($n in 2, 4, 8) {
    gcc -O3 -std=gnu99 -Iinclude -fopenmp "-ftree-parallelize-loops=$n" -fopt-info-vec -fdump-tree-parloops-details src\auto_parallel.c -o "bin\auto_parallel_$n.exe" -lm 2> "build\auto_parallel_$n.vec.txt"
}

# OpenMP and MPI
gcc -O3 -std=gnu99 -Iinclude -fopenmp src\openmp.c -o bin\openmp.exe -lm
mpicc -O3 -std=gnu99 -Iinclude src\mpi.c -o bin\mpi.exe -lm

# ISPC
$ispc = "F:\Semester 7\Parallel Algo\Project\ispc-v1.32.0-windows\bin\ispc.exe"
& $ispc -O3 --target=host src\ispc_kernel.ispc -o build\ispc_kernel.o -h build\ispc_kernel_ispc.h
gcc -O3 -std=gnu99 -Iinclude -Ibuild src\ispc_main.c build\ispc_kernel.o -o bin\ispc_bin.exe -lm
```

The compiler reports in `build/` are useful evidence for the paper. GCC's parloops dump contains both successful and failed loop analyses; a `SUCCESS: may be parallelized` entry applies to the specific reported loop, not necessarily every loop in the program.

## 5. Correctness and benchmarking

The benchmark runner was used with correctness checking enabled. All ten optimized variants tested against the sequential output were pixel-identical on both datasets, with zero mismatching pixels.

Commands used:

```powershell
bin\run_benchmarks.exe datasets\baseline\highway_x1.bin highway_x1 10 1,2,4 --check -T 30
bin\run_benchmarks.exe datasets\baseline\highway_x4.bin highway_x4 10 1,2,4 --check -T 30
```

The benchmark CSVs and summary CSVs are stored under `results/`. The plotting script reads `summary_highway_x1.csv` and `summary_highway_x4.csv` (not raw benchmark CSVs) and generates:

- `results/figures/execution_time_comparison.png`
- `results/figures/speedup_comparison.png`
- `results/figures/mpi_scaling_total_time.png`

Run the plotting script from the project root:

```powershell
python tools\plot_performance.py
```

## 6. Measured results

Reported speedups are relative to the scalar sequential baseline. The table shows the best measured worker configuration for each listed implementation family from the current experiment.

| Implementation | x1 speedup | x4 speedup |
|---|---:|---:|
| ISPC | **6.6354×** | **3.9787×** |
| GCC auto-parallel (4 workers) | 4.1271× | 2.9817× |
| OpenMP (4 threads) | 4.0588× | 2.8344× |
| MPI (best tested: 2 processes on x1, 4 on x4) | 1.3991× | 1.6157× |

ISPC achieved the lowest execution time in both datasets. GCC auto-parallelization and OpenMP were the next fastest approaches in these runs. MPI showed more limited gains, consistent with communication and process-management overhead for this workload.

**Interpretation cautions:**

1. The scalar baseline was compiled with `-fno-tree-vectorize`; reported speedups therefore compare optimized implementations against a non-vectorized baseline. They are not pure multicore-parallel speedups.
2. The conventional parallel efficiency formula (`speedup / worker_count`) is not directly meaningful for ISPC when it is recorded as one worker, and values above 1 can occur because the baseline is scalar while the tested implementation uses SIMD. Do not describe such values as conventional parallel efficiency.
3. The x1 and x4 dataset configurations differ in M and K as well as resolution (see Section 3).
4. These are measured results from the current machine and software environment; they should not be generalized to other processors without further experiments.

## 7. Profiling status

### Completed

- Benchmark execution-time measurements, speedup calculations, and MPI scaling comparisons.
- GCC vectorization reports and GCC auto-parallelization analysis dumps.

### Attempted but not successfully completed

- Gprof was built and run, but its output contained no useful function-level samples, including in a small diagnostic test. Do not claim that Gprof identified hotspots.
- Windows Performance Recorder (WPR) CPU profiling was started and the workload was run, but the trace was not successfully saved/verified. A valid ETL trace and WPA analysis are still required before reporting CPU-sampling or function-hotspot results.

### Still pending

- Save a valid WPR CPU trace and inspect it in Windows Performance Analyzer (WPA), filtering to the benchmark process.
- Collect process CPU utilization and memory measurements if supported by the available tools.
- Check whether hardware-counter profiling is supported on this machine. Do not report hardware-counter values unless they are actually collected and verified.

## 8. Image I/O wrapper validation

The STB-based image I/O wrapper was implemented in `include/image_io.h` and `src/image_io.c`, with the required STB headers in `include/`. `tools/prepare_data.c` uses this wrapper to prepare the binary datasets. The wrapper build succeeded, and the generated x1 and x4 dataset hashes matched the original prepared data exactly:

- x1: `16FF8B999C4302D417A33C60E3A4EE843FF91BBC982CF7241C7FDCC179B7EC98`
- x4: `EB74ABBCBD360A2CF67185EE14AA1E2D63A574719BA5FFA77AC0E4718D790F1A`

Direct GCC compilation was tested. The Makefile target was edited but was not validated with `make` in the Windows PowerShell environment because `make` was unavailable there.

## 9. Remaining work

1. Complete and verify CPU profiling with WPR/WPA.
2. Collect CPU utilization and memory measurements; test hardware counters if available.
3. Re-run any final benchmark needed after code changes and preserve the corresponding CSVs.
4. Write the 4–6 page, 10-point IEEE-style final term paper with the required sections: Title and Abstract, Introduction, Related Work, Proposed Solution, Evaluation and Results, and Conclusion and Future Work.
5. Prepare the project presentation and discussion.

## 10. Final paper checklist

- Describe the workload, algorithm, and parallelization opportunities.
- Explain each implementation and its compiler/runtime configuration.
- Include correctness evidence (zero pixel mismatches).
- Include execution-time and speedup figures with clearly stated baselines.
- Discuss SIMD versus thread/process parallelism and MPI overhead.
- State the dataset and scalar-baseline caveats explicitly.
- Include only profiling results that were successfully collected and verified.
- Record the exact CPU model, physical/logical core counts, OS, GCC, MS-MPI, and ISPC versions used for the final experiments.
