# Makefile - Linux / WSL2 / MSYS2 (GCC). Run from the project root.
#
#   make all        sequential, auto_vec, auto_par, openmp, mpi, ispc, ispc_omp, tools
#   make ablation   extra builds used in the paper's ablation study
#   make data       build the binary datasets from the CDnet frames
#   make profile    gprof-instrumented sequential build
#   make bench      build everything and run the full benchmark (scripts/run_all.sh)
#   make clean
#
# ARCH is applied to every C build and ISPC uses --target=host, so all versions
# use the same instruction set (on our laptop: AVX2). Set ARCH= (empty) for
# a portable SSE2 build.

CC      ?= gcc
MPICC   ?= mpicc
ISPC    ?= ispc
ARCH    ?= -march=native
OPT     := -O3 -Wall -std=gnu99 -Iinclude $(ARCH)
PAR_THREADS ?= 2 4

all: dirs sequential auto_vec auto_par openmp mpi ispc ispc_omp tools

dirs:
	mkdir -p bin build data results/benchmarks results/summary results/logs results/figures results/profiling

# Scalar baseline: same flags, but compiler auto-vectorization disabled
sequential: dirs
	$(CC) $(OPT) -fno-tree-vectorize src/sequential.c -o bin/sequential -lm

# Same source, auto-vectorization enabled (vectorization report kept as evidence)
auto_vec: dirs
	$(CC) $(OPT) -DIMPL_NAME='"auto_vec"' -fopt-info-vec-all src/sequential.c \
	    -o bin/auto_vec -lm 2> build/auto_vec.vec.txt

# GCC automatic parallelization: no pragmas in the source, one binary per N
auto_par: dirs
	@for N in $(PAR_THREADS); do \
	  echo "auto_parallel_$$N"; \
	  $(CC) $(OPT) -fopenmp -ftree-parallelize-loops=$$N -DNTHREADS=$$N \
	     -fopt-info-vec -fdump-tree-parloops-details -dumpbase build/auto_parallel_$$N \
	     src/auto_parallel.c -o bin/auto_parallel_$$N -lm 2> build/auto_parallel_$$N.vec.txt; \
	done
	@echo "--- parloops verdicts ---"
	@grep -h -E "SUCCESS|FAILED" build/auto_parallel_*parloops* | sort | uniq -c || true

openmp: dirs
	$(CC) $(OPT) -fopenmp src/openmp.c -o bin/openmp -lm

mpi: dirs
	$(MPICC) $(OPT) src/mpi.c -o bin/mpi -lm

build/ispc_kernel.o: src/ispc_kernel.ispc | dirs
	$(ISPC) -O3 --target=host src/ispc_kernel.ispc -o build/ispc_kernel.o -h build/ispc_kernel_ispc.h

ispc: build/ispc_kernel.o
	$(CC) $(OPT) -Ibuild src/ispc_main.c build/ispc_kernel.o -o bin/ispc -lm

ispc_omp: build/ispc_kernel.o
	$(CC) $(OPT) -fopenmp -DUSE_OMP -Ibuild src/ispc_main.c build/ispc_kernel.o -o bin/ispc_omp -lm

tools: dirs
	$(CC) $(OPT) tools/prepare_data.c src/image_io.c -o bin/prepare_data -lm
	$(CC) $(OPT) tools/compare_masks.c -o bin/compare_masks
	$(CC) $(OPT) tools/run_benchmarks.c -o bin/run_benchmarks

# Ablation builds: loop interchange (-DINTERCHANGE) and portable SSE2 code
ablation: dirs
	$(CC) $(OPT) -fno-tree-vectorize -DINTERCHANGE src/sequential.c -o bin/sequential_ic -lm
	$(CC) $(OPT) -DIMPL_NAME='"auto_vec_ic"' -DINTERCHANGE src/sequential.c -o bin/auto_vec_ic -lm
	$(CC) $(OPT) -fopenmp -ftree-parallelize-loops=4 -DNTHREADS=4 -DINTERCHANGE \
	    src/auto_parallel.c -o bin/auto_parallel_4_ic -lm
	$(CC) -O3 -Wall -std=gnu99 -Iinclude -DIMPL_NAME='"auto_vec_sse2"' src/sequential.c -o bin/auto_vec_sse2 -lm
	$(CC) -O3 -Wall -std=gnu99 -Iinclude -fno-tree-vectorize src/sequential.c -o bin/sequential_sse2 -lm

# Datasets (frames from datasets/baseline/<scene>/input)
data: tools
	bin/prepare_data datasets/baseline/highway     data/highway_x1.bin 100 1000 1
	bin/prepare_data datasets/baseline/highway     data/highway_x4.bin  50  100 4
	bin/prepare_data datasets/baseline/highway     data/highway_s1.bin  50  100 1
	bin/prepare_data datasets/baseline/highway     data/highway_s2.bin  50  100 2
	bin/prepare_data datasets/baseline/highway     data/highway_s4.bin  50  100 4
	bin/prepare_data datasets/baseline/pedestrians data/pedestrians_x1.bin 100 800 1

# gprof build: run it, then  gprof bin/sequential_pg gmon.out
profile: dirs
	$(CC) -O2 -std=gnu99 -Iinclude -pg -fno-inline -fno-tree-vectorize src/sequential.c -o bin/sequential_pg -lm

bench: all ablation data
	sh scripts/run_all.sh

clean:
	rm -rf bin build gmon.out

.PHONY: all dirs sequential auto_vec auto_par openmp mpi ispc ispc_omp tools ablation data profile bench clean
