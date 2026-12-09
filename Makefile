# Makefile - Linux / WSL2 / MSYS2 (GCC). Run from the project root.
#   make all          sequential, auto_vec, auto_par (every N in PAR_THREADS), openmp, mpi
#   make ispc         optional ISPC build (needs the `ispc` compiler)
#   make profile      gprof-instrumented sequential build  -> bin/sequential_pg
#   make clean
CC      ?= gcc
MPICC   ?= mpicc
OPT     := -O3 -Wall -std=gnu99
PAR_THREADS ?= 2 4 8

all: dirs sequential auto_vec auto_par openmp mpi

dirs:
	mkdir -p bin build results/masks results/figures data

# scalar baseline: auto-vectorization switched OFF
sequential: dirs
	$(CC) $(OPT) -fno-tree-vectorize src/sequential.c -o bin/sequential -lm

# same source, compiler auto-vectorization ON (see build/auto_vec.vec.txt)
auto_vec: dirs
	$(CC) $(OPT) -DIMPL_NAME='"auto_vec"' -fopt-info-vec src/sequential.c -o bin/auto_vec -lm 2> build/auto_vec.vec.txt

# compiler auto-parallelization, one executable per thread count
auto_par: dirs
	@for N in $(PAR_THREADS); do \
	  echo "building auto_parallel_$$N"; \
	  $(CC) $(OPT) -fopenmp -ftree-parallelize-loops=$$N -DNTHREADS=$$N \
	     -fopt-info-vec -fdump-tree-parloops-details \
	     src/auto_parallel.c -o bin/auto_parallel_$$N -lm 2> build/auto_parallel_$$N.vec.txt; \
	  mv -f bin/auto_parallel_$$N-*.parloops2 build/auto_parallel_$$N.parloops2.txt 2>/dev/null || true; \
	done
	@echo "--- loops the compiler parallelized / rejected (from build/*.parloops2.txt):"
	@grep -h -E "SUCCESS|FAILED" build/auto_parallel_*.parloops2.txt | sort | uniq -c || true

openmp: dirs
	$(CC) $(OPT) -fopenmp src/openmp.c -o bin/openmp -lm

mpi: dirs
	$(MPICC) $(OPT) src/mpi.c -o bin/mpi -lm

ispc: dirs
	ispc -O3 --target=host src/ispc_kernel.ispc -o build/ispc_kernel.o -h build/ispc_kernel_ispc.h
	$(CC) $(OPT) -Ibuild src/ispc_main.c build/ispc_kernel.o -o bin/ispc_bin -lm

# gprof: build with -pg, run once, then:  gprof bin/sequential_pg gmon.out > results/gprof_sequential.txt
profile: dirs
	$(CC) -O2 -pg -fno-inline -fno-tree-vectorize src/sequential.c -o bin/sequential_pg -lm

clean:
	rm -rf bin build gmon.out
