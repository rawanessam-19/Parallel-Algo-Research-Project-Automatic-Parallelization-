
# Makefile - Linux / WSL2 / MSYS2 (GCC). Run from the project root.
#
# Build commands:
#   make all          Build sequential, auto_vec, auto_par, openmp, mpi, prepare_data
#   make ispc         Optional ISPC build (requires the ispc compiler)
#   make prepare_data Build the dataset preparation tool
#   make profile      Build gprof-instrumented sequential executable
#   make clean        Remove generated binaries and build files
#
# Configuration:
#   PAR_THREADS       Thread counts for compiler auto-parallelization

CC      ?= gcc
MPICC   ?= mpicc
OPT     := -O3 -Wall -std=gnu99
PAR_THREADS ?= 2 4 8

# Default build
all: dirs sequential auto_vec auto_par openmp mpi prepare_data

# Create required output directories
dirs:
	mkdir -p bin build results/masks results/figures data

# Scalar baseline: compiler auto-vectorization disabled
sequential: dirs
	$(CC) $(OPT) -fno-tree-vectorize src/sequential.c -o bin/sequential -lm

# Same source, compiler auto-vectorization enabled
auto_vec: dirs
	$(CC) $(OPT) -DIMPL_NAME='"auto_vec"' -fopt-info-vec src/sequential.c -o bin/auto_vec -lm 2> build/auto_vec.vec.txt

# Compiler auto-parallelization: one executable per thread count
auto_par: dirs
	@for N in $(PAR_THREADS); do \
	  echo "Building auto_parallel_$$N"; \
	  $(CC) $(OPT) -fopenmp -ftree-parallelize-loops=$$N -DNTHREADS=$$N \
	     -fopt-info-vec -fdump-tree-parloops-details \
	     src/auto_parallel.c -o bin/auto_parallel_$$N -lm 2> build/auto_parallel_$$N.vec.txt; \
	  mv -f bin/auto_parallel_$$N-*.parloops2 build/auto_parallel_$$N.parloops2.txt 2>/dev/null || true; \
	done
	@echo "--- Loops the compiler parallelized / rejected ---"
	@grep -h -E "SUCCESS|FAILED" build/auto_parallel_*.parloops2.txt | sort | uniq -c || true

# OpenMP implementation
openmp: dirs
	$(CC) $(OPT) -fopenmp src/openmp.c -o bin/openmp -lm

# MPI implementation
mpi: dirs
	$(MPICC) $(OPT) src/mpi.c -o bin/mpi -lm

# ISPC implementation (optional)
ispc: dirs
	ispc -O3 --target=host src/ispc_kernel.ispc -o build/ispc_kernel.o -h build/ispc_kernel_ispc.h
	$(CC) $(OPT) -Ibuild src/ispc_main.c build/ispc_kernel.o -o bin/ispc_bin -lm

# Dataset preparation tool using the image I/O wrapper
prepare_data: dirs
	$(CC) $(OPT) -Iinclude tools/prepare_data.c src/image_io.c -o bin/prepare_data -lm

# gprof-instrumented sequential build
# Run the executable, then generate the report using:
# gprof bin/sequential_pg gmon.out > results/gprof_sequential.txt
profile: dirs
	$(CC) -O2 -pg -fno-inline -fno-tree-vectorize src/sequential.c -o bin/sequential_pg -lm

# Remove generated binaries and build files
clean:
	rm -rf bin build gmon.out
