# Compiler-Based Automatic Loop Parallelization

## Project Overview

This project investigates compiler-based automatic loop parallelization using matrix multiplication as a case study. It focuses on dependence analysis and evaluates the performance of automatic and explicit parallelization approaches.

## Project Objectives

- Implement sequential matrix multiplication using C.
- Investigate GCC automatic loop parallelization.
- Analyze loop dependencies and compiler optimization reports.
- Implement matrix multiplication using OpenMP.
- Compare execution time, speedup, scalability, and correctness.

## Implementation

Three implementations will be evaluated:

1. Sequential C implementation.
2. GCC automatic loop parallelization.
3. OpenMP parallel implementation.

## Experimental Environment

- **Programming Language:** C
- **Compiler:** GCC 16.2.0
- **Parallel Programming Model:** OpenMP
- **Operating System:** Windows
- **CPU:** Intel Core i5-1035G1
- **Physical Cores:** 4
- **Logical Processors:** 8
- **RAM:** 19.77 GB

## Benchmark Configurations

Matrix dimensions:

- 128 × 128
- 256 × 256
- 512 × 512
- 1024 × 1024

## Evaluation Metrics

- Execution Time
- Speedup
- Scalability
- Parallelization Overhead
- Correctness

## Project Structure

```text
src/
├── sequential.c
├── auto_parallel.c
└── openmp.c

results/
reports/
README.md
```
