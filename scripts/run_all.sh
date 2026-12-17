#!/bin/sh
# run_all.sh - full experiment used in the Phase 2 paper.
# Run from the project root after `make all ablation data`.
#   sh scripts/run_all.sh [reps] [threads]
set -e
REPS=${1:-30}
THREADS=${2:-1,2,4,8}
mkdir -p results/logs results/benchmarks results/summary results/profiling

# 1) machine and tool versions
{
  echo "date: $(date -u '+%Y-%m-%d %H:%M UTC')"
  uname -srm
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|L1d|L2|L3' || true
  grep MemTotal /proc/meminfo || true
  gcc --version | head -1
  mpirun --version 2>&1 | head -1 || true
  ${ISPC:-ispc} --version 2>&1 | head -1 || true
} > results/logs/machine.txt

# 2) main benchmark, with a correctness check against the sequential masks
for D in highway_x1 highway_x4 highway_s1 highway_s2 highway_s4 pedestrians_x1; do
  echo "=== $D ==="
  bin/run_benchmarks data/$D.bin $D $REPS $THREADS --check -T 30 | tee results/logs/log_$D.txt
done

# 3) ablation: loop interchange and instruction set (portable SSE2 vs native)
OUT=results/benchmarks/ablation.csv
echo "variant,dataset,impl,workers,w,h,M,K,T,reps,bg_mean,bg_std,thr_mean,thr_std,comp_mean,comp_std,comm_mean,total_mean,total_std,fg_pixels" > $OUT
for D in highway_x1 highway_x4; do
  for B in sequential sequential_ic auto_vec auto_vec_ic sequential_sse2 auto_vec_sse2; do
    printf "%s,%s," $B $D >> $OUT
    OMP_NUM_THREADS=1 bin/$B data/$D.bin -r $REPS 2>/dev/null >> $OUT
  done
  for B in auto_parallel_4 auto_parallel_4_ic; do
    printf "%s,%s," $B $D >> $OUT
    OMP_NUM_THREADS=4 bin/$B data/$D.bin -r $REPS 2>/dev/null >> $OUT
  done
done
echo "done: results/benchmarks/*.csv, results/summary/*.csv, results/logs/*.txt"
