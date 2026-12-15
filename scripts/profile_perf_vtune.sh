#!/bin/sh
# Profile the sequential code with perf and Intel VTune (run from the repo root, in Linux/WSL).
#   sh scripts/profile_perf_vtune.sh
# Writes results/profiling/perf_*.txt and vtune_*.txt
OUT=results/profiling
mkdir -p "$OUT" bin

# Scalar build with symbols and no inlining, so the two kernels show up as separate functions.
gcc -O2 -g -std=gnu99 -Iinclude -fno-inline -fno-tree-vectorize src/sequential.c -o bin/sequential_prof -lm || exit 1

# perf: use the real binary under /usr/lib/linux-tools (the /usr/bin/perf wrapper refuses the WSL kernel)
PERF=${PERF:-$(ls /usr/lib/linux-tools/*/perf 2>/dev/null | tail -1)}
[ -z "$PERF" ] && PERF=$(command -v perf)

if [ -n "$PERF" ]; then
  for D in x1:100 x4:50; do
    DS=${D%%:*}; R=${D##*:}
    echo "== perf: highway_$DS =="
    # Hardware counters (may show <not supported> inside a VM such as WSL2)
    $PERF stat -e task-clock,cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses \
      bin/sequential_prof data/highway_$DS.bin -r $R > /dev/null 2> $OUT/perf_stat_$DS.txt
    # Sampling profile: cpu-clock works even without hardware counters
    $PERF record -e cpu-clock -F 4999 -o /tmp/perf_$DS.data bin/sequential_prof data/highway_$DS.bin -r $R > /dev/null 2>&1
    $PERF report -i /tmp/perf_$DS.data --stdio --no-children --sort symbol 2>/dev/null \
      | grep -v '^$' | head -30 > $OUT/perf_report_$DS.txt
    $PERF annotate -i /tmp/perf_$DS.data --stdio -s estimate_background 2>/dev/null | head -80 > $OUT/perf_annotate_estimate_background_$DS.txt
    cat $OUT/perf_report_$DS.txt | grep '%' | head -6
  done
  # Parallel run: how many CPUs OpenMP actually keeps busy
  OMP_NUM_THREADS=8 $PERF stat -e task-clock,context-switches,cpu-migrations bin/openmp data/highway_x4.bin -r 50 -t 8 > /dev/null 2> $OUT/perf_stat_openmp8_x4.txt
else
  echo "perf not found: sudo apt install linux-tools-generic"
fi

# VTune (user-mode sampling works on AMD CPUs and in WSL2; hardware sampling needs an Intel CPU)
if [ -z "$(command -v vtune)" ] && [ -f /opt/intel/oneapi/vtune/latest/env/vars.sh ]; then
  . /opt/intel/oneapi/vtune/latest/env/vars.sh
fi
if command -v vtune > /dev/null; then
  for D in x1:100 x4:50; do
    DS=${D%%:*}; R=${D##*:}
    echo "== VTune hotspots: highway_$DS =="
    rm -rf /tmp/vtune_$DS
    vtune -collect hotspots -knob sampling-mode=sw -result-dir /tmp/vtune_$DS -- bin/sequential_prof data/highway_$DS.bin -r $R > /dev/null 2> $OUT/vtune_collect_$DS.log
    vtune -report hotspots -r /tmp/vtune_$DS -format text -group-by function > $OUT/vtune_hotspots_$DS.txt 2>&1
    vtune -report summary -r /tmp/vtune_$DS -format text > $OUT/vtune_summary_$DS.txt 2>&1
    head -8 $OUT/vtune_hotspots_$DS.txt
  done
  rm -rf /tmp/vtune_omp
  OMP_NUM_THREADS=8 vtune -collect threading -result-dir /tmp/vtune_omp -- bin/openmp data/highway_x4.bin -r 50 -t 8 > /dev/null 2> $OUT/vtune_collect_openmp8.log
  vtune -report summary -r /tmp/vtune_omp -format text > $OUT/vtune_threading_openmp8_x4.txt 2>&1
else
  echo "vtune not found (see README: install intel-oneapi-vtune)"
fi
echo "done: files in $OUT"
