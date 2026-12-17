#!/bin/sh
# Profile the sequential code with gprof (run from the repo root, in Linux/WSL).
#   sh scripts/profile_gprof.sh
# Writes results/profiling/gprof_laptop_x1.txt and gprof_laptop_x4.txt
#
# gprof samples every 10 ms, so the runs must be long: we use 100 repetitions
# on highway_x1 and 50 on highway_x4 (with the default 10 reps there are too
# few samples for a stable split).
OUT=results/profiling
mkdir -p "$OUT" bin

# Scalar build with -pg and no inlining, so the two kernels are separate functions
# (same as `make profile`).
gcc -O2 -std=gnu99 -Iinclude -pg -fno-inline -fno-tree-vectorize src/sequential.c src/image_io.c -o bin/sequential_pg -lm || exit 1

for D in x1:100 x4:50; do
  DS=${D%%:*}; R=${D##*:}
  [ -f data/highway_$DS.bin ] || { echo "missing data/highway_$DS.bin (run: make data)"; exit 1; }
  echo "== gprof: highway_$DS, $R reps =="
  rm -f gmon.out
  bin/sequential_pg data/highway_$DS.bin -r $R > /dev/null || exit 1
  # -b: no explanatory text. Keep the flat profile and the start of the call graph.
  gprof -b bin/sequential_pg gmon.out | head -58 > $OUT/gprof_laptop_$DS.txt
  grep -E '^ +[0-9.]+ ' $OUT/gprof_laptop_$DS.txt | head -3
done
rm -f gmon.out
echo "done: files in $OUT"
