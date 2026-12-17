#!/usr/bin/env bash
set -euo pipefail

datasets=(
  highway_x1
  highway_x4
  highway_s1
  highway_s2
  highway_s4
  pedestrians_x1
)

# Create nested output directories before calling save_image().
for ds in "${datasets[@]}"; do
  mkdir -p "results/visualizations/$ds/foreground"
  mkdir -p "results/visualizations/$ds/background"
done

export EXPORT_VISUALIZATIONS=1

for ds in "${datasets[@]}"; do
  data="data/${ds}.bin"
  if [[ ! -f "$data" ]]; then
    echo "WARNING: missing $data; skipping" >&2
    continue
  fi

  echo "===== Exporting ${ds} ====="
  ./bin/sequential "$data" -r 1 -T 30
done

unset EXPORT_VISUALIZATIONS
echo "Visualization export completed: results/visualizations/"
