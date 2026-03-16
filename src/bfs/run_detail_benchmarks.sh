#!/bin/bash
DATASETS=(
  "cit-Patents:/root/Project/GraphData/csrdata/cit-Patents:0"
  "soc-twitter:/root/Project/GraphData/csrdata/soc-twitter:0"
  "soc-sinaweibo:/root/Project/GraphData/csrdata/soc-sinaweibo:0"
  "uk-2005:/root/Project/GraphData/csrdata/uk-2005:0"
  "webbase-2001:/root/Project/GraphData/csrdata/webbase-2001:0"
)
GPU_COUNTS=(2 3 4 5 6 7 8)

mkdir -p logs_detail

for entry in "${DATASETS[@]}"; do
  IFS=':' read -r name path src <<< "$entry"
  for ng in "${GPU_COUNTS[@]}"; do
    logfile="logs_detail/${name}_${ng}gpu_detail.log"
    echo "[$(date +%H:%M:%S)] Running $name  ng=$ng  -> $logfile"
    mpirun --allow-run-as-root -n $ng ./bfs_multigpu "$path" "$src" > "$logfile" 2>&1
    grep "Wall-clock" "$logfile" | tail -1
  done
done
echo "All done."
