#!/bin/bash
# Comprehensive benchmark: 3 datasets × 4 GPU counts × 100 iterations
set -e
cd "$(dirname "$0")"

ITERS=100
DAMPING=0.85
BIN=./pagerank_multigpu
LOG=bench_results.txt

DATASETS=(
  "/root/Project/GraphData/csrdata/cit-Patents"
  "/root/Project/GraphData/csrdata/soc-twitter"
  "/root/Project/GraphData/csrdata/uk-2005"
)
NAMES=("cit-Patents" "soc-twitter" "uk-2005")
GPU_COUNTS=(1 2 4 8)

[ -f "$BIN" ] || make -j

echo "Multi-GPU PageRank Benchmark" | tee "$LOG"
echo "Iterations: $ITERS  Damping: $DAMPING" | tee -a "$LOG"
date | tee -a "$LOG"
echo "========================================" | tee -a "$LOG"

for i in "${!DATASETS[@]}"; do
  GRAPH="${DATASETS[$i]}"
  NAME="${NAMES[$i]}"
  echo "" | tee -a "$LOG"
  echo ">>> Dataset: $NAME  ($GRAPH)" | tee -a "$LOG"
  echo "---" | tee -a "$LOG"

  for G in "${GPU_COUNTS[@]}"; do
    echo -n "  GPUs=$G ... " | tee -a "$LOG"
    OUT=$(mpirun --allow-run-as-root -n "$G" "$BIN" "$GRAPH" "$ITERS" "$DAMPING" 2>&1)
    # Extract timing lines
    COMM=$(echo "$OUT"    | grep "Communication total" | awk '{print $4}')
    COMP=$(echo "$OUT"    | grep "Computation  total"  | awk '{print $4}')
    WALL=$(echo "$OUT"    | grep "Wall-clock   total"  | awk '{print $4}')
    AVG_C=$(echo "$OUT"   | grep "Communication total" | awk '{print $7}')
    AVG_K=$(echo "$OUT"   | grep "Computation  total"  | awk '{print $7}')
    AVG_W=$(echo "$OUT"   | grep "Wall-clock   total"  | awk '{print $7}')
    SUM=$(echo "$OUT"     | grep "Sum of all PR"       | awk '{print $6}')
    echo "comm_total=${COMM}ms  compute_total=${COMP}ms  wall_total=${WALL}ms  avg/iter=${AVG_W}ms  PR_sum=${SUM}" | tee -a "$LOG"
  done
done

echo "" | tee -a "$LOG"
echo "Done." | tee -a "$LOG"
