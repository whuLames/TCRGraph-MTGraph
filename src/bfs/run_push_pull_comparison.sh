#!/bin/bash
# Push vs Pull BFS Performance Comparison Test Script
# Tests all datasets across GPU counts 2-8 with both push and pull variants

set -e

# Dataset configuration: name:path:source_vertex
DATASETS=(
  "cit-Patents:/root/Project/GraphData/csrdata/cit-Patents:0"
  "soc-twitter:/root/Project/GraphData/csrdata/soc-twitter:0"
  "soc-sinaweibo:/root/Project/GraphData/csrdata/soc-sinaweibo:0"
  "uk-2005:/root/Project/GraphData/csrdata/uk-2005:0"
  "webbase-2001:/root/Project/GraphData/csrdata/webbase-2001:0"
)

GPU_COUNTS=(2 3 4 5 6 7 8)

OUTPUT_DIR="/root/Project/MTGraph/src/bfs/pushorpull"

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Log file for the script itself
SCRIPT_LOG="$OUTPUT_DIR/comparison_run.log"
echo "========================================" | tee -a "$SCRIPT_LOG"
echo "Push vs Pull BFS Comparison Test Started" | tee -a "$SCRIPT_LOG"
echo "Start time: $(date)" | tee -a "$SCRIPT_LOG"
echo "========================================" | tee -a "$SCRIPT_LOG"

total_tests=$((${#DATASETS[@]} * ${#GPU_COUNTS[@]} * 2))
test_num=0

for entry in "${DATASETS[@]}"; do
  IFS=':' read -r name path src <<< "$entry"
  echo "" | tee -a "$SCRIPT_LOG"
  echo "========================================" | tee -a "$SCRIPT_LOG"
  echo "Testing dataset: $name" | tee -a "$SCRIPT_LOG"
  echo "Path: $path" | tee -a "$SCRIPT_LOG"
  echo "Source: $src" | tee -a "$SCRIPT_LOG"
  echo "========================================" | tee -a "$SCRIPT_LOG"

  for ng in "${GPU_COUNTS[@]}"; do
    echo "" | tee -a "$SCRIPT_LOG"
    timestamp=$(date +%H:%M:%S)
    echo "[$timestamp] Testing $name with $ng GPUs..." | tee -a "$SCRIPT_LOG"

    # Pull version
    ((test_num++))
    echo "  [$test_num/$total_tests] Running pull version..." | tee -a "$SCRIPT_LOG"
    if mpirun --allow-run-as-root -n $ng ./bfs_multigpu "$path" "$src" \
      > "$OUTPUT_DIR/${name}_${ng}gpu_pull.log" 2>&1; then
      echo "  Pull version completed successfully" | tee -a "$SCRIPT_LOG"
    else
      echo "  WARNING: Pull version failed (exit code $?)" | tee -a "$SCRIPT_LOG"
      echo "  Check $OUTPUT_DIR/${name}_${ng}gpu_pull.log for details" | tee -a "$SCRIPT_LOG"
    fi

    # Push version
    ((test_num++))
    echo "  [$test_num/$total_tests] Running push version..." | tee -a "$SCRIPT_LOG"
    if mpirun --allow-run-as-root -n $ng ./bfs_multigpu_push "$path" "$src" \
      > "$OUTPUT_DIR/${name}_${ng}gpu_push.log" 2>&1; then
      echo "  Push version completed successfully" | tee -a "$SCRIPT_LOG"
    else
      echo "  WARNING: Push version failed (exit code $?)" | tee -a "$SCRIPT_LOG"
      echo "  Check $OUTPUT_DIR/${name}_${ng}gpu_push.log for details" | tee -a "$SCRIPT_LOG"
    fi

    # Quick validation - check that both produced output
    pull_lines=$(wc -l < "$OUTPUT_DIR/${name}_${ng}gpu_pull.log" 2>/dev/null || echo "0")
    push_lines=$(wc -l < "$OUTPUT_DIR/${name}_${ng}gpu_push.log" 2>/dev/null || echo "0")
    echo "  Log sizes: pull=$pull_lines lines, push=$push_lines lines" | tee -a "$SCRIPT_LOG"
  done
done

echo "" | tee -a "$SCRIPT_LOG"
echo "========================================" | tee -a "$SCRIPT_LOG"
echo "All tests completed" | tee -a "$SCRIPT_LOG"
echo "End time: $(date)" | tee -a "$SCRIPT_LOG"
echo "Output directory: $OUTPUT_DIR" | tee -a "$SCRIPT_LOG"
echo "Run parse_bfs_results.py to generate comparison reports" | tee -a "$SCRIPT_LOG"
echo "========================================" | tee -a "$SCRIPT_LOG"
