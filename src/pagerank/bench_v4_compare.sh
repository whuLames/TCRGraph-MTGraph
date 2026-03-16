#!/bin/bash
# bench_v4_compare.sh
# 对比 v1 / v2 / v3 / v4 在多个数据集、多种 GPU 配置下的性能
# 输出结果写入 test.md

set -e
cd "$(dirname "$0")"

ITERS=20
DAMPING=0.85
BIN_V1=./pagerank_multigpu
BIN_V2=./pagerank_multigpu_v2
BIN_V3=./pagerank_multigpu_v3
BIN_V4=./pagerank_multigpu_v4
LOG=test.md

DATASETS=(
  "/root/Project/GraphData/csrdata/cit-Patents"
  "/root/Project/GraphData/csrdata/soc-twitter"
  "/root/Project/GraphData/csrdata/uk-2005"
  "/root/Project/GraphData/csrdata/soc-sinaweibo"
  "/root/Project/GraphData/csrdata/webbase-2001"
)
NAMES=("cit-Patents" "soc-twitter" "uk-2005" "soc-sinaweibo" "webbase-2001")
GPU_COUNTS=(2 3 4 5 6 7 8)

# 编译检查
[ -f "$BIN_V1" ] || { echo "Building v1..."; make pagerank_multigpu -j; }
[ -f "$BIN_V2" ] || { echo "Building v2..."; make pagerank_multigpu_v2 -j; }
[ -f "$BIN_V3" ] || { echo "Building v3..."; make pagerank_multigpu_v3 -j; }
[ -f "$BIN_V4" ] || { echo "Building v4..."; make pagerank_multigpu_v4 -j; }

# ── 从输出中提取数字 ────────────────────────────────────────────────
extract_v1() {
    local out="$1"
    WALL_TOT=$(echo "$out" | grep "Wall-clock   total" | awk '{print $4}')
    WALL_AVG=$(echo "$out" | grep "Wall-clock   total" | awk '{print $7}')
    PR_SUM=$(echo "$out"   | grep "Sum of all PR"      | awk '{print $6}')
}

extract_v2_v3_v4() {
    local out="$1"
    WALL_TOT=$(echo "$out" | grep "Wall-clock total" | awk '{print $4}')
    WALL_AVG=$(echo "$out" | grep "Wall-clock total" | awk '{print $7}')
    PR_SUM=$(echo "$out"   | grep "Sum of all PR"    | awk '{print $6}')
}

# ── Markdown 表头 ─────────────────────────────────────────────────────
{
echo "# Multi-GPU PageRank: V1 vs V2 vs V3 vs V4 Performance Comparison"
echo ""
echo "**Test Configuration:**"
echo "- Iterations: $ITERS"
echo "- Damping Factor: $DAMPING"
echo "- GPU Counts: ${GPU_COUNTS[*]}"
echo "- Date: $(date)"
echo ""
} > "$LOG"

# ── 主循环 ────────────────────────────────────────────────────────────
for i in "${!DATASETS[@]}"; do
    GRAPH="${DATASETS[$i]}"
    NAME="${NAMES[$i]}"

    # 数据集不存在则跳过
    if [ ! -d "$GRAPH" ]; then
        echo "  [SKIP] Dataset not found: $GRAPH"
        continue
    fi

    {
    echo "## Dataset: $NAME"
    echo ""
    echo "\`Path: $GRAPH\`"
    echo ""
    echo "| GPUs | Version | Wall-clock (ms) | Avg/iter (ms) | Speedup vs V1 |"
    echo "|------|---------|-----------------|---------------|---------------|"
    } >> "$LOG"

    for G in "${GPU_COUNTS[@]}"; do

        # ── v1 ──
        echo "  [Running v1  GPUs=$G  dataset=$NAME ...]"
        OUT_V1=$(mpirun --allow-run-as-root -n "$G" "$BIN_V1" "$GRAPH" "$ITERS" "$DAMPING" 2>&1) || { echo "v1 failed"; continue; }
        extract_v1 "$OUT_V1"
        WALL_V1="$WALL_TOT"
        WAVG_V1="$WALL_AVG"
        PRS_V1="$PR_SUM"
        printf "| %-4s | %-7s | %-15s | %-13s | %-13s |\n" \
            "$G" "V1" "${WALL_V1}" "${WAVG_V1}" "-" >> "$LOG"

        # ── v2 ──
        echo "  [Running v2  GPUs=$G  dataset=$NAME ...]"
        OUT_V2=$(mpirun --allow-run-as-root -n "$G" "$BIN_V2" "$GRAPH" "$ITERS" "$DAMPING" 2>&1) || { echo "v2 failed"; continue; }
        extract_v2_v3_v4 "$OUT_V2"
        WALL_V2="$WALL_TOT"
        WAVG_V2="$WALL_AVG"
        PRS_V2="$PR_SUM"
        SP_V2=$(echo "$WALL_V1 $WALL_V2" | awk '{if($1>0 && $2>0) printf "%.2fx", $1/$2; else print "N/A"}')
        printf "| %-4s | %-7s | %-15s | %-13s | %-13s |\n" \
            "$G" "V2" "${WALL_V2}" "${WAVG_V2}" "${SP_V2}" >> "$LOG"

        # ── v3 ──
        echo "  [Running v3  GPUs=$G  dataset=$NAME ...]"
        OUT_V3=$(mpirun --allow-run-as-root -n "$G" "$BIN_V3" "$GRAPH" "$ITERS" "$DAMPING" 2>&1) || { echo "v3 failed"; continue; }
        extract_v2_v3_v4 "$OUT_V3"
        WALL_V3="$WALL_TOT"
        WAVG_V3="$WALL_AVG"
        PRS_V3="$PR_SUM"
        SP_V3=$(echo "$WALL_V1 $WALL_V3" | awk '{if($1>0 && $2>0) printf "%.2fx", $1/$2; else print "N/A"}')
        printf "| %-4s | %-7s | %-15s | %-13s | %-13s |\n" \
            "$G" "V3" "${WALL_V3}" "${WAVG_V3}" "${SP_V3}" >> "$LOG"

        # ── v4 ──
        echo "  [Running v4  GPUs=$G  dataset=$NAME ...]"
        OUT_V4=$(mpirun --allow-run-as-root -n "$G" "$BIN_V4" "$GRAPH" "$ITERS" "$DAMPING" 2>&1) || { echo "v4 failed"; continue; }
        extract_v2_v3_v4 "$OUT_V4"
        WALL_V4="$WALL_TOT"
        WAVG_V4="$WALL_AVG"
        PRS_V4="$PR_SUM"
        SP_V4=$(echo "$WALL_V1 $WALL_V4" | awk '{if($1>0 && $2>0) printf "%.2fx", $1/$2; else print "N/A"}')
        printf "| %-4s | %-7s | %-15s | %-13s | %-13s |\n" \
            "$G" "V4" "${WALL_V4}" "${WAVG_V4}" "${SP_V4}" >> "$LOG"

        echo "" >> "$LOG"
    done

    echo "" >> "$LOG"
done

{
echo "---"
echo ""
echo "## Summary"
echo ""
echo "Test completed at $(date)"
} >> "$LOG"

echo "Done. Results saved to $LOG"
