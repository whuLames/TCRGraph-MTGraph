#!/bin/bash
# bench_v3.sh
# 对比 v1 / v2 / v3 在多个数据集、多种 GPU 配置下的性能
# 输出结果写入 bench_v3_results.txt

set -e
cd "$(dirname "$0")"

ITERS=20
DAMPING=0.85
BIN_V1=./pagerank_multigpu
BIN_V2=./pagerank_multigpu_v2
BIN_V3=./pagerank_multigpu_v3
LOG=bench_v3_results.txt

DATASETS=(
  "/root/Project/GraphData/csrdata/cit-Patents"
  "/root/Project/GraphData/csrdata/soc-twitter"
  "/root/Project/GraphData/csrdata/uk-2005"
  "/root/Project/GraphData/csrdata/soc-sinaweibo"
  "/root/Project/GraphData/csrdata/webbase-2001"
)
NAMES=("cit-Patents" "soc-twitter" "uk-2005" "soc-sinaweibo" "webbase-2001")
GPU_COUNTS=(2 4 6 8)

# 编译检查
[ -f "$BIN_V1" ] || { echo "Building v1..."; make pagerank_multigpu -j; }
[ -f "$BIN_V2" ] || { echo "Building v2..."; make pagerank_multigpu_v2 -j; }
[ -f "$BIN_V3" ] || { echo "Building v3..."; make pagerank_multigpu_v3 -j; }

# ── 从输出中提取数字 ────────────────────────────────────────────────
extract_v1() {
    local out="$1"
    WALL_TOT=$(echo "$out" | grep "Wall-clock   total" | awk '{print $4}')
    WALL_AVG=$(echo "$out" | grep "Wall-clock   total" | awk '{print $7}')
    PR_SUM=$(echo "$out"   | grep "Sum of all PR"      | awk '{print $6}')
}

extract_v2() {
    local out="$1"
    WALL_TOT=$(echo "$out" | grep "Wall-clock total" | awk '{print $4}')
    WALL_AVG=$(echo "$out" | grep "Wall-clock total" | awk '{print $7}')
    PR_SUM=$(echo "$out"   | grep "Sum of all PR"    | awk '{print $6}')
}

extract_v3() {
    local out="$1"
    WALL_TOT=$(echo "$out" | grep "Wall-clock total" | awk '{print $4}')
    WALL_AVG=$(echo "$out" | grep "Wall-clock total" | awk '{print $7}')
    PR_SUM=$(echo "$out"   | grep "Sum of all PR"    | awk '{print $6}')
}

# ── 表头 ─────────────────────────────────────────────────────────────
{
echo "Multi-GPU PageRank: v1 vs v2 vs v3 Comparison"
echo "Iterations: $ITERS   Damping: $DAMPING"
date
echo "======================================================================="
} | tee "$LOG"

# ── 主循环 ────────────────────────────────────────────────────────────
for i in "${!DATASETS[@]}"; do
    GRAPH="${DATASETS[$i]}"
    NAME="${NAMES[$i]}"

    # 数据集不存在则跳过
    if [ ! -d "$GRAPH" ]; then
        echo "  [SKIP] Dataset not found: $GRAPH" | tee -a "$LOG"
        continue
    fi

    {
    echo ""
    echo "▶ Dataset: $NAME"
    echo "  Path: $GRAPH"
    printf "  %-6s  %-8s  %-12s  %-12s  %-8s\n" \
        "GPUs" "Version" "wall(ms)" "avg/iter(ms)" "PR_sum"
    echo "  --------------------------------------------------------"
    } | tee -a "$LOG"

    for G in "${GPU_COUNTS[@]}"; do

        # ── v1 ──
        echo "  [Running v1  GPUs=$G  dataset=$NAME ...]"
        OUT_V1=$(mpirun --allow-run-as-root -n "$G" "$BIN_V1" "$GRAPH" "$ITERS" "$DAMPING" 2>&1) || true
        extract_v1 "$OUT_V1"
        WALL_V1="$WALL_TOT"
        WAVG_V1="$WALL_AVG"
        PRS_V1="$PR_SUM"
        printf "  %-6s  %-8s  %-12s  %-12s  %-8s\n" \
            "$G" "v1" "${WALL_V1}" "${WAVG_V1}" "${PRS_V1}" | tee -a "$LOG"

        # ── v2 ──
        echo "  [Running v2  GPUs=$G  dataset=$NAME ...]"
        OUT_V2=$(mpirun --allow-run-as-root -n "$G" "$BIN_V2" "$GRAPH" "$ITERS" "$DAMPING" 2>&1) || true
        extract_v2 "$OUT_V2"
        WALL_V2="$WALL_TOT"
        WAVG_V2="$WALL_AVG"
        PRS_V2="$PR_SUM"
        printf "  %-6s  %-8s  %-12s  %-12s  %-8s\n" \
            "$G" "v2" "${WALL_V2}" "${WAVG_V2}" "${PRS_V2}" | tee -a "$LOG"

        # ── v3 ──
        echo "  [Running v3  GPUs=$G  dataset=$NAME ...]"
        OUT_V3=$(mpirun --allow-run-as-root -n "$G" "$BIN_V3" "$GRAPH" "$ITERS" "$DAMPING" 2>&1) || true
        extract_v3 "$OUT_V3"
        WALL_V3="$WALL_TOT"
        WAVG_V3="$WALL_AVG"
        PRS_V3="$PR_SUM"
        printf "  %-6s  %-8s  %-12s  %-12s  %-8s\n" \
            "$G" "v3" "${WALL_V3}" "${WAVG_V3}" "${PRS_V3}" | tee -a "$LOG"

        # ── speedup v2/v1 and v3/v1 ──
        if [ -n "$WALL_V1" ] && [ -n "$WALL_V2" ] && [ -n "$WALL_V3" ]; then
            SP_V2V1=$(echo "$WALL_V1 $WALL_V2" | awk '{if($2>0) printf "%.3f", $1/$2; else print "N/A"}')
            SP_V3V1=$(echo "$WALL_V1 $WALL_V3" | awk '{if($2>0) printf "%.3f", $1/$2; else print "N/A"}')
            SP_V3V2=$(echo "$WALL_V2 $WALL_V3" | awk '{if($2>0) printf "%.3f", $1/$2; else print "N/A"}')
            printf "  %-6s  %-8s  speedup: v2/v1=%s x  v3/v1=%s x  v3/v2=%s x\n" \
                "$G" "▲" "$SP_V2V1" "$SP_V3V1" "$SP_V3V2" | tee -a "$LOG"
        fi
        echo "" | tee -a "$LOG"
    done
done

{
echo ""
echo "======================================================================="
echo "Done."
} | tee -a "$LOG"
