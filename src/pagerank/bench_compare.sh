#!/bin/bash
# bench_compare.sh
# 对比 v1 / v2 在多个数据集、多种 GPU 配置下的性能
# 输出结果写入 bench_compare_results.txt

set -e
cd "$(dirname "$0")"

ITERS=20
DAMPING=0.85
BIN_V1=./pagerank_multigpu
BIN_V2=./pagerank_multigpu_v2
LOG=bench_compare_results_full.txt

DATASETS=(
  "/root/Project/GraphData/csrdata/cit-Patents"
  "/root/Project/GraphData/csrdata/soc-twitter"
  "/root/Project/GraphData/csrdata/uk-2005"
  "/root/Project/GraphData/csrdata/webbase-2001"
  "/root/Project/GraphData/csrdata/soc-sinaweibo"
)
NAMES=("cit-Patents" "soc-twitter" "uk-2005" "webbase-2001" "soc-sinaweibo")
GPU_COUNTS=(2 4 6 8)

# 编译检查
[ -f "$BIN_V1" ] || { echo "Building v1..."; make pagerank_multigpu -j; }
[ -f "$BIN_V2" ] || { echo "Building v2..."; make pagerank_multigpu_v2 -j; }

# ── 从输出中提取数字 ────────────────────────────────────────────────
extract_v1() {
    # v1 输出格式：
    #   Communication total :  X ms  (avg Y ms/iter)
    #   Computation  total  :  X ms  (avg Y ms/iter)
    #   Wall-clock   total  :  X ms  (avg Y ms/iter)
    local out="$1"
    COMM_TOT=$(echo "$out" | grep "Communication total" | awk '{print $4}')
    COMP_TOT=$(echo "$out" | grep "Computation  total"  | awk '{print $4}')
    WALL_TOT=$(echo "$out" | grep "Wall-clock   total"  | awk '{print $4}')
    COMM_AVG=$(echo "$out" | grep "Communication total" | awk '{print $7}')
    COMP_AVG=$(echo "$out" | grep "Computation  total"  | awk '{print $7}')
    WALL_AVG=$(echo "$out" | grep "Wall-clock   total"  | awk '{print $7}')
    PR_SUM=$(echo "$out"   | grep "Sum of all PR"       | awk '{print $6}')
}

extract_v2() {
    # v2 输出格式：
    #   Gather+NCCL (comm)   : X ms  (avg Y ms/iter)
    #   Scatter              : X ms  (avg Y ms/iter)
    #   Memset+SegmentSum    : X ms  (avg Y ms/iter)
    #   PageRank update      : X ms  (avg Y ms/iter)
    #   Wall-clock total     : X ms  (avg Y ms/iter)
    local out="$1"
    COMM_TOT=$(echo "$out"    | grep "Gather+NCCL"      | awk '{print $4}')
    SCATTER_TOT=$(echo "$out" | grep "Scatter "         | awk '{print $3}')
    SEGSM_TOT=$(echo "$out"   | grep "Memset+Segment"   | awk '{print $3}')
    PRUPD_TOT=$(echo "$out"   | grep "PageRank update"  | awk '{print $4}')
    WALL_TOT=$(echo "$out"    | grep "Wall-clock total" | awk '{print $4}')
    COMM_AVG=$(echo "$out"    | grep "Gather+NCCL"      | awk '{print $7}')
    SCATTER_AVG=$(echo "$out" | grep "Scatter "         | awk '{print $6}')
    SEGSM_AVG=$(echo "$out"   | grep "Memset+Segment"   | awk '{print $6}')
    PRUPD_AVG=$(echo "$out"   | grep "PageRank update"  | awk '{print $7}')
    WALL_AVG=$(echo "$out"    | grep "Wall-clock total" | awk '{print $7}')
    PR_SUM=$(echo "$out"      | grep "Sum of all PR"    | awk '{print $6}')
}

# ── 表头 ─────────────────────────────────────────────────────────────
{
echo "Multi-GPU PageRank: v1 vs v2 Comparison"
echo "Iterations: $ITERS   Damping: $DAMPING"
date
echo "======================================================================="
} | tee "$LOG"

# ── 主循环 ────────────────────────────────────────────────────────────
for i in "${!DATASETS[@]}"; do
    GRAPH="${DATASETS[$i]}"
    NAME="${NAMES[$i]}"

    {
    echo ""
    echo "▶ Dataset: $NAME"
    echo "  Path: $GRAPH"
    printf "  %-6s  %-8s  %-10s  %-10s  %-10s  %-10s  %-10s  %-8s\n" \
        "GPUs" "Version" "comm(ms)" "scatter(ms)" "compute(ms)" "wall(ms)" "avg/iter" "PR_sum"
    echo "  ------------------------------------------------------------------------------"
    } | tee -a "$LOG"

    for G in "${GPU_COUNTS[@]}"; do

        # ── v1 ──
        echo "  [Running v1  GPUs=$G  dataset=$NAME ...]"
        OUT_V1=$(mpirun --allow-run-as-root -n "$G" "$BIN_V1" "$GRAPH" "$ITERS" "$DAMPING" 2>&1)
        extract_v1 "$OUT_V1"
        # v1 没有独立 scatter 计时，comm 包含 gather+NCCL，compute 包含 scatter+segsm+prupd
        printf "  %-6s  %-8s  %-10s  %-11s  %-11s  %-10s  %-10s  %-8s\n" \
            "$G" "v1" \
            "${COMM_TOT}" "(in compute)" "${COMP_TOT}" \
            "${WALL_TOT}" "${WALL_AVG}" "${PR_SUM}" | tee -a "$LOG"

        # ── v2 ──
        echo "  [Running v2  GPUs=$G  dataset=$NAME ...]"
        OUT_V2=$(mpirun --allow-run-as-root -n "$G" "$BIN_V2" "$GRAPH" "$ITERS" "$DAMPING" 2>&1)
        extract_v2 "$OUT_V2"
        COMPUTE_TOT=$(echo "$SEGSM_TOT $PRUPD_TOT" | awk '{printf "%.2f", $1+$2}')
        COMPUTE_AVG=$(echo "$SEGSM_AVG $PRUPD_AVG" | awk '{printf "%.3f", $1+$2}')
        printf "  %-6s  %-8s  %-10s  %-11s  %-11s  %-10s  %-10s  %-8s\n" \
            "$G" "v2" \
            "${COMM_TOT}" "${SCATTER_TOT}" "${COMPUTE_TOT}" \
            "${WALL_TOT}" "${WALL_AVG}" "${PR_SUM}" | tee -a "$LOG"

        # ── speedup ──
        if [ -n "$WALL_TOT" ]; then
            WALL_V1=$(echo "$OUT_V1" | grep "Wall-clock   total" | awk '{print $4}')
            WALL_V2="$WALL_TOT"
            SPEEDUP=$(echo "$WALL_V1 $WALL_V2" | awk '{if($2>0) printf "%.3f", $1/$2; else print "N/A"}')
            printf "  %-6s  %-8s  speedup(wall) v2/v1 = %s x\n" \
                "$G" "▲" "$SPEEDUP" | tee -a "$LOG"
        fi
        echo "" | tee -a "$LOG"
    done
done

{
echo ""
echo "======================================================================="
echo "Done."
} | tee -a "$LOG"
