#!/bin/bash
# 测试所有GPU对之间的传输性能

set -e

# 检查可执行文件
EXECUTABLE="./nccl_p2p_benchmark"
if [ ! -f "$EXECUTABLE" ]; then
    echo "Error: $EXECUTABLE not found. Please compile first:"
    echo "  cd $(dirname $0) && make"
    exit 1
fi

# 获取GPU数量
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
if [ $NUM_GPUS -lt 2 ]; then
    echo "Error: Need at least 2 GPUs"
    exit 1
fi

echo "Found $NUM_GPUS GPUs"
echo "Testing all pairs..."
echo ""

# 数据大小和迭代次数
DATA_SIZE_MB=${1:-100}
ITERATIONS=${2:-50}

OUTPUT_FILE="p2p_benchmark_results_$(date +%Y%m%d_%H%M%S).csv"

# 创建CSV文件头
echo "GPU0,GPU1,Avg_Time_ms,Min_Time_ms,Max_Time_ms,StdDev_ms,Bandwidth_GBs" > "$OUTPUT_FILE"

# 测试所有GPU对
for gpu0 in $(seq 0 $((NUM_GPUS - 1))); do
    for gpu1 in $(seq $((gpu0 + 1)) $((NUM_GPUS - 1))); do
        echo "========================================"
        echo "Testing GPU $gpu0 <-> GPU $gpu1"
        echo "========================================"
        
        # 运行测试并捕获输出
        OUTPUT=$(mpirun --allow-run-as-root -np 2 "$EXECUTABLE" $gpu0 $gpu1 $DATA_SIZE_MB $ITERATIONS 2>&1)
        
        # 提取结果（从输出中解析）
        AVG_TIME=$(echo "$OUTPUT" | grep "Average time:" | awk '{print $3}')
        MIN_TIME=$(echo "$OUTPUT" | grep "Min time:" | awk '{print $3}')
        MAX_TIME=$(echo "$OUTPUT" | grep "Max time:" | awk '{print $3}')
        STD_DEV=$(echo "$OUTPUT" | grep "Std deviation:" | awk '{print $3}')
        BANDWIDTH=$(echo "$OUTPUT" | grep "Average bandwidth:" | awk '{print $3}')
        
        # 写入CSV
        echo "$gpu0,$gpu1,$AVG_TIME,$MIN_TIME,$MAX_TIME,$STD_DEV,$BANDWIDTH" >> "$OUTPUT_FILE"
        
        echo "Results: Avg=$AVG_TIME ms, Bandwidth=$BANDWIDTH GB/s"
        echo ""
        
        # 短暂休息
        sleep 1
    done
done

echo "========================================"
echo "All tests completed!"
echo "Results saved to: $OUTPUT_FILE"
echo "========================================"
