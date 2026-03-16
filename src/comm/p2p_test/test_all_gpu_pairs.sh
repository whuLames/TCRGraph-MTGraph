#!/bin/bash
# 测试所有GPU对之间的NCCL P2P传输性能

set -e

# 检查可执行文件
EXECUTABLE="./test_nccl_p2p_pair"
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

OUTPUT_FILE="nccl_p2p_results_$(date +%Y%m%d_%H%M%S).csv"
LOG_FILE="nccl_p2p_log_$(date +%Y%m%d_%H%M%S).txt"

# 创建CSV文件头
echo "GPU0,GPU1,Avg_Time_ms,Min_Time_ms,Max_Time_ms,StdDev_ms,Bandwidth_GBs,DataSize_MB" > "$OUTPUT_FILE"

# 测试所有GPU对
TOTAL_PAIRS=$((NUM_GPUS * (NUM_GPUS - 1) / 2))
CURRENT_PAIR=0

for gpu0 in $(seq 0 $((NUM_GPUS - 1))); do
    for gpu1 in $(seq $((gpu0 + 1)) $((NUM_GPUS - 1))); do
        CURRENT_PAIR=$((CURRENT_PAIR + 1))
        echo "========================================" | tee -a "$LOG_FILE"
        echo "[$CURRENT_PAIR/$TOTAL_PAIRS] Testing GPU $gpu0 <-> GPU $gpu1" | tee -a "$LOG_FILE"
        echo "========================================" | tee -a "$LOG_FILE"
        
        # 运行测试并捕获输出
        TEMP_OUTPUT=$(mktemp)
        if mpirun --allow-run-as-root -np 2 "$EXECUTABLE" $gpu0 $gpu1 $DATA_SIZE_MB $ITERATIONS > "$TEMP_OUTPUT" 2>&1; then
            # 将输出追加到日志文件
            cat "$TEMP_OUTPUT" >> "$LOG_FILE"
            
            # 提取结果
            AVG_TIME=$(grep "Average time:" "$TEMP_OUTPUT" | awk '{print $3}' || echo "N/A")
            MIN_TIME=$(grep "Min time:" "$TEMP_OUTPUT" | awk '{print $3}' || echo "N/A")
            MAX_TIME=$(grep "Max time:" "$TEMP_OUTPUT" | awk '{print $3}' || echo "N/A")
            STD_DEV=$(grep "Std deviation:" "$TEMP_OUTPUT" | awk '{print $3}' || echo "N/A")
            BANDWIDTH=$(grep "Bandwidth:" "$TEMP_OUTPUT" | awk '{print $2}' || echo "N/A")
            
            # 写入CSV
            echo "$gpu0,$gpu1,$AVG_TIME,$MIN_TIME,$MAX_TIME,$STD_DEV,$BANDWIDTH,$DATA_SIZE_MB" >> "$OUTPUT_FILE"
            
            echo "Results: Avg=$AVG_TIME ms, Bandwidth=$BANDWIDTH GB/s" | tee -a "$LOG_FILE"
        else
            echo "[FAILED] GPU $gpu0 <-> GPU $gpu1" | tee -a "$LOG_FILE"
            cat "$TEMP_OUTPUT" >> "$LOG_FILE"
            echo "$gpu0,$gpu1,FAILED,FAILED,FAILED,FAILED,FAILED,$DATA_SIZE_MB" >> "$OUTPUT_FILE"
        fi
        
        rm -f "$TEMP_OUTPUT"
        echo "" | tee -a "$LOG_FILE"
        
        # 短暂休息
        sleep 1
    done
done

echo "========================================" | tee -a "$LOG_FILE"
echo "All tests completed!" | tee -a "$LOG_FILE"
echo "Results saved to: $OUTPUT_FILE" | tee -a "$LOG_FILE"
echo "Log saved to: $LOG_FILE" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

