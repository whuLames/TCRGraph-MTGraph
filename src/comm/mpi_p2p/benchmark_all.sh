#!/bin/bash
# 基准测试脚本：测试不同 GPU 数量和图数据集的性能
# 测试 GPU 数量：2-8
# 测试图数据集：/root/Project/GraphData/csrdata 下的所有图

set -e  # 遇到错误立即退出

# 配置
GRAPH_DATA_DIR="/root/Project/GraphData/csrdata"
EXECUTABLE="./p2p_graph_mpi"
OUTPUT_FILE="benchmark_results_$(date +%Y%m%d_%H%M%S).txt"
CSV_FILE="benchmark_results_$(date +%Y%m%d_%H%M%S).csv"
LOG_FILE="benchmark_log_$(date +%Y%m%d_%H%M%S).txt"

# 检查可执行文件
if [ ! -f "$EXECUTABLE" ]; then
    echo "Error: $EXECUTABLE not found. Please compile first:"
    echo "  cd $(dirname $0) && make"
    exit 1
fi

# 检查图数据目录
if [ ! -d "$GRAPH_DATA_DIR" ]; then
    echo "Error: Graph data directory $GRAPH_DATA_DIR does not exist"
    exit 1
fi

# 查找所有有效的图数据集（包含 csr_vlist.bin 和 csr_elist.bin）
declare -a GRAPHS
for graph_dir in "$GRAPH_DATA_DIR"/*; do
    if [ -d "$graph_dir" ]; then
        graph_name=$(basename "$graph_dir")
        if [ -f "$graph_dir/csr_vlist.bin" ] && [ -f "$graph_dir/csr_elist.bin" ]; then
            GRAPHS+=("$graph_dir")
            echo "Found graph dataset: $graph_name"
        else
            echo "Skipping $graph_name (missing required files)"
        fi
    fi
done

if [ ${#GRAPHS[@]} -eq 0 ]; then
    echo "Error: No valid graph datasets found in $GRAPH_DATA_DIR"
    exit 1
fi

echo "Found ${#GRAPHS[@]} valid graph dataset(s)"
echo ""

# GPU 数量范围
MIN_GPUS=2
MAX_GPUS=8

# 创建输出文件并写入头部信息
cat > "$OUTPUT_FILE" << EOF
========================================
MPI P2P Graph Communication Benchmark
========================================
Test Date: $(date)
Graph Data Directory: $GRAPH_DATA_DIR
GPU Range: $MIN_GPUS - $MAX_GPUS
Number of Graphs: ${#GRAPHS[@]}

EOF

# 创建 CSV 文件并写入表头
cat > "$CSV_FILE" << EOF
Graph,Num_GPUs,Comm_Time_ms,Compute_Time_ms,Update_Vertex_Data_ms,Aggregation_ms,Update_Result_ms,Total_Time_ms,Bandwidth_GBs,Status
EOF

# 写入图数据集列表
echo "Graph Datasets:" >> "$OUTPUT_FILE"
for graph_path in "${GRAPHS[@]}"; do
    echo "  - $(basename $graph_path)" >> "$OUTPUT_FILE"
done
echo "" >> "$OUTPUT_FILE"

# 开始测试
echo "Starting benchmark tests..."
echo "Results will be saved to: $OUTPUT_FILE"
echo "Logs will be saved to: $LOG_FILE"
echo ""

# 测试每个 GPU 数量
for num_gpus in $(seq $MIN_GPUS $MAX_GPUS); do
    echo "========================================" | tee -a "$OUTPUT_FILE" "$LOG_FILE"
    echo "Testing with $num_gpus GPU(s)" | tee -a "$OUTPUT_FILE" "$LOG_FILE"
    echo "========================================" | tee -a "$OUTPUT_FILE" "$LOG_FILE"
    echo "" | tee -a "$OUTPUT_FILE" "$LOG_FILE"
    
    # 测试每个图数据集
    for graph_path in "${GRAPHS[@]}"; do
        graph_name=$(basename "$graph_path")
        
        echo "  Testing graph: $graph_name" | tee -a "$OUTPUT_FILE" "$LOG_FILE"
        echo "  Graph path: $graph_path" | tee -a "$OUTPUT_FILE" "$LOG_FILE"
        
        # 创建临时文件用于本次测试的输出
        TEMP_OUTPUT=$(mktemp)
        
        # 运行测试并捕获输出
        if mpirun --allow-run-as-root -np $num_gpus --bind-to none "$EXECUTABLE" "$graph_path" --topo-aware > "$TEMP_OUTPUT" 2>&1; then
            # 将输出追加到日志文件
            cat "$TEMP_OUTPUT" >> "$LOG_FILE"
            
            echo "  [SUCCESS]" | tee -a "$OUTPUT_FILE"
            
            # 提取基准测试结果部分（从 "基准测试结果" 开始到 "===" 结束）
            if grep -q "基准测试结果" "$TEMP_OUTPUT"; then
                echo "  Results:" >> "$OUTPUT_FILE"
                # 提取结果表格部分
                awk '/基准测试结果/,/========================================/' "$TEMP_OUTPUT" | grep -E "(步骤|通讯|计算|分配|总时间|带宽)" >> "$OUTPUT_FILE" || true
                
                # 提取数值并写入 CSV
                # 使用 awk 提取数值
                COMM_MS=$(grep "步骤1 - 通讯时间" "$TEMP_OUTPUT" | awk '{print $NF}' | sed 's/ms//' || echo "N/A")
                COMPUTE_MS=$(grep "步骤2 - 计算时间（总计）" "$TEMP_OUTPUT" | awk '{print $NF}' | sed 's/ms//' || echo "N/A")
                UPDATE_VERTEX_MS=$(grep "更新接收数据" "$TEMP_OUTPUT" | awk '{print $NF}' | sed 's/ms//' || echo "N/A")
                AGGREGATION_MS=$(grep "聚合计算" "$TEMP_OUTPUT" | awk '{print $NF}' | sed 's/ms//' || echo "N/A")
                UPDATE_RESULT_MS=$(grep "步骤3 - 分配聚合结果时间" "$TEMP_OUTPUT" | awk '{print $NF}' | sed 's/ms//' || echo "N/A")
                TOTAL_MS=$(grep "^总时间:" "$TEMP_OUTPUT" | awk '{print $NF}' | sed 's/ms//' || echo "N/A")
                BANDWIDTH=$(grep "通讯带宽:" "$TEMP_OUTPUT" | awk '{print $NF}' | sed 's/GB\/s//' || echo "N/A")
                
                # 写入 CSV
                echo "$graph_name,$num_gpus,$COMM_MS,$COMPUTE_MS,$UPDATE_VERTEX_MS,$AGGREGATION_MS,$UPDATE_RESULT_MS,$TOTAL_MS,$BANDWIDTH,SUCCESS" >> "$CSV_FILE"
            else
                echo "  Warning: Results not found in output" >> "$OUTPUT_FILE"
                echo "$graph_name,$num_gpus,N/A,N/A,N/A,N/A,N/A,N/A,N/A,NO_RESULTS" >> "$CSV_FILE"
            fi
        else
            # 将错误输出追加到日志文件
            cat "$TEMP_OUTPUT" >> "$LOG_FILE"
            echo "  [FAILED]" | tee -a "$OUTPUT_FILE"
            echo "  Error occurred during execution. Check $LOG_FILE for details." >> "$OUTPUT_FILE"
            # 显示最后几行错误信息
            tail -5 "$TEMP_OUTPUT" | sed 's/^/    /' >> "$OUTPUT_FILE"
            # 写入 CSV（失败状态）
            echo "$graph_name,$num_gpus,N/A,N/A,N/A,N/A,N/A,N/A,N/A,FAILED" >> "$CSV_FILE"
        fi
        
        # 清理临时文件
        rm -f "$TEMP_OUTPUT"
        
        echo "" | tee -a "$OUTPUT_FILE" "$LOG_FILE"
        
        # 短暂休息，避免系统负载过高
        sleep 2
    done
    
    echo "" | tee -a "$OUTPUT_FILE" "$LOG_FILE"
done

# 写入总结
cat >> "$OUTPUT_FILE" << EOF
========================================
Benchmark Test Completed
========================================
End Time: $(date)
Total Tests: $(( (MAX_GPUS - MIN_GPUS + 1) * ${#GRAPHS[@]} ))
EOF

echo ""
echo "========================================"
echo "Benchmark test completed!"
echo "Results saved to: $OUTPUT_FILE"
echo "CSV results saved to: $CSV_FILE"
echo "Detailed logs saved to: $LOG_FILE"
echo "========================================"

