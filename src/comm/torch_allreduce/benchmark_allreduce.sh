#!/bin/bash

# NCCL AllReduce 性能测试脚本
# 统计不同 rank 数目和数据量下的计算时间，并将结果写入 CSV 文件

# 设置脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/allreduce_torch.py"

# 检查 Python 脚本是否存在
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "错误: 找不到 allreduce_torch.py 文件: $PYTHON_SCRIPT"
    exit 1
fi

# 默认配置
WORLD_SIZES="${WORLD_SIZES:-8}"
TENSOR_LENGTHS="${TENSOR_LENGTHS:-21297772,58655849,39459925,118142155,16777216,33554432,67108864}"
OUTPUT_CSV="${OUTPUT_CSV:-${SCRIPT_DIR}/allreduce_benchmark_results.csv}"
NUM_ITERATIONS="${NUM_ITERATIONS:-10}"

# 解析参数
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --world-sizes)
                WORLD_SIZES="$2"
                shift 2
                ;;
            --lengths)
                TENSOR_LENGTHS="$2"
                shift 2
                ;;
            --output)
                OUTPUT_CSV="$2"
                shift 2
                ;;
            --iterations)
                NUM_ITERATIONS="$2"
                shift 2
                ;;
            --help|-h)
                echo "使用方法: $0 [选项]"
                echo "选项:"
                echo "  --world-sizes SIZES     要测试的 rank 数目列表，用逗号分隔 (默认: 2,4,8)"
                echo "  --lengths LENGTHS       要测试的数据量列表，用逗号分隔 (默认: 1000,10000,100000,1000000,10000000)"
                echo "  --output FILE          输出 CSV 文件路径 (默认: allreduce_benchmark_results.csv)"
                echo "  --iterations N         每个配置的测试迭代次数 (默认: 10)"
                echo "  --help, -h             显示帮助信息"
                echo ""
                echo "示例:"
                echo "  $0 --world-sizes \"2,4,8\" --lengths \"1000,100000,1000000\" --output results.csv"
                exit 0
                ;;
            *)
                echo "未知参数: $1"
                echo "使用 --help 查看帮助信息"
                exit 1
                ;;
        esac
    done
}

# 解析命令行参数
parse_args "$@"

# 创建输出目录
OUTPUT_DIR="$(dirname "$OUTPUT_CSV")"
mkdir -p "$OUTPUT_DIR"

# 将逗号分隔的字符串转换为数组
IFS=',' read -ra WS_ARRAY <<< "$WORLD_SIZES"
IFS=',' read -ra TL_ARRAY <<< "$TENSOR_LENGTHS"

# 创建 CSV 文件并写入表头
echo "World_Size,Tensor_Length,Time_Per_AllReduce_s,Time_Per_AllReduce_ms,Data_Size_MB,Bandwidth_GBs" > "$OUTPUT_CSV"

# 统计信息
total_tests=$((${#WS_ARRAY[@]} * ${#TL_ARRAY[@]}))
current_test=0
failed_tests=0

echo "=========================================="
echo "NCCL AllReduce 性能测试"
echo "=========================================="
echo "World Sizes: $WORLD_SIZES"
echo "Tensor Lengths: $TENSOR_LENGTHS"
echo "输出文件: $OUTPUT_CSV"
echo "总测试数: $total_tests"
echo "=========================================="
echo ""

# 遍历每个 world_size
for world_size in "${WS_ARRAY[@]}"; do
    # 去除空格
    world_size=$(echo "$world_size" | xargs)
    
    if ! [[ "$world_size" =~ ^[0-9]+$ ]] || [ "$world_size" -lt 1 ]; then
        echo "警告: 跳过无效的 world_size: $world_size"
        continue
    fi
    
    echo "测试 World Size = $world_size"
    echo "----------------------------------------"
    
    # 遍历每个 tensor length
    for tensor_len in "${TL_ARRAY[@]}"; do
        # 去除空格
        tensor_len=$(echo "$tensor_len" | xargs)
        current_test=$((current_test + 1))
        
        if ! [[ "$tensor_len" =~ ^[0-9]+$ ]] || [ "$tensor_len" -lt 1 ]; then
            echo "警告: 跳过无效的 tensor_len: $tensor_len"
            ((failed_tests++))
            continue
        fi
        
        echo -n "[$current_test/$total_tests] 测试 World_Size=$world_size, Tensor_Length=$tensor_len ... "
        
        # 运行测试并捕获输出
        # 使用 timeout 防止测试卡死（设置 5 分钟超时）
        output=$(timeout 300 torchrun --nproc_per_node="$world_size" \
            "$PYTHON_SCRIPT" --len "$tensor_len" 2>&1)
        
        exit_code=$?
        
        if [ $exit_code -ne 0 ]; then
            echo "失败 (退出码: $exit_code)"
            echo "  错误输出: $output" | head -n 3
            ((failed_tests++))
            # 写入失败记录
            echo "$world_size,$tensor_len,ERROR,ERROR,ERROR,ERROR" >> "$OUTPUT_CSV"
            continue
        fi
        
        # 解析输出获取时间（秒）
        # 输出格式: [NCCL][AllReduce] World_size: 2, Tensor length: 1000, Time per allreduce: 0.000123 s
        # 使用 sed 替代 grep -P 以提高兼容性
        time_str=$(echo "$output" | grep "Time per allreduce:" | sed -E 's/.*Time per allreduce: ([0-9.]+) s.*/\1/' | head -n 1)
        
        if [ -z "$time_str" ]; then
            echo "失败 (无法解析输出)"
            echo "  输出: $output" | head -n 5
            ((failed_tests++))
            # 写入失败记录
            echo "$world_size,$tensor_len,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR" >> "$OUTPUT_CSV"
            continue
        fi
        
        # 检查 bc 是否可用，如果不可用则使用 awk
        if command -v bc >/dev/null 2>&1; then
            # 使用 bc 计算
            time_s=$time_str
            time_ms=$(echo "$time_s * 1000" | bc -l)
            
            # 数据大小 (MB) - float32 = 4 bytes
            data_size_bytes=$(echo "$tensor_len * 4" | bc -l)
            data_size_mb=$(echo "scale=6; $data_size_bytes / (1024 * 1024)" | bc -l)
            
            # 计算带宽 (GB/s)
            # AllReduce 中，每个进程处理的数据量
            total_data_bytes=$(echo "$data_size_bytes * $world_size" | bc -l)
            total_data_gb=$(echo "scale=9; $total_data_bytes / (1024 * 1024 * 1024)" | bc -l)
            bandwidth_gbs=$(echo "scale=4; $total_data_gb / $time_s" | bc -l)
            
            # 格式化输出
            time_s_formatted=$(printf "%.9f" "$time_s")
            time_ms_formatted=$(printf "%.6f" "$time_ms")
            data_size_mb_formatted=$(printf "%.6f" "$data_size_mb")
            bandwidth_gbs_formatted=$(printf "%.4f" "$bandwidth_gbs")
        else
            # 使用 awk 计算（如果 bc 不可用）
            time_s=$time_str
            time_ms=$(awk "BEGIN {printf \"%.6f\", $time_s * 1000}")
            
            # 数据大小 (MB) - float32 = 4 bytes
            data_size_bytes=$(awk "BEGIN {printf \"%.0f\", $tensor_len * 4}")
            data_size_mb=$(awk "BEGIN {printf \"%.6f\", $data_size_bytes / (1024 * 1024)}")
            
            # 计算带宽 (GB/s)
            total_data_bytes=$(awk "BEGIN {printf \"%.0f\", $data_size_bytes * $world_size}")
            total_data_gb=$(awk "BEGIN {printf \"%.9f\", $total_data_bytes / (1024 * 1024 * 1024)}")
            bandwidth_gbs=$(awk "BEGIN {printf \"%.4f\", $total_data_gb / $time_s}")
            
            # 格式化输出
            time_s_formatted=$(printf "%.9f" "$time_s")
            time_ms_formatted=$(printf "%.6f" "$time_ms")
            data_size_mb_formatted=$(printf "%.6f" "$data_size_mb")
            bandwidth_gbs_formatted=$(printf "%.4f" "$bandwidth_gbs")
        fi
        
        # 写入 CSV
        echo "$world_size,$tensor_len,$time_s_formatted,$time_ms_formatted,$data_size_mb_formatted,$bandwidth_gbs_formatted" >> "$OUTPUT_CSV"
        
        echo "完成 (时间: ${time_ms_formatted} ms, 带宽: ${bandwidth_gbs_formatted} GB/s)"
        
        # 短暂延迟，避免资源竞争
        sleep 1
    done
    
    echo ""
done

echo "=========================================="
echo "测试完成！"
echo "=========================================="
echo "总测试数: $total_tests"
echo "成功: $((total_tests - failed_tests))"
echo "失败: $failed_tests"
echo "结果已保存到: $OUTPUT_CSV"
echo "=========================================="

# 如果有失败，返回非零退出码
if [ $failed_tests -gt 0 ]; then
    exit 1
fi

exit 0

