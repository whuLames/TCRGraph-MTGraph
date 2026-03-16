#!/bin/bash

# NCCL P2P 图通信性能测试脚本
# 统计不同数据集和不同 GPU 数目下的 P2P 通信时间，并将结果写入 CSV 文件

# 设置脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 可执行文件路径（必须提供）
EXEC_PATH=""

# 默认配置
GPU_COUNTS="${GPU_COUNTS:-2,3,4,5,6,7,8}"
GRAPH_BASE_DIR="${GRAPH_BASE_DIR:-/root/Project/GraphData/csrdata}"
GRAPH_PATHS="${GRAPH_PATHS:-}"
OUTPUT_CSV="${OUTPUT_CSV:-${SCRIPT_DIR}/p2p_benchmark_results.csv}"

# 解析参数
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --gpu-counts)
                GPU_COUNTS="$2"
                shift 2
                ;;
            --graph-paths)
                GRAPH_PATHS="$2"
                shift 2
                ;;
            --graph-base-dir)
                GRAPH_BASE_DIR="$2"
                shift 2
                ;;
            --output)
                OUTPUT_CSV="$2"
                shift 2
                ;;
            --exec)
                EXEC_PATH="$2"
                shift 2
                ;;
            --help|-h)
                echo "使用方法: $0 [选项]"
                echo "选项:"
                echo "  --exec PATH            可执行文件路径 (必需)"
                echo "  --gpu-counts COUNTS    要测试的 GPU 数目列表，用逗号分隔 (默认: 2,4,8)"
                echo "  --graph-paths PATHS    要测试的图数据集路径列表，用逗号分隔"
                echo "                         如果未指定，将扫描 --graph-base-dir 目录下的所有子目录"
                echo "  --graph-base-dir DIR   图数据集基础目录 (默认: /root/Project/GraphData/csrdata)"
                echo "  --output FILE          输出 CSV 文件路径 (默认: p2p_benchmark_results.csv)"
                echo "  --help, -h             显示帮助信息"
                echo ""
                echo "示例:"
                echo "  $0 --exec ./p2p_random_all2all --graph-paths \"/path/to/graph1,/path/to/graph2\" --gpu-counts \"2,4,8\""
                echo "  $0 --exec ./p2p_random_all2all --graph-base-dir /root/Project/GraphData/csrdata --gpu-counts \"2,4\""
                echo ""
                echo "注意:"
                echo "  - 图数据集路径应该包含 csr_vlist.bin 和 csr_elist.bin 文件"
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

# 检查可执行文件是否提供
if [ -z "$EXEC_PATH" ]; then
    echo "错误: 必须提供 --exec 参数指定可执行文件路径"
    echo "使用 --help 查看帮助信息"
    exit 1
fi

# 检查可执行文件是否存在
if [ ! -f "$EXEC_PATH" ]; then
    echo "错误: 可执行文件不存在: $EXEC_PATH"
    echo "请使用 --exec 指定正确的可执行文件路径"
    exit 1
fi

# 如果未指定图数据集路径，扫描基础目录下的所有子目录
if [ -z "$GRAPH_PATHS" ]; then
    echo "=========================================="
    echo "自动扫描图数据集目录: $GRAPH_BASE_DIR"
    echo "=========================================="
    
    if [ ! -d "$GRAPH_BASE_DIR" ]; then
        echo "错误: 图数据集基础目录不存在: $GRAPH_BASE_DIR"
        echo "请使用 --graph-paths 指定图数据集路径，或使用 --graph-base-dir 指定正确的基础目录"
        exit 1
    fi
    
    # 查找所有包含 csr_vlist.bin 和 csr_elist.bin 的子目录
    found_graphs=()
    while IFS= read -r -d '' dir; do
        if [ -f "$dir/csr_vlist.bin" ] && [ -f "$dir/csr_elist.bin" ]; then
            found_graphs+=("$dir")
        fi
    done < <(find "$GRAPH_BASE_DIR" -mindepth 1 -maxdepth 1 -type d -print0 2>/dev/null)
    
    if [ ${#found_graphs[@]} -eq 0 ]; then
        echo "错误: 在 $GRAPH_BASE_DIR 目录下未找到包含 csr_vlist.bin 和 csr_elist.bin 的子目录"
        echo "请使用 --graph-paths 指定图数据集路径"
        exit 1
    fi
    
    # 将找到的路径用逗号连接
    GRAPH_PATHS=$(IFS=','; echo "${found_graphs[*]}")
    echo "找到 ${#found_graphs[@]} 个图数据集:"
    for graph in "${found_graphs[@]}"; do
        echo "  - $(basename "$graph")"
    done
    echo ""
fi

# 检查可用 GPU 数量
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_COUNT=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
    echo "[INFO] 检测到 ${GPU_COUNT} 个 GPU"
else
    echo "警告: 无法检测 GPU 数量"
    GPU_COUNT=999
fi

# 创建输出目录
OUTPUT_DIR="$(dirname "$OUTPUT_CSV")"
mkdir -p "$OUTPUT_DIR"

# 将逗号分隔的字符串转换为数组
IFS=',' read -ra GPU_ARRAY <<< "$GPU_COUNTS"
IFS=',' read -ra GRAPH_ARRAY <<< "$GRAPH_PATHS"

# 创建 CSV 文件并写入表头
echo "Graph_Path,Graph_Name,Num_Ranks,Num_Vertices,Num_Edges,Global_Message_Count,Status,Avg_Time_ms,Bandwidth_GBs" > "$OUTPUT_CSV"

# 统计信息
total_tests=$((${#GPU_ARRAY[@]} * ${#GRAPH_ARRAY[@]}))
current_test=0
failed_tests=0

echo "=========================================="
echo "NCCL P2P 图通信性能测试"
echo "=========================================="
echo "GPU Counts: $GPU_COUNTS"
echo "Graph Paths: $GRAPH_PATHS"
echo "输出文件: $OUTPUT_CSV"
echo "总测试数: $total_tests"
echo "=========================================="
echo ""

# 遍历每个数据集
for graph_path in "${GRAPH_ARRAY[@]}"; do
    # 去除空格
    graph_path=$(echo "$graph_path" | xargs)
    
    # 检查路径是否存在
    if [ ! -d "$graph_path" ]; then
        echo "警告: 图数据集路径不存在: $graph_path"
        ((failed_tests++))
        # 写入错误记录
        graph_name=$(basename "$graph_path")
        for gpu_count in "${GPU_ARRAY[@]}"; do
            gpu_count=$(echo "$gpu_count" | xargs)
            echo "$graph_path,$graph_name,$gpu_count,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR" >> "$OUTPUT_CSV"
        done
        continue
    fi
    
    # 检查必要文件是否存在
    if [ ! -f "$graph_path/csr_vlist.bin" ] || [ ! -f "$graph_path/csr_elist.bin" ]; then
        echo "警告: 图数据集路径缺少必要文件 (csr_vlist.bin 或 csr_elist.bin): $graph_path"
        ((failed_tests++))
        graph_name=$(basename "$graph_path")
        for gpu_count in "${GPU_ARRAY[@]}"; do
            gpu_count=$(echo "$gpu_count" | xargs)
            echo "$graph_path,$graph_name,$gpu_count,MISSING_FILES,MISSING_FILES,MISSING_FILES,ERROR,ERROR,ERROR" >> "$OUTPUT_CSV"
        done
        continue
    fi
    
    graph_name=$(basename "$graph_path")
    echo "测试数据集: $graph_name"
    echo "路径: $graph_path"
    echo "----------------------------------------"
    
    # 遍历每个 GPU 数目
    for gpu_count in "${GPU_ARRAY[@]}"; do
        # 去除空格
        gpu_count=$(echo "$gpu_count" | xargs)
        current_test=$((current_test + 1))
        
        # 验证 GPU 数目
        if ! [[ "$gpu_count" =~ ^[0-9]+$ ]] || [ "$gpu_count" -lt 2 ]; then
            echo "警告: 跳过无效的 GPU 数目: $gpu_count (必须 >= 2)"
            ((failed_tests++))
            echo "$graph_path,$graph_name,$gpu_count,INVALID_GPU_COUNT,INVALID_GPU_COUNT,INVALID_GPU_COUNT,ERROR,ERROR,ERROR" >> "$OUTPUT_CSV"
            continue
        fi
        
        # 检查 GPU 数量是否足够
        if [ "$gpu_count" -gt "$GPU_COUNT" ]; then
            echo "[$current_test/$total_tests] 跳过: 需要 $gpu_count 个 GPU，但只有 $GPU_COUNT 个"
            ((failed_tests++))
            echo "$graph_path,$graph_name,$gpu_count,INSUFFICIENT_GPU,INSUFFICIENT_GPU,INSUFFICIENT_GPU,ERROR,ERROR,ERROR" >> "$OUTPUT_CSV"
            continue
        fi
        
        echo -n "[$current_test/$total_tests] 测试 Graph=$graph_name, GPU_Count=$gpu_count ... "
        
        # 运行测试并捕获输出
        # 使用 timeout 防止测试卡死（设置 10 分钟超时）
        output=$(timeout 600 "$EXEC_PATH" "$graph_path" "$gpu_count" 2>&1)
        
        exit_code=$?
        
        if [ $exit_code -ne 0 ]; then
            echo "失败 (退出码: $exit_code)"
            # 输出错误信息的前几行
            echo "$output" | grep -E "(error|Error|ERROR|失败)" | head -n 3 | sed 's/^/  /'
            ((failed_tests++))
            # 写入失败记录
            echo "$graph_path,$graph_name,$gpu_count,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR" >> "$OUTPUT_CSV"
            continue
        fi
        
        # 解析输出
        # 提取 num_vertices 和 num_edges
        # 格式: num_vertices: 3774768 num_edges: 33037895
        num_vertices=$(echo "$output" | grep -E "num_vertices:" | sed -E 's/.*num_vertices: ([0-9]+).*/\1/' | head -n 1)
        num_edges=$(echo "$output" | grep -E "num_edges:" | sed -E 's/.*num_edges: ([0-9]+).*/\1/' | head -n 1)
        
        # 提取 Global Message Count
        # 格式: The Global Message Count: 2852603
        global_msg_count=$(echo "$output" | grep -E "The Global Message Count:" | sed -E 's/.*The Global Message Count: ([0-9]+).*/\1/' | head -n 1)
        
        # 提取最终结果
        # 格式: 图 P2P (nranks=2) 成功, 平均耗时=4.800 ms, 聚合带宽=2.38 GB/s
        result_line=$(echo "$output" | grep -E "图 P2P.*成功|图 P2P.*失败" | head -n 1)
        
        if [ -z "$result_line" ]; then
            echo "失败 (无法解析输出)"
            echo "  输出最后几行:" | head -n 5
            echo "$output" | tail -n 5 | sed 's/^/  /'
            ((failed_tests++))
            # 尝试提取基本信息
            if [ -n "$num_vertices" ] && [ -n "$num_edges" ]; then
                echo "$graph_path,$graph_name,$gpu_count,$num_vertices,$num_edges,${global_msg_count:-ERROR},PARSE_ERROR,ERROR,ERROR" >> "$OUTPUT_CSV"
            else
                echo "$graph_path,$graph_name,$gpu_count,ERROR,ERROR,ERROR,PARSE_ERROR,ERROR,ERROR" >> "$OUTPUT_CSV"
            fi
            continue
        fi
        
        # 提取状态（成功/失败）
        if echo "$result_line" | grep -q "成功"; then
            status="成功"
        else
            status="失败"
        fi
        
        # 提取平均耗时（毫秒）
        # 格式: 平均耗时=4.800 ms
        avg_time_ms=$(echo "$result_line" | sed -E 's/.*平均耗时=([0-9.]+) ms.*/\1/' | head -n 1)
        
        # 提取聚合带宽（GB/s）
        # 格式: 聚合带宽=2.38 GB/s
        bandwidth_gbs=$(echo "$result_line" | sed -E 's/.*聚合带宽=([0-9.]+) GB\/s.*/\1/' | head -n 1)
        
        # 验证解析结果
        if [ -z "$avg_time_ms" ] || [ -z "$bandwidth_gbs" ]; then
            echo "失败 (无法解析时间和带宽)"
            echo "  结果行: $result_line"
            ((failed_tests++))
            if [ -n "$num_vertices" ] && [ -n "$num_edges" ]; then
                echo "$graph_path,$graph_name,$gpu_count,$num_vertices,$num_edges,${global_msg_count:-ERROR},$status,PARSE_ERROR,PARSE_ERROR" >> "$OUTPUT_CSV"
            else
                echo "$graph_path,$graph_name,$gpu_count,ERROR,ERROR,ERROR,$status,PARSE_ERROR,PARSE_ERROR" >> "$OUTPUT_CSV"
            fi
            continue
        fi
        
        # 设置默认值（如果某些字段为空）
        num_vertices=${num_vertices:-"UNKNOWN"}
        num_edges=${num_edges:-"UNKNOWN"}
        global_msg_count=${global_msg_count:-"UNKNOWN"}
        
        # 写入 CSV
        echo "$graph_path,$graph_name,$gpu_count,$num_vertices,$num_edges,$global_msg_count,$status,$avg_time_ms,$bandwidth_gbs" >> "$OUTPUT_CSV"
        
        echo "完成 (耗时: ${avg_time_ms} ms, 带宽: ${bandwidth_gbs} GB/s)"
        
        # 短暂延迟，避免资源竞争
        sleep 2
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

