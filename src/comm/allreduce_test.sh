#!/bin/bash

# AllReduce 性能测试脚本
# 统计不同 rank 数目和数据量下的执行时间，结果写入 CSV 文件

set -e  # 遇到错误立即退出

# 脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 可执行文件名
EXEC_NAME="allreduce_test"
EXEC_PATH="./${EXEC_NAME}"
SOURCE_FILE="allreduce.cu"
OUTPUT_CSV="allreduce_results_append.csv"

# 检查并编译源文件
if [ ! -f "$EXEC_PATH" ] || [ "$SOURCE_FILE" -nt "$EXEC_PATH" ]; then
    echo "[INFO] 编译 ${SOURCE_FILE}..."
    nvcc -O3 -std=c++17 -lnccl -lcudart "$SOURCE_FILE" -o "$EXEC_PATH" || {
        echo "[ERROR] 编译失败，请检查 NCCL 和 CUDA 环境"
        exit 1
    }
    echo "[INFO] 编译完成"
fi

# 检查可执行文件是否存在
if [ ! -f "$EXEC_PATH" ]; then
    echo "[ERROR] 可执行文件 ${EXEC_PATH} 不存在"
    exit 1
fi

# 检查可用 GPU 数量
GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
echo "[INFO] 检测到 ${GPU_COUNT} 个 GPU"

# 定义测试参数
# Rank 数目（不能超过可用 GPU 数量）
RANKS=(2 3 4 5 6 7 8)

# # 如果 GPU 数量 >= 8，添加 8
# if [ "$GPU_COUNT" -ge 8 ]; then
#     RANKS+=(8)
# fi

# 数据量（元素个数，以 2 的幂次表示）
# DATA_SIZES=(
#     $((1 << 18))   # 256K
#     $((1 << 20))   # 1M
#     $((1 << 22))   # 4M
#     $((1 << 24))   # 16M
#     $((1 << 26))   # 64M
# )


DATA_SIZES=(3774769 21297772 58655849 39459925 118142155)

# 创建 CSV 文件并写入表头
echo "rank数目,数据量,计算时间(ms)" > "$OUTPUT_CSV"

echo "[INFO] 开始测试..."
echo "[INFO] Rank 数目: ${RANKS[@]}"
echo "[INFO] 数据量: ${DATA_SIZES[@]}"
echo ""

# 遍历所有 rank 数目和数据量组合
total_tests=$((${#RANKS[@]} * ${#DATA_SIZES[@]}))
current_test=0

for num_ranks in "${RANKS[@]}"; do
    # 检查 rank 数目是否超过可用 GPU
    if [ "$num_ranks" -gt "$GPU_COUNT" ]; then
        echo "[WARN] 跳过 rank=${num_ranks}（超过可用 GPU 数量 ${GPU_COUNT}）"
        continue
    fi

    for N in "${DATA_SIZES[@]}"; do
        current_test=$((current_test + 1))
        echo "[测试 ${current_test}/${total_tests}] rank=${num_ranks}, N=${N}"

        # 运行测试并捕获输出
        output=$("$EXEC_PATH" "$num_ranks" "$N" 2>&1)
        
        # 检查执行是否成功
        if [ $? -ne 0 ]; then
            echo "[ERROR] 测试失败: rank=${num_ranks}, N=${N}"
            echo "输出: $output"
            continue
        fi

        # 解析输出：格式为 "Allreduce with %d GPUs, N=%d: %.3f ms\n"
        # 提取时间：匹配冒号后的数字（可能包含小数点），直到 "ms" 之前
        time_ms=$(echo "$output" | grep "Allreduce with" | sed -n 's/.*: \([0-9.]*\) ms.*/\1/p' | head -n 1)
        
        if [ -z "$time_ms" ]; then
            echo "[WARN] 无法解析输出: $output"
            continue
        fi

        # 写入 CSV（使用逗号分隔）
        echo "${num_ranks},${N},${time_ms}" >> "$OUTPUT_CSV"
        echo "  -> 耗时: ${time_ms} ms"
    done
    echo ""
done

echo "[INFO] 测试完成！结果已保存到: ${OUTPUT_CSV}"
echo ""
echo "CSV 文件内容预览:"
head -n 10 "$OUTPUT_CSV" | column -t -s',' || cat "$OUTPUT_CSV"

