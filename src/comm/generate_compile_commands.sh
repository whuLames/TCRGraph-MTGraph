#!/bin/bash
# 生成 compile_commands.json 以支持 clangd 代码跳转

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 查找 CUDA 安装路径
CUDA_PATH=""
if [ -d "/usr/local/cuda" ]; then
    CUDA_PATH="/usr/local/cuda"
elif [ -n "$CUDA_HOME" ]; then
    CUDA_PATH="$CUDA_HOME"
elif [ -n "$CUDA_PATH" ]; then
    CUDA_PATH="$CUDA_PATH"
else
    # 尝试通过 nvcc 查找
    NVCC_PATH=$(which nvcc 2>/dev/null || echo "")
    if [ -n "$NVCC_PATH" ]; then
        CUDA_PATH=$(dirname $(dirname "$NVCC_PATH"))
    fi
fi

# 查找 NCCL 包含路径
NCCL_INCLUDE=""
if [ -d "/usr/local/include" ] && [ -f "/usr/local/include/nccl.h" ]; then
    NCCL_INCLUDE="/usr/local/include"
elif [ -d "/usr/include" ] && [ -f "/usr/include/nccl.h" ]; then
    NCCL_INCLUDE="/usr/include"
elif [ -n "$NCCL_HOME" ] && [ -d "$NCCL_HOME/include" ]; then
    NCCL_INCLUDE="$NCCL_HOME/include"
fi

# 项目根目录
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
COMM_DIR="$PROJECT_ROOT/MTGraph/src/comm"

echo "[INFO] 生成 compile_commands.json..."
echo "[INFO] CUDA 路径: ${CUDA_PATH:-未找到}"
echo "[INFO] NCCL 包含路径: ${NCCL_INCLUDE:-未找到}"

# 构建包含路径数组
INCLUDE_DIRS=(
    "$COMM_DIR"
    "$PROJECT_ROOT/MTGraph/src"
)

if [ -n "$CUDA_PATH" ]; then
    INCLUDE_DIRS+=("$CUDA_PATH/include")
fi

if [ -n "$NCCL_INCLUDE" ]; then
    INCLUDE_DIRS+=("$NCCL_INCLUDE")
fi

# 生成 compile_commands.json
cat > "$COMM_DIR/compile_commands.json" <<EOF
[
EOF

FIRST=true
for cu_file in "$COMM_DIR"/*.cu; do
    if [ ! -f "$cu_file" ]; then
        continue
    fi
    
    if [ "$FIRST" = false ]; then
        echo "," >> "$COMM_DIR/compile_commands.json"
    fi
    FIRST=false
    
    REL_PATH=$(realpath --relative-to="$COMM_DIR" "$cu_file")
    
    cat >> "$COMM_DIR/compile_commands.json" <<EOF
  {
    "directory": "$COMM_DIR",
    "command": "nvcc -std=c++17 -x c++ $(printf -- '-I%s ' "${INCLUDE_DIRS[@]}") -c $REL_PATH",
    "file": "$REL_PATH"
  }
EOF
done

cat >> "$COMM_DIR/compile_commands.json" <<EOF
]
EOF

echo "[INFO] compile_commands.json 已生成: $COMM_DIR/compile_commands.json"
echo "[INFO] 请重启 clangd 或重新加载 VS Code/Cursor 窗口以使配置生效"



