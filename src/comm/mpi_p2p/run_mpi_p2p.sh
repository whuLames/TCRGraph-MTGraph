#!/bin/bash
# 运行 MPI 图 P2P 通信的示例脚本

# 检查参数
if [ $# -lt 1 ]; then
    echo "Usage: $0 <graph_path> [nranks]"
    echo "Example: $0 /path/to/graph 4"
    exit 1
fi

GRAPH_PATH=$1
NRANKS=${2:-2}  # 默认使用 2 个进程

# 检查可执行文件是否存在
if [ ! -f "./p2p_graph_mpi" ]; then
    echo "Error: p2p_graph_mpi not found. Please compile first:"
    echo "  make"
    exit 1
fi

# 检查图文件是否存在
if [ ! -d "$GRAPH_PATH" ]; then
    echo "Error: Graph path $GRAPH_PATH does not exist"
    exit 1
fi

if [ ! -f "$GRAPH_PATH/csr_vlist.bin" ] || [ ! -f "$GRAPH_PATH/csr_elist.bin" ]; then
    echo "Error: Graph files not found in $GRAPH_PATH"
    echo "Expected files: csr_vlist.bin, csr_elist.bin"
    exit 1
fi

# 运行 MPI 程序
echo "Running MPI P2P communication with $NRANKS processes..."
echo "Graph path: $GRAPH_PATH"
echo ""

mpirun -np $NRANKS --bind-to none ./p2p_graph_mpi "$GRAPH_PATH"

