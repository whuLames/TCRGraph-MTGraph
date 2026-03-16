# 快速开始指南

## 编译步骤

### 1. 进入目录
```bash
cd /root/Project/MTGraph/src/comm/mpi_p2p
```

### 2. 编译程序
```bash
make
```

如果编译成功，会生成可执行文件 `p2p_graph_mpi`。

## IDE 代码跳转/补全（clangd/Cursor）

在本目录执行一次：

```bash
make compdb
```

会生成 `compile_commands.json`，Cursor/clangd 读到后即可对 `p2p_graph_mpi.cu` 内的 CUDA/MPI/NCCL 代码实现稳定的“跳转到定义/查找引用/补全”。

### 3. 清理编译文件（可选）
```bash
make clean
```

## 运行步骤

### 方法一：使用运行脚本（推荐）

```bash
# 给脚本添加执行权限（首次运行需要）
chmod +x run_mpi_p2p.sh

# 使用默认 2 个进程运行
./run_mpi_p2p.sh /path/to/graph

# 指定进程数（例如 4 个进程）
./run_mpi_p2p.sh /path/to/graph 4
```

### 方法二：直接使用 mpirun

```bash
# 使用 2 个进程
mpirun -np 2 ./p2p_graph_mpi /path/to/graph

# 使用 4 个进程
mpirun -np 4 ./p2p_graph_mpi /path/to/graph

# 指定 GPU（通过环境变量）
CUDA_VISIBLE_DEVICES=0,1,2,3 mpirun -np 4 ./p2p_graph_mpi /path/to/graph
```

## 图文件格式要求

图文件路径必须包含以下两个文件：
- `csr_vlist.bin` - CSR 格式的行指针数组
- `csr_elist.bin` - CSR 格式的列索引数组

## 示例

假设图文件在 `/data/graphs/mygraph/` 目录下：

```bash
# 编译
make

# 运行（使用 2 个进程）
./run_mpi_p2p.sh /data/graphs/mygraph 2

# 或者直接使用 mpirun
mpirun -np 2 ./p2p_graph_mpi /data/graphs/mygraph
```

## 常见问题

### 1. 编译错误：找不到 mpi.h
- 确保已安装 MPI（OpenMPI 或 Intel MPI）
- 检查 `mpic++` 是否在 PATH 中：`which mpic++`
- 如果使用系统包管理器安装，可能需要：`sudo apt-get install libopenmpi-dev` (Ubuntu/Debian)

### 2. 编译错误：找不到 CUDA
- 检查 CUDA 是否安装：`nvcc --version`
- 如果 CUDA 不在 `/usr/local/cuda`，设置环境变量：
  ```bash
  export CUDA_PATH=/path/to/cuda
  make
  ```

### 3. 运行时错误：找不到 GPU
- 检查 GPU 数量：`nvidia-smi`
- 确保进程数不超过可用 GPU 数
- 使用 `CUDA_VISIBLE_DEVICES` 指定可见的 GPU

### 4. 运行时错误：找不到图文件
- 确保图文件路径正确
- 检查文件权限：`ls -l /path/to/graph/`


