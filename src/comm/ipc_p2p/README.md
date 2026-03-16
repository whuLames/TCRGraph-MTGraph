# 基于 MPI + CUDA IPC 的图点对点通信实现

在 `mpi_p2p` 的通信逻辑基础上，将点对点的 NCCL 原语替换为 CUDA IPC：每个进程对应一张 GPU，通过 MPI 交换 IPC 句柄，在同一节点内直接写入对端 GPU 的接收缓冲区。

## 设计特点

1. **多进程架构**：每个 MPI 进程对应一个 GPU，rank 与 GPU ID 一一对应
2. **MPI 进程管理**：使用 MPI 进行进程启动和管理（`mpirun`）
3. **CUDA IPC 通信**：`cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle` 共享接收缓冲区，`cudaMemcpyAsync` 直接写入对端
4. **异步通信**：CUDA streams 管理拷贝与计算
5. **图分区**：边平衡分区（EBP），保持与 `mpi_p2p` 一致的逻辑

## 文件结构

```
ipc_p2p/
├── p2p_graph_ipc.cu   # MPI + CUDA IPC 主实现
├── utils.cu           # 计算相关的 CUDA kernel
├── Makefile           # 编译脚本
└── README.md
```

## 编译

### 前置要求

- MPI 实现（OpenMPI 或 Intel MPI）
- CUDA Toolkit（>= 11.0），同节点 GPU 需支持 P2P 访问
- C++17 编译器（g++ >= 7.0 或 clang++ >= 5.0）

### 编译步骤

```bash
cd src/comm/ipc_p2p
make
```

或手动编译：

```bash
mpic++ -std=c++17 -O3 -I/usr/local/cuda/include \
       -o p2p_graph_ipc p2p_graph_ipc.cu utils.cu \
       -L/usr/local/cuda/lib64 -lcudart -lmpi
```

## 使用方法

```bash
# 使用 4 个进程（对应 4 张 GPU）
mpirun -np 4 ./p2p_graph_ipc /path/to/graph

# 指定所有进程使用同一块 GPU（例如 GPU 0）
mpirun -np 4 ./p2p_graph_ipc /path/to/graph 0
```

默认情况下，rank i 使用 GPU i。`device_id` 可选参数可强制所有进程使用同一设备。

## 其他说明

- 输入图格式与 `mpi_p2p` 相同：`csr_vlist.bin`（row_ptr）、`csr_elist.bin`（columns）
- 通信逻辑与原实现一致，仅替换为 CUDA IPC + `cudaMemcpyAsync`
- 适用场景：同一节点多 GPU 的进程间通信（需要 GPU 间 P2P 可达）

## 参考

- MPI 标准：https://www.mpi-forum.org/
- CUDA Runtime API：https://docs.nvidia.com/cuda/cuda-runtime-api/
- 原始实现：`../p2p_random_all2all.cu`

