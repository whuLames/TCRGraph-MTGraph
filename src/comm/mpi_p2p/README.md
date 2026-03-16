# 基于 MPI+NCCL 的图点对点通信实现

本实现将原始的基于 NCCL 的单进程多 GPU 通信改写为基于 MPI+NCCL 的多进程单 GPU 通信，每个进程负责一个 GPU。

## 设计特点

1. **多进程架构**：每个 MPI 进程对应一个 GPU，进程 rank 与 GPU ID 一一对应
2. **MPI 进程管理**：使用 MPI 进行进程启动和管理（类似 `mpirun`）
3. **NCCL 通信**：使用 NCCL 的点对点通信（`ncclSend`/`ncclRecv`）进行 GPU 间数据传输
4. **异步通信**：使用 CUDA streams 进行 GPU 数据传输，与 NCCL 通信配合
5. **图分区**：基于边平衡的图分区算法（EBP），将图划分为多个子图

## 文件结构

```
mpi_p2p/
├── p2p_graph_mpi.cu     # MPI+NCCL 实现的主文件（CUDA 源文件，便于 IDE 跳转/解析）
├── Makefile             # 编译脚本
├── README.md            # 本文档
└── run_mpi_p2p.sh       # 运行脚本
```

## 编译

### 前置要求

- MPI 实现（OpenMPI 或 Intel MPI）
- CUDA Toolkit（>= 11.0）
- NCCL 库（>= 2.0）
- C++17 编译器（g++ >= 7.0 或 clang++ >= 5.0）

### 编译步骤

```bash
cd src/comm/mpi_p2p
make
```

或者手动编译：

```bash
mpic++ -std=c++17 -O3 -I/usr/local/cuda/include \
       -o p2p_graph_mpi p2p_graph_mpi.cu \
       -L/usr/local/cuda/lib64 -lcudart -lmpi
```

## 使用方法

### 基本用法

```bash
# 使用 4 个进程（对应 4 个 GPU）
mpirun -np 4 ./p2p_graph_mpi /path/to/graph
```

### 使用运行脚本

```bash
# 使用默认的 2 个进程
./run_mpi_p2p.sh /path/to/graph

# 指定进程数
./run_mpi_p2p.sh /path/to/graph 4
```

### 指定 GPU 设备

默认情况下，进程 rank i 使用 GPU i。如果需要指定不同的 GPU 映射，可以修改代码中的 `device_id` 设置。

### 完整示例

```bash
# 使用 2 个进程，每个进程使用对应的 GPU
mpirun -np 2 --bind-to none ./p2p_graph_mpi /path/to/graph

# 使用 4 个进程，并设置环境变量
CUDA_VISIBLE_DEVICES=0,1,2,3 mpirun -np 4 ./p2p_graph_mpi /path/to/graph
```

## 输入格式

程序需要图文件路径，该路径下应包含：
- `csr_vlist.bin`：CSR 格式的行指针数组（row_ptr）
- `csr_elist.bin`：CSR 格式的列索引数组（columns）

## 输出

程序会输出：
- 图分区信息
- 每个 rank 需要接收的元素数量
- 通信性能（平均耗时和聚合带宽）
- 数据校验结果

示例输出：
```
使用 4 个进程，每个进程对应一个 GPU
row_ptr: 1001 columns: 5000
num_vertices: 1000 num_edges: 5000
get degrees !
rank 0 needs to receive 1250 elements
rank 1 needs to receive 1250 elements
rank 2 needs to receive 1250 elements
rank 3 needs to receive 1250 elements
图 P2P MPI (nranks=4) 成功, 平均耗时=2.345 ms, 聚合带宽=85.32 GB/s
```

## 与原始实现的对比

### 原始实现 (`p2p_random_all2all.cu`)

- **架构**：单进程多 GPU
- **进程管理**：无（单进程）
- **通信库**：NCCL
- **初始化**：`ncclCommInitAll`
- **通信**：`ncclSend`/`ncclRecv`
- **适用场景**：单节点多 GPU

### MPI+NCCL 实现 (`p2p_graph_mpi.cu`)

- **架构**：多进程单 GPU（每个进程一个 GPU）
- **进程管理**：MPI（`MPI_Init`/`MPI_Finalize`）
- **通信库**：NCCL
- **初始化**：`MPI_Init` + `ncclCommInitRank`
- **通信**：`ncclSend`/`ncclRecv`（通过 NCCL Group API）
- **适用场景**：多节点多 GPU，需要 MPI 进程管理但使用 NCCL 进行高效 GPU 通信

## 性能优化建议

1. **NCCL 自动优化**：NCCL 会自动选择最优的通信路径（NVLink、PCIe、网络等）
2. **调整通信模式**：对于特定拓扑，可以优化通信顺序
3. **重叠计算和通信**：在等待通信完成时执行其他计算任务
4. **使用 NCCL Group API**：批量启动通信操作以提高效率

## 注意事项

1. 确保所有进程都能访问图文件（使用共享文件系统或 NFS）
2. 进程数量必须与可用 GPU 数量匹配
3. 需要安装 NCCL 库，并确保在链接路径中
4. 如果 NCCL 不在标准位置，设置 `NCCL_PATH` 环境变量或修改 Makefile
5. 仅支持 `float32` 数据类型
6. 图分区算法假设图是无向图

## 故障排查

### 常见问题

1. **MPI 初始化失败**
   - 检查 MPI 是否正确安装：`mpirun --version`
   - 检查 MPI 环境变量设置

2. **CUDA 错误**
   - 检查 GPU 是否可用：`nvidia-smi`
   - 检查 CUDA 路径是否正确

3. **NCCL 错误**
   - 检查 NCCL 是否安装：`ldconfig -p | grep nccl`
   - 如果 NCCL 不在标准位置，设置 `NCCL_PATH` 环境变量
   - 检查 NCCL 版本是否兼容

4. **文件读取错误**
   - 确保图文件路径正确
   - 检查文件权限

5. **通信死锁**
   - 确保所有进程都执行相同的通信模式
   - 检查 NCCL 初始化是否正确

## 参考

- MPI 标准：https://www.mpi-forum.org/
- NCCL 文档：https://docs.nvidia.com/deeplearning/nccl/
- CUDA Runtime API：https://docs.nvidia.com/cuda/cuda-runtime-api/
- 原始实现：`../p2p_random_all2all.cu`

