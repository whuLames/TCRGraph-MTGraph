# MTGraph Graph P2P Communication with torch.distributed

本模块将 MTGraph 的 GPU 间自定义通信功能封装成与 `torch.distributed` 兼容的实现，参考了 DeepEP 的设计模式。

## 设计特点

1. **与 torch.distributed 集成**：使用 `torch.distributed.ProcessGroup` 管理进程组
2. **PyTorch Tensor 支持**：输入输出使用 `torch::Tensor`，与 PyTorch 生态系统无缝集成
3. **异步通信支持**：使用 CUDA streams 进行异步通信
4. **资源管理**：支持显式资源清理，避免析构函数中的潜在问题

## 文件结构

```
torch_p2p/
├── graph_p2p_torch.py          # Python 接口层
├── graph_p2p_torch_distributed.hpp  # C++ 头文件
├── graph_p2p_torch_distributed.cpp  # C++ 实现文件
├── setup.py                    # 编译脚本
├── example_graph_p2p.py        # 使用示例
└── README.md                   # 本文档
```

## 编译

```bash
cd src/comm/torch_p2p
python setup.py build_ext --inplace
```

或者使用 pip 安装：

```bash
pip install -e .
```

## 使用方法

### 基本用法

```python
import torch
import torch.distributed as dist
from graph_p2p_torch import GraphP2PBuffer

# 初始化 torch.distributed
dist.init_process_group(backend="nccl", ...)

# 创建通信缓冲区
group = dist.group.WORLD
buffer = GraphP2PBuffer(group=group, explicitly_destroy=True)

# 从图文件构建通信计划
plan = buffer.build_plan_from_graph("/path/to/graph")

# 准备发送数据
send_data = torch.randn(sum(plan.send_counts[rank]), device="cuda", dtype=torch.float32)

# 执行通信
recv_data, bandwidth_gbps, success = buffer.communicate(
    send_data,
    plan,
    warmup_iters=5,
    measure_iters=50
)

# 清理资源
buffer.destroy()
```

### 完整示例

参见 `example_graph_p2p.py`：

```bash
python example_graph_p2p.py /path/to/graph --world-size 2
```

## API 参考

### GraphP2PBuffer

#### `__init__(group, explicitly_destroy=False)`

初始化通信缓冲区。

- `group`: `torch.distributed.ProcessGroup`，如果为 None 则使用默认进程组
- `explicitly_destroy`: 如果为 True，需要显式调用 `destroy()` 来释放资源

#### `build_plan_from_graph(graph_path)`

从图文件构建通信计划。

- `graph_path`: 图文件路径（包含 `csr_vlist.bin` 和 `csr_elist.bin`）
- 返回: `CommPlan` 对象

#### `communicate(send_data, plan, warmup_iters=5, measure_iters=50, async_finish=False)`

执行 P2P 通信。

- `send_data`: 要发送的数据，形状为 `[num_elements]`，dtype 为 `torch.float32`
- `plan`: 通信计划（由 `build_plan_from_graph` 生成）
- `warmup_iters`: 预热迭代次数
- `measure_iters`: 测量迭代次数
- `async_finish`: 如果为 True，不等待通信完成（异步模式）
- 返回: `(recv_data, bandwidth_gbps, success)` 元组

#### `destroy()`

销毁 C++ 运行时并释放资源。必须在 `explicitly_destroy=True` 时调用。

### CommPlan

通信计划数据结构：

- `send_counts`: `List[List[int]]` - `[src][dst]` 要发送的元素个数
- `send_offsets`: `List[List[int]]` - `[src][dst]` 源缓冲区偏移
- `recv_offsets`: `List[List[int]]` - `[dst][src]` 目标缓冲区偏移
- `recv_totals`: `List[int]` - 每个 rank 需要接收的总元素数

## 与原始实现的对比

### 原始实现 (`p2p_random_all2all.cu`)

- 独立的 CUDA 程序
- 直接使用 NCCL API
- 使用 C++ 标准库容器（`std::vector`）
- 需要手动管理进程和 GPU

### 新实现 (`graph_p2p_torch.py`)

- Python 接口，与 PyTorch 集成
- 使用 `torch.distributed.ProcessGroup` 管理进程组
- 使用 `torch::Tensor` 作为输入输出
- 支持异步通信和资源管理
- 与 DeepEP 的设计模式一致

## 依赖

- PyTorch (>= 1.8.0)
- CUDA (>= 11.0)
- NCCL
- pybind11

## 注意事项

1. 当前实现最多支持 16 个 ranks
2. 仅支持 `float32` 数据类型
3. 需要所有 ranks 都能访问图文件（或使用分布式文件系统）
4. 建议使用 `explicitly_destroy=True` 来避免析构函数中的潜在问题

## 参考

- DeepEP: https://github.com/DeepEP/DeepEP
- PyTorch Distributed: https://pytorch.org/tutorials/intermediate/ddp_tutorial.html

