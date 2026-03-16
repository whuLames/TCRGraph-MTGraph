# Customized All2All GPU Communication

这是一个自定义的All2All GPU通信模块，支持任意两个GPU之间的不规则数据传输，并与`torch.distributed`兼容。

## 特性

- **与torch.distributed兼容**: 使用`torch.distributed.ProcessGroup`管理进程组
- **不规则数据传输**: 支持任意两个GPU之间不确定的数据传输模式
- **基于NCCL**: 使用NCCL进行高效的GPU间通信
- **异步通信**: 支持异步通信模式，可以与计算重叠
- **参考DeepEP设计**: 采用与DeepEP类似的封装模式，便于集成和使用

## 编译

```bash
cd customized_p2p
python setup.py install
# 或者使用pip
pip install .
```

## 使用示例

```python
import torch
import torch.distributed as dist
from customized_p2p import All2AllBuffer, All2AllPlan

# 初始化torch.distributed
dist.init_process_group(backend='nccl')

# 创建通信缓冲区
buffer = All2AllBuffer(group=None, explicitly_destroy=True)

# 构建通信计划（send_counts[src][dst]表示从src发送到dst的元素个数）
send_counts = [
    [0, 100, 200],  # rank 0发送: 0个到rank0, 100个到rank1, 200个到rank2
    [150, 0, 50],   # rank 1发送: 150个到rank0, 0个到rank1, 50个到rank2
    [100, 100, 0],  # rank 2发送: 100个到rank0, 100个到rank1, 0个到rank2
]
plan = All2AllBuffer.build_plan_from_send_counts(send_counts)

# 准备发送数据（每个rank准备自己的发送数据）
rank = dist.get_rank()
send_data = torch.randn(sum(send_counts[rank]), dtype=torch.float32, device='cuda')

# 执行all2all通信
recv_data, bandwidth_gbps, success = buffer.all2all(
    send_data, 
    plan,
    warmup_iters=5,
    measure_iters=50,
    async_finish=False
)

print(f"Rank {rank}: 接收了 {recv_data.shape[0]} 个元素, 带宽: {bandwidth_gbps:.2f} GB/s")

# 清理资源
buffer.destroy()
dist.destroy_process_group()
```

## 与torch.distributed的其他通信原语混合使用

该模块设计为与`torch.distributed`的其他通信原语（如`all_reduce`、`all_gather`等）兼容。可以安全地在同一个训练循环中混合使用：

```python
# 使用自定义all2all
recv_data, _, _ = buffer.all2all(send_data, plan)

# 使用torch.distributed的all_reduce
torch.distributed.all_reduce(tensor, group=group)

# 使用自定义all2all
recv_data2, _, _ = buffer.all2all(send_data2, plan2)
```

## 接口说明

### All2AllBuffer

主要的通信缓冲区类。

#### `__init__(group, explicitly_destroy)`
- `group`: `torch.distributed.ProcessGroup`，如果为None则使用默认进程组
- `explicitly_destroy`: 如果为True，需要显式调用`destroy()`来释放资源

#### `all2all(send_data, plan, warmup_iters, measure_iters, async_finish)`
执行All2All通信。
- `send_data`: 要发送的数据（一维torch.Tensor，dtype=float32）
- `plan`: 通信计划（`All2AllPlan`对象）
- `warmup_iters`: 预热迭代次数（默认5）
- `measure_iters`: 测量迭代次数（默认50）
- `async_finish`: 是否异步完成（默认False）

返回: `(recv_data, bandwidth_gbps, success)`

#### `get_comm_stream()`
获取通信流，用于与其他CUDA操作同步。

#### `build_plan_from_send_counts(send_counts)`
静态方法，从发送计数构建通信计划。

### All2AllPlan

通信计划结构，包含：
- `send_counts`: `send_counts[src][dst]` - 从src发送到dst的元素个数
- `send_offsets`: `send_offsets[src][dst]` - 发送数据在缓冲区中的偏移
- `recv_offsets`: `recv_offsets[dst][src]` - 接收数据在缓冲区中的偏移
- `recv_totals`: `recv_totals[dst]` - 每个rank需要接收的总元素数

## 实现细节

- 使用NCCL进行GPU间通信
- 每个rank使用独立的CUDA流进行通信
- 支持与`torch.distributed`的其他操作混合使用
- 参考DeepEP的设计模式，使用`all_gather_object`同步设备ID和IPC句柄

## 注意事项

- 当前实现仅支持`float32`数据类型
- 最多支持256个ranks
- 确保在使用前已正确初始化`torch.distributed`
- 建议使用`explicitly_destroy=True`并在使用完毕后显式调用`destroy()`

