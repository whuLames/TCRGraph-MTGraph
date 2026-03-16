# pagerank_multigpu_v2 优化说明

本文档总结 `pagerank_multigpu_v2.cu` 相较于 `pagerank_multigpu.cu`（v1）的优化点，核心改动集中在**每轮迭代的同步策略**上。

---

## 核心优化：消除冗余的 `cudaStreamSynchronize`

### v1 的问题

每轮迭代中有 **3 次**中间 CPU-GPU 同步：

```
index_select_kernel  → cudaStreamSynchronize  ← 阻塞 CPU
ncclGroupEnd         → cudaStreamSynchronize  ← 阻塞 CPU
index_scatter_kernel → cudaStreamSynchronize  ← 阻塞 CPU
```

这些同步使 GPU 工作流水线被 CPU 强制串行化，CPU 每步都要等待 GPU 完成才能提交下一批工作。

### v2 的改动

删除上述 3 次中间同步，所有 GPU 工作（`index_select` → NCCL → `index_scatter` → `segment_sum` → `pagerank_update`）**全部在同一个 CUDA stream 上顺序提交**，由 CUDA stream 的顺序语义保证执行顺序，无需 CPU 介入等待。

**每轮迭代只保留 1 次 `cudaStreamSynchronize`**（在所有工作提交完毕之后），仅用于读取 GPU 事件计时。

---

## 计时体系的改进

| 方面 | v1 | v2 |
|------|----|----|
| 通信时间 | `chrono::high_resolution_clock`（需要 sync 才准确）| CUDA Event（GPU 侧精确计时） |
| 计算时间 | `chrono::high_resolution_clock` | CUDA Event |
| 事件布局 | `ev0/ev1` 仅覆盖 memset 和 segment_sum | 5 个事件覆盖完整流水线，新增 scatter 单独计时 |

v2 的 CUDA Event 布局：

```
ev0 → [gather] → [NCCL] → ev1 → [scatter] → ev2
    → [memset + seg_sum] → ev3 → [PR update] → ev4
```

- `ev0→ev1`：通信（gather + NCCL）
- `ev1→ev2`：scatter 回 vertex_data（新增独立分段）
- `ev2→ev3`：memset + segment_sum
- `ev3→ev4`：pagerank_update

---

## 计时统计方式的改进

| 方面 | v1 | v2 |
|------|----|----|
| 跨 rank reduce | 对 comm/compute/total 均做 `MPI_Reduce(MAX)` | 仅对 wall-clock 做 `MPI_Reduce(MAX)`；comm/compute 直接用 rank 0 的 GPU Event 时间（避免重复统计） |
| 输出粒度 | 3 项（memset、segment_sum、PR update） | 4 项（gather+NCCL、scatter、memset+seg_sum、PR update），更细致 |

---

## 总结

v2 的本质是**将 CPU 的多次阻塞等待合并为一次**，让 GPU 流水线能连续执行，理论上可以减少因 CPU 同步带来的空闲气泡，在通信量较大（NCCL 耗时较长）的场景下效果更明显。其余逻辑（图读取、分区、子图构建、kernel 实现）与 v1 完全相同。
