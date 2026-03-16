# Materialize-then-Reduce：数据读取与归约计算的 Overlap 范式

## 核心矛盾

在 V1 的循环中存在一个隐式的依赖链：

```cuda
while (start < end) {
    reduceRes = min(reduceRes, aggData[columns[start]]);
    start++;
}
```

虽然 `min` 的依赖不影响 load 指令发射，但编译器在循环结构下可能无法充分展开，导致 in-flight memory requests 不够多。更关键的是：`aggData[columns[start]]` 是二级间接访存 — 必须先拿到 `columns[start]` 才能发出 `aggData` 请求，这个**串行依赖链**才是真正的瓶颈。

```
columns[start] ──load──► col_val ──load──► aggData[col_val] ──min──► reduceRes
                  ↑                                                      │
                  └──────────── 下一次迭代 start++ ◄────────────────────────┘
```

每次迭代的两级 load 是串行的：第二级 load 的地址依赖第一级 load 的返回值。硬件虽然支持多个 warp 交替执行来隐藏延迟，但单个线程的 memory pipeline 深度受限。

## 设计范式：Materialize-then-Reduce（两阶段分离）

将 kernel 的工作拆分为两个阶段：

```
┌─────────────────────────────────────────────────────┐
│  Phase 1: Materialize (数据物化)                      │
│  - Block 内所有线程协作 gather aggData[columns[e]]     │
│  - 写入 shared memory                                │
│  - 所有 load 之间无数据依赖 → 最大化 in-flight requests │
├─────────────────────────────────────────────────────┤
│  __syncthreads()                                     │
├─────────────────────────────────────────────────────┤
│  Phase 2: Reduce (归约计算)                           │
│  - 从 shared memory 顺序读取（无随机访问）              │
│  - 低延迟、无 bank conflict                           │
└─────────────────────────────────────────────────────┘
```

### Phase 1: Materialize 的优势

```cuda
// Block 内所有线程协作，无数据依赖
for (int i = tid; i < total_edges_in_block; i += blockDim.x)
    shared_data[i] = aggData[columns[base + i]];
__syncthreads();
```

- 所有 load **之间完全独立**，没有迭代间的数据依赖
- 多个线程同时发射 load → 大量 outstanding memory requests 同时 in-flight
- 硬件可以充分利用内存带宽，达到接近峰值的吞吐

### Phase 2: Reduce 的优势

```cuda
// 从 shared memory 顺序读取，零随机访问
for (int i = my_start; i < my_end; i++)
    reduceRes = min(reduceRes, shared_data[i]);
```

- Shared memory 延迟 ~20-30 cycles（vs 全局内存 ~200-400 cycles）
- 顺序访问，无 bank conflict
- Reduce 计算与全局内存访问完全解耦

## 进阶：双缓冲流水线 (Double-Buffered Pipeline)

当一个 segment 的数据量超过 shared memory 容量时，将 shared memory 分为 Buffer A 和 Buffer B，用双缓冲做 overlap：

```
Buffer A / Buffer B (shared memory, 各占一半)

Prologue:  Materialize batch_0 → Buffer_A
           __syncthreads()

Loop:      for batch_i = 1..N:
             Materialize batch_i → Buffer_B    ← 发射新的随机 load
             Reduce Buffer_A                   ← 同时计算上一批（shared memory 读取）
             __syncthreads()
             swap(A, B)

Epilogue:  Reduce Buffer_A                    ← 处理最后一批
```

### 流水线时间线

```
时间 ──────────────────────────────────────────────►

Batch 0:  [== Materialize A ==]
                                [== Reduce A ==]
Batch 1:                        [== Materialize B ==]
                                                     [== Reduce B ==]
Batch 2:                                             [== Materialize A ==]
                                                                          [== Reduce A ==]
```

> 注意：由于 GPU 的 SIMT 执行模型，同一个 block 内的线程无法真正"同时"做 materialize 和 reduce（需要 `__syncthreads` 分隔）。真正的 overlap 发生在 **SM 级别**：不同 block 处于流水线的不同阶段，SM 在等待某个 block 的 memory 返回时可以切换到另一个 block 执行 reduce。

### Ampere+ 架构优化：cp.async

在 SM >= 8.0 (Ampere) 上，可使用 `cp.async` 实现全局内存到共享内存的异步拷贝：

```cuda
// cp.async 绕过寄存器文件，直接 global → shared
// 但仅支持连续内存拷贝，不支持 gather
// 因此 columns 的连续加载可以用 cp.async，aggData 的 gather 仍需手动
```

对于 gather 场景（如 `aggData[columns[i]]`），`cp.async` 无法直接使用，但可以结合 `cuda::pipeline` 来管理异步操作的同步。

## 与现有版本的对比

| 版本 | 数据读取 | 归约计算 | 问题 |
|------|---------|---------|------|
| V1 | 逐元素 gather（二级串行依赖） | 逐元素 min（与 load 耦合） | in-flight requests 受限 |
| V5 | warp-strided gather（coalesced columns） | warp shuffle reduce | 大段有效，小段浪费 lane |
| **V6 (proposed)** | Block 协作 gather → shared memory | 从 shared memory 顺序 reduce | 两阶段解耦，最大化带宽利用 |

## 预期收益与适用场景

**预期收益**：
- 对高度数节点（度数 >> blockDim.x），materialize 阶段可以让整个 block 的线程同时发射独立 load，显著增加 in-flight requests
- Reduce 阶段完全在 shared memory 完成，延迟降低 10-20x

**适用场景**：
- 高度数节点（社交网络中的超级节点）
- `aggData` 访问具有一定局部性的图（如经过 RCM / Rabbit Order 重排序后的图）

**限制**：
- Shared memory 容量有限（通常 48KB-100KB），每个 block 能物化的数据量受限
- 对于度数极低的节点（< 32），物化的开销（shared memory 写+同步）可能超过直接 gather 的开销
- 最佳实践：结合 V5 的混合策略，小段直接 gather，大段使用 materialize-then-reduce

---

## 学术背景与相关工作

Materialize-then-Reduce 并非全新的思想，而是多个经典优化范式在 graph segmented reduce 场景下的具体实例化。以下梳理其在不同领域的理论渊源和应用。

### 1. Decoupled Access-Execute (DAE) — 访存-计算解耦

这是最直接对应的体系结构概念，**将内存访问和计算分离到独立的流水线/单元中执行**。

**奠基性论文**：

> J. E. Smith, **"Decoupled Access/Execute Computer Architectures"**, *ACM SIGARCH Computer Architecture News*, vol. 10, no. 3, pp. 112–119, 1982. (ISCA 1982)

Smith 提出将处理器分为 Access Processor（负责地址计算和内存访问）和 Execute Processor（负责计算），通过队列通信。本文提出的 "materialize 阶段 = Access, reduce 阶段 = Execute" 正是这个思想在 GPU kernel 层面的体现。

**GPU 上的 DAE 相关研究**：

> N. Vijaykumar, K. Hsieh, G. Pekhimenko, et al., **"Zorua: A Holistic Approach to Resource Virtualization in GPUs"**, *MICRO*, 2016.

> M. Khairy, A. G. Wassal, M. Zahran, **"A Survey of Architectural Approaches for Improving GPGPU Performance, Programmability and Heterogeneity"**, *Journal of Parallel and Distributed Computing*, 2019.

### 2. Software Pipelining — 软件流水线

双缓冲流水线属于经典的 **software pipelining** 技术。

**经典论文**：

> M. Lam, **"Software Pipelining: An Effective Scheduling Technique for VLIW Machines"**, *PLDI*, 1988.

在 GPU 领域的典型应用是 **NVIDIA CUTLASS** 中的 Global → Shared Memory 双缓冲流水线，用于 GEMM 计算：

> A. Kerr, D. Merrill, J. Demouth, J. Tran, **"CUTLASS: Fast Linear Algebra in CUDA C++"**, NVIDIA Technical Blog & GTC talks, 2017–2023.

CUTLASS 的核心 loop 结构与本文提出的范式完全一致：

```
Prologue: async_load(tile_0 → smem_A)
Loop:
    async_load(tile_{k+1} → smem_B)   // prefetch next
    mma(smem_A)                         // compute current
    swap(A, B)
Epilogue: mma(smem_A)
```

### 3. Gather-to-Shared 模式在 SpMV / 图计算中的应用

本文的场景（CSR segmented reduce with indirect access）本质上是 **Sparse Matrix-Vector Multiplication (SpMV)** 的变体，这个领域大量使用类似的 materialize 策略。

**Merge-based SpMV（V4 已参考此思路）**：

> D. Merrill and M. Garland, **"Merge-Based Parallel Sparse Matrix-Vector Multiplication"**, *SC (International Conference for High Performance Computing)*, 2016.

Merrill 的实现中，CTA 先将 rowPtr 加载到 shared memory（materialize CSR 结构），再逐边推进做归约。

**CSR-Adaptive（按 segment 大小选择不同策略，对应 V5 的混合思路）**：

> S. Greathouse and M. Daga, **"Efficient Sparse Matrix-Vector Multiplication on GPUs using the CSR Storage Format"**, *SC*, 2014.

### 4. Async Memory Pipeline (Ampere+)

NVIDIA 从 Ampere 架构开始在硬件层面直接支持这一范式：

> NVIDIA, **"CUDA C++ Programming Guide: Asynchronous Data Copies using cuda::pipeline"**, Chapter 7.27.

> Z. Jia, M. Maggioni, B. Catanzaro, et al., **"Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking"**, 2018. （分析了 async copy 的硬件机制）

`cp.async` 指令实现 Global → Shared Memory 的异步拷贝，绕过寄存器文件，配合 `cuda::pipeline` 实现多级流水线。**FlashAttention** 是这一技术的经典应用：

> T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, **"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"**, *NeurIPS*, 2022.

FlashAttention 的核心就是将 Q、K、V 矩阵分块加载到 SRAM（shared memory），在 SRAM 内完成 attention 计算，避免对 HBM 的反复随机访问 — 与本文提出的 materialize-then-reduce 思路一脉相承。

### 5. 相关工作总结

| 领域 | 名称 | 代表工作 |
|------|------|---------|
| 体系结构 | Decoupled Access-Execute | Smith, ISCA 1982 |
| 编译器 | Software Pipelining | Lam, PLDI 1988 |
| GPU GEMM | Double-buffered Global→Shared | CUTLASS (Merrill/Kerr, NVIDIA) |
| GPU SpMV | Merge-based CSR + shared staging | Merrill & Garland, SC 2016 |
| GPU Attention | IO-aware tiling | FlashAttention, Dao et al., NeurIPS 2022 |
| 硬件支持 | cp.async + cuda::pipeline | NVIDIA Ampere (2020+) |

本文提出的 Materialize-then-Reduce 范式是这些经典工作在 **graph segmented reduce** 场景下的具体实例化，最接近的参考框架是 **Merrill & Garland (SC 2016)** 的 merge-based SpMV 和 **CUTLASS** 的双缓冲流水线。
