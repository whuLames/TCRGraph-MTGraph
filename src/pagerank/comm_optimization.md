# 图计算通信优化：借鉴 DeepEP intra-node 设计

## 背景

当前多 GPU PageRank 的每轮迭代通信采用 NCCL `ncclGroupStart/ncclSend/ncclRecv` 实现
不规则 all-to-all。DeepEP（DeepSeek MoE Expert Parallelism 通信库）在相同 NVLink 硬件上
针对 intra-node all-to-all 做了大量底层优化，本文对比两者模式，分析可借鉴之处。

---

## 一、两者通信模式对比

| 维度 | DeepEP dispatch/combine | 图 PageRank all-to-all |
|------|------------------------|----------------------|
| 通信粒度 | 1 token ≈ 4096 float（~16 KB/消息） | 1 float/顶点（4 B/消息） |
| 路由方式 | 每次前向动态计算（top-k routing） | **静态预计算**（setup 时固定） |
| 消息数量 | 数千 token/iteration | 数百万顶点/iteration |
| 接收端处理 | combine kernel 做加法归约 | 只做 scatter，归约在 segment_sum |
| 底层实现 | 绕过 NCCL，直接 NVLink P2P（CUDA IPC） | NCCL `ncclSend/ncclRecv` |
| 带宽利用率 | 96–99% NVLink 理论峰值 | 受 NCCL 协议开销限制 |
| 通信瓶颈 | 带宽饱和 | 延迟主导（小消息 + 协议握手） |

**关键观察**：图计算的路由是静态的，每轮迭代只有 float 值变化，不需要 DeepEP 每轮重新
计算 layout。这是图计算的天然优势，可以把 DeepEP 的底层通信原语直接套用，而省去
其动态路由的开销。

---

## 二、DeepEP 核心机制概述

### 2.1 绕过 NCCL：直接 NVLink P2P

DeepEP 在 init 阶段通过 `cudaIpcOpenMemHandle` 让各 GPU 拿到彼此 buffer 的直接指针，
此后 sender kernel 直接写入对端 GPU 内存，不经过 NCCL 的协议层：

```cuda
// sender 直接写入 peer GPU 的 buffer
st_na_global(peer_gpu_recv_buf + slot, value);       // non-allocating write
st_release_sys_global(peer_gpu_tail_ptr, new_tail);  // 发布数据就绪信号
```

```cuda
// receiver 自旋等待，然后直接读取
while (ld_acquire_sys_global(peer_tail_ptr) <= cached_head) {}
// ... 处理就绪数据
st_relaxed_sys_global(peer_head_ptr, cached_head);   // 回传消费进度
```

### 2.2 非一致性 / 非分配内存访问

```cpp
// 读：non-coherent + L1::no_allocate，不污染 L1 缓存
__device__ __forceinline__ float ld_nc_global(const float* ptr) {
    float ret;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.f32 %0, [%1];"
        : "=f"(ret) : "l"(ptr));
    return ret;
}

// 写：L1::no_allocate，不把一次性数据塞进 L1
__device__ __forceinline__ void st_na_global(float* ptr, float val) {
    asm volatile(
        "st.global.L1::no_allocate.f32 [%0], %1;"
        :: "l"(ptr), "f"(val));
}
```

### 2.3 acquire/release 内存序

```cpp
// 发布端：保证之前的写对所有 GPU 可见后再更新信号
__device__ __forceinline__ void st_release_sys_global(int* ptr, int val) {
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val));
}

// 消费端：读取信号后保证后续读能看到发布端的写
__device__ __forceinline__ int ld_acquire_sys_global(const int* ptr) {
    int ret;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}
```

### 2.4 Channel-based ring buffer 流控

DeepEP 为每对 `(src_rank, dst_rank)` 维护一个环形缓冲区，通过 `tail/head` 指针实现
producer-consumer 解耦和流量控制，避免 sender 在 receiver 未准备好时溢出。

### 2.5 计算-通信重叠（hook 机制）

```python
# dispatch 后立刻开始本地计算，最后再同步接收
recv_x, handle, event, hook = buffer.dispatch(..., return_recv_hook=True)
compute_local_gemm(local_data)   # 通信进行中同时算本地部分
hook()                            # 在用到 recv_x 之前才等待完成
```

---

## 三、可借鉴的优化方向

### 3.1 绕过 NCCL，改用直接 NVLink P2P 写（收益最大）

**现状**：
```
index_select → d_send_attr → ncclGroupStart/Send/Recv → d_recv_attr → index_scatter
```
每轮迭代包含 NCCL 协议握手、内部缓冲拷贝和 CPU-GPU 往返同步。
对于 6-GPU 非 2 幂次配置，NCCL NVLink ring/tree 路由退化尤为明显（soc-sinaweibo
6-GPU 通信高达 25 ms/iter，而 4/8-GPU 只有 7–8 ms）。

**改造方案**：

**(a) Setup 阶段（一次性）**：
```cpp
// 各 rank 通过 MPI 交换 IPC handle
cudaMalloc(&local_recv_buf, recv_count * sizeof(float));
cudaIpcGetMemHandle(&local_handle, local_recv_buf);
MPI_Allgather(&local_handle, sizeof(local_handle), MPI_BYTE,
              all_handles, sizeof(local_handle), MPI_BYTE, MPI_COMM_WORLD);

// 映射所有 peer 的 recv_buf 指针
for (int r = 0; r < nranks; r++) {
    if (r == rank) { peer_recv_ptrs[r] = local_recv_buf; continue; }
    cudaIpcOpenMemHandle((void**)&peer_recv_ptrs[r],
                         all_handles[r], cudaIpcMemLazyEnablePeerAccess);
}

// 分配 done flag（per-rank 信号）
cudaMalloc(&done_flags, nranks * sizeof(int));
// 同样通过 IPC 共享 done_flags 指针
```

**(b) 每轮迭代，融合 index_select + P2P send 为单 kernel**：
```cuda
// 替换原来的 index_select_kernel + ncclGroupStart
__global__ void p2p_send_kernel(
    const float* __restrict__ vertex_data,
    const int*   __restrict__ send_ids,
    float* __restrict__       peer_recv_buf,  // 对端 GPU 指针（IPC 映射）
    volatile int* __restrict__ peer_done_flag,
    int n, int my_rank)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // non-coherent read：vertex_data 下一步会被 pagerank_update 覆写，
    // 读完即弃，不应占用 L1
    float val = ld_nc_global(vertex_data + send_ids[i]);

    // non-allocating write：数据直接写到对端 GPU，不污染本地 L1/L2
    st_na_global(peer_recv_buf + i, val);

    // 最后一个线程发布 release 信号
    if (i == n - 1)
        st_release_sys_global((int*)peer_done_flag, 1);
}
```

**(c) 接收端（替换 ncclRecv + index_scatter）**：
```cuda
__global__ void p2p_recv_scatter_kernel(
    float* __restrict__        vertex_data,
    const int* __restrict__    recv_ids,
    const float* __restrict__  recv_buf,
    volatile int* __restrict__ done_flag,   // 本 rank 的 done_flag（来自 sender）
    int n)
{
    // 第一个 warp 负责自旋等待
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (ld_acquire_sys_global((const int*)done_flag) == 0) {}
    }
    __syncthreads();  // 保证所有线程看到数据就绪

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        vertex_data[recv_ids[i]] = ld_nc_global(recv_buf + i);
}
```

**预期收益**：
- 消除 NCCL 协议开销（握手、内部缓冲）
- 消灭中间 `d_send_attr` 缓冲及额外拷贝
- 6-GPU NVLink 路由不再受 NCCL ring/tree 拓扑限制
- 预计 soc-sinaweibo 6-GPU 通信从 25 ms → 目标 < 5 ms

---

### 3.2 non-allocating / non-coherent 访问语义（低成本高收益）

**现状**：`index_select_kernel` 和 `index_scatter_kernel` 使用普通 `ld/st`，
通信相关数据会与 `segment_sum` 竞争 L1/L2 缓存容量。

**改造**：在现有 kernel 中替换访问指令：

```cuda
// index_select_kernel：读取 vertex_data 准备发送
// 该数据"读完即发"，不应留在 L1
__global__ void index_select_kernel(
    const float* __restrict__ src,
    const int*   __restrict__ idx,
    float*       __restrict__ dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = ld_nc_global(src + idx[i]);  // 替换 src[idx[i]]
}

// index_scatter_kernel：写入 vertex_data（接收到的远端 PR 值）
// 写入后立刻被 segment_sum 以随机模式读取，
// non-allocating write 避免把 460 MB 的 vertex_data 刷进 L1
__global__ void index_scatter_kernel(
    float*       __restrict__ dst,
    const int*   __restrict__ idx,
    const float* __restrict__ src, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        st_na_global(dst + idx[i], src[i]);    // 替换 dst[idx[i]] = src[i]
}
```

**实现代价**：极低（引入 3–4 个 PTX 内联函数，其余代码不变）。

**预期收益**：对 webbase-2001（vertex_data = 115 M × 4 B = 460 MB，远超 V100 6 MB L2）
等大图，可为 segment_sum 的随机访问保留更多 L2 容量，降低 cache miss 率。

---

### 3.3 acquire/release 内存序替代 cudaStreamSynchronize（消除 CPU 参与）

**现状**：每步操作后调用 `cudaStreamSynchronize(s)`，存在 CPU↔GPU 往返延迟：
```
kernel → sync(CPU等待) → kernel → sync → ...
```

**改造**：将步骤间同步下沉到 GPU 内部，用 acquire/release 内存序替代：

```cuda
// 在一个持久 kernel 中用 acquire/release 代替多次同步
__global__ void pagerank_iter_persistent(..., int num_iters) {
    for (int iter = 0; iter < num_iters; iter++) {
        // step1: index_select（写 send_attr，发布 release）
        ...
        if (is_last_thread)
            st_release_sys_global(select_done, 1);

        // step2: P2P send（等待 select_done，然后写对端，发布 send_done）
        while (ld_acquire_sys_global(select_done) == 0) {}
        ...
        st_release_sys_global(send_done, 1);

        // step3: 接收端 scatter（等待 peer 的 send_done）
        while (ld_acquire_sys_global(peer_send_done) == 0) {}
        ...

        // step4: segment_sum → pagerank_update
        ...
    }
}
```

这样 100 次迭代只有 1 次 CPU↔GPU 同步（最终结果读取），
消除每轮 `cudaStreamSynchronize` 的 CPU 参与延迟。

**注意**：需保证 `st_release_sys_global` 的信号值在每轮迭代前被重置，
且所有 GPU 用统一的全局 barrier（类似 DeepEP 的 `barrier_block` 实现）完成 iteration 边界同步。

---

### 3.4 本地计算与跨 GPU 通信重叠（overlap）

**核心思路**：EBP 分区下，每个 rank 的 CSR 行可分为两类：
- **纯本地行**：`row[v]` 的所有列都是本 rank 的顶点，不依赖远端数据
- **含远端列的行**：至少一列来自其他 rank，需等通信完成

预处理一次，把这两类行分开存储，迭代中可以：

```
iteration:
  ├─ 异步启动 P2P send（无阻塞）
  ├─ segment_sum for 纯本地行（此时远端数据还在传输中）
  ├─ 等待接收完成（done_flag）
  ├─ index_scatter（更新 vertex_data 中的远端条目）
  ├─ segment_sum for 含远端列的行
  └─ pagerank_update
```

**预处理**（setup 阶段，一次性）：
```cpp
// 按行区分本地/远端
vector<int> pure_local_rows, mixed_rows;
for (int i = 0; i < n_local; i++) {
    bool all_local = true;
    for (int e = row_ptr[i]; e < row_ptr[i+1]; e++) {
        if (partition[columns[e]] != rank) { all_local = false; break; }
    }
    if (all_local) pure_local_rows.push_back(i);
    else           mixed_rows.push_back(i);
}
```

**预期收益**：对通信代价较高的数据集（soc-sinaweibo 2-GPU comm=11 ms），
重叠纯本地部分的计算可节省 10–20% 的迭代时间。

---

### 3.5 Channel-based ring buffer（大规模跨分区消息的批量流控）

DeepEP 为每对 `(src_rank, dst_rank)` 维护环形缓冲区，实现 producer-consumer 解耦：

```
Channel Buffer (Ring Buffer, N slots):
┌─────┬─────┬─────┬─────┬──── ...
│ s0  │ s1  │ s2  │ s3  │
└─────┴─────┴─────┴─────┴────
  ↑head                  ↑tail
sender 写 tail，receiver 读 head，通过 tail-head 控制背压
```

**图计算的适用场景**：当跨分区消息量极大（如 soc-sinaweibo 8-GPU 下每对 rank 间
可能有数百万条 float 消息）时，ring buffer 可以：
1. 避免一次性分配超大缓冲（内存峰值降低）
2. Sender 可以分批写入，与 receiver 的处理流水线化
3. 背压机制防止 receiver 来不及处理时 sender 溢出

**实现提示**：slot 数量设为 `recv_count / num_chunks`，chunk 大小设为 128–256 个 float，
与 warp 宽度对齐，保证写入和读取的 coalesced access。

---

## 四、各优化对应当前瓶颈

| 优化项 | 主要解决的瓶颈 | 影响最大的数据集 |
|--------|--------------|----------------|
| 绕过 NCCL（P2P 直写） | NCCL 协议开销；6-GPU NVLink 路由退化 | soc-sinaweibo 6-GPU（comm 25→<5 ms）<br>所有数据集均受益 |
| `ld_nc` / `st_na` 访问 | 通信 kernel 污染 L1，压缩 segment_sum 缓存空间 | webbase-2001（460 MB vertex_data）<br>uk-2005（160 MB） |
| acquire/release 替代 sync | CPU 参与迭代同步的往返延迟（100 iter 累计） | 所有数据集（低成本通用优化） |
| 本地/远端行 overlap | 通信等待期间 GPU 空转 | soc-sinaweibo、soc-twitter（通信>3 ms） |
| Ring buffer 流控 | 大规模消息的内存峰值与背压 | soc-sinaweibo 8-GPU（通信量最大） |

---

## 五、优先级与实现建议

按收益/成本比排序：

| 优先级 | 优化项 | 预期收益 | 实现难度 |
|:------:|--------|---------|:-------:|
| ★★★ | `ld_nc_global` / `st_na_global` 替换 index_select/scatter | L1 污染减少，segment_sum 缓存命中提升 | ★☆☆ 低 |
| ★★★ | acquire/release 替代 `cudaStreamSynchronize` | 消除 100 iter × CPU 同步往返延迟 | ★★☆ 中 |
| ★★★ | 绕过 NCCL，CUDA IPC + 直接 P2P 写 | 消除 NCCL 协议开销；修复 6-GPU NVLink 路由退化 | ★★★ 高 |
| ★★☆ | 本地/远端行预分类 + overlap | 通信期间并行处理本地边，节省 10–20% 迭代时间 | ★★★ 高 |
| ★☆☆ | Channel ring buffer 流控 | 大规模消息内存峰值控制 | ★★★ 高 |

**建议实施顺序**：
1. 先做 `ld_nc` / `st_na`（最低成本，可能即时收益）
2. 再做 acquire/release 同步改造（无需改通信拓扑）
3. 最后做 P2P 直写（重构通信层，需要严格测试）

---

## 六、不适用的 DeepEP 特性

| DeepEP 特性 | 不适用原因 |
|-------------|-----------|
| FP8 量化通信 | PR 值需要 float32 精度；迭代累积下量化误差不可接受 |
| TMA 指令（Tensor Memory Accelerator） | V100（SM70）不支持；TMA 是 Hopper（SM90）专属 |
| `elect.sync` / cluster launch | SM90+ 专属指令 |
| Layout kernel（动态路由计算） | 图拓扑静态，路由在 setup 时一次性计算，无需每轮重算 |
| Combine kernel（接收端归约） | 图计算的聚合在 segment_sum kernel 中，不在通信层 |
| NVSHMEM / IBGDA（inter-node RDMA） | 当前测试为单机 8-GPU intra-node 场景 |

---

## 七、参考

- DeepEP 源码：`/root/Project/DeepEP/csrc/kernels/intranode.cu`
- DeepEP 工具函数：`/root/Project/DeepEP/csrc/kernels/utils.cuh`
- 当前 PageRank 实现：`pagerank_multigpu.cu`
- 基准测试结果：`benchmark_results.md`
