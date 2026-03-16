# V3 通信进一步优化建议

## 前言

本文在 `pagerank_multigpu_v2.cu` 的基础上提出 5 个新的优化方向，与
`comm_optimization.md` 覆盖的 5 项（CUDA IPC P2P 直写、`ld_nc`/`st_na` 访问语义、
acquire/release 内存序、本地/远端行 overlap、Ring buffer 流控）**完全不重叠**。

V2 基准：每轮迭代仅保留 1 次 `cudaStreamSynchronize`，工作流为
```
ev0 → [index_select] → [NCCL] → ev1 → [scatter] → ev2
    → [memset] → [segment_sum] → ev3 → [pagerank_update] → ev4
```
所有内核串行提交在单一 `CommBuffers::stream` 上，CPU 每轮仍需串行提交约 10 次
kernel launch + NCCL API 调用。

---

## 优化 A：CUDA Graph 捕获（消除每轮 CPU launch 开销）

### 问题

V2 每轮迭代中，CPU 需要串行提交约 10 次 kernel launch 和 NCCL API 调用：

```
index_select → ncclGroupStart → ncclSend×G → ncclRecv×G → ncclGroupEnd
→ index_scatter → cudaMemset(d_aggRes) → segment_sum_v5_small
→ segment_sum_v5_large → pagerank_update_kernel
```

对于小图（cit-Patents 在 6-GPU 下 GPU 时间仅 ~1.4 ms/iter），单次 launch overhead
约 2–5 μs，100 轮迭代累积 ~200–500 μs，占比可达 15–35%。

### 方案

第 1 轮用 `cudaStreamBeginCapture` 将整个迭代工作录制为 CUDA Graph，
后续轮次用 `cudaGraphLaunch` 一次性提交。

**新增数据结构**：

```cpp
struct GraphState {
    cudaGraph_t     graph;       // 捕获得到的计算图
    cudaGraphExec_t graph_exec;  // 实例化后的可执行图
    bool            captured;    // 是否已完成捕获
};
```

**捕获流程（伪代码）**：

```cpp
// --- 第 1 轮：正常执行并同时捕获 ---
CHECK_CUDA(cudaStreamBeginCapture(cb.stream, cudaStreamCaptureModeGlobal));

// 正常提交所有内核（与 V2 完全相同）
launch_index_select(...);
launch_nccl_group(...);          // ncclGroupStart/Send/Recv/End
launch_index_scatter(...);
launch_memset_aggRes(...);
launch_segment_sum_v5_small(...);
launch_segment_sum_v5_large(...);
launch_pagerank_update(...);

CHECK_CUDA(cudaStreamEndCapture(cb.stream, &gs.graph));
CHECK_CUDA(cudaGraphInstantiate(&gs.graph_exec, gs.graph,
                                nullptr, nullptr, 0));
gs.captured = true;

// --- 第 2 轮起：一次性提交 ---
if (gs.captured)
    CHECK_CUDA(cudaGraphLaunch(gs.graph_exec, cb.stream));
```

**与现有结构的关系**：
- `CommBuffers`、`PRState`、`SubGraph` 无需修改；
- `GraphState` 作为独立结构在 `main` 中声明，`setup` 阶段初始化为未捕获状态。

**约束与注意事项**：
1. `MPI_Barrier` **不可进入 Graph**（MPI 是 CPU 侧操作），须保留在 `cudaGraphLaunch`
   调用之后；迭代计时仍靠 CUDA Event。
2. NCCL API（`ncclGroupStart` 等）在 capture 模式下会被转化为 Graph 节点，
   需确认 NCCL 版本 ≥ 2.9（支持 Graph 捕获）。
3. 若开启优化 E（增量通信剪枝），每轮 `send_count` 动态变化，Graph 内嵌的
   kernel launch 参数（grid size、NCCL count）无法在 Graph 外修改，
   **优化 A 与优化 E 不可同时使用**；推荐先评估两者收益，选其一实施。

### 难度 / 收益

| | 评级 |
|---|---|
| 实现难度 | ★★☆ |
| 预期收益 | ★★☆ |

- cit-Patents 6-GPU：launch overhead 占比高，预计节省 10–20%。
- webbase-2001 6-GPU：GPU time ~800 ms/iter，launch overhead 可忽略，收益 <1%。

---

## 优化 B：跨迭代双缓冲流水线（隐藏通信延迟）

### 问题

V2 的执行序列在每轮内仍是严格串行：

```
Iter N: [gather + NCCL comm] → [scatter + compute] → sync
Iter N+1: [gather + NCCL comm] → [scatter + compute] → sync
```

GPU 在 NCCL 通信阶段几乎完全空转（NVLink 传输由 NCCL 内部线程驱动，
SM 利用率接近 0）。对 soc-twitter 6-GPU，comm ≈ 8 ms，compute ≈ 9 ms，
理论可重叠节省约 47% 的迭代时间。

### 方案

引入两套 `CommBuffers`（ping/pong）和两个 CUDA stream，让 iter N 的 compute
与 iter N+1 的 gather+NCCL 并发执行。

**新增数据结构**：

```cpp
struct PingPongBuffers {
    CommBuffers buf[2];            // 两套发送/接收缓冲（各含 d_send_id/attr、d_recv_id/attr）
    cudaStream_t stream[2];        // stream[0] 执行奇数轮，stream[1] 执行偶数轮
    cudaEvent_t  comm_done[2];     // comm_done[i]：buf[i] 的 NCCL 传输完成
    cudaEvent_t  compute_done[2];  // compute_done[i]：使用 buf[i] 结果的 compute 完成
};
```

`PRState::d_vertex_data` 为两轮共享，访问顺序由 event 保护。

**执行依赖关系（4 个 event）**：

```
stream[0] (iter N):
  gather(buf[0]) → NCCL(buf[0]) → record comm_done[0]
                                    ↓ (stream[1] wait)
stream[1] (iter N, 依赖 buf[1] comm_done[1]):
  scatter(buf[1]) → segment_sum → pagerank_update → record compute_done[1]
                                                       ↓ (stream[0] wait，确保 d_vertex_data 已更新)
stream[0] (iter N+1):
  等待 compute_done[1] → gather(buf[0]) → NCCL(buf[0]) → record comm_done[0]
```

完整的 event 编排（伪代码）：

```cpp
// 初始化：iter 0 的 buf[0] gather+NCCL 先单独运行一次（填充流水线）
launch_gather_nccl(ppb.buf[0], ppb.stream[0]);
cudaEventRecord(ppb.comm_done[0], ppb.stream[0]);

for (int iter = 1; iter < num_iters; iter++) {
    int cur  = iter & 1;       // 当前 gather 使用的 buffer 槽
    int prev = 1 - cur;        // 当前 compute 消费的 buffer 槽

    // stream[cur]：等待上一轮 compute 完成（d_vertex_data 才能读），再 gather + NCCL
    cudaStreamWaitEvent(ppb.stream[cur], ppb.compute_done[cur], 0);
    launch_gather_nccl(ppb.buf[cur], ppb.stream[cur]);
    cudaEventRecord(ppb.comm_done[cur], ppb.stream[cur]);

    // stream[prev]：等待 comm_done[prev]，再 scatter + compute
    cudaStreamWaitEvent(ppb.stream[prev], ppb.comm_done[prev], 0);
    launch_scatter_compute(ppb.buf[prev], ppb.stream[prev]);
    cudaEventRecord(ppb.compute_done[prev], ppb.stream[prev]);
}

// 排空流水线：最后一次 compute
cudaStreamWaitEvent(ppb.stream[...], ppb.comm_done[...], 0);
launch_scatter_compute(...);
```

**与现有结构的关系**：
- 原 `CommBuffers` 整体复用，`PingPongBuffers` 是对它的组合封装；
- `PRState::d_vertex_data` 不需要双份（两轮共享同一份，event 保护写-读顺序）；
- `SubGraph`、`CommPlan` 完全不变。

**适用场景**：comm/compute 比值接近 1 时，overlap 效率最高。

### 难度 / 收益

| | 评级 |
|---|---|
| 实现难度 | ★★★ |
| 预期收益 | ★★★ |

- soc-twitter 6-GPU（comm ~8 ms, compute ~9 ms）：理论最大节省 ~47%，实际 ~30–40%。
- cit-Patents（comm << compute）：收益 <5%，不推荐。

---

## 优化 C：FP16 通信压缩（减半带宽占用）

### 问题

每个顶点 PR 值以 `float32`（4 B）通过 NCCL 传输。`CommBuffers::send_count` 个
float32 在带宽受限时，通信时间正比于数据量。
soc-sinaweibo 6-GPU 下 send_count 约 600 万，通信量 ~24 MB/rank，通信耗时 ~25 ms/iter。

### 方案

在 gather 后插入 FP32→FP16 压缩 kernel，NCCL 改用 `ncclFloat16`（数据量减半），
scatter 前插入 FP16→FP32 解压缩 kernel。

**新增 CommBuffers 字段**：

```cpp
struct CommBuffers {
    int*    d_send_id;
    int*    d_recv_id;
    float*  d_send_attr;        // 原有：FP32 gather 结果（可复用为中间缓冲）
    float*  d_recv_attr;        // 原有：FP32 scatter 输入
    __half* d_send_attr_fp16;   // 新增：压缩后的 FP16 发送缓冲
    __half* d_recv_attr_fp16;   // 新增：接收的 FP16 缓冲（scatter 前解压）

    size_t       send_count;
    size_t       recv_count;
    cudaStream_t stream;
};
```

**压缩/解压缩 kernel**：

```cuda
// FP32 → FP16 压缩（gather 之后、ncclSend 之前）
__global__ void pack_fp32_to_fp16(
    const float* __restrict__ src,
    __half*      __restrict__ dst,
    float        scale,   // 放大因子，防止 FP16 下溢
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i] * scale);
}

// FP16 → FP32 解压缩（ncclRecv 之后、index_scatter 之前）
__global__ void unpack_fp16_to_fp32(
    const __half* __restrict__ src,
    float*        __restrict__ dst,
    float         inv_scale,  // 对应除以放大因子
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]) * inv_scale;
}
```

可进一步融合为单 kernel，省去中间 `d_send_attr` 写出：

```cuda
// 融合 index_select + FP32→FP16 压缩
__global__ void index_select_pack_fp16(
    const float* __restrict__ vertex_data,
    const int*   __restrict__ send_ids,
    __half*      __restrict__ dst_fp16,
    float scale, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst_fp16[i] = __float2half(vertex_data[send_ids[i]] * scale);
}
```

**精度注意事项**：
- PR 值数量级约 `1/N`（N = 总顶点数），webbase-2001 的 PR 值约 8.6e-9，
  远低于 FP16 最小正规数（6.1e-5），**V100 上必须乘以放大因子**（推荐 ×10000）。
- A100 / H100 推荐改用 `ncclBfloat16`（指数范围同 FP32，无下溢风险，
  只需将 `__half` 替换为 `__nv_bfloat16`，scale 因子可设为 1.0）。
- NCCL 调用改为：
  ```cpp
  ncclSend(cb.d_send_attr_fp16, cb.send_count, ncclFloat16, peer, comm, stream);
  ncclRecv(cb.d_recv_attr_fp16, cb.recv_count, ncclFloat16, peer, comm, stream);
  ```

**与现有结构的关系**：仅 `CommBuffers` 新增两个 FP16 指针；`PRState`、`SubGraph`、
`CommPlan` 完全不变；setup 阶段新增两次 `cudaMalloc`（`send_count * sizeof(__half)`
和 `recv_count * sizeof(__half)`）。

### 难度 / 收益

| | 评级 |
|---|---|
| 实现难度 | ★★☆ |
| 预期收益 | ★★★ |

- soc-sinaweibo 6-GPU：通信量从 ~24 MB → ~12 MB，通信时间理论从 25 ms → ~12.5 ms。
- 所有数据集均受益（通信时间减半），计算时间不变。

---

## 优化 D：send_ids 局部性排序（提升 index_select/scatter 缓存命中率）

### 问题

`index_select_kernel` 对 `PRState::d_vertex_data`（webbase-2001 为 115 M × 4 B = 460 MB）
进行随机访问，远超 V100 L2（6 MB），L2 命中率极低（<5%），每次 gather
都是纯 HBM 随机读。类似地，`index_scatter_kernel` 的写出模式也是 uncoalesced
（`recv_ids` 的目标地址散乱分布）。

当前 `build_comm_plan` 中 `send_ids` / `recv_ids` 的顺序由图拓扑决定，
未经任何局部性优化。

### 方案

在 `build_comm_plan` CPU 阶段（已完成 `send_ids`/`recv_ids` 填充之后）、
设备数据拷贝之前，按 cache-line 对齐粒度对 ID 排序。

**排序粒度**：32 个 float = 128 B = 1 NVLink/HBM cache line。将每个 ID 按
`id / 32` 分桶（同一 cache line 的 ID 归为一组），对每个目标 rank 段内的
`send_ids` 按此 key 排序：

```cpp
// build_comm_plan 末尾（CPU 侧，零运行时开销）
for (int r = 0; r < nranks; r++) {
    // send_ids 段：[send_offsets[r], send_offsets[r] + send_counts[r])
    auto beg = send_ids.begin() + send_offsets[r];
    auto end = beg + send_counts[r];
    std::sort(beg, end, [](int a, int b) {
        return (a >> 5) < (b >> 5);  // 按 cache-line 编号升序
    });
}
```

对 `recv_ids`（决定 scatter 写入位置），同样按 cache-line 排序，
同时生成对应的置换数组 `recv_perm`，使 scatter 前能用 `permute_kernel`
将 NCCL 收到的数据重排至与 `recv_ids` 一致的顺序：

```cpp
// recv_ids 排序 + 记录原始顺序
vector<int> recv_perm(recv_count);
std::iota(recv_perm.begin(), recv_perm.end(), 0);
std::sort(recv_perm.begin(), recv_perm.end(), [&](int a, int b) {
    return (recv_ids[a] >> 5) < (recv_ids[b] >> 5);
});
// 按置换重排 recv_ids
vector<int> recv_ids_sorted(recv_count);
for (int i = 0; i < recv_count; i++)
    recv_ids_sorted[i] = recv_ids[recv_perm[i]];
```

**新增 CommBuffers 字段**：

```cpp
struct CommBuffers {
    int*   d_send_id;
    int*   d_recv_id;
    float* d_send_attr;
    float* d_recv_attr;
    int*   d_recv_perm;     // 新增：recv_ids 排序的逆置换，用于 scatter 前重排

    size_t       send_count;
    size_t       recv_count;
    cudaStream_t stream;
};
```

**迭代中新增 permute_kernel**（在 NCCL recv 后、scatter 前）：

```cuda
// 将 NCCL 接收到的 d_recv_attr（原始顺序）重排为 sorted 顺序
__global__ void permute_kernel(
    const float* __restrict__ src,  // NCCL 接收数据（原始顺序）
    float*       __restrict__ dst,  // 重排后（与 d_recv_id 对应）
    const int*   __restrict__ perm,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[perm[i]];
}
```

**与现有结构的关系**：
- `CommBuffers` 新增 `int* d_recv_perm`（setup 阶段一次性 `cudaMalloc` + `cudaMemcpy`）；
- `build_comm_plan` 函数末尾添加排序逻辑，全为 CPU 侧 `std::sort`，无 GPU 运行时开销；
- 迭代循环新增一次 `permute_kernel` launch（在 `ncclGroupEnd` 之后、`index_scatter` 之前）；
- `PRState`、`SubGraph` 完全不变。

### 难度 / 收益

| | 评级 |
|---|---|
| 实现难度 | ★☆☆ |
| 预期收益 | ★★☆ |

- webbase-2001（vertex_data 460 MB，L2 命中率 <5%）：`index_select` 时间预计降 20–40%；
  `index_scatter` 写入 coalescing 同步改善。
- cit-Patents（vertex_data 14 MB，部分可驻留 L2）：改善不明显（~5%）。
- **推荐首先实施**：实现成本极低（纯 CPU sort + 一个简单 GPU kernel），无需改动通信层。

---

## 优化 E：增量通信剪枝（收敛末期跳过不变顶点）

### 问题

PageRank 收敛后期（通常 iter > 20 后，超过 70% 顶点的 delta < 1e-6），
V2 仍对全量 `CommBuffers::send_count`（可达数百万）执行 NCCL 传输。
以 soc-sinaweibo 6-GPU 为例：100 轮迭代中，后 80 轮的有效传输量
不足全量的 15%，却承担了相同的通信开销。

### 方案

修改 `pagerank_update_kernel`，额外输出每个本地顶点的收敛标志；
gather 前用 **stream compaction** 剔除已收敛顶点，只传输真正变化的值。

**新增 PRState 字段**：

```cpp
struct PRState {
    float* d_vertex_data;
    float* d_pr_local;
    float* d_aggRes;
    float* d_pr_prev;      // 新增：上一轮 PR 值（用于计算 delta）
    int*   d_converged;    // 新增：per-vertex 收敛标志（1=收敛，0=仍在变化）
};
```

**新增 CommBuffers 字段**：

```cpp
struct CommBuffers {
    int*   d_send_id;
    int*   d_recv_id;
    float* d_send_attr;
    float* d_recv_attr;

    // 增量通信新增字段
    int*   d_send_compact_mask;    // per-send-slot 的"是否需要发送"掩码
    int*   d_send_compact_prefix;  // CUB ExclusiveSum 输出（压缩后的偏移量）
    int*   d_send_id_compact;      // 压缩后的 send_ids（只含未收敛顶点）
    float* d_send_attr_compact;    // 压缩后的 send values
    int*   h_actual_send_counts;   // pinned host 内存，G 个 rank 的实际发送量
    int*   h_actual_recv_counts;   // pinned host 内存，G 个 rank 的实际接收量

    size_t       send_count;       // 原始（最大）发送量，不变
    size_t       recv_count;       // 原始（最大）接收量，不变
    cudaStream_t stream;
};
```

**修改后的 `pagerank_update_kernel`**（新增 delta 判断）：

```cuda
__global__ void pagerank_update_kernel(
    float*       __restrict__ pr_local,
    float*       __restrict__ vertex_data,
    float*       __restrict__ pr_prev,      // 新增：用于 delta 判断
    int*         __restrict__ converged,    // 新增：输出收敛标志
    const int*   __restrict__ local_vertices,
    const float* __restrict__ aggRes,
    const int*   __restrict__ out_degrees,
    float teleport, float damping, float threshold,
    int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    float new_pr  = teleport + damping * aggRes[i];
    converged[i]  = (fabsf(new_pr - pr_prev[i]) < threshold) ? 1 : 0;
    pr_prev[i]    = new_pr;
    pr_local[i]   = new_pr;

    int gid = local_vertices[i];
    int deg = out_degrees[i];
    vertex_data[gid] = (deg > 0) ? (new_pr / (float)deg) : 0.0f;
}
```

**gather 前的 stream compaction**（使用 CUB）：

```cpp
// 1. 生成 send_compact_mask：对每个 send_id，查 converged 标志（0=需发送）
launch_build_send_mask(cb.d_send_compact_mask,
                       cb.d_send_id, pr.d_converged,
                       cb.send_count, stream);

// 2. CUB ExclusiveSum → d_send_compact_prefix，同时得到实际 send 总量
size_t temp_storage_bytes = ...;
cub::DeviceScan::ExclusiveSum(d_temp, temp_storage_bytes,
    cb.d_send_compact_mask, cb.d_send_compact_prefix,
    cb.send_count, stream);

// 3. 压缩 send_id 和 values
launch_compact_send(cb.d_send_id_compact, cb.d_send_attr_compact,
                    cb.d_send_id, pr.d_vertex_data,
                    cb.d_send_compact_mask, cb.d_send_compact_prefix,
                    cb.send_count, stream);

// 4. D2H 拷贝实际 count（各 rank 的压缩量）
cudaMemcpyAsync(cb.h_actual_send_counts, d_compact_counts_per_rank,
                G * sizeof(int), cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);  // 此处需 1 次 sync，获取 count 后 MPI_Alltoall

// 5. MPI 交换实际 recv count
MPI_Alltoall(cb.h_actual_send_counts, 1, MPI_INT,
             cb.h_actual_recv_counts, 1, MPI_INT, MPI_COMM_WORLD);

// 6. NCCL 用动态 count 传输（同步传输 compacted IDs + values）
ncclGroupStart();
for (int r = 0; r < G; r++) {
    if (r == rank) continue;
    ncclSend(cb.d_send_attr_compact + send_off_compact[r],
             h_actual_send_counts[r], ncclFloat32, r, comm, stream);
    ncclRecv(cb.d_recv_attr_compact + recv_off_compact[r],
             h_actual_recv_counts[r], ncclFloat32, r, comm, stream);
}
ncclGroupEnd();
```

**warm-up 机制**：前 `WARMUP_ITERS`（建议 20）轮不启用 compaction，
避免早期全量传输阶段的额外 compaction 开销：

```cpp
bool use_compaction = (iter >= WARMUP_ITERS);
if (use_compaction)
    run_compact_gather_nccl(...);
else
    run_full_gather_nccl(...);   // 原 V2 逻辑
```

**与现有结构的关系**：
- `PRState` 新增 `d_pr_prev`、`d_converged`（`n_local` 大小）；
- `CommBuffers` 新增 5 个设备端指针 + 2 个 pinned host 数组；
- `pagerank_update_kernel` 签名新增 3 个参数；
- 需链接 CUB（CUDA 11+ 已内置，无需额外安装）；
- 与优化 A（CUDA Graph）**不可同时使用**（每轮 send_count 变化导致 Graph 参数失效）。

### 难度 / 收益

| | 评级 |
|---|---|
| 实现难度 | ★★★ |
| 预期收益 | ★★★ |

- iter > 20 后通信量降至全量的 ~15%；
- 100 轮迭代中前 20 轮全量、后 80 轮 15%，总通信节省 ~72%；
- soc-sinaweibo 6-GPU：预计总运行时间从 ~2500 ms → ~900 ms（80 轮 × 25 ms × 85% 节省）。

---

## 优先级总表

| 优先级 | 优化 | 收益 | 难度 | 推荐场景 |
|:------:|------|:----:|:----:|---------|
| **P1** | **D** send_ids 排序 | ★★☆ | ★☆☆ | 大图（webbase-2001、soc-sinaweibo），零成本，推荐首先实施 |
| **P1** | **C** FP16 压缩 | ★★★ | ★★☆ | 通信主导场景（soc-sinaweibo 6-GPU），可独立实施 |
| **P2** | **A** CUDA Graph | ★★☆ | ★★☆ | 小图、迭代次数多（cit-Patents）；与 E 互斥 |
| **P2** | **B** 双缓冲流水线 | ★★★ | ★★★ | comm/compute 比接近 1（soc-twitter 6-GPU） |
| **P3** | **E** 增量剪枝 | ★★★ | ★★★ | 迭代轮数 > 50，精确收敛需求；与 A 互斥 |

**兼容性矩阵**：

| | A | B | C | D | E |
|---|:---:|:---:|:---:|:---:|:---:|
| A | — | ✓ | ✓ | ✓ | ✗ |
| B | ✓ | — | ✓ | ✓ | ✓ |
| C | ✓ | ✓ | — | ✓ | ✓ |
| D | ✓ | ✓ | ✓ | — | ✓ |
| E | ✗ | ✓ | ✓ | ✓ | — |

**推荐实施顺序**：
1. **D**（排序优化）：纯 CPU 端改动，30 分钟内可完成，立竿见影。
2. **C**（FP16 压缩）：新增 2 个 kernel + 修改 NCCL type，1–2 天，收益最高。
3. **B**（双缓冲流水线）：重构迭代循环，需 3–5 天仔细测试 event 顺序。
4. **A** 或 **E**（二选一）：根据目标场景决定（小图选 A，大图长迭代选 E）。

---

## 附录：与 comm_optimization.md 的区别

| comm_optimization.md 已覆盖 | 本文（V3）覆盖 |
|---------------------------|--------------|
| CUDA IPC P2P 直写（替换 NCCL） | A：CUDA Graph（减少 CPU launch） |
| `ld_nc` / `st_na` 访问语义 | B：跨迭代双缓冲流水线 |
| acquire/release 内存序 | C：FP16 通信压缩 |
| 本地/远端行 overlap | D：send_ids 局部性排序 |
| Ring buffer 流控 | E：增量通信剪枝 |

两份文档的 10 项优化可以独立实施，也可以组合叠加（参见兼容性矩阵）。
