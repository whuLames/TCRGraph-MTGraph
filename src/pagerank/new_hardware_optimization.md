# 新型 GPU 硬件对图计算的优化借鉴

## 硬件规格对比

| 指标 | V100 SXM2 (SM70) | A100 SXM4 (SM80) | H100 SXM5 (SM90) |
|------|:----------------:|:----------------:|:----------------:|
| L2 缓存容量 | **6 MB** | **40 MB** (6.7×) | **50 MB** (8.3×) |
| HBM 带宽 | 900 GB/s | 2,000 GB/s (2.2×) | 3,350 GB/s (3.7×) |
| NVLink 带宽（双向） | 300 GB/s | 600 GB/s (2×) | 900 GB/s (3×) |
| FP32 算力 | 15.7 TFLOPS | 19.5 TFLOPS | 60 TFLOPS |
| SRAM/SM | 128 KB | 164 KB | 228 KB |
| 新内存指令 | — | `cp.async`（SM80） | TMA、`cp.async.bulk` |
| 新同步原语 | — | — | `mbarrier`、`elect.sync` |
| 线程块集群 | — | — | Thread Block Cluster |

图计算的核心瓶颈是**随机内存访问**（segment_sum 对 vertex_data 的随机读）和**不规则通信**，
而不是算力。上表三项最关键的硬件提升对图计算直接有效：**L2 容量**、**HBM 带宽**、**NVLink 带宽**。

---

## 一、A100（SM80）新特性及图计算应用

### 1.1 L2 缓存扩大：6 MB → 40 MB（最高收益特性）

**机制**：图计算中 segment_sum kernel 对 `vertex_data[columns[e]]` 的访问模式是
随机的（neighbor 的全局 ID 决定访存地址）。对于幂律图，高度节点被大量边引用，
其 PR 值在 `vertex_data` 中被频繁读取——这正是 L2 cache 能发挥作用的模式。

**V100 vs A100 缓存命中率分析**：

| 数据集 | vertex_data 大小 | V100 L2(6MB) 覆盖率 | A100 L2(40MB) 覆盖率 |
|--------|----------------:|:------------------:|:-------------------:|
| cit-Patents | 3.8M × 4B = 14 MB | 43% | 100% ✓ |
| soc-twitter | 21.3M × 4B = 85 MB | 7% | 47% |
| uk-2005 | 39.5M × 4B = 158 MB | 4% | 25% |
| soc-sinaweibo | 58.7M × 4B = 235 MB | 2.5% | 17% |
| webbase-2001 | 115.6M × 4B = 462 MB | 1.3% | 8.7% |

cit-Patents 在 A100 上可以**完全装入 L2**，segment_sum 变为纯 L2 命中，
大图也因幂律分布使热节点受益（前 17% 的高度节点承担 ~80% 的边访问）。

**预期加速**（segment_sum）：
- cit-Patents：2–4×（从 HBM 随机访问变为 L2 命中）
- soc-twitter / uk-2005：1.5–2.5×（部分热节点常驻）
- soc-sinaweibo / webbase-2001：1.2–1.5×（仍受限于 HBM，但热节点改善）

---

### 1.2 L2 Cache Residency Control（A100 独有）

A100 引入 `cudaAccessProperty` API，允许把指定内存区域**钉在 L2** 中不被驱逐：

```cpp
// ── setup 阶段：把 vertex_data 的"热区"固定在 L2 ──────────────────────────
void pin_hot_vertices_in_l2(float* vertex_data, size_t n_verts,
                             cudaStream_t stream)
{
    // A100 L2 = 40 MB，为 segment_sum 预留 32 MB，留 8 MB 给其他
    size_t l2_budget = 32 * 1024 * 1024;
    size_t pin_bytes  = min(n_verts * sizeof(float), l2_budget);

    // 对幂律图按出度降序排列，把高度节点放在 vertex_data 开头，
    // 然后把 [0, pin_bytes) 这段固定在 L2
    cudaStreamAttrValue attr;
    attr.accessPolicyWindow.base_ptr  = vertex_data;
    attr.accessPolicyWindow.num_bytes = pin_bytes;
    attr.accessPolicyWindow.hitRatio  = 1.0f;   // 命中时一定保留
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;  // 不驱逐
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;   // miss 时正常替换
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

// ── 迭代结束后（可选）：释放固定区域 ──────────────────────────────────────
void unpin_l2(cudaStream_t stream) {
    cudaStreamAttrValue attr;
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    cudaCtxResetPersistingL2Cache();
}
```

**与图计算的结合**：
- 按出度降序重排 `vertex_data` 中的节点条目（出度高的节点最多被读取，放在数组前端）
- 将前 32 MB（约 8M 个 float）固定在 L2
- 对 soc-sinaweibo（58.7M 节点），前 8M 高度节点约覆盖 85% 的边访问
- segment_sum 中对这些节点的访问从 HBM 随机访问变为 L2 命中

---

### 1.3 L2 Cache Hints：L1::no_allocate + L2::256B

A100 的 PTX 支持更精细的缓存策略修饰符（V100 支持有限，A100 可靠）：

```cpp
// ── 用于 index_select / index_scatter 的 L1 旁路访问 ─────────────────────

// 读取 vertex_data 准备发送：只用一次，不应占 L1
__device__ __forceinline__ float ld_nc_l1bypass(const float* ptr) {
    float ret;
    // L1::no_allocate：不在 L1 分配，L2::256B：一次取 256B 缓存行
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.f32 %0, [%1];"
        : "=f"(ret) : "l"(ptr));
    return ret;
}

// 写入接收到的远端数据：写后立刻被 segment_sum 读，不应污染 L1
__device__ __forceinline__ void st_na_l1bypass(float* ptr, float val) {
    asm volatile(
        "st.global.L1::no_allocate.f32 [%0], %1;"
        :: "l"(ptr), "f"(val));
}
```

`L2::256B` 修饰符的含义：在 L2 分配 256 字节粒度的缓存行（而非默认 128B），
对于稀疏随机访问可以减少 L2 标签压力，更有效地利用 L2 容量。

**在 segment_sum V5 large kernel 中的进一步应用**：
```cuda
// 原来：aggData[columns[e]]（普通读）
// 改为：ld_nc_l1bypass(aggData + columns[e])
// 理由：vertex_data（aggData）已通过 L2 residency control 固定，
//       不需要 L1 缓存进一步缓存；L1 空间留给 rowPtr/columns 的顺序访问
for (int e = warp_base + lane_id; e < warp_end; e += 32)
    sum += ld_nc_l1bypass(aggData + columns[e]);
```

---

### 1.4 cp.async：全局内存→共享内存的异步预取（SM80+）

A100 引入 `cp.async` 指令，允许在 GPU 执行其他计算的同时异步从全局内存加载数据到共享内存，
**彻底隐藏全局内存延迟**。

**在 segment_sum 中的应用——CSR 边列表预取**：

```cuda
#include <cuda/pipeline>

// ── V5 large kernel 的双缓冲异步版本 ─────────────────────────────────────
template <int CHUNK = 128>
__global__ void segment_sum_v5_large_async(
    const int*   __restrict__ rowPtr,
    const int*   __restrict__ columns,
    const float* __restrict__ vertex_data,
    float*       __restrict__ aggRes,
    const int*   __restrict__ warpMap,
    const int*   __restrict__ warpStart,
    int numWarp, int edgesPerWarp)
{
    __shared__ int  smem_cols[2][CHUNK];   // 双缓冲：当前处理 + 预取下一块
    __shared__ float smem_vals[2][CHUNK];  // 对应的 vertex_data 值

    int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (warp_id >= numWarp) return;

    int node    = warpMap[warp_id];
    int seg_start = rowPtr[node];
    int seg_end   = rowPtr[node + 1];
    int warp_off  = warp_id - warpStart[node];
    int base      = seg_start + warp_off * edgesPerWarp;
    int end       = min(base + edgesPerWarp, seg_end);

    cuda::pipeline<cuda::thread_scope_block> pipe = cuda::make_pipeline();
    float sum = 0.0f;
    int buf = 0;

    // ① 预取第一块 columns
    int fetch_base = base;
    int fetch_n    = min(CHUNK, end - fetch_base);
    if (fetch_n > 0) {
        pipe.producer_acquire();
        if (lane_id < fetch_n)
            cuda::memcpy_async(smem_cols[buf] + lane_id,
                               columns + fetch_base + lane_id,
                               sizeof(int), pipe);
        pipe.producer_commit();
    }

    for (int chunk_base = base; chunk_base < end; chunk_base += CHUNK) {
        int cur_buf  = buf;
        int next_buf = 1 - buf;

        // ② 等待当前块 columns 就绪
        pipe.consumer_wait();

        // ③ 根据 columns 预取 vertex_data（随机访问）
        int cur_n = min(CHUNK, end - chunk_base);
        if (lane_id < cur_n)
            cuda::memcpy_async(smem_vals[cur_buf] + lane_id,
                               vertex_data + smem_cols[cur_buf][lane_id],
                               sizeof(float), pipe);
        pipe.producer_commit();

        // ④ 预取下一块 columns（与步骤③重叠）
        int next_base = chunk_base + CHUNK;
        int next_n    = min(CHUNK, end - next_base);
        if (next_n > 0 && lane_id < next_n) {
            pipe.producer_acquire();
            cuda::memcpy_async(smem_cols[next_buf] + lane_id,
                               columns + next_base + lane_id,
                               sizeof(int), pipe);
            pipe.producer_commit();
        }

        // ⑤ 等待 vertex_data 就绪，累加
        pipe.consumer_wait();
        pipe.consumer_release();

        if (lane_id < cur_n)
            sum += smem_vals[cur_buf][lane_id];

        buf = next_buf;
        __syncwarp();
    }

    // warp-shuffle reduce
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane_id == 0)
        atomicAdd(&aggRes[node], sum);
}
```

**双缓冲机制**：
- `smem_cols[0/1]`：交替存储当前和下一块的 column 索引
- `smem_vals[0/1]`：交替存储对应的 vertex_data 值
- 异步加载 columns 和 vertex_data 的延迟被计算步骤覆盖

**预期收益**：vertex_data 随机访问延迟（HBM ~300 ns）被 cp.async 流水线隐藏，
理论上可将 segment_sum 的有效带宽利用率从 ~60% 提升到 ~90%。

---

## 二、H100（SM90）新特性及图计算应用

### 2.1 TMA（Tensor Memory Accelerator）：硬件管理的批量异步拷贝

TMA 是 H100 专属的硬件单元，用专用指令替代软件管理的 `cp.async` 循环，
**一条指令触发整块内存的异步传输**，大幅减少寄存器压力和指令 overhead。

**DeepEP 实现（来自 `utils.cuh`）**：
```cuda
// TMA：全局内存 → 共享内存（配合 mbarrier 同步）
__device__ __forceinline__ void tma_load_1d(
    const void* smem_ptr, const void* gmem_ptr,
    uint64_t* mbar_ptr, int num_bytes, bool evict_first = true)
{
    auto smem_int = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    auto mbar_int = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_ptr));
    auto cache_hint = evict_first ? kEvictFirst : kEvictNormal;
    asm volatile(
        "cp.async.bulk.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1], %2, [%3], %4;\n"
        ::"r"(smem_int), "l"(gmem_ptr),
          "r"(num_bytes), "r"(mbar_int), "l"(cache_hint));
}

// TMA：共享内存 → 全局内存（管道化写回）
__device__ __forceinline__ void tma_store_1d(
    const void* smem_ptr, const void* gmem_ptr,
    int num_bytes, bool evict_first = true)
{
    auto smem_int = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    auto cache_hint = evict_first ? kEvictFirst : kEvictNormal;
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint"
        " [%0], [%1], %2, %3;\n"
        ::"l"(gmem_ptr), "r"(smem_int),
          "r"(num_bytes), "l"(cache_hint));
    asm volatile("cp.async.bulk.commit_group;");
}
```

**在图计算 segment_sum 中的应用**：

TMA 允许用一条指令把整个 CSR 行（一个节点的所有边）的 columns 数组批量加载到共享内存，
由硬件自主执行，计算 warp 无需参与搬运：

```cuda
// ── 使用 TMA 的 segment_sum（H100 专属）──────────────────────────────────
__global__ void segment_sum_tma(
    const int*   rowPtr,   const int*   columns,
    const float* vertex_data, float*   aggRes,
    const int*   nodeList, int numNodes)
{
    extern __shared__ __align__(1024) uint8_t smem[];

    // 每个 warp 独立的 TMA 缓冲区 + mbarrier
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x & 31;
    auto warp_smem = smem + warp_id * (MAX_DEG * sizeof(int) + sizeof(uint64_t));
    auto col_buf   = reinterpret_cast<int*>(warp_smem);
    auto mbar      = reinterpret_cast<uint64_t*>(warp_smem + MAX_DEG * sizeof(int));

    int node = nodeList[blockIdx.x * (blockDim.x / 32) + warp_id];
    int start = rowPtr[node], end = rowPtr[node + 1];
    int deg = end - start;

    // ① 一条 TMA 指令加载整个 columns 段到共享内存
    if (lane_id == 0) {
        mbarrier_init(mbar, 1);
        fence_barrier_init();
        tma_load_1d(col_buf, columns + start, mbar, deg * sizeof(int));
        mbarrier_arrive_and_expect_tx(mbar, deg * sizeof(int));
    }
    __syncwarp();

    // ② 等待 TMA 完成的同时，可以做其他准备工作（例如查询元数据）
    mbarrier_wait(mbar, /*phase=*/0);  // 等 TMA 完成

    // ③ columns 已在 smem，并行读取 vertex_data（仍是随机 HBM 访问，但 columns 已在 smem）
    float sum = 0.0f;
    for (int e = lane_id; e < deg; e += 32)
        sum += vertex_data[col_buf[e]];

    // warp-shuffle reduce + atomicAdd
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane_id == 0)
        atomicAdd(&aggRes[node], sum);
}
```

**与 cp.async 对比**：
| 指标 | cp.async（A100） | TMA（H100） |
|------|:---------------:|:-----------:|
| 触发方式 | 每个元素一条指令 | 整块一条指令 |
| 寄存器消耗 | 中（需要指针寄存器） | 极低（硬件管理） |
| 同步原语 | `__syncthreads` / pipeline | `mbarrier`（更细粒度） |
| 最大传输 | 16 B/指令 | 整个 segment（无限制） |
| 支持集群共享内存 | 否 | 是（shared::cluster） |

---

### 2.2 mbarrier：细粒度生产者-消费者同步

`mbarrier` 是 H100 引入的 128 位共享内存对象，支持**事务计数型同步**，
比 `__syncthreads` 更灵活，可以在 warp 级实现精确的 producer-consumer pipeline。

**DeepEP 的 mbarrier 完整用法**：
```cuda
// ── 生产者：TMA 加载 + 到达通知 ───────────────────────────────────────────
if (elect_one_sync()) {
    mbarrier_init(tma_mbarrier, 1);     // 初始化：期待 1 个生产者到达
    fence_barrier_init();               // 集群级 fence
    tma_load_1d(smem_buf, gmem_src, tma_mbarrier, num_bytes);
    mbarrier_arrive_and_expect_tx(tma_mbarrier, num_bytes); // 通知预期字节数
}

// ── 消费者：等待 TMA 完成 ────────────────────────────────────────────────
uint32_t phase = 0;
mbarrier_wait(tma_mbarrier, phase);  // 自旋直到 TMA 完成，然后 phase ^= 1

// ── PTX 实现（来自 utils.cuh:358-378）───────────────────────────────────
__device__ __forceinline__ void mbarrier_wait(uint64_t* mbar_ptr, uint32_t& phase) {
    auto mbar_int = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_ptr));
    asm volatile(
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
        "@P1 bra DONE;\n"
        "bra LAB_WAIT;\n"
        "DONE:\n"
        :: "r"(mbar_int), "r"(phase), "r"(0x989680));  // 10M cycle 超时
    phase ^= 1;   // 翻转奇偶位，供下一轮使用（无需重新 init）
}
```

**在图计算中的应用**：将通信的 P2P send/recv 同步从 `volatile` 轮询替换为 mbarrier：

```cuda
// ── 用 mbarrier 替代 done_flag 自旋 ─────────────────────────────────────
__shared__ uint64_t recv_mbar;

// Sender kernel（远端 GPU 通过 IPC 持有 recv_mbar 地址）:
// 数据写完后，触发 mbarrier
if (lane_id == 0)
    mbarrier_arrive(peer_recv_mbar_ptr);  // 通知接收端

// Receiver kernel（本地）:
uint32_t phase = 0;
mbarrier_wait(&recv_mbar, phase);         // 等待 sender 触发
// 此时数据已就绪，开始 index_scatter
```

这比 `while (ld_acquire_sys_global(flag) == 0)` 的 busy-wait 更高效，
硬件可以将等待 warp 挂起，释放 SM 资源给其他 warp。

---

### 2.3 Thread Block Clusters + Distributed Shared Memory

H100 允许多个线程块（最多 8 个）组成一个 **Cluster**，
Cluster 内各线程块的共享内存形成一个逻辑上连续的**分布式共享内存（DSMEM）**，
任意线程块都可以直接访问其他线程块的 shared memory，无需经过全局内存。

**DeepEP 的集群启动配置**（来自 `launch.cuh`）：
```cuda
cudaLaunchConfig_t cfg = {num_sms, kNumThreads, 0, stream, nullptr, 0};
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeCooperative;
attr[0].val.cooperative = 1;
attr[1].id = cudaLaunchAttributeClusterDimension;
attr[1].val.clusterDim.x = (num_sms % 2 == 0) ? 2 : 1;  // 2-block cluster
```

**在图计算中的潜在应用**：

对于大度节点（degree > 32K），单个线程块的共享内存（164 KB on A100）不足以缓存
整行 CSR，但 2-block Cluster（共享 328 KB DSMEM）可以覆盖更大的邻域：

```
传统方式（单块）:
  Block A 处理 node_i 的前 N/2 条边 → atomicAdd(aggRes[i], partial_sum_A)
  Block B 处理 node_i 的后 N/2 条边 → atomicAdd(aggRes[i], partial_sum_B)
  两次全局原子操作

集群方式（2块共享 DSMEM）:
  Block A 加载 columns[0..N/2] 到 smem_A（通过 TMA）
  Block B 加载 columns[N/2..N] 到 smem_B（通过 TMA）
  Block A 可读 smem_B（通过 DSMEM）→ 直接在 smem 中合并
  只需 1 次全局写（Block A 写 aggRes[i]）
```

---

### 2.4 elect.sync：高效的 Warp Leader 选举

H100 提供硬件级的 warp leader 选举指令，避免 V100/A100 上用 `lane_id == 0` 判断的低效模式：

```cuda
// SM90：硬件选举，1 个 cycle，保证恰好 1 个 lane 返回 1
__device__ __forceinline__ uint32_t elect_one_sync() {
    uint32_t pred = 0;
    asm volatile(
        "elect.sync %%rx|%%px, %1;\n"
        "@%%px mov.s32 %0, 1;\n"
        : "+r"(pred) : "r"(0xffffffff));
    return pred;
}

// SM80 fallback：用 lane_id 判断（需要额外的 cmp 指令）
// return get_lane_id() == 0;
```

**在图计算中的应用**：
- segment_sum V5 large kernel 的 `if (lane_id == 0) atomicAdd(...)` 可以替换为 `if (elect_one_sync()) atomicAdd(...)`
- notify_dispatch 类似的一次性初始化操作（memset、flag 写入）

---

### 2.5 HBM3 带宽提升（3.35 TB/s）对 segment_sum 的直接影响

V100 segment_sum 的实际瓶颈是 HBM 带宽（vertex_data 的随机读）：

| GPU | HBM 带宽 | V5 segment_sum 预期时间（soc-sinaweibo 523M 边） |
|-----|:--------:|:----------------------------------------------:|
| V100 | 900 GB/s | ~47 ms（实测） |
| A100 | 2000 GB/s | ~21 ms（理论 2.2×；+L2 效果预计 ~15 ms） |
| H100 | 3350 GB/s | ~13 ms（理论 3.7×；+TMA+L2 预计 ~9 ms） |

对于 PageRank 迭代中计算占主导的大图，HBM 带宽提升是**无需任何代码改动**即可获得的收益。

---

## 三、NVLink 带宽提升对 PageRank 通信的影响

| GPU 代际 | NVLink 版本 | 双向带宽 | 理论通信改善 |
|---------|:-----------:|:-------:|:-----------:|
| V100 | NVLink 2.0 | 300 GB/s | 基准 |
| A100 | NVLink 3.0 | 600 GB/s | 2× |
| H100 | NVLink 4.0 | 900 GB/s | 3× |

**当前 V100 通信时间（soc-sinaweibo 8-GPU）= 7.6 ms/iter**，若换用 A100：
- 通信数据量不变（由跨分区消息数决定）
- NVLink 2× 带宽 → 通信时间降至 ~3.8 ms
- 配合直接 P2P 写（绕过 NCCL）→ 目标 ~2 ms

**特别说明**：6-GPU NVLink 路由退化问题在 A100/H100 上仍然存在
（NVLink 拓扑对非 2 幂次仍有限制），但绝对延迟值更低，影响相对减轻。

---

## 四、各优化点总结与优先级

### 按 GPU 代际分组

**A100（SM80）可用**：

| 优化点 | 适用内核 | 实现难度 | 预期收益 |
|--------|---------|:-------:|:-------:|
| L2 residency control（钉热节点） | segment_sum | ★★☆ | ★★★ |
| `L2::256B` + `L1::no_allocate` | index_select/scatter | ★☆☆ | ★★☆ |
| `cp.async` 双缓冲预取 | segment_sum V5 large | ★★★ | ★★★ |
| HBM2e 带宽（无需代码改动） | 所有内核 | ☆☆☆ | ★★★ |
| NVLink 3.0（无需代码改动） | 通信 | ☆☆☆ | ★★☆ |

**H100（SM90）可用**：

| 优化点 | 适用内核 | 实现难度 | 预期收益 |
|--------|---------|:-------:|:-------:|
| TMA 替换 cp.async（CSR 批量加载） | segment_sum | ★★★ | ★★★ |
| mbarrier 替换 volatile 轮询 | P2P 通信同步 | ★★☆ | ★★☆ |
| Thread Block Cluster（DSMEM） | 超高度节点处理 | ★★★ | ★★☆ |
| `elect.sync` 替换 `lane_id==0` | segment_sum/通信 | ★☆☆ | ★☆☆ |
| HBM3 带宽（无需代码改动） | 所有内核 | ☆☆☆ | ★★★ |
| NVLink 4.0（无需代码改动） | 通信 | ☆☆☆ | ★★★ |

### 按实现成本排序（推荐实施顺序）

```
无代码改动（换硬件即得）
  └─ HBM 带宽：A100=2.2×，H100=3.7× 直接降低 segment_sum 时间
  └─ NVLink 带宽：A100=2×，H100=3× 直接降低通信时间

极低成本（改几行代码）
  └─ elect.sync（H100）：替换 lane_id==0 判断
  └─ L2::256B + L1::no_allocate：改 index_select/scatter 的 ld/st 指令

中等成本（修改 kernel + setup）
  └─ L2 residency control（A100）：setup 阶段钉热节点，需要节点重排
  └─ mbarrier（H100）：替换通信同步的 done_flag 轮询

高成本（重写 kernel 架构）
  └─ cp.async 双缓冲（A100）：segment_sum 改为管道化 + 双缓冲
  └─ TMA（H100）：需要 tma descriptor + mbarrier 完整框架
  └─ Thread Block Cluster（H100）：需要重新设计 kernel 分工
```

---

## 五、与 V100 实测结果的差距分析

以 soc-sinaweibo（523M 边）单卡为例，预估从 V100 到 H100 的提升路径：

```
V100 实测：
  segment_sum(V5)  = 47 ms
  pagerank_update  = 1.4 ms
  通信（1GPU）     = 0 ms
  总计             ≈ 49 ms/iter

A100 预估（无代码改动）：
  segment_sum      ≈ 47 × (900/2000) × 0.85 = ~18 ms  （HBM + 部分L2命中）
  pagerank_update  ≈ 0.8 ms
  总计             ≈ 19 ms/iter  （~2.6× 提升）

A100 + L2 residency + cp.async 预估：
  segment_sum      ≈ 12 ms  （L2 热节点命中 + 带宽提升 + 流水线）
  pagerank_update  ≈ 0.8 ms
  总计             ≈ 13 ms/iter  （~3.8× 提升）

H100 预估（无代码改动）：
  segment_sum      ≈ 47 × (900/3350) × 0.75 = ~10 ms  （HBM3 + L2效果）
  pagerank_update  ≈ 0.5 ms
  总计             ≈ 11 ms/iter  （~4.5× 提升）

H100 + TMA + mbarrier 预估：
  segment_sum      ≈ 7 ms  （TMA 流水线 + HBM3 饱和利用）
  pagerank_update  ≈ 0.4 ms
  总计             ≈ 8 ms/iter  （~6× 提升）
```

---

## 六、参考

- DeepEP 新硬件特性实现：
  - `/root/Project/DeepEP/csrc/kernels/utils.cuh`（TMA/mbarrier/L2 hints）
  - `/root/Project/DeepEP/csrc/kernels/intranode.cu`（SM80/SM90 分支）
  - `/root/Project/DeepEP/csrc/kernels/launch.cuh`（集群启动配置）
- CUDA 编程参考：
  - CUDA C++ Programming Guide §L2 Cache Access Management（A100+）
  - PTX ISA Reference §`cp.async.bulk`（SM90）
  - CUDA Toolkit Documentation §`cuda::pipeline`（cp.async）
- 当前实现：`pagerank_multigpu.cu`、`comm_optimization.md`
