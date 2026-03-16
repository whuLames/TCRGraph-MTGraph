# Segment Reduce V1 Kernel 内存优化建议

## 核心瓶颈

`segment_reduce_v1` 的热点在于双重间接访存 (gather of gather)：

```cuda
reduceRes = min(reduceRes, aggData[columns[start]]);
```

以下从多个层面给出优化建议。

---

## 1. 使用 `__ldg()` / `const __restrict__` 启用只读缓存

当前所有指针都是裸 `int*`，编译器无法确认无别名，也不会走 read-only cache (texture cache path)。

```cuda
__global__ void segment_reduce_v1(
    const int* __restrict__ rowPtr,
    const int* __restrict__ columns,
    const int* __restrict__ aggData,
    int* __restrict__ aggRes,
    const int* __restrict__ threadMap,
    const int* __restrict__ threadStart,
    int numThread, int vertexNumEachThread)
```

或在访问时显式使用 `__ldg(&columns[start])` 和 `__ldg(&aggData[col])`。`__ldg` 会走 L2 -> read-only cache 路径，对随机访问模式（尤其是 `aggData[columns[...]]`）可显著提升命中率。

---

## 2. 向量化加载 `columns` 数组 (Vectorized Load)

每个线程处理 `vertexNumEachThread=16` 个连续的 `columns` 元素，当前逐个标量加载。可以用 `int4`（一次 128-bit / 4个int）批量加载：

```cuda
// 一次加载4个column index，减少load指令数
int4 col4 = *reinterpret_cast<const int4*>(&columns[start]);
reduceRes = min(reduceRes, __ldg(&aggData[col4.x]));
reduceRes = min(reduceRes, __ldg(&aggData[col4.y]));
reduceRes = min(reduceRes, __ldg(&aggData[col4.z]));
reduceRes = min(reduceRes, __ldg(&aggData[col4.w]));
start += 4;
```

`columns` 的连续访问本身是 coalesced 的，向量化可以减少 ~4x 的 load 指令数量，释放 memory pipeline 压力。需要处理对齐和尾部不足 4 个的情况。

---

## 3. Warp 级 Coalescing 改善：调整线程到数据的映射

当前同一 warp 内的 32 个线程可能映射到不同 segment，导致：
- `columns[start]` 的加载在 warp 内地址不连续 -> coalescing 差
- `aggData[columns[start]]` 更是完全随机

**优化思路**：让同一 warp 的线程处理同一 segment 的连续边（类似 V3 的 warp-level 思路，但不需要 shuffle reduce）：

```
warp 内 thread 0 处理 edge[0], thread 1 处理 edge[1], ...
而不是 thread 0 处理 edge[0..15], thread 1 处理 edge[16..31]
```

这样 `columns` 的加载在 warp 内是连续地址，能实现完美 coalescing。每个 thread 处理完自己的元素后，用 `__shfl_down_sync` 做 warp-level reduce（和 V3 类似），然后 lane 0 做 `atomicMin`。

---

## 4. Software Prefetching 隐藏延迟

双重间接访存有两级延迟依赖。可以用 software prefetch 打破依赖链：

```cuda
int col_next = __ldg(&columns[start]);     // prefetch 第一个 column
for (int i = start; i < end - 1; ++i) {
    int col_cur = col_next;
    col_next = __ldg(&columns[i + 1]);     // prefetch 下一个 column
    reduceRes = min(reduceRes, __ldg(&aggData[col_cur]));
}
reduceRes = min(reduceRes, __ldg(&aggData[col_next])); // 处理最后一个
```

这样在等待 `aggData[col_cur]` 返回时，`columns[i+1]` 的请求已经发出，两级 memory latency 可以部分重叠。

---

## 5. 减少辅助数组的内存开销

当前 V1 需要额外的 `threadMap` 和 `threadStart` 两个数组，大小均为 `numThread`。可以考虑：

- **在 kernel 内用二分搜索替代 threadMap**：对 `rowPtr` 做 upper_bound 确定 `tid` 对应哪个 node，省掉 `threadMap` 数组的全局内存读取
- 类似地，`threadStart` 也可以从 `rowPtr` 推导出来

这样每个线程用 O(log V) 的计算换取省掉 2 次全局内存读取，对于大图（numThread 很大）可以减少显著的内存带宽消耗。

---

## 6. 优先级总结

| 优化项 | 预期收益 | 实现难度 |
|--------|---------|---------|
| `const __restrict__` + `__ldg` | 中（10-20%） | 低 |
| 向量化加载 `columns` | 中 | 低 |
| Warp 级 coalesced 映射 | 高（本质改善 coalescing） | 中 |
| Software prefetch | 中 | 低 |
| 去掉辅助数组（二分搜索替代） | 低-中 | 中 |

**最大瓶颈**是 `aggData[columns[start]]` 的随机访存，这是图计算中 gather 模式的固有问题。上述优化中，**Warp 级 coalescing 改善**对 `columns` 的访问帮助最大；而 `aggData` 的随机性只能靠 `__ldg` / read-only cache 来缓解。如果图的 locality 很差（如 power-law 图），还可以考虑对顶点做 reordering（如 RCM、Rabbit Order）来提升 `aggData` 访问的 cache 命中率。
