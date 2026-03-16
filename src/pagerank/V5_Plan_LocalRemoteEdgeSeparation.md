# Plan A: Local/Remote Edge Separation (V5)

## Context

V4 (`pagerank_multigpu_v4.cu`) uses CUDA IPC + `cudaMemcpyPeerAsync` for inter-GPU communication but executes communication and computation **strictly sequentially** (gather -> sync -> memcpy -> sync -> barrier -> scatter -> compute). This leaves significant GPU idle time.

V5 splits edges into "local edges" (destination vertex in same partition) and "remote edges" (destination in different partition), enabling local edge computation to overlap with all communication.

**Key constraint**: `segment_sum_v5_small` (line 157) uses direct assignment `aggRes[node] = sum`. When splitting into two passes writing to the same `aggRes[node]`, this must change to `atomicAdd`. `segment_sum_v5_large` (line 190) already uses `atomicAdd`.

**Key fact**: `d_columns` stores **GLOBAL vertex IDs**. `vertex_data` is indexed by global ID (size `n_global`). `partition[columns[e]]` tells which rank owns each edge's destination.

**Host-blocking consideration**: `cudaStreamSynchronize` and `MPI_Barrier` block the CPU. To achieve GPU-level overlap, local computation must be **enqueued on `stream_comp` BEFORE** the host blocks on `stream_comm` sync.

---

## File

`/root/Project/MTGraph/src/pagerank/pagerank_multigpu_v5.cu` (copy from V4)

## Step 1: Extend `SubGraph` struct

Add split-CSR fields after existing fields (~line 91):

```cpp
// LOCAL-edge CSR (partition[columns[e]] == my_rank)
int* d_local_row_ptr;     // [n_local+1]
int* d_local_columns;     // [n_local_edges]
int  local_small_count;
int  local_v5_warp_total;
int* d_local_small_nodes;
int* d_local_v5_warp_map;
int* d_local_v5_warp_start;

// REMOTE-edge CSR (partition[columns[e]] != my_rank)
int* d_remote_row_ptr;    // [n_local+1]
int* d_remote_columns;    // [n_remote_edges]
int  remote_small_count;
int  remote_v5_warp_total;
int* d_remote_small_nodes;
int* d_remote_v5_warp_map;
int* d_remote_v5_warp_start;
```

## Step 2: Modify `build_subgraph` to split edges

In the edge loop (V4 lines 429-436), classify each edge:

```cpp
for (int i = 0; i < sg.n_local; ++i) {
    int gv = local_vertices[i];
    for (int e = g_row_ptr[gv]; e < g_row_ptr[gv+1]; ++e) {
        int col = g_columns[e];
        if (partition[col] == subgraph_rank)
            local_cols.push_back(col);
        else
            remote_cols.push_back(col);
    }
    local_row_ptr[i+1]  = local_cols.size();
    remote_row_ptr[i+1] = remote_cols.size();
}
```

Then build V5 hybrid classification (small/large split) separately for each CSR using the same threshold logic (V4 lines 440-459). Pass `partition` vector to `build_subgraph`.

Note: A vertex can be "small" in the local CSR but "large" in the remote CSR (or vice versa). The classification is per-CSR, not per-vertex.

## Step 3: Change `segment_sum_v5_small` to use `atomicAdd`

```cpp
// Line 157: aggRes[node] = sum;
// Change to:
atomicAdd(&aggRes[node], sum);
```

## Step 4: Rewrite iteration loop

```
for iter 0..num_iters:

    // 1. Enqueue gather on stream_comm
    if iter > 0: cudaStreamWaitEvent(stream_comm, compute_done)
    ipc_gather_kernel<<<..., stream_comm>>>(...)

    // 2. Enqueue local computation on stream_comp (BEFORE host blocks)
    //    This is the key: GPU executes local segment_sum while host is blocked
    if iter > 0: cudaStreamWaitEvent(stream_comp, compute_done)
    cudaMemsetAsync(aggRes, 0, ..., stream_comp)
    segment_sum_v5_small<<<..., stream_comp>>>(local_row_ptr, local_columns, ...)
    segment_sum_v5_large<<<..., stream_comp>>>(local_row_ptr, local_columns, ...)

    // 3. Host blocks for communication
    cudaStreamSynchronize(stream_comm)         // wait gather
    for each seg: cudaMemcpyPeerAsync(...)     // memcpy
    cudaStreamSynchronize(stream_comm)         // wait memcpy
    MPI_Barrier(MPI_COMM_WORLD)

    // 4. Scatter + remote computation on stream_comp
    ipc_scatter_recv_kernel<<<..., stream_comp>>>(...)
    segment_sum_v5_small<<<..., stream_comp>>>(remote_row_ptr, remote_columns, ...)
    segment_sum_v5_large<<<..., stream_comp>>>(remote_row_ptr, remote_columns, ...)

    // 5. PR update
    pagerank_update_kernel<<<..., stream_comp>>>(...)
    cudaEventRecord(compute_done, stream_comp)
```

**GPU overlap**: local segment_sum executes on `stream_comp` while `stream_comm` runs gather + memcpy in parallel on the GPU. The two CUDA streams allow concurrent GPU execution even though the host CPU is blocked.

## Step 5: Update `free_subgraph`

Free all new device arrays (d_local_row_ptr, d_local_columns, d_local_small_nodes, d_local_v5_warp_map, d_local_v5_warp_start, and corresponding remote arrays).

## Step 6: Update Makefile

Add V5 target (same flags as V4, no NCCL):

```makefile
TARGET_V5 = pagerank_multigpu_v5
SRC_V5    = pagerank_multigpu_v5.cu

$(TARGET_V5): $(SRC_V5)
	$(NVCC) $(NVCCFLAGS) -arch=sm_70 -DDISABLE_AGGRESSIVE_PTX_INSTRS \
	    -ccbin $(CXX) $(MPI_COMPILE_FLAGS) $(CUDA_INC) \
	    -o $(TARGET_V5) $(SRC_V5) \
	    $(CUDA_LIB) -lcudart $(MPI_LINK_FLAGS)
```

---

## What Stays the Same vs V4

**Unchanged**:
- `CommPlan`, `build_comm_plan`, `IPCBuffers`, `alloc_ipc_buffers`, all IPC handle exchange
- `ipc_gather_kernel`, `ipc_scatter_recv_kernel`
- `pagerank_update_kernel`, `init_vertex_data_kernel`
- `read_graph`, `ebp`, `load_partition_file`, `print_top_k`
- `PRState` allocation
- `MPI_Barrier` remains

**Changed**:
- `SubGraph` struct: additional fields for split CSR + split hybrid classification
- `build_subgraph`: splits edges into two CSRs, builds hybrid classification for each; now takes `partition` parameter
- `segment_sum_v5_small`: `atomicAdd` instead of direct assignment
- Iteration loop: reordered for overlap

---

## Overhead Analysis

- **atomicAdd**: Each small node does exactly one extra atomicAdd (was one store). On L2-cached addresses (~n_local floats) this is ~20-40 cycles on V100. The overlap benefit should far exceed this cost.
- **Memory**: One additional row_ptr array (n_local+1 ints) + duplicated warp_map/warp_start arrays. Total column arrays unchanged (local + remote = all edges).
- **Kernel launches**: +4 per iteration (2 local + 2 remote segment_sum) vs V4's 2.

## Verification

1. **Build**: `make pagerank_multigpu_v5`
2. **Correctness**: Compare top-10 PR output against V4 on cit-Patents with 2/4/8 GPUs
3. **Performance**: Benchmark across all 5 datasets and 2-8 GPUs
4. **Key metric**: Wall-clock time per iteration, speedup vs V4
