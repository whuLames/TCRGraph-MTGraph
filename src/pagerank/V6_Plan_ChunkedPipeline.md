# Plan B: Chunked Pipeline by Source Rank (V6)

## Context

V4 (`pagerank_multigpu_v4.cu`) uses CUDA IPC + `cudaMemcpyPeerAsync` for inter-GPU communication but executes communication and computation **strictly sequentially**. V5 (Plan A) overlaps local edge computation with all communication, but remote edges still wait for ALL communication to finish.

V6 goes further: group edges by destination partition (source rank), and pipeline scatter+partial_sum for each chunk as it arrives. This enables finer-grained overlap where remote edge computation for chunk k overlaps with receiving chunk k+1.

**Key constraint**: Same as V5 -- `segment_sum_v5_small` must use `atomicAdd` since multiple per-rank partial sums write to the same `aggRes[node]`.

**Key fact**: `d_columns` stores **GLOBAL vertex IDs**. `partition[columns[e]]` tells which rank owns each edge's destination. `recv_ids` are already ordered by source rank in V4 (`build_comm_plan` lines 398-401).

---

## File

`/root/Project/MTGraph/src/pagerank/pagerank_multigpu_v6.cu` (copy from V4)

## Step 1: Extend `SubGraph` with per-rank edge lists

```cpp
int   n_source_ranks;                  // = mpi_nranks

// Per-rank CSR arrays (indexed by rank r)
// rank r = my_rank gives local edges; others give remote edges to that partition
vector<int*> d_rank_row_ptrs;          // [nranks], each device array of [n_local+1]
vector<int*> d_rank_columns;           // [nranks], each device array of [rank_edge_count]
vector<int>  rank_edge_counts;         // [nranks], host: number of edges per rank

// Per-rank V5 hybrid classification
vector<int>  rank_small_counts;        // [nranks]
vector<int>  rank_v5_warp_totals;      // [nranks]
vector<int*> d_rank_small_nodes;       // [nranks], device pointers
vector<int*> d_rank_v5_warp_maps;      // [nranks], device pointers
vector<int*> d_rank_v5_warp_starts;    // [nranks], device pointers
```

## Step 2: Modify `build_subgraph` to group edges by destination partition

```cpp
vector<vector<int>> rank_cols(nranks);
vector<vector<int>> rank_row_ptrs(nranks, vector<int>(n_local+1, 0));

for (int i = 0; i < sg.n_local; ++i) {
    int gv = local_vertices[i];
    for (int e = g_row_ptr[gv]; e < g_row_ptr[gv+1]; ++e) {
        int col = g_columns[e];
        int r = partition[col];
        rank_cols[r].push_back(col);
    }
    for (int r = 0; r < nranks; ++r)
        rank_row_ptrs[r][i+1] = rank_cols[r].size();
}
```

Build V5 hybrid classification per rank (small/large node split based on per-rank degree). Pass `partition` and `nranks` to `build_subgraph`.

**Memory overhead**: nranks separate row_ptr arrays, each of size (n_local+1). Column arrays sum to the same total edge count. For 8 GPUs = 8 extra row_ptr arrays + 8 sets of warp_map/warp_start.

## Step 3: Change `segment_sum_v5_small` to use `atomicAdd`

Same as V5:
```cpp
// Line 157: aggRes[node] = sum;
// Change to:
atomicAdd(&aggRes[node], sum);
```

## Step 4: Replace MPI_Barrier with point-to-point notifications

After `cudaMemcpyPeerAsync` to each destination completes and stream syncs:
- Sender: `MPI_Isend(nullptr, 0, MPI_BYTE, dst_rank, tag, comm, &req)` -- zero-byte notification
- Receiver: `MPI_Irecv(nullptr, 0, MPI_BYTE, src_rank, tag, comm, &req)` posted before memcpy starts
- Receiver checks per-source readiness via `MPI_Wait(&recv_reqs[src])`

Tag scheme: `iter * nranks + src_rank` to avoid cross-iteration confusion.

This replaces the global barrier with point-to-point signaling, allowing rank B to process chunk from rank A without waiting for rank C's data.

## Step 5: Rewrite iteration loop

```
for iter 0..num_iters:

    // 1. Gather all send data (monolithic -- local memory, fast)
    if iter > 0: cudaStreamWaitEvent(stream_comm, compute_done)
    ipc_gather_kernel<<<..., stream_comm>>>(...)
    cudaStreamSynchronize(stream_comm)

    // 2. Start local edges on stream_comp (overlapped with memcpy below)
    if iter > 0: cudaStreamWaitEvent(stream_comp, compute_done)
    cudaMemsetAsync(aggRes, 0, ..., stream_comp)
    // r = my_rank: local edges, no communication dependency
    segment_sum_v5_small<<<..., stream_comp>>>(rank_row_ptrs[my_rank], rank_columns[my_rank], ...)
    segment_sum_v5_large<<<..., stream_comp>>>(rank_row_ptrs[my_rank], rank_columns[my_rank], ...)

    // 3. Issue all memcpyPeer transfers + post MPI_Irecv notifications
    for each src != my_rank:
        MPI_Irecv(nullptr, 0, MPI_BYTE, src, iter*nranks+src, comm, &recv_reqs[src])

    for each segment seg (dst != my_rank):
        cudaMemcpyPeerAsync(remote_recv + seg.remote_offset, seg.dst_dev,
                            send_buf + seg.send_offset, my_dev, seg.count*4, stream_comm)
    cudaStreamSynchronize(stream_comm)  // all memcpy done

    // Send notifications to all destinations
    for each dst != my_rank:
        MPI_Isend(nullptr, 0, MPI_BYTE, dst, iter*nranks+my_rank, comm, &send_reqs[dst])

    // 4. Pipeline: process received chunks as they arrive
    for each src != my_rank:
        MPI_Wait(&recv_reqs[src])          // wait for this chunk only

        chunk_offset = recv_offsets[my_rank][src]
        chunk_count  = send_counts[src][my_rank]

        // Scatter this chunk into vertex_data
        ipc_scatter_recv_kernel<<<..., stream_comp>>>(
            vertex_data, recv_id + chunk_offset, recv_buf + chunk_offset, chunk_count)

        // Partial segment_sum for edges pointing to src's partition
        segment_sum_v5_small<<<..., stream_comp>>>(
            rank_row_ptrs[src], rank_columns[src], vertex_data, aggRes,
            rank_small_nodes[src], rank_small_counts[src])
        segment_sum_v5_large<<<..., stream_comp>>>(
            rank_row_ptrs[src], rank_columns[src], vertex_data, aggRes,
            rank_v5_warp_maps[src], rank_v5_warp_starts[src], ...)

    // Wait for all send notifications
    MPI_Waitall(num_send_reqs, send_reqs, MPI_STATUSES_IGNORE)

    // 5. PR update (aggRes fully accumulated)
    pagerank_update_kernel<<<..., stream_comp>>>(...)
    cudaEventRecord(compute_done, stream_comp)
```

## Step 6: Update `free_subgraph` and Makefile

Free all per-rank device arrays. Add V6 target to Makefile (same flags as V4/V5):

```makefile
TARGET_V6 = pagerank_multigpu_v6
SRC_V6    = pagerank_multigpu_v6.cu

$(TARGET_V6): $(SRC_V6)
	$(NVCC) $(NVCCFLAGS) -arch=sm_70 -DDISABLE_AGGRESSIVE_PTX_INSTRS \
	    -ccbin $(CXX) $(MPI_COMPILE_FLAGS) $(CUDA_INC) \
	    -o $(TARGET_V6) $(SRC_V6) \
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

**Changed**:
- `SubGraph` struct: per-rank CSR + per-rank hybrid classification
- `build_subgraph`: groups edges by destination partition; takes `partition` and `nranks` parameters
- `segment_sum_v5_small`: `atomicAdd` instead of direct assignment
- `MPI_Barrier` replaced with `MPI_Isend`/`MPI_Irecv` point-to-point notifications
- Iteration loop: pipelined per-source-rank processing

---

## Pipeline Timing Analysis (3 remote ranks example)

```
stream_comm: [gather] [memcpy_all] ----idle----
stream_comp: [local]  [wait_A scatter_A sum_A] [wait_B scatter_B sum_B] [sum_C] [PR_update]
Host:        [enqueue] [sync comm] [MPI_Wait_A, enqueue] [MPI_Wait_B, enqueue] [enqueue] ...
```

Since all memcpyPeer are issued before chunk processing begins, most `MPI_Wait` calls return immediately. The main overlap is:
1. Local edge computation // all communication (same as V5)
2. Remote chunk k computation // MPI_Wait for chunk k+1 (incremental benefit)

## Overhead Analysis

- **atomicAdd**: Each node may get up to nranks atomicAdd calls (one per source rank that has edges to it). Typical case: most edges are local, so overhead is modest.
- **Memory**: nranks row_ptr arrays of (n_local+1) ints each + nranks sets of warp_map/warp_start. For 8 GPUs this is 8x the per-CSR metadata overhead.
- **Kernel launches**: +2*nranks per iteration vs V4's 2. For 8 GPUs = 16 extra launches.
- **MPI overhead**: nranks-1 zero-byte Isend/Irecv per iteration (negligible).

---

## Comparison with V5

| Aspect | V5 (Local/Remote) | V6 (Chunked Pipeline) |
|--------|--------------------|-----------------------|
| Overlap | Local edges // all comm | Local edges // all comm + per-rank pipeline |
| Preprocessing | 2 CSRs | nranks CSRs |
| Memory overhead | 1 extra row_ptr + hybrid arrays | (nranks-1) extra row_ptrs + hybrid arrays |
| atomicAdd calls | 2 passes per node (max) | nranks passes per node (max) |
| Kernel launches/iter | +4 vs V4 | +2*nranks vs V4 |
| MPI sync | Global barrier (kept) | Point-to-point (relaxed) |
| Implementation effort | Moderate | High |
| Best scenario | High local-edge ratio | Many GPUs, balanced cross-partition traffic |

## Verification

1. **Build**: `make pagerank_multigpu_v6`
2. **Correctness**: Compare top-10 PR output against V4 on cit-Patents with 2/4/8 GPUs
3. **Performance**: Benchmark across all 5 datasets and 2-8 GPUs
4. **Key metric**: Wall-clock time per iteration, speedup vs V4 and V5
