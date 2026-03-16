# Plan: Scatter-Free Compact (V7)

## Motivation

V5 benchmark analysis reveals two remaining inefficiencies:

1. **Scatter overhead**: Every iteration executes `ipc_scatter_recv_kernel` to write `recv_buf` data into the n_global-sized `vertex_data` array before remote `segment_sum` can read it. This is an extra kernel launch + `recv_total` scattered writes per iteration.

2. **vertex_data bloat**: `vertex_data` is `n_global` floats but each rank only writes `n_local` entries. With 8 GPUs, 7/8 of the array is "dead" memory that wastes L2 cache capacity. On V100 (6 MB L2), soc-twitter's `vertex_data` is 82 MB — local entries are ~10 MB, which partially fits in L2; the full 82 MB causes severe cache thrashing.

V7 eliminates both problems:
- **Remote columns are remapped** from global vertex IDs to `recv_buf` indices. Remote `segment_sum` reads directly from `recv_buf`, eliminating scatter entirely.
- **Local columns are remapped** from global vertex IDs to local indices (0..n_local-1). A compact `local_vdata` array (n_local floats) replaces the n_global `vertex_data` array.

These two optimizations are orthogonal and can be verified independently.

---

## File

`/root/Project/MTGraph/src/pagerank/pagerank_multigpu_v7.cu` (copy from V5)

## Data Flow Overview

### V5 (current)

```
vertex_data[n_global]  ← single large array, indexed by global vertex ID
  - Written by: init_vertex_data_kernel (local entries only)
  - Written by: pagerank_update_kernel  (local entries only)
  - Written by: ipc_scatter_recv_kernel (remote entries)
  - Read by:    ipc_gather_kernel       (local entries → send_buf)
  - Read by:    segment_sum             (local + remote entries)
```

### V7 (proposed)

```
local_vdata[n_local]   ← compact array, indexed by local index (0..n_local-1)
  - Written by: init_local_vdata_kernel
  - Written by: pagerank_update_kernel
  - Read by:    ipc_gather_kernel       (via remapped send_ids)
  - Read by:    local segment_sum       (via remapped local columns)

recv_buf[recv_total]   ← already exists, no scatter needed
  - Written by: cudaMemcpyPeerAsync     (from remote send_bufs)
  - Read by:    remote segment_sum      (via remapped remote columns)
```

**Eliminated**: `vertex_data[n_global]`, `ipc_scatter_recv_kernel`

---

## Step 1: Build Inverse Maps in `build_subgraph`

After collecting `local_vertices` and receiving `recv_ids`, build two inverse maps on the CPU:

```cpp
// Inverse map: global vertex ID → local index (for local vertices)
unordered_map<int, int> global_to_local;
for (int i = 0; i < n_local; ++i)
    global_to_local[local_vertices[i]] = i;

// Inverse map: global vertex ID → recv_buf index (for received vertices)
unordered_map<int, int> global_to_recv;
for (int i = 0; i < (int)recv_ids.size(); ++i)
    global_to_recv[recv_ids[i]] = i;
```

Pass `recv_ids` to `build_subgraph` (new parameter).

**Correctness guarantee**:
- Every local CSR column has `partition[col] == my_rank`, so `col` is in `global_to_local`.
- Every remote CSR column has `partition[col] != my_rank`. The `build_comm_plan` adds vertex `col` to `send_sets[partition[col]][my_rank]` precisely because a local vertex has an edge referencing `col`. So `col` is in `recv_ids` and thus in `global_to_recv`.

## Step 2: Remap CSR Columns

During edge classification in `build_subgraph`, remap columns as they are inserted:

```cpp
for (int i = 0; i < sg.n_local; ++i) {
    int gv = local_vertices[i];
    for (int e = g_row_ptr[gv]; e < g_row_ptr[gv + 1]; ++e) {
        int col = g_columns[e];
        if (partition[col] == subgraph_rank) {
            loc_cols.push_back(global_to_local[col]);    // remap to local index
        } else {
            rem_cols.push_back(global_to_recv[col]);     // remap to recv_buf index
        }
    }
    loc_row_ptr[i + 1] = (int)loc_cols.size();
    rem_row_ptr[i + 1] = (int)rem_cols.size();
}
```

The full CSR (`d_row_ptr`, `d_columns`) is no longer needed — remove it.

## Step 3: Remap `send_ids`

In `main`, after building comm plan, remap `send_ids` from global vertex IDs to local indices:

```cpp
// Build global-to-local map
unordered_map<int, int> global_to_local;
for (int v = 0, idx = 0; v < n_verts; ++v)
    if (partition[v] == mpi_rank)
        global_to_local[v] = idx++;

// Remap send_ids
for (int i = 0; i < (int)send_ids.size(); ++i)
    send_ids[i] = global_to_local[send_ids[i]];
```

## Step 4: Modify Kernels

### Replace `vertex_data` with `local_vdata` in PRState

```cpp
struct PRState {
    float* d_local_vdata;  // [n_local] — replaces d_vertex_data[n_global]
    float* d_pr_local;     // [n_local]
    float* d_aggRes;       // [n_local]
};
```

Memory savings: `(n_global - n_local) * sizeof(float)` per rank.

### `init_local_vdata_kernel` (replaces `init_vertex_data_kernel`)

```cpp
__global__ void init_local_vdata_kernel(
    float*     __restrict__ local_vdata,   // [n_local]
    const int* __restrict__ out_degrees,
    float init_pr, int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;
    int deg = out_degrees[i];
    local_vdata[i] = (deg > 0) ? (init_pr / (float)deg) : 0.0f;
}
```

No longer needs `local_vertices` array — direct local indexing.

### `pagerank_update_kernel`

```cpp
__global__ void pagerank_update_kernel(
    float*       __restrict__ pr_local,
    float*       __restrict__ local_vdata,  // was: vertex_data
    const float* __restrict__ aggRes,
    const int*   __restrict__ out_degrees,
    float teleport, float damping, int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    float new_pr = teleport + damping * aggRes[i];
    pr_local[i]  = new_pr;
    int deg = out_degrees[i];
    local_vdata[i] = (deg > 0) ? (new_pr / (float)deg) : 0.0f;
}
```

No longer needs `local_vertices` array — direct local indexing.

### `ipc_gather_kernel`

```cpp
__global__ void ipc_gather_kernel(
    const float* __restrict__ local_vdata,  // was: vertex_data
    const int*   __restrict__ send_id,      // now remapped to local indices
    float*       __restrict__ send_buf,
    int send_total)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= send_total) return;
    send_buf[tid] = local_vdata[send_id[tid]];
}
```

`send_id[tid]` is now a local index (0..n_local-1), so reads hit the compact n_local array.

### `ipc_scatter_recv_kernel` — **DELETED**

No longer needed. Remote `segment_sum` reads `recv_buf` directly.

## Step 5: Modify Iteration Loop

```
for iter 0..num_iters:

    // 1. Gather on stream_comm
    if iter > 0: cudaStreamWaitEvent(stream_comm, compute_done)
    ipc_gather_kernel<<<..., stream_comm>>>(local_vdata, send_id, send_buf, ...)

    // 2. Local segment_sum on stream_comp (BEFORE host blocks)
    if iter > 0: cudaStreamWaitEvent(stream_comp, compute_done)
    cudaMemsetAsync(aggRes, 0, ..., stream_comp)
    segment_sum_v5_small<<<..., stream_comp>>>(local_row_ptr, local_columns,
                                                local_vdata, aggRes, ...)
    segment_sum_v5_large<<<..., stream_comp>>>(local_row_ptr, local_columns,
                                                local_vdata, aggRes, ...)

    // 3. Communication (host blocks)
    cudaStreamSynchronize(stream_comm)          // wait gather
    for each seg: cudaMemcpyPeerAsync(...)      // memcpy
    cudaStreamSynchronize(stream_comm)          // wait memcpy

    // 4. Point-to-point notification (replaces MPI_Barrier)
    //    Post MPI_Irecv before memcpy, MPI_Isend after memcpy sync,
    //    MPI_Waitall for recv_reqs
    MPI_Waitall(recv_reqs)

    // 5. Remote segment_sum reads recv_buf directly (NO scatter)
    segment_sum_v5_small<<<..., stream_comp>>>(remote_row_ptr, remote_columns,
                                                recv_buf, aggRes, ...)
    segment_sum_v5_large<<<..., stream_comp>>>(remote_row_ptr, remote_columns,
                                                recv_buf, aggRes, ...)

    // 6. PR update
    pagerank_update_kernel<<<..., stream_comp>>>(pr_local, local_vdata,
                                                  aggRes, out_degrees, ...)
    cudaEventRecord(compute_done, stream_comp)
```

**Key difference from V5**: Step 5 passes `recv_buf` as `aggData` (not `vertex_data`), and there is no scatter kernel between steps 4 and 5.

## Step 6: Point-to-Point MPI Notifications

Replace `MPI_Barrier` with per-source notifications (same mechanism as V6, but simpler since we don't pipeline per-rank computation):

```cpp
// Before memcpy loop: post receives
vector<MPI_Request> recv_reqs(mpi_nranks, MPI_REQUEST_NULL);
for (int src = 0; src < mpi_nranks; ++src) {
    if (src == mpi_rank) continue;
    if (plan.send_counts[src][mpi_rank] == 0) continue;
    MPI_Irecv(NULL, 0, MPI_BYTE, src, 0, MPI_COMM_WORLD, &recv_reqs[src]);
}

// After memcpy sync: send notifications
vector<MPI_Request> send_reqs(mpi_nranks, MPI_REQUEST_NULL);
for (int dst = 0; dst < mpi_nranks; ++dst) {
    if (dst == mpi_rank) continue;
    if (plan.send_counts[mpi_rank][dst] == 0) continue;
    MPI_Isend(NULL, 0, MPI_BYTE, dst, 0, MPI_COMM_WORLD, &send_reqs[dst]);
}

// Wait for all incoming notifications
MPI_Waitall(mpi_nranks, recv_reqs.data(), MPI_STATUSES_IGNORE);

// ... remote segment_sum ...

// Wait for all outgoing notifications (before next iteration)
MPI_Waitall(mpi_nranks, send_reqs.data(), MPI_STATUSES_IGNORE);
```

Benefit: rank A doesn't wait for unrelated rank C to finish its communication.

## Step 7: Update SubGraph Struct

```cpp
struct SubGraph {
    int   n_global;
    int   n_local;

    // Removed: d_row_ptr, d_columns (full CSR no longer needed)
    int*  d_local_vertices;   // [n_local] — still needed for print_top_k
    int*  d_out_degrees;      // [n_local]

    // Full hybrid classification — removed (no longer needed)
    // int small_count, v5_warp_total, *d_small_nodes, *d_v5_warp_map, *d_v5_warp_start

    int   edges_per_warp;

    // LOCAL-edge CSR (columns remapped to local indices)
    int*  d_local_row_ptr;
    int*  d_local_columns;      // values are local indices (0..n_local-1)
    int   local_small_count;
    int   local_v5_warp_total;
    int*  d_local_small_nodes;
    int*  d_local_v5_warp_map;
    int*  d_local_v5_warp_start;

    // REMOTE-edge CSR (columns remapped to recv_buf indices)
    int*  d_remote_row_ptr;
    int*  d_remote_columns;     // values are recv_buf indices (0..recv_total-1)
    int   remote_small_count;
    int   remote_v5_warp_total;
    int*  d_remote_small_nodes;
    int*  d_remote_v5_warp_map;
    int*  d_remote_v5_warp_start;
};
```

## Step 8: Update `free_subgraph`

Remove frees for deleted fields (`d_row_ptr`, `d_columns`, `d_small_nodes`, `d_v5_warp_map`, `d_v5_warp_start`). Keep frees for local/remote CSR arrays.

## Step 9: Update Makefile

```makefile
TARGET_V7 = pagerank_multigpu_v7
SRC_V7    = pagerank_multigpu_v7.cu

$(TARGET_V7): $(SRC_V7)
	$(NVCC) $(NVCCFLAGS) -arch=sm_70 -DDISABLE_AGGRESSIVE_PTX_INSTRS \
	    -ccbin $(CXX) $(MPI_COMPILE_FLAGS) $(CUDA_INC) \
	    -o $(TARGET_V7) $(SRC_V7) \
	    $(CUDA_LIB) -lcudart $(MPI_LINK_FLAGS)
```

---

## What Stays the Same vs V5

**Unchanged**:
- `CommPlan`, `build_comm_plan`, `IPCBuffers`, `alloc_ipc_buffers`, all IPC handle exchange
- `segment_sum_v5_small`, `segment_sum_v5_large` (kernel signatures unchanged — `aggData` pointer changes at call site)
- `read_graph`, `ebp`, `load_partition_file`, `print_top_k`
- `MPI_Barrier` remains for non-iteration synchronization points (setup phase)

**Changed**:
- `SubGraph`: removed full CSR + full hybrid fields; local/remote columns now store remapped indices
- `build_subgraph`: takes `recv_ids`; remaps columns during edge classification
- `PRState`: `d_local_vdata[n_local]` replaces `d_vertex_data[n_global]`
- `init_local_vdata_kernel`: simplified, direct local indexing
- `pagerank_update_kernel`: writes `local_vdata[i]` instead of `vertex_data[gid]`
- `ipc_gather_kernel`: reads `local_vdata[send_id[tid]]` with remapped send_ids
- `ipc_scatter_recv_kernel`: **deleted**
- Iteration loop: no scatter step; remote segment_sum reads `recv_buf`; MPI_Barrier → point-to-point
- `send_ids` remapped from global IDs to local indices in `main`

---

## Performance Analysis

### Per-Iteration Savings

| Source | V5 Cost | V7 Cost | Saving |
|--------|---------|---------|--------|
| scatter kernel | 1 launch + recv_total writes | 0 | 1 kernel launch + memory bandwidth |
| local segment_sum cache | vertex_data[n_global] | local_vdata[n_local] | 8x less cache pressure (8 GPUs) |
| remote segment_sum cache | vertex_data[n_global] | recv_buf[recv_total] | recv_buf is much smaller |
| gather kernel cache | vertex_data[n_global] random | local_vdata[n_local] random | 8x smaller working set |
| MPI sync | global barrier | point-to-point | no waiting for unrelated ranks |

### Memory Savings per Rank

| Array | V5 Size | V7 Size | Saving |
|-------|---------|---------|--------|
| vertex_data / local_vdata | n_global floats | n_local floats | (n_global - n_local) * 4 bytes |
| full CSR row_ptr | (n_local+1) ints | 0 (removed) | (n_local+1) * 4 bytes |
| full CSR columns | total_edges ints | 0 (removed) | total_edges * 4 bytes |
| full hybrid arrays | small_nodes + warp_map + warp_start | 0 (removed) | varies |

For soc-twitter with 8 GPUs: vertex_data shrinks from 82 MB → ~10 MB. Total local_vdata across all ranks = 82 MB (same total), but each rank's working set fits better in 6 MB L2 cache.

### Expected Speedup Scenarios

- **High GPU count (8 GPUs)**: largest benefit from vertex_data compaction (8x smaller) and scatter elimination
- **Communication-heavy graphs** (high cross-partition edges): scatter elimination saves more
- **Power-law graphs** (soc-sinaweibo): cache compaction helps since hub nodes repeatedly access vertex_data; smaller array = better hit rate
- **Small graphs** (cit-Patents): scatter was already cheap; modest improvement

### Overhead

- **Preprocessing**: building inverse maps is O(n_local + recv_total) per rank. Negligible compared to graph I/O.
- **Hash map**: `unordered_map` lookups during column remapping. CPU-only, one-time cost.
- **No runtime overhead**: all remapping is done at preprocessing; iteration loop has strictly fewer operations than V5.

---

## Verification

1. **Build**: `make pagerank_multigpu_v7`
2. **Correctness**: Compare top-10 PR output against V4/V5 on cit-Patents with 2/4/8 GPUs
3. **Performance**: Benchmark across all 5 datasets and 2-8 GPUs, compare against V4 and V5
4. **Key metric**: Wall-clock time per iteration, speedup vs V5
