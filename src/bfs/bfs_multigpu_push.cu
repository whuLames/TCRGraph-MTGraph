/*
 * bfs_multigpu_push.cu
 * Multi-GPU BFS using MPI + NCCL — Push-based implementation
 *
 * Design overview
 * ───────────────
 *  • One MPI rank per GPU (process-per-device model).
 *  • Graph partition: EBP (Edge-Balanced Partition).
 *    Optional: --partition=file reads a pre-computed .part.<n> file.
 *  • Computation: PUSH-based — each frontier vertex pushes proposed distances
 *    to its neighbors via atomicMin on d_aggRes.
 *    - Only frontier vertices' edges are processed each level: O(frontier_edges)
 *    - No d_dist_global array (no global-indexed distance cache)
 *    - push_local_kernel: frontier v → atomicMin(d_aggRes[nb_local], dist[v]+1)
 *    - BFS update: if d_aggRes[i] < dist_local[i], update dist_local, set frontier
 *  • Communication pattern: edge-level push (one message per cross-partition
 *    frontier out-edge, versus vertex-level in pull version).
 *    - Static push plan: per-edge src/dst local indices, ordered by dst rank
 *    - Dynamic per-level: compact active push edges → NCCL all-to-all (dst, dist)
 *    - apply_recv_push_kernel: atomicMin(d_aggRes[recv_dst], recv_dist)
 *  • Convergence: frontier empty across all ranks (MPI_Allreduce LOR).
 *
 * Usage:
 *   mpirun -n <G> ./bfs_multigpu_push <graph_path> <source_vertex> [--partition=file|ebp]
 *
 * Example:
 *   mpirun -n 4 ./bfs_multigpu_push /data/lj 0
 */

#include <cuda_runtime.h>
#include <nccl.h>
#include <mpi.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tuple.h>
#include <thrust/count.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace std;

/* ================================================================
 * Global MPI state
 * ================================================================ */
static int mpi_rank   = -1;
static int mpi_nranks = -1;

/* ================================================================
 * Error-checking macros
 * ================================================================ */
#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[Rank %d] CUDA error %s at %s:%d\n",              \
                    mpi_rank, cudaGetErrorString(_e), __FILE__, __LINE__);      \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                            \
        }                                                                       \
    } while (0)

#define CHECK_MPI(call)                                                         \
    do {                                                                        \
        int _e = (call);                                                        \
        if (_e != MPI_SUCCESS) {                                                \
            char _s[MPI_MAX_ERROR_STRING]; int _l;                              \
            MPI_Error_string(_e, _s, &_l);                                      \
            fprintf(stderr, "[Rank %d] MPI error at %s:%d: %s\n",              \
                    mpi_rank, __FILE__, __LINE__, _s);                          \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                            \
        }                                                                       \
    } while (0)

#define CHECK_NCCL(call)                                                        \
    do {                                                                        \
        ncclResult_t _r = (call);                                               \
        if (_r != ncclSuccess) {                                                \
            fprintf(stderr, "[Rank %d] NCCL error %s at %s:%d\n",              \
                    mpi_rank, ncclGetErrorString(_r), __FILE__, __LINE__);      \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                            \
        }                                                                       \
    } while (0)

/* BFS infinity value: 0x3f3f3f3f fits in int, +1 < INT_MAX, and
   cudaMemset(ptr, 0x3f, bytes) fills every byte with 0x3f → each int = BFS_INF */
#define BFS_INF 0x3f3f3f3f

/* ================================================================
 * Data structures
 * ================================================================ */

/* Per-rank local subgraph (all device pointers) */
struct SubGraph {
    int  n_local;              // number of local vertices
    int  n_global;             // total graph vertex count
    int  total_local_edges;    // total edges in local CSR

    int*  d_row_ptr;           // [n_local+1] local CSR row pointers
    int*  d_columns;           // [total_local_edges] global vertex IDs of all local edges
    int*  d_col_local_idx;     // [total_local_edges] local index of each neighbor on this rank,
                               //   or -1 if neighbor belongs to a different rank
    int*  d_local_vertices;    // [n_local] global IDs of each local vertex
};

/* BFS algorithm state (device arrays, push variant — no d_dist_global) */
struct BFSState {
    int*  d_dist_local;   // [n_local] authoritative distances for this rank's vertices
    int*  d_aggRes;       // [n_local] proposed min dist this level (reset to BFS_INF each level)
    bool* d_frontier;     // [n_local] current frontier membership flags
    bool* d_any_active;   // [1] convergence check flag
};

/*
 * Push communication buffers (edge-level, replaces vertex-level DynCommBuffers).
 *
 * Static arrays (built once):
 *   d_push_src_local[k] = local index of source vertex for push edge k
 *   d_push_dst_local[k] = local index of destination vertex on target rank
 * Ordered by destination rank (push_seg_off[r]..push_seg_off[r+1]).
 *
 * Dynamic arrays (per level):
 *   d_push_active[k]    = true if push edge k's source is in frontier
 *   d_dyn_send_dst[k]   = compacted destination local indices to send
 *   d_dyn_send_dist[k]  = compacted proposed distances to send
 *   d_dyn_recv_dst[k]   = received destination local indices
 *   d_dyn_recv_dist[k]  = received proposed distances
 */
struct PushCommBuffers {
    /* Static: pre-computed push edge lists */
    int*   d_push_src_local;   // [max_push_edges]
    int*   d_push_dst_local;   // [max_push_edges]
    size_t max_push_edges;
    vector<size_t> push_seg_off;  // [nranks+1] per-dst-rank segment boundaries

    /* Scratch: proposed distances for each push edge (src dist + 1) */
    int*   d_push_proposed;    // [max_push_edges]

    /* Dynamic: compacted send/recv buffers */
    bool*  d_push_active;      // [max_push_edges]
    int*   d_dyn_send_dst;     // [max_push_edges]
    int*   d_dyn_send_dist;    // [max_push_edges]
    size_t max_recv_edges;
    int*   d_dyn_recv_dst;     // [max_recv_edges]
    int*   d_dyn_recv_dist;    // [max_recv_edges]

    /* Host pinned: for MPI count exchange */
    int*   h_send_count;       // [nranks]
    int*   h_recv_count;       // [nranks]
    int*   h_send_offset;      // [nranks]
    int*   h_recv_offset;      // [nranks]

    cudaStream_t stream;
};

/* ================================================================
 * GPU kernels
 * ================================================================ */

/*
 * init_dist_push_kernel
 * Initializes dist_local and frontier for all local vertices.
 */
__global__ void init_dist_push_kernel(
    int*       __restrict__ d_dist_local,
    bool*      __restrict__ d_frontier,
    const int* __restrict__ local_vertices,
    int source, int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    int gid = local_vertices[i];
    bool is_src = (gid == source);
    d_dist_local[i] = is_src ? 0 : BFS_INF;
    d_frontier[i]   = is_src;
}

/*
 * push_local_kernel
 * For each frontier vertex i, iterate its local neighbors (d_col_local_idx[e] >= 0)
 * and atomicMin their d_aggRes entry with dist[i]+1.
 * Cross-partition edges (d_col_local_idx[e] == -1) are handled by communication.
 */
__global__ void push_local_kernel(
    const int*  __restrict__ d_row_ptr,
    const int*  __restrict__ d_col_local_idx,
    const bool* __restrict__ d_frontier,
    const int*  __restrict__ d_dist_local,
    int*        __restrict__ d_aggRes,
    int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local || !d_frontier[i]) return;

    int proposed = d_dist_local[i] + 1;
    int row_start = d_row_ptr[i];
    int row_end   = d_row_ptr[i + 1];
    for (int e = row_start; e < row_end; ++e) {
        int nb_local = d_col_local_idx[e];
        if (nb_local >= 0)
            atomicMin(&d_aggRes[nb_local], proposed);
    }
}

/*
 * mark_push_edges_kernel
 * For each push edge k, d_push_active[k] = d_frontier[d_push_src_local[k]].
 */
__global__ void mark_push_edges_kernel(
    bool*       __restrict__ d_push_active,
    const bool* __restrict__ d_frontier,
    const int*  __restrict__ d_push_src_local,
    int n_push_edges)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_push_edges) return;
    d_push_active[k] = d_frontier[d_push_src_local[k]];
}

/*
 * gather_proposed_dist_kernel
 * d_push_proposed[k] = d_dist_local[d_push_src_local[k]] + 1
 */
__global__ void gather_proposed_dist_kernel(
    const int*  __restrict__ d_dist_local,
    const int*  __restrict__ d_push_src_local,
    int*        __restrict__ d_push_proposed,
    int n_push_edges)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n_push_edges)
        d_push_proposed[k] = d_dist_local[d_push_src_local[k]] + 1;
}

/*
 * apply_recv_push_kernel
 * For each received (dst_local, proposed_dist) pair, atomicMin into d_aggRes.
 */
__global__ void apply_recv_push_kernel(
    int*       __restrict__ d_aggRes,
    const int* __restrict__ d_recv_dst,
    const int* __restrict__ d_recv_dist,
    int total_recv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_recv) return;
    atomicMin(&d_aggRes[d_recv_dst[i]], d_recv_dist[i]);
}

/*
 * bfs_update_push_kernel
 * For each local vertex i:
 *   If d_aggRes[i] (proposed dist) < d_dist_local[i]: update dist, set frontier, signal active.
 *   Note: aggRes already contains proposed dist (dist[neighbor]+1), no +1 needed here.
 */
__global__ void bfs_update_push_kernel(
    int*        __restrict__ d_dist_local,
    bool*       __restrict__ d_frontier,
    bool*       __restrict__ d_any_active,
    const int*  __restrict__ d_aggRes,
    int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    int proposed = d_aggRes[i];
    if (proposed >= d_dist_local[i]) {
        d_frontier[i] = false;
        return;
    }

    d_dist_local[i] = proposed;
    d_frontier[i]   = true;
    *d_any_active   = true;  // monotone write (false→true), no race condition
}

/* ================================================================
 * Graph I/O
 * ================================================================ */
static void read_graph(const string& path,
                       vector<int>& row_ptr,
                       vector<int>& columns,
                       int& n_verts,
                       int& n_edges)
{
    auto read_bin = [&](const string& fpath, vector<int>& out) {
        ifstream f(fpath, ios::binary | ios::ate);
        if (!f) { cerr << "Cannot open " << fpath << "\n"; exit(1); }
        streamsize sz = f.tellg();
        if (sz % (streamsize)sizeof(int) != 0) {
            cerr << "File not int-aligned: " << fpath << "\n"; exit(1);
        }
        f.seekg(0);
        out.resize(sz / sizeof(int));
        f.read(reinterpret_cast<char*>(out.data()), sz);
    };

    read_bin(path + "/csr_vlist.bin", row_ptr);
    read_bin(path + "/csr_elist.bin", columns);
    n_verts = (int)row_ptr.size() - 1;
    n_edges = (int)columns.size();
}

/* ================================================================
 * Graph partition helpers
 * ================================================================ */

/* EBP: Edge-Balanced Partition – contiguous vertex ranges */
static void ebp(const vector<int>& row_ptr,
                int n_verts, int n_edges, int nparts,
                vector<int>& partition)
{
    partition.assign(n_verts, 0);
    if (nparts <= 1) return;

    int avg   = n_edges / nparts;
    int extra = n_edges % nparts;
    int cur_part  = 0;
    int cur_edges = 0;
    int part_limit = avg + (extra > 0 ? 1 : 0);

    for (int i = 0; i < n_verts; ++i) {
        partition[i] = cur_part;
        cur_edges   += row_ptr[i + 1] - row_ptr[i];
        if (cur_edges >= part_limit && cur_part < nparts - 1) {
            ++cur_part;
            cur_edges = 0;
            --extra;
            part_limit = avg + (extra > 0 ? 1 : 0);
        }
    }
}

/* Load pre-computed partition file (one integer per line) */
static void load_partition_file(const string& graph_path, int nranks,
                                int n_verts, vector<int>& partition)
{
    string fpath = graph_path + ".part." + to_string(nranks);
    ifstream fin(fpath);
    if (!fin) {
        cerr << "[Rank " << mpi_rank << "] Cannot open partition file: "
             << fpath << "\n";
        exit(1);
    }
    partition.clear();
    partition.reserve(n_verts);
    string line;
    while (getline(fin, line)) {
        if (!line.empty()) partition.push_back(stoi(line));
    }
    if ((int)partition.size() != n_verts) {
        cerr << "[Rank " << mpi_rank << "] Partition size mismatch: expected "
             << n_verts << " got " << partition.size() << "\n";
        exit(1);
    }
    if (mpi_rank == 0)
        printf("Loaded partition from %s\n", fpath.c_str());
}

/* ================================================================
 * Build push communication plan (edge-level)
 *
 * For each CSR edge i → nb where partition[nb] != partition[i]:
 *   src rank = partition[i], dst rank = partition[nb]
 *   push slot: (global_to_local[i], global_to_local[nb]) stored on src rank
 *
 * global_to_local[v] = position of v among vertices of partition[v] in
 *   iteration order (v = 0, 1, ..., n_verts-1).  Matches build_subgraph_push.
 *
 * out_push_src[k] = local index of source vertex (on this rank)
 * out_push_dst[k] = local index of destination vertex on target rank
 * out_push_seg_off[r] = start index for pushes to rank r
 * ================================================================ */
static void build_push_comm_plan(
    const vector<int>& row_ptr,
    const vector<int>& columns,
    const vector<int>& partition,
    int n_verts, int n_edges, int nranks,
    /* outputs for this rank */
    vector<int>& out_push_src,
    vector<int>& out_push_dst,
    vector<size_t>& out_push_seg_off,
    /* max recv edges across all per-dst-rank senders to this rank */
    size_t& out_max_recv_edges)
{
    /* Build global_to_local: for each vertex v, its local index on partition[v] */
    vector<int> global_to_local(n_verts);
    {
        vector<int> rank_counter(nranks, 0);
        for (int v = 0; v < n_verts; ++v)
            global_to_local[v] = rank_counter[partition[v]]++;
    }

    /* Count cross-partition send edges from each rank to each other rank */
    /* We only need counts to set up recv size; then build per-rank lists for mpi_rank */
    vector<vector<int>> send_src(nranks);   // indexed by dst_rank, stores src_local
    vector<vector<int>> send_dst(nranks);   // indexed by dst_rank, stores dst_local

    /* Pass 1: count cross-partition edges originating from mpi_rank */
    for (int v = 0; v < n_verts; ++v) {
        if (partition[v] != mpi_rank) continue;
        int src_local = global_to_local[v];
        for (int e = row_ptr[v]; e < row_ptr[v + 1]; ++e) {
            int nb = columns[e];
            int dst_rank = partition[nb];
            if (dst_rank != mpi_rank) {
                int dst_local = global_to_local[nb];
                send_src[dst_rank].push_back(src_local);
                send_dst[dst_rank].push_back(dst_local);
            }
        }
    }

    /* Build output arrays ordered by dst rank */
    out_push_seg_off.resize(nranks + 1, 0);
    out_push_src.clear();
    out_push_dst.clear();
    for (int r = 0; r < nranks; ++r) {
        out_push_seg_off[r] = out_push_src.size();
        for (int k = 0; k < (int)send_src[r].size(); ++k) {
            out_push_src.push_back(send_src[r][k]);
            out_push_dst.push_back(send_dst[r][k]);
        }
    }
    out_push_seg_off[nranks] = out_push_src.size();

    /* Exchange send counts to determine max_recv_edges */
    /* h_send_count[r] = #push edges this rank sends to rank r */
    vector<int> h_send_count(nranks), h_recv_count(nranks);
    for (int r = 0; r < nranks; ++r)
        h_send_count[r] = (int)send_src[r].size();
    CHECK_MPI(MPI_Alltoall(h_send_count.data(), 1, MPI_INT,
                           h_recv_count.data(), 1, MPI_INT, MPI_COMM_WORLD));

    out_max_recv_edges = 0;
    for (int r = 0; r < nranks; ++r)
        out_max_recv_edges += (size_t)h_recv_count[r];
}

/* ================================================================
 * Build local subgraph with push-specific d_col_local_idx
 * ================================================================ */
static SubGraph build_subgraph_push(const vector<int>& g_row_ptr,
                                    const vector<int>& g_columns,
                                    const vector<int>& partition,
                                    const vector<int>& global_to_local,
                                    int n_global,
                                    int subgraph_rank)
{
    SubGraph sg{};
    sg.n_global = n_global;

    /* 1. Collect local vertices */
    vector<int> local_vertices;
    for (int v = 0; v < n_global; ++v)
        if (partition[v] == subgraph_rank)
            local_vertices.push_back(v);

    sg.n_local = (int)local_vertices.size();

    /* 2. Build local CSR */
    vector<int> local_row_ptr(sg.n_local + 1, 0);
    vector<int> local_cols;
    vector<int> col_local_idx;

    for (int i = 0; i < sg.n_local; ++i) {
        int gv = local_vertices[i];
        for (int e = g_row_ptr[gv]; e < g_row_ptr[gv + 1]; ++e) {
            int nb = g_columns[e];
            local_cols.push_back(nb);
            /* local index of nb on subgraph_rank, or -1 if cross-partition */
            col_local_idx.push_back(
                (partition[nb] == subgraph_rank) ? global_to_local[nb] : -1);
        }
        local_row_ptr[i + 1] = (int)local_cols.size();
    }

    sg.total_local_edges = (int)local_cols.size();

    /* 3. Upload to device */
    CHECK_CUDA(cudaMalloc(&sg.d_row_ptr, (sg.n_local + 1) * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(sg.d_row_ptr, local_row_ptr.data(),
                          (sg.n_local + 1) * sizeof(int), cudaMemcpyHostToDevice));

    if (sg.total_local_edges > 0) {
        CHECK_CUDA(cudaMalloc(&sg.d_columns, (size_t)sg.total_local_edges * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_columns, local_cols.data(),
                              (size_t)sg.total_local_edges * sizeof(int),
                              cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMalloc(&sg.d_col_local_idx,
                              (size_t)sg.total_local_edges * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_col_local_idx, col_local_idx.data(),
                              (size_t)sg.total_local_edges * sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    if (sg.n_local > 0) {
        CHECK_CUDA(cudaMalloc(&sg.d_local_vertices, sg.n_local * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_local_vertices, local_vertices.data(),
                              sg.n_local * sizeof(int), cudaMemcpyHostToDevice));
    }

    return sg;
}

static void free_subgraph(SubGraph& sg) {
    if (sg.d_row_ptr)        cudaFree(sg.d_row_ptr);
    if (sg.d_columns)        cudaFree(sg.d_columns);
    if (sg.d_col_local_idx)  cudaFree(sg.d_col_local_idx);
    if (sg.d_local_vertices) cudaFree(sg.d_local_vertices);
}

/* ================================================================
 * Allocate BFS state (push variant — no d_dist_global)
 * ================================================================ */
static BFSState alloc_bfs_state(const SubGraph& sg, cudaStream_t stream)
{
    BFSState s{};
    CHECK_CUDA(cudaMalloc(&s.d_dist_local, (size_t)sg.n_local * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&s.d_aggRes,     (size_t)sg.n_local * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&s.d_frontier,   (size_t)sg.n_local * sizeof(bool)));
    CHECK_CUDA(cudaMalloc(&s.d_any_active, 1));

    CHECK_CUDA(cudaMemsetAsync(s.d_dist_local, 0x3f, sg.n_local * sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(s.d_aggRes,     0x3f, sg.n_local * sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(s.d_frontier,   0,    sg.n_local * sizeof(bool), stream));
    CHECK_CUDA(cudaMemsetAsync(s.d_any_active, 0,    1, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return s;
}

static void free_bfs_state(BFSState& s) {
    if (s.d_dist_local) cudaFree(s.d_dist_local);
    if (s.d_aggRes)     cudaFree(s.d_aggRes);
    if (s.d_frontier)   cudaFree(s.d_frontier);
    if (s.d_any_active) cudaFree(s.d_any_active);
}

/* ================================================================
 * Allocate push communication buffers
 * ================================================================ */
static PushCommBuffers alloc_push_comm_buffers(
    const vector<int>& push_src,
    const vector<int>& push_dst,
    const vector<size_t>& push_seg_off,
    size_t max_recv_edges)
{
    PushCommBuffers b{};
    b.max_push_edges = push_src.size();
    b.max_recv_edges = max_recv_edges;
    b.push_seg_off   = push_seg_off;

    CHECK_CUDA(cudaStreamCreate(&b.stream));

    if (b.max_push_edges > 0) {
        CHECK_CUDA(cudaMalloc(&b.d_push_src_local,
                              b.max_push_edges * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_push_dst_local,
                              b.max_push_edges * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_push_proposed,
                              b.max_push_edges * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_push_active,
                              b.max_push_edges * sizeof(bool)));
        CHECK_CUDA(cudaMalloc(&b.d_dyn_send_dst,
                              b.max_push_edges * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_dyn_send_dist,
                              b.max_push_edges * sizeof(int)));

        CHECK_CUDA(cudaMemcpy(b.d_push_src_local, push_src.data(),
                              b.max_push_edges * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(b.d_push_dst_local, push_dst.data(),
                              b.max_push_edges * sizeof(int), cudaMemcpyHostToDevice));
    }

    if (b.max_recv_edges > 0) {
        CHECK_CUDA(cudaMalloc(&b.d_dyn_recv_dst,
                              b.max_recv_edges * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_dyn_recv_dist,
                              b.max_recv_edges * sizeof(int)));
    }

    CHECK_CUDA(cudaMallocHost(&b.h_send_count,  mpi_nranks * sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&b.h_recv_count,  mpi_nranks * sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&b.h_send_offset, mpi_nranks * sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&b.h_recv_offset, mpi_nranks * sizeof(int)));

    return b;
}

static void free_push_comm_buffers(PushCommBuffers& b) {
    if (b.d_push_src_local) cudaFree(b.d_push_src_local);
    if (b.d_push_dst_local) cudaFree(b.d_push_dst_local);
    if (b.d_push_proposed)  cudaFree(b.d_push_proposed);
    if (b.d_push_active)    cudaFree(b.d_push_active);
    if (b.d_dyn_send_dst)   cudaFree(b.d_dyn_send_dst);
    if (b.d_dyn_send_dist)  cudaFree(b.d_dyn_send_dist);
    if (b.d_dyn_recv_dst)   cudaFree(b.d_dyn_recv_dst);
    if (b.d_dyn_recv_dist)  cudaFree(b.d_dyn_recv_dist);
    if (b.h_send_count)     cudaFreeHost(b.h_send_count);
    if (b.h_recv_count)     cudaFreeHost(b.h_recv_count);
    if (b.h_send_offset)    cudaFreeHost(b.h_send_offset);
    if (b.h_recv_offset)    cudaFreeHost(b.h_recv_offset);
    if (b.stream)           cudaStreamDestroy(b.stream);
}

/* ================================================================
 * NCCL communicator init
 * ================================================================ */
static ncclComm_t init_nccl(int device_id)
{
    ncclUniqueId uid;
    if (mpi_rank == 0) CHECK_NCCL(ncclGetUniqueId(&uid));
    CHECK_MPI(MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, MPI_COMM_WORLD));

    ncclComm_t comm;
    CHECK_CUDA(cudaSetDevice(device_id));
    CHECK_NCCL(ncclCommInitRank(&comm, mpi_nranks, uid, mpi_rank));
    return comm;
}

/* ================================================================
 * Compact push sends using Thrust copy_if with stencil
 *
 * For each destination rank r, copies (dst_local, proposed_dist) pairs
 * where d_push_active[k] == true into compacted output arrays.
 * Fills b.h_send_count[] with per-rank compacted counts.
 * ================================================================ */
struct IsTrue {
    __device__ bool operator()(bool v) const { return v; }
};

static void compact_push_sends(PushCommBuffers& b,
                                const BFSState& bfs,
                                cudaStream_t stream)
{
    /* Gather proposed distances: d_push_proposed[k] = dist[src]+1 */
    if (b.max_push_edges > 0) {
        int grid = ((int)b.max_push_edges + 255) / 256;
        gather_proposed_dist_kernel<<<grid, 256, 0, stream>>>(
            bfs.d_dist_local, b.d_push_src_local,
            b.d_push_proposed, (int)b.max_push_edges);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    /* Per-rank compact using Thrust */
    size_t out_off = 0;
    for (int r = 0; r < mpi_nranks; ++r) {
        size_t seg_start = b.push_seg_off[r];
        size_t seg_end   = b.push_seg_off[r + 1];
        int    seg_len   = (int)(seg_end - seg_start);

        if (seg_len == 0) {
            b.h_send_count[r] = 0;
            continue;
        }

        /* Input iterators: zip (push_dst_local, push_proposed) */
        auto in_begin = thrust::make_zip_iterator(thrust::make_tuple(
            b.d_push_dst_local + seg_start,
            b.d_push_proposed  + seg_start));
        auto in_end = in_begin + seg_len;

        /* Output iterators */
        auto out_begin = thrust::make_zip_iterator(thrust::make_tuple(
            b.d_dyn_send_dst  + out_off,
            b.d_dyn_send_dist + out_off));

        auto stencil_begin = b.d_push_active + seg_start;

        auto out_end = thrust::copy_if(
            thrust::cuda::par.on(stream),
            in_begin, in_end, stencil_begin,
            out_begin, IsTrue());

        int count = (int)(out_end - out_begin);
        b.h_send_count[r] = count;
        out_off += count;
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
}

/* ================================================================
 * Collect and print BFS results (rank 0 gathers all)
 * ================================================================ */
static void print_bfs_results(const SubGraph& sg, const BFSState& bfs,
                              int source, int n_global, int k)
{
    vector<int> h_dist_local(sg.n_local, BFS_INF);
    vector<int> h_local_vertices(sg.n_local);
    if (sg.n_local > 0) {
        CHECK_CUDA(cudaMemcpy(h_dist_local.data(), bfs.d_dist_local,
                              sg.n_local * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_local_vertices.data(), sg.d_local_vertices,
                              sg.n_local * sizeof(int), cudaMemcpyDeviceToHost));
    }

    vector<int> all_counts(mpi_nranks);
    int my_count = sg.n_local;
    CHECK_MPI(MPI_Gather(&my_count, 1, MPI_INT,
                         all_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD));

    vector<int> global_ids, global_dist;
    vector<int> displs(mpi_nranks, 0);

    if (mpi_rank == 0) {
        int total = 0;
        for (int c : all_counts) total += c;
        global_ids .resize(total);
        global_dist.resize(total);
        for (int r = 1; r < mpi_nranks; ++r)
            displs[r] = displs[r - 1] + all_counts[r - 1];
    }

    CHECK_MPI(MPI_Gatherv(h_local_vertices.data(), my_count, MPI_INT,
                          global_ids.data(), all_counts.data(), displs.data(),
                          MPI_INT, 0, MPI_COMM_WORLD));
    CHECK_MPI(MPI_Gatherv(h_dist_local.data(), my_count, MPI_INT,
                          global_dist.data(), all_counts.data(), displs.data(),
                          MPI_INT, 0, MPI_COMM_WORLD));

    if (mpi_rank == 0) {
        int total = (int)global_ids.size();

        vector<int> dist_by_id(n_global, BFS_INF);
        for (int i = 0; i < total; ++i)
            dist_by_id[global_ids[i]] = global_dist[i];

        int reachable = 0;
        int max_dist  = 0;
        for (int v = 0; v < n_global; ++v) {
            if (dist_by_id[v] != BFS_INF) {
                reachable++;
                max_dist = max(max_dist, dist_by_id[v]);
            }
        }

        printf("\n=== BFS Results (source=%d) ===\n", source);
        printf("  Reachable vertices: %d / %d\n", reachable, n_global);
        printf("  Max distance (eccentricity): %d\n", max_dist);

        k = min(k, total);
        vector<int> order(total);
        iota(order.begin(), order.end(), 0);
        sort(order.begin(), order.end(), [&](int a, int b) {
            return global_dist[a] < global_dist[b];
        });

        printf("  First %d vertices by BFS distance:\n", k);
        for (int i = 0; i < k; ++i) {
            int idx = order[i];
            int d   = global_dist[idx];
            if (d == BFS_INF) break;
            printf("    vertex %7d  dist = %d\n", global_ids[idx], d);
        }
    }
}

/* ================================================================
 * Frontier edge-count functor (used with thrust::transform_reduce)
 * ================================================================ */
struct FrontierEdgeCount {
    const bool* frontier;
    const int*  row_ptr;
    __device__ long long operator()(int i) const {
        return frontier[i] ? (long long)(row_ptr[i + 1] - row_ptr[i]) : 0LL;
    }
};

/* ================================================================
 * main
 * ================================================================ */
int main(int argc, char** argv)
{
    CHECK_MPI(MPI_Init(&argc, &argv));
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank));
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &mpi_nranks));

    /* ---------- parse arguments ---------- */
    if (argc < 3) {
        if (mpi_rank == 0) {
            fprintf(stderr,
                "Usage: mpirun -n <G> %s <graph_path> <source_vertex> [--partition=file|ebp]\n"
                "  graph_path      : directory containing csr_vlist.bin / csr_elist.bin\n"
                "  source_vertex   : BFS source vertex (global ID)\n"
                "  --partition=file: load partition from <graph_path>.part.<G>\n"
                "  --partition=ebp : Edge-Balanced Partition (default)\n",
                argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    string graph_path       = argv[1];
    int    source           = atoi(argv[2]);
    string partition_method = "ebp";

    for (int i = 3; i < argc; ++i) {
        string arg = argv[i];
        if (arg.find("--partition=") == 0)
            partition_method = arg.substr(12);
    }

    /* ---------- GPU assignment (rank i → GPU i) ---------- */
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    int device_id = mpi_rank % device_count;
    CHECK_CUDA(cudaSetDevice(device_id));

    if (mpi_rank == 0) {
        printf("========================================\n");
        printf("Multi-GPU BFS (Push)\n");
        printf("  Graph     : %s\n", graph_path.c_str());
        printf("  Ranks/GPUs: %d\n", mpi_nranks);
        printf("  Source    : %d\n", source);
        printf("  Partition : %s\n", partition_method.c_str());
        printf("========================================\n");
    }
    printf("[Rank %d] using GPU %d\n", mpi_rank, device_id);
    MPI_Barrier(MPI_COMM_WORLD);

    /* ---------- read graph ---------- */
    vector<int> row_ptr, columns;
    int n_verts = 0, n_edges = 0;
    read_graph(graph_path, row_ptr, columns, n_verts, n_edges);

    if (mpi_rank == 0)
        printf("Graph: %d vertices, %d edges\n", n_verts, n_edges);

    if (source < 0 || source >= n_verts) {
        if (mpi_rank == 0)
            fprintf(stderr, "Error: source vertex %d out of range [0, %d)\n",
                    source, n_verts);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* ---------- partition ---------- */
    vector<int> partition;
    if (partition_method == "file")
        load_partition_file(graph_path, mpi_nranks, n_verts, partition);
    else
        ebp(row_ptr, n_verts, n_edges, mpi_nranks, partition);

    if (mpi_rank == 0) {
        vector<int> part_sizes(mpi_nranks, 0);
        for (int v : partition) part_sizes[v]++;
        printf("Partition sizes: ");
        for (int r = 0; r < mpi_nranks; ++r) printf("%d ", part_sizes[r]);
        printf("\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* ---------- build global_to_local mapping ---------- */
    /* global_to_local[v] = local index of v within its partition's vertex list.
     * Matches the order that build_subgraph_push collects vertices (v = 0..n_verts-1). */
    vector<int> global_to_local(n_verts);
    {
        vector<int> rank_counter(mpi_nranks, 0);
        for (int v = 0; v < n_verts; ++v)
            global_to_local[v] = rank_counter[partition[v]]++;
    }

    /* ---------- build push communication plan ---------- */
    if (mpi_rank == 0) printf("Building push communication plan...\n");

    vector<int>    push_src, push_dst;
    vector<size_t> push_seg_off;
    size_t         max_recv_edges = 0;

    build_push_comm_plan(row_ptr, columns, partition, n_verts, n_edges, mpi_nranks,
                         push_src, push_dst, push_seg_off, max_recv_edges);

    if (mpi_rank == 0) {
        /* Sum cross-partition edges across all ranks (approximate via local counts) */
        long long local_push = (long long)push_src.size();
        long long total_push = 0;
        MPI_Reduce(&local_push, &total_push, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        printf("Total cross-partition push edges: %lld\n", total_push);
    } else {
        long long local_push = (long long)push_src.size();
        MPI_Reduce(&local_push, nullptr, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* ---------- build local subgraph ---------- */
    if (mpi_rank == 0) printf("Building subgraphs...\n");
    SubGraph sg = build_subgraph_push(row_ptr, columns, partition, global_to_local,
                                      n_verts, mpi_rank);
    printf("[Rank %d] subgraph: %d local vertices, %d local edges, %zu cross-partition push edges\n",
           mpi_rank, sg.n_local, sg.total_local_edges, push_src.size());
    MPI_Barrier(MPI_COMM_WORLD);

    /* ---------- NCCL init ---------- */
    ncclComm_t nccl_comm = init_nccl(device_id);

    /* ---------- allocate buffers ---------- */
    PushCommBuffers buf = alloc_push_comm_buffers(push_src, push_dst,
                                                   push_seg_off, max_recv_edges);
    BFSState        bfs = alloc_bfs_state(sg, buf.stream);

    /* ---------- initialize BFS ---------- */
    if (sg.n_local > 0) {
        int grid = (sg.n_local + 255) / 256;
        init_dist_push_kernel<<<grid, 256, 0, buf.stream>>>(
            bfs.d_dist_local, bfs.d_frontier,
            sg.d_local_vertices, source, sg.n_local);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(buf.stream));

    /* ---------- BFS main loop ---------- */
    if (mpi_rank == 0)
        printf("\nRunning BFS (push) from source %d...\n", source);

    cudaEvent_t ev0, ev1, ev2, ev3, ev4;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventCreate(&ev2));
    CHECK_CUDA(cudaEventCreate(&ev3));
    CHECK_CUDA(cudaEventCreate(&ev4));

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    double total_comm_ms    = 0.0;
    double total_compute_ms = 0.0;
    double total_memset_ms  = 0.0;
    double total_push_ms    = 0.0;
    double total_apply_ms   = 0.0;
    double total_bfsupd_ms  = 0.0;

    bool h_global_active = true;
    int  level           = 0;
    const int BLOCK = 256;

    if (mpi_rank == 0)
        printf("%-6s  %12s  %16s  %10s  %10s  %10s  %10s\n",
               "Level", "frontier_nodes", "frontier_edges",
               "comm_ms", "compute_ms", "sent", "recv");

    while (h_global_active) {
        MPI_Barrier(MPI_COMM_WORLD);
        auto t0 = chrono::high_resolution_clock::now();

        cudaStream_t s = buf.stream;

        /* ── frontier stats ── */
        int local_frontier_nodes = 0;
        long long local_frontier_edges = 0LL;
        if (sg.n_local > 0) {
            local_frontier_nodes = (int)thrust::count(
                thrust::cuda::par.on(s),
                bfs.d_frontier, bfs.d_frontier + sg.n_local, true);
            local_frontier_edges = thrust::transform_reduce(
                thrust::cuda::par.on(s),
                thrust::counting_iterator<int>(0),
                thrust::counting_iterator<int>(sg.n_local),
                FrontierEdgeCount{bfs.d_frontier, sg.d_row_ptr},
                0LL, thrust::plus<long long>());
        }
        int g_frontier_nodes = 0;
        long long g_frontier_edges = 0LL;
        CHECK_MPI(MPI_Allreduce(&local_frontier_nodes, &g_frontier_nodes,
                                1, MPI_INT, MPI_SUM, MPI_COMM_WORLD));
        CHECK_MPI(MPI_Allreduce(&local_frontier_edges, &g_frontier_edges,
                                1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD));

        /* ── comm: mark active push edges ── */
        if (buf.max_push_edges > 0) {
            int grid = ((int)buf.max_push_edges + BLOCK - 1) / BLOCK;
            mark_push_edges_kernel<<<grid, BLOCK, 0, s>>>(
                buf.d_push_active, bfs.d_frontier,
                buf.d_push_src_local, (int)buf.max_push_edges);
            CHECK_CUDA(cudaGetLastError());
        }

        /* ── comm: compact push sends (gather proposed dist + copy_if) ── */
        compact_push_sends(buf, bfs, s);

        /* ── comm: MPI_Alltoall count exchange ── */
        CHECK_MPI(MPI_Alltoall(buf.h_send_count, 1, MPI_INT,
                               buf.h_recv_count, 1, MPI_INT, MPI_COMM_WORLD));

        buf.h_send_offset[0] = 0;
        buf.h_recv_offset[0] = 0;
        for (int r = 1; r < mpi_nranks; ++r) {
            buf.h_send_offset[r] = buf.h_send_offset[r - 1] + buf.h_send_count[r - 1];
            buf.h_recv_offset[r] = buf.h_recv_offset[r - 1] + buf.h_recv_count[r - 1];
        }
        int total_recv = buf.h_recv_offset[mpi_nranks - 1] + buf.h_recv_count[mpi_nranks - 1];

        /* ── comm: NCCL dynamic all-to-all (dst_local + proposed_dist) ── */
        CHECK_NCCL(ncclGroupStart());
        for (int r = 0; r < mpi_nranks; ++r) {
            if (buf.h_send_count[r] > 0) {
                CHECK_NCCL(ncclSend(buf.d_dyn_send_dst  + buf.h_send_offset[r],
                                    buf.h_send_count[r], ncclInt32, r, nccl_comm, s));
                CHECK_NCCL(ncclSend(buf.d_dyn_send_dist + buf.h_send_offset[r],
                                    buf.h_send_count[r], ncclInt32, r, nccl_comm, s));
            }
        }
        for (int r = 0; r < mpi_nranks; ++r) {
            if (buf.h_recv_count[r] > 0) {
                CHECK_NCCL(ncclRecv(buf.d_dyn_recv_dst  + buf.h_recv_offset[r],
                                    buf.h_recv_count[r], ncclInt32, r, nccl_comm, s));
                CHECK_NCCL(ncclRecv(buf.d_dyn_recv_dist + buf.h_recv_offset[r],
                                    buf.h_recv_count[r], ncclInt32, r, nccl_comm, s));
            }
        }
        CHECK_NCCL(ncclGroupEnd());
        CHECK_CUDA(cudaStreamSynchronize(s));

        auto t1 = chrono::high_resolution_clock::now();
        double level_comm_ms = chrono::duration<double, milli>(t1 - t0).count();
        total_comm_ms += level_comm_ms;

        auto t2 = chrono::high_resolution_clock::now();

        /* ── compute: reset aggRes ── */
        CHECK_CUDA(cudaEventRecord(ev0, s));
        CHECK_CUDA(cudaMemsetAsync(bfs.d_aggRes, 0x3f, sg.n_local * sizeof(int), s));
        CHECK_CUDA(cudaEventRecord(ev1, s));

        /* ── compute: push local frontier edges ── */
        if (sg.n_local > 0) {
            int grid = (sg.n_local + BLOCK - 1) / BLOCK;
            push_local_kernel<<<grid, BLOCK, 0, s>>>(
                sg.d_row_ptr, sg.d_col_local_idx,
                bfs.d_frontier, bfs.d_dist_local, bfs.d_aggRes, sg.n_local);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaEventRecord(ev2, s));

        /* ── compute: apply received cross-partition pushes ── */
        if (total_recv > 0) {
            int grid = (total_recv + BLOCK - 1) / BLOCK;
            apply_recv_push_kernel<<<grid, BLOCK, 0, s>>>(
                bfs.d_aggRes, buf.d_dyn_recv_dst, buf.d_dyn_recv_dist, total_recv);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaEventRecord(ev3, s));

        /* ── compute: update distances and frontier ── */
        CHECK_CUDA(cudaMemsetAsync(bfs.d_any_active, 0, 1, s));
        if (sg.n_local > 0) {
            int grid = (sg.n_local + BLOCK - 1) / BLOCK;
            bfs_update_push_kernel<<<grid, BLOCK, 0, s>>>(
                bfs.d_dist_local, bfs.d_frontier, bfs.d_any_active,
                bfs.d_aggRes, sg.n_local);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaEventRecord(ev4, s));
        CHECK_CUDA(cudaStreamSynchronize(s));

        auto t3 = chrono::high_resolution_clock::now();
        total_compute_ms += chrono::duration<double, milli>(t3 - t2).count();

        /* Fine-grained timing (rank 0 only) */
        double level_compute_ms = 0.0;
        if (mpi_rank == 0) {
            float ms01 = 0, ms12 = 0, ms23 = 0, ms34 = 0, ms04 = 0;
            CHECK_CUDA(cudaEventElapsedTime(&ms01, ev0, ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms12, ev1, ev2));
            CHECK_CUDA(cudaEventElapsedTime(&ms23, ev2, ev3));
            CHECK_CUDA(cudaEventElapsedTime(&ms34, ev3, ev4));
            CHECK_CUDA(cudaEventElapsedTime(&ms04, ev0, ev4));
            total_memset_ms += ms01;
            total_push_ms   += ms12;
            total_apply_ms  += ms23;
            total_bfsupd_ms += ms34;
            level_compute_ms = (double)ms04;
        }

        /* ── convergence check ── */
        bool h_any_active = false;
        CHECK_CUDA(cudaMemcpy(&h_any_active, bfs.d_any_active, 1,
                              cudaMemcpyDeviceToHost));
        CHECK_MPI(MPI_Allreduce(&h_any_active, &h_global_active, 1,
                                MPI_C_BOOL, MPI_LOR, MPI_COMM_WORLD));
        MPI_Barrier(MPI_COMM_WORLD);

        if (mpi_rank == 0) {
            int total_sent_global = 0;
            for (int r = 0; r < mpi_nranks; ++r) total_sent_global += buf.h_send_count[r];
            printf("%-6d  %12d  %16lld  %10.3f  %10.3f  %10d  %10d\n",
                   level, g_frontier_nodes, g_frontier_edges,
                   level_comm_ms, level_compute_ms,
                   total_sent_global, total_recv);
        }
        ++level;
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaEventDestroy(ev2));
    CHECK_CUDA(cudaEventDestroy(ev3));
    CHECK_CUDA(cudaEventDestroy(ev4));

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_end = chrono::high_resolution_clock::now();
    double total_ms = chrono::duration<double, milli>(t_end - t_start).count();

    /* ---------- timing summary ---------- */
    double g_comm_ms, g_compute_ms, g_total_ms;
    MPI_Reduce(&total_comm_ms,    &g_comm_ms,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_compute_ms, &g_compute_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_ms,         &g_total_ms,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (mpi_rank == 0) {
        printf("\n========================================\n");
        printf("Timing over %d BFS levels (max across ranks)\n", level);
        printf("  Communication total : %.2f ms  (avg %.3f ms/level)\n",
               g_comm_ms,    level > 0 ? g_comm_ms    / level : 0.0);
        printf("  Computation  total  : %.2f ms  (avg %.3f ms/level)\n",
               g_compute_ms, level > 0 ? g_compute_ms / level : 0.0);
        printf("  Wall-clock   total  : %.2f ms\n", g_total_ms);
        printf("----------------------------------------\n");
        printf("  [Fine-grained breakdown, rank 0 GPU]\n");
        printf("  ├─ memset(aggRes)    : %.3f ms/level\n",
               level > 0 ? total_memset_ms / level : 0.0);
        printf("  ├─ push_local       : %.3f ms/level\n",
               level > 0 ? total_push_ms   / level : 0.0);
        printf("  ├─ apply_recv_push  : %.3f ms/level\n",
               level > 0 ? total_apply_ms  / level : 0.0);
        printf("  └─ bfs_update       : %.3f ms/level\n",
               level > 0 ? total_bfsupd_ms / level : 0.0);
        printf("========================================\n");
    }

    /* ---------- print results ---------- */
    print_bfs_results(sg, bfs, source, n_verts, 20);

    /* ---------- cleanup ---------- */
    free_push_comm_buffers(buf);
    free_bfs_state(bfs);
    free_subgraph(sg);
    CHECK_NCCL(ncclCommDestroy(nccl_comm));

    MPI_Finalize();
    return EXIT_SUCCESS;
}
