/*
 * bfs_multigpu.cu
 * Multi-GPU BFS using MPI + NCCL
 *
 * Design overview
 * ───────────────
 *  • One MPI rank per GPU (process-per-device model).
 *  • Graph partition: EBP (Edge-Balanced Partition).
 *    Optional: --partition=file reads a pre-computed .part.<n> file.
 *  • Each rank builds a local CSR subgraph (local vertex rows, global column IDs).
 *  • Communication pattern: dynamic irregular all-to-all P2P via NCCL.
 *    - Cross-partition edges require source vertex distance to be available
 *      on the destination rank for segment-min aggregation.
 *    - Static send/recv index lists pre-computed once at init.
 *    - Each BFS level only communicates frontier vertices (dynamic size).
 *    - Two NCCL sends per dst: pos array + dist array (compact representation).
 *  • Computation: hybrid V5 segment-min (adapted from segment_reduce_all.cu).
 *    - d_dist_global[v] = current best distance for vertex v (global-indexed, size N)
 *    - segment-min over local CSR rows → aggRes[local_i] = min dist[neighbor]
 *      · small vertices (degree < 32): one thread → direct write, no atomic
 *      · large vertices (degree ≥ 32): warp-strided access + shuffle min reduce + atomicMin
 *    - BFS update: if aggRes[i]+1 < dist_local[i], update dist_local and set frontier
 *  • Convergence: frontier empty across all ranks (MPI_Allreduce LOR).
 *
 * Usage:
 *   mpirun -n <G> ./bfs_multigpu <graph_path> <source_vertex> [--partition=file|ebp]
 *
 * Example:
 *   mpirun -n 4 ./bfs_multigpu /data/lj 0
 *   mpirun -n 4 ./bfs_multigpu /data/lj 0 --partition=file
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
#include <set>
#include <string>
#include <vector>

using namespace std;

/* ================================================================
 * Global MPI state
 * ================================================================ */
static int mpi_rank  = -1;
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

/* Communication plan: identical layout to pagerank_multigpu.cu */
struct CommPlan {
    vector<vector<int>>    send_counts;   // [src][dst]
    vector<vector<size_t>> send_offsets;  // [src][dst] offset inside send buffer
    vector<vector<size_t>> recv_offsets;  // [dst][src] offset inside recv buffer
    vector<size_t>         recv_totals;   // total elements each rank receives
};

/* Per-rank local subgraph (all device pointers) */
struct SubGraph {
    int  n_local;              // number of local vertices
    int  n_global;             // total graph vertex count

    int*  d_row_ptr;           // size n_local+1, local CSR row pointers
    int*  d_columns;           // global vertex IDs of all local edges
    int*  d_local_vertices;    // global IDs of each local vertex (size n_local)
    int*  d_out_degrees;       // out-degree of each local vertex (size n_local)

    /* V5 hybrid segment-min fields */
    int   small_count;         // vertices with degree < V5_WARP_THRESHOLD
    int   v5_warp_total;       // total warps for large vertices
    int   edges_per_warp;      // edges assigned to each warp (128)
    int*  d_small_nodes;       // local indices of small-degree vertices
    int*  d_v5_warp_map;       // warp → local vertex index
    int*  d_v5_warp_start;     // first warp offset per local vertex (size n_local)
};

/* BFS algorithm state (device arrays) */
struct BFSState {
    int*  d_dist_global;  // [n_global] all vertex distances, init BFS_INF, source=0
    int*  d_dist_local;   // [n_local]  this rank's authoritative distances
    int*  d_aggRes;       // [n_local]  segment-min workspace, reset each level
    bool* d_frontier;     // [n_local]  current frontier membership flags
    bool* d_any_active;   // [1]        convergence check flag
};

/* Dynamic communication buffers for BFS */
struct DynCommBuffers {
    /* Static: pre-computed once at init, never change */
    int*  d_send_id;          // [max_send] global vertex ID for each potential send slot
    int*  d_recv_id;          // [max_recv] global vertex ID for each potential recv slot
    int*  d_send_local_idx;   // [max_send] local index of send_id[k] on this rank
    int*  d_send_recv_pos;    // [max_send] position in recv buffer at destination
                              //   = plan.recv_offsets[dst][mpi_rank] + (k - send_seg_off[dst])

    /* Dynamic: recomputed each BFS level */
    bool* d_is_frontier_send; // [max_send] is this send slot a frontier vertex?
    int*  d_dyn_send_pos;     // [max_send] compacted recv positions to send
    int*  d_dyn_send_dist;    // [max_send] compacted dist values to send
    int*  d_dyn_recv_pos;     // [max_recv] received recv positions
    int*  d_dyn_recv_dist;    // [max_recv] received dist values

    /* Host pinned: for MPI count exchange */
    int*  h_send_count;       // [nranks]
    int*  h_recv_count;       // [nranks]
    int*  h_send_offset;      // [nranks] prefix sum of send counts
    int*  h_recv_offset;      // [nranks] prefix sum of recv counts

    size_t max_send, max_recv;
    vector<size_t> send_seg_off;  // [nranks+1] segment boundaries in send buffer
    vector<size_t> recv_seg_off;  // [nranks+1] segment boundaries in recv buffer
    cudaStream_t   stream;
};

/* ================================================================
 * GPU kernels
 * ================================================================ */

#define V5_WARP_THRESHOLD  32
#define V5_EDGES_PER_WARP 128

/*
 * segment_min_v5_small
 * One thread per small vertex (degree < V5_WARP_THRESHOLD).
 * Reads from aggData (globally indexed dist array), writes direct (no atomic).
 */
__global__ void segment_min_v5_small(
    const int* __restrict__ rowPtr,
    const int* __restrict__ columns,
    const int* __restrict__ aggData,   // d_dist_global, globally indexed
    int*       __restrict__ aggRes,
    const int* __restrict__ smallNodes,
    int numSmallNodes)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numSmallNodes) return;

    int node  = smallNodes[tid];
    int start = rowPtr[node];
    int end   = rowPtr[node + 1];

    int val = BFS_INF;
    while (start < end) {
        val = min(val, aggData[columns[start]]);
        ++start;
    }
    aggRes[node] = val;  // single thread: direct write, no atomic
}

/*
 * segment_min_v5_large
 * One warp handles up to V5_EDGES_PER_WARP edges via warp-strided access,
 * warp-shuffle min reduce, then atomicMin to aggRes.
 */
__global__ void segment_min_v5_large(
    const int* __restrict__ rowPtr,
    const int* __restrict__ columns,
    const int* __restrict__ aggData,   // d_dist_global, globally indexed
    int*       __restrict__ aggRes,
    const int* __restrict__ warpMap,
    const int* __restrict__ warpStart,
    int numWarp, int vertexNumEachWarp)
{
    int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = threadIdx.x & 31;

    if (warp_id >= numWarp) return;

    int node    = warpMap[warp_id];
    int seg_end = rowPtr[node + 1];
    int warp_id_in_node = warp_id - warpStart[node];

    int warp_base = rowPtr[node] + warp_id_in_node * vertexNumEachWarp;
    int warp_end  = min(warp_base + vertexNumEachWarp, seg_end);

    int val = BFS_INF;
    for (int e = warp_base + lane_id; e < warp_end; e += 32)
        val = min(val, aggData[columns[e]]);

    /* Warp shuffle min reduce */
    for (int offset = 16; offset > 0; offset >>= 1)
        val = min(val, __shfl_down_sync(0xffffffff, val, (unsigned)offset));

    if (lane_id == 0)
        atomicMin(&aggRes[node], val);
}

/*
 * init_dist_kernel
 * Initializes dist_global and dist_local for all local vertices.
 * Remote vertex slots in d_dist_global are pre-filled via cudaMemset(0x3f).
 */
__global__ void init_dist_kernel(
    int*       __restrict__ d_dist_global,
    int*       __restrict__ d_dist_local,
    bool*      __restrict__ d_frontier,
    const int* __restrict__ local_vertices,
    int source, int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    int gid = local_vertices[i];
    bool is_src = (gid == source);
    d_dist_global[gid] = is_src ? 0 : BFS_INF;
    d_dist_local[i]    = is_src ? 0 : BFS_INF;
    d_frontier[i]      = is_src;
}

/*
 * mark_frontier_sends_kernel
 * For each potential send slot k, marks whether it corresponds to a frontier vertex.
 */
__global__ void mark_frontier_sends_kernel(
    bool*       __restrict__ d_is_frontier_send,
    const bool* __restrict__ d_frontier,
    const int*  __restrict__ d_send_local_idx,
    int max_send)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= max_send) return;
    d_is_frontier_send[k] = d_frontier[d_send_local_idx[k]];
}

/*
 * gather_int_kernel
 * Gathers dist values from d_dist_local into a contiguous scratch buffer.
 * dst[i] = src[idx[i]]
 */
__global__ void gather_int_kernel(
    const int* __restrict__ src,
    const int* __restrict__ idx,
    int*       __restrict__ dst,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[idx[i]];
}

/*
 * scatter_received_dist_kernel
 * Scatters received (pos, dist) pairs into d_dist_global using atomicMin.
 * pos[i] is the slot index in the full recv buffer; d_recv_id[pos[i]] gives the global vertex ID.
 */
__global__ void scatter_received_dist_kernel(
    int*       __restrict__ d_dist_global,
    const int* __restrict__ d_dyn_recv_pos,
    const int* __restrict__ d_dyn_recv_dist,
    const int* __restrict__ d_recv_id,
    int total_recv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_recv) return;
    int gid = d_recv_id[d_dyn_recv_pos[i]];
    atomicMin(&d_dist_global[gid], d_dyn_recv_dist[i]);
}

/*
 * bfs_update_kernel
 * Updates distances and frontier for the next BFS level.
 * For each local vertex i:
 *   candidate = aggRes[i]  (min dist among neighbors, or BFS_INF if no neighbor visited)
 *   new_dist  = candidate + 1
 *   If new_dist < dist_local[i]: update dist_local, dist_global, set frontier, signal active
 */
__global__ void bfs_update_kernel(
    int*       __restrict__ d_dist_local,
    int*       __restrict__ d_dist_global,
    bool*      __restrict__ d_frontier,
    bool*      __restrict__ d_any_active,
    const int* __restrict__ d_aggRes,
    const int* __restrict__ d_local_vertices,
    int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    int candidate = d_aggRes[i];
    if (candidate == BFS_INF) {
        d_frontier[i] = false;
        return;
    }

    /* BFS_INF + 1 = 0x3f3f3f40 which is still < INT_MAX, so no overflow */
    int new_dist = candidate + 1;
    if (new_dist < d_dist_local[i]) {
        d_dist_local[i] = new_dist;
        d_dist_global[d_local_vertices[i]] = new_dist;
        d_frontier[i] = true;
        *d_any_active = true;  // safe: monotone write (false→true), no race condition
    } else {
        d_frontier[i] = false;
    }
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
 * Build communication plan
 *
 * For directed edge i → neighbor:
 *   - vertex i is owned by partition[i]  (source rank)
 *   - vertex neighbor is owned by partition[neighbor]  (dest rank)
 *   - dest rank needs vertex i's distance for its segment-min
 *     → source rank must be able to send vertex i's distance to dest rank
 *
 * out_send_ids: global vertex IDs this rank may send, ordered by dst rank
 * out_recv_ids: global vertex IDs this rank may receive, ordered by src rank
 * ================================================================ */
static CommPlan build_comm_plan(const vector<int>& row_ptr,
                                const vector<int>& columns,
                                const vector<int>& partition,
                                int n_verts, int nranks,
                                vector<int>& out_send_ids,
                                vector<int>& out_recv_ids)
{
    CommPlan plan;
    plan.send_counts .assign(nranks, vector<int>   (nranks, 0));
    plan.send_offsets.assign(nranks, vector<size_t>(nranks, 0));
    plan.recv_offsets.assign(nranks, vector<size_t>(nranks, 0));
    plan.recv_totals .assign(nranks, 0);

    /* send_sets[src][dst] = sorted set of global vertex IDs that src sends to dst */
    vector<vector<set<int>>> send_sets(nranks, vector<set<int>>(nranks));

    for (int i = 0; i < n_verts; ++i) {
        int ri = partition[i];
        for (int e = row_ptr[i]; e < row_ptr[i + 1]; ++e) {
            int nb = columns[e];
            int rn = partition[nb];
            if (rn != ri) {
                /* rank ri sends vertex i's distance to rank rn */
                send_sets[ri][rn].insert(i);
            }
        }
    }

    /* Convert sets → sorted vectors, fill send_counts */
    vector<vector<vector<int>>> send_lists(nranks, vector<vector<int>>(nranks));
    for (int src = 0; src < nranks; ++src)
        for (int dst = 0; dst < nranks; ++dst) {
            send_lists[src][dst].assign(send_sets[src][dst].begin(),
                                        send_sets[src][dst].end());
            plan.send_counts[src][dst] = (int)send_lists[src][dst].size();
        }

    /* send_offsets[src][dst] = prefix sum over dst */
    for (int src = 0; src < nranks; ++src) {
        size_t off = 0;
        for (int dst = 0; dst < nranks; ++dst) {
            plan.send_offsets[src][dst] = off;
            off += plan.send_counts[src][dst];
        }
    }

    /* recv_offsets[dst][src] + recv_totals[dst] */
    for (int dst = 0; dst < nranks; ++dst) {
        size_t off = 0;
        for (int src = 0; src < nranks; ++src) {
            plan.recv_offsets[dst][src] = off;
            off += plan.send_counts[src][dst];
        }
        plan.recv_totals[dst] = off;
    }

    /* Extract send/recv index lists for this rank only */
    out_send_ids.clear();
    for (int dst = 0; dst < nranks; ++dst)
        for (int v : send_lists[mpi_rank][dst])
            out_send_ids.push_back(v);

    out_recv_ids.clear();
    for (int src = 0; src < nranks; ++src)
        for (int v : send_lists[src][mpi_rank])
            out_recv_ids.push_back(v);

    return plan;
}

/* ================================================================
 * Build local subgraph
 * ================================================================ */
static SubGraph build_subgraph(const vector<int>& g_row_ptr,
                               const vector<int>& g_columns,
                               const vector<int>& partition,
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

    /* 2. Build local CSR and out_degrees */
    vector<int> local_row_ptr(sg.n_local + 1, 0);
    vector<int> local_cols;
    vector<int> out_degrees(sg.n_local);

    for (int i = 0; i < sg.n_local; ++i) {
        int gv  = local_vertices[i];
        int deg = g_row_ptr[gv + 1] - g_row_ptr[gv];
        out_degrees[i] = deg;
        for (int e = g_row_ptr[gv]; e < g_row_ptr[gv + 1]; ++e)
            local_cols.push_back(g_columns[e]);
        local_row_ptr[i + 1] = (int)local_cols.size();
    }

    /* 3. Build V5 preprocessing: split small/large, build warp maps */
    sg.edges_per_warp = V5_EDGES_PER_WARP;

    vector<int> small_nodes, large_nodes;
    for (int i = 0; i < sg.n_local; ++i) {
        if (out_degrees[i] < V5_WARP_THRESHOLD)
            small_nodes.push_back(i);
        else
            large_nodes.push_back(i);
    }
    sg.small_count = (int)small_nodes.size();

    vector<int> v5_warp_map;
    vector<int> v5_warp_start(sg.n_local, 0);
    int v5_warp_total = 0;
    for (int node : large_nodes) {
        int deg    = out_degrees[node];
        int nwarps = (deg + sg.edges_per_warp - 1) / sg.edges_per_warp;
        v5_warp_start[node] = v5_warp_total;
        for (int k = 0; k < nwarps; ++k)
            v5_warp_map.push_back(node);
        v5_warp_total += nwarps;
    }
    sg.v5_warp_total = v5_warp_total;

    /* 4. Allocate and upload device memory */
    CHECK_CUDA(cudaMalloc(&sg.d_row_ptr, (sg.n_local + 1) * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(sg.d_row_ptr, local_row_ptr.data(),
                          (sg.n_local + 1) * sizeof(int), cudaMemcpyHostToDevice));

    if (!local_cols.empty()) {
        CHECK_CUDA(cudaMalloc(&sg.d_columns, local_cols.size() * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_columns, local_cols.data(),
                              local_cols.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

    if (sg.n_local > 0) {
        CHECK_CUDA(cudaMalloc(&sg.d_local_vertices, sg.n_local * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_local_vertices, local_vertices.data(),
                              sg.n_local * sizeof(int), cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMalloc(&sg.d_out_degrees, sg.n_local * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_out_degrees, out_degrees.data(),
                              sg.n_local * sizeof(int), cudaMemcpyHostToDevice));
    }

    if (sg.small_count > 0) {
        CHECK_CUDA(cudaMalloc(&sg.d_small_nodes, sg.small_count * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_small_nodes, small_nodes.data(),
                              sg.small_count * sizeof(int), cudaMemcpyHostToDevice));
    }

    if (v5_warp_total > 0) {
        CHECK_CUDA(cudaMalloc(&sg.d_v5_warp_map, v5_warp_total * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_v5_warp_map, v5_warp_map.data(),
                              v5_warp_total * sizeof(int), cudaMemcpyHostToDevice));
    }

    if (sg.n_local > 0) {
        CHECK_CUDA(cudaMalloc(&sg.d_v5_warp_start, sg.n_local * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_v5_warp_start, v5_warp_start.data(),
                              sg.n_local * sizeof(int), cudaMemcpyHostToDevice));
    }

    return sg;
}

static void free_subgraph(SubGraph& sg) {
    if (sg.d_row_ptr)        cudaFree(sg.d_row_ptr);
    if (sg.d_columns)        cudaFree(sg.d_columns);
    if (sg.d_local_vertices) cudaFree(sg.d_local_vertices);
    if (sg.d_out_degrees)    cudaFree(sg.d_out_degrees);
    if (sg.d_small_nodes)    cudaFree(sg.d_small_nodes);
    if (sg.d_v5_warp_map)    cudaFree(sg.d_v5_warp_map);
    if (sg.d_v5_warp_start)  cudaFree(sg.d_v5_warp_start);
}

/* ================================================================
 * Allocate BFS state
 * ================================================================ */
static BFSState alloc_bfs_state(const SubGraph& sg, cudaStream_t stream)
{
    BFSState s{};
    CHECK_CUDA(cudaMalloc(&s.d_dist_global, (size_t)sg.n_global * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&s.d_dist_local,  (size_t)sg.n_local  * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&s.d_aggRes,      (size_t)sg.n_local  * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&s.d_frontier,    (size_t)sg.n_local  * sizeof(bool)));
    CHECK_CUDA(cudaMalloc(&s.d_any_active,  1));

    /* Pre-fill entire d_dist_global with BFS_INF (0x3f per byte) */
    CHECK_CUDA(cudaMemsetAsync(s.d_dist_global, 0x3f, sg.n_global * sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(s.d_dist_local,  0x3f, sg.n_local  * sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(s.d_aggRes,      0x3f, sg.n_local  * sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(s.d_frontier,    0,    sg.n_local  * sizeof(bool), stream));
    CHECK_CUDA(cudaMemsetAsync(s.d_any_active,  0,    1, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return s;
}

static void free_bfs_state(BFSState& s) {
    if (s.d_dist_global) cudaFree(s.d_dist_global);
    if (s.d_dist_local)  cudaFree(s.d_dist_local);
    if (s.d_aggRes)      cudaFree(s.d_aggRes);
    if (s.d_frontier)    cudaFree(s.d_frontier);
    if (s.d_any_active)  cudaFree(s.d_any_active);
}

/* ================================================================
 * Allocate dynamic communication buffers
 *
 * Pre-computes d_send_recv_pos: for each send slot k destined for rank r,
 *   recv_pos[k] = plan.recv_offsets[r][mpi_rank] + (k - send_seg_off[r])
 * This lets the receiver use the pos value directly to index d_recv_id.
 * ================================================================ */
static DynCommBuffers alloc_dyn_comm_buffers(const CommPlan& plan,
                                              const vector<int>& send_ids,
                                              const vector<int>& recv_ids,
                                              const SubGraph& sg)
{
    DynCommBuffers b{};
    int nranks = mpi_nranks;

    b.max_send = send_ids.size();
    b.max_recv = recv_ids.size();

    /* Build segment offset arrays */
    b.send_seg_off.resize(nranks + 1, 0);
    b.recv_seg_off.resize(nranks + 1, 0);
    for (int r = 0; r < nranks; ++r) {
        b.send_seg_off[r + 1] = b.send_seg_off[r] + plan.send_counts[mpi_rank][r];
        b.recv_seg_off[r + 1] = b.recv_seg_off[r] + plan.send_counts[r][mpi_rank];
    }

    CHECK_CUDA(cudaStreamCreate(&b.stream));

    /* Allocate static device arrays */
    if (b.max_send > 0) {
        CHECK_CUDA(cudaMalloc(&b.d_send_id,          b.max_send * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_send_local_idx,   b.max_send * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_send_recv_pos,    b.max_send * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_is_frontier_send, b.max_send * sizeof(bool)));
        CHECK_CUDA(cudaMalloc(&b.d_dyn_send_pos,     b.max_send * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_dyn_send_dist,    b.max_send * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(b.d_send_id, send_ids.data(),
                              b.max_send * sizeof(int), cudaMemcpyHostToDevice));
    }

    if (b.max_recv > 0) {
        CHECK_CUDA(cudaMalloc(&b.d_recv_id,       b.max_recv * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_dyn_recv_pos,  b.max_recv * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_dyn_recv_dist, b.max_recv * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(b.d_recv_id, recv_ids.data(),
                              b.max_recv * sizeof(int), cudaMemcpyHostToDevice));
    }

    /* Allocate pinned host arrays for count exchange */
    CHECK_CUDA(cudaMallocHost(&b.h_send_count,  nranks * sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&b.h_recv_count,  nranks * sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&b.h_send_offset, nranks * sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&b.h_recv_offset, nranks * sizeof(int)));

    /* Build global-ID → local-index map for this rank's vertices */
    /* sg.d_local_vertices is on device; we need the host version */
    vector<int> h_local_vertices(sg.n_local);
    if (sg.n_local > 0)
        CHECK_CUDA(cudaMemcpy(h_local_vertices.data(), sg.d_local_vertices,
                              sg.n_local * sizeof(int), cudaMemcpyDeviceToHost));

    /* global_to_local[gid] = local index (only valid for this rank's vertices) */
    vector<int> global_to_local(sg.n_global, -1);
    for (int i = 0; i < sg.n_local; ++i)
        global_to_local[h_local_vertices[i]] = i;

    /* Pre-compute h_send_local_idx and h_send_recv_pos */
    vector<int> h_send_local_idx(b.max_send);
    vector<int> h_send_recv_pos(b.max_send);
    for (int r = 0; r < nranks; ++r) {
        for (size_t k = b.send_seg_off[r]; k < b.send_seg_off[r + 1]; ++k) {
            int gid = send_ids[k];
            h_send_local_idx[k] = global_to_local[gid];
            h_send_recv_pos[k]  = (int)(plan.recv_offsets[r][mpi_rank]
                                        + (k - b.send_seg_off[r]));
        }
    }

    if (b.max_send > 0) {
        CHECK_CUDA(cudaMemcpy(b.d_send_local_idx, h_send_local_idx.data(),
                              b.max_send * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(b.d_send_recv_pos, h_send_recv_pos.data(),
                              b.max_send * sizeof(int), cudaMemcpyHostToDevice));
    }

    return b;
}

static void free_dyn_comm_buffers(DynCommBuffers& b) {
    if (b.d_send_id)          cudaFree(b.d_send_id);
    if (b.d_recv_id)          cudaFree(b.d_recv_id);
    if (b.d_send_local_idx)   cudaFree(b.d_send_local_idx);
    if (b.d_send_recv_pos)    cudaFree(b.d_send_recv_pos);
    if (b.d_is_frontier_send) cudaFree(b.d_is_frontier_send);
    if (b.d_dyn_send_pos)     cudaFree(b.d_dyn_send_pos);
    if (b.d_dyn_send_dist)    cudaFree(b.d_dyn_send_dist);
    if (b.d_dyn_recv_pos)     cudaFree(b.d_dyn_recv_pos);
    if (b.d_dyn_recv_dist)    cudaFree(b.d_dyn_recv_dist);
    if (b.h_send_count)       cudaFreeHost(b.h_send_count);
    if (b.h_recv_count)       cudaFreeHost(b.h_recv_count);
    if (b.h_send_offset)      cudaFreeHost(b.h_send_offset);
    if (b.h_recv_offset)      cudaFreeHost(b.h_recv_offset);
    if (b.stream)             cudaStreamDestroy(b.stream);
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
 * Compact frontier sends using Thrust copy_if with stencil
 *
 * For each destination rank r, copies the (recv_pos, dist) pairs
 * where is_frontier_send[k] == true into the compacted output arrays.
 * Returns per-rank send counts in b.h_send_count[].
 * ================================================================ */

/* Predicate: select elements where the stencil bool is true */
struct IsTrue {
    __device__ bool operator()(bool v) const { return v; }
};

static void compact_frontier_sends(DynCommBuffers& b,
                                   const BFSState& bfs,
                                   const SubGraph& sg,
                                   cudaStream_t stream)
{
    /* First gather dist values into a scratch area (d_dyn_send_dist used as scratch) */
    if (b.max_send > 0) {
        int grid = ((int)b.max_send + 255) / 256;
        gather_int_kernel<<<grid, 256, 0, stream>>>(
            bfs.d_dist_local, b.d_send_local_idx, b.d_dyn_send_dist,
            (int)b.max_send);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    /* Per-rank compact using Thrust */
    size_t out_off = 0;
    for (int r = 0; r < mpi_nranks; ++r) {
        size_t seg_start = b.send_seg_off[r];
        size_t seg_end   = b.send_seg_off[r + 1];
        int    seg_len   = (int)(seg_end - seg_start);

        if (seg_len == 0) {
            b.h_send_count[r] = 0;
            continue;
        }

        /* Input iterators: zip (recv_pos, dist) */
        auto in_begin = thrust::make_zip_iterator(thrust::make_tuple(
            b.d_send_recv_pos  + seg_start,
            b.d_dyn_send_dist  + seg_start));
        auto in_end = in_begin + seg_len;

        /* Output iterators: zip (dyn_send_pos, dyn_send_dist) at out_off */
        auto out_begin = thrust::make_zip_iterator(thrust::make_tuple(
            b.d_dyn_send_pos  + out_off,
            b.d_dyn_send_dist + out_off));   // overwrite scratch with compacted values

        auto stencil_begin = b.d_is_frontier_send + seg_start;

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
    /* Copy local distances and vertex IDs to host */
    vector<int> h_dist_local(sg.n_local, BFS_INF);
    vector<int> h_local_vertices(sg.n_local);
    if (sg.n_local > 0) {
        CHECK_CUDA(cudaMemcpy(h_dist_local.data(), bfs.d_dist_local,
                              sg.n_local * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_local_vertices.data(), sg.d_local_vertices,
                              sg.n_local * sizeof(int), cudaMemcpyDeviceToHost));
    }

    /* Gather counts, vertex IDs, distances to rank 0 */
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

        /* Build full distance array indexed by global vertex ID */
        vector<int> dist_by_id(n_global, BFS_INF);
        for (int i = 0; i < total; ++i)
            dist_by_id[global_ids[i]] = global_dist[i];

        /* Count reachable and max distance */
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

        /* Print first k reached vertices sorted by distance */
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
 * Returns degree[i] if frontier[i] is true, else 0.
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

    string graph_path        = argv[1];
    int    source            = atoi(argv[2]);
    string partition_method  = "ebp";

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
        printf("Multi-GPU BFS\n");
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

    /* ---------- build communication plan ---------- */
    if (mpi_rank == 0) printf("Building communication plan...\n");

    vector<int> send_ids, recv_ids;
    CommPlan plan = build_comm_plan(row_ptr, columns, partition,
                                   n_verts, mpi_nranks,
                                   send_ids, recv_ids);

    if (mpi_rank == 0) {
        size_t total_send = 0;
        for (int src = 0; src < mpi_nranks; ++src)
            for (int dst = 0; dst < mpi_nranks; ++dst)
                total_send += plan.send_counts[src][dst];
        printf("Total potential cross-partition vertex transfers: %zu\n", total_send);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* ---------- build local subgraph ---------- */
    if (mpi_rank == 0) printf("Building subgraphs...\n");
    SubGraph sg = build_subgraph(row_ptr, columns, partition, n_verts, mpi_rank);
    printf("[Rank %d] subgraph: %d local vertices, %d small, %d large warps\n",
           mpi_rank, sg.n_local, sg.small_count, sg.v5_warp_total);
    MPI_Barrier(MPI_COMM_WORLD);

    /* ---------- NCCL init ---------- */
    ncclComm_t nccl_comm = init_nccl(device_id);

    /* ---------- allocate buffers ---------- */
    DynCommBuffers buf = alloc_dyn_comm_buffers(plan, send_ids, recv_ids, sg);
    BFSState       bfs = alloc_bfs_state(sg, buf.stream);

    /* ---------- initialize BFS ---------- */
    /*
     * Remote vertex slots in d_dist_global are already BFS_INF from alloc_bfs_state.
     * Now initialize local vertex slots (dist=0 for source, BFS_INF for others)
     * and set frontier to {source} if this rank owns source.
     */
    if (sg.n_local > 0) {
        int grid = (sg.n_local + 255) / 256;
        init_dist_kernel<<<grid, 256, 0, buf.stream>>>(
            bfs.d_dist_global, bfs.d_dist_local, bfs.d_frontier,
            sg.d_local_vertices, source, sg.n_local);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(buf.stream));

    /* ---------- BFS main loop ---------- */
    if (mpi_rank == 0)
        printf("\nRunning BFS from source %d...\n", source);

    cudaEvent_t ev0, ev1, ev2, ev3, ev4, ev5;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventCreate(&ev2));
    CHECK_CUDA(cudaEventCreate(&ev3));
    CHECK_CUDA(cudaEventCreate(&ev4));
    CHECK_CUDA(cudaEventCreate(&ev5));

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    double total_comm_ms    = 0.0;
    double total_compute_ms = 0.0;
    double total_memset_ms  = 0.0;
    double total_segsm_ms   = 0.0;
    double total_bfsupd_ms  = 0.0;

    bool h_global_active = true;
    int  level           = 0;
    const int BLOCK = 256;

    /* Print CSV header for per-level stats */
    if (mpi_rank == 0)
        printf("%-6s  %12s  %16s  %10s  %10s  %10s  %10s\n",
               "Level", "frontier_nodes", "frontier_edges",
               "comm_ms", "compute_ms", "sent", "recv");

    while (h_global_active) {
        MPI_Barrier(MPI_COMM_WORLD);
        auto t0 = chrono::high_resolution_clock::now();

        cudaStream_t s = buf.stream;

        /* ── frontier stats: count active nodes and their edges (this level's input) ── */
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
        int       g_frontier_nodes = 0;
        long long g_frontier_edges = 0LL;
        CHECK_MPI(MPI_Allreduce(&local_frontier_nodes, &g_frontier_nodes,
                                1, MPI_INT, MPI_SUM, MPI_COMM_WORLD));
        CHECK_MPI(MPI_Allreduce(&local_frontier_edges, &g_frontier_edges,
                                1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD));

        /* ── step 1: mark which send slots are frontier vertices ── */
        if (buf.max_send > 0) {
            int grid = ((int)buf.max_send + BLOCK - 1) / BLOCK;
            mark_frontier_sends_kernel<<<grid, BLOCK, 0, s>>>(
                buf.d_is_frontier_send, bfs.d_frontier,
                buf.d_send_local_idx, (int)buf.max_send);
            CHECK_CUDA(cudaGetLastError());
        }

        /* ── step 2: compact frontier sends (Thrust copy_if per rank segment) ── */
        compact_frontier_sends(buf, bfs, sg, s);

        /* ── step 3: MPI_Alltoall to exchange send/recv counts ── */
        CHECK_MPI(MPI_Alltoall(buf.h_send_count, 1, MPI_INT,
                               buf.h_recv_count, 1, MPI_INT,
                               MPI_COMM_WORLD));

        /* Compute prefix-sum offsets and total recv */
        buf.h_send_offset[0] = 0;
        buf.h_recv_offset[0] = 0;
        for (int r = 1; r < mpi_nranks; ++r) {
            buf.h_send_offset[r] = buf.h_send_offset[r - 1] + buf.h_send_count[r - 1];
            buf.h_recv_offset[r] = buf.h_recv_offset[r - 1] + buf.h_recv_count[r - 1];
        }
        int total_recv = buf.h_recv_offset[mpi_nranks - 1] + buf.h_recv_count[mpi_nranks - 1];

        /* ── step 4: NCCL dynamic all-to-all (pos array + dist array) ── */
        CHECK_NCCL(ncclGroupStart());
        for (int r = 0; r < mpi_nranks; ++r) {
            if (buf.h_send_count[r] > 0) {
                CHECK_NCCL(ncclSend(buf.d_dyn_send_pos  + buf.h_send_offset[r],
                                    buf.h_send_count[r], ncclInt32, r,
                                    nccl_comm, s));
                CHECK_NCCL(ncclSend(buf.d_dyn_send_dist + buf.h_send_offset[r],
                                    buf.h_send_count[r], ncclInt32, r,
                                    nccl_comm, s));
            }
        }
        for (int r = 0; r < mpi_nranks; ++r) {
            if (buf.h_recv_count[r] > 0) {
                CHECK_NCCL(ncclRecv(buf.d_dyn_recv_pos  + buf.h_recv_offset[r],
                                    buf.h_recv_count[r], ncclInt32, r,
                                    nccl_comm, s));
                CHECK_NCCL(ncclRecv(buf.d_dyn_recv_dist + buf.h_recv_offset[r],
                                    buf.h_recv_count[r], ncclInt32, r,
                                    nccl_comm, s));
            }
        }
        CHECK_NCCL(ncclGroupEnd());
        CHECK_CUDA(cudaStreamSynchronize(s));

        /* ── step 5: scatter received distances into d_dist_global ── */
        if (total_recv > 0) {
            int grid = (total_recv + BLOCK - 1) / BLOCK;
            scatter_received_dist_kernel<<<grid, BLOCK, 0, s>>>(
                bfs.d_dist_global, buf.d_dyn_recv_pos, buf.d_dyn_recv_dist,
                buf.d_recv_id, total_recv);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaStreamSynchronize(s));

        auto t1 = chrono::high_resolution_clock::now();
        double level_comm_ms = chrono::duration<double, milli>(t1 - t0).count();
        total_comm_ms += level_comm_ms;

        auto t2 = chrono::high_resolution_clock::now();

        /* ── step 6: segment-min (V5 hybrid) ── */
        CHECK_CUDA(cudaEventRecord(ev0, s));
        /* Reset aggRes to BFS_INF before each level */
        CHECK_CUDA(cudaMemsetAsync(bfs.d_aggRes, 0x3f, sg.n_local * sizeof(int), s));
        CHECK_CUDA(cudaEventRecord(ev1, s));

        if (sg.small_count > 0) {
            int grid = (sg.small_count + BLOCK - 1) / BLOCK;
            segment_min_v5_small<<<grid, BLOCK, 0, s>>>(
                sg.d_row_ptr, sg.d_columns,
                bfs.d_dist_global, bfs.d_aggRes,
                sg.d_small_nodes, sg.small_count);
            CHECK_CUDA(cudaGetLastError());
        }
        if (sg.v5_warp_total > 0) {
            int total_warp_threads = sg.v5_warp_total * 32;
            int grid = (total_warp_threads + BLOCK - 1) / BLOCK;
            segment_min_v5_large<<<grid, BLOCK, 0, s>>>(
                sg.d_row_ptr, sg.d_columns,
                bfs.d_dist_global, bfs.d_aggRes,
                sg.d_v5_warp_map, sg.d_v5_warp_start,
                sg.v5_warp_total, sg.edges_per_warp);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaEventRecord(ev2, s));

        /* ── step 7: BFS update — set new distances and frontier ── */
        CHECK_CUDA(cudaMemsetAsync(bfs.d_any_active, 0, 1, s));
        if (sg.n_local > 0) {
            int grid = (sg.n_local + BLOCK - 1) / BLOCK;
            bfs_update_kernel<<<grid, BLOCK, 0, s>>>(
                bfs.d_dist_local, bfs.d_dist_global, bfs.d_frontier,
                bfs.d_any_active, bfs.d_aggRes, sg.d_local_vertices,
                sg.n_local);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaEventRecord(ev3, s));
        CHECK_CUDA(cudaStreamSynchronize(s));

        auto t3 = chrono::high_resolution_clock::now();
        total_compute_ms += chrono::duration<double, milli>(t3 - t2).count();

        /* Accumulate fine-grained timings and get per-level compute ms (rank 0) */
        double level_compute_ms = 0.0;
        if (mpi_rank == 0) {
            float ms01 = 0, ms12 = 0, ms23 = 0, ms03 = 0;
            CHECK_CUDA(cudaEventElapsedTime(&ms01, ev0, ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms12, ev1, ev2));
            CHECK_CUDA(cudaEventElapsedTime(&ms23, ev2, ev3));
            CHECK_CUDA(cudaEventElapsedTime(&ms03, ev0, ev3));
            total_memset_ms += ms01;
            total_segsm_ms  += ms12;
            total_bfsupd_ms += ms23;
            level_compute_ms = (double)ms03;
        }

        /* ── step 8: convergence check ── */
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
    CHECK_CUDA(cudaEventDestroy(ev5));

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
        printf("  ├─ segment_min(V5)  : %.3f ms/level\n",
               level > 0 ? total_segsm_ms  / level : 0.0);
        printf("  └─ bfs_update       : %.3f ms/level\n",
               level > 0 ? total_bfsupd_ms / level : 0.0);
        printf("========================================\n");
    }

    /* ---------- print results ---------- */
    print_bfs_results(sg, bfs, source, n_verts, 20);

    /* ---------- cleanup ---------- */
    free_dyn_comm_buffers(buf);
    free_bfs_state(bfs);
    free_subgraph(sg);
    CHECK_NCCL(ncclCommDestroy(nccl_comm));

    MPI_Finalize();
    return EXIT_SUCCESS;
}
