/*
 * pagerank_multigpu.cu
 * Multi-GPU PageRank using MPI + NCCL
 *
 * Design overview
 * ───────────────
 *  • One MPI rank per GPU (process-per-device model).
 *  • Graph partition: EBP (Edge-Balanced Partition) – same logic as p2p_graph_mpi.cu.
 *    Optional: --partition=file  reads a pre-computed .part.<n> file.
 *  • Each rank builds a local CSR subgraph (local vertex rows, global column IDs).
 *  • Communication pattern: irregular all-to-all P2P via NCCL.
 *    - Cross-partition edges require the source vertex's normalized PR to be
 *      available on the destination rank.
 *    - We pre-compute and store the static send/recv index lists once.
 *    - Each iteration only communicates float values (PR/out_degree), not IDs.
 *  • Computation: hybrid V5 segment-sum (from segment_reduce_all.cu).
 *    - d_vertex_data[v]  = PR[v] / out_degree[v]  (global-indexed, size N)
 *    - segment-sum over local CSR rows → aggRes[local_i] = Σ vertex_data[neighbor]
 *      · small vertices (degree < 32): one thread → direct write, no atomic
 *      · large vertices (degree ≥ 32): warp-strided access + shuffle reduce + atomicAdd
 *    - PageRank update: new_PR[i] = (1-d)/N + d * aggRes[i]
 *    - Renormalize: d_vertex_data[global_id] = new_PR[i] / out_degree[i]
 *
 * Usage:
 *   mpirun -n <G> ./pagerank_multigpu <graph_path> <num_iters> [damping] [--partition=file]
 *
 * Example:
 *   mpirun -n 4 ./pagerank_multigpu /data/lj 20 0.85
 *   mpirun -n 4 ./pagerank_multigpu /data/lj 20 0.85 --partition=file
 */

#include <cuda_runtime.h>
#include <nccl.h>
#include <mpi.h>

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

/* ================================================================
 * Data structures
 * ================================================================ */

/* Communication plan: identical layout to p2p_graph_mpi.cu */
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

    /* V5 hybrid segment-sum fields */
    int   small_count;         // vertices with degree < V5_WARP_THRESHOLD
    int   v5_warp_total;       // total warps for large vertices
    int   edges_per_warp;      // edges assigned to each warp (128)
    int*  d_small_nodes;       // local indices of small-degree vertices
    int*  d_v5_warp_map;       // warp → local vertex index
    int*  d_v5_warp_start;     // first warp offset per local vertex (size n_local)
};

/* PageRank state arrays (device) */
struct PRState {
    float* d_vertex_data; // size n_global: vertex_data[v] = PR[v]/out_degree[v]
    float* d_pr_local;    // size n_local:  current PR values for local vertices
    float* d_aggRes;      // size n_local:  segment-sum workspace
};

/* Communication buffers (device) */
struct CommBuffers {
    /* Static indices, set once at init */
    int*   d_send_id;    // global IDs of vertices we send (size send_count)
    int*   d_recv_id;    // global IDs of vertices we receive (size recv_count)
    /* Dynamic values, updated each iteration */
    float* d_send_attr;  // normalized PR to send (size send_count)
    float* d_recv_attr;  // received normalized PR (size recv_count)

    size_t       send_count;
    size_t       recv_count;
    cudaStream_t stream;
};

/* ================================================================
 * GPU kernels
 * ================================================================ */

/* index_select:  dst[i] = src[idx[i]] */
__global__ void index_select_kernel(const float* __restrict__ src,
                                    const int*   __restrict__ idx,
                                    float*       __restrict__ dst,
                                    int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) dst[tid] = src[idx[tid]];
}

/* index_scatter: dst[idx[i]] = src[i] */
__global__ void index_scatter_kernel(float*       __restrict__ dst,
                                     const int*   __restrict__ idx,
                                     const float* __restrict__ src,
                                     int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) dst[idx[tid]] = src[tid];
}

/*
 * V5 hybrid segment-sum (float) – mirrors segment_reduce_all.cu V5
 *
 * Small vertices (degree < V5_WARP_THRESHOLD):
 *   One thread per vertex; sequential scan, direct write (no atomic).
 *
 * Large vertices (degree >= V5_WARP_THRESHOLD):
 *   One warp handles up to V5_EDGES_PER_WARP edges via warp-strided
 *   access, warp-shuffle add reduce, and atomicAdd to aggRes.
 *
 * rowPtr / columns use LOCAL vertex indexing;
 * aggData (vertex_data) uses GLOBAL vertex IDs as indices.
 */
#define V5_WARP_THRESHOLD  32
#define V5_EDGES_PER_WARP 128

__global__ void segment_sum_v5_small(
    const int*   __restrict__ rowPtr,
    const int*   __restrict__ columns,
    const float* __restrict__ aggData,
    float*       __restrict__ aggRes,
    const int*   __restrict__ smallNodes,
    int numSmallNodes)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numSmallNodes) return;

    int node  = smallNodes[tid];
    int start = rowPtr[node];
    int end   = rowPtr[node + 1];

    float sum = 0.0f;
    while (start < end) {
        sum += aggData[columns[start]];
        ++start;
    }
    aggRes[node] = sum;  // single thread: direct write, no atomic
}

__global__ void segment_sum_v5_large(
    const int*   __restrict__ rowPtr,
    const int*   __restrict__ columns,
    const float* __restrict__ aggData,
    float*       __restrict__ aggRes,
    const int*   __restrict__ warpMap,
    const int*   __restrict__ warpStart,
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

    float sum = 0.0f;
    for (int e = warp_base + lane_id; e < warp_end; e += 32)
        sum += aggData[columns[e]];

    // Warp shuffle add reduce
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, (unsigned)offset);

    if (lane_id == 0)
        atomicAdd(&aggRes[node], sum);
}

/*
 * init_vertex_data_kernel
 * Sets vertex_data[global_id] = init_pr / out_degree  for every local vertex.
 * Isolated vertices (degree 0) get 0 to avoid division by zero.
 */
__global__ void init_vertex_data_kernel(float*       __restrict__ vertex_data,
                                        const int*   __restrict__ local_vertices,
                                        const int*   __restrict__ out_degrees,
                                        float init_pr,
                                        int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    int gid = local_vertices[i];
    int deg = out_degrees[i];
    vertex_data[gid] = (deg > 0) ? (init_pr / (float)deg) : 0.0f;
}

/*
 * pagerank_update_kernel
 * Applies the PageRank damping formula and renormalizes.
 *   new_PR[i] = teleport + damping * aggRes[i]
 *   vertex_data[global_id] = new_PR[i] / out_degree[i]
 */
__global__ void pagerank_update_kernel(float*       __restrict__ pr_local,
                                       float*       __restrict__ vertex_data,
                                       const int*   __restrict__ local_vertices,
                                       const float* __restrict__ aggRes,
                                       const int*   __restrict__ out_degrees,
                                       float teleport,
                                       float damping,
                                       int n_local)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_local) return;

    float new_pr  = teleport + damping * aggRes[i];
    pr_local[i]   = new_pr;

    int gid = local_vertices[i];
    int deg = out_degrees[i];
    vertex_data[gid] = (deg > 0) ? (new_pr / (float)deg) : 0.0f;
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
 *   - vertex i is in partition[i]  (= "source rank")
 *   - vertex neighbor is in partition[neighbor]  (= "dest rank")
 *   - dest rank needs vertex i's normalized PR for its segment-sum
 *     → source rank must send vertex i's value to dest rank
 *
 * We also fill out_send_ids / out_recv_ids for the current rank so we
 * can pre-populate the static GPU index buffers (d_send_id, d_recv_id).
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

    /* send_lists[src][dst] = sorted list of global vertex IDs that src sends to dst */
    vector<vector<set<int>>> send_sets(nranks, vector<set<int>>(nranks));

    for (int i = 0; i < n_verts; ++i) {
        int ri = partition[i];
        for (int e = row_ptr[i]; e < row_ptr[i + 1]; ++e) {
            int nb = columns[e];
            int rn = partition[nb];
            if (rn != ri) {
                /* rank ri sends vertex i's value to rank rn */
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

    /* Extract the send/recv index lists for this rank only */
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
 *
 * Constructs the CSR subgraph for `subgraph_rank`:
 *   - Rows = local vertices (0-indexed locally)
 *   - Columns = global vertex IDs of ALL neighbors (local + remote)
 *     (remote neighbors are accessed via d_vertex_data indexed by global ID)
 *
 * Also builds balanced-thread maps (threadMap / threadStart) following
 * the same logic as getBalancedMap in segment_reduce_all.cu.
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

    /* warp_start[i] = first warp index for local vertex i (0 for small nodes) */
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
 * Allocate PageRank state and communication buffers
 * ================================================================ */
static PRState alloc_pr_state(const SubGraph& sg, cudaStream_t stream)
{
    PRState s{};
    CHECK_CUDA(cudaMalloc(&s.d_vertex_data, (size_t)sg.n_global * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&s.d_pr_local,    (size_t)sg.n_local  * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&s.d_aggRes,      (size_t)sg.n_local  * sizeof(float)));
    CHECK_CUDA(cudaMemsetAsync(s.d_vertex_data, 0, sg.n_global * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(s.d_pr_local,    0, sg.n_local  * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(s.d_aggRes,      0, sg.n_local  * sizeof(float), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return s;
}

static void free_pr_state(PRState& s) {
    if (s.d_vertex_data) cudaFree(s.d_vertex_data);
    if (s.d_pr_local)    cudaFree(s.d_pr_local);
    if (s.d_aggRes)      cudaFree(s.d_aggRes);
}

static CommBuffers alloc_comm_buffers(const CommPlan& plan,
                                      const vector<int>& send_ids,
                                      const vector<int>& recv_ids)
{
    CommBuffers b{};
    b.send_count = send_ids.size();
    b.recv_count = recv_ids.size();

    CHECK_CUDA(cudaStreamCreate(&b.stream));

    if (b.send_count > 0) {
        CHECK_CUDA(cudaMalloc(&b.d_send_id,   b.send_count * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_send_attr, b.send_count * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(b.d_send_id, send_ids.data(),
                              b.send_count * sizeof(int), cudaMemcpyHostToDevice));
    }

    if (b.recv_count > 0) {
        CHECK_CUDA(cudaMalloc(&b.d_recv_id,   b.recv_count * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&b.d_recv_attr, b.recv_count * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(b.d_recv_id, recv_ids.data(),
                              b.recv_count * sizeof(int), cudaMemcpyHostToDevice));
    }

    return b;
}

static void free_comm_buffers(CommBuffers& b) {
    if (b.d_send_id)   cudaFree(b.d_send_id);
    if (b.d_send_attr) cudaFree(b.d_send_attr);
    if (b.d_recv_id)   cudaFree(b.d_recv_id);
    if (b.d_recv_attr) cudaFree(b.d_recv_attr);
    if (b.stream)      cudaStreamDestroy(b.stream);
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
 * Collect and print top-k PageRank values (rank 0 gathers all)
 * ================================================================ */
static void print_top_k(const SubGraph& sg, const PRState& pr,
                        int k, int n_global, cudaStream_t stream)
{
    /* Copy local PR values back to host */
    vector<float> h_pr_local(sg.n_local, 0.0f);
    if (sg.n_local > 0)
        CHECK_CUDA(cudaMemcpy(h_pr_local.data(), pr.d_pr_local,
                              sg.n_local * sizeof(float), cudaMemcpyDeviceToHost));

    vector<int> h_local_vertices(sg.n_local);
    if (sg.n_local > 0)
        CHECK_CUDA(cudaMemcpy(h_local_vertices.data(), sg.d_local_vertices,
                              sg.n_local * sizeof(int), cudaMemcpyDeviceToHost));

    /* Gather to rank 0: first gather vertex counts, then IDs and PR values */
    vector<int> all_counts(mpi_nranks);
    int my_count = sg.n_local;
    CHECK_MPI(MPI_Gather(&my_count, 1, MPI_INT,
                         all_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD));

    vector<int>   global_ids;
    vector<float> global_pr;

    if (mpi_rank == 0) {
        int total = 0;
        for (int c : all_counts) total += c;
        global_ids.resize(total);
        global_pr .resize(total);
    }

    vector<int> displs(mpi_nranks, 0);
    if (mpi_rank == 0)
        for (int r = 1; r < mpi_nranks; ++r)
            displs[r] = displs[r - 1] + all_counts[r - 1];

    CHECK_MPI(MPI_Gatherv(h_local_vertices.data(), my_count, MPI_INT,
                          global_ids.data(), all_counts.data(), displs.data(),
                          MPI_INT, 0, MPI_COMM_WORLD));
    CHECK_MPI(MPI_Gatherv(h_pr_local.data(), my_count, MPI_FLOAT,
                          global_pr.data(), all_counts.data(), displs.data(),
                          MPI_FLOAT, 0, MPI_COMM_WORLD));

    if (mpi_rank == 0) {
        int total = (int)global_ids.size();
        k = min(k, total);

        /* Sort indices by PR descending */
        vector<int> order(total);
        iota(order.begin(), order.end(), 0);
        sort(order.begin(), order.end(), [&](int a, int b) {
            return global_pr[a] > global_pr[b];
        });

        double sum_pr = 0.0;
        for (float v : global_pr) sum_pr += v;

        printf("\n=== Final PageRank (top-%d) ===\n", k);
        for (int i = 0; i < k; ++i)
            printf("  vertex %7d  PR = %.8f\n",
                   global_ids[order[i]], global_pr[order[i]]);
        printf("Sum of all PR values: %.6f  (should be ~1.0 after normalization)\n",
               sum_pr);
    }
}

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
                "Usage: mpirun -n <G> %s <graph_path> <num_iters> [damping=0.85] [--partition=file]\n"
                "  graph_path   : directory containing csr_vlist.bin / csr_elist.bin\n"
                "  num_iters    : number of PageRank iterations\n"
                "  damping      : damping factor (default 0.85)\n"
                "  --partition=file : load partition from <graph_path>.part.<G>\n"
                "  --partition=ebp  : Edge-Balanced Partition (default)\n",
                argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    string graph_path      = argv[1];
    int    num_iters       = atoi(argv[2]);
    float  damping         = 0.85f;
    string partition_method = "ebp";

    for (int i = 3; i < argc; ++i) {
        string arg = argv[i];
        if (arg.find("--partition=") == 0)
            partition_method = arg.substr(12);
        else {
            float d = stof(arg);
            if (d > 0.0f && d < 1.0f) damping = d;
        }
    }

    /* ---------- GPU assignment (rank i → GPU i) ---------- */
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    int device_id = mpi_rank % device_count;
    CHECK_CUDA(cudaSetDevice(device_id));

    if (mpi_rank == 0) {
        printf("========================================\n");
        printf("Multi-GPU PageRank\n");
        printf("  Graph     : %s\n", graph_path.c_str());
        printf("  Ranks/GPUs: %d\n", mpi_nranks);
        printf("  Iterations: %d\n", num_iters);
        printf("  Damping   : %.4f\n", damping);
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

    /* ---------- partition ---------- */
    vector<int> partition;
    if (partition_method == "file")
        load_partition_file(graph_path, mpi_nranks, n_verts, partition);
    else
        ebp(row_ptr, n_verts, n_edges, mpi_nranks, partition);

    /* Print partition stats on rank 0 */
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
        printf("Total cross-partition messages: %zu vertex-transfers\n", total_send);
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
    CommBuffers buf = alloc_comm_buffers(plan, send_ids, recv_ids);
    PRState     pr  = alloc_pr_state(sg, buf.stream);

    /* ---------- initialize PageRank ---------- */
    /*
     * Initial PR = 1/N for every vertex.
     * vertex_data[v] = PR[v] / out_degree[v] = (1/N) / deg(v)
     *
     * Because all ranks have the full graph, each rank initializes
     * vertex_data for its local vertices. Remote vertices start at 0;
     * the first iteration's communication will fill them in.
     * This matches the standard power-iteration start: all PR sums to 1.
     */
    float init_pr = 1.0f / (float)n_verts;
    float teleport = (1.0f - damping) / (float)n_verts;

    if (sg.n_local > 0) {
        int grid = (sg.n_local + 255) / 256;
        init_vertex_data_kernel<<<grid, 256, 0, buf.stream>>>(
            pr.d_vertex_data, sg.d_local_vertices, sg.d_out_degrees,
            init_pr, sg.n_local);
        CHECK_CUDA(cudaGetLastError());
    }
    /* Initialize pr_local to init_pr for all local vertices */
    {
        vector<float> h_init(sg.n_local, init_pr);
        if (sg.n_local > 0)
            CHECK_CUDA(cudaMemcpy(pr.d_pr_local, h_init.data(),
                                  sg.n_local * sizeof(float),
                                  cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaStreamSynchronize(buf.stream));

    /* ---------- PageRank iterations ---------- */
    if (mpi_rank == 0)
        printf("\nRunning %d PageRank iterations...\n", num_iters);

    /* CUDA events for fine-grained per-kernel timing (rank 0 only) */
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
    /* fine-grained accumulators */
    double total_memset_ms  = 0.0;
    double total_segsm_ms   = 0.0;
    double total_prupd_ms   = 0.0;

    for (int iter = 0; iter < num_iters; ++iter) {
        MPI_Barrier(MPI_COMM_WORLD);
        auto t0 = chrono::high_resolution_clock::now();

        cudaStream_t s = buf.stream;
        const int BLOCK = 256;

        /* step 1: prepare send buffer */
        if (buf.send_count > 0) {
            int grid = ((int)buf.send_count + BLOCK - 1) / BLOCK;
            index_select_kernel<<<grid, BLOCK, 0, s>>>(
                pr.d_vertex_data, buf.d_send_id, buf.d_send_attr,
                (int)buf.send_count);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaStreamSynchronize(s));

        /* step 2: NCCL all-to-all */
        CHECK_NCCL(ncclGroupStart());
        for (int dst = 0; dst < mpi_nranks; ++dst) {
            int cnt = plan.send_counts[mpi_rank][dst];
            if (cnt == 0) continue;
            size_t off = plan.send_offsets[mpi_rank][dst];
            CHECK_NCCL(ncclSend(buf.d_send_attr + off, cnt, ncclFloat,
                                dst, nccl_comm, s));
        }
        for (int src = 0; src < mpi_nranks; ++src) {
            int cnt = plan.send_counts[src][mpi_rank];
            if (cnt == 0) continue;
            size_t off = plan.recv_offsets[mpi_rank][src];
            CHECK_NCCL(ncclRecv(buf.d_recv_attr + off, cnt, ncclFloat,
                                src, nccl_comm, s));
        }
        CHECK_NCCL(ncclGroupEnd());
        CHECK_CUDA(cudaStreamSynchronize(s));

        auto t1 = chrono::high_resolution_clock::now();
        total_comm_ms += chrono::duration<double, milli>(t1 - t0).count();

        auto t2 = chrono::high_resolution_clock::now();

        /* step 3: scatter received values */
        if (buf.recv_count > 0) {
            int grid = ((int)buf.recv_count + BLOCK - 1) / BLOCK;
            index_scatter_kernel<<<grid, BLOCK, 0, s>>>(
                pr.d_vertex_data, buf.d_recv_id, buf.d_recv_attr,
                (int)buf.recv_count);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaStreamSynchronize(s));

        /* step 4a: memset d_aggRes ── fine-grained event */
        CHECK_CUDA(cudaEventRecord(ev0, s));
        CHECK_CUDA(cudaMemsetAsync(pr.d_aggRes, 0, sg.n_local * sizeof(float), s));
        CHECK_CUDA(cudaEventRecord(ev1, s));

        /* step 4b: V5 segment-sum ── fine-grained event */
        if (sg.small_count > 0) {
            int grid = (sg.small_count + BLOCK - 1) / BLOCK;
            segment_sum_v5_small<<<grid, BLOCK, 0, s>>>(
                sg.d_row_ptr, sg.d_columns,
                pr.d_vertex_data, pr.d_aggRes,
                sg.d_small_nodes, sg.small_count);
            CHECK_CUDA(cudaGetLastError());
        }
        if (sg.v5_warp_total > 0) {
            int total_warp_threads = sg.v5_warp_total * 32;
            int grid = (total_warp_threads + BLOCK - 1) / BLOCK;
            segment_sum_v5_large<<<grid, BLOCK, 0, s>>>(
                sg.d_row_ptr, sg.d_columns,
                pr.d_vertex_data, pr.d_aggRes,
                sg.d_v5_warp_map, sg.d_v5_warp_start,
                sg.v5_warp_total, sg.edges_per_warp);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaEventRecord(ev2, s));

        /* step 5: PR update ── fine-grained event */
        if (sg.n_local > 0) {
            int grid = (sg.n_local + BLOCK - 1) / BLOCK;
            pagerank_update_kernel<<<grid, BLOCK, 0, s>>>(
                pr.d_pr_local, pr.d_vertex_data,
                sg.d_local_vertices, pr.d_aggRes, sg.d_out_degrees,
                teleport, damping, sg.n_local);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaEventRecord(ev3, s));
        CHECK_CUDA(cudaStreamSynchronize(s));

        auto t3 = chrono::high_resolution_clock::now();
        total_compute_ms += chrono::duration<double, milli>(t3 - t2).count();

        /* accumulate fine-grained kernel times (only rank 0 to avoid redundancy) */
        if (mpi_rank == 0) {
            float ms01 = 0, ms12 = 0, ms23 = 0;
            CHECK_CUDA(cudaEventElapsedTime(&ms01, ev0, ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms12, ev1, ev2));
            CHECK_CUDA(cudaEventElapsedTime(&ms23, ev2, ev3));
            total_memset_ms += ms01;
            total_segsm_ms  += ms12;
            total_prupd_ms  += ms23;
        }

        MPI_Barrier(MPI_COMM_WORLD);

        if (mpi_rank == 0 && (iter + 1) % 10 == 0)
            printf("  Iteration %3d/%d done\n", iter + 1, num_iters);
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
    /* Reduce max across ranks */
    double g_comm_ms, g_compute_ms, g_total_ms;
    MPI_Reduce(&total_comm_ms,    &g_comm_ms,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_compute_ms, &g_compute_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_ms,         &g_total_ms,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (mpi_rank == 0) {
        printf("\n========================================\n");
        printf("Timing over %d iterations (max across ranks)\n", num_iters);
        printf("  Communication total : %.2f ms  (avg %.3f ms/iter)\n",
               g_comm_ms,    g_comm_ms    / num_iters);
        printf("  Computation  total  : %.2f ms  (avg %.3f ms/iter)\n",
               g_compute_ms, g_compute_ms / num_iters);
        printf("  Wall-clock   total  : %.2f ms  (avg %.3f ms/iter)\n",
               g_total_ms,   g_total_ms   / num_iters);
        printf("----------------------------------------\n");
        printf("  [Fine-grained breakdown, rank 0 GPU]\n");
        printf("  ├─ memset(aggRes)    : %.3f ms/iter\n", total_memset_ms / num_iters);
        printf("  ├─ segment_sum(V5)  : %.3f ms/iter\n", total_segsm_ms  / num_iters);
        printf("  └─ pagerank_update  : %.3f ms/iter\n", total_prupd_ms  / num_iters);
        printf("========================================\n");
    }

    /* ---------- print top-10 vertices ---------- */
    print_top_k(sg, pr, 10, n_verts, buf.stream);

    /* ---------- cleanup ---------- */
    free_comm_buffers(buf);
    free_pr_state(pr);
    free_subgraph(sg);
    CHECK_NCCL(ncclCommDestroy(nccl_comm));

    MPI_Finalize();
    return EXIT_SUCCESS;
}
