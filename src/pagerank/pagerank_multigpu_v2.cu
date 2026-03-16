/*
 * pagerank_multigpu_v2.cu
 * Multi-GPU PageRank using MPI + NCCL  ── v2: 消除冗余 StreamSynchronize
 *
 * 相对 v1 的变更（仅修改迭代循环的通信实现，其余逻辑完全不变）：
 * ─────────────────────────────────────────────────────────────────
 * v1 在每轮迭代中有 3 次 cudaStreamSynchronize：
 *   1. index_select_kernel 之后（L894）
 *   2. ncclGroupEnd 之后（L913）
 *   3. index_scatter_kernel 之后（L929）
 * 这些同步阻塞 CPU，使通信与计算完全串行。
 *
 * v2 的改动：
 *   - 删除上述 3 次中间同步。
 *   - 所有 GPU 工作（gather → NCCL → scatter → segment_sum → PR update）
 *     全部在同一个 CUDA stream 上按顺序提交，由 CUDA stream 保证执行顺序，
 *     无需 CPU 侧阻塞等待。
 *   - 每轮仅保留 1 次 cudaStreamSynchronize（在所有内核提交完毕后），
 *     用于驱动 GPU 事件计时读取和 MPI_Barrier 对齐。
 *   - 通信 / 计算的分段计时改为全程使用 CUDA Event，消除 CPU chrono
 *     需要 sync 才能准确测时的依赖。
 *
 * 新 CUDA Event 布局（每轮）：
 *   ev0 → [index_select] → [NCCL] → ev1 → [scatter] → ev2
 *       → [memset] → [segment_sum] → ev3 → [pagerank_update] → ev4
 *
 *   comm_ms    = ev0 → ev1  (gather + NCCL)
 *   scatter_ms = ev1 → ev2  (scatter 回 vertex_data)
 *   segsm_ms   = ev2 → ev3  (memset + segment_sum)
 *   prupd_ms   = ev3 → ev4  (pagerank_update)
 *
 * Design overview（与 v1 相同）
 * ───────────────
 *  • One MPI rank per GPU (process-per-device model).
 *  • Graph partition: EBP (Edge-Balanced Partition).
 *    Optional: --partition=file  reads a pre-computed .part.<n> file.
 *  • Each rank builds a local CSR subgraph (local vertex rows, global column IDs).
 *  • Communication pattern: irregular all-to-all P2P via NCCL.
 *  • Computation: hybrid V5 segment-sum.
 *
 * Usage:
 *   mpirun -n <G> ./pagerank_multigpu_v2 <graph_path> <num_iters> [damping] [--partition=file]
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

struct CommPlan {
    vector<vector<int>>    send_counts;
    vector<vector<size_t>> send_offsets;
    vector<vector<size_t>> recv_offsets;
    vector<size_t>         recv_totals;
};

struct SubGraph {
    int  n_local;
    int  n_global;

    int*  d_row_ptr;
    int*  d_columns;
    int*  d_local_vertices;
    int*  d_out_degrees;

    int   small_count;
    int   v5_warp_total;
    int   edges_per_warp;
    int*  d_small_nodes;
    int*  d_v5_warp_map;
    int*  d_v5_warp_start;
};

struct PRState {
    float* d_vertex_data;
    float* d_pr_local;
    float* d_aggRes;
};

struct CommBuffers {
    int*   d_send_id;
    int*   d_recv_id;
    float* d_send_attr;
    float* d_recv_attr;

    size_t       send_count;
    size_t       recv_count;
    cudaStream_t stream;
};

/* ================================================================
 * GPU kernels  （与 v1 完全相同）
 * ================================================================ */

__global__ void index_select_kernel(const float* __restrict__ src,
                                    const int*   __restrict__ idx,
                                    float*       __restrict__ dst,
                                    int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) dst[tid] = src[idx[tid]];
}

__global__ void index_scatter_kernel(float*       __restrict__ dst,
                                     const int*   __restrict__ idx,
                                     const float* __restrict__ src,
                                     int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) dst[idx[tid]] = src[tid];
}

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
    aggRes[node] = sum;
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

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, (unsigned)offset);

    if (lane_id == 0)
        atomicAdd(&aggRes[node], sum);
}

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
 * Graph I/O  （与 v1 完全相同）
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
 * Graph partition helpers  （与 v1 完全相同）
 * ================================================================ */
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
 * Build communication plan  （与 v1 完全相同）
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

    vector<vector<set<int>>> send_sets(nranks, vector<set<int>>(nranks));

    for (int i = 0; i < n_verts; ++i) {
        int ri = partition[i];
        for (int e = row_ptr[i]; e < row_ptr[i + 1]; ++e) {
            int nb = columns[e];
            int rn = partition[nb];
            if (rn != ri)
                send_sets[ri][rn].insert(i);
        }
    }

    vector<vector<vector<int>>> send_lists(nranks, vector<vector<int>>(nranks));
    for (int src = 0; src < nranks; ++src)
        for (int dst = 0; dst < nranks; ++dst) {
            send_lists[src][dst].assign(send_sets[src][dst].begin(),
                                        send_sets[src][dst].end());
            plan.send_counts[src][dst] = (int)send_lists[src][dst].size();
        }

    for (int src = 0; src < nranks; ++src) {
        size_t off = 0;
        for (int dst = 0; dst < nranks; ++dst) {
            plan.send_offsets[src][dst] = off;
            off += plan.send_counts[src][dst];
        }
    }

    for (int dst = 0; dst < nranks; ++dst) {
        size_t off = 0;
        for (int src = 0; src < nranks; ++src) {
            plan.recv_offsets[dst][src] = off;
            off += plan.send_counts[src][dst];
        }
        plan.recv_totals[dst] = off;
    }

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
 * Build local subgraph  （与 v1 完全相同）
 * ================================================================ */
static SubGraph build_subgraph(const vector<int>& g_row_ptr,
                               const vector<int>& g_columns,
                               const vector<int>& partition,
                               int n_global,
                               int subgraph_rank)
{
    SubGraph sg{};
    sg.n_global = n_global;

    vector<int> local_vertices;
    for (int v = 0; v < n_global; ++v)
        if (partition[v] == subgraph_rank)
            local_vertices.push_back(v);

    sg.n_local = (int)local_vertices.size();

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
 * Allocate PageRank state and communication buffers  （与 v1 相同）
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
 * NCCL communicator init  （与 v1 相同）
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
 * Collect and print top-k PageRank values  （与 v1 相同）
 * ================================================================ */
static void print_top_k(const SubGraph& sg, const PRState& pr,
                        int k, int n_global, cudaStream_t stream)
{
    vector<float> h_pr_local(sg.n_local, 0.0f);
    if (sg.n_local > 0)
        CHECK_CUDA(cudaMemcpy(h_pr_local.data(), pr.d_pr_local,
                              sg.n_local * sizeof(float), cudaMemcpyDeviceToHost));

    vector<int> h_local_vertices(sg.n_local);
    if (sg.n_local > 0)
        CHECK_CUDA(cudaMemcpy(h_local_vertices.data(), sg.d_local_vertices,
                              sg.n_local * sizeof(int), cudaMemcpyDeviceToHost));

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

    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    int device_id = mpi_rank % device_count;
    CHECK_CUDA(cudaSetDevice(device_id));

    if (mpi_rank == 0) {
        printf("========================================\n");
        printf("Multi-GPU PageRank v2 (no redundant sync)\n");
        printf("  Graph     : %s\n", graph_path.c_str());
        printf("  Ranks/GPUs: %d\n", mpi_nranks);
        printf("  Iterations: %d\n", num_iters);
        printf("  Damping   : %.4f\n", damping);
        printf("  Partition : %s\n", partition_method.c_str());
        printf("========================================\n");
    }
    printf("[Rank %d] using GPU %d\n", mpi_rank, device_id);
    MPI_Barrier(MPI_COMM_WORLD);

    vector<int> row_ptr, columns;
    int n_verts = 0, n_edges = 0;
    read_graph(graph_path, row_ptr, columns, n_verts, n_edges);

    if (mpi_rank == 0)
        printf("Graph: %d vertices, %d edges\n", n_verts, n_edges);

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

    if (mpi_rank == 0) printf("Building subgraphs...\n");
    SubGraph sg = build_subgraph(row_ptr, columns, partition, n_verts, mpi_rank);
    printf("[Rank %d] subgraph: %d local vertices, %d small, %d large warps\n",
           mpi_rank, sg.n_local, sg.small_count, sg.v5_warp_total);
    MPI_Barrier(MPI_COMM_WORLD);

    ncclComm_t nccl_comm = init_nccl(device_id);

    CommBuffers buf = alloc_comm_buffers(plan, send_ids, recv_ids);
    PRState     pr  = alloc_pr_state(sg, buf.stream);

    float init_pr  = 1.0f / (float)n_verts;
    float teleport = (1.0f - damping) / (float)n_verts;

    if (sg.n_local > 0) {
        int grid = (sg.n_local + 255) / 256;
        init_vertex_data_kernel<<<grid, 256, 0, buf.stream>>>(
            pr.d_vertex_data, sg.d_local_vertices, sg.d_out_degrees,
            init_pr, sg.n_local);
        CHECK_CUDA(cudaGetLastError());
    }
    {
        vector<float> h_init(sg.n_local, init_pr);
        if (sg.n_local > 0)
            CHECK_CUDA(cudaMemcpy(pr.d_pr_local, h_init.data(),
                                  sg.n_local * sizeof(float),
                                  cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaStreamSynchronize(buf.stream));

    /* ----------------------------------------------------------------
     * PageRank iterations
     *
     * v2 关键改动：
     *   每轮所有 GPU 工作提交到同一个 stream，依靠 CUDA stream 顺序语义
     *   保证 gather → NCCL → scatter → compute 的执行顺序，
     *   删除三处中间 cudaStreamSynchronize，改为每轮末尾一次性同步。
     *
     *   CUDA Event 布局：
     *     ev0 → [index_select] → [NCCL] → ev1
     *         → [scatter]              → ev2
     *         → [memset + seg_sum]     → ev3
     *         → [pagerank_update]      → ev4
     *
     *   计时含义：
     *     comm_ms    = ev0 → ev1  (gather 内核 + NCCL 传输)
     *     scatter_ms = ev1 → ev2  (scatter 回 vertex_data)
     *     segsm_ms   = ev2 → ev3  (memset + segment_sum)
     *     prupd_ms   = ev3 → ev4  (pagerank_update)
     * ---------------------------------------------------------------- */
    if (mpi_rank == 0)
        printf("\nRunning %d PageRank iterations...\n", num_iters);

    /* 5 个复用事件，每轮重新 Record */
    cudaEvent_t ev0, ev1, ev2, ev3, ev4;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventCreate(&ev2));
    CHECK_CUDA(cudaEventCreate(&ev3));
    CHECK_CUDA(cudaEventCreate(&ev4));

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    /* 全局累计（GPU 事件时间，毫秒） */
    double total_comm_ms    = 0.0;   /* ev0→ev1: gather + NCCL          */
    double total_scatter_ms = 0.0;   /* ev1→ev2: scatter                 */
    double total_segsm_ms   = 0.0;   /* ev2→ev3: memset + segment_sum    */
    double total_prupd_ms   = 0.0;   /* ev3→ev4: pagerank_update         */
    double total_wall_ms    = 0.0;   /* CPU chrono 每轮总耗时             */

    for (int iter = 0; iter < num_iters; ++iter) {
        MPI_Barrier(MPI_COMM_WORLD);
        auto t_iter_start = chrono::high_resolution_clock::now();

        cudaStream_t s = buf.stream;
        const int BLOCK = 256;

        /* ── ev0: 迭代起点 ─────────────────────────────────────── */
        CHECK_CUDA(cudaEventRecord(ev0, s));

        /* step 1: 将本轮要发送的归一化PR值 gather 到连续发送缓冲区
         *   ★ v2: 删除此后的 cudaStreamSynchronize
         *         NCCL 在同一 stream 上，自动在本 kernel 完成后执行 */
        if (buf.send_count > 0) {
            int grid = ((int)buf.send_count + BLOCK - 1) / BLOCK;
            index_select_kernel<<<grid, BLOCK, 0, s>>>(
                pr.d_vertex_data, buf.d_send_id, buf.d_send_attr,
                (int)buf.send_count);
            CHECK_CUDA(cudaGetLastError());
        }

        /* step 2: NCCL 不规则 all-to-all
         *   ★ v2: 删除此后的 cudaStreamSynchronize
         *         scatter kernel 在同一 stream，自动在 NCCL 完成后执行 */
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

        /* ── ev1: NCCL 工作已入队，GPU 执行到此处时通信已完成 ────── */
        CHECK_CUDA(cudaEventRecord(ev1, s));

        /* step 3: 将接收到的远端顶点值 scatter 回全局 vertex_data
         *   ★ v2: 删除此后的 cudaStreamSynchronize */
        if (buf.recv_count > 0) {
            int grid = ((int)buf.recv_count + BLOCK - 1) / BLOCK;
            index_scatter_kernel<<<grid, BLOCK, 0, s>>>(
                pr.d_vertex_data, buf.d_recv_id, buf.d_recv_attr,
                (int)buf.recv_count);
            CHECK_CUDA(cudaGetLastError());
        }

        /* ── ev2: scatter 完成 = 纯计算阶段起点 ───────────────────── */
        CHECK_CUDA(cudaEventRecord(ev2, s));

        /* step 4a: 清零 aggRes */
        CHECK_CUDA(cudaMemsetAsync(pr.d_aggRes, 0, sg.n_local * sizeof(float), s));

        /* step 4b: V5 hybrid segment-sum */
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

        /* ── ev3: segment_sum 完成 ──────────────────────────────── */
        CHECK_CUDA(cudaEventRecord(ev3, s));

        /* step 5: PageRank 更新并重新归一化 */
        if (sg.n_local > 0) {
            int grid = (sg.n_local + BLOCK - 1) / BLOCK;
            pagerank_update_kernel<<<grid, BLOCK, 0, s>>>(
                pr.d_pr_local, pr.d_vertex_data,
                sg.d_local_vertices, pr.d_aggRes, sg.d_out_degrees,
                teleport, damping, sg.n_local);
            CHECK_CUDA(cudaGetLastError());
        }

        /* ── ev4: 迭代终点 ──────────────────────────────────────── */
        CHECK_CUDA(cudaEventRecord(ev4, s));

        /* ★ v2: 每轮唯一的一次 CPU-GPU 同步
         *   所有内核与 NCCL 操作均在此前提交，sync 后再读取 GPU 事件时间 */
        CHECK_CUDA(cudaStreamSynchronize(s));

        /* 读取分段 GPU 时间（仅 rank 0，避免重复统计） */
        if (mpi_rank == 0) {
            float ms01 = 0, ms12 = 0, ms23 = 0, ms34 = 0;
            CHECK_CUDA(cudaEventElapsedTime(&ms01, ev0, ev1)); /* gather+NCCL  */
            CHECK_CUDA(cudaEventElapsedTime(&ms12, ev1, ev2)); /* scatter      */
            CHECK_CUDA(cudaEventElapsedTime(&ms23, ev2, ev3)); /* memset+segsm */
            CHECK_CUDA(cudaEventElapsedTime(&ms34, ev3, ev4)); /* PR update    */
            total_comm_ms    += ms01;
            total_scatter_ms += ms12;
            total_segsm_ms   += ms23;
            total_prupd_ms   += ms34;
        }

        MPI_Barrier(MPI_COMM_WORLD);
        auto t_iter_end = chrono::high_resolution_clock::now();
        total_wall_ms += chrono::duration<double, milli>(
                             t_iter_end - t_iter_start).count();

        if (mpi_rank == 0 && (iter + 1) % 10 == 0)
            printf("  Iteration %3d/%d done\n", iter + 1, num_iters);
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaEventDestroy(ev2));
    CHECK_CUDA(cudaEventDestroy(ev3));
    CHECK_CUDA(cudaEventDestroy(ev4));

    /* ---------- timing summary ---------- */
    /* 对 comm / scatter / segsm / prupd 取 rank 0 GPU 事件时间（无需跨rank reduce）
     * 对 wall-clock 取各rank最大值（木桶效应） */
    double g_wall_ms;
    MPI_Reduce(&total_wall_ms, &g_wall_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (mpi_rank == 0) {
        double total_compute_ms = total_scatter_ms + total_segsm_ms + total_prupd_ms;
        printf("\n========================================\n");
        printf("Timing over %d iterations [v2: single sync per iter]\n", num_iters);
        printf("  (comm/compute breakdown from rank 0 GPU events)\n");
        printf("  Gather+NCCL (comm)   : %8.2f ms  (avg %6.3f ms/iter)\n",
               total_comm_ms,    total_comm_ms    / num_iters);
        printf("  Scatter              : %8.2f ms  (avg %6.3f ms/iter)\n",
               total_scatter_ms, total_scatter_ms / num_iters);
        printf("  Memset+SegmentSum    : %8.2f ms  (avg %6.3f ms/iter)\n",
               total_segsm_ms,   total_segsm_ms   / num_iters);
        printf("  PageRank update      : %8.2f ms  (avg %6.3f ms/iter)\n",
               total_prupd_ms,   total_prupd_ms   / num_iters);
        printf("----------------------------------------\n");
        printf("  Comm subtotal        : %8.2f ms  (avg %6.3f ms/iter)\n",
               total_comm_ms,    total_comm_ms    / num_iters);
        printf("  Compute subtotal     : %8.2f ms  (avg %6.3f ms/iter)\n",
               total_compute_ms, total_compute_ms / num_iters);
        printf("  Wall-clock total     : %8.2f ms  (avg %6.3f ms/iter)\n",
               g_wall_ms,        g_wall_ms        / num_iters);
        printf("========================================\n");
    }

    print_top_k(sg, pr, 10, n_verts, buf.stream);

    free_comm_buffers(buf);
    free_pr_state(pr);
    free_subgraph(sg);
    CHECK_NCCL(ncclCommDestroy(nccl_comm));

    MPI_Finalize();
    return EXIT_SUCCESS;
}
