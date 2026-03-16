/*
 * pagerank_multigpu_v5.cu
 * Multi-GPU PageRank using MPI + CUDA IPC  -- v5: Local/Remote Edge Separation for Communication-Computation Overlap
 *
 * Changes from v4:
 * - Split CSR into local-edge and remote-edge sub-CSRs per partition
 * - Local edges (partition[columns[e]] == my_rank) can be computed immediately
 * - Remote edges (partition[columns[e]] != my_rank) computed after communication
 * - Overlaps local computation with communication for better GPU utilization
 *
 * Usage:
 *   mpirun -n <G> ./pagerank_multigpu_v5 <graph_path> <num_iters> [damping] [--partition=file]
 */

#include <cuda_runtime.h>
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
};

struct PRState {
    float* d_vertex_data;
    float* d_pr_local;
    float* d_aggRes;
};

/* Segment info for one send (src_rank -> dst_rank) */
struct SendSegment {
    int dst_rank;
    int dst_device;
    size_t send_offset;      /* offset in local send_buf */
    size_t remote_offset;    /* offset in remote recv_buf */
    int count;
};

/* IPC communication buffers */
struct IPCBuffers {
    /* Local send buffer: gather into this before memcpy */
    float*  d_send_buf;
    size_t  send_total;

    /* Local recv buffer: remote ranks write here via cudaMemcpyPeer */
    float*  d_recv_buf;
    size_t  recv_total;

    /* Gather/scatter index arrays */
    int*    d_send_id;
    int*    d_recv_id;

    /* Per-segment info (host-side, used for cudaMemcpyPeerAsync calls) */
    vector<SendSegment> segments;

    /* IPC pointers to remote recv buffers (for cudaMemcpyPeer) */
    vector<float*> remote_recv_ptrs;  /* [nranks] */
    int my_device;
};

/* ================================================================
 * GPU kernels
 * ================================================================ */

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
    atomicAdd(&aggRes[node], sum);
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
 * IPC Communication Kernels
 * ================================================================ */

/*
 * ipc_gather_kernel: gathers vertex_data[send_id[i]] -> send_buf[i]
 * All local memory access — no remote writes.
 */
__global__ void ipc_gather_kernel(
    const float* __restrict__ vertex_data,
    const int*   __restrict__ send_id,
    float*       __restrict__ send_buf,
    int          send_total)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= send_total) return;
    send_buf[tid] = vertex_data[send_id[tid]];
}

/*
 * ipc_scatter_recv_kernel: scatters from local recv buffer to vertex_data.
 */
__global__ void ipc_scatter_recv_kernel(
    float*       __restrict__ vertex_data,
    const int*   __restrict__ recv_id,
    const float* __restrict__ recv_buf,
    int          recv_total)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= recv_total) return;
    vertex_data[recv_id[tid]] = recv_buf[tid];
}

/* ================================================================
 * Graph I/O (same as v3)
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
 * Graph partition helpers (same as v3)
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
 * Build communication plan (same as v3)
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
 * Build local subgraph with local/remote edge separation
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

    vector<int> local_row_ptr_full(sg.n_local + 1, 0);  // original full CSR (keep for out_degrees)
    vector<int> local_cols_full;  // all edges (keep original)
    vector<int> loc_row_ptr(sg.n_local + 1, 0);   // local-edge CSR
    vector<int> loc_cols;
    vector<int> rem_row_ptr(sg.n_local + 1, 0);   // remote-edge CSR
    vector<int> rem_cols;
    vector<int> out_degrees(sg.n_local);

    for (int i = 0; i < sg.n_local; ++i) {
        int gv = local_vertices[i];
        int deg = g_row_ptr[gv + 1] - g_row_ptr[gv];
        out_degrees[i] = deg;
        for (int e = g_row_ptr[gv]; e < g_row_ptr[gv + 1]; ++e) {
            int col = g_columns[e];
            local_cols_full.push_back(col);
            if (partition[col] == subgraph_rank)
                loc_cols.push_back(col);
            else
                rem_cols.push_back(col);
        }
        local_row_ptr_full[i + 1] = (int)local_cols_full.size();
        loc_row_ptr[i + 1] = (int)loc_cols.size();
        rem_row_ptr[i + 1] = (int)rem_cols.size();
    }

    sg.edges_per_warp = V5_EDGES_PER_WARP;

    /* Build full-CSR hybrid classification (kept for struct consistency) */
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

    /* Upload full CSR */
    CHECK_CUDA(cudaMalloc(&sg.d_row_ptr, (sg.n_local + 1) * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(sg.d_row_ptr, local_row_ptr_full.data(),
                          (sg.n_local + 1) * sizeof(int), cudaMemcpyHostToDevice));

    if (!local_cols_full.empty()) {
        CHECK_CUDA(cudaMalloc(&sg.d_columns, local_cols_full.size() * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_columns, local_cols_full.data(),
                              local_cols_full.size() * sizeof(int), cudaMemcpyHostToDevice));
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

    /* ---- Build local-edge hybrid classification ---- */
    {
        vector<int> small_nodes, large_nodes;
        for (int i = 0; i < sg.n_local; ++i) {
            int deg = loc_row_ptr[i+1] - loc_row_ptr[i];
            if (deg == 0) continue;
            if (deg < V5_WARP_THRESHOLD)
                small_nodes.push_back(i);
            else
                large_nodes.push_back(i);
        }
        sg.local_small_count = (int)small_nodes.size();

        vector<int> warp_map;
        vector<int> warp_start(sg.n_local, 0);
        int warp_total = 0;
        for (int node : large_nodes) {
            int deg = loc_row_ptr[node+1] - loc_row_ptr[node];
            int nwarps = (deg + sg.edges_per_warp - 1) / sg.edges_per_warp;
            warp_start[node] = warp_total;
            for (int k = 0; k < nwarps; ++k)
                warp_map.push_back(node);
            warp_total += nwarps;
        }
        sg.local_v5_warp_total = warp_total;

        // Upload to GPU
        CHECK_CUDA(cudaMalloc(&sg.d_local_row_ptr, (sg.n_local + 1) * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_local_row_ptr, loc_row_ptr.data(), (sg.n_local + 1) * sizeof(int), cudaMemcpyHostToDevice));

        if (!loc_cols.empty()) {
            CHECK_CUDA(cudaMalloc(&sg.d_local_columns, loc_cols.size() * sizeof(int)));
            CHECK_CUDA(cudaMemcpy(sg.d_local_columns, loc_cols.data(), loc_cols.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (sg.local_small_count > 0) {
            CHECK_CUDA(cudaMalloc(&sg.d_local_small_nodes, sg.local_small_count * sizeof(int)));
            CHECK_CUDA(cudaMemcpy(sg.d_local_small_nodes, small_nodes.data(), sg.local_small_count * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (warp_total > 0) {
            CHECK_CUDA(cudaMalloc(&sg.d_local_v5_warp_map, warp_total * sizeof(int)));
            CHECK_CUDA(cudaMemcpy(sg.d_local_v5_warp_map, warp_map.data(), warp_total * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (sg.n_local > 0) {
            CHECK_CUDA(cudaMalloc(&sg.d_local_v5_warp_start, sg.n_local * sizeof(int)));
            CHECK_CUDA(cudaMemcpy(sg.d_local_v5_warp_start, warp_start.data(), sg.n_local * sizeof(int), cudaMemcpyHostToDevice));
        }
    }

    /* ---- Build remote-edge hybrid classification ---- */
    {
        vector<int> small_nodes, large_nodes;
        for (int i = 0; i < sg.n_local; ++i) {
            int deg = rem_row_ptr[i+1] - rem_row_ptr[i];
            if (deg == 0) continue;
            if (deg < V5_WARP_THRESHOLD)
                small_nodes.push_back(i);
            else
                large_nodes.push_back(i);
        }
        sg.remote_small_count = (int)small_nodes.size();

        vector<int> warp_map;
        vector<int> warp_start(sg.n_local, 0);
        int warp_total = 0;
        for (int node : large_nodes) {
            int deg = rem_row_ptr[node+1] - rem_row_ptr[node];
            int nwarps = (deg + sg.edges_per_warp - 1) / sg.edges_per_warp;
            warp_start[node] = warp_total;
            for (int k = 0; k < nwarps; ++k)
                warp_map.push_back(node);
            warp_total += nwarps;
        }
        sg.remote_v5_warp_total = warp_total;

        // Upload to GPU
        CHECK_CUDA(cudaMalloc(&sg.d_remote_row_ptr, (sg.n_local + 1) * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(sg.d_remote_row_ptr, rem_row_ptr.data(), (sg.n_local + 1) * sizeof(int), cudaMemcpyHostToDevice));

        if (!rem_cols.empty()) {
            CHECK_CUDA(cudaMalloc(&sg.d_remote_columns, rem_cols.size() * sizeof(int)));
            CHECK_CUDA(cudaMemcpy(sg.d_remote_columns, rem_cols.data(), rem_cols.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (sg.remote_small_count > 0) {
            CHECK_CUDA(cudaMalloc(&sg.d_remote_small_nodes, sg.remote_small_count * sizeof(int)));
            CHECK_CUDA(cudaMemcpy(sg.d_remote_small_nodes, small_nodes.data(), sg.remote_small_count * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (warp_total > 0) {
            CHECK_CUDA(cudaMalloc(&sg.d_remote_v5_warp_map, warp_total * sizeof(int)));
            CHECK_CUDA(cudaMemcpy(sg.d_remote_v5_warp_map, warp_map.data(), warp_total * sizeof(int), cudaMemcpyHostToDevice));
        }
        if (sg.n_local > 0) {
            CHECK_CUDA(cudaMalloc(&sg.d_remote_v5_warp_start, sg.n_local * sizeof(int)));
            CHECK_CUDA(cudaMemcpy(sg.d_remote_v5_warp_start, warp_start.data(), sg.n_local * sizeof(int), cudaMemcpyHostToDevice));
        }
    }

    return sg;
}

static void free_subgraph(SubGraph& sg) {
    // original
    if (sg.d_row_ptr)        cudaFree(sg.d_row_ptr);
    if (sg.d_columns)        cudaFree(sg.d_columns);
    if (sg.d_local_vertices) cudaFree(sg.d_local_vertices);
    if (sg.d_out_degrees)    cudaFree(sg.d_out_degrees);
    if (sg.d_small_nodes)    cudaFree(sg.d_small_nodes);
    if (sg.d_v5_warp_map)    cudaFree(sg.d_v5_warp_map);
    if (sg.d_v5_warp_start)  cudaFree(sg.d_v5_warp_start);
    // local-edge
    if (sg.d_local_row_ptr)       cudaFree(sg.d_local_row_ptr);
    if (sg.d_local_columns)       cudaFree(sg.d_local_columns);
    if (sg.d_local_small_nodes)   cudaFree(sg.d_local_small_nodes);
    if (sg.d_local_v5_warp_map)   cudaFree(sg.d_local_v5_warp_map);
    if (sg.d_local_v5_warp_start) cudaFree(sg.d_local_v5_warp_start);
    // remote-edge
    if (sg.d_remote_row_ptr)       cudaFree(sg.d_remote_row_ptr);
    if (sg.d_remote_columns)       cudaFree(sg.d_remote_columns);
    if (sg.d_remote_small_nodes)   cudaFree(sg.d_remote_small_nodes);
    if (sg.d_remote_v5_warp_map)   cudaFree(sg.d_remote_v5_warp_map);
    if (sg.d_remote_v5_warp_start) cudaFree(sg.d_remote_v5_warp_start);
}

/* ================================================================
 * Allocate PageRank state (same as v3)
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

/* ================================================================
 * IPC setup: allocate send/recv buffers, enable peer access,
 * exchange IPC handles, build segment map
 * ================================================================ */
static IPCBuffers alloc_ipc_buffers(const CommPlan& plan,
                                     const vector<int>& send_ids,
                                     const vector<int>& recv_ids,
                                     int nranks, int my_rank)
{
    IPCBuffers ipc{};
    ipc.send_total = send_ids.size();
    ipc.recv_total = recv_ids.size();
    ipc.my_device  = my_rank;  /* rank == device in this setup */

    /* Allocate local send buffer */
    size_t send_bytes = max((size_t)1, ipc.send_total) * sizeof(float);
    CHECK_CUDA(cudaMalloc(&ipc.d_send_buf, send_bytes));

    /* Allocate local recv buffer */
    size_t recv_bytes = max((size_t)1, ipc.recv_total) * sizeof(float);
    CHECK_CUDA(cudaMalloc(&ipc.d_recv_buf, recv_bytes));
    CHECK_CUDA(cudaMemset(ipc.d_recv_buf, 0, recv_bytes));

    /* Enable peer access for all GPU pairs */
    for (int r = 0; r < nranks; ++r) {
        if (r == my_rank) continue;
        int can_access = 0;
        CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, my_rank, r));
        if (can_access) {
            cudaError_t err = cudaDeviceEnablePeerAccess(r, 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                CHECK_CUDA(err);
            }
        }
    }

    /* Get IPC handle for recv buffer and exchange via MPI */
    cudaIpcMemHandle_t my_handle;
    CHECK_CUDA(cudaIpcGetMemHandle(&my_handle, ipc.d_recv_buf));

    vector<cudaIpcMemHandle_t> all_handles(nranks);
    CHECK_MPI(MPI_Allgather(&my_handle, sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                            all_handles.data(), sizeof(cudaIpcMemHandle_t), MPI_BYTE,
                            MPI_COMM_WORLD));

    /* Open remote recv buffer handles */
    ipc.remote_recv_ptrs.resize(nranks, nullptr);
    for (int r = 0; r < nranks; ++r) {
        if (r == my_rank) {
            ipc.remote_recv_ptrs[r] = ipc.d_recv_buf;
        } else {
            void* ptr;
            CHECK_CUDA(cudaIpcOpenMemHandle(&ptr, all_handles[r],
                                            cudaIpcMemLazyEnablePeerAccess));
            ipc.remote_recv_ptrs[r] = (float*)ptr;
        }
    }

    /* Upload send_id and recv_id */
    if (ipc.send_total > 0) {
        CHECK_CUDA(cudaMalloc(&ipc.d_send_id, ipc.send_total * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(ipc.d_send_id, send_ids.data(),
                              ipc.send_total * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (ipc.recv_total > 0) {
        CHECK_CUDA(cudaMalloc(&ipc.d_recv_id, ipc.recv_total * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(ipc.d_recv_id, recv_ids.data(),
                              ipc.recv_total * sizeof(int), cudaMemcpyHostToDevice));
    }

    /* Build segment list for cudaMemcpyPeerAsync calls */
    for (int dst = 0; dst < nranks; ++dst) {
        if (dst == my_rank) continue;
        int cnt = plan.send_counts[my_rank][dst];
        if (cnt == 0) continue;

        SendSegment seg;
        seg.dst_rank      = dst;
        seg.dst_device    = dst;  /* rank == device */
        seg.send_offset   = plan.send_offsets[my_rank][dst];
        seg.remote_offset = plan.recv_offsets[dst][my_rank];
        seg.count         = cnt;
        ipc.segments.push_back(seg);
    }

    return ipc;
}

static void free_ipc_buffers(IPCBuffers& ipc)
{
    /* Close IPC handles (skip self) */
    for (int r = 0; r < (int)ipc.remote_recv_ptrs.size(); ++r) {
        if (r != mpi_rank && ipc.remote_recv_ptrs[r])
            cudaIpcCloseMemHandle(ipc.remote_recv_ptrs[r]);
    }
    if (ipc.d_send_buf)  cudaFree(ipc.d_send_buf);
    if (ipc.d_recv_buf)  cudaFree(ipc.d_recv_buf);
    if (ipc.d_send_id)   cudaFree(ipc.d_send_id);
    if (ipc.d_recv_id)   cudaFree(ipc.d_recv_id);
}

/* ================================================================
 * Collect and print top-k PageRank values (same as v3)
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
        printf("Multi-GPU PageRank v5 (Local/Remote Overlap)\n");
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
    printf("[Rank %d] subgraph: %d local vertices, local_edges: small=%d large_warps=%d, remote_edges: small=%d large_warps=%d\n",
           mpi_rank, sg.n_local, sg.local_small_count, sg.local_v5_warp_total,
           sg.remote_small_count, sg.remote_v5_warp_total);
    MPI_Barrier(MPI_COMM_WORLD);

    /* Allocate IPC buffers */
    IPCBuffers ipc = alloc_ipc_buffers(plan, send_ids, recv_ids, mpi_nranks, mpi_rank);

    if (mpi_rank == 0)
        printf("IPC memcpy-peer: send_total=%zu, recv_total=%zu, segments=%d\n",
               ipc.send_total, ipc.recv_total, (int)ipc.segments.size());
    MPI_Barrier(MPI_COMM_WORLD);

    /* Create streams and events */
    cudaStream_t stream_comm, stream_comp;
    CHECK_CUDA(cudaStreamCreate(&stream_comm));
    CHECK_CUDA(cudaStreamCreate(&stream_comp));

    cudaEvent_t gather_done, compute_done;
    CHECK_CUDA(cudaEventCreateWithFlags(&gather_done,   cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&compute_done,  cudaEventDisableTiming));

    /* Allocate PR state */
    PRState pr = alloc_pr_state(sg, stream_comp);

    float init_pr  = 1.0f / (float)n_verts;
    float teleport = (1.0f - damping) / (float)n_verts;

    if (sg.n_local > 0) {
        int grid = (sg.n_local + 255) / 256;
        init_vertex_data_kernel<<<grid, 256, 0, stream_comp>>>(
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
    CHECK_CUDA(cudaStreamSynchronize(stream_comp));

    /* ----------------------------------------------------------------
     * PageRank iterations  (v5: local/remote overlap)
     *
     * Each iteration:
     * 1. stream_comm: [wait compute_done] -> gather kernel
     * 2. stream_comp: memset aggRes -> local-edge segment_sum (overlaps with comm)
     * 3. Host: sync stream_comm -> cudaMemcpyPeerAsync -> sync -> MPI_Barrier
     * 4. stream_comp: scatter recv -> remote-edge segment_sum -> PR_update -> record compute_done
     * ---------------------------------------------------------------- */
    if (mpi_rank == 0)
        printf("\nRunning %d PageRank iterations...\n", num_iters);

    const int BLOCK = 256;

    MPI_Barrier(MPI_COMM_WORLD);
    auto t_start = chrono::high_resolution_clock::now();

    for (int iter = 0; iter < num_iters; ++iter) {

        /* -- Phase 1: Gather vertex_data into send_buf (on stream_comm) -- */
        if (iter > 0)
            CHECK_CUDA(cudaStreamWaitEvent(stream_comm, compute_done, 0));

        if (ipc.send_total > 0) {
            int grid = ((int)ipc.send_total + BLOCK - 1) / BLOCK;
            ipc_gather_kernel<<<grid, BLOCK, 0, stream_comm>>>(
                pr.d_vertex_data, ipc.d_send_id, ipc.d_send_buf, (int)ipc.send_total);
            CHECK_CUDA(cudaGetLastError());
        }

        /* -- Phase 2: Enqueue LOCAL computation on stream_comp BEFORE host blocks -- */
        if (iter > 0)
            CHECK_CUDA(cudaStreamWaitEvent(stream_comp, compute_done, 0));

        CHECK_CUDA(cudaMemsetAsync(pr.d_aggRes, 0, sg.n_local * sizeof(float), stream_comp));

        if (sg.local_small_count > 0) {
            int grid = (sg.local_small_count + BLOCK - 1) / BLOCK;
            segment_sum_v5_small<<<grid, BLOCK, 0, stream_comp>>>(
                sg.d_local_row_ptr, sg.d_local_columns,
                pr.d_vertex_data, pr.d_aggRes,
                sg.d_local_small_nodes, sg.local_small_count);
            CHECK_CUDA(cudaGetLastError());
        }
        if (sg.local_v5_warp_total > 0) {
            int total_warp_threads = sg.local_v5_warp_total * 32;
            int grid = (total_warp_threads + BLOCK - 1) / BLOCK;
            segment_sum_v5_large<<<grid, BLOCK, 0, stream_comp>>>(
                sg.d_local_row_ptr, sg.d_local_columns,
                pr.d_vertex_data, pr.d_aggRes,
                sg.d_local_v5_warp_map, sg.d_local_v5_warp_start,
                sg.local_v5_warp_total, sg.edges_per_warp);
            CHECK_CUDA(cudaGetLastError());
        }

        /* -- Phase 3: Host blocks for communication -- */
        CHECK_CUDA(cudaStreamSynchronize(stream_comm));  // wait gather

        for (const auto& seg : ipc.segments) {
            CHECK_CUDA(cudaMemcpyPeerAsync(
                ipc.remote_recv_ptrs[seg.dst_rank] + seg.remote_offset,
                seg.dst_device,
                ipc.d_send_buf + seg.send_offset,
                ipc.my_device,
                seg.count * sizeof(float),
                stream_comm));
        }

        CHECK_CUDA(cudaStreamSynchronize(stream_comm));  // wait memcpy
        MPI_Barrier(MPI_COMM_WORLD);

        /* -- Phase 4: Scatter + Remote computation (on stream_comp) -- */
        if (ipc.recv_total > 0) {
            int grid = ((int)ipc.recv_total + BLOCK - 1) / BLOCK;
            ipc_scatter_recv_kernel<<<grid, BLOCK, 0, stream_comp>>>(
                pr.d_vertex_data, ipc.d_recv_id, ipc.d_recv_buf, (int)ipc.recv_total);
            CHECK_CUDA(cudaGetLastError());
        }

        if (sg.remote_small_count > 0) {
            int grid = (sg.remote_small_count + BLOCK - 1) / BLOCK;
            segment_sum_v5_small<<<grid, BLOCK, 0, stream_comp>>>(
                sg.d_remote_row_ptr, sg.d_remote_columns,
                pr.d_vertex_data, pr.d_aggRes,
                sg.d_remote_small_nodes, sg.remote_small_count);
            CHECK_CUDA(cudaGetLastError());
        }
        if (sg.remote_v5_warp_total > 0) {
            int total_warp_threads = sg.remote_v5_warp_total * 32;
            int grid = (total_warp_threads + BLOCK - 1) / BLOCK;
            segment_sum_v5_large<<<grid, BLOCK, 0, stream_comp>>>(
                sg.d_remote_row_ptr, sg.d_remote_columns,
                pr.d_vertex_data, pr.d_aggRes,
                sg.d_remote_v5_warp_map, sg.d_remote_v5_warp_start,
                sg.remote_v5_warp_total, sg.edges_per_warp);
            CHECK_CUDA(cudaGetLastError());
        }

        /* -- Phase 5: PageRank update -- */
        if (sg.n_local > 0) {
            int grid = (sg.n_local + BLOCK - 1) / BLOCK;
            pagerank_update_kernel<<<grid, BLOCK, 0, stream_comp>>>(
                pr.d_pr_local, pr.d_vertex_data,
                sg.d_local_vertices, pr.d_aggRes, sg.d_out_degrees,
                teleport, damping, sg.n_local);
            CHECK_CUDA(cudaGetLastError());
        }

        CHECK_CUDA(cudaEventRecord(compute_done, stream_comp));
    }

    /* Synchronize all streams */
    CHECK_CUDA(cudaStreamSynchronize(stream_comm));
    CHECK_CUDA(cudaStreamSynchronize(stream_comp));

    auto t_end = chrono::high_resolution_clock::now();
    double total_wall_ms = chrono::duration<double, milli>(t_end - t_start).count();

    /* ---------- timing summary ---------- */
    double g_wall_ms;
    MPI_Reduce(&total_wall_ms, &g_wall_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (mpi_rank == 0) {
        printf("\n========================================\n");
        printf("Timing over %d iterations [v5: Local/Remote Overlap]\n", num_iters);
        printf("  Wall-clock total     : %8.2f ms  (avg %6.3f ms/iter)\n",
               g_wall_ms, g_wall_ms / num_iters);
        printf("========================================\n");
    }

    print_top_k(sg, pr, 10, n_verts, stream_comp);

    /* Cleanup */
    CHECK_CUDA(cudaEventDestroy(gather_done));
    CHECK_CUDA(cudaEventDestroy(compute_done));
    CHECK_CUDA(cudaStreamDestroy(stream_comm));
    CHECK_CUDA(cudaStreamDestroy(stream_comp));

    free_ipc_buffers(ipc);
    free_pr_state(pr);
    free_subgraph(sg);

    MPI_Finalize();
    return EXIT_SUCCESS;
}
