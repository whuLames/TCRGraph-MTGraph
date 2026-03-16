// 基于 MPI + CUDA IPC 的多 GPU 点对点通信实现：多进程单卡，每个进程负责一个 GPU
// 使用 MPI 进行进程管理，使用 CUDA IPC 进行跨进程的 GPU 直接内存访问
#include <cstddef>
#include <cuda_runtime.h>
#include <mpi.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
#include <iostream>
#include <fstream>
#include <set>


using namespace std;

// 全局变量：当前进程的 rank（在 MPI_Init 后设置）
int mpi_rank = -1;
int mpi_nranks = -1;

// CUDA kernel 前向声明（定义在 utils.cu 中，通过链接 utils.cu 使用）
// 注意：这些 kernel 需要在 Makefile 中确保 utils.cu 被编译和链接
__global__ void index_scatter_kernel(float* __restrict__ data,
                                     const int* __restrict__ index,
                                     const float* __restrict__ values,
                                     int n_index);

__global__ void opt_segment_sum_reduce_kernel(int* rowPtr,
                                              int* columns,
                                              float* aggData,
                                              float* aggRes,
                                              int* threadMap,
                                              int* threadStart,
                                              int numThread,
                                              int vertexNumEachThread);

#define CHECK_CUDA(call)                                                            \
    do {                                                                            \
        cudaError_t err = (call);                                                   \
        if (err != cudaSuccess) {                                                   \
            fprintf(stderr, "[Rank %d] CUDA error %s at %s:%d\n", mpi_rank, cudaGetErrorString(err),    \
                    __FILE__, __LINE__);                                            \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                               \
        }                                                                           \
    } while (0)

#define CHECK_MPI(call)                                                            \
    do {                                                                            \
        int err = (call);                                                           \
        if (err != MPI_SUCCESS) {                                                   \
            char err_str[MPI_MAX_ERROR_STRING];                                     \
            int err_len;                                                            \
            MPI_Error_string(err, err_str, &err_len);                               \
            fprintf(stderr, "[Rank %d] MPI error at %s:%d: %s\n", mpi_rank, __FILE__, __LINE__, err_str); \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                               \
        }                                                                           \
    } while (0)

struct CommPlan {
    std::vector<std::vector<int>> send_counts;      // [src][dst] 要发送的元素个数
    std::vector<std::vector<size_t>> send_offsets;   // [src][dst] 源缓冲区偏移
    std::vector<std::vector<size_t>> recv_offsets;   // [dst][src] 目标缓冲区偏移
    std::vector<size_t> recv_totals;                // 每个 rank 需要接收的总元素数
};

template<typename IndexType>
void read_graph(const std::string& path,
                std::vector<IndexType>& row_ptr,
                std::vector<int>& columns,
                size_t& num_vertices,
                size_t& num_edges) {
    // 读取 row_ptr
    std::ifstream fin_row(path + "/csr_vlist.bin", std::ios::binary | std::ios::ate);
    if (!fin_row) {
        std::cerr << "Cannot open " << path << "/csr_vlist.bin" << std::endl;
        std::exit(1);
    }
    std::streamsize row_sz = fin_row.tellg();
    if (row_sz % sizeof(IndexType) != 0) {
        std::cerr << "csr_vlist.bin file size not aligned!" << std::endl;
        std::exit(1);
    }
    num_vertices = static_cast<size_t>(row_sz / sizeof(IndexType) - 1);
    fin_row.seekg(0, std::ios::beg);
    row_ptr.resize(num_vertices + 1);
    fin_row.read(reinterpret_cast<char*>(row_ptr.data()), row_sz);
    fin_row.close();

    // 读取 columns
    std::ifstream fin_col(path + "/csr_elist.bin", std::ios::binary | std::ios::ate);
    if (!fin_col) {
        std::cerr << "Cannot open " << path << "/csr_elist.bin" << std::endl;
        std::exit(1);
    }
    std::streamsize col_sz = fin_col.tellg();
    if (col_sz % sizeof(int) != 0) {
        std::cerr << "csr_elist.bin file size not aligned!" << std::endl;
        std::exit(1);
    }
    num_edges = static_cast<size_t>(col_sz / sizeof(int));
    fin_col.seekg(0, std::ios::beg);
    columns.resize(num_edges);
    fin_col.read(reinterpret_cast<char*>(columns.data()), col_sz);
    fin_col.close();
}

template<typename IndexType>
void ebp(const vector<IndexType>& row_start, const vector<int>& edge_dst, int nnodes, int nedges, int nparts, vector<int>& partition_graph)
{
    /*
    The Edge Balanced Graph Partition For csr-format Graph
    partition_graph: A vertex map, map the original vertex to the partitioned subgraph
    */
    std::vector<int> degrees(nnodes, 0);

    for(int i = 0; i < nnodes; ++i) {
        degrees[i] = row_start[i+1] - row_start[i];
    }
    if (mpi_rank == 0) {
        cout << "get degrees !" << endl;
    }
    int avg_edges_per_part = nedges / nparts;
    int extra_edges = nedges % nparts;

    int cur_part = 0;
    int cur_part_edges = 0;
    int part_limit = avg_edges_per_part + (extra_edges > 0 ? 1 : 0);
    int num = 0;
    partition_graph.reserve(nnodes);
    for(int i = 0; i < nnodes; ++i) {
        partition_graph[i] = cur_part;
        cur_part_edges += degrees[i];
        num ++;
        if(cur_part_edges >= part_limit && cur_part < nparts-1) {
            ++cur_part;
            cur_part_edges = 0;
            --extra_edges;
            part_limit = avg_edges_per_part + (extra_edges > 0 ? 1 : 0);
            num = 0;
        }
    }
    if(num && mpi_rank == 0) {
        printf("The vertex in %d subgraph is %d \n", cur_part, num);
    }
}

// 更新: h_src 拆为 h_src_id (节点ID) 和 h_src_attr (节点数据)，节点属性整体（节点顺序对齐的float向量）作为参数传入
CommPlan build_plan_for_graph(
    int nranks,
    const std::string& filepath,
    std::vector<std::vector<int>>& h_src_id,    // out: 按rank分，每rank一组，节点ID列表
    std::vector<std::vector<float>>& h_src_attr,  // out: 按rank分，每rank一组，节点属性列表（与h_src_id一一对应）
    const std::vector<float>& node_data           // in: 全部节点属性（顶点数长度），对齐节点序号
)
{
    /*
    build the p2p comm plan for the specific graph:
    1. read the csr-format graph from the file
    2. construct the p2p comm plan and the elements list for each rank
    注意：所有进程都会执行这个函数，但只有当前 rank 的数据会被使用
    */
    CommPlan plan;
    plan.send_counts.assign(nranks, std::vector<int>(nranks, 0)); // send_counts[i][i] = 0
    plan.send_offsets.assign(nranks, std::vector<size_t>(nranks, 0));
    plan.recv_offsets.assign(nranks, std::vector<size_t>(nranks, 0));
    plan.recv_totals.assign(nranks, 0);

    // read the csr graph
    std::vector<int> row_ptr;
    std::vector<int> columns;
    size_t num_vertices, num_edges;
    read_graph<int>(filepath, row_ptr, columns, num_vertices, num_edges);
    if (mpi_rank == 0) {
        std::cout << "row_ptr: " << row_ptr.size() << " columns: " << columns.size() << std::endl;
        std::cout << "num_vertices: " << num_vertices << " num_edges: " << num_edges << std::endl;
    }
    std::vector<int> partitioned_graph;
    // partition the graph 
    ebp<int>(row_ptr, columns, num_vertices, num_edges, nranks, partitioned_graph);

    // 校验 node_data 长度
    if (node_data.size() != num_vertices) {
        if (mpi_rank == 0) {
            std::cerr << "[ERROR] node_data size (" << node_data.size()
                << ") != num_vertices (" << num_vertices << ")" << std::endl;
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
    // 初始化 send_message: send_message[src][dst] 存储 rank src 向 rank dst 发送的顶点 ID 列表
    std::vector<std::vector<std::vector<int>>> send_message(nranks);
    for (int src = 0; src < nranks; ++src) {
        send_message[src].resize(nranks);
    }

    // 使用 set 来去重，避免重复添加相同的顶点
    std::vector<std::vector<std::set<int>>> send_message_sets(nranks);
    for (int src = 0; src < nranks; ++src) {
        send_message_sets[src].resize(nranks);
    }

    size_t all_message_count = 0;
    // 遍历所有边，构建 send_message
    for(size_t i = 0; i < num_vertices; i ++) {
        int self_id = partitioned_graph[i];
        for(size_t start = row_ptr[i]; start < row_ptr[i + 1]; start ++) {
            size_t neighbor = columns[start];
            int neighbor_id = partitioned_graph[neighbor];
            if(neighbor_id != self_id) {
                // 顶点 i 属于 rank self_id，邻居属于 rank neighbor_id
                // rank self_id 需要向 rank neighbor_id 发送顶点 i 的信息
                // 使用 set 去重（对于无向图，每条边会被遍历两次）
                if (send_message_sets[self_id][neighbor_id].find(static_cast<int>(i)) == send_message_sets[self_id][neighbor_id].end()) {
                    send_message_sets[self_id][neighbor_id].insert(static_cast<int>(i));
                    send_message[self_id][neighbor_id].push_back(static_cast<int>(i));
                    plan.send_counts[self_id][neighbor_id]++;
                    all_message_count ++;
                }
            }
        }
    }
    if (mpi_rank == 0) {
        std::cout << "The Global Message Count: " << all_message_count << std::endl;
    }

    // 初始化 h_src_id 和 h_src_attr: 为每个 rank 分配空间
    h_src_id.clear();
    h_src_attr.clear();
    h_src_id.resize(nranks);
    h_src_attr.resize(nranks);

    // 对于每个 rank src，按照 dst 的顺序拼接数据
    for (int src = 0; src < nranks; ++src) {
        size_t current_offset = 0;
        for (int dst = 0; dst < nranks; ++dst) {
            plan.send_offsets[src][dst] = current_offset;

            for (int vertex_id : send_message[src][dst]) {
                // 节点ID最大可达1亿，float（24位有效数字）只能精确表示到16777216，转为float将丢失精度！如需支持节点数>1千万，必须用int或int64_t存储ID。
                h_src_id[src].push_back(static_cast<int>(vertex_id));      // 保持节点ID为int类型，防止float精度丢失
                h_src_attr[src].push_back(node_data[vertex_id]);             // 节点属性
                current_offset++;
            }
        }
    }

    // 计算 recv_offsets 和 recv_totals
    // 对每个 "dst" 需要接收的总元素数量
    for (int dst = 0; dst < nranks; ++dst) {
        size_t current_offset = 0;
        for (int src = 0; src < nranks; ++src) {
            plan.recv_offsets[dst][src] = current_offset;
            current_offset += static_cast<size_t>(plan.send_counts[src][dst]);
        }
        plan.recv_totals[dst] = current_offset;
    }

    if (mpi_rank == 0) {
        for(int i = 0; i < nranks; i ++) {
            std::cout << "rank " << i << " needs to receive " << plan.recv_totals[i] << " elements (id+attr pairs)" << std::endl;
        }
    }
    return plan;
}

// IPC 句柄和远端指针封装
struct IpcHandlePack {
    cudaIpcMemHandle_t recv_id_handle;
    cudaIpcMemHandle_t recv_attr_handle;
};

struct PeerIpcPtrs {
    std::vector<int*> recv_id_ptrs;      // size = nranks
    std::vector<float*> recv_attr_ptrs;  // size = nranks
    std::vector<bool> opened_remote;     // 是否对该 rank 的缓冲区执行了 cudaIpcOpenMemHandle
};

// 分配 GPU 缓冲区并初始化数据
// 现在同时发送节点 ID（int32）和节点属性（float）
struct GPUBuffers {
    int*   d_send_id;
    int*   d_recv_id;
    float* d_send_attr;
    float* d_recv_attr;
    cudaStream_t stream;
    size_t send_count;   // 本 rank 发送的“节点个数”
    size_t recv_count;   // 本 rank 接收的“节点个数”
    IpcHandlePack ipc_handles;           // 当前 rank 的接收缓冲区 IPC 句柄
};

struct SubGraph {
    int* row_ptr;
    int* columns;
    float* vertex_data; // The whole vertex data (按局部索引存储)
    int* vertices; // The vertex located in the subgraph, typically a subset of the original graph (全局ID)
    
    // The data for optimized computation
    int* threadMap; // Map computation thread to the vertex (局部索引)
    int* threadStart; 
    int numThread;
    int vertexNumEachThread;
    int n_local_vertices; // 子图的局部顶点数
};

SubGraph build_subgraph(const std::vector<int>& row_ptr,
                        const std::vector<int>& columns,
                        const std::vector<int>& partitioned_graph,
                        const std::vector<float>& vertex_data,
                        int subgraph_rank)
{
    // 假设 row_ptr/columns 表示全局图的 CSR，partitioned_graph[i] 表示顶点 i 属于哪个子图(rank)
    // 这里构建属于 subgraph_rank 的子图，并根据 Python get_balancedMap 的逻辑计算线程映射。

    SubGraph sg{};

    const int vertexNumEachThread = 16; // 与 Python aggregate_wrapper 中的默认值保持一致
    sg.vertexNumEachThread = vertexNumEachThread;

    const int num_vertices = static_cast<int>(row_ptr.size()) - 1;

    // 1. 收集属于该子图的顶点列表
    std::vector<int> local_vertices;
    local_vertices.reserve(num_vertices);
    for (int v = 0; v < num_vertices; ++v) {
        if (partitioned_graph[v] == subgraph_rank) {
            local_vertices.push_back(v);
        }
    }

    const int local_n = static_cast<int>(local_vertices.size());

    // 2. 构建子图的 CSR 格式（row_ptr 长度为 local_n + 1，columns 只包含子图内节点的邻居）
    std::vector<int> subgraph_row_ptr(local_n + 1, 0);
    std::vector<int> subgraph_columns;
    subgraph_columns.reserve(num_vertices * 2); // 预分配空间（实际可能更少）

    // 遍历每个子图内的顶点，收集其所有邻居（邻居ID保持全局ID）
    for (int i = 0; i < local_n; ++i) {
        int global_v = local_vertices[i];
        int start = row_ptr[global_v];
        int end = row_ptr[global_v + 1];
        
        // 将该顶点的所有邻居添加到 subgraph_columns（邻居ID是全局ID）
        for (int j = start; j < end; ++j) {
            subgraph_columns.push_back(columns[j]);
        }
        
        // 更新 row_ptr
        subgraph_row_ptr[i + 1] = static_cast<int>(subgraph_columns.size());
    }

    // 3. 计算每个 local vertex 的度数（degree），对应 Python: degrees = torch.diff(rowPtr)
    std::vector<int> degrees(local_n, 0);
    for (int i = 0; i < local_n; ++i) {
        degrees[i] = subgraph_row_ptr[i + 1] - subgraph_row_ptr[i];
    }

    // 4. 计算 thread_num_each_node （Python: floor((degrees - 1) / vertexNumEachThread) + 1）
    std::vector<int> thread_num_each_node(local_n, 0);
    long long thread_total_num = 0;
    for (int i = 0; i < local_n; ++i) {
        int d = degrees[i];
        if (d <= 0) {
            // 没有边的点仍然分配一个线程，以避免除零问题并简单处理
            thread_num_each_node[i] = 0;
        } else {
            thread_num_each_node[i] =
                static_cast<int>((static_cast<long long>(d - 1) / vertexNumEachThread) + 1);
        }
        thread_total_num += thread_num_each_node[i];
    }

    sg.numThread = static_cast<int>(thread_total_num);

    // 5. 构建 threadMap（Python: repeat_interleave(arange(len(degrees)), thread_num_each_node)）
    //    由于使用子图的 row_ptr（长度为 local_n + 1），threadMap 存储子图的局部索引（0 到 local_n-1）
    std::vector<int> host_threadMap(sg.numThread, 0);
    int t_offset = 0;
    for (int i = 0; i < local_n; ++i) {
        int cnt = thread_num_each_node[i];
        for (int k = 0; k < cnt; ++k) {
            // threadMap 存储子图的局部索引，用于在 kernel 中通过子图的 rowPtr / columns 访问邻居
            // 全局顶点ID可以通过 vertices[threadMap[tid]] 获取
            host_threadMap[t_offset++] = i;
        }
    }

    // 6. 构建 thread_ptr（Python: cat([0, cumsum(thread_num_each_node)])）
    std::vector<int> thread_ptr(local_n + 1, 0);
    for (int i = 0; i < local_n; ++i) {
        thread_ptr[i + 1] = thread_ptr[i] + thread_num_each_node[i];
    }

    // 7. 构建 threadStart（Python: repeat_interleave(thread_ptr[:-1], thread_num_each_node)）
    std::vector<int> host_threadStart(sg.numThread, 0);
    t_offset = 0;
    for (int i = 0; i < local_n; ++i) {
        int cnt = thread_num_each_node[i];
        int start_val = thread_ptr[i];
        for (int k = 0; k < cnt; ++k) {
            host_threadStart[t_offset++] = start_val;
        }
    }

    // 8. 为 SubGraph 分配 GPU 侧内存并填充，
    //    这样后续 kernel（如 opt_segment_sum_reduce_kernel）可以直接使用 device 指针。

    // 分配并拷贝子图的 row_ptr（长度为 local_n + 1）
    int* d_row_ptr = nullptr;
    if (local_n >= 0) {
        CHECK_CUDA(cudaMalloc(&d_row_ptr, (local_n + 1) * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_row_ptr,
                              subgraph_row_ptr.data(),
                              (local_n + 1) * sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    // 分配并拷贝子图的 columns（只包含子图内节点的邻居，邻居ID是全局ID）
    int* d_columns = nullptr;
    int subgraph_num_edges = static_cast<int>(subgraph_columns.size());
    if (subgraph_num_edges > 0) {
        CHECK_CUDA(cudaMalloc(&d_columns, subgraph_num_edges * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_columns,
                              subgraph_columns.data(),
                              subgraph_num_edges * sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    // 顶点列表（存储子图顶点对应的全局 ID）
    int* d_vertices = nullptr;
    if (local_n > 0) {
        CHECK_CUDA(cudaMalloc(&d_vertices, local_n * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_vertices,
                              local_vertices.data(),
                              local_n * sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    // 子图顶点对应的 vertex_data（全局的 vertex_data，大小为全局顶点数）
    // 每个子图维护全局的 vertex_data，可以通过全局ID直接索引
    float* d_vertex_data = nullptr;
    if (!vertex_data.empty()) {
        int num_global_vertices = static_cast<int>(vertex_data.size());
        CHECK_CUDA(cudaMalloc(&d_vertex_data, num_global_vertices * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_vertex_data,
                              vertex_data.data(),
                              num_global_vertices * sizeof(float),
                              cudaMemcpyHostToDevice));
    }

    // 线程映射：threadMap（线程 -> 子图局部索引）、threadStart
    int* d_threadMap = nullptr;
    int* d_threadStart = nullptr;
    if (sg.numThread > 0) {
        CHECK_CUDA(cudaMalloc(&d_threadMap, sg.numThread * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_threadMap,
                              host_threadMap.data(),
                              sg.numThread * sizeof(int),
                              cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMalloc(&d_threadStart, sg.numThread * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_threadStart,
                              host_threadStart.data(),
                              sg.numThread * sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    // 将结果写入 SubGraph 结构（全部为 device 指针）
    sg.row_ptr = d_row_ptr;                                  // 子图的 row_ptr（长度 local_n + 1）
    sg.columns = d_columns;                                  // 子图的 columns（邻居ID是全局ID）
    sg.vertex_data = d_vertex_data;                          // 子图顶点数据（与传入 vertex_data 对应，仅保留子图内顶点，device）
    sg.vertices = d_vertices;                                // 子图顶点（global id），vertices[i] 是子图中第 i 个顶点的全局ID
    sg.threadMap = d_threadMap;                              // 线程 -> 子图局部索引（0 到 local_n-1）
    sg.threadStart = d_threadStart;                          // 每个线程对应顶点的起始线程号
    sg.n_local_vertices = local_n;                          // 子图的局部顶点数

    return sg;
}

GPUBuffers allocate_gpu_buffers(const CommPlan& plan, 
                                const std::vector<std::vector<int>>& h_src_id,
                                const std::vector<std::vector<float>>& h_src_attr,
                                int device_id) {
    GPUBuffers buffers{};
    buffers.d_send_id   = nullptr;
    buffers.d_recv_id   = nullptr;
    buffers.d_send_attr = nullptr;
    buffers.d_recv_attr = nullptr;
    buffers.stream      = nullptr;

    // 每个 rank 的 send_count 由其本地需要发送的顶点数决定
    buffers.send_count = h_src_id[mpi_rank].size();
    buffers.recv_count = plan.recv_totals[mpi_rank];

    // 简单一致性检查：同一 rank 上 id 与 attr 数量必须一致
    if (h_src_attr[mpi_rank].size() != buffers.send_count) {
        fprintf(stderr,
                "[Rank %d] h_src_id size (%zu) != h_src_attr size (%zu)\n",
                mpi_rank,
                buffers.send_count,
                h_src_attr[mpi_rank].size());
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    
    CHECK_CUDA(cudaSetDevice(device_id));
    CHECK_CUDA(cudaStreamCreate(&buffers.stream));
    
    // 分配并拷贝发送缓冲（ID）
    if (buffers.send_count > 0) {
        CHECK_CUDA(cudaMalloc(&buffers.d_send_id, buffers.send_count * sizeof(int)));
        CHECK_CUDA(cudaMemcpyAsync(
            buffers.d_send_id,
            h_src_id[mpi_rank].data(),
            buffers.send_count * sizeof(int),
            cudaMemcpyHostToDevice,
            buffers.stream));

        // 分配并拷贝发送缓冲（属性）
        CHECK_CUDA(cudaMalloc(&buffers.d_send_attr, buffers.send_count * sizeof(float)));
        CHECK_CUDA(cudaMemcpyAsync(
            buffers.d_send_attr,
            h_src_attr[mpi_rank].data(),
            buffers.send_count * sizeof(float),
            cudaMemcpyHostToDevice,
            buffers.stream));
    }
    
    // 分配接收缓冲
    if (buffers.recv_count > 0) {
        CHECK_CUDA(cudaMalloc(&buffers.d_recv_id, buffers.recv_count * sizeof(int)));
        CHECK_CUDA(cudaMemsetAsync(
            buffers.d_recv_id,
            0,
            buffers.recv_count * sizeof(int),
            buffers.stream));

        CHECK_CUDA(cudaMalloc(&buffers.d_recv_attr, buffers.recv_count * sizeof(float)));
        CHECK_CUDA(cudaMemsetAsync(
            buffers.d_recv_attr,
            0,
            buffers.recv_count * sizeof(float),
            buffers.stream));

        // 为接收缓冲区生成 IPC 句柄，供其他进程打开并直接写入
        CHECK_CUDA(cudaIpcGetMemHandle(&buffers.ipc_handles.recv_id_handle, buffers.d_recv_id));
        CHECK_CUDA(cudaIpcGetMemHandle(&buffers.ipc_handles.recv_attr_handle, buffers.d_recv_attr));
    }
    
    // 同步初始数据
    CHECK_CUDA(cudaStreamSynchronize(buffers.stream));
    
    return buffers;
}

// 交换并打开各 rank 的 IPC 句柄，返回远端接收缓冲区指针
PeerIpcPtrs setup_peer_ipc_pointers(const CommPlan& plan, const GPUBuffers& buffers) {
    PeerIpcPtrs peers;
    peers.recv_id_ptrs.assign(mpi_nranks, nullptr);
    peers.recv_attr_ptrs.assign(mpi_nranks, nullptr);
    peers.opened_remote.assign(mpi_nranks, false);

    // 收集所有进程的接收缓冲区句柄
    std::vector<IpcHandlePack> all_handles(mpi_nranks);
    IpcHandlePack local_handles = buffers.ipc_handles;
    CHECK_MPI(MPI_Allgather(
        &local_handles,
        sizeof(IpcHandlePack),
        MPI_BYTE,
        all_handles.data(),
        sizeof(IpcHandlePack),
        MPI_BYTE,
        MPI_COMM_WORLD));

    for (int rank = 0; rank < mpi_nranks; ++rank) {
        if (rank == mpi_rank) {
            // 本地直接使用自己的指针，无需打开
            peers.recv_id_ptrs[rank] = buffers.d_recv_id;
            peers.recv_attr_ptrs[rank] = buffers.d_recv_attr;
            continue;
        }

        // 如果目标 rank 没有需要接收的数据，就不打开其 IPC 内存
        if (plan.recv_totals[rank] == 0) {
            continue;
        }

        void* remote_id_ptr = nullptr;
        void* remote_attr_ptr = nullptr;
        CHECK_CUDA(cudaIpcOpenMemHandle(
            &remote_id_ptr,
            all_handles[rank].recv_id_handle,
            cudaIpcMemLazyEnablePeerAccess));
        CHECK_CUDA(cudaIpcOpenMemHandle(
            &remote_attr_ptr,
            all_handles[rank].recv_attr_handle,
            cudaIpcMemLazyEnablePeerAccess));

        peers.recv_id_ptrs[rank] = static_cast<int*>(remote_id_ptr);
        peers.recv_attr_ptrs[rank] = static_cast<float*>(remote_attr_ptr);
        peers.opened_remote[rank] = true;
    }

    return peers;
}

// 执行一次 P2P 通信：使用 CUDA IPC 直接写入对端接收缓冲区
void perform_p2p_communication(const CommPlan& plan,
                               const GPUBuffers& buffers,
                               const PeerIpcPtrs& peers) {
    for (int dst = 0; dst < mpi_nranks; ++dst) {
        int cnt = plan.send_counts[mpi_rank][dst];
        if (cnt == 0) continue;

        size_t send_off = plan.send_offsets[mpi_rank][dst];
        size_t recv_off = plan.recv_offsets[dst][mpi_rank];

        int*   dst_id_ptr   = peers.recv_id_ptrs[dst];
        float* dst_attr_ptr = peers.recv_attr_ptrs[dst];
        if (dst_id_ptr == nullptr || dst_attr_ptr == nullptr) {
            fprintf(stderr,
                    "[Rank %d] 无法获取 dst=%d 的 IPC 接收指针，send_cnt=%d\n",
                    mpi_rank, dst, cnt);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }

        const int*   send_id_ptr   = buffers.d_send_id   + send_off;
        const float* send_attr_ptr = buffers.d_send_attr + send_off;

        // 直接写入对端的接收缓冲区
        CHECK_CUDA(cudaMemcpyAsync(
            dst_id_ptr + recv_off,
            send_id_ptr,
            cnt * sizeof(int),
            cudaMemcpyDeviceToDevice,
            buffers.stream));
        CHECK_CUDA(cudaMemcpyAsync(
            dst_attr_ptr + recv_off,
            send_attr_ptr,
            cnt * sizeof(float),
            cudaMemcpyDeviceToDevice,
            buffers.stream));
    }

    // 确保本 rank 发起的拷贝完成，再通过 MPI barrier 让所有进程对齐
    CHECK_CUDA(cudaStreamSynchronize(buffers.stream));
    CHECK_MPI(MPI_Barrier(MPI_COMM_WORLD));
}

// 执行一轮完整的计算：通讯 + 计算 + 分配聚合结果
// 返回各步骤的时间统计
struct ComputationTiming {
    double comm_ms;                    // 通讯时间（毫秒）
    double compute_ms;                // 计算时间（毫秒）- 总时间
    double update_vertex_data_ms;     // 更新接收数据到 vertex_data 的时间（index_scatter_kernel）
    double aggregation_ms;            // 聚合计算时间（opt_segment_sum_reduce_kernel）
    double update_ms;                 // 分配聚合结果时间（毫秒）
    double total_ms;                  // 总时间（毫秒）
};

void perform_one_iteration(const CommPlan& plan,
                           const GPUBuffers& buffers,
                           const SubGraph& subgraph,
                           const PeerIpcPtrs& peers,
                           float* d_aggRes,  // 预分配的聚合结果数组
                           ComputationTiming& timing) {
    // 步骤1：通讯
    auto t0 = std::chrono::high_resolution_clock::now();
    perform_p2p_communication(plan, buffers, peers);
    auto t1 = std::chrono::high_resolution_clock::now();
    timing.comm_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    
    // 步骤2：计算（更新接收数据 + 聚合计算）
    t0 = std::chrono::high_resolution_clock::now();
    
    // 2.1 将接收到的数据更新到子图的 vertex_data 中
    auto t_kernel1_start = std::chrono::high_resolution_clock::now();
    if (buffers.recv_count > 0 && subgraph.vertex_data != nullptr) {
        int threads_per_block = 256;
        int blocks = (buffers.recv_count + threads_per_block - 1) / threads_per_block;
        
        index_scatter_kernel<<<blocks, threads_per_block, 0, buffers.stream>>>(
            subgraph.vertex_data,
            buffers.d_recv_id,
            buffers.d_recv_attr,
            buffers.recv_count
        );
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(buffers.stream));
    auto t_kernel1_end = std::chrono::high_resolution_clock::now();
    timing.update_vertex_data_ms = std::chrono::duration<double, std::milli>(t_kernel1_end - t_kernel1_start).count();
    
    // 2.2 聚合计算
    auto t_kernel2_start = std::chrono::high_resolution_clock::now();
    float* d_aggData = subgraph.vertex_data;
    if (subgraph.n_local_vertices > 0 && subgraph.numThread > 0 && d_aggData != nullptr && d_aggRes != nullptr) {
        CHECK_CUDA(cudaMemsetAsync(d_aggRes, 0, subgraph.n_local_vertices * sizeof(float), buffers.stream));
        
        int threads_per_block = 256;
        int blocks = (subgraph.numThread + threads_per_block - 1) / threads_per_block;
        
        opt_segment_sum_reduce_kernel<<<blocks, threads_per_block, 0, buffers.stream>>>(
            subgraph.row_ptr,
            subgraph.columns,
            d_aggData,
            d_aggRes,
            subgraph.threadMap,
            subgraph.threadStart,
            subgraph.numThread,
            subgraph.vertexNumEachThread
        );
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(buffers.stream));
    auto t_kernel2_end = std::chrono::high_resolution_clock::now();
    timing.aggregation_ms = std::chrono::duration<double, std::milli>(t_kernel2_end - t_kernel2_start).count();
    
    t1 = std::chrono::high_resolution_clock::now();
    timing.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    
    // 步骤3：分配聚合结果（将聚合结果更新到 vertex_data）
    t0 = std::chrono::high_resolution_clock::now();
    
    if (subgraph.vertices != nullptr && d_aggRes != nullptr) {
        int threads_per_block_update = 256;
        int blocks_update = (subgraph.n_local_vertices + threads_per_block_update - 1) / threads_per_block_update;
        
        index_scatter_kernel<<<blocks_update, threads_per_block_update, 0, buffers.stream>>>(
            subgraph.vertex_data,
            subgraph.vertices,
            d_aggRes,
            subgraph.n_local_vertices
        );
        CHECK_CUDA(cudaGetLastError());
    }
    
    CHECK_CUDA(cudaStreamSynchronize(buffers.stream));
    t1 = std::chrono::high_resolution_clock::now();
    timing.update_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    
    timing.total_ms = timing.comm_ms + timing.compute_ms + timing.update_ms;
}

// 执行完整计算流程的基准测试
struct BenchmarkResult {
    ComputationTiming avg_timing;  // 平均时间统计
    double gbps;                   // 通讯带宽
};

BenchmarkResult benchmark_computation(const CommPlan& plan,
                                      const GPUBuffers& buffers,
                                      const SubGraph& subgraph,
                                      const PeerIpcPtrs& peers,
                                      int warmup_iters = 5,
                                      int measure_iters = 50) {
    const int total_iters = warmup_iters + measure_iters;
    
    // 预分配聚合结果数组（避免每次迭代都分配/释放）
    float* d_aggRes = nullptr;
    if (subgraph.n_local_vertices > 0) {
        CHECK_CUDA(cudaMalloc(&d_aggRes, subgraph.n_local_vertices * sizeof(float)));
    }
    
    ComputationTiming total_timing{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    
    for (int it = 0; it < total_iters; ++it) {
        // 同步所有进程
        MPI_Barrier(MPI_COMM_WORLD);
        
        ComputationTiming iter_timing;
        perform_one_iteration(plan, buffers, subgraph, peers, d_aggRes, iter_timing);
        
        // 同步所有进程
        MPI_Barrier(MPI_COMM_WORLD);
        
        if (it >= warmup_iters) {
            total_timing.comm_ms += iter_timing.comm_ms;
            total_timing.compute_ms += iter_timing.compute_ms;
            total_timing.update_vertex_data_ms += iter_timing.update_vertex_data_ms;
            total_timing.aggregation_ms += iter_timing.aggregation_ms;
            total_timing.update_ms += iter_timing.update_ms;
            total_timing.total_ms += iter_timing.total_ms;
        }
    }
    
    // 释放聚合结果数组
    if (d_aggRes) {
        CHECK_CUDA(cudaFree(d_aggRes));
    }
    
    BenchmarkResult result;
    result.avg_timing.comm_ms = total_timing.comm_ms / static_cast<double>(measure_iters);
    result.avg_timing.compute_ms = total_timing.compute_ms / static_cast<double>(measure_iters);
    result.avg_timing.update_vertex_data_ms = total_timing.update_vertex_data_ms / static_cast<double>(measure_iters);
    result.avg_timing.aggregation_ms = total_timing.aggregation_ms / static_cast<double>(measure_iters);
    result.avg_timing.update_ms = total_timing.update_ms / static_cast<double>(measure_iters);
    result.avg_timing.total_ms = total_timing.total_ms / static_cast<double>(measure_iters);
    
    // 计算总通信量（所有进程的总和）
    double total_bytes = 0.0;
    for (int src = 0; src < mpi_nranks; ++src) {
        for (int dst = 0; dst < mpi_nranks; ++dst) {
            total_bytes += static_cast<double>(plan.send_counts[src][dst]) * (sizeof(int) + sizeof(float));
        }
    }
    result.gbps = (total_bytes / 1e9) / (result.avg_timing.comm_ms / 1e3);
    
    return result;
}

// 验证通信结果：同时校验节点 ID 与属性
bool verify_communication_results(const CommPlan& plan,
                                   const GPUBuffers& buffers,
                                   const std::vector<std::vector<int>>& h_src_id,
                                   const std::vector<std::vector<float>>& h_src_attr,
                                   std::vector<int>& h_recv_id,
                                   std::vector<float>& h_recv_attr) {
    // 结果回拷到主机
    if (buffers.recv_count > 0) {
        CHECK_CUDA(cudaMemcpy(
            h_recv_id.data(),
            buffers.d_recv_id,
            buffers.recv_count * sizeof(int),
            cudaMemcpyDeviceToHost));

        CHECK_CUDA(cudaMemcpy(
            h_recv_attr.data(),
            buffers.d_recv_attr,
            buffers.recv_count * sizeof(float),
            cudaMemcpyDeviceToHost));
    }
    
    // 校验：检查接收到的数据是否正确（逐 src、逐元素比对）
    bool ok = true;
    for (int src = 0; src < mpi_nranks && ok; ++src) {
        int cnt = plan.send_counts[src][mpi_rank];
        if (cnt == 0) continue;
        size_t recv_off = plan.recv_offsets[mpi_rank][src];
        size_t send_off = plan.send_offsets[src][mpi_rank];

        for (int k = 0; k < cnt; ++k) {
            size_t s_idx = send_off + static_cast<size_t>(k);
            size_t r_idx = recv_off + static_cast<size_t>(k);

            int   exp_id   = h_src_id[src][s_idx];
            float exp_attr = h_src_attr[src][s_idx];

            int   got_id   = h_recv_id[r_idx];
            float got_attr = h_recv_attr[r_idx];

            if (exp_id != got_id || exp_attr != got_attr) {
                ok = false;
                fprintf(stderr,
                        "[Rank %d] 校验失败 src=%d dst=%d idx=%d "
                        "exp_id=%d got_id=%d exp_attr=%f got_attr=%f\n",
                        mpi_rank, src, mpi_rank, k,
                        exp_id, got_id, exp_attr, got_attr);
                break;
            }
        }
    }
    
    // 收集所有进程的校验结果
    int all_ok = ok ? 1 : 0;
    int global_ok = 0;
    CHECK_MPI(MPI_Allreduce(&all_ok, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    
    return global_ok == 1;
}

// 清理已经打开的 IPC 远端指针
void cleanup_ipc_peers(const PeerIpcPtrs& peers) {
    if (peers.opened_remote.empty()) {
        return;
    }
    for (int rank = 0; rank < mpi_nranks; ++rank) {
        if (rank == mpi_rank) {
            continue;
        }
        if (peers.opened_remote[rank]) {
            if (peers.recv_id_ptrs[rank]) {
                cudaIpcCloseMemHandle(peers.recv_id_ptrs[rank]);
            }
            if (peers.recv_attr_ptrs[rank]) {
                cudaIpcCloseMemHandle(peers.recv_attr_ptrs[rank]);
            }
        }
    }
}

// 清理 GPU 资源
void cleanup_gpu_buffers(const GPUBuffers& buffers) {
    if (buffers.d_send_id)   cudaFree(buffers.d_send_id);
    if (buffers.d_recv_id)   cudaFree(buffers.d_recv_id);
    if (buffers.d_send_attr) cudaFree(buffers.d_send_attr);
    if (buffers.d_recv_attr) cudaFree(buffers.d_recv_attr);
    if (buffers.stream) cudaStreamDestroy(buffers.stream);
}

// 清理 SubGraph 的 GPU 资源
void cleanup_subgraph(const SubGraph& sg) {
    if (sg.row_ptr) cudaFree(sg.row_ptr);
    if (sg.columns) cudaFree(sg.columns);
    if (sg.vertex_data) cudaFree(sg.vertex_data);
    if (sg.vertices) cudaFree(sg.vertices);
    if (sg.threadMap) cudaFree(sg.threadMap);
    if (sg.threadStart) cudaFree(sg.threadStart);
}

// 包含 utils.cu 中的 kernel 定义（通过编译时链接或包含）
// 注意：需要在 Makefile 中确保 utils.cu 被编译和链接

int main(int argc, char** argv) {
    // 初始化 MPI
    CHECK_MPI(MPI_Init(&argc, &argv));
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank));
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &mpi_nranks));
    
    if (argc < 2) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Usage: %s <graph_path> [device_id]\n", argv[0]);
            fprintf(stderr, "  If device_id is not specified, each rank uses GPU equal to its rank.\n");
            fprintf(stderr, "  Example: %s /path/to/graph       (rank 0->GPU 0, rank 1->GPU 1)\n", argv[0]);
            fprintf(stderr, "           %s /path/to/graph 0     (all ranks use GPU 0)\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    
    // 每个进程使用对应的 GPU（rank 0 使用 GPU 0，rank 1 使用 GPU 1，以此类推）
    // 如果命令行指定了 device_id，所有进程都使用该设备；否则使用 rank 作为 device_id
    int device_id = (argc >= 3) ? std::atoi(argv[2]) : mpi_rank;
    CHECK_CUDA(cudaSetDevice(device_id));
    if (mpi_rank == 0) {
        if (argc >= 3) {
            printf("使用 %d 个进程，所有进程使用 GPU %d\n", mpi_nranks, device_id);
        } else {
            printf("使用 %d 个进程，每个进程对应一个 GPU (rank i -> GPU i)\n", mpi_nranks);
        }
    }
    printf("[Rank %d] 使用 GPU %d\n", mpi_rank, device_id);
    
    // 构建通信计划
    std::string file_path = argv[1];

    // 为了构造节点属性 node_data，这里先读取一次图，获取顶点数
    std::vector<int> tmp_row_ptr;
    std::vector<int> tmp_columns;
    size_t num_vertices = 0, num_edges = 0;
    read_graph<int>(file_path, tmp_row_ptr, tmp_columns, num_vertices, num_edges);

    // 简单示例：节点属性使用节点编号（用户可在此处替换为真实的节点特征）
    std::vector<float> node_data(num_vertices);
    for (size_t i = 0; i < num_vertices; ++i) {
        node_data[i] = 0.002; // A fixed tested-origented vertex data
    }

    // h_src_id/h_src_attr 由 build_plan_for_graph 根据图结构与 node_data 构建
    std::vector<std::vector<int>>   h_src_id;
    std::vector<std::vector<float>> h_src_attr;
    CommPlan plan = build_plan_for_graph(mpi_nranks, file_path, h_src_id, h_src_attr, node_data);
    
    // 读取图数据用于构建子图
    std::vector<int> row_ptr;
    std::vector<int> columns;
    read_graph<int>(file_path, row_ptr, columns, num_vertices, num_edges);
    
    // 构建分区信息（从 build_plan_for_graph 中获取，这里需要重新计算）
    std::vector<int> partitioned_graph;
    ebp<int>(row_ptr, columns, static_cast<int>(num_vertices), static_cast<int>(num_edges), mpi_nranks, partitioned_graph);
    
    // 构建子图（每个 rank 维护自己的子图）
    if (mpi_rank == 0) {
        printf("构建子图...\n");
    }
    SubGraph subgraph = build_subgraph(row_ptr, columns, partitioned_graph, node_data, mpi_rank);
    
    if (mpi_rank == 0) {
        printf("子图构建完成：局部顶点数=%d, 线程数=%d\n", 
               static_cast<int>(row_ptr.size()) - 1, subgraph.numThread);
    }

    // 检查当前 rank 的 GPU 是否可用
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_id >= device_count) {
        fprintf(stderr, "[Rank %d] 需要 GPU %d，但系统仅有 %d 块 GPU\n", mpi_rank, device_id, device_count);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    // 分配 GPU 缓冲区
    GPUBuffers buffers = allocate_gpu_buffers(plan, h_src_id, h_src_attr, device_id);
    // 交换 IPC 句柄并获取远端接收指针
    PeerIpcPtrs peers = setup_peer_ipc_pointers(plan, buffers);
    
    // 执行完整计算流程的基准测试
    if (mpi_rank == 0) {
        printf("开始基准测试（warmup=5, measure=50）...\n");
    }
    
    int warmup_iters = 5;
    int measure_iters = 50;
    BenchmarkResult result = benchmark_computation(plan, buffers, subgraph, peers, warmup_iters, measure_iters);
    
    // 输出详细的时间统计
    if (mpi_rank == 0) {
        printf("\n========================================\n");
        printf("基准测试结果（%d 次迭代的平均值）\n", measure_iters);
        printf("========================================\n");
        printf("步骤1 - 通讯时间:              %.3f ms\n", result.avg_timing.comm_ms);
        printf("步骤2 - 计算时间（总计）:       %.3f ms\n", result.avg_timing.compute_ms);
        printf("  ├─ 更新接收数据 (index_scatter): %.3f ms\n", result.avg_timing.update_vertex_data_ms);
        printf("  └─ 聚合计算 (opt_segment_sum):   %.3f ms\n", result.avg_timing.aggregation_ms);
        printf("步骤3 - 分配聚合结果时间:       %.3f ms\n", result.avg_timing.update_ms);
        printf("总时间:                        %.3f ms\n", result.avg_timing.total_ms);
        printf("通讯带宽:                      %.2f GB/s\n", result.gbps);
        printf("========================================\n");
    }
    
    bool success = true;  // 简化处理，实际应该验证计算结果

    // 清理资源
    cleanup_subgraph(subgraph);
    cleanup_ipc_peers(peers);
    cleanup_gpu_buffers(buffers);

    MPI_Finalize();
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}


