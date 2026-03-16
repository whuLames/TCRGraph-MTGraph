// 基于 MPI+NCCL 的多 GPU 点对点通信实现：多进程单卡，每个进程负责一个 GPU
// 使用 MPI 进行进程管理，使用 NCCL 进行 GPU 间通信
#include <cstddef>
#include <cuda_runtime.h>
#include <nccl.h>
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
#include <algorithm>
#include <sstream>
#include <cstring>
#include <iomanip>
#include <string>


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

#define CHECK_NCCL(call)                                                            \
    do {                                                                            \
        ncclResult_t res = (call);                                                  \
        if (res != ncclSuccess) {                                                   \
            fprintf(stderr, "[Rank %d] NCCL error %s at %s:%d\n", mpi_rank, ncclGetErrorString(res),    \
                    __FILE__, __LINE__);                                            \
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

// 从预先切割好的文件中读取分区方案（顶点 i 所属 partition 为 partition_graph[i]）
void load_partition_from_file(const std::string& filepath, int nranks, size_t num_vertices, std::vector<int>& partition_graph) {
    //分区方案文件并非是二进制文件，而是每行一个元素构成，按照这样的格式，补写代码
    // 按行读取分区文件，每一行一个顶点的分区编号
    std::string part_file = filepath + ".part." + std::to_string(nranks);
    std::ifstream fin_part(part_file);
    if (!fin_part) {
        std::cerr << "[Rank " << mpi_rank << "] Cannot open partition file: " << part_file << std::endl;
        std::exit(1);
    }
    partition_graph.clear();
    partition_graph.reserve(num_vertices);  // 预分配空间
    std::string line;
    size_t line_count = 0;
    while (std::getline(fin_part, line)) {
        if (line.empty()) continue;
        int part = std::stoi(line);
        partition_graph.push_back(part);
        ++line_count;
    }
    fin_part.close();

    if (partition_graph.size() != num_vertices) {
        std::cerr << "[Rank " << mpi_rank << "] Partition file size mismatch: expected " 
                  << num_vertices << " vertices, but got " << partition_graph.size() << std::endl;
        std::exit(1);
    }

    if (mpi_rank == 0) {
        std::cout << "Successfully loaded partition from " << part_file
                  << " (" << partition_graph.size() << " vertices)" << std::endl;
    }

    // ifstream fin2(partition_file);
    //     if (!fin2) {
    //         cerr << "Could not open partition file: " << partition_file << endl;
    //         return;
    //     }
    //     string line;
    //     while (getline(fin2, line)) {
    //         if (line.empty()) continue;
    //         partition_table.push_back(static_cast<idx_t>(stoi(line)));
    //     }
    //     fin2.close();
    //     cout << "Read partition_table of size: " << partition_table.size() << endl;
    // partition_graph.resize(num_vertices);
    // std::string part_file = filepath + ".part." + std::to_string(nranks);
    
    // // 以二进制模式打开文件
    // std::ifstream fin_partition(part_file, std::ios::binary);
    // if (!fin_partition) {
    //     std::cerr << "[Rank " << mpi_rank << "] Cannot open partition file: " << part_file << std::endl;
    //     std::exit(1);
    // }
    
    // // 检查文件大小是否匹配
    // fin_partition.seekg(0, std::ios::end);
    // std::streamsize file_size = fin_partition.tellg();
    // fin_partition.seekg(0, std::ios::beg);
    
    // size_t expected_size = num_vertices * sizeof(int);
    // if (file_size != static_cast<std::streamsize>(expected_size)) {
    //     std::cerr << "[Rank " << mpi_rank << "] Partition file size mismatch: expected " 
    //               << expected_size << " bytes, got " << file_size << " bytes" << std::endl;
    //     std::cerr << "[Rank " << mpi_rank << "] Expected " << num_vertices << " vertices" << std::endl;
    //     std::exit(1);
    // }
    
    // // 读取分区数据
    // fin_partition.read(reinterpret_cast<char*>(partition_graph.data()), expected_size);
    
    // if (fin_partition.gcount() != static_cast<std::streamsize>(expected_size)) {
    //     std::cerr << "[Rank " << mpi_rank << "] Failed to read all partition data: read " 
    //               << fin_partition.gcount() << " bytes, expected " << expected_size << std::endl;
    //     std::exit(1);
    // }
    
    // fin_partition.close();
    
    // if (mpi_rank == 0) {
    //     std::cout << "Successfully loaded partition from " << part_file 
    //               << " (" << num_vertices << " vertices)" << std::endl;
    // }
}

// 更新: h_src 拆为 h_src_id (节点ID) 和 h_src_attr (节点数据)，节点属性整体（节点顺序对齐的float向量）作为参数传入
// partition_method: "ebp" = 使用 EBP 边均衡切割; "file" = 从 filepath.part.<nranks> 读取预切割方案
CommPlan build_plan_for_graph(
    int nranks,
    const std::string& filepath,
    const std::string& partition_method,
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
    partitioned_graph.resize(num_vertices);
    if (partition_method == "file") {
        load_partition_from_file(filepath, nranks, num_vertices, partitioned_graph);
        if (mpi_rank == 0) {
            std::cout << "Partition: loaded from file " << filepath << ".part." << nranks << std::endl;
        }
    } else {
        ebp<int>(row_ptr, columns, num_vertices, num_edges, nranks, partitioned_graph);
        if (mpi_rank == 0) {
            std::cout << "Partition: EBP (edge-balanced)" << std::endl;
        }
    }
    if (mpi_rank == 0) {
        std::cout << "partitioned_graph size: " << partitioned_graph.size() << std::endl;
    }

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
    if (mpi_rank == 0) {
        std::cout << 1 << std::endl;
    }

    // 使用 set 来去重，避免重复添加相同的顶点
    std::vector<std::vector<std::set<int>>> send_message_sets(nranks);
    for (int src = 0; src < nranks; ++src) {
        send_message_sets[src].resize(nranks);
    }

    if (mpi_rank == 0) {
        std::cout << 2 << std::endl;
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
        std::cout << 3 << std::endl;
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
        // 打印每个rank的接收和发送总数
        for(int i = 0; i < nranks; i ++) {
            // 计算当前rank发送的总数据量
            size_t send_total = 0;
            for(int dst = 0; dst < nranks; ++dst) {
                send_total += static_cast<size_t>(plan.send_counts[i][dst]);
            }
            
            std::cout << "rank " << i << " needs to receive " << plan.recv_totals[i] 
                      << " elements (id+attr pairs), needs to send " << send_total 
                      << " elements (id+attr pairs)" << std::endl;
        }
        
        // 打印发送数据量矩阵
        std::cout << "\n发送数据量矩阵 (send_counts[src][dst]):" << std::endl;
        std::cout << "      ";
        for(int dst = 0; dst < nranks; ++dst) {
            std::cout << "rank" << dst << "  ";
        }
        std::cout << std::endl;
        
        for(int src = 0; src < nranks; ++src) {
            std::cout << "rank" << src << "  ";
            for(int dst = 0; dst < nranks; ++dst) {
                std::cout << std::setw(6) << plan.send_counts[src][dst] << " ";
            }
            std::cout << std::endl;
        }
    }
    return plan;
}

// GPU拓扑信息：存储GPU之间的带宽权重
// 权重越大表示带宽越高（NVLink > PCIe）
struct GPUTopology {
    std::vector<std::vector<double>> bandwidth_weights;  // [gpu0][gpu1] 带宽权重
    int num_gpus;
    
    GPUTopology(int n) : num_gpus(n) {
        bandwidth_weights.assign(n, std::vector<double>(n, 0.0));
    }
};

// 根据连接类型获取带宽权重
// NV2 > NV1 > SYS，其他类型按中间值处理
double get_bandwidth_weight(const std::string& conn_type) {
    if (conn_type == "NV2") {
        return 3.0;  // NVLink x2，最高带宽
    } else if (conn_type == "NV1") {
        return 2.0;  // NVLink x1，中等带宽
    } else if (conn_type.find("NV") == 0) {
        // 其他NVLink变体（如NV3, NV4等），根据数字设置权重
        if (conn_type.length() > 2) {
            int nv_count = std::atoi(conn_type.substr(2).c_str());
            return 1.0 + nv_count * 0.5;  // NV3=2.5, NV4=3.0等
        }
        return 2.0;
    } else if (conn_type == "SYS") {
        return 0.5;  // 通过PCIe和SMP，最低带宽
    } else if (conn_type == "NODE") {
        return 0.6;  // 通过PCIe和NUMA节点内互连
    } else if (conn_type == "PHB") {
        return 0.7;  // 通过PCIe Host Bridge
    } else if (conn_type == "PXB") {
        return 0.4;  // 通过多个PCIe桥
    } else if (conn_type == "PIX") {
        return 0.8;  // 通过单个PCIe桥
    } else if (conn_type == "X" || conn_type.empty()) {
        return 0.0;  // 自己到自己
    }
    return 0.3;  // 未知类型，默认低带宽
}

// 解析 nvidia-smi topo -m 的输出
GPUTopology parse_nvidia_smi_topo(int num_gpus) {
    GPUTopology topo(num_gpus);
    
    // 初始化所有权重为0
    for (int i = 0; i < num_gpus; ++i) {
        for (int j = 0; j < num_gpus; ++j) {
            topo.bandwidth_weights[i][j] = 0.0;
        }
    }
    
    // 只在rank 0执行命令，然后广播结果
    std::string topo_output;
    bool use_fallback = false;
    
    if (mpi_rank == 0) {
        FILE* pipe = popen("nvidia-smi topo -m 2>/dev/null", "r");
        if (pipe == nullptr) {
            fprintf(stderr, "Warning: Failed to execute nvidia-smi topo -m, using fallback method\n");
            use_fallback = true;
        } else {
            char buffer[4096];
            while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
                topo_output += buffer;
            }
            pclose(pipe);
            
            // 检查输出是否为空或无效
            if (topo_output.empty() || topo_output.find("GPU0") == std::string::npos) {
                fprintf(stderr, "Warning: nvidia-smi topo -m output is invalid, using fallback method\n");
                use_fallback = true;
                topo_output.clear();
            }
        }
    }
    
    // 广播是否使用回退方法
    int fallback_flag = use_fallback ? 1 : 0;
    CHECK_MPI(MPI_Bcast(&fallback_flag, 1, MPI_INT, 0, MPI_COMM_WORLD));
    
    if (fallback_flag) {
        // 所有rank都使用回退方法
        for (int i = 0; i < num_gpus; ++i) {
            for (int j = 0; j < num_gpus; ++j) {
                if (i == j) {
                    topo.bandwidth_weights[i][j] = 0.0;
                    continue;
                }
                int can_access = 0;
                cudaError_t err = cudaDeviceCanAccessPeer(&can_access, i, j);
                if (err == cudaSuccess && can_access) {
                    topo.bandwidth_weights[i][j] = 1.0;  // 有P2P访问
                } else {
                    topo.bandwidth_weights[i][j] = 0.1;  // 无P2P访问
                }
            }
        }
        return topo;
    }
    
    // 广播拓扑输出
    int output_size = topo_output.size();
    CHECK_MPI(MPI_Bcast(&output_size, 1, MPI_INT, 0, MPI_COMM_WORLD));
    
    if (mpi_rank != 0) {
        topo_output.resize(output_size);
    }
    CHECK_MPI(MPI_Bcast(const_cast<char*>(topo_output.data()), output_size, MPI_CHAR, 0, MPI_COMM_WORLD));
    
    // 解析输出
    std::istringstream iss(topo_output);
    std::string line;
    bool found_matrix = false;
    int line_count = 0;
    
    while (std::getline(iss, line)) {
        // 跳过表头行（包含下划线或GPU0 GPU1等）
        if (line.find("GPU0") != std::string::npos && 
            (line.find("GPU1") != std::string::npos || line.find("_") != std::string::npos)) {
            found_matrix = true;
            continue;
        }
        
        // 如果遇到Legend，停止解析
        if (line.find("Legend:") != std::string::npos) {
            break;
        }
        
        if (found_matrix && line_count < num_gpus) {
            // 解析每一行：GPU0  X  NV1  NV2  NV1  SYS  ...
            // 使用制表符或空格分割
            std::vector<std::string> tokens;
            std::istringstream line_stream(line);
            std::string token;
            
            // 按制表符或空格分割
            while (line_stream >> token) {
                tokens.push_back(token);
            }
            
            if (tokens.empty()) continue;
            
            // 第一个token应该是GPU编号
            int gpu_idx = -1;
            if (tokens[0].find("GPU") == 0) {
                gpu_idx = std::atoi(tokens[0].substr(3).c_str());
            } else {
                continue;  // 跳过无效行
            }
            
            if (gpu_idx >= num_gpus) continue;
            
            // 从第二个token开始是连接类型（跳过GPU编号本身）
            // 需要跳过CPU Affinity等列，只取前num_gpus+1个token（包括GPU编号）
            int max_tokens = std::min(static_cast<int>(tokens.size()), num_gpus + 1);
            for (int i = 1; i < max_tokens; ++i) {
                int col_idx = i - 1;  // 列索引（0到num_gpus-1）
                if (col_idx < num_gpus) {
                    double weight = get_bandwidth_weight(tokens[i]);
                    topo.bandwidth_weights[gpu_idx][col_idx] = weight;
                }
            }
            line_count++;
        }
    }
    
    // 验证解析结果：如果解析的行数不足，使用回退方法
    if (line_count < num_gpus) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Warning: Failed to parse nvidia-smi topo -m output completely, using fallback method\n");
        }
        // 回退到P2P访问检测方法
        for (int i = 0; i < num_gpus; ++i) {
            for (int j = 0; j < num_gpus; ++j) {
                if (i == j) {
                    topo.bandwidth_weights[i][j] = 0.0;
                    continue;
                }
                int can_access = 0;
                cudaError_t err = cudaDeviceCanAccessPeer(&can_access, i, j);
                if (err == cudaSuccess && can_access) {
                    topo.bandwidth_weights[i][j] = 1.0;
                } else {
                    topo.bandwidth_weights[i][j] = 0.1;
                }
            }
        }
    }
    
    return topo;
}

// 获取GPU拓扑信息（通过nvidia-smi topo -m解析）
GPUTopology get_gpu_topology() {
    int num_gpus = 0;
    CHECK_CUDA(cudaGetDeviceCount(&num_gpus));
    
    GPUTopology topo = parse_nvidia_smi_topo(num_gpus);
    
    return topo;
}

// 计算通信量矩阵（双向通信的总量）
std::vector<std::vector<size_t>> compute_comm_matrix(const CommPlan& plan, int nranks) {
    std::vector<std::vector<size_t>> comm_matrix(nranks, std::vector<size_t>(nranks, 0));
    
    for (int src = 0; src < nranks; ++src) {
        for (int dst = 0; dst < nranks; ++dst) {
            if (src != dst) {
                // 双向通信量：src->dst + dst->src
                size_t comm_volume = static_cast<size_t>(plan.send_counts[src][dst]) + 
                                    static_cast<size_t>(plan.send_counts[dst][src]);
                comm_matrix[src][dst] = comm_volume;
            }
        }
    }
    
    return comm_matrix;
}

// 使用贪心算法找到最优的rank到GPU映射
// 目标：将通信量最大的rank对映射到带宽最大的GPU对上
std::vector<int> compute_optimal_mapping(const CommPlan& plan, 
                                         const GPUTopology& topo,
                                         int nranks) {
    std::vector<int> mapping(nranks, -1);  // mapping[rank] = gpu_id
    std::vector<bool> gpu_used(topo.num_gpus, false);
    
    // 计算通信量矩阵
    std::vector<std::vector<size_t>> comm_matrix = compute_comm_matrix(plan, nranks);
    
    // 找到所有rank对及其通信量
    struct RankPair {
        int rank0, rank1;
        size_t comm_volume;
    };
    std::vector<RankPair> rank_pairs;
    
    for (int i = 0; i < nranks; ++i) {
        for (int j = i + 1; j < nranks; ++j) {
            rank_pairs.push_back({i, j, comm_matrix[i][j]});
        }
    }
    
    // 按通信量降序排序
    std::sort(rank_pairs.begin(), rank_pairs.end(),
              [](const RankPair& a, const RankPair& b) {
                  return a.comm_volume > b.comm_volume;
              });
    
    // 找到所有GPU对及其带宽权重
    struct GPUPair {
        int gpu0, gpu1;
        double bandwidth;
    };
    std::vector<GPUPair> gpu_pairs;
    
    for (int i = 0; i < topo.num_gpus; ++i) {
        for (int j = i + 1; j < topo.num_gpus; ++j) {
            double bw = topo.bandwidth_weights[i][j] + topo.bandwidth_weights[j][i];
            gpu_pairs.push_back({i, j, bw});
        }
    }
    
    // 按带宽降序排序
    std::sort(gpu_pairs.begin(), gpu_pairs.end(),
              [](const GPUPair& a, const GPUPair& b) {
                  return a.bandwidth > b.bandwidth;
              });
    
    // 贪心匹配：通信量最大的rank对映射到带宽最大的GPU对
    for (const auto& rp : rank_pairs) {
        // 如果两个rank都还没映射
        if (mapping[rp.rank0] == -1 && mapping[rp.rank1] == -1) {
            // 找到带宽最大且未被使用的GPU对
            for (const auto& gp : gpu_pairs) {
                if (!gpu_used[gp.gpu0] && !gpu_used[gp.gpu1]) {
                    mapping[rp.rank0] = gp.gpu0;
                    mapping[rp.rank1] = gp.gpu1;
                    gpu_used[gp.gpu0] = true;
                    gpu_used[gp.gpu1] = true;
                    break;
                }
            }
        }
        // 如果只有一个rank还没映射
        else if (mapping[rp.rank0] == -1) {
            int mapped_gpu = mapping[rp.rank1];
            // 找到与已映射GPU带宽最大且未被使用的GPU
            int best_gpu = -1;
            double best_bw = -1.0;
            for (int g = 0; g < topo.num_gpus; ++g) {
                if (!gpu_used[g] && topo.bandwidth_weights[mapped_gpu][g] > best_bw) {
                    best_bw = topo.bandwidth_weights[mapped_gpu][g];
                    best_gpu = g;
                }
            }
            if (best_gpu != -1) {
                mapping[rp.rank0] = best_gpu;
                gpu_used[best_gpu] = true;
            }
        }
        else if (mapping[rp.rank1] == -1) {
            int mapped_gpu = mapping[rp.rank0];
            // 找到与已映射GPU带宽最大且未被使用的GPU
            int best_gpu = -1;
            double best_bw = -1.0;
            for (int g = 0; g < topo.num_gpus; ++g) {
                if (!gpu_used[g] && topo.bandwidth_weights[mapped_gpu][g] > best_bw) {
                    best_bw = topo.bandwidth_weights[mapped_gpu][g];
                    best_gpu = g;
                }
            }
            if (best_gpu != -1) {
                mapping[rp.rank1] = best_gpu;
                gpu_used[best_gpu] = true;
            }
        }
    }
    
    // 处理剩余的未映射rank（使用贪心策略）
    for (int r = 0; r < nranks; ++r) {
        if (mapping[r] == -1) {
            // 找到第一个未使用的GPU
            for (int g = 0; g < topo.num_gpus; ++g) {
                if (!gpu_used[g]) {
                    mapping[r] = g;
                    gpu_used[g] = true;
                    break;
                }
            }
        }
    }
    
    return mapping;
}

// 初始化 NCCL 通信器
ncclComm_t init_nccl_comm() {
    ncclUniqueId nccl_id;
    if (mpi_rank == 0) {
        CHECK_NCCL(ncclGetUniqueId(&nccl_id));
    }
    CHECK_MPI(MPI_Bcast(&nccl_id, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD));
    
    ncclComm_t nccl_comm;
    CHECK_NCCL(ncclCommInitRank(&nccl_comm, mpi_nranks, nccl_id, mpi_rank));
    return nccl_comm;
}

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
    }
    
    // 同步初始数据
    CHECK_CUDA(cudaStreamSynchronize(buffers.stream));
    
    return buffers;
}

// 执行一次 P2P 通信
void perform_p2p_communication(const CommPlan& plan,
                                const GPUBuffers& buffers,
                                ncclComm_t nccl_comm) {
    // 使用 NCCL Group API 进行批量通信
    CHECK_NCCL(ncclGroupStart());
    
    // 启动所有发送操作
    for (int dst = 0; dst < mpi_nranks; ++dst) {
        int cnt = plan.send_counts[mpi_rank][dst];
        if (cnt == 0) continue;

        size_t off = plan.send_offsets[mpi_rank][dst];
        const int*   send_id_ptr   = buffers.d_send_id   + off;
        const float* send_attr_ptr = buffers.d_send_attr + off;

        // 先发节点 ID（int32）
        CHECK_NCCL(ncclSend(send_id_ptr, cnt, ncclInt32, dst, nccl_comm, buffers.stream));
        // 再发节点属性（float）
        CHECK_NCCL(ncclSend(send_attr_ptr, cnt, ncclFloat, dst, nccl_comm, buffers.stream));
    }
    
    // 启动所有接收操作
    for (int src = 0; src < mpi_nranks; ++src) {
        int cnt = plan.send_counts[src][mpi_rank];
        if (cnt == 0) continue;

        size_t off = plan.recv_offsets[mpi_rank][src];
        int*   recv_id_ptr   = buffers.d_recv_id   + off;
        float* recv_attr_ptr = buffers.d_recv_attr + off;

        // 先收节点 ID
        CHECK_NCCL(ncclRecv(recv_id_ptr, cnt, ncclInt32, src, nccl_comm, buffers.stream));
        // 再收节点属性
        CHECK_NCCL(ncclRecv(recv_attr_ptr, cnt, ncclFloat, src, nccl_comm, buffers.stream));
    }
    
    CHECK_NCCL(ncclGroupEnd());
    
    // 等待所有 GPU 操作完成
    CHECK_CUDA(cudaStreamSynchronize(buffers.stream));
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
                           ncclComm_t nccl_comm,
                           float* d_aggRes,  // 预分配的聚合结果数组
                           ComputationTiming& timing) {
    // 步骤1：通讯
    auto t0 = std::chrono::high_resolution_clock::now();
    perform_p2p_communication(plan, buffers, nccl_comm);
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
                                      ncclComm_t nccl_comm,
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
        perform_one_iteration(plan, buffers, subgraph, nccl_comm, d_aggRes, iter_timing);
        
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
            fprintf(stderr, "Usage: %s <graph_path> [options] [device_id]\n", argv[0]);
            fprintf(stderr, "  Options:\n");
            fprintf(stderr, "    --partition=ebp  使用 EBP 边均衡切割（默认）\n");
            fprintf(stderr, "    --partition=file 从 <graph_path>.part.<nranks> 读取预切割方案\n");
            fprintf(stderr, "    --topo-aware     按通信拓扑优化 GPU 映射\n");
            fprintf(stderr, "  If device_id is not specified, each rank uses GPU equal to its rank.\n");
            fprintf(stderr, "  Example: %s /path/to/graph\n", argv[0]);
            fprintf(stderr, "           %s /path/to/graph --partition=file\n", argv[0]);
            fprintf(stderr, "           %s /path/to/graph --topo-aware\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    
    // 解析命令行参数
    std::string file_path = argv[1];
    std::string partition_method = "ebp";
    bool use_topo_aware = false;
    int manual_device_id = -1;
    
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.find("--partition=") == 0) {
            partition_method = arg.substr(12);
            if (partition_method != "ebp" && partition_method != "file") {
                if (mpi_rank == 0) {
                    fprintf(stderr, "Unknown partition method: %s (use ebp or file)\n", partition_method.c_str());
                }
                MPI_Finalize();
                return EXIT_FAILURE;
            }
        } else if (arg == "--topo-aware") {
            use_topo_aware = true;
        } else {
            manual_device_id = std::atoi(argv[i]);
        }
    }
    
    // 构建通信计划（需要先构建才能计算最优映射）
    std::vector<int> tmp_row_ptr;
    std::vector<int> tmp_columns;
    size_t num_vertices = 0, num_edges = 0;
    read_graph<int>(file_path, tmp_row_ptr, tmp_columns, num_vertices, num_edges);
    
    std::vector<float> node_data(num_vertices);
    for (size_t i = 0; i < num_vertices; ++i) {
        node_data[i] = 0.002;
    }
    
    std::vector<std::vector<int>>   h_src_id;
    std::vector<std::vector<float>> h_src_attr;
    CommPlan plan = build_plan_for_graph(mpi_nranks, file_path, partition_method, h_src_id, h_src_attr, node_data);
    
    // 计算最优GPU映射（如果启用拓扑感知）
    int device_id = mpi_rank;  // 默认映射
    std::vector<int> rank_to_gpu_mapping;
    
    if (use_topo_aware && manual_device_id == -1) {
        if (mpi_rank == 0) {
            printf("\n========================================\n");
            printf("拓扑感知GPU映射优化\n");
            printf("========================================\n");
        }
        
        // 获取GPU拓扑
        GPUTopology topo = get_gpu_topology();
        
        if (mpi_rank == 0) {
            printf("检测到 %d 个GPU\n", topo.num_gpus);
            printf("GPU拓扑矩阵（权重越大表示带宽越高）:\n");
            for (int i = 0; i < topo.num_gpus; ++i) {
                for (int j = 0; j < topo.num_gpus; ++j) {
                    printf("%.1f ", topo.bandwidth_weights[i][j]);
                }
                printf("\n");
            }
        }
        
        // 计算最优映射
        rank_to_gpu_mapping = compute_optimal_mapping(plan, topo, mpi_nranks);
        
        // 广播映射结果
        if (mpi_rank == 0) {
            printf("\n最优rank到GPU映射:\n");
            for (int r = 0; r < mpi_nranks; ++r) {
                printf("  rank %d -> GPU %d\n", r, rank_to_gpu_mapping[r]);
            }
            printf("========================================\n\n");
        }
        
        // 广播映射到所有进程
        rank_to_gpu_mapping.resize(mpi_nranks);
        CHECK_MPI(MPI_Bcast(rank_to_gpu_mapping.data(), mpi_nranks, MPI_INT, 0, MPI_COMM_WORLD));
        device_id = rank_to_gpu_mapping[mpi_rank];
    } else if (manual_device_id != -1) {
        // 手动指定device_id
        device_id = manual_device_id;
    }
    
    CHECK_CUDA(cudaSetDevice(device_id));
    if (mpi_rank == 0) {
        if (manual_device_id != -1) {
            printf("使用 %d 个进程，所有进程使用 GPU %d\n", mpi_nranks, device_id);
        } else if (use_topo_aware) {
            printf("使用 %d 个进程，拓扑感知映射已应用\n", mpi_nranks);
        } else {
            printf("使用 %d 个进程，每个进程对应一个 GPU (rank i -> GPU i)\n", mpi_nranks);
        }
    }
    printf("[Rank %d] 使用 GPU %d\n", mpi_rank, device_id);
    
    // 读取图数据用于构建子图（通信计划已在上面构建）
    std::vector<int> row_ptr;
    std::vector<int> columns;
    read_graph<int>(file_path, row_ptr, columns, num_vertices, num_edges);
    
    // 构建分区信息（与 build_plan_for_graph 使用相同切割方案）
    std::vector<int> partitioned_graph;
    partitioned_graph.resize(num_vertices);
    if (partition_method == "file") {
        load_partition_from_file(file_path, mpi_nranks, num_vertices, partitioned_graph);
    } else {
        ebp<int>(row_ptr, columns, static_cast<int>(num_vertices), static_cast<int>(num_edges), mpi_nranks, partitioned_graph);
    }
    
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

    // 初始化 NCCL 通信器
    ncclComm_t nccl_comm = init_nccl_comm();
    
    // 分配 GPU 缓冲区
    GPUBuffers buffers = allocate_gpu_buffers(plan, h_src_id, h_src_attr, device_id);
    
    // 执行完整计算流程的基准测试
    if (mpi_rank == 0) {
        printf("开始基准测试（warmup=5, measure=50）...\n");
    }
    
    int warmup_iters = 5;
    int measure_iters = 50;
    BenchmarkResult result = benchmark_computation(plan, buffers, subgraph, nccl_comm, warmup_iters, measure_iters);
    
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
    CHECK_NCCL(ncclCommDestroy(nccl_comm));
    cleanup_gpu_buffers(buffers);

    MPI_Finalize();
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}


