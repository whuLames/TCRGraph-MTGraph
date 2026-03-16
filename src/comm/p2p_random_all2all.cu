// 多 GPU 随机点对点（All2All 子集）通信示例：单进程多卡，使用 NCCL
#include <cstddef>
#include <cuda_runtime.h>
#include <nccl.h>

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

#define CHECK_CUDA(call)                                                            \
    do {                                                                            \
        cudaError_t err = (call);                                                   \
        if (err != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err),    \
                    __FILE__, __LINE__);                                            \
            return EXIT_FAILURE;                                                    \
        }                                                                           \
    } while (0)

#define CHECK_NCCL(call)                                                            \
    do {                                                                            \
        ncclResult_t res = (call);                                                  \
        if (res != ncclSuccess) {                                                   \
            fprintf(stderr, "NCCL error %s at %s:%d\n", ncclGetErrorString(res),    \
                    __FILE__, __LINE__);                                            \
            return EXIT_FAILURE;                                                    \
        }                                                                           \
    } while (0)

struct CommPlan {
    std::vector<std::vector<int>> send_counts;      // [src][dst] 要发送的元素个数
    std::vector<std::vector<size_t>> send_offsets;  // [src][dst] 源缓冲区偏移
    std::vector<std::vector<size_t>> recv_offsets;  // [dst][src] 目标缓冲区偏移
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
    cout << "get degrees !" << endl;
    int avg_edges_per_part = nedges / nparts;
    int extra_edges = nedges % nparts;

    int cur_part = 0;
    int cur_part_edges = 0;
    int part_limit = avg_edges_per_part + (extra_edges > 0 ? 1 : 0);
    int num = 0;
    // cout << "flag" << endl;
    partition_graph.reserve(nnodes);
    for(int i = 0; i < nnodes; ++i) {
        partition_graph[i] = cur_part;
        cur_part_edges += degrees[i];
        num ++;
        if(cur_part_edges >= part_limit && cur_part < nparts-1) {
            // printf("The vertex in %d subgraph is %d \n", cur_part, num);
            ++cur_part;
            cur_part_edges = 0;
            --extra_edges;
            part_limit = avg_edges_per_part + (extra_edges > 0 ? 1 : 0);
            num = 0;
        }
        // cout << "vertex: " << i << " belongs to subgraph: " << cur_part << endl;
    }
    if(num) printf("The vertex in %d subgraph is %d \n", cur_part, num);
}

// 为每个 rank 生成随机的发送计划：将 N 等分成随机份额分配给其他 rank
CommPlan build_plan(int nranks, size_t elems_per_rank, std::mt19937& gen) {
    CommPlan plan;
    plan.send_counts.assign(nranks, std::vector<int>(nranks, 0));
    plan.send_offsets.assign(nranks, std::vector<size_t>(nranks, 0));
    plan.recv_offsets.assign(nranks, std::vector<size_t>(nranks, 0));
    plan.recv_totals.assign(nranks, 0);

    std::uniform_real_distribution<double> weight_dist(0.1, 1.0);
    std::uniform_int_distribution<int> seed_dist(0, nranks - 2); // 分配剩余元素

    for (int src = 0; src < nranks; ++src) {
        // Find the peer rank for every source rank
        std::vector<int> peers;
        peers.reserve(nranks - 1);
        for (int dst = 0; dst < nranks; ++dst) {
            if (dst != src) peers.push_back(dst);
        }

        // ?
        std::vector<double> weights;
        weights.reserve(peers.size());
        for (size_t i = 0; i < peers.size(); ++i) {
            weights.push_back(weight_dist(gen));
        }
        double wsum = std::accumulate(weights.begin(), weights.end(), 0.0);

        int assigned = 0;
        for (size_t i = 0; i < peers.size(); ++i) {
            int cnt = static_cast<int>((weights[i] / wsum) * static_cast<double>(elems_per_rank));
            plan.send_counts[src][peers[i]] = cnt;
            assigned += cnt;
        }
        // 把未分配完的元素随机发给其他 rank，保证每行和为 elems_per_rank
        int remain = static_cast<int>(elems_per_rank) - assigned;
        for (int r = 0; r < remain; ++r) {
            int idx = seed_dist(gen);
            plan.send_counts[src][peers[idx]] += 1;
        }
    }

    // 计算偏移和接收总量
    for (int src = 0; src < nranks; ++src) {
        size_t off = 0;
        for (int dst = 0; dst < nranks; ++dst) {
            plan.send_offsets[src][dst] = off;
            off += static_cast<size_t>(plan.send_counts[src][dst]);
        }
    }
    for (int dst = 0; dst < nranks; ++dst) {
        size_t off = 0;
        for (int src = 0; src < nranks; ++src) {
            plan.recv_offsets[dst][src] = off;
            off += static_cast<size_t>(plan.send_counts[src][dst]);
        }
        plan.recv_totals[dst] = off;
    }

    return plan;
}

CommPlan build_plan_for_graph(int nranks, string filepath, std::vector<std::vector<float>>& h_src)
{
    /*
    build the p2p comm plan for the specific graph:
    1. read the csr-format graph from the file
    2. construct the p2p comm plan and the elements list for each rank
    */
    CommPlan plan;
    plan.send_counts.assign(nranks, std::vector<int>(nranks, 0)); // send_counts[i][i] = 0
    plan.send_offsets.assign(nranks, std::vector<size_t>(nranks, 0));
    plan.recv_offsets.assign(nranks, std::vector<size_t>(nranks, 0));
    plan.recv_totals.assign(nranks, 0);

    // read the csr graph
    vector<int> row_ptr;
    vector<int> columns;
    size_t num_vertices, num_edges;
    read_graph<int>(filepath, row_ptr, columns, num_vertices, num_edges);
    cout << "row_ptr: " << row_ptr.size() << " columns: " << columns.size() << endl;
    cout << "num_vertices: " << num_vertices << " num_edges: " << num_edges << endl; 
    vector<int> partitioned_graph;
    // partition the graph 
    ebp<int>(row_ptr, columns, num_vertices, num_edges, nranks, partitioned_graph);
    
    // complete the `send_counts`
    // currently only support the undirected graph
    /*
    1. 构建send_message, 其中 send_message[src][dst] 是一个vector, 代表rank src 向 rank dst 发送的数据 
    */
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
            size_t neighbor = columns[start];  // 修复：应该是 columns[start] 而不是 columns[i]
            int neighbor_id = partitioned_graph[neighbor];
            if(neighbor_id != self_id) {
                // 顶点 i 属于 rank self_id，邻居属于 rank neighbor_id
                // rank self_id 需要向 rank neighbor_id 发送顶点 i 的信息
                // 同时由于是无向图，所以 rank neighbor_id 也需要 向 rank self_id 发送 neighbor_id 的信息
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
    cout << "The Global Message Count: " << all_message_count << endl;
    /* 根据send_message构建 h_src, 对于rank src，按照顺序将其需要发送到其他rank的数据进行拼接获取rank src的数据
        同时完成send_offset, receive_offset, receive_total 的构建
    */
    // 初始化 h_src，为每个 rank 分配空间
    h_src.resize(nranks);
    
    // 对于每个 rank src，按照 dst 的顺序拼接数据
    for (int src = 0; src < nranks; ++src) {
        size_t current_offset = 0;
        
        // 按照 dst 的顺序（0, 1, 2, ..., nranks-1）遍历
        for (int dst = 0; dst < nranks; ++dst) {
            // 记录 send_offsets[src][dst]：在 h_src[src] 中的起始偏移
            plan.send_offsets[src][dst] = current_offset;
            
            // 将 send_message[src][dst] 中的顶点 ID 转换为 float 并添加到 h_src[src]
            for (int vertex_id : send_message[src][dst]) {
                // 将顶点 ID 转换为 float（可以根据需要调整转换方式）

                // TODO: 这里传输的数据应该是根据ID为索引而索引出的节点数据，但不影响后续计算，暂时先存储为float

                h_src[src].push_back(static_cast<float>(vertex_id));
                current_offset++;
            }
        }
    }
    
    // 计算 recv_offsets 和 recv_totals
    for (int dst = 0; dst < nranks; ++dst) {
        size_t current_offset = 0;
        
        // 按照 src 的顺序（0, 1, 2, ..., nranks-1）遍历
        for (int src = 0; src < nranks; ++src) {
            // 记录 recv_offsets[dst][src]：在接收缓冲区中的起始偏移
            plan.recv_offsets[dst][src] = current_offset;
            
            // 累加接收的元素个数
            current_offset += static_cast<size_t>(plan.send_counts[src][dst]);
        }
        
        // 记录 rank dst 需要接收的总元素数
        plan.recv_totals[dst] = current_offset;
    }
    // 打印每个 rank 需要接收和发送的元素总数
    for(int i = 0; i < nranks; i ++) {
        cout << "rank " << i << " needs to receive " << plan.recv_totals[i] << " elements" << endl;
    }
    return plan;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <graph_path> [nranks]\n", argv[0]);
        return EXIT_FAILURE;
    }
    
    int nranks = 2;
    if (argc >= 3) {
        nranks = std::atoi(argv[2]);
    }
    
    vector<vector<float>> h_src;
    string file_path = argv[1];
    CommPlan plan = build_plan_for_graph(nranks, file_path, h_src);

    // 按照下面注释的代码，补充在build_plan_for_graph 之后，进行nccl 点对点通讯的代码
    
    // 检查 GPU 数量
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count < nranks) {
        fprintf(stderr, "需要至少 %d 块 GPU，当前仅有 %d\n", nranks, device_count);
        return EXIT_FAILURE;
    }

    // 设备列表默认取 0..nranks-1
    std::vector<int> devices(nranks);
    for (int i = 0; i < nranks; ++i) devices[i] = i;

    // 主机端接收缓冲区
    std::vector<std::vector<float>> h_recv(nranks);
    for (int r = 0; r < nranks; ++r) {
        h_recv[r].resize(plan.recv_totals[r], -1.0f);
    }

    // 设备端资源
    std::vector<float*> d_send(nranks, nullptr);
    std::vector<float*> d_recv(nranks, nullptr);
    std::vector<cudaStream_t> streams(nranks, nullptr);
    ncclComm_t comms[16]; // 假设 nranks <= 16，如需更多可改为 vector
    if (nranks > 16) {
        fprintf(stderr, "示例限定 nranks <= 16，可修改 comms 容量\n");
        return EXIT_FAILURE;
    }

    CHECK_NCCL(ncclCommInitAll(comms, nranks, devices.data()));

    // 分配并拷贝发送缓冲（注意：每个 rank 的数据量可能不同）
    for (int r = 0; r < nranks; ++r) {
        CHECK_CUDA(cudaSetDevice(devices[r]));
        CHECK_CUDA(cudaStreamCreate(&streams[r]));
        size_t send_size = h_src[r].size();
        if (send_size > 0) {
            CHECK_CUDA(cudaMalloc(&d_send[r], send_size * sizeof(float)));
            CHECK_CUDA(cudaMemcpyAsync(d_send[r], h_src[r].data(),
                                       send_size * sizeof(float),
                                       cudaMemcpyHostToDevice, streams[r]));
        }
        if (plan.recv_totals[r] > 0) {
            CHECK_CUDA(cudaMalloc(&d_recv[r], plan.recv_totals[r] * sizeof(float)));
            CHECK_CUDA(cudaMemsetAsync(d_recv[r], 0, plan.recv_totals[r] * sizeof(float), streams[r]));
        }
    }

    // 同步初始数据
    for (int r = 0; r < nranks; ++r) {
        CHECK_CUDA(cudaSetDevice(devices[r]));
        CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    }

    const int warmup_iters = 5;
    const int measure_iters = 50;
    const int total_iters = warmup_iters + measure_iters;
    double total_ms = 0.0;

    for (int it = 0; it < total_iters; ++it) {
        auto t0 = std::chrono::high_resolution_clock::now();

        CHECK_NCCL(ncclGroupStart());
        for (int src = 0; src < nranks; ++src) {
            for (int dst = 0; dst < nranks; ++dst) {
                int cnt = plan.send_counts[src][dst];
                if (cnt == 0) continue;
                const float* send_ptr = d_send[src] + plan.send_offsets[src][dst];
                float* recv_ptr = d_recv[dst] + plan.recv_offsets[dst][src];
                CHECK_NCCL(ncclSend(send_ptr, cnt, ncclFloat, dst, comms[src], streams[src]));
                CHECK_NCCL(ncclRecv(recv_ptr, cnt, ncclFloat, src, comms[dst], streams[dst]));
            }
        }
        CHECK_NCCL(ncclGroupEnd());

        // 等待所有流完成
        for (int r = 0; r < nranks; ++r) {
            CHECK_CUDA(cudaSetDevice(devices[r]));
            CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (it >= warmup_iters) total_ms += ms;
    }

    double avg_ms = total_ms / static_cast<double>(measure_iters);
    double total_bytes = 0.0;
    for (int src = 0; src < nranks; ++src) {
        for (int dst = 0; dst < nranks; ++dst) {
            total_bytes += static_cast<double>(plan.send_counts[src][dst]) * sizeof(float);
        }
    }
    double gbps = (total_bytes / 1e9) / (avg_ms / 1e3);

    // 结果回拷并校验
    bool ok = true;
    for (int r = 0; r < nranks; ++r) {
        if (plan.recv_totals[r] == 0) continue;
        CHECK_CUDA(cudaSetDevice(devices[r]));
        CHECK_CUDA(cudaMemcpy(h_recv[r].data(), d_recv[r],
                              plan.recv_totals[r] * sizeof(float),
                              cudaMemcpyDeviceToHost));
    }

    for (int src = 0; src < nranks && ok; ++src) {
        size_t off = 0;
        for (int dst = 0; dst < nranks && ok; ++dst) {
            int cnt = plan.send_counts[src][dst];
            if (cnt == 0) continue;
            size_t recv_off = plan.recv_offsets[dst][src];
            for (int k = 0; k < cnt; ++k) {
                float expected = h_src[src][off + static_cast<size_t>(k)];
                float got = h_recv[dst][recv_off + static_cast<size_t>(k)];
                if (expected != got) {
                    ok = false;
                    fprintf(stderr, "校验失败 src=%d dst=%d idx=%d exp=%f got=%f\n",
                            src, dst, k, expected, got);
                    break;
                }
            }
            off += static_cast<size_t>(cnt);
        }
    }

    printf("图 P2P (nranks=%d) %s, 平均耗时=%.3f ms, 聚合带宽=%.2f GB/s\n",
           nranks, ok ? "成功" : "失败", avg_ms, gbps);

    // 资源清理
    for (int r = 0; r < nranks; ++r) {
        CHECK_CUDA(cudaSetDevice(devices[r]));
        if (d_send[r]) cudaFree(d_send[r]);
        if (d_recv[r]) cudaFree(d_recv[r]);
        if (streams[r]) cudaStreamDestroy(streams[r]);
    }
    for (int r = 0; r < nranks; ++r) {
        CHECK_NCCL(ncclCommDestroy(comms[r]));
    }

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;

    // 参数：nranks elems_per_rank seed
    // int nranks = 4;
    // long long elems_ll = 1LL << 18; // 每个 rank 默认 256K 元素
    // int seed = 1234;
    // if (argc >= 2) nranks = std::atoi(argv[1]);
    // if (argc >= 3) elems_ll = std::atoll(argv[2]);
    // if (argc >= 4) seed = std::atoi(argv[3]);

    // if (nranks < 2) {
    //     fprintf(stderr, "nranks 必须 >= 2\n");
    //     return EXIT_FAILURE;
    // }
    // if (elems_ll <= 0) {
    //     fprintf(stderr, "元素个数必须 > 0\n");
    //     return EXIT_FAILURE;
    // }
    // const size_t elems_per_rank = static_cast<size_t>(elems_ll);
    // if (elems_per_rank > static_cast<size_t>(std::numeric_limits<int>::max())) {
    //     fprintf(stderr, "元素个数过大，NCCL count 需要 fits in int\n");
    //     return EXIT_FAILURE;
    // }

    // int device_count = 0;
    // CHECK_CUDA(cudaGetDeviceCount(&device_count));
    // if (device_count < nranks) {
    //     fprintf(stderr, "需要至少 %d 块 GPU,当前仅有 %d\n", nranks, device_count);
    //     return EXIT_FAILURE;
    // }

    // // 设备列表默认取 0..nranks-1
    // std::vector<int> devices(nranks);
    // for (int i = 0; i < nranks; ++i) devices[i] = i;

    // // 生成通信计划
    // std::mt19937 gen(seed);
    // CommPlan plan = build_plan(nranks, elems_per_rank, gen);

    // // 主机端数据：每个 rank 上的 N 个 float，便于校验
    // std::vector<std::vector<float>> h_src(nranks);
    // for (int r = 0; r < nranks; ++r) {
    //     h_src[r].resize(elems_per_rank);
    //     for (size_t i = 0; i < elems_per_rank; ++i) {
    //         h_src[r][i] = static_cast<float>(r * 1000 + static_cast<int>(i % 1000));
    //     }
    // }

    // std::vector<std::vector<float>> h_recv(nranks);
    // for (int r = 0; r < nranks; ++r) {
    //     h_recv[r].resize(plan.recv_totals[r], -1.0f);
    // }

    // // 设备端资源
    // std::vector<float*> d_send(nranks, nullptr);
    // std::vector<float*> d_recv(nranks, nullptr);
    // std::vector<cudaStream_t> streams(nranks, nullptr);
    // ncclComm_t comms[16]; // 假设 nranks <= 16，如需更多可改为 vector
    // if (nranks > 16) {
    //     fprintf(stderr, "示例限定 nranks <= 16，可修改 comms 容量\n");
    //     return EXIT_FAILURE;
    // }

    // CHECK_NCCL(ncclCommInitAll(comms, nranks, devices.data()));

    // // 分配并拷贝发送缓冲
    // for (int r = 0; r < nranks; ++r) {
    //     CHECK_CUDA(cudaSetDevice(devices[r]));
    //     CHECK_CUDA(cudaStreamCreate(&streams[r]));
    //     CHECK_CUDA(cudaMalloc(&d_send[r], elems_per_rank * sizeof(float)));
    //     CHECK_CUDA(cudaMemcpyAsync(d_send[r], h_src[r].data(),
    //                                elems_per_rank * sizeof(float),
    //                                cudaMemcpyHostToDevice, streams[r]));
    //     if (plan.recv_totals[r] > 0) {
    //         CHECK_CUDA(cudaMalloc(&d_recv[r], plan.recv_totals[r] * sizeof(float)));
    //         CHECK_CUDA(cudaMemsetAsync(d_recv[r], 0, plan.recv_totals[r] * sizeof(float), streams[r]));
    //     }
    // }

    // // 同步初始数据
    // for (int r = 0; r < nranks; ++r) {
    //     CHECK_CUDA(cudaSetDevice(devices[r]));
    //     CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    // }

    // const int warmup_iters = 5;
    // const int measure_iters = 50;
    // const int total_iters = warmup_iters + measure_iters;
    // double total_ms = 0.0;

    // for (int it = 0; it < total_iters; ++it) {
    //     auto t0 = std::chrono::high_resolution_clock::now();

    //     CHECK_NCCL(ncclGroupStart());
    //     for (int src = 0; src < nranks; ++src) {
    //         for (int dst = 0; dst < nranks; ++dst) {
    //             int cnt = plan.send_counts[src][dst];
    //             if (cnt == 0) continue;
    //             const float* send_ptr = d_send[src] + plan.send_offsets[src][dst];
    //             float* recv_ptr = d_recv[dst] + plan.recv_offsets[dst][src];
    //             CHECK_NCCL(ncclSend(send_ptr, cnt, ncclFloat, dst, comms[src], streams[src]));
    //             CHECK_NCCL(ncclRecv(recv_ptr, cnt, ncclFloat, src, comms[dst], streams[dst]));
    //         }
    //     }
    //     CHECK_NCCL(ncclGroupEnd());

    //     // 等待所有流完成
    //     for (int r = 0; r < nranks; ++r) {
    //         CHECK_CUDA(cudaSetDevice(devices[r]));
    //         CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    //     }

    //     auto t1 = std::chrono::high_resolution_clock::now();
    //     double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    //     if (it >= warmup_iters) total_ms += ms;
    // }

    // double avg_ms = total_ms / static_cast<double>(measure_iters);
    // double total_bytes = 0.0;
    // for (int src = 0; src < nranks; ++src) {
    //     for (int dst = 0; dst < nranks; ++dst) {
    //         total_bytes += static_cast<double>(plan.send_counts[src][dst]) * sizeof(float);
    //     }
    // }
    // double gbps = (total_bytes / 1e9) / (avg_ms / 1e3);

    // // 结果回拷并校验
    // bool ok = true;
    // for (int r = 0; r < nranks; ++r) {
    //     if (plan.recv_totals[r] == 0) continue;
    //     CHECK_CUDA(cudaSetDevice(devices[r]));
    //     CHECK_CUDA(cudaMemcpy(h_recv[r].data(), d_recv[r],
    //                           plan.recv_totals[r] * sizeof(float),
    //                           cudaMemcpyDeviceToHost));
    // }

    // for (int src = 0; src < nranks && ok; ++src) {
    //     size_t off = 0;
    //     for (int dst = 0; dst < nranks && ok; ++dst) {
    //         int cnt = plan.send_counts[src][dst];
    //         if (cnt == 0) continue;
    //         size_t recv_off = plan.recv_offsets[dst][src];
    //         for (int k = 0; k < cnt; ++k) {
    //             float expected = h_src[src][off + static_cast<size_t>(k)];
    //             float got = h_recv[dst][recv_off + static_cast<size_t>(k)];
    //             if (expected != got) {
    //                 ok = false;
    //                 fprintf(stderr, "校验失败 src=%d dst=%d idx=%d exp=%f got=%f\n",
    //                         src, dst, k, expected, got);
    //                 break;
    //             }
    //         }
    //         off += static_cast<size_t>(cnt);
    //     }
    // }

    // printf("随机 P2P (nranks=%d, N=%zu) %s, 平均耗时=%.3f ms, 聚合带宽=%.2f GB/s\n",
    //        nranks, elems_per_rank, ok ? "成功" : "失败", avg_ms, gbps);

    // // 资源清理
    // for (int r = 0; r < nranks; ++r) {
    //     CHECK_CUDA(cudaSetDevice(devices[r]));
    //     if (d_send[r]) cudaFree(d_send[r]);
    //     if (d_recv[r]) cudaFree(d_recv[r]);
    //     if (streams[r]) cudaStreamDestroy(streams[r]);
    // }
    // for (int r = 0; r < nranks; ++r) {
    //     CHECK_NCCL(ncclCommDestroy(comms[r]));
    // }

    // return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

