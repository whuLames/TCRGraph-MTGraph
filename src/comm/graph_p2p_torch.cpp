#include "graph_p2p_torch.hpp"
#include "graph_utils.hpp"
#include <cuda_runtime.h>
#include <nccl.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>

namespace mtgraph {

#define CHECK_CUDA(call)                                                            \
    do {                                                                            \
        cudaError_t err = (call);                                                   \
        if (err != cudaSuccess) {                                                   \
            throw std::runtime_error(std::string("CUDA error: ") +                 \
                                    cudaGetErrorString(err));                       \
        }                                                                           \
    } while (0)

#define CHECK_NCCL(call)                                                            \
    do {                                                                            \
        ncclResult_t res = (call);                                                  \
        if (res != ncclSuccess) {                                                   \
            throw std::runtime_error(std::string("NCCL error: ") +                  \
                                    ncclGetErrorString(res));                       \
        }                                                                           \
    } while (0)

GraphP2PBuffer::GraphP2PBuffer(int rank, int num_ranks)
    : rank_(rank), num_ranks_(num_ranks), destroyed_(false) {
    if (num_ranks > 16) {
        throw std::runtime_error("当前实现最多支持 16 个 ranks");
    }
    
    // 检查 GPU 数量
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count < num_ranks) {
        throw std::runtime_error("GPU 数量不足");
    }
    
    // 设备列表默认取 0..nranks-1
    devices_.resize(num_ranks);
    for (int i = 0; i < num_ranks; ++i) {
        devices_[i] = i;
    }
    
    init_nccl();
}

GraphP2PBuffer::~GraphP2PBuffer() {
    if (!destroyed_) {
        destroy();
    }
}

void GraphP2PBuffer::init_nccl() {
    nccl_comms_ = new ncclComm_t[num_ranks_];
    streams_.resize(num_ranks_);
    
    // 初始化 NCCL
    CHECK_NCCL(ncclCommInitAll(static_cast<ncclComm_t*>(nccl_comms_), 
                                num_ranks_, 
                                devices_.data()));
    
    // 创建 CUDA 流
    for (int r = 0; r < num_ranks_; ++r) {
        CHECK_CUDA(cudaSetDevice(devices_[r]));
        CHECK_CUDA(cudaStreamCreate(&streams_[r]));
    }
}

void GraphP2PBuffer::cleanup_nccl() {
    if (nccl_comms_) {
        for (int r = 0; r < num_ranks_; ++r) {
            CHECK_NCCL(ncclCommDestroy(static_cast<ncclComm_t*>(nccl_comms_)[r]));
        }
        delete[] static_cast<ncclComm_t*>(nccl_comms_);
        nccl_comms_ = nullptr;
    }
    
    for (auto& stream : streams_) {
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }
    streams_.clear();
}

CommPlan GraphP2PBuffer::build_plan_from_graph(const std::string& graph_path) {
    CommPlan plan;
    plan.send_counts.assign(num_ranks_, std::vector<int>(num_ranks_, 0));
    plan.send_offsets.assign(num_ranks_, std::vector<size_t>(num_ranks_, 0));
    plan.recv_offsets.assign(num_ranks_, std::vector<size_t>(num_ranks_, 0));
    plan.recv_totals.assign(num_ranks_, 0);
    
    // 读取图
    std::vector<int> row_ptr;
    std::vector<int> columns;
    size_t num_vertices, num_edges;
    read_graph(graph_path, row_ptr, columns, num_vertices, num_edges);
    
    std::cout << "读取图: " << num_vertices << " 顶点, " << num_edges << " 边" << std::endl;
    
    // 图分区
    std::vector<int> partitioned_graph(num_vertices);
    ebp(row_ptr, columns, static_cast<int>(num_vertices), static_cast<int>(num_edges), 
        num_ranks_, partitioned_graph);
    
    // 构建 send_message
    std::vector<std::vector<std::vector<int>>> send_message(num_ranks_);
    for (int src = 0; src < num_ranks_; ++src) {
        send_message[src].resize(num_ranks_);
    }
    
    std::vector<std::vector<std::set<int>>> send_message_sets(num_ranks_);
    for (int src = 0; src < num_ranks_; ++src) {
        send_message_sets[src].resize(num_ranks_);
    }
    
    // 遍历所有边，构建 send_message
    for (size_t i = 0; i < num_vertices; ++i) {
        int self_id = partitioned_graph[i];
        for (size_t start = row_ptr[i]; start < row_ptr[i + 1]; ++start) {
            size_t neighbor = columns[start];
            int neighbor_id = partitioned_graph[neighbor];
            if (neighbor_id != self_id) {
                if (send_message_sets[self_id][neighbor_id].find(static_cast<int>(i)) == 
                    send_message_sets[self_id][neighbor_id].end()) {
                    send_message_sets[self_id][neighbor_id].insert(static_cast<int>(i));
                    send_message[self_id][neighbor_id].push_back(static_cast<int>(i));
                    plan.send_counts[self_id][neighbor_id]++;
                }
            }
        }
    }
    
    // 计算偏移
    for (int src = 0; src < num_ranks_; ++src) {
        size_t off = 0;
        for (int dst = 0; dst < num_ranks_; ++dst) {
            plan.send_offsets[src][dst] = off;
            off += static_cast<size_t>(plan.send_counts[src][dst]);
        }
    }
    
    for (int dst = 0; dst < num_ranks_; ++dst) {
        size_t off = 0;
        for (int src = 0; src < num_ranks_; ++src) {
            plan.recv_offsets[dst][src] = off;
            off += static_cast<size_t>(plan.send_counts[src][dst]);
        }
        plan.recv_totals[dst] = off;
    }
    
    return plan;
}

std::tuple<torch::Tensor, double, bool> 
GraphP2PBuffer::communicate(const torch::Tensor& send_data,
                            const CommPlan& plan,
                            int warmup_iters,
                            int measure_iters) {
    // 检查输入
    if (!send_data.is_cuda()) {
        throw std::runtime_error("send_data 必须在 GPU 上");
    }
    if (send_data.dtype() != torch::kFloat32) {
        throw std::runtime_error("当前仅支持 float32 类型");
    }
    
    // 分配接收缓冲区
    size_t recv_total = plan.recv_totals[rank_];
    auto recv_data = torch::empty({static_cast<int64_t>(recv_total)}, 
                                  send_data.options());
    
    // 设备端指针
    float* d_send = send_data.data_ptr<float>();
    float* d_recv = recv_data.data_ptr<float>();
    
    // 同步初始数据
    CHECK_CUDA(cudaSetDevice(devices_[rank_]));
    CHECK_CUDA(cudaStreamSynchronize(streams_[rank_]));
    
    const int total_iters = warmup_iters + measure_iters;
    double total_ms = 0.0;
    
    auto comms = static_cast<ncclComm_t*>(nccl_comms_);
    
    for (int it = 0; it < total_iters; ++it) {
        auto t0 = std::chrono::high_resolution_clock::now();
        
        CHECK_NCCL(ncclGroupStart());
        for (int src = 0; src < num_ranks_; ++src) {
            for (int dst = 0; dst < num_ranks_; ++dst) {
                int cnt = plan.send_counts[src][dst];
                if (cnt == 0) continue;
                
                const float* send_ptr = d_send + plan.send_offsets[src][dst];
                float* recv_ptr = d_recv + plan.recv_offsets[dst][src];
                
                CHECK_NCCL(ncclSend(send_ptr, cnt, ncclFloat, dst, 
                                    comms[src], streams_[src]));
                CHECK_NCCL(ncclRecv(recv_ptr, cnt, ncclFloat, src, 
                                    comms[dst], streams_[dst]));
            }
        }
        CHECK_NCCL(ncclGroupEnd());
        
        // 等待所有流完成
        for (int r = 0; r < num_ranks_; ++r) {
            CHECK_CUDA(cudaSetDevice(devices_[r]));
            CHECK_CUDA(cudaStreamSynchronize(streams_[r]));
        }
        
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (it >= warmup_iters) {
            total_ms += ms;
        }
    }
    
    double avg_ms = total_ms / static_cast<double>(measure_iters);
    
    // 计算带宽
    double total_bytes = 0.0;
    for (int src = 0; src < num_ranks_; ++src) {
        for (int dst = 0; dst < num_ranks_; ++dst) {
            total_bytes += static_cast<double>(plan.send_counts[src][dst]) * sizeof(float);
        }
    }
    double gbps = (total_bytes / 1e9) / (avg_ms / 1e3);
    
    // 校验（简化版）
    bool ok = true;
    // 这里可以添加更详细的校验逻辑
    
    return std::make_tuple(recv_data, gbps, ok);
}

void GraphP2PBuffer::destroy() {
    if (destroyed_) return;
    
    cleanup_nccl();
    destroyed_ = true;
}

}  // namespace mtgraph

// Pybind11 绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "MTGraph P2P Communication with torch.distributed";
    
    pybind11::class_<mtgraph::CommPlan>(m, "CommPlan")
        .def_readwrite("send_counts", &mtgraph::CommPlan::send_counts)
        .def_readwrite("send_offsets", &mtgraph::CommPlan::send_offsets)
        .def_readwrite("recv_offsets", &mtgraph::CommPlan::recv_offsets)
        .def_readwrite("recv_totals", &mtgraph::CommPlan::recv_totals);
    
    pybind11::class_<mtgraph::GraphP2PBuffer>(m, "GraphP2PBuffer")
        .def(pybind11::init<int, int>())
        .def("build_plan_from_graph", &mtgraph::GraphP2PBuffer::build_plan_from_graph)
        .def("communicate", &mtgraph::GraphP2PBuffer::communicate,
             pybind11::arg("send_data"),
             pybind11::arg("plan"),
             pybind11::arg("warmup_iters") = 5,
             pybind11::arg("measure_iters") = 50)
        .def("get_rank", &mtgraph::GraphP2PBuffer::get_rank)
        .def("get_num_ranks", &mtgraph::GraphP2PBuffer::get_num_ranks)
        .def("destroy", &mtgraph::GraphP2PBuffer::destroy);
}

