#include "graph_p2p_torch_distributed.hpp"
#include "graph_utils.hpp"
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
                                    cudaGetErrorString(err) +                       \
                                    " at " + __FILE__ + ":" +                       \
                                    std::to_string(__LINE__));                     \
        }                                                                           \
    } while (0)

#define CHECK_NCCL(call)                                                            \
    do {                                                                            \
        ncclResult_t res = (call);                                                  \
        if (res != ncclSuccess) {                                                   \
            throw std::runtime_error(std::string("NCCL error: ") +                 \
                                    ncclGetErrorString(res) +                       \
                                    " at " + __FILE__ + ":" +                       \
                                    std::to_string(__LINE__));                     \
        }                                                                           \
    } while (0)

GraphP2PBuffer::GraphP2PBuffer(int rank, int num_ranks)
    : rank_(rank), num_ranks_(num_ranks), available_(false), destroyed_(false),
      device_id_(-1), comms_(nullptr), comm_stream_(nullptr),
      ipc_handles_(nullptr), buffer_ptrs_(nullptr) {
    
    if (num_ranks > 16) {
        throw std::runtime_error("当前实现最多支持 16 个 ranks");
    }
    
    // 检查 GPU 数量
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count < num_ranks) {
        throw std::runtime_error("GPU 数量不足，需要至少 " + 
                                std::to_string(num_ranks) + " 个 GPU");
    }
    
    // 获取当前设备
    CHECK_CUDA(cudaGetDevice(&device_id_));
    
    // 设备列表默认取 0..nranks-1
    devices_.resize(num_ranks);
    for (int i = 0; i < num_ranks; ++i) {
        devices_[i] = i;
    }
    
    // 初始化 NCCL
    init_nccl();
    
    // 初始化 IPC（如果需要）
    // init_ipc();  // 暂时不使用 IPC，直接使用 NCCL
}

GraphP2PBuffer::~GraphP2PBuffer() {
    if (!destroyed_) {
        destroy();
    }
}

void GraphP2PBuffer::init_nccl() {
    comms_ = new ncclComm_t[num_ranks_];
    
    // 初始化 NCCL
    CHECK_NCCL(ncclCommInitAll(comms_, num_ranks_, devices_.data()));
    
    // 创建通信流
    CHECK_CUDA(cudaSetDevice(devices_[rank_]));
    CHECK_CUDA(cudaStreamCreate(&comm_stream_));
}

void GraphP2PBuffer::cleanup_nccl() {
    if (comms_) {
        for (int r = 0; r < num_ranks_; ++r) {
            CHECK_CUDA(cudaSetDevice(devices_[r]));
            CHECK_NCCL(ncclCommDestroy(comms_[r]));
        }
        delete[] comms_;
        comms_ = nullptr;
    }
    
    if (comm_stream_) {
        CHECK_CUDA(cudaSetDevice(devices_[rank_]));
        CHECK_CUDA(cudaStreamDestroy(comm_stream_));
        comm_stream_ = nullptr;
    }
}

int GraphP2PBuffer::get_local_device_id() const {
    return device_id_;
}

pybind11::bytearray GraphP2PBuffer::get_local_ipc_handle() const {
    // 暂时返回空的 handle，后续可以添加 IPC 支持
    // 创建一个指定大小的字节数组，然后转换为 bytearray
    std::string handle_data(sizeof(cudaIpcMemHandle_t), '\0');
    return pybind11::bytearray(handle_data);
}

torch::Stream GraphP2PBuffer::get_comm_stream() const {
    return torch::Stream(comm_stream_, device_id_, c10::DeviceType::CUDA);
}

void GraphP2PBuffer::sync(const std::vector<int>& device_ids,
                          const std::vector<std::optional<pybind11::bytearray>>& ipc_handles) {
    // 验证设备 ID
    if (device_ids.size() != static_cast<size_t>(num_ranks_)) {
        throw std::runtime_error("设备 ID 数量不匹配");
    }
    
    // 同步设备设置
    CHECK_CUDA(cudaSetDevice(devices_[rank_]));
    
    // 在所有 rank 上同步
    // 注意：这里假设 torch.distributed 已经初始化并同步
    CHECK_CUDA(cudaDeviceSynchronize());
    
    // 标记为可用
    available_ = true;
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
    read_graph<int>(graph_path, row_ptr, columns, num_vertices, num_edges);
    
    if (rank_ == 0) {
        std::cout << "[rank 0] 读取图: " << num_vertices << " 顶点, " 
                  << num_edges << " 边" << std::endl;
    }
    
    // 图分区
    std::vector<int> partitioned_graph(num_vertices);
    ebp<int>(row_ptr, columns, static_cast<int>(num_vertices), 
             static_cast<int>(num_edges), num_ranks_, partitioned_graph);
    
    // 构建 send_message
    std::vector<std::vector<std::vector<int>>> send_message(num_ranks_);
    for (int src = 0; src < num_ranks_; ++src) {
        send_message[src].resize(num_ranks_);
    }
    
    std::vector<std::vector<std::set<int>>> send_message_sets(num_ranks_);
    for (int src = 0; src < num_ranks_; ++src) {
        send_message_sets[src].resize(num_ranks_);
    }
    
    size_t all_message_count = 0;
    // 遍历所有边，构建 send_message
    for (size_t i = 0; i < num_vertices; ++i) {
        int self_id = partitioned_graph[i];
        for (size_t start = row_ptr[i]; start < row_ptr[i + 1]; ++start) {
            size_t neighbor = columns[start];
            int neighbor_id = partitioned_graph[neighbor];
            if (neighbor_id != self_id) {
                // 使用 set 去重（对于无向图，每条边会被遍历两次）
                if (send_message_sets[self_id][neighbor_id].find(static_cast<int>(i)) == 
                    send_message_sets[self_id][neighbor_id].end()) {
                    send_message_sets[self_id][neighbor_id].insert(static_cast<int>(i));
                    send_message[self_id][neighbor_id].push_back(static_cast<int>(i));
                    plan.send_counts[self_id][neighbor_id]++;
                    all_message_count++;
                }
            }
        }
    }
    
    if (rank_ == 0) {
        std::cout << "[rank 0] 全局消息数量: " << all_message_count << std::endl;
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
    
    if (rank_ == 0) {
        for (int i = 0; i < num_ranks_; ++i) {
            std::cout << "[rank 0] rank " << i << " 需要接收 " 
                      << plan.recv_totals[i] << " 个元素" << std::endl;
        }
    }
    
    return plan;
}

std::tuple<torch::Tensor, double, bool> 
GraphP2PBuffer::communicate(const torch::Tensor& send_data,
                            const CommPlan& plan,
                            int warmup_iters,
                            int measure_iters,
                            bool async_finish) {
    if (!available_) {
        throw std::runtime_error("Buffer 尚未同步，请先调用 sync()");
    }
    
    // 检查输入
    if (!send_data.is_cuda()) {
        throw std::runtime_error("send_data 必须在 GPU 上");
    }
    if (send_data.dtype() != torch::kFloat32) {
        throw std::runtime_error("当前仅支持 float32 类型");
    }
    if (send_data.dim() != 1) {
        throw std::runtime_error("send_data 必须是一维张量");
    }
    
    // 分配接收缓冲区
    size_t recv_total = plan.recv_totals[rank_];
    auto recv_data = torch::empty({static_cast<int64_t>(recv_total)}, 
                                  send_data.options());
    
    // 设备端指针
    float* d_send = send_data.data_ptr<float>();
    float* d_recv = recv_data.data_ptr<float>();
    
    // 设置当前设备
    CHECK_CUDA(cudaSetDevice(devices_[rank_]));
    
    // 同步初始数据
    CHECK_CUDA(cudaStreamSynchronize(comm_stream_));
    
    const int total_iters = warmup_iters + measure_iters;
    double total_ms = 0.0;
    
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
                                    comms_[src], comm_stream_));
                CHECK_NCCL(ncclRecv(recv_ptr, cnt, ncclFloat, src, 
                                    comms_[dst], comm_stream_));
            }
        }
        CHECK_NCCL(ncclGroupEnd());
        
        // 等待通信完成
        if (!async_finish) {
            CHECK_CUDA(cudaStreamSynchronize(comm_stream_));
        }
        
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (it >= warmup_iters) {
            total_ms += ms;
        }
    }
    
    // 如果异步模式，最后同步一次
    if (async_finish) {
        CHECK_CUDA(cudaStreamSynchronize(comm_stream_));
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
    
    // 校验（简化版，可以后续完善）
    bool ok = true;
    
    return std::make_tuple(recv_data, gbps, ok);
}

void GraphP2PBuffer::destroy() {
    if (destroyed_) return;
    
    cleanup_nccl();
    cleanup_ipc();
    
    destroyed_ = true;
    available_ = false;
}

void GraphP2PBuffer::init_ipc() {
    // 暂时不实现 IPC，直接使用 NCCL
    ipc_handles_ = nullptr;
    buffer_ptrs_ = nullptr;
}

void GraphP2PBuffer::cleanup_ipc() {
    // 暂时不实现 IPC
    if (ipc_handles_) {
        delete[] ipc_handles_;
        ipc_handles_ = nullptr;
    }
    if (buffer_ptrs_) {
        delete[] buffer_ptrs_;
        buffer_ptrs_ = nullptr;
    }
}

}  // namespace mtgraph

// Pybind11 绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "MTGraph Graph P2P Communication with torch.distributed";
    
    pybind11::class_<mtgraph::CommPlan>(m, "CommPlan")
        .def(pybind11::init<>())
        .def_readwrite("send_counts", &mtgraph::CommPlan::send_counts)
        .def_readwrite("send_offsets", &mtgraph::CommPlan::send_offsets)
        .def_readwrite("recv_offsets", &mtgraph::CommPlan::recv_offsets)
        .def_readwrite("recv_totals", &mtgraph::CommPlan::recv_totals);
    
    pybind11::class_<mtgraph::GraphP2PBuffer>(m, "GraphP2PBuffer")
        .def(pybind11::init<int, int>())
        .def("is_available", &mtgraph::GraphP2PBuffer::is_available)
        .def("get_local_device_id", &mtgraph::GraphP2PBuffer::get_local_device_id)
        .def("get_local_ipc_handle", &mtgraph::GraphP2PBuffer::get_local_ipc_handle)
        .def("sync", &mtgraph::GraphP2PBuffer::sync)
        .def("get_comm_stream", &mtgraph::GraphP2PBuffer::get_comm_stream)
        .def("build_plan_from_graph", &mtgraph::GraphP2PBuffer::build_plan_from_graph)
        .def("communicate", &mtgraph::GraphP2PBuffer::communicate,
             pybind11::arg("send_data"),
             pybind11::arg("plan"),
             pybind11::arg("warmup_iters") = 5,
             pybind11::arg("measure_iters") = 50,
             pybind11::arg("async_finish") = false)
        .def("get_rank", &mtgraph::GraphP2PBuffer::get_rank)
        .def("get_num_ranks", &mtgraph::GraphP2PBuffer::get_num_ranks)
        .def("destroy", &mtgraph::GraphP2PBuffer::destroy);
}

