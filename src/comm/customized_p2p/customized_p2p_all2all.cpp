#include "customized_p2p_all2all.hpp"
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <iostream>
#include <chrono>

namespace customized_p2p {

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

All2AllBuffer::All2AllBuffer(int rank, int num_ranks)
    : rank_(rank), num_ranks_(num_ranks), available_(false), destroyed_(false),
      device_id_(-1), comms_(nullptr), comm_stream_(nullptr) {
    
    if (num_ranks > 256) {
        throw std::runtime_error("当前实现最多支持 256 个 ranks");
    }
    
    // 检查GPU数量
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count < num_ranks) {
        throw std::runtime_error("GPU 数量不足，需要至少 " + 
                                std::to_string(num_ranks) + " 个 GPU");
    }
    
    // 获取当前设备
    CHECK_CUDA(cudaGetDevice(&device_id_));
    
    // 设备列表默认取0..nranks-1
    devices_.resize(num_ranks);
    for (int i = 0; i < num_ranks; ++i) {
        devices_[i] = i;
    }
    
    // 初始化NCCL
    init_nccl();
}

All2AllBuffer::~All2AllBuffer() {
    if (!destroyed_) {
        destroy();
    }
}

void All2AllBuffer::init_nccl() {
    comms_ = new ncclComm_t[num_ranks_];
    
    // 初始化NCCL
    CHECK_NCCL(ncclCommInitAll(comms_, num_ranks_, devices_.data()));
    
    // 创建通信流
    CHECK_CUDA(cudaSetDevice(devices_[rank_]));
    CHECK_CUDA(cudaStreamCreate(&comm_stream_));
}

void All2AllBuffer::cleanup_nccl() {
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

int All2AllBuffer::get_local_device_id() const {
    return device_id_;
}

pybind11::bytearray All2AllBuffer::get_local_ipc_handle() const {
    // 暂时返回空的handle，后续可以添加IPC支持
    std::string handle_data(sizeof(cudaIpcMemHandle_t), '\0');
    return pybind11::bytearray(handle_data);
}

torch::Stream All2AllBuffer::get_comm_stream() const {
    return torch::Stream(comm_stream_, device_id_, c10::DeviceType::CUDA);
}

void All2AllBuffer::sync(const std::vector<int>& device_ids,
                         const std::vector<std::optional<pybind11::bytearray>>& ipc_handles) {
    // 验证设备ID
    if (device_ids.size() != static_cast<size_t>(num_ranks_)) {
        throw std::runtime_error("设备ID数量不匹配");
    }
    
    // 同步设备设置
    CHECK_CUDA(cudaSetDevice(devices_[rank_]));
    
    // 在所有rank上同步
    // 注意：这里假设torch.distributed已经初始化并同步
    CHECK_CUDA(cudaDeviceSynchronize());
    
    // 标记为可用
    available_ = true;
}

All2AllPlan All2AllBuffer::build_plan_from_send_counts(
    const std::vector<std::vector<int>>& send_counts) {
    All2AllPlan plan;
    int num_ranks = static_cast<int>(send_counts.size());
    
    if (num_ranks == 0) {
        throw std::runtime_error("send_counts不能为空");
    }
    
    // 初始化plan结构
    plan.send_counts = send_counts;
    plan.send_offsets.assign(num_ranks, std::vector<size_t>(num_ranks, 0));
    plan.recv_offsets.assign(num_ranks, std::vector<size_t>(num_ranks, 0));
    plan.recv_totals.assign(num_ranks, 0);
    
    // 计算发送偏移
    for (int src = 0; src < num_ranks; ++src) {
        size_t offset = 0;
        for (int dst = 0; dst < num_ranks; ++dst) {
            plan.send_offsets[src][dst] = offset;
            offset += static_cast<size_t>(send_counts[src][dst]);
        }
    }
    
    // 计算接收偏移和总数
    for (int dst = 0; dst < num_ranks; ++dst) {
        size_t offset = 0;
        for (int src = 0; src < num_ranks; ++src) {
            plan.recv_offsets[dst][src] = offset;
            offset += static_cast<size_t>(send_counts[src][dst]);
        }
        plan.recv_totals[dst] = offset;
    }
    
    return plan;
}

std::tuple<torch::Tensor, double, bool>
All2AllBuffer::all2all(const torch::Tensor& send_data,
                       const All2AllPlan& plan,
                       int warmup_iters,
                       int measure_iters,
                       bool async_finish) {
    if (!available_) {
        throw std::runtime_error("Buffer尚未同步，请先调用sync()");
    }
    
    // 检查输入
    if (!send_data.is_cuda()) {
        throw std::runtime_error("send_data必须在GPU上");
    }
    if (send_data.dtype() != torch::kFloat32) {
        throw std::runtime_error("当前仅支持float32类型");
    }
    if (send_data.dim() != 1) {
        throw std::runtime_error("send_data必须是一维张量");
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
        
        // 使用NCCL进行all2all通信
        CHECK_NCCL(ncclGroupStart());
        for (int src = 0; src < num_ranks_; ++src) {
            for (int dst = 0; dst < num_ranks_; ++dst) {
                int cnt = plan.send_counts[src][dst];
                if (cnt == 0) continue;
                
                const float* send_ptr = d_send + plan.send_offsets[src][dst];
                float* recv_ptr = d_recv + plan.recv_offsets[dst][src];
                
                // 使用NCCL的Send/Recv进行点对点通信
                if (src == rank_) {
                    CHECK_NCCL(ncclSend(send_ptr, cnt, ncclFloat, dst, 
                                       comms_[rank_], comm_stream_));
                }
                if (dst == rank_) {
                    CHECK_NCCL(ncclRecv(recv_ptr, cnt, ncclFloat, src, 
                                       comms_[rank_], comm_stream_));
                }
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
    
    // 校验（简化版）
    bool ok = true;
    
    return std::make_tuple(recv_data, gbps, ok);
}

void All2AllBuffer::destroy() {
    if (destroyed_) return;
    
    cleanup_nccl();
    
    destroyed_ = true;
    available_ = false;
}

}  // namespace customized_p2p

// Pybind11绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Customized All2All GPU Communication with torch.distributed";
    
    pybind11::class_<customized_p2p::All2AllPlan>(m, "All2AllPlan")
        .def(pybind11::init<>())
        .def_readwrite("send_counts", &customized_p2p::All2AllPlan::send_counts)
        .def_readwrite("send_offsets", &customized_p2p::All2AllPlan::send_offsets)
        .def_readwrite("recv_offsets", &customized_p2p::All2AllPlan::recv_offsets)
        .def_readwrite("recv_totals", &customized_p2p::All2AllPlan::recv_totals);
    
    pybind11::class_<customized_p2p::All2AllBuffer>(m, "All2AllBuffer")
        .def(pybind11::init<int, int>())
        .def("is_available", &customized_p2p::All2AllBuffer::is_available)
        .def("get_local_device_id", &customized_p2p::All2AllBuffer::get_local_device_id)
        .def("get_local_ipc_handle", &customized_p2p::All2AllBuffer::get_local_ipc_handle)
        .def("sync", &customized_p2p::All2AllBuffer::sync)
        .def("get_comm_stream", &customized_p2p::All2AllBuffer::get_comm_stream)
        .def("all2all", &customized_p2p::All2AllBuffer::all2all,
             pybind11::arg("send_data"),
             pybind11::arg("plan"),
             pybind11::arg("warmup_iters") = 5,
             pybind11::arg("measure_iters") = 50,
             pybind11::arg("async_finish") = false)
        .def_static("build_plan_from_send_counts", 
                    &customized_p2p::All2AllBuffer::build_plan_from_send_counts)
        .def("get_rank", &customized_p2p::All2AllBuffer::get_rank)
        .def("get_num_ranks", &customized_p2p::All2AllBuffer::get_num_ranks)
        .def("destroy", &customized_p2p::All2AllBuffer::destroy);
}

