#pragma once

#include <torch/types.h>
#include <pybind11/pybind11.h>
#include <vector>
#include <memory>
#include <optional>
#include <cuda_runtime.h>
#include <nccl.h>

namespace customized_p2p {

// 通信计划结构：描述任意两个GPU之间的数据传输
struct All2AllPlan {
    // send_counts[src][dst]: 从src rank发送到dst rank的元素个数
    std::vector<std::vector<int>> send_counts;
    // send_offsets[src][dst]: 从src rank发送到dst rank的数据在发送缓冲区中的偏移
    std::vector<std::vector<size_t>> send_offsets;
    // recv_offsets[dst][src]: 从src rank接收到的数据在接收缓冲区中的偏移
    std::vector<std::vector<size_t>> recv_offsets;
    // recv_totals[dst]: 每个rank需要接收的总元素数
    std::vector<size_t> recv_totals;
};

class All2AllBuffer {
public:
    All2AllBuffer(int rank, int num_ranks);
    ~All2AllBuffer();
    
    // 检查是否可用
    bool is_available() const { return available_; }
    
    // 获取本地设备ID
    int get_local_device_id() const;
    
    // 获取本地IPC handle（用于共享内存，如果需要）
    pybind11::bytearray get_local_ipc_handle() const;
    
    // 同步（与torch.distributed集成）
    void sync(const std::vector<int>& device_ids,
              const std::vector<std::optional<pybind11::bytearray>>& ipc_handles);
    
    // 获取通信流
    torch::Stream get_comm_stream() const;
    
    // 执行all2all通信（不规则数据传输）
    std::tuple<torch::Tensor, double, bool>
    all2all(const torch::Tensor& send_data,
            const All2AllPlan& plan,
            int warmup_iters = 5,
            int measure_iters = 50,
            bool async_finish = false);
    
    // 从发送计数构建通信计划
    static All2AllPlan build_plan_from_send_counts(
        const std::vector<std::vector<int>>& send_counts);
    
    // 清理资源
    void destroy();
    
    // 获取rank和num_ranks
    int get_rank() const { return rank_; }
    int get_num_ranks() const { return num_ranks_; }

private:
    int rank_;
    int num_ranks_;
    bool available_;
    bool destroyed_;
    int device_id_;
    
    // NCCL通信器
    ncclComm_t* comms_;
    
    // CUDA流
    cudaStream_t comm_stream_;
    
    // 设备列表
    std::vector<int> devices_;
    
    void init_nccl();
    void cleanup_nccl();
};

}  // namespace customized_p2p

