#pragma once

#include <torch/types.h>
#include <pybind11/pybind11.h>
#include <vector>
#include <string>
#include <memory>
#include <cuda_runtime.h>
#include <nccl.h>

namespace mtgraph {

struct CommPlan {
    std::vector<std::vector<int>> send_counts;      // [src][dst] 要发送的元素个数
    std::vector<std::vector<size_t>> send_offsets;  // [src][dst] 源缓冲区偏移
    std::vector<std::vector<size_t>> recv_offsets;  // [dst][src] 目标缓冲区偏移
    std::vector<size_t> recv_totals;                // 每个 rank 需要接收的总元素数
};

class GraphP2PBuffer {
public:
    GraphP2PBuffer(int rank, int num_ranks);
    ~GraphP2PBuffer();
    
    // 检查是否可用
    bool is_available() const { return available_; }
    
    // 获取本地设备 ID
    int get_local_device_id() const;
    
    // 获取本地 IPC handle
    pybind11::bytearray get_local_ipc_handle() const;
    
    // 同步（与 torch.distributed 集成）
    void sync(const std::vector<int>& device_ids,
              const std::vector<std::optional<pybind11::bytearray>>& ipc_handles);
    
    // 获取通信流
    torch::Stream get_comm_stream() const;
    
    // 从图文件构建通信计划
    CommPlan build_plan_from_graph(const std::string& graph_path);
    
    // 执行 P2P 通信（使用 torch::Tensor）
    std::tuple<torch::Tensor, double, bool> 
    communicate(const torch::Tensor& send_data,
                const CommPlan& plan,
                int warmup_iters = 5,
                int measure_iters = 50,
                bool async_finish = false);
    
    // 清理资源
    void destroy();
    
    // 获取 rank 和 num_ranks
    int get_rank() const { return rank_; }
    int get_num_ranks() const { return num_ranks_; }

private:
    int rank_;
    int num_ranks_;
    bool available_;
    bool destroyed_;
    int device_id_;
    
    // NCCL 通信器
    ncclComm_t* comms_;  // 最多支持 16 个 ranks
    
    // CUDA 流
    cudaStream_t comm_stream_;
    
    // 设备列表
    std::vector<int> devices_;
    
    // IPC handles（用于共享内存，如果需要）
    struct IPCHandle {
        cudaIpcMemHandle_t handle;
    };
    IPCHandle* ipc_handles_;
    void** buffer_ptrs_;  // 共享内存缓冲区指针
    
    void init_nccl();
    void cleanup_nccl();
    void init_ipc();
    void cleanup_ipc();
};

}  // namespace mtgraph

