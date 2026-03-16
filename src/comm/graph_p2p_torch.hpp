#pragma once

#include <torch/types.h>
#include <pybind11/pybind11.h>
#include <vector>
#include <string>
#include <memory>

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
    
    // 从图文件构建通信计划
    CommPlan build_plan_from_graph(const std::string& graph_path);
    
    // 执行 P2P 通信（使用 torch::Tensor）
    std::tuple<torch::Tensor, double, bool> 
    communicate(const torch::Tensor& send_data,
                const CommPlan& plan,
                int warmup_iters = 5,
                int measure_iters = 50);
    
    // 获取 rank 和 num_ranks
    int get_rank() const { return rank_; }
    int get_num_ranks() const { return num_ranks_; }
    
    // 清理资源
    void destroy();

private:
    int rank_;
    int num_ranks_;
    bool destroyed_;
    
    // NCCL 通信器
    void* nccl_comms_;  // ncclComm_t comms[16]
    
    // CUDA 流
    std::vector<cudaStream_t> streams_;
    
    // 设备列表
    std::vector<int> devices_;
    
    void init_nccl();
    void cleanup_nccl();
};

}  // namespace mtgraph

