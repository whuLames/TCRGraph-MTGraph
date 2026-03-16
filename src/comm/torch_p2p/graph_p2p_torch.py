"""
MTGraph Graph P2P Communication with torch.distributed
基于 DeepEP 的设计模式，封装 GPU 间自定义通信功能
"""

import os
import torch
import torch.distributed as dist
from typing import Optional, Tuple, List
import numpy as np

# noinspection PyUnresolvedReferences
import mtgraph_p2p_cpp


class GraphP2PBuffer:
    """
    图 P2P 通信缓冲区，与 torch.distributed 兼容
    
    该类的设计参考了 DeepEP 的实现模式：
    - 使用 torch.distributed.ProcessGroup 管理进程组
    - 使用 torch::Tensor 作为输入输出
    - 使用 CUDA streams 进行异步通信
    """
    
    def __init__(self,
                 group: Optional[dist.ProcessGroup] = None,
                 explicitly_destroy: bool = False):
        """
        初始化通信缓冲区
        
        Arguments:
            group: torch.distributed.ProcessGroup，如果为 None 则使用默认进程组
            explicitly_destroy: 如果为 True，需要显式调用 destroy() 来释放资源
        """
        if group is None:
            if not dist.is_initialized():
                raise ValueError("torch.distributed 未初始化，请提供 ProcessGroup 或先初始化 dist")
            group = dist.group.WORLD
        
        self.group = group
        # 兼容不同的 ProcessGroup 接口
        try:
            self.rank = group.rank()
        except:
            self.rank = dist.get_rank(group)
        try:
            self.group_size = group.size()
        except:
            self.group_size = dist.get_world_size(group)
        self.explicitly_destroy = explicitly_destroy
        
        # 初始化 C++ 运行时
        self.runtime = mtgraph_p2p_cpp.GraphP2PBuffer(self.rank, self.group_size)
        
        # 同步设备 ID
        local_device_id = self.runtime.get_local_device_id()
        device_ids = self._all_gather_object(local_device_id)
        
        # 同步 IPC handles（如果需要）
        local_ipc_handle = self.runtime.get_local_ipc_handle()
        ipc_handles = self._all_gather_object(local_ipc_handle)
        
        # 同步 C++ 运行时
        self.runtime.sync(device_ids, ipc_handles)
        assert self.runtime.is_available()
    
    def _all_gather_object(self, obj):
        """使用 torch.distributed 进行 all_gather"""
        object_list = [None] * self.group_size
        dist.all_gather_object(object_list, obj, group=self.group)
        return object_list
    
    def destroy(self):
        """销毁 C++ 运行时并释放资源"""
        if not self.explicitly_destroy:
            raise RuntimeError("explicitly_destroy 标志未设置，不能调用 destroy()")
        self.runtime.destroy()
        self.runtime = None
    
    def get_comm_stream(self) -> torch.cuda.Stream:
        """获取通信流"""
        ts = self.runtime.get_comm_stream()
        return torch.cuda.Stream(stream_id=ts.stream_id, 
                                device_index=ts.device_index, 
                                device_type=ts.device_type)
    
    def build_plan_from_graph(self, graph_path: str) -> 'CommPlan':
        """
        从图文件构建通信计划
        
        Arguments:
            graph_path: 图文件路径（包含 csr_vlist.bin 和 csr_elist.bin）
        
        Returns:
            CommPlan: 通信计划对象
        """
        return self.runtime.build_plan_from_graph(graph_path)
    
    def communicate(self,
                   send_data: torch.Tensor,
                   plan: 'CommPlan',
                   warmup_iters: int = 5,
                   measure_iters: int = 50,
                   async_finish: bool = False) -> Tuple[torch.Tensor, float, bool]:
        """
        执行 P2P 通信
        
        Arguments:
            send_data: 要发送的数据，形状为 [num_elements]，dtype 为 torch.float32
            plan: 通信计划（由 build_plan_from_graph 生成）
            warmup_iters: 预热迭代次数
            measure_iters: 测量迭代次数
            async_finish: 如果为 True，不等待通信完成（异步模式）
        
        Returns:
            recv_data: 接收到的数据
            bandwidth_gbps: 通信带宽（GB/s）
            success: 是否成功
        """
        if not send_data.is_cuda():
            raise ValueError("send_data 必须在 GPU 上")
        if send_data.dtype != torch.float32:
            raise ValueError("当前仅支持 float32 类型")
        
        recv_data, bandwidth_gbps, success = self.runtime.communicate(
            send_data,
            plan,
            warmup_iters,
            measure_iters,
            async_finish
        )
        
        return recv_data, bandwidth_gbps, success
    
    def __del__(self):
        """析构函数"""
        if hasattr(self, 'runtime') and self.runtime is not None:
            if not self.explicitly_destroy:
                # 在析构函数中自动清理（可能不安全，建议使用 explicitly_destroy=True）
                try:
                    self.runtime.destroy()
                except:
                    pass


# 为了向后兼容，导出 CommPlan 类型
CommPlan = mtgraph_p2p_cpp.CommPlan

