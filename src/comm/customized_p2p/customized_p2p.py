"""
Customized All2All GPU Communication with torch.distributed
基于DeepEP的设计模式，封装GPU间不规则数据传输功能
"""

import os
import torch
import torch.distributed as dist
from typing import Optional, Tuple, List

# noinspection PyUnresolvedReferences
import customized_p2p_all2all_cpp


class All2AllBuffer:
    """
    自定义All2All通信缓冲区，与torch.distributed兼容
    
    该类的设计参考了DeepEP的实现模式：
    - 使用torch.distributed.ProcessGroup管理进程组
    - 使用torch::Tensor作为输入输出
    - 使用CUDA streams进行异步通信
    - 支持任意两个GPU之间的不规则数据传输
    """
    
    def __init__(self,
                 group: Optional[dist.ProcessGroup] = None,
                 explicitly_destroy: bool = False):
        """
        初始化通信缓冲区
        
        Arguments:
            group: torch.distributed.ProcessGroup，如果为None则使用默认进程组
            explicitly_destroy: 如果为True，需要显式调用destroy()来释放资源
        """
        if group is None:
            if not dist.is_initialized():
                raise ValueError("torch.distributed未初始化，请提供ProcessGroup或先初始化dist")
            group = dist.group.WORLD
        
        self.group = group
        # 兼容不同的ProcessGroup接口
        try:
            self.rank = group.rank()
        except:
            self.rank = dist.get_rank(group)
        try:
            self.group_size = group.size()
        except:
            self.group_size = dist.get_world_size(group)
        self.explicitly_destroy = explicitly_destroy
        
        # 初始化C++运行时
        self.runtime = customized_p2p_all2all_cpp.All2AllBuffer(self.rank, self.group_size)
        
        # 同步设备ID
        local_device_id = self.runtime.get_local_device_id()
        device_ids = self._all_gather_object(local_device_id)
        
        # 同步IPC handles（如果需要）
        local_ipc_handle = self.runtime.get_local_ipc_handle()
        ipc_handles = self._all_gather_object(local_ipc_handle)
        
        # 同步C++运行时
        self.runtime.sync(device_ids, ipc_handles)
        assert self.runtime.is_available()
    
    def _all_gather_object(self, obj):
        """使用torch.distributed进行all_gather"""
        object_list = [None] * self.group_size
        dist.all_gather_object(object_list, obj, group=self.group)
        return object_list
    
    def destroy(self):
        """销毁C++运行时并释放资源"""
        if not self.explicitly_destroy:
            raise RuntimeError("explicitly_destroy标志未设置，不能调用destroy()")
        self.runtime.destroy()
        self.runtime = None
    
    def get_comm_stream(self) -> torch.cuda.Stream:
        """获取通信流"""
        ts = self.runtime.get_comm_stream()
        return torch.cuda.Stream(stream_id=ts.stream_id, 
                                device_index=ts.device_index, 
                                device_type=ts.device_type)
    
    @staticmethod
    def build_plan_from_send_counts(send_counts: List[List[int]]) -> 'All2AllPlan':
        """
        从发送计数构建通信计划
        
        Arguments:
            send_counts: send_counts[src][dst]表示从src rank发送到dst rank的元素个数
        
        Returns:
            All2AllPlan: 通信计划对象
        """
        return customized_p2p_all2all_cpp.All2AllBuffer.build_plan_from_send_counts(send_counts)
    
    def all2all(self,
                send_data: torch.Tensor,
                plan: 'All2AllPlan',
                warmup_iters: int = 5,
                measure_iters: int = 50,
                async_finish: bool = False) -> Tuple[torch.Tensor, float, bool]:
        """
        执行All2All通信（不规则数据传输）
        
        Arguments:
            send_data: 要发送的数据，形状为[num_elements]，dtype为torch.float32
            plan: 通信计划（由build_plan_from_send_counts生成）
            warmup_iters: 预热迭代次数
            measure_iters: 测量迭代次数
            async_finish: 如果为True，不等待通信完成（异步模式）
        
        Returns:
            recv_data: 接收到的数据
            bandwidth_gbps: 通信带宽（GB/s）
            success: 是否成功
        """
        if not send_data.is_cuda():
            raise ValueError("send_data必须在GPU上")
        if send_data.dtype != torch.float32:
            raise ValueError("当前仅支持float32类型")
        
        recv_data, bandwidth_gbps, success = self.runtime.all2all(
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
                # 在析构函数中自动清理（可能不安全，建议使用explicitly_destroy=True）
                try:
                    self.runtime.destroy()
                except:
                    pass


# 为了向后兼容，导出All2AllPlan类型
All2AllPlan = customized_p2p_all2all_cpp.All2AllPlan

