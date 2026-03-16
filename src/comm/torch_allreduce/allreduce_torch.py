import torch
import torch.distributed as dist
import time
import os
import argparse

def nccl_test(tensor_len=1000000):
    """
    NCCL allreduce communication benchmark.
    Args:
        tensor_len (int): length of the tensor to allreduce.
    Usage:
        torchrun --nproc_per_node=2 allreduce_torch.py --len 1000000
    """
    # 从环境变量获取 LOCAL_RANK 来选择 GPU 设备 (torchrun 会自动设置)
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(device)
    
    # 使用 env:// 初始化，会自动从环境变量读取配置
    dist.init_process_group(backend="nccl")
    
    # 初始化后从 dist 获取 rank 和 world_size
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    torch.cuda.synchronize()
    tensor = torch.ones(tensor_len, device=device)

    # Warm up
    for _ in range(3):
        dist.all_reduce(tensor)
        torch.cuda.synchronize()
    
    torch.cuda.synchronize()
    t1 = time.time()
    for _ in range(10):
        dist.all_reduce(tensor)
        torch.cuda.synchronize()
    t2 = time.time()

    if rank == 0:
        print(f"[NCCL][AllReduce] World_size: {world_size}, Tensor length: {tensor_len}, Time per allreduce: {(t2-t1)/10:.6f} s")

    dist.destroy_process_group()

def main(tensor_len):
    nccl_test(tensor_len)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NCCL AllReduce 性能测试")
    parser.add_argument("--len", type=int, default=1000000, help="Tensor 长度（元素个数）")
    args = parser.parse_args()
    main(args.len)