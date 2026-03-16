"""
示例：使用 MTGraph Graph P2P Communication with torch.distributed

这个示例展示了如何使用封装后的图 P2P 通信功能，与 torch.distributed 兼容。
"""

import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from graph_p2p_torch import GraphP2PBuffer


def worker(rank: int, world_size: int, args: argparse.Namespace):
    """单个 rank 的工作函数"""
    print(f"[rank {rank}] 启动进程，准备初始化进程组...", flush=True)
    
    # 初始化进程组
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{args.port}",
        world_size=world_size,
        rank=rank,
    )
    
    if world_size < 2:
        if rank == 0:
            print("需要至少 2 个 rank 才能进行 P2P 通信")
        return
    
    # 设置当前 GPU
    device_index = rank
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    
    if rank == 0:
        print(f"[rank {rank}] world_size={world_size}, graph_path={args.graph_path}", flush=True)
    
    # 创建 GraphP2PBuffer
    group = dist.group.WORLD
    buffer = GraphP2PBuffer(group=group, explicitly_destroy=True)
    
    # 构建通信计划
    if rank == 0:
        print(f"[rank {rank}] 开始构建通信计划...", flush=True)
    plan = buffer.build_plan_from_graph(args.graph_path)
    
    if rank == 0:
        print(f"[rank {rank}] 通信计划构建完成", flush=True)
        print(f"[rank {rank}] rank {rank} 需要发送 {sum(plan.send_counts[rank])} 个元素", flush=True)
        print(f"[rank {rank}] rank {rank} 需要接收 {plan.recv_totals[rank]} 个元素", flush=True)
    
    # 准备发送数据
    send_size = sum(plan.send_counts[rank])
    if send_size > 0:
        send_data = torch.empty(send_size, device=device, dtype=torch.float32)
        # 填充数据：rank * 1000 + index
        idx = torch.arange(send_size, device=device, dtype=torch.int32)
        send_data.copy_((rank * 1000.0 + (idx % 1000).float()))
    else:
        send_data = torch.empty(0, device=device, dtype=torch.float32)
    
    # 同步
    torch.cuda.synchronize(device)
    dist.barrier()
    
    if rank == 0:
        print("[rank 0] 开始执行通信...", flush=True)
    
    # 执行通信
    recv_data, bandwidth_gbps, success = buffer.communicate(
        send_data,
        plan,
        warmup_iters=args.warmup_iters,
        measure_iters=args.measure_iters
    )
    
    if rank == 0:
        status = "成功" if success else "失败"
        print(
            f"图 P2P (nranks={world_size}) {status}, "
            f"平均带宽={bandwidth_gbps:.2f} GB/s"
        )
    
    # 清理
    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        description="图 P2P 通信示例，使用 torch.distributed"
    )
    parser.add_argument(
        "--graph_path",
        type=str,
        help="图文件路径（包含 csr_vlist.bin 和 csr_elist.bin）"
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=5,
        help="预热迭代次数"
    )
    parser.add_argument(
        "--measure-iters",
        type=int,
        default=50,
        help="测量迭代次数"
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=None,
        help="进程数 / GPU 数，默认为当前可见 GPU 数"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=29500,
        help="进程组初始化使用的 TCP 端口（单机）"
    )
    args = parser.parse_args()
    
    if args.world_size is None:
        world_size = torch.cuda.device_count()
    else:
        world_size = args.world_size
    
    if world_size < 2:
        print("需要至少 2 个 GPU 才能进行 P2P 通信")
        return
    
    # 启动多进程
    mp.spawn(
        worker,
        args=(world_size, args),
        nprocs=world_size,
        join=True,
    )


if __name__ == "__main__":
    main()

