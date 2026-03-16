import argparse
import math
import os
import time
from typing import List

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def build_plan(world_size: int, elems_per_rank: int, seed: int) -> torch.Tensor:
    """
    生成与 C++ 版本一致的随机发送矩阵 send_counts[src][dst]，类型为 int32。
    每一行的和为 elems_per_rank，且 send_counts[src][src] == 0。
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    send_counts = torch.zeros((world_size, world_size), dtype=torch.int32)

    for src in range(world_size):
        peers: List[int] = [dst for dst in range(world_size) if dst != src]

        # 随机权重（对应 C++ 的 uniform_real_distribution<double>(0.1, 1.0)）
        weights = 0.9 * torch.rand(len(peers), generator=g) + 0.1  # [0.1, 1.0)
        wsum = float(weights.sum().item())

        assigned = 0
        for i, dst in enumerate(peers):
            cnt = int((weights[i].item() / wsum) * float(elems_per_rank))
            send_counts[src, dst] = cnt
            assigned += cnt

        # 剩余元素随机补齐（对应 C++ 的 uniform_int_distribution）
        remain = elems_per_rank - assigned
        if remain > 0:
            for _ in range(remain):
                idx = int(torch.randint(low=0, high=len(peers), size=(1,), generator=g).item())
                dst = peers[idx]
                send_counts[src, dst] += 1

    return send_counts


def compute_offsets_and_totals(send_counts: torch.Tensor):
    """
    根据 send_counts 计算：
      - send_offsets[src][dst]
      - recv_offsets[dst][src]
      - recv_totals[rank]
    都在 CPU 上以 Python list 形式存储，便于后续索引。
    """
    world_size = send_counts.size(0)
    send_offsets: List[List[int]] = [[0] * world_size for _ in range(world_size)]
    recv_offsets: List[List[int]] = [[0] * world_size for _ in range(world_size)]
    recv_totals: List[int] = [0] * world_size

    # send_offsets
    for src in range(world_size):
        off = 0
        for dst in range(world_size):
            send_offsets[src][dst] = off
            off += int(send_counts[src, dst].item())

    # recv_offsets + recv_totals
    for dst in range(world_size):
        off = 0
        for src in range(world_size):
            recv_offsets[dst][src] = off
            off += int(send_counts[src, dst].item())
        recv_totals[dst] = off

    return send_offsets, recv_offsets, recv_totals


def worker(rank: int, world_size: int, args: argparse.Namespace):
    """
    单个 rank 的工作函数，由 mp.spawn 启动。
    """
    print(f"[rank {rank}] 启动进程，准备初始化进程组...", flush=True)
    # 使用 TCP init_method 手动构建进程组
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

    if args.N <= 0:
        if rank == 0:
            print("元素个数 N 必须为正数")
        return

    if args.N > (1 << 31) - 1:
        if rank == 0:
            print("N 太大，需满足 NCCL count fits in int")
        return

    if rank == 0:
        print(f"[rank {rank}] world_size={world_size}, N={args.N}, "
              f"warmup_iters={args.warmup_iters}, measure_iters={args.measure_iters}, "
              f"seed={args.seed}", flush=True)

    # 设置当前 GPU
    # 单机多卡场景下，默认 rank 与 device 一一对应
    device_index = rank
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)

    # rank0 生成全局 send_counts，并广播到所有 rank
    if rank == 0:
        print(f"[rank {rank}] 开始构建随机通信 plan（send_counts）...", flush=True)
        send_counts = build_plan(world_size, args.N, args.seed)
        print(f"[rank {rank}] 随机通信 plan 构建完成，开始广播到其他 rank...", flush=True)
    else:
        send_counts = torch.zeros((world_size, world_size), dtype=torch.int32)

    # 在 GPU 上广播（也可以在 CPU 上 bcast）
    send_counts = send_counts.cuda(device)
    dist.broadcast(send_counts, src=0)
    send_counts = send_counts.cpu()
    print(f"[rank {rank}] 收到并同步 send_counts，开始计算 offsets 和 recv_totals...", flush=True)
    
    # 预先计算 offsets / totals（CPU）
    send_offsets, recv_offsets, recv_totals = compute_offsets_and_totals(send_counts)
    if rank == 0:
        print("[rank 0] offsets 和 recv_totals 计算完成", flush=True)

    # 构造本 rank 的发送、接收缓冲（GPU）
    N = args.N
    send_buf = torch.empty(N, device=device, dtype=torch.float32)
    # 填充为 rank*1000 + (i % 1000)，与 C++ 版本一致
    idx = torch.arange(N, device=device, dtype=torch.int32)
    send_buf.copy_(rank * 1000.0 + (idx % 1000).float())

    recv_total = recv_totals[rank]
    if recv_total > 0:
        recv_buf = torch.empty(recv_total, device=device, dtype=torch.float32)
    else:
        recv_buf = torch.empty(0, device=device, dtype=torch.float32)

    print(f"[rank {rank}] 已分配并初始化发送/接收缓冲：send_N={N}, recv_total={recv_total}", flush=True)

    # 同步一次，保证初始数据已在 GPU 上
    torch.cuda.synchronize(device)
    dist.barrier()
    if rank == 0:
        print("[rank 0] 初始数据同步完成，开始迭代通信测试...", flush=True)

    warmup_iters = args.warmup_iters
    measure_iters = args.measure_iters
    total_iters = warmup_iters + measure_iters
    total_ms_local = 0.0

    for it in range(total_iters):
        # 每轮创建 isend / irecv 请求
        reqs: List[dist.Work] = []

        torch.cuda.synchronize(device)
        dist.barrier()
        t0 = time.perf_counter()

        # 先 post 所有 recv
        for src in range(world_size):
            if src == rank:
                continue
            cnt = int(send_counts[src, rank].item())
            if cnt <= 0:
                continue
            off_recv = recv_offsets[rank][src]
            view = recv_buf[off_recv : off_recv + cnt]
            reqs.append(dist.irecv(tensor=view, src=src, tag=0))

        # 再 post 所有 send
        for dst in range(world_size):
            if dst == rank:
                continue
            cnt = int(send_counts[rank, dst].item())
            if cnt <= 0:
                continue
            off_send = send_offsets[rank][dst]
            view = send_buf[off_send : off_send + cnt]
            reqs.append(dist.isend(tensor=view, dst=dst, tag=0))

        # 等待所有 P2P 完成
        for r in reqs:
            r.wait()

        torch.cuda.synchronize(device)
        dist.barrier()
        t1 = time.perf_counter()

        ms = (t1 - t0) * 1000.0
        if it >= warmup_iters:
            total_ms_local += ms
        if rank == 0 and (it + 1) % max(1, total_iters // 10) == 0:
            print(f"[rank 0] 完成迭代 {it + 1}/{total_iters}, 当前轮耗时={ms:.3f} ms", flush=True)

    avg_ms_local = total_ms_local / float(measure_iters)

    # 在所有 rank 上取 max 作为 step 时间（更稳健）
    avg_ms_tensor = torch.tensor([avg_ms_local], device=device)
    dist.all_reduce(avg_ms_tensor, op=dist.ReduceOp.MAX)
    avg_ms = float(avg_ms_tensor.item())
    if rank == 0:
        print(f"[rank 0] 全局同步完成，统计得到平均耗时={avg_ms:.3f} ms，开始计算带宽并进行结果校验...", flush=True)

    # 计算总字节数（所有 src->dst 之和）
    total_bytes = 0.0
    for src in range(world_size):
        for dst in range(world_size):
            total_bytes += float(int(send_counts[src, dst].item())) * 4.0  # sizeof(float)
    gbps = (total_bytes / 1e9) / (avg_ms / 1e3)

    # 回拷并校验
    if recv_total > 0:
        recv_host = recv_buf.cpu()
    else:
        recv_host = torch.empty(0, dtype=torch.float32)

    ok_local = True
    for src in range(world_size):
        cnt = int(send_counts[src, rank].item())
        if cnt <= 0:
            continue
        off_send = send_offsets[src][0]  # 会在下方累加更新
        # 需要按 dst 遍历来获得每个 src->dst 的段起点；这里重新按照 C++ 逻辑计算
    # 重新计算每个 src 的 off，以免使用错误的 off_send
    for src in range(world_size):
        off_send = 0
        for dst in range(world_size):
            cnt_sd = int(send_counts[src, dst].item())
            if cnt_sd <= 0:
                continue
            if dst == rank:
                # 这一段就是 src->rank 的发送段
                recv_off = recv_offsets[rank][src]
                for k in range(cnt_sd):
                    expected = float(src * 1000 + ((off_send + k) % 1000))
                    got = float(recv_host[recv_off + k].item())
                    if expected != got:
                        ok_local = False
                        # 只打印一次详细信息，避免刷屏
                        print(
                            f"[rank {rank}] 校验失败 src={src} dst={rank} "
                            f"idx={k} exp={expected} got={got}"
                        )
                        break
                if not ok_local:
                    break
            off_send += cnt_sd
        if not ok_local:
            break

    ok_tensor = torch.tensor([1 if ok_local else 0], device=device, dtype=torch.int32)
    dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
    ok_global = int(ok_tensor.item()) == 1

    if rank == 0:
        status = "成功" if ok_global else "失败"
        print(
            f"随机 P2P (nranks={world_size}, N={N}) {status}, "
            f"平均耗时={avg_ms:.3f} ms, 聚合带宽={gbps:.2f} GB/s"
        )
        print("[rank 0] 所有步骤完成，准备清理进程组并退出。", flush=True)

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        description="随机 P2P all2all 子集，使用 torch.distributed(NCCL) 复现 C++ NCCL 示例（手动多进程）"
    )
    parser.add_argument("--N", type=int, default=1 << 18, help="每个 rank 上的数据元素个数")
    parser.add_argument("--warmup-iters", type=int, default=5, help="预热迭代次数")
    parser.add_argument("--measure-iters", type=int, default=50, help="测量迭代次数")
    parser.add_argument("--seed", type=int, default=1234, help="随机种子（用于生成通信计划）")
    parser.add_argument(
        "--world-size",
        type=int,
        default=None,
        help="进程数 / GPU 数，默认为当前可见 GPU 数",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=29500,
        help="进程组初始化使用的 TCP 端口（单机）",
    )
    args = parser.parse_args()

    if args.world_size is None:
        world_size = torch.cuda.device_count()
    else:
        world_size = args.world_size

    if world_size < 2:
        print("需要至少 2 个 GPU 才能进行 P2P 通信")
        return

    # 启动多进程，每个进程对应一个 rank / 一个 GPU
    mp.spawn(
        worker,
        args=(world_size, args),
        nprocs=world_size,
        join=True,
    )


if __name__ == "__main__":
    main()


