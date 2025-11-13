import sys
sys.path.append('/data/coding/TCRGraph/')
from extension import opt_segment_min_reduce, opt_segment_sum_reduce
from src.framework.Operators.operators import aggregate_warpper
import torch
import torch.distributed as dist
from torch_scatter import segment_csr

import numpy as np
import os
import time

import mpi4py
from mpi4py import MPI

def readGraphBinary(path):
    vlistPath = os.path.join(path, 'csr_vlist.bin')
    elistPath = os.path.join(path, 'csr_elist.bin')

    row_ptr = torch.from_numpy(np.fromfile(vlistPath, dtype=np.int32))
    columns = torch.from_numpy(np.fromfile(elistPath, dtype=np.int32))
    return row_ptr, columns

def pr_single_test(path):
    row_ptr, columns = readGraphBinary(path)
    groupID = row_ptr.to('cuda')
    neighbors = columns.to('cuda')
    aggData = torch.ones(len(groupID) - 1, dtype=torch.int32, device='cuda') + 10
    
    for _ in range(10):
        aggRes, t = aggregate_warpper(groupID, neighbors, aggData)
        print(f"Opt Time taken: {t} seconds")

    for _ in range(10):
        t1 = time.time()
        data = torch.index_select(aggData, 0, neighbors)
        aggRes = segment_csr(data, groupID.to(torch.int64), reduce='sum')
        aggRes = aggRes * 0.85 + 10
        torch.cuda.synchronize()
        t2 = time.time()
        print(f"Normal Time taken: {t2 - t1} seconds")

def pr_multi_test(path):
    pass


def nccl_test(path):
    pass

def nccl_test(rank, world_size, tensor_len=1000000):
    """
    NCCL allreduce communication benchmark.
    Args:
        path: not used, just for API compatibility.
        world_size (int): number of participating ranks.
        tensor_len (int): length of the tensor to allreduce.
    Usage:
        mpirun -n 2 python pr.py fake_path
        or launch via torchrun/torch.distributed.launch etc.
    """
    import os

    # Rank/WorldSize via Distributed Env
    # if "RANK" in os.environ:
    #     rank = int(os.environ["RANK"])
    # elif "SLURM_PROCID" in os.environ:
    #     # For slurm based jobs
    #     rank = int(os.environ["SLURM_PROCID"])
    # else:
    #     rank = 0

    # if "WORLD_SIZE" in os.environ:
    #     world_size = int(os.environ["WORLD_SIZE"])

    if 'MASTER_ADDR' not in os.environ:
        os.environ['MASTER_ADDR'] = '127.0.0.1'
    if 'MASTER_PORT' not in os.environ:
        os.environ['MASTER_PORT'] = '12760'

    device = f"cuda:{rank % torch.cuda.device_count()}"
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)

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

def setup():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()

    return rank, world_size

def main(tensor_len):
    rank, ws = setup()
    nccl_test(rank, ws, tensor_len)

if __name__ == '__main__':
    # import sys
    # path = sys.argv[1]
    # pr_single_test(path)
    tensor_len = 10000000
    main(tensor_len)
