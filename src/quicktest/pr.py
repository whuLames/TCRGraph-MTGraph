import sys
sys.path.append('/root/Project/MTGraph/')
from extension import opt_segment_min_reduce, opt_segment_sum_reduce
from src.framework.Operators.operators import aggregate_warpper
import torch
import torch.distributed as dist
from torch_scatter import segment_csr

import numpy as np
import os
import time

from partition_test import DSP
from torch.cuda.nccl import nccl
# import mpi4py
# from mpi4py import MPI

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


def read_data(path, is_weighted=False, is_long=False):
    path_v = path + "csr_vlist.bin"
    path_e = path + "csr_elist.bin"

    row_ptr = None
    columns = None
    weights = None

    if is_long:
        row_ptr = np.fromfile(path_v, dtype=np.int64)
    else:
        row_ptr = np.fromfile(path_v, dtype=np.int32)

    columns = np.fromfile(path_e, dtype=np.int32)

    if is_weighted:
        weights = np.fromfile(path_e, dtype=np.float32)

    row_ptr = torch.from_numpy(row_ptr)
    columns = torch.from_numpy(columns)
    if is_weighted:
        weights = torch.from_numpy(weights)

    if is_weighted:
        return row_ptr, columns, weights

    return row_ptr, columns

def get_partition(row_ptr, columns, partition_num: int):

    row_ptr = row_ptr.to(torch.long)
    degrees = torch.diff(row_ptr)
    degrees = degrees.to(torch.long)
    degrees_ptr = row_ptr[1:] - row_ptr[:-1]
    mask = degrees_ptr == degrees
    
    degrees_sum = torch.cumsum(degrees, dim=0, dtype=torch.int64)
    all_sum = degrees_sum[-1]

    partition_size = all_sum // partition_num
    target_sizes = [i * partition_size for i in range(1, partition_num)]
    target_sizes = torch.tensor(target_sizes, dtype=torch.int64)
    indexs = torch.searchsorted(degrees_sum, target_sizes)
    vertex_begin_idx = [0]
    
    for i in range(partition_num - 1):
        vertex_begin_idx.append(indexs[i] + 1)

    vertex_begin_idx.append(len(degrees))
    vertex_begin_idx = torch.tensor(vertex_begin_idx, dtype=torch.int64)

    parts_row_ptr = []
    parts_columns = []

    for i in range(partition_num):
        part_degrees = degrees[vertex_begin_idx[i]:vertex_begin_idx[i + 1]]
        part_row_ptr = torch.cumsum(part_degrees, dim=0)
        part_row_ptr = torch.cat([torch.tensor([0], dtype=torch.int64), part_row_ptr])
        
        col_begin = row_ptr[vertex_begin_idx[i]]
        col_end = row_ptr[vertex_begin_idx[i + 1]]
        part_columns = columns[col_begin : col_end]
        

        part_row_ptr = part_row_ptr.to(torch.int32)
        part_columns = part_columns.to(torch.int32)
        parts_row_ptr.append(part_row_ptr)
        parts_columns.append(part_columns)
    
    return parts_row_ptr, parts_columns, vertex_begin_idx

def pr_simulate(path, n):
    """
    暂时不考虑deads nodes
    """
    row_ptr, columns = read_data(path, is_long=False)
    # print("Graph Read Done")

    # parts_row_ptr, parts_columns, vertex_begin_idx = get_partition(row_ptr, columns, n)
    _, parts_row_ptr, parts_columns = DSP(row_ptr, columns, n)
    # print("Graph Partition Done")

    vNum = len(row_ptr) - 1
    eNum = len(columns)
    # print(f"vNum: {vNum} eNum: {eNum}")

    vertex_data = torch.ones(vNum, dtype=torch.float32, device='cuda')
    degrees = torch.diff(row_ptr)
    degrees = degrees.to('cuda')
    # warm up 
    for _ in range(3):
        aggData = vertex_data / degrees
        aggRes = torch.zeros(vNum, dtype=torch.float32, device='cuda')

        for i in range(len(parts_row_ptr)):
            # aggRes += aggregate_warpper(parts_row_ptr[i], columns[i], aggData)
            part_row_ptr = parts_row_ptr[i].to('cuda')
            part_columns = parts_columns[i].to('cuda')
            aggregate_warpper(part_row_ptr, part_columns, aggData)
            # print(i)
        vertex_data = aggRes * 0.85 + 0.15 * vNum
    
    min_time = 10000000
    for i in range(len(parts_row_ptr)):
        part_row_ptr = parts_row_ptr[i].cuda()
        part_columns = parts_columns[i].cuda()
        all_waste = 0
        torch.cuda.synchronize()
        t1 = time.time()

        for _ in range(10):
            _, waste = aggregate_warpper(part_row_ptr, part_columns, vertex_data)
            all_waste += waste
        torch.cuda.synchronize()
        t2 = time.time()
        real_time = t2 - t1 - all_waste
        if(real_time * 100 < min_time) :
            min_time = real_time * 100
        # print(f"subgraph {i} all time: {real_time}, average iteration time: {real_time / 10}")

    print(f"min time in part {n} is {min_time}")

def convert(path):
    data = np.fromfile(path, dtype=np.int64)
    # convert from int64 to int32
    data = data.astype(np.int32)
    data.tofile(path)
    print(f"Convert done: {path}")

if __name__ == '__main__':
    import sys
    path = sys.argv[1]
    n = int(sys.argv[2])

    # pr_single_test(path)
    # tensor_len = 10000000
    # main(tensor_len)
    # pr_single_test(path)

    pr_simulate(path, 2)
    pr_simulate(path, 3)
    pr_simulate(path, 4)
    pr_simulate(path, 5)
    pr_simulate(path, 6)
    pr_simulate(path, 7)
    pr_simulate(path, 8)