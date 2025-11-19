import torch
import os
import numpy as np

def readGraphBinary(path):
    vlistPath = os.path.join(path, 'csr_vlist.bin')
    elistPath = os.path.join(path, 'csr_elist.bin')

    row_ptr = torch.from_numpy(np.fromfile(vlistPath, dtype=np.int32))
    columns = torch.from_numpy(np.fromfile(elistPath, dtype=np.int32))
    return row_ptr, columns

def EBP(row_ptr, columns, partition_num: int):
    """
    Edge Balanced Partition
    """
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

def multi_arange(starts, ends):
    """
    merge multiple ranges which represents the neighbors belonging to the same vertices into one tensor efficiently
    """
    device = starts.device
    sizes = ends - starts
    begin_idx = sizes.cumsum(0)
    ptr = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), begin_idx])
    begin_idx = ptr[:-1]
    result = torch.arange(ptr[-1], device=device) - (begin_idx - starts).repeat_interleave(sizes)
    
    return result