import numpy
import torch
from extension import opt_segment_min_reduce, opt_segment_sum_reduce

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


def multi_vertices_select_neighbors_index(stars, end):
    pass

def get_balancedMap(rowPtr, vertexNumEachThread):
    """
    get the balanced map for the threads
    """
    device = rowPtr.device
    degrees = torch.diff(rowPtr)

    thread_num_each_node = torch.floor((degrees - 1) / vertexNumEachThread).to(torch.int32) + 1
    thread_total_num = torch.sum(thread_num_each_node).item()

    thread_map = torch.repeat_interleave(torch.arange(len(degrees), dtype=torch.int32, device=device), thread_num_each_node, dim=0)
    thread_ptr = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), torch.cumsum(thread_num_each_node, dtype=torch.int32, dim=0)), 0)

    thread_start = torch.repeat_interleave(thread_ptr[:-1], thread_num_each_node, dim=0).to(torch.int32)

    return thread_total_num, thread_map, thread_start

def aggregate_warpper(groupID, neighbors, aggData):
    """
    aggregate_warpper is the python function warpper for the optimized aggregated implementation,
    and we use aggData rather than groupData as Input for kernel fusion(groupData can be obtained from aggData by `index_select` operator).
    """
    vertexNumEachThread = 16 # can be adjusted
    import time
    torch.cuda.synchronize()
    t1 = time.time()
    numThread, threadMap, threadStart = get_balancedMap(groupID, vertexNumEachThread)
    torch.cuda.synchronize()
    t2 = time.time()
    print(f"get_balancedMap Time taken: {t2 - t1} seconds")
    
    # print("numThread:", numThread)
    # print("threadMap:", threadMap)
    # print("threadStart:", threadStart
    torch.cuda.synchronize()
    t1 = time.time()
    if aggData.dtype == torch.float32:
        aggRes = opt_segment_sum_reduce(groupID, neighbors, aggData, threadMap, threadStart, numThread, vertexNumEachThread)
    elif aggData.dtype == torch.int32:
        aggRes = opt_segment_min_reduce(groupID, neighbors, aggData, threadMap, threadStart, numThread, vertexNumEachThread)
    else:
        raise ValueError(f"Unsupported data type: {aggData.dtype}")
    torch.cuda.synchronize()
    t2 = time.time()
    
    return aggRes, t2 - t1

