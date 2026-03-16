"""
Graph Partition Test:
Aim to find a better way to balance the computation cost across different Rank(GPUs)

1. Edge-Balanced Partition

2. Distribution-Similarity Partition
"""
import torch
from torch_scatter import segment_csr
from help import multi_arange, readGraphBinary, EBP
import sys
import time

def get_degree_characteristic(sub_degrees):
    """
    Acquire some metrics reflect the degree distribution
    """
    max_degrees = torch.max(sub_degrees)
    min_degrees = torch.min(sub_degrees)
    std_degrees = torch.std(sub_degrees.float())
    sum_degrees = torch.sum(sub_degrees)
    return max_degrees, min_degrees, std_degrees, sum_degrees
    
def DSP(row_ptr, columns, n):
    """
    Get the distribution similarity subgraph

    Input:
    The Graph: indicated by row_ptr and columns
    The partition number: n

    Output:
    The subgraphs: The output partitioned subgraphs
    """

    degrees = torch.diff(row_ptr)
    max_v = len(row_ptr) - 2 # The max vertex ID
    sorted_degrees, sorted_index = torch.sort(degrees)

    partitioned_vertices = [] 
    
    for i in range(n):
        sub_vertices_index = torch.arange(i, max_v, n)
        partitioned_vertices.append(sorted_index[sub_vertices_index])
    
    parts_row_ptr = []
    parts_columns = []

    for i in range(n):
        part_vertices = partitioned_vertices[i]
        part_degrees = degrees[part_vertices]
        part_row_ptr = torch.cumsum(part_degrees, dim=0)
        part_row_ptr = torch.cat([torch.tensor([0], dtype=torch.int64), part_row_ptr])

        part_starts = row_ptr[part_vertices]
        part_ends = row_ptr[part_vertices + 1]

        part_columns_index = multi_arange(part_starts, part_ends)
        part_columns = columns[part_columns_index]

        part_row_ptr = part_row_ptr.to(torch.int32)
        part_columns = part_columns.to(torch.int32)
        
        parts_row_ptr.append(part_row_ptr)
        parts_columns.append(part_columns)
    
    return partitioned_vertices, parts_row_ptr, parts_columns

    # how to measure the degree distribution for the given subgraph(graph)

def DSP_Eval(path, n):
    row_ptr, columns = readGraphBinary(path)
    vertex_data = torch.rand((len(row_ptr) - 1,), dtype=torch.float64, device='cuda')
    parts_vertices, parts_row_ptr, parts_columns = DSP(row_ptr, columns, n)

    print("--------------------------------")
    print("DSP Test")

    for i in range(len(parts_vertices)):
        max_d, min_d, std_d, sum_d = get_degree_characteristic(torch.diff(parts_row_ptr[i]))
        print(f"subgraph {i} max_d: {max_d} min_d: {min_d} std_d: {std_d} sum_d: {sum_d}")

        part_row_ptr = parts_row_ptr[i]
        part_columns = parts_columns[i]
        
        row_ptr_cuda = part_row_ptr.to(torch.int64).cuda()
        columns_cuda = part_columns.cuda()
        aggData = vertex_data[columns_cuda]
        aggRes = segment_csr(aggData, row_ptr_cuda) # warm up
        print("--------------------------------")
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(10):
            aggRes, op_time = segment_csr(aggData, row_ptr_cuda)
        torch.cuda.synchronize()
        t2 = time.time()
        print(f"subgraph {i} average_time: {(t2-t1) * 1000 / 10}")
        print("--------------------------------")

def EBP_Eval(path, n):
    row_ptr, columns = readGraphBinary(path)
    parts_row_ptr, parts_columns, vertex_begin_idx = EBP(row_ptr, columns, n)

    vertex_data = torch.rand((len(row_ptr) - 1,), dtype=torch.float64, device='cuda')

    print("--------------------------------")
    print("EBP Test")
    for i in range(n):
        max_d, min_d, std_d, sum_d = get_degree_characteristic(torch.diff(parts_row_ptr[i]))
        print(f"subgraph {i} max_d: {max_d} min_d: {min_d} std_d: {std_d} sum_d: {sum_d}")
        
        part_row_ptr = parts_row_ptr[i]
        part_columns = parts_columns[i]
        
        row_ptr_cuda = part_row_ptr.to(torch.int64).cuda()
        columns_cuda = part_columns.cuda()
        aggData = vertex_data[columns_cuda]
        aggRes = segment_csr(aggData, row_ptr_cuda) # warm up

        torch.cuda.synchronize()
        t1 = time.time()
        
        for _ in range(10):
            aggRes = segment_csr(aggData, row_ptr_cuda)
        torch.cuda.synchronize()
        t2 = time.time()
        print(f"subgraph {i} average_time: {(t2-t1) * 1000 / 10}")
        print("--------------------------------")
if __name__ == '__main__':
    path = sys.argv[1]
    n = int(sys.argv[2])

    DSP_Eval(path, n)
    EBP_Eval(path, n)
