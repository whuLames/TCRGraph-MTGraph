"""
Graph Partition Test:
Aim to find a better way to balance the computation cost across different Rank(GPUs)

1. Edge-Balanced Partition

2. Distribution-Similarity Partition
"""
import torch
from torch_scatter import segment_csr

def get_degree_characteristic(sub_degrees):
    """
    Acquire some metrics reflect the degree distribution
    """
    max_degrees = torch.max(sub_degrees)
    min_degrees = torch.min(sub_degrees)
    std_degrees = torch.std(sub_degrees.float())
    return max_degrees, min_degrees, std_degrees
    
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
    
    # how to measure the degree distribution for the given subgraph(graph)
