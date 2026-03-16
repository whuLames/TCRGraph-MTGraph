"""
Test for the optimized tensor operator
"""
import torch
from operators import aggregate_warpper
from torch_scatter import segment_csr

import sys
import os
import numpy as np
import time


def segment_reduce_test(groupID, neighbors, aggData):
    """
    Only for pull computation
    groupID: The compressed group id, |groupID| = |V|
    neighbors: The neighbors set, |neighbors| = |E|
    aggData: The vertex data. |aggData| = |V|
    """
    # Test for min reduce
    # torch computation
    groupData = torch.index_select(aggData, 0, neighbors)
    aggRes_torch = segment_csr(groupData, groupID.to(torch.int64), reduce='min')

    # optimized computation
    aggRes_opt, opt_time = aggregate_warpper(groupID, neighbors, aggData)
    print(f"Optimized time: {opt_time * 1000} ms")

    ans_mask = aggRes_torch == aggRes_opt
    ans_sum = torch.sum(ans_mask)
    # print('aggRes_torch: ', aggRes_torch[0:10])
    # print('aggRes_opt:', aggRes_opt[0:10])
    print(f"All elements: {len(aggRes_torch)} correct elements: {ans_sum}")
    if len(aggRes_opt) == ans_sum:
        print("Min Reduce Test pass !!")
    
    # Test for sum reduce
    # 以大小在0-1之间的随机float32数据作为aggData
    aggData = torch.rand(len(groupID) - 1, dtype=torch.float32, device=groupID.device)
    
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    groupData = torch.index_select(aggData, 0, neighbors)
    aggRes_torch = segment_csr(groupData, groupID.to(torch.int64), reduce='sum')
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    print(f"Torch time: {(t2 - t1) * 1000} ms")

    # optimized computation
    aggRes_opt, opt_time = aggregate_warpper(groupID, neighbors, aggData)

    ans_mask = torch.isclose(aggRes_torch, aggRes_opt, rtol=1e-4, atol=1e-6)
    ans_sum = torch.sum(ans_mask)
    print(f"(Sum Reduce) All elements: {len(aggRes_torch)} correct elements: {ans_sum}")
    if len(aggRes_opt) == ans_sum:
        print("Sum Reduce Test pass !!")
    print(f"Optimized time: {opt_time * 1000} ms")
    
if __name__ == '__main__':
    path = sys.argv[1]
    vlistPath = os.path.join(path, 'csr_vlist.bin')
    elistPath = os.path.join(path, 'csr_elist.bin')

    row_ptr = torch.from_numpy(np.fromfile(vlistPath, dtype=np.int32))
    columns = torch.from_numpy(np.fromfile(elistPath, dtype=np.int32))

    # 图统计信息：节点数、边数、度分布
    num_nodes = len(row_ptr) - 1
    num_edges = len(columns)
    degrees = row_ptr[1:] - row_ptr[:-1]  # 每个节点的出度

    print("=" * 50)
    print("图统计信息")
    print("=" * 50)
    print(f"节点数目 (num_nodes): {num_nodes}")
    print(f"边数目 (num_edges):   {num_edges}")
    print(f"平均度 (avg degree):  {num_edges / max(num_nodes, 1):.4f}")
    print("-" * 50)
    print("节点度分布 (degree distribution):")
    print(f"  最小度 (min):  {degrees.min().item()}")
    print(f"  最大度 (max):  {degrees.max().item()}")
    print(f"  平均度 (mean): {degrees.float().mean().item():.4f}")
    print(f"  中位数 (median): {degrees.float().median().item():.0f}")
    # 度分布直方图（统计各度数的节点数量）
    deg_min, deg_max = degrees.min().item(), degrees.max().item()
    hist = torch.bincount(degrees, minlength=max(deg_max + 1, 1))
    print(f"  度值范围: [{deg_min}, {deg_max}]")
    # 只打印有节点的度值
    nonzero_deg = (hist > 0).nonzero(as_tuple=True)[0]
    print("  度数 -> 节点数 (前 20 个非零桶):")
    for i, d in enumerate(nonzero_deg[:20]):
        print(f"    degree {d.item():6d} : {hist[d].item():8d} 个节点")
    if len(nonzero_deg) > 20:
        print(f"    ... 共 {len(nonzero_deg)} 种不同的度值")
    print("=" * 50)

    groupID = row_ptr.to('cuda')
    neighbors = columns.to('cuda')
    aggData = torch.ones(len(groupID) - 1, dtype=torch.int32, device='cuda') + 10
    
    # aggData = torch.ones(3, dtype=torch.int32, device='cuda') * 10
    # groupID = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device='cuda')
    # neighbors = torch.tensor([1, 2, 0, 2, 0, 1], dtype=torch.int32, device='cuda')


    segment_reduce_test(groupID, neighbors, aggData)