"""
Test for the optimized tensor operator
"""
import torch
from operators import aggregate_warpper
from torch_scatter import segment_csr

import sys
import os
import numpy as np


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
    aggRes_opt = aggregate_warpper(groupID, neighbors, aggData)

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
    groupData = torch.index_select(aggData, 0, neighbors)
    aggRes_torch = segment_csr(groupData, groupID.to(torch.int64), reduce='sum')

    # optimized computation
    aggRes_opt = aggregate_warpper(groupID, neighbors, aggData)

    ans_mask = torch.isclose(aggRes_torch, aggRes_opt, rtol=1e-4, atol=1e-6)
    ans_sum = torch.sum(ans_mask)
    print(f"(Sum Reduce) All elements: {len(aggRes_torch)} correct elements: {ans_sum}")
    if len(aggRes_opt) == ans_sum:
        print("Sum Reduce Test pass !!")
    
if __name__ == '__main__':
    path = sys.argv[1]
    vlistPath = os.path.join(path, 'csr_vlist.bin')
    elistPath = os.path.join(path, 'csr_elist.bin')

    row_ptr = torch.from_numpy(np.fromfile(vlistPath, dtype=np.int32))
    columns = torch.from_numpy(np.fromfile(elistPath, dtype=np.int32))

    groupID = row_ptr.to('cuda')
    neighbors = columns.to('cuda')
    aggData = torch.ones(len(groupID) - 1, dtype=torch.int32, device='cuda') + 10
    
    # aggData = torch.ones(3, dtype=torch.int32, device='cuda') * 10
    # groupID = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device='cuda')
    # neighbors = torch.tensor([1, 2, 0, 2, 0, 1], dtype=torch.int32, device='cuda')
    segment_reduce_test(groupID, neighbors, aggData)