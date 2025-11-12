import sys
sys.path.append('/data/coding/TCRGraph/')
from extension import opt_segment_min_reduce, opt_segment_sum_reduce
from src.framework.Operators.operators import aggregate_warpper
import torch
from torch_scatter import segment_csr

import numpy as np
import os

import time

def readGraphBinary(path):
    vlistPath = os.path.join(path, 'csr_vlist.bin')
    elistPath = os.path.join(path, 'csr_elist.bin')

    row_ptr = torch.from_numpy(np.fromfile(vlistPath, dtype=np.int32))
    columns = torch.from_numpy(np.fromfile(elistPath, dtype=np.int32))
    return row_ptr, columns

def pr_test(path):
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
        torch.cuda.synchronize()
        t2 = time.time()
        print(f"Normal Time taken: {t2 - t1} seconds")

if __name__ == '__main__':
    import sys
    path = sys.argv[1]
    pr_test(path)

