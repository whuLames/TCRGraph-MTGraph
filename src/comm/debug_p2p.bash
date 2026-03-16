#!/bin/bash
# diagnose_nccl.sh

# 1. 检查GPU
echo "=== Checking GPU Status ==="
nvidia-smi
echo ""

# 2. 检查P2P访问
echo "=== Checking P2P Access ==="
python -c "
import torch
for i in range(torch.cuda.device_count()):
    for j in range(torch.cuda.device_count()):
        if i != j:
            can = torch.cuda.can_device_access_peer(i, j)
            print(f'GPU {i} -> GPU {j}: {can}')
"
echo ""

# 3. 运行简单测试
echo "=== Running Simple Test ==="
python -c "
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import os

def test(rank):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500'
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = '2'
    os.environ['NCCL_DEBUG'] = 'INFO'
    
    dist.init_process_group('nccl', rank=rank, world_size=2)
    torch.cuda.set_device(rank)
    
    tensor = torch.ones(10, device='cuda')
    
    if rank == 0:
        dist.send(tensor, dst=1)
        print('Rank 0: Test passed')
    else:
        dist.recv(tensor, src=0)
        print('Rank 1: Test passed')
    
    dist.destroy_process_group()

if __name__ == '__main__':
    mp.spawn(test, nprocs=2, join=True)
"