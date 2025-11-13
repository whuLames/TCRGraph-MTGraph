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


def bfs_simulate(path):
    pass