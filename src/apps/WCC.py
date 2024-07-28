import logging.config
import sys
sys.path.append('/root/Project/TCRGraph/')

from src.framework.Context.basecontext import BaseContext
from src.framework.Algorithms.wcc import WCC

from src.graph.Graph import Graph
from src.graph.CSRGraph import CSRGraph

import torch
import time
import argparse
import logging
import os
logging.basicConfig(level=logging.INFO)

if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    parser = argparse.ArgumentParser(description='Weakly Connected Components')

    parser.add_argument('-g', '--graph', type=str)
    parser.add_argument('-d', '--device', type=str, default='cuda')

    args = parser.parse_args()

    path = args.graph
    device = args.device

    start = time.time()
    graph = CSRGraph.readGraphBinary(path)
    end = time.time()
    logging.info(f'load graph time: {end - start}')

    graph.to(device)

    wcc = WCC(graph)
    context = BaseContext(graph, wcc)


    start = time.time()
    res = context.run()
    end = time.time()

    uniqueValues = torch.unique(res)
    ccNum = len(uniqueValues)
    
    logging.info(f'wcc computation time: {end - start}, ccNum: {ccNum}')

