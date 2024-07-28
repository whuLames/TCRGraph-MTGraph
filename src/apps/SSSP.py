import logging.config
import sys
sys.path.append('/root/Project/TCRGraph/')

from src.framework.Context.basecontext import BaseContext
from src.framework.Algorithms.sssp import SSSP
from src.graph.Graph import Graph
from src.graph.CSRGraph import CSRGraph

import torch
import time
import argparse
import logging
import os
logging.basicConfig(level=logging.DEBUG)

if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    parser = argparse.ArgumentParser(description='HITS')

    parser.add_argument('-g', '--graph', type=str)
    parser.add_argument('-s', '--source', type=int, default=0)
    parser.add_argument('-d', '--device', type=str, default='cuda')

    args = parser.parse_args()

    path = args.graph
    source = args.source
    device = args.device

    start = time.time()
    graph = CSRGraph.readGraphBinary(path)
    end = time.time()
    logging.info(f'load graph time: {end - start}')

    graph.to(device)

    sssp = SSSP(graph, source=source)
    context = BaseContext(graph, sssp)


    start = time.time()
    res = context.run()
    end = time.time()

    unreachMask = res == sssp.INF
    unreachverticesNum = torch.sum(unreachMask)


    logging.info(f'sssp computation time: {end - start}, unreachverticesNum: {unreachverticesNum}, reachverticesNum: {graph.numVertices - unreachverticesNum}')
    logging.info(f'sssp result: {res[:40]}')

