import logging.config
import sys
sys.path.append('/root/Project/TCRGraph/')

from src.framework.Context.basecontext import BaseContext
from src.framework.Algorithms.bfs import BFS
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

    bfs = BFS(graph, source=source)
    context = BaseContext(graph, bfs)


    start = time.time()
    res = context.run()
    end = time.time()

    unreachMask = res == bfs.INF
    unreachverticesNum = torch.sum(unreachMask)


    logging.info(f'bfs computation time: {end - start}, unreachverticesNum: {unreachverticesNum}, reachverticesNum: {graph.numVertices - unreachverticesNum}')
    logging.info(f'bfs result: {res[:40]}')

