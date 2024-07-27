import logging.config
import sys
sys.path.append('/root/Project/TCRGraph/')

from src.framework.Context.basecontext import BaseContext
from src.framework.Algorithms.hits import HITS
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
    parser.add_argument('-i', '--iter', type=int, default=10)
    parser.add_argument('-d', '--device', type=str, default='cuda')

    args = parser.parse_args()

    path = args.graph
    maxIter = args.iter
    device = args.device

    start = time.time()
    graph = CSRGraph.readGraphBinary(path)
    end = time.time()
    logging.info(f'load graph time: {end - start}')

    graph.to(device)

    hits = HITS(graph, maxIter=maxIter)
    context = BaseContext(graph, hits)


    start = time.time()
    res = context.run()
    end = time.time()

    logging.info(f'HITS time: {end - start}  one iteration time: {(end - start) / maxIter}')
    logging.info(f'HITS result: {torch.sum(res[0]), torch.sum(res[1])}')

