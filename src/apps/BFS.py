import logging.config
import sys
sys.path.append('/root/Project/TCRGraph/')
sys.path.append('/home/easyai/SIGMOD/TGraph/')
sys.path.append('/data/coding/TCRGraph/')

from src.framework.Context.basecontext import BaseContext
from src.framework.Algorithms.bfs import BFS
from src.graph.Graph import Graph
from src.graph.CSRGraph import CSRGraph
from src.framework.Operators.timer import Timer

import torch
import time
import argparse
import logging
import os
logging.basicConfig(level=logging.INFO)

def bfs(row_ptr, columns, optimized):
    timer = Timer(device='gpu')

    timer.start()
    bfs = BFS(row_ptr, columns, optimized=optimized)
    eplased_time = timer.end()
    context = BaseContext(graph, bfs)
    res = context.run()
    
    unreachMask = res == bfs.INF
    unreachverticesNum = torch.sum(unreachMask)
    logging.info(f'unreachedverticesNum: {unreachverticesNum}, reachedverticesNum: {graph.numVertices - unreachverticesNum}, eplased time: {eplased_time}')
    return res

if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    parser = argparse.ArgumentParser(description='BFS')

    parser.add_argument('-g', '--graph', type=str)
    parser.add_argument('-s', '--source', type=int, default=0)
    parser.add_argument('-d', '--device', type=str, default='cuda')
    parser.add_argument('-o', '--optimized', action='store_true')
    args = parser.parse_args()

    path = args.graph
    source = args.source
    device = args.device

    start = time.time()
    graph = CSRGraph.readGraphBinary(path)
    end = time.time()
    logging.info(f'load graph time: {end - start}')

    graph.to(device)

    row_ptr = graph.row_ptr
    print(row_ptr)
    columns = graph.columns
    print(columns)
    
    res = bfs(row_ptr, columns, args.optimized)

    # scripted_function = torch.jit.script(bfs) 
    # onnx_file_path = "bfsInFramework.onnx"
    # dummy_input1, dummy_input2 = graph, source

    # torch.onnx.export(scripted_function,
    #                 (dummy_input1, dummy_input2),
    #                 onnx_file_path,
    #                 opset_version=16,
    #                 input_names=['input1', 'input2'],
    #                 output_names=['output1'],
    #                 dynamic_axes={
    #                     'input1': {0: 'batch_size'},
    #                     'input2': {0: 'batch_size'},
    #                     'output1': {0: 'batch_size'}
    #                 })
    
    # bfs = BFS(graph, source=source)
    # context = BaseContext(graph, bfs)


    # start = time.time()
    # res = context.run()
    # end = time.time()

    # unreachMask = res == bfs.INF
    # unreachverticesNum = torch.sum(unreachMask)


    # logging.info(f'bfs computation time: {end - start}, unreachverticesNum: {unreachverticesNum}, reachverticesNum: {graph.numVertices - unreachverticesNum}')
    # logging.info(f'bfs result: {res[:40]}')

