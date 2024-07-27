import torch
import sys
sys.path.append('/root/Project/TCRGraph/')

from src.framework.Algorithms.algorithm import Algorithm
# from ..Algorithms.algorithm import Algorithm

class BaseContext:
    def __init__(self, graph, algorithm: Algorithm) -> None:
        self.graph = graph
        self.algorithm = algorithm
        self.device = graph.device

    def run(self):
        # do Compute
        self.algorithm.initData()
        while not self.algorithm.isConverged():
            # print('do iteration {}'.format(self.algorithm.iteration))
            subgraph = self.algorithm.Prepare()
            self.algorithm.Compute(subgraph)

        return self.algorithm.vertexData