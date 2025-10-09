"""
dynamicContext:
The optimized strategy which supports the dynamic switch between the 'push' and 'pull' mode for better performance
"""
# import torch
# import sys
# sys.path.append('/data/coding/TCRGraph/')

# from src.framework.Algorithms.algorithm import Algorithm
# from src.graph.Graph import Graph

# class DynamicContext:
#     def __init__(self, graph: Graph, algorithm: Algorithm, threshold=0.7) -> None:
#         self.graph = graph
#         self.algorithm = algorithm
#         self.device = graph.device
#         self.threshold = threshold
    
#     def reset_threshold(self, new_threshold: float):
#         self.threshold = new_threshold

#     def run(self):
#         self.algorithm.initData()
#         threshold_num_edges = self.graph.numEdges * self.threshold

#         while not self.algorithm.isConverged():
            
