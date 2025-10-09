"""
implementation for basic graph algorithms
"""
import torch
import numpy as np
import abc
import sys
sys.path.append('/root/Project/TCRGraph/')

from src.graph.Graph import Graph   

class Algorithm(abc.ABC):
    def __init__(self, Graph: Graph, optimized: bool=False) -> None:
        super().__init__()
        self.graph = Graph
        self.device = self.graph.device
        # self.initData()
        
        self.vertexData = None
        self.actMask = None

        self.optimized = optimized # whether use the optimized aggregation kernel
    @abc.abstractmethod
    def initData(self):
        """
        初始化计算数据
        """
        pass

    @abc.abstractmethod
    def vertexSelect(self):
        """
        选择指定节点
        """
        pass

    @abc.abstractmethod
    def neighborSelect(self):
        """
        选择指定节点邻居
        """
        pass

    @abc.abstractmethod
    def reconstruct(self):
        """
        选择指定边
        """
        pass
    
    @abc.abstractmethod
    def update(self):
        """
        更新数据
        """
        pass

    @abc.abstractmethod
    def aggregate(self, subgraph, aggData):
        """
        聚合数据

        Args:
            subgraph: the extracted subgraph
            aggData:  the data to be aggregated, with the same length as G.vertices
        """
        pass

    @abc.abstractmethod
    def Prepare(self):
        """
        tensorized the subgraph for computation
        """
        pass
    
    @abc.abstractmethod
    def Compute(self, subgraph):
        """
        do computation on the extracted subgrapj
        """
        pass

    @abc.abstractmethod
    def isConverged(self):
        """
        判断是否收敛
        """
        pass