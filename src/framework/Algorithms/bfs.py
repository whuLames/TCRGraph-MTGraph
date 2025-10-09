import sys
sys.path.append('/root/Project/TCRGraph/')
from .algorithm import Algorithm
from ..Operators.operators import multi_arange
from src.graph.CSRGraph import CSRGraph

import torch
from torch_scatter import segment_csr
from torch_scatter import scatter
import logging

class BFS(Algorithm):
    def __init__(self, row_ptr, columns, source=0) -> None:
        # super().__init__(Graph)
        self.row_ptr = row_ptr
        self.columns = columns
        self.degrees = self.row_ptr[1:] - self.row_ptr[:-1]
        self.source = source
        self.INF = 10000
        self.device = 'cuda:0'
        self.vertices = torch.arange(len(self.row_ptr) - 1, dtype=torch.int64, device=self.device)

        self.vertexData = torch.ones(len(self.row_ptr) - 1, dtype=torch.float32, device=self.device) * self.INF
        self.vertexData[self.source] = 0


        self.actMask = torch.zeros(len(self.row_ptr) - 1, dtype=torch.bool, device=self.device)
        self.actMask[self.source] = 1
        # self.graph = Graph
    def initData(self):        
        print('INF', self.INF)
        self.vertexData = torch.ones(len(self.row_ptr) - 1, dtype=torch.float32, device=self.device) * self.INF
        self.vertexData[self.source] = 0

        self.actMask = torch.zeros(len(self.row_ptr) - 1, dtype=torch.bool, device=self.device)
        self.actMask[self.source] = 1

        self.modeThreshold = len(self.columns) // 20
        self.iteration = 0

        # used for compile
        self.index = torch.arange(len(self.row_ptr) - 1, dtype=torch.int64, device=self.device).repeat_interleave(self.degrees)
   
    def vertexSelect(self):
        # add computation mode change

        # the num of edges need to be processed
        # numegdestoprocess = torch.sum(self.graph.outDegrees()[self.actMask])
        numegdestoprocess = torch.sum(self.degrees[self.actMask])
        if numegdestoprocess < self.modeThreshold:
            logging.info('switch to push mode')
            selectedVertices = torch.masked_select(self.vertices, self.actMask)

        else:
            selectedVertices = self.vertices
            logging.info('switch to pull mode')
        # selectedVertices = torch.masked_select(self.graph.vertices, self.actMask)
        return selectedVertices
    
    def neighborSelect(self, vertices=None):
        # pull mode
        if len(vertices) == len(self.row_ptr) - 1:
            return self.columns
        
        # push mode
        starts = torch.index_select(self.row_ptr, 0, vertices)
        ends = torch.index_select(self.row_ptr, 0, vertices + 1)
        selectedNeighborsIndex = multi_arange(starts, ends)
        selectedNeighbors = torch.index_select(self.columns, 0, selectedNeighborsIndex)

        return selectedNeighbors
    
    def reconstruct(self, vertices=None, neighbors=None):

        if len(vertices) == len(self.row_ptr) - 1:
            subgraph = CSRGraph(self.row_ptr, self.columns)
        else:
            row_ptr = torch.cumsum(self.degrees[vertices], 0)
            row_ptr = torch.cat([torch.tensor([0], device=self.device), row_ptr], 0)
            columns = neighbors
            subgraph = CSRGraph(row_ptr, columns, vertices=vertices)

        return subgraph
    
    def aggregate(self, subgraph, aggData):
        """
        aggData: |aggData| = |subgraph.vertices| the value of cossponding vertices send to its neighbors
        """
        
        if len(subgraph.vertices) == len(self.row_ptr) - 1: # pull mode
            groupID = self.row_ptr
            groupID = groupID.to(dtype=torch.int64)
            neighbors = self.columns
            if self.optimized:
                from src.framework.Operators.operators import aggregate_warpper
                aggRes = aggregate_warpper(groupID, neighbors, aggData)
            else :
                groupData = torch.index_select(aggData, 0, neighbors)
                aggRes = segment_csr(groupData, groupID, reduce='min')
                
            # groupData = torch.index_select(aggData, 0, self.columns)
            # # aggRes = segment_csr(groupData, groupID, reduce='min')

            # # scatter_reduce is used for compilation
            # aggRes = self.vertexData.scatter_reduce(0, self.index, groupData, reduce='amin')
        else: # push mode
            groupData = torch.index_select(aggData, 0, subgraph.vertices).repeat_interleave(subgraph.outDegrees())
            groupID = subgraph.columns
            groupID = groupID.to(dtype=torch.int64)
            aggRes = scatter(groupData, groupID, dim_size=len(self.row_ptr) - 1, reduce='min')
            aggRes = torch.where(aggRes == 0, torch.tensor(self.INF, device=self.device, dtype=torch.float32), aggRes)

        return aggRes
    
    def update(self, aggRes):
        
        self.actMask = aggRes < self.vertexData
        self.vertexData = torch.where(self.actMask, aggRes, self.vertexData)
        self.iteration += 1
        
        logging.info(f'iteration: { self.iteration }')

    def Prepare(self):
        # self.initData()
        vertices = self.vertexSelect()
        neighbors = self.neighborSelect(vertices)
        subgraph = self.reconstruct(vertices, neighbors)

        return subgraph
    

    def Compute(self, subgraph):
        aggData = self.vertexData + 1
        aggRes = self.aggregate(subgraph, aggData)
        self.update(aggRes)

    def isConverged(self):
        return torch.any(self.actMask) == False