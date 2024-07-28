import sys
sys.path.append('/root/Project/TCRGraph/')
from .algorithm import Algorithm
from ..Operators.operators import multi_arange
from src.graph.CSRGraph import CSRGraph

import torch
from torch_scatter import segment_csr
from torch_scatter import scatter
import logging

class SSSP(Algorithm):
    def __init__(self, Graph, source=0) -> None:
        super().__init__(Graph)
        self.source = source
        self.INF = 1000000

    def initData(self):        
        self.vertexData = torch.ones(self.graph.numVertices, dtype=torch.float32, device=self.device()) * self.INF
        self.vertexData[self.source] = 0

        self.actMask = torch.zeros(self.graph.numVertices, dtype=torch.bool, device=self.device())
        self.actMask[self.source] = 1

        self.modeThreshold = self.graph.numEdges // 20
        self.iteration = 0
    
    def vertexSelect(self):
        # add computation mode change

        # the num of edges need to be processed
        numegdestoprocess = torch.sum(self.graph.outDegrees()[self.actMask])

        if numegdestoprocess < self.modeThreshold:
            logging.info('switch to push mode')
            selectedVertices = torch.masked_select(self.graph.vertices, self.actMask)

        else:
            selectedVertices = self.graph.vertices
            logging.info('switch to pull mode')
        # selectedVertices = torch.masked_select(self.graph.vertices, self.actMask)
        return selectedVertices
    
    def neighborSelect(self, vertices=None):
        # pull mode
        logging.debug(f'step into neighborSelect function')
        if(len(vertices) == len(self.graph.vertices)):
            return self.graph.columns, self.graph.weights
        
        # push mode
        starts = torch.index_select(self.graph.row_ptr, 0, vertices)
        ends = torch.index_select(self.graph.row_ptr, 0, vertices + 1)
        selectedNeighborsIndex = multi_arange(starts, ends)
        selectedWeightes = torch.index_select(self.graph.weights, 0, selectedNeighborsIndex)
        selectedNeighbors = torch.index_select(self.graph.columns, 0, selectedNeighborsIndex)

        return selectedNeighbors, selectedWeightes
    
    def reconstruct(self, vertices=None, neighbors=None, weights=None):
        logging.debug(f'step into reconstruct function')
        if len(vertices) == len(self.graph.vertices):
            subgraph = self.graph
        else:
            row_ptr = torch.cumsum(self.graph.outDegrees()[vertices], 0)
            row_ptr = torch.cat([torch.tensor([0], device=self.device()), row_ptr], 0)
            columns = neighbors
            subgraph = CSRGraph(row_ptr, columns, weights=weights, vertices=vertices)

        return subgraph
    
    def aggregate(self, subgraph, aggData):
        """
        aggData: |aggData| = |subgraph.vertices| the value of cossponding vertices send to its neighbors
        """
        logging.debug(f'step into aggregate function')

        if len(subgraph.vertices) == len(self.graph.vertices): # pull mode
            groupID = self.graph.row_ptr
            groupID = groupID.to(dtype=torch.int64)
            groupData = torch.index_select(aggData, 0, subgraph.columns)
            groupData += subgraph.weights
            aggRes = segment_csr(groupData, groupID, reduce='min')

        else: # push mode
            groupData = torch.index_select(aggData, 0, subgraph.vertices).repeat_interleave(subgraph.outDegrees())
            groupData += subgraph.weights
            groupID = subgraph.columns
            groupID = groupID.to(dtype=torch.int64)
            aggRes = scatter(groupData, groupID, dim_size=self.graph.numVertices, reduce='min')
            aggRes = torch.where(aggRes == 0, torch.tensor(self.INF, device=self.device(), dtype=torch.float32), aggRes)

        return aggRes
    
    def update(self, aggRes):
        
        self.actMask = aggRes < self.vertexData
        self.vertexData = torch.where(self.actMask, aggRes, self.vertexData)
        self.iteration += 1
        
        logging.info(f'iteration: { self.iteration }')

    def Prepare(self):
        # self.initData()
        vertices = self.vertexSelect()
        neighbors, weights = self.neighborSelect(vertices)
        subgraph = self.reconstruct(vertices, neighbors, weights)

        return subgraph
    

    def Compute(self, subgraph):
        aggData = self.vertexData + 1
        aggRes = self.aggregate(subgraph, aggData)
        self.update(aggRes)

    def isConverged(self):
        return torch.any(self.actMask) == False