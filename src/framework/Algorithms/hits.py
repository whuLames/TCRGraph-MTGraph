from .algorithm import Algorithm
import torch
from torch_scatter import segment_csr
import logging

class HITS(Algorithm):
    def __init__(self, Graph, maxIter=100) -> None:
        super().__init__(Graph)
        self.maxIter = maxIter
    

    def initData(self):
        # [0:] is auth, [1:] is hub
        self.vertexData = torch.ones((2, self.graph.numVertices), dtype=torch.float32, device=self.device())

        self.actMask = torch.ones(self.graph.numVertices, dtype=torch.bool, device=self.device())
        self.iteration = 0
    
    def vertexSelect(self):
        selectedVertices = torch.masked_select(self.graph.vertices, self.actMask)

        return selectedVertices
    
    def neighborSelect(self, vertices=None):
        selectedNeighbors = self.graph.columns
        return selectedNeighbors
    
    def reconstruct(self, vertices=None, neighbors=None):
        subgraph = self.graph
        return subgraph
    
    def aggregate(self, subgraph, aggData):
        """
        aggData: |aggData| = |subgraph.vertices| the value of cossponding vertices send to its neighbors
        """
        groupID = subgraph.row_ptr
        groupID = groupID.to(dtype=torch.int64)
        aggRes = torch.zeros_like(aggData)

        # auth computation
        groupData = torch.index_select(aggData[1], 0, subgraph.columns)
        aggRes[0] = segment_csr(groupData, groupID, reduce='sum')
        
        groupData = torch.index_select(aggData[0], 0, subgraph.columns)
        aggRes[1] = segment_csr(groupData, groupID, reduce='sum')

        return aggRes
    
    def update(self, aggRes):
        # 1-norm
        auth_sum = torch.sum(aggRes[0])
        hub_sum = torch.sum(aggRes[1])
        # print('auth_sum: ', auth_sum, ' hub_sum: ', hub_sum)
        self.vertexData[0] = aggRes[0] / auth_sum
        self.vertexData[1] = aggRes[1] / hub_sum
        
        logging.info('iteration: ', self.iteration)
        self.iteration += 1

    def Prepare(self):
        # self.initData()
        vertices = self.vertexSelect()
        neighbors = self.neighborSelect(vertices)
        subgraph = self.reconstruct(vertices, neighbors)

        return subgraph
    

    def Compute(self, subgraph):
        # do auth first, then hub
        aggData = self.vertexData
        aggRes = self.aggregate(subgraph, aggData)
        self.update(aggRes)

    def isConverged(self):
        return self.iteration >= self.maxIter