from .algorithm import Algorithm
import torch
from torch_scatter import segment_csr

class PR(Algorithm):
    def __init__(self, Graph, alpha=0.85, maxIter=100) -> None:
        super().__init__(Graph)
        self.alpha = alpha
        self.maxIter = maxIter
    

    def initData(self):
        # print('device: ', self.device())
        # print('numVertices: ', self.graph.numVertices)
        self.vertexData = torch.ones(self.graph.numVertices, dtype=torch.float32, device=self.device())
        self.coeff = 1 / self.graph.outDegrees()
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
        # aggData = self.vertexData * self.coeff
        groupData = torch.index_select(aggData, 0, subgraph.columns)
        groupID = subgraph.row_ptr

        groupID = groupID.to(dtype=torch.int64)

        aggRes = segment_csr(groupData, groupID, reduce='sum')

        return aggRes
    
    def update(self, aggRes):

        aggRes = aggRes * self.alpha + (1 - self.alpha)
        self.vertexData = aggRes
        # print('iteration: ', self.iteration)
        self.iteration += 1
        print('iteration: ', self.iteration)

    def Prepare(self):
        # self.initData()
        vertices = self.vertexSelect()
        neighbors = self.neighborSelect(vertices)
        subgraph = self.reconstruct(vertices, neighbors)

        return subgraph
    

    def Compute(self, subgraph):
        aggData = self.vertexData * self.coeff
        aggRes = self.aggregate(subgraph, aggData)
        self.update(aggRes)

    def isConverged(self):
        return self.iteration >= self.maxIter