"""
CSRGraph defination
"""
import sys
sys.path.append('/root/Project/TCRGraph/')

# from Graph import Graph
from src.graph.Graph import Graph
import torch
import os
import numpy as np

class CSRGraph(Graph):
    def __init__(self, row_ptr, columns, weights=None, vertices=None) -> None:
        super().__init__()

        self.row_ptr = row_ptr
        self.columns = columns
        self.Outdegrees = torch.diff(row_ptr)

        self.numEdges = self.columns.size(0)
        self.numVertices = self.Outdegrees.size(0)

        if weights is not None:
            self.weights = weights
        else:
            self.weights = torch.ones(self.numEdges) # default weight is 1

        if vertices is not None:
            self.vertices = vertices
        else:
            self.vertices = torch.arange(self.numVertices)
            
    def numVertices(self):
        return self.numVertices

    def numEdges(self):
        return self.numEdges
    
    def outDegrees(self):
        return self.Outdegrees
    
    def vertices(self):
        return self.vertices
    
    def to(self, *args, **kwargs):
        self.row_ptr = self.row_ptr.to(*args, **kwargs)
        self.columns = self.columns.to(*args, **kwargs)
        # self.weights = self.weights.to(*args, **kwargs)
        self.vertices = self.vertices.to(*args, **kwargs)
        self.Outdegrees = self.Outdegrees.to(*args, **kwargs)
        self.weights = self.weights.to(*args, **kwargs)
        
    def pin_memory(self):
        # only cpu tensor can be pinned
        assert self.row_ptr.device.type == 'cpu'
        self.row_ptr = self.row_ptr.pin_memory()
        self.columns = self.columns.pin_memory()
        self.Outdegrees = self.Outdegrees.pin_memory()    

    def device(self):
        return self.row_ptr.device

    @staticmethod
    def readGraphBinary(path):
        """
        read graph from binary file
        """
        vlistPath = os.path.join(path, 'csr_vlist.bin')
        elistPath = os.path.join(path, 'csr_elist.bin')

        row_ptr = torch.from_numpy(np.fromfile(vlistPath, dtype=np.int32))
        columns = torch.from_numpy(np.fromfile(elistPath, dtype=np.int32))

        return CSRGraph(row_ptr, columns)