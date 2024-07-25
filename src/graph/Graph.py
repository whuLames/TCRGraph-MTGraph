"""
Defination for Graph in TGraph
"""
import abc
import torch


class Graph(abc.ABC):
    def __init__(self) -> None:
        super().__init__() 
    
    
    @property
    @abc.abstractmethod
    def numVertices(self):
        pass

    
    @property
    @abc.abstractmethod
    def numEdges(self):
        pass

    
    @property
    @abc.abstractmethod
    def outDegrees(self):
        pass
    
    
    @property
    @abc.abstractmethod
    def vertices(self):
        pass
    
    @property
    @abc.abstractmethod
    def device(self):
        pass


    @abc.abstractmethod
    def to(self, *args, **kwargs):
        pass

    @abc.abstractmethod
    def pin_memory(self):
        pass

    # @abc.abstractmethod
    # def readGraphBinary(self, path):
    #     """
    #     path: The path of the input binary graph folder
    #     ./vlist.bin
    #     ./elist.bin
    #     """
    #     pass

    # @abc.abstractmethod
    # def readGraphEL(self, path):
    #     """
    #     path: The path of input edgelist graph file
    #     """
    #     pass
    
