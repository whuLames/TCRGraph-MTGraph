import torch

def readGraphBinary(path):
        """
        read graph from binary file
        """
        vlistPath = os.path.join(path, 'csr_vlist.bin')
        elistPath = os.path.join(path, 'csr_elist.bin')

        row_ptr = torch.from_numpy(np.fromfile(vlistPath, dtype=np.int32))
        columns = torch.from_numpy(np.fromfile(elistPath, dtype=np.int32))

        return row_ptr, columns

def partition(row_ptr, columns, partition_num):
    """
    Partition the graph.
    The resulted subgraphs have the same vertex set, 
    but have different neighbors for the same vertex
    """
    degrees = 