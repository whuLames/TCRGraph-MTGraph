import torch
import time
import numpy as np
import sys

def multi_arange(starts, ends):
    """
    merge multiple ranges into one tensor efficiently
    """
    device = starts.device
    sizes = ends - starts
    begin_idx = sizes.cumsum(0)
    ptr = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), begin_idx])
    begin_idx = ptr[:-1]
    result = torch.arange(ptr[-1], device=device) - (begin_idx - starts).repeat_interleave(sizes)
    
    return result

def read_data(path):
    path_vlist = path + 'csr_vlist.bin'
    path_columns = path + 'csr_elist.bin'

    row_ptr = np.fromfile(path_vlist, dtype=np.int32)
    columns = np.fromfile(path_columns, dtype=np.int32)

    row_ptr = torch.from_numpy(row_ptr)
    columns = torch.from_numpy(columns)

    return row_ptr, columns

def getVNum(row_ptr):
    return len(row_ptr) - 1

def getENum(columns):
    return len(columns)

def Init(row_ptr, columns):
    vNum = len(row_ptr) - 1
    eNum = len(columns)
    degrees = row_ptr[1:] - row_ptr[:-1]

    vertexData = torch.zeros(vNum, dtype=torch.int32, device='cuda') + 100
    vertexData[0] = 0

    actMask = torch.zeros(vNum, dtype=torch.bool, device='cuda')
    actMask[0] = True
    
    vertices = torch.arange(vNum, dtype=torch.int64, device='cuda')

    modeThreshold = eNum // 20
    modeThreshold = torch.tensor(modeThreshold, dtype=torch.int32, device='cuda')
    index = torch.repeat_interleave(vertices, degrees)

    return vertexData, actMask, degrees, vertices, modeThreshold, index

def vertexSelect(vertices, degrees, actMask, modeThreshold):
    
    numedgestoprocess = torch.sum(degrees[actMask])

    if numedgestoprocess < modeThreshold:
        selectedVertices = torch.masked_select(vertices, actMask)
    else:
        selectedVertices = vertices
    
    return selectedVertices


def neighborSelect(vertices, row_ptr, columns):
    # push mode
    if len(vertices) == len(row_ptr) - 1:
        return columns
    
    # pull mode
    starts = torch.index_select(row_ptr, 0, vertices)
    ends = torch.index_select(row_ptr, 0, vertices + 1)
    
    selectedNeighborsIndex = multi_arange(starts, ends)
    selectedNeighbors = torch.index_select(columns, 0, selectedNeighborsIndex)

    return selectedNeighbors

def reconstruct(row_ptr, columns, degrees, vertices, selectedVertices, selectedNeighbors):
    if len(vertices) == len(row_ptr) - 1:
        subgraphVNum = torch.tensor([len(row_ptr) - 1], dtype=torch.int64, device='cuda')
        subgraphENum = torch.tensor([len(columns)], dtype=torch.int64, device='cuda')

        subgraph = torch.cat([subgraphVNum, subgraphENum, row_ptr, columns, vertices], 0)
        # return (row_ptr, columns, vertices)

    else:
        rowPtr = torch.cumsum(degrees[vertices], 0)
        rowPtr = torch.cat([torch.tensor([0], dtype=torch.int64, device='cuda'), rowPtr], 0)
        columns = selectedNeighbors

        subgraphVNum  = torch.tensor([len(rowPtr) - 1], dtype=torch.int64, device='cuda')
        subgraphENum = torch.tensor([len(columns)], dtype=torch.int64, device='cuda')
        subgraph = torch.cat([subgraphVNum, subgraphENum, rowPtr, columns, selectedVertices], 0)
    return subgraph

def aggregate(subgraph, aggData, row_ptr, vertexData, index, iter):

    if subgraph[0] ==  len(row_ptr) - 1:
        subgraphVNum = subgraph[0]
        subgraphENum = subgraph[1]
        # print('subgraph', subgraph.shape)
        groupID = subgraph[2 : 2 + subgraphVNum]
        groupID = groupID.to(dtype=torch.int64)
        # indexS = subgraph[2 + subgraphVNum : 2 + subgraphVNum + subgraphENum]
        # print('maxIndex:', torch.max(indexS), 'len aggData:', len(aggData))
        groupData = torch.index_select(aggData, 0, subgraph[2 + subgraphVNum + 1 : 2 + subgraphVNum + subgraphENum + 1])
        aggRes = vertexData.scatter_reduce(0, index, groupData, reduce='amin')

    else:
        # degrees = subgraph[0][1:] - subgraph[0][:-1]

        # groupData = torch.index_select(aggData, 0, subgraph[2]).repeat_interleave(subgraph[1])
        subgraphVNum = subgraph[0]
        subgraphENum = subgraph[1]
        groupID = subgraph[2 + subgraphVNum + 1 : 2 + subgraphVNum + subgraphENum + 1]
        groupID = groupID.to(dtype=torch.int64)
        # aggRes = torch.scatter(input=groupData, index=groupID, dim_size=len(row_ptr) - 1, reduce='min')
        # aggRes = torch.where(aggRes == 0, torch.tensor(100, device='cuda', dtype=torch.int32), aggRes)
        aggRes = torch.zeros(len(row_ptr) - 1, dtype=torch.int32, device='cuda')
        aggRes[:] = vertexData[:]
        aggRes[groupID] = iter + 1
    return aggRes

def updata(actMask, aggRes, vertexData):
    # print(aggRes.device, vertexData.device)
    mask = torch.lt(aggRes, vertexData)
    vertexData = torch.where(mask, aggRes, vertexData)
    actMask[:] = mask[:]
    return actMask, vertexData

def isConverged(actMask, vertices):
    frontier = vertices[actMask]
    return len(frontier) == 0

def bfs(row_ptr, columns):

    vertexData, actMask, degrees, vertices, modeThreshold, index = Init(row_ptr, columns)
    iter = torch.tensor(0, dtype=torch.int32, device='cuda')
    while not isConverged(actMask, vertices):
        # print('iter:', iter)
        selectedVertices = vertexSelect(vertices, degrees, actMask, modeThreshold)
        selectedNeighbors = neighborSelect(selectedVertices, row_ptr, columns)
        subgraph = reconstruct(row_ptr, columns, degrees, vertices, selectedVertices, selectedNeighbors)
        aggData = vertexData + 1
        aggData = aggregate(subgraph, aggData, row_ptr, vertexData, index, iter)
        actMask, vertexData = updata(actMask, aggData, vertexData)
        iter = iter + 1
        
    return vertexData



if __name__ == "__main__":
    graphPath = sys.argv[1]
    row_ptr, columns = read_data(graphPath)

    row_ptr = row_ptr.to(torch.int64).cuda()
    columns = columns.to(torch.int64).cuda()
    
    res = bfs(row_ptr, columns)
    print(res[:40])

    scripted_function = torch.jit.script(bfs)
    onnx_file_path = "bfsInFramework.onnx"
    dummy_input1, dummy_input2 = row_ptr, columns

    torch.onnx.export(scripted_function,
                    (dummy_input1, dummy_input2),
                    onnx_file_path,
                    opset_version=16,
                    input_names=['input1', 'input2'],
                    output_names=['output1'],
                    dynamic_axes={
                        'input1': {0: 'batch_size'},
                        'input2': {0: 'batch_size'},
                        'output1': {0: 'batch_size'}
                    })