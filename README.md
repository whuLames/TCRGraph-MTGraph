# TCRGraph

TCRGraph is a Python package for the creation, manipulation, and study of the structure, dynamics, and functions of complex networks accelerated by tensor computation runtime (i.e., Pytorch, Aapche TVM).


## Quick Start

### Graph Data Prepare
- we provide the tools to transfer the original graph file(typically in edge list format) to the binary format(with the rowPtr file and columns file).

- el2csr.cpp is used for unweighted graph and wel2csr.cpp is used for weighted graph

### Graph application execution(Take BFS as an example)

- compile the optimized cuda operator(explained in './src/framework/Operators/cuda/readme.md')
- cd `./src/apps`
- python BFS.py -g /path/to/your/owndata 

## Install
- pytorch
- torch_scatter(You can install specific version from "https://pytorch-geometric.com/whl/" according to the cuda and torch version)

## Documentation


## License


## Publications

