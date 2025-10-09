## A brief explanation of 'cuda' directory

### extension.cu
The optimized cuda implementation for the tensor operator, especially for the `segment_reduce` operator which is used for the neighboring data aggregation

### setup.py
- The pybind build file for the extension.cu
- usage:


### test.py
The optimized operator test file