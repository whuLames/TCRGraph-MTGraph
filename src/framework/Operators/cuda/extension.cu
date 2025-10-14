#include <torch/extension.h>
#include <iostream>

__global__ void add_kernel(float *input1, float *input2, float *output, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        output[tid] = input1[tid] + input2[tid];
    }
}

torch::Tensor add_cuda(torch::Tensor input1, torch::Tensor input2) {
    auto output = torch::empty_like(input1);
    int size = input1.numel();
    add_kernel<<<(size + 255) / 256, 256>>>(input1.data_ptr<float>(), input2.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

__global__ void opt_segment_reduce_kernel(int* rowPtr, int* columns, int* aggData, int* aggRes, int* threadMap, int* threadStart, int numThread, int vertexNumEachThread)
{
    /*
    Since the `atomicAdd` operator only support the unsigned long long data type, for min reduce, we currently only support
    the int data type, and the support for float type can be support easily.

    The optimized implementation for `segment_csr` operator provided by torch_scatter for pull aggregation, where the elements need to be aggregated is stored continuounsly. 
    It can assign different thread counts for different segment reduce for better performance.

    aggData: The vertex data for the selected vertices.(The whole vertex data for pull mode)
    aggRes: The aggregated result
    threadMap: The map from each thread to the vertex data processed by itself
    threadStart: The record of the first computation thread for each vertex(The number of processed elements of the first thread will less than the 'vertexNumEachThread')
    numThread: The number of all computation threads
    vertexNumEachThread: The processed element number by each thread
    */

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if(tid < numThread)
    {
        int node = threadMap[tid];
        int start = rowPtr[node], end = rowPtr[node + 1];

        int first_step = (end - start) % vertexNumEachThread;
        if(first_step == 0)
        {
            first_step = vertexNumEachThread;
        }
        
        if(tid == threadStart[tid]){
            end = start + first_step;
        }else{
            start = start + first_step + (tid - threadStart[tid] - 1) * vertexNumEachThread;
            end = start + vertexNumEachThread;
        }

        // float reduceRes = 0.0;
        int reduceRes = 0x3f3f3f3f;
        // int reduceRes = 0x3f3f3f3f;
        // printf("node %d reduceRes %d \n", node, reduceRes);
        while(start < end)
        {
            // printf("node %d, index %d, data %d \n", node, start, aggData[columns[start]]);
            reduceRes = min(reduceRes, aggData[columns[start]]);
            start++;
        }
        // printf("node: %d aggRes: %d \n", node, aggRes[node]);
        atomicMin(&aggRes[node], reduceRes);
    }
}

// __global__ void optPrAggregate_kernel(int* rowPtr, int* columns, float* aggData, float* prData, int* threadMap, int* thread_start, int num_thread, int vertexNumEachThread)
// {
//     int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
//     if(tid < num_thread)
//     {
//         int node = threadMap[tid];
//         int start = rowPtr[node], end = rowPtr[node + 1];

//         int first_step = (end - start) % vertexNumEachThread;
//         if(first_step == 0)
//         {
//             first_step = vertexNumEachThread;
//         }
        
//         if(tid == thread_start[tid]){
//             end = start + first_step;
//         }else{
//             start = start + first_step + (tid - thread_start[tid] - 1) * vertexNumEachThread;
//             end = start + vertexNumEachThread;
//         }

//         float reduceRes = 0.0;
//         while(start < end)
//         {
//             reduceRes += aggData[columns[start]];
//             start++;
//         }
//         atomicAdd(&aggRes[node], reduceRes);
//     }
// }

torch::Tensor opt_segment_reduce_cuda(torch::Tensor rowPtr, torch::Tensor columns, torch::Tensor aggData, torch::Tensor threadMap, torch::Tensor threadStart, int numThread, int vertexNumEachThread)
{
    /*
    1. Kernel fusion for `index_select` and `segment_csr`
    2. Optimized kernel implementation for work-balanced across different threads.
    */

    // torch::Tensor aggRes, torch::Tensor threadMap, torch::Tensor thread_start, int num_thread, int vertexNumEachThread
    
    int num = numThread;
    int inf = 0x3f3f3f3f;
    auto aggRes = torch::ones_like(aggData, torch::dtype(torch::kInt32)) * inf;
    opt_segment_reduce_kernel<<<(num + 255) / 256, 256>>>(rowPtr.data_ptr<int>(), columns.data_ptr<int>(), aggData.data_ptr<int>(), aggRes.data_ptr<int>(), threadMap.data_ptr<int>(), threadStart.data_ptr<int>(), numThread, vertexNumEachThread);
    return aggRes;
}

PYBIND11_MODULE(extension, m) {
    m.def("add", &add_cuda, "The tested function: Add two one-dimention tensors");
    m.def("opt_segment_reduce", &opt_segment_reduce_cuda, "The optimized implementation for segment_reduce");
}