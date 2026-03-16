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

#define SEGMENT_MIN_BLOCK_SIZE 256

__global__ void opt_segment_min_reduce_kernel(int* rowPtr, int* columns, int* aggData, int* aggRes, int* threadMap, int* threadStart, int numThread, int vertexNumEachThread)
{
    /*
    Since the `atomicAdd` operator only support the unsigned long long data type, for min reduce, we currently only support
    the int data type, and the support for float type can be support easily.

    The optimized implementation for `segment_csr` operator provided by torch_scatter for pull aggregation, where the elements need to be aggregated is stored continuounsly.
    It can assign different thread counts for different segment reduce for better performance.
    Optimization: block-level reduction in shared memory so that each vertex is written with a single atomicMin per block (reduces global atomic contention).

    aggData: The vertex data for the selected vertices.(The whole vertex data for pull mode)
    aggRes: The aggregated result
    threadMap: The map from each thread to the vertex data processed by itself
    threadStart: The record of the first computation thread for each vertex(The number of processed elements of the first thread will less than the 'vertexNumEachThread')
    numThread: The number of all computation threads
    vertexNumEachThread: The processed element number by each thread
    */
    // __shared__ int shared_node[SEGMENT_MIN_BLOCK_SIZE];
    // __shared__ int shared_val[SEGMENT_MIN_BLOCK_SIZE];

    // int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // const int INF = 0x3f3f3f3f;

    // if (tid < numThread)
    // {
    //     int node = threadMap[tid];
    //     int start = rowPtr[node], end = rowPtr[node + 1];

    //     int first_step = (end - start) % vertexNumEachThread;
    //     if (first_step == 0)
    //         first_step = vertexNumEachThread;

    //     if (tid == threadStart[tid])
    //         end = start + first_step;
    //     else
    //     {
    //         start = start + first_step + (tid - threadStart[tid] - 1) * vertexNumEachThread;
    //         end = start + vertexNumEachThread;
    //     }

    //     int reduceRes = INF;
    //     while (start < end)
    //     {
    //         reduceRes = min(reduceRes, aggData[columns[start]]);
    //         start++;
    //     }
    //     shared_node[threadIdx.x] = node;
    //     shared_val[threadIdx.x] = reduceRes;
    // }
    // else
    // {
    //     shared_node[threadIdx.x] = -1;
    //     shared_val[threadIdx.x] = INF;
    // }
    // __syncthreads();

    // /* Block-level reduction: one representative thread per vertex in this block does min over shared and a single atomicMin. */
    // // 看起来依然有优化空间，具体可以按照 key-value reduce进行优化
    // if (tid < numThread)
    // {
    //     int node = shared_node[threadIdx.x];
    //     int myVal = shared_val[threadIdx.x];
    //     bool is_first = true;
    //     for (int i = 0; i < threadIdx.x; i++)
    //     {
    //         if (shared_node[i] != -1 && shared_node[i] == node)
    //         {
    //             is_first = false;
    //             break;
    //         }
    //     }
    //     if (is_first)
    //     {
    //         int block_min = myVal;
    //         for (int i = 0; i < blockDim.x; i++)
    //         {
    //             if (shared_node[i] != -1 && shared_node[i] == node)
    //                 block_min = min(block_min, shared_val[i]);
    //         }
    //         atomicMin(&aggRes[node], block_min);
    //     }
    // }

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

        int reduceRes = 0x3f3f3f3f;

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



torch::Tensor opt_segment_min_reduce_cuda(torch::Tensor rowPtr, torch::Tensor columns, torch::Tensor aggData, torch::Tensor threadMap, torch::Tensor threadStart, int numThread, int vertexNumEachThread)
{
    /*
    1. Kernel fusion for `index_select` and `segment_csr`
    2. Optimized kernel implementation for work-balanced across different threads.
    */

    // torch::Tensor aggRes, torch::Tensor threadMap, torch::Tensor thread_start, int num_thread, int vertexNumEachThread
    
    int num = numThread;
    int inf = 0x3f3f3f3f;
    auto aggRes = torch::ones_like(aggData, torch::dtype(torch::kInt32)) * inf;
    opt_segment_min_reduce_kernel<<<(num + SEGMENT_MIN_BLOCK_SIZE - 1) / SEGMENT_MIN_BLOCK_SIZE, SEGMENT_MIN_BLOCK_SIZE>>>(rowPtr.data_ptr<int>(), columns.data_ptr<int>(), aggData.data_ptr<int>(), aggRes.data_ptr<int>(), threadMap.data_ptr<int>(), threadStart.data_ptr<int>(), numThread, vertexNumEachThread);
    return aggRes;
}

__global__ void opt_segment_sum_reduce_kernel(int* rowPtr, int* columns, float* aggData, float* aggRes, int* threadMap, int* threadStart, int numThread, int vertexNumEachThread)
{
    /*
    sum reduce kernel used for float dtype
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

        float reduceRes = 0.0;

        while(start < end)
        {
            // printf("node %d, index %d, data %d \n", node, start, aggData[columns[start]]);
            reduceRes += aggData[columns[start]];
            start++;
        }
        // printf("node: %d aggRes: %d \n", node, aggRes[node]);
        atomicAdd(&aggRes[node], reduceRes);
    }
}

torch::Tensor opt_segment_sum_reduce_cuda(torch::Tensor rowPtr, torch::Tensor columns, torch::Tensor aggData, torch::Tensor threadMap, torch::Tensor threadStart, int numThread, int vertexNumEachThread)
{
    /*
    sum reduce kernel used for float dtype
    */
    int num = numThread;
    auto aggRes = torch::zeros_like(aggData, torch::dtype(torch::kFloat32));
    opt_segment_sum_reduce_kernel<<<(num + 255) / 256, 256>>>(rowPtr.data_ptr<int>(), columns.data_ptr<int>(), aggData.data_ptr<float>(), aggRes.data_ptr<float>(), threadMap.data_ptr<int>(), threadStart.data_ptr<int>(), numThread, vertexNumEachThread);
    return aggRes;
}
// __global__ void opt_segment_reduce_fusion_kernel(int* rowPtr, int* columns, int* vData, int* aggDataIndex, int* aggRes, int* threadMap, int* threadStart, int numThread, int vertexNumEachThread)
// {
//     /*
//     The kernel fusion version for the `opt_segment_reduce_kernel`, where the `index_select` and `segment_reduce` are fused into one kernel.
//     vData[aggDataIndex[i]] = aggData[i]
//     vData: The vertex data
//     aggDataIndex: The index of the vertex data for the aggregation
//     aggRes: The aggregated result
//     threadMap: The map from each thread to the vertex data processed by itself
//     threadStart: The record of the first computation thread for each vertex(The number of processed elements of the first thread will less than the 'vertexNumEachThread')
//     numThread: The number of all computation threads
//     vertexNumEachThread: The processed element number by each thread
//     */
//     int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
//     if(tid < numThread)
//     {
//         int node = threadMap[tid];
//         int start = rowPtr[node], end = rowPtr[node + 1];

//         int first_step = (end - start) % vertexNumEachThread;
//         if(first_step == 0)
//         {
//             first_step = vertexNumEachThread;
//         }
        
//         if(tid == threadStart[tid]){
//             end = start + first_step;
//         }else{
//             start = start + first_step + (tid - threadStart[tid] - 1) * vertexNumEachThread;
//             end = start + vertexNumEachThread;
//         }

//         // float reduceRes = 0.0;
//         int reduceRes = 0x3f3f3f3f;
//         // int reduceRes = 0x3f3f3f3f;
//         // printf("node %d reduceRes %d \n", node, reduceRes);
//         while(start < end)
//         {
//             // printf("node %d, index %d, data %d \n", node, start, aggData[columns[start]]);
//             reduceRes = min(reduceRes, aggData[columns[start]]);
//             start++;
//         }
//         // printf("node: %d aggRes: %d \n", node, aggRes[node]);
//         atomicMin(&aggRes[node], reduceRes);
//     }
// }

PYBIND11_MODULE(extension, m) {
    m.def("add", &add_cuda, "The tested function: Add two one-dimention tensors");
    m.def("opt_segment_min_reduce", &opt_segment_min_reduce_cuda, "The optimized implementation for segment_min_reduce");
    m.def("opt_segment_sum_reduce", &opt_segment_sum_reduce_cuda, "The optimized implementation for segment_sum_reduce");
} // PYBIND11_MODULE