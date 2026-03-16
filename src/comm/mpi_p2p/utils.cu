/*
 * The additional CUDA kernels used for graph / tensor style computation.
 * 当前文件中实现一些通用的 index 操作：
 *  - index_select: 根据 index 从 data 中拷贝指定位置到输出
 *  - index_fill  : 根据 index 将 data 中指定位置更新为给定值
 *
 * index 类型: int
 * data 类型 : float
 */

#include <cuda_runtime.h>

// 简单的一维线程索引工具
__device__ __forceinline__ int _get_linear_tid_1d() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

/**
 * index_select_kernel
 * 根据 index[i] 从 data 中选择元素写入 out[i]。
 *
 * @param data   输入数据指针，长度 >= max(index) + 1
 * @param index  索引数组指针，长度为 n_index
 * @param out    输出数组指针，长度为 n_index
 * @param n_index 索引个数
 */
__global__ void index_select_kernel(const float* __restrict__ data,
                                    const int* __restrict__ index,
                                    float* __restrict__ out,
                                    int n_index) {
    int tid = _get_linear_tid_1d();
    if (tid >= n_index) return;

    int src_idx = index[tid];
    out[tid] = data[src_idx];
}

/**
 * index_fill_kernel
 * 使用给定的 value，根据 index[i] 更新 data[index[i]] = value。
 *
 * @param data    待更新的数据指针
 * @param index   索引数组指针，长度为 n_index
 * @param n_index 索引个数
 * @param value   用于填充的标量
 */
__global__ void index_fill_kernel(float* __restrict__ data,
                                  const int* __restrict__ index,
                                  int n_index,
                                  float value) {
    int tid = _get_linear_tid_1d();
    if (tid >= n_index) return;

    int dst_idx = index[tid];
    data[dst_idx] = value;
}

/**
 * index_scatter_kernel
 * 根据 index[i] 和 values[i] 更新 data[index[i]] = values[i]。
 * 用于将接收到的 (id, attr) 对更新到全局 vertex_data 中。
 *
 * @param data    待更新的数据指针（全局 vertex_data）
 * @param index   索引数组指针（全局顶点ID），长度为 n_index
 * @param values  值数组指针（对应的属性值），长度为 n_index
 * @param n_index 索引个数
 */
__global__ void index_scatter_kernel(float* __restrict__ data,
                                     const int* __restrict__ index,
                                     const float* __restrict__ values,
                                     int n_index) {
    int tid = _get_linear_tid_1d();
    if (tid >= n_index) return;

    int dst_idx = index[tid];
    data[dst_idx] = values[tid];
}

/**
 * update_vertex_data_from_recv_kernel
 * 将接收到的全局顶点ID和属性值更新到子图的 vertex_data 中
 * 
 * @param recv_global_ids  接收到的全局顶点ID数组，长度为 n_recv
 * @param recv_attrs      接收到的属性值数组，长度为 n_recv
 * @param subgraph_vertices 子图的 vertices 数组（全局ID），长度为 n_local_vertices
 * @param vertex_data      子图的 vertex_data（按局部索引存储），长度为 n_local_vertices
 * @param n_recv          接收到的数据个数
 * @param n_local_vertices 子图的局部顶点数
 */
__global__ void update_vertex_data_from_recv_kernel(const int* __restrict__ recv_global_ids,
                                                     const float* __restrict__ recv_attrs,
                                                     const int* __restrict__ subgraph_vertices,
                                                     float* __restrict__ vertex_data,
                                                     int n_recv,
                                                     int n_local_vertices) {
    int tid = _get_linear_tid_1d();
    if (tid >= n_recv) return;

    int global_id = recv_global_ids[tid];
    float attr_value = recv_attrs[tid];

    // 线性搜索找到全局ID对应的局部索引
    // 注意：如果 vertices 数组很大，可以考虑使用哈希表或排序+二分搜索优化
    for (int i = 0; i < n_local_vertices; ++i) {
        if (subgraph_vertices[i] == global_id) {
            vertex_data[i] = attr_value;
            return;
        }
    }
    // 如果没有找到对应的顶点，说明该顶点不在当前子图中，忽略
}

/**
 * map_subgraph_to_global_aggData_kernel
 * 将子图的 vertex_data（按局部索引）映射到全局 aggData（按全局ID索引）
 * 
 * @param subgraph_vertices 子图的 vertices 数组（全局ID），长度为 n_local_vertices
 * @param subgraph_vertex_data 子图的 vertex_data（按局部索引存储），长度为 n_local_vertices
 * @param global_aggData   全局 aggData（按全局ID索引），长度为 num_global_vertices
 * @param n_local_vertices 子图的局部顶点数
 */
__global__ void map_subgraph_to_global_aggData_kernel(const int* __restrict__ subgraph_vertices,
                                                       const float* __restrict__ subgraph_vertex_data,
                                                       float* __restrict__ global_aggData,
                                                       int n_local_vertices) {
    int tid = _get_linear_tid_1d();
    if (tid >= n_local_vertices) return;

    int global_id = subgraph_vertices[tid];
    float value = subgraph_vertex_data[tid];
    global_aggData[global_id] = value;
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