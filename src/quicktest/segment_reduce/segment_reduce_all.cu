#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <algorithm>

/*
Here we put all the different version of segment reduce(min) in one file, and the version is as follows:
1. segment_reduce_naive: One thread for one segment reduce
2. segment_reduce_v1: Balanced thread workload
3. segment_reduce_v2: Block-level reduction in shared memory for less atomic operation
4. segment_reduce_v3: Warp-level reduction with shuffle
5. segment_reduce_v4: merge-path load-balanced CSR segmented reduce (self-contained, no moderngpu)
6. segment_reduce_v5: V1 + warp-coalesced mapping + __ldg + vectorized load + prefetch
*/

__global__ void segment_reduce(int* rowPtr, int* columns, int* aggData, int* aggRes, const int vertexNum)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < vertexNum) // one thread for one vertex computation
    {
        
        int start = rowPtr[tid], end = rowPtr[tid + 1];
        int reduceRes = 0x3f3f3f3f;

        while (start < end)
        {
            reduceRes = min(reduceRes, aggData[columns[start]]);
            start++;
        }
        aggRes[tid] = reduceRes;
    }
}

__global__ void segment_reduce_v1(int* rowPtr, int* columns, int* aggData, int* aggRes, int* threadMap, int* threadStart, int numThread, int vertexNumEachThread)
{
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
template <int SEGMENT_MIN_BLOCK_SIZE>
__global__ void segment_reduce_v2(int* rowPtr, int* columns, int* aggData, int* aggRes, int* threadMap, int* threadStart, int numThread, int vertexNumEachThread)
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
    __shared__ int shared_node[SEGMENT_MIN_BLOCK_SIZE];
    __shared__ int shared_val[SEGMENT_MIN_BLOCK_SIZE];

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int INF = 0x3f3f3f3f;

    if (tid < numThread)
    {
        int node = threadMap[tid];
        int start = rowPtr[node], end = rowPtr[node + 1];

        int first_step = (end - start) % vertexNumEachThread;
        if (first_step == 0)
            first_step = vertexNumEachThread;

        if (tid == threadStart[tid])
            end = start + first_step;
        else
        {
            start = start + first_step + (tid - threadStart[tid] - 1) * vertexNumEachThread;
            end = start + vertexNumEachThread;
        }

        int reduceRes = INF;
        while (start < end)
        {
            reduceRes = min(reduceRes, aggData[columns[start]]);
            start++;
        }
        shared_node[threadIdx.x] = node;
        shared_val[threadIdx.x] = reduceRes;
    }
    else
    {
        shared_node[threadIdx.x] = -1;
        shared_val[threadIdx.x] = INF;
    }
    __syncthreads();

    /* Block-level reduction: one representative thread per vertex in this block does min over shared and a single atomicMin. */
    // 看起来依然有优化空间，具体可以按照 key-value reduce进行优化
    if (tid < numThread)
    {
        int node = shared_node[threadIdx.x];
        int myVal = shared_val[threadIdx.x];
        bool is_first = true;
        for (int i = 0; i < threadIdx.x; i++)
        {
            if (shared_node[i] != -1 && shared_node[i] == node)
            {
                is_first = false;
                break;
            }
        }
        if (is_first)
        {
            int block_min = myVal;
            for (int i = 0; i < blockDim.x; i++)
            {
                if (shared_node[i] != -1 && shared_node[i] == node)
                    block_min = min(block_min, shared_val[i]);
            }
            atomicMin(&aggRes[node], block_min);
        }
    }
}

// template <int SEGMENT_MIN_BLOCK_SIZE>
// __global__ void segment_reduce_v3(int* rowPtr, int* columns, int* aggData, int* aggRes, int* threadMap, int* threadStart, int numThread, int vertexNumEachThread)
// {
//     /*
//     The optimized implementation for `segment_csr` operator provided by torch_scatter for pull aggregation, where the elements need to be aggregated is stored continuounsly.
//     It can assign different thread counts for different segment reduce for better performance.
//     Optimization: block-level reduction in shared memory so that each vertex is written with a single atomicMin per block (reduces global atomic contention).
//     */

//     // 这里我们尝试使用 warp_shuffle来做reduce，这其实要保证，同一个warp中的thread负责同一个segment

//     // 一方面是利用warp_shuffle来做reduce优化，另一方面是避免warp divergence？

//     /*
//     这里我们尝试使用 warp_shuffle来做reduce，这其实要保证，同一个warp中的thread负责同一个segment
//     一方面是利用warp_shuffle来做reduce优化，另一方面是避免warp divergence？

//     建立warpMap，映射每个warp到底是负责哪个节点（每个节点对应多个warp）
//     然后以warp为基本单元，在block-level做atomic operation，可以设置的参数是一个warp处理多少数据(Times for 32)
//     */

 

// }

__device__ int warp_reduce(int reduceRes)
{
    for(int offset=16; offset > 0; offset >>= 1)
    {
        reduceRes = min(reduceRes, __shfl_down_sync(0xffffffff, reduceRes, (unsigned)offset));
    }
    return reduceRes;
}
template <int SEGMENT_MIN_BLOCK_SIZE>
__global__ void segment_reduce_v3(int* rowPtr, int* columns, int* aggData, int* aggRes, int* warpMap, int* warpStart, int numWarp, int vertexNumEachThread)
{
    /*
    warpMap: 映射每个warp负责哪个节点
    warpStart: 记录前i-1个节点共使用了多少个warp，作为当前warp具体处理对应节点哪些邻居节点元素的依据
    numWarp: 实际计算的warp总数(与总发起的warp数可能不同，因为是以block为调度的基本单位)
    vertexNumEachThread: 每个thread处理元素的数目
    */
    /*
    或许可以在数据读取这里进行一些优化，比如一些SM读数据(materialize the data needed to be reduced), 一些SM负责计算
    实现Kernel内部数据读取 & 计算的 Overlap ！

    1. 以warp为基本的计算单元，指定每个warp计算32 or 64个元素(对应一个thread计算1 or 2 个元素)
    */

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = tid >> 5;
    int vertexNumEachWarp = vertexNumEachThread * warpSize;
    if(warp_id < numWarp)
    {
        int node = warpMap[warp_id];
        int warp_id_in_node = warp_id - warpStart[node];
        int lane_id = threadIdx.x & 31;
        int start = rowPtr[node] + warp_id_in_node * vertexNumEachWarp + lane_id * vertexNumEachThread;
        int end = min(start + vertexNumEachThread, rowPtr[node + 1]);
        
        int threadReduceRes = 0x3f3f3f3f;
        while(start < end)
        {
            threadReduceRes = min(threadReduceRes, aggData[columns[start]]);
            start++;
        }
        threadReduceRes = warp_reduce(threadReduceRes);
        if ((threadIdx.x & 31) == 0) {
            atomicMin(&aggRes[node], threadReduceRes);
        }
    }

}

/*
 * V5: V1 balanced workload + warp-coalesced mapping for large segments
 *
 * 核心思路：混合策略
 *   - 度数 < 32 的节点：与 V1 相同，一个 thread 处理整个 segment（避免 lane 浪费）
 *   - 度数 >= 32 的节点：使用 warp-strided access，同一 warp 的 32 个 lane
 *     处理同一 segment 的连续边，columns 加载完美 coalesced
 *   - const __restrict__ 消除别名
 *   - warp shuffle reduce 代替 atomicMin（warp 内）
 *
 * 通过两个 kernel 实现混合：
 *   - segment_reduce_v5_small: 处理度数 < WARP_THRESHOLD 的小段（thread-level）
 *   - segment_reduce_v5_large: 处理度数 >= WARP_THRESHOLD 的大段（warp-level）
 */

#define V5_WARP_THRESHOLD 32

// 小段 kernel：每个线程处理一个完整的小 segment
__global__ void segment_reduce_v5_small(
    const int* __restrict__ rowPtr,
    const int* __restrict__ columns,
    const int* __restrict__ aggData,
    int*       __restrict__ aggRes,
    const int* __restrict__ smallNodes,
    int numSmallNodes)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numSmallNodes) return;

    int node  = smallNodes[tid];
    int start = rowPtr[node];
    int end   = rowPtr[node + 1];

    int reduceRes = 0x3f3f3f3f;
    while (start < end) {
        reduceRes = min(reduceRes, aggData[columns[start]]);
        start++;
    }
    aggRes[node] = reduceRes;  // 小段：每个 node 只有一个 thread，直接写
}

// 大段 kernel：warp-strided access + shuffle reduce
__global__ void segment_reduce_v5_large(
    const int* __restrict__ rowPtr,
    const int* __restrict__ columns,
    const int* __restrict__ aggData,
    int*       __restrict__ aggRes,
    const int* __restrict__ warpMap,
    const int* __restrict__ warpStart,
    int numWarp, int vertexNumEachWarp)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = threadIdx.x & 31;

    if (warp_id >= numWarp) return;

    int node = warpMap[warp_id];
    int seg_start = rowPtr[node];
    int seg_end   = rowPtr[node + 1];
    int warp_id_in_node = warp_id - warpStart[node];

    int warp_base = seg_start + warp_id_in_node * vertexNumEachWarp;
    int warp_end  = min(warp_base + vertexNumEachWarp, seg_end);

    int reduceRes = 0x3f3f3f3f;

    // Warp-strided: 32 个 lane 同时读连续 32 个 columns 元素（coalesced）
    for (int e = warp_base + lane_id; e < warp_end; e += 32) {
        reduceRes = min(reduceRes, aggData[columns[e]]);
    }

    // Warp shuffle min reduce
    for (int offset = 16; offset > 0; offset >>= 1)
        reduceRes = min(reduceRes, __shfl_down_sync(0xffffffff, reduceRes, (unsigned)offset));

    if (lane_id == 0)
        atomicMin(&aggRes[node], reduceRes);
}

// Graph data loaded by readGraph(), for use in main/benchmarks
static std::vector<int> g_row_ptr;
static std::vector<int> g_columns;

// Balanced map from getBalancedMap(vertexNumEachThread)
static int g_thread_total_num = 0;
static std::vector<int> g_thread_map;
static std::vector<int> g_thread_start;

// Data preparation for v4
static std::vector<int> g_warp_map;
static std::vector<int> g_warp_start;
static int g_warp_total_num = 0;

void getWarpMap(int vertexNumEachThread)
{
    const int num_nodes = static_cast<int>(g_row_ptr.size()) - 1;
    if(num_nodes <= 0)
    {
        g_warp_total_num = 0;
        g_warp_map.clear();
        g_warp_start.clear();
        return;
    }

    std::vector<int> degrees(num_nodes);
    for(int i = 0; i < num_nodes; ++i)
        degrees[i] = g_row_ptr[i + 1] - g_row_ptr[i];

    std::vector<int> warp_num_each_node(num_nodes);
    int warp_total_num = 0;
    for(int i = 0; i < num_nodes; ++i)
    {
        int d = degrees[i];
        int n = (d <= 0) ? 0 : ((d - 1) / (vertexNumEachThread * 32) + 1);
        warp_num_each_node[i] = n;
        warp_total_num += n;
    }

    std::vector<int> warp_ptr(num_nodes + 1);
    warp_ptr[0] = 0;
    for(int i = 0; i < num_nodes; ++i)
        warp_ptr[i + 1] = warp_ptr[i] + warp_num_each_node[i];

    g_warp_map.resize(warp_total_num);
    g_warp_start.resize(num_nodes);

    int idx = 0;

    for(int i = 0; i < num_nodes; ++i)
    {
        int n = warp_num_each_node[i];
        g_warp_start[i] = warp_ptr[i];
        for(int k = 0; k < n; ++k)
        {
            g_warp_map[idx] = i;
            ++idx;
        }
    }
    g_warp_total_num = warp_total_num;
}
static bool readBinaryInt32(const char* filePath, std::vector<int>& out) {
    std::ifstream f(filePath, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    if (size <= 0 || size % sizeof(int) != 0) return false;
    out.resize(size / sizeof(int));
    if (!f.read(reinterpret_cast<char*>(out.data()), size)) return false;
    return true;
}

int readGraph(const char* path) {
    std::string base(path);
    if (base.empty()) base = ".";
    std::string vlistPath = base + "/csr_vlist.bin";
    std::string elistPath = base + "/csr_elist.bin";

    g_row_ptr.clear();
    g_columns.clear();

    if (!readBinaryInt32(vlistPath.c_str(), g_row_ptr)) {
        std::cerr << "readGraph: failed to read " << vlistPath << std::endl;
        return -1;
    }
    if (!readBinaryInt32(elistPath.c_str(), g_columns)) {
        std::cerr << "readGraph: failed to read " << elistPath << std::endl;
        return -1;
    }

    size_t num_nodes = g_row_ptr.empty() ? 0 : g_row_ptr.size() - 1;
    size_t num_edges = g_columns.size();
    std::cout << "readGraph: num_nodes=" << num_nodes << " num_edges=" << num_edges << std::endl;
    return 0;
}

void getBalancedMap(int vertexNumEachThread)
{
    const int num_nodes = static_cast<int>(g_row_ptr.size()) - 1;
    if (num_nodes <= 0) {
        g_thread_total_num = 0;
        g_thread_map.clear();
        g_thread_start.clear();
        return;
    }

    std::vector<int> degrees(num_nodes);
    for (int i = 0; i < num_nodes; ++i)
        degrees[i] = g_row_ptr[i + 1] - g_row_ptr[i];

    std::vector<int> thread_num_each_node(num_nodes);
    int thread_total_num = 0;
    for (int i = 0; i < num_nodes; ++i) {
        int d = degrees[i];
        int n = (d <= 0) ? 0 : ((d - 1) / vertexNumEachThread + 1);
        thread_num_each_node[i] = n;
        thread_total_num += n;
    }

    std::vector<int> thread_ptr(num_nodes + 1);
    thread_ptr[0] = 0;
    for (int i = 0; i < num_nodes; ++i)
        thread_ptr[i + 1] = thread_ptr[i] + thread_num_each_node[i];

    g_thread_map.resize(thread_total_num);
    g_thread_start.resize(thread_total_num);
    int idx = 0;
    for (int i = 0; i < num_nodes; ++i) {
        int n = thread_num_each_node[i];
        int start = thread_ptr[i];
        for (int k = 0; k < n; ++k) {
            g_thread_map[idx] = i;
            g_thread_start[idx] = start;
            ++idx;
        }
    }
    g_thread_total_num = thread_total_num;
}

// 在 CPU 端按 naive 方式做一次 segment min reduce，并与 GPU 结果进行对比
void result_check(const std::vector<int>& aggData, const std::vector<int>& aggRes)
{
    const int vertexNum = static_cast<int>(g_row_ptr.size()) - 1;
    if (vertexNum <= 0 ||
        static_cast<int>(aggData.size()) != vertexNum ||
        static_cast<int>(aggRes.size()) != vertexNum) {
        std::cerr << "result_check: invalid sizes, vertexNum=" << vertexNum
                  << " aggData.size()=" << aggData.size()
                  << " aggRes.size()=" << aggRes.size() << "\n";
        return;
    }

    const int INF = 0x3f3f3f3f;
    std::vector<int> cpuRes(vertexNum, INF);

    for (int v = 0; v < vertexNum; ++v) {
        int start = g_row_ptr[v];
        int end   = g_row_ptr[v + 1];
        int r = INF;
        while (start < end) {
            int nbr = g_columns[start];
            r = std::min(r, aggData[nbr]);
            ++start;
        }
        cpuRes[v] = r;
    }

    int correct = 0;
    int first_mismatch = -1;
    for (int i = 0; i < vertexNum; ++i) {
        if (cpuRes[i] == aggRes[i]) {
            ++correct;
        } else if (first_mismatch == -1) {
            first_mismatch = i;
        }
    }

    std::cout << "Result check: " << correct << "/" << vertexNum << " vertices matched";
    if (first_mismatch != -1) {
        std::cout << ", first mismatch at vertex " << first_mismatch
                  << " cpu=" << cpuRes[first_mismatch]
                  << " gpu=" << aggRes[first_mismatch];
    }
    std::cout << "\n";
}

// version 0：naive，一顶点一线程
bool run_segment_reduce_naive(int* d_rowPtr,
                              int* d_columns,
                              int* d_aggData,
                              int* d_aggRes,
                              int vertexNum,
                              int blockSize)
{
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int kIters = 100;
    int gridSize = (vertexNum + blockSize - 1) / blockSize;
    cudaEventRecord(start, 0);
    for (int i = 0; i < kIters; ++i) {
        segment_reduce<<<gridSize, blockSize>>>(d_rowPtr, d_columns, d_aggData, d_aggRes, vertexNum);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "[Kernel] segment_reduce (naive) avg time over "
              << kIters << " runs: " << (ms / kIters) << " ms\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return true;
}

// version 1：balanced workload（v1）
bool run_segment_reduce_v1(int* d_rowPtr,
                           int* d_columns,
                           int* d_aggData,
                           int* d_aggRes,
                           int blockSize)
{
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int vertexNumEachThread = 16;
    getBalancedMap(vertexNumEachThread);
    if (g_thread_total_num <= 0) {
        std::cerr << "No threads generated by getBalancedMap.\n";
        return false;
    }

    int *d_threadMap = nullptr, *d_threadStart = nullptr;
    cudaMalloc(&d_threadMap, g_thread_total_num * sizeof(int));
    cudaMalloc(&d_threadStart, g_thread_total_num * sizeof(int));
    cudaMemcpy(d_threadMap, g_thread_map.data(), g_thread_total_num * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_threadStart, g_thread_start.data(), g_thread_total_num * sizeof(int), cudaMemcpyHostToDevice);

    const int kIters = 100;
    int gridSize = (g_thread_total_num + blockSize - 1) / blockSize;
    cudaEventRecord(start, 0);
    for (int i = 0; i < kIters; ++i) {
        segment_reduce_v1<<<gridSize, blockSize>>>(d_rowPtr, d_columns, d_aggData, d_aggRes,
                                                   d_threadMap, d_threadStart,
                                                   g_thread_total_num, vertexNumEachThread);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "[Kernel] segment_reduce_v1 avg time over "
              << kIters << " runs: " << (ms / kIters) << " ms\n";

    cudaFree(d_threadMap);
    cudaFree(d_threadStart);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return true;
}

// version 2：block-level reduction（v2）
bool run_segment_reduce_v2(int* d_rowPtr,
                           int* d_columns,
                           int* d_aggData,
                           int* d_aggRes,
                           int blockSize)
{
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int vertexNumEachThread = 16;
    getBalancedMap(vertexNumEachThread);
    if (g_thread_total_num <= 0) {
        std::cerr << "No threads generated by getBalancedMap.\n";
        return false;
    }

    int *d_threadMap = nullptr, *d_threadStart = nullptr;
    cudaMalloc(&d_threadMap, g_thread_total_num * sizeof(int));
    cudaMalloc(&d_threadStart, g_thread_total_num * sizeof(int));
    cudaMemcpy(d_threadMap, g_thread_map.data(), g_thread_total_num * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_threadStart, g_thread_start.data(), g_thread_total_num * sizeof(int), cudaMemcpyHostToDevice);

    const int kIters = 100;
    int gridSize = (g_thread_total_num + blockSize - 1) / blockSize;
    cudaEventRecord(start, 0);
    for (int i = 0; i < kIters; ++i) {
        segment_reduce_v2<1024><<<gridSize, blockSize>>>(d_rowPtr, d_columns, d_aggData, d_aggRes,
                                                         d_threadMap, d_threadStart,
                                                         g_thread_total_num, vertexNumEachThread);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "[Kernel] segment_reduce_v2 avg time over "
              << kIters << " runs: " << (ms / kIters) << " ms\n";

    cudaFree(d_threadMap);
    cudaFree(d_threadStart);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return true;
}

// version 3：warp-level reduction with shuffle（v3）
bool run_segment_reduce_v3(int* d_rowPtr,
                           int* d_columns,
                           int* d_aggData,
                           int* d_aggRes,
                           int blockSize)
{
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int vertexNumEachThread = 2;
    getWarpMap(vertexNumEachThread);
    if (g_warp_total_num <= 0) {
        std::cerr << "No warps generated by getWarpMap.\n";
        return false;
    }

    const int num_nodes = static_cast<int>(g_row_ptr.size()) - 1;
    int *d_warpMap = nullptr, *d_warpStart = nullptr;
    cudaMalloc(&d_warpMap, g_warp_total_num * sizeof(int));
    cudaMalloc(&d_warpStart, num_nodes * sizeof(int));
    cudaMemcpy(d_warpMap, g_warp_map.data(), g_warp_total_num * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_warpStart, g_warp_start.data(), num_nodes * sizeof(int), cudaMemcpyHostToDevice);

    const int kIters = 100;
    int totalThreads = g_warp_total_num * 32;
    int gridSize = (totalThreads + blockSize - 1) / blockSize;
    cudaEventRecord(start, 0);
    for (int i = 0; i < kIters; ++i) {
        segment_reduce_v3<1024><<<gridSize, blockSize>>>(d_rowPtr, d_columns, d_aggData, d_aggRes,
                                                          d_warpMap, d_warpStart,
                                                          g_warp_total_num, vertexNumEachThread);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "[Kernel] segment_reduce_v3 avg time over "
              << kIters << " runs: " << (ms / kIters) << " ms\n";

    cudaFree(d_warpMap);
    cudaFree(d_warpStart);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return true;
}
// ================================================================
// version 4：merge-path 负载均衡分段 min 规约（自实现，无 moderngpu 依赖）
//
// 核心思路：
//   1. CPU 端 merge-path 分区：对每个 CTA 边界（每 V4_NV 条边）做上界二分搜索，
//      确定该边界所属的 vertex（segment），生成 limits 数组。
//      limits[b] & 0x7FFFFFFF = CTA b 起始边所在 vertex 索引；
//      bit31 = 1 表示起始边落在 vertex 内部（非 vertex 首边）。
//   2. 主 kernel：每个 CTA 从 limits[b]/limits[b+1] 还原所覆盖的 vertex 范围，
//      将对应 rowPtr 区间加载到 shared memory，再逐边推进 segment 游标，
//      用 shared memory atomicMin 做 block 内分段归约。
//   3. 最后将 shared_vals atomicMin 到全局 dest：
//      block 内完整 segment 直接写（与其他 block 无竞争），
//      跨 CTA 的 partial segment 由 atomicMin 正确合并，无需单独 spine kernel。
// ================================================================

// V4 算法参数（kernel 内部使用宏确保编译期常量）
#define V4_NT 128
#define V4_VT 8
#define V4_NV (V4_NT * V4_VT)   // 每个 CTA 处理的边数 = 1024

static std::vector<int> g_v4_limits;

// CPU 端 merge-path 分区预处理
// 对 [0, numEdges] 上每隔 V4_NV 的采样点做二分搜索，记录所属 vertex 索引
static void v4_cpu_preprocess(const std::vector<int>& rowPtr,
                               int numEdges, int numVertices)
{
    int numBlocks = (numEdges + V4_NV - 1) / V4_NV;
    g_v4_limits.resize(numBlocks + 1);

    for (int b = 0; b <= numBlocks; ++b) {
        int key = (b < numBlocks) ? (b * V4_NV) : numEdges;
        if (key >= numEdges) {
            // 哨兵：超出最后一条边，指向 numVertices
            g_v4_limits[b] = numVertices;
            continue;
        }
        // 找最大 v 使得 rowPtr[v] <= key（即 edge key 所在的 vertex）
        int lo = 0, hi = numVertices - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (rowPtr[mid] <= key) lo = mid;
            else hi = mid - 1;
        }
        // lo = 包含 edge key 的 vertex
        if (rowPtr[lo] == key)
            g_v4_limits[b] = lo;                      // 恰好在 segment 边界，bit31=0
        else
            g_v4_limits[b] = lo | (int)0x80000000;    // 落在 segment 内部，bit31=1
    }
}

// 主规约 kernel：每个 CTA 处理连续 V4_NV 条边，做分段 min 归约
// shared_csr  [V4_NV+2]：加载 rowPtr 的一段区间（至多 V4_NV+2 项）
// shared_vals [V4_NV+1]：各 local segment 的 block 内 min 结果（至多 V4_NV+1 项）
__global__ void kernel_seg_reduce_v4(
    const int* __restrict__ rowPtr,
    const int* __restrict__ columns,
    const int* __restrict__ aggData,
    int*       __restrict__ dest,
    const int* __restrict__ limits,
    int numEdges, int numVertices)
{
    const int INF  = 0x3f3f3f3f;
    int tid        = threadIdx.x;
    int block      = blockIdx.x;
    int gid        = block * V4_NV;
    int count2     = min(V4_NV, numEdges - gid);  // 本 CTA 实际边数

    int limit0     = limits[block];
    int limit1     = limits[block + 1];
    int firstSeg   = limit0 & 0x7fffffff;
    int lastSeg    = limit1 & 0x7fffffff;
    // flushLast=true：lastSeg 的所有边都在本 CTA 内（segment 完整）
    // flushLast=false：lastSeg 的边延续到下一个 CTA（partial segment）
    bool flushLast = !(limit1 & (int)0x80000000);

    // numVals：本 CTA 涉及的 segment 槽位数
    //   flushLast=true : [firstSeg, lastSeg)，共 lastSeg-firstSeg 个
    //   flushLast=false: [firstSeg, lastSeg]，共 lastSeg-firstSeg+1 个
    int numVals = flushLast ? (lastSeg - firstSeg)
                            : (lastSeg - firstSeg + 1);

    // shared_csr[0..numVals] = rowPtr[firstSeg .. firstSeg+numVals]（numVals+1 项）
    // shared_vals[0..numVals-1] = 各 local segment 的 min 归约结果
    __shared__ int shared_csr[V4_NV + 2];
    __shared__ int shared_vals[V4_NV + 1];

    // 协作加载 rowPtr 区间
    for (int i = tid; i <= numVals; i += V4_NT) {
        int v = firstSeg + i;
        shared_csr[i] = (v <= numVertices) ? rowPtr[v] : numEdges;
    }
    // 初始化 shared_vals 为 INF
    for (int i = tid; i < numVals; i += V4_NT)
        shared_vals[i] = INF;
    __syncthreads();

    // 每线程处理 V4_VT 条连续边（thread-consecutive layout）
    // 先用二分搜索定位起始 segment，再逐边推进游标（O(VT) walk）
    int myBase = gid + V4_VT * tid;
    if (myBase < gid + count2) {
        // 找最大 k 使得 shared_csr[k] <= myBase
        int lo = 0, hi = numVals - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (shared_csr[mid] <= myBase) lo = mid;
            else hi = mid - 1;
        }
        int curSeg = lo;

        for (int i = 0; i < V4_VT; ++i) {
            int e = myBase + i;
            if (e >= gid + count2) break;
            // 推进 segment 游标：shared_csr[curSeg+1] 是下一个 vertex 的首边
            while (shared_csr[curSeg + 1] <= e) curSeg++;
            atomicMin(&shared_vals[curSeg], aggData[columns[e]]);
        }
    }
    __syncthreads();

    // 将 block 内归约结果 atomicMin 到全局 dest
    // 使用 atomicMin 可安全处理跨 CTA 的 partial segment（无需 spine kernel）
    for (int i = tid; i < numVals; i += V4_NT)
        if (shared_vals[i] < INF)
            atomicMin(&dest[firstSeg + i], shared_vals[i]);
}

// version 4：merge-path 负载均衡分段 min 规约（自实现）
bool run_segment_reduce_v4(int* d_rowPtr,
                            int* d_columns,
                            int* d_aggData,
                            int* d_aggRes,
                            int  /*blockSize*/)
{
    const int numEdges    = static_cast<int>(g_columns.size());
    const int numVertices = static_cast<int>(g_row_ptr.size()) - 1;

    if (numEdges <= 0 || numVertices <= 0) {
        std::cerr << "run_segment_reduce_v4: empty graph.\n";
        return false;
    }

    // CPU 端 merge-path 分区预处理（对同一图只需执行一次）
    v4_cpu_preprocess(g_row_ptr, numEdges, numVertices);
    int numBlocks = static_cast<int>(g_v4_limits.size()) - 1;

    int* d_limits = nullptr;
    cudaMalloc(&d_limits, g_v4_limits.size() * sizeof(int));
    cudaMemcpy(d_limits, g_v4_limits.data(),
               g_v4_limits.size() * sizeof(int), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int kIters = 100;
    cudaEventRecord(start, 0);
    for (int i = 0; i < kIters; ++i) {
        // 每次迭代前将结果数组重置为 INF（atomicMin 需要单调递减的初始值）
        cudaMemset(d_aggRes, 0x3f, numVertices * sizeof(int));
        kernel_seg_reduce_v4<<<numBlocks, V4_NT>>>(
            d_rowPtr, d_columns, d_aggData, d_aggRes,
            d_limits, numEdges, numVertices);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "[Kernel] segment_reduce_v4 (merge-path load-balanced) avg time over "
              << kIters << " runs: " << (ms / kIters) << " ms\n";

    cudaFree(d_limits);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return true;
}

// version 5: hybrid small/large kernel
bool run_segment_reduce_v5(int* d_rowPtr,
                           int* d_columns,
                           int* d_aggData,
                           int* d_aggRes,
                           int blockSize)
{
    const int num_nodes = static_cast<int>(g_row_ptr.size()) - 1;

    // 分区：按度数将节点分为 small (< WARP_THRESHOLD) 和 large (>= WARP_THRESHOLD)
    std::vector<int> smallNodes, largeNodes;
    for (int i = 0; i < num_nodes; ++i) {
        int deg = g_row_ptr[i + 1] - g_row_ptr[i];
        if (deg < V5_WARP_THRESHOLD)
            smallNodes.push_back(i);
        else
            largeNodes.push_back(i);
    }

    int numSmall = static_cast<int>(smallNodes.size());
    int numLarge = static_cast<int>(largeNodes.size());
    std::cout << "V5 partition: small=" << numSmall << " large=" << numLarge << "\n";

    // 为 large 节点生成 warpMap / warpStart
    const int vertexNumEachWarp = 128; // 每个 warp 处理 128 条边（4 edges/lane）
    std::vector<int> v5_warp_map;
    std::vector<int> v5_warp_start(num_nodes, 0); // indexed by node
    int v5_warp_total = 0;

    for (int i = 0; i < numLarge; ++i) {
        int node = largeNodes[i];
        int deg = g_row_ptr[node + 1] - g_row_ptr[node];
        int nwarps = (deg + vertexNumEachWarp - 1) / vertexNumEachWarp;
        v5_warp_start[node] = v5_warp_total;
        for (int k = 0; k < nwarps; ++k)
            v5_warp_map.push_back(node);
        v5_warp_total += nwarps;
    }

    // GPU 分配
    int *d_smallNodes = nullptr;
    if (numSmall > 0) {
        cudaMalloc(&d_smallNodes, numSmall * sizeof(int));
        cudaMemcpy(d_smallNodes, smallNodes.data(), numSmall * sizeof(int), cudaMemcpyHostToDevice);
    }

    int *d_warpMap = nullptr, *d_warpStart = nullptr;
    if (v5_warp_total > 0) {
        cudaMalloc(&d_warpMap, v5_warp_total * sizeof(int));
        cudaMalloc(&d_warpStart, num_nodes * sizeof(int));
        cudaMemcpy(d_warpMap, v5_warp_map.data(), v5_warp_total * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_warpStart, v5_warp_start.data(), num_nodes * sizeof(int), cudaMemcpyHostToDevice);
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int gridSmall = (numSmall + blockSize - 1) / blockSize;
    int totalLargeThreads = v5_warp_total * 32;
    int gridLarge = (totalLargeThreads + blockSize - 1) / blockSize;

    const int kIters = 100;
    cudaEventRecord(start, 0);
    for (int i = 0; i < kIters; ++i) {
        if (numSmall > 0)
            segment_reduce_v5_small<<<gridSmall, blockSize>>>(
                d_rowPtr, d_columns, d_aggData, d_aggRes, d_smallNodes, numSmall);
        if (v5_warp_total > 0)
            segment_reduce_v5_large<<<gridLarge, blockSize>>>(
                d_rowPtr, d_columns, d_aggData, d_aggRes,
                d_warpMap, d_warpStart, v5_warp_total, vertexNumEachWarp);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    std::cout << "[Kernel] segment_reduce_v5 (hybrid small/large warp-coalesced) avg time over "
              << kIters << " runs: " << (ms / kIters) << " ms\n";

    if (d_smallNodes) cudaFree(d_smallNodes);
    if (d_warpMap)    cudaFree(d_warpMap);
    if (d_warpStart)  cudaFree(d_warpStart);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "usage: " << (argv[0] ? argv[0] : "segment_reduce_all")
                  << " <graph_dir> <version(0:naive,1:v1,2:v2,3:v3,4:v4,5:v5)> [-pass_verify]\n"
                  << "  -pass_verify: skip CPU result check\n";
        return 1;
    }
    bool skip_verify = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-pass_verify") == 0) {
            skip_verify = true;
            break;
        }
    }
    const char* graph_dir = argv[1];
    int version = std::atoi(argv[2]);

    if (readGraph(graph_dir) != 0)
        return 1;

    const int vertexNum = static_cast<int>(g_row_ptr.size()) - 1;
    if (vertexNum <= 0) {
        std::cerr << "Empty graph, nothing to do.\n";
        return 1;
    }

    // 1. 生成长度为 vertexNum 的输入数据 aggData，取值范围 [1, 20]
    std::srand(static_cast<unsigned>(std::time(nullptr)));
    std::vector<int> h_aggData(vertexNum);
    for (int i = 0; i < vertexNum; ++i) {
        h_aggData[i] = 1 + std::rand() % 20;
    }

    // 2. 结果数组 aggRes，长度为 vertexNum
    std::vector<int> h_aggRes(vertexNum, 0x3f3f3f3f);

    // 分配并拷贝到 GPU
    int *d_rowPtr = nullptr, *d_columns = nullptr;
    int *d_aggData = nullptr, *d_aggRes = nullptr;
    cudaMalloc(&d_rowPtr, g_row_ptr.size() * sizeof(int));
    cudaMalloc(&d_columns, g_columns.size() * sizeof(int));
    cudaMalloc(&d_aggData, vertexNum * sizeof(int));
    cudaMalloc(&d_aggRes, vertexNum * sizeof(int));

    cudaMemcpy(d_rowPtr, g_row_ptr.data(), g_row_ptr.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_columns, g_columns.data(), g_columns.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_aggData, h_aggData.data(), vertexNum * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_aggRes, h_aggRes.data(), vertexNum * sizeof(int), cudaMemcpyHostToDevice);

    const int blockSize = 1024;
    bool ok = false;
    if (version == 0) {
        ok = run_segment_reduce_naive(d_rowPtr, d_columns, d_aggData, d_aggRes,
                                      vertexNum, blockSize);
    } else if (version == 1) {
        ok = run_segment_reduce_v1(d_rowPtr, d_columns, d_aggData, d_aggRes,
                                   blockSize);
    } else if (version == 2) {
        ok = run_segment_reduce_v2(d_rowPtr, d_columns, d_aggData, d_aggRes,
                                   blockSize);
    } else if (version == 3) {
        ok = run_segment_reduce_v3(d_rowPtr, d_columns, d_aggData, d_aggRes,
                                   blockSize);
    } else if (version == 4) {
        ok = run_segment_reduce_v4(d_rowPtr, d_columns, d_aggData, d_aggRes,
                                   blockSize);
    } else if (version == 5) {
        ok = run_segment_reduce_v5(d_rowPtr, d_columns, d_aggData, d_aggRes,
                                   blockSize);
    } else {
        std::cerr << "Unknown version id: " << version << " (expected 0/1/2/3/4/5)\n";
        cudaFree(d_rowPtr);
        cudaFree(d_columns);
        cudaFree(d_aggData);
        cudaFree(d_aggRes);
        return 1;
    }

    if (!ok) {
        cudaFree(d_rowPtr);
        cudaFree(d_columns);
        cudaFree(d_aggData);
        cudaFree(d_aggRes);
        return 1;
    }

    // 拷回结果
    cudaMemcpy(h_aggRes.data(), d_aggRes, vertexNum * sizeof(int), cudaMemcpyDeviceToHost);

    // CPU 端 naive 计算并与 GPU 结果对比（-pass_verify 时跳过）
    if (!skip_verify) {
        result_check(h_aggData, h_aggRes);
    }

    // 顺便打印前若干个 GPU 结果做简单查看
    std::cout << "First 10 results (GPU): ";
    for (int i = 0; i < std::min(vertexNum, 10); ++i) {
        std::cout << h_aggRes[i] << " ";
    }
    std::cout << "\n";

    cudaFree(d_rowPtr);
    cudaFree(d_columns);
    cudaFree(d_aggData);
    cudaFree(d_aggRes);

    return 0;
}