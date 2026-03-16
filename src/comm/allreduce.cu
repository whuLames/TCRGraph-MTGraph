// INSERT_YOUR_CODE
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <nccl.h>
#include <chrono>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s %d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CHECK_NCCL(call) \
    do { \
        ncclResult_t res = (call); \
        if (res != ncclSuccess) { \
            fprintf(stderr, "NCCL error at %s %d: %s\n", __FILE__, __LINE__, ncclGetErrorString(res)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// 主测试函数
void test_allreduce(int num_gpus, int N) {
    std::vector<int> gpu_ids(num_gpus);
    for (int i = 0; i < num_gpus; ++i) gpu_ids[i] = i;

    // 初始化设备
    std::vector<float*> d_bufs(num_gpus);
    std::vector<cudaStream_t> streams(num_gpus);
    for (int i = 0; i < num_gpus; ++i) {
        CHECK_CUDA(cudaSetDevice(gpu_ids[i]));
        CHECK_CUDA(cudaMalloc(&d_bufs[i], N * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_bufs[i], 1, N * sizeof(float))); // 数据填1
        CHECK_CUDA(cudaStreamCreate(&streams[i]));
    }

    // 创建NCCL communicator
    ncclComm_t* comms = new ncclComm_t[num_gpus];
    CHECK_NCCL(ncclCommInitAll(comms, num_gpus, gpu_ids.data()));

    // 同步，确保数据已经准备好
    for (int i = 0; i < num_gpus; ++i) {
        CHECK_CUDA(cudaSetDevice(gpu_ids[i]));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    // 开始计时
    auto start = std::chrono::high_resolution_clock::now();

    // Allreduce
    for (int i = 0; i < num_gpus; ++i) {
        CHECK_CUDA(cudaSetDevice(gpu_ids[i]));
        CHECK_NCCL(ncclAllReduce(
            d_bufs[i], d_bufs[i],
            N, ncclFloat, ncclSum,
            comms[i], streams[i]));
    }

    // Wait for completion
    for (int i = 0; i < num_gpus; ++i) {
        CHECK_CUDA(cudaSetDevice(gpu_ids[i]));
        CHECK_CUDA(cudaStreamSynchronize(streams[i]));
    }

    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("Allreduce with %d GPUs, N=%d: %.3f ms\n", num_gpus, N, ms);

    // 释放资源
    for (int i = 0; i < num_gpus; ++i) {
        CHECK_CUDA(cudaSetDevice(gpu_ids[i]));
        CHECK_CUDA(cudaFree(d_bufs[i]));
        CHECK_CUDA(cudaStreamDestroy(streams[i]));
        CHECK_NCCL(ncclCommDestroy(comms[i]));
    }
    delete[] comms;
}

// 测试用main函数：参数：num_gpus N
int main(int argc, char* argv[]) {
    if (argc != 3) {
        printf("Usage: %s <num_gpus> <data_length_N>\n", argv[0]);
        return 1;
    }
    int num_gpus = std::atoi(argv[1]);
    int N = std::atoi(argv[2]);

    test_allreduce(num_gpus, N);

    return 0;
}
