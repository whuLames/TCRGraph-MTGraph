// NCCL P2P 传输效率测试
// 测试任意两个 GPU 之间进行指定数据量传输的时间
#include <cuda_runtime.h>
#include <nccl.h>
#include <mpi.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>

int mpi_rank = -1;
int mpi_nranks = -1;

#define CHECK_CUDA(call)                                                            \
    do {                                                                            \
        cudaError_t err = (call);                                                   \
        if (err != cudaSuccess) {                                                   \
            fprintf(stderr, "[Rank %d] CUDA error %s at %s:%d\n", mpi_rank, cudaGetErrorString(err),    \
                    __FILE__, __LINE__);                                            \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                               \
        }                                                                           \
    } while (0)

#define CHECK_MPI(call)                                                            \
    do {                                                                            \
        int err = (call);                                                           \
        if (err != MPI_SUCCESS) {                                                   \
            char err_str[MPI_MAX_ERROR_STRING];                                     \
            int err_len;                                                            \
            MPI_Error_string(err, err_str, &err_len);                               \
            fprintf(stderr, "[Rank %d] MPI error at %s:%d: %s\n", mpi_rank, __FILE__, __LINE__, err_str); \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                               \
        }                                                                           \
    } while (0)

#define CHECK_NCCL(call)                                                            \
    do {                                                                            \
        ncclResult_t res = (call);                                                  \
        if (res != ncclSuccess) {                                                   \
            fprintf(stderr, "[Rank %d] NCCL error %s at %s:%d\n", mpi_rank, ncclGetErrorString(res),    \
                    __FILE__, __LINE__);                                            \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                               \
        }                                                                           \
    } while (0)

// 检查两个GPU之间的P2P访问能力
void check_p2p_access(int device0, int device1) {
    int can_access = 0;
    CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, device0, device1));
    
    if (can_access) {
        // 尝试启用P2P访问
        cudaError_t err = cudaDeviceEnablePeerAccess(device1, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled) {
            // 已经启用，继续
        } else if (err != cudaSuccess) {
            if (mpi_rank == 0) {
                fprintf(stderr, "Warning: Cannot enable P2P access from GPU %d to GPU %d: %s\n",
                        device0, device1, cudaGetErrorString(err));
            }
        }
    } else {
        if (mpi_rank == 0) {
            fprintf(stderr, "Warning: GPU %d cannot directly access GPU %d (may use PCIe or network)\n",
                    device0, device1);
        }
    }
}

// 获取GPU拓扑信息
void print_gpu_info(int device_id) {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id));
    
    printf("[Rank %d] GPU %d: %s\n", mpi_rank, device_id, prop.name);
}

// 执行NCCL P2P传输测试
struct TestResult {
    double avg_time_ms;
    double min_time_ms;
    double max_time_ms;
    double stddev_ms;
    double bandwidth_GBs;
};

TestResult test_nccl_p2p_transfer(int device0, int device1, 
                                   size_t data_size_bytes,
                                   ncclComm_t nccl_comm,
                                   int warmup_iters = 5, 
                                   int measure_iters = 50) {
    // 设置设备
    int my_device = (mpi_rank == 0) ? device0 : device1;
    CHECK_CUDA(cudaSetDevice(my_device));
    
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    
    // 分配GPU内存
    float* d_send = nullptr;
    float* d_recv = nullptr;
    
    size_t num_elements = data_size_bytes / sizeof(float);
    
    CHECK_CUDA(cudaMalloc(&d_send, data_size_bytes));
    CHECK_CUDA(cudaMalloc(&d_recv, data_size_bytes));
    
    // 初始化发送数据
    std::vector<float> h_data(num_elements);
    for (size_t i = 0; i < num_elements; ++i) {
        h_data[i] = static_cast<float>(mpi_rank * 1000 + i);
    }
    CHECK_CUDA(cudaMemcpy(d_send, h_data.data(), data_size_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_recv, 0, data_size_bytes));
    
    // Warmup
    for (int i = 0; i < warmup_iters; ++i) {
        MPI_Barrier(MPI_COMM_WORLD);
        
        CHECK_NCCL(ncclGroupStart());
        if (mpi_rank == 0) {
            CHECK_NCCL(ncclSend(d_send, num_elements, ncclFloat, 1, nccl_comm, stream));
            CHECK_NCCL(ncclRecv(d_recv, num_elements, ncclFloat, 1, nccl_comm, stream));
        } else {
            CHECK_NCCL(ncclRecv(d_recv, num_elements, ncclFloat, 0, nccl_comm, stream));
            CHECK_NCCL(ncclSend(d_send, num_elements, ncclFloat, 0, nccl_comm, stream));
        }
        CHECK_NCCL(ncclGroupEnd());
        
        CHECK_CUDA(cudaStreamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);
    }
    
    // 实际测试
    std::vector<double> times_ms;
    times_ms.reserve(measure_iters);
    
    for (int i = 0; i < measure_iters; ++i) {
        MPI_Barrier(MPI_COMM_WORLD);
        
        auto t0 = std::chrono::high_resolution_clock::now();
        
        CHECK_NCCL(ncclGroupStart());
        if (mpi_rank == 0) {
            CHECK_NCCL(ncclSend(d_send, num_elements, ncclFloat, 1, nccl_comm, stream));
            CHECK_NCCL(ncclRecv(d_recv, num_elements, ncclFloat, 1, nccl_comm, stream));
        } else {
            CHECK_NCCL(ncclRecv(d_recv, num_elements, ncclFloat, 0, nccl_comm, stream));
            CHECK_NCCL(ncclSend(d_send, num_elements, ncclFloat, 0, nccl_comm, stream));
        }
        CHECK_NCCL(ncclGroupEnd());
        
        CHECK_CUDA(cudaStreamSynchronize(stream));
        
        auto t1 = std::chrono::high_resolution_clock::now();
        double iter_time = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times_ms.push_back(iter_time);
        
        MPI_Barrier(MPI_COMM_WORLD);
    }
    
    // 验证数据（仅在rank 1验证）
    if (mpi_rank == 1) {
        std::vector<float> h_recv(num_elements);
        CHECK_CUDA(cudaMemcpy(h_recv.data(), d_recv, data_size_bytes, cudaMemcpyDeviceToHost));
        
        bool correct = true;
        for (size_t i = 0; i < num_elements; ++i) {
            if (std::abs(h_recv[i] - static_cast<float>(0 * 1000 + i)) > 1e-3) {
                correct = false;
                if (i < 10) {
                    fprintf(stderr, "[Rank %d] Verification error at [%zu]: expected %.3f, got %.3f\n",
                            mpi_rank, i, static_cast<float>(0 * 1000 + i), h_recv[i]);
                }
                if (i == 10) break;
            }
        }
        if (!correct) {
            fprintf(stderr, "[Rank %d] Warning: Data verification failed\n", mpi_rank);
        }
    }
    
    // 计算统计信息
    TestResult result;
    double sum = 0.0;
    for (double t : times_ms) {
        sum += t;
    }
    result.avg_time_ms = sum / measure_iters;
    result.min_time_ms = *std::min_element(times_ms.begin(), times_ms.end());
    result.max_time_ms = *std::max_element(times_ms.begin(), times_ms.end());
    
    double variance = 0.0;
    for (double t : times_ms) {
        variance += (t - result.avg_time_ms) * (t - result.avg_time_ms);
    }
    result.stddev_ms = std::sqrt(variance / measure_iters);
    
    // 计算带宽（双向传输，所以数据量翻倍）
    double total_data_bytes = 2.0 * data_size_bytes;  // 双向传输
    result.bandwidth_GBs = (total_data_bytes / 1e9) / (result.avg_time_ms / 1e3);
    
    // 清理
    CHECK_CUDA(cudaFree(d_send));
    CHECK_CUDA(cudaFree(d_recv));
    CHECK_CUDA(cudaStreamDestroy(stream));
    
    return result;
}

int main(int argc, char** argv) {
    // 初始化 MPI
    CHECK_MPI(MPI_Init(&argc, &argv));
    CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank));
    CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &mpi_nranks));
    
    if (mpi_nranks != 2) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Error: This test requires exactly 2 MPI processes\n");
            fprintf(stderr, "Usage: mpirun -np 2 %s <device0> <device1> [data_size_MB] [iterations]\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    
    if (argc < 3) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Usage: mpirun -np 2 %s <device0> <device1> [data_size_MB] [iterations]\n", argv[0]);
            fprintf(stderr, "  device0: GPU ID for rank 0\n");
            fprintf(stderr, "  device1: GPU ID for rank 1\n");
            fprintf(stderr, "  data_size_MB: Data size in MB (default: 100)\n");
            fprintf(stderr, "  iterations: Number of iterations (default: 50)\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    
    int device0 = std::atoi(argv[1]);
    int device1 = std::atoi(argv[2]);
    size_t data_size_MB = (argc >= 4) ? std::atoi(argv[3]) : 100;
    int iterations = (argc >= 5) ? std::atoi(argv[4]) : 50;
    size_t data_size_bytes = data_size_MB * 1024 * 1024;
    
    // 设置GPU
    int my_device = (mpi_rank == 0) ? device0 : device1;
    CHECK_CUDA(cudaSetDevice(my_device));
    
    // 打印GPU信息
    if (mpi_rank == 0) {
        printf("\n========================================\n");
        printf("NCCL P2P Transfer Test\n");
        printf("========================================\n");
    }
    print_gpu_info(my_device);
    
    // 检查P2P访问能力
    if (mpi_rank == 0) {
        check_p2p_access(device0, device1);
    } else {
        check_p2p_access(device1, device0);
    }
    
    // 初始化NCCL
    ncclUniqueId nccl_id;
    if (mpi_rank == 0) {
        CHECK_NCCL(ncclGetUniqueId(&nccl_id));
    }
    CHECK_MPI(MPI_Bcast(&nccl_id, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD));
    
    ncclComm_t nccl_comm;
    CHECK_NCCL(ncclCommInitRank(&nccl_comm, 2, nccl_id, mpi_rank));
    
    if (mpi_rank == 0) {
        printf("GPU Pair: %d <-> %d\n", device0, device1);
        printf("Data Size: %zu MB\n", data_size_MB);
        printf("Iterations: %d\n", iterations);
        printf("========================================\n\n");
    }
    
    // 执行测试
    TestResult result = test_nccl_p2p_transfer(device0, device1, data_size_bytes,
                                               nccl_comm, 5, iterations);
    
    // 输出结果
    if (mpi_rank == 0) {
        printf("\n========================================\n");
        printf("Test Results\n");
        printf("========================================\n");
        printf("Average time:    %.3f ms\n", result.avg_time_ms);
        printf("Min time:         %.3f ms\n", result.min_time_ms);
        printf("Max time:         %.3f ms\n", result.max_time_ms);
        printf("Std deviation:    %.3f ms\n", result.stddev_ms);
        printf("Bandwidth:        %.2f GB/s\n", result.bandwidth_GBs);
        printf("Data size:        %.2f MB\n", data_size_bytes / (1024.0 * 1024.0));
        printf("========================================\n");
    }
    
    // 清理
    CHECK_NCCL(ncclCommDestroy(nccl_comm));
    
    MPI_Finalize();
    return EXIT_SUCCESS;
}

