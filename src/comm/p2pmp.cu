/*
 基于MPI的NCCL多进程P2P通信实现。
 用法举例:
   mpirun -np 2 ./p2pmp <src_rank> <dst_rank> <N>
*/
#include <iostream>
#include <vector>
#include <chrono>
#include <nccl.h>
#include <cuda_runtime.h>
#include <mpi.h>

#define CUDACHECK(cmd) do { \
    cudaError_t e = (cmd);  \
    if( e != cudaSuccess ) { \
        std::cerr << "CUDA Err: " << cudaGetErrorString(e) \
                  << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

#define NCCLCHECK(cmd) do { \
    ncclResult_t r = (cmd); \
    if( r != ncclSuccess ) { \
        std::cerr << "NCCL Err: " << ncclGetErrorString(r) \
                  << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
        MPI_Abort(MPI_COMM_WORLD, 2); \
    } \
} while(0)

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    // 获取MPI rank和大小
    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (argc < 4) {
        if (world_rank == 0)
            std::cerr << "Usage: " << argv[0] << " <src_rank> <dst_rank> <N>\n";
        MPI_Finalize();
        return 1;
    }

    int src = std::stoi(argv[1]);
    int dst = std::stoi(argv[2]);
    size_t N = static_cast<size_t>(std::stoll(argv[3]));

    if (src < 0 || dst < 0 || src >= world_size || dst >= world_size || src == dst) {
        if (world_rank == 0)
            std::cerr << "Invalid src/dst specified. world_size=" << world_size << "\n";
        MPI_Finalize();
        return 1;
    }

    // 每个进程绑定一张GPU
    CUDACHECK(cudaSetDevice(world_rank));
    // 生成/广播NCCL ID
    ncclUniqueId id;
    if (world_rank == 0) ncclGetUniqueId(&id);
    MPI_Bcast((void*)&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);

    // 创建NCCL通信器
    ncclComm_t comm;
    NCCLCHECK(ncclCommInitRank(&comm, world_size, id, world_rank));

    // 分配设备内存
    float* d_buf = nullptr;
    CUDACHECK(cudaMalloc(&d_buf, N * sizeof(float)));
    cudaStream_t stream;
    CUDACHECK(cudaStreamCreate(&stream));

    if (world_rank == src) {
        // 初始化发送数据
        std::vector<float> h_data(N, 1.0f);
        CUDACHECK(cudaMemcpy(d_buf, h_data.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    } else if (world_rank == dst) {
        CUDACHECK(cudaMemset(d_buf, 0, N * sizeof(float)));
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // Begin timing only src和dst参与
    double elapsed_ms = 0.0;
    if (world_rank == src || world_rank == dst) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start, stream);

        if (world_rank == src) {
            NCCLCHECK(ncclSend(d_buf, N, ncclFloat, dst, comm, stream));
        } else if (world_rank == dst) {
            NCCLCHECK(ncclRecv(d_buf, N, ncclFloat, src, comm, stream));
        }
        cudaEventRecord(stop, stream);
        cudaEventSynchronize(stop);

        cudaEventElapsedTime(&elapsed_ms, start, stop);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    // 校验正确性（可选）
    if (world_rank == dst) {
        std::vector<float> h_check(N, 0.0f);
        CUDACHECK(cudaMemcpy(h_check.data(), d_buf, N * sizeof(float), cudaMemcpyDeviceToHost));
        bool correct = true;
        for (size_t i = 0; i < std::min((size_t)8, N); ++i) {
            if (std::abs(h_check[i] - 1.0f) > 1e-6) correct = false;
        }
        if (!correct) std::cout << "[Rank " << world_rank << "] Data validation failed!\n";
    }

    // 打印结果
    if (world_rank == src) {
        std::cout << "[Rank " << world_rank << "] Sent " << N << " floats to rank " << dst
                  << " in " << elapsed_ms << " ms" << std::endl;
        double gb = N * sizeof(float) / 1e9;
        std::cout << "[Rank " << world_rank << "] Bandwidth: "
                  << (gb / (elapsed_ms * 1e-3)) << " GB/s" << std::endl;
    }
    if (world_rank == dst) {
        std::cout << "[Rank " << world_rank << "] Received " << N << " floats from rank " << src
                  << " in " << elapsed_ms << " ms" << std::endl;
        double gb = N * sizeof(float) / 1e9;
        std::cout << "[Rank " << world_rank << "] Bandwidth: "
                  << (gb / (elapsed_ms * 1e-3)) << " GB/s" << std::endl;
    }

    // 清理
    cudaStreamDestroy(stream);
    cudaFree(d_buf);
    ncclCommDestroy(comm);
    MPI_Finalize();
    return 0;
}

