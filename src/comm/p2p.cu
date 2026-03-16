// 使用 NCCL 完成 gpu0 -> gpu1 的 point-to-point 传输示例
#include <cuda_runtime.h>
#include <nccl.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_CUDA(call)                                                            \
    do {                                                                            \
        cudaError_t err = (call);                                                   \
        if (err != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err),    \
                    __FILE__, __LINE__);                                            \
            return EXIT_FAILURE;                                                    \
        }                                                                           \
    } while (0)

#define CHECK_NCCL(call)                                                            \
    do {                                                                            \
        ncclResult_t res = (call);                                                  \
        if (res != ncclSuccess) {                                                   \
            fprintf(stderr, "NCCL error %s at %s:%d\n", ncclGetErrorString(res),    \
                    __FILE__, __LINE__);                                            \
            return EXIT_FAILURE;                                                    \
        }                                                                           \
    } while (0)

int main(int argc, char** argv) {
    // 默认：src_dev=0, dst_dev=1, N=1<<20
    int src_dev = 0;
    int dst_dev = 1;
    long long elems_ll = 1LL << 20; // 默认 1M

    if (argc >= 3) {
        src_dev = std::atoi(argv[1]);
        dst_dev = std::atoi(argv[2]);
    }
    if (argc >= 4) {
        elems_ll = std::atoll(argv[3]);
    }

    if (elems_ll <= 0) {
        fprintf(stderr, "元素个数 N 必须为正数\n");
        return EXIT_FAILURE;
    }
    int count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&count));
    if (count < 2) {
        fprintf(stderr, "需要至少两个GPU才能进行 NCCL P2P 传输\n");
        return EXIT_FAILURE;
    }

    if (src_dev < 0 || src_dev >= count || dst_dev < 0 || dst_dev >= count) {
        fprintf(stderr, "非法 device id，当前共有 %d 个 GPU\n", count);
        return EXIT_FAILURE;
    }
    if (src_dev == dst_dev) {
        fprintf(stderr, "src_dev 和 dst_dev 不能相同\n");
        return EXIT_FAILURE;
    }

    const size_t elems = static_cast<size_t>(elems_ll);
    const size_t bytes = elems * sizeof(float);

    // host buffers
    std::vector<float> h_src(elems, 3.14f);
    std::vector<float> h_dst(elems, 0.0f);

    // device buffers
    float* d_src = nullptr;
    float* d_dst = nullptr;

    // init comms for two ranks (0 -> src_dev, 1 -> dst_dev)
    ncclComm_t comms[2];
    int devices[2] = {src_dev, dst_dev};
    CHECK_NCCL(ncclCommInitAll(comms, 2, devices));

    // 创建各自的 stream
    cudaStream_t streams[2];
    CHECK_CUDA(cudaSetDevice(src_dev));
    CHECK_CUDA(cudaStreamCreate(&streams[0]));
    CHECK_CUDA(cudaMalloc(&d_src, bytes));
    CHECK_CUDA(cudaMemcpyAsync(d_src, h_src.data(), bytes, cudaMemcpyHostToDevice, streams[0]));

    CHECK_CUDA(cudaSetDevice(dst_dev));
    CHECK_CUDA(cudaStreamCreate(&streams[1]));
    CHECK_CUDA(cudaMalloc(&d_dst, bytes));
    CHECK_CUDA(cudaMemsetAsync(d_dst, 0, bytes, streams[1]));

    // 创建 event，用于循环测试
    const int warmup_iters = 5;
    const int measure_iters = 50;
    const int total_iters = warmup_iters + measure_iters;

    cudaEvent_t start_evt, stop_evt;
    CHECK_CUDA(cudaSetDevice(src_dev));
    CHECK_CUDA(cudaEventCreate(&start_evt));
    CHECK_CUDA(cudaEventCreate(&stop_evt));

    double sum_ms = 0.0;
    for (int i = 0; i < total_iters; ++i) {
        CHECK_CUDA(cudaEventRecord(start_evt, streams[0]));

        // NCCL 发送/接收：rank0 发送，rank1 接收
        CHECK_NCCL(ncclGroupStart());
        CHECK_NCCL(ncclSend(d_src, (int)elems, ncclFloat, /*destRank=*/1, comms[0], streams[0]));
        CHECK_NCCL(ncclRecv(d_dst, (int)elems, ncclFloat, /*srcRank=*/0, comms[1], streams[1]));
        CHECK_NCCL(ncclGroupEnd());

        CHECK_CUDA(cudaEventRecord(stop_evt, streams[0]));
        CHECK_CUDA(cudaEventSynchronize(stop_evt));

        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start_evt, stop_evt));
        if (i >= warmup_iters) {
            sum_ms += static_cast<double>(ms);
        }
    }

    const double avg_ms = sum_ms / static_cast<double>(measure_iters);
    const double gbps = (bytes / 1e9) / (avg_ms / 1e3); // GB/s

    // 同步并回拷验证
    CHECK_CUDA(cudaSetDevice(src_dev));
    CHECK_CUDA(cudaStreamSynchronize(streams[0]));

    CHECK_CUDA(cudaSetDevice(dst_dev));
    CHECK_CUDA(cudaStreamSynchronize(streams[1]));
    CHECK_CUDA(cudaMemcpy(h_dst.data(), d_dst, bytes, cudaMemcpyDeviceToHost));

    bool ok = true;
    for (size_t i = 0; i < 8 && i < elems; ++i) {
        if (h_dst[i] != h_src[i]) {
            ok = false;
            break;
        }
    }
    printf("NCCL p2p gpu%d->gpu%d %s, N=%zu, avg_time=%.3f ms, bandwidth=%.2f GB/s, sample[0]=%f\n",
           src_dev, dst_dev, ok ? "成功" : "失败", elems, avg_ms, gbps, h_dst[0]);

    // 清理
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaSetDevice(dst_dev));
    CHECK_CUDA(cudaFree(d_dst));

    CHECK_CUDA(cudaSetDevice(src_dev));
    CHECK_CUDA(cudaEventDestroy(start_evt));
    CHECK_CUDA(cudaEventDestroy(stop_evt));

    CHECK_CUDA(cudaStreamDestroy(streams[0]));
    CHECK_CUDA(cudaSetDevice(dst_dev));
    CHECK_CUDA(cudaStreamDestroy(streams[1]));

    CHECK_NCCL(ncclCommDestroy(comms[0]));
    CHECK_NCCL(ncclCommDestroy(comms[1]));

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}