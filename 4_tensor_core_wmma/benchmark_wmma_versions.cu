#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

#include <cuda_runtime.h>

#include "common/common.h"
#include "common/cuda_timer.h"
#include "common/matrix.h"

void hgemm_wmma_m16n16k16_naive(half *A, half *B, half *C, int M, int N, int K);
void hgemm_wmma_m16n16k16_mma4x2(half *A, half *B, half *C, int M, int N, int K);
void hgemm_wmma_m16n16k16_mma4x2_warp2x4(half *A, half *B, half *C, int M, int N, int K);
void hgemm_wmma_m16n16k16_mma4x2_warp2x4_dbuf_async(half *A, half *B, half *C, int M, int N, int K);

namespace
{

struct DiffStats
{
    double max_diff = 0.0;
    double avg_diff = 0.0;
};

struct BenchmarkStats
{
    std::string name;
    double warmup_ms = 0.0;
    double profile_ms = 0.0;
    double tflops = 0.0;
    DiffStats diff;
};

struct BenchmarkConfig
{
    int M = 4096;
    int N = 4096;
    int K = 4096;
    int warmup_iterations = 10;
    int profiling_iterations = 50;
    int sleep_ms = 100;
    bool enable_check = true;
};

BenchmarkConfig parse_args(int argc, char **argv)
{
    BenchmarkConfig config;
    if (argc > 1)
        config.M = std::atoi(argv[1]);
    if (argc > 2)
        config.N = std::atoi(argv[2]);
    if (argc > 3)
        config.K = std::atoi(argv[3]);
    if (argc > 4)
        config.warmup_iterations = std::atoi(argv[4]);
    if (argc > 5)
        config.profiling_iterations = std::atoi(argv[5]);
    if (argc > 6)
        config.enable_check = std::atoi(argv[6]) != 0;

    HGEMM_CHECK_GT(config.M, 0);
    HGEMM_CHECK_GT(config.N, 0);
    HGEMM_CHECK_GT(config.K, 0);
    HGEMM_CHECK_GT(config.warmup_iterations, 0);
    HGEMM_CHECK_GT(config.profiling_iterations, 0);
    HGEMM_CHECK_EQ(config.M % 128, 0);
    HGEMM_CHECK_EQ(config.N % 128, 0);
    HGEMM_CHECK_EQ(config.K % 16, 0);
    return config;
}

double calc_tflops(int M, int N, int K, double time_ms)
{
    return static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) * 2.0 * 1e-12 /
           (time_ms * 1e-3);
}

void cublas_tensor_op(cublasHandle_t handle, half *A, half *B, half *C, int M, int N, int K)
{
    half alpha = 1.0;
    half beta = 0.0;
    HGEMM_CHECK_CUBLAS_ERROR(cublasGemmEx(handle,
                                          CUBLAS_OP_N,
                                          CUBLAS_OP_N,
                                          N, M, K,
                                          &alpha,
                                          B, CUDA_R_16F, N,
                                          A, CUDA_R_16F, K,
                                          &beta,
                                          C, CUDA_R_16F, N,
                                          CUBLAS_COMPUTE_16F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

DiffStats compute_diff(Matrix *lhs, Matrix *rhs)
{
    HGEMM_CHECK(lhs);
    HGEMM_CHECK(rhs);
    HGEMM_CHECK_EQ(lhs->getElemNum(), rhs->getElemNum());

    DiffStats diff_stats;
    for (size_t i = 0; i < lhs->getElemNum(); ++i)
    {
        const double diff = std::abs(__half2float(lhs->getHostPtr()[i]) - __half2float(rhs->getHostPtr()[i]));
        diff_stats.max_diff = std::max(diff_stats.max_diff, diff);
        diff_stats.avg_diff += diff;
    }
    diff_stats.avg_diff /= static_cast<double>(lhs->getElemNum());
    return diff_stats;
}

template <typename Func>
BenchmarkStats run_case(const std::string &name, Func &&func, Matrix *A, Matrix *B, Matrix *C, Matrix *base,
                        const BenchmarkConfig &config)
{
    HGEMM_CHECK(A);
    HGEMM_CHECK(B);
    HGEMM_CHECK(C);
    HGEMM_CHECK(base);

    CudaTimer timer;
    BenchmarkStats stats;
    stats.name = name;

    usleep(config.sleep_ms * 1000);
    C->memSetDevice();
    HGEMM_CHECK_CUDART_ERROR(cudaDeviceSynchronize());

    timer.start();
    for (int i = 0; i < config.warmup_iterations; ++i)
    {
        func(A->getDevPtr(), B->getDevPtr(), C->getDevPtr(), config.M, config.N, config.K);
    }
    HGEMM_CHECK_CUDART_ERROR(cudaGetLastError());
    stats.warmup_ms = static_cast<double>(timer.end()) / static_cast<double>(config.warmup_iterations);

    timer.start();
    for (int i = 0; i < config.profiling_iterations; ++i)
    {
        func(A->getDevPtr(), B->getDevPtr(), C->getDevPtr(), config.M, config.N, config.K);
    }
    HGEMM_CHECK_CUDART_ERROR(cudaGetLastError());
    stats.profile_ms = static_cast<double>(timer.end()) / static_cast<double>(config.profiling_iterations);
    stats.tflops = calc_tflops(config.M, config.N, config.K, stats.profile_ms);

    if (config.enable_check)
    {
        C->moveToHost();
        stats.diff = compute_diff(C, base);
    }
    return stats;
}

void print_usage(const char *program)
{
    std::printf("Usage: %s [M N K warmup_iters profile_iters check]\n", program);
    std::printf("  Constraints: M %% 128 == 0, N %% 128 == 0, K %% 16 == 0\n");
}

} // namespace

int main(int argc, char **argv)
{
    if (argc > 1 && std::string(argv[1]) == "--help")
    {
        print_usage(argv[0]);
        return 0;
    }

    const BenchmarkConfig config = parse_args(argc, argv);

    int device = 0;
    cudaDeviceProp props{};
    HGEMM_CHECK_CUDART_ERROR(cudaGetDevice(&device));
    HGEMM_CHECK_CUDART_ERROR(cudaGetDeviceProperties(&props, device));

    HLOG("Benchmark config: M=%d, N=%d, K=%d, warmup=%d, profile=%d, check=%d", config.M, config.N, config.K,
         config.warmup_iterations, config.profiling_iterations, static_cast<int>(config.enable_check));
    HLOG("GPU: %s, SMs: %d, capability: %d.%d", props.name, props.multiProcessorCount, props.major, props.minor);

    Matrix A(config.M, config.K, "Matrix A");
    Matrix B(config.K, config.N, "Matrix B");
    Matrix C(config.M, config.N, "Matrix C");
    Matrix base(config.M, config.N, "Matrix Base");

    cublasHandle_t handle = nullptr;
    HGEMM_CHECK_CUBLAS_ERROR(cublasCreate(&handle));
    HGEMM_CHECK_CUBLAS_ERROR(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));

    CudaTimer setup_timer;
    setup_timer.start();
    cublas_tensor_op(handle, A.getDevPtr(), B.getDevPtr(), base.getDevPtr(), config.M, config.N, config.K);
    const double base_setup_ms = setup_timer.end();
    base.moveToHost();
    HLOG("cuBLAS reference generated in %.3f ms", base_setup_ms);

    std::vector<BenchmarkStats> results;
    results.reserve(5);

    results.emplace_back(run_case("cublas_tensor_op",
                                  [&](half *lhs, half *rhs, half *dst, int M, int N, int K) {
                                      cublas_tensor_op(handle, lhs, rhs, dst, M, N, K);
                                  },
                                  &A, &B, &C, &base, config));
    results.emplace_back(run_case("v1_naive", hgemm_wmma_m16n16k16_naive, &A, &B, &C, &base, config));
    results.emplace_back(run_case("v2_mma4x2", hgemm_wmma_m16n16k16_mma4x2, &A, &B, &C, &base, config));
    results.emplace_back(run_case("v3_warp2x4", hgemm_wmma_m16n16k16_mma4x2_warp2x4, &A, &B, &C, &base, config));
    results.emplace_back(run_case("v4_dbuf_async", hgemm_wmma_m16n16k16_mma4x2_warp2x4_dbuf_async,
                                  &A, &B, &C, &base, config));

    HGEMM_CHECK_CUBLAS_ERROR(cublasDestroy(handle));

    const double v1_time_ms = results[1].profile_ms;
    const double cublas_time_ms = results[0].profile_ms;

    std::printf("\n%-18s %12s %12s %12s %12s %14s %14s\n",
                "Kernel", "Warmup(ms)", "Avg(ms)", "TFLOPS", "vs_v1", "Max diff", "Avg diff");
    std::printf("%s\n",
                "---------------------------------------------------------------------------------------------------");
    for (const auto &result : results)
    {
        const double speedup_vs_v1 = v1_time_ms / result.profile_ms;
        std::printf("%-18s %12.3f %12.3f %12.3f %12.3fx %14.6f %14.6f\n",
                    result.name.c_str(), result.warmup_ms, result.profile_ms, result.tflops, speedup_vs_v1,
                    result.diff.max_diff, result.diff.avg_diff);
    }

    std::printf("\nReference: cuBLAS avg %.3f ms, v1 avg %.3f ms\n", cublas_time_ms, v1_time_ms);
    std::printf("Example: %s 4096 4096 4096 10 50 1\n", argv[0]);
    return 0;
}
