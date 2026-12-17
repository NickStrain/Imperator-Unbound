// Hardware ceiling probes for the roofline baseline. Driven by roofline_bench.py.
// Prints one JSON object to stdout. Measures only; no tuning.
//
//   VRAM read bandwidth   : streaming read kernel over a large device buffer
//   PCIe H2D bandwidth    : cudaMemcpyAsync from pinned host memory
//   RAM read bandwidth    : OpenMP streaming read over a large host buffer
//   FP16 tensor peak      : cuBLAS GemmEx, FP16 inputs, FP32 accumulate, tensor-op math
//
// Each metric: 3 repeats, each repeat = mean over the inner iterations.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <omp.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static const int REPEATS = 3;

static double median3(double a[3]) {
    double s[3] = {a[0], a[1], a[2]};
    std::sort(s, s + 3);
    return s[1];
}

static void emit_stats(const char* name, double v[3], const char* unit, bool last = false) {
    printf("  \"%s\": {\"median\": %.4f, \"min\": %.4f, \"max\": %.4f, \"unit\": \"%s\", \"repeats\": 3}%s\n",
           name, median3(v), std::min({v[0], v[1], v[2]}), std::max({v[0], v[1], v[2]}), unit, last ? "" : ",");
}

__global__ void read_kernel(const float4* __restrict__ p, size_t n, float* out) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.f;
    for (; i < n; i += stride) {
        float4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5f) out[0] = acc;   // keep the loads alive
}

static float* g_sink = nullptr;

static void measure_vram(double out[3], size_t bytes) {
    float4* buf = nullptr;
    CK(cudaMalloc(&buf, bytes));
    CK(cudaMemset(buf, 1, bytes));
    size_t n = bytes / sizeof(float4);
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    const int blocks = 4096, threads = 256, iters = 20;
    for (int i = 0; i < 3; ++i) read_kernel<<<blocks, threads>>>(buf, n, g_sink);  // warm-up
    CK(cudaDeviceSynchronize());
    for (int r = 0; r < REPEATS; ++r) {
        CK(cudaEventRecord(t0));
        for (int i = 0; i < iters; ++i) read_kernel<<<blocks, threads>>>(buf, n, g_sink);
        CK(cudaEventRecord(t1));
        CK(cudaEventSynchronize(t1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        out[r] = (double)bytes * iters / (ms / 1e3) / 1e9;   // GB/s
    }
    CK(cudaEventDestroy(t0)); CK(cudaEventDestroy(t1));
    CK(cudaFree(buf));
}

static void measure_pcie_h2d(double out[3], size_t bytes) {
    void* host = nullptr;
    CK(cudaMallocHost(&host, bytes));
    memset(host, 1, bytes);
    void* dev = nullptr;
    CK(cudaMalloc(&dev, bytes));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    const int iters = 10;
    for (int i = 0; i < 2; ++i) CK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
    for (int r = 0; r < REPEATS; ++r) {
        CK(cudaEventRecord(t0, s));
        for (int i = 0; i < iters; ++i) CK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, s));
        CK(cudaEventRecord(t1, s));
        CK(cudaEventSynchronize(t1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        out[r] = (double)bytes * iters / (ms / 1e3) / 1e9;
    }
    CK(cudaEventDestroy(t0)); CK(cudaEventDestroy(t1));
    CK(cudaStreamDestroy(s));
    CK(cudaFree(dev));
    CK(cudaFreeHost(host));
}

static void measure_ram(double out[3], size_t bytes) {
    size_t n = bytes / sizeof(double);
    double* buf = (double*)aligned_alloc(64, bytes);
    for (size_t i = 0; i < n; ++i) buf[i] = 1.0;
    volatile double sink = 0.0;
    const int iters = 5;
    for (int r = 0; r < REPEATS; ++r) {
        double total = 0.0;
        double t0 = omp_get_wtime();
        for (int i = 0; i < iters; ++i) {
            double acc = 0.0;
            #pragma omp parallel for reduction(+:acc) schedule(static)
            for (size_t j = 0; j < n; ++j) acc += buf[j];
            total += acc;
        }
        double dt = omp_get_wtime() - t0;
        sink = total;
        out[r] = (double)bytes * iters / dt / 1e9;   // GB/s
    }
    free(buf);
}

static void measure_fp16_tensor(double out[3], int N) {
    cublasHandle_t h;
    CK(cudaSetDevice(0));
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); exit(1); }
    cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH);
    half *A, *B, *C;
    size_t el = (size_t)N * N;
    CK(cudaMalloc(&A, el * sizeof(half)));
    CK(cudaMalloc(&B, el * sizeof(half)));
    CK(cudaMalloc(&C, el * sizeof(half)));
    CK(cudaMemset(A, 0x3c, el * sizeof(half)));
    CK(cudaMemset(B, 0x3c, el * sizeof(half)));
    const float alpha = 1.f, beta = 0.f;
    auto gemm = [&]() {
        cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
            &alpha, A, CUDA_R_16F, N, B, CUDA_R_16F, N, &beta, C, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasGemmEx failed (%d)\n", (int)st); exit(1); }
    };
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    const int iters = 20;
    for (int i = 0; i < 3; ++i) gemm();
    CK(cudaDeviceSynchronize());
    for (int r = 0; r < REPEATS; ++r) {
        CK(cudaEventRecord(t0));
        for (int i = 0; i < iters; ++i) gemm();
        CK(cudaEventRecord(t1));
        CK(cudaEventSynchronize(t1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        double flops = 2.0 * N * (double)N * N * iters;
        out[r] = flops / (ms / 1e3) / 1e12;   // TFLOP/s
    }
    CK(cudaEventDestroy(t0)); CK(cudaEventDestroy(t1));
    cublasDestroy(h);
    CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
}

int main() {
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    CK(cudaMalloc(&g_sink, sizeof(float)));

    // Probe buffer: 1 GiB, far larger than the 32 MB L2 so the read goes to DRAM.
    const size_t vram_probe = (size_t)1 << 30;
    const size_t pcie_probe = (size_t)1 << 30;
    const size_t ram_probe  = (size_t)2 << 30;
    const int gemm_n = 8192;

    double vram[3], pcie[3], ram[3], fp16[3];
    measure_vram(vram, vram_probe);
    measure_pcie_h2d(pcie, pcie_probe);
    measure_ram(ram, ram_probe);
    measure_fp16_tensor(fp16, gemm_n);

    printf("{\n");
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"compute_capability\": \"%d.%d\",\n", prop.major, prop.minor);
    printf("  \"vram_total_mib\": %.0f,\n", total_b / 1048576.0);
    printf("  \"vram_free_at_start_mib\": %.0f,\n", free_b / 1048576.0);
    printf("  \"omp_threads\": %d,\n", omp_get_max_threads());
    printf("  \"probe_sizes_bytes\": {\"vram\": %zu, \"pcie_h2d\": %zu, \"ram\": %zu, \"gemm_n\": %d},\n",
           vram_probe, pcie_probe, ram_probe, gemm_n);
    emit_stats("vram_read_gbps", vram, "GB/s");
    emit_stats("pcie_h2d_gbps", pcie, "GB/s");
    emit_stats("ram_read_gbps", ram, "GB/s");
    emit_stats("fp16_tensor_tflops", fp16, "TFLOP/s", true);
    printf("}\n");
    CK(cudaFree(g_sink));
    return 0;
}
