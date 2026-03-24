#include <iostream>
#include <vector>
#include <cuda_runtime.h>

// ==========================================================
// 【你的考场】
// 任务：补全这个核函数。
// 提示：
// 1. 计算当前线程负责的 row 和 col
// 2. 检查越界 (如果 row < N 且 col < N)
// 3. 用一个 for 循环计算 A 的第 row 行和 B 的第 col 列的内积
// 4. 将结果写回 C[row * N + col]
// ==========================================================
__global__ void naiveSgemm(float* A, float* B, float* C, int N) {
    // TODO: 在这里写下你的第一段真正的 GPU 算子代码
    int row = blockIdx.y * blockDim.y + threadIdx.y;
}

// ---------------------------------------------------------
// 下面是 Host 端控制代码 (已经为你准备好)
// ---------------------------------------------------------
int main() {
    int N = 1024;
    size_t size = N * N * sizeof(float);

    std::vector<float> h_A(N * N, 1.0f), h_B(N * N, 2.0f), h_C(N * N, 0.0f);
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size); cudaMalloc(&d_B, size); cudaMalloc(&d_C, size);
    cudaMemcpy(d_A, h_A.data(), size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), size, cudaMemcpyHostToDevice);

    // 定义线程块大小：16x16 = 256 个线程/块
    dim3 blockDim(16, 16);
    // 定义网格大小：确保能覆盖整个 1024x1024 矩阵
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x, (N + blockDim.y - 1) / blockDim.y);

    // 记录时间
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);

    // 启动你自己写的 Kernel
    naiveSgemm<<<gridDim, blockDim>>>(d_A, d_B, d_C, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_C.data(), d_C, size, cudaMemcpyDeviceToHost);

    std::cout << "My Naive GEMM Result[0]: " << h_C[0] << " (Expected: 2048)" << std::endl;
    std::cout << "My Naive GEMM Time:      " << ms << " ms" << std::endl;

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}