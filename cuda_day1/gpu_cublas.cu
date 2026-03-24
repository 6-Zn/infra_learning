#include <iostream>
#include <vector>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}

#define CHECK_CUBLAS(call) { \
    cublasStatus_t err = call; \
    if (err != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS Error Code: " << err \
                  << " at line " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}

int main() {
    int N = 1024;
    size_t size = N * N * sizeof(float);

    std::vector<float> h_A(N * N, 1.0f), h_B(N * N, 2.0f), h_C(N * N, 0.0f);
    float *d_A, *d_B, *d_C;
    
    CHECK_CUDA(cudaMalloc(&d_A, size));
    CHECK_CUDA(cudaMalloc(&d_B, size));
    CHECK_CUDA(cudaMalloc(&d_C, size));

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_C, 0, size)); 

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    float alpha = 1.0f, beta = 0.0f;

    // ---------------------------------------------------------
    // 引入专业秒表：CUDA Events
    // ---------------------------------------------------------
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // 记录开始时间（打点）
    CHECK_CUDA(cudaEventRecord(start));
    
    // 执行矩阵乘法 (只测纯计算时间，不包含内存拷贝)
    CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, 
                             &alpha, d_A, N, d_B, N, &beta, d_C, N));

    // 记录结束时间（打点）
    CHECK_CUDA(cudaEventRecord(stop));
    
    // 强制 CPU 等待 stop 事件完成
    CHECK_CUDA(cudaEventSynchronize(stop));

    // 计算毫秒数
    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    // ---------------------------------------------------------

    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, size, cudaMemcpyDeviceToHost));

    std::cout << "========================================" << std::endl;
    std::cout << "GPU cuBLAS Result[0]: " << h_C[0] << " (Expected: 2048)" << std::endl;
    std::cout << "GPU Compute Time:     " << milliseconds << " ms" << std::endl;
    std::cout << "========================================" << std::endl;

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaFree(d_A)); CHECK_CUDA(cudaFree(d_B)); CHECK_CUDA(cudaFree(d_C));
    
    return 0;
}