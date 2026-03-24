#include <iostream>
#include <vector>
#include <chrono>

void cpu_gemm(float* A, float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

int main() {
    int N = 1024;
    std::vector<float> A(N * N, 1.0f), B(N * N, 2.0f), C(N * N, 0.0f);

    auto start = std::chrono::high_resolution_clock::now();
    cpu_gemm(A.data(), B.data(), C.data(), N);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> diff = end - start;
    std::cout << "CPU GEMM time: " << diff.count() << " seconds" << std::endl;
    return 0;
}
