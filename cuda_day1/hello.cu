#include <iostream>
#include <cstdio>

__global__ void helloFromGPU() {
    printf("Hello from CUDA! (Thread index: %d)\n", threadIdx.x);
}

int main() {
    helloFromGPU<<<1, 1>>>();
    cudaDeviceSynchronize();
    return 0;
}