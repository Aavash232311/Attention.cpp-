#include <iostream>
#include <cuda_runtime.h>
#include <curand_kernel.h>



/*
 * I unfold this in this way.
 * A = [a, b, c, d, e, f]
 * B = [g, h, i]
 * C = [a+g, b+h, c+i, a+d, e+h, i+f]
 */
template <typename T>
__global__ static void DynamicAddKernel(
    const T* a,
    const T* b,
    T* c,
    const int N,
    const int sizeB
) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    c[idx] = a[idx] + b[idx % sizeB];
}

extern "C" {
    void AddDynamicKernel(
        const float* a,
        const float* b,
        float* c,
        const int N,
        const int sizeB
    ) {
        constexpr int threads = 256;
        const int blocks = (N + threads - 1) / threads;

        DynamicAddKernel<float><<<blocks, threads>>>(
            a, b, c, N, sizeB
        );

        cudaDeviceSynchronize();
    }
}