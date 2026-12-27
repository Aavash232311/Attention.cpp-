#include <iostream>
#include <cuda_runtime.h>
#include <curand_kernel.h>

using namespace std;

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
    const int sizeB,
    const int operations
) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    if (operations == 1) {
        c[idx] = a[idx] + b[idx % sizeB];
    }else if (operations == 2) {
        c[idx] = a[idx] - b[idx % sizeB];
    }else if (operations == 3) {
        c[idx] = a[idx] * b[idx % sizeB];
    }else {
        c[idx] = a[idx] / b[idx % sizeB];
    }
}

extern "C" {
    void AddDynamicKernelFloat(
        const float* a,
        const float* b,
        float* c,
        const int N,
        const int sizeB,
        const int operations
    ) {
        constexpr int threads = 256;
        const int blocks = (N + threads - 1) / threads;

        DynamicAddKernel<float><<<blocks, threads>>>(
            a, b, c, N, sizeB, operations
        );

        cudaDeviceSynchronize();
    }

    void AddDynamicKernelDouble(
        const double* a,
        const double* b,
        double* c,
        const int N,
        const int sizeB,
        const int operations
    ) {
        constexpr int threads = 256;
        const int blocks = (N + threads - 1) / threads;

        DynamicAddKernel<double><<<blocks, threads>>>(
            a, b, c, N, sizeB, operations
        );

        cudaDeviceSynchronize();
    }

    void AddDynamicKernelInt(
        const int* a,
        const int* b,
        int* c,
        const int N,
        const int sizeB,
        const int operations
    ) {
            constexpr int threads = 256;
            const int blocks = (N + threads - 1) / threads;

            DynamicAddKernel<int32_t><<<blocks, threads>>>(
                a, b, c, N, sizeB, operations
            );

            cudaDeviceSynchronize();
        }

    void AddDynamicKernelLong(
        const int64_t* a,
        const int64_t* b,
        int64_t* c,
        const int N,
        const int sizeB,
        const int operations
    ) {
        constexpr int threads = 256;
        const int blocks = (N + threads - 1) / threads;

        DynamicAddKernel<int64_t><<<blocks, threads>>>(
            a, b, c, N, sizeB, operations
        );

        cudaDeviceSynchronize();
    }
}