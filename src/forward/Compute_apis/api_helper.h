//
// Created by avash on 12/21/26.
//


#include <cuda_runtime.h>
#include "iostream"
#include <cstdint>
#include <cstring>

#ifndef CHARACTER_TRANSFORMER_API_HELPER_H
#define CHARACTER_TRANSFORMER_API_HELPER_H


extern "C" void AddDynamicKernel(const float* a, const float* b, float* c, int N, int sizeB);

template <typename T>
static void* copy_tensor_to_host(Tensor<T>* tensor) {
    const size_t bytes = tensor->N * sizeof(T);
    auto* host = static_cast<T*>(malloc(bytes));

    if (!host)
        return nullptr;

    if (tensor->location == DEVICE) {
        // if error then free it null pointer.
        if (const cudaError_t err = cudaMemcpy(host, tensor->get(), bytes,cudaMemcpyDeviceToHost);
            err != cudaSuccess) {
            printf("CUDA copy failed: %s\n", cudaGetErrorString(err));
            free(host);
            return nullptr;
            }
    } else {
        std::memcpy(host, tensor->get(), bytes);
    }

    return host;
}

template <typename T>
static bool CopyTensorData(
    Tensor<T>* tensor,
    const T* ptr,
    const int location
) {
    const size_t bytes = tensor->N * sizeof(T);
    if (location == HOST) {
        std::memcpy(tensor->get(), ptr, bytes);
        return true;
    }

    const cudaError_t err = cudaMemcpy(
        tensor->get(),
        ptr,
        bytes,
        cudaMemcpyHostToDevice
    );

    if (err != cudaSuccess) {
        return false;
    }

    return true;
}

template <typename T>
static T* TensorAdd(const Tensor<T>* tensor1, const Tensor<T>* tensor2)  {
    T* res = nullptr;

    // in kernel we are considering A is larger than B
    // based on the largeness swap A and B for the kernel sum.
    // I am so new to this kernel please forgive me.

    T* a = nullptr;
    T* b = nullptr;

    const int N = std::max(tensor1->N, tensor2->N);
    int sizeB;
    cudaMalloc((void **)&res, N * sizeof(T));

    if (tensor1->N > tensor2->N) {
        a = tensor1->get();
        b = tensor2->get();
        sizeB = static_cast<int>(tensor2->N);
    }else {
        a = tensor2->get();
        b = tensor1->get();
        sizeB = static_cast<int>(tensor1->N);
    }

    AddDynamicKernel(a, b, res, N, sizeB);

    return res;
}

#endif //CHARACTER_TRANSFORMER_API_HELPER_H
