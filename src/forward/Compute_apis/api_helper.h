//
// Created by avash on 12/21/26.
//


#include <cuda_runtime.h>
#include "iostream"
#include <cstdint>
#include <cstring>

#ifndef CHARACTER_TRANSFORMER_API_HELPER_H
#define CHARACTER_TRANSFORMER_API_HELPER_H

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

#endif //CHARACTER_TRANSFORMER_API_HELPER_H
