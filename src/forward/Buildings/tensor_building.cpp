//
// Created by avash on 12/5/26.
//

#ifndef CHARACTER_TRANSFORMER_TENSOR_BUILDING_H
#define CHARACTER_TRANSFORMER_TENSOR_BUILDING_H

#include "../../include/tensor.hpp"
#include <unordered_map>
#include <cuda_runtime.h>
#include "iostream"

extern "C" void* Tensor_Create(
    const int* ptrShape, const int offset, int location, const int zero_init)
{
    if (!ptrShape || offset <= 0 || (location != HOST && location != DEVICE))
        return nullptr; 

    try {
        return new Tensor<float>(
        std::vector<int>(ptrShape, ptrShape + offset),
            static_cast<Location>(location),
            zero_init != 0
        );
    } catch (...) {
        return nullptr;
    }
}

extern "C" float* Tensor_Get(void* handle) {
    if (!handle)
        return nullptr;

    auto* tensor = static_cast<Tensor<float>*>(handle);

    const size_t bytes = tensor->N * sizeof(float);

    if (tensor->location == DEVICE) {
        auto* ptr = static_cast<float*>(malloc(bytes));

        if (!ptr)
            return nullptr;

        if (const cudaError_t err = cudaMemcpy(ptr,tensor->get(), bytes,cudaMemcpyDeviceToHost); err != cudaSuccess) {
            printf("CUDA copy failed: %s\n",
                   cudaGetErrorString(err));
            free(ptr);
            return nullptr;
        }

        return ptr;
    }

    return tensor->get();
}

extern "C" void Tensor_Free(void* ptr) {
    free(ptr);
}


extern "C" void* Tensor_NormalInit(void* handle)
{
    if (handle) {
        auto* t = static_cast<Tensor<float>*>(handle);
        t->NormalInit();
        return t;
    }
    return nullptr;
}


#endif //CHARACTER_TRANSFORMER_TENSOR_BUILDING_H
