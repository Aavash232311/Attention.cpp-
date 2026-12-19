//
// Created by avash on 12/5/26.
//

#ifndef CHARACTER_TRANSFORMER_TENSOR_BUILDING_H
#define CHARACTER_TRANSFORMER_TENSOR_BUILDING_H

#include "../../include/tensor.hpp"
#include <unordered_map>
#include <cuda_runtime.h>
#include "iostream"
#include <cstdint>
#include <cstring>

namespace {
    enum DataType
    {
        Int32,
        Int64,
        Float32,
        Float64,
    };
};


extern "C" void* Tensor_Create(
    const int* ptrShape, const int offset, int location, const InitType initType, const DataType dataType, const float stdDev, const float center, const int fill = 1)
{
    if (!ptrShape || offset <= 0 || (location != HOST && location != DEVICE))
        return nullptr;

    try {

        if (dataType == Float64) {
            return new Tensor<double>(std::vector<int>(ptrShape, ptrShape + offset),static_cast<Location>(location),initType, stdDev, center, fill);
        }else if (dataType == Int32) {
            return new Tensor<int32_t>(std::vector<int>(ptrShape, ptrShape + offset),static_cast<Location>(location),initType, stdDev, center, fill);
        }else if (dataType == Int64) {
            return new Tensor<int64_t>(std::vector<int>(ptrShape, ptrShape + offset),static_cast<Location>(location),initType, stdDev, center, fill);
        }else {
            return new Tensor<float>(std::vector<int>(ptrShape, ptrShape + offset),static_cast<Location>(location),initType, stdDev, center, fill);
        }




    } catch (...) {
        return nullptr;
    }
}

template <typename T>
static void* copy_tensor_to_host(Tensor<T>* tensor) {
    const size_t bytes = tensor->N * sizeof(T);
    auto* host = static_cast<T*>(malloc(bytes));
    if (!host)
        return nullptr;

    if (tensor->location == DEVICE) {
        if (const cudaError_t err = cudaMemcpy(host, tensor->get(), bytes,
                                               cudaMemcpyDeviceToHost);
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

extern "C" void* Tensor_Get(void* handle, const int dataType) {
    if (!handle)
        return nullptr;

    switch (dataType) {
        case Float32:
            return copy_tensor_to_host(static_cast<Tensor<float>*>(handle));
        case Float64:
            return copy_tensor_to_host(static_cast<Tensor<double>*>(handle));
        case Int32:
            return copy_tensor_to_host(static_cast<Tensor<int32_t>*>(handle));
        case Int64:
            return copy_tensor_to_host(static_cast<Tensor<int64_t>*>(handle));
        default:
            return nullptr;
    }
}

extern "C" void Tensor_Free(void* ptr) {
    free(ptr);
}


#endif //CHARACTER_TRANSFORMER_TENSOR_BUILDING_H
