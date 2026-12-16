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
    const int* ptrShape, const int offset, int location, const int zero_init, DataType dataType)
{
    if (!ptrShape || offset <= 0 || (location != HOST && location != DEVICE))
        return nullptr;

    try {
        if (dataType == Float64) {
            return new Tensor<double>(std::vector<int>(ptrShape, ptrShape + offset),static_cast<Location>(location),zero_init != 0);
        }else if (dataType == Int32) {
            return new Tensor<int32_t>(std::vector<int>(ptrShape, ptrShape + offset),static_cast<Location>(location),zero_init != 0);
        }else if (dataType == Int64) {
            return new Tensor<int64_t>(std::vector<int>(ptrShape, ptrShape + offset),static_cast<Location>(location),zero_init != 0);
        }else {
            return new Tensor<float>(std::vector<int>(ptrShape, ptrShape + offset),static_cast<Location>(location),zero_init != 0);
        }

    } catch (...) {
        return nullptr;
    }
}

template <typename T>
void* copy_tensor_to_host(Tensor<T>* tensor) {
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

extern "C" void* Tensor_Get(void* handle, int dataType) {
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


extern "C" void* Tensor_NormalInit(void* handle, int dataType)
{
    if (!handle)
        return nullptr;

    switch (dataType) {
        case Float32:
            static_cast<Tensor<float>*>(handle)->NormalInit();
            break;
        case Float64:
            static_cast<Tensor<double>*>(handle)->NormalInit();
            break;
        case Int32:
            static_cast<Tensor<int32_t>*>(handle)->NormalInit();
            break;
        case Int64:
            static_cast<Tensor<int64_t>*>(handle)->NormalInit();
            break;
        default:
            return nullptr;
    }

    return handle;
}


#endif //CHARACTER_TRANSFORMER_TENSOR_BUILDING_H
