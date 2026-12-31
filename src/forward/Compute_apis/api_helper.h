//
// Created by avash on 12/21/26.
//



#ifndef CHARACTER_TRANSFORMER_API_HELPER_H
#define CHARACTER_TRANSFORMER_API_HELPER_H

#include <cuda_runtime.h>
#include "iostream"
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "Controlled_apis/foward/linear_api.h"


extern "C" void AddDynamicKernelFloat(const float* a, const float* b, float* c, int N, int sizeB, int operations);
extern "C" void AddDynamicKernelDouble(const double* a, const double* b, double* c, int N, int sizeB, int operations);
extern "C" void AddDynamicKernelInt(const int* a, const int* b, int* c, int N, int sizeB, int operations);
extern "C" void AddDynamicKernelLong(const int64_t* a, const int64_t* b, int64_t* c, int N, int sizeB, int operations);

extern "C" void* Tensor_Get(void* handle, int dataType);

using namespace std;

inline int AggShapeN(const vector<int> &shape) {
    int N = 1;
    for (const int i : shape) {
        N *= i;
    }

    return N;
}

template <typename T>
static void *GetParameterWeightBiasLinear(
    LinearAPI<T> *linearAPI,
    const string &pType
) {
    if (pType == "weight") {
        return linearAPI->getWeight().get();
    }else if (pType == "bias") {
        return linearAPI->getBias().get();
    }
    throw std::runtime_error("Invalid parameter name");
}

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
        // if already in CPU then again it copies the new instance
        // Note that. I am just marking it. I haven't thought much over here.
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
static Tensor<T>* TensorAdd(const Tensor<T>* tensor1, const Tensor<T>* tensor2, int operationType)  {

    const Tensor<T>* larger = tensor1->N >= tensor2->N ? tensor1 : tensor2;
    auto* result = new Tensor<T>(larger->shape, larger->location, InitType::Raw);

    // in kernel we are considering A is larger than B
    // based on the largeness swap A and B for the kernel sum.
    // I am so new to this kernel please forgive me.

    T* a = nullptr;
    T* b = nullptr;

    const int N = static_cast<int>(larger->N);
    int sizeB;

    if (tensor1->N > tensor2->N) {
        a = tensor1->get();
        b = tensor2->get();
        sizeB = static_cast<int>(tensor2->N);
    }else {
        a = tensor2->get();
        b = tensor1->get();
        sizeB = static_cast<int>(tensor1->N);
    }

    if constexpr (std::is_same_v<T, float>) {
        AddDynamicKernelFloat(a, b, result->get(), N, sizeB, operationType);
    } else if constexpr (std::is_same_v<T, double>) {
        AddDynamicKernelDouble(a, b, result->get(), N, sizeB, operationType);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        AddDynamicKernelInt(a, b, result->get(), N, sizeB, operationType);
    } else if constexpr (std::is_same_v<T, int64_t>) {
        AddDynamicKernelLong(a, b, result->get(), N, sizeB, operationType);
    }

    return result;
}



#endif //CHARACTER_TRANSFORMER_API_HELPER_H
