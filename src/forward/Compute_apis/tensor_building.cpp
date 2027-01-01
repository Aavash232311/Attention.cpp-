//
// Created by avash on 12/5/26.
//

#ifndef CHARACTER_TRANSFORMER_TENSOR_BUILDING_H
#define CHARACTER_TRANSFORMER_TENSOR_BUILDING_H

#include "../../include/tensor.hpp"
#include "api_helper.h"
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

    enum OperationType {
        Add,
        Sub,
        Mul,
        Divide
    };
}



/**
 * @class Tensor_Create
 * @brief Creates a tensor based on different options like zero, ones, normal etc
 *
 * @param ptrShape: Shape vector of the tensor
 * @param offset: The length of the shape
 * @param location: Location (device/host)
 * @param initType: Type of init that we want example zeroes, once's, normal etc.
 * @param dataType: Tensor datatype
 * @param stdDev: Standard deviation (if we want normal init)
 * @param center: Centered around (if we want normal init)
 * @param fill: Fill the values in
 *
 */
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



/**
 * @class Tensor_Get
 * @brief Returns a tensor. Fresh copy pointer.
 *
 * @param handle: which pointer
 * @param dataType: which datatype
 *
 * @warning Tensor_Get is going to return the separate copy of the tensor
 * in CPU side. And then that buffer needs to be freed.
 */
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

template <typename T>
static Tensor<T>* clone_tensor(const Tensor<T>* source) {
    if (source == nullptr)
        return nullptr;

    auto* clone = new Tensor<T>(source->shape, source->location, InitType::Raw);
    const size_t bytes = source->N * sizeof(T);

    const cudaMemcpyKind kind = source->location == DEVICE ? cudaMemcpyDeviceToDevice: cudaMemcpyHostToHost;
    if (const cudaError_t err = cudaMemcpy(clone->get(), source->get(), bytes, kind);
        err != cudaSuccess) {
        delete clone;
        return nullptr;
    }

    return clone;
}

/*
 * @note: In our case for example when we have tensor's inside of the linear.
 * And out API needs to return that we clone it and return it.
 * Remember the lifecycle of those tensor's depend the lifecycle of the linear object itself.
 */
extern "C" void* Tensor_Clone(const void* handle, const int dataType) {
    if (handle == nullptr)
        return nullptr;

    switch (dataType) {
        case Float32:
            return clone_tensor(static_cast<const Tensor<float>*>(handle));
        case Float64:
            return clone_tensor(static_cast<const Tensor<double>*>(handle));
        case Int32:
            return clone_tensor(static_cast<const Tensor<int32_t>*>(handle));
        case Int64:
            return clone_tensor(static_cast<const Tensor<int64_t>*>(handle));
        default:
            return nullptr;
    }
}


extern "C" void* Tensor_Init(const void *ptr, const int *shape, const int shapeOffset, int location, const DataType dataType) {
    if (!ptr || !shape || shapeOffset <= 0 || (location != HOST && location != DEVICE))
        return nullptr;

    const auto shapeVector = std::vector<int>(shape, shape + shapeOffset);

    if (dataType == Float32) {
        // Note I will come back here its doing zero init at first and then. I will have to think through about the tradeoff
        auto* tensor = new Tensor<float>(shapeVector, static_cast<Location>(location), InitType::Raw);
        if (const bool copySuccess = CopyTensorData<float>(tensor, static_cast<const float*>(ptr), location); !copySuccess) {
            delete tensor;
            return nullptr;
        }
        return tensor;
    }else if (dataType == Float64) {
        auto* tensor = new Tensor<double>(shapeVector, static_cast<Location>(location), InitType::Raw);
        if (const bool copySuccess = CopyTensorData<double>(tensor, static_cast<const double*>(ptr), location); !copySuccess) {
            delete tensor;
            return nullptr;
        }
        return tensor;
    }else if (dataType == Int32) {
        auto* tensor = new Tensor<int32_t>(shapeVector, static_cast<Location>(location), InitType::Raw);

        if (!CopyTensorData<int32_t>(tensor, static_cast<const int32_t*>(ptr), location))
        {
            delete tensor;
            return nullptr;
        }
        return tensor;
    }else {
        auto* tensor = new Tensor<int64_t>(shapeVector, static_cast<Location>(location), InitType::Raw);

        if (!CopyTensorData<int64_t>(tensor, static_cast<const int64_t*>(ptr), location))
        {
            delete tensor;
            return nullptr;
        }
        return tensor;
    }

    return nullptr;
}

/**
 * @class Tensor_Destroy
 *
 * @brief Destroys the tensor objects
 *
 * @param  handle: Pointer to the created object
 * @param dataType: what type of tensor was that.
 *
 */
extern "C" void Tensor_Destroy(void* handle, const int dataType) {
    if (handle == nullptr)
        return;

    // this invokes at when .NET calls its destructor.

    switch (dataType) {
        case Float32:
            delete static_cast<Tensor<float>*>(handle);
            break;
        case Float64:
            delete static_cast<Tensor<double>*>(handle);
            break;
        case Int32:
            delete static_cast<Tensor<int32_t>*>(handle);
            break;
        case Int64:
            delete static_cast<Tensor<int64_t>*>(handle);
            break;
        default:
            break;
    }
}

/**
 * @class Dynamic_Tensor_Addition
 *
 * @brief Adds tensors which can be broadcasted.
 *
 * @param  tensor1: Pointer to the created object
 * @param  tensor2: Pointer to the created object
 * @param dataType: what type of tensor was that.
 * @param operationType: what kind of basic math operation do we want to perform.
 *
 */
extern "C" void* Dynamic_Tensor_Addition(
    const void* tensor1,
    const void* tensor2,
    const int dataType,
    const OperationType operationType
    ) {

    const int operation = [&]() {
        switch (operationType) {
            case Add: return 1;
            case Sub: return 2;
            case Mul: return 3;
            case Divide: return 4;
            default: throw std::runtime_error("Unknown operation type");
        }
    }();

    if (!tensor1 || !tensor2)
        return nullptr;

    if (dataType == Float32) {
        auto* t1 = static_cast<const Tensor<float>*>(tensor1);
        auto* t2 = static_cast<const Tensor<float>*>(tensor2);

        return TensorAdd(t1, t2, operation);

    }
    else if (dataType == Float64) {

        auto* t1 = static_cast<const Tensor<double>*>(tensor1);
        auto* t2 = static_cast<const Tensor<double>*>(tensor2);

        return TensorAdd(t1, t2, operation);
    }
    else if (dataType == Int32) {
        auto* t1 = static_cast<const Tensor<int32_t>*>(tensor1);
        auto* t2 = static_cast<const Tensor<int32_t>*>(tensor2);

        return TensorAdd(t1, t2, operation);
    }
    else if (dataType == Int64) {

        auto* t1 = static_cast<const Tensor<int64_t>*>(tensor1);
        auto* t2 = static_cast<const Tensor<int64_t>*>(tensor2);

        return TensorAdd(t1, t2, operation);
    }
    return nullptr;
}



/**
 * @class Tensor_Free
 * @brief When we invoke the Get call this buffer that gives the tensor gets freed here upon the call of des in .NET
 * @note Developer is obsessed
 * @param  ptr: Handle
 */
extern "C" void Tensor_Free(void* ptr) {
    free(ptr);
}


#endif //CHARACTER_TRANSFORMER_TENSOR_BUILDING_H
