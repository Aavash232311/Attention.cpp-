//
// Created by avash on 12/5/26.
//

#ifndef CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
#define CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
#include "api_helper.h"
#include "../linear.hpp"
#include "Controlled_apis/foward/linear_api.h"

extern "C" void* Tensor_Clone(const void* handle, int dataType);

using namespace std;

namespace {
    enum DataType
    {
        Int32,
        Int64,
        Float32,
        Float64,
    };

    enum GetTensorType {
        WEIGHT,
        BIAS
    };

    enum float2P {
        Float32_,
        Float64_,
    };
}

extern "C" void* Create_Linear(const int fan_in, const int fan_out, const float2P data_type) {
    if (data_type == Float32_) {
        return new LinearAPI<float>(fan_in, fan_out);
    }else {
        return new LinearAPI<double>(fan_in, fan_out);
    }
}

extern "C" void* GetLinearTensors(void *handle, const GetTensorType get_tensor_type, const float2P data_type) {
    if (!(handle)) {
        return nullptr;
    }

    const string pType = [&]() {
        switch (get_tensor_type) {
            case WEIGHT: return "weight";
            case BIAS: return "bias";
            default: throw std::runtime_error("Unknown operation type");
        }
    }();
    if (data_type == Float32_) {
        const auto linearInstance = static_cast<LinearAPI<float>*>(handle);
        const auto tensorInstance = Tensor_Clone(pType == "weight" ? linearInstance->getWeight(): linearInstance->getBias(), Float32);
        return tensorInstance;
    }else if (data_type == Float64_) {
        const auto linearInstance = static_cast<LinearAPI<double>*>(handle);
        const auto tensorInstance = Tensor_Clone(pType == "weight" ? linearInstance->getWeight(): linearInstance->getBias(), Float32);
        return tensorInstance;
    }else {
        throw runtime_error("Unknown data type :(");
    }
}


extern "C" void Free_Linear(void* handle, const float2P dataType) {
    if (handle == nullptr) {
        return;
    }

    // here delete all the associated buffer as well.
    // as far as I understand that cudaMalloc() also needs to be deleted when the class is deleted.
    if (dataType == Float32_) {
        delete static_cast<LinearAPI<float>*>(handle);
        return;
    }else if (dataType == Float64_) {
        delete static_cast<LinearAPI<double>*>(handle);
        return;
    }else {
        throw std::runtime_error("Unknown data type; :( something went wrong.");
    }
}

extern "C" void* Forward_Linear(void* tensorHandle, void* linearHandle, const float2P dataType) {
    // here we only support 32 and 64 float.

    /*
     * For example our tensor is of shape (B,T,C)
     * Then the weighted sum resultant shape will be (B, T, feature_out)
     */

    if (tensorHandle == nullptr || linearHandle == nullptr) {
        return nullptr;
    }

    if (dataType == Float32_) {
        auto* linear = static_cast<LinearAPI<float>*>(linearHandle);
        auto* tensor = static_cast<Tensor<float>*>(tensorHandle);
        AllocationHelperForLinearResultantBugger(linear, tensor);

        return Tensor_Clone(linear->forward(tensor), Float32);

    }else if (dataType == Float64_) {
        auto* linear = static_cast<LinearAPI<double>*>(linearHandle);
        auto* tensor = static_cast<Tensor<double>*>(tensorHandle);
        AllocationHelperForLinearResultantBugger(linear, tensor);

        return Tensor_Clone(linear->forward(tensor), Float64);
    }else {
        throw std::runtime_error("Unknown data type :(");
    }

}

#endif //CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
