//
// Created by avash on 12/5/26.
//

#ifndef CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
#define CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
#include "api_helper.h"
#include "../linear.hpp"
#include "Controlled_apis/foward/linear_api.h"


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
        return GetParameterWeightBiasLinear(static_cast<LinearAPI<float>*>(handle), pType);
    }else if (data_type == Float64_) {
        return GetParameterWeightBiasLinear(static_cast<LinearAPI<double>*>(handle), pType);
    }else {
        throw runtime_error("Unknown data type :(");
    }

}

extern "C" void Free_Linear(void* handle, const float2P dataType) {
    if (handle == nullptr) {
        return;
    }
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

#endif //CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
