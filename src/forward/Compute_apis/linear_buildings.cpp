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
}

extern "C" void* Create_Linear(const int fan_in, const int fan_out, const DataType data_type) {
    if (data_type == Int32) {
        return new LinearAPI<int>(fan_in, fan_out);
    }else if (data_type == Int64) {
        return new LinearAPI<long>(fan_in, fan_out);
    }else if (data_type == Float32) {
        return new LinearAPI<float>(fan_in, fan_out);
    }else {
        return new LinearAPI<double>(fan_in, fan_out);
    }
}

extern "C" void* GetLinearTensors(void *handle, const GetTensorType get_tensor_type, const DataType data_type) {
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

    if (data_type == Int32) {
        return GetParameterWeightBiasLinear(static_cast<LinearAPI<int>*>(handle), pType);
    }else if (data_type == Int64) {
        return GetParameterWeightBiasLinear(static_cast<LinearAPI<int>*>(handle), pType);
    }else if (data_type == Float32) {
        return GetParameterWeightBiasLinear(static_cast<LinearAPI<int>*>(handle), pType);
    }else if (data_type == Float64) {
        return GetParameterWeightBiasLinear(static_cast<LinearAPI<int>*>(handle), pType);
    }else {
        throw runtime_error("Unknown data type :(");
    }

}

extern "C" void Free_Linear(void* handle, const DataType dataType) {
    if (handle == nullptr) {
        return;
    }

    if (dataType == Int32) {
        delete static_cast<LinearAPI<int>*>(handle);
        return;
    }else if (dataType == Int64) {
        delete static_cast<LinearAPI<long>*>(handle);
        return;
    } else if (dataType == Float32) {
        delete static_cast<LinearAPI<float>*>(handle);
        return;
    }else if (dataType == Float64) {
        delete static_cast<LinearAPI<double>*>(handle);
        return;
    }else {
        throw std::runtime_error("Unknown data type; :( something wen't wrong.");
    }

}

#endif //CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
