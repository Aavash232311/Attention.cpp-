//
// Created by avash on 12/5/26.
//

#ifndef CHARACTER_TRANSFORMER_TENSOR_BUILDING_H
#define CHARACTER_TRANSFORMER_TENSOR_BUILDING_H

#include "../../include/tensor.hpp"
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

extern "C" float* Tensor_Get(void* handle)
{
    return handle ? static_cast<Tensor<float>*>(handle)->get() : nullptr;
}


extern "C" void* Tensor_NormalInit(void* handle)
{
    // I am still learning, if we pass in same thing that we return then void
    if (handle) {
        auto* t = static_cast<Tensor<float>*>(handle);
        t->NormalInit();
        return t;
    }
    return nullptr;
}



#endif //CHARACTER_TRANSFORMER_TENSOR_BUILDING_H
