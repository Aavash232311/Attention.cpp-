//
// Created by avash on 12/28/26.
//


#include <curand_kernel.h>
#include <cuda_runtime.h>
#include <memory>
#include <chrono>
#include "linear_api.h"
#include "iostream"
using namespace std;


/*
 * When we are controlling things using a high level language.
 * C++ style approach or functions will not work.
 * Different design choices are there. So I am re-arranging some required
 * designs here. While trying to re-use maximum code as possible.
 */

template <typename T>
LinearAPI<T>::LinearAPI(const int feature_in, const int feature_out): feature_in(feature_in), feature_out(feature_out) {
    device_weight = make_unique<Tensor<T>>(vector<int>{feature_in, feature_out}, DEVICE);
    device_bias = make_unique<Tensor<T>>(vector<int>{feature_out}, DEVICE);
}


template<typename T>
unique_ptr<Tensor<T>> &LinearAPI<T>::getBias() {
    return this->device_bias;
}

template<typename T>
unique_ptr<Tensor<T>> &LinearAPI<T>::getWeight() {
    return this->device_weight;
}




template class LinearAPI<float>;
template class LinearAPI<double>;
template class LinearAPI<int32_t>;
template class LinearAPI<int64_t>;
