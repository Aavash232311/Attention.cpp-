//
// Created by avash on 12/28/26.
//


#include <curand_kernel.h>
#include <cuda_runtime.h>
#include <memory>
#include <chrono>
#include "linear_api.h"
#include <cuda_runtime.h>
#include "iostream"
using namespace std;

#include <curand_kernel.h>


/*
 * When we are controlling things using a high level language.
 * C++ style approach or functions will not work.
 * Different design choices are there. So I am re-arranging some required
 * designs here. While trying to re-use maximum code as possible.
 */
template <typename T>
LinearAPI<T>::LinearAPI(const int feature_in, const int feature_out): feature_in(feature_in), feature_out(feature_out) {

    // To improve the kernel performance this is pre-init and then used in the second kernel.
    cudaMalloc(&d_state_weight, feature_in * feature_out * sizeof(curandState));
    cudaMalloc(&d_state_bias, feature_out * sizeof(curandState));

    device_weight = make_unique<Tensor<T>>(vector<int>{feature_in, feature_out}, DEVICE, Normal);
    device_bias = make_unique<Tensor<T>>(vector<int>{feature_out}, DEVICE, Normal);

    // making sure these seeds are different
    const unsigned long seed_1 = static_cast<unsigned long>(
        std::chrono::high_resolution_clock::now()
            .time_since_epoch()
            .count());

    const unsigned long seed_2 = static_cast<unsigned long>(
        std::chrono::high_resolution_clock::now()
            .time_since_epoch()
            .count());

    // we need tow kernal launches here
    if constexpr (std::is_same_v<T, float>) {
        ::KaimingInit(device_weight->get(), d_state_weight,
                      feature_in, feature_out, seed_1);

        ::KaimingInit(device_bias->get(), d_state_bias, 1, feature_out, seed_2);

    }else if (std::is_same_v<T, double>) {
        ::KaimingInitDouble(device_weight->get(), d_state_weight,
                  feature_in, feature_out, seed_1);
        ::KaimingInitDouble(device_bias->get(), d_state_bias, 1, feature_out, seed_2);
    }

}


template<typename T>
unique_ptr<Tensor<T>> &LinearAPI<T>::getBias() {
    return this->device_bias;
}

template<typename T>
unique_ptr<Tensor<T>> &LinearAPI<T>::getWeight() {
    return this->device_weight;
}


template<typename T>
void LinearAPI<T>::AllocateResultantWeightedSum(const int N) {
    if (weighted_sum_device != nullptr) return;
    cudaMalloc((void **)&weighted_sum_device, N);

    // if get's initialized only once if not initialized and the buffer gets reused.

}



// template <typename T>
// float *LinearAPI<T>::forward(const float *val) const {
//     // WeightedSum(val, device_weight->get(), device_bias->get(), weighted_sum_device->get(), batch_size * seq_len, f_in, f_out);
//     return weighted_sum_device;
// }


template class LinearAPI<float>;
template class LinearAPI<double>;