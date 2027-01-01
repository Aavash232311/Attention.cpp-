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
Tensor<T>* LinearAPI<T>::getBias() {
    return this->device_bias.get();
}

template<typename T>
Tensor<T>* LinearAPI<T>::getWeight() {
    return device_weight.get();
}


template<typename T>
void LinearAPI<T>::AllocateResultantWeightedSum(vector<int> shape) {
    if (weighted_sum_device != nullptr) return;


    weighted_sum_device = make_unique<Tensor<T>>(shape, DEVICE, Normal);

    // if get's initialized only once if not initialized and the buffer gets reused.

}

template <typename T>
Tensor<T>* LinearAPI<T>::forward(Tensor<T> *tensor)  {
    /*
     * It's a weird one. And I am not going to touch the Kernel.
     * It's the least thing that I want to touch due to the complexity.
     * Now that we want to do is extract the shape of the matrices according to the kernel's wrappers definition.
     *
     * Let us consider a linear function Z = Wx + b
     *
     * W and B are the weight and bias term initialized in the linear term
     * Where W = (feature_in, feature_out)
     * And B = (feature_out)
     *
     * ANd then we have the tensor for example of the shape (B,T,C)
     * Then we need to extract few shapes from there to match the definition of the
     * kernel launch itself.
     */
    int M = 0;
    int N = 0;
    int K = 0;

    M = *(tensor->shape.rbegin());
    N = *(tensor->shape.rbegin()) + 1;
    K = feature_out;

    if constexpr (std::is_same_v<T, float>) {
        WeightedSum(tensor->get(), device_weight->get(), device_bias->get(), weighted_sum_device->get(), M * N, K, N);
    } else if constexpr (std::is_same_v<T, double>) {
        weightedSumDouble(tensor->get(), device_weight->get(), device_bias->get(), weighted_sum_device->get(), M * N, K, N);
    }
    // LinearAPI owns this result. The caller receives a non-owning Tensor pointer.
    return weighted_sum_device.get();
}

// template <typename T>
// double *LinearAPI<T>::forward(const double *val)  {
//     weightedSumDouble(val, device_weight->get(), device_bias->get(), weighted_sum_device->get(), batch_size * seq_len, f_in, f_out);
//     return weighted_sum_device;
// }

template<typename T>
LinearAPI<T>::~LinearAPI() {
    // since those tensors are unique pointers no need to free them
}



// template <typename T>
// float *LinearAPI<T>::forward(const float *val) const {
//     // WeightedSum(val, device_weight->get(), device_bias->get(), weighted_sum_device->get(), batch_size * seq_len, f_in, f_out);
//     return weighted_sum_device;
// }


template class LinearAPI<float>;
template class LinearAPI<double>;
