//
// Created by avash on 12/28/26.
//

#ifndef CHARACTER_TRANSFORMER_LINEAR_API_H
#define CHARACTER_TRANSFORMER_LINEAR_API_H

#include "../../../../include/tensor.hpp"


using namespace std;


template <typename T>
class LinearAPI {
    int feature_in;
    int feature_out;

    unique_ptr<Tensor<T>> device_bias;
    unique_ptr<Tensor<T>> device_weight;

public:
    LinearAPI(int feature_in, int feature_out);

    unique_ptr<Tensor<T>>& getWeight();
    unique_ptr<Tensor<T>>& getBias();
};
#endif //CHARACTER_TRANSFORMER_LINEAR_API_H
