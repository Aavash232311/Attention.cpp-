//
// Created by avash on 12/28/26.
//

#pragma once

#include "../../../../include/tensor.hpp"

extern "C" void KaimingInit(float *arr, curandState *state, int x, int y, unsigned long seed);
extern "C" void KaimingInitDouble(double *arr, curandState *state, int x, int y, unsigned long seed);
extern "C" void WeightedSum(float *x, float *w, float *b, float *c, int M, int K, int N);
extern "C" void weightedSumDouble(double *x, double *w, double *b, double *c, int M, int K, int N);

using namespace std;


template <typename T>
class LinearAPI {

public:
    int feature_in;
    int feature_out;

    curandState *d_state_weight{};
    curandState *d_state_bias{};

    unique_ptr<Tensor<T>> device_bias;
    unique_ptr<Tensor<T>> device_weight;

    unique_ptr<Tensor<T>> weighted_sum_device = nullptr;

    LinearAPI(int feature_in, int feature_out);

    Tensor<T>* getWeight();
    Tensor<T>* getBias();
    void AllocateResultantWeightedSum(vector<int> shape);

    ~LinearAPI();

    Tensor<T>* forward(Tensor<T> *tensor);


    // float *forward(const float *val) const;
};

