//
// Created by avash on 12/5/26.
//

#ifndef CHARACTER_TRANSFORMER_AUTOGRAPH_HPP
#define CHARACTER_TRANSFORMER_AUTOGRAPH_HPP

#include "iostream"
#include "../include/tensor.hpp"

using namespace std;


// Note: This is paused for something, I need to think through
enum GradientType {
    Local,
    Upstream
};


// gradient buffer
template <typename T>
class Gradients {
public:
    std::unique_ptr<Tensor<T>> tensor;
    GradientType gradientType;

    explicit Gradients(const vector<int>& n, const GradientType type = Local): gradientType(type) {
        tensor = make_unique<Tensor<T>>(n, DEVICE);
    }

};

template <typename T>
class Node {
public:
    // current tensor
    unique_ptr<Tensor<T>>* current;

    // upstream and local gradients
    Gradients<T> UPSTREAM;
    vector<Gradients<T>> LOCALS;

    // next tensor pointing to the upstream
    unique_ptr<Tensor<T>>* next;

    Node(unique_ptr<Tensor<T>>* current, Gradients<T> UPSTREAM, vector<Gradients<T>> LOCALS) : current(current),
        UPSTREAM(UPSTREAM), LOCALS(LOCALS), next(nullptr) {
    }
};

class Autograph {

};


#endif //CHARACTER_TRANSFORMER_AUTOGRAPH_HPP
