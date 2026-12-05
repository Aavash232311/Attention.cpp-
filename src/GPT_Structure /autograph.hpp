//
// Created by avash on 12/5/26.
//

#ifndef CHARACTER_TRANSFORMER_AUTOGRAPH_HPP
#define CHARACTER_TRANSFORMER_AUTOGRAPH_HPP

#include "iostream"
#include "../include/tensor.hpp"

using namespace std;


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

template <typename T, typename U>
class Node {
public:
    std::unique_ptr<T> ml_component;
};

class Autograph {

};


#endif //CHARACTER_TRANSFORMER_AUTOGRAPH_HPP
