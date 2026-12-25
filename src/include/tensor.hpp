#pragma once

#include <iosfwd>
#include <vector>
#include <memory>
#include <random>
#include <tuple>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <unordered_map>
#include <cuda_runtime.h>
#include <curand_kernel.h>

using namespace std;

enum Location
{
    HOST,
    DEVICE
};

enum InitType
{
    Zero,
    Ones,
    Rand,
    Normal,
    Fill,
    Raw
};
// Minimal tensor
template <typename T>
class Tensor
{
private:
    T *tensor = nullptr;

    Tensor<T>& NormalInit(float stdDev = 0.9f, float center=0.0f);

public:
    vector<int> shape;
    Location location;
    size_t N = 1;

    explicit Tensor(const vector<int> &shape, Location location, InitType initType = Zero, float stdDev = 0.9f, float center=0.0f, int fill=0);
    Tensor(const Tensor &) = delete;
    Tensor &operator=(const Tensor &) = delete;

    // The owner must stay alive while its pointer is being used.
    explicit operator T *() &
    {
        return tensor;
    }

    void ZeroInit(const int&) ;

    explicit operator T *() && = delete;
    ~Tensor();

    T *get() const;
};