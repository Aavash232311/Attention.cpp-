#include "./tensor.hpp"
#include "../forward/linear.hpp"
#include <cstdint>

static size_t sizeElem(const vector<int> &shape)
{
    size_t count = 1;
    for (const int i : shape)
        count *= i;
    return count;
}

template <typename T>
void Tensor<T>::ZeroInit(const int &val) {
    const size_t count = sizeElem(shape);

    if (location == HOST) {
        for (size_t i = 0; i < N; ++i)
            tensor[i] = val;
    }else {
        T* tempCPU = static_cast<T*>(malloc(count * sizeof(T)));

        for (size_t i = 0; i < count; ++i)
            tempCPU[i] = static_cast<T>(val);

        cudaMemcpy(
            tensor,
            tempCPU,
            count * sizeof(T),
            cudaMemcpyHostToDevice
        );

        free(tempCPU);
    }
}


template <typename T>
Tensor<T>::Tensor(const vector<int> &shape, const Location location, const InitType initType, const float stdDev, const float center, const int fill)
    : shape(shape), location(location)
{
    size_t count = sizeElem(shape);
    this->N = count;

    if (location == HOST) {
        tensor = static_cast<T *>(malloc(N * sizeof(T)));
    }else {
        cudaMalloc((void**)&tensor, count * sizeof(T));
    }

    if (initType == Zero) {
        ZeroInit(0);
    }else if (initType == Ones) {
        ZeroInit(1);
    }
    else if (initType == Normal) {
        NormalInit(stdDev, center);
    }else if (initType == Fill) {
        ZeroInit(fill);
    }

    // cudaMemSet etc might be costly so if we pass in the raw init then nothing.

}

template <typename T>
Tensor<T>::~Tensor()
{
    if (tensor == nullptr)
        return;

    if (this->location == DEVICE)
    {
        const cudaError_t err = cudaFree(tensor);
     //   fprintf(stderr, "cudaFree %p: %s\n", static_cast<void *>(tensor), cudaGetErrorString(err));
    }
    if (this->location == HOST)
    {
        free(tensor);
    }
}

template <typename T>
T *Tensor<T>::get() const
{
    return this->tensor;
}

template <typename T>
Tensor<T> &Tensor<T>::NormalInit(const float stdDev, const float center)
{
    std::mt19937 gen(1234);
    normal_distribution<float> gaussian(center, stdDev);
    // This single kernel launch will be complicated do here
    // Its initialized once from a single instance so just create in CPU and
    // then copy to GPU.

    T *tempCPU = nullptr;
    if (location == DEVICE)
    {
        if (tensor == nullptr) {
            // allocate it here, this was designed to be a different thing anyway
            const size_t count = sizeElem(shape);
            cudaMalloc(&tensor, count * sizeof(T));
        }
        tempCPU = static_cast<T *>(malloc(N * sizeof(T)));
    }

    for (size_t i = 0; i < N; ++i)
    {
        if (location == DEVICE)
        {
            tempCPU[i] = gaussian(gen);
        }
        if (location == HOST)
        {
            tensor[i] = gaussian(gen);
        }
    }

    if (location == DEVICE)
    {
        // copy to tensor as GPU
        cudaMemcpy(tensor, tempCPU, N * sizeof(T), cudaMemcpyHostToDevice);
        free(tempCPU);
    }

    return *this;
}

template class Tensor<float>;
template class Tensor<double>;
template class Tensor<int32_t>;
template class Tensor<int64_t>;
// I am giving operator overloading a pause here for now
