#pragma once
#include <cstdio>


#include <cuda_runtime.h>

using namespace std;

/**
 * @class AdamWPhysics
 * @brief Momentum and velocity structure for AdamW optimizer, allocate memory in GPU, sets data in float
 *
 *
 * @param N number of float required
 *
 * @warning Do not call this inside of each epoch
 * @author Avash Lamichhane
 *
 */
struct AdamWPhysics
{
public:
    float *m_d;
    float *v_d;

    void init(const int N)
    {
        cudaMalloc(reinterpret_cast<void **>(&m_d), N * sizeof(float));
        cudaMalloc(reinterpret_cast<void **>(&v_d), N * sizeof(float));

        cudaMemset(m_d, 0, N * sizeof(float));
        cudaMemset(v_d, 0, N * sizeof(float));
    }

    ~AdamWPhysics()
    {
        cudaFree(m_d);
        cudaFree(v_d);
    }
};
