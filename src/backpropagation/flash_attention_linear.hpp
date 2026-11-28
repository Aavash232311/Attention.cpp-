#pragma once

#include "../include/utils.hpp"
#include <memory>

#include "./interface_back.hpp"

using namespace std;

extern "C" void Reform_B_NTH_BTC(float *arr, float *out, int batch_size, int seq_len, int d_model, int num_head, int head_dim);
extern "C" void addThreeTensor(float *A, float *B, float *C, float *Out, int batch_size, int seq_len, int d_model);
extern "C" void layer_norm_backward(float *x, float *dx, float *G, float *mc, float *sdc, float *gamma, float *, float *, int B, int T, int C);
extern "C" void addTwoTensor(float *A, float *B, float *Out, int batch_size, int seq_len, int d_model);
extern "C" void updateTokenEmbedding(float *G, float *, int *token_ids, int batch_size, int seq_len, int d_model, int vocab_size);


class FlashAttentionLinear : virtual public AutoGradEngine
{

private:
    /**
     * @brief calculates the gradient along QKV for all the weight and biases.
     * @bug         Note: ISSUE
        dQ, dK, dV are each upstream gradient for
        d_weight and dbias for QKV after that we sum the weights
        for the layer norm. And that's how the chain gets completed
     */
    void linearBackForQKV();
    void copyWeightQKVtoDevice();
    bool engine_run{};

public:
    FlashAttentionLinear(const int d_model, const int vocab_size, const int num_heads,
                         const int seq_len, const int batch_size, const bool debug, const bool engine_run)
        : AutoGradEngine(d_model, vocab_size, num_heads, seq_len, batch_size, debug, engine_run)
    {
    }

    /*
        Shape note:

        Shape dK: (batch_size, num_heads, seq_len, head_dim)
        Shape dQ: (batch_size, num_heads, seq_len, head_dim)
        Shape dV: (batch_size, num_heads, seq_len, head_dim)

        Shape W's   : (d_model, d_model)
        Shape Wts  : (d_model, d_model)

        We already have the transpose kernel here.
        Not sure to re-use that kernel or write a new one reading in a transpose way, too old for that.


    */

    void weightTransposeAttn() override
    {
        this->copyWeightQKVtoDevice();
    }

    void NormLinearNet() override
    {
        this->weightTransposeAttn();
    }
};