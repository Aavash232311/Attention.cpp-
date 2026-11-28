#pragma once

#include <cstdio>


using namespace std;

extern "C" void wt_upstream(float *w, float *wt, int c1, int c2);
extern "C" void dl_dh_upstream(float *detla, float *wt, float *out, int B, int T, int C, int vocab_size, bool sync);
extern "C" void dbias(float *G, float *dbias, int B, int T, int C, bool sync);
extern "C" void dl_dw_upstream(float *deta, float *ht, float *out, int B, int T, int C, int vocab_size);
extern "C" void lm_head_transpose_h(float *h, float *out, int B, int T, int C);
extern "C" void wt_upstream(float *w, float *wt, int d_model, int vocab_size);

class LinearLayerBackpropagation
{

public:
    int batch_size;
    int seq_len;
    int d_model;
    int vocab_size;
    bool debug;
    bool engine_run;

    LinearLayerBackpropagation(
        int batch_size,
        int seq_len,
        int d_model,
        int vocab_size,
        bool debug,
        bool engine_run);

    /**
     * @class LinearLayerBackpropagation
     * @brief backward does the backpropagation for local and upstream gradient in linear layer.
     *
     * @param x The input x, that gets fed into the linear layer
     * @param G The upstream gradient that gets in the Linear
     * @param W The weight that needs to be updated
     * @param Wt The placeholder for the WT to stay
     * @param dw The placeholder for the local gradient dW
     * @param db The placeholder for the bias to be updated
     * @param dx The placeholder for the upstream gradient.
     * @param xt The input x that is transposed
     * @param special_case True only when we are using lm_head. There the shapes are different.
     * @param transpose_x True when you pre-compute transposing x. For example in QKV linear backpropagation single x needs to be transposed.
     *
     * @warning Important Node: The size of these weight might change here.
            For example in the QKV is (C, C) it may differ make sure to pass the right args.

     *@warning Important limitation. I made this only for lm_head and all the QKV linear with shape (C, C). If something custom arg has to be passed between these kernels then this wont work.
     So this helps in reducing number of lines of codes and mistakes.
     */
    void backward(
        float *x,
        float *G,
        float *W,
        float *Wt,
        float *xt,
        float *dw, // local gradient W
        float *db, // local gradient bias
        float *dx, // local gradient x
        const bool special_case = false,
        const bool transpose_x = true) const;
};