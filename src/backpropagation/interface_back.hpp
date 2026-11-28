#pragma once

#include <cuda_runtime.h>
#include <memory>
#include <cstdio>

#include "./linear_layer_local_and_up.hpp"

#include "../include/utils.hpp"
#include "../include/cache_in.hpp"
#include "../include/cache_out.hpp"
#include "../include/netattention.hpp"


// ----------- Backpropagation ------------------------
extern "C" void upstream_dl_dz(float *actual, float *predicted, float *delta, int B, int T, int C);
// ---- Parameters for our custom background engine -----

/*
    For performance reason we do not move the data between V-RAM and RAM.
    So to reduce the cudaMemcpy we use the globally allocated memory
    To print and debug this in low level code is is equally important
    we create a temp array in CPU to see it.

*/


// The chain rule
class AutoGradEngine
{
protected:
    FlashAttentionPointers model_params{};

    bool debug = true;

    // ------- For utility purpose -------------
    int d_model;
    int vocab_size;
    int num_heads;
    int seq_len;
    int batch_size;
    int head_dim;

    // ---------- Handy methods -----------
    std::unique_ptr<Utility> utils = std::make_unique<Utility>();
    std::unique_ptr<LinearLayerBackpropagation> linearBack;

private:
    // ----------- TEMPORARY DEBUGGER SCRIPT ---------------------

    // B,T,C shape use if you want to see and inspect device
    static void DebugBTCFlatArray3D(
        const float *d_arr,
        int B,
        int T,
        int C // vocab size
    ) ;
    // REMEMBER BESIDE ME NO ONE WILL EVER READ THIS CODE
    // IF ITS DIRTY THEN I WILL HANDLE IT.

    // This is from the endless marching of time
    // from the universe.
    // sure dbias is delta but this won't sum it don't know
    // why did I wrote it like that.
    static void dl_dz_upstream_gradient( // delta
        float *actual,            // (B, T, vocab_size) on device
        float *predicted,         // (B, T, vocab_size) on device
        float *delta,             // (B, T, vocab_size) on device upstream gradient
        int B,
        int T,
        int vocab_size);

public:
    virtual ~AutoGradEngine() = default;

    bool engine_run;
    AutoGradEngine(
        int d_model,
        int vocab_size,
        int num_heads,
        int seq_len,
        int batch_size,
        bool debug,
        bool engine_run);

    // ---------- child methods -----------------

    virtual void opv_upstream_gradient(Tensor4 shape) {}

    virtual void pyDebuggerReleaseStage1() {}
    virtual void pyDebuggerReleaseStage2() {}
    virtual void pyDebuggerReleaseStage3() {}
    virtual void pyDebuggerReleaseStage4() {}
    virtual void pyDebuggerReleaseStage5() {}
    virtual void pyDebuggerReleaseStage6() {}
    virtual void pyDebuggerReleaseStage7() {}
    virtual void pyDebuggerReleaseStage8() {}
    virtual void pyDebuggerReleaseStage9() {}
    virtual void pyDebuggerReleaseStage10() {}
    virtual void pyDebuggerReleaseStage11() {}

    // Backpropagation along Linear layer, Normalization
    virtual void NormLinearNet() {}
    virtual void weightTransposeAttn() {}
    virtual void outputProj() {}

    void backprop(const FlashAttentionPointers &parameters);
};