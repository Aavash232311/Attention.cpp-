//
// Created by avash on 11/27/26.
//

#include "linear_layer_local_and_up.hpp"


LinearLayerBackpropagation::LinearLayerBackpropagation(const int batch_size, const int seq_len, const int d_model, const int vocab_size, const bool debug, const bool engine_run)
    : batch_size(batch_size), seq_len(seq_len), d_model(d_model), vocab_size(vocab_size), debug(false),
      engine_run(engine_run) {
}


void LinearLayerBackpropagation::backward(
    float *x,
    float *G,
    float *W,
    float *Wt,
    float *xt,
    float *dw, // local gradient W
    float *db, // local gradient bias
    float *dx, // local gradient x
    const bool special_case,
    const bool transpose_x
 ) const {
    // Considering a linear layer: z = wx + b;

    // First step transpose x

    if (transpose_x)
    {
        lm_head_transpose_h(
            x,
            xt,
            batch_size,
            seq_len,
            d_model);
    }

    if (special_case)
    {
        // These are not in sync, one does not rely on another.
        dl_dw_upstream(
            xt,
            G,
            dw,
            batch_size,
            seq_len,
            d_model,
            vocab_size);
    }
    else
    {
        dl_dw_upstream(
            xt,
            G,
            dw,
            batch_size,
            seq_len,
            d_model,
            d_model); // weight is (C, C here)
    }

    dbias(
        G,
        db,
        batch_size,
        seq_len,
        special_case ? vocab_size : d_model,
        false);

    if (special_case)
    {
        wt_upstream(
            W,
            Wt,
            d_model,
            vocab_size);
    }
    else
    {
        // don't judge on how bad of a programmer I am
        // I am solving today problem here.
        wt_upstream(
            W,
            Wt,
            d_model,
            d_model);
    }

    // // upstream gradient that flows up
    dl_dh_upstream(G,
                   Wt,
                   dx, // upstream grad dx
                   batch_size,
                   seq_len,
                   d_model,
                   special_case ? vocab_size : d_model,
                   true);
}
