//
// Created by avash on 11/27/26.
//

#include "flash_attention_linear.hpp"



void FlashAttentionLinear::linearBackForQKV() {
    // Note:- These task does not have to be sequential but we have that sync call in that wrapper we will let it be as it is.
    // weight backpropagation for Q

    // transpose x that goes into the all
    // three q,k,and v linear.

    lm_head_transpose_h(
        model_params.attention_head.normalized_x,
        model_params.attention_head.normalized_xt,
        batch_size,
        seq_len,
        d_model);

    // for each of the linear layer we need to get the
    // backpropagation done.

    linearBack->backward(
        model_params.attention_head.normalized_x,
        model_params.qUp,
        model_params.attention_head.device_WQ,
        model_params.WqT,
        model_params.attention_head.normalized_xt,
        model_params.d_weight_q,
        model_params.d_bias_q,
        model_params.dqWt,
        false,
        false);

    linearBack->backward(
        model_params.attention_head.normalized_x,
        model_params.kUp,
        model_params.attention_head.device_WK,
        model_params.WkT,
        model_params.attention_head.normalized_xt,
        model_params.d_weight_k,
        model_params.d_bias_k,
        model_params.dkWt,
        false,
        false);

    linearBack->backward(
        model_params.attention_head.normalized_x,
        model_params.vUp,
        model_params.attention_head.device_WV,
        model_params.WvT,
        model_params.attention_head.normalized_xt,
        model_params.d_weight_v,
        model_params.d_bias_v,
        model_params.dvWt,
        false,
        false);

    if (debug)
        pyDebuggerReleaseStage11();
}

void FlashAttentionLinear::copyWeightQKVtoDevice() {
            // from attention pointer has the thing inside of CPU
        // copy them all to GPU

        // K and V are allocated elsewhere just re-using this pointer

        // shape (C, C) -> (C, C) output variable WKT, WqT, WvT
        wt_upstream(model_params.attention_head.device_WK, model_params.WkT, d_model, d_model);
        wt_upstream(model_params.attention_head.device_WQ, model_params.WqT, d_model, d_model);
        wt_upstream(model_params.attention_head.device_WV, model_params.WvT, d_model, d_model); // out shape (d_mdoel, d_model)

        // recalling the shape here

        // dQ = 1/sqrt(dk) G K      shape=(batch_size, num_heads, seq_len, head_dim)
        // dK = 1/sqrt(dk) G^T Q    shape=(batch_size, num_heads, seq_len, head_dim)
        // dV =  P^T G              shape=(batch_size, num_heads, seq_len, head_dim)

        // dQ, dK, dV shape of (batch_size, num_head, seq_len, head_dim) to (batch_size, seq_len, d_model) output vUp, qUp, kUp
        Reform_B_NTH_BTC(model_params.dV, model_params.vUp, batch_size, seq_len, d_model, num_heads, head_dim);
        Reform_B_NTH_BTC(model_params.dQ, model_params.qUp, batch_size, seq_len, d_model, num_heads, head_dim);
        Reform_B_NTH_BTC(model_params.dK, model_params.kUp, batch_size, seq_len, d_model, num_heads, head_dim);

        linearBackForQKV();

        // Problem with this matmul kernel but I will look at it, its been a rough week

        // matrix multiplication, shape BTC, CC, CC
        dl_dh_upstream(model_params.qUp, model_params.WqT, model_params.dqWt, batch_size, seq_len, d_model, d_model, true);
        dl_dh_upstream(model_params.kUp, model_params.WkT, model_params.dkWt, batch_size, seq_len, d_model, d_model, true);

        dl_dh_upstream(model_params.vUp, model_params.WvT, model_params.dvWt, batch_size, seq_len, d_model, d_model, true);

        // pass in the compact shape (B,T,C)
        addThreeTensor(model_params.dqWt, model_params.dkWt, model_params.dvWt, model_params.G_x_hat, batch_size, seq_len, d_model);

        /***
         * @warning the first arguement pointer is modified here.
         * Which might cause confusion and problems but it is what it is.
         *
         */
        layer_norm_backward(
            model_params.attention_head.x,
            model_params.dx,
            model_params.G_x_hat,
            model_params.attention_head.mean_cache,
            model_params.attention_head.std_dev_cache,
            model_params.attention_head.gamma,
            model_params.d_gamma,
            model_params.d_beta,
            batch_size,
            seq_len,
            d_model);


        if (debug)
            pyDebuggerReleaseStage8();

        // my anxiety and lack of sleep has caused be to do many simple mistakes recently :)
        addTwoTensor(
            model_params.dl_dh_output,
            model_params.dx,
            model_params.d_add_residual_output,
            batch_size,
            seq_len,
            d_model);

        // update the embedding gradient
        updateTokenEmbedding(
            model_params.d_add_residual_output,
            model_params.d_embedding,
            model_params.token_id,
            batch_size,
            seq_len,
            d_model,
            vocab_size);

        if (debug)
            pyDebuggerReleaseStage10();
}
