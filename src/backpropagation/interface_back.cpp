//
// Created by avash on 11/27/26.
//

#include "interface_back.hpp"


template <typename PrintFunc>
static void DebugBuffer(size_t count, PrintFunc print)
{
    auto *temp = new float[count];

    // Fill temp somehow (e.g. cudaMemcpy)

    print(temp, count);

    delete[] temp;
}

void AutoGradEngine::DebugBTCFlatArray3D(
    const float *d_arr,
    const int B,
    const int T,
    const int C) {
    auto *h_arr = static_cast<float *>(malloc(B * T * C * sizeof(float)));

    cudaMemcpy(h_arr, d_arr, B * T * C * sizeof(float), cudaMemcpyDeviceToHost);

    Utility::printLastOneOf3D(h_arr, B, T, C);

    free(h_arr);
}

void AutoGradEngine::dl_dz_upstream_gradient(
        float *actual,            // (B, T, vocab_size) on device
        float *predicted,         // (B, T, vocab_size) on device
        float *delta,             // (B, T, vocab_size) on device upstream gradient
        const int B,
        const int T,
        const int vocab_size)
{
    // interface.md derivation using the chain rule of derivative
    upstream_dl_dz( // dl_dz is partial derivative
        actual,
        predicted,
        delta,
        B,
        T,
        vocab_size);
}


AutoGradEngine::AutoGradEngine(
   const int d_model,
   const int vocab_size,
   const int num_heads,
   const int seq_len,
   const int batch_size,
   const bool debug,
   const bool engine_run) : debug(debug), d_model(d_model), vocab_size(vocab_size), num_heads(num_heads), seq_len(seq_len), batch_size(batch_size), engine_run(engine_run) {

    this->head_dim = d_model / num_heads;

    linearBack = std::make_unique<LinearLayerBackpropagation>(
    batch_size,
    seq_len,
    d_model,
    vocab_size,
    debug,
    engine_run);

    // NOTE- Memory allocation in RAM or V-RAM is done per epoch if done here
    // hurting the performance, allocate and re-use ones from the attention
    // constructor and pass as a buffer.
}


void AutoGradEngine::backprop(const FlashAttentionPointers &parameters) {
    this->model_params = parameters;


    dl_dz_upstream_gradient(
        parameters.y_actual, // Note:- these are on device
        parameters.y_predicted,
        parameters.up_stream_out_softmax_ce, // delta
        batch_size,
        seq_len,
        vocab_size);



    if (debug)
        pyDebuggerReleaseStage1();

    linearBack->backward(
        parameters.final_attn_tensor,
        model_params.up_stream_out_softmax_ce,
        parameters.weight_lm_head,
        parameters.wt_lm_head_deice,
        parameters.xt_device,
        parameters.d_weight_lm_head,
        parameters.dbias_lm_head_pred,
        parameters.dl_dh_output,
        true,
        true);

    if (debug)
        pyDebuggerReleaseStage3();

    // Now we will take care about the output_proj
    // Contact_G_Upstream = upstream gradient from the interface

    outputProj();

    // // Calls the backpropagation for the attention head items
    opv_upstream_gradient({.x = batch_size, .y = seq_len, .z = vocab_size});
    // Ignoring the FFN for now we will call the flash attention layer.

    debug = false;
}