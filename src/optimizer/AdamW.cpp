//
// Created by avash on 11/18/26.
//

#include  "AdamW.hpp"
#include <cuda_runtime.h>
#include "./ds/optimizer_mem.hpp"
#include "./ds/optimizer_mem.hpp"
#include "../include/attention_params.hpp"


AdamW::AdamW(float lr, float weight_decay, float beta_1, float beta_2, float epsilon, bool debug) : debug(debug), lr(lr), weight_decay(weight_decay), beta_1(beta_1), beta_2(beta_2), epsilon(epsilon) {}

void AdamW::invoke(const FlashAttentionPointers &modelParameters, AdamWMemConfig &config, OrderedDict<string, std::unique_ptr<Tensor<float>>>& network, int epochs) {

        // weight for lm head
        AdamW_STEP(
            modelParameters.weight_lm_head,
            network.get("lm_head.weight.grad")->get(), // grad that needs to be updated
            config.dl_dw.m_d,
            config.dl_dw.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model * config.vocab_size);

        // bias for lm head
        AdamW_STEP(
            modelParameters.bias_lm_head,
            network.get("lm_head.bias.grad")->get(),
            config.dl_db.m_d,
            config.dl_db.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.vocab_size);

        // output projection linear layer

        // weight
        AdamW_STEP(
            modelParameters.attention_head.wo,
            network.get("out_proj.weight.grad")->get(),
            config.weight_output_proj.m_d,
            config.weight_output_proj.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model * config.d_model);

        // bias
        AdamW_STEP(
            modelParameters.attention_head.wo_bias,
            network.get("out_proj.bias.grad")->get(),
            config.bias_output_proj.m_d,
            config.bias_output_proj.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model);

        // QKV update

        // Q weight

        AdamW_STEP(
            modelParameters.attention_head.device_WQ,
            network.get("q_proj.weight.grad")->get(),
            config.d_weight_q.m_d,
            config.d_weight_q.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model * config.d_model);

        // Q bias

        AdamW_STEP(
            modelParameters.attention_head.bias_q,
            network.get("q_proj.bias.grad")->get(),
            config.d_bias_q.m_d,
            config.d_bias_q.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model);

        // K weight
        AdamW_STEP(
            modelParameters.attention_head.device_WK,
            network.get("k_proj.weight.grad")->get(),
            config.d_weight_k.m_d,
            config.d_weight_k.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model * config.d_model);

        // K bias
        AdamW_STEP(
            modelParameters.attention_head.bias_k,
            network.get("k_proj.bias.grad")->get(),
            config.d_bias_k.m_d,
            config.d_bias_k.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model);

        // v weight
        AdamW_STEP(
            modelParameters.attention_head.device_WV,
            network.get("v_proj.weight.grad")->get(),
            config.d_weight_v.m_d,
            config.d_weight_v.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model * config.d_model);

        // v bias
        AdamW_STEP(
            modelParameters.attention_head.bias_v,
            network.get("v_proj.bias.grad")->get(),
            config.d_bias_v.m_d,
            config.d_bias_v.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model);

        // // gamma and beta of the normalization parameter

        // // learning parameter gamma
        AdamW_STEP(
            modelParameters.attention_head.gamma, // this is the gamma pointer I will change this conflicting name
            network.get("layer_norm.weight.grad")->get(),
            config.Ln_gamma.m_d,
            config.Ln_gamma.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model);

        // learning parameter beta
        AdamW_STEP(
            modelParameters.attention_head.beta, // this is the gamma pointer I will change this conflicting name
            network.get("layer_norm.bias.grad")->get(),
            config.Ln_beta.m_d,
            config.Ln_beta.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.d_model);

        AdamW_STEP(
            modelParameters.attention_head.device_embedding_parameters,
            network.get("token_embedding.weight.grad")->get(),
            config.d_token_embedding.m_d,
            config.d_token_embedding.v_d,
            lr,
            beta_1,
            beta_2,
            epsilon,
            weight_decay,
            config.t,
            config.vocab_size * config.d_model);


        // now "one" of the embedding only "one" we are using the traditional transformer

        cudaDeviceSynchronize();

        debug = false;

        config.t++;
}