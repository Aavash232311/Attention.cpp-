//
// Created by avash on 11/27/26.
//

#include "debugger_release.hpp"


void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage1() {
    // release those parameters so that we can cross verify the kernel in python
    // now I want to debug along rather than estimating by judging few rows and cols.
    // pointers are manipulated and copied to the host.

    // y_actual and y_predicted are in video mem
    // for debugging its fine to allocate here and free it

    auto *host_y_actual = static_cast<float *>(malloc(batch_size * seq_len * vocab_size * sizeof(float)));
    auto *ptr = static_cast<float *>(malloc(batch_size * seq_len * vocab_size * sizeof(float)));
    auto *dl_dz_out_host = static_cast<float *>(malloc(batch_size * seq_len * vocab_size * sizeof(float)));
    auto *x_host = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));

    // happens only one that that also for debugging so it should be fine.
    cudaMemcpy(host_y_actual, model_params.y_actual, batch_size * seq_len * vocab_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(ptr, model_params.y_predicted, batch_size * seq_len * vocab_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(dl_dz_out_host, model_params.upsteram_out_softmax_ce, batch_size * seq_len * vocab_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(x_host, model_params.final_attn_tensor, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);

    bulkRelease<float>({{host_y_actual, batch_size * seq_len * vocab_size, "y_actual.bin"},
                        {ptr, batch_size * seq_len * vocab_size, "y_prediced.bin"},
                        {dl_dz_out_host, batch_size * seq_len * vocab_size, "delta.bin"},
                        {x_host, batch_size * seq_len * d_model, "h.bin"}});

    free(host_y_actual);
    free(ptr);
    free(dl_dz_out_host);
    free(x_host);
}

void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage3() {
    // copy w^T to host for the python script to read the binary

    auto *dl_dw_host = static_cast<float *>(malloc(batch_size * d_model * vocab_size * sizeof(float)));
    cudaMemcpy(dl_dw_host, model_params.dweight_lm_head, d_model * vocab_size * sizeof(float), cudaMemcpyDeviceToHost);

    // In this fix, we have ignored the host memory as it is expensive to move data back and fourth
    // between the PCIE express BUS.

    // YOU'RE A GOD DAMN GENIUS

    auto transposed_h = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));

    cudaMemcpy(transposed_h, model_params.xt_device, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);

    // This H is the one that got transported and my head is spinning round and round here.
    bulkRelease<float>({
        {transposed_h, batch_size * seq_len * d_model, "h_t.bin"},
    }); // out delta h^T binary

    free(transposed_h);

    auto *wt_host = static_cast<float *>(malloc(d_model * vocab_size * sizeof(float)));
    auto *dl_dh_host = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));
    auto *bias_lm_head_host = static_cast<float *>(malloc(vocab_size * sizeof(float)));
    auto *w_host = static_cast<float *>(malloc(d_model * vocab_size * sizeof(float)));

    cudaMemcpy(wt_host, model_params.wt_lm_head_deice, d_model * vocab_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(dl_dh_host, model_params.dl_dh_output, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(bias_lm_head_host, model_params.dbias_lm_head_pred, vocab_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(w_host, model_params.weight_lm_head, vocab_size * d_model * sizeof(float), cudaMemcpyDeviceToHost);

    bulkRelease<float>(
        {{wt_host, d_model * vocab_size, "wt.bin"},
         {w_host, d_model * vocab_size, "w.bin"},
         // for now this is the G shape (B, T, C)
         {dl_dh_host, batch_size * seq_len * d_model, "dl_dh.bin"},
         {bias_lm_head_host, vocab_size, "dbias_lm_head.bin"},
         {dl_dw_host, d_model * vocab_size, "dl_dw.bin"}});

    free(dl_dh_host);
    free(wt_host);
    free(bias_lm_head_host);
    free(w_host);
    free(dl_dw_host);
}

void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage4() {
    auto *P_host = static_cast<float *>(malloc(batch_size * num_heads * seq_len * seq_len * sizeof(float)));
    auto *V_host = static_cast<float *>(malloc(batch_size * num_heads * seq_len * head_dim * sizeof(float)));

    cudaMemcpy(P_host, model_params.attention_head.P, batch_size * num_heads * seq_len * seq_len * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(V_host, model_params.attention_head.V, batch_size * num_heads * seq_len * head_dim * sizeof(float), cudaMemcpyDeviceToHost);

    bulkRelease<float>(
        {
            {P_host, batch_size * num_heads * seq_len * seq_len, "P.bin"},
            {V_host, batch_size * num_heads * seq_len * head_dim, "V.bin"},
        });

    free(P_host);
    free(V_host);
}

void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage5() {
    // Un-contact_G_Upstream is in Global mem
    auto *UncG_host = static_cast<float *>(malloc(batch_size * seq_len * num_heads * head_dim * sizeof(float)));
    auto *dP = static_cast<float *>(malloc(batch_size * num_heads * seq_len * seq_len * sizeof(float)));
    auto *dV = static_cast<float *>(malloc(batch_size * num_heads * seq_len * head_dim * sizeof(float)));

    auto *Pt = static_cast<float *>(malloc(batch_size * num_heads * seq_len * seq_len * sizeof(float)));
    auto *Vt = static_cast<float *>(malloc(batch_size * num_heads * head_dim * seq_len * sizeof(float)));

    cudaMemcpy(UncG_host, model_params.Uncontact_G_Upstream, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(dP, model_params.dP, batch_size * num_heads * seq_len * seq_len * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(dV, model_params.dV, batch_size * num_heads * seq_len * head_dim * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(Pt, model_params.P_T_device_out, batch_size * num_heads * seq_len * seq_len * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(Vt, model_params.V_T_device_out, batch_size * num_heads * head_dim * seq_len * sizeof(float), cudaMemcpyDeviceToHost);

    bulkRelease<float>(
        {{Pt, batch_size * num_heads * seq_len * seq_len, "pt.bin"},
         {Vt, batch_size * num_heads * head_dim * seq_len, "vt.bin"}, // keep in mind of the transposed shape here
         {UncG_host, batch_size * seq_len * num_heads * head_dim, "G_uncontact.bin"},
         {dP, batch_size * num_heads * seq_len * seq_len, "dp.bin"},
         {dV, batch_size * num_heads * seq_len * head_dim, "dv.bin"}});

    // after part I release we are going to release
    free(UncG_host);
    free(dP);
    free(dV);

    free(Pt);
    free(Vt);
}

void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage6() {
    auto *G = static_cast<float *>(malloc(batch_size * num_heads * seq_len * seq_len * sizeof(float)));
    cudaMemcpy(G, model_params.d_softmax_upstream, batch_size * num_heads * seq_len * seq_len * sizeof(float), cudaMemcpyDeviceToHost);

    bulkRelease<float>(
        {{G, batch_size * num_heads * seq_len * seq_len * sizeof(float), "softmax_upstream.bin"}});

    free(G);
}


void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage7() {
    auto *dQ_host = static_cast<float *>(malloc(batch_size * seq_len * num_heads * head_dim * sizeof(float)));
    auto *dK_host = static_cast<float *>(malloc(batch_size * seq_len * num_heads * head_dim * sizeof(float)));

    auto *Q_host = static_cast<float *>(malloc(batch_size * seq_len * num_heads * head_dim * sizeof(float)));
    auto *K_host = static_cast<float *>(malloc(batch_size * seq_len * num_heads * head_dim * sizeof(float)));
    auto *d_score_t = static_cast<float *>(malloc(batch_size * num_heads * seq_len * seq_len * sizeof(float)));

    auto *mean_host = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));
    auto std_dev_host = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));
    auto *gamma_host = static_cast<float *>(malloc(d_model * sizeof(float)));

    cudaMemcpy(dQ_host, model_params.dQ, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(dK_host, model_params.dK, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(Q_host, model_params.attention_head.Q_cache, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(K_host, model_params.attention_head.K_cache, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(d_score_t, model_params.d_score_t, batch_size * num_heads * seq_len * seq_len * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(mean_host, model_params.attention_head.mean_cache, batch_size * seq_len * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(std_dev_host, model_params.attention_head.std_dev_cache, batch_size * seq_len * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(gamma_host, model_params.attention_head.gamma, d_model * sizeof(float), cudaMemcpyDeviceToHost);

    bulkRelease<float>(
        {{dQ_host, batch_size * seq_len * num_heads * head_dim, "dq.bin"},
         {dK_host, batch_size * seq_len * num_heads * head_dim, "dk.bin"},
         {Q_host, batch_size * seq_len * num_heads * head_dim, "q.bin"},
         {K_host, batch_size * seq_len * num_heads * head_dim, "k.bin"},
         {mean_host, batch_size * seq_len, "mean_cache.bin"},
         {std_dev_host, batch_size * seq_len, "std_dev_cache.bin"},
         {gamma_host, d_model * sizeof(float), "gamma_host.bin"},
         {d_score_t, batch_size * num_heads * seq_len * seq_len, "d_score_t.bin"}});

    free(d_score_t);
    free(dQ_host);
    free(Q_host);
    free(K_host);
    free(dK_host);

    free(mean_host);
    free(std_dev_host);
    free(gamma_host);
}

void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage8() {
    auto *WQT = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));
    auto *WKT = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));
    auto *WVT = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));

    auto *upQ = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));
    auto *upK = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));
    auto *upV = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));

    auto *d_beta = static_cast<float *>(malloc(d_model * sizeof(float)));

    auto *G_x_hat_host = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));

    auto layer_norm_x = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));

    auto *d_delta_beta = static_cast<float *>(malloc(d_model * sizeof(float)));
    auto *d_delta_gamma = static_cast<float *>(malloc(d_model * sizeof(float)));

    cudaMemcpy(WQT, model_params.WqT, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(WKT, model_params.WkT, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(WVT, model_params.WvT, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(upQ, model_params.qUp, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(upK, model_params.kUp, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(upV, model_params.vUp, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(G_x_hat_host, model_params.G_x_hat, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(layer_norm_x, model_params.dx, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(d_beta, model_params.attention_head.beta, d_model * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(d_delta_beta, model_params.debeta, d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(d_delta_gamma, model_params.dgamma, d_model * sizeof(float), cudaMemcpyDeviceToHost);

    // // Also release the weight should be on host from Linear class, Later we will think of a way to
    // // reduce memory copy on PCIe BUS which is costly under each epoch.

    bulkRelease<float>(
        {{WQT, d_model * d_model, "wqt.bin"},
         {WKT, d_model * d_model, "wkt.bin"},
         {WVT, d_model * d_model, "wvt.bin"},
         //   {host_WQ, d_model * d_model, "wq.bin"},
         //   {host_WK, d_model * d_model, "wk.bin"},
         //   {host_WV, d_model * d_model, "wv.bin"},
         {upQ, batch_size * seq_len * d_model, "upQ.bin"},
         {upK, batch_size * seq_len * d_model, "upK.bin"},
         {upV, batch_size * seq_len * d_model, "upV.bin"},
         {G_x_hat_host, batch_size * seq_len * d_model, "G_x_hat.bin"},
         {layer_norm_x, batch_size * seq_len * d_model, "layer_norm_x.bin"},
         {d_delta_beta, d_model, "d_beta.bin"},
         {d_delta_gamma, d_model, "d_gamma.bin"}});

    free(WQT);
    free(WKT);
    free(WVT);

    free(upQ);
    free(upK);
    free(upV);

    free(G_x_hat_host);
    free(layer_norm_x);
    free(d_beta);

    free(d_delta_beta);
    free(d_delta_gamma);

    auto *host_WQ = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));
    auto *host_WK = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));
    auto *host_WV = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));

    // Funny that I tried to ducktape this heap corruption but the problem was wrong host allocation for dbias in the CPU

    cudaMemcpy(host_WQ, model_params.attention_head.device_WQ, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    if (const cudaError_t err1 = cudaGetLastError(); err1 != cudaSuccess)
        printf("After WQ copy: %s\n", cudaGetErrorString(err1));

    cudaMemcpy(host_WK, model_params.attention_head.device_WK, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    if (const cudaError_t err2 = cudaGetLastError(); err2 != cudaSuccess)
        printf("After WK copy: %s\n", cudaGetErrorString(err2));

    cudaMemcpy(host_WV, model_params.attention_head.device_WV, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    if (const cudaError_t err3 = cudaGetLastError(); err3 != cudaSuccess)
        printf("After WV copy: %s\n", cudaGetErrorString(err3));

    bulkRelease<float>({
        {host_WQ, d_model * d_model, "wq.bin"},
        {host_WK, d_model * d_model, "wk.bin"},
        {host_WV, d_model * d_model, "wv.bin"},
    });

    free(host_WQ);
    free(host_WK);
    free(host_WV);
}

void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage9() {
    // output projection weight transpose check
    // release weight and then transpose of that weight

    auto *weight = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));
    auto *weight_transpose = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));
    auto *d_attention = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));
    auto *d_contact_bias = static_cast<float *>(malloc(d_model * sizeof(float)));
    auto *d_weight_projection = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));
    auto *output_p_x = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));
    auto *output_p_xt = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));

    cudaMemcpy(d_weight_projection, model_params.d_weight_output_project, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(weight, model_params.attention_head.wo, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(output_p_x, model_params.attention_head.output_porjection_x, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(output_p_xt, model_params.attention_head.output_project_xt, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);

    if (const cudaError_t err1 = cudaGetLastError(); err1 != cudaSuccess)
        printf("After wo copy: %s\n", cudaGetErrorString(err1));

    cudaMemcpy(weight_transpose, model_params.WoT, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    if (const cudaError_t err2 = cudaGetLastError(); err2 != cudaSuccess)
        printf("After woT copy: %s\n", cudaGetErrorString(err2));

    cudaMemcpy(d_attention, model_params.upstream_grad_output_proj, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    if (const cudaError_t err3 = cudaGetLastError(); err3 != cudaSuccess)
        printf("After dattn_out copy: %s\n", cudaGetErrorString(err3));

    cudaMemcpy(d_contact_bias, model_params.attention_head.doutput_bias, d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaError_t err4 = cudaGetLastError();
    if (err4 != cudaSuccess)
        printf("After wo_bias copy: %s\n", cudaGetErrorString(err4));

    bulkRelease<float>(
        {{weight, d_model * d_model, "weight_contact.bin"},
         {weight_transpose, d_model * d_model, "weight_contact_transpose.bin"},
         {d_attention, batch_size * seq_len * d_model, "dattention_contact.bin"},
         {d_contact_bias, d_model, "dcontact_bias.bin"},
         {d_weight_projection, d_model * d_model, "dweight_output.bin"},
         {output_p_x, batch_size * seq_len * d_model, "output_porjection_x.bin"},
         {output_p_xt, batch_size * seq_len * d_model, "output_porjection_xt.bin"}});

    free(weight);
    free(weight_transpose);
    free(d_attention);
    free(d_contact_bias);
    free(d_weight_projection);
    free(output_p_x);
    free(output_p_xt);
}

void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage10() {

    auto *grad_host = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));
    auto *d_embedding = static_cast<float *>(malloc(vocab_size * d_model * sizeof(float)));
    auto token_ids_host = static_cast<int *>(malloc(batch_size * seq_len * sizeof(float)));

    cudaMemcpy(d_embedding, model_params.d_embedding, vocab_size * d_model * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(grad_host, model_params.d_add_residual_output, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(token_ids_host, model_params.token_id, batch_size * seq_len * sizeof(int), cudaMemcpyDeviceToHost);

    bulkRelease<float>(
        {{grad_host, batch_size * seq_len * d_model, "net_gradient_final.bin"},
         {d_embedding, vocab_size * d_model, "d_embedding.bin"}});

    bulkRelease<int>(
        {{token_ids_host, batch_size * seq_len, "token_ids.bin"}});

    free(grad_host);
    free(token_ids_host);
    free(d_embedding);
}

void AutogradEngineDebuggerRelease::pyDebuggerReleaseStage11() {
    auto *d_weight_q = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));
    auto *d_weight_k = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));
    auto *d_weight_v = static_cast<float *>(malloc(d_model * d_model * sizeof(float)));

    auto *d_bias_q = static_cast<float *>(malloc(d_model * sizeof(float)));
    auto *d_bias_k = static_cast<float *>(malloc(d_model * sizeof(float)));
    auto *d_bias_v = static_cast<float *>(malloc(d_model * sizeof(float)));

    auto *bias_q = static_cast<float *>(malloc(d_model * sizeof(float)));
    auto *bias_k = static_cast<float *>(malloc(d_model * sizeof(float)));
    auto *bias_v = static_cast<float *>(malloc(d_model * sizeof(float)));

    auto *normalized_x = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));
    auto *normalized_xt = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float)));

    cudaMemcpy(normalized_x, model_params.attention_head.normalized_x, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(normalized_xt, model_params.attention_head.normalized_xt, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(d_weight_q, model_params.d_weight_q, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(d_weight_k, model_params.d_weight_k, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(d_weight_v, model_params.d_weight_v, d_model * d_model * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(d_bias_q, model_params.d_bias_q, d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(d_bias_k, model_params.d_bias_k, d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(d_bias_v, model_params.d_bias_v, d_model * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemcpy(bias_q, model_params.attention_head.bias_q, d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(bias_k, model_params.attention_head.bias_k, d_model * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(bias_v, model_params.attention_head.bias_v, d_model * sizeof(float), cudaMemcpyDeviceToHost);

    bulkRelease<float>({{d_weight_q, d_model * d_model, "d_weight_q.bin"},
                        {d_weight_k, d_model * d_model, "d_weight_k.bin"},
                        {d_weight_v, d_model * d_model, "d_weight_v.bin"},
                        {normalized_x, batch_size * seq_len * d_model, "normalized_x.bin"},
                        {normalized_xt, batch_size * seq_len * d_model, "normalized_xt.bin"},
                        {d_bias_q, d_model, "d_bias_q.bin"},
                        {d_bias_k, d_model, "d_bias_k.bin"},
                        {d_bias_v, d_model, "d_bias_v.bin"},
                        {bias_q, d_model, "bias_q.bin"},
                        {bias_k, d_model, "bias_k.bin"},
                        {bias_v, d_model, "bias_v.bin"}});

    free(normalized_x);
    free(normalized_xt);

    free(d_weight_q);
    free(d_weight_k);
    free(d_weight_v);

    free(d_bias_q);
    free(d_bias_k);
    free(d_bias_v);

    free(bias_q);
    free(bias_k);
    free(bias_v);
}