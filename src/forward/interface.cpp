//
// Created by avash on 11/20/26.
//

#include "interface.hpp"

#include "../GPT_Structure /unordered_map.hpp"

AttentionInterface::AttentionInterface(const int d_model, const int num_heads, const int batch_size, const int seq_len, const bool drop_last, const int vocab_size, const std::vector<Batch> &data, const bool debug, const bool engine_run) :
d_model(d_model), num_heads(num_heads), vocab_size(vocab_size), batch_size(batch_size), seq_len(seq_len), drop_last(drop_last), data(data), debug(debug), engine_run(engine_run) {
    this->head_dim = d_model / num_heads;
    utils = std::make_unique<Utility>();
    attention = std::make_unique<Attention>(
        d_model,
        vocab_size,
        num_heads,
        seq_len,
        batch_size,
        debug);

    optimizer = std::make_unique<OptimizerDebugger>(3e-3f, 0.0f, 0.9f, 0.98f, 1e-8f, debug);

    // pass in the derived class for proper inheritance
    autograd = std::make_unique<AutogradEngineDebuggerRelease>(
        d_model,
        vocab_size,
        num_heads,
        seq_len,
        batch_size,
        debug,
        engine_run);

    adamMemConfig = std::make_unique<AdamWMemConfig>(
        batch_size,
        seq_len,
        d_model,
        vocab_size,
        num_heads);

    // Generally approach is O(1) get the address once and it does not matter: OrderedDict
    // BUFFER CPU/GPU allocation for the auto grad engine
    network.put("logits.grad", std::move(std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, vocab_size}, DEVICE)));
    upstream_softmax_ce = network.get("logits.grad").get();
    //   dataLoader = std::make_unique<DataLoader>(batch_size, data, seq_len, drop_last);
    lm_head = std::make_unique<Linear>(d_model, vocab_size, seq_len, batch_size, num_heads, debug);

    DeviceSoftmaxBLin = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, vocab_size}, DEVICE);
    // Tensor<float> DeviceSoftmaxBLout(vector<int>{batch_size, seq_len, vocab_size}, DEVICE);
    DeviceSoftmaxBLout = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, vocab_size}, DEVICE);

    outCrossEntropyDevice = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len}, DEVICE); // (N) across all of the BT we will have the loss.
    cudaMemset(outCrossEntropyDevice->get(), 0, batch_size * seq_len * sizeof(float));        // make it zero for the things that we are not touching.

    // YOU DO NEED THIS PART BECAUSE ANOTHER KERNEL FOR THE CROSS ENTROPY LOSS WILL BE USING THIS.
    yHotEncodeDeviceOut = std::make_unique<Tensor<float>>(std::vector<int>{vocab_size, seq_len, batch_size}, DEVICE); // (B, T)
    cudaMemset(yHotEncodeDeviceOut->get(), 0, batch_size * seq_len * vocab_size * sizeof(float));        // make default 0

    outCrossEntropyHost = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, vocab_size}, HOST);

    ht_device = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE);


    network.put("lm_head.weight.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model, vocab_size}, DEVICE));
    dl_dw_out_device = network.get("lm_head.weight.grad").get();


    // ------------ for w in lm head --------------

    w_out_d = std::make_unique<Tensor<float>>(std::vector<int>{d_model, vocab_size}, DEVICE);

    // ----- For flash attention kernel -------------------
    S_device = std::make_unique<Tensor<float>>(std::vector<int>{seq_len, batch_size, num_heads, head_dim}, DEVICE);
    P_device = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, num_heads, seq_len, seq_len}, DEVICE);
    O_device = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, num_heads, seq_len, head_dim}, DEVICE);

    // output, I know not the most efficient kernel or way but lets get to the end-result here first.
    P_T_device_out = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, num_heads, seq_len, seq_len}, DEVICE);
    V_T_device_out = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, num_heads, seq_len, head_dim}, DEVICE);

    network.put("head_output.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, num_heads, head_dim}, DEVICE));
    Un_contact_G_Upstream = network.get("head_output.grad").get();

    network.put("merged_heads.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    Contact_G_Upstream = network.get("merged_heads.grad").get();

    network.put("value_heads.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, num_heads, seq_len, head_dim}, DEVICE));
    dV = network.get("value_heads.grad").get();
    network.put("attn_probs.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, num_heads, seq_len, seq_len}, DEVICE));
    dP = network.get("attn_probs.grad").get();

    ppt = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, num_heads, seq_len, seq_len}, DEVICE);

    // dQ and dK for the QK^T backpropagation
    network.put("query_heads.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, num_heads, head_dim}, DEVICE));
    dQ = network.get("query_heads.grad").get();
    network.put("key_heads.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, num_heads, head_dim}, DEVICE));
    dK = network.get("key_heads.grad").get();

    network.put("masked_scores.grad.transpose(-2, -1)", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, num_heads, seq_len, seq_len}, DEVICE));
    d_score_t = network.get("masked_scores.grad.transpose(-2, -1)").get();

    WkT = std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE);
    WvT = std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE);
    WqT = std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE);

    Wk = std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE);
    WV = std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE);
    WQ = std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE);

    network.put("q_proj_output.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    qUp = network.get("q_proj_output.grad").get();
    network.put("k_proj_output.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    kUp = network.get("k_proj_output.grad").get();
    network.put("v_proj_output.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    vUp = network.get("v_proj_output.grad").get();


    network.put("norm_output.grad  (dqWt + dkWt + dvWt)", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    G_x_hat = network.get("norm_output.grad  (dqWt + dkWt + dvWt)").get();

    network.put("grad_norm_output_from_q", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    dqWt = network.get("grad_norm_output_from_q").get();

    network.put("grad_norm_output_from_k", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    dkWt = network.get("grad_norm_output_from_k").get();

    network.put("grad_norm_output_from_v", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    dvWt = network.get("grad_norm_output_from_v").get();


    network.put("layer_norm.bias.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model}, DEVICE));
    delta_beta = network.get("layer_norm.bias.grad").get();

    network.put("layer_norm.weight.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model}, DEVICE));
    delta_gamma = network.get("layer_norm.weight.grad").get();

    network.put("lm_head.bias.grad", std::make_unique<Tensor<float>>(std::vector<int>{vocab_size}, DEVICE));
    dbias_lm_head_pred= network.get("lm_head.bias.grad").get();


    WoT = std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE);

    network.put("attention_output.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    dl_dh_output = network.get("attention_output.grad").get();

    network.put("embedding_output.grad  (dx + dl_dh_output)", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    d_add_residual_output = network.get("embedding_output.grad  (dx + dl_dh_output)").get();


    network.put("token_embedding.weight.grad", std::make_unique<Tensor<float>>(std::vector<int>{vocab_size, d_model}, DEVICE));
    d_embedding = network.get("token_embedding.weight.grad").get();

    network.put("q_proj.bias.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model}, DEVICE));
    d_bias_q = network.get("q_proj.bias.grad").get();

    network.put("k_proj.bias.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model}, DEVICE));
    d_bias_k = network.get("k_proj.bias.grad").get();

    network.put("v_proj.bias.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model}, DEVICE));
    d_bias_v = network.get("v_proj.bias.grad").get();

    network.put("q_proj.weight.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE));
    d_weight_q = network.get("q_proj.weight.grad").get();

    network.put("k_proj.weight.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE));
    d_weight_k = network.get("k_proj.weight.grad").get();

    network.put("v_proj.weight.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE));
    d_weight_v = network.get("v_proj.weight.grad").get();

    network.put("out_proj.weight.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model, d_model}, DEVICE));
    d_weight_output_project = network.get("out_proj.weight.grad").get();

    network.put("out_proj.bias.grad", std::make_unique<Tensor<float>>(std::vector<int>{d_model}, DEVICE));
    d_output_bias = network.get("out_proj.bias.grad").get();

    network.put("masked_scores.grad", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, num_heads, seq_len, seq_len}, DEVICE));
    d_softmax_upstream = network.get("masked_scores.grad").get();

    network.put("grad_embedding_output_from_norm", std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE));
    dx = network.get("grad_embedding_output_from_norm").get();

    attn_head_out = std::make_unique<Tensor<float>>(std::vector<int>{batch_size, seq_len, d_model}, DEVICE);

}

void AttentionInterface::softmaxAcrossProbabilityCrossEntropyLoss(float *probability, int *y) const {

    // this accounts for whatever we are doing softmax on being greater than 32 i.e warp size.
    // THIS IS SOFTMAX ACROSS the logits (B, T, vocab_size)

    /*
        DeviceSoftmaxBLout: Probability from logits (predicted)
        yHotEncodeDeviceOut: Actual Y (B, T) -> (B, T, vocab_size)
        outCrossEntropyDevice: CE out flat list
    */

    if (debug)
        Attention::releaseBin(probability, "lm_head_out.bin", batch_size * seq_len * vocab_size);

    softmax2D(
        probability,
        DeviceSoftmaxBLout->get(),
        batch_size,
        seq_len,
        vocab_size);

    // utils->printFlatArray3D(DeviceSoftmaxBLout, batch_size, seq_len, vocab_size, false, "device");

    if (debug)
        Attention::releaseBin(DeviceSoftmaxBLout->get(), "ce_softmax_out.bin", batch_size * seq_len * vocab_size);

    CrossEntropy(
        DeviceSoftmaxBLout->get(), // out from softmaxed
        y,
        yHotEncodeDeviceOut->get(),
        outCrossEntropyDevice->get(),
        batch_size,
        seq_len,
        vocab_size);

    cudaMemcpy(outCrossEntropyHost->get(), outCrossEntropyDevice->get(), batch_size * seq_len * sizeof(float), cudaMemcpyDeviceToHost);

}


void AttentionInterface::forward(const std::string& input, std::vector<char> &charPool, const int gen) {
    helper = std::make_unique<Helper>(charPool);

    const int prompt_seq_len = seq_len;

    // Encode prompt
    vector<int> encodedInput = helper->encoder(input);
    if (encodedInput.size() < static_cast<size_t>(prompt_seq_len))
    {
        throw std::invalid_argument("Generation prompt must encode to at least " + std::to_string(prompt_seq_len) + " known characters.");
    }

    float *softmaxedProb;
    cudaMalloc(
        reinterpret_cast<void **>(&softmaxedProb),
        prompt_seq_len * vocab_size * sizeof(float));

    auto *softmaxedProbHost = static_cast<float *>(malloc(
        prompt_seq_len * vocab_size * sizeof(float)));

    for (int i = 0; i < gen; ++i)
    {
        const vector<int> window(
            encodedInput.end() - prompt_seq_len,
            encodedInput.end());

        int *tokens = utils->vectorToFlatStrip(window, "gpu");

        float *emb = attention->embeddings->forward(
            tokens, 1, prompt_seq_len);

        float *attnScore = attention->forward(
            emb, 1, prompt_seq_len);

        float *logits = lm_head->forward(
            attnScore, 1, prompt_seq_len);

        softmax2D(
            logits,
            softmaxedProb,
            1,
            prompt_seq_len,
            vocab_size);

        cudaMemcpy(
            softmaxedProbHost,
            softmaxedProb,
            prompt_seq_len * vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost);

        const int offset = (prompt_seq_len - 1) * vocab_size;

        int index = 0;
        float maxProb = softmaxedProbHost[offset];

        for (int j = 1; j < vocab_size; ++j)
        {
            if (const float currentProb = softmaxedProbHost[offset + j]; currentProb > maxProb)
            {
                maxProb = currentProb;
                index = j;
            }
        }
        encodedInput.push_back(index);

        cudaFree(tokens);
    }

    const auto decode = helper->decoder(encodedInput);

    for (const char i : decode)
    {
        cout << i;
    }

    cout << "\n";

    free(softmaxedProbHost);
    cudaFree(softmaxedProb);
}


// Make this a temporary network mapper.
// Later we will stack a differentiable network like a little lego
// To make them modular.
void AttentionInterface::network_proxy() {
    // Store tensors in backward order.

    // cross entropy output projection
    // network.put("logits.grad", std::move(upstream_softmax_ce));
    // network.put("lm_head.weight.grad", std::move(dl_dw_out_device));
    // network.put("lm_head.bias.grad", std::move(dbias_lm_head_pred));
    // network.put("attention_output.grad ", std::move(dl_dh_output));
    //
    // // attention output projection
    // network.put("out_proj.weight.grad", std::move(d_weight_output_project));
    // network.put("out_proj.bias.grad", std::move(attention->d_output_bias));
    // network.put("merged_heads.grad", std::move(Contact_G_Upstream));
    // network.put("head_output.grad", std::move(Un_contact_G_Upstream));
    //
    // // attention softmax QKV
    // network.put("value_heads.grad", std::move(dV));
    // network.put("attn_probs.grad", std::move(dP));
    // network.put("masked_scores.grad", std::move(d_softmax_upstream));
    // network.put("masked_scores.grad.transpose(-2, -1)", std::move(d_score_t));
    // network.put("query_heads.grad", std::move(dQ));
    // network.put("key_heads.grad", std::move(dK));
    // network.put("q_proj_output.grad", std::move(qUp));
    // network.put("k_proj_output.grad", std::move(kUp));
    // network.put("v_proj_output.grad", std::move(vUp));
    //
    // // QKV projection weights and biases
    // network.put("q_proj.weight.grad", std::move(d_weight_q));
    // network.put("k_proj.weight.grad", std::move(d_weight_k));
    // network.put("v_proj.weight.grad", std::move(d_weight_v));
    // network.put("q_proj.bias.grad", std::move(d_bias_q));
    // network.put("k_proj.bias.grad", std::move(d_bias_k));
    // network.put("v_proj.bias.grad", std::move(d_bias_v));
    //
    // // Gradients flowing back into the LayerNorm output
    // network.put("grad_norm_output_from_q", std::move(dqWt));
    // network.put("grad_norm_output_from_k", std::move(dkWt));
    // network.put("grad_norm_output_from_v", std::move(dvWt));
    // network.put("norm_output.grad", std::move(G_x_hat)); // dqWt + dkWt + dvWt
    //
    // // LayerNorm parameter gradients and input gradient
    // network.put("layer_norm.weight.grad", std::move(delta_gamma));
    // network.put("layer_norm.bias.grad", std::move(delta_beta));
    // network.put("grad_embedding_output_from_norm", std::move(dx));
}

void AttentionInterface::train(const int epoch) {
    float loss = 0.0f;

    for (int i = 0; i < epoch; ++i)
    {
        float loss_per_batch = 0.0f;
        int batch_count = 0;

        for (const auto batch : data)
        {
            // Shape (B, T, C) only pointer dependent upon the channel dimension is here
            // And there is an illegal memory access somewhere here.

            // current batch maybe in GPU/CPU

            float *x = attention->forward(batch);

            cudaMemcpy(attn_head_out->get(), x, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToDevice);

            float *prob = lm_head->forward(x); // Shape (B, T, vocab_size) x is not changed here.
            modelParameters.weight_lm_head = lm_head->getWeightDevice();

            modelParameters.bias_lm_head = lm_head->getBiasDevice();
            softmaxAcrossProbabilityCrossEntropyLoss(prob, batch.y);

            network_proxy();

            loss_per_batch += this->utils->averageFlatStrip2D(outCrossEntropyHost->get(), batch_size * seq_len);

            modelParameters.token_id = batch.x;
            modelParameters.attention_head = attention->getParams();
            modelParameters.attention_head.d_output_bias = d_output_bias->get();
            modelParameters.lm_head = LinearParams{.Weight = lm_head->getWeightDevice(), .Bias = lm_head->getBiasDevice()};
            modelParameters.L = outCrossEntropyDevice->get();        // CE Out
            modelParameters.y_actual = yHotEncodeDeviceOut->get();   // (B, T, vocab_size) from actual
            modelParameters.y_predicted = DeviceSoftmaxBLout->get(); // (B, T, vocab_size) to predicted probability

            modelParameters.up_stream_out_softmax_ce = upstream_softmax_ce->get();

            modelParameters.final_attn_tensor = attn_head_out->get(); // (B, T, d_model) on device
            modelParameters.xt_device = ht_device->get();

            modelParameters.dbias_lm_head_pred = dbias_lm_head_pred->get();

            // for dl_dw = delta h^T derived in flashback.md

            modelParameters.d_weight_lm_head = dl_dw_out_device->get();

            // these are just borrowed pointers
            modelParameters.wt_lm_head_deice = w_out_d->get();

            modelParameters.P_T_device_out = P_T_device_out->get();
            modelParameters.V_T_device_out = V_T_device_out->get();

            // G-DDR RAM
            modelParameters.Un_contact_G_Upstream = Un_contact_G_Upstream->get();
            modelParameters.upstream_grad_output_proj = Contact_G_Upstream->get();

            modelParameters.dV = dV->get();
            // modelParameters.dV = network.get("value_heads.grad")->get();
            modelParameters.dP = dP->get();

            modelParameters.ppt = ppt->get();

            modelParameters.dQ = dQ->get();
            modelParameters.dK = dK->get();

            modelParameters.d_score_t = d_score_t->get();

            modelParameters.WkT = WkT->get();
            modelParameters.WvT = WvT->get();
            modelParameters.WqT = WqT->get();

            modelParameters.Wk = Wk->get();
            modelParameters.WV = WV->get();
            modelParameters.WQ = WQ->get();

            modelParameters.qUp = qUp->get();
            modelParameters.kUp = kUp->get();
            modelParameters.vUp = vUp->get();

            modelParameters.d_weight_q = d_weight_q->get();
            modelParameters.d_weight_k = d_weight_k->get();
            modelParameters.d_weight_v = d_weight_v->get();

            modelParameters.d_bias_q = d_bias_q->get();
            modelParameters.d_bias_k = d_bias_k->get();
            modelParameters.d_bias_v = d_bias_v->get();

            modelParameters.dqWt = dqWt->get();
            modelParameters.dkWt = dkWt->get();
            modelParameters.dvWt = dvWt->get();

            modelParameters.G_x_hat = G_x_hat->get(); // net G_hat from the derivation

            modelParameters.d_beta = delta_beta->get();
            modelParameters.d_gamma = delta_gamma->get();

            // Transpose of weight of contact i.e output projection
            modelParameters.WoT = WoT->get();
            modelParameters.dl_dh_output = dl_dh_output->get();
            modelParameters.d_add_residual_output = d_add_residual_output->get();

            modelParameters.d_embedding = d_embedding->get();

            modelParameters.d_weight_output_project = d_weight_output_project->get();
            modelParameters.d_softmax_upstream = d_softmax_upstream->get();

            modelParameters.dx = dx->get();

            // because the backdrops needs to be done for each epoch.
            // we need to keep in mind that the things hurting performance like cuda malloc and everything declared
            // inside of the constructor of autograd engine is costly.
            // there is tradeoff between making things modular and fusing everything together.
            // Lets create a buffer for CPU/GPU memory in this class so that we dont overload the system and free it when the object is destroyed.

            autograd->backprop(modelParameters);
            optimizer->invoke(modelParameters, *adamMemConfig, epoch);

            // check if something is off with AadamW on surface

            debug = false;

            // std::unique_ptr<Tensor<float>> tensor = std::make_unique<Tensor<float>>(std::vector<int>{2, 3, 4}, DEVICE, true);
            // tensor->NormalInit();
            // network.put("layer_norm", std::move(upstream_softmax_ce));

            batch_count++;
        }
        if (i % 250 == 0)
        {

            const float epoch_loss = batch_count > 0 ? loss_per_batch / static_cast<float>(batch_count) : 0.0f;

            std::cout << "Epoch: " << i
                      << " Loss: " << epoch_loss << std::endl;
        }

        loss += loss_per_batch;
    }
}