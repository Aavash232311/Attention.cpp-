//
// Created by avash on 11/27/26.
//

#include "attention_head.hpp"

Attention::Attention(const int d_model, const int vocab_size, const int num_heads, const int seq_len, const int batch_size, const bool debug): d_model(d_model), vocab_size(vocab_size), num_heads(num_heads), seq_len(seq_len), batch_size(batch_size) {
    // Its okay to free this in destructor because we are using this buffer through the duration of
    // this object or iteration anyway.

    this->embeddings = std::make_unique<Embeddings<float>>(
        this->d_model,
        this->vocab_size,
        this->seq_len,
        this->batch_size,
        debug);

    // Lets seed Q,K,V
    network.put("key", std::make_unique<Linear<float>>(d_model, d_model, seq_len, batch_size, num_heads, debug));
    key = network.get("key").get();

    network.put("query", std::make_unique<Linear<float>>(d_model, d_model, seq_len, batch_size, num_heads, debug));
    query = network.get("query").get();

    network.put("value", std::make_unique<Linear<float>>(d_model, d_model, seq_len, batch_size, num_heads, debug));
    value = network.get("value").get();

    network.put("outputProjection", std::make_unique<Linear<float>>(d_model, d_model, seq_len, batch_size, num_heads, debug));
    outputProj =  network.get("outputProjection").get();


    layerNorm = std::make_unique<LayerNorm<float>>(batch_size, seq_len, d_model);

    this->head_dim = d_model / num_heads;

    const std::vector<int> transposedHeadShape{batch_size, num_heads, head_dim, seq_len};
    DeviceKt = std::make_unique<Tensor<float>>(transposedHeadShape, DEVICE);
    BTC_MULTI_HEAD_BUFFER_HOST = std::make_unique<Tensor<float>>(transposedHeadShape, HOST);

    const std::vector<int> headShape{batch_size, num_heads, seq_len, head_dim};
    DeviceQ = std::make_unique<Tensor<float>>(headShape, DEVICE);
    softmax_qkv_out = std::make_unique<Tensor<float>>(headShape, DEVICE);
    QKVOutDeviceOut = std::make_unique<Tensor<float>>(headShape, DEVICE);
    deviceValue = std::make_unique<Tensor<float>>(headShape, DEVICE);
    value_mat = std::make_unique<Tensor<float>>(headShape, DEVICE);
    Q_cache = std::make_unique<Tensor<float>>(headShape, DEVICE);
    K_cache = std::make_unique<Tensor<float>>(headShape, DEVICE);
    B_NUM_HEAD_SEQ_LEN_HEAD_DIM = std::make_unique<Tensor<float>>(headShape, HOST);
    O = std::make_unique<Tensor<float>>(headShape, HOST);

    const std::vector<int> scoreShape{batch_size, num_heads, seq_len, seq_len};
    DeviceQKT = std::make_unique<Tensor<float>>(scoreShape, DEVICE);
    deviceQKTSqrtD = std::make_unique<Tensor<float>>(scoreShape, DEVICE);
    deviceSoftmaxOut = std::make_unique<Tensor<float>>(scoreShape, DEVICE);
    P = std::make_unique<Tensor<float>>(scoreShape, DEVICE);
    B_NUM_HEAD_T_T = std::make_unique<Tensor<float>>(scoreShape, HOST);

    const std::vector<int> modelShape{batch_size, seq_len, d_model};
    BTC_device = std::make_unique<Tensor<float>>(modelShape, DEVICE);
    tempX = std::make_unique<Tensor<float>>(modelShape, DEVICE);
    residualOutDevice = std::make_unique<Tensor<float>>(modelShape, DEVICE);
    x_device = std::make_unique<Tensor<float>>(modelShape, DEVICE);
    output_projection_x = std::make_unique<Tensor<float>>(modelShape, DEVICE);
    normalized_x = std::make_unique<Tensor<float>>(modelShape, DEVICE);
    layer_norm_x = std::make_unique<Tensor<float>>(modelShape, DEVICE);
    BTCHost = std::make_unique<Tensor<float>>(modelShape, HOST);

    const std::vector<int> transposedModelShape{batch_size, d_model, seq_len};
    output_project_xt = std::make_unique<Tensor<float>>(transposedModelShape, DEVICE);
    normalized_xt = std::make_unique<Tensor<float>>(transposedModelShape, DEVICE);

    S = std::make_unique<Tensor<float>>(std::vector<int>{seq_len, batch_size, num_heads, head_dim}, HOST);
    d_output_bias = std::make_unique<Tensor<float>>(std::vector<int>{d_model}, DEVICE);
}

void Attention::cacheInputForOutputProj(float *expandedPointer, float* compactCache) const {
    Reform_B_NTH_BTC(
    expandedPointer,
    compactCache,
    batch_size,
    seq_len,
    d_model,
    num_heads,
    head_dim);
}


void Attention::scalerDvisionAcrossMat(float *QKt) const {
    ScalerDvisionElem(
    QKt,
    batch_size,
    num_heads,
    seq_len,
    head_dim);
}


template <typename T>
static void releaseDeviceBuffer(T *key, const std::string &name, const int n) {
    Tensor<T> hostBuffer(std::vector<int>{n}, HOST);
    cudaMemcpy(hostBuffer.get(), key, n * sizeof(T), cudaMemcpyDeviceToHost);
    bulkRelease<T>({{hostBuffer.get(), n * sizeof(T), name}});
}


void Attention::releaseBin(int *key, const string &name, const int n) {releaseDeviceBuffer(key, name, n);}
void Attention::releaseBin(float *key, const string &name, const int n) {releaseDeviceBuffer(key, name, n);}

void Attention::QKVShapeDebuggerReShaped(float *Q, float *K, float *V) const {
    releaseBin(Q, "q_reshaped.bin", batch_size * seq_len * num_heads * head_dim);
    releaseBin(K, "k_reshaped.bin", batch_size * seq_len * num_heads * head_dim);
    releaseBin(V, "v_reshaped.bin", batch_size * seq_len * num_heads * head_dim);
}

void Attention::originalMultiHeadedQKVShapeDebugger(float *Q, float *K, float *V) const {
    releaseBin(Q, "q_org.bin", batch_size * seq_len * num_heads * head_dim);
    releaseBin(K, "k_org.bin", batch_size * seq_len * num_heads * head_dim);
    releaseBin(V, "v_org.bin", batch_size * seq_len * num_heads * head_dim);
}

void Attention::masking(float *arr, const float val) const {
    UpperTriangularMasking(arr, val, batch_size, num_heads, seq_len);
}

float* Attention::ReformShape(float *arr) const {
    ReformShapeWrapper(
    arr,
    BTC_device->get(),
    batch_size,
    seq_len,
    d_model,
    num_heads,
    head_dim);
    return BTC_device->get();
}

float* Attention::attentionScore(float *x) const {
    if (debug)
        releaseBin(x, "embedding.bin", batch_size * seq_len * d_model);

    cudaMemcpy(tempX->get(), x, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToDevice);

    if (debug)
        releaseBin(tempX->get(), "temp_x.bin", batch_size * seq_len * d_model);

    // Layer normalization of x. Note: that the x pointer is modified.
    layerNorm->forward(x);

    cudaMemcpy(layer_norm_x->get(), x, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToDevice);

    if (debug)
    {
        releaseBin(x, "layer_norm_forward.bin", batch_size * seq_len * d_model);
        releaseBin(layerNorm->getGammaDevice(), "gamma_device.bin", d_model);
        releaseBin(layerNorm->getBeta(), "beta_device.bin", d_model);
    }

    // Linear transformation of QKV matrix
    float *Q = query->forward(x);
    float *K = key->forward(x);
    float *V = value->forward(x);

    // Capture (B,T,C) before reshapeHead reorders it into (B,H,T,D).
    // Python views these original channels as (B,T,H,D).
    if (debug)
        originalMultiHeadedQKVShapeDebugger(Q, K, V);

    // utils->printFlatArray3D(
    //     Q,
    //     batch_size,
    //     seq_len,
    //     d_model,
    //     false,
    //     "device"
    // );

    // (B, T, C) to (batch_size, num_head, seq_len, head_dim)
    Q = query->reshapeHead();
    K = key->reshapeHead();
    V = value->reshapeHead();

    // release one weight to check what's happening here.
    // weights are generated equally right

    if (debug)
    {
        releaseBin(query->getWeightDevice(), "attn_weight_q.bin", d_model * d_model);
    }

    // QKV cache
    cudaMemcpy(Q_cache->get(), Q, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(K_cache->get(), K, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(value_mat->get(), V, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToDevice);

    if (debug)
        QKVShapeDebuggerReShaped(Q, K, V);

    // (batch_size, num_head, seq_len, head_dim) to (batch_size, num_head, head_dim, seq_len)
    key->transposeKeyForAttnScore(DeviceKt->get());

    if (debug)
        releaseBin(DeviceKt->get(), "tranposed_k.bin", batch_size * seq_len * num_heads * head_dim);

    QK_matmul(Q, DeviceKt->get(), DeviceQKT->get(), seq_len, head_dim, batch_size, num_heads);

    if (debug)
        releaseBin(DeviceQKT->get(), "qkt.bin", batch_size * seq_len * num_heads * seq_len);

    scalerDvisionAcrossMat(DeviceQKT->get()); // sqrt(head_dim)

    if (debug)
        releaseBin(DeviceQKT->get(), "sqrt_d_head.bin", batch_size * seq_len * num_heads * seq_len);

    // -1e9f
    masking(DeviceQKT->get(), -INFINITY);

    if (debug)
        releaseBin(DeviceQKT->get(), "casual_masking.bin", batch_size * seq_len * num_heads * seq_len);

    softmax(DeviceQKT->get(), deviceSoftmaxOut->get(), batch_size * num_heads * seq_len * seq_len, seq_len, num_heads, batch_size);

    // cache P  = softmax(x)
    cudaMemcpy(P->get(), deviceSoftmaxOut->get(), batch_size * seq_len * num_heads * seq_len * sizeof(float), cudaMemcpyDeviceToDevice);

    if (debug)
        releaseBin(deviceSoftmaxOut->get(), "softmaxed_attn.bin", batch_size * seq_len * num_heads * seq_len);

    QKVMatmulFinal(
        deviceSoftmaxOut->get(), // (batch_size, num_head, seq_len, seq_len)
        V,                // (batch_size, num_head, seq_len, head_dim)
        softmax_qkv_out->get(),    // (batch_size, num_head, seq_len, head_dim)
        seq_len,
        head_dim,
        num_heads,
        batch_size);

    if (debug)
        releaseBin(softmax_qkv_out->get(), "attn_score.bin", batch_size * num_heads * seq_len * head_dim);

    float *reformed_tensor = ReformShape(softmax_qkv_out->get());

    if (debug)
        releaseBin(reformed_tensor, "re_shaped_multi_head.bin", batch_size * seq_len * d_model);

    cudaMemcpy(output_projection_x->get(), reformed_tensor, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToDevice);

    float *projectedBTC = outputProj->forward(reformed_tensor);

    if (debug)
        releaseBin(projectedBTC, "out_put_proj.bin", batch_size * seq_len * d_model);

    float *residual_out = addResidual(projectedBTC, tempX->get());

    if (debug)
        releaseBin(residual_out, "final_attn_out.bin", batch_size * seq_len * d_model);

    // utils->printFlatArray3D(residual_out, batch_size, seq_len, d_model, false, "device");
    return residual_out;
}

float* Attention::forward(const Batch &currentBatch) {
    if (debug)
        releaseBin(currentBatch.x, "batch.bin", batch_size * seq_len);

    float *x = embeddings->forward(currentBatch);

    // utils->printFlatArray2D(deviceX, batch_size, seq_len, "device");

    float *attention_score = attentionScore(x);

    //    utils->printFlatArray3D(attention_score, batch_size, seq_len, d_model, false, "device");

    debug = false;

    return attention_score;
}

float* Attention::forward(float *prompt, const int B, const int prompt_seq_len) {
    const int T = prompt_seq_len;

    freePromptBuffers();
    const std::vector<int> promptShape{B, T, d_model};
    const std::vector<int> promptScoreShape{B, num_heads, T, T};
    promptX = std::make_unique<Tensor<float>>(promptShape, DEVICE);
    promptResidualOut = std::make_unique<Tensor<float>>(promptShape, DEVICE);
    reformedShapePrompt = std::make_unique<Tensor<float>>(promptShape, DEVICE);
    keyTransposedPrompt = std::make_unique<Tensor<float>>(std::vector<int>{B, num_heads, head_dim, T}, DEVICE);
    qktPrompt = std::make_unique<Tensor<float>>(promptScoreShape, DEVICE);
    softmaxedPrompt = std::make_unique<Tensor<float>>(promptScoreShape, DEVICE);
    attnScorePrompt = std::make_unique<Tensor<float>>(std::vector<int>{B, num_heads, T, head_dim}, DEVICE);

    cudaMemcpy(promptX->get(), prompt, B * T * d_model * sizeof(float), cudaMemcpyDeviceToDevice);

    layerNorm->forward(prompt, B, T);
    // batch_size = 1, token_length = seq_len
    float *Q = query->forward(prompt, B, T);
    float *K = key->forward(prompt, B, T);
    float *V = value->forward(prompt, B, T);

    // multi headed attention
    Q = query->reshapeHead(B, T); // (B, n_head, seq_len, head_dim)
    K = key->reshapeHead(B, T);   // (B, n_head, seq_len, head_dim)
    V = value->reshapeHead(B, T); // (B, n_head, seq_len, head_dim)

    key->transposeKeyForAttnScore(keyTransposedPrompt->get(), B, T);

    QK_matmul(Q, keyTransposedPrompt->get(), qktPrompt->get(), T, head_dim, B, num_heads);
    ScalerDvisionElem(qktPrompt->get(), B, num_heads, T, head_dim);
    UpperTriangularMasking(qktPrompt->get(), -INFINITY, B, num_heads, T);

    softmax(qktPrompt->get(), softmaxedPrompt->get(), B * num_heads * T * T, T, num_heads, B);

    QKVMatmulFinal(softmaxedPrompt->get(), V, attnScorePrompt->get(), T, head_dim, num_heads, B);

    ReformShapeWrapper(
        attnScorePrompt->get(),
        reformedShapePrompt->get(),
        B,
        T,
        d_model,
        num_heads,
        head_dim);

    float *contact = outputProj->forward(reformedShapePrompt->get(), B, T);
    float *add = addResidual(contact, promptX->get(), B, T);

    return add;
}


float* Attention::addResidual(float *input, float* temp) const {

    vectorKernel(input, temp, residualOutDevice->get(), batch_size * seq_len * d_model);

    return residualOutDevice->get();
}

float *Attention::addResidual(float *input, float *temp, const int B, const int T) const {
    vectorKernel(input, temp, promptResidualOut->get(), B * T * d_model);

    return promptResidualOut->get();
}


AttentionParams Attention::getParams() const {
    return {
    .S = S->get(), // actual value copied from QKV
    .P = P->get(),
    .O = O->get(),
    .V = value_mat->get(),

    .DEVICE_BUFFER_BTC = BTC_device->get(),
    .DEVICE_BUFFER_MULTIHEAD = softmax_qkv_out->get(),

    .Q_cache = Q_cache->get(),
    .K_cache = K_cache->get(),

    .x = tempX->get(), // last pointer my guess is this wont be modified anytime soon.
    .normalized_xt = normalized_xt->get(),
    .normalized_x = layer_norm_x->get(),

    .mean_cache = layerNorm->getMean(),
    .std_dev_cache = layerNorm->getStdDev(),
    .gamma = layerNorm->getGammaDevice(),
    .beta = layerNorm->getBeta(),

    .device_WQ = query->getWeightDevice(),
    .device_WK = key->getWeightDevice(),
    .device_WV = value->getWeightDevice(),

    .wo = outputProj->getWeightDevice(),
    .wo_bias = outputProj->getBiasDevice(),

    .d_output_bias = d_output_bias->get(),

    .bias_q = query->getBiasDevice(),
    .bias_k = key->getBiasDevice(),
    .bias_v = value->getBiasDevice(),

    .output_p_x = output_projection_x->get(),
    .output_project_xt = output_project_xt->get(),

    .device_embedding_parameters = embeddings->getEmbeddingParameterDevice()};
}
