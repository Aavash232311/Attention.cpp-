//
// Created by avash on 11/27/26.
//

#include "attention_head.hpp"



Attention::Attention(const int d_model, const int vocab_size, const int num_heads, const int seq_len, const int batch_size, const bool debug): d_model(d_model), vocab_size(vocab_size), num_heads(num_heads), seq_len(seq_len), batch_size(batch_size) {
        // Its okay to free this in destructor because we are using this buffer through the duration of
        // this object or iteration anyway.

        this->embeddings = std::make_unique<Embeddings>(
            this->d_model,
            this->vocab_size,
            this->seq_len,
            this->batch_size,
            debug);

        // Lets seed Q,K,V
        key = std::make_unique<Linear>(d_model, d_model, seq_len, batch_size, num_heads, debug);
        query = std::make_unique<Linear>(d_model, d_model, seq_len, batch_size, num_heads, debug);
        value = std::make_unique<Linear>(d_model, d_model, seq_len, batch_size, num_heads, debug);

        outputProj = std::make_unique<Linear>(d_model, d_model, seq_len, batch_size, num_heads, debug);

        layerNorm = std::make_unique<LayerNorm>(batch_size, seq_len, d_model);

        this->head_dim = d_model / num_heads;

        // --------- Buffer shape allocations -------------

        // Q K^t matmul device and host allocation
        cudaMalloc((void **)&DeviceKt, batch_size * num_heads * head_dim * seq_len * sizeof(float));
        cudaMalloc((void **)&DeviceQ, batch_size * num_heads * head_dim * seq_len * sizeof(float));
        cudaMalloc((void **)&DeviceQKT, batch_size * num_heads * seq_len * seq_len * sizeof(float));

        // Q K^T Host
        BTC_MULTI_HEAD_BUFFER_HOST = (float *)malloc(batch_size * num_heads * head_dim * seq_len * sizeof(float));

        cudaMalloc((void **)&deviceQKTSqrtD, batch_size * num_heads * seq_len * seq_len * sizeof(float));
        cudaMalloc((void **)&softmax_qkv_out, batch_size * num_heads * seq_len * head_dim * sizeof(float));

        B_NUM_HEAD_T_T = (float *)malloc(batch_size * num_heads * seq_len * seq_len * sizeof(float)); // T,T end shape after QK^T

        // for softmax's
        // I do not deserve an internship so what, people who are doing this wont understand this so I am writing c++ to scare people off.
        cudaMalloc((void **)&deviceSoftmaxOut, batch_size * num_heads * seq_len * seq_len * sizeof(float));

        cudaMalloc((void **)&QKVOutDeviceOut, batch_size * num_heads * seq_len * head_dim * sizeof(float));

        cudaMalloc((void **)&deviceValue, batch_size * num_heads * seq_len * head_dim * sizeof(float));

        B_NUM_HEAD_SEQ_LEN_HEAD_DIM = (float *)malloc(batch_size * num_heads * seq_len * head_dim * sizeof(float));

        // Here we will start the memory allocation for (B,T,C) since after computation the shapes are brought back
        this->BTCHost = static_cast<float *>(malloc(batch_size * seq_len * d_model * sizeof(float))); // we already have the in buffer allocation so I wont worry about that for right now., this is for output. we bring back the original shape.
        cudaMalloc(reinterpret_cast<void **>(&BTC_device), batch_size * seq_len * d_model * sizeof(float));

        cudaMalloc((void **)&tempX, batch_size * seq_len * d_model * sizeof(float));

        cudaMalloc((void **)&residualOutDevice, batch_size * seq_len * d_model * sizeof(float));

        // ---- S, P, O ---- are required for backpropagation allocate here according to required size.
        S = (float *)malloc(seq_len * batch_size * num_heads * head_dim * sizeof(float));

        cudaMalloc((void **)&P, batch_size * num_heads * seq_len * seq_len * sizeof(float));

        O = (float *)malloc(batch_size * num_heads * seq_len * head_dim * sizeof(float));

        // (B, n_head, T, head_dim) s
        cudaMalloc((void **)&value_mat, batch_size * num_heads * seq_len * head_dim * sizeof(float));
        cudaMalloc((void **)&Q_cache, batch_size * num_heads * seq_len * head_dim * sizeof(float));
        cudaMalloc((void **)&K_cache, batch_size * num_heads * seq_len * head_dim * sizeof(float));

        cudaMalloc((void **)&d_output_bias, d_model * sizeof(float));
        cudaMalloc((void **)&x_device, batch_size * seq_len * d_model * sizeof(float));

        cudaMalloc((void **)&output_projection_x, batch_size * seq_len * d_model * sizeof(float));
        cudaMalloc((void **)&output_project_xt, batch_size * seq_len * d_model * sizeof(float));

        cudaMalloc((void **)&normalized_xt, batch_size * seq_len * d_model * sizeof(float));

        cudaMalloc((void **)&normalized_x, batch_size * seq_len * d_model * sizeof(float));

        cudaMalloc((void **)&layer_norm_x, batch_size * seq_len * d_model * sizeof(float));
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
    T *h_key = static_cast<T *>(malloc(n * sizeof(T)));

    cudaMemcpy(h_key, key, n * sizeof(T), cudaMemcpyDeviceToHost);

    bulkRelease<T>(
        {{h_key, n * sizeof(T), name}});

    free(h_key);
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

void Attention::masking(float *arr, float val) const {
    UpperTriangularMasking(arr, val, batch_size, num_heads, seq_len);
}

float* Attention::ReformShape(float *arr) const {
    ReformShapeWrapper(
    arr,
    BTC_device,
    batch_size,
    seq_len,
    d_model,
    num_heads,
    head_dim);
    return BTC_device;
}

float* Attention::attentionScore(float *x) {
    if (debug)
        releaseBin(x, "embedding.bin", batch_size * seq_len * d_model);

    cudaMemcpy(tempX, x, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToDevice);

    if (debug)
        releaseBin(tempX, "temp_x.bin", batch_size * seq_len * d_model);

    // Layer normalization of x. Note: that the x pointer is modified.
    layerNorm->forward(x);

    cudaMemcpy(layer_norm_x, x, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToDevice);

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
    cudaMemcpy(Q_cache, Q, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(K_cache, K, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(value_mat, V, batch_size * seq_len * num_heads * head_dim * sizeof(float), cudaMemcpyDeviceToDevice);

    if (debug)
        QKVShapeDebuggerReShaped(Q, K, V);

    // (batch_size, num_head, seq_len, head_dim) to (batch_size, num_head, head_dim, seq_len)
    key->transposeKeyForAttnScore(DeviceKt);

    if (debug)
        releaseBin(DeviceKt, "tranposed_k.bin", batch_size * seq_len * num_heads * head_dim);

    QK_matmul(Q, DeviceKt, DeviceQKT, seq_len, head_dim, batch_size, num_heads);

    if (debug)
        releaseBin(DeviceQKT, "qkt.bin", batch_size * seq_len * num_heads * seq_len);

    scalerDvisionAcrossMat(DeviceQKT); // sqrt(head_dim)

    if (debug)
        releaseBin(DeviceQKT, "sqrt_d_head.bin", batch_size * seq_len * num_heads * seq_len);

    // -1e9f
    masking(DeviceQKT, -INFINITY);

    if (debug)
        releaseBin(DeviceQKT, "casual_masking.bin", batch_size * seq_len * num_heads * seq_len);

    softmax(DeviceQKT, deviceSoftmaxOut, batch_size * num_heads * seq_len * seq_len, seq_len, num_heads, batch_size);

    // cache P  = softmax(x)
    cudaMemcpy(P, deviceSoftmaxOut, batch_size * seq_len * num_heads * seq_len * sizeof(float), cudaMemcpyDeviceToDevice);

    if (debug)
        releaseBin(deviceSoftmaxOut, "softmaxed_attn.bin", batch_size * seq_len * num_heads * seq_len);

    QKVMatmulFinal(
        deviceSoftmaxOut, // (batch_size, num_head, seq_len, seq_len)
        V,                // (batch_size, num_head, seq_len, head_dim)
        softmax_qkv_out,    // (batch_size, num_head, seq_len, head_dim)
        seq_len,
        head_dim,
        num_heads,
        batch_size);

    if (debug)
        releaseBin(softmax_qkv_out, "attn_score.bin", batch_size * num_heads * seq_len * head_dim);

    float *reformed_tensor = ReformShape(softmax_qkv_out);

    if (debug)
        releaseBin(reformed_tensor, "re_shaped_multi_head.bin", batch_size * seq_len * d_model);

    cudaMemcpy(output_projection_x, reformed_tensor, batch_size * seq_len * d_model * sizeof(float), cudaMemcpyDeviceToDevice);

    float *projectedBTC = outputProj->forward(reformed_tensor);

    if (debug)
        releaseBin(projectedBTC, "out_put_proj.bin", batch_size * seq_len * d_model);

    float *residual_out = addResidual(projectedBTC, tempX);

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
    cudaMalloc(&promptX, B * T * d_model * sizeof(float));
    cudaMalloc(&promptResidualOut, B * T * d_model * sizeof(float));
    cudaMalloc(&reformedShapePrompt, B * T * d_model * sizeof(float));

    cudaMemcpy(promptX, prompt, B * T * d_model * sizeof(float), cudaMemcpyDeviceToDevice);

    layerNorm->forward(prompt, B, T);
    // batch_size = 1, token_length = seq_len
    float *Q = query->forward(prompt, B, T);
    float *K = key->forward(prompt, B, T);
    float *V = value->forward(prompt, B, T);

    // multi headed attention
    Q = query->reshapeHead(B, T); // (B, n_head, seq_len, head_dim)
    K = key->reshapeHead(B, T);   // (B, n_head, seq_len, head_dim)
    V = value->reshapeHead(B, T); // (B, n_head, seq_len, head_dim)

    // This is completely okay for now.
    // Not a method that high performing API would invoke.
    cudaMalloc((void **)&keyTransposedPrompt, B * T * num_heads * head_dim * sizeof(float));
    cudaMalloc((void **)&qktPrompt, B * num_heads * T * T * sizeof(float));
    cudaMalloc((void **)&softmaxedPrompt, B * num_heads * T * T * sizeof(float));
    cudaMalloc((void **)&attnScorePrompt, B * num_heads * T * head_dim * sizeof(float));

    key->transposeKeyForAttnScore(keyTransposedPrompt, B, T);

    QK_matmul(Q, keyTransposedPrompt, qktPrompt, T, head_dim, B, num_heads);
    ScalerDvisionElem(qktPrompt, B, num_heads, T, head_dim);
    UpperTriangularMasking(qktPrompt, -INFINITY, B, num_heads, T);

    softmax(qktPrompt, softmaxedPrompt, B * num_heads * T * T, T, num_heads, B);

    QKVMatmulFinal(softmaxedPrompt, V, attnScorePrompt, T, head_dim, num_heads, B);

    ReformShapeWrapper(
        attnScorePrompt,
        reformedShapePrompt,
        B,
        T,
        d_model,
        num_heads,
        head_dim);

    float *contact = outputProj->forward(reformedShapePrompt, B, T);
    float *add = addResidual(contact, promptX, B, T);

    return add;
}


float* Attention::addResidual(float *input, float* temp) const {

    vectorKernel(input, temp, residualOutDevice, batch_size * seq_len * d_model);

    return residualOutDevice;
}

float *Attention::addResidual(float *input, float *temp, const int B, const int T) const {
    vectorKernel(input, temp, promptResidualOut, B * T * d_model);

    return promptResidualOut;
}


AttentionParams Attention::getParams() const {
    return {
        .S = S, // actual value copied from QKV
        .P = P,
        .O = O,
        .V = value_mat,

        .DEVCIE_BUFFER_BTC = BTC_device,
        .DEVICE_BUFFER_MULTIHEAD = softmax_qkv_out,

        .Q_cache = Q_cache,
        .K_cache = K_cache,

        .x = tempX, // last pointer my guess is this wont be modified anytime soon.
        .normalized_xt = normalized_xt,
        .normalized_x = layer_norm_x,

        .mean_cache = layerNorm->getMean(),
        .std_dev_cache = layerNorm->getStdDev(),
        .gamma = layerNorm->getGammaDevice(),
        .beta = layerNorm->getBeta(),

        .device_WQ = query->getWeightDevice(),
        .device_WK = key->getWeightDevice(),
        .device_WV = value->getWeightDevice(),

        .wo = outputProj->getWeightDevice(),
        .wo_bias = outputProj->getBiasDevice(),

        .doutput_bias = d_output_bias,

        .bias_q = query->getBiasDevice(),
        .bias_k = key->getBiasDevice(),
        .bias_v = value->getBiasDevice(),

        .output_porjection_x = output_projection_x,
        .output_project_xt = output_project_xt,

        .device_embedding_paramaters = embeddings->getEmbeddingParameterDevice()};
}


Attention::~Attention() {
    cudaFree(DeviceKt);
    cudaFree(DeviceQ);
    cudaFree(DeviceQKT);

    cudaFree(softmax_qkv_out);

    cudaFree(deviceQKTSqrtD);

    (BTC_MULTI_HEAD_BUFFER_HOST != nullptr ? free(BTC_MULTI_HEAD_BUFFER_HOST) : void());

    (BTCHost != nullptr ? free(BTCHost) : void());

    // for prompt

    (keyTransposedPrompt != nullptr ? cudaFree(keyTransposedPrompt) : cudaSuccess);
    (qktPrompt != nullptr ? cudaFree(qktPrompt) : cudaSuccess);
    (softmaxedPrompt != nullptr ? cudaFree(softmaxedPrompt) : cudaSuccess);
    (attnScorePrompt != nullptr ? cudaFree(attnScorePrompt) : cudaSuccess);
    (promptX != nullptr ? cudaFree(promptX) : cudaSuccess);
    (promptResidualOut != nullptr ? cudaFree(promptResidualOut) : cudaSuccess);
    (reformedShapePrompt != nullptr ? cudaFree(reformedShapePrompt) : cudaSuccess);

    cudaFree(tempX);

    cudaFree(deviceSoftmaxOut);
    cudaFree(deviceValue);
    cudaFree(QKVOutDeviceOut); // we could free in the individual method but if we never call them then its never free.

    cudaFree(BTC_device);
    cudaFree(residualOutDevice);

    cudaFree(d_output_bias);

    free(B_NUM_HEAD_T_T);
    free(B_NUM_HEAD_SEQ_LEN_HEAD_DIM);

    free(S);
    cudaFree(P);
    free(O);
    cudaFree(value_mat);

    cudaFree(output_projection_x);
    cudaFree(output_project_xt);

    cudaFree(normalized_xt);
    cudaFree(normalized_x);

    cudaFree(Q_cache);
    cudaFree(K_cache);

    cudaFree(layer_norm_x);
}