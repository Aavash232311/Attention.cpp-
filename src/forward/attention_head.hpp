#pragma once
#include "../include/helper.hpp"
#include <cuda_runtime.h>
#include <memory>
#include <cstdio>

#include "../include/utils.hpp"
#include "../include/tensor.hpp"
#include "../forward/linear.hpp"
#include "../forward/embeddings.hpp"
#include "../forward/layer_norm.hpp"
#include "../GPT_Structure /unordered_map.hpp"
#include "../include/attention_params.hpp"
#include "../include/cache_out.hpp"

extern "C" void vectorKernel(float *A, float *B, float *C, int N);
extern "C" void ScalerDvisionElem(float *arr, int batch, int n_head, int seq_len, int head_dim);
extern "C" void softmax(float *arr, float *out, int N, int seq_len, int n_head, int batch_size);
extern "C" void QK_matmul(float *Q, float *Kt, float *out, int M, int N, int batch_size, int num_heads);
extern "C" void UpperTriangularMasking(float *arr, float val, int batch_size, int n_head, int seq_len);
extern "C" void QKVMatmulFinal(float *QK, float *V, float *out, int seq_len, int d_head, int n_head, int batch_size);
extern "C" void ReformShapeWrapper(float *arr, float *out, int batch_size, int seq_len, int d_model, int num_head, int head_dim);
extern "C" void Reform_B_NTH_BTC(float *arr, float *out, int batch_size, int seq_len, int d_model, int num_head, int head_dim);
extern "C" void SwapNS(float *arr, float *out, int batch_size, int seq_len, int num_heads, int head_dim, bool reverse);
class Attention
{
public:
    int d_model;
    int vocab_size;
    int num_heads;
    int seq_len;
    int batch_size;
    int head_dim;

    std::unique_ptr<Utility> utils = std::make_unique<Utility>();
    std::unique_ptr<Embeddings<float>> embeddings{}; // called in the constructor good.
    Linear<float> *key = nullptr;
    Linear<float> *query = nullptr;
    Linear<float>* value = nullptr;
    Linear<float>* outputProj = nullptr;
    std::unique_ptr<LayerNorm<float>> layerNorm;

    std::unique_ptr<Tensor<float>> DeviceKt;
    std::unique_ptr<Tensor<float>> DeviceQ;
    std::unique_ptr<Tensor<float>> DeviceQKT;
    // shape is like B, num head, head_dim, seq_len
    std::unique_ptr<Tensor<float>> BTC_MULTI_HEAD_BUFFER_HOST;

    std::unique_ptr<Tensor<float>> B_NUM_HEAD_T_T;

    std::unique_ptr<Tensor<float>> B_NUM_HEAD_SEQ_LEN_HEAD_DIM;

    bool debug = true;

    std::unique_ptr<Tensor<float>> deviceQKTSqrtD;

    std::unique_ptr<Tensor<float>> deviceSoftmaxOut;

    // QKV part allocation, Softmax(QK/sqrt(d_model)) V
    std::unique_ptr<Tensor<float>> QKVOutDeviceOut;
    std::unique_ptr<Tensor<float>> deviceValue;

    // Allocation for re-connecting the heads.
    std::unique_ptr<Tensor<float>> BTCHost;
    std::unique_ptr<Tensor<float>> BTC_device;
    // same buffer for temp


    std::unique_ptr<Tensor<float>> residualOutDevice;

    std::unique_ptr<Tensor<float>> tempX;
    std::unique_ptr<Tensor<float>> x_device;

    // ----- Parameter required for standard attention backpropagation not the flash ------
    // at the learning stage of mine this is fine as well

    // UNTIL AND UNLESS YOU REALLY KNOW WHAT YOU ARE DOING
    // YOU WONT EVER KNOW WHAT WENT WRONG
    // BUGS IN KERNEL ARE THAT QUIET ON TOP OF THIS INSANE
    // MATHEMATICS

    std::unique_ptr<Tensor<float>> softmax_qkv_out;

    std::unique_ptr<Tensor<float>> S;
    std::unique_ptr<Tensor<float>> P;
    std::unique_ptr<Tensor<float>> O;
    std::unique_ptr<Tensor<float>> value_mat;

    std::unique_ptr<Tensor<float>> Q_cache;
    std::unique_ptr<Tensor<float>> K_cache;

    std::unique_ptr<Tensor<float>> normalized_xt;
    // after the normalization we feed that "x" into the QK,andV parameter.

    std::unique_ptr<Tensor<float>> d_output_bias;

    // for backpropagation we need to cache this and transpose of x
    // that is needed for the local gradients of the weights.
    std::unique_ptr<Tensor<float>> output_projection_x;
    std::unique_ptr<Tensor<float>> output_project_xt;

    float *after_embedding_xt{};

    std::unique_ptr<Tensor<float>> normalized_x;

    std::unique_ptr<Tensor<float>> layer_norm_x;
    std::unique_ptr<Tensor<float>> keyTransposedPrompt;
    std::unique_ptr<Tensor<float>> qktPrompt;
    std::unique_ptr<Tensor<float>> softmaxedPrompt;
    std::unique_ptr<Tensor<float>> attnScorePrompt;
    std::unique_ptr<Tensor<float>> promptX;
    std::unique_ptr<Tensor<float>> promptResidualOut;
    std::unique_ptr<Tensor<float>> reformedShapePrompt;

    int *deviceX{};

    OrderedDict<std::string, std::unique_ptr<Linear<float>>> network{};

    /**
     *
     *  @class Attention
     *  @brief Attention constructor. The weights and biases are initialized here
     *  because we avoid using cudaMalloc() and cudaMemcpy() during each epoch,
     *  as doing so could significantly degrade performance.
     *
     * @note This is good as we do not allocate or copy memory when training.
     * But this lacks the flexibility to just pass in a tensor of a given shape and
     * pass through the attention head.
     *
     * @return None
     */
    Attention(
        int d_model,
        int vocab_size,
        int num_heads,
        int seq_len,
        int batch_size,
        bool debug);

private:
    void cacheInputForOutputProj(float *expandedPointer, float *compactCache) const;
public:
    // This method divides by sqrt of d_model so that atlast forward logic in this program looks readable to a normal human being.
    void scalerDvisionAcrossMat(float *QKt) const;

    static void releaseBin(int *key, const std::string &name, int n);
    static void releaseBin(float *key, const std::string &name, int n);

    void QKVShapeDebuggerReShaped(float *Q, float *K, float *V) const;
    void originalMultiHeadedQKVShapeDebugger(float *Q, float *K, float *V) const;
    void masking(float *arr, float val) const;

    // BEFORE (B, T, n_head, head_dim) AFTER: (B, T, C)
    float *ReformShape(float *arr) const;
    float *attentionScore(float *x) const;

    /**
     *
     * @class Attention
     * @attention forward()
     * @brief Forward pass to train
     *
     * @warning Used to train as this uses buffers initialized from the constructor.
     *
     * @param currentBatch object Batch from data loader.
     * @return final (B,T,C) tensor
     */
    float *forward(const Batch &currentBatch);

    void freePromptBuffers()
    {
        promptX.reset();
        promptResidualOut.reset();
        reformedShapePrompt.reset();
        keyTransposedPrompt.reset();
        qktPrompt.reset();
        softmaxedPrompt.reset();
        attnScorePrompt.reset();
    }

    /**
     *
     * @class Attention
     * @attention forward()
     * @brief Forward pass to prompt
     *
     * @note I am too lazy to write the entire forward pass mechanism again.
     * Learned parameters do not depend on the batch.
     * The above architectural decision is justified because we want to avoid
     * allocating, copying, or manipulating memory during training, as these
     * operations could significantly degrade performance.
     *
     * @note This is a temporary solution. Once we design a mechanism to save and load
     * trained weight and bias to existing attention clas instance we will replace that with this.
     * For now just to get the end result I will overload many methods here.
     *
     * @param prompt (B, T, C) tensor any batch
     * @param prompt_seq_len we can say this as block size. Length of token.
     * @param B = 1 if we pass in the prompt to the transformer.
     * @return final (B,T,C) tensor
     */
    float *forward(float *prompt, int B, int prompt_seq_len);

    float *addResidual(float *input, float *temp) const;
    float *addResidual(float *input, float *temp, int B, int T) const;
    AttentionParams attentionParameters{}; // just the reference so stack allocation is fine
    [[nodiscard]] AttentionParams getParams() const;
};
