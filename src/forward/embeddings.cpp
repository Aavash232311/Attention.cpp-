//
// Created by avash on 11/18/26.
//

#include "embeddings.hpp"

template <typename T>
Embeddings<T>::Embeddings(const int d_model, const int vocab_size, const int seq_len, const int batch_size, const bool debug)
    : d_model(d_model), vocab_size(vocab_size), seq_len(seq_len), batch_size(batch_size), debug(debug)
{
    devicePositionalEncoding = make_unique<Tensor<T>>(vector<int>{seq_len, d_model}, DEVICE);
    positionalEmbeddings(devicePositionalEncoding->get(), seq_len, d_model);

    tokenEmbeddings = Initializer::EmbeddingInit(vocab_size, d_model);
    const unique_ptr<T[]> hostEmbeddings(utils->TwoDVectorToFlatMem(tokenEmbeddings));
    deviceEmbeddings = make_unique<Tensor<T>>(vector<int>{vocab_size, d_model}, DEVICE);
    cudaMemcpy(deviceEmbeddings->get(), hostEmbeddings.get(),static_cast<size_t>(vocab_size) * d_model * sizeof(float), cudaMemcpyHostToDevice);

    const std::vector<int> outputShape{batch_size, seq_len, d_model};
    deviceFinalEmbeddings = make_unique<Tensor<T>>(outputShape, DEVICE);
    lookupDeviceOut = make_unique<Tensor<T>>(outputShape, DEVICE);
}

template <typename T>
void Embeddings<T>::freePromptBuffers()
{
    deviceXPrompt.reset();
    lookupDeviceOutPrompt.reset();
    deviceEmbeddingsFinalPrompt.reset();
}

template <typename T>
void Embeddings<T>::allocateGradStatus() {
    allocate_grad = true;
}

template <typename T>
void Embeddings<T>::allocateGrad() {
    grad = make_unique<Tensor<T>>(vector<int>{vocab_size, d_model}, DEVICE);
    allocateGradStatus();
}



/**
 * @class Embeddings
 * @brief Embedding forward, token embeddings and positional encoding.
 *
 *
 * @param currentBatch batch (B, T) from the host.
 * @warning expects the batch in GPU
 *
 * @warning  returns BTC tensor from the device
 * @returns returns BTC tensor from the device
 * @author Avash Lamichhane
 *
 */
template <typename T>
float *Embeddings<T>::forward(const Batch &currentBatch)
{
    lookup(currentBatch.x, deviceEmbeddings->get(), lookupDeviceOut->get(), d_model, seq_len, batch_size, vocab_size);
    addEmbeddings(lookupDeviceOut->get(), devicePositionalEncoding->get(),deviceFinalEmbeddings->get(), d_model, seq_len, batch_size);
    debug = false;
    return deviceFinalEmbeddings->get();
}

template <typename T>
float *Embeddings<T>::forward(const int *prompt, const int B, const int prompt_seq_len)
{
    freePromptBuffers();
    deviceXPrompt = make_unique<Tensor<int>>(vector<int>{B, prompt_seq_len}, DEVICE);

    const std::vector<int> outputShape{B, prompt_seq_len, d_model};
    lookupDeviceOutPrompt = make_unique<Tensor<T>>(outputShape, DEVICE);
    deviceEmbeddingsFinalPrompt = make_unique<Tensor<T>>(outputShape, DEVICE);

    // Inference callers pass the GPU buffer returned by vectorToFlatStrip(..., "gpu").
    cudaMemcpy(deviceXPrompt->get(), prompt,static_cast<size_t>(B) * prompt_seq_len * sizeof(int), cudaMemcpyDeviceToDevice);

    lookup(deviceXPrompt->get(), deviceEmbeddings->get(), lookupDeviceOutPrompt->get(), d_model, prompt_seq_len, B, vocab_size);
    addEmbeddings(lookupDeviceOutPrompt->get(), devicePositionalEncoding->get(),deviceEmbeddingsFinalPrompt->get(), d_model, prompt_seq_len, B);

    return deviceEmbeddingsFinalPrompt->get();
}
