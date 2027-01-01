#include "include/helper.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <chrono>
#include "include/tensor.hpp"
#include "include/utils.hpp"
#include "include/cache_out.hpp"
#include "forward/interface.hpp"
#include "forward/Compute_apis/api_helper.h"
#include "forward/Compute_apis/Controlled_apis/foward/linear_api.h"
#include "GPT_Structure /unordered_map.hpp"
#include "include/data_loader.hpp"


// Again my background is beginner here with little concept from C
// Transformer are complex neural network architecture so I will focus on
// making the things right at first rather than micro level optimization
// The goal is to learn the underlying concept we can always bring the performance up later on.

// I hand-typed this again why not
// I created a monolith here never mind.

// nvcc src/main.cpp src/kernel/utils.cu src/forward/Kernel/layer_norm.cu src/forward/Kernel/embedding.cu src/forward/Kernel/linear.cu src/forward/Kernel/attention_head.cu src/forward/Kernel/interface.cu src/backpropagation/Kernel/interface_back.cu -o src/bin/attention
// ./src/bin/attention

// backprop https://arxiv.org/p  model->train(epoch);df/2307.08691

// purely for learning, not even expecting to job related to this in the future, I might not be smart enough to crack these C++ interviews not even close.
// find . -name "*.cpp" -o -name "*.hpp" | xargs wc -l


int main()
{
    cudaDeviceSynchronize();
    const auto start = std::chrono::high_resolution_clock::now();

    bool debug = false;
#ifdef DEBUG
    debug = true;
#endif

    bool engine_run = false;

#ifdef ENGINE_RUN
    engine_run = true;
#endif

    int d_model = 128;
    // that depends upon the data that you are passing.
    int num_heads = 16;
    int batch_size = 16;
    int seq_len = 16;
    int epoch = 2250;
    // int epoch = 20;
    bool drop_last = true; // for training set this to false, if someone is serious about this email me. the cost of implementing this feature will affect everything in depth many tradeoffs

    const std::string path = "./src/data/chunk.txt";

    const auto utils = std::make_unique<Utility>();

    const auto textEncoderFile = std::make_unique<EncoderText>();

    textEncoderFile->loadTextChunk(path); // load that into char arr

    std::vector<char> charPool = textEncoderFile->getFileAsChar();
    const auto helper = std::make_unique<Helper>(charPool);

    int vocab_size = helper->vocab_size();

    releaseHyperParameters(
        d_model,
        vocab_size,
        batch_size,
        seq_len,
        num_heads); // write the hyperparameters down

    epoch = debug == true ? 1 : epoch;

    const std::vector<int> &encodedData = helper->getEncodedList();

    const auto dataLoader = std::make_unique<DataLoader>(batch_size, seq_len, encodedData);
    // dataLoader->inspectData();

    const auto model = std::make_unique<AttentionInterface>(
        d_model,
        num_heads,
        batch_size,
        seq_len,
        drop_last,
        vocab_size,
        dataLoader->getBatches(),
        debug,
        engine_run);

    // Debug comparisons require fresh forward/backward dumps for this config.
    if (debug)
        model->train(epoch);
     // For this 12-character prompt, the position-wise next-character target is
     // "he cat sat o"; the final-position next character is 'o'.
    // const std::string prompt = "the cat sat. the dog ran.";
    // model->train(epoch);
    // model->forward(prompt, charPool);



    // const auto tensor = std::make_unique<Tensor<float>>(std::vector<int>{2, 3, 4}, DEVICE, Normal);
    // utils->printFlatArray3D<float>(tensor->get(), 2, 3, 4, false, "device");
    // // // network.printMap();

    // check mark init in the linear api works.
    const auto linear = make_unique<LinearAPI<float>>(8, 8);
    const auto tensor = std::make_unique<Tensor<float>>(std::vector<int>{2, 3, 4}, DEVICE, Normal);

    vector<int> resultantShape;

    for (size_t i = 0; i < tensor->shape.size(); ++i) {
        int shapeElement = tensor->shape[i];
        if (i == tensor->shape.size() - 1) {
            // if this is the last element
            shapeElement = linear->feature_out;
        }
        resultantShape.push_back(shapeElement);
        std::cout << shapeElement << ":" << i << std::endl;
    }




    const auto end = std::chrono::high_resolution_clock::now();
    cudaDeviceSynchronize(); // CPU is waiting for the GPU to finish
    const std::chrono::duration<double, std::milli> duration = end - start;

    if (!(debug))
    {
        std::cout << "Total time C++ execution (with sync overhead): " << duration.count() << " ms\n";
    }

    return 0;
}