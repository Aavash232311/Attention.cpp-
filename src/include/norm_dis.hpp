#pragma once
#include <iostream>

using namespace std;


// make it contagious even though not initialized in the GPU
class Initializer
{
public:
    static vector<vector<float>> EmbeddingInit(const int vocabSize, const int dModel)
    {
        std::mt19937 gen(1234);
        constexpr float stdDev = 0.9f; // GPT style; use std::sqrt(2.0f / dModel) for He init

        normal_distribution<float> gaussian(0.0f, stdDev);

        vector<vector<float>> tokenEmbeddings(vocabSize, vector<float>(dModel));

        for (int i = 0; i < vocabSize; ++i)
            for (int j = 0; j < dModel; ++j)
                tokenEmbeddings[i][j] = gaussian(gen);

        return tokenEmbeddings;
    }
};