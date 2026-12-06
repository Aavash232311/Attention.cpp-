//
// Created by avash on 12/5/26.
//

#ifndef CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
#define CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
#include "../linear.hpp"


extern "C"
{
    void* Linear_Create(
            const int feature_in,
            const int feature_out,
            const int seq_len,
            const int batch_size,
            const int n_head,
            const int debug,
            const int device)
    {
        return new Linear<float>(
            feature_in,
            feature_out,
            seq_len,
            batch_size,
            n_head,
            debug != 0,
            static_cast<Location>(device)
        );
    }


    void Linear_Destroy(void* handle)
    {
        delete static_cast<Linear<float>*>(handle);
    }


    float* Linear_ReshapeHead(void* handle)
    {
        return static_cast<Linear<float>*>(handle)->reshapeHead();
    }

    float* Linear_TransposeMiddle4DTensor(void* handle)
    {
        return static_cast<Linear<float>*>(handle)->transposeMiddle4DTensor();
    }


    float* Linear_GetBiasDevice(void* handle)
    {
        return static_cast<Linear<float>*>(handle)->getBiasDevice();
    }


    float* Linear_GetWeightDevice(void* handle)
    {
        return static_cast<Linear<float>*>(handle)->getWeightDevice();
    }


    float* Linear_GetMultiHeadedDevice(void* handle)
    {
        return static_cast<Linear<float>*>(handle)
            ->getMultiHeadedDevice();
    }


    float* Linear_Forward(void* handle, float* val)
    {
        return static_cast<Linear<float>*>(handle)
            ->forward(val);
    }

    void Linear_InitParams(void* handle, const int fan_in, const int fan_out)
    {
        static_cast<Linear<float>*>(handle)->LinearParams(fan_in, fan_out);
    }


    float* Linear_ReshapeHeadEx(void* handle, const int B, const int prompt_seq_len)
    {
        return static_cast<Linear<float>*>(handle)->reshapeHead(B, prompt_seq_len);
    }

    float* Linear_ForwardEx(void* handle, float* val, const int b, const int prompt_seq_len)
    {
        return static_cast<Linear<float>*>(handle)->forward(val, b, prompt_seq_len);
    }


    void Linear_TransposeKeyForAttnScore(void* handle, float* buffer_out_d)
    {
        static_cast<Linear<float>*>(handle)->transposeKeyForAttnScore(buffer_out_d);
    }

    float* Linear_TransposeMiddle4DTensorEx(void* handle, const int B, const int prompt_seq_len)
    {
        return static_cast<Linear<float>*>(handle)->transposeMiddle4DTensor(B, prompt_seq_len);
    }

    // Overloaded transpose key
    void Linear_TransposeKeyForAttnScoreEx(void* handle, float* buffer_out_d, const int b, const int prompt_seq_len)
    {
        static_cast<Linear<float>*>(handle)->transposeKeyForAttnScore(buffer_out_d, b, prompt_seq_len);
    }
}

#endif //CHARACTER_TRANSFORMER_LINEAR_BUILDINGS_HPP
