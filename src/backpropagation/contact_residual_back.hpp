#pragma once
#include "../include/utils.hpp"
#include <memory>


#include "./interface_back.hpp"

using namespace std;
// Contact and add residual backpropagation

class ContactResidualBack : virtual public AutoGradEngine
{
public:
    ContactResidualBack(const int d_model, const int vocab_size, const int num_heads,
                        const int seq_len, const int batch_size, const bool debug, const bool engine_run)
        : AutoGradEngine(d_model, vocab_size, num_heads, seq_len, batch_size, debug, engine_run)
    {
    }

    /**
     * @class ContactResidualBack
     * @brief Backpropagation through output projection i.e contact parameters
     *
     *
     * @note Contact function is a linear function with weight and biases since we are using our custom linear class.
     *      Let us consider a linear function output_projection = attention Wo + b
     *      Where Wo is the contact parameter and b is the bias.
     *
     *     Wq, Wk, and Wv have (C, C) shape we can re-use that
     *     If these are gradients then no, AdamW or Adam later will need these values
     *
     * @warning This should always be called right after we get gradients from FFN or LM head. Right now we are ignoring FNN so its LM head.
     *
     * @important
     * @warning This method was added layer previously dl_dh was considered upstream gradient because I forgot this
     * contact projection. Now what I have done is make the Contact_G and gradient flowing deep in the attention head
     * as the gradient from this method of output project. Debugger flags green but remember debugger cannot debug
     * just everything just check the mathematical kernel operations.
     *
     * For now I think this works but in future if we got the accuracy that is in the random threshold then we might need to check this out
     * adf035f06eb37c1312bea700bc41b334a62d2b4f
     */
    void outputProj() override;
};