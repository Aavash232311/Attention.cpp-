#pragma once
#include "../include/utils.hpp"
#include <cuda_runtime.h>
#include <cstdio>


#include "./interface_back.hpp"

using namespace std;

/*
--------------------- delta w^t = upstream gardient for the attention head -------------------------------------
                            backpropagation through attention head
*/

// Note:- out = x + attn(x) is just adding two pieces together we will first do the backpropagation in the attention mechanism
// Lets go for S P O backpropagation here, its a mess but it is what it is.
// Note:- FFN is ignored for the time being.
// Note:- Python sanity check has helped me spot different kernel bugs

/*
    Shapes: dl_dw (B, C, vocab_size)
    P = softmax(x) shape (batch_size * num_heads * seq_len * seq_len )
*/

// Re-use this from linear.hpp
extern "C" void TransposeKey(float *arr, float *out, int num_heads, int head_dim, int batch_size, int seq_len, bool reverse);
// from utils.cu
extern "C" void multiHeadedAttention(float *ws, float *out, int num_head, int head_dimension, int batch_size, int d_model, int seq_len);
extern "C" void MatMul4D(float *A, float *B, float *C, float scale, int a, int b, int c, int d, int e);
extern "C" void softmaxBackGradKernel(float *P, float *dY, float *out, int N, int batch_size, int seq_len, int n_head);

class FlashAttention : virtual public AutoGradEngine
{
public:
    float *d_scores_device{};
    /**
     * @class FlashAttention: AutoGradEngine
     * @brief Transposes last two dimension of 4D tensor PT
     * @note You are unwrapping the tensor in the kernel in a different sense so this x, y, z, z1 generic passing wont work here.
     * transposes last two dimension of 4D tensor.
     *
     * @note Re-used Kernel logic from linear.hpp
     */
    static void transpose4DLastTwoPT(
        float *arr_d,
        float *arr_d_out,
        int x,
        int y,
        int z,
        int z1);

    /**
     * @class FlashAttention: AutoGradEngine
     * @brief Transposes last two dimension of 4D tensor VT
     *
     * transposes last two dimension of 4D tensor.
     * @note You are unwrapping the tensor in the kernel in a different sense so this x, y, z, z1 generic passing wont work here.
     * @note Re-used Kernel logic from linear.hpp
     */
    static void transpose4DLastTwoVT(
        float *arr_d,
        float *arr_d_out,
        int x, //
        int y,
        int z,
        int z1);

private: // Note-: very limited kernel operations here so for readability I am passing args and params.
    /*
        Note:- Upstream gradient G, ignoring the FFN for now, even if not ignored this step would be still the same
        if I am not wrong ofcourse because FFN are liners.

        Shape of G : (B, T, C)
        Shoe of PT: (batch_size * num_heads * seq_len * seq_len )

        In contact G for matrix multiplication. Remember contact does not changes the value,
        just re-arranges the tensor for us to be able to do the matrix multiplication easily.

    */

    static void multiHeadG(
        float *G, // (B, T, C)
        // note: its been months I don't remember how I wrote forward pass :)
        float *G_multi_headed, // (B, n_head, seq_len, head_dim)
        int num_head,
        int head_dim,
        int batch_size,
        int d_model,
        int seq_len);

    static void dv(
        float *PT, // (batch_size, num_heads, seq_len, seq_len )
        float *G,  // (B, n_head, seq_len, head_dim)
        float *dv, // (batch_size, num_heads, seq_len, head_dim)
        int batch_size,
        int num_heads,
        int seq_len,
        int head_dim);

    static void dp(
        float *VT, // (B, n_head, head_dim, T)
        float *G,  // (B, n_head, T, head_dim)
        float *dp, //  (B, n_head, T, T)
        int batch_size,
        int num_heads,
        int seq_len,
        int head_dim);

    // Now we will have to deal with softmax part.
    // Here G is dl_dh if I am not wrong again I am old
    static void softmaxBackGrad(
        float *P,   // (batch_seq, num_head, seq_len, seq_len)
        float *dY,  // (batch_size, num_head, seq_len, seq_len)
        float *out, // I believe its the same shape here.
        int N,      // I believe this is supposed to be N of P
        int batch_size,
        int seq_len,
        int n_head);

    // For S = QK^T part
    // I cannot think through optimization atm, lets get the model
    // to output something and then we will surely two another
    // data science project to analyse kernel performance.

    // anyway I will ignore optimization here,
    // even through its making me uncomfortable.

    /*
        From our derivation of the formula:
        dQ = 1/sqrt(dk) GK
        dK = 1/sqrt(dk) G^T Q
    */
    void GolfKiloBackGrad(
        float N,  // scaling factor 1/sqrt(dk)
        float *G, // (batch_size, num_head, seq_len, seq_len)
        float *K, //  (batch_size, num_head, seq_len, head_dim) passing in the re-shaped head for valid matrix multiplication
        float *out,
        int batch_size,
        int num_head,
        int seq_len,
        int head_dim) const;

public:
    FlashAttention(const int d_model, const int vocab_size, const int num_heads,
                   const int seq_len, const int batch_size, const bool debug, const bool engine_run)
        : AutoGradEngine(d_model, vocab_size, num_heads, seq_len, batch_size, debug, engine_run)
    {
    }

    // G = gradient from the interface (that's what I like to call even though it may not be std)
    // O = PV is there.
    // p = softmax(x)

    // dV = P^T G, order must match here.
    // dP = GV^T

    void opv_upstream_gradient(
        Tensor4 shape) override;
};