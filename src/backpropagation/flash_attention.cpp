//
// Created by avash on 11/27/26.
//

#include "flash_attention.hpp"


void FlashAttention::transpose4DLastTwoPT(
    float *arr_d,
    float *arr_d_out,
    const int x,
    const int y,
    const int z,
    const int z1
    ) {
    TransposeKey(
    arr_d,
    arr_d_out,
    y,  // num_heads
    z1, // head_dim  (last dim, the one being moved)
    x,  // batch_size
    z,  // seq_len
    false);
}

void FlashAttention::opv_upstream_gradient(Tensor4 shape) {
    // Transposing P^T and V^T because they share common kernel logic.

    if (debug) // release the default pointer.
        pyDebuggerReleaseStage4();

    // For P^T
    transpose4DLastTwoPT(
        model_params.attention_head.P,
        model_params.P_T_device_out,
        batch_size,
        num_heads,
        seq_len,
        seq_len);

    // For V^T
    transpose4DLastTwoVT(
        model_params.attention_head.V, // (B, n_head, T, head_dim)
        model_params.V_T_device_out, // (B, n_head, head_dim, T) out
        num_heads,                       // according to the shape of P
        head_dim,
        batch_size,
        seq_len);

    // the upstream gradient G from our LM head ignoring the FFN is of shape (B, T, C)
    // we need to re-arrange in terms of (batch_size, seq_len, num_head, head_dim)
    // Remember:- this does not changes the values just the way of writing it, its flat anyway.
    multiHeadG(
        model_params.upstream_grad_output_proj,   // (B, T, C)
        model_params.Un_contact_G_Upstream, // (B, n_head, seq_len, head_dim)
        num_heads,
        head_dim,
        batch_size,
        d_model,
        seq_len);


    // now we are doing to multiply P^T G and G V^T

    dv(
        model_params.P_T_device_out,       // PT
        model_params.Un_contact_G_Upstream, // G uncontacted G (B, n_head, seq_len, head_dim)
        model_params.dV,                   // dv
        batch_size,                            // batch_size
        num_heads,                             // num_heads
        seq_len,                               // seq_len
        head_dim                               // head_dim
    );

    dp(
        model_params.V_T_device_out,       // VT
        model_params.Un_contact_G_Upstream, // G uncontacted G (B, n_head, seq_len, head_dim)
        model_params.dP,                   // dp
        batch_size,                            // batch_size
        num_heads,                             // num_heads
        seq_len,                               // seq_len
        head_dim                               // head_dim
    );

    /*
        It's been a while not, been through a lot so. Just a small re-cap

        J(P1) = diag(P1) - P1^T P1  where P1 is exactly the one row of P = softmax(s) matrix and P1 diag is [seq_len, seq_len] dimension matrix,
        and at the end we multiply that d(scores)_row = J(P1) @ dP_row is I am not wrong ofcourse.
    */

    if (debug)
        pyDebuggerReleaseStage5();
    // Note: the bug is here since the kernel looks fine after I unit tested it on collab.
    const int soft_back_total = batch_size * num_heads * seq_len * seq_len;

    softmaxBackGrad(
        model_params.attention_head.P, // (B, H, T, T)
        model_params.dP,               // (B, H, T, T)
        model_params.d_softmax_upstream,
        soft_back_total,
        batch_size,
        seq_len,
        num_heads);

    // dQ, and dK gradient is from this so
    // I used using output project that's the bug-+

    // Bug found pointer P is modified somewhere in the code.

    if (debug)
        pyDebuggerReleaseStage6();

    //  dQ = 1/sqrt(dk) GK
    GolfKiloBackGrad(
        1.0 / sqrtf(static_cast<float>(head_dim)), // constant that I like to call
        model_params.d_softmax_upstream,              // G (B, H, T, T)
        model_params.attention_head.K_cache,
        model_params.dQ, // (batch_size, num_head, seq_len, head_dim)
        batch_size,
        num_heads,
        seq_len,
        head_dim);

    // beautiful not run to debug this but more hungry than ever now.

    // G^T here without wrapper method, just do it.
    TransposeKey(
        model_params.d_softmax_upstream,
        model_params.d_score_t,
        num_heads,  // num_heads
        seq_len,    // seq_len
        batch_size, // batch_size
        seq_len,    // seq_len
        false);

    // dK = G^T Q
    MatMul4D(
        model_params.d_score_t, //  (B, H, T, T)
        model_params.attention_head.Q_cache, // (batch_size, num_head, seq_len, head_dim)
        model_params.dK,
        1.0 / sqrtf((float)head_dim),
        batch_size,
        num_heads,
        seq_len,
        seq_len,
        head_dim);

    /*
        Note: consider a linear function z = Wh + b

        partial L / partial h = L/z w^T

        Mathematical intention: We have currently not accounted for
        linear transformation that goes into QKV now
        we have already serviced the formula.

        Gonna use 1 kernel re-peact the operation

    */

    NormLinearNet();


    if (debug)
        pyDebuggerReleaseStage7();
}

void FlashAttention::GolfKiloBackGrad(
    const float N,  // scaling factor 1/sqrt(dk)
    float *G, // (batch_size, num_head, seq_len, seq_len)
    float *K, //  (batch_size, num_head, seq_len, head_dim) passing in the re-shaped head for valid matrix multiplication
    float *out,
    const int batch_size,
    const int num_head,
    const int seq_len,
    const int head_dim) const {
    MatMul4D(
        G,   //  (batch_size, num_head, seq_len, seq_len) = (a, b, c, d)
        K,   // (batch_size, num_head, seq_len, head_dim)
        out, // (batch_size, num_head, seq_len, head_dim)
        N,   // scaling factor (1/sqrt(dk))
        batch_size,
        num_heads,
        seq_len,
        seq_len,
        head_dim);
}

void FlashAttention::softmaxBackGrad(
        float *P,   // (batch_seq, num_head, seq_len, seq_len)
        float *dY,  // (batch_size, num_head, seq_len, seq_len)
        float *out, // I believe its the same shape here.
        const int N,      // I believe this is supposed to be N of P
        const int batch_size,
        const int seq_len,
        const int n_head)
{
    softmaxBackGradKernel(
        P,
        dY,
        out,
        N,
        batch_size,
        seq_len,
        n_head);
}

void FlashAttention::dp(
    float *VT, // (B, n_head, head_dim, T)
    float *G,  // (B, n_head, T, head_dim)
    float *dp, //  (B, n_head, T, T)
    const int batch_size,
    const int num_heads,
    const int seq_len,
    const int head_dim) {
    MatMul4D( // remember the order.
       G,
       VT,
       dp,
       1.0f,
       batch_size,
       num_heads,
       seq_len,  // c
       head_dim, // d
       seq_len); // e
}

void FlashAttention::dv(
        float *PT, // (batch_size, num_heads, seq_len, seq_len )
        float *G,  // (B, n_head, seq_len, head_dim)
        float *dv, // (batch_size, num_heads, seq_len, head_dim)
        const int batch_size,
        const int num_heads,
        const int seq_len,
        const int head_dim) {
    MatMul4D(
        PT,
        G,
        dv,
        1.0f,
        batch_size,
        num_heads,
        seq_len,
        seq_len,
        head_dim);
}

void FlashAttention::multiHeadG(
    float *G, // (B, T, C)
    // note: its been months I don't remember how I wrote forward pass :)
    float *G_multi_headed, // (B, n_head, seq_len, head_dim)
    const int num_head,
    const int head_dim,
    const int batch_size,
    const int d_model,
    const int seq_len)
{
    multiHeadedAttention(
     G,
     G_multi_headed,
     num_head,
     head_dim,
     batch_size,
     d_model,
     seq_len);
}

void FlashAttention::transpose4DLastTwoVT(
    float *arr_d,
    float *arr_d_out,
    const int x,
    const int y,
    const int z,
    const int z1)
{
    TransposeKey(
        arr_d,
        arr_d_out,
        x,
        y,
        z,
        z1,
        false);
}