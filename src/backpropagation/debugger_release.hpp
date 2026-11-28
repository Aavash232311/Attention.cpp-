#pragma once
#include "../include/helper.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include "./interface_back.hpp"
#include "./flash_attention.hpp"
#include "./flash_attention_linear.hpp"
#include "./contact_residual_back.hpp"


#include "../include/cache_out.hpp"
#include "../include/netattention.hpp"
#include "../include/attention_params.hpp"

using namespace std;

// Releases debugger script for python project to check
// Autograd class and its child classes are getting messy

class AutogradEngineDebuggerRelease : public FlashAttention, public FlashAttentionLinear, public ContactResidualBack
{
public:
    AutogradEngineDebuggerRelease(const int d_model, const int vocab_size, const int num_heads,
                                  const int seq_len, const int batch_size, const bool debug, const bool engine_run)
        : AutoGradEngine(d_model, vocab_size, num_heads, seq_len, batch_size, debug, engine_run),
          FlashAttention(d_model, vocab_size, num_heads, seq_len, batch_size, debug, engine_run),
          FlashAttentionLinear(d_model, vocab_size, num_heads, seq_len, batch_size, debug, engine_run),
          ContactResidualBack(d_model, vocab_size, num_heads, seq_len, batch_size, debug, engine_run)
    {
    }

    /**
     * @class pyDebuggerReleaseStage1
     * @brief Releases parameters y, y predicted, delta, CE+softmax backpropagation, h (from lm head)
     *
     * Simply for stage one releases the above parameters from the attention interface class
     *
     * @note Call this only after dl_dz_upstream_gradient() and before gradient_linear <- transposes h^T
     * @warning Do not call this before the above methods are called as they tend to write garbage data.
     */
    void pyDebuggerReleaseStage1() override;
    /**
     * @class pyDebuggerReleaseStage3
     * @brief Releases parameters w^t, w and dl_dh (Which is the upstream gradient G)
     *
     * Simply for stage one releases the above parameters from the attention interface class
     *
     * @note Can call this in any order because w is independent of the result from previous things like h.
     */
    void pyDebuggerReleaseStage3() override;

    /**
     * @class pyDebuggerReleaseStage4
     * @brief Releases parameters P, V for now, reason this is a separate method is because we might have something else to release in future.
     *
     *
     * Simply for stage one releases the above parameters from the attention interface class
     *
     * @note Can call this in any order because w is independent of the result from pervious things like h.
     */
    void pyDebuggerReleaseStage4() override;

    /**
     * @class pyDebuggerReleaseStage5
     * @brief Releases parameters P^T and V^T for back most layer of the flash attention, also un-contact G of 3D tensor
     * Also UN-CONTACTS UPSTREAM GRADIENT G, from (B, T, C) to (batch_size, seq_len, num_head, head_dim)
     *
     * These methods are in sequential order, so this releases the P^T and V^T for a python debugger to verify and check
     * model_parameters.attention_head.P and model_parameters.attention_head.V should be consumed by the transpose Kernel.
     * @note Call this after all the 3, 2, 1 stage are released
     */
    void pyDebuggerReleaseStage5() override;
    /**
     * @class pyDebuggerReleaseStage6
     * @brief Releases parameters upstream gradient from the softmax kernel

     * @note Call this after all the 1, 2, 3, 4, and 5 are called stage are released
     */
    void pyDebuggerReleaseStage6() override;

    /**
     * @class pyDebuggerReleaseStage7
     * @brief Releases (1/sqrt(dk) GK) (1/sqrt(dk)) G^T Q d_score_t for the dK = N G^T Q part.
     * std dev and mean from the forward pass


    * @note Call this after all the 1, 2, 3, 4, 5, 6 and 7 are called stage are released
    */
    void pyDebuggerReleaseStage7() override;

    /**
     * @class pyDebuggerReleaseStage8
     * @brief Releases Weights of QKT transposed, shape of upstream dQ, dK, dV into BTC, G_x_hat


    * @note Releases Weights of QKT transposed
    * @bug or @warning if you allocate that weight Q, K, V host somewhere in the middle then it returns a problem not sure why.
    * This is the known issue here.
    */
    void pyDebuggerReleaseStage8() override;

    /**
     * @class pyDebuggerReleaseStage9
     * @brief Releases the linear gradients of the contact, output project


    * @note Releases the output param contact parameter
    */
    void pyDebuggerReleaseStage9() override;

    void pyDebuggerReleaseStage10() override;

    void pyDebuggerReleaseStage11() override;
};