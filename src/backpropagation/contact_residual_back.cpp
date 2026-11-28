//
// Created by avash on 11/27/26.
//

#include "contact_residual_back.hpp"

void ContactResidualBack::outputProj() {
    linearBack->backward(
    model_params.attention_head.output_porjection_x,
    model_params.dl_dh_output,
    model_params.attention_head.wo,
    model_params.WoT,
    model_params.attention_head.output_project_xt,
    model_params.d_weight_output_project,
    model_params.attention_head.doutput_bias,
    model_params.upstream_grad_output_proj,
    false,
    true);

    if (debug)
    {
        pyDebuggerReleaseStage9();
    }
}