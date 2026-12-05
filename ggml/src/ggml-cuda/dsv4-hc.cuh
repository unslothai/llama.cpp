#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_first/gate_scale_out: the first and the last node of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2];
// gate_first is the input SCALE, or the SIGMOID itself when the chain has no input scale
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_first = nullptr, const ggml_tensor * gate_scale_out = nullptr);
