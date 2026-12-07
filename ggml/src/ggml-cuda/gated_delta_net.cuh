#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// g = softplus(a + dt) * A and beta = sigmoid(b) per head h, token t, sequence s; strides in elements
struct ggml_cuda_gdn_raw_gates {
    const float * a  = nullptr;
    const float * dt = nullptr;
    const float * A  = nullptr;
    const float * b  = nullptr;
    int64_t sa1 = 0, sa2 = 0, sa3 = 0;
    int64_t sb1 = 0, sb2 = 0, sb3 = 0;
};

// no replay, scalar gates and the recurrent kernel: the chunked kernel reads the computed gates
bool ggml_cuda_gated_delta_net_raw_gates_supported(int device, const ggml_tensor * dst);

// src[3] and src[4] are not read; cache may be null
void ggml_cuda_op_gated_delta_net_raw_gates(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                            const ggml_cuda_gated_delta_net_fused_cache * cache, const ggml_cuda_gdn_raw_gates & gates);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);
