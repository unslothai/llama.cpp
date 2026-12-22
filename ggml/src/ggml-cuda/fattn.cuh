#include "common-context.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// decode kernel for q8_0 and q4_0 K/V (fattn-vec-q.cu), off by default: GGML_CUDA_FA_VEC_Q=1
bool ggml_cuda_fattn_vec_q_supported(const ggml_tensor * dst);
void ggml_cuda_fattn_vec_q(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
