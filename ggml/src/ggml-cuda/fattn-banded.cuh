#pragma once

#include "common-context.cuh"

void ggml_cuda_flash_attn_ext_banded(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_banded_supported(int device, const ggml_tensor * dst);

#ifdef GGML_USE_HIP
// prompts of heads of size 128 on RDNA3 and RDNA4 (fattn-rdna-128.cu, GGML_HIP_FA_128_BANDED=1); false: not handled, use the kernels of fattn-banded.cu
bool ggml_cuda_flash_attn_ext_banded_rdna_128(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// whether it runs the prompts of a model with such heads and K/V
bool ggml_cuda_flash_attn_ext_rdna_128_prompts(int device, ggml_type type_k, ggml_type type_v, int64_t n_embd_head);
#endif // GGML_USE_HIP
