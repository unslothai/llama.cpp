#pragma once
#include "common-context.cuh"

#define CUDA_CONV2D_BLOCK_SIZE 256
void ggml_cuda_op_conv2d(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// bytes the op takes from the memory pool, from shapes and types only
size_t ggml_cuda_conv2d_scratch_size(int device, const ggml_tensor * dst);
