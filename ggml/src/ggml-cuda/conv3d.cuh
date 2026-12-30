#ifndef GGML_CUDA_CONV3D_CUH
#define GGML_CUDA_CONV3D_CUH

#include "common-context.cuh"

void ggml_cuda_op_conv3d(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// bytes the op takes from the memory pool, from shapes and types only
size_t ggml_cuda_conv3d_scratch_size(int device, const ggml_tensor * dst);

#endif
