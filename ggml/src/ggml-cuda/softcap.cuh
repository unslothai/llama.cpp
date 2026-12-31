#include "common-context.cuh"

#define CUDA_SOFTCAP_BLOCK_SIZE 256

void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src);

// SCALE + TANH + SCALE + RELU + SQR (GGML_CUDA_SOFTCAP_RELU_SQR=1), true if it also wrote the q8_1 rows of dst for the product that reads them
bool ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_node, const ggml_tensor * softcap_node, ggml_tensor * dst);
