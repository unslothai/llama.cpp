#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// (GGML_CUDA_LI_GATHER_FUSE=0 off) node i is a GET_ROWS of f16 / bf16 128-wide key rows into an f32 copy whose only reader is a
// lightning_indexer that takes the vector kernel (qwen4exp QSA decode: the pooled indexer keys gathered by pool cell): true when
// the gather can be skipped, the indexer then reads each key row from the source rows through the same ids
bool ggml_cuda_lightning_indexer_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
