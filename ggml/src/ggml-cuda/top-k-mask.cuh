#include "common.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the I32 cell list and the F16 / F32 mask of the same ungrouped top-k rows op, in one launch (GGML_CUDA_TOP_K_ROWS_PAIR=1)
bool ggml_cuda_top_k_rows_pairable(const ggml_tensor * list, const ggml_tensor * mask);
void ggml_cuda_op_top_k_rows_pair(ggml_backend_cuda_context & ctx, ggml_tensor * list, ggml_tensor * mask);

// GGML_CUDA_TOP_K_ROWS_PAIR=1 (read once): pair the two top-k rows nodes of a QSA layer; unset or 0: two launches, as before
bool ggml_cuda_top_k_rows_pair_enabled();

// move each pairable mask (or list) node next to its partner, so ggml_cuda_try_fuse sees them adjacent; returns the pairs moved
int ggml_cuda_top_k_rows_pair_plan(ggml_cgraph * cgraph);
