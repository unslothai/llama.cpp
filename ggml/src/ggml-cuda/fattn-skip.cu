// SPDX-License-Identifier: AGPL-3.0-only
// The attention kernels of GGML_HIP_FA_STEP_SKIP=1, see fattn-skip.h. In a file of their own: the other kernels keep their machine code.
#include "common-context.cuh"

#ifdef GGML_USE_HIP
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"

template <int D, int ncols1, int ncols2, bool bias_indexed, ggml_type type_KV>
fattn_kernel_t ggml_hip_fattn_tile_skip_kernel() {
    static_assert(fattn_skip_compiled(D, D, ncols1, ncols2, false, bias_indexed, false, false), "not used");
    return flash_attn_tile<D, D, ncols1, ncols2, false, bias_indexed, type_KV, type_KV, false, false, true>;
}

template <ggml_type type_KV>
fattn_kernel_t ggml_hip_fattn_vec_skip_kernel() {
    return flash_attn_ext_vec<128, 1, 1, type_KV, type_KV, false, true, false, true>;
}

#define FATTN_SKIP_KERNELS_256(ncols1, type_KV) \
    template fattn_kernel_t ggml_hip_fattn_tile_skip_kernel<256, ncols1, 2, false, type_KV>(); \
    template fattn_kernel_t ggml_hip_fattn_tile_skip_kernel<256, ncols1, 4, false, type_KV>(); \
    template fattn_kernel_t ggml_hip_fattn_tile_skip_kernel<256, ncols1, 8, false, type_KV>()

#define FATTN_SKIP_KERNELS(type_KV) \
    template fattn_kernel_t ggml_hip_fattn_vec_skip_kernel<type_KV>(); \
    template fattn_kernel_t ggml_hip_fattn_tile_skip_kernel<128, 2, 1, true, type_KV>(); \
    template fattn_kernel_t ggml_hip_fattn_tile_skip_kernel<128, 4, 1, true, type_KV>(); \
    FATTN_SKIP_KERNELS_256(1, type_KV); \
    FATTN_SKIP_KERNELS_256(2, type_KV); \
    FATTN_SKIP_KERNELS_256(4, type_KV)

FATTN_SKIP_KERNELS(GGML_TYPE_F16);
FATTN_SKIP_KERNELS(GGML_TYPE_Q8_0);
#endif // GGML_USE_HIP
