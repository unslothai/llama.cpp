// SPDX-License-Identifier: AGPL-3.0-only
#include "common.cuh"
#include "fattn-common.cuh"

// K/V with blocks of cells in a second type (ggml-fa-hot.h) staged to f16 for the kernels that read f16 only.

// The 8 elements of quarter t of block b of a row: 4*t + {0..3} and 16 + 4*t + {0..3}.
template <ggml_type type>
static __device__ __forceinline__ void fattn_hot_load8(const char * row, const int b, const int t, half * lo, half * hi) {
    if constexpr (type == GGML_TYPE_F16) {
        const half * x = (const half *) row + 32*b + 4*t;
        for (int i = 0; i < 4; ++i) {
            lo[i] = x[i];
            hi[i] = x[16 + i];
        }
#ifdef GGML_USE_HIP
    } else {
        // 4 bytes per load and one conversion instruction per byte. Every product is exact in fp32, so the result has the bits of the other path.
        constexpr bool is8 = type == GGML_TYPE_Q8_0;
        static_assert(is8 || type == GGML_TYPE_Q4_0, "bad type");
        const char *   blk = row + int64_t(b)*(is8 ? sizeof(block_q8_0) : sizeof(block_q4_0));
        const float    d   = __half2float(*(const half *) blk);
        const float    off = (is8 ? -128.0f : -8.0f)*d;
        uint32_t ql;
        uint32_t qh;
        memcpy(&ql, blk + 2 + 4*t, 4);
        if constexpr (is8) {
            memcpy(&qh, blk + 18 + 4*t, 4);
            ql ^= 0x80808080;
            qh ^= 0x80808080;
        } else {
            qh = (ql >> 4) & 0x0F0F0F0F;
            ql &= 0x0F0F0F0F;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[i] = __float2half(d*float((ql >> (8*i)) & 0xFF) + off);
            hi[i] = __float2half(d*float((qh >> (8*i)) & 0xFF) + off);
        }
    }
#else
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        const block_q8_0 * x = (const block_q8_0 *) row + b;
        const half2 d = __half2half2(x->d);
        for (int i = 0; i < 4; i += 2) {
            struct alignas(2) i8x2 { int8_t x, y; };
            const i8x2 ql = *(const i8x2 *) (x->qs +      4*t + i);
            const i8x2 qh = *(const i8x2 *) (x->qs + 16 + 4*t + i);
            *(half2 *) (lo + i) = __hmul2(make_half2(ql.x, ql.y), d);
            *(half2 *) (hi + i) = __hmul2(make_half2(qh.x, qh.y), d);
        }
    } else {
        static_assert(type == GGML_TYPE_Q4_0, "bad type");
        const block_q4_0 * x = (const block_q4_0 *) row + b;
        const half2 d = __half2half2(x->d);
        for (int i = 0; i < 4; i += 2) {
            struct alignas(2) u8x2 { uint8_t x, y; };
            const u8x2 q = *(const u8x2 *) (x->qs + 4*t + i);
            *(half2 *) (lo + i) = __hmul2(make_half2(int(q.x & 0xF) - 8, int(q.y & 0xF) - 8), d);
            *(half2 *) (hi + i) = __hmul2(make_half2(int(q.x >>  4) - 8, int(q.y >>  4) - 8), d);
        }
    }
#endif // GGML_USE_HIP
}

template <ggml_type type>
static __device__ __forceinline__ void fattn_hot_row(const char * src, half * dst, const int b, const int t) {
    __align__(8) half lo[4];
    __align__(8) half hi[4];
    fattn_hot_load8<type>(src, b, t, lo, hi);
    ggml_cuda_memcpy_1<8>(dst + 32*b +      4*t, lo);
    ggml_cuda_memcpy_1<8>(dst + 32*b + 16 + 4*t, hi);
}

static constexpr int fattn_hot_rows_per_block = 16;

// grid: x = group of rows (or entry of the row list), y = part of 1024 elements, z = sequence
template <ggml_type type_cold, ggml_type type_hot, bool has_rows>
static __global__ void fattn_hot_to_fp16(
        const char * __restrict__ cold, const char * __restrict__ hot, const int32_t * __restrict__ map, half * __restrict__ dst,
        const int32_t * __restrict__ rows, const int n_map, const int n_kv, const int n_blck,
        const int64_t nb_cold, const int64_t nb_cold_seq, const int64_t nb_hot) {
    const int tid = threadIdx.x;
    const int b   = blockIdx.y*(blockDim.x/4) + tid/4; // quantized block of the row
    const int t   = tid%4;
    if (b >= n_blck) {
        return;
    }

    const int r0 = has_rows ? rows[blockIdx.x] : int(blockIdx.x)*fattn_hot_rows_per_block;
    const int r1 = has_rows ? r0 + 1 : min(r0 + fattn_hot_rows_per_block, n_kv);
    if (r0 < 0) {
        return; // padding
    }

    // all rows of the group are in one block of cells
    const int32_t slot = map[blockIdx.z*n_map + r0/GGML_FA_HOT_BLOCK];
    dst  += int64_t(blockIdx.z)*n_kv*n_blck*32;
    cold += int64_t(blockIdx.z)*nb_cold_seq;

    if (slot >= 0) {
        const char * src = hot + (int64_t(slot)*GGML_FA_HOT_BLOCK - r0/GGML_FA_HOT_BLOCK*GGML_FA_HOT_BLOCK)*nb_hot;
        for (int r = r0; r < r1; ++r) {
            fattn_hot_row<type_hot>(src + r*nb_hot, dst + int64_t(r)*n_blck*32, b, t);
        }
    } else {
        for (int r = r0; r < r1; ++r) {
            fattn_hot_row<type_cold>(cold + r*nb_cold, dst + int64_t(r)*n_blck*32, b, t);
        }
    }
}

template <ggml_type type_cold, ggml_type type_hot>
static void fattn_hot_launch(cudaStream_t stream, const ggml_tensor * cold, const char * hot, const int32_t * map, int64_t n_map,
        half * dst, const int32_t * rows, int64_t n_rows) {
    const int64_t n_embd = cold->ne[0]*cold->ne[2];
    const int     n_blck = n_embd/32;
    const int     nth    = n_blck < 32 ? 64 : 128;
    const dim3    block(nth, 1, 1);
    const unsigned parts = (n_blck + nth/4 - 1)/(nth/4);
    const size_t  nb_hot = ggml_row_size(type_hot, n_embd);

    if (rows) {
        fattn_hot_to_fp16<type_cold, type_hot, true><<<dim3(n_rows, parts, 1), block, 0, stream>>>(
            (const char *) cold->data, hot, map, dst, rows, n_map, cold->ne[1], n_blck, cold->nb[1], cold->nb[3], nb_hot);
    } else {
        const unsigned groups = (cold->ne[1] + fattn_hot_rows_per_block - 1)/fattn_hot_rows_per_block;
        fattn_hot_to_fp16<type_cold, type_hot, false><<<dim3(groups, parts, cold->ne[3]), block, 0, stream>>>(
            (const char *) cold->data, hot, map, dst, nullptr, n_map, cold->ne[1], n_blck, cold->nb[1], cold->nb[3], nb_hot);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_fattn_hot_to_fp16(ggml_backend_cuda_context & ctx, const ggml_tensor * cold, ggml_type hot_type, const char * hot,
        const int32_t * map, int64_t n_map, half * dst, const int32_t * rows, int64_t n_rows) {
    cudaStream_t stream = ctx.stream();
#define FATTN_HOT_CASE(C, H)                                                                                          \
    if (cold->type == GGML_TYPE_##C && hot_type == GGML_TYPE_##H) {                                                   \
        fattn_hot_launch<GGML_TYPE_##C, GGML_TYPE_##H>(stream, cold, hot, map, n_map, dst, rows, n_rows);             \
        return;                                                                                                       \
    }
    FATTN_HOT_CASE(Q4_0, Q8_0)
    FATTN_HOT_CASE(Q4_0, F16)
    FATTN_HOT_CASE(Q8_0, F16)
    FATTN_HOT_CASE(Q4_0, Q4_0)
    FATTN_HOT_CASE(Q8_0, Q8_0)
#undef FATTN_HOT_CASE
    GGML_ABORT("fatal error");
}

// types and layouts ggml_cuda_fattn_hot_to_fp16 converts
bool ggml_cuda_fattn_hot_supported(const ggml_tensor * dst) {
    const ggml_tensor * K   = dst->src[1];
    const ggml_tensor * V   = dst->src[2];
    const ggml_type     hot = dst->src[8]->type;
    if (dst->src[5] && K->ne[3] != 1) {
        return false;
    }
    for (const ggml_type cold : { K->type, V->type }) {
        if (!((cold == GGML_TYPE_Q4_0 && (hot == GGML_TYPE_Q8_0 || hot == GGML_TYPE_F16 || hot == GGML_TYPE_Q4_0)) ||
              (cold == GGML_TYPE_Q8_0 && (hot == GGML_TYPE_F16 || hot == GGML_TYPE_Q8_0)))) {
            return false;
        }
    }
    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    if (V_is_K_view != (dst->src[8]->ne[0] == int64_t(ggml_flash_attn_ext_get_hot(dst).n_rows)*K->ne[0]*K->ne[2])) {
        return false;
    }
    // each cell is one dense row of all heads, as in the KV cache
    for (const ggml_tensor * t : {K, V}) {
        if (t->nb[2] != ggml_row_size(t->type, V_is_K_view ? K->ne[0] : t->ne[0]) || t->nb[1] < t->ne[2]*t->nb[2] || t->ne[0] % 32 != 0) {
            return false;
        }
    }
    return true;
}
