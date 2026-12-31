// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// mmq-pipe: a pipelined int8 tensor-core product of Q8_0 weights and q8_1_mmq activations (D4 layout: one float scale
// per 32 values) for prompt-sized dense MUL_MATs on NVIDIA sm_80+ (GGML_CUDA_MMQ_PIPE, default on; =0 restores MMQ).
//
// Same arithmetic as MMQ's ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma: per output element and per 32-value block in K order,
//     sum = fma((float) dot * dA, dB, sum)
// with dot the exact int32 block dot product, dA the weight block scale (fp16 -> fp32) and dB the activation block
// scale. A tile's whole K runs in one CTA (no stream-k split, no fixup), so every element has MMQ's bits wherever MMQ
// does not split K, and the result does not depend on the SM count.
//
// What differs from MMQ is the schedule:
// - the raw Q8_0 rows (34-byte blocks) and the tile's q8_1_mmq blocks go to shared memory by cp.async into a ring of
//   stages (16-byte copies of the aligned superset of a stage's bytes), so the copy of stage s+1 runs under the MMAs
//   of stage s; MMQ loads through registers between two barriers per K step;
// - each warp owns a 32 x 64 (or 32 x 32 / 32 x 16) sub-tile, so an A fragment feeds 4-8 MMAs and a B fragment 2;
// - the activation tile is one contiguous run of block_q8_1_mmq (scales read from the block headers);
// - small products use 128 x 64 / 64 x 64 tiles instead of stream-k + fixup.

#include <cuda_fp16.h>
#include <stdint.h>

// Raw rows by the tensor memory accelerator (TMA): sm_90 and newer, a toolkit that knows its PTX, and the driver library for the
// tensor descriptor. Without one of them the kernel below is not built and GGML_CUDA_MMQ_PIPE_TMA has no effect.
#if !defined(GGML_CUDA_NO_VMM) && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 12
#    include <cuda.h>
#    define MMQP_TMA
#endif

// Not on Windows: the descriptor is a kernel argument on a 128-byte boundary (CUDA 13.3), which Microsoft's compiler refuses (C2719).
#ifdef _MSC_VER
#    undef MMQP_TMA
#endif

// The compiler refuses __grid_constant__ below compute_70. The package for older cards never runs the kernel that uses it.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#    define MMQP_GRID_CONSTANT
#else
#    define MMQP_GRID_CONSTANT __grid_constant__
#endif

namespace mmqp {

static constexpr int XB = 34;   // bytes of a block_q8_0
static constexpr int YB = 144;  // bytes of a block_q8_1_mmq (16-byte d4 header + 128 int8)
static constexpr int BK = 128;  // K values per stage: 4 Q8_0 blocks, one block_q8_1_mmq per token
static constexpr int XS = 144;  // shared bytes per weight row and stage: 9 x 16-byte copies cover the 136 raw bytes
                                // wherever they start (offset 0 or 8); 36 words keep fragment reads conflict-free
static constexpr int YS = YB;   // shared bytes per token and stage (whole block, conflict-free ldmatrix rows)

template <int BM_, int BN_, int WM_, int WN_, int ST_>
struct cfg {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, ST = ST_;
    static constexpr int NT    = WM*WN*32;
    static constexpr int WTM   = BM/WM;  // warp tile rows (weights)
    static constexpr int WTN   = BN/WN;  // warp tile columns (tokens)
    static constexpr int MT    = WTM/16; // m16 tiles per warp
    static constexpr int NTL   = WTN/8;  // n8 tiles per warp
    static constexpr int STAGE = BM*XS + BN*YS;
    static constexpr int SMEM  = ST*STAGE;
    static_assert(WTM % 16 == 0 && WTN % 16 == 0, "warp tile");
    static_assert(SMEM <= 99*1024, "shared memory");
};

// 8 warps each: 128 x 128 with 2 stages (73.7 KB), 128 x 64 with 3 stages (83 KB), 64 x 64 with 4 stages (73.7 KB)
typedef cfg<128, 128, 4, 2, 2> cfg_128x128;
typedef cfg<128,  64, 4, 2, 3> cfg_128x64;
typedef cfg< 64,  64, 2, 4, 4> cfg_64x64;

struct args {
    const char * x;              // block_q8_0 rows, 16-byte aligned, stride_row_x % 8 == 0
    const char * y;              // block_q8_1_mmq [K/128][ncols_y], 16-byte aligned
    float      * dst;            // dst[j*stride_col_dst + i]
    int64_t      stride_row_x;   // in blocks
    int64_t      stride_col_dst; // in floats
    int          nrows;          // multiple of BM
    int          ncols;          // tokens computed and written
    int          ncols_y;        // tokens per K block in y
    int          K;              // multiple of 256
};

static __device__ __forceinline__ uint32_t smem_u32(const void * p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

// 16-byte copy of which the first nbytes are read, the rest zero-filled
static __device__ __forceinline__ void cp_async_16(void * dst, const void * src, const int nbytes) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(dst)), "l"(src), "r"(nbytes) : "memory");
#else
    (void) dst; (void) src; (void) nbytes;
#endif
}
static __device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void ldsm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const uint32_t addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void) addr; r0 = r1 = r2 = r3 = 0;
#endif
}

static __device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

// Copies stage kt (K values [kt*BK, kt*BK + BK)) of the tile into shared buffer s.
template <typename C>
static __device__ __forceinline__ void load_stage(const args & p, char * smem, const int s, const int kt,
        const int64_t row0, const int col0) {
    char * sx = smem + s*C::STAGE;
    char * sy = sx + C::BM*XS;

    // weights: BM rows x 9 copies of 16 bytes from the 16-byte aligned start below the stage's first raw byte;
    // bytes past a row's end are zero-filled (they are never used)
    const int64_t row_bytes = (int64_t) (p.K/32)*XB;
    const int     a16       = (kt*4*XB) & ~15;
    const char  * xg        = p.x + row0*p.stride_row_x*XB + a16;
    constexpr int XCH = XS/16;
#pragma unroll
    for (int c0 = 0; c0 < C::BM*XCH; c0 += C::NT) {
        const int c = c0 + threadIdx.x;
        if (C::BM*XCH % C::NT == 0 || c < C::BM*XCH) {
            const int r  = c / XCH;
            const int ch = c - r*XCH;
            const int64_t left = row_bytes - (a16 + ch*16);
            cp_async_16(sx + r*XS + ch*16, xg + (int64_t) r*p.stride_row_x*XB + ch*16,
                left >= 16 ? 16 : (left > 0 ? (int) left : 0));
        }
    }

    // activations: the tile's BN blocks of this K block are one contiguous run; tokens past ncols are zero-filled
    const char * yg = p.y + ((int64_t) kt*p.ncols_y + col0)*YB;
    constexpr int YCH = YB/16;
#pragma unroll
    for (int c0 = 0; c0 < C::BN*YCH; c0 += C::NT) {
        const int c = c0 + threadIdx.x;
        if (C::BN*YCH % C::NT == 0 || c < C::BN*YCH) {
            const bool ok = col0 + c/YCH < p.ncols;
            cp_async_16(sy + c*16, ok ? yg + (int64_t) c*16 : p.y, ok ? 16 : 0);
        }
    }
}

// Word q (int8 values 4q..4q+3) of block kb of a raw row; row points at the stage's first raw byte (4-byte aligned).
// Blocks 1 and 3 have their int8 4-byte aligned, blocks 0 and 2 are 2 bytes off (two words + PRMT).
template <int kb>
static __device__ __forceinline__ uint32_t x_word(const uint32_t * row, const int q) {
    constexpr int byte0 = kb*XB + 2;
    if constexpr (byte0 % 4 == 0) {
        return row[byte0/4 + q];
    } else {
        const uint32_t lo = row[(byte0 - 2)/4 + q];
        const uint32_t hi = row[(byte0 - 2)/4 + q + 1];
        return __byte_perm(lo, hi, 0x5432);
    }
}

// One Q8_0 block (k32) of the stage for the warp's sub-tile.
template <typename C, int kb>
static __device__ __forceinline__ void compute_block(const char * sx, const char * sy,
        const int wm0, const int wn0, float (&acc)[C::MT][C::NTL][4]) {
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    uint32_t a[C::MT][4];
    float    dA[C::MT][2];
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
        const int r = wm0 + mt*16 + g;
        const uint32_t * row0 = (const uint32_t *) (sx + r*XS);
        const uint32_t * row8 = (const uint32_t *) (sx + (r + 8)*XS);
        a[mt][0] = x_word<kb>(row0, t);
        a[mt][1] = x_word<kb>(row8, t);
        a[mt][2] = x_word<kb>(row0, t + 4);
        a[mt][3] = x_word<kb>(row8, t + 4);
        dA[mt][0] = __half2float(*(const half *) (sx + r*XS + kb*XB));
        dA[mt][1] = __half2float(*(const half *) (sx + (r + 8)*XS + kb*XB));
    }

    const int lrow = (lane & 7) + ((lane >> 4) << 3); // token within a pair of n8 tiles
    const int lcol = ((lane >> 3) & 1) * 16;          // byte half of the k32 slice
#pragma unroll
    for (int np = 0; np < C::NTL/2; ++np) {
        const int n0 = wn0 + np*16;
        uint32_t b[4];
        ldsm_x4(b[0], b[1], b[2], b[3], smem_u32(sy + (n0 + lrow)*YS + 16 + kb*32 + lcol));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int nt = 2*np + h;
            const float dB0 = *(const float *) (sy + (n0 + h*8 + 2*t + 0)*YS + kb*4);
            const float dB1 = *(const float *) (sy + (n0 + h*8 + 2*t + 1)*YS + kb*4);
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
                int c[4] = {0, 0, 0, 0};
                mma_s8(c, a[mt], b[2*h + 0], b[2*h + 1]);
                // MMQ's expression: sum += C*dA*dB, i.e. fma(fmul((float) C, dA), dB, sum)
                acc[mt][nt][0] = __fmaf_rn(__fmul_rn((float) c[0], dA[mt][0]), dB0, acc[mt][nt][0]);
                acc[mt][nt][1] = __fmaf_rn(__fmul_rn((float) c[1], dA[mt][0]), dB1, acc[mt][nt][1]);
                acc[mt][nt][2] = __fmaf_rn(__fmul_rn((float) c[2], dA[mt][1]), dB0, acc[mt][nt][2]);
                acc[mt][nt][3] = __fmaf_rn(__fmul_rn((float) c[3], dA[mt][1]), dB1, acc[mt][nt][3]);
            }
        }
    }
}

template <typename C>
__launch_bounds__(C::NT, 1)
static __global__ void mul_mat_q8_0_pipe(const args p) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) char smem[];

    const int ntn  = (p.ncols + C::BN - 1) / C::BN;
    const int tn   = blockIdx.x % ntn;  // token tiles fastest: the CTAs in flight share weight rows
    const int tm   = blockIdx.x / ntn;
    const int64_t row0 = (int64_t) tm*C::BM;
    const int col0 = tn*C::BN;

    const int warp = threadIdx.x >> 5;
    const int wm0  = (warp / C::WN) * C::WTM;
    const int wn0  = (warp % C::WN) * C::WTN;

    float acc[C::MT][C::NTL][4];
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < C::NTL; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }

    const int nk = p.K / BK;
#pragma unroll
    for (int s = 0; s < C::ST - 1; ++s) {
        if (s < nk) {
            load_stage<C>(p, smem, s, s, row0, col0);
        }
        cp_async_commit();
    }

    for (int kt = 0; kt < nk; ++kt) {
        cp_async_wait<C::ST - 2>();
        __syncthreads();
        const int kn = kt + C::ST - 1;
        if (kn < nk) {
            load_stage<C>(p, smem, kn % C::ST, kn, row0, col0);
        }
        cp_async_commit();
        const char * sb = smem + (kt % C::ST)*C::STAGE;
        const char * sx = sb + ((kt*4*XB) & 15);  // the stage's first raw byte of row 0
        const char * sy = sb + C::BM*XS;
        compute_block<C, 0>(sx, sy, wm0, wn0, acc);
        compute_block<C, 1>(sx, sy, wm0, wn0, acc);
        compute_block<C, 2>(sx, sy, wm0, wn0, acc);
        compute_block<C, 3>(sx, sy, wm0, wn0, acc);
    }
    cp_async_wait<0>();

    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
        const int64_t i = row0 + wm0 + mt*16 + g;
#pragma unroll
        for (int nt = 0; nt < C::NTL; ++nt) {
            const int j = col0 + wn0 + nt*8 + 2*t;
            if (j < p.ncols) {
                p.dst[(int64_t) j*p.stride_col_dst + i]     = acc[mt][nt][0];
                p.dst[(int64_t) j*p.stride_col_dst + i + 8] = acc[mt][nt][2];
            }
            if (j + 1 < p.ncols) {
                p.dst[(int64_t) (j + 1)*p.stride_col_dst + i]     = acc[mt][nt][1];
                p.dst[(int64_t) (j + 1)*p.stride_col_dst + i + 8] = acc[mt][nt][3];
            }
        }
    }
#else
    (void) p;
#endif
}

#ifdef MMQP_TMA
// The 128 x 128 product above with another way into shared memory (GGML_CUDA_MMQ_PIPE_TMA=1, off by default): one thread asks for
// a whole stage, the raw rows as a 2-D box (128 rows x 144 bytes) and the activations as one run of 18,432 bytes, instead of
// 2,304 copies of 16 bytes. Same bytes in the same places and the same compute_block, so the results have the same bits.
// RTX 5090: 13.6 to 16.0 % faster at K = 2048 and 4096, 9 % at K = 512, 3.5 % at K = 256. A barrier per stage says when the copy is complete.
static constexpr int TMA_MIN_K = 512;

// The descriptor of the raw rows; false: this product keeps the kernel above.
static bool tma_describe(const args & p, CUtensorMap & map) {
    typedef cfg_128x128 C;
    if (p.nrows <= 0 || p.nrows % C::BM != 0 || p.ncols <= 0 || p.ncols % C::BN != 0 || p.ncols_y < p.ncols ||
            p.K < TMA_MIN_K || p.K % 256 != 0 || p.stride_row_x % 8 != 0 || p.stride_row_x < p.K/32 ||
            (uintptr_t) p.x % 16 != 0 || (uintptr_t) p.y % 16 != 0) {
        return false;
    }
    const cuuint64_t dim[]    = {(cuuint64_t) p.K/32*XB, (cuuint64_t) p.nrows};
    const cuuint64_t stride[] = {(cuuint64_t) p.stride_row_x*XB};
    const cuuint32_t box[]    = {XS, C::BM};
    const cuuint32_t step[]   = {1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<char *>(p.x), dim, stride, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Ask for stage kt of the tile: its boxes start at the last multiple of 16 bytes before the stage's first raw byte.
static __device__ __forceinline__ void tma_issue(char * stage, const uint32_t bar, const CUtensorMap * map, const args & p,
        const int row0, const int col0, const int kt) {
#if __CUDA_ARCH__ >= 900
    typedef cfg_128x128 C;
    const char * y = p.y + ((int64_t) kt*p.ncols_y + col0)*YB;
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %7;\n"
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%1], [%2, {%3, %4}], [%0];\n"
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%5], [%6], %8, [%0];\n"
        :: "r"(bar), "r"(smem_u32(stage)), "l"(map), "r"((kt*4*XB) & ~15), "r"(row0),
           "r"(smem_u32(stage + C::BM*XS)), "l"(y), "n"(C::STAGE), "n"(C::BN*YS) : "memory");
#else
    (void) stage; (void) bar; (void) map; (void) p; (void) row0; (void) col0; (void) kt;
#endif
}

__launch_bounds__(cfg_128x128::NT, 1)
static __global__ void mul_mat_q8_0_pipe_tma(const args p, const MMQP_GRID_CONSTANT CUtensorMap map) {
#if __CUDA_ARCH__ >= 900
    typedef cfg_128x128 C;
    static_assert(C::ST == 2, "two stages, one barrier each");
    extern __shared__ __align__(128) char smem_tma[];
    __shared__ __align__(8) uint64_t ready[C::ST];

    const int ntn  = p.ncols / C::BN;
    const int row0 = blockIdx.x / ntn * C::BM;
    const int col0 = blockIdx.x % ntn * C::BN;
    const int warp = threadIdx.x >> 5;
    const int wm0  = (warp / C::WN) * C::WTM;
    const int wn0  = (warp % C::WN) * C::WTN;
    const int nk   = p.K / BK;

    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nmbarrier.init.shared::cta.b64 [%1], 1;\nfence.proxy.async.shared::cta;\n"
                     :: "r"(smem_u32(ready)), "r"(smem_u32(ready + 1)) : "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        tma_issue(smem_tma,            smem_u32(ready),     &map, p, row0, col0, 0);
        tma_issue(smem_tma + C::STAGE, smem_u32(ready + 1), &map, p, row0, col0, 1);
    }

    float acc[C::MT][C::NTL][4] = {};

#pragma unroll 1
    for (int kt = 0; kt < nk; ++kt) {
        const int      s   = kt & 1;
        char *         sb  = smem_tma + s*C::STAGE;
        const uint32_t bar = smem_u32(ready + s);
        int done;
        do {
            asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n"
                         : "=r"(done) : "r"(bar), "r"((kt >> 1) & 1) : "memory");
        } while (!done);
        const char * sx = sb + ((kt*4*XB) & 15);
        const char * sy = sb + C::BM*XS;
        compute_block<C, 0>(sx, sy, wm0, wn0, acc);
        compute_block<C, 1>(sx, sy, wm0, wn0, acc);
        compute_block<C, 2>(sx, sy, wm0, wn0, acc);
        compute_block<C, 3>(sx, sy, wm0, wn0, acc);
        __syncthreads();  // every warp has read the stage before it is filled again
        if (threadIdx.x == 0 && kt + 2 < nk) {
            tma_issue(sb, bar, &map, p, row0, col0, kt + 2);
        }
    }

    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < C::NTL; ++nt) {
            float * d = p.dst + (int64_t) (col0 + wn0 + nt*8 + 2*(lane & 3))*p.stride_col_dst + row0 + wm0 + mt*16 + (lane >> 2);
            d[0]                    = acc[mt][nt][0];
            d[8]                    = acc[mt][nt][2];
            d[p.stride_col_dst]     = acc[mt][nt][1];
            d[p.stride_col_dst + 8] = acc[mt][nt][3];
        }
    }
#else
    (void) p; (void) map;
#endif
}
#endif // MMQP_TMA

// Estimated time of a product with config C on nsm SMs, in 128 x 128 x 128 tile-steps of the 128 x 128 config:
// waves x the tile's work / the config's relative throughput per SM (rel, RTX 5090 microbench).
template <typename C>
static float cost(const int nrows, const int ncols, const int K, const int nsm, const float rel) {
    const int ntiles = (nrows / C::BM) * ((ncols + C::BN - 1) / C::BN);
    const int waves  = (ntiles + nsm - 1) / nsm;
    return waves * (float) (C::BM*C::BN) / (128.0f*128.0f) * (K / 128) / rel;
}

// The same unit for the stock MMQ kernel, which cuts its tiles between the SMs (stream-k) and so leaves none of them idle:
// (work per SM + a fixed part) / its relative throughput. Both numbers are fitted to the op times of 9 products on an RTX 5090
// (work per SM of 1.5 to 512 tile-steps); they reproduce every measured winner.
[[maybe_unused]] static float cost_mmq(const int nrows, const int ncols, const int K, const int nsm) {
    const float work = (float) nrows*ncols/(128.0f*128.0f) * (K/128.0f) / nsm;
    return (work + 5.0f)/0.88f;
}

} // namespace mmqp
