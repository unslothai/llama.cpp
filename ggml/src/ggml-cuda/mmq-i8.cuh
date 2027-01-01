// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// mmq-i8: dense products of Q4_K / Q5_K weights with prompt-sized 8-bit activations on compute capability 8.6, 8.9 and 12.0, GGML_CUDA_MMQ_I8=1.
// MMQ converts the sum of every 32 products to float and needs two to four float operations more for the scales and the minima. Here:
// - weights: the 4 or 5 bits of the file go into the tensor core as they are, nothing is rounded;
// - activations: one scale for every 64 values instead of 32. A few columns are much larger than all others, so the largest column of every 32 is left out of
//   the int8 values and multiplied in fp16 (multiply_exact). On the activations of three models the rounding error is smaller than that of MMQ;
// - the minima of the weights are multiplied with the sums of 32 activations in the same fp16 instruction, one for every 256 values;
// - an instruction starts from the bits of 1.5*2^23, so its sum IS a float and no conversion is needed.
// A block works on 128 rows x 256 tokens in stages of 128 values. cp.async fetches the next stage while this one is multiplied. A warp takes 16 rows and all
// tokens of the tile, so the weights of a row are unpacked only once per tile. Products that do not fill the card are split like in MMQ (stream-k).
#include "mmq-pipe.cuh"
#include "quantize.cuh"
#include "unary.cuh"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
#define GGML_CUDA_MMQ_I8_DEVICE
#endif

namespace mmqi8 {

using mmqp::cp_async_16; using mmqp::cp_async_commit; using mmqp::cp_async_wait; using mmqp::ldsm_x4; using mmqp::smem_u32;

static constexpr float BIAS_F = 12582912.0f;   // 1.5 * 2^23
static constexpr int   BIAS_I = 0x4B400000;
// fp16 ends at 65504 and activations may be larger: the activations of multiply_exact are divided by this, its weights are multiplied with it
static constexpr float EXACT_F = MMQ_I8_EXACT_F;

// raw blocks of 256 values: dmin and 16 scales (16 bytes), for Q5_K 32 bytes of high bits, 128 bytes of low nibbles
template <ggml_type T> struct weights;
template <> struct weights<GGML_TYPE_Q4_K> { static constexpr int HI = 0;  };
template <> struct weights<GGML_TYPE_Q5_K> { static constexpr int HI = 32; };

template <ggml_type T_, int BN_, int WM_>
struct cfg {
    static constexpr ggml_type T = T_;
    typedef weights<T_> W;
    static constexpr int BM = 128, BN = BN_, WM = WM_;
    static constexpr int NT    = WM*32;
    static constexpr int WTM   = BM/WM, MT = WTM/16, NTL = BN/8;
    static constexpr int BLOCK = 144 + W::HI;       // bytes of a raw block
    static constexpr int XS    = 16 + W::HI + 64;   // the part of it that a stage needs
    // shared memory: the weights of one stage, the activations (values, then 16 bytes for every token) of two, the 16 fp16 columns of a raw block
    static constexpr int YS    = BN*128 + BN*16;
    static constexpr int XE    = BN*32;
    static constexpr int SMEM  = BM*XS + 2*YS + XE;
    static_assert(SMEM <= 99*1024, "shared memory");
};

struct args {
    const char * x; const char * gate; const char * y; float * dst; float * fix;
    int64_t stride_row_x;   // bytes
    int64_t stride_col_dst; // floats
    int nrows, ncols, K;
    int ncols_y;            // tokens in y, a multiple of 4
};

static __device__ __forceinline__ void mma_bias(int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(BIAS_I));
#endif
}

static __device__ __forceinline__ uint32_t unpack_scales(const uint32_t * s, const int k) {
    return ((s[(k & 1) + (k != 0)] >> (4*(k & (k/2)))) & 0x0F0F0F0F) | ((s[k/2] >> (2*(k & 1))) & 0x30303030);
}

// weights of stage kt, the values [128 kt, 128 kt + 128) of the rows of this warp: half kt & 1 of raw block kt/2
template <typename C>
static __device__ __forceinline__ void load_x(const args & p, char * sx, const int kt, const char * xr, const char * xg, const int nr, const int wm0) {
    const int64_t xo = (int64_t) (kt >> 1)*C::BLOCK;
    constexpr int XC = C::XS/16, XH = XC - 4, XN = C::WTM*XC;
#pragma unroll
    for (int c0 = 0; c0 < XN; c0 += 32) {
        const int c = c0 + (threadIdx.x & 31);
        if (XN % 32 == 0 || c < XN) {
            const int r = c/XC, ch = c - r*XC;
            // fused gate + up: 8 rows of up and 8 rows of gate in every 16
            const char * xb = xg && (r & 8) ? xg : xr;
            const int    rs = xg ? ((wm0 + r) >> 4)*8 + (r & 7) : wm0 + r;
            if (rs < nr) {
                cp_async_16(sx + (wm0 + r)*C::XS + ch*16, xb + (int64_t) rs*p.stride_row_x + xo + ch*16 + (ch >= XH ? (kt & 1)*64 : 0), 16);
            }
        }
    }
}

// activations of stage kt: 128 bytes for every token, then 16 bytes for every token, see quantize_mmq_i8
template <typename C>
static __device__ __forceinline__ void load_y(const args & p, char * sy, const int kt, const int col0, const int nc) {
    constexpr int YN = C::BN*8;
    const char * yg = p.y + (int64_t) kt*p.ncols_y*144;
    const char * yq = yg + (int64_t) col0*128, * ys = yg + (int64_t) p.ncols_y*128 + col0*16;
#pragma unroll
    for (int c0 = 0; c0 < YN; c0 += C::NT) {
        const int  c  = c0 + threadIdx.x;
        const bool ok = c >> 3 < nc;
        cp_async_16(sy + (c >> 3)*128 + (((c >> 3) + c) & 7)*16, ok ? yq + c*16 : p.y, ok ? 16 : 0); // token j: turned by j & 7 places, see ldsm_x4 below
    }
    if (C::BN >= C::NT || threadIdx.x < C::BN) {
        const bool ok = threadIdx.x < nc;
        cp_async_16(sy + C::BN*128 + threadIdx.x*16, ok ? ys + threadIdx.x*16 : p.y, ok ? 16 : 0);
    }
}

// The largest column of every 32 values is 0 in the int8 values, it would spoil the scales of the others. These columns are multiplied in fp16, and so are the
// offsets of the weights with the sums of 32 activations: 16 columns for every raw block, 32 bytes for every token
template <typename C>
static __device__ __forceinline__ void load_exact(const args & p, char * se, const int kb, const int col0, const int nc) {
    const char * ye = p.y + (int64_t) (p.K/128)*p.ncols_y*144 + ((int64_t) kb*p.ncols_y + col0)*32;
#pragma unroll
    for (int c0 = 0; c0 < 2*C::BN; c0 += C::NT) {
        const int  c  = c0 + threadIdx.x;
        const bool ok = c < 2*nc;
        cp_async_16(se + c*16, ok ? ye + c*16 : p.y, ok ? 16 : 0);
    }
}

static __device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// the weights of a stage in registers
template <typename C>
struct frags {
    uint32_t a[C::MT][4][4];    // the bits of the file
    float    d[C::MT][4][2];    // their steps
    float    s[C::MT][2][2];    // where the sum of 64 values starts
    uint32_t e[C::MT][4];       // fp16 part of a raw block
};

template <typename C>
static __device__ __forceinline__ void convert(frags<C> & f, const char * sx, const char * sy, const int kt, const int wm0) {
    typedef typename C::W W;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, h = kt & 1;
    const uint32_t at = *(const uint32_t *) (sy + C::BN*128 + 8) >> (16*(t & 1)); // places of the exact columns in their 32 values, 8 bits each
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const char     * row = sx + (wm0 + mt*16 + g + 8*rr)*C::XS;
            const uint32_t * sc  = (const uint32_t *) (row + 4);
            const float2     dm  = __half22float2(*(const half2 *) row);
            const uint32_t s4 = unpack_scales(sc, h), m4 = unpack_scales(sc, h + 2);
            const uint32_t * hi = (const uint32_t *) (row + 16), * lo = (const uint32_t *) (row + 16 + W::HI);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                f.d[mt][l][rr] = dm.x*(float) ((s4 >> (8*l)) & 0xFF);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t w = (lo[8*(l >> 1) + t + 4*j] >> (4*(l & 1))) & 0x0F0F0F0F;
                    if constexpr (W::HI != 0) {
                        w |= ((hi[t + 4*j] >> (4*h + l)) & 0x01010101) << 4;
                    }
                    f.a[mt][l][2*j + rr] = w;
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                f.s[mt][i][rr] = -BIAS_F*(f.d[mt][2*i][rr] + f.d[mt][2*i + 1][rr]);
            }
            // the eight fp16 columns of this stage: the lanes with t < 2 hold the exact columns, the others the offsets
            float v[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int l = 2*(t & 1) + i;
                const float M = -EXACT_F*dm.y*(float) ((m4 >> (8*l)) & 0xFF);
                const int   b = (at >> (8*i)) & 31;
                int q = (((const uint8_t *) lo)[32*(l >> 1) + b] >> (4*(l & 1))) & 15;
                if constexpr (W::HI != 0) {
                    q |= ((((const uint8_t *) hi)[b] >> (4*h + l)) & 1) << 4;
                }
                v[i] = t < 2 ? __fmaf_rn(EXACT_F*dm.x*(float) ((s4 >> (8*l)) & 0xFF), (float) q, M) : M;
            }
            const half2 v2 = make_half2(v[0], v[1]);
            const uint32_t e = *(const uint32_t *) &v2;     // no index that depends on h: the compiler would keep f.e in memory
            f.e[mt][rr]     = h ? f.e[mt][rr] : e;
            f.e[mt][2 + rr] = h ? e : f.e[mt][2 + rr];
        }
    }
}

template <typename C>
static __device__ __forceinline__ void multiply(const frags<C> & f, const char * sy, float (&acc)[C::MT][C::NTL][4]) {
    const int lane = threadIdx.x & 31;
    const int t = lane & 3;
    // eight rows of 128 bytes start in the same bank of the shared memory, each is turned by 16 bytes more than the one before
    const int lrow = (lane & 7) + ((lane >> 4) << 3), lcol = ((lane >> 3) & 1) + lane;
#pragma unroll
    for (int np = 0; np < C::NTL/2; ++np) {
        uint32_t b[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ldsm_x4(b[k][0], b[k][1], b[k][2], b[k][3], smem_u32(sy + (np*16 + lrow)*128 + ((2*k + lcol) & 7)*16));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int nt = 2*np + i;
            const float4 * ys = (const float4 *) (sy + C::BN*128) + nt*8 + 2*t;
            const float4 y0 = ys[0], y1 = ys[1];
            const float d[2][2] = {{y0.x, y1.x}, {y0.y, y1.y}}; // scales of the first and the second 64 values
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    int c0[4], c1[4];
                    mma_bias(c0, f.a[mt][2*h2],     b[2*h2][2*i],     b[2*h2][2*i + 1]);
                    mma_bias(c1, f.a[mt][2*h2 + 1], b[2*h2 + 1][2*i], b[2*h2 + 1][2*i + 1]);    // at most 32*31*127 < 2^22: the exponent does not change
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const float s = __fmaf_rn(__int_as_float(c1[l]), f.d[mt][2*h2 + 1][l >> 1], __fmaf_rn(__int_as_float(c0[l]), f.d[mt][2*h2][l >> 1], f.s[mt][h2][l >> 1]));
                        acc[mt][nt][l] = __fmaf_rn(s, d[h2][l & 1], acc[mt][nt][l]);
                    }
                }
            }
        }
    }
}

template <typename C>
static __device__ __forceinline__ void multiply_exact(const frags<C> & f, const char * se, float (&acc)[C::MT][C::NTL][4]) {
    const int lane = threadIdx.x & 31;
    uint2 b[C::NTL]; // all loads before the first instruction
#pragma unroll
    for (int nt = 0; nt < C::NTL; ++nt) {
        b[nt] = ((const uint2 *) (se + (nt*8 + (lane >> 2))*32))[lane & 3];
    }
#pragma unroll
    for (int nt = 0; nt < C::NTL; ++nt) {
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
            mma_f16(acc[mt][nt], f.e[mt], b[nt].x, b[nt].y);
        }
    }
}

// GLU: 0 none, 1 SWIGLU, 2 GEGLU of the fused gate + up product
// raw blocks [kb0, kb1) of tile (tm, tn). out: where value (row, column) goes
template <typename C, int GLU>
static __device__ __forceinline__ void process_tile(const args & p, const int tm, const int tn, const int kb0, const int kb1, float * out, const int64_t stride) {
    extern __shared__ __align__(16) char smem[];
    constexpr int BO = GLU ? C::BM/2 : C::BM;
    const int nr = min(BO, p.nrows - tm*BO), nc = min(C::BN, p.ncols - tn*C::BN);
    const char * xr = p.x + (int64_t) tm*BO*p.stride_row_x;
    const char * xg = GLU ? p.gate + (int64_t) tm*BO*p.stride_row_x : nullptr;
    const int wm0 = (threadIdx.x >> 5)*C::WTM;
    float acc[C::MT][C::NTL][4];
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < C::NTL; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }
    const int k0 = 2*kb0, k1 = 2*kb1;
    char * sx = smem, * sy = smem + C::BM*C::XS, * se = sy + 2*C::YS;
    frags<C> f = {};
    load_x<C>(p, sx, k0, xr, xg, nr, wm0);
    load_y<C>(p, sy, k0, tn*C::BN, nc);
    cp_async_commit();
    for (int kt = k0; kt < k1; ++kt) {
        const int slot = (kt - k0) & 1;   // also the half of the raw block
        cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < k1) {
            load_y<C>(p, sy + (slot ^ 1)*C::YS, kt + 1, tn*C::BN, nc);
        }
        if (slot == 0) {
            load_exact<C>(p, se, kt >> 1, tn*C::BN, nc);
        }
        convert<C>(f, sx, sy + slot*C::YS, kt, wm0);
        __syncwarp();
        if (kt + 1 < k1) {  // the weights of this stage are in registers now, and no other warp reads these rows
            load_x<C>(p, sx, kt + 1, xr, xg, nr, wm0);
        }
        cp_async_commit();
        multiply<C>(f, sy + slot*C::YS, acc);
        if (slot == 1) {    // a piece has an even number of stages, so the fp16 columns have arrived
            multiply_exact<C>(f, se, acc);
        }
    }
    __syncthreads(); // the next tile of this block fills the same memory

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < C::NTL; ++nt) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int j = nt*8 + 2*t + l;
            if (j < nc) {
                float * d = out + (int64_t) j*stride;
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
                    if constexpr (GLU) {
                        const int r = (wm0 >> 1) + mt*8 + g;
                        if (r < nr) {
                            d[r] = acc[mt][nt][l]*(GLU == 1 ? ggml_cuda_op_silu_single(acc[mt][nt][2 + l]) : ggml_cuda_op_gelu_single(acc[mt][nt][2 + l]));
                        }
                    } else {
                        const int r = wm0 + mt*16 + g;
                        if (r     < nr) { d[r]     = acc[mt][nt][l]; }
                        if (r + 8 < nr) { d[r + 8] = acc[mt][nt][2 + l]; }
                    }
                }
            }
        }
    }
}

// The blocks share all raw blocks of all tiles evenly (gridDim.x = number of tiles: one tile each). The block that ends a tile writes dst, the others leave
// their partial sums in fix for mmqi8::fixup.
template <typename C, int GLU>
__launch_bounds__(C::NT, 1)
__global__ void product(const args p) {
#ifdef GGML_CUDA_MMQ_I8_DEVICE
    constexpr int BO = GLU ? C::BM/2 : C::BM;
    const int ntn = (p.ncols + C::BN - 1)/C::BN, ntm = (p.nrows + BO - 1)/BO, nkb = p.K/256;
    const int64_t total = (int64_t) ntn*ntm*nkb;
    int64_t       kbc = blockIdx.x*total/gridDim.x;
    const int64_t kbe = (blockIdx.x + 1)*total/gridDim.x;
    while (kbc < kbe) {
        const int tile = (int) (kbc/nkb), kb0 = (int) (kbc - (int64_t) tile*nkb), kb1 = (int) min((int64_t) nkb, kb0 + kbe - kbc);
        const int tn = tile % ntn, tm = tile/ntn;
        const bool last = GLU != 0 || kb1 == nkb;
        process_tile<C, GLU>(p, tm, tn, kb0, kb1, last ? p.dst + (int64_t) tn*C::BN*p.stride_col_dst + (int64_t) tm*BO : p.fix + (int64_t) blockIdx.x*C::BM*C::BN,
            last ? p.stride_col_dst : C::BM);
        kbc += kb1 - kb0;
    }
#endif
}

static constexpr int FIX_COLS = 4;

// grid (blocks of product, BN/FIX_COLS): adds the partial sums of the tile that block blockIdx.x of product ended, if it did not start it
static __global__ void fixup(const args p, const int BN) {
    constexpr int BM = 128; // = the threads of a block
    const int ntn = (p.ncols + BN - 1)/BN, nkb = p.K/256;
    const int64_t total = (int64_t) ntn*((p.nrows + BM - 1)/BM)*nkb;
    const int64_t kbc = blockIdx.x*total/gridDim.x, kbe = (blockIdx.x + 1)*total/gridDim.x;
    const int tile = (int) (kbc/nkb);
    const int64_t start = (int64_t) tile*nkb;
    if (kbc == start || kbe < start + nkb) {
        return;
    }
    const int tn = tile % ntn, row = (tile/ntn)*BM + threadIdx.x;
    if (row >= p.nrows) {
        return;
    }
    const int j0 = blockIdx.y*FIX_COLS, nc = p.ncols - tn*BN - j0;
    float s[FIX_COLS] = {};
    for (int b = (int) blockIdx.x - 1; b >= 0; --b) {
        const float * f = p.fix + (int64_t) b*BM*BN + (int64_t) j0*BM + threadIdx.x;
#pragma unroll
        for (int j = 0; j < FIX_COLS; ++j) {
            if (j < nc) { s[j] += f[j*BM]; }
        }
        if (b*total/gridDim.x <= start) {
            break;
        }
    }
    float * d = p.dst + ((int64_t) tn*BN + j0)*p.stride_col_dst + row;
#pragma unroll
    for (int j = 0; j < FIX_COLS; ++j) {
        if (j < nc) { d[j*p.stride_col_dst] += s[j]; }
    }
}

typedef cfg<GGML_TYPE_Q4_K, 256, 8> q4_256;
typedef cfg<GGML_TYPE_Q4_K, 128, 8> q4_128;
typedef cfg<GGML_TYPE_Q5_K, 256, 8> q5_256;
typedef cfg<GGML_TYPE_Q5_K, 128, 8> q5_128;

// bytes of the activations of T tokens (ncols_y: T rounded up to a multiple of 4): int8 and scales, exact columns, their places
static inline size_t y_bytes(const int64_t K, const int64_t ncols_y) { return K/128*ncols_y*144 + K/256*ncols_y*32 + K/32; }

} // namespace mmqi8
