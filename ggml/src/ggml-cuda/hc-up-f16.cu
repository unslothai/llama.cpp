// SPDX-License-Identifier: AGPL-3.0-only
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
#include "hc-up-f16.cuh"
#include "common-arch.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "hc-up-load.cuh"
#include "mm.cuh"
#include "mmq-pipe.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace hc_up_f16 {

static constexpr int HC = 4;    // streams
static constexpr int K  = 256;  // columns of the weights
static constexpr int KS = 128;  // columns per stage
static constexpr int RS = 2*KS; // bytes of a row and stage in shared memory

struct args {
    const half  * w;             // [K, HC*n_embd]
    const half  * z;             // [K, nt]
    const char  * w_raw;         // the weights and the activations as they are in the graph, for hc_up_f16_tile
    const float * z_f32;
    int64_t       nb_w;
    const float * x;             // [n_embd, HC, nt]
    const float * w_norm;
    const float * inv_rms;       // [HC, nt]
    float       * dst;           // [n_embd, nt]
    int           n_embd;
    int           nt;
    int           w_norm_stride; // 0 or n_embd
    float         scale;
};

// a block computes BV neighbouring values of BN tokens, a warp 16 values of 16 tokens with all streams
template <int BV_, int BN_>
struct cfg {
    static constexpr int BV = BV_, BN = BN_;
    static constexpr int WM = BV/16, WN = BN/16;
    static constexpr int NT    = WM*WN*32;
    static constexpr int SW    = HC*BV*RS;
    static constexpr int STAGE = SW + BN*RS;
    static constexpr int SX    = HC*BV*BN*(int) sizeof(float); // takes the place of the weights of the first stage
    static constexpr int SMEM  = 2*STAGE;
    static_assert(SX <= SW && SMEM <= 99*1024, "shared memory");
    static_assert(BN*(RS/16) % NT == 0, "every thread copies the same number of pieces");
};

static __device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%8}, {%0,%1,%2,%3};\n"
                 "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%6,%7}, {%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

// 4 8x8 blocks of F16 from shared memory, every lane names one row
static __device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const char * s) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(mmqp::smem_u32(s)) : "memory");
#else
    (void) r; (void) s;
#endif
}

// rows are stored with their 16-byte pieces permuted, so that the 8 rows of an ldmatrix lie in different banks
static __device__ __forceinline__ int piece(const int row, const int c) {
    return c ^ (row & 7);
}

// weight row r of the block: stream r / BV, value r % BV
template <typename C>
static __device__ __forceinline__ void load_stage(const args & a, char * s, const int k0, const int64_t i0, const int t0) {
    constexpr int NC = RS/16;
#pragma unroll
    for (int c0 = 0; c0 < HC*C::BV*NC; c0 += C::NT) {
        const int c = c0 + threadIdx.x;
        const int r = c/NC, p = c%NC;
        const half * src = a.w + ((int64_t) (r/C::BV)*a.n_embd + i0 + r%C::BV)*K + k0 + 8*p;
        mmqp::cp_async_16(s + r*RS + 16*piece(r, p), src, 16);
    }
#pragma unroll
    for (int c0 = 0; c0 < C::BN*NC; c0 += C::NT) {
        const int  c  = c0 + threadIdx.x, r = c/NC, p = c%NC;
        const bool ok = t0 + r < a.nt;
        mmqp::cp_async_16(s + C::SW + r*RS + 16*piece(r, p), a.z + (int64_t) (ok ? t0 + r : 0)*K + k0 + 8*p, ok ? 16 : 0);
    }
}

template <typename C, bool norm>
__launch_bounds__(C::NT, 1)
static __global__ void hc_up_f16_read(const args a) {
#if __CUDA_ARCH__ >= 800
    using namespace mmqp;
    extern __shared__ __align__(16) char smem[];

    const int     ntn  = (a.nt + C::BN - 1)/C::BN;
    const int     t0   = (int) (blockIdx.x % ntn)*C::BN; // token tiles first: neighbouring blocks share the weights
    const int64_t i0   = (int64_t) (blockIdx.x/ntn)*C::BV;
    const int     lane = threadIdx.x & 31;
    const int     warp = threadIdx.x >> 5;
    const int     wv   = 16*(warp / C::WN);
    const int     wt   = 16*(warp % C::WN);

    ggml_cuda_pdl_sync();

    load_stage<C>(a, smem,            0,  i0, t0);
    cp_async_commit();
    load_stage<C>(a, smem + C::STAGE, KS, i0, t0);
    cp_async_commit();

    float acc[HC][2][4];
#pragma unroll
    for (int h = 0; h < HC; ++h) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            acc[h][n][0] = acc[h][n][1] = acc[h][n][2] = acc[h][n][3] = 0.0f;
        }
    }

    // pieces that this lane names in an ldmatrix.x4: weights m16k16, activations 2 x n8k16
    const int m  = lane >> 3, l8 = lane & 7;
    const int ar = l8 + 8*(m & 1), ac = m >> 1;
    const int br = l8 + 8*(m >> 1), bc = m & 1;

    for (int s = 0; s < 2; ++s) {
        if (s == 0) {
            cp_async_wait<1>();
            __syncthreads();
        } else {
            __syncthreads();
            // the streams go where the weights of the first stage were
            constexpr int NP = C::BV/4;
#pragma unroll
            for (int c0 = 0; c0 < C::SX/16; c0 += C::NT) {
                const int  c  = c0 + threadIdx.x;
                const int  j  = c/NP; // token*HC + stream
                const bool ok = t0 + j/HC < a.nt;
                cp_async_16(smem + 16*c, a.x + (ok ? ((int64_t) t0*HC + j)*a.n_embd : 0) + i0 + 4*(c%NP), ok ? 16 : 0);
            }
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();
        }
        const char * sw = smem + s*C::STAGE;
        const char * sz = sw + C::SW;
#pragma unroll
        for (int k = 0; k < KS/16; ++k) {
            uint32_t b[4];
            ldsm_x4(b, sz + (wt + br)*RS + 16*piece(br, 2*k + bc));
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                uint32_t w[4];
                ldsm_x4(w, sw + (h*C::BV + wv + ar)*RS + 16*piece(ar, 2*k + ac));
                mma_f16(acc[h][0], w, b[0], b[1]);
                mma_f16(acc[h][1], w, b[2], b[3]);
            }
        }
    }

    cp_async_wait<0>();
    __syncthreads();
    const float * sx = (const float *) smem;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int t = wt + 8*n + 2*(lane & 3) + (q & 1);
            const int v = wv + (lane >> 2) + 8*(q >> 1);
            if (t0 + t >= a.nt) {
                continue;
            }
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < HC; ++h) {
                float xn = sx[(t*HC + h)*C::BV + v];
                if (norm) {
                    xn = (xn*a.inv_rms[(int64_t) (t0 + t)*HC + h])*a.w_norm[(int64_t) h*a.w_norm_stride + i0 + v];
                }
                sum += xn*(1.0f/(1.0f + expf(-acc[h][n][q])));
            }
            a.dst[(int64_t) (t0 + t)*a.n_embd + i0 + v] = a.scale*sum;
        }
    }
    ggml_cuda_pdl_lc();
#else
    (void) a;
#endif
}

// Up to 64 tokens: every block unpacks the weights of 16 neighbouring values itself. A warp multiplies one stream, one half of the columns and 16 tokens.
// It needs 48 KB of shared memory and runs on Turing too
static constexpr int TV = 16, TR = 2*K, TILE_MAX = 64;

static __device__ __forceinline__ uint2 to_half4(const float4 f) {
    const half2 lo = __floats2half2_rn(f.x, f.y), hi = __floats2half2_rn(f.z, f.w);
    return make_uint2(*(const uint32_t *) &lo, *(const uint32_t *) &hi);
}

// weights p .. p+3 of a row in F16
template <ggml_type type>
static __device__ __forceinline__ uint2 load_half4(const char * row, const int p) {
    if constexpr (type == GGML_TYPE_F16) {
        return ((const uint2 *) row)[p/4];
    } else if constexpr (type == GGML_TYPE_BF16) {
        const uint2 b = ((const uint2 *) row)[p/4];
        return to_half4(make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xFFFF0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xFFFF0000u)));
    } else {
        float d, m = 0.0f;
        int   q;
        if constexpr (type == GGML_TYPE_Q8_0) {
            const block_q8_0 * b = (const block_q8_0 *) row + p/QK8_0;
            q = get_int_b2(b->qs, (p%QK8_0)/4);
            d = __half2float(b->d);
        } else {
            q = hc_mix2_up_load<type>(row, p, d, m);
        }
        return to_half4(make_float4(d*(int8_t) q + m, d*(int8_t) (q >> 8) + m, d*(int8_t) (q >> 16) + m, d*(int8_t) (q >> 24) + m));
    }
}

template <int WN, bool norm, ggml_type type>
__launch_bounds__(2*HC*WN*32, 1)
static __global__ void hc_up_f16_tile(const args a) {
#if __CUDA_ARCH__ >= 750
    constexpr int BN = 16*WN;       // tokens of a block
    constexpr int NT = 2*HC*WN*32;  // one thread per result
    static_assert(NT == TV*BN, "one thread per result");
    extern __shared__ __align__(16) char smem[];
    char * sz = smem + HC*TV*TR;

    const int     tid  = threadIdx.x;
    const int     lane = tid & 31, warp = tid >> 5;
    const int     h    = warp % HC, kh = (warp/HC) % 2, wt = 16*(warp/(2*HC));
    const int     ntn  = (a.nt + BN - 1)/BN;
    const int     t0   = (int) (blockIdx.x % ntn)*BN;
    const int64_t i0   = (int64_t) (blockIdx.x/ntn)*TV;

    ggml_cuda_pdl_sync();

#pragma unroll
    for (int c0 = 0; c0 < HC*TV*K/4; c0 += NT) {
        const int c = c0 + tid, r = c/(K/4), q = c%(K/4);
        *(uint2 *) (smem + r*TR + 16*piece(r, q/2) + 8*(q%2)) = load_half4<type>(a.w_raw + ((int64_t) (r/TV)*a.n_embd + i0 + r%TV)*a.nb_w, 4*q);
    }
#pragma unroll
    for (int c0 = 0; c0 < BN*K/4; c0 += NT) {
        const int c = c0 + tid, r = c/(K/4), q = c%(K/4);
        *(uint2 *) (sz + r*TR + 16*piece(r, q/2) + 8*(q%2)) =
            to_half4(t0 + r < a.nt ? ((const float4 *) a.z_f32)[((int64_t) (t0 + r)*K)/4 + q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
    const int  v = tid % TV, t = t0 + tid/TV;
    const bool ok = t < a.nt;
    float xr[HC];
    if (ok) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            xr[s] = a.x[((int64_t) t*HC + s)*a.n_embd + i0 + v];
            if (norm) {
                xr[s] = (xr[s]*a.inv_rms[(int64_t) t*HC + s])*a.w_norm[(int64_t) s*a.w_norm_stride + i0 + v];
            }
        }
    }
    __syncthreads();

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const int ar = (lane & 7) + 8*((lane >> 3) & 1), ac = lane >> 4;
    const int br = (lane & 7) + 8*(lane >> 4),       bc = (lane >> 3) & 1;
#pragma unroll
    for (int k = 0; k < K/32; ++k) {
        const int p = 2*(kh*(K/32) + k);
        uint32_t w[4], b[4];
        ldsm_x4(w, smem + (h*TV + ar)*TR + 16*piece(ar, p + ac));
        ldsm_x4(b, sz   + (wt   + br)*TR + 16*piece(br, p + bc));
        mma_f16(acc[0], w, b[0], b[1]);
        mma_f16(acc[1], w, b[2], b[3]);
    }
    __syncthreads();

    // the gates of both halves take the place of the weights
    float * gs = (float *) smem;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            gs[((kh*HC + h)*BN + wt + 8*n + 2*(lane & 3) + (q & 1))*TV + (lane >> 2) + 8*(q >> 1)] = acc[n][q];
        }
    }
    __syncthreads();
    if (ok) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            sum += xr[s]*(1.0f/(1.0f + expf(-(gs[s*NT + tid] + gs[(HC + s)*NT + tid]))));
        }
        a.dst[(int64_t) t*a.n_embd + i0 + v] = a.scale*sum;
    }
    ggml_cuda_pdl_lc();
#else
    (void) a;
#endif
}

// Few tokens: one block per FE values, warp w takes rows w, w + FW, ... of the FE values in every stream, weights straight from their rows
static constexpr int FE = 8, FW = 8, FEW_MAX = 8;

template <int NT, ggml_type type>
__launch_bounds__(FW*WARP_SIZE, 1)
static __global__ void hc_up_f32_few(const char * w_up, const int64_t nb_up, const float * z, const float * x, const float * w_norm,
        const int w_norm_stride, const float * inv_rms, float * dst, const int n_embd, const int nt, const float scale) {
    constexpr int  rpw   = HC*FE/FW;
    constexpr int  niter = K/(4*WARP_SIZE);
    constexpr int  nl4   = NT*K/4;
    constexpr bool is_f  = type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
    constexpr bool has_m = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;
    static_assert(rpw*NT <= WARP_SIZE && FE*NT <= FW*WARP_SIZE, "one reduced value per lane, one thread per output");

    __shared__ float4 ls[nl4];
    __shared__ float  gs[HC*FE*NT];

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int e0   = blockIdx.x*FE;

    ggml_cuda_pdl_lc();

    int   q[rpw][niter];
    float d[rpw][niter];
    float m[rpw][niter];
    uint2 f[rpw][niter];
#pragma unroll
    for (int i = 0; i < rpw; ++i) {
        const int    lr = warp + i*FW;
        const char * wr = w_up + ((int64_t) (lr/FE)*n_embd + e0 + lr%FE)*nb_up;
#pragma unroll
        for (int k = 0; k < niter; ++k) {
            const int j = k*WARP_SIZE + lane;
            if constexpr (is_f) {
                f[i][k] = ((const uint2 *) wr)[j];
            } else if constexpr (type == GGML_TYPE_Q8_0) {
                const block_q8_0 * b = (const block_q8_0 *) wr + j/8;
                q[i][k] = get_int_b2(b->qs, j%8);
                d[i][k] = __half2float(b->d);
            } else {
                q[i][k] = hc_mix2_up_load<type>(wr, 4*j, d[i][k], m[i][k]);
            }
        }
    }

    ggml_cuda_pdl_sync();

#pragma unroll
    for (int j0 = 0; j0 < nl4; j0 += FW*WARP_SIZE) {
        const int j = j0 + tid;
        if (j < nl4 && j < nt*K/4) {
            ls[j] = ((const float4 *) z)[j];
        }
    }
    const int el = tid%FE, to = tid/FE;
    float xr[HC];
    if (to < nt) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            xr[s] = x[((int64_t) to*HC + s)*n_embd + e0 + el];
            if (w_norm != nullptr) {
                xr[s] = (xr[s]*inv_rms[to*HC + s])*w_norm[s*w_norm_stride + e0 + el];
            }
        }
    }
    __syncthreads();

    float v[WARP_SIZE];
#pragma unroll
    for (int i = 0; i < WARP_SIZE; ++i) {
        v[i] = 0.0f;
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= nt) {
            break;
        }
#pragma unroll
        for (int k = 0; k < niter; ++k) {
            const float4 a  = ls[(t*K + k*4*WARP_SIZE)/4 + lane];
            const float  as = has_m ? a.x + a.y + a.z + a.w : 0.0f;
#pragma unroll
            for (int i = 0; i < rpw; ++i) {
                if constexpr (is_f) {
                    v[i*NT + t] += hc_mix2_dot4_float<type>(f[i][k], a);
                } else if constexpr (has_m) {
                    v[i*NT + t] += d[i][k]*hc_mix2_dot4(q[i][k], a) + m[i][k]*as;
                } else {
                    v[i*NT + t] += d[i][k]*hc_mix2_dot4(q[i][k], a);
                }
            }
        }
    }
    const float g = hc_mix2_reduce_scatter(v);
    if (lane < rpw*NT) {
        gs[(warp + (lane/NT)*FW)*NT + lane%NT] = g;
    }
    __syncthreads();

    if (to < nt) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            sum += xr[s]*(1.0f/(1.0f + expf(-gs[(s*FE + el)*NT + to])));
        }
        dst[(int64_t) to*n_embd + e0 + el] = scale*sum;
    }
}

template <ggml_type type>
static void launch_few(const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * x, const ggml_tensor * w_norm, const float * inv_rms,
        const ggml_tensor * dst, float * out, cudaStream_t stream) {
    const int nt = x->ne[2], n_embd = x->ne[0];
    const ggml_cuda_kernel_launch_params lp(dim3(n_embd/FE, 1, 1), dim3(FW*WARP_SIZE, 1, 1), 0, stream);
    auto kernel = nt == 1 ? hc_up_f32_few<1, type> : nt == 2 ? hc_up_f32_few<2, type> : nt <= 4 ? hc_up_f32_few<4, type> : hc_up_f32_few<8, type>;
    ggml_cuda_kernel_launch(kernel, lp, (const char *) w->data, (int64_t) w->nb[1], (const float *) z->data, (const float *) x->data,
        w_norm != nullptr ? (const float *) w_norm->data : nullptr, w_norm != nullptr && w_norm->ne[1] == HC ? n_embd : 0, inv_rms,
        out, n_embd, nt, ggml_get_op_params_f32(dst, 0));
}

static bool try_few(const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * x, const ggml_tensor * w_norm, const float * inv_rms,
        const ggml_tensor * dst, float * out, cudaStream_t stream) {
    switch (w->type) {
        case GGML_TYPE_Q8_0:   launch_few<GGML_TYPE_Q8_0>  (w, z, x, w_norm, inv_rms, dst, out, stream); return true;
        case GGML_TYPE_Q6_K:   launch_few<GGML_TYPE_Q6_K>  (w, z, x, w_norm, inv_rms, dst, out, stream); return true;
        case GGML_TYPE_Q5_K:   launch_few<GGML_TYPE_Q5_K>  (w, z, x, w_norm, inv_rms, dst, out, stream); return true;
        case GGML_TYPE_Q4_K:   launch_few<GGML_TYPE_Q4_K>  (w, z, x, w_norm, inv_rms, dst, out, stream); return true;
        case GGML_TYPE_IQ4_XS: launch_few<GGML_TYPE_IQ4_XS>(w, z, x, w_norm, inv_rms, dst, out, stream); return true;
        case GGML_TYPE_F16:    launch_few<GGML_TYPE_F16>   (w, z, x, w_norm, inv_rms, dst, out, stream); return true;
        case GGML_TYPE_BF16:   launch_few<GGML_TYPE_BF16>  (w, z, x, w_norm, inv_rms, dst, out, stream); return true;
        default:               return false;
    }
}

typedef cfg<32, 64> cfg_64;

template <typename C, bool norm>
static void launch(const args & a, const int id, cudaStream_t stream) {
    static std::atomic<bool> attr_set[GGML_CUDA_MAX_DEVICES] = {};
    if (!attr_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(hc_up_f16_read<C, norm>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        attr_set[id] = true;
    }
    const ggml_cuda_kernel_launch_params lp(dim3((a.n_embd/C::BV)*((a.nt + C::BN - 1)/C::BN), 1, 1), dim3(C::NT, 1, 1), C::SMEM, stream);
    ggml_cuda_kernel_launch(hc_up_f16_read<C, norm>, lp, a);
}

template <int WN, bool norm, ggml_type type>
static void launch_tile(const args & a, const int id, cudaStream_t stream) {
    constexpr int BN = 16*WN, SMEM = (HC*TV + BN)*TR;
    static std::atomic<bool> attr_set[GGML_CUDA_MAX_DEVICES] = {};
    if (!attr_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(hc_up_f16_tile<WN, norm, type>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        attr_set[id] = true;
    }
    const ggml_cuda_kernel_launch_params lp(dim3((a.n_embd/TV)*((a.nt + BN - 1)/BN), 1, 1), dim3(TV*BN, 1, 1), SMEM, stream);
    ggml_cuda_kernel_launch(hc_up_f16_tile<WN, norm, type>, lp, a);
}

template <ggml_type type>
static bool launch_tile(const args & a, const int id, cudaStream_t stream) {
    if (a.w_norm != nullptr) {
        a.nt <= 16 ? launch_tile<1, true, type>(a, id, stream) : launch_tile<2, true, type>(a, id, stream);
    } else {
        a.nt <= 16 ? launch_tile<1, false, type>(a, id, stream) : launch_tile<2, false, type>(a, id, stream);
    }
    return true;
}

static bool try_tile(const args & a, const ggml_type type, const int id, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return launch_tile<GGML_TYPE_Q8_0>  (a, id, stream);
        case GGML_TYPE_Q6_K:   return launch_tile<GGML_TYPE_Q6_K>  (a, id, stream);
        case GGML_TYPE_Q5_K:   return launch_tile<GGML_TYPE_Q5_K>  (a, id, stream);
        case GGML_TYPE_Q4_K:   return launch_tile<GGML_TYPE_Q4_K>  (a, id, stream);
        case GGML_TYPE_IQ4_XS: return launch_tile<GGML_TYPE_IQ4_XS>(a, id, stream);
        case GGML_TYPE_F16:    return launch_tile<GGML_TYPE_F16>   (a, id, stream);
        case GGML_TYPE_BF16:   return launch_tile<GGML_TYPE_BF16>  (a, id, stream);
        default:               return false;
    }
}

static bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data, * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

} // namespace hc_up_f16

bool ggml_cuda_hc_up_f16_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * x,
        const ggml_tensor * w_norm, const float * inv_rms, ggml_tensor * dst) {
    using namespace hc_up_f16;
    static const bool enabled = getenv("GGML_CUDA_HC_UP_FUSE") == nullptr || atoi(getenv("GGML_CUDA_HC_UP_FUSE")) != 0;
    const int     id     = ctx.device;
    const auto  & info   = ggml_cuda_info().devices[id];
    const int64_t n_embd = x->ne[0], nt = x->ne[2];
    if (!enabled || !ggml_cuda_src1_f16_enabled() || !GGML_CUDA_CC_IS_NVIDIA(info.cc)) {
        return false;
    }
    if (x->ne[1] != HC || x->ne[3] != 1 || n_embd % cfg_64::BV != 0 || w->ne[0] != K || w->ne[1] != HC*n_embd || !ggml_is_matrix(w) ||
            !ggml_is_contiguous(w) || z->type != GGML_TYPE_F32 || z->ne[0] != K || z->ne[1] != nt || !ggml_is_matrix(z) || !ggml_is_contiguous(z) ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || (uintptr_t) x->data % 16 != 0 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dst) || (uintptr_t) z->data % 16 != 0) {
        return false;
    }

    // The kernels for up to 64 tokens read their inputs while they write dst. The kernels round differently, so the place of the tensors in
    // memory must not choose between them: where dst lies over an input, the result goes to a buffer of its own first
    const bool over_xw = overlap(x, dst) || (w_norm != nullptr && overlap(w_norm, dst));
    const bool small   = nt <= TILE_MAX;
    const bool aside   = small && (over_xw || overlap(z, dst));
    if (over_xw && !small) {
        return false;
    }
    ggml_cuda_pool_alloc<float> tmp(ctx.pool()); // the pool is a stack: before w16 and z16
    float * out = aside ? tmp.alloc((size_t) ggml_nelements(dst)) : (float *) dst->data;
    const auto finish = [&]() {
        if (aside) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, out, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        return true;
    };
    if (nt <= FEW_MAX && try_few(w, z, x, w_norm, inv_rms, dst, out, ctx.stream())) {
        return finish();
    }

    args a = {};
    a.w_raw         = (const char *) w->data;
    a.z_f32         = (const float *) z->data;
    a.nb_w          = (int64_t) w->nb[1];
    a.x             = (const float *) x->data;
    a.w_norm        = w_norm != nullptr ? (const float *) w_norm->data : nullptr;
    a.inv_rms       = inv_rms;
    a.dst           = out;
    a.n_embd        = (int) n_embd;
    a.nt            = (int) nt;
    a.w_norm_stride = w_norm != nullptr && w_norm->ne[1] == HC ? (int) n_embd : 0;
    a.scale         = ggml_get_op_params_f32(dst, 0);

    const int arch = std::min(info.cc, ggml_cuda_highest_compiled_arch(info.cc));
    if (small && arch >= GGML_CUDA_CC_TURING && info.smpbo >= (size_t) (HC*TV + 32)*TR && try_tile(a, w->type, id, ctx.stream())) {
        return finish();
    }
    if (arch < GGML_CUDA_CC_AMPERE || info.smpbo < (size_t) cfg_64::SMEM) {
        return false; // cp.async, fp16 tensor cores with k = 16, shared memory
    }

    ggml_cuda_pool_alloc<half> w16(ctx.pool()); // the pool is a stack: before z16
    if (w->type == GGML_TYPE_F16 && (uintptr_t) w->data % 16 == 0) {
        a.w = (const half *) w->data;
    } else {
        const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(w->type);
        if (to_fp16 == nullptr) {
            return false;
        }
        to_fp16(w->data, w16.alloc(ggml_nelements(w)), ggml_nelements(w), ctx.stream());
        a.w = w16.get();
    }
    ggml_cuda_pool_alloc<half> z16(ctx.pool(), (size_t) ggml_nelements(z));
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(z->data, z16.get(), ggml_nelements(z), ctx.stream());
    a.z = z16.get();
    w_norm != nullptr ? launch<cfg_64, true>(a, id, ctx.stream()) : launch<cfg_64, false>(a, id, ctx.stream());

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: gate projection (%s) and read of the hyper-connections in one launch, activations in F16 (GGML_CUDA_SRC1_F16)\n",
            __func__, ggml_type_name(w->type));
    }
    return finish();
}

int ggml_cuda_try_fuse_hc_up_f16(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || i + 2 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_RESHAPE ||
            cgraph->nodes[i + 2]->op != GGML_OP_DSV4_HC_PRE) {
        return 0;
    }
    const ggml_tensor * g3  = cgraph->nodes[i + 1];
    ggml_tensor       * pre = cgraph->nodes[i + 2];
    if (g3->src[0] != mm || pre->src[1] != g3 || ggml_get_op_params_i32(pre, 1) == 0 || ggml_get_src_scale(mm, 0) != nullptr ||
            ggml_get_src_scale(mm, 1) != nullptr || mm->type != GGML_TYPE_F32 ||
            (ggml_is_quantized(mm->src[0]->type) ? ggml_prec_get_src(mm, 1) != GGML_PREC_F16 : mm->src[0]->type != GGML_TYPE_F16 && mm->src[0]->type != GGML_TYPE_BF16)) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
    const int     out[] = { i + 2 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, out, 1)) {
        return 0;
    }
    return ggml_cuda_hc_up_f16_try(ctx, mm->src[0], mm->src[1], pre->src[0], nullptr, nullptr, pre) ? 2 : 0;
}

#else

bool ggml_cuda_hc_up_f16_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const float *, ggml_tensor *) {
    return false;
}

int ggml_cuda_try_fuse_hc_up_f16(ggml_backend_cuda_context &, ggml_cgraph *, int) {
    return 0;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
