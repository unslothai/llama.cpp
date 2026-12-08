#include "hc-mix.cuh"
#include "cp-async.cuh"
#include "graph.cuh"
#include "vecdotq.cuh"

#include "ggml-cuda.h"

#include <algorithm>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cooperative_groups.h>
#endif

static constexpr int HCM_NT    = 512;
static constexpr int HCM_NW    = HCM_NT / WARP_SIZE;
static constexpr int HCM_HC    = 4;
static constexpr int HCM_NE    = 4*HCM_NT;
static constexpr int HCM_K     = HCM_HC*HCM_NE;
static constexpr int HCM_NKB   = HCM_K/QK8_0;
static constexpr int HCM_S     = 1;
static constexpr int HCM_UKB   = HCM_NKB/HCM_S;
static constexpr int HCM_UB    = HCM_UKB*(int) sizeof(block_q8_0);
static constexpr int HCM_DNW   = 4;
static constexpr int HCM_DBPI  = 2*HCM_DNW*WARP_SIZE/8;
static constexpr int HCM_NLO   = 256;
static constexpr int HCM_UPKB  = HCM_NLO/QK8_0;
static constexpr int HCM_UPRB  = HCM_UPKB*(int) sizeof(block_q8_0);
static constexpr int HCM_EU    = HCM_NE/QK8_1;
static constexpr int HCM_UPB   = HCM_HC*QK8_1*HCM_UPRB;

static_assert(HCM_UB % 16 == 0 && HCM_UPRB % 16 == 0 && (QK8_1*HCM_UPRB) % 16 == 0, "16 byte copies");
static_assert(HCM_NKB % HCM_DBPI == 0, "whole iterations");
static_assert(HCM_UPKB*4 == WARP_SIZE, "the up row: one int pair per lane");

static constexpr size_t hcm_align(size_t n) {
    return (n + 15) & ~(size_t) 15;
}

static constexpr size_t HCM_OFF_LOQ  = hcm_align(HCM_NKB*sizeof(block_q8_1));
static constexpr size_t HCM_OFF_XOWN = HCM_OFF_LOQ  + hcm_align(HCM_UPKB*sizeof(block_q8_1));
static constexpr size_t HCM_OFF_GATE = HCM_OFF_XOWN + hcm_align(HCM_HC*QK8_1*sizeof(float));
static constexpr size_t HCM_OFF_XP   = HCM_OFF_GATE + hcm_align(HCM_HC*QK8_1*sizeof(float));
static constexpr size_t HCM_TOKB     = HCM_OFF_XP   + hcm_align(HCM_HC*QK8_1*sizeof(float));

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(CP_ASYNC_AVAILABLE)
// fast: the two q8_1 reductions as one redux.sync each instead of 5 shuffles; the max of |x| as the max of its bit pattern
// (the order of non-negative floats) and the integer sum of the quants are exact, so the result is bitwise the same
template <bool fast>
static __device__ __forceinline__ float hcm_amax(const float x) {
    if constexpr (fast) {
        return __uint_as_float(__reduce_max_sync(0xFFFFFFFF, __float_as_uint(fabsf(x))));
    } else {
        return warp_reduce_max<QK8_1>(fabsf(x));
    }
}

// same arithmetic as quantize_q8_1, so the fused activations quantize exactly like the unfused ones
template <bool fast>
static __device__ __forceinline__ int8_t hcm_q8_1_lane(const float x, const float amax, float & d, float & sum) {
    d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(x / d);
    if constexpr (fast) {
        sum = d * __reduce_add_sync(0xFFFFFFFF, (int) q);
    } else {
        sum = d * warp_reduce_sum<QK8_1>((int) q);
    }
    return q;
}

static __device__ __forceinline__ float hcm_dot_q8_0(const block_q8_0 * bq, const block_q8_1 * by, const int kqs) {
    int v[2];
    int u[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        v[i] = get_int_b2(bq->qs, kqs + i);
        u[i] = get_int_b4(by->qs, kqs + i);
    }
    return vec_dot_q8_0_q8_1_impl<float, 2>(v, u, bq->d, __low2half(by->ds));
}
#endif // defined(CP_ASYNC_AVAILABLE)

template <int T, bool fast>
static __global__ void __launch_bounds__(HCM_NT, 1) hc_mix_f32(const ggml_cuda_hc_mix_args a) {
#if defined(CP_ASYNC_AVAILABLE)
    namespace cg = cooperative_groups;
    extern __shared__ __align__(16) char hcm_smem[];

    const int g    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const int  n_rows  = HCM_NLO + a.n_inj;
    const bool has_e   = g < HCM_EU;

    int u0;
    int nu;
    if (has_e) {
        u0 = g*a.da;
        nu = a.da;
    } else {
        u0 = HCM_EU*a.da + (g - HCM_EU)*a.db;
        nu = a.db;
    }
    u0 = min(u0, n_rows);
    nu = max(0, min(nu, n_rows - u0));

    char * s_up   = hcm_smem;
    char * s_down = hcm_smem + (has_e ? HCM_UPB : 0);
    const size_t wbytes = max((size_t) (HCM_UPB + a.da*HCM_UB), (size_t) a.db*HCM_UB);
    char * s_tok  = hcm_smem + ((wbytes + 15) & ~(size_t) 15);

    // weights are staged after the first activation loads are issued, so they arrive while the norm runs
    auto stage = [&]() {
        const char * src = a.w_down + (size_t) u0*HCM_UB;
        const int n16 = nu*HCM_UB/16;
        for (int i = tid; i < n16; i += HCM_NT) {
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(s_down + 16*i), src + 16*i);
        }
        if (has_e) {
            constexpr int n16s = QK8_1*HCM_UPRB/16;
#pragma unroll
            for (int s = 0; s < HCM_HC; ++s) {
                const char * srcs = a.w_up + ((size_t) s*HCM_NE + (size_t) g*QK8_1)*HCM_UPRB;
                for (int i = tid; i < n16s; i += HCM_NT) {
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(s_up + s*QK8_1*HCM_UPRB + 16*i), srcs + 16*i);
                }
            }
        }
    };

    __shared__ float s_red[HCM_NW*HCM_HC];

    // every block needs all of xn quantized for its down rows
#pragma unroll
    for (int t = 0; t < T; ++t) {
        char       * tb   = s_tok + t*HCM_TOKB;
        block_q8_1 * xq   = (block_q8_1 *) tb;
        float      * xown = (float *) (tb + HCM_OFF_XOWN);
        float      * xpost = (float *) (tb + HCM_OFF_XP);

        const float * xt  = a.x + t*a.sx2;
        float pw[HCM_HC];
        const float * bot = a.post_bo != nullptr ? a.post_bo + t*a.sbo1 : nullptr;
        const float * rt  = a.post_bo != nullptr ? a.post_r  + t*a.sr2  : nullptr;
        if (a.post_bo != nullptr) {
#pragma unroll
            for (int s = 0; s < HCM_HC; ++s) {
                pw[s] = a.post_out * (1.0f / (1.0f + expf(-(a.post_in * a.post_w[t*a.spw1 + s]))));
            }
        }
        constexpr int NK = fast ? 1 : HCM_NE/HCM_NT;
        float xv[HCM_HC][NK];
        float mv[HCM_HC][NK];
        float4 mv4[HCM_HC];
#pragma unroll
        for (int s = 0; s < HCM_HC; ++s) {
            if constexpr (fast) {
                mv4[s] = ((const float4 *) (a.w_norm + s*HCM_NE))[tid];
            } else {
#pragma unroll
                for (int k = 0; k < NK; ++k) {
                    const int col = tid + k*HCM_NT;
                    if (a.post_bo != nullptr) {
                        xv[s][k] = bot[col] * pw[s];
                        xv[s][k] += rt[s*a.sr1 + col];
                    } else {
                        xv[s][k] = xt[s*a.sx1 + col];
                    }
                    mv[s][k] = a.w_norm[s*HCM_NE + col];
                }
            }
        }
        float4 xs4[HCM_HC];
#pragma unroll
        for (int s = 0; s < HCM_HC; ++s) {
            if (a.post_bo != nullptr) {
                const float4 bb = ((const float4 *) bot)[tid];
                const float4 r  = ((const float4 *) (rt + s*a.sr1))[tid];
                xs4[s].x = bb.x * pw[s]; xs4[s].x += r.x;
                xs4[s].y = bb.y * pw[s]; xs4[s].y += r.y;
                xs4[s].z = bb.z * pw[s]; xs4[s].z += r.z;
                xs4[s].w = bb.w * pw[s]; xs4[s].w += r.w;
            } else {
                xs4[s] = ((const float4 *) (xt + s*a.sx1))[tid];
            }
        }
        if (t == 0) {
            stage();
        }
        float ss[HCM_HC];
#pragma unroll
        for (int s = 0; s < HCM_HC; ++s) {
            const float4 xs = xs4[s];
            float tmp = 0.0f;
            tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            ss[s] = warp_reduce_sum(tmp);
        }
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < HCM_HC; ++s) {
                s_red[warp*HCM_HC + s] = ss[s];
            }
        }
        __syncthreads();
        float scale[HCM_HC];
#pragma unroll
        for (int s = 0; s < HCM_HC; ++s) {
            float v = lane < HCM_NW ? s_red[lane*HCM_HC + s] : 0.0f;
            v = warp_reduce_sum(v);
            const float mean = v / HCM_NE;
            scale[s] = rsqrtf(mean + a.eps);
        }
        __syncthreads();

        // fast: thread tid quantizes the 4 columns of its float4 (8 threads per q8_1 block) with the same arithmetic per value;
        // the block max and the integer quant sum do not depend on the order, so every block is bitwise the same
        if constexpr (fast) {
#pragma unroll
            for (int s = 0; s < HCM_HC; ++s) {
                const float4 xs = xs4[s];
                const float4 m  = mv4[s];
                const float xi[4] = { scale[s] * xs.x * m.x, scale[s] * xs.y * m.y, scale[s] * xs.z * m.z, scale[s] * xs.w * m.w };
                const int c0 = 4*tid;
                const int i0 = s*HCM_NE + c0;
                if (has_e && c0 / QK8_1 == g) {
                    const int   e0    = s*QK8_1 + c0 % QK8_1;
                    const float xr[4] = { xs.x, xs.y, xs.z, xs.w };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        xpost[e0 + j] = xr[j];
                        xown[e0 + j]  = xi[j];
                    }
                    *(float4 *) (a.xn + (int64_t) t*HCM_K + i0) = make_float4(xi[0], xi[1], xi[2], xi[3]);
                }
                float amax = fmaxf(fmaxf(fabsf(xi[0]), fabsf(xi[1])), fmaxf(fabsf(xi[2]), fabsf(xi[3])));
                amax = warp_reduce_max<QK8_1/4>(amax);
                const float d = amax / 127.0f;
                int8_t q[4];
                int    qsum = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q[j] = amax == 0.0f ? 0 : roundf(xi[j] / d);
                    qsum += (int) q[j];
                }
                qsum = warp_reduce_sum<QK8_1/4>(qsum);
                const float sum = d * qsum;
                *(char4 *) (xq[i0 / QK8_1].qs + c0 % QK8_1) = make_char4(q[0], q[1], q[2], q[3]);
                if (c0 % QK8_1 == 0) {
                    xq[i0 / QK8_1].ds = make_half2(d, sum);
                }
            }
        }
#pragma unroll
        for (int s = 0; s < HCM_HC && !fast; ++s) {
#pragma unroll
            for (int k = 0; k < NK; ++k) {
                const int col = tid + k*HCM_NT;
                const int i0  = s*HCM_NE + col;
                const float xi = scale[s] * xv[s][k] * mv[s][k];
                if (has_e && col / QK8_1 == g) {
                    xpost[s*QK8_1 + lane] = xv[s][k];
                    xown[s*QK8_1 + lane]  = xi;
                    a.xn[(int64_t) t*HCM_K + i0] = xi;
                }
                const float amax = hcm_amax<fast>(xi);
                float d;
                float sum;
                const int8_t q = hcm_q8_1_lane<fast>(xi, amax, d, sum);
                xq[i0 / QK8_1].qs[lane] = q;
                if (lane == 0) {
                    xq[i0 / QK8_1].ds = make_half2(d, sum);
                }
            }
        }
    }

    cp_async_wait_all();
    __syncthreads();

    for (int uu = warp; uu < nu; uu += HCM_NW) {
        const int r = u0 + uu;
        const block_q8_0 * wb = (const block_q8_0 *) (s_down + uu*HCM_UB);
        const int kqs = 2*(lane % 4);
        float res[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 * xq = (const block_q8_1 *) (s_tok + t*HCM_TOKB);
            float acc[HCM_DNW];
#pragma unroll
            for (int w = 0; w < HCM_DNW; ++w) {
                acc[w] = 0.0f;
#pragma unroll
                for (int kbx = (lane + w*WARP_SIZE)/4; kbx < HCM_NKB; kbx += HCM_DBPI) {
                    acc[w] += hcm_dot_q8_0(wb + kbx, xq + kbx, kqs);
                }
            }
            float v = acc[0];
#pragma unroll
            for (int w = 1; w < HCM_DNW; ++w) {
                v += acc[w];
            }
            res[t] = warp_reduce_sum<WARP_SIZE>(v);
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (r < HCM_NLO) {
                    a.part[(int64_t) t*n_rows + r] = res[t];
                } else {
                    a.inj[t*a.inj_s1 + (r - HCM_NLO)] = a.lo_scale * res[t] + a.lo_bias;
                }
            }
        }
    }

    cg::this_grid().sync();

    // written only after the grid barrier: x_out may alias the residual every block reads
    if (a.post_bo != nullptr && has_e) {
        for (int idx = tid; idx < T*HCM_HC*QK8_1; idx += HCM_NT) {
            const int t  = idx / (HCM_HC*QK8_1);
            const int sl = idx % (HCM_HC*QK8_1);
            const float * xpost = (const float *) (s_tok + t*HCM_TOKB + HCM_OFF_XP);
            a.x_out[(int64_t) t*HCM_K + (sl / QK8_1)*HCM_NE + g*QK8_1 + sl % QK8_1] = xpost[sl];
        }
    }
    if (!has_e) {
        return;
    }

#pragma unroll
    for (int it = 0; it < (T*HCM_NLO + HCM_NT - 1)/HCM_NT; ++it) {
        const int idx = it*HCM_NT + tid;
        if (idx < T*HCM_NLO) {
            const int t = idx / HCM_NLO;
            const int r = idx % HCM_NLO;
            block_q8_1 * loq = (block_q8_1 *) (s_tok + t*HCM_TOKB + HCM_OFF_LOQ);
            float v = __ldcg(a.part + (int64_t) t*n_rows + r);
            v = a.lo_scale * v + a.lo_bias;
            v = v / (1.0f + expf(-v));
            const float amax = hcm_amax<fast>(v);
            float d;
            float sum;
            const int8_t q = hcm_q8_1_lane<fast>(v, amax, d, sum);
            loq[r / QK8_1].qs[lane] = q;
            if (lane == 0) {
                loq[r / QK8_1].ds = make_half2(d, sum);
            }
        }
    }
    __syncthreads();

    {
        const int kb  = lane / 4;
        const int kqs = 2*(lane % 4);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 * loq = (const block_q8_1 *) (s_tok + t*HCM_TOKB + HCM_OFF_LOQ);
            float * gate = (float *) (s_tok + t*HCM_TOKB + HCM_OFF_GATE);
            float v[HCM_HC*QK8_1/HCM_NW];
#pragma unroll
            for (int j = 0; j < HCM_HC*QK8_1/HCM_NW; ++j) {
                const int rl = warp*(HCM_HC*QK8_1/HCM_NW) + j;
                const block_q8_0 * wr = (const block_q8_0 *) (s_up + rl*HCM_UPRB);
                float tmp = 0.0f;
                tmp += hcm_dot_q8_0(wr + kb, loq + kb, kqs);
                v[j] = tmp;
            }
#pragma unroll
            for (int j = 0; j < HCM_HC*QK8_1/HCM_NW; ++j) {
                v[j] = warp_reduce_sum<WARP_SIZE>(v[j]);
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < HCM_HC*QK8_1/HCM_NW; ++j) {
                    gate[warp*(HCM_HC*QK8_1/HCM_NW) + j] = v[j];
                }
            }
        }
    }
    __syncthreads();

    if (tid < T*QK8_1) {
        const int t  = tid / QK8_1;
        const int el = tid % QK8_1;
        const char  * tb   = s_tok + t*HCM_TOKB;
        const float * xown = (const float *) (tb + HCM_OFF_XOWN);
        const float * gate = (const float *) (tb + HCM_OFF_GATE);
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HCM_HC; ++s) {
            const float xv = xown[s*QK8_1 + el];
            const float wv = 1.0f / (1.0f + expf(-gate[s*QK8_1 + el]));
            sum += xv * wv;
        }
        const float xi = a.pre_scale * sum;
        const int i0 = g*QK8_1 + el;
        a.mixed[(int64_t) t*HCM_NE + i0] = xi;
    }
    __syncthreads();
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(CP_ASYNC_AVAILABLE)
}

template <int T>
static void * hcm_kernel(const bool fast) {
    return fast ? (void *) hc_mix_f32<T, true> : (void *) hc_mix_f32<T, false>;
}

// GGML_CUDA_HC_MIX_FAST=0: the original activation pass and q8_1 reductions (bitwise the same result)
static bool hcm_fast() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_HC_MIX_FAST");
        return e == nullptr || *e == '\0' || atoi(e) != 0;
    }();
    return on;
}

static void * hcm_kernel_t(const int T) {
    switch (T) {
        case 1: return hcm_kernel<1>(hcm_fast());
        case 2: return hcm_kernel<2>(hcm_fast());
        case 3: return hcm_kernel<3>(hcm_fast());
        case 4: return hcm_kernel<4>(hcm_fast());
        default: return nullptr;
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_hc_mix_enabled(const int device) {
    static const int env = [] {
        const char * e = getenv("GGML_CUDA_HC_MIX");
        return e == nullptr || *e == '\0' ? -1 : atoi(e);
    }();
    const int cc  = ggml_cuda_info().devices[device].cc;
    const int nsm = ggml_cuda_info().devices[device].nsm;
    if (env == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    // slower on Hopper / Blackwell (PDL already overlaps the separate kernels) and below 96 SMs
    return env > 0 || (cc < GGML_CUDA_CC_HOPPER && nsm >= 96);
}

bool ggml_cuda_hc_mix_plan(const int device, const int64_t n_embd, const int64_t hc, const int64_t n_lo, const int n_inj, const int T,
        ggml_cuda_hc_mix_args & a) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, n_embd, hc, n_lo, n_inj, T, a);
    return false;
#else
    const ggml_cuda_device_info::cuda_device_info & info = ggml_cuda_info().devices[device];
    if (n_embd != HCM_NE || hc != HCM_HC || n_lo != HCM_NLO || (n_inj != 0 && n_inj != HCM_HC) || T < 1 || T > GGML_CUDA_HC_MIX_MAX_T ||
            !GGML_CUDA_CC_IS_NVIDIA(info.cc) || info.cc < GGML_CUDA_CC_AMPERE || !info.supports_cooperative_launch ||
            info.physical_share_count > 1 || info.nsm < HCM_EU) {
        return false;
    }
    const int G       = info.nsm;
    const int n_units = HCM_NLO + n_inj;
    const int B       = G - HCM_EU;
    // balance staged bytes: the first HCM_EU blocks also hold an up slice
    int best_da = 0;
    int best_db = 0;
    size_t best = SIZE_MAX;
    for (int da = 0; da <= (n_units + HCM_EU - 1)/HCM_EU; ++da) {
        const int rest = n_units - HCM_EU*da;
        int db = 0;
        if (rest > 0) {
            if (B == 0) {
                continue;
            }
            db = (rest + B - 1)/B;
        }
        const size_t m = std::max((size_t) HCM_UPB + (size_t) da*HCM_UB, (size_t) db*HCM_UB);
        if (m < best) {
            best    = m;
            best_da = da;
            best_db = db;
        }
    }
    if (best == SIZE_MAX) {
        return false;
    }
    const size_t smem = hcm_align(best) + T*HCM_TOKB;
    if (smem + HCM_NW*HCM_HC*sizeof(float) + 1024 > info.smpbo) {
        return false;
    }
    // a cooperative launch needs one resident block per SM
    {
        static int fits[GGML_CUDA_MAX_DEVICES][GGML_CUDA_HC_MIX_MAX_T + 1] = {};
        int & f = fits[device][T];
        if (f == 0) {
            void * kernel = hcm_kernel_t(T);
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) info.smpbo - 1024));
            int nb = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, HCM_NT, smem));
            f = nb >= 1 ? 1 : -1;
            if (f < 0) {
                GGML_LOG_WARN("hc mix: %d tokens, %zu B shared: no block fits an SM, the mixer runs unfused\n", T, smem);
            }
        }
        if (f < 0) {
            return false;
        }
    }
    a.grid = G;
    a.da   = best_da;
    a.db   = best_db;
    a.smem = smem;
    return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

void ggml_cuda_hc_mix_launch(ggml_backend_cuda_context & ctx, ggml_cuda_hc_mix_args & a, const int T) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, a, T);
    GGML_ABORT("hc mix: not available");
#else
    void * kernel = hcm_kernel_t(T);
    GGML_ASSERT(kernel != nullptr);
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) T*(HCM_NLO + a.n_inj));
    a.part = part.get();
    void * kargs[] = { (void *) &a };
    CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, dim3(a.grid, 1, 1), dim3(HCM_NT, 1, 1), kargs, a.smem, ctx.stream()));
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// GGML_CUDA_HC_MIX_TOKENS: the most tokens fused (default 1, multi-token batches are slower fused)
static int hcm_max_tokens() {
    static const int max_t = [] {
        const char * e = getenv("GGML_CUDA_HC_MIX_TOKENS");
        return e == nullptr ? 1 : std::max(1, std::min(GGML_CUDA_HC_MIX_MAX_T, atoi(e)));
    }();
    return max_t;
}

static bool hcm_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_VIEW ||
        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

static bool hcm_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// the fused kernel applies no weight or input scale (ggml_mul_mat_ext)
static bool hcm_mm_ok(const ggml_tensor * mm, const int device) {
    const ggml_tensor * w = mm->src[0];
    return ggml_get_src_scale(mm, 0) == nullptr && ggml_get_src_scale(mm, 1) == nullptr && w != nullptr &&
        w->type == GGML_TYPE_Q8_0 && w->view_src == nullptr && w->buffer != nullptr &&
        w->buffer->buft == ggml_backend_cuda_buffer_type(device) &&
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && ggml_is_contiguous(w) && ggml_is_matrix(w) &&
        ((uintptr_t) w->data) % 16 == 0;
}

static int hcm_next(const ggml_cgraph * cgraph, int i) {
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        if (!hcm_is_view_or_noop(cgraph->nodes[j])) {
            return j;
        }
    }
    return -1;
}

static int hcm_index(const ggml_cgraph * cgraph, const ggml_tensor * t, int from, int to) {
    for (int j = from; j < to && j < cgraph->n_nodes; ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

struct hcm_post_fold {
    const ggml_tensor * post;
    const ggml_tensor * bo;
    const ggml_tensor * r;
    const ggml_tensor * pw;
    float post_in;
    float post_out;
};

// RMS_NORM -> MUL -> MUL_MAT(merged [hc_down | hc_inject]) -> SCALE -> SILU(hc_down rows) -> MUL_MAT(w_up) -> DSV4_HC_PRE(gated)
static int hcm_try_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, const hcm_post_fold * pf) {
    ggml_tensor * rn = cgraph->nodes[i];
    const ggml_tensor * x = rn->src[0];
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];
    if (rn->op != GGML_OP_RMS_NORM || x->type != GGML_TYPE_F32 || rn->type != GGML_TYPE_F32 || nt < 1 || nt > hcm_max_tokens() ||
            n_embd != HCM_NE || hc != HCM_HC || x->ne[3] != 1 || x->nb[0] != sizeof(float) || x->nb[1] != n_embd*sizeof(float) ||
            ((uintptr_t) x->data) % 16 != 0 || (x->nb[2] % 16) != 0 || !ggml_node_has_n_uses(cgraph, i, 1)) {
        return 0;
    }
    const int i_mul = hcm_next(cgraph, i);
    if (i_mul < 0) {
        return 0;
    }
    ggml_tensor * mul = cgraph->nodes[i_mul];
    const ggml_tensor * w_norm = mul->src[1];
    if (mul->op != GGML_OP_MUL || mul->src[0] != rn || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
            w_norm == nullptr || w_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_norm) || ggml_nelements(w_norm) != n_embd*hc ||
            w_norm->ne[0] != n_embd || (mul->flags & GGML_TENSOR_FLAG_OUTPUT) || ((uintptr_t) mul->data) % 16 != 0 ||
            ((uintptr_t) w_norm->data) % 16 != 0) {
        return 0;
    }
    const int i_down = hcm_next(cgraph, i_mul);
    if (i_down < 0) {
        return 0;
    }
    ggml_tensor * down = cgraph->nodes[i_down];
    const ggml_tensor * act = down->src[1];
    const ggml_tensor * w   = down->src[0];
    if (down->op != GGML_OP_MUL_MAT || down->type != GGML_TYPE_F32 || act == nullptr || act->data != mul->data ||
            (act != mul && act->view_src != mul) || !ggml_is_contiguous(act) || act->ne[0] != n_embd*hc || act->ne[1] != nt ||
            act->ne[2] != 1 || act->ne[3] != 1 || !hcm_mm_ok(down, cuda_ctx->device) || w->ne[0] != n_embd*hc || w->ne[1] <= hc ||
            !ggml_is_contiguous(down) || !ggml_node_has_n_uses(cgraph, i_down, 1)) {
        return 0;
    }
    const int64_t n_rows = w->ne[1];
    const int64_t n_lo   = n_rows - hc;
    const int i_sc = hcm_next(cgraph, i_down);
    if (i_sc < 0) {
        return 0;
    }
    ggml_tensor * sc = cgraph->nodes[i_sc];
    if (sc->op != GGML_OP_SCALE || sc->src[0] != down || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) ||
            (sc->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const int i_si = hcm_next(cgraph, i_sc);
    if (i_si < 0) {
        return 0;
    }
    ggml_tensor * si = cgraph->nodes[i_si];
    const ggml_tensor * lo = si->src[0];
    if (si->op != GGML_OP_UNARY || ggml_get_unary_op(si) != GGML_UNARY_OP_SILU || si->type != GGML_TYPE_F32 || lo == nullptr ||
            lo->op != GGML_OP_VIEW || lo->src[0] != sc || lo->view_offs != 0 || lo->ne[0] != n_lo || lo->ne[1] != nt ||
            lo->nb[1] != sc->nb[1] || !ggml_node_has_n_uses(cgraph, i_si, 1)) {
        return 0;
    }
    const int i_up = hcm_next(cgraph, i_si);
    if (i_up < 0) {
        return 0;
    }
    ggml_tensor * up = cgraph->nodes[i_up];
    const ggml_tensor * w_up = up->src[0];
    if (up->op != GGML_OP_MUL_MAT || up->src[1] != si || up->type != GGML_TYPE_F32 || !hcm_mm_ok(up, cuda_ctx->device) ||
            w_up->ne[0] != n_lo || w_up->ne[1] != n_embd*hc || !ggml_is_contiguous(up) || (up->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const int i_pre = hcm_next(cgraph, i_up);
    if (i_pre < 0) {
        return 0;
    }
    ggml_tensor * pre = cgraph->nodes[i_pre];
    const ggml_tensor * px = pre->src[0];
    const ggml_tensor * pg = pre->src[1];
    if (pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(pre, 1) == 0 || pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre) ||
            pre->ne[0] != n_embd || pre->ne[1] != nt || px->data != mul->data || !ggml_is_contiguous(px) || px->ne[0] != n_embd ||
            px->ne[1] != hc || px->ne[2] != nt || pg->data != up->data || !ggml_is_contiguous(pg) || pg->ne[0] != n_embd ||
            pg->ne[1] != hc || pg->ne[2] != nt || ((uintptr_t) pre->data) % 16 != 0) {
        return 0;
    }
    // the launch never writes the gate product, so the DSV4_HC_PRE must be its only reader
    {
        const int i_pg = pg == up ? -1 : hcm_index(cgraph, pg, i_up + 1, i_pre);
        if (ggml_node_get_use_count(cgraph, i_up) != 1 || (pg != up && (i_pg < 0 || pg->src[0] != up || ggml_node_get_use_count(cgraph, i_pg) != 1))) {
            return 0;
        }
    }
    // the launch writes only the inject rows of the SCALE output, so every other reader must go through those rows
    {
        const int n_use = ggml_node_get_use_count(cgraph, i_sc);
        const int i_lo  = hcm_index(cgraph, lo, i_sc + 1, i_si);
        if (i_lo < 0 || ggml_node_get_use_count(cgraph, i_lo) != 1) {
            return 0;
        }
        int n_inj_views = 0;
        for (int j = i_sc + 1; j < cgraph->n_nodes && 1 + n_inj_views < n_use; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (j == i_lo) {
                continue;
            }
            bool reads = false;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                reads = reads || t->src[s] == sc;
            }
            if (!reads) {
                continue;
            }
            const bool inj_view = t->op == GGML_OP_VIEW && t->src[0] == sc && t->view_offs == (size_t) n_lo*sizeof(float) &&
                ((t->ne[0] == hc && t->ne[1] == nt && t->nb[1] == sc->nb[1]) || (nt == 1 && ggml_nelements(t) == hc));
            if (!inj_view) {
                return 0;
            }
            n_inj_views++;
        }
        if (1 + n_inj_views != n_use || n_inj_views == 0) {
            return 0;
        }
    }
    // every block reads all inputs and writes a slice of the outputs
    if (hcm_overlap(mul, x) || hcm_overlap(pre, mul) || hcm_overlap(mul, w_norm) || hcm_overlap(pre, w_norm) ||
            hcm_overlap(sc, x) || hcm_overlap(sc, mul) || hcm_overlap(sc, pre) || hcm_overlap(sc, w_norm)) {
        return 0;
    }
    if (pf != nullptr) {
        const ggml_tensor * bo = pf->bo;
        const ggml_tensor * r  = pf->r;
        const ggml_tensor * pw = pf->pw;
        if (x != pf->post || bo->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || pw->type != GGML_TYPE_F32 ||
                bo->ne[0] != n_embd || bo->ne[1] != nt || bo->nb[0] != sizeof(float) || (bo->nb[1] % 16) != 0 || ((uintptr_t) bo->data) % 16 != 0 ||
                r->ne[0] != n_embd || r->ne[1] != hc || r->ne[2] != nt || r->nb[0] != sizeof(float) || (r->nb[1] % 16) != 0 || (r->nb[2] % 16) != 0 ||
                ((uintptr_t) r->data) % 16 != 0 || pw->ne[0] != hc || pw->ne[1] != nt || pw->nb[0] != sizeof(float) ||
                !ggml_is_contiguous(x) ||
                (hcm_overlap(x, r) && !(x->data == r->data && ggml_are_same_stride(x, r))) ||
                hcm_overlap(x, bo) || hcm_overlap(x, pw) || hcm_overlap(x, mul) || hcm_overlap(x, pre) || hcm_overlap(x, sc) ||
                hcm_overlap(mul, r) || hcm_overlap(mul, bo) || hcm_overlap(mul, pw) ||
                hcm_overlap(pre, r) || hcm_overlap(pre, bo) || hcm_overlap(pre, pw) ||
                hcm_overlap(sc, r) || hcm_overlap(sc, bo) || hcm_overlap(sc, pw)) {
            return 0;
        }
    }

    ggml_cuda_hc_mix_args a = {};
    if (!ggml_cuda_hc_mix_plan(cuda_ctx->device, n_embd, hc, n_lo, (int) hc, (int) nt, a)) {
        return 0;
    }
    a.x         = (const float *) x->data;
    a.sx1       = x->nb[1] / sizeof(float);
    a.sx2       = x->nb[2] / sizeof(float);
    a.w_norm    = (const float *) w_norm->data;
    a.eps       = ggml_get_op_params_f32(rn, 0);
    a.w_down    = (const char *) w->data;
    a.w_up      = (const char *) w_up->data;
    a.n_inj     = (int) hc;
    a.lo_scale  = ggml_get_op_params_f32(sc, 0);
    a.lo_bias   = ggml_get_op_params_f32(sc, 1);
    a.pre_scale = ggml_get_op_params_f32(pre, 0);
    a.xn        = (float *) mul->data;
    a.inj       = (float *) sc->data + n_lo;
    a.inj_s1    = sc->nb[1] / sizeof(float);
    a.mixed     = (float *) pre->data;
    if (pf != nullptr) {
        a.post_bo  = (const float *) pf->bo->data;
        a.sbo1     = pf->bo->nb[1] / sizeof(float);
        a.post_r   = (const float *) pf->r->data;
        a.sr1      = pf->r->nb[1] / sizeof(float);
        a.sr2      = pf->r->nb[2] / sizeof(float);
        a.post_w   = (const float *) pf->pw->data;
        a.spw1     = pf->pw->nb[1] / sizeof(float);
        a.post_in  = pf->post_in;
        a.post_out = pf->post_out;
        a.x_out    = (float *) x->data;
    }
    ggml_cuda_hc_mix_launch(*cuda_ctx, a, (int) nt);
    if (pf != nullptr) {
        static std::once_flag once_post;
        std::call_once(once_post, [&] {
            GGML_LOG_INFO("hc mix: the previous block's hc_post computed in the mixer launch (GGML_CUDA_HC_MIX_POST=0 off)\n");
        });
    }
    {
        static std::once_flag once;
        std::call_once(once, [&] {
            GGML_LOG_INFO("hc mix: hyper-connection mixer in one launch (%lld tokens, %d blocks, %zu B shared; GGML_CUDA_HC_MIX=0 off)\n",
                (long long) nt, a.grid, a.smem);
        });
    }
    return i_pre - i;
}

// SIGMOID -> SCALE -> DSV4_HC_POST feeding the next mixer: computed in the mixer launch (GGML_CUDA_HC_MIX_POST=0 off)
static int hcm_try_post_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool off = [] { const char * e = getenv("GGML_CUDA_HC_MIX_POST"); return e != nullptr && *e != '\0' && atoi(e) == 0; }();
    if (off) {
        return 0;
    }
    const ggml_tensor * sig = cgraph->nodes[i];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->type != GGML_TYPE_F32 || sig->src[0] == nullptr ||
            !ggml_node_has_n_uses(cgraph, i, 1)) {
        return 0;
    }
    const int i_so = hcm_next(cgraph, i);
    if (i_so < 0) {
        return 0;
    }
    const ggml_tensor * sc_out = cgraph->nodes[i_so];
    if (sc_out->op != GGML_OP_SCALE || sc_out->src[0] != sig || ggml_get_op_params_f32(sc_out, 1) != 0.0f || sc_out->type != GGML_TYPE_F32 ||
            !ggml_node_has_n_uses(cgraph, i_so, 1)) {
        return 0;
    }
    const int i_post = hcm_next(cgraph, i_so);
    if (i_post < 0) {
        return 0;
    }
    const ggml_tensor * post = cgraph->nodes[i_post];
    if (post->op != GGML_OP_DSV4_HC_POST || post->src[2] != sc_out || post->src[3] != nullptr || post->type != GGML_TYPE_F32 ||
            (post->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const int i_rn = hcm_next(cgraph, i_post);
    if (i_rn < 0 || cgraph->nodes[i_rn]->op != GGML_OP_RMS_NORM || cgraph->nodes[i_rn]->src[0] != post) {
        return 0;
    }
    hcm_post_fold pf;
    pf.post     = post;
    pf.bo       = post->src[0];
    pf.r        = post->src[1];
    pf.pw       = sig->src[0];
    pf.post_in  = 1.0f;
    pf.post_out = ggml_get_op_params_f32(sc_out, 0);
    const int n = hcm_try_mix(cuda_ctx, cgraph, i_rn, &pf);
    return n > 0 ? i_rn - i + n : 0;
}

int ggml_cuda_try_fuse_hc_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if ((node->op != GGML_OP_RMS_NORM && node->op != GGML_OP_UNARY) || !ggml_cuda_hc_mix_enabled(cuda_ctx->device) ||
            cuda_ctx->curr_stream_no != 0 || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    if (node->op == GGML_OP_RMS_NORM) {
        return hcm_try_mix(cuda_ctx, cgraph, i, nullptr);
    }
    return hcm_try_post_mix(cuda_ctx, cgraph, i);
}

// keep the launch inputs allocated until the DSV4_HC_PRE so no fused output is placed on them
void ggml_cuda_hc_mix_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_hc_mix_enabled(cuda_ctx->device)) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * rn = cgraph->nodes[i];
        if (rn->op != GGML_OP_RMS_NORM || rn->src[0]->type != GGML_TYPE_F32 || rn->src[0]->ne[0] != HCM_NE ||
                rn->src[0]->ne[1] != HCM_HC || rn->src[0]->ne[2] > hcm_max_tokens()) {
            continue;
        }
        const int i_mul = hcm_next(cgraph, i);
        if (i_mul < 0 || cgraph->nodes[i_mul]->op != GGML_OP_MUL || cgraph->nodes[i_mul]->src[0] != rn) {
            continue;
        }
        const ggml_tensor * mul = cgraph->nodes[i_mul];
        ggml_tensor * pre = nullptr;
        for (int j = i_mul + 1; j < cgraph->n_nodes && j <= i_mul + 16; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_DSV4_HC_PRE && t->src[0]->data == mul->data) {
                pre = t;
                break;
            }
        }
        if (pre == nullptr) {
            continue;
        }
        ggml_tensor * x = rn->src[0];
        params->add_alloc_dep(params->user_data, x, pre);
        if (x->op == GGML_OP_DSV4_HC_POST) {
            for (int k = 0; k < 2; ++k) {
                params->add_alloc_dep(params->user_data, x->src[k], pre);
            }
            const ggml_tensor * c = x->src[2];
            if (c != nullptr && c->op == GGML_OP_SCALE && c->src[0] != nullptr && c->src[0]->op == GGML_OP_UNARY && c->src[0]->src[0] != nullptr) {
                ggml_tensor * pw = c->src[0]->src[0];
                params->add_alloc_dep(params->user_data, pw->view_src != nullptr ? pw->view_src : pw, pre);
            }
        }
        i = i_mul;
    }
}
