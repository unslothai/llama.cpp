// SPDX-License-Identifier: AGPL-3.0-only
// GGML_CUDA_HC_UPMIX=1 (default off, needs GGML_CUDA_HC_PROMPT_FUSE=1): prompts of Qwen4 on NVIDIA cards from sm_80 on. Three tiles with the same
// result: 1 = 128 x 128, 2 = 64 x 64 with two at a time per SM, 3 = 128 x 64 whose streams go to shared memory while the products run. The two kernels it replaces are the pipelined Q8_0 product of the gate projection (mmq-pipe.cuh), whose time is the
// writing of its result (4*n_embd floats per token), and dsv4_hc_pre_scaled_f32, half of whose time is the reading of it. Here the gates stay in the
// registers of the thread that sums over the streams, so that tensor is neither written nor read.
// Same bits as the two kernels: the products are those of mmq-pipe.cuh (compute_block), the read has the expressions of dsv4_hc_pre_scaled_f32.
#include "hc-upmix-pipe.cuh"

#ifndef GGML_USE_HIP
#include "common-arch.cuh"
#include "hc-upmix-tile.h"
#include "mmq-pipe.cuh"
#include "quantize.cuh"
#include "dsv4-hc.cuh"

#include <atomic>
#include <cstdlib>

// named: a kernel template takes no type of an unnamed namespace
namespace hc_upmix {

struct args {
    mmqp::args    p;        // the product: x = weights, y = q8_1_mmq rows of z; dst is not used
    const float * x;        // [n_embd, 4, nt]
    const float * w_norm;   // [n_embd] or [n_embd, 4]
    const float * inv_rms;  // [4, nt]
    float       * dst;      // [n_embd, nt]
    int           n_embd;
    int           w_norm_stride; // 0 or n_embd
    float         scale;
};

// rows: 4 streams x BM/4 values, one row of warps per 16 values
template <int BM, int BN, int WN> using upmix_cfg = mmqp::cfg<BM, BN, BM/(16*HC_UPMIX_STREAMS), WN, 2>;
typedef upmix_cfg<128, 128, 4> cfg_large; // 256 threads, 73.7 KB, one per SM
typedef upmix_cfg< 64,  64, 4> cfg_small; // 128 threads, 36.9 KB, two per SM
typedef upmix_cfg<128,  64, 4> cfg_ahead; // 256 threads, 55.3 KB + 32 KB of streams, one per SM

// bytes of the tile's part of x: 4 streams x BM/4 values per token
template <typename C> static constexpr int x_bytes = C::BN*C::BM*(int) sizeof(float);

// mmqp::load_stage with the rows of hc_upmix_weight_row
template <typename C>
static __device__ __forceinline__ void upmix_load_stage(const args & a, char * smem, const int s, const int kt, const int64_t i0, const int col0) {
    using namespace mmqp;
    const mmqp::args & p = a.p;
    char * sx = smem + s*C::STAGE;
    char * sy = sx + C::BM*XS;

    const int64_t row_bytes = (int64_t) (p.K/32)*XB;
    const int     a16       = (kt*4*XB) & ~15;
    constexpr int XCH = XS/16;
#pragma unroll
    for (int c0 = 0; c0 < C::BM*XCH; c0 += C::NT) {
        const int c = c0 + threadIdx.x;
        if (C::BM*XCH % C::NT == 0 || c < C::BM*XCH) {
            const int r  = c / XCH;
            const int ch = c - r*XCH;
            const int64_t left = row_bytes - (a16 + ch*16);
            cp_async_16(sx + r*XS + ch*16, p.x + hc_upmix_weight_row(r, i0, a.n_embd)*p.stride_row_x*XB + a16 + ch*16,
                left >= 16 ? 16 : (left > 0 ? (int) left : 0));
        }
    }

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

// the streams of the tile, [token][stream][value], tokens past ncols are not read
template <typename C>
static __device__ __forceinline__ void load_x(const args & a, char * sx, const int64_t i0, const int col0) {
    constexpr int NV = C::BM/HC_UPMIX_STREAMS, CH = NV/4; // values and 16-byte copies per token and stream
#pragma unroll
    for (int c0 = 0; c0 < C::BN*HC_UPMIX_STREAMS*CH; c0 += C::NT) {
        const int  c  = c0 + threadIdx.x;
        const int  j  = c / CH; // token*4 + stream
        const bool ok = col0 + j/HC_UPMIX_STREAMS < a.p.ncols;
        mmqp::cp_async_16(sx + c*16, ok ? a.x + ((int64_t) col0*HC_UPMIX_STREAMS + j)*a.n_embd + i0 + 4*(c - j*CH) : a.x, ok ? 16 : 0);
    }
}

// ahead: K is two stages, both are loaded at once and the streams behind them
template <typename C, bool ahead>
__launch_bounds__(C::NT, C::NT == 256 ? 1 : 2)
static __global__ void hc_upmix_q8_0_pipe(const args a) {
#if __CUDA_ARCH__ >= 800
    using namespace mmqp;
    extern __shared__ __align__(16) char smem[];
    static_assert(C::MT == HC_UPMIX_STREAMS, "a warp holds the four streams of 16 values");

    const mmqp::args & p = a.p;
    const int     ntn  = (p.ncols + C::BN - 1) / C::BN;
    const int     col0 = (int) (blockIdx.x % ntn)*C::BN; // token tiles fastest: the CTAs in flight share weight rows
    const int64_t i0   = (int64_t) (blockIdx.x / ntn)*(C::BM/HC_UPMIX_STREAMS);

    const int warp = threadIdx.x >> 5;
    const int wm   = warp / C::WN;
    const int wn0  = (warp % C::WN)*C::WTN;

    float acc[C::MT][C::NTL][4];
#pragma unroll
    for (int h = 0; h < C::MT; ++h) {
#pragma unroll
        for (int nt = 0; nt < C::NTL; ++nt) {
            acc[h][nt][0] = acc[h][nt][1] = acc[h][nt][2] = acc[h][nt][3] = 0.0f;
        }
    }

    const int nk = ahead ? 2 : p.K / BK;
    upmix_load_stage<C>(a, smem, 0, 0, i0, col0);
    cp_async_commit();
    if (ahead) {
        upmix_load_stage<C>(a, smem, 1, 1, i0, col0);
        cp_async_commit();
        load_x<C>(a, smem + C::SMEM, i0, col0);
        cp_async_commit();
    }
    for (int kt = 0; kt < nk; ++kt) {
        if (!ahead) {
            cp_async_wait<0>();
        } else if (kt == 0) {
            cp_async_wait<2>();
        } else {
            cp_async_wait<1>();
        }
        __syncthreads();
        if (!ahead && kt + 1 < nk) {
            upmix_load_stage<C>(a, smem, (kt + 1) % C::ST, kt + 1, i0, col0);
            cp_async_commit();
        }
        const char * sb = smem + (kt % C::ST)*C::STAGE;
        const char * sx = sb + ((kt*4*XB) & 15);
        const char * sy = sb + C::BM*XS;
        compute_block<C, 0>(sx, sy, wm*C::WTM, wn0, acc);
        compute_block<C, 1>(sx, sy, wm*C::WTM, wn0, acc);
        compute_block<C, 2>(sx, sy, wm*C::WTM, wn0, acc);
        compute_block<C, 3>(sx, sy, wm*C::WTM, wn0, acc);
    }

    if (ahead) {
        cp_async_wait<0>();
        __syncthreads();
    }
    const float * xs = (const float *) (smem + C::SMEM);

    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int nt = 0; nt < C::NTL; ++nt) {
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            const int     t = col0 + wn0 + nt*8 + hc_upmix_slot_token(lane, slot);
            const int64_t i = i0 + 16*wm + hc_upmix_slot_value(lane, slot);
            if (t >= p.ncols) {
                continue;
            }
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HC_UPMIX_STREAMS; ++h) {
                const float xv = ahead ? xs[((t - col0)*HC_UPMIX_STREAMS + h)*(C::BM/HC_UPMIX_STREAMS) + (int) (i - i0)] : a.x[((int64_t) t*HC_UPMIX_STREAMS + h)*a.n_embd + i];
                const float xn = (xv * a.inv_rms[t*HC_UPMIX_STREAMS + h]) * a.w_norm[h*a.w_norm_stride + i];
                s += xn * (1.0f / (1.0f + expf(-acc[h][nt][slot])));
            }
            a.dst[(int64_t) t*a.n_embd + i] = a.scale * s;
        }
    }
#else
    (void) a;
#endif
}

template <typename C, bool ahead>
static void upmix_launch(const args & a, const int id, cudaStream_t stream) {
    constexpr int smem = C::SMEM + (ahead ? x_bytes<C> : 0);
    static_assert(smem <= 99*1024, "shared memory");
    static std::atomic<bool> attr_set[GGML_CUDA_MAX_DEVICES] = {}; // two contexts may come here at once: setting it twice does no harm
    if (!attr_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(hc_upmix_q8_0_pipe<C, ahead>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[id] = true;
    }
    const int ntiles = (a.n_embd / (C::BM/HC_UPMIX_STREAMS)) * ((a.p.ncols + C::BN - 1) / C::BN);
    hc_upmix_q8_0_pipe<C, ahead><<<ntiles, C::NT, smem, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace hc_upmix

bool ggml_cuda_hc_upmix_pipe_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * x,
        const ggml_tensor * w_norm, const float * inv_rms, ggml_tensor * dst) {
    using namespace hc_upmix;
    static const int mode = getenv("GGML_CUDA_HC_UPMIX") != nullptr ? atoi(getenv("GGML_CUDA_HC_UPMIX")) : 0;
    if (mode <= 0) {
        return false;
    }
    const int     id     = ctx.device;
    const int     cc     = ggml_cuda_info().devices[id].cc;
    const int64_t n_embd = x->ne[0], nt = x->ne[2], K = w->ne[0];
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_info().devices[id].smpbo < 99*1024) {
        return false;
    }
    // 128 tokens: the smallest product of the pipelined kernel
    if (w->type != GGML_TYPE_Q8_0 || x->ne[1] != HC_UPMIX_STREAMS || nt < 128 || n_embd % (cfg_large::BM/HC_UPMIX_STREAMS) != 0 || K % 256 != 0 ||
            w->ne[1] != n_embd*HC_UPMIX_STREAMS || !ggml_is_contiguous(w) || z->type != GGML_TYPE_F32 || z->ne[0] != K || z->ne[1] != nt ||
            !ggml_is_contiguous(z) || (uintptr_t) w->data % 16 != 0 ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }

    // the int8 rows are written before the launch, so dst may lie in the memory of z
    ggml_cuda_pool_alloc<char> y(ctx.pool(), (size_t) nt*K*sizeof(block_q8_1_mmq)/QK8_1_MMQ);
    quantize_mmq_q8_1_cuda(z->data, z->type, nullptr, y.get(), w->type, K, z->nb[1]/sizeof(float), z->nb[2]/sizeof(float), z->nb[3]/sizeof(float), K,
        nt, 1, 1, ctx.stream());
    CUDA_CHECK(cudaGetLastError());

    hc_upmix::args a = {};
    a.p.x            = (const char *) w->data;
    a.p.y            = y.get();
    a.p.stride_row_x = w->nb[1]/sizeof(block_q8_0);
    a.p.nrows        = (int) w->ne[1];
    a.p.ncols        = (int) nt;
    a.p.ncols_y      = (int) nt;
    a.p.K            = (int) K;
    a.x              = (const float *) x->data;
    a.w_norm         = (const float *) w_norm->data;
    a.inv_rms        = inv_rms;
    a.dst            = (float *) dst->data;
    a.n_embd         = (int) n_embd;
    a.w_norm_stride  = w_norm->ne[1] == HC_UPMIX_STREAMS ? (int) n_embd : 0;
    a.scale          = ggml_get_op_params_f32(dst, 0);
    if (mode == 3 && K == 2*mmqp::BK) {
        upmix_launch<cfg_ahead, true>(a, id, ctx.stream());
    } else if (mode == 2) {
        upmix_launch<cfg_small, false>(a, id, ctx.stream());
    } else {
        upmix_launch<cfg_large, false>(a, id, ctx.stream());
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: gate projection and read of the prompt hyper-connections in one launch (GGML_CUDA_HC_UPMIX=%d)\n", __func__, mode);
    }
    return true;
}
#endif // GGML_USE_HIP
