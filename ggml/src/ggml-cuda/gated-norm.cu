// SPDX-License-Identifier: AGPL-3.0-only
#include "gated-norm.cuh"
#include "unary.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"

#include <climits>
#include <cstdlib>
#include <cstring>

// bit-identical to the one-block vector path of rms_norm_f32 (+ MUL) followed by UNARY + MUL
// do_q8_1: also write dst as q8_1 blocks in the order of its values to vy, same bits as quantize_q8_1 (ncols % 32 == 0)
template <bool silu, bool do_q8_1>
static __global__ void rms_norm_mul_gate_f32(const float * x, const float * w, const float * z, float * dst, const int ncols,
                                             const int nchannels, const int nsamples, const int64_t sx1, const int64_t sx2,
                                             const int64_t sx3, const int64_t sz1, const int64_t sz2, const int64_t sz3,
                                             const float eps, void * vy) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;
    const int n4    = ncols / 4;

    ggml_cuda_pdl_sync();
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xr = x + sample*sx3 + channel*sx2 + row*sx1;
            const float * zr = z + sample*sz3 + channel*sz2 + row*sz1;
            float *       dr = dst + ((int64_t) (sample*nchannels + channel)*nrows + row)*ncols;

            float4 xs  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float  tmp = 0.0f;
            if (tid < n4) {
                xs = ((const float4 *) xr)[tid];
                tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            }
            tmp = block_reduce<block_reduce_method::SUM, 32>(tmp, (float *) nullptr);
            const float scale = rsqrtf(tmp / ncols + eps);

            if (tid < n4) {
                float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
                const float4 m = ((const float4 *) w)[tid];
                r.x *= m.x;
                r.y *= m.y;
                r.z *= m.z;
                r.w *= m.w;
                const float * zc = zr + 4*tid;
                if constexpr (silu) {
                    r.x = ggml_cuda_op_silu_single(zc[0]) * r.x;
                    r.y = ggml_cuda_op_silu_single(zc[1]) * r.y;
                    r.z = ggml_cuda_op_silu_single(zc[2]) * r.z;
                    r.w = ggml_cuda_op_silu_single(zc[3]) * r.w;
                } else {
                    r.x = (1.0f / (1.0f + expf(-zc[0]))) * r.x;
                    r.y = (1.0f / (1.0f + expf(-zc[1]))) * r.y;
                    r.z = (1.0f / (1.0f + expf(-zc[2]))) * r.z;
                    r.w = (1.0f / (1.0f + expf(-zc[3]))) * r.w;
                }
                ((float4 *) dr)[tid] = r;
                xs = r;
            }
            if constexpr (do_q8_1) {
                // one q8_1 block = 8 float4 on 8 consecutive lanes; n4 % 8 == 0, so the lanes of a block agree on tid < n4
                float amax = tid < n4 ? fmaxf(fmaxf(fabsf(xs.x), fabsf(xs.y)), fmaxf(fabsf(xs.z), fabsf(xs.w))) : 0.0f;
                amax = warp_reduce_max<8>(amax);
                const float  d   = amax / 127.0f;
                const int8_t q0  = amax == 0.0f ? 0 : roundf(xs.x / d);
                const int8_t q1  = amax == 0.0f ? 0 : roundf(xs.y / d);
                const int8_t q2  = amax == 0.0f ? 0 : roundf(xs.z / d);
                const int8_t q3  = amax == 0.0f ? 0 : roundf(xs.w / d);
                const int    sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);
                if (tid < n4) {
                    block_q8_1 * b = (block_q8_1 *) vy + ((int64_t) (sample*nchannels + channel)*nrows + row)*(ncols/QK8_1) + tid/8;
                    char4 qv;
                    qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                    ((char4 *) b->qs)[tid % 8] = qv;
                    if (tid % 8 == 0) {
                        b->ds = make_half2(d, d * sum);
                    }
                }
            }
        }
    }
}

static bool rms_norm_mul_gate_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool rms_norm_mul_gate_alias_ok(const ggml_tensor * dst, const ggml_tensor * t) {
    return !rms_norm_mul_gate_overlap(dst, t) || (dst->data == t->data && ggml_are_same_shape(dst, t) && ggml_are_same_stride(dst, t));
}

int ggml_cuda_try_fuse_rms_norm_mul_gate(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = [] {
        const char * e = getenv("GGML_CUDA_DISABLE_GATED_NORM_FUSION");
        return e != nullptr && atoi(e) != 0;
    }();
    if (disabled || cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    int idx[4] = { i, -1, -1, -1 };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && n < 4 && j <= i + 8; ++j) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            idx[n++] = j;
        }
    }
    if (n < 4) {
        return 0;
    }
    const ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int     out    = idx[3];
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 4, ops, &out, 1)) {
        return 0;
    }
    const ggml_tensor * rn = cgraph->nodes[idx[0]];
    const ggml_tensor * mw = cgraph->nodes[idx[1]];
    const ggml_tensor * un = cgraph->nodes[idx[2]];
    ggml_tensor *       mg = cgraph->nodes[idx[3]];
    const ggml_unary_op uop = ggml_get_unary_op(un);
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * x = rn->src[0];
    const ggml_tensor * w = mw->src[0] == rn ? mw->src[1] : mw->src[1] == rn ? mw->src[0] : nullptr;
    const ggml_tensor * z = un->src[0];
    if (w == nullptr || w == rn || !((mg->src[0] == mw && mg->src[1] == un) || (mg->src[0] == un && mg->src[1] == mw))) {
        return 0;
    }
    // the kernel never writes rn / mw, so a gate reading them would see stale data
    for (const ggml_tensor * t = z; t != nullptr; t = t->view_src) {
        if (t == rn || t == mw) {
            return 0;
        }
    }
    const int64_t ncols = x->ne[0];
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 || rn->type != GGML_TYPE_F32 ||
        mw->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || mg->type != GGML_TYPE_F32) {
        return 0;
    }
    // only where the separate RMS_NORM + MUL takes that vector path, else the rounding differs
    if (ncols <= 0 || ncols % 4 != 0 || ncols / 4 > 32 || x->nb[0] != sizeof(float) || !ggml_cuda_is_aligned(x, 16) ||
        (uintptr_t) mw->data % 16 != 0 || w->ne[0] != ncols || ggml_nrows(w) != 1 || !ggml_cuda_is_aligned(w, 16) ||
        !ggml_are_same_shape(x, mw) || !ggml_are_same_shape(z, mg) || !ggml_are_same_shape(x, mg) || z->nb[0] != sizeof(float) ||
        !ggml_is_contiguous(mg) || x->ne[1] > INT_MAX || x->ne[2] > INT_MAX || x->ne[3] > INT_MAX) {
        return 0;
    }
    if (rms_norm_mul_gate_overlap(mg, w) || !rms_norm_mul_gate_alias_ok(mg, x) || !rms_norm_mul_gate_alias_ok(mg, z)) {
        return 0;
    }

    float eps;
    memcpy(&eps, rn->op_params, sizeof(float));

    const dim3 blocks(x->ne[1], MIN(x->ne[2], UINT16_MAX), MIN(x->ne[3], UINT16_MAX));
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(blocks, dim3(32), 0, ctx.stream());
    const float * x_d = (const float *) x->data;
    const float * w_d = (const float *) w->data;
    const float * z_d = (const float *) z->data;
    float *       d_d = (float *) mg->data;
    const int64_t sx1 = x->nb[1] / sizeof(float), sx2 = x->nb[2] / sizeof(float), sx3 = x->nb[3] / sizeof(float);
    const int64_t sz1 = z->nb[1] / sizeof(float), sz2 = z->nb[2] / sizeof(float), sz3 = z->nb[3] / sizeof(float);
    const bool silu = uop == GGML_UNARY_OP_SILU;
    void *     vy   = ncols % QK8_1 == 0 ? ggml_cuda_q8_1_once_put(ctx, mg) : nullptr;
    auto kernel = vy != nullptr ? (silu ? rms_norm_mul_gate_f32<true, true>  : rms_norm_mul_gate_f32<false, true>)
                                : (silu ? rms_norm_mul_gate_f32<true, false> : rms_norm_mul_gate_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, lp, x_d, w_d, z_d, d_d, (int) ncols, (int) x->ne[2], (int) x->ne[3],
                            sx1, sx2, sx3, sz1, sz2, sz3, eps, vy);
    return idx[3] - i;
}
