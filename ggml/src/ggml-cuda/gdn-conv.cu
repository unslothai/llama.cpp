// SPDX-License-Identifier: AGPL-3.0-only
#include "gdn-conv.cuh"
#include "graph.cuh"
#include "unary.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>

static constexpr int gdn_conv_max_t = 8;
static constexpr int gdn_conv_cols  = 128; // channels per block, one norm head

struct gdn_conv_args {
    const float * state; int64_t st0, st1, st2;  // state column j, channel c, sequence s
    const float * x;     int64_t sx0, sx1, sx2;  // new token t, channel c, sequence s
    const float * w;     int64_t sw1;
    float *       out;   int64_t so1, so2;       // SILU output: channel, token stride, sequence stride
    float *       cell;  int64_t cc0, cc1, cc2;  // state store: column, channel, sequence strides
    int           n_t;
    int           n_norm;
    int           c0[2];                         // first channel of each norm region
    int           nh[2];                         // heads of each norm region
    float *       nd[2];                         // SCALE outputs, [cols, nh, n_t, n_s] contiguous
    float         eps[2];
    float         scale[2];
};

// bit-identical to ssm_conv_f32 + SILU per channel and to the one-block vector path of rms_norm_f32 + SCALE per head
template <int d_conv>
static __global__ void __launch_bounds__(gdn_conv_cols) gdn_conv_l2_f32(const gdn_conv_args p) {
    constexpr int sc = d_conv - 1;
    constexpr int nx = sc + gdn_conv_max_t;
    ggml_cuda_pdl_lc();
    const int     tid = threadIdx.x;
    const int     s   = blockIdx.x;
    const int64_t c   = (int64_t) blockIdx.y*gdn_conv_cols + tid;

    __shared__ __align__(16) float sy[gdn_conv_max_t][gdn_conv_cols];

    float xv[nx];
    float w[d_conv];

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int j = 0; j < sc; ++j) {
        xv[j] = p.state[s*p.st2 + c*p.st1 + j*p.st0];
    }
#pragma unroll
    for (int t = 0; t < gdn_conv_max_t; ++t) {
        xv[sc + t] = t < p.n_t ? p.x[s*p.sx2 + c*p.sx1 + t*p.sx0] : 0.0f;
    }
    // all inputs of the channel are in registers: the cell may be the state row just read
#pragma unroll
    for (int q = 0; q < nx; ++q) {
        if (q >= p.n_t && q < p.n_t + sc) {
            p.cell[s*p.cc2 + c*p.cc1 + (q - p.n_t)*p.cc0] = xv[q];
        }
    }
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        w[j] = p.w[c*p.sw1 + j];
    }
    const float b = 0.0f;

#pragma unroll
    for (int t = 0; t < gdn_conv_max_t; ++t) {
        if (t >= p.n_t) {
            break;
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sumf += xv[t + j] * w[j];
        }
        sumf += b;
        const float y = ggml_cuda_op_silu_single(sumf);
        p.out[s*p.so2 + t*p.so1 + c] = y;
        sy[t][tid] = y;
    }

    const int c_blk = blockIdx.y*gdn_conv_cols;
    int r = -1;
    for (int k = 0; k < p.n_norm; ++k) {
        if (c_blk >= p.c0[k] && c_blk < p.c0[k] + p.nh[k]*gdn_conv_cols) {
            r = k;
        }
    }
    if (r < 0) {
        return;
    }
    const int h = (c_blk - p.c0[r]) / gdn_conv_cols;
    __syncthreads();
    const int warp = tid / 32;
    const int lane = tid % 32;
    for (int t = warp; t < p.n_t; t += gdn_conv_cols / 32) {
        const float4 xs = ((const float4 *) sy[t])[lane];
        float tmp = 0.0f;
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        tmp = block_reduce<block_reduce_method::SUM, 32>(tmp, (float *) nullptr);
        const float scale = rsqrtf(tmp / gdn_conv_cols + p.eps[r]);
        float4 o = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        o.x *= p.scale[r];
        o.y *= p.scale[r];
        o.z *= p.scale[r];
        o.w *= p.scale[r];
        ((float4 *) (p.nd[r] + (((int64_t) s*p.n_t + t)*p.nh[r] + h)*gdn_conv_cols))[lane] = o;
    }
}

struct gdn_conv_match {
    const ggml_tensor * concat;
    const ggml_tensor * cpy;
    const ggml_tensor * conv;
    const ggml_tensor * silu;
    const ggml_tensor * norm[2];
    const ggml_tensor * scale[2];
    int n_norm;
    int i_silu;
    int i_last;
};

static bool gdn_conv_disabled() {
    static const bool disabled = [] {
        const char * e = getenv("GGML_CUDA_DISABLE_GDN_CONV_FUSION");
        return e != nullptr && atoi(e) != 0;
    }();
    return disabled;
}

static int32_t gdn_conv_uses(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos) || cgraph->visited_hash_set.keys[pos] != t) {
        return -1;
    }
    return cgraph->use_counts[pos];
}

// batch-independent checks only: graph_optimize uses this too
static bool gdn_conv_find(const ggml_cgraph * cgraph, int i, gdn_conv_match & m) {
    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || !ggml_is_contiguous(cc) ||
        (cc->flags & GGML_TENSOR_FLAG_OUTPUT) || gdn_conv_uses(cgraph, cc) != 2) {
        return false;
    }
    m        = {};
    m.concat = cc;
    int stage = 0;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 32; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (stage == 0) {
            if (n->op != GGML_OP_CPY || n->src[0]->view_src != cc || gdn_conv_uses(cgraph, n->src[0]) != 1 || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return false;
            }
            m.cpy = n;
            stage = 1;
        } else if (stage == 1) {
            if (n->op != GGML_OP_SSM_CONV || n->src[0] != cc || n->type != GGML_TYPE_F32 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                gdn_conv_uses(cgraph, n) != 1) {
                return false;
            }
            m.conv = n;
            stage = 2;
        } else if (stage == 2) {
            if (n->op != GGML_OP_UNARY || ggml_get_unary_op(n) != GGML_UNARY_OP_SILU || n->src[0] != m.conv ||
                !ggml_are_same_shape(n, m.conv) || !ggml_is_contiguous(n)) {
                return false;
            }
            m.silu   = n;
            m.i_silu = j;
            m.i_last = j;
            stage = 3;
        } else if (stage == 3 && m.n_norm < 2 && n->op == GGML_OP_RMS_NORM && n->src[0]->view_src == m.silu &&
                   !(n->flags & GGML_TENSOR_FLAG_OUTPUT) && gdn_conv_uses(cgraph, n) == 1) {
            m.norm[m.n_norm] = n;
            stage = 4;
        } else if (stage == 4 && n->op == GGML_OP_SCALE && n->src[0] == m.norm[m.n_norm]) {
            m.scale[m.n_norm++] = n;
            m.i_last = j;
            stage = 3;
        } else {
            break;
        }
    }
    if (stage == 4) {
        m.norm[m.n_norm] = nullptr;
        return true;
    }
    return stage == 3;
}

int ggml_cuda_try_fuse_gdn_conv(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    // the skipped nodes must all run on this stream
    if (gdn_conv_disabled() || cgraph->nodes[i]->op != GGML_OP_CONCAT || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    gdn_conv_match m;
    if (!gdn_conv_find(cgraph, i, m)) {
        return 0;
    }
    const ggml_tensor * cc    = m.concat;
    const ggml_tensor * state = cc->src[0];
    const ggml_tensor * xT    = cc->src[1];
    const ggml_tensor * w     = m.conv->src[1];
    const ggml_tensor * tail  = m.cpy->src[0];
    const ggml_tensor * cell  = m.cpy->src[1];

    const int64_t d_conv = w->ne[0];
    const int64_t sc     = d_conv - 1;
    const int64_t C      = cc->ne[1];
    const int64_t S      = cc->ne[2];
    const int64_t T      = cc->ne[0] - sc;
    if ((d_conv != 3 && d_conv != 4) || T < 1 || T > gdn_conv_max_t || C % gdn_conv_cols != 0 || cc->ne[3] != 1 || S > 65535 ||
        state->type != GGML_TYPE_F32 || xT->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
        w->ne[1] != C || state->ne[0] != sc || state->ne[1] != C || state->ne[2] != S || xT->ne[0] != T || xT->ne[1] != C ||
        xT->ne[2] != S || m.conv->ne[0] != C || m.conv->ne[1] != T || m.conv->ne[2] != S) {
        return 0;
    }
    // the cell has the tail's shape or is one row of sc * C per sequence
    if (tail->type != GGML_TYPE_F32 || cell->type != GGML_TYPE_F32 || tail->ne[0] != sc || tail->ne[1] != C || tail->ne[2] != S ||
        tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || (size_t) ((const char *) tail->data - (const char *) cc->data) != T*sizeof(float) ||
        cell->nb[0] != sizeof(float)) {
        return 0;
    }
    int64_t cc0, cc1, cc2;
    if (ggml_are_same_shape(tail, cell)) {
        cc0 = 1;
        cc1 = cell->nb[1] / sizeof(float);
        cc2 = cell->nb[2] / sizeof(float);
    } else if (cell->ne[0] == sc*C && cell->ne[1] == S && cell->ne[2] == 1 && cell->ne[3] == 1) {
        cc0 = 1;
        cc1 = sc;
        cc2 = cell->nb[1] / sizeof(float);
    } else {
        return 0;
    }

    gdn_conv_args p = {};
    p.state = (const float *) state->data;
    p.st0 = state->nb[0] / sizeof(float); p.st1 = state->nb[1] / sizeof(float); p.st2 = state->nb[2] / sizeof(float);
    p.x = (const float *) xT->data;
    p.sx0 = xT->nb[0] / sizeof(float); p.sx1 = xT->nb[1] / sizeof(float); p.sx2 = xT->nb[2] / sizeof(float);
    p.w = (const float *) w->data;
    p.sw1 = w->nb[1] / sizeof(float);
    p.out = (float *) m.silu->data;
    p.so1 = m.silu->nb[1] / sizeof(float); p.so2 = m.silu->nb[2] / sizeof(float);
    p.cell = (float *) cell->data;
    p.cc0 = cc0; p.cc1 = cc1; p.cc2 = cc2;
    p.n_t = (int) T;
    if (state->nb[0] % sizeof(float) || state->nb[1] % sizeof(float) || state->nb[2] % sizeof(float) || xT->nb[0] % sizeof(float) ||
        xT->nb[1] % sizeof(float) || xT->nb[2] % sizeof(float)) {
        return 0;
    }

    // reading the cell being written is only safe element for element at the same address
    const auto overlap = [](const char * a0, size_t na, const char * b0, size_t nb) { return a0 < b0 + nb && b0 < a0 + na; };
    if (overlap((const char *) state->data, ggml_nbytes(state), (const char *) cell->data, ggml_nbytes(cell)) &&
        (S != 1 || state->data != cell->data || p.st0 != cc0 || p.st1 != cc1)) {
        return 0;
    }

    int n_norm = 0;
    int i_last = m.i_last;
    for (int k = 0; k < m.n_norm; ++k) {
        const ggml_tensor * rn = m.norm[k];
        const ggml_tensor * sn = m.scale[k];
        const ggml_tensor * v  = rn->src[0];
        const size_t offs = (const char *) v->data - (const char *) m.silu->data;
        float eps, scale, bias;
        memcpy(&eps, rn->op_params, sizeof(float));
        memcpy(&scale, (const float *) sn->op_params + 0, sizeof(float));
        memcpy(&bias,  (const float *) sn->op_params + 1, sizeof(float));
        const bool ok = rn->type == GGML_TYPE_F32 && sn->type == GGML_TYPE_F32 && bias == 0.0f && v->ne[0] == gdn_conv_cols &&
            v->nb[0] == sizeof(float) && v->nb[1] == gdn_conv_cols*sizeof(float) && v->nb[2] == m.silu->nb[1] && v->ne[2] == T &&
            (v->ne[3] == S && (S == 1 || v->nb[3] == m.silu->nb[2])) && offs % (gdn_conv_cols*sizeof(float)) == 0 &&
            offs / sizeof(float) + v->ne[1]*gdn_conv_cols <= (size_t) C && ggml_is_contiguous(sn) && ggml_are_same_shape(sn, v) &&
            ggml_cuda_is_aligned(v, 16) && (uintptr_t) sn->data % 16 == 0;
        if (!ok) {
            break;
        }
        p.c0[n_norm]    = (int) (offs / sizeof(float));
        p.nh[n_norm]    = (int) v->ne[1];
        p.nd[n_norm]    = (float *) sn->data;
        p.eps[n_norm]   = eps;
        p.scale[n_norm] = scale;
        n_norm++;
        i_last = std::max(i_last, (int) (std::find(cgraph->nodes + i, cgraph->nodes + cgraph->n_nodes, sn) - cgraph->nodes));
    }
    if (n_norm == 2 && p.c0[0] < p.c0[1] + p.nh[1]*gdn_conv_cols && p.c0[1] < p.c0[0] + p.nh[0]*gdn_conv_cols) {
        return 0;
    }
    p.n_norm = n_norm;
    if (n_norm < m.n_norm) {
        i_last = n_norm == 0 ? m.i_silu : (int) (std::find(cgraph->nodes + i, cgraph->nodes + cgraph->n_nodes, m.scale[n_norm - 1]) - cgraph->nodes);
    }

    const dim3 blocks((unsigned) S, (unsigned) (C / gdn_conv_cols), 1);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(blocks, dim3(gdn_conv_cols), 0, ctx.stream());
    if (d_conv == 4) {
        ggml_cuda_kernel_launch(gdn_conv_l2_f32<4>, lp, p);
    } else {
        ggml_cuda_kernel_launch(gdn_conv_l2_f32<3>, lp, p);
    }
    return i_last - i;
}

void ggml_cuda_gdn_conv_add_alloc_deps(const ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (gdn_conv_disabled()) {
        return;
    }
    // GGML_CUDA_GDN_CONV_DEPS_ALL_T=1 keeps the inputs of every match allocated, also of the prefill ubatches the kernel refuses
    static const bool deps_all_t = [] {
        const char * e = getenv("GGML_CUDA_GDN_CONV_DEPS_ALL_T");
        return e != nullptr && atoi(e) != 0;
    }();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        gdn_conv_match m;
        if (cgraph->nodes[i]->op != GGML_OP_CONCAT || !gdn_conv_find(cgraph, i, m)) {
            continue;
        }
        // the kernel takes at most gdn_conv_max_t new tokens (ggml_cuda_try_fuse_gdn_conv): a longer ubatch never fuses,
        // so keeping its state, xT and weights alive to the norm tail only grows the compute buffer
        const int64_t T = m.concat->ne[0] - (m.conv->src[1]->ne[0] - 1);
        if (!deps_all_t && T > gdn_conv_max_t) {
            continue;
        }
        ggml_tensor * last = cgraph->nodes[m.i_last];
        // the weights too: under op offload they are allocator-owned copies
        for (ggml_tensor * src : { m.concat->src[0], m.concat->src[1], m.conv->src[1] }) {
            params->add_alloc_dep(params->user_data, src->view_src ? src->view_src : src, last);
        }
    }
}
