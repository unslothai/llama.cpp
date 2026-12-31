// SPDX-License-Identifier: AGPL-3.0-only
#include "gemma4-fuse.cuh"

#include "convert.cuh"
#include "graph.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-arch.cuh"

#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <set>
#include <string>
#include <vector>

// Gemma 4 decode (one token) fusion, see gemma4-fuse.cuh.
//
// TAIL: after the attention output projection, RMS_NORM, MUL, ADD (post-norm and residual), then RMS_NORM, SCALE, MUL
// (router input) and two RMS_NORM, MUL (the FFN input norms) of the sum: five launches of one block per token. The fused
// launch is one block running the vector path of rms_norm_f32 for each of them; the three norms of the sum share one
// sum of squares, which is the same reduction over the same values.

// -1 unset, 0 off, 1 on
static int ggml_cuda_gemma4_env(const char * name) {
    const char * env = getenv(name);
    return env == nullptr ? -1 : (atoi(env) != 0 ? 1 : 0);
}

static bool ggml_cuda_gemma4_on(int mode, int device) {
    static const bool fusion_disabled = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_FUSION")) != 0;
    if (fusion_disabled || mode == 0) {
        return false;
    }
    if (mode == 1) {
        return true;
    }
    // compared bit for bit against the separate launches on these archs
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

static constexpr int64_t GEMMA4_TAIL_MULTI_MAX_ROWS = 16;

static bool ggml_cuda_gemma4_tail_on(int device) {
    static const int mode = ggml_cuda_gemma4_env("GGML_CUDA_FUSE_GEMMA4_TAIL");
    return ggml_cuda_gemma4_on(mode, device);
}

// GGML_CUDA_FUSE_GEMMA4_TAIL_MULTI: unset = on where measured (RDNA3.0 gfx110x, RDNA4 gfx120x) and the one-row tail is on,
// "0" = off, "1" = on wherever the tail fusion is not turned off
static bool ggml_cuda_gemma4_tail_multi_on(int device) {
    static const bool fusion_disabled =
        getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_FUSION")) != 0;
    static const int tail_mode = ggml_cuda_gemma4_env("GGML_CUDA_FUSE_GEMMA4_TAIL");
    static const int multi_mode = [] {
        const char * env = getenv("GGML_CUDA_FUSE_GEMMA4_TAIL_MULTI");
        if (env == nullptr || (env[0] != '0' && env[0] != '1') || env[1] != '\0') {
            return -1;
        }
        return env[0] - '0';
    }();
    if (fusion_disabled || tail_mode == 0 || multi_mode == 0) {
        return false;
    }
    if (multi_mode == 1) {
        return true;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    return (GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) && ggml_cuda_gemma4_tail_on(device);
}

// GGML_CUDA_GEMMA4_FUSE_CENSUS=1: log each fused group once per process (by its first node name)
static void ggml_cuda_gemma4_census(const char * what, const ggml_tensor * t) {
    static const bool census = ggml_cuda_gemma4_env("GGML_CUDA_GEMMA4_FUSE_CENSUS") == 1;
    if (!census) {
        return;
    }
    static std::set<std::string> seen;
    const std::string key = std::string(what) + " " + t->name;
    if (seen.insert(key).second) {
        GGML_LOG_INFO("gemma4 fuse: %s\n", key.c_str());
    }
}

static bool ggml_cuda_gemma4_aligned16(const void * p) {
    return ((uintptr_t) p) % 16 == 0;
}

// an F32 vector of n values, contiguous
static bool ggml_cuda_gemma4_is_vec(const ggml_tensor * t, int64_t n) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->ne[0] == n && ggml_nelements(t) == n && ggml_is_contiguous(t);
}

static bool ggml_cuda_gemma4_in(const ggml_tensor * t, ggml_tensor * const * nodes, int n) {
    for (int k = 0; k < n; ++k) {
        if (nodes[k] == t) {
            return true;
        }
    }
    return false;
}

static bool ggml_cuda_gemma4_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// the block size of the vector rms_norm_f32 launch (rms_norm_f32_dispatch) for ncols columns with one float4 per thread
static int ggml_cuda_gemma4_norm_block(int ncols) {
    const int n4 = ncols / 4;
    return n4 <= 32 ? 32 : n4 <= 128 ? 128 : n4 <= 256 ? 256 : n4 <= 512 ? 512 : n4 <= 1024 ? 1024 : 0;
}

// a norm weight: MUL(norm, w) with w one F32 row as wide as the norm
static const ggml_tensor * ggml_cuda_gemma4_norm_weight(const ggml_tensor * mul, const ggml_tensor * norm) {
    if (mul->op != GGML_OP_MUL || mul->src[0] != norm || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, norm)) {
        return nullptr;
    }
    const ggml_tensor * w = mul->src[1];
    return ggml_cuda_gemma4_is_vec(w, norm->ne[0]) ? w : nullptr;
}

// ---------------------------------------------------------------------------------------------------------------------
// TAIL
// ---------------------------------------------------------------------------------------------------------------------

// keeps v in a register as computed, so the compiler cannot contract the expression that made it into a later one
// (the separate launches read it from memory)
#if defined(GGML_USE_HIP)
#define GEMMA4_PIN(v) asm volatile("" : "+v"(v))
#else
#define GEMMA4_PIN(v) asm volatile("" : "+f"(v))
#endif

// one block per token (row = blockIdx.x), the vector path of rms_norm_f32 (one float4 per thread) for each part:
//   h  = rms(a)*w0 + r                     RMS_NORM, MUL, ADD
//   d0 = (rms(h)*scale_r) * s             RMS_NORM, SCALE, MUL
//   d1 = rms(h)*w1, d2 = rms(h)*w2        RMS_NORM, MUL (x2)
template <int block_size, bool multi_row = false>
static __global__ void gemma4_attn_tail_f32(
        const float * a, const float * w0, const float * r, float * h,
        const float * s, float * d0, const float * w1, float * d1, const float * w2, float * d2,
        const int ncols, const float eps0, const float epsr, const float scale_r, const float eps1, const float eps2) {
    ggml_cuda_pdl_lc();
    const int tid = threadIdx.x;
    if constexpr (multi_row) {
        const int64_t off = (int64_t) blockIdx.x * ncols;
        a  += off;
        r  += off;
        h  += off;
        d0 += off;
        d1 += off;
        d2 += off;
    }

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const int ncols4 = ncols / 4;
    const int i      = tid;

    float4 xs  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    if (i < ncols4) {
        xs = ((const float4 *) a)[i];
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps0);

    float4 hv  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp1 = 0.0f;
    if (i < ncols4) {
        float4 v = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = ((const float4 *) w0)[i];
        v.x *= m.x;
        v.y *= m.y;
        v.z *= m.z;
        v.w *= m.w;
        const float4 ad = ((const float4 *) r)[i];
        v.x += ad.x;
        v.y += ad.y;
        v.z += ad.z;
        v.w += ad.w;
        GEMMA4_PIN(v.x);
        GEMMA4_PIN(v.y);
        GEMMA4_PIN(v.z);
        GEMMA4_PIN(v.w);
        hv = v;
        tmp1 += hv.x*hv.x + hv.y*hv.y + hv.z*hv.z + hv.w*hv.w;
    }
    if constexpr (block_size > WARP_SIZE) {
        __syncthreads(); // s_sum is reused
    }
    // every read of a and r (and of their row in h, which may alias them) happened before this reduction's barrier
    tmp1 = block_reduce<block_reduce_method::SUM, block_size>(tmp1, s_sum);

    if (i < ncols4) {
        ((float4 *) h)[i] = hv;

        const float sr = rsqrtf(tmp1 / ncols + epsr);
        float4 v = make_float4(sr*hv.x, sr*hv.y, sr*hv.z, sr*hv.w);
        v.x *= scale_r;
        v.y *= scale_r;
        v.z *= scale_r;
        v.w *= scale_r;
        GEMMA4_PIN(v.x);
        GEMMA4_PIN(v.y);
        GEMMA4_PIN(v.z);
        GEMMA4_PIN(v.w);
        const float4 sv = ((const float4 *) s)[i];
        ((float4 *) d0)[i] = make_float4(v.x*sv.x, v.y*sv.y, v.z*sv.z, v.w*sv.w);

        const float s1 = rsqrtf(tmp1 / ncols + eps1);
        float4 v1 = make_float4(s1*hv.x, s1*hv.y, s1*hv.z, s1*hv.w);
        const float4 m1 = ((const float4 *) w1)[i];
        v1.x *= m1.x;
        v1.y *= m1.y;
        v1.z *= m1.z;
        v1.w *= m1.w;
        ((float4 *) d1)[i] = v1;

        const float s2 = rsqrtf(tmp1 / ncols + eps2);
        float4 v2 = make_float4(s2*hv.x, s2*hv.y, s2*hv.z, s2*hv.w);
        const float4 m2 = ((const float4 *) w2)[i];
        v2.x *= m2.x;
        v2.y *= m2.y;
        v2.z *= m2.z;
        v2.w *= m2.w;
        ((float4 *) d2)[i] = v2;
    }
}

static constexpr ggml_op ggml_cuda_gemma4_tail_ops[10] = {
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL,
    GGML_OP_RMS_NORM, GGML_OP_MUL,
    GGML_OP_RMS_NORM, GGML_OP_MUL,
};

// the operand of op that is not t
static const ggml_tensor * ggml_cuda_gemma4_other(const ggml_tensor * op, const ggml_tensor * t) {
    return op->src[0] == t ? op->src[1] : op->src[1] == t ? op->src[0] : nullptr;
}

// the attention tail at node i, as ggml_cuda_gemma4_tail_reorder leaves it; nullptr-free on success
struct ggml_cuda_gemma4_tail_match {
    const ggml_tensor * a, * w0, * r, * s, * w1, * w2;
    ggml_tensor * h, * d0, * d1, * d2;
};

static bool ggml_cuda_gemma4_tail_shape(ggml_tensor * const * n, ggml_cuda_gemma4_tail_match & m, int64_t max_rows) {
    for (int k = 0; k < 10; ++k) {
        if (n[k]->op != ggml_cuda_gemma4_tail_ops[k] || n[k]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    m.a  = n[0]->src[0];
    m.w0 = ggml_cuda_gemma4_norm_weight(n[1], n[0]);
    m.h  = n[2];
    m.r  = ggml_cuda_gemma4_other(n[2], n[1]);
    m.d0 = n[5];
    m.s  = ggml_cuda_gemma4_other(n[5], n[4]);
    m.d1 = n[7];
    m.w1 = ggml_cuda_gemma4_norm_weight(n[7], n[6]);
    m.d2 = n[9];
    m.w2 = ggml_cuda_gemma4_norm_weight(n[9], n[8]);
    if (m.w0 == nullptr || m.r == nullptr || m.s == nullptr || m.w1 == nullptr || m.w2 == nullptr ||
            n[3]->src[0] != m.h || n[4]->src[0] != n[3] || n[6]->src[0] != m.h || n[8]->src[0] != m.h) {
        return false;
    }
    const int64_t ncols = m.a->ne[0];
    const int64_t nrows = ggml_nrows(m.a);
    if (nrows < 1 || nrows > max_rows) {
        return false;
    }
    // every per-token tensor is nrows contiguous F32 rows of ncols
    for (const ggml_tensor * t : { m.a, m.r }) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != ncols || ggml_nrows(t) != nrows || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    for (int k = 0; k < 10; ++k) {
        if (n[k]->ne[0] != ncols || ggml_nrows(n[k]) != nrows || !ggml_is_contiguous(n[k])) {
            return false;
        }
    }
    if (!ggml_cuda_gemma4_is_vec(m.s, ncols) || ncols % 4 != 0 || ncols > 4*1024) {
        return false;
    }
    float scale_r, bias_r;
    memcpy(&scale_r, (const float *) n[4]->op_params + 0, sizeof(float));
    memcpy(&bias_r,  (const float *) n[4]->op_params + 1, sizeof(float));
    if (bias_r != 0.0f) {
        return false;
    }
    float eps;
    for (int k : { 0, 3, 6, 8 }) {
        memcpy(&eps, n[k]->op_params, sizeof(float));
        if (!(eps >= 0.0f)) {
            return false;
        }
    }
    return true;
}

static int ggml_cuda_try_fuse_gemma4_tail(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, bool multi_on) {
    if (i + 10 > cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    ggml_cuda_gemma4_tail_match m;
    if (!ggml_cuda_gemma4_tail_shape(n, m, multi_on ? GEMMA4_TAIL_MULTI_MAX_ROWS : 1)) {
        return 0;
    }
    const int64_t nrows = ggml_nrows(m.a);
    // the kernel reads every operand from memory, so none may be a node of the group
    for (const ggml_tensor * t : { m.a, m.w0, m.r, m.s, m.w1, m.w2 }) {
        if (ggml_cuda_gemma4_in(t, n, 10)) {
            return 0;
        }
    }
    const int outs[4] = { i + 2, i + 5, i + 7, i + 9 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 10, ggml_cuda_gemma4_tail_ops, outs, 4)) {
        return 0;
    }
    // vector path: 16-byte aligned rows (ncols % 4 == 0 keeps every row off = row*ncols 16-byte aligned)
    for (const ggml_tensor * t : { m.a, m.w0, m.r, m.s, m.w1, m.w2, (const ggml_tensor *) m.h, (const ggml_tensor *) m.d0,
                                   (const ggml_tensor *) m.d1, (const ggml_tensor *) m.d2 }) {
        if (!ggml_cuda_gemma4_aligned16(t->data)) {
            return 0;
        }
    }
    // each block reads only its own row of a and r before writing its own row of h, d0..d2:
    // exact aliasing with a or r is safe, partial overlap (cross-row for nrows > 1) is rejected,
    // and no output may overlap a weight or another output
    const ggml_tensor * outs_t[4] = { m.h, m.d0, m.d1, m.d2 };
    for (int x = 0; x < 4; ++x) {
        if (x == 0 || nrows > 1) {
            if ((ggml_cuda_gemma4_overlap(outs_t[x], m.a) && outs_t[x]->data != m.a->data) ||
                    (ggml_cuda_gemma4_overlap(outs_t[x], m.r) && outs_t[x]->data != m.r->data)) {
                return 0;
            }
        }
        for (const ggml_tensor * w : { m.w0, m.s, m.w1, m.w2 }) {
            if (ggml_cuda_gemma4_overlap(outs_t[x], w)) {
                return 0;
            }
        }
        for (int y = x + 1; y < 4; ++y) {
            if (ggml_cuda_gemma4_overlap(outs_t[x], outs_t[y])) {
                return 0;
            }
        }
    }
    const int ncols = (int) m.a->ne[0];
    const int bs    = ggml_cuda_gemma4_norm_block(ncols);
    float eps0, epsr, eps1, eps2, scale_r;
    memcpy(&eps0, n[0]->op_params, sizeof(float));
    memcpy(&epsr, n[3]->op_params, sizeof(float));
    memcpy(&eps1, n[6]->op_params, sizeof(float));
    memcpy(&eps2, n[8]->op_params, sizeof(float));
    memcpy(&scale_r, (const float *) n[4]->op_params + 0, sizeof(float));

    ggml_cuda_gemma4_census("tail", n[0]);
    if (multi_on) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("gemma4 fuse: multi-token attention tail active (GGML_CUDA_FUSE_GEMMA4_TAIL_MULTI=0 turns it off; nrows = %lld, ncols = %d, bs = %d)\n",
                          (long long) nrows, ncols, bs);
        }
    }

    const ggml_cuda_kernel_launch_params lp{ dim3((unsigned int) nrows, 1, 1), dim3(bs, 1, 1), bs > WARP_SIZE ? 32 * sizeof(float) : 0, cuda_ctx->stream() };
#define GEMMA4_TAIL_LAUNCH(BS)                                                                                         \
    do {                                                                                                               \
        auto kernel = nrows == 1 ? gemma4_attn_tail_f32<BS, false> : gemma4_attn_tail_f32<BS, true>;                   \
        ggml_cuda_kernel_launch(kernel, lp,                                                                            \
            (const float *) m.a->data, (const float *) m.w0->data, (const float *) m.r->data, (float *) m.h->data,     \
            (const float *) m.s->data, (float *) m.d0->data, (const float *) m.w1->data, (float *) m.d1->data,         \
            (const float *) m.w2->data, (float *) m.d2->data, ncols, eps0, epsr, scale_r, eps1, eps2);                 \
    } while (0)
    switch (bs) {
        case 32:   GEMMA4_TAIL_LAUNCH(32);   break;
        case 128:  GEMMA4_TAIL_LAUNCH(128);  break;
        case 256:  GEMMA4_TAIL_LAUNCH(256);  break;
        case 512:  GEMMA4_TAIL_LAUNCH(512);  break;
        case 1024: GEMMA4_TAIL_LAUNCH(1024); break;
        default:   GGML_ABORT("fatal error");
    }
#undef GEMMA4_TAIL_LAUNCH
    return 9;
}

// Moves the two FFN input norms (RMS_NORM of the attention output h, then MUL by a weight) right behind the router input
// (RMS_NORM, SCALE, MUL of h), so the tail reads RMS_NORM MUL ADD, RMS_NORM SCALE MUL, RMS_NORM MUL, RMS_NORM MUL.
// The moved nodes read only h and their weights.
static void ggml_cuda_gemma4_tail_reorder(ggml_cgraph * cgraph, int64_t max_rows, int max_span) {
    ggml_tensor ** nodes = cgraph->nodes;
    for (int a = 2; a + 4 < cgraph->n_nodes; ++a) {
        ggml_tensor * h = nodes[a];
        const int64_t h_rows = ggml_nrows(h);
        if (h->op != GGML_OP_ADD || nodes[a - 1]->op != GGML_OP_MUL || nodes[a - 2]->op != GGML_OP_RMS_NORM ||
                nodes[a + 1]->op != GGML_OP_RMS_NORM || nodes[a + 1]->src[0] != h || nodes[a + 2]->op != GGML_OP_SCALE ||
                nodes[a + 2]->src[0] != nodes[a + 1] || nodes[a + 3]->op != GGML_OP_MUL || nodes[a + 3]->src[0] != nodes[a + 2] ||
                h_rows < 1 || h_rows > max_rows) {
            continue;
        }
        // the next two RMS_NORM(h) -> MUL(norm, w) pairs within the span
        int found[2];
        int nf = 0;
        for (int j = a + 4; j + 1 < cgraph->n_nodes && j < a + max_span && nf < 2; ++j) {
            if (nodes[j]->op == GGML_OP_RMS_NORM && nodes[j]->src[0] == h && ggml_cuda_gemma4_norm_weight(nodes[j + 1], nodes[j]) &&
                    !(nodes[j + 1]->src[1]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                found[nf++] = j;
                ++j;
            }
        }
        if (nf != 2) {
            continue;
        }
        ggml_tensor * moved[4] = { nodes[found[0]], nodes[found[0] + 1], nodes[found[1]], nodes[found[1] + 1] };
        // shift the nodes in [a + 4, found[1] + 1] that are not moved behind the moved ones, keeping their order
        int k = found[1] + 1;
        for (int j = found[1] + 1; j >= a + 4; --j) {
            if (!ggml_cuda_gemma4_in(nodes[j], moved, 4)) {
                nodes[k--] = nodes[j];
            }
        }
        GGML_ASSERT(k == a + 7);
        for (int x = 0; x < 4; ++x) {
            nodes[a + 4 + x] = moved[x];
        }
        // only fuse when the shape matches as a whole; otherwise the order change is harmless (same nodes, valid order)
        a += 9;
    }
}

void ggml_cuda_gemma4_fuse_reorder(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    const bool multi_on = ggml_cuda_gemma4_tail_multi_on(cuda_ctx->device);
    if (multi_on || ggml_cuda_gemma4_tail_on(cuda_ctx->device)) {
        ggml_cuda_gemma4_tail_reorder(cgraph, multi_on ? GEMMA4_TAIL_MULTI_MAX_ROWS : 1, multi_on ? 64 : 48);
    }
}

int ggml_cuda_try_fuse_gemma4(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const bool multi_on = ggml_cuda_gemma4_tail_multi_on(cuda_ctx->device);
    if (multi_on || ggml_cuda_gemma4_tail_on(cuda_ctx->device)) {
        if (int n = ggml_cuda_try_fuse_gemma4_tail(cuda_ctx, cgraph, i, multi_on)) {
            return n;
        }
    }
    return 0;
}
