// SPDX-License-Identifier: AGPL-3.0-only
#include "gdp-step.cuh"

#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "internal-ops.cuh"
#include "norm.cuh"
#include "unary.cuh"

#include <algorithm>
#include <initializer_list>
#include <vector>

static constexpr int GDP_MAX_UPDATES = 256; // tokens times updates per token. The joined kernels keep more tensors at the same time: in a prompt batch a larger compute buffer for little time
static constexpr int GDP_LANES = 32; // a row of up to 128 values, four per thread, as rms_norm_f32<float, 32, 1, true> takes it

static bool gdp_inputs_enabled() {
    static const bool enabled = [] { const char * env = getenv("GGML_CUDA_GDP_INPUTS"); return env != nullptr && atoi(env) != 0; }();
    return enabled;
}

static bool gdp_output_enabled() {
    static const bool enabled = [] { const char * env = getenv("GGML_CUDA_GDP_OUTPUT"); return env != nullptr && atoi(env) != 0; }();
    return enabled;
}

static bool gdp_concat_enabled() {
    static const bool enabled = [] { const char * env = getenv("GGML_CUDA_GDP_CONCAT"); return env != nullptr && atoi(env) != 0; }();
    return enabled;
}

// Radeon, one token: today's MUL_MAT + ADD (ssm_alpha and its bias) is one mul_mat_vec_q launch. The product without the ADD takes the kernel of
// GGML_HIP_MMVQ_WIDE, which adds in another order, so the ADD stays at its product and the joined kernel reads the sum.
static bool gdp_bias_apart(const ggml_tensor * alpha) {
#if defined(GGML_USE_HIP)
    return alpha->ne[1] == 1;
#else
    GGML_UNUSED(alpha);
    return false;
#endif // defined(GGML_USE_HIP)
}

struct gdp_inputs_args {
    const float * q, * k, * v, * alpha, * dt, * a, * beta; // sources, dt is null if alpha has it already
    float * dq, * dk, * dv, * dg, * db;                    // results: [D, H, R, T], gate and beta [H, R, T]
    int64_t q1, q2, k1, k2, k3, v1, v2, v3;                // strides in floats: head, step and token of k and v, head and token of q
    int64_t alpha1, beta1;                                 // token strides
    int     D, V, H, R;
    float   eps, qk_scale;
};

// one block per head, token and row: row 0 is q (its first R - 1 steps are zero) with the gate (its last R - 1 steps are zero),
// row 1 + r is step r of k with v and beta
static __global__ void __launch_bounds__(GDP_LANES, 1) gdp_inputs_f32(const gdp_inputs_args p) {
    ggml_cuda_pdl_lc();
    const int     h    = blockIdx.x;
    const int     row  = blockIdx.y;
    const int64_t t    = blockIdx.z;
    const int     lane = threadIdx.x;
    const int     n4   = p.D/4;
    const bool    is_q = row == 0;
    const int     r    = is_q ? p.R - 1 : row - 1;

    ggml_cuda_pdl_sync();

    const float * x = is_q ? p.q + t*p.q2 + h*p.q1 : p.k + t*p.k3 + r*p.k2 + h*p.k1;

    // the expressions and the reduction of rms_norm_f32
    float4 xs  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    if (lane < n4) {
        xs = rms_norm_load4(x, lane);
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = warp_reduce_sum<GDP_LANES>(tmp);
    const float scale = rsqrtf(tmp / p.D + p.eps);

    const int64_t step = t*p.R + r;
    if (lane < n4) {
        float4 y = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        y.x *= p.qk_scale;
        y.y *= p.qk_scale;
        y.z *= p.qk_scale;
        y.w *= p.qk_scale;
        ((float4 *) ((is_q ? p.dq : p.dk) + (step*p.H + h)*p.D))[lane] = y;
    }

    if (is_q) {
        for (int s = 0; s < p.R - 1; ++s) {
            if (lane < n4) {
                ((float4 *) (p.dq + ((t*p.R + s)*p.H + h)*p.D))[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (lane == 0) {
                p.dg[(t*p.R + s + 1)*p.H + h] = 0.0f;
            }
        }
        if (lane == 0) {
            // as the separate ADD, SOFTPLUS and MUL
            const float s  = p.dt != nullptr ? p.alpha[t*p.alpha1 + h] + p.dt[h] : p.alpha[t*p.alpha1 + h];
            const float sp = (s > 20.0f) ? s : log1pf(expf(s));
            p.dg[t*p.R*p.H + h] = sp * p.a[h];
        }
        return;
    }

    if (lane < n4) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (4*lane < p.V) {
            v = rms_norm_load4(p.v + t*p.v3 + r*p.v2 + h*p.v1, lane);
        }
        ((float4 *) (p.dv + (step*p.H + h)*p.D))[lane] = v;
    }
    if (lane == 0) {
        p.db[step*p.H + h] = 1.0f / (1.0f + expf(-p.beta[t*p.beta1 + r*p.H + h]));
    }
}

struct gdp_output_args {
    const float * x, * gate, * w;
    float       * dst;
    block_q8_1  * q8;       // null: no q8_1 rows
    int64_t       x1, x2;   // strides of x in floats: head, token
    int           V, H;
    float         eps;
};

// one block per head and token
static __global__ void __launch_bounds__(GDP_LANES, 1) gdp_output_f32(const gdp_output_args p) {
    ggml_cuda_pdl_lc();
    const int     h    = blockIdx.x;
    const int64_t t    = blockIdx.y;
    const int     lane = threadIdx.x;
    const int     n4   = p.V/4;
    const bool    used = lane < n4;

    ggml_cuda_pdl_sync();

    const int64_t row = (t*p.H + h)*p.V;

    float4 xs  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    if (used) {
        const float4 xv = rms_norm_load4(p.x + t*p.x2 + h*p.x1, lane);
        const float4 gv = rms_norm_load4(p.gate + row, lane);
        xs = make_float4(ggml_cuda_op_silu_single(gv.x)*xv.x, ggml_cuda_op_silu_single(gv.y)*xv.y,
                         ggml_cuda_op_silu_single(gv.z)*xv.z, ggml_cuda_op_silu_single(gv.w)*xv.w);
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = warp_reduce_sum<GDP_LANES>(tmp);
    const float scale = rsqrtf(tmp / p.V + p.eps);

    float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (used) {
        const float4 wv = rms_norm_load4(p.w + h*p.V, lane);
        y = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        y.x *= wv.x;
        y.y *= wv.y;
        y.z *= wv.z;
        y.w *= wv.w;
        ((float4 *) (p.dst + row))[lane] = y;
    }

    if (p.q8 != nullptr) {
        norm_store_q8_1(y, used, lane, p.q8 + row/QK8_1);
    }
}

static ggml_tensor * gdp_base(ggml_tensor * t) {
    while (t != nullptr && t->op == GGML_OP_RESHAPE) {
        t = t->src[0];
    }
    return t;
}

static bool gdp_is(const ggml_tensor * t, const ggml_op op) {
    return t != nullptr && t->op == op && t->type == GGML_TYPE_F32;
}

// the nodes that make the inputs of a delta net, by the model's code (build_gdp in src/models/nemochonk.cpp)
struct gdp_inputs_nodes {
    ggml_tensor * qn, * qs, * qp, * kn, * ks, * vp, * add, * sp, * mul, * gr, * gp, * sg;
};

static bool gdp_find_inputs(const ggml_tensor * gdn, gdp_inputs_nodes & m) {
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[2]->type != GGML_TYPE_F32) {
        return false;
    }
    m.qp = gdp_base(gdn->src[0]);
    m.ks = gdp_base(gdn->src[1]);
    m.vp = gdp_base(gdn->src[2]);
    m.gp = gdp_base(gdn->src[3]);
    m.sg = gdp_base(gdn->src[4]);
    if (!gdp_is(m.qp, GGML_OP_PAD) || !gdp_is(m.ks, GGML_OP_SCALE) || !gdp_is(m.vp, GGML_OP_PAD) || !gdp_is(m.gp, GGML_OP_PAD) ||
            !gdp_is(m.sg, GGML_OP_UNARY) || ggml_get_unary_op(m.sg) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    m.qs  = m.qp->src[0];
    m.kn  = m.ks->src[0];
    m.gr  = m.gp->src[0];
    m.mul = gdp_base(m.gr);
    if (!gdp_is(m.qs, GGML_OP_SCALE) || !gdp_is(m.kn, GGML_OP_RMS_NORM) || m.gr->op != GGML_OP_RESHAPE || m.gr->src[0] != m.mul || !gdp_is(m.mul, GGML_OP_MUL)) {
        return false;
    }
    m.qn = m.qs->src[0];
    m.sp = m.mul->src[0];
    if (!gdp_is(m.qn, GGML_OP_RMS_NORM) || !gdp_is(m.sp, GGML_OP_UNARY) || ggml_get_unary_op(m.sp) != GGML_UNARY_OP_SOFTPLUS) {
        return false;
    }
    m.add = m.sp->src[0];
    return gdp_is(m.add, GGML_OP_ADD);
}

// CONT(view of the delta net) -> MUL(., SILU(gate)) -> RMS_NORM -> MUL(., weight), dst is the last MUL
struct gdp_output_nodes {
    ggml_tensor * cont, * silu, * mul, * r0, * norm, * r1, * dst;
};

static bool gdp_find_output(ggml_tensor * dst, gdp_output_nodes & m) {
    if (!gdp_is(dst, GGML_OP_MUL) || dst->src[0]->op != GGML_OP_RESHAPE) {
        return false;
    }
    m.dst  = dst;
    m.r1   = dst->src[0];
    m.norm = m.r1->src[0];
    if (!gdp_is(m.norm, GGML_OP_RMS_NORM) || m.norm->src[0]->op != GGML_OP_RESHAPE) {
        return false;
    }
    m.r0  = m.norm->src[0];
    m.mul = m.r0->src[0];
    if (!gdp_is(m.mul, GGML_OP_MUL)) {
        return false;
    }
    m.cont = m.mul->src[0];
    m.silu = m.mul->src[1];
    return gdp_is(m.cont, GGML_OP_CONT) && gdp_is(m.silu, GGML_OP_UNARY) && ggml_get_unary_op(m.silu) == GGML_UNARY_OP_SILU &&
        m.cont->src[0]->op == GGML_OP_VIEW && m.cont->src[0]->type == GGML_TYPE_F32;
}

// move `nodes` to right before node `end`, the others keep their order. Only if no other node in between reads one of them
static bool gdp_gather(ggml_cgraph * cgraph, const std::initializer_list<const ggml_tensor *> & nodes, const int end) {
    constexpr int back = 192;
    const auto is_moved = [&](const ggml_tensor * t) { return t != nullptr && std::find(nodes.begin(), nodes.end(), t) != nodes.end(); };
    std::vector<ggml_tensor *> run;
    std::vector<ggml_tensor *> kept;
    int start = -1;
    for (int j = std::max(0, end - back); j < end; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (is_moved(t)) {
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 && t != *(nodes.end() - 1)) {
                return false; // the kernel would not write t: keep the order of the separate nodes, other fusions need it
            }
            start = start < 0 ? j : start;
            run.push_back(t);
            continue;
        }
        if (start < 0) {
            continue;
        }
        kept.push_back(t);
        if (is_moved(t->view_src)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] != nullptr && (is_moved(t->src[s]) || is_moved(t->src[s]->view_src))) {
                return false;
            }
        }
    }
    if (run.size() != nodes.size()) {
        return false;
    }
    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

static bool gdp_is_step(const ggml_tensor * gdn, const int64_t limit) {
    return gdn->src[0]->ne[2] <= limit;
}

// GGML_CUDA_JOIN_PROMPTS=1: no limit for the inputs and the output, the concat keeps it
static int64_t gdp_max_updates() {
    return ggml_cuda_join_prompts_enabled() ? INT64_MAX : (int64_t) GDP_MAX_UPDATES;
}

// all layers or none: the last layer of a prompt batch can be cropped to a few tokens, see ggml_cuda_hc_streams_reorder
static bool gdp_is_step_graph(const ggml_cgraph * cgraph, const int64_t limit) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET && !gdp_is_step(cgraph->nodes[i], limit)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_gdp_reorder(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if ((!gdp_inputs_enabled() && !gdp_output_enabled()) || !gdp_is_step_graph(cgraph, gdp_max_updates())) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        gdp_inputs_nodes in;
        if (gdp_inputs_enabled() && gdp_find_inputs(node, in)) {
            // the reshapes between the results and the delta net move too
            bool ok = true;
            const ggml_tensor * results[5] = { in.qp, in.ks, in.vp, in.gp, in.sg };
            for (int s = 0; s < 5; ++s) {
                ok = ok && (node->src[s] == results[s] || node->src[s]->src[0] == results[s]);
            }
            for (int s = 0; ok && s < 5; ++s) {
                ok = node->src[s] != results[s]; // always one reshape in this model
            }
            const bool apart = gdp_bias_apart(in.add->src[0]);
            ok = ok && (apart ?
                gdp_gather(cgraph, { in.qn, in.qs, in.qp, in.kn, in.ks, in.vp, in.sp, in.mul, in.gr, in.gp, in.sg,
                    node->src[0], node->src[1], node->src[2], node->src[3], node->src[4] }, i) :
                gdp_gather(cgraph, { in.qn, in.qs, in.qp, in.kn, in.ks, in.vp, in.add, in.sp, in.mul, in.gr, in.gp, in.sg,
                    node->src[0], node->src[1], node->src[2], node->src[3], node->src[4] }, i));
            if (ok) {
                for (ggml_tensor * t : { in.qn->src[0], in.kn->src[0], in.vp->src[0], apart ? in.add : in.add->src[0], in.sg->src[0] }) {
                    params->add_alloc_dep(params->user_data, t, node);
                }
            }
            continue;
        }
        gdp_output_nodes out;
        if (gdp_output_enabled() && gdp_find_output(node, out) &&
                gdp_gather(cgraph, { out.cont, out.silu, out.mul, out.r0, out.norm, out.r1, out.dst }, i + 1)) {
            params->add_alloc_dep(params->user_data, out.cont->src[0], node);
            params->add_alloc_dep(params->user_data, out.silu->src[0], node);
        }
    }
}

// the indices of `nodes` in order, starting at node i, only views in between. false if the graph has something else there
static bool gdp_run(const ggml_cgraph * cgraph, const int i, const ggml_tensor * const * nodes, const int n, int * idx) {
    int j = i;
    for (int k = 0; k < n; ++j) {
        if (j >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == nodes[k]) {
            idx[k++] = j;
        } else if (!ggml_cuda_is_view_or_noop(t)) {
            return false;
        }
    }
    return true;
}

// a result may lie on an input only where `same` says that the kernel reads the values of a block before it writes them there
static bool gdp_apart(const ggml_tensor * dst, const ggml_tensor * src, const bool same = false) {
    return !ggml_cuda_tensors_overlap(dst, src) || (same && dst->data == src->data && ggml_nbytes(dst) == ggml_nbytes(src));
}

static bool gdp_usable(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int * idx, const int n) {
    if (cuda_ctx->region_active) {
        return false;
    }
    for (int k = 1; k < n; ++k) {
        const ggml_tensor * t = cgraph->nodes[idx[k]];
        if (cuda_ctx->stream_context().fork_at(t) != nullptr || ggml_cuda_internal_async_reads(*cuda_ctx, t)) {
            return false;
        }
    }
    return true;
}

// a vector of n values without gaps
static bool gdp_vector(const ggml_tensor * t, const int64_t n) {
    return t->type == GGML_TYPE_F32 && t->ne[0] == n && ggml_nelements(t) == n && ggml_is_contiguous(t);
}

static bool gdp_only_pads(const ggml_tensor * t, const int slot) {
    for (int k = 0; k < 8; ++k) {
        if (k != slot && ggml_get_op_params_i32(t, k) != 0) {
            return false;
        }
    }
    return ggml_get_op_params_i32(t, 8) == 0; // not circular
}

static bool gdp_match_inputs(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i, const ggml_tensor * gdn, int & last, gdp_inputs_args & p, int64_t & n_tokens) {
    gdp_inputs_nodes m;
    if (!gdp_find_inputs(gdn, m)) {
        return false;
    }
    // the order of the model's graph
    const ggml_tensor * nodes[12] = { m.qn, m.qs, m.qp, m.kn, m.ks, m.vp, m.add, m.sp, m.mul, m.gr, m.gp, m.sg };
    ggml_op             ops[12]   = { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_PAD, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_PAD, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_PAD, GGML_OP_UNARY };
    const bool apart = gdp_bias_apart(m.add->src[0]);
    const int  n     = apart ? 11 : 12;
    if (apart) { // without the ADD
        std::copy(nodes + 7, nodes + 12, nodes + 6);
        std::copy(ops + 7, ops + 12, ops + 6);
    }
    int idx[12];
    if (!gdp_run(cgraph, i, nodes, n, idx) || !gdp_usable(cuda_ctx, cgraph, idx, n)) {
        return false;
    }
    const int outs[5] = { idx[2], idx[4], idx[5], idx[n - 2], idx[n - 1] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, n, ops, outs, 5)) {
        return false;
    }

    const ggml_tensor * q = m.qn->src[0], * k = m.kn->src[0], * v = m.vp->src[0];
    const ggml_tensor * alpha = apart ? m.add : m.add->src[0], * dt = m.add->src[1], * a = m.mul->src[1], * beta = m.sg->src[0];
    const int64_t D = k->ne[0], H = k->ne[1], R = k->ne[2], T = k->ne[3], V = v->ne[0];
    if (D < 4 || D > 4*GDP_LANES || D % 4 != 0 || V < 4 || V > D || V % 4 != 0 || R < 1 || H < 1 || H > 65535 || R > 64 || T < 1 || T > 65535) {
        return false;
    }
    const auto shape = [](const ggml_tensor * t, const int64_t n0, const int64_t n1, const int64_t n2, const int64_t n3) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && t->ne[3] == n3 && t->nb[0] == sizeof(float);
    };
    if (!shape(q, D, H, 1, T) || !shape(k, D, H, R, T) || !shape(v, V, H, R, T) || !shape(alpha, H, T, 1, 1) || !shape(beta, H*R, T, 1, 1) ||
            !gdp_vector(dt, H) || !gdp_vector(a, H) || !ggml_are_same_shape(alpha, m.add) || !ggml_are_same_shape(alpha, m.mul) ||
            !shape(m.qp, D, H, R, T) || !shape(m.ks, D, H, R, T) || !shape(m.vp, D, H, R, T) || !shape(m.gp, H, R, T, 1) || !ggml_are_same_shape(m.sg, beta)) {
        return false;
    }
    // zeros before q, behind the gate and behind the values of v
    if (!gdp_only_pads(m.qp, 4) || ggml_get_op_params_i32(m.qp, 4) != R - 1 || !gdp_only_pads(m.gp, 3) || ggml_get_op_params_i32(m.gp, 3) != R - 1 ||
            !gdp_only_pads(m.vp, 1) || ggml_get_op_params_i32(m.vp, 1) != D - V) {
        return false;
    }
    if (ggml_get_op_params_f32(m.qn, 0) != ggml_get_op_params_f32(m.kn, 0) || ggml_get_op_params_f32(m.qs, 0) != ggml_get_op_params_f32(m.ks, 0) ||
            ggml_get_op_params_f32(m.qs, 1) != 0.0f || ggml_get_op_params_f32(m.ks, 1) != 0.0f) {
        return false;
    }
    for (const ggml_tensor * t : { q, k, v, (const ggml_tensor *) m.qp, (const ggml_tensor *) m.ks, (const ggml_tensor *) m.vp }) {
        if (!ggml_cuda_is_aligned(t, 16)) { // the separate norms take another path then
            return false;
        }
    }
    const ggml_tensor * dst[5] = { m.qp, m.ks, m.vp, m.gp, m.sg };
    for (int j = 0; j < 5; ++j) {
        if (!ggml_is_contiguous(dst[j])) {
            return false;
        }
        for (const ggml_tensor * src : { q, k, v, alpha, dt, a, beta }) {
            if (!gdp_apart(dst[j], src, dst[j] == m.sg && src == beta)) {
                return false;
            }
        }
        for (int l = 0; l < j; ++l) {
            if (ggml_cuda_tensors_overlap(dst[j], dst[l])) {
                return false;
            }
        }
    }

    const auto f  = [](const ggml_tensor * t) { return (const float *) t->data; };
    const auto w  = [](ggml_tensor * t) { return (float *) t->data; };
    const auto st = [](const ggml_tensor * t, const int d) { return (int64_t) (t->nb[d]/sizeof(float)); };
    p = { f(q), f(k), f(v), f(alpha), apart ? nullptr : f(dt), f(a), f(beta), w(m.qp), w(m.ks), w(m.vp), w(m.gp), w(m.sg),
        st(q, 1), st(q, 3), st(k, 1), st(k, 2), st(k, 3), st(v, 1), st(v, 2), st(v, 3), st(alpha, 1), st(beta, 1),
        (int) D, (int) V, (int) H, (int) R, ggml_get_op_params_f32(m.qn, 0), ggml_get_op_params_f32(m.qs, 0) };
    n_tokens = T;
    last = idx[n - 1];
    return true;
}

static bool gdp_match_output(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i, int & last, gdp_output_args & p, int64_t & n_tokens) {
    if (cgraph->nodes[i]->op != GGML_OP_CONT || cgraph->nodes[i]->src[0]->op != GGML_OP_VIEW) {
        return false;
    }
    gdp_output_nodes m;
    bool found = false;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 12 && !found; ++j) {
        found = cgraph->nodes[j]->op == GGML_OP_MUL && gdp_find_output(cgraph->nodes[j], m) && m.cont == cgraph->nodes[i];
    }
    if (!found) {
        return false;
    }
    const ggml_tensor * nodes[] = { m.cont, m.silu, m.mul, m.r0, m.norm, m.r1, m.dst };
    const ggml_op       ops[]   = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL };
    constexpr int n = 7;
    int idx[n];
    if (!gdp_run(cgraph, i, nodes, n, idx) || !gdp_usable(cuda_ctx, cgraph, idx, n) || !ggml_can_fuse_subgraph_ext(cgraph, idx, n, ops, &idx[n - 1], 1)) {
        return false;
    }

    const ggml_tensor * x = m.cont->src[0], * gate = m.silu->src[0], * w = m.dst->src[1];
    const int64_t V = x->ne[0], H = x->ne[1], T = x->ne[2];
    if (x->ne[3] != 1 || x->nb[0] != sizeof(float) || V < 4 || V > 4*GDP_LANES || V % 4 != 0 || H < 1 || H > 65535 || T < 1 || T > 65535 ||
            gate->type != GGML_TYPE_F32 || gate->ne[0] != V*H || gate->ne[1] != T || ggml_nelements(gate) != V*H*T || !ggml_is_contiguous(gate) || !gdp_vector(w, V*H) ||
            m.cont->ne[0] != V*H || m.cont->ne[1] != T || m.norm->ne[0] != V || m.norm->ne[1] != H || m.norm->ne[2] != T ||
            m.dst->ne[0] != V*H || m.dst->ne[1] != T || !ggml_is_contiguous(m.dst)) {
        return false;
    }
    // the separate norm takes its vector path for aligned rows only
    if (!ggml_cuda_is_aligned(x, 16) || (uintptr_t) gate->data % 16 != 0 || (uintptr_t) w->data % 16 != 0 || (uintptr_t) m.dst->data % 16 != 0 || 4*V % 16 != 0) {
        return false;
    }
    if (!gdp_apart(m.dst, x) || !gdp_apart(m.dst, gate, true) || !gdp_apart(m.dst, w)) {
        return false;
    }
    p = { (const float *) x->data, (const float *) gate->data, (const float *) w->data, (float *) m.dst->data, nullptr,
        (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)), (int) V, (int) H, ggml_get_op_params_f32(m.norm, 0) };
    n_tokens = T;
    last = idx[n - 1];
    return true;
}

// x = RESHAPE(CONCAT(CONCAT(a, b), c)) of the channels
static bool gdp_find_concat(ggml_tensor * x, ggml_cuda_gdp_concat & m) {
    if (x == nullptr || x->op != GGML_OP_RESHAPE || !gdp_is(x->src[0], GGML_OP_CONCAT) || !gdp_is(x->src[0]->src[0], GGML_OP_CONCAT)) {
        return false;
    }
    m = { x->src[0]->src[0], x->src[0], x };
    if (ggml_get_op_params_i32(m.first, 0) != 0 || ggml_get_op_params_i32(m.second, 0) != 0) {
        return false;
    }
    for (const ggml_tensor * t : { m.first->src[0], m.first->src[1], m.second->src[1] }) {
        if (t->type != GGML_TYPE_F32 || t->ne[2] != 1 || t->ne[3] != 1 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_gdp_reorder_concat(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!gdp_concat_enabled() || !gdp_is_step_graph(cgraph, GDP_MAX_UPDATES)) {
        return;
    }
    for (int i = 0; i + 9 < cgraph->n_nodes; ++i) {
        // GET_ROWS, CONCAT(., x), ..., SSM_CONV, SILU
        const ggml_tensor * cat = cgraph->nodes[i + 1];
        ggml_cuda_gdp_concat m;
        if (cgraph->nodes[i]->op == GGML_OP_GET_ROWS && cat->op == GGML_OP_CONCAT && cat->src[0] == cgraph->nodes[i] && cgraph->nodes[i + 8]->op == GGML_OP_SSM_CONV &&
                gdp_find_concat(cat->src[1], m) && gdp_gather(cgraph, { m.first, m.second, m.x }, i)) {
            for (ggml_tensor * t : { m.first->src[0], m.first->src[1], m.second->src[1] }) {
                params->add_alloc_dep(params->user_data, t, cgraph->nodes[i + 9]);
            }
        }
    }
}

bool ggml_cuda_gdp_match_concat(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i, ggml_cuda_gdp_concat & m, int * idx) {
    if (!gdp_concat_enabled() || cgraph->nodes[i]->op != GGML_OP_CONCAT || i + 4 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_CONCAT) {
        return false;
    }
    int g = i + 2;
    while (g + 1 < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[g])) {
        ++g;
    }
    if (g + 1 >= cgraph->n_nodes || cgraph->nodes[g]->op != GGML_OP_GET_ROWS || cgraph->nodes[g + 1]->op != GGML_OP_CONCAT ||
            !gdp_find_concat(cgraph->nodes[g + 1]->src[1], m)) {
        return false;
    }
    const ggml_tensor * nodes[] = { m.first, m.second, m.x, cgraph->nodes[g] };
    if (!gdp_run(cgraph, i, nodes, 4, idx) || !gdp_usable(cuda_ctx, cgraph, idx, 4)) {
        return false;
    }
    for (int k = 0; k < 3; ++k) {
        const ggml_tensor * t = cgraph->nodes[idx[k]];
        // not ggml_node_has_n_uses: it says no for the reshape, whose source has its own check
        if (ggml_node_get_use_count(cgraph, idx[k]) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
    }
    return true;
}

int ggml_cuda_gdp_output_end(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    int last;
    int64_t T;
    gdp_output_args p;
    // the q8_1 rows are written a head at a time and have no room for padding
    return gdp_output_enabled() && gdp_match_output(cuda_ctx, cgraph, i, last, p, T) && p.V % QK8_1 == 0 && (p.V*p.H) % MATRIX_ROW_PADDING == 0 ? last : -1;
}

int ggml_cuda_try_fuse_gdp(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    int     last = -1;
    int64_t T    = 0;
    if (gdp_inputs_enabled() && node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SCALE) {
        gdp_inputs_nodes m;
        const ggml_tensor * gdn = nullptr;
        for (int j = i + 11; j < cgraph->n_nodes && j <= i + 32 && gdn == nullptr; ++j) {
            gdn = cgraph->nodes[j]->op == GGML_OP_GATED_DELTA_NET ? cgraph->nodes[j] : nullptr;
        }
        if (gdn != nullptr && gdp_is_step(gdn, gdp_max_updates()) && gdp_find_inputs(gdn, m) && m.qn == node) {
            gdp_inputs_args p;
            if (!gdp_match_inputs(cuda_ctx, cgraph, i, gdn, last, p, T)) {
                cuda_ctx->gdp.inputs_separate++;
                return 0;
            }
            const ggml_cuda_kernel_launch_params launch_params(dim3(p.H, p.R + 1, T), GDP_LANES, 0, cuda_ctx->stream());
            ggml_cuda_kernel_launch(gdp_inputs_f32, launch_params, p);
            cuda_ctx->gdp.inputs++;
            return last - i;
        }
    }
    if (gdp_output_enabled() && node->op == GGML_OP_CONT && node->src[0]->view_src != nullptr &&
            node->src[0]->view_src->op == GGML_OP_GATED_DELTA_NET && gdp_is_step(node->src[0]->view_src, gdp_max_updates())) {
        gdp_output_args p;
        if (!gdp_match_output(cuda_ctx, cgraph, i, last, p, T)) {
            cuda_ctx->gdp.output_separate++;
            return 0;
        }
        int64_t ne10 = 0;
        if (p.V % QK8_1 == 0 && (p.V*p.H) % MATRIX_ROW_PADDING == 0) {
            p.q8 = (block_q8_1 *) ggml_cuda_src1_cache_put(*cuda_ctx, cgraph->nodes[last], &ne10);
        }
        const ggml_cuda_kernel_launch_params launch_params(dim3(p.H, T), GDP_LANES, 0, cuda_ctx->stream());
        ggml_cuda_kernel_launch(gdp_output_f32, launch_params, p);
        cuda_ctx->gdp.output++;
        cuda_ctx->gdp.output_packed += p.q8 != nullptr;
        return last - i;
    }
    return 0;
}

void ggml_cuda_gdp_report(const ggml_backend_cuda_context & ctx) {
    if (gdp_inputs_enabled()) {
        GGML_LOG_INFO("%s: GGML_CUDA_GDP_INPUTS=1: the inputs of %lld delta nets in one kernel each, %lld separate\n", __func__,
            (long long) ctx.gdp.inputs, (long long) ctx.gdp.inputs_separate);
    }
    if (gdp_concat_enabled()) {
        GGML_LOG_INFO("%s: GGML_CUDA_GDP_CONCAT=1: %lld convolutions read q, k and v without a concat\n", __func__, (long long) ctx.gdp.concats);
    }
    if (gdp_output_enabled()) {
        GGML_LOG_INFO("%s: GGML_CUDA_GDP_OUTPUT=1: the results of %lld delta nets in one kernel each, %lld of them packed for their product, %lld separate\n", __func__,
            (long long) ctx.gdp.output, (long long) ctx.gdp.output_packed, (long long) ctx.gdp.output_separate);
    }
}
