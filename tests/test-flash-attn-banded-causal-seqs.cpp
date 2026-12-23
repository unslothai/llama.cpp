// SPDX-License-Identifier: AGPL-3.0-only

// causal banded attention without a mask over a unified cache of several sequences (LLAMA_INKLING_BANDED_CAUSAL_SEQS=1)
// against the F16 KQ mask of the same cache:
//  - the keys written by llama_kv_cache::set_input_cell_pos ([n_kv, n_seq]: the position of a cell of the sequence, else
//    -1) and the sequence of each query reproduce every entry of the F16 mask: random cell layouts, holes (seq_rm),
//    shared cells (seq_cp), cells of other sequences, empty cells, sequence sets
//  - ggml_flash_attn_ext_banded gives bitwise equal outputs: the F16 mask with the cell positions (the graph without
//    LLAMA_INKLING_BANDED_CAUSAL_SEQS) and the causal op with the keys of each sequence (CPU, and CUDA when present)
//  - negative control: the causal op with the positions alone (no keys per sequence) must differ whenever a query can
//    see a cell of another sequence by position; TEST_BREAK_KEYS=1 uses those positions as the keys and must fail

#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-graph.h"
#include "llama-batch.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

// owns the arrays of a ubatch with one sequence (set) per slice, an equal split as split_equal makes it
// extra >= 0: the tokens of slice 0 also belong to sequence extra (a sequence set, the mask follows seq_id[i][0])
struct test_ubatch {
    std::vector<llama_token>    token;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id>   seq_data;
    std::vector<llama_seq_id *> seq_ptr;
    std::vector<llama_seq_id>   seq_unq;
    std::vector<int32_t>        seq_idx;
    std::vector<int8_t>         output;
    llama_ubatch ub = {};

    test_ubatch(const std::vector<llama_seq_id> & slices, const std::vector<std::vector<llama_pos>> & ps, llama_seq_id extra = -1) {
        const uint32_t n_slices = slices.size();
        const uint32_t n_tps    = ps[0].size();
        const uint32_t n        = n_slices*n_tps;

        token.assign(n, 1);
        pos.assign(n, 0);
        n_seq_id.assign(n, 1);
        seq_data.resize(2*n);
        seq_ptr.resize(n);
        output.assign(n, 1);
        seq_idx.assign(LLAMA_MAX_SEQ, -1);

        for (uint32_t s = 0; s < n_slices; ++s) {
            seq_unq.push_back(slices[s]);
            for (uint32_t t = 0; t < n_tps; ++t) {
                const uint32_t i = s*n_tps + t;
                seq_data[2*i + 0] = slices[s];
                seq_data[2*i + 1] = s == 0 ? extra : -1;
                n_seq_id[i] = s == 0 && extra >= 0 ? 2 : 1;
                pos[i] = ps[s][t];
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            seq_ptr[i] = &seq_data[2*i];
        }
        if (extra >= 0) {
            seq_unq.push_back(extra);
        }
        std::sort(seq_unq.begin(), seq_unq.end());
        for (size_t u = 0; u < seq_unq.size(); ++u) {
            seq_idx[seq_unq[u]] = u;
        }

        ub.b_equal_seqs = 1;
        ub.n_tokens     = n;
        ub.n_seq_tokens = n_tps;
        ub.n_seqs       = n_slices;
        ub.n_seqs_unq   = seq_unq.size();
        ub.n_pos        = 1;
        ub.token        = token.data();
        ub.pos          = pos.data();
        ub.n_seq_id     = n_seq_id.data();
        ub.seq_id       = seq_ptr.data();
        ub.seq_id_unq   = seq_unq.data();
        ub.seq_idx      = seq_idx.data();
        ub.output       = output.data();
    }
};

static std::vector<llama_pos> take(llama_pos & next, uint32_t n) {
    std::vector<llama_pos> res(n);
    std::iota(res.begin(), res.end(), next);
    next += n;
    return res;
}

static bool add_tokens(llama_kv_cache & kv, const std::vector<llama_seq_id> & slices, const std::vector<std::vector<llama_pos>> & ps) {
    test_ubatch tu(slices, ps);
    const auto sinfo = kv.find_slot(tu.ub, false);
    if (sinfo.empty()) {
        return false;
    }
    kv.apply_ubatch(sinfo, tu.ub);
    return true;
}

struct fa_case {
    int64_t   d, nh, nhkv, extent;
    ggml_type kv_type;
};

static int g_fa_runs     = 0;
static int g_fa_cuda     = 0;
static int g_fa_neg      = 0; // runs where the positions alone see a cell of another sequence
static int g_fa_neg_diff = 0; // of those, runs where the causal op with the positions alone differs

// ref: F16 mask + cell positions (the graph without the keys); new: causal + keys of each sequence; neg: causal + positions
static bool run_fa(ggml_backend_t backend, const fa_case & fc, int64_t n_kv, int64_t n_q, int64_t n_seq,
        const std::vector<ggml_fp16_t> & mask, const std::vector<int32_t> & k_pos1, const std::vector<int32_t> & keys,
        const std::vector<int32_t> & q_pos, const std::vector<int32_t> & q_seq, bool neg_expected, std::mt19937 & rng) {
    const size_t ctx_size = ggml_tensor_overhead()*32 + ggml_graph_overhead();
    std::vector<uint8_t> buf_meta(ctx_size);
    ggml_init_params params = { ctx_size, buf_meta.data(), true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, fc.d, n_q, fc.nh, 1);
    ggml_tensor * k  = ggml_new_tensor_4d(ctx, fc.kv_type, fc.d, n_kv, fc.nhkv, 1);
    ggml_tensor * v  = ggml_new_tensor_4d(ctx, fc.kv_type, fc.d, n_kv, fc.nhkv, 1);
    ggml_tensor * r  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, fc.extent, fc.nh, n_q, 1);
    ggml_tensor * sk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fc.nh, n_q);
    ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
    ggml_tensor * kp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
    ggml_tensor * ks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_seq);
    ggml_tensor * qp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_q);
    ggml_tensor * qs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_q);

    const float scale = 1.0f/std::sqrt(float(fc.d));
    ggml_tensor * out[3];
    for (int a = 0; a < 3; ++a) {
        out[a] = ggml_flash_attn_ext_banded(ctx, q, k, v, a == 0 ? m : nullptr, r, scale, fc.extent);
        ggml_flash_attn_ext_set_sinks(out[a], sk);
        if (a == 1) {
            ggml_flash_attn_ext_banded_set_pos_seq(out[a], ks, qp, qs);
        } else {
            ggml_flash_attn_ext_banded_set_pos(out[a], kp, qp);
        }
        if (a > 0) {
            ggml_flash_attn_ext_banded_set_causal(out[a], true);
        }
        ggml_prec_set_acc(out[a], GGML_PREC_F32);
    }

    if (!ggml_backend_supports_op(backend, out[0]) || !ggml_backend_supports_op(backend, out[1]) ||
        !ggml_backend_supports_op(backend, out[2])) {
        ggml_free(ctx);
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int a = 0; a < 3; ++a) {
        ggml_build_forward_expand(gf, out[a]);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::uniform_real_distribution<float> us(-4.0f, 4.0f);
    auto fill = [&](ggml_tensor * t, std::uniform_real_distribution<float> & d) {
        std::vector<float> f(ggml_nelements(t));
        for (float & x : f) x = d(rng);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
            return;
        }
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, f.data(), raw.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
    };
    fill(q, u);
    fill(k, u);
    fill(v, u);
    fill(r, u);
    fill(sk, us);

    ggml_backend_tensor_set(m,  mask.data(),   0, ggml_nbytes(m));
    ggml_backend_tensor_set(kp, k_pos1.data(), 0, ggml_nbytes(kp));
    ggml_backend_tensor_set(ks, keys.data(),   0, ggml_nbytes(ks));
    ggml_backend_tensor_set(qp, q_pos.data(),  0, ggml_nbytes(qp));
    ggml_backend_tensor_set(qs, q_seq.data(),  0, ggml_nbytes(qs));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: graph compute failed\n");
        std::exit(1);
    }

    std::vector<float> res[3];
    for (int a = 0; a < 3; ++a) {
        res[a].resize(ggml_nelements(out[a]));
        ggml_backend_tensor_get(out[a], res[a].data(), 0, ggml_nbytes(out[a]));
    }

    if (std::memcmp(res[0].data(), res[1].data(), res[0].size()*sizeof(float)) != 0) {
        float max_diff = 0.0f;
        for (size_t i = 0; i < res[0].size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(res[0][i] - res[1][i]));
        }
        fprintf(stderr, "FAIL: %s FA output mismatch d=%ld nh=%ld nhkv=%ld type=%s n_kv=%ld n_q=%ld max_diff=%g\n",
                ggml_backend_name(backend), (long) fc.d, (long) fc.nh, (long) fc.nhkv, ggml_type_name(fc.kv_type),
                (long) n_kv, (long) n_q, max_diff);
        std::exit(1);
    }
    for (float x : res[0]) {
        if (!std::isfinite(x)) {
            fprintf(stderr, "FAIL: non-finite FA output\n");
            std::exit(1);
        }
    }
    if (neg_expected) {
        ++g_fa_neg;
        g_fa_neg_diff += std::memcmp(res[0].data(), res[2].data(), res[0].size()*sizeof(float)) != 0;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ++g_fa_runs;
    g_fa_cuda += strcmp(ggml_backend_name(backend), "CPU") != 0;
    return true;
}

int main() {
    llama_backend_init();
    ggml_backend_load_all();

    const bool break_keys = getenv("TEST_BREAK_KEYS") && atoi(getenv("TEST_BREAK_KEYS")) != 0;

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu_dev);

    std::vector<ggml_backend_t> backends;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        const bool is_cpu = type == GGML_BACKEND_DEVICE_TYPE_CPU;
        if (!is_cpu && (type != GGML_BACKEND_DEVICE_TYPE_GPU || strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0)) {
            continue;
        }
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        GGML_ASSERT(be);
        if (is_cpu) {
            auto * set_n_threads = (ggml_backend_set_n_threads_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads");
            if (set_n_threads) {
                set_n_threads(be, 4);
            }
        }
        backends.push_back(be);
    }

    // the Inkling 2 full-attention layers: head size 128, the relative extent far past the cache in the tests
    const fa_case fa_cases[] = {
        { 128, 8, 2, 1280, GGML_TYPE_F16  },
        { 128, 8, 2,   48, GGML_TYPE_Q8_0 },
        {  64, 4, 4,  200, GGML_TYPE_F16  },
        { 128, 8, 2,   96, GGML_TYPE_F32  },
        { 128, 8, 2, 1280, GGML_TYPE_Q4_0 },
    };

    std::mt19937 rng(20261218);

    int64_t n_checked = 0;
    int     n_trials  = 0;
    int64_t n_empty   = 0; // empty cells inside n_kv
    int64_t n_other   = 0; // query/cell pairs hidden only because the cell is of another sequence
    int     n_shared  = 0;
    int64_t n_shared_vis = 0; // visible cells that hold several sequences
    int     n_sets    = 0;
    int     n_multi   = 0; // ubatches of several sequences
    int     n_fa_skip = 0;
    int64_t n_bad     = 0;

    for (int trial = 0; trial < 300; ++trial) {
        const uint32_t kv_size = trial % 3 == 1 ? 256 : 512;
        const uint32_t n_seq   = 2 + trial % 3; // 2..4, as -np

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, n_seq, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        std::vector<llama_pos> next(n_seq, 0);

        // history: chunks of random sequences, removals and copies leave holes and shared cells
        bool ok = true;
        const int n_ops = 4 + rng() % 12;
        for (int op = 0; op < n_ops && ok; ++op) {
            const llama_seq_id s = rng() % n_seq;
            const uint32_t r = rng() % 10;
            if (r < 6) {
                const uint32_t n = 1 + rng() % (kv_size/16);
                ok = add_tokens(kv, { s }, { take(next[s], n) });
            } else if (r < 7) {
                // several sequences at once, as split_equal puts them in one ubatch
                std::vector<llama_seq_id> ss(n_seq);
                std::iota(ss.begin(), ss.end(), 0);
                std::shuffle(ss.begin(), ss.end(), rng);
                ss.resize(1 + rng() % n_seq);
                const uint32_t n = 1 + rng() % 12;
                std::vector<std::vector<llama_pos>> ps;
                for (llama_seq_id x : ss) {
                    ps.push_back(take(next[x], n));
                }
                ok = add_tokens(kv, ss, ps);
            } else if (r < 9) {
                if (next[s] > 2) {
                    const llama_pos p0 = rng() % next[s];
                    kv.seq_rm(s, p0, -1);
                    next[s] = kv.seq_pos_max(s) + 1;
                }
            } else {
                const llama_seq_id d = (s + 1 + rng() % (n_seq - 1)) % n_seq;
                if (next[s] > 0) {
                    kv.seq_rm(d, -1, -1);
                    kv.seq_cp(s, d, -1, -1);
                    next[d] = kv.seq_pos_max(d) + 1;
                    ++n_shared;
                }
            }
        }
        if (!ok) {
            continue;
        }

        // the ubatch: n_slices sequences with n_tps tokens each, stored in the cache before the inputs are set (as in decode)
        const bool     with_set = n_seq > 2 && trial % 5 == 1;
        const uint32_t n_slices = with_set ? 1 : 1 + rng() % n_seq;
        const uint32_t n_tps    = 1 + rng() % 48;
        std::vector<llama_seq_id> seqs(n_seq);
        std::iota(seqs.begin(), seqs.end(), 0);
        std::shuffle(seqs.begin(), seqs.end(), rng);
        seqs.resize(n_slices);
        const llama_seq_id extra = with_set ? (seqs[0] + 1) % (llama_seq_id) n_seq : -1;

        std::vector<std::vector<llama_pos>> ps;
        for (llama_seq_id s : seqs) {
            ps.push_back(take(next[s], n_tps));
        }
        if (with_set) {
            // the tokens of the set continue both sequences
            next[extra] = std::max(next[extra], next[seqs[0]]);
        }
        test_ubatch tu(seqs, ps, extra);

        int64_t n_kv = 0;
        {
            const auto sinfo = kv.find_slot(tu.ub, false);
            if (sinfo.empty()) {
                continue;
            }
            kv.apply_ubatch(sinfo, tu.ub);
            n_kv = kv.get_n_kv(sinfo);
        }
        const int64_t n_q = tu.ub.n_tokens;

        // the inputs as llm_graph builds them
        const size_t ctx_size = ggml_tensor_overhead()*8;
        std::vector<uint8_t> buf_meta(ctx_size);
        ggml_init_params params = { ctx_size, buf_meta.data(), true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * t_f16  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
        ggml_tensor * t_pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
        ggml_tensor * t_keys = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_seq);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(cpu_dev));

        llm_attn_mask m_f16;
        m_f16.raw = t_f16;
        kv.set_input_attn_mask(m_f16, &tu.ub, true);
        kv.set_input_cell_pos(t_pos, &tu.ub);
        std::memset(t_keys->data, 0x5a, ggml_nbytes(t_keys));
        kv.set_input_cell_pos(t_keys, &tu.ub);

        const ggml_fp16_t * f    = (const ggml_fp16_t *) t_f16->data;
        const int32_t     * pos1 = (const int32_t *) t_pos->data;
        std::vector<int32_t> keys((const int32_t *) t_keys->data, (const int32_t *) t_keys->data + n_kv*n_seq);
        if (break_keys) {
            for (uint32_t s = 0; s < n_seq; ++s) {
                std::copy(pos1, pos1 + n_kv, keys.begin() + s*n_kv);
            }
        }
        std::vector<int32_t> q_pos(n_q), q_seq(n_q);
        for (int64_t i = 0; i < n_q; ++i) {
            q_pos[i] = tu.ub.pos[i];
            q_seq[i] = tu.ub.seq_id[i][0];
        }

        const auto & cells = kv.get_cells(seqs[0]);
        bool neg_expected = false;
        for (int64_t c = 0; c < n_kv; ++c) {
            n_empty += cells.is_empty(c);
        }
        for (int64_t i = 0; i < n_q; ++i) {
            const int32_t * kr = keys.data() + q_seq[i]*n_kv;
            for (int64_t c = 0; c < n_kv; ++c) {
                const float fv = ggml_fp16_to_fp32(f[i*n_kv + c]);
                GGML_ASSERT(fv == 0.0f || fv == -INFINITY);
                const bool vis_f16 = fv == 0.0f;
                const bool vis_key = kr[c] >= 0 && kr[c] <= q_pos[i];
                const bool vis_pos = pos1[c] >= 0 && pos1[c] <= q_pos[i];
                if (vis_f16 != vis_key) {
                    if (n_bad++ < 5) {
                        fprintf(stderr, "FAIL: trial %d token %ld (seq %d pos %d) cell %ld: f16 %d key %d (key %d)\n",
                                trial, (long) i, q_seq[i], q_pos[i], (long) c, vis_f16, vis_key, kr[c]);
                    }
                }
                if (vis_pos && !vis_f16) {
                    ++n_other;
                    neg_expected = true;
                }
                if (vis_f16 && !cells.is_empty(c)) {
                    int n_has = 0;
                    for (uint32_t s = 0; s < n_seq; ++s) {
                        n_has += cells.seq_has(c, s);
                    }
                    n_shared_vis += n_has > 1;
                }
                ++n_checked;
            }
        }

        if (n_bad == 0) {
            std::vector<ggml_fp16_t> v_f16(f, f + n_kv*n_q);
            std::vector<int32_t>     v_pos(pos1, pos1 + n_kv);
            for (ggml_backend_t be : backends) {
                const fa_case & fc = fa_cases[trial % (sizeof(fa_cases)/sizeof(fa_cases[0]))];
                if (!run_fa(be, fc, n_kv, n_q, n_seq, v_f16, v_pos, keys, q_pos, q_seq, neg_expected, rng)) {
                    ++n_fa_skip;
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        ++n_trials;
        n_sets  += with_set;
        n_multi += n_slices > 1;
    }

    for (ggml_backend_t be : backends) {
        ggml_backend_free(be);
    }

    printf("test-flash-attn-banded-causal-seqs: %d trials (%d of several sequences, %d sequence sets), %lld mask entries checked, "
            "%lld empty cells, %lld pairs hidden by sequence only, %d seq_cp, %lld visible shared cells\n",
            n_trials, n_multi, n_sets, (long long) n_checked, (long long) n_empty, (long long) n_other, n_shared, (long long) n_shared_vis);
    printf("test-flash-attn-banded-causal-seqs: %d bitwise FA runs (%d CUDA), %d unsupported skipped; negative control: %d/%d runs "
            "with the positions alone differ\n", g_fa_runs, g_fa_cuda, n_fa_skip, g_fa_neg_diff, g_fa_neg);

    if (n_bad > 0) {
        fprintf(stderr, "FAIL: %lld mask entries differ from the keys\n", (long long) n_bad);
        return 1;
    }
    if (n_trials < 200 || n_multi < 100 || n_sets == 0 || n_other == 0 || n_shared_vis == 0 || n_empty == 0 ||
        g_fa_runs < n_trials || g_fa_neg == 0 || g_fa_neg_diff != g_fa_neg) {
        fprintf(stderr, "FAIL: coverage too low or the negative control did not fire\n");
        return 1;
    }

    printf("test-flash-attn-banded-causal-seqs: PASS\n");

    llama_backend_free();
    return 0;
}
