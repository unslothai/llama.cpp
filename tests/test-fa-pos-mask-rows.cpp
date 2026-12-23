// SPDX-License-Identifier: AGPL-3.0-only

// I32 position mask over kv_rows slices (LLAMA_FA_POS_MASK_ROWS=1) against the F16 mask of the same KV cache:
//  - the keys written by llama_kv_cache::set_input_attn_mask reproduce every bit of the F16 mask
//    (random cell layouts, holes, shared cells, padding rows, other sequences, M-RoPE 2D ubatches with equal positions)
//  - flash attention over kv_rows gives bitwise equal outputs with both masks (CPU, and CUDA when present)

#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-graph.h"
#include "llama-batch.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

using pos3 = std::array<llama_pos, 3>; // p, y, x

static void init_model(llama_model & model, uint32_t n_layer, bool mrope) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.hparams.rope_type = mrope ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
    model.layers.resize(n_layer);
}

// owns the arrays of a ubatch with one sequence per slice (an equal split)
// extra >= 0: a single slice whose tokens also belong to sequence extra (a sequence set, the rows hold the cells of both)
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

    // slices[s] = sequence of slice s, ps[s] = positions of its n_tps tokens
    test_ubatch(const std::vector<llama_seq_id> & slices, const std::vector<std::vector<pos3>> & ps, bool is_2d, llama_seq_id extra = -1) {
        const uint32_t n_slices = slices.size();
        const uint32_t n_tps    = ps[0].size();
        const uint32_t n        = n_slices*n_tps;

        token.assign(n, 1);
        pos.assign(n*(is_2d ? 4 : 1), 0);
        n_seq_id.assign(n, extra >= 0 ? 2 : 1);
        seq_data.resize(2*n);
        seq_ptr.resize(n);
        output.assign(n, 1);
        seq_idx.assign(LLAMA_MAX_SEQ, -1);

        for (uint32_t s = 0; s < n_slices; ++s) {
            seq_unq.push_back(slices[s]);
            seq_idx[slices[s]] = s;
            for (uint32_t t = 0; t < n_tps; ++t) {
                const uint32_t i = s*n_tps + t;
                seq_data[2*i + 0] = slices[s];
                seq_data[2*i + 1] = extra;
                pos[i] = ps[s][t][0];
                if (is_2d) {
                    pos[i + n]   = ps[s][t][1];
                    pos[i + n*2] = ps[s][t][2];
                }
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            seq_ptr[i] = &seq_data[2*i];
        }
        if (extra >= 0) {
            GGML_ASSERT(n_slices == 1);
            seq_unq.push_back(extra);
            seq_idx[extra] = 1;
        }

        ub.b_equal_seqs = 1;
        ub.n_tokens     = n;
        ub.n_seq_tokens = n_tps;
        ub.n_seqs       = n_slices;
        ub.n_seqs_unq   = seq_unq.size();
        ub.n_pos        = is_2d ? 4 : 1;
        ub.token        = token.data();
        ub.pos          = pos.data();
        ub.n_seq_id     = n_seq_id.data();
        ub.seq_id       = seq_ptr.data();
        ub.seq_id_unq   = seq_unq.data();
        ub.seq_idx      = seq_idx.data();
        ub.output       = output.data();
    }
};

// next positions of a sequence: text tokens (p, p, p) or an image of h x w tokens at one position
struct seq_gen {
    llama_pos next = 0;
    std::vector<pos3> pending; // rest of an image that did not fit the previous ubatch

    std::vector<pos3> take(uint32_t n, bool is_2d, std::mt19937 & rng) {
        std::vector<pos3> res;
        while (res.size() < n) {
            if (pending.empty()) {
                if (is_2d && rng() % 3 == 0) {
                    const llama_pos h = 1 + rng() % 5;
                    const llama_pos w = 1 + rng() % 6;
                    for (llama_pos y = 0; y < h; ++y) {
                        for (llama_pos x = 0; x < w; ++x) {
                            pending.push_back({ next, next + y, next + x });
                        }
                    }
                    next += std::max(h, w);
                } else {
                    pending.push_back({ next, next, next });
                    next += 1;
                }
            }
            res.push_back(pending.front());
            pending.erase(pending.begin());
        }
        return res;
    }
};

static bool add_tokens(llama_kv_cache & kv, const std::vector<llama_seq_id> & slices, const std::vector<std::vector<pos3>> & ps, bool is_2d) {
    test_ubatch tu(slices, ps, is_2d);
    const auto sinfo = kv.find_slot(tu.ub, false);
    if (sinfo.empty()) {
        return false;
    }
    kv.apply_ubatch(sinfo, tu.ub);
    return true;
}

struct fa_case {
    int64_t   dk, dv, nh, nhkv;
    ggml_type kv_type;
};

static int g_fa_runs = 0;
static int g_fa_tiled = 0;

// flash attention over kv_rows with the F16 and the I32 mask, outputs must be bitwise equal
static bool run_fa(ggml_backend_t backend, const fa_case & fc, int64_t n_cells, int64_t n_rows, int64_t n_tps, int64_t n_slices,
        const std::vector<int32_t> & rows, const std::vector<ggml_fp16_t> & m_f16, const std::vector<int32_t> & m_pos, int64_t ne0_pos,
        std::mt19937 & rng) {
    const size_t ctx_size = ggml_tensor_overhead()*16 + ggml_graph_overhead();
    std::vector<uint8_t> buf_meta(ctx_size);
    ggml_init_params params = { ctx_size, buf_meta.data(), true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, fc.dk, n_tps, fc.nh, n_slices);
    ggml_tensor * k  = ggml_new_tensor_4d(ctx, fc.kv_type, fc.dk, n_cells, fc.nhkv, 1);
    ggml_tensor * v  = ggml_new_tensor_4d(ctx, fc.kv_type, fc.dv, n_cells, fc.nhkv, 1);
    ggml_tensor * kr = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_rows, n_slices);
    ggml_tensor * mf = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_rows, n_tps, 1, n_slices);
    ggml_tensor * mp = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, ne0_pos, 1, 1, n_slices);

    const float scale = 1.0f/std::sqrt(float(fc.dk));
    ggml_tensor * out_f = ggml_flash_attn_ext_rows(ctx, q, k, v, mf, kr, scale, 0.0f, 0.0f);
    ggml_tensor * out_p = ggml_flash_attn_ext_rows(ctx, q, k, v, mp, kr, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(out_f, GGML_PREC_F32);
    ggml_prec_set_acc(out_p, GGML_PREC_F32);

    if (!ggml_backend_supports_op(backend, out_f) || !ggml_backend_supports_op(backend, out_p)) {
        ggml_free(ctx);
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_f);
    ggml_build_forward_expand(gf, out_p);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> q_data(ggml_nelements(q));
    for (float & x : q_data) x = dist(rng);
    ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));

    for (ggml_tensor * t : { k, v }) {
        std::vector<float> f(ggml_nelements(t));
        for (float & x : f) x = dist(rng);
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, f.data(), raw.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
    }

    ggml_backend_tensor_set(kr, rows.data(),  0, ggml_nbytes(kr));
    ggml_backend_tensor_set(mf, m_f16.data(), 0, ggml_nbytes(mf));
    ggml_backend_tensor_set(mp, m_pos.data(), 0, ggml_nbytes(mp));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: graph compute failed\n");
        std::exit(1);
    }

    std::vector<float> rf(ggml_nelements(out_f));
    std::vector<float> rp(ggml_nelements(out_p));
    ggml_backend_tensor_get(out_f, rf.data(), 0, ggml_nbytes(out_f));
    ggml_backend_tensor_get(out_p, rp.data(), 0, ggml_nbytes(out_p));

    if (std::memcmp(rf.data(), rp.data(), rf.size()*sizeof(float)) != 0) {
        float max_diff = 0.0f;
        for (size_t i = 0; i < rf.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(rf[i] - rp[i]));
        }
        fprintf(stderr, "FAIL: %s FA output mismatch dk=%ld nh=%ld nhkv=%ld type=%s n_rows=%ld n_tps=%ld n_slices=%ld max_diff=%g\n",
                ggml_backend_name(backend), (long) fc.dk, (long) fc.nh, (long) fc.nhkv, ggml_type_name(fc.kv_type),
                (long) n_rows, (long) n_tps, (long) n_slices, max_diff);
        std::exit(1);
    }
    for (float x : rf) {
        if (!std::isfinite(x)) {
            fprintf(stderr, "FAIL: non-finite FA output\n");
            std::exit(1);
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ++g_fa_runs;
    g_fa_tiled += n_tps >= 64 && fc.kv_type == GGML_TYPE_F16;
    return true;
}

int main() {
    llama_backend_init();
    ggml_backend_load_all();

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

    const fa_case fa_cases[] = {
        { 128, 128,  8, 2, GGML_TYPE_F16  },
        { 128, 128,  8, 2, GGML_TYPE_Q8_0 },
        { 256, 256, 16, 2, GGML_TYPE_F16  },
        {  64,  64,  4, 4, GGML_TYPE_F16  },
    };

    std::mt19937 rng(20261218);

    int64_t n_checked = 0;
    int     n_trials  = 0;
    int     n_2d      = 0;
    int     n_eq_ext  = 0; // query/cell pairs at an equal position that the 2D rule decides
    int     n_pad     = 0;
    int     n_other   = 0;
    int     n_shared  = 0;
    int     n_fa_skip = 0;

    for (int trial = 0; trial < 300; ++trial) {
        const bool is_2d    = trial % 2 == 0;
        const bool uniform  = trial % 7 == 3;
        const uint32_t kv_size = trial % 3 == 1 ? 512 : 1024;
        const uint32_t n_seq   = 4;

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1, is_2d);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, n_seq, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        std::vector<seq_gen> gen(n_seq);

        // history: chunks of random sequences, removals and copies leave holes and shared cells
        bool ok = true;
        const int n_ops = 4 + rng() % 12;
        for (int op = 0; op < n_ops && ok; ++op) {
            const llama_seq_id s = rng() % n_seq;
            const uint32_t r = rng() % 10;
            if (r < 7) {
                const uint32_t n = 1 + rng() % (kv_size/24);
                ok = add_tokens(kv, { s }, { gen[s].take(n, is_2d, rng) }, is_2d);
            } else if (r < 9) {
                if (gen[s].next > 2) {
                    const llama_pos p0 = rng() % gen[s].next;
                    kv.seq_rm(s, p0, -1);
                    gen[s].next = kv.seq_pos_max(s) + 1;
                    gen[s].pending.clear();
                }
            } else {
                const llama_seq_id d = (s + 1 + rng() % (n_seq - 1)) % n_seq;
                if (gen[s].next > 0) {
                    kv.seq_rm(d, -1, -1);
                    kv.seq_cp(s, d, -1, -1);
                    gen[d].next = kv.seq_pos_max(d) + 1;
                    gen[d].pending = gen[s].pending;
                    ++n_shared;
                }
            }
        }
        if (!ok) {
            continue;
        }

        // the ubatch: n_slices sequences with n_tps tokens each, stored in the cache before the mask is set (as in decode)
        const bool     with_set = trial % 5 == 1;
        const uint32_t n_slices = with_set ? 1 : 1 + rng() % n_seq;
        const uint32_t n_tps    = 2 + rng() % 95; // the CPU tiled path needs >= GGML_FA_TILE_Q (64) queries
        std::vector<llama_seq_id> seqs(n_seq);
        std::iota(seqs.begin(), seqs.end(), 0);
        std::shuffle(seqs.begin(), seqs.end(), rng);
        seqs.resize(n_slices);

        std::vector<std::vector<pos3>> ps;
        for (llama_seq_id s : seqs) {
            ps.push_back(gen[s].take(n_tps, is_2d, rng));
        }
        test_ubatch tu(seqs, ps, is_2d, with_set ? (seqs[0] + 1) % (llama_seq_id) n_seq : -1);
        GGML_ASSERT(llama_kv_cache::get_n_kv_slices(tu.ub) == n_slices);

        {
            const auto sinfo = kv.find_slot(tu.ub, false);
            if (sinfo.empty()) {
                continue;
            }
            kv.apply_ubatch(sinfo, tu.ub);
        }

        const int64_t n_rows  = kv.get_n_kv_rows(tu.ub);
        const int64_t ne0_pos = GGML_PAD(n_rows + n_tps, 4);

        // the inputs as llm_graph builds them
        const size_t ctx_size = ggml_tensor_overhead()*8;
        std::vector<uint8_t> buf_meta(ctx_size);
        ggml_init_params params = { ctx_size, buf_meta.data(), true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * t_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_rows, n_slices);
        ggml_tensor * t_f16  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_rows, n_tps, 1, n_slices);
        ggml_tensor * t_pos  = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, ne0_pos, 1, 1, n_slices);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(cpu_dev));

        llm_attn_mask m_f16;
        m_f16.raw  = t_f16;
        m_f16.rows = t_rows;
        m_f16.n_kv = kv_size;
        m_f16.block_uniform = uniform;
        kv.set_input_attn_mask(m_f16, &tu.ub, true);

        std::vector<int32_t> rows((const int32_t *) t_rows->data, (const int32_t *) t_rows->data + n_rows*n_slices);

        llm_attn_mask m_pos = m_f16;
        m_pos.raw = t_pos;
        std::memset(t_pos->data, 0x5a, ggml_nbytes(t_pos));
        kv.set_input_attn_mask(m_pos, &tu.ub, true);

        // the rows are rewritten by the second call, they must not change
        GGML_ASSERT(std::memcmp(rows.data(), t_rows->data, rows.size()*sizeof(int32_t)) == 0);

        const ggml_fp16_t * f = (const ggml_fp16_t *) t_f16->data;
        const int32_t     * p = (const int32_t *) t_pos->data;
        const auto & cells = kv.get_cells(seqs[0]);

        for (uint32_t s = 0; s < n_slices; ++s) {
            const int32_t * keys  = p + s*ne0_pos;
            const int32_t * qkeys = keys + n_rows;
            for (int64_t c = n_rows + n_tps; c < ne0_pos; ++c) {
                GGML_ASSERT(keys[c] == -1);
            }
            for (int64_t c = 0; c < n_rows; ++c) {
                const int32_t j = rows[s*n_rows + c];
                n_pad   += j < 0;
                n_other += j >= 0 && !cells.seq_has(j, seqs[s]);
            }
            for (uint32_t t = 0; t < n_tps; ++t) {
                const uint32_t i = s*n_tps + t;
                for (int64_t c = 0; c < n_rows; ++c) {
                    const float fv = ggml_fp16_to_fp32(f[(s*n_tps + t)*n_rows + c]);
                    GGML_ASSERT(fv == 0.0f || fv == -INFINITY);
                    const bool vis_f16 = fv == 0.0f;
                    const bool vis_pos = keys[c] >= 0 && keys[c] <= qkeys[t];
                    if (vis_f16 != vis_pos) {
                        const int32_t j = rows[s*n_rows + c];
                        fprintf(stderr, "FAIL: trial %d 2d=%d uniform=%d slice %u token %u row %ld (cell %d): f16 %d pos %d (key %d qkey %d)\n",
                                trial, is_2d, uniform, s, t, (long) c, j, vis_f16, vis_pos, keys[c], qkeys[t]);
                        return 1;
                    }
                    const int32_t j = rows[s*n_rows + c];
                    if (is_2d && !uniform && j >= 0 && !cells.is_empty(j) && cells.seq_has(j, seqs[s]) && cells.pos_get(j) == tu.ub.pos[i]) {
                        ++n_eq_ext;
                    }
                    ++n_checked;
                }
            }
        }

        // flash attention over the rows with both masks
        std::vector<ggml_fp16_t> v_f16(f, f + ggml_nelements(t_f16));
        std::vector<int32_t>     v_pos(p, p + ggml_nelements(t_pos));
        for (ggml_backend_t be : backends) {
            const fa_case & fc = fa_cases[trial % (sizeof(fa_cases)/sizeof(fa_cases[0]))];
            if (!run_fa(be, fc, kv_size, n_rows, n_tps, n_slices, rows, v_f16, v_pos, ne0_pos, rng)) {
                ++n_fa_skip;
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        ++n_trials;
        n_2d += is_2d;
    }

    for (ggml_backend_t be : backends) {
        ggml_backend_free(be);
    }

    printf("test-fa-pos-mask-rows: %d trials (%d 2D), %lld mask entries equal, %d equal-position 2D pairs, %d padding rows, %d other-sequence rows, %d seq_cp\n",
            n_trials, n_2d, (long long) n_checked, n_eq_ext, n_pad, n_other, n_shared);
    printf("test-fa-pos-mask-rows: %d bitwise FA runs over kv_rows (I32 position mask vs F16 mask, %d with >= 64 queries and F16 K/V), %d unsupported skipped\n", g_fa_runs, g_fa_tiled, n_fa_skip);

    if (n_trials < 200 || n_2d < 80 || n_eq_ext == 0 || n_pad == 0 || n_other == 0 || g_fa_runs < n_trials || g_fa_tiled == 0) {
        fprintf(stderr, "FAIL: coverage too low\n");
        return 1;
    }

    printf("test-fa-pos-mask-rows: PASS\n");

    llama_backend_free();
    return 0;
}
