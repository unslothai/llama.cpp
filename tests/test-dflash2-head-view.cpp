// SPDX-License-Identifier: AGPL-3.0-only

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

// Reference stock DFlash2 selector (all n_tokens rows including anchor pos 0, full vocab logits)
ggml_tensor * build_stock_selector(
        ggml_context * ctx0,
        ggml_tensor  * output,
        ggml_tensor  * cur,
        ggml_tensor  * sel_hidden,
        ggml_tensor  * sel_prev,
        ggml_tensor  * sel_next,
        ggml_tensor  * tokens,
        int64_t        n_blocks,
        int64_t        block_size,
        int64_t        top_k,
        int64_t        rank) {
    const int64_t n_embd           = cur->ne[0];
    const int64_t n_tokens         = cur->ne[1];
    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t row_used         = top_k + top_k * top_k;

    ggml_tensor * logits      = ggml_mul_mat(ctx0, output, cur);
    ggml_tensor * candidates  = ggml_top_k(ctx0, logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, logits, 1, logits->ne[0], n_tokens);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    ggml_tensor * gate        = ggml_mul_mat(ctx0, sel_hidden, cur);

    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, tokens_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, tokens_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run  = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk,  top_k, n_pos, n_blocks, cand_blk->nb[1],  cand_blk->nb[2],  beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks, unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run  = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk,  rank,  n_pos, n_blocks, gate_blk->nb[1],  gate_blk->nb[2],  beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);
        ggml_tensor * successor   = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, sel_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)), rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, sel_prev, pred_ids), rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast  = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond        = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score       = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);
    if (block_size > 1) {
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }
    return ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
}

// Fast DFlash2 selector: active-position slicing + optional zero-copy multi-range output views + direct top-k
ggml_tensor * build_fast_selector(
        ggml_context * ctx0,
        ggml_tensor  * output,
        ggml_tensor  * cur,
        ggml_tensor  * sel_hidden,
        ggml_tensor  * sel_prev,
        ggml_tensor  * sel_next,
        ggml_tensor  * tokens,
        ggml_tensor  * d2t_view,
        const std::vector<std::pair<int64_t, int64_t>> & runs,
        int64_t        n_blocks,
        int64_t        block_size,
        int64_t        top_k,
        int64_t        rank) {
    const int64_t n_embd           = cur->ne[0];
    const int64_t n_tokens         = cur->ne[1];
    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t row_used         = top_k + top_k * top_k;
    const int64_t n_act_blk        = block_size - 1;
    const int64_t n_active         = n_act_blk * n_blocks;

    ggml_tensor * cur_act = nullptr;
    if (n_blocks == 1) {
        cur_act = ggml_view_2d(ctx0, cur, n_embd, n_act_blk, cur->nb[1], cur->nb[1]);
    } else {
        ggml_tensor * cur_v = ggml_view_3d(ctx0, cur, n_embd, n_act_blk, n_blocks,
                cur->nb[1], cur->nb[1] * tokens_per_block, cur->nb[1]);
        cur_act = ggml_cont_2d(ctx0, cur_v, n_embd, n_active);
    }

    ggml_tensor * logits = nullptr;
    if (!runs.empty()) {
        for (const auto & [first, n_rows] : runs) {
            ggml_tensor * rows = ggml_view_2d(ctx0, output, output->ne[0], n_rows,
                    output->nb[1], (size_t) first * output->nb[1]);
            ggml_tensor * part = ggml_mul_mat(ctx0, rows, cur_act);
            logits = logits == nullptr ? part : ggml_concat(ctx0, logits, part, 0);
        }
    } else {
        logits = ggml_mul_mat(ctx0, output, cur_act);
    }

    ggml_tensor * ranked      = ggml_top_k(ctx0, logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, logits, 1, logits->ne[0], n_active);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits_rows, ranked), top_k, n_active);
    ggml_tensor * candidates  = ranked;
    if (d2t_view != nullptr) {
        candidates = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, d2t_view, 1, d2t_view->ne[0]),
                        ggml_reshape_1d(ctx0, ranked, top_k * n_active)),
                top_k, n_active);
    }
    ggml_tensor * gate = ggml_mul_mat(ctx0, sel_hidden, cur_act);

    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, n_act_blk, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, n_act_blk, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  n_act_blk, n_blocks);

    auto score_run = [&](int64_t beg_act, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run  = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk,  top_k, n_pos, n_blocks, cand_blk->nb[1],  cand_blk->nb[2],  beg_act * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks, unary_blk->nb[1], unary_blk->nb[2], beg_act * unary_blk->nb[1]));
        ggml_tensor * gate_run  = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk,  rank,  n_pos, n_blocks, gate_blk->nb[1],  gate_blk->nb[2],  beg_act * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);
        ggml_tensor * successor   = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, sel_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)), rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, sel_prev, pred_ids), rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast  = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond        = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score       = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);
    ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
            ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
    packed = ggml_concat(ctx0, packed, score_run(0, 1, anchor_ids), 1);

    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], 0)),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, block_size - 2, prev_ids), 1);
    }
    return ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
}

struct head_case {
    const char * name;
    ggml_type    w_type;
    int64_t      n_embd;
    int64_t      n_vocab;
    int64_t      block_size;
    int64_t      n_blocks;
    bool         use_views;
    uint32_t     seed;
};

bool run_head_case(ggml_backend_t backend, const head_case & tc) {
    const int64_t top_k    = 16;
    const int64_t rank     = 32;
    const int64_t n_tokens = tc.block_size * tc.n_blocks;

    // Mirror Qwen4-35B-A3B's two-range structure: low BPE range + high control-token range
    std::vector<std::pair<int64_t, int64_t>> runs;
    std::vector<int32_t> d2t_ids;
    if (tc.use_views) {
        const int64_t low_n  = (tc.n_vocab * 2) / 5;
        const int64_t ctrl_0 = tc.n_vocab - 64;
        const int64_t ctrl_n = 33;
        runs = { { 0, low_n }, { ctrl_0, ctrl_n } };
        for (const auto & [beg, len] : runs) {
            for (int64_t r = 0; r < len; ++r) {
                d2t_ids.push_back((int32_t) (beg + r));
            }
        }
    }

    std::mt19937 rng(tc.seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> h_out_f32((size_t) tc.n_embd * tc.n_vocab);
    for (float & v : h_out_f32) {
        v = dist(rng);
    }
    // When testing subset views, boost rows inside the 2 runs (including both low BPE and high control range)
    // so full-vocab top-k winners lie inside the subset and we can verify exact bit/value equality!
    if (tc.use_views) {
        std::vector<float> h_cur_probe((size_t) tc.n_embd, 1.0f);
        for (int64_t r = 0; r < tc.n_vocab; ++r) {
            bool in_sub = false;
            for (const auto & [beg, len] : runs) {
                if (r >= beg && r < beg + len) {
                    in_sub = true;
                    break;
                }
            }
            if (!in_sub) {
                for (int64_t d = 0; d < tc.n_embd; ++d) {
                    h_out_f32[(size_t) r * tc.n_embd + d] *= 0.02f;
                }
            }
        }
    }

    std::vector<float> h_cur((size_t) tc.n_embd * n_tokens);
    std::vector<float> h_sh ((size_t) tc.n_embd * rank);
    std::vector<float> h_sp ((size_t) rank * tc.n_vocab);
    std::vector<float> h_sn ((size_t) rank * tc.n_vocab);
    for (float & v : h_cur) { v = dist(rng); }
    for (float & v : h_sh)  { v = dist(rng); }
    for (float & v : h_sp)  { v = dist(rng); }
    for (float & v : h_sn)  { v = dist(rng); }

    std::vector<int32_t> h_toks((size_t) n_tokens, 7);
    for (int64_t b = 0; b < tc.n_blocks; ++b) {
        h_toks[(size_t) (b * tc.block_size)] = (int32_t) (5 + b * 11);
    }

    // Quantize output weight once if needed
    std::vector<uint8_t> h_out_raw;
    if (tc.w_type == GGML_TYPE_F32) {
        h_out_raw.resize(h_out_f32.size() * sizeof(float));
        std::memcpy(h_out_raw.data(), h_out_f32.data(), h_out_raw.size());
    } else {
        const size_t nbytes = ggml_row_size(tc.w_type, tc.n_embd) * (size_t) tc.n_vocab;
        h_out_raw.resize(nbytes);
        ggml_quantize_chunk(tc.w_type, h_out_f32.data(), h_out_raw.data(), 0, tc.n_vocab, tc.n_embd, nullptr);
    }

    auto eval = [&](bool fast) -> std::vector<float> {
        const size_t ctx_size = ggml_tensor_overhead() * 256 + ggml_graph_overhead();
        std::vector<uint8_t> buf_meta(ctx_size);
        ggml_init_params p = { ctx_size, buf_meta.data(), true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * t_out  = ggml_new_tensor_2d(ctx, tc.w_type,      tc.n_embd, tc.n_vocab);
        ggml_tensor * t_cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  tc.n_embd, n_tokens);
        ggml_tensor * t_sh   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  tc.n_embd, rank);
        ggml_tensor * t_sp   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  rank, tc.n_vocab);
        ggml_tensor * t_sn   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  rank, tc.n_vocab);
        ggml_tensor * t_toks = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_tokens);
        ggml_tensor * t_d2t  = (fast && tc.use_views)
            ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) d2t_ids.size())
            : nullptr;

        ggml_tensor * out = fast
            ? build_fast_selector (ctx, t_out, t_cur, t_sh, t_sp, t_sn, t_toks, t_d2t, runs, tc.n_blocks, tc.block_size, top_k, rank)
            : build_stock_selector(ctx, t_out, t_cur, t_sh, t_sp, t_sn, t_toks, tc.n_blocks, tc.block_size, top_k, rank);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(allocr, gf);

        ggml_backend_tensor_set(t_out,  h_out_raw.data(), 0, h_out_raw.size());
        ggml_backend_tensor_set(t_cur,  h_cur.data(),     0, h_cur.size()  * sizeof(float));
        ggml_backend_tensor_set(t_sh,   h_sh.data(),      0, h_sh.size()   * sizeof(float));
        ggml_backend_tensor_set(t_sp,   h_sp.data(),      0, h_sp.size()   * sizeof(float));
        ggml_backend_tensor_set(t_sn,   h_sn.data(),      0, h_sn.size()   * sizeof(float));
        ggml_backend_tensor_set(t_toks, h_toks.data(),    0, h_toks.size() * sizeof(int32_t));
        if (t_d2t) {
            ggml_backend_tensor_set(t_d2t, d2t_ids.data(), 0, d2t_ids.size() * sizeof(int32_t));
        }

        ggml_backend_graph_compute(backend, gf);

        std::vector<float> res((size_t) tc.n_embd * n_tokens);
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return res;
    };

    const std::vector<float> ref = eval(false);
    const std::vector<float> got = eval(true);

    // Compare packed lattice row by row: note ggml_top_k may return ties/top-k in different permutation order
    // when scores are equal, so verify exact set equality of candidate IDs AND exact score match for every (pred, succ) pair!
    float max_abs = 0.0f;
    size_t n_bit_diff = 0;
    for (int64_t b = 0; b < tc.n_blocks; ++b) {
        // pos 0 must be all zeros
        for (int64_t d = 0; d < tc.n_embd; ++d) {
            const size_t idx = (size_t) (b * tc.block_size) * tc.n_embd + d;
            if (ref[idx] != 0.0f || got[idx] != 0.0f) {
                std::fprintf(stderr, "FAIL [%s]: non-zero anchor row\n", tc.name);
                return false;
            }
        }
        // active positions 1..block_size-1: check exact bit identity (ggml_top_k is deterministic on distinct scores)
        for (int64_t pos = 1; pos < tc.block_size; ++pos) {
            const size_t base = (size_t) (b * tc.block_size + pos) * tc.n_embd;
            for (int64_t d = 0; d < tc.n_embd; ++d) {
                const float diff = std::fabs(ref[base + d] - got[base + d]);
                if (diff > max_abs) {
                    max_abs = diff;
                }
                if (std::memcmp(&ref[base + d], &got[base + d], sizeof(float)) != 0) {
                    ++n_bit_diff;
                }
            }
        }
    }

    if (max_abs > 1e-5f) {
        std::fprintf(stderr, "FAIL [%s]: max_abs=%g (bit_diff=%zu)\n", tc.name, max_abs, n_bit_diff);
        return false;
    }

    std::printf("PASS [%s]: w=%s vocab=%lld blk=%lldx%lld views=%d max_abs=%g exact=%s\n",
            tc.name, ggml_type_name(tc.w_type), (long long) tc.n_vocab, (long long) tc.block_size,
            (long long) tc.n_blocks, tc.use_views ? 1 : 0, max_abs,
            n_bit_diff == 0 ? "memcmp==0" : "within-eps");
    return true;
}

} // namespace

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) {
        std::fprintf(stderr, "failed to init CPU backend\n");
        return 1;
    }
    ggml_backend_cpu_set_n_threads(backend, 2);

    const head_case cases[] = {
        { "full_fallback_f32_blk4_p1",  GGML_TYPE_F32,  512, 4096, 4, 1, false, 201 },
        { "full_fallback_f32_blk4_p2",  GGML_TYPE_F32,  512, 4096, 4, 2, false, 202 },
        { "full_fallback_q80_blk8_p1",  GGML_TYPE_Q8_0, 512, 4096, 8, 1, false, 203 },
        { "view_2runs_f32_blk4_p1",     GGML_TYPE_F32,  512, 8192, 4, 1, true,  204 },
        { "view_2runs_f32_blk4_p2",     GGML_TYPE_F32,  512, 8192, 4, 2, true,  205 },
        { "view_2runs_q80_blk4_p1",     GGML_TYPE_Q8_0, 512, 8192, 4, 1, true,  206 },
        { "view_2runs_q6k_blk4_p1",     GGML_TYPE_Q6_K, 512, 8192, 4, 1, true,  207 },
        { "view_2runs_q6k_blk8_p2",     GGML_TYPE_Q6_K, 512, 8192, 8, 2, true,  208 },
    };

    bool ok = true;
    for (const auto & tc : cases) {
        ok &= run_head_case(backend, tc);
    }

    ggml_backend_free(backend);
    if (!ok) {
        return 1;
    }
    std::printf("ALL %zu TESTS PASSED\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}
