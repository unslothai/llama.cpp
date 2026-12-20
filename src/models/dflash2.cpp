#include "models.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include "llama-impl.h"

#include <cstdlib>
#include <cstring>

static bool dflash2_conv_fuse_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("LLAMA_DFLASH2_CONV_FUSE");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

static bool dflash2_conv_backend_supported(const ggml_tensor * base) {
    if (!base || base->type != GGML_TYPE_F32 || !ggml_is_contiguous(base)) {
        return false;
    }
    if (!base->buffer) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(base->buffer);
    if (!buft || ggml_backend_buft_is_host(buft)) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        return false;
    }
    const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    return reg != nullptr && (std::strcmp(reg, "CUDA") == 0 || std::strcmp(reg, "ROCm") == 0 || std::strcmp(reg, "MUSA") == 0);
}

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();
    if (dflash2_conv_fuse_enabled()) {
        LLAMA_LOG_INFO("%s: DFlash2 conv uses the fused ggml_internal_dflash2_conv op on CPU/CUDA (LLAMA_DFLASH2_CONV_FUSE=1)\n", __func__);
    }

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }

    if (dflash2_conv_fuse_enabled() &&
            hidden->type == GGML_TYPE_F32 &&
            dynamic->type == GGML_TYPE_F32 &&
            dynamic->ne[0] == 2 * kernel_size * n_groups &&
            base->ne[0] == hidden_size && base->ne[1] == kernel_size && base->ne[2] == 2 &&
            dflash2_conv_backend_supported(base)) {
        ggml_tensor * args[] = { hidden, dynamic, base };
        ggml_tensor * res = ggml_custom_4d(ctx0, GGML_TYPE_F32, hidden_size, n_tokens, 1, 1,
                args, 3, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_dflash2_conv"));
        const int32_t op_p[4] = {
            (int32_t) n_blocks,
            (int32_t) kernel_size,
            (int32_t) group_size,
            (int32_t) side,
        };
        static_assert((GGML_INTERNAL_OP_PARAMS + 4) * sizeof(int32_t) <= GGML_MAX_OP_PARAMS,
                "ggml_internal_dflash2_conv op_params overflow");
        std::memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], op_p, sizeof(op_p));
        return res;
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx0, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx0, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        ggml_tensor * weight = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_view_4d(ctx0, weight_all, group_size, n_groups, 1, n_tokens,
                        weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2])),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    ggml_tensor * candidates;
    ggml_tensor * unary;
    if (!ggml_backend_meta_top_k(ctx0, llama_model_dflash::get_lm_head(g, model), res->t_logits, top_k, &candidates, &unary)) {
        candidates = ggml_top_k(ctx0, res->t_logits, top_k);
        auto * table = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
        unary = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, table, candidates), top_k, n_tokens);
    }

    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);

    // Everything below indexes [.., tokens_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, tokens_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, tokens_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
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

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

static bool dflash2_head_view_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("LLAMA_DFLASH2_HEAD_VIEW");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

static constexpr int32_t k_dflash2_head_vocab_max = 98304;
static constexpr size_t  k_dflash2_head_runs_max  = 8;

// Select a frequent-token vocabulary subset matching #538/#676:
// control/EOG/special tokens + short non-merged BPE tokens + BPE merge order (or SPM/UGM score order).
static std::vector<int32_t> dflash2_select_vocab(const llama_vocab & vocab, int32_t n_vocab, int32_t n_max) {
    if (n_vocab <= n_max || n_max <= 0) {
        return {};
    }

    std::vector<int32_t> ids;
    ids.reserve(n_max);
    std::vector<uint8_t> seen(n_vocab, 0);

    auto add = [&](int32_t t) {
        if (t >= 0 && t < n_vocab && !seen[t] && (int32_t) ids.size() < n_max) {
            seen[t] = 1;
            ids.push_back(t);
        }
    };

    for (int32_t t = 0; t < n_vocab; ++t) {
        const llama_token_attr attr = vocab.token_get_attr(t);
        if (vocab.is_control(t) || vocab.is_eog(t) ||
                (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
            add(t);
        }
    }

    std::vector<int32_t> ranked;
    if (vocab.get_type() == LLAMA_VOCAB_TYPE_BPE) {
        std::vector<uint8_t> merged(n_vocab, 0);
        for (const std::string & m : vocab.get_bpe_merges()) {
            const size_t sp = m.find(' ');
            if (sp == std::string::npos) {
                continue;
            }
            const llama_token t = vocab.text_to_token(m.substr(0, sp) + m.substr(sp + 1));
            if (t >= 0 && t < n_vocab && !merged[t]) {
                merged[t] = 1;
                ranked.push_back(t);
            }
        }
        for (int32_t t = 0; t < n_vocab; ++t) {
            if (!merged[t] && (vocab.token_get_attr(t) & LLAMA_TOKEN_ATTR_NORMAL)) {
                const char * txt = vocab.token_get_text(t);
                if (txt != nullptr && std::strlen(txt) <= 4) {
                    add(t);
                }
            }
        }
    } else if (vocab.get_type() == LLAMA_VOCAB_TYPE_SPM || vocab.get_type() == LLAMA_VOCAB_TYPE_UGM) {
        for (int32_t t = 0; t < n_vocab; ++t) {
            if (vocab.token_get_attr(t) & LLAMA_TOKEN_ATTR_NORMAL) {
                ranked.push_back(t);
            }
        }
        std::stable_sort(ranked.begin(), ranked.end(), [&](int32_t a, int32_t b) {
            return vocab.token_get_score(a) > vocab.token_get_score(b);
        });
    } else {
        return {};
    }

    for (size_t i = 0; i < ranked.size() && (int32_t) ids.size() < n_max; ++i) {
        add(ranked[i]);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

const llama_model_dflash::dflash2_head_view * llama_model_dflash::get_dflash2_head_view(const ggml_tensor * output) const {
    if (!dflash2_head_view_enabled() || variant != VARIANT_DFLASH2 || d2t != nullptr || output == nullptr) {
        return nullptr;
    }
    if (!output->buffer) {
        // Defer during --fit / no_alloc so reserve sizes the full fallback graph safely
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(head_view_mtx);
    if (head_view.initialized && head_view.src_w == output) {
        return head_view.usable ? &head_view : nullptr;
    }

    if (head_view.buf) {
        ggml_backend_buffer_free(head_view.buf);
        head_view.buf = nullptr;
    }
    if (head_view.ctx) {
        ggml_free(head_view.ctx);
        head_view.ctx = nullptr;
    }
    head_view.runs.clear();
    head_view.in_subset.clear();
    head_view.d2t         = nullptr;
    head_view.src_w       = output;
    head_view.initialized = true;
    head_view.usable      = false;

    const int32_t n_vocab = (int32_t) vocab.n_tokens();
    if (n_vocab <= k_dflash2_head_vocab_max || output->ne[1] < n_vocab ||
            output->ne[2] != 1 || output->ne[3] != 1 || !ggml_is_contiguous(output)) {
        return nullptr;
    }

    // Only allow plain CPU or CUDA/ROCm/MUSA device buffers (exclude Vulkan alignment constraints and repacked extra buffers)
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(output->buffer);
    if (buft == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    const bool is_plain_cpu = (buft == ggml_backend_cpu_buffer_type());
    bool backend_ok = is_plain_cpu;
    if (!backend_ok && dev != nullptr && buft == ggml_backend_dev_buffer_type(dev)) {
        const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        backend_ok = reg != nullptr && (std::strcmp(reg, "CUDA") == 0 || std::strcmp(reg, "ROCm") == 0 || std::strcmp(reg, "MUSA") == 0);
    }
    if (!backend_ok) {
        return nullptr;
    }

    const std::vector<int32_t> ids = dflash2_select_vocab(vocab, n_vocab, k_dflash2_head_vocab_max);
    if (ids.empty()) {
        return nullptr;
    }

    std::vector<std::pair<int64_t, int64_t>> runs;
    int64_t run_beg = ids[0];
    int64_t run_len = 1;
    for (size_t i = 1; i < ids.size(); ++i) {
        if (ids[i] == run_beg + run_len) {
            ++run_len;
        } else {
            runs.emplace_back(run_beg, run_len);
            run_beg = ids[i];
            run_len = 1;
        }
    }
    runs.emplace_back(run_beg, run_len);

    if (runs.empty() || runs.size() > k_dflash2_head_runs_max) {
        LLAMA_LOG_INFO("%s: DFlash2 head view skipped (%zu contiguous runs > %zu)\n",
                __func__, runs.size(), k_dflash2_head_runs_max);
        return nullptr;
    }

    ggml_init_params p = {
        /* .mem_size   = */ ggml_tensor_overhead() * 4,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(p);
    if (!ctx) {
        return nullptr;
    }
    ggml_tensor * d2t_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) ids.size());
    ggml_set_name(d2t_t, "dflash2_head_d2t");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) {
        ggml_free(ctx);
        return nullptr;
    }
    ggml_backend_tensor_set(d2t_t, ids.data(), 0, ids.size() * sizeof(int32_t));

    head_view.runs = std::move(runs);
    head_view.in_subset.assign(n_vocab, 0);
    for (int32_t id : ids) {
        head_view.in_subset[id] = 1;
    }
    head_view.d2t    = d2t_t;
    head_view.ctx    = ctx;
    head_view.buf    = buf;
    head_view.usable = true;

    LLAMA_LOG_INFO("%s: DFlash2 draft head restricted to %zu of %d tokens via %zu zero-copy views on %s (%.2f MiB index map, 0 MiB weight copy)\n",
            __func__, ids.size(), n_vocab, head_view.runs.size(),
            ggml_backend_buft_name(buft), (double) (ids.size() * sizeof(int32_t)) / (1024.0 * 1024.0));

    return &head_view;
}

int32_t llama_model_dflash::dflash2_head_n_outside(const llama_token * tokens, int32_t n_tokens) const {
    if (!dflash2_head_view_enabled() || tokens == nullptr || n_tokens <= 0) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(head_view_mtx);
    if (!head_view.initialized || !head_view.usable) {
        return -1;
    }
    const int32_t n_vocab = (int32_t) head_view.in_subset.size();
    int32_t n_out = 0;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const llama_token t = tokens[i];
        if (t < 0 || t >= n_vocab || !head_view.in_subset[t]) {
            ++n_out;
        }
    }
    return n_out;
}

// Fast path for LLAMA_DFLASH2_HEAD_VIEW=1:
//   1. Skips dead anchor position 0 before output.weight projection, top-k, and selector gate.
//   2. Uses zero-copy contiguous row views of output.weight (0 MiB weight copy) when allowed and within subset.
//   3. Skips no-op scale(1.0f) and ranks reduced-vocab logits directly without 248K scatter/fill.
//   4. Leaves res->t_logits = nullptr (DFlash2 only reads res->t_h_nextn).
static void build_dflash2_head_and_selector_fast(
        llama_model_dflash::graph_dflash2 & g,
        const llama_model_dflash          & model,
        ggml_tensor                       * cur,
        ggml_tensor                       * tokens) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;
    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);

    if (!tokens) {
        g.build_logits(cur);
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size       = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used         = top_k + top_k * top_k;

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size <= 1) {
        packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
        g.cb(packed, "dflash2_lattice", -1);
        res->t_h_nextn = packed;
        res->t_logits  = nullptr;
        ggml_build_forward_expand(g.gf, packed);
        return;
    }

    const int64_t n_act_blk = block_size - 1;
    const int64_t n_active  = n_act_blk * n_blocks;

    // Extract active rows (positions 1..block_size-1 per block), skipping dead anchor position 0.
    // For n_blocks == 1 this is a zero-copy contiguous view.
    ggml_tensor * cur_act = nullptr;
    if (n_blocks == 1) {
        cur_act = ggml_view_2d(ctx0, cur, n_embd, n_act_blk, cur->nb[1], cur->nb[1]);
    } else {
        ggml_tensor * cur_v = ggml_view_3d(ctx0, cur, n_embd, n_act_blk, n_blocks,
                cur->nb[1], cur->nb[1] * tokens_per_block, cur->nb[1]);
        cur_act = ggml_cont_2d(ctx0, cur_v, n_embd, n_active);
    }

    ggml_tensor * output  = llama_model_dflash::get_lm_head(g, model);
    ggml_tensor * logits  = nullptr;
    ggml_tensor * d2t_map = nullptr;

    const llama_model_dflash::dflash2_head_view * hv = nullptr;
    if (!model.d2t && !g.cparams.dflash2_head_full &&
            g.get_weight_scale(output) == nullptr &&
            g.get_input_scale(output) == nullptr &&
            g.loras->empty()) {
        hv = model.get_dflash2_head_view(output);
    }

    if (hv != nullptr) {
        ggml_tensor * cur_mm = g.build_hadamard_input(output, cur_act);
        for (const auto & [first, n_rows] : hv->runs) {
            ggml_tensor * rows = ggml_view_2d(ctx0, output, output->ne[0], n_rows,
                    output->nb[1], (size_t) first * output->nb[1]);
            ggml_tensor * part = ggml_mul_mat_ext(ctx0, rows, cur_mm, nullptr, nullptr);
            if (output->type == GGML_TYPE_NVFP4) {
                ggml_prec_set_acc(part, GGML_PREC_BF16);
            }
            g.prec_policy.apply(part, output);
            logits = logits == nullptr ? part : ggml_concat(ctx0, logits, part, 0);
        }
        d2t_map = hv->d2t;
    } else {
        logits = g.build_lora_mm(output, cur_act);
        if (!model.d2t && logits->ne[0] > (int64_t) model.vocab.n_tokens()) {
            logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, model.vocab.n_tokens(), logits->ne[1], logits->nb[1], 0));
        }
        if (model.d2t) {
            d2t_map = model.d2t;
        }
    }

    if (hparams.f_logit_scale != 0.0f && hparams.f_logit_scale != 1.0f) {
        logits = ggml_scale(ctx0, logits, hparams.f_logit_scale);
    }
    if (hparams.f_final_logit_softcapping > 0.0f && !hparams.dflash_softcap_post) {
        logits = ggml_scale(ctx0, logits, 1.0f / hparams.f_final_logit_softcapping);
        logits = ggml_tanh(ctx0, logits);
        logits = ggml_scale(ctx0, logits, hparams.f_final_logit_softcapping);
    }

    ggml_tensor * ranked;
    ggml_tensor * unary;
    if (!ggml_backend_meta_top_k(ctx0, output, logits, top_k, &ranked, &unary)) {
        ranked = ggml_top_k(ctx0, logits, top_k);
        auto * table = ggml_reshape_3d(ctx0, logits, 1, logits->ne[0], n_active);
        unary = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, table, ranked), top_k, n_active);
    }

    ggml_tensor * candidates = ranked;
    if (d2t_map != nullptr) {
        ggml_tensor * d2t_i32 = d2t_map->type == GGML_TYPE_I32 ? d2t_map : ggml_cast(ctx0, d2t_map, GGML_TYPE_I32);
        candidates = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, d2t_i32, 1, d2t_i32->ne[0]),
                        ggml_reshape_1d(ctx0, ranked, top_k * n_active)),
                top_k, n_active);
    }

    ggml_tensor * gate = g.build_lora_mm(model.dflash_selector_hidden, cur_act);

    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, n_act_blk, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, n_act_blk, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  n_act_blk, n_blocks);

    auto score_run = [&](int64_t beg_act, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_act * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_act * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_act * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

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

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    res->t_logits  = nullptr;
    ggml_build_forward_expand(g.gf, packed);
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * cur        = build_layers(inp_tokens);

    if (dflash2_head_view_enabled()) {
        build_dflash2_head_and_selector_fast(*this, static_cast<const llama_model_dflash &>(model), cur, inp_tokens);
        return;
    }

    build_logits(cur);

    build_dflash2_selector(*this, model, inp_tokens);
}
