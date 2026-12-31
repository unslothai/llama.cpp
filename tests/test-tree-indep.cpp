// SPDX-License-Identifier: AGPL-3.0-only
// Independent check of common_sampler_sample_and_accept_tree(): arbitrary random trees and arbitrary q (not the shipped builder),
// two-sample chi2 of the first D tokens against plain one-by-one sampling, for the sampler settings that Unsloth Studio exposes.
// usage: test-tree-indep <case> [trials] [ctl]   ctl: 0 normal, 1 wrong q, 2 drawn child dropped after its value is seen (both must fail)
#define main archs_main
#include "test-llama-archs.cpp"
#undef main
#include "sampling.h"
#include "spec-tree.h"
static const int D = 3;
int main(int argc, char ** argv) {
    const std::string cs = argc > 1 ? argv[1] : "temp";
    const int n_trials = argc > 2 ? atoi(argv[2]) : 40000, ctl = argc > 3 ? atoi(argv[3]) : 0, seed0 = argc > 4 ? atoi(argv[4]) : 0;
    // GT_XTC_DECOR (read by the patched sampling.cpp of this test only): 1 = XTC gets its own seed; cases xtc_d (both arms) and xtc_stock (plain against plain, own seed only in the second arm)
    const auto decor = [&](int arm) { setenv("GT_XTC_DECOR", cs == "xtc_d" || (cs == "xtc_stock" && arm == 1) ? "1" : "0", 1); };
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR && l != GGML_LOG_LEVEL_CONT) fputs(t, stderr); }, nullptr);
    init_normal_pool(1234, 0.3f);
    auto gg = get_gguf_ctx(LLM_ARCH_MUSE_GLIMMER, false, 4);
    { // a real byte-level vocabulary, so that a grammar can be applied
        std::vector<std::string> toks; std::vector<const char *> p; std::vector<int32_t> ty;
        for (int i = 0; i < 128; ++i) { toks.push_back(i < 26 ? std::string(1, 'a' + i) : i < 52 ? std::string(1, 'A' + i - 26) : i < 62 ? std::string(1, '0' + i - 52) : i == 127 ? "<eos>" : "<u" + std::to_string(i) + ">"); ty.push_back(i == 127 ? 3 : 1); }
        for (auto & t : toks) p.push_back(t.c_str());
        gguf_set_val_str(gg.get(), "tokenizer.ggml.model", "gpt2"); gguf_set_val_str(gg.get(), "tokenizer.ggml.pre", "gpt-2");
        gguf_set_arr_str(gg.get(), "tokenizer.ggml.tokens", p.data(), p.size()); gguf_set_arr_data(gg.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ty.data(), ty.size());
        const char * mg[] = { "a b" }; gguf_set_arr_str(gg.get(), "tokenizer.ggml.merges", mg, 1);
        gguf_set_val_u32(gg.get(), "tokenizer.ggml.eos_token_id", 127); gguf_set_val_u32(gg.get(), "tokenizer.ggml.bos_token_id", 127);
    }
    auto model = get_model(gg.get(), nullptr, 1234, 0.3f, {}, LLAMA_SPLIT_MODE_LAYER);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = cp.n_threads_batch = 1; cp.swa_full = false; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp)); GGML_ASSERT(ctx);
    auto * mem = llama_get_memory(ctx.get());
    common_params_sampling sp; sp.top_k = 0; sp.top_p = 1; sp.min_p = 0; sp.temp = 1.0f; bool matched_only = false;
    if      (cs == "temp")    { sp.temp = 0.7f; sp.top_k = 12; }
    else if (cs == "muse")    { sp.top_k = 64; sp.top_p = 0.95f; }
    else if (cs == "topp")    { sp.top_p = 0.5f; }
    else if (cs == "minp")    { sp.min_p = 0.2f; sp.temp = 0.8f; }
    else if (cs == "pen")     { sp.penalty_repeat = 1.5f; sp.penalty_freq = 0.6f; sp.penalty_present = 0.8f; sp.top_k = 10; }
    else if (cs.rfind("xtc", 0) == 0)     { sp.xtc_probability = 0.5f; sp.xtc_threshold = 0.05f; sp.top_k = 10; }
    else if (cs == "typ")     { sp.typ_p = 0.6f; }
    else if (cs == "dry")     { sp.dry_multiplier = 2.0f; sp.dry_allowed_length = 1; sp.top_k = 10; }
    else if (cs == "grammar") { sp.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= ([a-h] [A-H0-4])*" }; sp.top_k = 20; }
    else if (cs == "greedy")  { sp.temp = 0.0f; matched_only = true; }
    else if (cs == "miro")    { sp.mirostat = 2; sp.mirostat_tau = 2.0f; matched_only = true; }
    else if (cs == "miro_rej"){ sp.mirostat = 2; sp.mirostat_tau = 2.0f; } // the rule the patch refuses (expected inexact)
    else { printf("unknown case\n"); return 2; }
    const auto decode = [&](common_batch & b) { GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0); };
    std::mt19937 rng(cs.size()*7919 + 11 + 1000003*seed0); std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<llama_token> prompt; common_batch b(ctx.get());
    for (int i = 0; i < 40; ++i) { prompt.push_back(rng() % 60); b.add(prompt.back(), i, 0, false); }
    decode(b);
    const llama_token id0 = rng() % 60; const int pos0 = prompt.size();
    // one row of plain logits per prefix, to give q a relation to p
    std::map<std::vector<llama_token>, int> cnt[2]; double n_tok = 0, n_step = 0, n_drawn = 0, n_fixed = 0, n_rej = 0;
    auto mk = [&](uint32_t seed) { sp.seed = seed; common_sampler_ptr s(common_sampler_init(model.get(), sp)); for (auto t : prompt) common_sampler_accept(s.get(), t, false); common_sampler_accept(s.get(), id0, false); return s; };
    std::vector<std::vector<llama_token>> seen; // tokens plain sampling likes at each depth, for realistic trees
    for (int arm = 0; arm < 2; ++arm) for (int t = 0; t < n_trials; ++t) {
        if (t == 0) { decor(arm); }
        auto s = mk(rng());
        llama_memory_seq_rm(mem, 0, pos0, -1);
        std::vector<llama_token> out; llama_token last = id0; int np = pos0;
        while ((int) out.size() < D) {
            if (arm == 0 || cs == "xtc_stock") {
                b.clear(); b.add(last, np++, 0, true); decode(b);
                last = common_sampler_sample(s.get(), ctx.get(), 0); common_sampler_accept(s.get(), last, true); out.push_back(last);
                continue;
            }
            common_draft_tree tr; tr.nodes.push_back({}); tr.nodes[0].id = last;
            const int N = 2 + rng() % 15;
            for (int v = 0; v < (int) tr.nodes.size() && (int) tr.nodes.size() < N; ++v) { // breadth-first by construction
                auto pool = [&]() { const auto & p = seen[std::min<int>(D - 1, out.size() + tr.nodes[v].depth)]; return uni(rng) < 0.85 ? p[rng() % p.size()] : (llama_token) (rng() % 127); };
                std::vector<llama_token> kids;
                if (!matched_only && uni(rng) < 0.8) {
                    std::map<llama_token, double> q; const int nq = 1 + rng() % 6; double z = 0;
                    for (int k = 0; k < nq; ++k) q[pool()] += std::pow(uni(rng), 2) + 0.01;
                    for (auto & [i, x] : q) z += x;
                    double u = uni(rng)*z; llama_token d = q.rbegin()->first; for (auto & [i, x] : q) { u -= x; if (u < 0) { d = i; break; } }
                    const bool drop = ctl == 2 && d % 2; // the value decides: breaks the rule
                    if (!drop) {
                        tr.nodes[v].drawn = tr.nodes.size(); kids.push_back(d);
                        for (auto & [i, x] : q) tr.nodes[v].q.push_back({ i, 0.0f, (float) (x/z*(ctl == 1 ? 0.5 : 1.0)) });
                    }
                }
                for (int k = rng() % 4; k > 0; --k) { const auto c = pool(); if (std::find(kids.begin(), kids.end(), c) == kids.end()) kids.push_back(c); }
                for (auto c : kids) { common_draft_tree::node n; n.id = c; n.parent = v; n.depth = tr.nodes[v].depth + 1; tr.nodes.push_back(n); }
            }
            b.clear(); for (const auto & n : tr.nodes) { b.add(n.id, np + n.depth, 0, true); b.tokens.back().tree_parent = n.parent; }
            decode(b);
            std::vector<int32_t> path; const auto ids = common_sampler_sample_and_accept_tree(s.get(), ctx.get(), 0, tr, path);
            GGML_ASSERT(ids.size() == path.size() && llama_memory_seq_keep_batch(mem, 0, path.data(), path.size()));
            for (size_t i = 1; i < path.size(); ++i) (tr.nodes[path[i - 1]].drawn == path[i] ? n_drawn : n_fixed)++;
            if (tr.nodes[path.back()].drawn >= 0) n_rej++;
            n_tok += ids.size(); n_step++; np += ids.size(); last = ids.back(); out.insert(out.end(), ids.begin(), ids.end());
        }
        out.resize(D); cnt[arm][out]++;
        if (arm == 0 && t == n_trials - 1) { seen.resize(D); for (auto & [p, c] : cnt[0]) for (int d = 0; d < D; ++d) if ((int) seen[d].size() < 4000) seen[d].insert(seen[d].end(), std::min(c, 40), p[d]); }
    }
    // paths, and marginals per depth (more power when the support is large)
    auto chi = [&](std::function<std::vector<llama_token>(const std::vector<llama_token> &)> f, const char * name) {
        std::map<std::vector<llama_token>, std::array<double, 2>> m; for (int a = 0; a < 2; ++a) for (auto & [p, c] : cnt[a]) m[f(p)][a] += c;
        double x = 0, ra = 0, rb = 0; int df = -1; for (auto & [p, c] : m) { if (c[0] + c[1] < 20) { ra += c[0]; rb += c[1]; continue; } x += (c[0]-c[1])*(c[0]-c[1])/(c[0]+c[1]); df++; }
        if (ra + rb > 10) { x += (ra-rb)*(ra-rb)/(ra+rb); df++; }
        const double z = df > 0 ? (std::cbrt(x/df) - (1 - 2.0/(9*df)))/std::sqrt(2.0/(9*df)) : (x > 0 ? 99 : 0); /* Wilson-Hilferty normal deviate */ printf("  %-8s chi2 %8.1f df %4d z %6.2f\n", name, x, df, z); return z;
    };
    printf("case %s ctl %d trials %d: tokens/step %.2f drawn %.0f fixed %.0f\n", cs.c_str(), ctl, n_trials, n_tok/n_step, n_drawn, n_fixed);
    double z = chi([](auto & p) { return p; }, "paths");
    for (int d = 0; d < D; ++d) z = std::max(z, chi([d](auto & p) { return std::vector<llama_token>{ p[d] }; }, ("tok" + std::to_string(d)).c_str()));
    printf("RESULT %s ctl%d z_max %.2f %s\n", cs.c_str(), ctl, z, z < 4.0 ? "SAME" : "DIFFERENT"); return 0;
}
