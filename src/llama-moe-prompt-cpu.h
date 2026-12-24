// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "llama-moe-cache.h"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

// LLAMA_MOE_PROMPT_CPU=1 (default off): the CPU computes part of the uncached experts of a prompt ubatch (more than llama_moe_cache::n_small_max tokens)
//
// Without it, every uncached expert that at least one token of the ubatch (or of a layer-major group) selects is uploaded, also for a few tokens.
// With it, once the routing of a layer is known, the uncached experts with the fewest tokens go to the CPU, as many as it finishes while the
// others are uploaded. The scheduler already stops at each expert tensor of a layer, the switch adds one stop before them and one after:
//   ids of the matmuls = get_rows(map, selected)      the copy callback of map picks the experts: -1 for those of the CPU, which are not uploaded
//   output of the layer += get_rows(rows, row)        the copy callback of rows waits for the CPU and uploads the rows of the tokens it had
// Memory: rows on the device ((LLAMA_MOE_PROMPT_CPU_ROWS + 1)*n_embd floats) and the expert input of a group in host memory.
// LLAMA_MOE_PROMPT_CPU_ROWS=N     most tokens per layer and group with experts on the CPU (default 16384, at most a batch)
// LLAMA_MOE_PROMPT_CPU_MAX=N      longest prompt of a layer-major group that is shared (default: from the link and the uncached experts)
// LLAMA_MOE_PROMPT_CPU_THREADS=N  default: the batch threads of the context
// LLAMA_MOE_PROMPT_CPU_KEEP=0     the default; 1: the experts that the MoE cache would admit at the end of the prompt are uploaded, not computed
// LLAMA_MOE_PROMPT_CPU_CACHED_MAX=N  percent of the experts in the MoE cache from which all prompts run without it (default 60). RTX 5060 Ti, one
//                                 model: 4K prompts 1.13x to 1.16x with 47% cached, 0.93x to 0.95x with 77% cached
// LLAMA_MOE_PROMPT_CPU_LINK_GBPS, LLAMA_MOE_PROMPT_CPU_COST: the two speeds of the plan, else measured once per context
// LLAMA_MOE_PROMPT_CPU_ADAPT=N    split layers of each prompt size whose times correct the plan before it is kept (default 6, 0 = none)
// LLAMA_MOE_PROMPT_CPU_GRID=N     steps per power of two to which measured speeds are rounded (default 4)
// LLAMA_MOE_PROMPT_CPU_LOG=1      the times of every split layer
// LLAMA_MOE_PROMPT_CPU_FORCE=N    for tests: every uncached expert with at most N tokens, whatever it costs

// what the split of a layer costs, in ms: the experts are sorted by their number of tokens, ascending
struct llama_moe_prompt_cpu_cost {
    double upload     = 0.0; // of one expert
    double cpu_expert = 0.0; // of one expert on the CPU: its weights from RAM
    double cpu_token  = 0.0; // of one token of one expert on the CPU
    double row        = 0.0; // of the upload of one result row
    double start      = 0.0; // until the CPU has the input of the experts
};

// the number of experts (a prefix of n_tokens) for the CPU: the one with the smallest max(CPU, uploads), 0 if it saves less than a tenth
// n_more: other experts that are uploaded in any case
size_t llama_moe_prompt_cpu_split(const std::vector<int32_t> & n_tokens, const llama_moe_prompt_cpu_cost & cost, size_t n_more = 0);

class llama_moe_prompt_cpu {
public:
    // nullptr if the switch is off or the MoE cache holds cached_frac of the experts, too many for a gain
    static std::unique_ptr<llama_moe_prompt_cpu> create(double cached_frac);
    ~llama_moe_prompt_cpu();

    // the ids for the matmuls of the experts, nullptr if the layer stays as it is
    ggml_tensor * build_ids(const llm_graph_context & g, const llama_moe_cache & cache, const llama_moe_cache_layer & layer, ggml_tensor * selected,
            ggml_tensor * cur, ggml_tensor * weights, llama_moe_cache_build_experts_t build, void * user_data);

    // adds the part of the CPU to the output of the layer
    ggml_tensor * build_out(const llm_graph_context & g, const llama_moe_cache & cache, int32_t il, ggml_tensor * ids, ggml_tensor * out);

    // the scheduler forgets the backends set by build_ids and build_out when it is reset (a prompt group that is split for memory): set
    // them again before graph is allocated, else the host looks up the rows and the maps, which only the copies on the device hold
    void pin(ggml_backend_sched_t sched, ggml_cgraph * graph) const;

    // the tokens that the graphs built from now on may give rows to: the CPU's output takes n_embd floats of device memory for each. A ubatch is the
    // default, a layer-major group sets its own size while its graphs are built and restores it
    void set_rows(int64_t n_tokens);

    // the longest prompt that waits for the routing and shares its experts, a longer one streams them (LLAMA_MOE_PROMPT_PIPELINE).
    // upload_bytes: the experts that the MoE cache does not hold
    int64_t max_tokens(double upload_bytes) const;

    // the two copies of a layer
    bool is_input(const ggml_tensor * t) const;

    // the experts that the MoE cache admits from the copy of a graph: none, by the routing of its last ubatch, by the stored counts
    enum seed_mode { SEED_NONE, SEED_LAST, SEED_COUNTS };

    // in the copy callback, true if src is one of them. routed: the callback uploads only the routed experts
    bool copy(llama_moe_cache & cache, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, bool routed, seed_mode seed);

    // the CPU reads its input from the device: before the device computes the split that may reuse that memory
    void wait_input();

    // the tokens of the experts of w that the last split left to the CPU, 0 for the others, or nullptr
    const std::vector<int32_t> * left_out(const ggml_tensor * w) const;

    // an expert tensor of the layer whose map src is, else nullptr
    const ggml_tensor * map_weight(const ggml_tensor * src) const;

    // the ids for the matmuls of the first ubatch in the split that reads dst, the copy of a map
    static ggml_tensor * map_ids(const ggml_tensor * dst, ggml_cgraph * graph);

private:
    llama_moe_prompt_cpu();
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// in llama-moe-cache.cpp: copies t and its sources, host weights and the tensors in map stay, nullptr if one is not in host memory
ggml_tensor * llama_moe_prompt_cpu_copy_graph(ggml_context * ctx, ggml_tensor * t, std::unordered_map<const ggml_tensor *, ggml_tensor *> & map);
