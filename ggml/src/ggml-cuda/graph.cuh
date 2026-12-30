// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

// CUDA graph capture and concurrent stream state, only needed by ggml-cuda.cu and fusion.cu

#include "common-context.cuh"

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef USE_CUDA_GRAPH
// cudaGraphExecUpdate keeps stale kernel cluster dims (cuBLAS sm90), re-instantiate when they change
// TODO: add a test, fails on H100 (driver 590.48.01, CUDA runtime 12.9.79, cuBLAS 12.9.1.4) for F16 MUL_MAT with
//       ne01 1200 <-> 1040 (k=768, n=1024) between graph updates, see https://github.com/ggml-org/llama.cpp/pull/31284
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
#define USE_CUDA_GRAPH_CLUSTER_CHECK
#endif

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
// cluster dims of a clustered kernel node
struct ggml_cuda_graph_cluster {
    size_t   node;
    uint32_t x, y, z;

    bool operator==(const ggml_cuda_graph_cluster & other) const {
        return node == other.node && x == other.x && y == other.y && z == other.z;
    }
};
#endif

struct ggml_cuda_graph_instance {
    cudaGraphExec_t handle = nullptr;
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters;
#endif

    operator cudaGraphExec_t() const { return handle; }
};
#endif // USE_CUDA_GRAPH

struct ggml_cuda_graph {
#ifdef USE_CUDA_GRAPH
    ~ggml_cuda_graph() {
        for (cudaGraphExec_t instance : instances) {
            CUDA_CHECK(cudaGraphExecDestroy(instance));
        }
    }
    // the ggml graph is captured as a series of CUDA graphs, so the GPU can run one chunk while the next is enqueued
    std::vector<ggml_cuda_graph_instance> instances;
    size_t num_nodes = 0;
    std::vector<cudaGraphNode_t> nodes;
    bool disable_due_to_gpu_arch = false;
    bool disable_due_to_uma = false; // HIP + GGML_CUDA_ENABLE_UNIFIED_MEMORY (see ggml_cuda_graph_set_enabled)
    bool warmup_complete = false;
    uint64_t uid = 0;
    int64_t last_used_time = 0;
    int64_t oom_time = 0; // when a capture of this graph last found no memory, 0: never
    struct node_properties {
        ggml_tensor node;
        void *   node_src_data_ptrs[GGML_MAX_SRC];
        int64_t  node_src_ne[GGML_MAX_SRC][GGML_MAX_DIMS];
        size_t   node_src_nb[GGML_MAX_SRC][GGML_MAX_DIMS];
        // GGML_CUDA_GRAPH_STABLE: the src types, since F16 and BF16 (or Q3_K and IQ3_S) sources have the same ne and nb, so a
        // capture for one type would match the other; zero with GGML_CUDA_GRAPH_STABLE=0, as before
        int32_t  node_src_type[GGML_MAX_SRC];
        void *   extra_data;
    };
    std::vector<node_properties> node_props;

    // GGML_CUDA_GRAPH_STABLE (on by default, =0 for the previous behaviour): earlier captures of this graph, each with the node
    // properties it was captured for, so a graph whose properties return to an earlier state (the next request at the same KV
    // size, a verify width used again) is replayed instead of run eagerly and captured again
    struct stable_variant {
        std::vector<ggml_cuda_graph_instance> instances;
        std::vector<node_properties>          node_props;
    };
    struct stable_state {
        std::vector<stable_variant>  variants;        // least recently used first
        std::vector<node_properties> stash;           // node_props before the current change, while instances still hold their capture
        bool                         stashed  = false;
        bool                         match    = false; // instances hold the capture of node_props
        int64_t                      n_stable = 0;     // evaluations since the last change of the properties
        std::vector<uint64_t>        recent;          // hashes of properties recently run eagerly, to catch graphs that alternate
        std::vector<std::pair<uint64_t, int>> seen;   // fingerprint -> times it became current, least recent first
        int                          cur_seen = 0;    // that count for the current properties

        ~stable_state() {
            for (stable_variant & v : variants) {
                for (ggml_cuda_graph_instance & inst : v.instances) {
                    CUDA_CHECK(cudaGraphExecDestroy(inst.handle));
                }
            }
        }
    };
    stable_state stable;

    // nodes of all executables this graph holds
    size_t n_captured_nodes() const {
        size_t n = instances.empty() ? 0 : node_props.size();
        for (const stable_variant & v : stable.variants) {
            n += v.node_props.size();
        }
        return n;
    }

    bool is_enabled() const {
        static const bool disable_cuda_graphs_due_to_env = (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr);
        return !(disable_due_to_gpu_arch || disable_due_to_uma || disable_cuda_graphs_due_to_env || ggml_cuda_pool_debug_enabled());
    }
#endif
};

struct ggml_cuda_concurrent_event {
    std::vector<cudaEvent_t> join_events;
    cudaEvent_t              fork_event = nullptr;

    int                                          n_streams = 0;
    std::unordered_map<const ggml_tensor *, int> stream_mapping;

    // Original order of nodes in this concurrent region (before interleaving)
    // Used to restore grouping for fusion within streams
    std::vector<const ggml_tensor *> original_order;

    const ggml_tensor * join_node;

    // a stream whose first node reads what the main stream computes within the region: it also waits for the main stream as it is before late_node
    const ggml_tensor * late_node   = nullptr;
    int                 late_stream = 0;
    cudaEvent_t         late_event  = nullptr;
    bool                late_done   = false; // in the evaluation that runs

    int64_t miss_pass_tokens = 0; // the region runs the second expert pass of this many tokens on its own stream (GGML_CUDA_MOE_MISS_STREAM)
    bool    query_pad        = false; // attention projections past the block selection (GGML_CUDA_MIXER_STREAM_PAD)

    ggml_cuda_concurrent_event() = default;

    ggml_cuda_concurrent_event(const ggml_cuda_concurrent_event &) = delete;
    ggml_cuda_concurrent_event & operator=(const ggml_cuda_concurrent_event &) = delete;

    explicit ggml_cuda_concurrent_event(int n_streams) : n_streams(n_streams) {
        join_events.resize(n_streams);

        for (size_t i = 0; i < join_events.size(); ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&join_events[i], cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    }

    ggml_cuda_concurrent_event(ggml_cuda_concurrent_event && other) noexcept
    : join_events(std::move(other.join_events))
    , fork_event(other.fork_event)
    , n_streams(other.n_streams)
    , stream_mapping(std::move(other.stream_mapping))
    , original_order(std::move(other.original_order))
    , join_node(other.join_node)
    , late_node(other.late_node)
    , late_stream(other.late_stream)
    , late_event(other.late_event)
    , miss_pass_tokens(other.miss_pass_tokens)
    , query_pad(other.query_pad) {
        other.fork_event = nullptr;
        other.late_event = nullptr;
    }

    // 1. check if any branches write to overlapping memory ranges (except the join node)
    // 2. check whether all srcs are either within the branch or outside the nodes covered by ggml_cuda_concurrent_event
    // we assume all nodes have the same buffer
    bool is_valid() const {
        std::vector<std::vector<std::pair<int64_t, int64_t>>> write_ranges;
        write_ranges.resize(n_streams + 1);

        // get join_node's memory range to exclude from overlap checking.
        // multiple nodes can use join_node's buffer; we synchronize on the join node.
        const ggml_tensor * join_t     = join_node->view_src ? join_node->view_src : join_node;
        const int64_t       join_start = (int64_t) join_t->data;
        const int64_t       join_end   = join_start + ggml_nbytes(join_t);

        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer.
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // stream 0 is the main stream, forked streams begin from 1
            write_ranges[stream].emplace_back(t_start, t_end);
        }

        for (int i = 0; i <= n_streams; ++i) {
            // sorts first by start then by end of write range
            std::sort(write_ranges[i].begin(), write_ranges[i].end());
        }

        bool writes_overlap = false;
        bool dependent_srcs = false;
        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // check if this buffer's write data overlaps with another stream's
            std::pair<int64_t, int64_t> data_range = std::make_pair(t_start, t_end);
            for (int i = 0; i <= n_streams; ++i) {
                if (i == stream) {
                    continue;
                }
                auto it = std::lower_bound(write_ranges[i].begin(), write_ranges[i].end(), data_range);

                if (it != write_ranges[i].end()) {
                    const std::pair<int64_t, int64_t> & other = *it;

                    // std::lower_bound returns the first element where other >= data_range (lexicographically).
                    // This guarantees other.first >= data_range.first.
                    // Therefore, overlap occurs iff other.first < data_range.second
                    // (i.e., the other range starts before this range ends).
                    if (other.first < data_range.second) {
                        GGML_LOG_DEBUG("Writes overlap for %s", tensor->name);
                        writes_overlap = true;
                        break;
                    }
                }
            }

            //check if all srcs are either in branch or don't have a branch
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (!tensor->src[i]) {
                    continue;
                }

                auto it = stream_mapping.find(tensor->src[i]);

                if (it == stream_mapping.end()) {
                    continue;
                }

                if (it->second != stream) {
                    dependent_srcs = true;
                    break;
                }
            }

            if (dependent_srcs || writes_overlap) {
                break;
            }
        }

        return !writes_overlap && !dependent_srcs;
    }

    ~ggml_cuda_concurrent_event() {
        if (fork_event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(fork_event));
        }
        if (late_event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(late_event));
        }
        for (cudaEvent_t e : join_events) {
            if (e != nullptr) {
                CUDA_CHECK(cudaEventDestroy(e));
            }
        }
    }
};

struct ggml_cuda_stream_context {
    std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> concurrent_events;
    // shared expert branches, kept apart so that fusions that stand down for concurrent_events stay on
    std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> shexp_events;
    // their CUDA events, reused because every new graph is planned again
    std::vector<cudaEvent_t> spare_events;

    void reset() {
        concurrent_events.clear();
        for (auto & [node, event] : shexp_events) {
            spare_events.push_back(event.fork_event);
            spare_events.insert(spare_events.end(), event.join_events.begin(), event.join_events.end());
            event.fork_event = nullptr;
            event.join_events.clear();
            if (event.late_event != nullptr) {
                spare_events.push_back(event.late_event);
                event.late_event = nullptr;
            }
        }
        shexp_events.clear();
    }

    cudaEvent_t take_event() {
        cudaEvent_t event;
        if (spare_events.empty()) {
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        } else {
            event = spare_events.back();
            spare_events.pop_back();
        }
        return event;
    }

    ~ggml_cuda_stream_context() {
        reset();
        for (cudaEvent_t event : spare_events) {
            CUDA_CHECK(cudaEventDestroy(event));
        }
    }

    ggml_cuda_concurrent_event * fork_at(const ggml_tensor * node) {
        auto it = concurrent_events.find(node);
        if (it != concurrent_events.end()) {
            return &it->second;
        }
        it = shexp_events.find(node);
        return it != shexp_events.end() && it->second.is_valid() ? &it->second : nullptr;
    }
};
