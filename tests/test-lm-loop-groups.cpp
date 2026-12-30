// SPDX-License-Identifier: AGPL-3.0-only
// Prompt groups (layer-major) for looped layers, LLAMA_MOE_LAYER_MAJOR_LOOP=1: on a mock Inkling-2-Loop model (4 physical layers, core
// [1, 3) looped 3 times = 8 MoE layer visits) a prompt of 7 ubatches read as one group gives the logits of the same prompt read ubatch
// by ubatch, also for the tokens generated after it, and every visit copies the union of the experts that its own routing asks for.
// The mock GPU backend and the model builder are those of test-moe-cache-loop-share.
#include "common.h"
#include "ggml.h"
#include "../ggml/src/ggml-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#ifdef __clang__
#pragma clang diagnostic ignored "-Wkeyword-macro"
#endif
#define private public
#include "../src/llama-moe-cache.h"
#include "../src/llama-model.h"
#include "../src/llama-context.h"
#undef private

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Deferred Multi-Stream MockGPU Backend:
//   - Separate non-host device buffer type ("MockGPU") and pinned host buffer
//     type ("MockGPU_Host"), plus ggml_backend_register_host_buffer procs so
//     moe_cache_pins::pin() exercises real mmap pinning.
//   - True deferred FIFO stream queues (stream 0 = main compute stream,
//     stream 1+ = async hardware DMA copy stream) with point-in-time event
//     snapshots, raw host-pointer reads on deferred H2D copies, and optional
//     adversarial copy-stream-first draining while Pass A is still queued on
//     main_stream.
// ---------------------------------------------------------------------------

struct MockStream;

struct MockEventData {
    MockStream * stream     = nullptr;
    uint64_t     target_seq = 0;
};

struct MockCmd {
    uint64_t              seq = 0;
    std::function<void()> fn;
};

struct MockMetrics {
    bool     recording              = false;
    bool     adversarial_copy_first = true;
    bool     inject_stale_eviction  = false;
    uint64_t main_full_syncs        = 0;
    uint64_t event_syncs            = 0;
    uint64_t copy_stream_h2d_calls  = 0;
    uint64_t copy_stream_h2d_bytes  = 0;
    uint64_t main_stream_h2d_calls  = 0;
    uint64_t main_stream_d2h_calls  = 0;
    uint64_t mul_mat_id_execs       = 0;
    uint64_t graph_compute_calls    = 0;
    uint64_t uid_key_collisions     = 0;
    uint64_t pinned_host_regs       = 0;

    std::unordered_map<uint64_t, uint64_t> key_to_uid;
    std::unordered_map<uint64_t, uint64_t> uid_to_key;

    void reset_step_counters() {
        main_full_syncs       = 0;
        event_syncs           = 0;
        copy_stream_h2d_calls = 0;
        copy_stream_h2d_bytes = 0;
        main_stream_h2d_calls = 0;
        main_stream_d2h_calls = 0;
        mul_mat_id_execs      = 0;
        graph_compute_calls   = 0;
        uid_key_collisions    = 0;
        key_to_uid.clear();
        uid_to_key.clear();
    }
};

static MockMetrics g_metrics;

static uint64_t sim_cuda_graph_key(const ggml_cgraph * cgraph) {
    if (cgraph->n_nodes == 0) {
        return 0;
    }
    uint64_t key = (uint64_t) (uintptr_t) cgraph->nodes[0];
    auto mix = [&key](uint64_t v) {
        key = (key ^ v) * 0x100000001b3ull;
    };
    mix((uint64_t) cgraph->n_nodes);
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        mix((uint64_t) cgraph->nodes[0]->ne[d]);
        mix((uint64_t) cgraph->nodes[cgraph->n_nodes - 1]->ne[d]);
    }
    return key;
}

struct MockStream {
    int                   stream_id = 0;
    bool                  is_main   = false;
    ggml_backend_t        cpu_exec  = nullptr;
    uint64_t              next_seq  = 1;
    uint64_t              done_seq  = 0;
    bool                  draining  = false;
    std::deque<MockCmd>   cmds;

    uint64_t enqueue(std::function<void()> fn) {
        const uint64_t s = next_seq++;
        cmds.push_back({ s, std::move(fn) });
        return s;
    }

    void drain_until(uint64_t target) {
        if (draining) {
            return;
        }
        draining = true;
        while (!cmds.empty() && cmds.front().seq <= target) {
            MockCmd c = std::move(cmds.front());
            cmds.pop_front();
            c.fn();
            done_seq = c.seq;
        }
        draining = false;
    }

    void drain_all() {
        drain_until(UINT64_MAX);
    }
};

static std::vector<MockStream *> g_live_streams;
static int                       g_next_stream_id = 0;

static void drain_all_live_streams() {
    for (MockStream * s : g_live_streams) {
        s->drain_all();
    }
}

// Buffer implementation (separates non-host device memory from pinned host memory)
struct MockBufCtx {
    void * base    = nullptr;
    size_t size    = 0;
    bool   is_host = false;
};

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    drain_all_live_streams();
    auto * ctx = static_cast<MockBufCtx *>(buffer->context);
    free(ctx->base);
    delete ctx;
}

static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<MockBufCtx *>(buffer->context)->base;
}

static void mock_buf_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    drain_all_live_streams();
    memset((char *) tensor->data + offset, value, size);
}

static void mock_buf_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    drain_all_live_streams();
    memcpy((char *) tensor->data + offset, data, size);
}

static void mock_buf_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    drain_all_live_streams();
    memcpy(data, (const char *) tensor->data + offset, size);
}

static bool mock_buf_cpy_tensor(ggml_backend_buffer_t, const ggml_tensor * src, ggml_tensor * dst) {
    drain_all_live_streams();
    if (ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_nbytes(src) == ggml_nbytes(dst)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}

static void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    drain_all_live_streams();
    auto * ctx = static_cast<MockBufCtx *>(buffer->context);
    if (ctx->base && ctx->size > 0) {
        memset(ctx->base, value, ctx->size);
    }
}

static ggml_backend_buffer_i g_mock_buf_iface = {};

static ggml_backend_dev_t g_mock_dev = nullptr;

static ggml_backend_buffer_t mock_alloc_buf_common(ggml_backend_buffer_type_t buft, size_t size, bool is_host) {
    const size_t alloc_sz = std::max<size_t>(size, 64);
    void * mem = nullptr;
    if (posix_memalign(&mem, 64, alloc_sz) != 0 || mem == nullptr) {
        return nullptr;
    }
    memset(mem, 0, alloc_sz);
    auto * ctx   = new MockBufCtx{ mem, size, is_host };
    return ggml_backend_buffer_init(buft, g_mock_buf_iface, ctx, size);
}

static const char * mock_dev_buft_name(ggml_backend_buffer_type_t) { return "MockGPU"; }
static ggml_backend_buffer_t mock_dev_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return mock_alloc_buf_common(buft, size, false);
}
static size_t mock_buft_align(ggml_backend_buffer_type_t) { return 64; }
static bool   mock_dev_buft_is_host(ggml_backend_buffer_type_t) { return false; }

static ggml_backend_buffer_type g_mock_dev_buft  = {};
static const char * mock_host_buft_name(ggml_backend_buffer_type_t) { return "CUDA_Host"; }
static ggml_backend_buffer_t mock_host_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return mock_alloc_buf_common(buft, size, true);
}
static bool mock_host_buft_is_host(ggml_backend_buffer_type_t) { return true; }
static ggml_backend_buffer_type g_mock_host_buft = {};

// Backend stream interface
static ggml_guid_t mock_backend_guid() {
    static ggml_guid guid = { 0x45, 0xa0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee };
    return &guid;
}

static const char * mock_backend_name(ggml_backend_t) { return "MockGPU"; }

static void mock_backend_free(ggml_backend_t backend) {
    auto * s = static_cast<MockStream *>(backend->context);
    s->drain_all();
    g_live_streams.erase(std::remove(g_live_streams.begin(), g_live_streams.end(), s), g_live_streams.end());
    if (s->cpu_exec) {
        ggml_backend_free(s->cpu_exec);
    }
    delete s;
    delete backend;
}

static void mock_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * s = static_cast<MockStream *>(backend->context);
    // Mutation test hook: optionally drop 4-byte cross-layer eviction (-1) invalidations on early_map
    if (g_metrics.inject_stale_eviction && size == sizeof(int32_t) && tensor->name[0] != '\0' &&
            strstr(tensor->name, "early_map") != nullptr) {
        int32_t v = 0;
        memcpy(&v, data, sizeof(int32_t));
        if (v == -1) {
            return;
        }
    }
    // Intentionally capture raw `data` pointer (not copied eagerly) so deferred draining catches any
    // premature host staging buffer reuse or lifetime bug under ASan / 0-ULP comparison!
    char * dst_ptr = (char *) tensor->data + offset;
    s->enqueue([s, dst_ptr, data, size]() {
        if (g_metrics.recording) {
            if (s->is_main) {
                g_metrics.main_stream_h2d_calls++;
            } else {
                g_metrics.copy_stream_h2d_calls++;
                g_metrics.copy_stream_h2d_bytes += size;
            }
        }
        memcpy(dst_ptr, data, size);
    });
}

static void mock_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * s = static_cast<MockStream *>(backend->context);
    const char * src_ptr = (const char *) tensor->data + offset;
    s->enqueue([s, src_ptr, data, size]() {
        if (g_metrics.recording && s->is_main) {
            g_metrics.main_stream_d2h_calls++;
        }
        memcpy(data, src_ptr, size);
    });
}

static bool mock_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }
    auto * s_dst = static_cast<MockStream *>(backend_dst->context);
    auto * s_src = ggml_guid_matches(backend_src->guid, mock_backend_guid())
        ? static_cast<MockStream *>(backend_src->context) : nullptr;
    const uint64_t src_target = s_src ? s_src->next_seq - 1 : 0;
    const size_t nb           = ggml_nbytes(src);
    const void * src_ptr      = src->data;
    void *       dst_ptr      = dst->data;
    s_dst->enqueue([s_src, src_target, src_ptr, dst_ptr, nb]() {
        if (s_src) {
            s_src->drain_until(src_target);
        }
        memcpy(dst_ptr, src_ptr, nb);
    });
    return true;
}

static void mock_synchronize(ggml_backend_t backend) {
    auto * s = static_cast<MockStream *>(backend->context);
    if (g_metrics.recording && s->is_main) {
        g_metrics.main_full_syncs++;
    }
    s->drain_all();
}

static enum ggml_status mock_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * s = static_cast<MockStream *>(backend->context);

    if (g_metrics.recording && cgraph->n_nodes > 0 && cgraph->uid != 0) {
        const uint64_t key = sim_cuda_graph_key(cgraph);
        auto it_k = g_metrics.key_to_uid.find(key);
        if (it_k != g_metrics.key_to_uid.end() && it_k->second != cgraph->uid) {
            g_metrics.uid_key_collisions++;
        }
        g_metrics.key_to_uid[key] = cgraph->uid;

        auto it_u = g_metrics.uid_to_key.find(cgraph->uid);
        if (it_u != g_metrics.uid_to_key.end() && it_u->second != key) {
            g_metrics.uid_key_collisions++;
        }
        g_metrics.uid_to_key[cgraph->uid] = key;
    }

    ggml_cgraph cg_hdr = *cgraph;
    std::vector<ggml_tensor *> nodes_copy(cgraph->nodes, cgraph->nodes + cgraph->n_nodes);
    std::vector<ggml_tensor *> leafs_copy(cgraph->leafs, cgraph->leafs + cgraph->n_leafs);
    const int n_nodes = cgraph->n_nodes;
    const int n_leafs = cgraph->n_leafs;

    s->enqueue([s, cg_hdr, nodes = std::move(nodes_copy), leafs = std::move(leafs_copy), n_nodes, n_leafs]() mutable {
        if (g_metrics.recording) {
            g_metrics.graph_compute_calls++;
            for (ggml_tensor * node : nodes) {
                if (node->op == GGML_OP_MUL_MAT_ID) {
                    g_metrics.mul_mat_id_execs++;
                }
            }
        }
        if (n_nodes == 0) {
            return;
        }
        ggml_cgraph cg = cg_hdr;
        cg.n_nodes = n_nodes;
        cg.nodes   = nodes.data();
        cg.n_leafs = n_leafs;
        cg.leafs   = leafs.data();
        const ggml_status st = ggml_backend_graph_compute(s->cpu_exec, &cg);
        GGML_ASSERT(st == GGML_STATUS_SUCCESS);
    });
    // the next decode builds its graph in the memory of this one: run it now, as a real backend records a graph when it is submitted
    // (the copy queue still lags behind or runs ahead)
    s->drain_all();
    return GGML_STATUS_SUCCESS;
}

static void mock_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * s  = static_cast<MockStream *>(backend->context);
    auto * ev = static_cast<MockEventData *>(event->context);
    ev->stream     = s;
    ev->target_seq = s->next_seq - 1;
    // Adversarial overlap mode: whenever the async copy stream records an event (ev_up_ready / ev_down_ready),
    // drain the copy stream IMMEDIATELY while main_stream's Pass A is still sitting un-executed in main_stream!
    // If copy_stream wrote to any cache slot read by Pass A, Pass A will read the overwritten slot and fail 0-ULP!
    if (g_metrics.adversarial_copy_first && !s->is_main) {
        s->drain_until(ev->target_seq);
    }
}

static void mock_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * s  = static_cast<MockStream *>(backend->context);
    auto * ev = static_cast<MockEventData *>(event->context);
    MockStream * target_stream = ev->stream;
    const uint64_t target_seq  = ev->target_seq;
    s->enqueue([target_stream, target_seq]() {
        if (target_stream != nullptr) {
            target_stream->drain_until(target_seq);
        }
    });
}

static const char * mock_dev_name(ggml_backend_dev_t) { return "MockGPU0"; }
static const char * mock_dev_desc(ggml_backend_dev_t) { return "Deferred Two-Stream Mock GPU"; }
static void mock_dev_memory(ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
    *free_b  = 8ull * 1024 * 1024 * 1024;
    *total_b = 12ull * 1024 * 1024 * 1024;
}
static enum ggml_backend_dev_type mock_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void mock_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    memset(props, 0, sizeof(*props));
    props->name        = mock_dev_name(dev);
    props->description = mock_dev_desc(dev);
    mock_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->type                 = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->caps.async           = true;
    props->caps.host_buffer     = true;
    props->caps.events          = true;
    props->caps.mmap_support    = true;
    props->caps.buffer_from_host_ptr = false;
}

static ggml_backend_t mock_dev_init_backend(ggml_backend_dev_t dev, const char *) {
    auto * s     = new MockStream();
    s->stream_id = g_next_stream_id++;
    s->is_main   = g_live_streams.empty();
    s->cpu_exec  = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(s->cpu_exec, 2);
    g_live_streams.push_back(s);

    auto * b = new ggml_backend();
    memset(b, 0, sizeof(*b));
    b->guid                  = mock_backend_guid();
    b->iface.get_name        = mock_backend_name;
    b->iface.free            = mock_backend_free;
    b->iface.set_tensor_async = mock_set_tensor_async;
    b->iface.get_tensor_async = mock_get_tensor_async;
    b->iface.cpy_tensor_async = mock_cpy_tensor_async;
    b->iface.synchronize     = mock_synchronize;
    b->iface.graph_compute   = mock_graph_compute;
    b->iface.event_record    = mock_event_record;
    b->iface.event_wait      = mock_event_wait;
    b->device                = dev;
    b->context               = s;
    return b;
}

static ggml_backend_buffer_type_t mock_dev_get_buft(ggml_backend_dev_t) { return &g_mock_dev_buft; }
static ggml_backend_buffer_type_t mock_dev_get_host_buft(ggml_backend_dev_t) { return &g_mock_host_buft; }

static bool mock_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    if (op->op == GGML_OP_MOE_CACHE_LOOKUP || op->op == GGML_OP_CUSTOM) {
        return false;
    }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return ggml_backend_dev_supports_op(cpu_dev, op);
}

static bool mock_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &g_mock_dev_buft;
}

static bool mock_dev_offload_op(ggml_backend_dev_t, const ggml_tensor * op) {
    // Mirrors CUDA: offload large-batch (> 32 tokens) MoE matmuls from host weights, keeping <= 32 on MoE cache
    if (op->op == GGML_OP_MUL_MAT_ID) {
        return op->ne[2] > 32;
    }
    return op->op == GGML_OP_MUL_MAT;
}

static ggml_backend_event_t mock_dev_event_new(ggml_backend_dev_t dev) {
    auto * ev      = new ggml_backend_event();
    ev->device     = dev;
    ev->context    = new MockEventData();
    return ev;
}

static void mock_dev_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    if (!event) {
        return;
    }
    delete static_cast<MockEventData *>(event->context);
    delete event;
}

static void mock_dev_event_sync(ggml_backend_dev_t, ggml_backend_event_t event) {
    if (g_metrics.recording) {
        g_metrics.event_syncs++;
    }
    auto * ev = static_cast<MockEventData *>(event->context);
    if (ev->stream != nullptr) {
        ev->stream->drain_until(ev->target_seq);
    }
}

static std::unordered_set<void *> g_registered_host_ptrs;

static bool mock_register_host_buffer(void * ptr, size_t size) {
    if (!ptr || size == 0) {
        return false;
    }
    g_registered_host_ptrs.insert(ptr);
    g_metrics.pinned_host_regs++;
    return true;
}

static void mock_unregister_host_buffer(void * ptr) {
    g_registered_host_ptrs.erase(ptr);
}

static const char * mock_reg_name(ggml_backend_reg_t) { return "CUDA"; }
static size_t       mock_reg_dev_count(ggml_backend_reg_t) { return 1; }
static ggml_backend_dev_t mock_reg_get_dev(ggml_backend_reg_t, size_t) { return g_mock_dev; }
static void * mock_reg_get_proc(ggml_backend_reg_t, const char * name) {
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *) &mock_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *) &mock_unregister_host_buffer;
    }
    return nullptr;
}

static ggml_backend_reg    g_mock_reg        = {};
static ggml_backend_device g_mock_device_obj = {};

static void init_mock_gpu() {
    g_mock_buf_iface = {};
    g_mock_buf_iface.free_buffer   = mock_buf_free;
    g_mock_buf_iface.get_base      = mock_buf_get_base;
    g_mock_buf_iface.memset_tensor = mock_buf_memset_tensor;
    g_mock_buf_iface.set_tensor    = mock_buf_set_tensor;
    g_mock_buf_iface.get_tensor    = mock_buf_get_tensor;
    g_mock_buf_iface.cpy_tensor    = mock_buf_cpy_tensor;
    g_mock_buf_iface.clear         = mock_buf_clear;

    g_mock_reg = {};
    g_mock_reg.api_version            = GGML_BACKEND_API_VERSION;
    g_mock_reg.iface.get_name         = mock_reg_name;
    g_mock_reg.iface.get_device_count = mock_reg_dev_count;
    g_mock_reg.iface.get_device       = mock_reg_get_dev;
    g_mock_reg.iface.get_proc_address = mock_reg_get_proc;

    g_mock_device_obj = {};
    g_mock_device_obj.iface.get_name             = mock_dev_name;
    g_mock_device_obj.iface.get_description      = mock_dev_desc;
    g_mock_device_obj.iface.get_memory           = mock_dev_memory;
    g_mock_device_obj.iface.get_type             = mock_dev_type;
    g_mock_device_obj.iface.get_props            = mock_dev_get_props;
    g_mock_device_obj.iface.init_backend         = mock_dev_init_backend;
    g_mock_device_obj.iface.get_buffer_type      = mock_dev_get_buft;
    g_mock_device_obj.iface.get_host_buffer_type = mock_dev_get_host_buft;
    g_mock_device_obj.iface.supports_op          = mock_dev_supports_op;
    g_mock_device_obj.iface.supports_buft        = mock_dev_supports_buft;
    g_mock_device_obj.iface.offload_op           = mock_dev_offload_op;
    g_mock_device_obj.iface.event_new            = mock_dev_event_new;
    g_mock_device_obj.iface.event_free           = mock_dev_event_free;
    g_mock_device_obj.iface.event_synchronize    = mock_dev_event_sync;
    g_mock_device_obj.reg                        = &g_mock_reg;

    g_mock_dev = &g_mock_device_obj;

    g_mock_dev_buft = {};
    g_mock_dev_buft.iface.get_name      = mock_dev_buft_name;
    g_mock_dev_buft.iface.alloc_buffer  = mock_dev_buft_alloc;
    g_mock_dev_buft.iface.get_alignment = mock_buft_align;
    g_mock_dev_buft.iface.is_host       = mock_dev_buft_is_host;
    g_mock_dev_buft.device              = g_mock_dev;

    g_mock_host_buft = {};
    g_mock_host_buft.iface.get_name      = mock_host_buft_name;
    g_mock_host_buft.iface.alloc_buffer  = mock_host_buft_alloc;
    g_mock_host_buft.iface.get_alignment = mock_buft_align;
    g_mock_host_buft.iface.is_host       = mock_host_buft_is_host;
    g_mock_host_buft.device              = g_mock_dev;
}

// ---------------------------------------------------------------------------
// Deterministic Synthetic Scaled MoE Model Builders
//   1. Gemma-4 scaled MoE (per-expert F32 .scale tensors + GeGLU + SWA/full)
//   2. Inkling-2-Loop scaled MoE (3 loop passes sharing core MoE layers +
//      per-expert F32 .scale tensors + SiTU activation)
// ---------------------------------------------------------------------------

static void add_scale_stub(gguf_context * meta, ggml_context * stub_ctx, const std::string & name, int64_t n_exp) {
    ggml_tensor * s = ggml_new_tensor_1d(stub_ctx, GGML_TYPE_F32, n_exp);
    ggml_set_name(s, name.c_str());
    gguf_add_tensor(meta, s);
}

static void fill_deterministic_tensor(ggml_tensor * t, void *) {
    const int64_t ne = ggml_nelements(t);
    std::mt19937 gen((uint32_t) std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.08f);
    std::vector<float> f32(ne);

    const bool is_scale = strstr(t->name, ".scale") != nullptr;
    const bool is_norm  = strstr(t->name, "norm") != nullptr;
    const bool is_clip  = strstr(t->name, "clip") != nullptr;
    const bool is_gate_inp = strstr(t->name, "ffn_gate_inp.weight") != nullptr;

    for (int64_t i = 0; i < ne; ++i) {
        if (is_scale) {
            // Distinct non-trivial per-expert scales in [0.35, 1.95] so wrong scale slot breaks 0-ULP immediately!
            f32[i] = 0.35f + 0.11f * (float) (i % 15);
        } else if (is_clip) {
            f32[i] = 4.0f + 0.1f * fabsf(dist(gen));
        } else if (is_norm) {
            f32[i] = 1.0f + 0.1f * dist(gen);
        } else if (is_gate_inp) {
            // Varied router weights so different tokens route across all 16 experts
            f32[i] = 0.4f * std::sin(0.37f * (float) i + 0.13f * (float) (i % 7)) + dist(gen);
        } else {
            f32[i] = dist(gen);
        }
    }

    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f32.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> f16(ne);
        ggml_fp32_to_fp16_row(f32.data(), f16.data(), ne);
        ggml_backend_tensor_set(t, f16.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> qbuf(ggml_nbytes(t), 0);
        ggml_quantize_chunk(t->type, f32.data(), qbuf.data(), 0, ne / t->ne[0], t->ne[0], nullptr);
        ggml_backend_tensor_set(t, qbuf.data(), 0, ggml_nbytes(t));
    }
}

static gguf_context_ptr make_gemma4_scaled_meta(ggml_context_ptr & out_stub_ctx, bool add_scale_stubs = true) {
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_expert = 16;
    ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
    out_stub_ctx.reset(ggml_init(ip));

    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                          "gemma4");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                          "none");
    gguf_set_val_u32(meta.get(), "gemma4.vocab_size",                             64);
    gguf_set_val_u32(meta.get(), "gemma4.context_length",                         256);
    gguf_set_val_u32(meta.get(), "gemma4.embedding_length",                       64);
    gguf_set_val_u32(meta.get(), "gemma4.embedding_length_per_layer_input",       0);
    gguf_set_val_u32(meta.get(), "gemma4.feed_forward_length",                    128);
    gguf_set_val_u32(meta.get(), "gemma4.block_count",                            n_layer);
    gguf_set_val_u32(meta.get(), "gemma4.attention.head_count",                   2);
    gguf_set_val_u32(meta.get(), "gemma4.attention.head_count_kv",                2);
    gguf_set_val_u32(meta.get(), "gemma4.attention.key_length",                   32);
    gguf_set_val_u32(meta.get(), "gemma4.attention.value_length",                 32);
    gguf_set_val_u32(meta.get(), "gemma4.attention.key_length_swa",               32);
    gguf_set_val_u32(meta.get(), "gemma4.attention.value_length_swa",             32);
    gguf_set_val_u32(meta.get(), "gemma4.attention.sliding_window",               64);
    const bool swa_pat[n_layer] = { true, false, true, false };
    gguf_set_arr_data(meta.get(), "gemma4.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, n_layer);
    gguf_set_val_f32(meta.get(), "gemma4.attention.layer_norm_rms_epsilon",       1e-5f);
    gguf_set_val_u32(meta.get(), "gemma4.rope.dimension_count",                   32);
    gguf_set_val_u32(meta.get(), "gemma4.expert_feed_forward_length",             96);
    gguf_set_val_u32(meta.get(), "gemma4.expert_count",                           n_expert);
    gguf_set_val_u32(meta.get(), "gemma4.expert_used_count",                      4);

    // Attach per-expert F32 .scale tensors to every MoE layer (mirroring real Gemma-4-26B GGUFs!)
    if (add_scale_stubs) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_gate_up_exps.scale", n_expert);
            add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_gate_exps.scale",    n_expert);
            add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_up_exps.scale",      n_expert);
            add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_down_exps.scale",    n_expert);
        }
    }
    return meta;
}

static gguf_context_ptr make_inkling2_loop_scaled_meta(ggml_context_ptr & out_stub_ctx) {
    // 4 physical layers, core = [1, 3) with 3 loop passes -> 8 virtual MoE layer visits!
    constexpr uint32_t n_phys   = 4;
    constexpr uint32_t n_expert = 16;
    constexpr uint32_t n_vocab  = 64;
    ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
    out_stub_ctx.reset(ggml_init(ip));

    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                             "inkling2_loop");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                             "llama");
    std::vector<const char *> tok_strs;
    std::vector<std::string>  tok_owned(n_vocab);
    std::vector<float>        tok_scores(n_vocab, 0.0f);
    std::vector<int32_t>      tok_types(n_vocab, 1);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tok_owned[i] = "t" + std::to_string(i);
        tok_strs.push_back(tok_owned[i].c_str());
    }
    gguf_set_arr_str (meta.get(), "tokenizer.ggml.tokens",     tok_strs.data(),   n_vocab);
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, tok_scores.data(), n_vocab);
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   tok_types.data(),  n_vocab);

    gguf_set_val_u32(meta.get(), "inkling2_loop.vocab_size",                         n_vocab);
    gguf_set_val_u32(meta.get(), "inkling2_loop.vocab_size_unpadded",                n_vocab);
    gguf_set_val_u32(meta.get(), "inkling2_loop.context_length",                     256);
    gguf_set_val_u32(meta.get(), "inkling2_loop.embedding_length",                   64);
    gguf_set_val_u32(meta.get(), "inkling2_loop.feed_forward_length",                128);
    gguf_set_val_u32(meta.get(), "inkling2_loop.block_count",                        n_phys);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attn_res.block_size",                1);
    gguf_set_val_u32(meta.get(), "inkling2_loop.shortconv.l_cache",                  4);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.head_count",               2);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.head_count_kv",            2);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.key_length",               32);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.value_length",             32);
    gguf_set_val_f32(meta.get(), "inkling2_loop.attention.layer_norm_rms_epsilon",   1e-5f);
    gguf_set_val_f32(meta.get(), "inkling2_loop.attention.qk_clip",                  32.0f);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.relative_length",          8);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.relative_extent",          64);
    gguf_set_val_f32(meta.get(), "inkling2_loop.attention.relative_clip",            16.0f);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.log_scale_floor",          16);
    gguf_set_val_f32(meta.get(), "inkling2_loop.attention.log_scale_alpha",          0.1f);
    gguf_set_val_u32(meta.get(), "inkling2_loop.attention.sliding_window",           32);
    const bool swa_pat[n_phys] = { true, true, false, true };
    gguf_set_arr_data(meta.get(), "inkling2_loop.attention.sliding_window_pattern",  GGUF_TYPE_BOOL, swa_pat, n_phys);
    gguf_set_val_u32(meta.get(), "inkling2_loop.expert_feed_forward_length",         96);
    gguf_set_val_u32(meta.get(), "inkling2_loop.expert_count",                       n_expert);
    gguf_set_val_u32(meta.get(), "inkling2_loop.expert_used_count",                  4);
    gguf_set_val_f32(meta.get(), "inkling2_loop.activation.situ_beta",               1.5f);
    gguf_set_val_f32(meta.get(), "inkling2_loop.activation.situ_linear_beta",        2.0f);
    gguf_set_val_u32(meta.get(), "inkling2_loop.loop.start",                         1);
    gguf_set_val_u32(meta.get(), "inkling2_loop.loop.end",                           3);
    gguf_set_val_u32(meta.get(), "inkling2_loop.loop.count",                         3);
    gguf_set_val_u32(meta.get(), "inkling2_loop.loop.gate_rank",                     8);

    // Attach per-expert F32 .scale tensors to every physical MoE layer (mirroring real Inkling-2-Mini GGUFs!)
    for (uint32_t il = 0; il < n_phys; ++il) {
        add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_gate_up_exps.scale", n_expert);
        add_scale_stub(meta.get(), out_stub_ctx.get(), "blk." + std::to_string(il) + ".ffn_down_exps.scale",    n_expert);
    }
    return meta;
}

// hits, misses and uploaded MiB of the cache, summed from the lines the cache logs when it is freed

} // namespace

static std::string g_log;

int main() {
    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        g_log += text;
        if (level >= GGML_LOG_LEVEL_WARN || getenv("LLAMA_TEST_VERBOSE")) {
            fputs(text, stderr);
        }
    }, nullptr);

    ggml_backend_dev_t devs[] = { g_mock_dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = {
        { "blk\\.[0-9]+\\.ffn_(up|down|gate|gate_up)_exps\\.weight", &g_mock_host_buft },
        { nullptr, nullptr },
    };
    llama_model_params mp = llama_model_default_params();
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;

    ggml_context_ptr ink_stubs;
    gguf_context_ptr ink_meta = make_inkling2_loop_scaled_meta(ink_stubs);
    llama_model_ptr model(llama_model_init_from_user(ink_meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 512;
    cp.n_batch         = 512;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.moe_cache_size  = 36 * (64 * 192 * sizeof(float) + 96 * 64 * sizeof(float));
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.swa_full        = false; // a small SWA ring: a later ubatch of the group overwrites cells of the earlier ones

    const int n_prompt = 7*64 + 5; // 7 ubatches in one group, the SWA ring holds 4
    const int n_gen    = 8;
    struct result {
        std::vector<float> logits;
        int64_t n_ubatches = 0;
        int64_t n_union    = 0;
        int64_t n_whole    = 0;
    };
    auto run = [&](const char * lm) {
        setenv("LLAMA_MOE_LAYER_MAJOR", lm, 1);
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx != nullptr && ctx->moe_cache != nullptr);
        result r;
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        auto keep = [&]() {
            const float * l = llama_get_logits_ith(ctx.get(), -1);
            r.logits.insert(r.logits.end(), l, l + n_vocab);
        };
        std::vector<llama_token> prompt(n_prompt);
        for (int i = 0; i < n_prompt; ++i) {
            prompt[i] = (llama_token) ((5 + 11*i + i*i/7) % 64);
        }
        // two prompts: the second one starts with the cache the first one left
        for (int p = 0; p < 2; ++p) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            GGML_ASSERT(llama_decode(ctx.get(), llama_batch_get_one(prompt.data(), n_prompt)) == 0);
            keep();
            for (int i = 0; i < n_gen; ++i) {
                llama_token tok = (llama_token) (3 + 7*i + p) % 64;
                GGML_ASSERT(llama_decode(ctx.get(), llama_batch_get_one(&tok, 1)) == 0);
                keep();
            }
            std::reverse(prompt.begin(), prompt.end());
        }
        r.n_ubatches = ctx->lm_n_ubatches;
        r.n_union    = ctx->lm_n_union;
        r.n_whole    = ctx->lm_n_whole;
        return r;
    };
    setenv("LLAMA_MOE_LAYER_MAJOR_LOOP", getenv("TEST_LOOP") ? getenv("TEST_LOOP") : "1", 1);
    setenv("LLAMA_MOE_LAYER_MAJOR_SERVER", "1", 1);
    setenv("LLAMA_MOE_LAYER_MAJOR_LOG", "1", 0);
    setenv("GGML_SCHED_PREFETCH_MIN_BATCH", "33", 0);

    const result base  = run("0");
    const result base2 = run("0");
    const result head  = run("1");    // the copies prefetched whole into the staging slots
    setenv("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX", "0", 1);
    const result uni   = run("auto"); // the union of the routed experts, copied when its split starts
    auto diff = [](const result & a, const result & b) {
        GGML_ASSERT(a.logits.size() == b.logits.size());
        float d = 0.0f;
        for (size_t i = 0; i < a.logits.size(); ++i) {
            GGML_ASSERT(std::isfinite(a.logits[i]) && std::isfinite(b.logits[i]));
            d = std::max(d, std::fabs(a.logits[i] - b.logits[i]));
        }
        return d;
    };
    float lo = INFINITY, hi = -INFINITY;
    for (float x : base.logits) {
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    printf("test-lm-loop-groups: logits range %.3f, base against itself %.3g\n", hi - lo, diff(base, base2));
    int n_fail = 0;
    for (const auto & [name, h, sync] : { std::make_tuple("prefetched", &head, false), std::make_tuple("routed union", &uni, true) }) {
        printf("test-lm-loop-groups: %s: grouped ubatches %lld (base %lld), routed-union copies %lld, whole copies %lld, largest difference %.3g\n", name,
            (long long) h->n_ubatches, (long long) base.n_ubatches, (long long) h->n_union, (long long) h->n_whole, diff(base, *h));
        if (base.n_ubatches != 0 || h->n_ubatches < 2*7) {
            fprintf(stderr, "FAIL: %s: the prompt groups did not run\n", name);
            n_fail++;
        }
        // 2 prompts x 8 visits x 2 expert tensors, each with the list of its own visit
        if (h->n_union != (sync ? 2*8*2 : 0) || h->n_whole != 0) {
            fprintf(stderr, "FAIL: %s: a visit copied its experts without the list of its own routing\n", name);
            n_fail++;
        }
        if (diff(base, *h) > 1e-5f*(hi - lo) + diff(base, base2)) {
            fprintf(stderr, "FAIL: %s: the logits differ\n", name);
            n_fail++;
        }
    }
    if (n_fail > 0) {
        return 1;
    }
    printf("OK\n");
    return 0;
}
