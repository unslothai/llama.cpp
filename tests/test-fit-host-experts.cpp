// SPDX-License-Identifier: AGPL-3.0-only
// --fit checks the system memory against what stays there after the last placement step (issue 29605): a MoE model whose experts do not
// all fit in system memory loads when the devices take enough of them, and is still refused when they do not.
// No GPU needed: stand-in devices that only report a size, and a model file with a header and no data (sparse), sized from the system
// memory that is free now. With arguments: test-fit-host-experts MODEL.gguf DEVICE_FREE_MIB N_CTX MARGIN_MIB fits a real file (K/V cache q8_0, lazy tables) instead.
#include "fit.h"
#include "fit-host-budget.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static constexpr int64_t MiB = 1024*1024;

// a GPU of a given size that is never used for computing: the fit loads with no_alloc and only measures
struct stand_in {
    std::string name;
    size_t memory_free  = 0;
    size_t memory_total = 0;
    ggml_backend_device      dev  = {};
    ggml_backend_buffer_type buft = {};
};

static stand_in & self(ggml_backend_dev_t dev) {
    return *static_cast<stand_in *>(dev->context);
}

static const char * dev_name(ggml_backend_dev_t dev) {
    return self(dev).name.c_str();
}

static void dev_memory(ggml_backend_dev_t dev, size_t * memory_free, size_t * memory_total) {
    *memory_free  = self(dev).memory_free;
    *memory_total = self(dev).memory_total;
}

static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name         = dev_name(dev);
    props->description  = dev_name(dev);
    props->memory_free  = self(dev).memory_free;
    props->memory_total = self(dev).memory_total;
    props->type         = GGML_BACKEND_DEVICE_TYPE_GPU;
}

static const char * backend_name(ggml_backend_t backend) {
    return dev_name(backend->device);
}

static void backend_free(ggml_backend_t backend) {
    delete backend;
}

static ggml_status backend_compute(ggml_backend_t, ggml_cgraph *) {
    return GGML_STATUS_FAILED;
}

static ggml_backend_t dev_init(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x29, 0x60, 0x5f };
    ggml_backend_i iface = {};
    iface.get_name      = backend_name;
    iface.free          = backend_free;
    iface.graph_compute = backend_compute;
    return new ggml_backend { &guid, iface, dev, nullptr };
}

static ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t dev) {
    return &self(dev).buft;
}

static bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor *) {
    return true;
}

static bool dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == &self(dev).buft;
}

static const char * buft_name(ggml_backend_buffer_type_t buft) {
    return dev_name(buft->device);
}

static ggml_backend_buffer_t buft_alloc(ggml_backend_buffer_type_t, size_t) {
    return nullptr;
}

static size_t buft_alignment(ggml_backend_buffer_type_t) {
    return 128;
}

static const char * reg_name(ggml_backend_reg_t) {
    return "StandIn";
}

static stand_in g_devs[2];

static size_t reg_count(ggml_backend_reg_t) {
    return 2;
}

static ggml_backend_dev_t reg_device(ggml_backend_reg_t, size_t i) {
    return &g_devs[i].dev;
}

static void * reg_proc(ggml_backend_reg_t, const char *) {
    return nullptr;
}

static void register_stand_ins() {
    static ggml_backend_reg reg = { GGML_BACKEND_API_VERSION, { reg_name, reg_count, reg_device, reg_proc }, nullptr };
    for (int i = 0; i < 2; i++) {
        stand_in & s = g_devs[i];
        s.name = "StandIn" + std::to_string(i);
        s.dev.iface.get_name        = dev_name;
        s.dev.iface.get_description = dev_name;
        s.dev.iface.get_memory      = dev_memory;
        s.dev.iface.get_type        = dev_type;
        s.dev.iface.get_props       = dev_props;
        s.dev.iface.init_backend    = dev_init;
        s.dev.iface.get_buffer_type = dev_buft;
        s.dev.iface.supports_op     = dev_supports_op;
        s.dev.iface.supports_buft   = dev_supports_buft;
        s.dev.reg     = &reg;
        s.dev.context = &s;
        s.buft.iface.get_name      = buft_name;
        s.buft.iface.alloc_buffer  = buft_alloc;
        s.buft.iface.get_alignment = buft_alignment;
        s.buft.device = &s.dev;
    }
    ggml_backend_register(&reg);
}

// a small MoE whose experts take about `experts` bytes; returns their real size. The file is sparse: the weights are never read
static int64_t write_moe(const std::string & path, int64_t experts) {
    constexpr int64_t n_layer = 24, n_embd = 1024, n_expert = 64, n_head = 16, n_vocab = 1024;
    const int64_t n_ff = std::max<int64_t>(1, experts / (n_layer * 3 * n_embd * n_expert * int64_t(sizeof(float))));

    gguf_context_ptr gguf(gguf_init_empty());
    const std::string arch = "qwen3moe";
    auto u32 = [&](const char * key, uint32_t v) { gguf_set_val_u32(gguf.get(), (arch + "." + key).c_str(), v); };
    gguf_set_val_str(gguf.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "no_vocab");
    u32("vocab_size",                 n_vocab);
    u32("block_count",                n_layer);
    u32("context_length",             8192);
    u32("embedding_length",           n_embd);
    u32("feed_forward_length",        uint32_t(n_ff));
    u32("expert_feed_forward_length", uint32_t(n_ff));
    u32("expert_count",               n_expert);
    u32("expert_used_count",          4);
    u32("attention.head_count",       n_head);
    u32("attention.head_count_kv",    n_head);
    gguf_set_val_f32(gguf.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6f);

    ggml_context_ptr ctx(ggml_init({ size_t(1024*ggml_tensor_overhead()), nullptr, true }));
    auto add = [&](const std::string & name, std::vector<int64_t> ne) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, int(ne.size()), ne.data());
        ggml_set_name(t, (name + ".weight").c_str());
        gguf_add_tensor(gguf.get(), t);
    };
    add("token_embd",  { n_embd, n_vocab });
    add("output_norm", { n_embd });
    add("output",      { n_embd, n_vocab });
    for (int64_t il = 0; il < n_layer; il++) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        add(blk + "attn_norm",   { n_embd });
        add(blk + "attn_q",      { n_embd, n_embd });
        add(blk + "attn_k",      { n_embd, n_embd });
        add(blk + "attn_v",      { n_embd, n_embd });
        add(blk + "attn_output", { n_embd, n_embd });
        add(blk + "attn_q_norm", { n_embd / n_head });
        add(blk + "attn_k_norm", { n_embd / n_head });
        add(blk + "ffn_norm",    { n_embd });
        add(blk + "ffn_gate_inp",  { n_embd, n_expert });
        add(blk + "ffn_gate_exps", { n_embd, n_ff, n_expert });
        add(blk + "ffn_down_exps", { n_ff, n_embd, n_expert });
        add(blk + "ffn_up_exps",   { n_embd, n_ff, n_expert });
    }
    gguf_write_to_file(gguf.get(), path.c_str(), /*only_meta =*/ true);
    const int64_t last = gguf_get_n_tensors(gguf.get()) - 1;
    std::filesystem::resize_file(path, gguf_get_meta_size(gguf.get()) + gguf_get_tensor_offset(gguf.get(), last) +
        GGML_PAD(gguf_get_tensor_size(gguf.get(), last), gguf_get_alignment(gguf.get())));
    return n_layer * 3 * n_embd * n_expert * n_ff * int64_t(sizeof(float));
}

struct outcome {
    bool    refused;
    int32_t n_gpu_layers;
    int64_t host;    // bytes the final placement leaves in system memory, measured again here
    int64_t device;  // largest use of a device above its free memory minus the margin (<= 0: every device keeps its margin)
};

static outcome fit(const std::string & path, llama_load_mode mode, int n_dev, uint32_t n_ctx, size_t margin, bool as_reported = false) {
    std::vector<ggml_backend_dev_t> devices;
    for (int i = 0; i < n_dev; i++) {
        devices.push_back(&g_devs[i].dev);
    }
    devices.push_back(nullptr);

    std::vector<float>                            split(llama_max_devices(), 0.0f);
    std::vector<llama_model_tensor_buft_override> overrides(llama_max_tensor_buft_overrides(), { nullptr, nullptr });
    std::vector<size_t>                           margins(llama_max_devices(), margin);

    llama_model_params   mparams = llama_model_default_params();
    llama_context_params cparams = llama_context_default_params();
    mparams.devices   = devices.data();
    mparams.load_mode = mode;
    cparams.n_ctx     = n_ctx;
    if (as_reported) {
        mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
        cparams.type_k = cparams.type_v = GGML_TYPE_Q8_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    common_fit_params({ path }, &mparams, &cparams, split.data(), overrides.data(), margins.data(), 4096, nullptr, false, GGML_LOG_LEVEL_ERROR);

    outcome res = { common_fit_refuses_load(), mparams.n_gpu_layers, 0, INT64_MIN };
    if (!res.refused) {
        std::vector<ggml_backend_dev_t> devs;
        uint32_t ngl = 0, nsk = 0, nct = 0, nex = 0;
        const auto mem = common_get_device_memory_data({ path }, &mparams, &cparams, devs, ngl, nsk, nct, nex, nullptr, GGML_LOG_LEVEL_ERROR);
        res.host = int64_t(mem.back().model + mem.back().context + mem.back().compute);
        for (size_t i = 0; i + 1 < mem.size(); i++) {
            res.device = std::max(res.device, int64_t(mem[i].model + mem[i].context + mem[i].compute) + int64_t(margin) - int64_t(mem[i].free));
        }
    }
    return res;
}

static int n_fail = 0;

static void check(bool ok, const std::string & what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what.c_str());
    n_fail += ok ? 0 : 1;
}

static const struct { llama_load_mode mode; const char * name; bool mapped; } MODES[] = {
    { LLAMA_LOAD_MODE_NONE,       "none",       false },
    { LLAMA_LOAD_MODE_MLOCK,      "mlock",      false },
    { LLAMA_LOAD_MODE_DIRECT_IO,  "dio",        false },
    { LLAMA_LOAD_MODE_MMAP,       "mmap",       true  },
    { LLAMA_LOAD_MODE_MMAP_MLOCK, "mmap+mlock", true  },
};

int main(int argc, char ** argv) {
#if defined(_WIN32)
    (void) argc;
    (void) argv;
    printf("SKIP: the model file of this test is sparse, the placement itself does not depend on the platform\n");
    return 0;
#else
    ggml_backend_load_all();
    register_stand_ins();
    llama_backend_init();

    if (argc == 5) {
        const int64_t dev_free = atoll(argv[2]) * MiB;
        for (const auto & m : MODES) {
            g_devs[0].memory_free = g_devs[0].memory_total = dev_free;
            const int64_t host_free = common_fit_host_free();
            const outcome o = fit(argv[1], m.mode, 1, uint32_t(atoi(argv[3])), size_t(atoll(argv[4]) * MiB), true);
            printf("%-10s device %" PRId64 " MiB, system memory %" PRId64 " MiB: %s, n_gpu_layers %d, %" PRId64 " MiB in system memory\n", m.name,
                dev_free/MiB, host_free/MiB, o.refused ? "REFUSED" : "loads", o.n_gpu_layers, o.host/MiB);
        }
        return 0;
    }

    const int64_t host_free = common_fit_host_free();
    if (host_free < 2*COMMON_FIT_HOST_FLOOR) {
        printf("SKIP: the free system memory is unknown or below 2 GiB (%" PRId64 " MiB)\n", host_free < 0 ? host_free : host_free/MiB);
        return 0;
    }
    const std::filesystem::path path = std::filesystem::temp_directory_path() / ("test-fit-host-experts-" + std::to_string(ggml_time_us()) + ".gguf");
    // the proportions of the report: 8183 MiB of system memory free, 10800 MiB of experts, a card with 12085 MiB free
    const int64_t experts = write_moe(path.string(), int64_t(double(host_free) * 1.32));
    const size_t  margin  = 256*MiB;
    printf("system memory free %" PRId64 " MiB, experts %" PRId64 " MiB\n", host_free/MiB, experts/MiB);

    for (const int n_dev : { 1, 2 }) {
        for (const double share : { 0.65, 0.05 }) { // of the experts that fits the devices together, next to 1 GiB each for the rest
            for (const auto & m : MODES) {
                for (int i = 0; i < n_dev; i++) {
                    g_devs[i].memory_free = g_devs[i].memory_total = size_t(double(experts) * share / n_dev) + 1024*MiB;
                }
                const bool    fits = share > 0.5 || m.mapped;
                const outcome o    = fit(path.string(), m.mode, n_dev, 4096, margin);
                const std::string what = std::to_string(n_dev) + " device(s) with " + std::to_string(g_devs[0].memory_free/MiB) + " MiB each, " + m.name;
                check(o.refused == !fits, what + (fits ? ": loads" : ": refused, the experts do not fit") + (o.refused == !fits ? "" : ", but it did not"));
                if (o.refused) {
                    continue;
                }
                check(o.device <= 0, what + ": every device keeps its margin");
                if (!m.mapped) {
                    check(o.host <= host_free - COMMON_FIT_HOST_FLOOR + 256*MiB, what + ": " + std::to_string(o.host/MiB) + " MiB stay in system memory, with room");
                }
            }
        }
    }
    std::filesystem::remove(path);
    llama_backend_free();
    return n_fail == 0 ? 0 : 1;
#endif
}
