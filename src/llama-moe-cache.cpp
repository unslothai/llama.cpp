// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "llama-moe-cache.h"
#include "llama-moe-cache-ingraph.h"
#include "llama-moe-prompt-cpu.h"
#include "llama-moe-cache-lend.h"
#include "llama-moe-inkling.h"
#include "llama-moe-early-scope.h"

#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-moe-cache-share.h"
#include "llama-moe-host-pool.h"
#include "llama-cpu-limit.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__APPLE__) && defined(__MACH__)
#    include <mach/mach.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#    include <sys/mman.h>
#    include <unistd.h>
#endif

// smallest pool, in tokens worth of experts per layer group, that keeps the device lookup
#define LLAMA_MOE_CACHE_DEVICE_MIN_TOKENS 2

bool llama_moe_cache_device_lookup_supported(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg != nullptr &&
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_map")   != nullptr &&
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_unmap") != nullptr;
}

static bool llama_moe_cache_is_mapped_file(ggml_backend_buffer_t buf) {
    return buf != nullptr && strcmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(buf)), "CPU_Mapped") == 0;
}

// LLAMA_MOE_CACHE_INGRAPH_MAPPED=1: with -lm mmap, page-lock the mmap'd host experts like -lm auto does, so that the lookup within the graph
// (and its fill on the device) also serves them. All or nothing: if they do not fit in the pin budget, everything stays as without the switch
static bool llama_moe_cache_ingraph_mapped_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_MOE_CACHE_INGRAPH_MAPPED");
        if (env != nullptr && strcmp(env, "2") == 0) {
            return true;
        }
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return enabled;
}

// the same for one model, see llama_moe_cache_ingraph_mapped_value
static bool llama_moe_cache_ingraph_mapped_for(const llama_model & model) {
    if (!llama_moe_cache_ingraph_mapped_enabled()) {
        return false;
    }
    if (llama_moe_cache_ingraph_mapped_value(getenv("LLAMA_MOE_CACHE_INGRAPH_MAPPED"), model.arch)) {
        return true;
    }
    static std::atomic<bool> logged { false };
    if (!logged.exchange(true)) {
        LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_INGRAPH_MAPPED=1 is not used for Qwen4 (2 turns it on)\n", __func__);
    }
    return false;
}

static void llama_moe_cache_release_mapped(const void * data, size_t size) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    const uintptr_t page = si.dwPageSize;
#elif defined(__unix__) || defined(__APPLE__)
    const long ps = sysconf(_SC_PAGESIZE);
    const uintptr_t page = ps > 0 ? (uintptr_t) ps : 4096;
#endif
#if defined(_WIN32) || defined(__unix__) || defined(__APPLE__)
    const uintptr_t beg = ((uintptr_t) data + page - 1) & ~(page - 1);
    const uintptr_t end = ((uintptr_t) data + size) & ~(page - 1);
    if (end <= beg) {
        return;
    }
#    if defined(_WIN32)
    // unlocking pages that are not locked removes them from the working set;
    // under --mlock the first call only unlocks them, so a second one is needed to drop them
    if (VirtualUnlock((void *) beg, end - beg)) {
        VirtualUnlock((void *) beg, end - beg);
    }
#    else
    // MADV_DONTNEED fails on locked pages (--mlock), unlock them first
    munlock((void *) beg, end - beg);
    // a shared file mapping keeps its contents: a later access reads the file again
    madvise((void *) beg, end - beg, MADV_DONTNEED);
#    endif
#else
    GGML_UNUSED(data);
    GGML_UNUSED(size);
#endif
}

ggml_backend_buffer_t llama_moe_cache_materialize_mapped(ggml_tensor ** tensors, size_t n_tensors) {
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    const size_t alignment = ggml_backend_buft_get_alignment(buft);

    std::vector<ggml_tensor *> moved;
    std::set<ggml_tensor *> seen;
    size_t size = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = tensors[i];
        if (t == nullptr || t->data == nullptr || t->view_src != nullptr || !llama_moe_cache_is_mapped_file(t->buffer) || !seen.insert(t).second) {
            continue;
        }
        moved.push_back(t);
        size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
    }
    if (moved.empty()) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size);
    if (buf == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf);
    size_t offs = 0;
    for (ggml_tensor * t : moved) {
        uint8_t * dst = base + offs;
        memcpy(dst, t->data, ggml_nbytes(t));
        llama_moe_cache_release_mapped(t->data, ggml_nbytes(t));
        t->data   = dst;
        t->buffer = buf;
        offs += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
    }
    return buf;
}

static bool llama_moe_cache_read_u64(const std::string & path, uint64_t & res) {
    std::ifstream f(path);
    return (bool) (f >> res);
}

static uint64_t llama_moe_cache_stat(const std::string & path, const char * name) {
    std::ifstream f(path);
    std::string k;
    uint64_t v = 0;
    while (f >> k >> v) {
        if (k == name) {
            return v;
        }
    }
    return 0;
}

// the file ranges registered with a device driver, see llama_moe_cache_locked_file_bytes: contexts of one model share a registration
struct llama_moe_cache_locked_files {
    std::mutex mutex;
    std::map<const void *, std::pair<size_t, size_t>> ranges; // start -> size, references

    static llama_moe_cache_locked_files & get() {
        static llama_moe_cache_locked_files res;
        return res;
    }

    // plain host buffers registered for the device lookup: they count against the share of the GPUs, but unlike file pages they are not
    // part of the available memory
    static llama_moe_cache_locked_files & plain() {
        static llama_moe_cache_locked_files res;
        return res;
    }

    static llama_moe_cache_locked_files & of(ggml_backend_buffer_t buf) {
        return llama_moe_cache_is_mapped_file(buf) ? get() : plain();
    }

    uint64_t total() {
        std::lock_guard<std::mutex> lock(mutex);
        uint64_t res = 0;
        for (const auto & r : ranges) {
            res += r.second.first;
        }
        return res;
    }

    void add(const void * ptr, size_t size) {
        std::lock_guard<std::mutex> lock(mutex);
        auto & r = ranges[ptr];
        r.first = std::max(r.first, size);
        r.second++;
    }

    // nothing happens for memory that was not added
    void remove(const void * ptr) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = ranges.find(ptr);
        if (it != ranges.end() && --it->second.second == 0) {
            ranges.erase(it);
        }
    }
};

uint64_t llama_moe_cache_locked_file_bytes(void) {
    return llama_moe_cache_locked_files::get().total();
}

uint64_t llama_moe_cache_available_memory_linux(const char * root_c) {
    const std::string root = root_c != nullptr ? root_c : "";
    uint64_t res   = UINT64_MAX;
    bool     known = false;
    {
        std::ifstream f(root + "/proc/meminfo");
        std::string key;
        uint64_t value = 0;
        std::string unit;
        while (f >> key >> value) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                res   = value*1024;
                known = true;
                break;
            }
        }
    }
    std::ifstream fc(root + "/proc/self/cgroup");
    std::string line;
    while (std::getline(fc, line)) {
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) {
            continue;
        }
        const std::string ctrl = line.substr(a + 1, b - a - 1);
        std::string path = line.substr(b + 1);
        std::string dir_root;
        const char * f_max;
        const char * f_cur;
        const char * k_file;
        const char * k_shmem;
        const char * k_unevictable;
        if (line.compare(0, a, "0") == 0 && ctrl.empty()) {
            dir_root = root + "/sys/fs/cgroup";
            f_max = "/memory.max"; f_cur = "/memory.current"; k_file = "file"; k_shmem = "shmem"; k_unevictable = "unevictable";
        } else if (("," + ctrl + ",").find(",memory,") != std::string::npos) {
            dir_root = root + "/sys/fs/cgroup/memory";
            f_max = "/memory.limit_in_bytes"; f_cur = "/memory.usage_in_bytes"; k_file = "total_cache"; k_shmem = "total_shmem"; k_unevictable = "total_unevictable";
        } else {
            continue;
        }
        while (true) {
            const std::string dir = dir_root + (path == "/" ? "" : path);
            uint64_t lim = 0;
            uint64_t cur = 0;
            if (llama_moe_cache_read_u64(dir + f_max, lim) && lim < (UINT64_C(1) << 60) && llama_moe_cache_read_u64(dir + f_cur, cur)) {
                const uint64_t file  = llama_moe_cache_stat(dir + "/memory.stat", k_file);
                const uint64_t shmem = llama_moe_cache_stat(dir + "/memory.stat", k_shmem);
                // page cache that can be dropped: not tmpfs/shmem, and not mlock'd (counted as unevictable)
                const uint64_t cache = file > shmem ? file - shmem : 0;
                const uint64_t locked = llama_moe_cache_stat(dir + "/memory.stat", k_unevictable);
                cur -= std::min(cur, cache > locked ? cache - locked : 0);
                res   = std::min(res, lim > cur ? lim - cur : 0);
                known = true;
            }
            if (path.empty() || path == "/") {
                break;
            }
            const size_t p = path.find_last_of('/');
            path = p == 0 || p == std::string::npos ? "/" : path.substr(0, p);
        }
    }
    return known ? std::max<uint64_t>(1, res) : 0;
}

uint64_t llama_moe_cache_available_memory(void) {
#if defined(__linux__)
    return llama_moe_cache_available_memory_linux("");
#elif defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? (uint64_t) status.ullAvailPhys : 0;
#elif defined(__APPLE__) && defined(__MACH__)
    // free, inactive and purgeable pages (the CPU backend reports the total memory as free)
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    return ((uint64_t) vm.free_count + vm.inactive_count + vm.purgeable_count)*(uint64_t) vm_page_size;
#else
    return 0;
#endif
}

namespace {

// LLAMA_MOE_PROMPT_LEND=1: the cache lends slots to layer-major prompt groups (prompt_lend), default off
static bool llama_moe_cache_prompt_lend_env() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_MOE_PROMPT_LEND");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// a KV growth unmaps up to one chunk per bank too much, but each chunk is a call of about 0.06 ms at load: at most 1536 chunks. A power of two:
// the backends reserve the address range with the chunk as its alignment
static constexpr size_t llama_moe_cache_keep_chunk(size_t size) {
    size_t res = 2u << 20;
    while (size/res >= 1536) {
        res *= 2;
    }
    return res;
}
static_assert(llama_moe_cache_keep_chunk((size_t)  2048 << 20) ==  2u << 20, "small cache");
static_assert(llama_moe_cache_keep_chunk((size_t)  8000 << 20) ==  8u << 20, "16 GB card");
static_assert(llama_moe_cache_keep_chunk((size_t) 18960 << 20) == 16u << 20, "24 GB card");

// LLAMA_KV_LEND_KEEP=1 (with LLAMA_KV_LEND): the device buffer of the cache is mapped in chunks, so a growth of the KV takes memory
// from the ends of the banks and the other experts stay (resize), default off
static bool llama_moe_cache_kv_keep_env() {
    const char * keep = getenv("LLAMA_KV_LEND_KEEP");
    const char * lend = getenv("LLAMA_KV_LEND");
    return keep != nullptr && atoi(keep) != 0 && lend != nullptr && atoll(lend) > 0;
}

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        slot_map.assign(n_layer, nullptr);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        reset_slots(n_slots);
    }

    // empty all slots, keep the use statistics of the experts
    // the caller sets the slot maps to the new empty value
    void reset_slots(int32_t n_slots) {
        this->n_slots = n_slots;
        this->empty   = n_slots;
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // take slot s out of its list (a slot lent by prompt_lend): no list reaches it until link_head
    void unlink(int32_t s) {
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = -1;
    }

    // put an unlinked slot at the least recently used end of list c
    void link_head(int32_t s, int c) {
        prev[s] = -1;
        next[s] = head[c];
        if (head[c] >= 0) {
            prev[head[c]] = s;
        } else {
            tail[c] = s;
        }
        head[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }

    // the device admits experts without use(): each cached key gets a CRF of at least 1, so class_of() and victim() see a valid key
    void load(const std::vector<int32_t> & layers, const int32_t * dev_key_of, const int32_t * dev_ref, int64_t n_tokens) {
        for (int32_t il : layers) {
            clock[il] += n_tokens;
            std::fill(slot_map[il], slot_map[il] + n_expert, empty);
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        auto append = [&](int32_t s, int c) {
            prev[s] = tail[c];
            next[s] = -1;
            if (tail[c] >= 0) {
                next[tail[c]] = s;
            } else {
                head[c] = s;
            }
            tail[c] = s;
            list_of[s] = c;
        };
        n_filled = 0;
        uniq.clear();
        for (int32_t s = 0; s < n_slots; ++s) {
            const int32_t key = dev_key_of[s];
            key_of[s] = key;
            if (key < 0) {
                append(s, 0);
                continue;
            }
            const int32_t il = key_layer(key);
            GGML_ASSERT(il < (int32_t) slot_map.size() && slot_map[il] != nullptr && key_expert(key) < n_expert);
            slot_map[il][key_expert(key)] = s;
            if (dev_ref[s] != 0 || crf[key] < 1.0f) {
                use(il, key);
            }
            n_filled++;
            uniq.push_back(s);
        }
        std::stable_sort(uniq.begin(), uniq.end(), [&](int32_t a, int32_t b) {
            const bool ref_a = dev_ref[a] != 0;
            const bool ref_b = dev_ref[b] != 0;
            if (ref_a != ref_b) {
                return ref_b;
            }
            return last_use[key_of[a]] - clock[key_layer(key_of[a])] < last_use[key_of[b]] - clock[key_layer(key_of[b])];
        });
        for (int32_t s : uniq) {
            append(s, class_of(key_of[s]));
        }
        uniq.clear();
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// the CPU extra buffer types hold a repacked layout that cannot be read back
static bool llama_moe_cache_is_cpu_extra_buft(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        return false;
    }
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * it = get_extra_bufts ? get_extra_bufts(cpu_dev) : nullptr; it && *it; ++it) {
        if (*it == buft) {
            return true;
        }
    }
    return false;
}

// weights in CPU memory: host weights are uploaded from their data, the others are read with ggml_backend_tensor_get
// the weight behind a view of the whole tensor: llama_model_shared_host_views gives each later visit of a looped layer its own
// view of the shared weights and scales, so the physical owner lookup compares the weights behind the views
static const ggml_tensor * llama_moe_cache_view_root(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr && t->view_offs == 0 && t->view_src->type == t->type &&
            ggml_are_same_shape(t, t->view_src) && ggml_are_same_stride(t, t->view_src)) {
        t = t->view_src;
    }
    return t;
}

static bool llama_moe_cache_same_roots(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const ggml_tensor * x, const ggml_tensor * y) {
        return llama_moe_cache_view_root(x) == llama_moe_cache_view_root(y);
    });
}

static bool llama_moe_cache_same_roots(const std::vector<llama_moe_cache_scales> & a, const std::vector<llama_moe_cache_scales> & b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const llama_moe_cache_scales & x, const llama_moe_cache_scales & y) {
        for (size_t k = 0; k < x.size(); ++k) {
            if (llama_moe_cache_view_root(x[k]) != llama_moe_cache_view_root(y[k])) {
                return false;
            }
        }
        return true;
    });
}

static bool llama_moe_cache_is_cpu_weight(const ggml_tensor * t) {
    if (t->buffer == nullptr || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) && !llama_moe_cache_is_cpu_extra_buft(buft);
}

// the layers a context of ctx_type executes: a target context never runs the embedded NextN/MTP layers after the trunk
// and an MTP context runs only them (same rule as the KV cache layer filter in llama-model.cpp)
// models that repurpose n_layer_nextn for a router layer the trunk attends, or that have no trunk, keep every layer
// LLAMA_MOE_CACHE_SKIP_MTP=0 caches every layer again
static void llama_moe_cache_layer_range(const llama_model & model, enum llama_context_type ctx_type, size_t & il_begin, size_t & il_end) {
    const auto & hp = model.hparams;
    const char * env = getenv("LLAMA_MOE_CACHE_SKIP_MTP");
    const bool skip = env == nullptr || strcmp(env, "0") != 0;
    const bool has_mtp_layers = skip && hp.n_layer_nextn > 0 && hp.n_layer() > 0 && hp.router_layer < 0 && hp.n_layer() < model.layers.size();
    il_begin = 0;
    il_end   = model.layers.size();
    if (has_mtp_layers) {
        if (ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            il_begin = hp.n_layer();
        } else {
            il_end   = hp.n_layer();
        }
    }
}

// the scheduler only reads host weights, so the experts of other CPU buffers can only be read from the cache
static bool llama_moe_cache_needs_cache(const ggml_tensor * t) {
    return t != nullptr && llama_moe_cache_is_cpu_weight(t) && !ggml_backend_buffer_is_host(t->buffer);
}

// copy of the graph of t in ctx: the tensors in map are replaced, the host weights are kept, nullptr if the graph has any other leaf
static ggml_tensor * llama_moe_cache_copy_graph(ggml_context * ctx, ggml_tensor * t, std::unordered_map<const ggml_tensor *, ggml_tensor *> & map) {
    const auto it = map.find(t);
    if (it != map.end()) {
        return it->second;
    }
    if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
        return llama_moe_cache_is_cpu_weight(t) && ggml_backend_buffer_is_host(t->buffer) ? t : nullptr;
    }

    // the sources first: the nodes of the copy are allocated in the order of the context
    ggml_tensor * src[GGML_MAX_SRC] = {};
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (t->src[j] != nullptr && (src[j] = llama_moe_cache_copy_graph(ctx, t->src[j], map)) == nullptr) {
            return nullptr;
        }
    }
    ggml_tensor * view_src = nullptr;
    if (t->view_src != nullptr && (view_src = llama_moe_cache_copy_graph(ctx, t->view_src, map)) == nullptr) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
    memcpy(res->nb, t->nb, sizeof(t->nb));
    memcpy(res->op_params, t->op_params, sizeof(t->op_params));
    res->op        = t->op;
    res->flags     = t->flags;
    res->view_src  = view_src;
    res->view_offs = t->view_offs;
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        res->src[j] = src[j];
    }
    ggml_set_name(res, t->name);
    map[t] = res;
    return res;
}

static std::vector<ggml_tensor *> llama_moe_cache_layer_biases(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_exps_b, layer.ffn_up_exps_b, layer.ffn_down_exps_b, layer.ffn_gate_up_exps_b }) {
        if (t != nullptr && llama_moe_cache_is_cpu_weight(t) && ggml_backend_buffer_is_host(t->buffer)) {
            res.push_back(t);
        }
    }
    return res;
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    // on XNU, both vm.free_count and vm.external_page_count include vm.speculative_count;
    // subtract it from vm.free_count so speculative pages are only counted once
    const size_t free_pages = vm.free_count > vm.speculative_count ? (size_t) (vm.free_count - vm.speculative_count) : 0;
    const size_t pages = free_pages + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__)
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__)
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        // A failed start must not unwind past workers waiting on cv_work. Jobs are taken from
        // one queue, so any nonempty subset can serve every slot. With none, fall back to mmap.
        static const bool fallback = [] {
            const char * e = getenv("LLAMA_MOE_CACHE_READER_FALLBACK");
            return e == nullptr || atoi(e) != 0;
        }();
        if (fallback && stages.empty()) {
            return;
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            try {
                workers.emplace_back([this] { worker(); });
            } catch (const std::exception & err) {
                if (!fallback) {
                    throw;
                }
                LLAMA_LOG_WARN("%s: started %d of %d direct I/O workers: %s%s\n", __func__, i, n_threads,
                        err.what(), i == 0 ? ", reading experts through mmap" : "");
                if (i == 0) {
                    return;
                }
                break;
            }
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, (int) workers.size(), n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the scheduler's prefetch copies run on a second backend of the same device: it shares that device's stage when the slots have
    // events, which order the reuse of a slot across both backends
    stage * find_stage(ggml_backend_t backend) {
        const auto it = stages.find(backend);
        if (it != stages.end()) {
            return &it->second;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        for (auto & [b, st] : stages) {
            if (dev != nullptr && ggml_backend_get_device(b) == dev && !st.slots.empty() && st.slots[0].event != nullptr) {
                return &st;
            }
        }
        return nullptr;
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        stage * stp = ok ? find_stage(backend) : nullptr;
        if (stp == nullptr) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = *stp;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    // the same registrations with a reference more
    void share(const moe_cache_pins & other) {
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : other.handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
            }
        }
    }

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                llama_moe_cache_locked_files::get().remove(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() == LLAMA_LOAD_MODE_MMAP && !llama_moe_cache_ingraph_mapped_for(model)) {
            return 0;
        }
        const bool pin_mapped = model.load_mode() == LLAMA_LOAD_MODE_MMAP && llama_moe_cache_ingraph_mapped_enabled();
        if ((model.load_mode() != LLAMA_LOAD_MODE_AUTO && !pin_mapped) || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        size_t rem            = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);
        // LLAMA_MOE_CACHE_PIN_MAX_MIB=N: page-lock at most N MiB in this process, for Windows PCs with a small page file, where
        // locked pages count as commit. The tensors are taken in file order, so the first layers keep the fast uploads
        if (const char * env = getenv("LLAMA_MOE_CACHE_PIN_MAX_MIB"); env != nullptr && *env != '\0') {
            const size_t cap = (size_t) std::max(0LL, atoll(env)) << 20;
            rem = std::min(rem, cap > tab.total_bytes ? cap - tab.total_bytes : 0);
        }

        if (pin_mapped && n_bytes > rem) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_INGRAPH_MAPPED: %.2f MiB of mmap'd experts do not fit in the pin budget of %.2f MiB, not pinned\n", __func__,
                n_bytes/1024.0/1024.0, rem/1024.0/1024.0);
            return 0;
        }

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            llama_moe_cache_locked_files::get().add(ptr, size);
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;
        if (pin_mapped && n_pinned == n_bytes) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_INGRAPH_MAPPED=1 engaged, %zu mmap'd expert tensors can be looked up and filled within the graph\n", __func__, ranges.size());
        }

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // Host-routed Gemma: only the down projection can arrive after the gate/up matmul.
    // The cache owns one copy queue. Source pointers refer to immutable expert weights.
    struct down_dma {
        bool enabled = false;
        bool tried   = false;
        ggml_backend_ptr queue;
        ggml_backend_event_ptr start, ready;
        struct region { const void * src; size_t offset, size; };
        region parts[24];
        size_t splits = 0;
        size_t immediate = 0;
        int count = 0;
        int join  = 0;
        ggml_tensor * bank = nullptr;

        ~down_dma() {
            if (tried) {
                LLAMA_LOG_INFO("Gemma MoE down DMA: %zu split waits, %zu serial fallbacks\n", splits, immediate);
            }
        }

        void init(const llama_model & model, ggml_backend_t backend) {
            static const bool opt_in = [] {
                const char * value = std::getenv("LLAMA_MOE_CACHE_GEMMA_DMA");
                return value && std::strcmp(value, "1") == 0;
            }();
            if (opt_in && model.arch == LLM_ARCH_GEMMA4 && model.hparams.n_expert_used_max() == 8) {
                const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
                enabled = reg && std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && ggml_backend_reg_dev_count(reg) == 1;
            }
        }

        // Ignore metadata views, but reject any earlier reader of the down bank.
        static int boundary(ggml_cgraph * graph, ggml_tensor * gate, ggml_tensor * down) {
            bool seen_gate = false;
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                const ggml_tensor * t = ggml_graph_node(graph, i);
                if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                    continue;
                }
                if (t->op != GGML_OP_GET_ROWS && t->op != GGML_OP_MUL_MAT_ID && t->op != GGML_OP_GLU) {
                    return 0;
                }
                for (int k = 0; k < GGML_MAX_SRC; ++k) {
                    const ggml_tensor * src = t->src[k];
                    if (!src) {
                        continue;
                    }
                    const ggml_tensor * base = src->view_src ? src->view_src : src;
                    if (base == down) {
                        return seen_gate && k == 0 && t->op == GGML_OP_MUL_MAT_ID ? i : 0;
                    }
                    seen_gate |= base == gate && k == 0 && t->op == GGML_OP_MUL_MAT_ID;
                }
            }
            return 0;
        }

        void submit(ggml_backend_t backend, ggml_cgraph * graph, ggml_backend_sched_t sched) {
            if (!tried) {
                tried = true;
                const auto dev = ggml_backend_get_device(backend);
                queue.reset(ggml_backend_dev_init(dev, "copy"));
                start.reset(ggml_backend_event_new(dev));
                ready.reset(ggml_backend_event_new(dev));
                if (!start || !ready) {
                    queue.reset();
                }
            }
            // The gate, scales and slot map are now enqueued. Give them PCIe priority.
            if (queue) {
                ggml_backend_event_record(start.get(), backend);
                ggml_backend_event_wait(queue.get(), start.get());
            }
            for (int i = 0; i < count; ++i) {
                const auto & p = parts[i];
                ggml_backend_tensor_set_async(queue ? queue.get() : backend, bank, p.src, p.offset, p.size);
            }
            count = 0;
            if (queue) {
                ggml_backend_event_record(ready.get(), queue.get());
                if (ggml_backend_sched_set_copy_wait(sched, graph, join, ready.get())) {
                    if (++splits == 1) {
                        LLAMA_LOG_INFO("%s: first Gemma MoE down DMA split at node %d\n", __func__, join);
                    }
                    return;
                }
                ggml_backend_event_wait(backend, ready.get());
            }
            ++immediate;
        }
    } dma;

    // the group that a device caches in its compute buffer
    struct borrowed {
        int32_t ig = -1; // -1 if none

        // where the banks were when last filled, no buffer if they must be filled again
        ggml_backend_buffer_t buf      = nullptr;
        const void *          data     = nullptr;
        size_t                buf_size = 0;

        // size of the experts that the banks hold, without allocations: of those that a load would hold (see borrow)
        size_t n_bytes = 0;
    };

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        borrowed borrow;
        int64_t  n_fill = 0; // times the borrowed banks were filled
    };

    struct seed_rec {
        const ggml_tensor * w;
        const ggml_tensor * bank;
        int32_t expert;
        int32_t slot;
    };

    // the layer being seeded from a large batch, per group: with several devices the copies of their splits can interleave
    struct seed_state {
        int32_t il = -1;
        std::vector<int32_t> old_slots;
        std::vector<moe_cache_lru::fill> fills;
        uint32_t done = 0;
        std::vector<seed_rec> pending;

        std::vector<int32_t> old_key_of;
        std::vector<int32_t> old_prev;
        std::vector<int32_t> old_next;
        std::vector<int8_t>  old_list_of;
        std::array<int32_t, moe_cache_lru::n_class> old_head = {};
        std::array<int32_t, moe_cache_lru::n_class> old_tail = {};
        struct use_rec {
            int32_t key;
            float   crf;
            int64_t last_use;
        };
        std::vector<use_rec> old_use;
        uint64_t gen = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        int32_t n_slots_made = 0; // slots that the banks were allocated for, see resize
        moe_cache_lru lru;
        uint64_t gen = 0;
        seed_state sd;

        ggml_tensor * map   = nullptr;
        ggml_tensor * state = nullptr;
        uint64_t dev_gen    = UINT64_MAX;
        bool     dev_newer  = false;
        mutable bool lend_clamp_logged = false; // prompt_lend logged that a layer's slots stay linked
        int64_t  dev_tokens = 0;
        size_t   expert_bytes = 0;
        bool     dev_ok       = false;
        bool     dev_lookup   = false;
        bool host = true; // all of its experts are in host memory, else they are read with ggml_backend_tensor_get

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            ggml_tensor * carry    = nullptr; // I32 [n_layer] layer::cpu_acc, if the device leaves misses to the host part
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;

        struct {
            ggml_context_ptr        ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor *           dev_map  = nullptr; // I32 [n_expert, n_layer] device-resident slot map
            std::vector<int32_t>    shadow;             // host mirror (-1 if uncached)
            uint64_t                sync_gen = UINT64_MAX;
            bool                    ok       = false;
            bool                    looped   = false; // a layer of the group reads the expert weights of another layer
        } early;
        bool dev_again = false; // resize() has to make dev again for the new number of slots
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t phys_il = -1;               // canonical physical layer index (deduplicates looped virtual layers)
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * dev_slot_map = nullptr; // I32 [1, n_expert] view in device memory (LLAMA_MOE_CACHE_EARLY_RESIDENT=1)
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        std::vector<std::array<const float *, LLAMA_MOE_CACHE_SCALE_COUNT>> pinned_scales;
        std::vector<const void *> host_dev;
    };

    struct binding {
        int32_t id;           // device
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
        size_t calls  = 0;
    };

    static constexpr int64_t max_batch = 32;
    static_assert(max_batch == llama_moe_cache::n_small_max, "the small ubatches of the cache");

    static constexpr size_t min_copy_bytes = 4u*1024*1024;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;
    bool    no_alloc;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;
    stats stats_upload;
    stats stats_seed;
    size_t n_batches        = 0;
    size_t n_large_ubatches = 0;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // host experts -> cached experts, one binding for each device that caches them
    // the layers that share their experts (e.g. the loop passes of inkling2_loop) can be on different devices with a layer split
    std::unordered_map<const ggml_tensor *, std::vector<binding>> bindings;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part
    std::unordered_map<const ggml_tensor *, ggml_tensor *> resident;

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CPU_MISS=1 (default off): the Strata-style CPU miss path, one switch for: a CPU share of 1 (unless --moe-cache-cpu-share
    // sets one) served by the host part of the lookup within the graph, promotion of the CPU-served misses that recur
    // (LLAMA_MOE_CPU_POOL_PROMOTE, by default from the share of the experts the cache holds) and the shared expert forked after the
    // host call (GGML_CUDA_SHEXP_LATE_FORK=1). An explicit value of any of those variables wins.
    bool ingraph_mapped  = false; // LLAMA_MOE_CACHE_INGRAPH_MAPPED is on for this model
    bool cpu_miss        = false;
    bool cpu_miss_share  = false; // LLAMA_MOE_CPU_MISS set the CPU share (no explicit --moe-cache-cpu-share)
    bool promote_default = false; // LLAMA_MOE_CPU_MISS without an explicit LLAMA_MOE_CPU_POOL_PROMOTE: the threshold follows the cache size
    // LLAMA_MOE_CPU_POOL_PROMOTE=X (X > 0, default off): with the host part of a CPU share, once the cache is full a miss of a small ubatch is
    // copied to the device only if its CRF (decayed use count, half-life 128 tokens, this use included) is at least X; the CPU computes
    // the others, so an expert is promoted on its second use within about a half-life for X = 1.5 (Strata: promote after 2 CPU misses)
    float promote = 0.0f;

    // the CPU share of the lookups within the graph: the device copies the misses that it leaves to the host, the selected experts and
    // the input of the layer to host memory and calls serve() (see ggml_internal_host_call), which computes these misses from the host experts
    // while the device computes the other experts. The device adds the result after both (see ggml_internal_host_add)
    struct host_part {
        // the CPU part of a layer for a number of tokens: the expert chain of the split path, from and to the host memory
        struct part {
            impl * cache = nullptr;
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf; // memory of its nodes, if they do not fit in the scratch memory
            ggml_cgraph * graph = nullptr;
            int64_t n_ids    = 0;
            int64_t n_result = 0;
            int32_t pool_layer = -1; // LLAMA_MOE_CPU_POOL: the experts of the graph in the worker pool, -1: the graph is computed
            int32_t n_tokens   = 0;
        };

        bool    ok = false;
        int32_t id = -1; // device

        ggml_backend_buffer_ptr buf;     // host memory of the device: the count, the arguments of the call, the result
        ggml_backend_buffer_ptr buf_cpu; // the same memory, for the tensors of the parts
        uint8_t * base       = nullptr;  // nullptr if the graphs are only measured
        void (*coherent_free)(void *) = nullptr; // HIP: base is coherent host memory of the backend, which calls serve() on its own thread
        bool one_stream      = false;    // HIP: the backend runs the copies, the calls and the experts one after the other
        size_t    size       = 0;
        size_t    off_result = 0;

        // serve() runs on the thread that computes the graph or waits for it, with a CPU backend of its own
        // (if that thread does not come in time, on a thread of the device backend)
        ggml_backend_ptr  backend;
        ggml_threadpool_t threadpool   = nullptr;
        int32_t           n_threads    = 0; // of the CPU backend
        int32_t           n_threads_tp = 0; // of the threadpool
        std::atomic<int32_t> n_threads_next{1}; // of the context, for the next graph
        decltype(ggml_threadpool_new)             * threadpool_new  = nullptr;
        decltype(ggml_threadpool_free)            * threadpool_free = nullptr;
        decltype(ggml_backend_cpu_set_threadpool) * set_threadpool  = nullptr;
        ggml_backend_set_n_threads_t                set_n_threads   = nullptr;

        std::vector<std::unique_ptr<part>>   parts;   // [n_layer*max_in_graph]
        std::vector<ggml_backend_buffer_ptr> scratch; // [max_in_graph] memory of the nodes of the parts, one part is computed at a time

        std::atomic<size_t> n_cpu{0}; // misses computed since the last download
        std::atomic<bool>   failed{false};
        llama_moe_host_pool pool; // LLAMA_MOE_CPU_POOL=1: workers of their own for the experts of serve()
    } hp;

    std::unique_ptr<moe_cache_reader> reader;

    // prompt-time loans of slots (LLAMA_MOE_PROMPT_LEND, see llama-moe-cache-lend.h and prompt_lend)
    using lend_alloc_t  = ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t, size_t);
    using lend_chunk_t  = size_t (*)(ggml_backend_buffer_t);
    using lend_commit_t = size_t (*)(ggml_backend_buffer_t, size_t, size_t);
    lend_chunk_t  lend_chunk    = nullptr;
    lend_commit_t lend_decommit = nullptr;
    lend_commit_t lend_recommit = nullptr;
    // tells the backend what a prompt borrows, so that it keeps nothing in memory that is only free for the prompt (optional)
    using lend_note_t = void (*)(ggml_backend_buffer_t, size_t);
    lend_note_t lend_note = nullptr;
    std::vector<std::pair<ggml_backend_buffer_t, size_t>> lend_noted;
    void lend_note_add(ggml_backend_buffer_t buf, size_t bytes) {
        if (lend_note == nullptr) {
            return;
        }
        auto it = std::find_if(lend_noted.begin(), lend_noted.end(), [&](const auto & x) { return x.first == buf; });
        if (it == lend_noted.end()) {
            it = lend_noted.insert(it, { buf, 0 });
        }
        it->second += bytes;
        lend_note(buf, it->second);
    }
    void lend_note_clear() {
        for (const auto & x : lend_noted) {
            lend_note(x.first, 0);
        }
        lend_noted.clear();
    }
    llama_moe_cache_lend_book lend;
    // A retry that changes lookup ownership must precede graph selection (LLAMA_MOE_PROMPT_LEND_RETRY_SAFE, default on).
    static bool lend_retry_safe_env() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_MOE_PROMPT_LEND_RETRY_SAFE");
            return e == nullptr || strcmp(e, "0") != 0; // default on, =0 restores the retry inside prepare()
        }();
        return on;
    }
    const bool lend_retry_safe = lend_retry_safe_env();
    int64_t lend_deferred = 0;
    bool    lend_on       = false; // the device buffers of the cache are lendable
    size_t  lend_margin   = 64u << 10;
    bool    lend_log      = getenv("LLAMA_MOE_PROMPT_LEND_LOG") != nullptr && atoi(getenv("LLAMA_MOE_PROMPT_LEND_LOG")) != 0; // synchronize after a return (timing)
    bool    lend_stuck    = false; // a return could not map every chunk again: retried before each ubatch
    int64_t lend_n        = 0;     // loans
    int64_t lend_n_return = 0;     // returns
    size_t  lend_bytes    = 0;     // bytes unmapped by the current loans
    size_t  lend_bytes_max = 0;
    size_t  lend_restored = 0;     // expert bytes uploaded again by the returns
    int64_t lend_t_us     = 0;     // host time of the loans and returns

    // the device buffer of device d with lendable memory (every tensor of d.ctx placed as ggml_backend_alloc_ctx_tensors_from_buft
    // would), nullptr if the backend has no lendable buffers
    ggml_backend_buffer_t lend_alloc_buf(device & d, bool kv_keep) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(d.buft);
        ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            return nullptr;
        }
        auto fa = (lend_alloc_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_lendable_buffer_alloc");
        auto fc = (lend_chunk_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_lendable_chunk");
        auto fd = (lend_commit_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_lendable_decommit");
        auto fr = (lend_commit_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_lendable_recommit");
        if (fa == nullptr || fc == nullptr || fd == nullptr || fr == nullptr) {
            return nullptr;
        }
        const char * e = getenv("LLAMA_MOE_PROMPT_LEND_CHUNK_MIB");
        size_t chunk_hint = e != nullptr ? (size_t) std::max(0, atoi(e)) << 20 : 0;
        const size_t size = ggml_backend_alloc_ctx_tensors_from_buft_size(d.ctx.get(), d.buft);
        if (e == nullptr && kv_keep && !llama_moe_cache_prompt_lend_env()) {
            chunk_hint = llama_moe_cache_keep_chunk(size);
        }
        const int64_t t0 = ggml_time_us();
        ggml_backend_buffer_t buf = size > 0 ? fa(d.buft, size, chunk_hint) : nullptr;
        if (buf == nullptr) {
            return nullptr;
        }
        ggml_tallocr talloc = ggml_tallocr_new(buf);
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            enum ggml_status st = GGML_STATUS_SUCCESS;
            if (t->data == nullptr) {
                if (t->view_src == nullptr) {
                    st = ggml_tallocr_alloc(&talloc, t);
                } else if (t->buffer == nullptr) {
                    st = ggml_backend_view_init(t);
                }
            } else if (t->view_src != nullptr && t->buffer == nullptr) {
                st = ggml_backend_view_init(t);
            }
            if (st != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_WARN("%s: cannot place %s in the lendable buffer, the MoE cache is not lendable\n", __func__, t->name);
                for (ggml_tensor * u = ggml_get_first_tensor(d.ctx.get()); u != nullptr; u = ggml_get_next_tensor(d.ctx.get(), u)) {
                    if (u->buffer == buf) {
                        u->data   = nullptr;
                        u->buffer = nullptr;
                    }
                }
                ggml_backend_buffer_free(buf);
                return nullptr;
            }
        }
        lend_chunk    = fc;
        lend_decommit = fd;
        lend_recommit = fr;
        lend_note     = (lend_note_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_prompt_lent");
        LLAMA_LOG_INFO("%s: MoE cache on %s: %.2f MiB lendable in chunks of %zu KiB, mapped in %.1f ms (%s)\n", __func__,
            ggml_backend_buft_name(d.buft), size/1048576.0, fc(buf)/1024, (ggml_time_us() - t0)/1000.0,
            kv_keep ? "LLAMA_KV_LEND_KEEP" : "LLAMA_MOE_PROMPT_LEND");
        return buf;
    }

    static size_t bank_offset(const ggml_tensor * bank) {
        return (size_t) ((const char *) bank->data - (const char *) ggml_backend_buffer_get_base(bank->buffer));
    }

    bool lend_holds(int32_t ig) const {
        for (const auto & w : lend.win) {
            if (w.ig == ig) {
                return true;
            }
        }
        return false;
    }

    // take the slots of a window out of the lists and note its experts, for restore_window
    void evict_window(group & g, llama_moe_cache_lend_window & w) {
        // the host must hold the newest state of the group, and no queued graph may still read the window
        if (g.dev_newer) {
            download_lookup(g);
        }
        download(g);
        ggml_backend_synchronize(devices[g.id].backend);
        moe_cache_lru & lru = g.lru;
        for (int32_t s = w.s0; s < w.s0 + w.n; ++s) {
            const int32_t key = lru.key_of[s];
            if (key >= 0) {
                const int32_t il = lru.key_layer(key);
                const int32_t e  = lru.key_expert(key);
                if (lru.slot_map[il] != nullptr && lru.slot_map[il][e] == s) {
                    lru.slot_map[il][e] = lru.empty;
                }
                lru.key_of[s] = -1;
                lru.n_filled--;
                w.evicted.emplace_back(s, key);
            }
            lru.unlink(s);
        }
        g.gen++;
        g.dev.host_newer = true;
    }

    // LLAMA_MOE_PROMPT_CHAIN_LAYER: a loan whose memory stays mapped and goes to the uploads of a prompt, one place per expert tensor of a layer
    std::vector<llama_moe_cache::stage_place> stage_places;
    const std::vector<llama_moe_cache::stage_place> & prompt_stage(ggml_backend_t backend, size_t bytes, double max_frac) {
        if (!stage_places.empty() || reader || lend_stuck || bytes == 0) {
            return stage_places;
        }
        const int64_t t0 = ggml_time_us();
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        // the group with the most memory: its window is the smallest share of it
        int32_t best = -1;
        int64_t best_n = 0;
        size_t  best_size = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.n_slots == 0 || g.banks.empty() || g.sd.il >= 0 || is_borrowed((int32_t) ig) || ggml_backend_get_device(devices[g.id].backend) != dev) {
                continue;
            }
            size_t nb_min = SIZE_MAX, slot_bytes = 0;
            for (const ggml_tensor * bank : g.banks) {
                nb_min = std::min(nb_min, bank->nb[2]);
                slot_bytes += bank->nb[2];
            }
            const int64_t spare = llama_moe_cache_lend_spare(g.n_slots, g.lru.n_expert, (int64_t) (max_frac*g.n_slots), lend.n_held((int32_t) ig));
            const int64_t n     = std::min<int64_t>(spare, (int64_t) ((bytes + std::min(lend_margin, nb_min/2) + 512 + nb_min - 1)/nb_min));
            if (n < 2 || g.n_slots*slot_bytes <= best_size) {
                continue;
            }
            best      = (int32_t) ig;
            best_n    = n;
            best_size = g.n_slots*slot_bytes;
        }
        if (best < 0) {
            return stage_places;
        }
        group & g = groups[best];
        llama_moe_cache_lend_window w;
        w.ig = best;
        w.n  = (int32_t) best_n;
        w.s0 = llama_moe_cache_lend_choose_window(g.n_slots, g.lru.key_of.data(), g.lru.list_of.data(), lend.held_prefix(best, g.n_slots), w.n);
        if (w.s0 < 0) {
            return stage_places;
        }
        for (ggml_tensor * bank : g.banks) {
            // the first bytes of the window stay as they are: a kernel that reads the slot before it may read a little past its end
            const size_t begin = GGML_PAD((size_t) w.s0*bank->nb[2] + std::min(lend_margin, bank->nb[2]/2), 512);
            const size_t end   = (size_t) (w.s0 + w.n)*bank->nb[2];
            if (end < begin + 512) {
                stage_places.clear();
                return stage_places;
            }
            stage_places.push_back({ bank, begin, (end - begin)/512*512 });
        }
        evict_window(g, w);
        LLAMA_LOG_INFO("llama_moe_cache: %d slots for the uploads of a prompt: %zu places of %.2f MiB and more, %zu experts evicted, %.2f ms (LLAMA_MOE_PROMPT_CHAIN_LAYER)\n",
            w.n, stage_places.size(), std::min_element(stage_places.begin(), stage_places.end(), [](const auto & a, const auto & b) { return a.size < b.size; })->size/1048576.0,
            w.evicted.size(), (ggml_time_us() - t0)/1000.0);
        lend.win.push_back(std::move(w));
        return stage_places;
    }

    // unmap whole chunks of slot windows of the groups on backend's device, about `bytes` (each group at most max_frac of its slots),
    // after evicting their experts; returns the bytes unmapped (the device sees them free)
    size_t prompt_lend(ggml_backend_t backend, size_t bytes, double max_frac) {
        if (!lend_on || reader || bytes == 0 || lend_stuck) {
            return 0;
        }
        const int64_t t0 = ggml_time_us();
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        struct cand {
            int32_t ig;
            std::vector<size_t> nb;
            size_t chunk;
            int64_t n_max;
            size_t slot_bytes;
        };
        std::vector<cand> cands;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            // layers moved to the compute buffer have nothing to lend, and their banks belong to an earlier graph: that buffer may be gone
            if (g.n_slots == 0 || g.banks.empty() || g.sd.il >= 0 || is_borrowed((int32_t) ig) || ggml_backend_get_device(devices[g.id].backend) != dev) {
                continue;
            }
            const size_t chunk = lend_chunk(g.banks[0]->buffer);
            if (chunk == 0) {
                continue;
            }
            // a whole layer's worth of slots stays linked (see llama_moe_cache_lend_spare)
            const int64_t cap   = (int64_t) (max_frac*g.n_slots);
            const int64_t held  = lend.n_held((int32_t) ig);
            const int64_t spare = llama_moe_cache_lend_spare(g.n_slots, g.lru.n_expert, cap, held);
            if (spare < cap - held && !g.lend_clamp_logged) {
                g.lend_clamp_logged = true;
                LLAMA_LOG_INFO("%s: group %zu: %d slots for %d experts, at most %lld lent (%lld held) so a layer's experts stay linked\n",
                    __func__, ig, g.n_slots, g.lru.n_expert, (long long) (spare + held), (long long) held);
            }
            cand c { (int32_t) ig, {}, chunk, spare, 0 };
            for (const ggml_tensor * bank : g.banks) {
                c.nb.push_back(bank->nb[2]);
                c.slot_bytes += bank->nb[2];
            }
            if (c.n_max >= 2) {
                cands.push_back(std::move(c));
            }
        }
        std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.n_max*a.slot_bytes > b.n_max*b.slot_bytes; });
        size_t left = bytes;
        std::vector<llama_moe_cache_lend_window> plan;
        for (const cand & c : cands) {
            if (left == 0) {
                break;
            }
            const group & g = groups[c.ig];
            int64_t n = llama_moe_cache_lend_slots(c.nb, left, c.n_max, c.chunk, lend_margin);
            const std::vector<int32_t> h = lend.held_prefix(c.ig, g.n_slots);
            int32_t s0 = -1;
            while (n >= 2 && (s0 = llama_moe_cache_lend_choose_window(g.n_slots, g.lru.key_of.data(), g.lru.list_of.data(), h, (int32_t) n)) < 0) {
                n = n*3/4;
            }
            if (s0 < 0) {
                continue;
            }
            llama_moe_cache_lend_window w;
            w.ig = c.ig;
            w.s0 = s0;
            w.n  = (int32_t) n;
            size_t freeable = 0;
            for (const ggml_tensor * bank : g.banks) {
                const size_t off = bank_offset(bank);
                const auto r = llama_moe_cache_lend_interior(off + (size_t) s0*bank->nb[2], off + (size_t) (s0 + n)*bank->nb[2], c.chunk, lend_margin);
                if (r.second > 0) {
                    w.ranges.push_back(r);
                    freeable += r.second;
                }
            }
            if (freeable == 0) {
                continue;
            }
            left -= std::min(left, freeable);
            plan.push_back(std::move(w));
        }
        if (plan.empty()) {
            return 0;
        }
        size_t freed = 0;
        size_t filled = 0;
        for (auto & w : plan) {
            group & g = groups[w.ig];
            evict_window(g, w);
            filled += w.evicted.size();
            ggml_backend_buffer_t buf = g.banks[0]->buffer;
            size_t n = 0;
            for (const auto & r : w.ranges) {
                n += lend_decommit(buf, r.first, r.second);
            }
            freed += n;
            lend_note_add(buf, n);
            lend.win.push_back(std::move(w));
        }
        lend_n++;
        lend_bytes     += freed;
        lend_bytes_max  = std::max(lend_bytes_max, lend_bytes);
        const int64_t dt = ggml_time_us() - t0;
        lend_t_us += dt;
        LLAMA_LOG_INFO("llama_moe_cache: prompt loan: %.2f MiB of %.2f MiB asked unmapped (%zu windows, %zu experts evicted, %.2f ms), lent now %.2f MiB\n",
            freed/1048576.0, bytes/1048576.0, plan.size(), filled, dt/1000.0, lend_bytes/1048576.0);
        return freed;
    }

    // upload the evicted experts of a mapped-again window (async on the group's backend) and put its slots back in the lists
    size_t restore_window(group & g, const llama_moe_cache_lend_window & w) {
        ggml_backend_t backend = devices[g.id].backend;
        moe_cache_lru & lru = g.lru;
        size_t bytes = 0;
        std::vector<bool> filled(w.n, false);
        for (const auto & [s, key] : w.evicted) {
            const int32_t il = lru.key_layer(key);
            const int32_t e  = lru.key_expert(key);
            // cached again in another slot meanwhile (e.g. seeded)
            if (lru.slot_map[il] == nullptr || lru.slot_map[il][e] != lru.empty) {
                continue;
            }
            const layer & ly = layers[il];
            if (ly.experts.size() != g.banks.size()) {
                continue;
            }
            for (size_t ip = 0; ip < ly.experts.size(); ++ip) {
                const ggml_tensor * wt   = ly.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t es = wt->nb[2];
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) wt->data + (size_t) e*es, (size_t) s*bank->nb[2], es);
                bytes += es;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, ly.scales[ip][k].data() + (size_t) e*rows, (size_t) s*scale_size, scale_size);
                    }
                }
            }
            lru.slot_map[il][e] = s;
            lru.key_of[s] = key;
            lru.n_filled++;
            lru.link_head(s, lru.class_of(key));
            filled[s - w.s0] = true;
        }
        for (int32_t s = w.s0; s < w.s0 + w.n; ++s) {
            if (!filled[s - w.s0]) {
                lend_empty.emplace_back(w.ig, s);
                lru.link_head(s, 0); // empty: the first victims
            }
        }
        g.gen++;
        g.dev.host_newer = true;
        return bytes;
    }

    // the experts the end of a one-pass prompt used, by layer, and the slots its loan gave back empty (an evicted expert that the seed cached
    // in another slot leaves its own free; on a cache that was not full they were never filled). See idle_fill()
    std::vector<std::vector<int32_t>> lend_counts;
    std::vector<std::pair<int32_t, int32_t>> lend_empty; // group, slot

    // upload the most used experts that are not cached into those slots, at most max_bytes: called between requests. Returns the bytes
    // uploaded, 0 when nothing is left to do. On an RTX 5060 Ti (PCIe 3) 1260 MiB of empty slots cost the next 4K prompt 352 to 388 ms
    size_t idle_fill(size_t max_bytes) {
        if (reader || !lend.empty() || lend_empty.empty() || lend_counts.empty()) {
            return 0;
        }
        size_t bytes = 0;
        while (!lend_empty.empty() && bytes == 0) {
            const int32_t ig = lend_empty.back().first;
            group & g = groups[ig];
            moe_cache_lru & lru = g.lru;
            if (g.dev_newer) {
                download_lookup(g);
            }
            download(g);
            std::vector<std::pair<int32_t, int32_t>> cand; // -count, key
            for (size_t il = 0; il < lend_counts.size(); ++il) {
                if (layers[il].ig != ig || layers[il].experts.size() != g.banks.size() || lru.slot_map[il] == nullptr || (int64_t) lend_counts[il].size() != lru.n_expert) {
                    continue;
                }
                for (int32_t e = 0; e < (int32_t) lend_counts[il].size(); ++e) {
                    if (lend_counts[il][e] > 0 && lru.slot_map[il][e] == lru.empty) {
                        cand.emplace_back(-lend_counts[il][e], lru.make_key((int32_t) il, e));
                    }
                }
            }
            std::sort(cand.begin(), cand.end());
            llama_moe_cache_lend_window w;
            w.ig = ig;
            for (size_t i = 0; i < cand.size() && !lend_empty.empty() && lend_empty.back().first == ig && bytes < max_bytes; ) {
                const int32_t s = lend_empty.back().second;
                lend_empty.pop_back();
                if (lru.key_of[s] >= 0) {
                    continue; // filled by a reply meanwhile
                }
                const int32_t key = cand[i++].second;
                lru.unlink(s);
                lru.use(lru.key_layer(key), key);
                w.s0 = s;
                w.n  = 1;
                w.evicted = { { s, key } };
                bytes += restore_window(g, w);
            }
            if (cand.empty()) {
                lend_empty.erase(std::remove_if(lend_empty.begin(), lend_empty.end(), [&](const std::pair<int32_t, int32_t> & x) { return x.first == ig; }), lend_empty.end());
            }
            ggml_backend_synchronize(devices[g.id].backend);
        }
        lend_filled += bytes;
        if (bytes == 0 || lend_empty.empty()) {
            LLAMA_LOG_INFO("llama_moe_cache: %.2f MiB of experts uploaded between requests into slots that a prompt loan gave back empty\n", lend_filled/1048576.0);
            lend_empty.clear();
            lend_filled = 0;
        }
        return bytes;
    }
    size_t lend_filled = 0;

    // map every lent window again and restore its experts; a window whose memory the device cannot give back stays lent (its slots
    // stay out of the lists, the device lookups stay off for its group) and is retried at the next call. Returns true when none is lent.
    size_t lend_reserve = 0; // see prompt_return(reserve)
    bool prompt_return(size_t reserve) {
        lend_reserve = reserve;
        const bool res = prompt_return();
        lend_reserve = 0;
        return res;
    }
    bool prompt_return() {
        if (lend.empty()) {
            return true;
        }
        const int64_t t0 = ggml_time_us();
        lend_note_clear(); // the prompt is over, also for a window that stays lent
        stage_places.clear();
        size_t held = 0;
        size_t restored = 0, remapped = 0, still = 0;
        if (lend_reserve > 0) {
            // the large windows first: what the reserve holds back is then small, and few experts are missing in the next small ubatch
            auto bytes = [](const llama_moe_cache_lend_window & w) {
                size_t n = 0;
                for (const auto & r : w.ranges) {
                    n += r.second;
                }
                return n;
            };
            std::stable_sort(lend.win.begin(), lend.win.end(), [&](const auto & x, const auto & y) { return bytes(x) > bytes(y); });
        }
        for (auto it = lend.win.begin(); it != lend.win.end(); ) {
            group & g = groups[it->ig];
            ggml_backend_buffer_t buf = g.banks[0]->buffer;
            size_t left = 0, total = 0;
            if (lend_reserve > 0 && !it->ranges.empty()) {
                size_t want = 0, free = 0, dev_total = 0;
                for (const auto & r : it->ranges) {
                    want += r.second;
                }
                ggml_backend_dev_memory(ggml_backend_get_device(devices[g.id].backend), &free, &dev_total);
                if (free < want + lend_reserve) {
                    held += want;
                    ++it;
                    continue;
                }
            }
            for (const auto & r : it->ranges) {
                left  += lend_recommit(buf, r.first, r.second);
                total += r.second;
            }
            if (left > 0) {
                still += left;
                ++it;
                continue;
            }
            remapped += total;
            restored += restore_window(g, *it);
            it = lend.win.erase(it);
        }
        if (held > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: prompt loan: %.2f MiB stay lent for one more ubatch, %.2f MiB are kept free for the h_nextn rows\n", held/1048576.0, lend_reserve/1048576.0);
        }
        if (held > 0 && remapped == 0 && still == 0) {
            return false; // nothing changed
        }
        lend_bytes = still;
        lend_bytes += held;
        lend_n_return++;
        lend_restored += restored;
        if (lend_log) {
            for (const auto & d : devices) {
                ggml_backend_synchronize(d.backend);
            }
        }
        const int64_t dt = ggml_time_us() - t0;
        lend_t_us += dt;
        if (still > 0 && !lend_stuck) {
            LLAMA_LOG_WARN("llama_moe_cache: prompt loan: %.2f MiB cannot be mapped again (device memory in use), kept lent and retried\n", still/1048576.0);
        }
        lend_stuck = still > 0;
        LLAMA_LOG_INFO("llama_moe_cache: prompt loan returned: %.2f MiB mapped again, %.2f MiB of experts uploaded%s, %.2f ms\n",
            remapped/1048576.0, restored/1048576.0, lend_log ? " (synchronized)" : " (async)", dt/1000.0);
        if (held > 0) {
            return false;
        }
        return still == 0;
    }

    // LLAMA_KV_LEND_KEEP: the size of the cache can change while it holds experts (its device buffer is lendable)
    bool   resize_on = false;
    size_t size_made = 0; // the device memory the cache was made with: less than its budget if it holds every expert

    // the whole chunks behind the last slot of a bank when its group has n_slots slots: (buffer offset, size), size 0 if none
    std::pair<size_t, size_t> resize_range(const group & g, size_t ip, int32_t n_slots) const {
        const ggml_tensor * bank = g.banks[ip];
        const size_t off = bank_offset(bank);
        return llama_moe_cache_lend_interior(off + (size_t) (n_slots + n_zero + 1)*bank->nb[2],
            off + (size_t) (g.n_slots_made + n_zero + 1)*bank->nb[2], lend_chunk(bank->buffer), lend_margin);
    }

    bool resizable(const group & g) const {
        return g.n_slots > 0 && g.n_slots_made > 0 && !g.banks.empty() && !is_borrowed((int32_t) (&g - groups.data()));
    }

    // the slots of each group for a cache of `size` bytes: the greatest common share of the slots they were made with whose chunks
    // leave the device `size_made - size` bytes; empty if a group would get too few slots for the way it looks up its experts
    std::vector<int32_t> resize_slots(size_t size) const {
        const size_t want = size_made > size ? size_made - size : 0;
        auto slots_at = [&](uint32_t share) {
            std::vector<int32_t> res(groups.size(), 0);
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (resizable(groups[ig])) {
                    res[ig] = (int32_t) ((uint64_t) groups[ig].n_slots_made*share >> 24);
                }
            }
            return res;
        };
        auto unmapped = [&](const std::vector<int32_t> & n) {
            size_t res = 0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                for (size_t ip = 0; n[ig] > 0 && ip < groups[ig].banks.size(); ++ip) {
                    res += resize_range(groups[ig], ip, n[ig]).second;
                }
            }
            return res;
        };
        uint32_t lo = 0, hi = 1u << 24;
        if (want > 0) {
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (unmapped(slots_at(mid)) >= want ? lo : hi) = mid;
            }
            hi = lo;
        }
        std::vector<int32_t> res = slots_at(hi);
        if (want > 0 && unmapped(res) < want) {
            return {};
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (!resizable(g)) {
                continue;
            }
            // as the constructor: enough for the experts of a token, and for the lookup on the device if the group uses it
            const int64_t n_min = std::max<int64_t>(n_expert_used, !g.host ? g.lru.n_expert :
                g.dev_ok && !device_lookup_forced ? (int64_t) LLAMA_MOE_CACHE_DEVICE_MIN_TOKENS*(int64_t) g.layers.size()*n_expert_used : 0);
            if (res[ig] < std::min<int64_t>(n_min, g.n_slots)) {
                return {};
            }
        }
        return res;
    }

    // give group g n_new slots: the experts that victim() would evict first are dropped, the other ones behind the new end move to free
    // slots before it (copies on the device). The caller maps the memory of new slots before, and unmaps that of the old ones after
    // forget: the use counts start again as in a cache made again. A long prompt counts one use per batch and expert without a decay
    // (seed_plan), so its experts would stay for long in the chats after it; the kept experts keep their order and are the first victims
    void resize_group(group & g, int32_t n_new, bool forget, size_t & n_moved, size_t & n_dropped) {
        ggml_backend_t backend = devices[g.id].backend;
        moe_cache_lru & lru = g.lru;
        const int32_t n_old = g.n_slots;

        // the slots kept: the order of victim(), as in carry_export
        std::vector<std::pair<double, int32_t>> order;
        order.reserve(n_old);
        for (int c = 0; c < moe_cache_lru::n_class; ++c) {
            for (int32_t s = lru.tail[c]; s >= 0; s = lru.prev[s]) { // the most recently used first
                const int32_t key = lru.key_of[s];
                if (key >= 0) {
                    const int64_t age = lru.clock[lru.key_layer(key)] - lru.last_use[key];
                    order.emplace_back(std::ldexp((double) age, -c), s);
                }
            }
        }
        std::stable_sort(order.begin(), order.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        const int32_t n_keep = std::min<int32_t>(n_new, (int32_t) order.size());
        std::vector<int32_t> to(n_old, -1); // the new slot of each old slot, -1: empty or dropped
        for (int32_t i = 0; i < n_keep; ++i) {
            to[order[i].second] = order[i].second;
        }
        n_dropped += order.size() - n_keep;

        struct run { int32_t src, dst, n; };
        std::vector<run> runs;
        for (int32_t s = n_new, d = 0; s < n_old; ++s) {
            if (to[s] < 0) {
                continue;
            }
            while (to[d] >= 0) {
                d++;
            }
            GGML_ASSERT(d < n_new);
            to[s] = d;
            if (!runs.empty() && runs.back().src + runs.back().n == s && runs.back().dst + runs.back().n == d) {
                runs.back().n++;
            } else {
                runs.push_back({ s, d, 1 });
            }
            n_moved++;
            d++;
        }

        // sources are behind the new end, destinations before it: no copy overlaps another one
        std::vector<ggml_backend_copy_region> regions;
        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
            for (ggml_tensor * bank : { g.banks[ip], g.scale_banks[ip][0], g.scale_banks[ip][1] }) {
                if (bank == nullptr) {
                    continue;
                }
                const size_t nb = bank == g.banks[ip] ? bank->nb[2] : g.scale_rows[ip][bank == g.scale_banks[ip][0] ? 0 : 1]*sizeof(float);
                for (const run & r : runs) {
                    regions.push_back({ bank, r.src*nb, bank, r.dst*nb, r.n*nb });
                }
            }
        }
        if (!regions.empty() && !ggml_backend_tensor_copy_regions_async(backend, regions.data(), regions.size())) {
            for (const auto & r : regions) {
                ggml_reset(ctx_views.get());
                ggml_tensor * bank = const_cast<ggml_tensor *>(r.src);
                ggml_tensor * view[2];
                for (int k = 0; k < 2; ++k) {
                    const size_t offs = k == 0 ? r.src_offset : r.dst_offset;
                    // a scale bank is a matrix of floats, a bank of experts has whole rows of its type
                    view[k] = bank->ne[2] == 1 ? ggml_view_1d(ctx_views.get(), bank, r.size/sizeof(float), offs) :
                        ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], r.size/bank->nb[2], bank->nb[1], bank->nb[2], offs);
                    ggml_backend_view_init(view[k]);
                }
                ggml_backend_tensor_copy_async(backend, backend, view[0], view[1]);
            }
        }
        ggml_backend_synchronize(backend);

        // the LRU lists in their old order, then the empty slots in front: the first victims
        std::vector<std::pair<int32_t, int8_t>> linked; // (slot, class), the least recently used of each class first
        std::vector<int32_t> keys(n_new, -1);
        for (int32_t i = n_keep - 1; forget && i >= 0; --i) {
            const int32_t s = order[i].second;
            keys[to[s]] = lru.key_of[s];
            linked.emplace_back(to[s], (int8_t) 0);
        }
        for (int c = 0; !forget && c < moe_cache_lru::n_class; ++c) {
            for (int32_t s = lru.head[c]; s >= 0; s = lru.next[s]) {
                if (to[s] >= 0) {
                    keys[to[s]] = lru.key_of[s];
                    linked.emplace_back(to[s], (int8_t) c);
                }
            }
        }
        GGML_ASSERT((int32_t) linked.size() == n_keep);
        lru.reset_slots(n_new); // every slot empty in list 0, the use statistics stay
        lru.key_of   = keys;
        lru.n_filled = n_keep;
        if (forget) {
            std::fill(lru.crf.begin(), lru.crf.end(), 0.0f);
            std::fill(lru.last_use.begin(), lru.last_use.end(), -1);
            for (const int32_t key : keys) {
                if (key >= 0) {
                    lru.crf[key]      = 1.0f;
                    lru.last_use[key] = lru.clock[lru.key_layer(key)];
                }
            }
        }
        for (const auto & [s, c] : linked) {
            lru.move(s, c);
        }
        for (int32_t il : g.layers) {
            int32_t * slots = lru.slot_map[il];
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = slots[e] >= 0 && slots[e] < n_old ? to[slots[e]] : -1;
                slots[e] = s >= 0 ? s : lru.empty;
            }
        }

        // the banks and their views end where the slots end now, the lookup on the device takes the number of slots from them
        g.n_slots = n_new;
        // the slots that a prompt loan left empty (see idle_fill): the ones behind the new end are gone
        const int32_t ig = (int32_t) (&g - groups.data());
        lend_empty.erase(std::remove_if(lend_empty.begin(), lend_empty.end(), [&](const std::pair<int32_t, int32_t> & x) { return x.first == ig && x.second >= n_new; }), lend_empty.end());
        auto set_rows = [](ggml_tensor * t, int dim, int64_t n) {
            t->ne[dim] = n;
            for (int i = dim + 1; i < GGML_MAX_DIMS; ++i) {
                t->nb[i] = t->nb[i - 1]*t->ne[i - 1];
            }
        };
        const auto scale_dim = [&](size_t ip, int k) { return g.scale_rows[ip][k] == 1 ? 0 : 1; };
        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
            set_rows(g.banks[ip], 2, n_new + n_zero + 1);
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                    set_rows(scale_bank, 1, n_new + n_zero + 1);
                }
            }
        }
        for (int32_t il : g.layers) {
            for (size_t ip = 0; ip < layers[il].experts.size(); ++ip) {
                for (binding & b : bindings[layers[il].experts[ip]]) {
                    if (b.id != g.id || b.il != il) {
                        continue;
                    }
                    set_rows(b.cached, 2, n_new + n_zero);
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.scale_banks[ip][k] != nullptr) {
                            set_rows(b.scales[k], scale_dim(ip, k), n_new + n_zero);
                        }
                    }
                }
            }
        }
        if (g.state != nullptr) {
            set_rows(g.state, 0, n_hdr + 3*(int64_t) n_new);
        }

        // the slots after the cached ones read zero, their input scale one (see set_unit_input_scales)
        const std::vector<float> ones((size_t) (n_zero + 1)*max_scale_rows(g), 1.0f);
        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
            ggml_backend_tensor_memset(g.banks[ip], 0, (size_t) n_new*g.banks[ip]->nb[2], (size_t) (n_zero + 1)*g.banks[ip]->nb[2]);
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                    const size_t nb = g.scale_rows[ip][k]*sizeof(float);
                    if (k == LLAMA_MOE_CACHE_SCALE_INPUT) {
                        ggml_backend_tensor_set(scale_bank, ones.data(), n_new*nb, (n_zero + 1)*nb);
                    } else {
                        ggml_backend_tensor_memset(scale_bank, 0, n_new*nb, (n_zero + 1)*nb);
                    }
                }
            }
        }

        g.gen++;
        g.dev_gen = UINT64_MAX;
        // the state of the lookup within the graph has the number of slots in its layout: resize() makes it again
        if (g.dev.ok) {
            devices[g.id].buf_size -= std::min(devices[g.id].buf_size, ggml_backend_buffer_get_size(g.dev.buf.get()));
            g.dev = {};
            g.dev_again = true;
        }
        g.dev.host_newer = true;
    }

    static int64_t max_scale_rows(const group & g) {
        int64_t res = 1;
        for (const auto & rows : g.scale_rows) {
            res = std::max({ res, rows[0], rows[1] });
        }
        return res;
    }

    // make the cache as large as a cache of `size` bytes, with the experts it holds: see llama_moe_cache::resize
    bool resize(size_t size, size_t & n_moved, size_t & n_dropped) {
        n_moved   = 0;
        n_dropped = 0;
        if (!resize_on || no_alloc || !lend.empty() || lend_stuck) {
            return false;
        }
        const std::vector<int32_t> n_new = resize_slots(size);
        if (n_new.empty()) {
            return false;
        }
        // the host must hold the newest state, and nothing queued may still read or write the slots
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            seed_end(g);
            if (g.dev_newer) {
                download_lookup(g);
            }
            download(g);
        }
        seed_committed.clear(); // (bank, slot) of the seeds to check
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (n_new[ig] > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: resize: %zu layers, %s: %d -> %d of %d slots\n", groups[ig].layers.size(),
                    ggml_type_name(groups[ig].ref.back()->type), groups[ig].n_slots, n_new[ig], groups[ig].n_slots_made);
            }
        }
        for (const device & d : devices) {
            ggml_backend_synchronize(d.backend);
        }
        // the memory of the slots that come back is mapped first: if the device does not have it, the cache stays as it is
        bool ok = true;
        std::vector<std::pair<ggml_backend_buffer_t, std::pair<size_t, size_t>>> mapped_now;
        for (size_t ig = 0; ok && ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            for (size_t ip = 0; ok && n_new[ig] > g.n_slots && ip < g.banks.size(); ++ip) {
                const auto was = resize_range(g, ip, g.n_slots);
                const auto now = resize_range(g, ip, n_new[ig]);
                const size_t n = was.second - now.second; // both end at the same chunk
                if (n > 0) {
                    mapped_now.push_back({ g.banks[ip]->buffer, { was.first, n } });
                    ok = lend_recommit(g.banks[ip]->buffer, was.first, n) == 0;
                }
            }
        }
        if (!ok) {
            for (const auto & [buf, r] : mapped_now) {
                lend_decommit(buf, r.first, r.second);
            }
            return false;
        }
        for (const auto & [buf, r] : mapped_now) {
            GGML_UNUSED(buf);
            devices[0].buf_size += r.second;
        }
        const char * keep = getenv("LLAMA_KV_LEND_KEEP");
        const bool forget = keep == nullptr || atoi(keep) != 2;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (n_new[ig] == 0 || n_new[ig] == g.n_slots) {
                continue;
            }
            const bool less = n_new[ig] < g.n_slots;
            resize_group(g, n_new[ig], forget, n_moved, n_dropped);
            for (size_t ip = 0; less && ip < g.banks.size(); ++ip) {
                const auto r = resize_range(g, ip, g.n_slots);
                const size_t freed = r.second > 0 ? lend_decommit(g.banks[ip]->buffer, r.first, r.second) : 0;
                devices[0].buf_size -= std::min(devices[0].buf_size, freed);
            }
            // after the banks gave their memory back. Another program can take it at any time: then the cache is right, but without this
            // lookup (resize_lost), and the caller makes it again
            if (g.dev_again) {
                try {
                    init_dev((int32_t) ig, false);
                    g.dev_again = false;
                } catch (const std::exception & err) {
                    LLAMA_LOG_WARN("llama_moe_cache: resize: %s\n", err.what());
                    g.dev = {};
                }
                g.dev.host_newer = true;
            }
        }
        // LLAMA_KV_LEND_KEEP_VERIFY=1: every cached slot of every bank holds the bytes of its host expert
        if (const char * e = getenv("LLAMA_KV_LEND_KEEP_VERIFY"); e != nullptr && atoi(e) != 0) {
            size_t n = 0, n_bad = 0;
            std::vector<uint8_t> buf;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                for (int32_t s = 0; n_new[ig] > 0 && g.host && s < g.n_slots; ++s) {
                    const int32_t key = g.lru.key_of[s];
                    if (key < 0) {
                        continue;
                    }
                    const int32_t il = g.lru.key_layer(key);
                    const int32_t e  = g.lru.key_expert(key);
                    n++;
                    n_bad += g.lru.slot_map[il][e] != s;
                    for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                        const size_t es = g.banks[ip]->nb[2];
                        buf.resize(es);
                        ggml_backend_tensor_get(g.banks[ip], buf.data(), (size_t) s*es, es);
                        n_bad += memcmp(buf.data(), (const uint8_t *) layers[il].experts[ip]->data + (size_t) e*es, es) != 0;
                    }
                }
            }
            LLAMA_LOG_INFO("llama_moe_cache: keep check: %zu experts, %zu slots or bank copies are wrong\n", n, n_bad);
        }
        // the graphs of the small ubatches fill the borrowed banks again after the compute buffers are made again
        // a cache that did not use the compute buffer (it held every layer) is asked again, as a cache made again would be
        for (device & d : devices) {
            d.borrow.buf = nullptr;
        }
        if (!borrow_active()) {
            borrow_was_asked = false;
        }
        return true;
    }

    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;
    std::vector<uint8_t> staging; // see read_upload

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    bool seed_enabled = true;
    std::vector<int32_t> seed_ids;
    std::vector<std::vector<int32_t>> seed_counts;
    std::vector<ggml_backend_copy_region> seed_regions;
    size_t seed_unstaged = 0;

    bool seed_check = false;
    std::vector<seed_rec> seed_committed;
    size_t seed_checked    = 0;
    size_t seed_mismatches = 0;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    struct early_state {
        bool enabled     = false;
        bool queue_tried = false;
        bool queue_ok    = false;

        ggml_backend_ptr       queue;
        ggml_backend_event_ptr ev_ids;
        ggml_backend_event_ptr ev_start;
        ggml_backend_event_ptr ev_up_ready;
        ggml_backend_event_ptr ev_down_ready;

        ggml_context_ptr        host_ctx;
        ggml_backend_buffer_ptr host_buf;
        uint8_t *               host_base     = nullptr;
        size_t                  host_buf_size = 0;

        int32_t * neg_one_ptr = nullptr;
        size_t    n_stages    = 0;
        int64_t   max_ids     = 0;
        int64_t   max_expert  = 0;
        size_t    off_ids     = 0;
        size_t    off_miss    = 0;
        size_t    off_dev_row = 0;
        size_t    ids_stride  = 0;
        size_t    map_stride  = 0;

        struct stage_meta {
            std::vector<int32_t> dirty_experts;
        };
        std::vector<stage_meta> stages;
        size_t ids_cursor   = 0;
        size_t stage_cursor = 0;

        const ggml_cgraph * armed_graph    = nullptr;
        const ggml_tensor * armed_weight   = nullptr;
        size_t              armed_ids_slot = 0;
        int64_t             armed_n_elem   = 0;

        ggml_backend_sched_t copy_sched  = nullptr; // set by llama_moe_cache::copy for the copy in progress
        std::vector<int32_t> prev_key_of;
        std::vector<uint8_t> hit_slot_next;

        size_t stat_lookups     = 0;
        size_t stat_async_ids   = 0;
        size_t stat_zero_skip   = 0;
        size_t stat_dma_up_down = 0;
        size_t stat_dma_down    = 0;
        size_t stat_serial      = 0;

        // lookups the safe scope sent to the stock single-pass path, and the LLAMA_MOE_CACHE_EARLY_VERIFY counters
        size_t stat_scope_declined   = 0;
        size_t stat_verify           = 0;
        size_t stat_verify_shadow    = 0; // host shadow entries that disagree with the LRU before the plan
        size_t stat_verify_shadow_sel= 0; //   of them, entries of selected experts (Pass A reads them)
        size_t stat_verify_dev       = 0; // device map entries that disagree with the LRU before the plan (VERIFY=2)
        size_t stat_verify_dev_sel   = 0; //   of them, entries of selected experts
        size_t stat_verify_logged    = 0;
        std::vector<int32_t> verify_row;

        int32_t * ids_ptr(size_t slot) const {
            return (int32_t *) (host_base + off_ids + slot * ids_stride);
        }
        int32_t * miss_ptr(size_t slot) const {
            return (int32_t *) (host_base + off_miss + slot * map_stride);
        }
        int32_t * dev_row_ptr(size_t slot) const {
            return (int32_t *) (host_base + off_dev_row + slot * map_stride);
        }
    } early;

    // the context writes layer inputs for a DFlash / DSpark drafter
    static bool exports_layer_inp(const llama_cparams & cp) {
        if (cp.embeddings_layer_inp_dev) {
            return true;
        }
        for (const bool b : cp.embeddings_layer_inp) {
            if (b) {
                return true;
            }
        }
        return false;
    }

    struct early_input : public llm_graph_input_i {
        early_input(impl * cache, int32_t ig, bool exports) : cache(cache), ig(ig), exports(exports) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            cache->prepare_early_graph(ig);
        }

        // a graph built before a drafter enabled the layer input export must not be reused under the safe scope
        bool can_reuse(const llm_graph_params & params) override {
            return llama_moe_early_opts_get().scope_all || exports_layer_inp(params.cparams) == exports;
        }

        impl * cache;
        int32_t ig;
        bool exports;
    };

    bool device_lookup = false;
    bool device_lookup_forced = false; // LLAMA_MOE_CACHE_DEVICE=1: also for pools below LLAMA_MOE_CACHE_DEVICE_MIN_TOKENS tokens
    std::vector<std::pair<void (*)(void *), void *>> mapped;

    // the banks of the borrowed groups in a graph, see build_borrow
    struct borrow_input : public llm_graph_input_i {
        struct device_banks {
            std::vector<ggml_tensor *> banks; // empty if the graph does not keep them
            std::vector<llama_moe_cache_scales> scale_banks;
        };

        borrow_input(impl * cache) : cache(cache), devs(cache->devices.size()) {}

        // before the inputs of the lookups (see input), so that they upload the state of the banks filled again
        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            cache->borrow_prepare(*this);
        }

        // the borrowed groups do not change after the first llama_context::sched_reserve
        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        std::vector<device_banks> devs;
    };

    bool warmup_done = false; // set once, so re-reserves do not refill the cache

    uint32_t borrow_n_tokens = 0; // the graphs of ubatches up to this size keep the banks
    // the banks of the graph being built: build_borrow sets it at the start of each graph, read it only until that graph is reset
    const borrow_input * borrow_build = nullptr;
    bool borrow_warned = false; // the banks moved between small ubatches
    mutable bool borrow_was_asked = false; // see llama_moe_cache::borrow_asked

    int32_t n_layer_main = 0; // without the nextn layers

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, enum llama_context_type ctx_type, bool can_resize) :
            n_expert_used(model.hparams.n_expert_used_max()), no_alloc(no_alloc), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
            n_layer_main((int32_t) model.hparams.n_layer()) {
        ingraph_mapped = llama_moe_cache_ingraph_mapped_for(model);
        if (const char * env = getenv("LLAMA_MOE_CPU_MISS"); env != nullptr && atoi(env) > 0) {
            cpu_miss = true;
            if (this->cpu_share <= 0.0f) {
                this->cpu_share = 1.0f;
                cpu_miss_share  = true;
            }
            cpu_share = this->cpu_share; // the body below reads the parameter
            // defaults of the parts, read later (the CUDA backend reads them on first use); explicit values win
            if (getenv("GGML_CUDA_SHEXP_LATE_FORK") == nullptr) {
#if defined(_WIN32)
                _putenv_s("GGML_CUDA_SHEXP_LATE_FORK", "1");
#else
                setenv("GGML_CUDA_SHEXP_LATE_FORK", "1", 0);
#endif
            }
            promote_default = getenv("LLAMA_MOE_CPU_POOL_PROMOTE") == nullptr;
            LLAMA_LOG_INFO("%s: LLAMA_MOE_CPU_MISS=1: CPU share %.2f, LLAMA_MOE_CPU_POOL_PROMOTE=%s, GGML_CUDA_SHEXP_LATE_FORK=%s\n",
                __func__, (double) this->cpu_share, promote_default ? "auto" : getenv("LLAMA_MOE_CPU_POOL_PROMOTE"), getenv("GGML_CUDA_SHEXP_LATE_FORK"));
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        {
            const char * env = getenv("LLAMA_MOE_CACHE_DEVICE");
            device_lookup = env == nullptr || atoi(env) != 0;
            device_lookup_forced = env != nullptr && atoi(env) != 0;
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_SEED");
            seed_enabled = env == nullptr || atoi(env) != 0;
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_SEED_CHECK");
            seed_check = env != nullptr && atoi(env) != 0;
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_EARLY_RESIDENT");
            early.enabled = env != nullptr && strcmp(env, "1") == 0;
        }

        // the largest ubatch that no device offloads from the host experts
        borrow_n_tokens = (uint32_t) max_batch;
        while (borrow_n_tokens > 0 && offloads(borrow_n_tokens)) {
            borrow_n_tokens--;
        }

        // only cache the layers this context executes
        size_t il_begin = 0;
        size_t il_end   = model.layers.size();
        llama_moe_cache_layer_range(model, ctx_type, il_begin, il_end);
        if (il_begin != 0 || il_end != model.layers.size()) {
            size_t n_skipped = 0;
            size_t skipped_bytes = 0;
            for (size_t il = 0; il < model.layers.size(); ++il) {
                if (il >= il_begin && il < il_end) {
                    continue;
                }
                const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
                if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_cpu_weight)) {
                    continue;
                }
                n_skipped++;
                for (const ggml_tensor * t : experts) {
                    skipped_bytes += ggml_nbytes(t);
                }
            }
            LLAMA_LOG_INFO("%s: %s context: MoE cache covers layers %zu..%zu, %zu %s layers with %.2f MiB of CPU experts excluded (LLAMA_MOE_CACHE_SKIP_MTP=0 to disable)\n",
                __func__, ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "MTP" : "target", il_begin, il_end - 1, n_skipped,
                ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "trunk" : "NextN/MTP", skipped_bytes/1024.0/1024.0);
        }

        // Deduplicate physical expert weight tensors across looped virtual layers (e.g. inkling2_loop)
        struct physical_owner {
            int32_t il;
            int32_t id;
            std::vector<ggml_tensor *> experts;
            std::vector<llama_moe_cache_scales> scales;
        };
        std::unordered_map<const ggml_tensor *, std::vector<physical_owner>> phys_owners;

        // only cache layers that keep all of their experts in CPU memory, on the device the layer is assigned to
        for (size_t il = il_begin; il < il_end; ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_cpu_weight)) {
                continue;
            }

            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
                return ggml_backend_get_device(d.backend) == model.dev_layer(il);
            });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());

            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * scale = scales[ip][k];
                    if (scale != nullptr) {
                        GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale));
                        if (ggml_nelements(scale) > 1) {
                            GGML_ASSERT((scale->ne[0] == experts[ip]->ne[2] && scale->ne[1] == 1) ||
                                        (scale->ne[0] == experts[ip]->ne[1] && scale->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(scale) / experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }

            auto & owners = phys_owners[llama_moe_cache_view_root(experts[0])];
            const auto it_owner = std::find_if(owners.begin(), owners.end(), [&](const physical_owner & owner) {
                return owner.id == id && llama_moe_cache_same_roots(owner.experts, experts) && llama_moe_cache_same_roots(owner.scales, scales);
            });
            if (it_owner != owners.end()) {
                layers[il].phys_il = it_owner->il;
                continue;
            }

            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows;
            });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }

            layers[il].phys_il = (int32_t) il;
            owners.push_back({ (int32_t) il, id, experts, scales });
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            it->host = it->host && std::all_of(experts.begin(), experts.end(), [](const ggml_tensor * t) { return ggml_backend_buffer_is_host(t->buffer); });
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) +
                    (scale_rows[ip][0] + scale_rows[ip][1]) * experts[ip]->ne[2] * sizeof(float);
                it->host_bytes += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        {
            // looped layers (inkling2_loop): the visits that read the slots of their first visit (phys_il)
            int n_visits = 0;
            int n_phys   = 0;
            for (size_t il = 0; il < layers.size(); ++il) {
                n_visits += layers[il].phys_il >= 0;
                n_phys   += layers[il].phys_il == (int32_t) il;
            }
            if (n_visits > n_phys) {
                LLAMA_LOG_INFO("%s: MoE cache for %d layers (%d visits): a looped layer reads the slots of its first visit\n", __func__, n_phys, n_visits);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in CPU memory, MoE cache is disabled\n", __func__);
            return;
        }

        // the CPU share reads the data of the host experts, n_zero is the same for all groups
        if (!std::all_of(groups.begin(), groups.end(), [](const group & g) { return g.host; })) {
            if (this->cpu_share > 0.0f) {
                LLAMA_LOG_WARN("%s: some experts are not in host memory, the CPU share of the misses is disabled\n", __func__);
            }
            this->cpu_share = 0.0f;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }

        if (device_lookup) {
            const char * reason = nullptr;
            if (n_zero > 0 && !hip_host_part()) {
                reason = "misses computed on the CPU (cpu_share > 0)";
            } else if (trace != nullptr) {
                reason = "LLAMA_MOE_CACHE_TRACE records the host lookups";
            }
            size_t n_scaled = 0;
            for (group & g : groups) {
                const bool scaled = g.n_scalar > 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(),
                        [](const std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT> & rows) { return rows[0] > 0 || rows[1] > 0; });
                n_scaled += scaled ? g.layers.size() : 0;
                g.dev_ok = reason == nullptr && !scaled;
            }
            if (reason != nullptr) {
                LLAMA_LOG_INFO("%s: MoE cache lookups stay on the host: %s\n", __func__, reason);
            } else if (n_scaled > 0) {
                LLAMA_LOG_INFO("%s: MoE cache lookups stay on the host for %zu layers with weight or input scales\n", __func__, n_scaled);
            }
        }

        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with Hadamard-folded experts,
        // and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        bool in_graph = trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);
        // HIP: the lookup within the graph is there for the CPU share, the device lookup stays without one
        if (hip_host_part() && n_zero == 0 && env_in_graph == nullptr) {
            in_graph = false;
        }

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        size_t n_dev_small = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            // a bank is one tensor, so it must fit one device allocation; the buft max size is only the allocator's split point
            // (Vulkan: its 1 GiB suballocation block), so larger banks are probed. LLAMA_MOE_CACHE_BANK_MAX_MIB forces a lower limit.
            {
                size_t bank_bytes = 0;
                for (const ggml_tensor * t : g.ref) {
                    bank_bytes = std::max(bank_bytes, t->nb[2]*(size_t) (g.n_slots + n_zero + 1));
                }
                size_t limit = SIZE_MAX;
                if (const char * env = getenv("LLAMA_MOE_CACHE_BANK_MAX_MIB"); env != nullptr && atoll(env) > 0) {
                    limit = (size_t) atoll(env)*1024*1024;
                }
                const size_t block = ggml_backend_buft_get_max_size(d.buft);
                if (!no_alloc && bank_bytes > block && bank_bytes <= limit) {
                    size_t probe = bank_bytes;
                    while (probe > block) {
                        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(d.buft, probe);
                        if (buf != nullptr) {
                            ggml_backend_buffer_free(buf);
                            break;
                        }
                        probe = std::max(block, probe/4*3);
                    }
                    limit = probe;
                }
                const int32_t n_slots_req = g.n_slots;
                if (bank_bytes > limit) {
                    for (const ggml_tensor * t : g.ref) {
                        const int64_t fit = (int64_t) (limit/t->nb[2]) - n_zero - 1;
                        g.n_slots = (int32_t) std::max<int64_t>(0, std::min<int64_t>(g.n_slots, fit));
                    }
                }
                if (g.n_slots < n_slots_req) {
                    LLAMA_LOG_WARN("%s: MoE cache: %d of %d slots for %zu layers (%.0f of %.0f MiB), so each bank fits one %s allocation (%.0f MiB)\n", __func__,
                        g.n_slots, n_slots_req, g.layers.size(), alloc_size(g, g.n_slots)/1024.0/1024.0, alloc_size(g, n_slots_req)/1024.0/1024.0,
                        ggml_backend_buft_name(d.buft), limit/1024.0/1024.0);
                }
            }

            const size_t alignment = ggml_backend_buft_get_alignment(d.buft);
            size_t fixed = 0;
            size_t n_biases = 0;
            for (int32_t il : g.layers) {
                for (const ggml_tensor * t : llama_moe_cache_layer_biases(model.layers[il])) {
                    fixed += GGML_PAD(ggml_nbytes(t), alignment);
                    n_biases++;
                }
            }
            if (g.dev_ok) {
                fixed += GGML_PAD((size_t) n_expert*model.layers.size()*sizeof(int32_t), alignment);
            }
            // padded like the state tensor allocated below
            auto total_size = [&](int32_t n_slots) {
                return alloc_size(g, n_slots) + fixed + (g.dev_ok ? GGML_PAD((8 + 3*(size_t) n_slots)*sizeof(int32_t), alignment) : 0);
            };
            while (g.n_slots > 0 && total_size(g.n_slots) > budget) {
                g.n_slots--;
            }
            if (g.n_slots < n_expert_used) {
                if (!g.host) {
                    throw std::runtime_error("MoE cache budget is too small for the experts that are not in host memory");
                }
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            // the device lookup evicts with CLOCK from one pool shared by the group's layers, which thrashes when the pool holds
            // little more than one token's experts (Qwen4-35B-A3B on an 8 GB card, 0.9 tokens worth: 2.7% hits vs 43% for the
            // host lookup, decode -22%); from 2 tokens worth on both lookups decode at the same speed
            if (g.dev_ok && !device_lookup_forced &&
                    (int64_t) g.n_slots < LLAMA_MOE_CACHE_DEVICE_MIN_TOKENS*(int64_t) g.layers.size()*n_expert_used) {
                g.dev_ok = false;
                n_dev_small += g.layers.size();
                while (g.n_slots < max_slots && total_size(g.n_slots + 1) <= budget) {
                    g.n_slots++;
                }
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + n_biases + (g.dev_ok ? 2 : 0);
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_dev_small > 0 && !no_alloc) {
            LLAMA_LOG_INFO("%s: MoE cache lookups stay on the host for %zu layers whose cache holds less than %d tokens worth of experts "
                "(LLAMA_MOE_CACHE_DEVICE=1 to force the device lookup)\n", __func__, n_dev_small, LLAMA_MOE_CACHE_DEVICE_MIN_TOKENS);
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        if (devices.size() == 1) {
            dma.init(model, devices[0].backend);
        }

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            g.n_slots_made = g.n_slots;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    set_binding(l.experts[ip], { g.id, il, (int32_t) ip, cached, bound });
                }
                for (const ggml_tensor * t : llama_moe_cache_layer_biases(model.layers[il])) {
                    ggml_tensor * copy = ggml_dup_tensor(ctx, t);
                    ggml_format_name(copy, "moe_cache.%s", t->name);
                    resident[t] = copy;
                    devices[g.id].buf_size += GGML_PAD(ggml_nbytes(copy), alignment);
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);

            for (const ggml_tensor * t : g.ref) {
                g.expert_bytes += t->nb[2];
            }
            if (g.dev_ok) {
                g.map   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, g.ref[0]->ne[2], model.layers.size());
                g.state = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8 + 3*(int64_t) g.n_slots);
                ggml_format_name(g.map,   "moe_cache.%zu.map",   ig);
                ggml_format_name(g.state, "moe_cache.%zu.state", ig);
                devices[g.id].buf_size += GGML_PAD(ggml_nbytes(g.map), alignment) + GGML_PAD(ggml_nbytes(g.state), alignment);
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            const bool kv_keep = can_resize && llama_moe_cache_kv_keep_env() && devices.size() == 1;
            if (!no_alloc && (llama_moe_cache_prompt_lend_env() || kv_keep)) {
                d.buf.reset(lend_alloc_buf(d, kv_keep));
                lend_on   = lend_on || (d.buf != nullptr && llama_moe_cache_prompt_lend_env());
                resize_on = d.buf != nullptr && kv_keep;
            }
            if (!d.buf) {
                d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            }
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (const group & g : groups) {
                set_unit_input_scales(g);
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (const auto & [t, copy] : resident) {
                ggml_backend_tensor_set(copy, t->data, 0, ggml_nbytes(t));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        if (device_lookup && !no_alloc) {
            init_device_lookup(model);
        } else if (device_lookup) {
            for (group & g : groups) {
                g.dev_lookup = g.dev_ok && g.n_slots > 0 && lookup_capable(g);
            }
            for (layer & l : layers) {
                l.host_dev.assign(l.experts.size(), nullptr);
            }
        }

        // with a CPU share, the device leaves misses to the host part
        if (in_graph && n_zero > 0) {
            in_graph = init_host_part(no_alloc);
        }
        init_cpu_miss(in_graph);

        // Alias virtual loop layers to their canonical physical layer's slot maps
        // (also with no_alloc, so --fit measures looped layers as cached)
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig >= 0) {
                layers[il].ig            = layers[pil].ig;
                layers[il].slot_map      = layers[pil].slot_map;
                layers[il].slot_map_cpu  = layers[pil].slot_map_cpu;
                layers[il].cpu_map       = layers[pil].cpu_map;
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0 || !g.host) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // the experts that --mlock holds in RAM are no longer part of the available memory, but they never have to be read again
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            size_t locked = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t) || !ggml_backend_buffer_is_host(t->buffer)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            locked += model.is_mlocked(t) ? ggml_nbytes(t) : 0;
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) (mapped - locked) > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts (%.2f GiB locked), %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", locked/1024.0/1024.0/1024.0, mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty() || reader->workers.empty()) {
                        reader.reset();
                    }
                }
            }
        }

        // a group that both the device lookup and the lookup within the graph can look up uses the lookup within the graph if all the cached
        // layers are on one device: its ClassLRU keeps the repeatedly used experts that CLOCK evicts (a 6.2 GB cache of 13.5 GB of
        // Qwen4-35B-A3B experts on PCIe 3: about half the misses), and the cached experts are computed while the missing ones are copied.
        // Ubatches of 9 to max_batch tokens then look up on the host.
        // LLAMA_MOE_CACHE_PREFER_IN_GRAPH=0 or LLAMA_MOE_CACHE_DEVICE=1 keeps the device lookup
        bool prefer_in_graph = in_graph && !device_lookup_forced;
        if (prefer_in_graph) {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFER_IN_GRAPH");
            prefer_in_graph = env == nullptr || atoi(env) != 0;
        }
        if (prefer_in_graph) {
            int32_t id = -1;
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                if (id >= 0 && g.id != id) {
                    prefer_in_graph = false;
                    break;
                }
                id = g.id;
            }
        }
        size_t n_preferred = 0;
        size_t n_ingraph_mapped = 0; // layers whose mmap'd experts init_device_lookup mapped (LLAMA_MOE_CACHE_INGRAPH_MAPPED)
        size_t n_ingraph_copied = 0; // the same, but it copied them into host memory first (see materialize_mapped)

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            // a group that the device lookup (GGML_OP_MOE_CACHE_LOOKUP, see init_device_lookup) looks up is not looked up within the graph:
            // one state of the cache on the device per group, and the device lookup also covers ubatches of up to max_batch tokens
            // unless the lookup within the graph is preferred (see prefer_in_graph) and supported, then that group drops the device lookup
            if (g.dev_lookup) {
                if (!prefer_in_graph) {
                    continue;
                }
            }
            // the fill within the graph reads the data of the host experts
            if (!in_graph || !g.host || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            init_dev((int32_t) ig, no_alloc);
            if (g.dev.ok && !no_alloc && !hip_host_part() && ingraph_mapped && !layers[g.layers[0]].host_dev.empty() &&
                    llama_moe_cache_is_mapped_file(layers[g.layers[0]].experts[0]->buffer)) {
                n_ingraph_mapped += g.layers.size();
            }
            if (g.dev.ok && !no_alloc && !hip_host_part() && ingraph_mapped && !layers[g.layers[0]].host_dev.empty() &&
                    ggml_backend_buffer_get_type(layers[g.layers[0]].experts[0]->buffer) == ggml_backend_cpu_buffer_type()) {
                n_ingraph_copied += g.layers.size();
            }
            if (g.dev.ok && g.dev_lookup) {
                g.dev_lookup = false;
                n_preferred += g.layers.size();
            }
        }

        if (n_ingraph_mapped > 0) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_INGRAPH_MAPPED=1 engaged for %zu layers (mmap'd experts mapped by the device lookup are looked up and filled within the graph)\n",
                __func__, n_ingraph_mapped);
        }
        if (n_ingraph_copied > 0) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_INGRAPH_MAPPED=1 engaged for %zu layers (experts copied into host memory, mapped by the device lookup, are looked up and filled within the graph)\n",
                __func__, n_ingraph_copied);
        }
        if (n_preferred > 0 && !no_alloc) {
            LLAMA_LOG_INFO("%s: %zu layers use the lookup within the graph instead of the device lookup (LLAMA_MOE_CACHE_PREFER_IN_GRAPH=0 to disable)\n",
                __func__, n_preferred);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        // the early-resident lookup sets the usage of its own buffers
        if (early.enabled && devices.size() == 1 && n_zero == 0 && trace == nullptr && model.hdmd.rot.empty()) {
            init_early_resident(buft_host);
        }

        size_made = devices[0].buf_size;

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        // the device is done after the downloads, also with the calls of serve()
        for (group & g : groups) {
            download(g);
        }
        if (hp.coherent_free != nullptr) {
            ggml_backend_synchronize(devices[hp.id].backend);
        }
        free_coherent();
        hp.backend.reset();
        if (hp.threadpool != nullptr) {
            hp.threadpool_free(hp.threadpool);
        }
        if (!no_alloc && early.queue) {
            ggml_backend_synchronize(early.queue.get());
        }
        log_stats();
        for (const auto & [unmap, buf] : mapped) {
            unmap(buf);
            llama_moe_cache_locked_files::get().remove(buf);
            llama_moe_cache_locked_files::plain().remove(buf);
        }
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    using host_map_t   = void * (*)(ggml_backend_dev_t, void *, size_t, bool *);
    using host_unmap_t = void (*)(void *);

    bool lookup_capable(const group & g) const {
        ggml_backend_t backend = devices[g.id].backend;
        if (!llama_moe_cache_device_lookup_supported(ggml_backend_get_device(backend))) {
            return false;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ 4*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        const int64_t n_tokens = std::max<int64_t>(1, std::min<int64_t>(max_batch, g.n_slots/n_expert_used));
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, n_tokens);
        std::vector<const void *> host(g.banks.size(), nullptr);
        std::vector<ggml_tensor *> banks = g.banks;
        ggml_tensor * op = ggml_moe_cache_lookup(ctx.get(), ids, g.map, g.state, banks.data(), host.data(), (int) banks.size(), g.layers[0]);
        return ggml_backend_supports_op(backend, op);
    }

    // SPDX-SnippetBegin
    // Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
    // SPDX-License-Identifier: AGPL-3.0-only
    // SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
    // Windows lends the GPUs about half of the RAM. CUDA registers more than that without an error and then fails in later calls
    // ("out of memory" in cudaFreeHost or cudaStreamSynchronize)
    // LLAMA_MOE_CACHE_SHARE_MAX_MIB=N: at most N MiB of host memory are registered for the device lookup, more is left as it is and looked up
    // on the host. auto: half of the RAM less 1 GiB for the pinned buffers of the server, shared between the GPUs in use, because every
    // registered range is mapped into each of them. Off by default (unset or 0)
    static uint64_t share_limit(const llama_model & model, ggml_backend_t backend) {
        const char * env = getenv("LLAMA_MOE_CACHE_SHARE_MAX_MIB");
        if (env == nullptr) {
            return 0;
        }
        if (strcmp(env, "auto") != 0) {
            return (uint64_t) std::max(0LL, atoll(env)) << 20;
        }
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        const size_t n_dev = std::count_if(model.devices.begin(), model.devices.end(), [&](const auto & d) {
            return ggml_backend_dev_backend_reg(d.dev) == reg;
        });
        const uint64_t margin = UINT64_C(1) << 30;
        return ram_total/2 > margin ? (ram_total/2 - margin)/std::max<size_t>(1, n_dev) : 1;
    }

    static bool share_fits(const llama_model & model, ggml_backend_t backend, uint64_t need, bool log) {
        const uint64_t limit = share_limit(model, backend);
        if (limit == 0) {
            return true;
        }
        const uint64_t locked = llama_moe_cache_locked_file_bytes() + llama_moe_cache_locked_files::plain().total();
        if (need + locked <= limit) {
            return true;
        }
        if (!log) {
            return false;
        }
        LLAMA_LOG_WARN("%s: %s: %.0f MiB of host experts are more than the %.0f MiB of system memory that can be registered with the GPU (%.0f MiB are in use), "
            "not registered (LLAMA_MOE_CACHE_SHARE_MAX_MIB)\n",
            __func__, ggml_backend_name(backend), need/1048576.0, limit/1048576.0, locked/1048576.0);
        return false;
    }

    static bool share_fits(const llama_model & model, ggml_backend_t backend, ggml_backend_buffer_t buf) {
        // buffers of the device's host type are pinned already
        if (!llama_moe_cache_is_mapped_file(buf) && ggml_backend_buffer_get_type(buf) != ggml_backend_cpu_buffer_type()) {
            return true;
        }
        const uint64_t need = ggml_backend_buffer_get_size(buf);
        {
            // registered by another context of the model: one more reference takes nothing
            auto & locked = llama_moe_cache_locked_files::of(buf);
            std::lock_guard<std::mutex> lock(locked.mutex);
            const auto it = locked.ranges.find(ggml_backend_buffer_get_base(buf));
            if (it != locked.ranges.end() && it->second.first >= need) {
                return true;
            }
        }
        return share_fits(model, backend, need, true);
    }
    // SPDX-SnippetEnd

    // read-only file mappings often cannot be mapped for the device lookup (ROCm: userptr is always writable; CUDA: needs cudaHostRegisterReadOnly), so they are copied
    bool materialize_mapped(const llama_model & model, const group & g, ggml_backend_t backend) {
        const char * env = getenv("LLAMA_MOE_CACHE_MATERIALIZE");
        if (env != nullptr && atoi(env) == 0) {
            return false;
        }
        std::vector<ggml_tensor *> tensors;
        std::set<ggml_tensor *> seen;
        uint64_t need = 0;
        for (int32_t il : g.layers) {
            for (ggml_tensor * t : layers[il].experts) {
                if (llama_moe_cache_is_mapped_file(t->buffer) && seen.insert(t).second) {
                    tensors.push_back(t);
                    need += ggml_nbytes(t);
                }
            }
        }
        if (tensors.empty() || !share_fits(model, backend, need, false)) {
            return false;
        }
        const uint64_t avail  = map_fit_enabled() ? map_fit_avail() : llama_moe_cache_available_memory();
        const uint64_t margin = std::max<uint64_t>((map_fit_enabled() ? UINT64_C(4) : UINT64_C(2)) << 30, need/16);
        if (avail > 0 && need + margin > avail) {
            LLAMA_LOG_WARN("%s: %s: %.0f MiB of memory-mapped host experts do not fit in the %.0f MiB of system memory available (less a %.0f MiB margin), not copied\n",
                __func__, ggml_backend_name(backend), need/1048576.0, avail/1048576.0, margin/1048576.0);
            return false;
        }
        const int64_t t_start = ggml_time_us();
        ggml_backend_buffer_t buf = llama_moe_cache_materialize_mapped(tensors.data(), tensors.size());
        if (buf == nullptr) {
            LLAMA_LOG_WARN("%s: %s: failed to allocate %.0f MiB of host memory for the memory-mapped host experts\n", __func__, ggml_backend_name(backend), need/1048576.0);
            return false;
        }
        model.adopt_buffer(ggml_backend_buffer_ptr(buf));
        LLAMA_LOG_INFO("%s: %s: the memory-mapped host experts of %zu layers cannot be mapped for the device lookup, copied %.0f MiB of them into host memory in %.1f s (LLAMA_MOE_CACHE_MATERIALIZE=0 to disable)\n",
            __func__, ggml_backend_name(backend), g.layers.size(), need/1048576.0, (ggml_time_us() - t_start)/1e6);
        return true;
    }

    static bool map_fit_enabled() {
        const char * env = getenv("LLAMA_MOE_CACHE_MAP_FIT");
        return env != nullptr && atoi(env) != 0;
    }

    // 0 if unknown, else at least 1
    static uint64_t map_fit_avail() {
        const uint64_t avail  = llama_moe_cache_available_memory();
        const uint64_t locked = llama_moe_cache_locked_file_bytes();
        return avail == 0 ? 0 : avail > locked ? avail - locked : 1;
    }

    // mapping page-locks the whole buffer: pages of a model file that do not fit in the free memory push out the other programs
    // (or get them killed), so they stay pageable and the lookups run on the host. LLAMA_MOE_CACHE_MAP_FIT=1 turns the check on
    // it leaves 4 GiB: the server takes about 2.8 GiB more after this (Qwen4 with a projector, two 8K prompts)
    static bool map_fits(ggml_backend_buffer_t buf) {
        if (!map_fit_enabled() || !llama_moe_cache_is_mapped_file(buf)) {
            return true;
        }
        const uint64_t need = ggml_backend_buffer_get_size(buf);
        {
            // locked by another context of the model: one more reference takes no RAM
            auto & locked = llama_moe_cache_locked_files::get();
            std::lock_guard<std::mutex> lock(locked.mutex);
            const auto it = locked.ranges.find(ggml_backend_buffer_get_base(buf));
            if (it != locked.ranges.end() && it->second.first >= need) {
                return true;
            }
        }
        const uint64_t avail  = map_fit_avail();
        const uint64_t margin = std::max<uint64_t>(UINT64_C(4) << 30, need/16);
        if (avail == 0 || need + margin <= avail) {
            return true;
        }
        LLAMA_LOG_WARN("%s: %.0f MiB of memory-mapped host experts do not fit in the %.0f MiB of system memory available (less a %.0f MiB margin), not page-locked (LLAMA_MOE_CACHE_MAP_FIT=0 to lock them)\n",
            __func__, need/1048576.0, avail/1048576.0, margin/1048576.0);
        return false;
    }

    void init_device_lookup(const llama_model & model) {

        // device pointer of each mapped host buffer, per device (the device address of a host buffer may differ between devices)
        std::map<std::pair<ggml_backend_dev_t, ggml_backend_buffer_t>, uint8_t *> dev_base;

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0 || !g.dev_ok) {
                continue;
            }
            ggml_backend_t backend = devices[g.id].backend;
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (!lookup_capable(g)) {
                continue;
            }
            {
                std::vector<const void *> data;
                for (int32_t il : g.layers) {
                    data.push_back(layers[il].experts[0]->data);
                }
                std::sort(data.begin(), data.end());
                if (std::adjacent_find(data.begin(), data.end()) != data.end()) {
                    LLAMA_LOG_INFO("%s: %s: some of %zu layers read the same experts, the MoE cache uses host lookups for them\n",
                        __func__, ggml_backend_name(backend), g.layers.size());
                    continue;
                }
            }
            auto host_map   = (host_map_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_map");
            auto host_unmap = (host_unmap_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_unmap");

            std::vector<std::vector<const void *>> host_dev;
            auto map_group = [&]() -> bool {
                const size_t n_mapped = mapped.size();
                std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_t>> added;

                bool ok = true;
                host_dev.assign(g.layers.size(), {});
                for (size_t i = 0; i < g.layers.size() && ok; ++i) {
                    for (const ggml_tensor * t : layers[g.layers[i]].experts) {
                        auto it = dev_base.find({ dev, t->buffer });
                        if (it == dev_base.end()) {
                            void * base = ggml_backend_buffer_get_base(t->buffer);
                            bool registered = false;
                            void * dev_ptr = map_fits(t->buffer) && share_fits(model, backend, t->buffer) ? host_map(dev, base, ggml_backend_buffer_get_size(t->buffer), &registered) : nullptr;
                            if (registered) {
                                mapped.emplace_back(host_unmap, base);
                                added.emplace_back(dev, t->buffer);
                                llama_moe_cache_locked_files::of(t->buffer).add(base, ggml_backend_buffer_get_size(t->buffer));
                            }
                            it = dev_base.emplace(std::make_pair(dev, t->buffer), (uint8_t *) dev_ptr).first;
                        }
                        if (it->second == nullptr) {
                            ok = false;
                            break;
                        }
                        host_dev[i].push_back(it->second + ((const uint8_t *) t->data - (const uint8_t *) ggml_backend_buffer_get_base(t->buffer)));
                    }
                }
                if (!ok) {
                    for (size_t i = n_mapped; i < mapped.size(); ++i) {
                        mapped[i].first(mapped[i].second);
                        llama_moe_cache_locked_files::get().remove(mapped[i].second);
                        llama_moe_cache_locked_files::plain().remove(mapped[i].second);
                    }
                    mapped.resize(n_mapped);
                    for (const auto & key : added) {
                        dev_base.erase(key);
                    }
                }
                return ok;
            };

            bool ok = map_group();
            if (!ok && materialize_mapped(model, g, backend)) {
                ok = map_group();
            }
            if (!ok) {
                LLAMA_LOG_WARN("%s: %s cannot map the host experts (pageable or memory-mapped), the MoE cache uses host lookups for %zu layers\n",
                    __func__, ggml_backend_name(backend), g.layers.size());
                continue;
            }
            for (size_t i = 0; i < g.layers.size(); ++i) {
                layers[g.layers[i]].host_dev = std::move(host_dev[i]);
            }
            g.dev_lookup = true;
            LLAMA_LOG_INFO("%s: %s: MoE cache lookups of small batches run on the device for %zu layers (LLAMA_MOE_CACHE_DEVICE=0 to disable)\n",
                __func__, ggml_backend_name(backend), g.layers.size());
        }
    }

    bool use_device(const group & g, int64_t n_tokens) const {
        if (lend_holds((int32_t) (&g - groups.data()))) {
            return false; // lent slots: the device lookup would sweep them
        }
        return g.dev_lookup && g.n_slots > 0 && n_tokens > 0 && n_tokens <= max_batch &&
            std::min<int64_t>(n_tokens*n_expert_used, g.ref[0]->ne[2]) <= g.n_slots;
    }

    bool use_device(int32_t il, int64_t n_ubatch) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return false;
        }
        return use_device(groups[layers[il].ig], n_ubatch);
    }

    ggml_tensor * lookup(ggml_context * ctx, int32_t il, ggml_tensor * ids, int64_t n_ubatch) const {
        if (!use_device(il, n_ubatch)) {
            return nullptr;
        }
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        if (ids->ne[1] > n_ubatch || ids->ne[0] > n_expert_used || l.host_dev.size() != g.banks.size()) {
            return nullptr;
        }
        std::vector<ggml_tensor *> banks = g.banks;
        std::vector<const void *>  host  = l.host_dev;
        return ggml_moe_cache_lookup(ctx, ids, g.map, g.state, banks.data(), host.data(), (int) banks.size(), il);
    }

    static constexpr int64_t n_hdr = 8;

    void upload_lookup(group & g) {
        ggml_backend_t backend = devices[g.id].backend;
        ggml_backend_synchronize(backend);

        const int64_t n_expert = g.ref[0]->ne[2];
        std::vector<int32_t> row(n_expert);
        for (int32_t il : g.layers) {
            const int32_t * slots = g.lru.slot_map[il];
            for (int64_t e = 0; e < n_expert; ++e) {
                row[e] = slots[e] < g.n_slots ? slots[e] : -1;
            }
            ggml_backend_tensor_set(g.map, row.data(), il*n_expert*sizeof(int32_t), n_expert*sizeof(int32_t));
        }
        const int32_t hdr[2] = { 0, 0 };
        ggml_backend_tensor_set(g.state, hdr, 0, sizeof(hdr));
        std::vector<int32_t> buf(3*(size_t) g.n_slots, 0);
        std::copy(g.lru.key_of.begin(), g.lru.key_of.end(), buf.begin());
        ggml_backend_tensor_set(g.state, buf.data(), n_hdr*sizeof(int32_t), buf.size()*sizeof(int32_t));

        g.dev_gen    = g.gen;
        g.dev_tokens = 0;
    }

    void download_lookup(group & g) {
        ggml_backend_synchronize(devices[g.id].backend);

        std::vector<int32_t> buf(2*(size_t) g.n_slots);
        ggml_backend_tensor_get(g.state, buf.data(), n_hdr*sizeof(int32_t), buf.size()*sizeof(int32_t));
        g.lru.load(g.layers, buf.data(), buf.data() + g.n_slots, g.dev_tokens);

        g.gen++;
        g.dev_gen    = g.gen;
        g.dev_newer  = false;
        g.dev_tokens = 0;
    }

    void prepare(int64_t n_tokens) {
        // process_ubatch already tried before selecting the graph. If the return failed, a second
        // attempt here could give the device ownership of a group whose graph reads the host slot map.
        if (!lend.empty() && n_tokens <= max_batch) {
            if (lend_retry_safe) {
                if (++lend_deferred == 1 || lend_log) {
                    LLAMA_LOG_INFO("%s: prompt loan retries deferred until next graph selection: %lld (LLAMA_MOE_PROMPT_LEND_RETRY_SAFE)\n",
                        __func__, (long long) lend_deferred);
                }
            } else {
                prompt_return();
            }
        }
        for (group & g : groups) {
            if (g.n_slots == 0 || !g.dev_lookup) {
                continue;
            }
            if (use_device(g, n_tokens)) {
                if (g.dev_gen != g.gen) {
                    GGML_ASSERT(!g.dev_newer);
                    upload_lookup(g);
                }
                g.dev_newer   = true;
                g.dev_tokens += n_tokens;
            } else if (g.dev_newer) {
                download_lookup(g);
            }
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    // share: once the cache is full, the device leaves the CPU share of the misses to the host as moe_cache_lru::plan does: they get zero slots,
    //        are in neither of the two planes of slots, and one more plane has these experts, -1 for the others
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids, bool share = false) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay, g.dev.carry };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), share ? 5 : 4, 1, 1, args, share ? 8 : 7, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        if (share) {
            res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) cpu_share_q;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = n_zero;
            if (promote > 0.0f) {
                // param 5: the CRF a miss needs to be copied once the cache is full (LLAMA_MOE_CPU_POOL_PROMOTE), 0 = the share rule
                memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 5], &promote, sizeof(float));
            }
        }
        return res;
    }

    // the CPU share of a lookup outside the graph (the copy callback, see copy): the promotion (LLAMA_MOE_CPU_POOL_PROMOTE) exists only in
    // the lookup within the graph (build_assign), so with LLAMA_MOE_CPU_MISS's share of 1 a group that the lookup within the graph rejects
    // (e.g. memory-mapped experts) would never copy a miss once the cache is full and the cache would freeze. With the switch's share and a
    // promotion the share there is LLAMA_MOE_CPU_MISS_DEV_SHARE (default 0.75, see llama_moe_cache_dev_share_q), else the CPU share
    uint32_t pool_dev_share_q() const {
        if (!(cpu_miss_share && promote > 0.0f)) {
            return llama_moe_cache_dev_share_q(cpu_share_q, false, 0.0f, nullptr);
        }
        static const uint32_t q = [] {
            const uint32_t res = llama_moe_cache_dev_share_q(65536, true, 1.0f, getenv("LLAMA_MOE_CPU_MISS_DEV_SHARE"));
            LLAMA_LOG_INFO("llama_moe_cache: LLAMA_MOE_CPU_MISS outside the lookup within the graph: CPU share %.2f once the cache is full (LLAMA_MOE_CPU_MISS_DEV_SHARE)\n", res/65536.0);
            return res;
        }();
        return q;
    }

    // LLAMA_MOE_CPU_MISS and LLAMA_MOE_CPU_POOL_PROMOTE, once the host part is known
    void init_cpu_miss(bool host_part) {
        if (n_zero == 0 || cpu_share_q == 0) {
            return;
        }
        if (!host_part || !hp.ok) {
            if (cpu_miss_share) {
                // LLAMA_MOE_CPU_MISS only wants the host part: without it the misses are copied as with the switch off (the split path of a
                // CPU share loses to copying, e.g. 0.58-0.66x on Gemma-4-26B, whose experts have scales)
                LLAMA_LOG_WARN("%s: LLAMA_MOE_CPU_MISS: no host part of the lookup within the graph, the misses are copied as without the switch\n", __func__);
                cpu_share   = 0.0f;
                cpu_share_q = 0;
            } else if (getenv("LLAMA_MOE_CPU_POOL_PROMOTE") != nullptr) {
                LLAMA_LOG_WARN("%s: LLAMA_MOE_CPU_POOL_PROMOTE is ignored without the host part of a CPU share (--moe-cache-cpu-share > 0)\n", __func__);
            }
            return;
        }
        if (const char * env = getenv("LLAMA_MOE_CPU_POOL_PROMOTE"); env != nullptr && atof(env) > 0.0) {
            promote = (float) atof(env);
            LLAMA_LOG_INFO("%s: LLAMA_MOE_CPU_POOL_PROMOTE=%.2f: once the cache is full, a miss is copied only at a CRF >= %.2f, the CPU computes the others\n",
                __func__, (double) promote, (double) promote);
        } else if (cpu_miss && promote_default) {
            // LLAMA_MOE_CPU_MISS: the promotion threshold follows the share of the experts the cache holds. A small cache (a 12 GB card) keeps
            // its slots for experts that recur often (each copy evicts one), a large cache promotes on the second use (Strata: 2-3 CPU misses).
            // LLAMA_MOE_CPU_MISS_PROMOTE_SMALL (default 4, measured on a 12 GB RTX 5070 with Qwen4-35B-A3B at 31.5%): the threshold at a
            // share of 30% or less; 1.5 at 60% or more; linear in between.
            size_t n_slots = 0, n_experts = 0;
            for (const group & g : groups) {
                if (g.n_slots > 0) {
                    n_slots   += (size_t) g.n_slots;
                    n_experts += g.layers.size()*(size_t) g.ref[0]->ne[2];
                }
            }
            const char * env_small = getenv("LLAMA_MOE_CPU_MISS_PROMOTE_SMALL");
            const double p_small = env_small != nullptr && atof(env_small) > 0.0 ? atof(env_small) : 4.0;
            const double share   = n_experts > 0 ? (double) n_slots/n_experts : 1.0;
            const double t       = std::clamp((share - 0.30)/(0.60 - 0.30), 0.0, 1.0);
            promote = (float) (p_small + t*(1.5 - p_small));
            LLAMA_LOG_INFO("%s: LLAMA_MOE_CPU_MISS: the cache holds %.1f%% of the experts, a miss is copied at a CRF >= %.2f (LLAMA_MOE_CPU_POOL_PROMOTE)\n",
                __func__, 100.0*share, (double) promote);
        }
    }

    // the device copies the misses left to the host, the selected experts and the input of the experts to the host memory, then calls serve() for p
    // the result is the number of experts of host_ids, a node that takes it follows the return of serve()
    ggml_tensor * build_host_call(ggml_context * ctx, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input, const host_part::part * p) const {
        ggml_tensor * args[] = { host_ids, selected, input };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_host_call"));
        const int64_t addr[3] = { (intptr_t) hp.base, hp.base != nullptr ? (intptr_t) &serve_fn : 0, (intptr_t) p };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
        return res;
    }

    // experts plus the rows of the experts of host_ids that serve() left in the host memory, in place
    // the other arguments of the call are passed along, so that they are not overwritten before serve() has them
    ggml_tensor * build_host_add(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * ticket, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input) const {
        ggml_tensor * args[] = { ticket, host_ids, selected, input };
        ggml_tensor * res = ggml_custom_inplace(ctx, experts, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_host_add"));
        const int64_t addr = hp.base != nullptr ? (intptr_t) (hp.base + hp.off_result) : 0;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        return res;
    }

    // HIP with GGML_HIP_CPU_EXPERTS=1: the backend hands out coherent host memory for the calls and serves them on its own thread
    using host_alloc_coherent_t = void * (*)(ggml_backend_dev_t, size_t, void **);
    using host_free_coherent_t  = void (*)(void *);

    static bool get_coherent(ggml_backend_t backend, host_alloc_coherent_t & alloc_fn, host_free_coherent_t & free_fn) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            return false;
        }
        alloc_fn = (host_alloc_coherent_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_alloc_coherent");
        free_fn  = (host_free_coherent_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_free_coherent");
        return alloc_fn != nullptr && free_fn != nullptr;
    }

    bool hip_host_part() const {
        host_alloc_coherent_t alloc_fn;
        host_free_coherent_t  free_fn;
        return std::any_of(devices.begin(), devices.end(), [&](const device & d) { return d.host_bytes > 0 && get_coherent(d.backend, alloc_fn, free_fn); });
    }

    void free_coherent() {
        if (hp.coherent_free != nullptr) {
            hp.buf_cpu.reset();
            hp.coherent_free(hp.base);
            hp.coherent_free = nullptr;
            hp.base          = nullptr;
        }
    }

    // LLAMA_MOE_CPU_POOL_MAX_TOKENS: the largest ubatch whose misses the CPU computes, for larger ones the device copies them all
    static int64_t pool_max_tokens() {
        static const int64_t res = [] {
            const char * env = getenv("LLAMA_MOE_CPU_POOL_MAX_TOKENS");
            return env != nullptr && *env != '\0' ? std::clamp<int64_t>(atoll(env), 1, max_in_graph) : max_in_graph;
        }();
        return res;
    }

    // the host memory and the CPU backend of the host part, if the cached layers are on one device that calls serve(): one call at a time
    bool init_host_part(bool no_alloc) {
        int32_t id = -1;
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            if (id >= 0 && g.id != id) {
                return false;
            }
            id = g.id;
        }
        if (id < 0) {
            return false;
        }
        ggml_backend_t backend = devices[id].backend;
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
        if (buft_host == nullptr || cpu_reg == nullptr) {
            return false;
        }
        hp.threadpool_new  = (decltype(ggml_threadpool_new) *)             ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new");
        hp.threadpool_free = (decltype(ggml_threadpool_free) *)            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free");
        hp.set_threadpool  = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_threadpool");
        hp.set_n_threads   = (ggml_backend_set_n_threads_t)                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
        if (hp.threadpool_new == nullptr || hp.threadpool_free == nullptr || hp.set_threadpool == nullptr || hp.set_n_threads == nullptr) {
            return false;
        }

        int64_t n_in  = 0;
        int64_t n_out = 0;
        for (const layer & l : layers) {
            if (l.ig >= 0) {
                n_in  = std::max(n_in,  l.experts.front()->ne[0]);
                n_out = std::max(n_out, l.experts.back()->ne[1]);
            }
        }

        // the count, then from byte 64 on the misses left to the host, the selected experts and the input of a layer, then the result
        const size_t size_ids = GGML_PAD(n_expert_used*max_in_graph*sizeof(int32_t), 64);
        hp.off_result = 64 + 2*size_ids + GGML_PAD(n_in*max_in_graph*sizeof(float), 64);
        hp.size       = hp.off_result + GGML_PAD(n_out*n_expert_used*max_in_graph*sizeof(float), 64);

        host_alloc_coherent_t alloc_fn = nullptr;
        host_free_coherent_t  free_fn  = nullptr;
        const bool coherent = get_coherent(backend, alloc_fn, free_fn);
        hp.one_stream = coherent;

        if (!no_alloc) {
            if (!coherent) {
                hp.buf.reset(ggml_backend_buft_alloc_buffer(buft_host, hp.size));
            }
            hp.backend.reset(ggml_backend_dev_init(cpu_dev, nullptr));
            if ((!coherent && !hp.buf) || !hp.backend) {
                hp.buf.reset();
                hp.backend.reset();
                return false;
            }
            if (coherent) {
                hp.base = (uint8_t *) alloc_fn(ggml_backend_get_device(backend), hp.size, nullptr);
                if (hp.base == nullptr) {
                    hp.backend.reset();
                    return false;
                }
                hp.coherent_free = free_fn;
                LLAMA_LOG_INFO("%s: coherent mailbox of %zu bytes for the CPU share\n", __func__, hp.size);
            } else {
                hp.base = (uint8_t *) ggml_backend_buffer_get_base(hp.buf.get());
            }
            memset(hp.base, 0, hp.size);
            hp.buf_cpu.reset(ggml_backend_cpu_buffer_from_ptr(hp.base, hp.size));
        }

        // the device must run the two ops with this host memory
        ggml_init_params params = {
            /*.mem_size   =*/ 8*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * ids     = ctx ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1) : nullptr;
        ggml_tensor * input   = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, 1, 1) : nullptr;
        ggml_tensor * experts = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_out, n_expert_used, 1) : nullptr;
        ggml_tensor * call    = ctx ? build_host_call(ctx.get(), ids, ids, input, nullptr) : nullptr;
        if (!ctx || !ggml_backend_supports_op(backend, call) || !ggml_backend_supports_op(backend, build_host_add(ctx.get(), experts, call, ids, ids, input))) {
            free_coherent();
            hp.buf_cpu.reset();
            hp.buf.reset();
            hp.backend.reset();
            hp.base = nullptr;
            return false;
        }

        usable_cpus();

        hp.parts.resize(layers.size()*max_in_graph);
        hp.scratch.resize(max_in_graph);
        hp.id = id;
        hp.ok = true;
        if (!no_alloc && n_in == n_out) {
            hp.pool.init(cpu_reg, n_in, n_expert_used, max_in_graph);
        }
        return true;
    }

    // the CPUs that this process can use: hardware threads, affinity mask or CPU quota of the container, whichever is smallest
    // read once, before the threads of a graph can be bound. INT32_MAX: all of them, or LLAMA_MOE_CPU_LIMIT=0
    static int32_t usable_cpus() {
        static const int32_t res = [] {
            const llama_cpu_limits l = llama_get_cpu_limits();
            const int32_t n = llama_moe_cpu_limited(l) ? l.usable() : INT32_MAX;
            LLAMA_LOG_INFO("llama_moe_cache: %d CPUs for the CPU share (%d hardware threads, affinity %d, quota %d; 0 = not set)\n",
                n == INT32_MAX ? l.hardware : n, l.hardware, l.affinity, l.quota);
            return n;
        }();
        return res;
    }

    // the threads of the context for a graph of n_tokens tokens, as llama_context::graph_compute picks them
    static int32_t host_threads(const llama_cparams & cparams, int64_t n_tokens) {
        if (usable_cpus() < INT32_MAX) {
            return llama_moe_threads_fit(std::max(1, n_tokens > 1 ? cparams.n_threads_batch : cparams.n_threads), usable_cpus());
        }
        return std::max(1, n_tokens > 1 ? cparams.n_threads_batch : cparams.n_threads);
    }

    // true if these threads leave CPUs to the device backend, which spins on one of its threads while it waits for serve():
    // with all the CPUs in use by the threads of the context, that thread would slow them down a lot
    static bool host_threads_spare(const llama_cparams & cparams, int64_t n_tokens) {
        if (usable_cpus() < INT32_MAX && host_threads(cparams, n_tokens) + 2 > usable_cpus()) {
            return false;
        }
        if (llama_moe_host_pool::active()) {
            return true; // the experts of the host are computed by the workers of the pool, not by the threads of the context
        }
        static const int32_t n_cpu = (int32_t) std::thread::hardware_concurrency(); // reads files on Linux
        return host_threads(cparams, n_tokens) + 2 <= n_cpu;
    }

    // the CPU part of layer il for the tokens of selected: the chain that build gives for the experts of the host, copied once
    // its inputs are the arguments of the call in the host memory, and its result is where the device reads it
    // nullptr if the chain reads a tensor that is not in host memory
    const host_part::part * get_host_part(ggml_context * ctx0, int32_t il, ggml_tensor * input, ggml_tensor * selected,
            llama_moe_cache_build_experts_t build, void * user_data) {
        const int64_t n_tokens = selected->ne[1];
        GGML_ASSERT(n_tokens >= 1 && n_tokens <= max_in_graph);
        auto & res = hp.parts[il*max_in_graph + n_tokens - 1];
        if (res) {
            return res->graph != nullptr ? res.get() : nullptr;
        }
        res = std::make_unique<host_part::part>();

        // placeholders for the arguments, in the order of build_host_call
        ggml_tensor * t_ids   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_sel   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_input = ggml_new_tensor(ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, input->ne);
        ggml_tensor * t_res   = build(t_input, t_sel, t_ids, false, user_data);

        // the nodes of the chain
        std::unordered_set<const ggml_tensor *> seen;
        std::vector<const ggml_tensor *> stack = { t_res };
        while (!stack.empty()) {
            const ggml_tensor * t = stack.back();
            stack.pop_back();
            if (t == nullptr || !seen.insert(t).second) {
                continue;
            }
            stack.push_back(t->view_src);
            stack.insert(stack.end(), std::begin(t->src), std::end(t->src));
        }
        const size_t n_nodes = seen.size() + 4;

        ggml_init_params params = {
            /*.mem_size   =*/ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_ptr(ggml_init(params));
        ggml_context * ctx = ctx_ptr.get();
        if (ctx == nullptr) {
            return nullptr;
        }

        std::unordered_map<const ggml_tensor *, ggml_tensor *> map;
        size_t offset = 64;
        for (ggml_tensor * t : { t_ids, t_sel, t_input }) {
            ggml_tensor * arg = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
            if (offset + ggml_nbytes(arg) > hp.off_result || ggml_backend_tensor_alloc(hp.buf_cpu.get(), arg, hp.base + offset) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            offset += GGML_PAD(ggml_nbytes(arg), 64);
            map[t] = arg;
        }

        ggml_tensor * out = llama_moe_cache_copy_graph(ctx, t_res, map);
        if (out == nullptr || out->type != GGML_TYPE_F32 || out->view_src != nullptr || !ggml_is_contiguous(out) || ggml_nrows(out) != ggml_nelements(selected) ||
                hp.off_result + ggml_nbytes(out) > hp.size || ggml_backend_tensor_alloc(hp.buf_cpu.get(), out, hp.base + hp.off_result) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
        ggml_build_forward_expand(graph, out);

        // the other nodes share the scratch memory of the parts for this number of tokens
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        size_t size = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data == nullptr && t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }
        ggml_backend_buffer_t buf = hp.scratch[n_tokens - 1].get();
        if (size > 0 && (buf == nullptr || ggml_backend_buffer_get_size(buf) < size)) {
            ggml_backend_buffer_ptr & own = buf == nullptr ? hp.scratch[n_tokens - 1] : res->buf;
            own.reset(ggml_backend_buft_alloc_buffer(buft, size));
            buf = own.get();
            if (buf == nullptr) {
                return nullptr;
            }
        }
        size_t used = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data != nullptr) {
                continue;
            }
            if (t->view_src != nullptr) {
                if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
            } else {
                if (ggml_backend_tensor_alloc(buf, t, (uint8_t *) ggml_backend_buffer_get_base(buf) + used) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
                used += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }

        res->cache    = this;
        res->ctx      = std::move(ctx_ptr);
        res->n_ids    = ggml_nelements(selected);
        res->n_result = ggml_nelements(out);
        res->graph    = graph;
        res->n_tokens = (int32_t) n_tokens;
        res->pool_layer = hp.pool.add(graph, out, map[t_ids], map[t_input]);
        return res.get();
    }

    // called by the device backend for a build_host_call
    static void serve_fn(void * user) {
        const host_part::part * p = (const host_part::part *) user;
        p->cache->serve(*p);
    }

    void serve(const host_part::part & p) {
        int32_t count;
        memcpy(&count, hp.base, sizeof(count));
        if (count == 0) {
            return;
        }

        // the misses, each counts once
        const int32_t * host_ids = (const int32_t *) (hp.base + 64);
        size_t n_miss = 0;
        for (int64_t i = 0; i < p.n_ids; ++i) {
            n_miss += host_ids[i] >= 0 && std::find(host_ids, host_ids + i, host_ids[i]) == host_ids + i;
        }
        hp.n_cpu.fetch_add(n_miss);

        if (p.pool_layer >= 0) {
            const size_t size_ids = GGML_PAD(p.n_ids*sizeof(int32_t), 64);
            hp.pool.compute(p.pool_layer, p.n_tokens, (int32_t) (p.n_ids/p.n_tokens), host_ids, (const float *) (hp.base + 64 + 2*size_ids), (float *) (hp.base + hp.off_result));
            return;
        }

        const int32_t n_threads = hp.n_threads_next.load();
        if (n_threads != hp.n_threads) {
            if (n_threads > hp.n_threads_tp) {
                ggml_threadpool_t old = hp.threadpool;
                ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
                hp.threadpool   = hp.threadpool_new(&tpp);
                hp.n_threads_tp = n_threads;
                hp.set_threadpool(hp.backend.get(), hp.threadpool);
                if (old != nullptr) {
                    hp.threadpool_free(old);
                }
            }
            hp.set_n_threads(hp.backend.get(), n_threads);
            hp.n_threads = n_threads;
        }

        if (ggml_backend_graph_compute(hp.backend.get(), p.graph) != GGML_STATUS_SUCCESS) {
            // the device adds the result in any case
            if (!hp.failed.exchange(true)) {
                LLAMA_LOG_ERROR("%s: failed to compute the CPU share of the MoE cache, the results are invalid\n", __func__);
            }
            float * result = (float *) (hp.base + hp.off_result);
            std::fill(result, result + p.n_result, NAN);
        }
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    static ggml_context_ptr init_ctx(size_t n_tensors) {
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr res(ggml_init(params));
        if (!res) {
            throw std::runtime_error("failed to create the MoE cache context");
        }
        return res;
    }

    // the state of group ig on the device, if the device can look up and fill the group within the graph
    void init_dev(int32_t ig, bool no_alloc) {
        group & g = groups[ig];
        const int64_t n_expert = g.ref[0]->ne[2];
        const int64_t n_layer  = layers.size();
        const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
        ggml_context * ctx = (g.dev.ctx = init_ctx(7)).get();
        g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
        g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
        g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
        g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
        g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
        g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
        for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
            ggml_format_name(t, "moe_cache.%d.%s", ig, name);
        }
        if (hp.ok) {
            g.dev.carry = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_layer);
            ggml_format_name(g.dev.carry, "moe_cache.%d.carry", ig);
        }
        if (!supports_in_graph(g)) {
            g.dev = {};
            return;
        }
        device & d = devices[g.id];
        g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
        g.dev.ok  = true;
        if (no_alloc) {
            d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
        } else {
            ggml_backend_buffer_clear(g.dev.buf.get(), 0);
            d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
            const std::vector<float> tables = moe_cache_lru::device_tables();
            ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
        }
        ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // the largest ubatch that lookup_in_graph accepts: a borrowed group needs its banks, and each selected expert needs a slot
        int64_t n_max = is_borrowed(ig) ? std::min<int64_t>(max_in_graph, borrow_n_tokens) : max_in_graph;
        if (g.n_slots < n_expert) {
            n_max = std::min<int64_t>(n_max, g.n_slots/n_expert_used);
        }
        LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph%s\n", __func__, g.layers.size(), (int) n_max,
            g.dev.carry != nullptr ? ", the CPU computes its share of the misses while the graph runs if the threads leave 2 CPUs free" : "");
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 5;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        if (g.dev.carry != nullptr && !ggml_backend_supports_op(backend, build_assign(ctx.get(), g, g.layers.front(), ids, true))) {
            return false;
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                // experts either sit in a pinned host buffer, or in mmap'd memory pinned here at load, or are mapped by init_device_lookup
                // (that page-locks the whole mapping, so pin() cannot register its weights again and pins.has() stays false for them)
                if (ingraph_mapped && !layers[il].host_dev.empty()) {
                    if (!ggml_backend_supports_op(backend, build_fill(ctx.get(), w, find_binding(w, il)->cached, assign))) {
                        return false;
                    }
                    continue;
                }
                if ((ggml_backend_buffer_get_type(w->buffer) != buft_host && !pins.has(w) && !(hip_host_part() && !layers[il].host_dev.empty())) ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, find_binding(w, il)->cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
            if (g.dev.carry != nullptr) {
                std::vector<int32_t> carry(layers.size(), 0);
                for (int32_t il : g.layers) {
                    carry[il] = (int32_t) layers[il].cpu_acc;
                }
                ggml_backend_tensor_set(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            }

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;

        if (g.dev.carry != nullptr) {
            std::vector<int32_t> carry(layers.size());
            ggml_backend_tensor_get(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            for (int32_t il : g.layers) {
                layers[il].cpu_acc = (uint32_t) carry[il];
            }
        }

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;

        // the device counts the misses that it copied, the host part the others
        const size_t n_cpu = hp.n_cpu.exchange(0);
        stats_small.misses += n_cpu;
        stats_small.cpu    += n_cpu;

        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph),
            held(cache->lend_retry_safe && cache->lend_holds(ig)) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (!cache->groups[ig].dev.ok) {
                return; // device lookup has its own state transfer in prepare()
            }
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            // Also invalidate the temporary host graph once this group's last window returns.
            if (cache->lend_retry_safe && held != cache->lend_holds(ig)) {
                return false;
            }
            // a graph that looks up within the graph sweeps every slot: never while some are lent
            if (in_graph && cache->lend_holds(ig)) {
                return false;
            }
            // the side of a group with a host part depends on the threads of the context (see lookup_in_graph)
            if (cache->groups[ig].dev.carry != nullptr) {
                cache->hp.n_threads_next.store(host_threads(params.cparams, params.ubatch.n_tokens));
                return host_threads_spare(params.cparams, params.ubatch.n_tokens) == spare;
            }
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
        bool held;
        bool spare = false; // host_threads_spare when the graph was built
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    // a borrowed group only in the graphs that keep its banks
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots && (!is_borrowed(ig) || build_has_banks(grp.id)) && !lend_holds(ig) &&
            (grp.dev.carry == nullptr || host_threads_spare(g.cparams, n_tokens));
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // the scheduler only reads host experts, the others always use the cache, even with 0 tokens (no outputs in the last layer)
        const bool host = groups[l.ig].host;
        if ((n_tokens == 0 && host) || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        if (offloads(n_tokens)) {
            return nullptr;
        }
        return layers[il].cpu_map;
    }

    // device dev offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    static bool offloads(ggml_backend_dev_t dev, int64_t n_expert_used, int64_t n_tokens) {
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        return ggml_backend_dev_offload_op(dev, &probe);
    }

    // a device offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    bool offloads(int64_t n_tokens) const {
        return std::any_of(devices.begin(), devices.end(), [&](const device & d) {
            return offloads(ggml_backend_get_device(d.backend), n_expert_used, n_tokens);
        });
    }

    // group ig is cached in the compute buffer of its device
    bool is_borrowed(int32_t ig) const {
        return ig >= 0 && devices[groups[ig].id].borrow.ig == ig;
    }

    // the graph being built keeps the banks of the group borrowed by device id
    bool build_has_banks(int32_t id) const {
        return borrow_build != nullptr && !borrow_build->devs[id].banks.empty();
    }

    void set_binding(const ggml_tensor * w, const binding & b) {
        std::vector<binding> & bs = bindings[w];
        const auto it = std::find_if(bs.begin(), bs.end(), [&](const binding & o) { return o.id == b.id; });
        if (it != bs.end()) {
            *it = b;
        } else {
            bs.push_back(b);
        }
    }

    ggml_tensor * get_resident(const ggml_tensor * t) const {
        // trainable tensors change after the copy and need their gradients: use the original
        if (t != nullptr && (t->flags & GGML_TENSOR_FLAG_PARAM)) {
            return nullptr;
        }
        const auto it = t != nullptr ? resident.find(t) : resident.end();
        return it != resident.end() ? it->second : nullptr;
    }

    // the binding of w on the device of backend (the seed and the prefetch copies run on a backend, not a layer)
    const binding * find_binding_backend(const ggml_tensor * w, ggml_backend_t backend) const {
        for (size_t id = 0; id < devices.size(); ++id) {
            if (ggml_backend_get_device(devices[id].backend) == ggml_backend_get_device(backend)) {
                return find_binding_dev(w, (int32_t) id);
            }
        }
        return nullptr;
    }

    // the first binding of w: the seed counts are kept per layer, and a layer is bound on one device
    const binding * find_binding_any(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() && !it->second.empty() ? &it->second.front() : nullptr;
    }

    const binding * find_binding_dev(const ggml_tensor * w, int32_t id) const {
        auto it = bindings.find(w);
        if (it == bindings.end()) {
            // a later visit of a looped layer reads the experts through its own view (llama_model_shared_host_views)
            it = bindings.find(llama_moe_cache_view_root(w));
        }
        if (it == bindings.end()) {
            return nullptr;
        }
        const auto ib = std::find_if(it->second.begin(), it->second.end(), [&](const binding & b) { return b.id == id; });
        return ib != it->second.end() ? &*ib : nullptr;
    }

    // the binding of w on the device of layer il
    const binding * find_binding(const ggml_tensor * w, int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return find_binding_dev(w, groups[layers[il].ig].id);
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const {
        const binding * pb = find_binding(w, il);
        return pb != nullptr ? get_experts(*pb) : nullptr;
    }

    ggml_tensor * get_experts(const binding & b) const {
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig)) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].banks[b.ip] : nullptr;
        }
        return b.cached;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
        const binding * pb = find_binding(w, il);
        if (pb == nullptr) {
            return nullptr;
        }
        const binding & b = *pb;
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig) && groups[ig].scale_rows[b.ip][kind] > 0) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].scale_banks[b.ip][kind] : nullptr;
        }
        return b.scales[kind];
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, std::vector<ggml_backend_copy_region> * regions) {
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == ggml_backend_get_device(backend); });
        if (it_dev == devices.end()) {
            return 0;
        }
        const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
        if (pb == nullptr) {
            return 0;
        }
        const binding & b = *pb;
        const group & g = groups[layers[b.il].ig];
        // the large ubatches overwrite the borrowed banks
        if (is_borrowed(layers[b.il].ig)) {
            return 0;
        }

        // the device state is newer, so the host slots are stale: the caller uploads everything
        if (g.dev_newer) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        // while a layer is seeded, its slots are filled after its copies, so the copies read the slots it had before
        const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
        const int32_t * slots = pil == g.sd.il ? g.sd.old_slots.data() : g.lru.slot_map[pil];
        if (pil == g.sd.il && (g.sd.done & (1u << b.ip)) != 0) {
            // this tensor is seeded already, so its slots hold the new experts: a later visit of a looped layer reads them
            slots = g.lru.slot_map[pil];
        }
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];

        if (regions != nullptr) {
            GGML_ASSERT(bank->nb[2] == dst->nb[2]);
            regions->push_back({ bank, (size_t) slots[e]*bank->nb[2], dst, (size_t) e*dst->nb[2], (size_t) n*bank->nb[2] });
            return n;
        }

        if (n*w->nb[2] < min_copy_bytes) {
            return -n;
        }

        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);
        stats_copy.calls += 1;

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const int32_t pil     = layers[il].phys_il >= 0 ? layers[il].phys_il : il;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        if (!has_cpu && g.early.ok) {
            if (early_lookup_in_graph(graph, dst)) {
                return copy_early_resident(il, pil, l, g, backend, src, dst, graph, early.copy_sched);
            }
            // the graph builder declined the two-pass lookup of this layer (LoRA adapters, an eval callback, biases, op not
            // supported), so the graph reads the stock single-pass map: fill it the stock way below. The stock plan bumps g.gen, so the
            // early device map is synced again before the next graph that uses it (early_input / sync_early_group).
            early.armed_graph  = nullptr;
            early.armed_weight = nullptr;
        }

        GGML_ASSERT(backend == devices[g.id].backend);
        GGML_ASSERT(!g.dev_newer);
        GGML_ASSERT(!is_borrowed(l.ig) || devices[g.id].borrow.buf != nullptr);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? pool_dev_share_q() : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        g.gen++;
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            if (ip == 1 && src == l.slot_map && !fills.empty() &&
                    llama_inkling_dma::defer(0, *this, l, g, backend, graph, ggml_backend_tensor_set_async, bytes)) {
                static const bool announced = [] {
                    LLAMA_LOG_INFO("Inkling MoE down DMA using the shared Gemma copy queue\n");
                    return true;
                }();
                (void) announced;
                continue;
            }
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const bool defer = dma.enabled && src == l.slot_map && ip == 1 && l.experts.size() == 2 && !fills.empty() &&
                ids.size() <= 24 && bank->type == GGML_TYPE_Q5_1 && bank->ne[0] == 704 && bank->ne[1] == 2816 &&
                g.banks[0]->type == GGML_TYPE_Q4_K && (dma.join = down_dma::boundary(graph, g.banks[0], bank)) > 0;
            // Filter only direct writes to this bank. Scale writes and reader jobs stay on their normal path.
            const auto & send = ggml_backend_tensor_set_async;
            const auto ggml_backend_tensor_set_async = [&](ggml_backend_t b, ggml_tensor * t, const void * data,
                                                            size_t offset, size_t size) {
                if (defer && t == bank && dma.count < 24) {
                    dma.bank = bank;
                    dma.parts[dma.count++] = { data, offset, size };
                } else {
                    send(b, t, data, offset, size);
                }
            };
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                if (!g.host) {
                    read_upload(w, fills[i].expert*expert_size, bank, fills[i].slot*expert_size, n*expert_size);
                } else {
                    const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                    if (use_reader) {
                        uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    }
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void count_batch(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions) {
        if (bindings.find(w) == bindings.end()) {
            return;
        }
        n_batches++;
        for (const auto & r : regions) {
            stats & st = r.src == w ? stats_upload : stats_copy;
            if (r.src == w) {
                st.misses += r.size/w->nb[2];
            } else {
                st.hits   += r.size/w->nb[2];
            }
            st.bytes += r.size;
            st.calls += 1;
        }
    }

    void count_upload(const ggml_tensor * w, size_t n_experts, size_t bytes) {
        w = bindings.find(w) == bindings.end() ? llama_moe_cache_view_root(w) : w; // count the later visits of a looped layer too
        if (bindings.find(w) != bindings.end()) {
            stats_upload.misses += n_experts;
            stats_upload.bytes  += bytes;
            stats_upload.calls  += 1;
        }
    }

    // w is a later visit of a looped layer (a view of the weight of its first visit) and that weight is cached outside the compute buffer
    bool has_loop_copies(const ggml_tensor * w) const {
        static const bool loop_copy = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_LOOP_COPY");
            const bool on = env == nullptr || atoi(env) != 0;
            LLAMA_LOG_INFO("llama_moe_cache: later visits of looped layers %s (LLAMA_MOE_CACHE_LOOP_COPY=%d)\n",
                on ? "copy their cached experts on the device" : "upload all of their experts", on);
            return on;
        }();
        const ggml_tensor * root = llama_moe_cache_view_root(w);
        if (!loop_copy || root == w || bindings.find(w) != bindings.end()) {
            return false;
        }
        const binding * pb = find_binding_any(root);
        return pb != nullptr && get_experts(*pb) != nullptr;
    }

    // count_batch and count_upload skip these visits, as they do not know their view
    void count_loop_copies(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions, bool batched) {
        n_batches += batched;
        for (const auto & r : regions) {
            const size_t n = r.size/w->nb[2];
            stats & st = r.src == w ? stats_upload : stats_copy;
            (r.src == w ? st.misses : st.hits) += n;
            st.bytes += r.size;
            st.calls += 1;
        }
    }

    bool seeds(const llama_moe_cache_layer & layer, int64_t n_ubatch) const {
        if (!seed_enabled || n_ubatch <= max_batch || layer.il < 0 || layer.il >= (int32_t) layers.size() || layers[layer.il].ig < 0) {
            return false;
        }
        for (const ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w != nullptr && get_experts(w, layer.il) == nullptr) {
                return false;
            }
        }
        return true;
    }

    static bool seed_plan(moe_cache_lru & lru, int32_t il, const std::vector<int32_t> & ids, std::vector<moe_cache_lru::fill> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;
        if (++lru.seen_gen == 0) {
            std::fill(lru.seen.begin(), lru.seen.end(), 0);
            lru.seen_gen = 1;
        }
        lru.uniq.clear();
        for (const int32_t e : ids) {
            GGML_ASSERT(e >= 0 && e < lru.n_expert);
            if (lru.seen[e] != lru.seen_gen) {
                lru.seen[e] = lru.seen_gen;
                lru.uniq.push_back(e);
            }
        }
        if (lru.uniq.size() > (size_t) lru.n_slots) {
            return false;
        }
        int32_t * slots = lru.slot_map[il];
        lru.misses.clear();
        for (const int32_t e : lru.uniq) {
            const int32_t key = lru.make_key(il, e);
            lru.use(il, key);
            if (slots[e] < lru.n_slots) {
                lru.move(slots[e], lru.class_of(key));
                n_hit++;
            } else {
                lru.misses.push_back(e);
            }
        }
        std::sort(lru.misses.begin(), lru.misses.end());
        for (const int32_t e : lru.misses) {
            const int32_t s = lru.victim(il);
            if (lru.key_of[s] >= 0) {
                lru.slot_map[lru.key_layer(lru.key_of[s])][lru.key_expert(lru.key_of[s])] = lru.empty;
            } else {
                lru.n_filled++;
            }
            const int32_t key = lru.make_key(il, e);
            lru.key_of[s] = key;
            slots[e]      = s;
            lru.move(s, lru.class_of(key));
            fills.push_back({ e, s });
        }
        return true;
    }

    // the most experts of layer il that a seed admits
    static size_t seed_max(const group & g, int32_t il) {
        const size_t n = g.n_slots / g.layers.size();
        if (n > 0) {
            return n;
        }
        const size_t pos = std::find(g.layers.begin(), g.layers.end(), il) - g.layers.begin();
        return pos < (size_t) g.n_slots ? 1 : 0;
    }

    // plans the seed of a layer at its first expert tensor. nullptr: w is not seeded
    const binding * seed_begin(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & counts, const std::vector<bool> & staged) {
        const binding * pb = find_binding_backend(w, backend);
        if (pb == nullptr) {
            return nullptr;
        }
        const binding & b = *pb;
        const layer & l = layers[b.il];
        group & g = groups[l.ig];
        if (ggml_backend_get_device(backend) != ggml_backend_get_device(devices[g.id].backend) || g.dev_newer || g.dev.dev_newer) {
            return nullptr;
        }

        seed_state & sd = g.sd;
        if (b.il != sd.il) {
            seed_end(g);

            moe_cache_lru & lru = g.lru;
            const int32_t n_expert = lru.n_expert;
            const size_t n_seed = seed_max(g, b.il);
            GGML_ASSERT((int32_t) counts.size() == n_expert && (int32_t) staged.size() == n_expert);
            seed_ids.clear();
            for (int32_t e = 0; e < n_expert; ++e) {
                if (counts[e] > 0 && staged[e]) {
                    seed_ids.push_back(e);
                }
            }
            if (n_seed < seed_ids.size()) {
                std::partial_sort(seed_ids.begin(), seed_ids.begin() + n_seed, seed_ids.end(), [&](int32_t a, int32_t c) {
                    return counts[a] != counts[c] ? counts[a] > counts[c] : a < c;
                });
                seed_ids.resize(n_seed);
            }
            if (seed_ids.empty()) {
                return nullptr;
            }

            const int32_t * slots = lru.slot_map[b.il];
            sd.il = b.il;
            sd.old_slots.assign(slots, slots + n_expert);
            sd.done = 0;
            sd.old_key_of  = lru.key_of;
            sd.old_prev    = lru.prev;
            sd.old_next    = lru.next;
            sd.old_list_of = lru.list_of;
            std::copy(lru.head, lru.head + moe_cache_lru::n_class, sd.old_head.begin());
            std::copy(lru.tail, lru.tail + moe_cache_lru::n_class, sd.old_tail.begin());
            sd.old_use.clear();
            for (int32_t e : seed_ids) {
                const int32_t key = lru.make_key(b.il, e);
                sd.old_use.push_back({ key, lru.crf[key], lru.last_use[key] });
            }

            size_t n_hit = 0;
            const bool ok = seed_plan(lru, b.il, seed_ids, sd.fills, n_hit);
            GGML_ASSERT(ok);
            g.gen++;
            g.dev.host_newer = true; // the lookup within the graph reads the seeded state
            sd.gen = g.gen;
        }

        ggml_tensor * bank = g.banks[b.ip];
        const auto & fills = sd.fills;

        // an expert tensor whose copy lacks a planned expert (e.g. only routed experts uploaded) must not fill the slots, seed_end then drops the layer
        GGML_ASSERT(staged.size() == (size_t) w->ne[2]);
        for (const auto & f : fills) {
            if (!staged[f.expert]) {
                seed_unstaged++;
                return nullptr;
            }
        }
        if (seed_check) {
            for (const auto & f : fills) {
                sd.pending.push_back({ w, bank, f.expert, f.slot });
            }
        }

        for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
            ggml_tensor * scale_bank = g.scale_banks[b.ip][k];
            if (scale_bank == nullptr) {
                continue;
            }
            const int64_t rows = g.scale_rows[b.ip][k];
            const size_t scale_size = rows*sizeof(float);
            for (const auto & f : fills) {
                ggml_backend_tensor_set_async(backend, scale_bank, l.scales[b.ip][k].data() + f.expert*rows, f.slot*scale_size, scale_size);
                stats_seed.bytes += scale_size;
            }
        }
        return pb;
    }

    void seed_slots(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & counts, const std::vector<bool> & staged,
            std::vector<std::pair<int32_t, int32_t>> & out) {
        out.clear();
        const binding * pb = seed_begin(backend, w, counts, staged);
        if (pb == nullptr) {
            return;
        }
        seed_state & sd = groups[layers[pb->il].ig].sd;
        for (const auto & f : sd.fills) {
            out.emplace_back(f.expert, f.slot);
        }
        stats_seed.bytes += sd.fills.size()*w->nb[2];
        sd.done |= 1u << pb->ip;
    }

    void seed(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, const std::vector<int32_t> & counts, const std::vector<bool> & staged) {
        const binding * pb = seed_begin(backend, w, counts, staged);
        if (pb == nullptr) {
            return;
        }
        const binding & b  = *pb;
        group &         g  = groups[layers[b.il].ig];
        seed_state &    sd = g.sd;
        ggml_tensor * bank = g.banks[b.ip];
        ggml_tensor * src  = const_cast<ggml_tensor *>(dst);
        const auto & fills = sd.fills;

        seed_regions.clear();
        for (size_t i = 0; i < fills.size();) {
            size_t n = 1;
            while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                n++;
            }
            seed_regions.push_back({ src, (size_t) fills[i].expert*src->nb[2], bank, (size_t) fills[i].slot*bank->nb[2], n*src->nb[2] });
            i += n;
        }
        if (!seed_regions.empty() && ggml_backend_tensor_copy_regions_async(backend, seed_regions.data(), seed_regions.size())) {
            for (const auto & r : seed_regions) {
                stats_seed.bytes += r.size;
            }
            sd.done |= 1u << b.ip;
            return;
        }

        for (size_t i = 0; i < fills.size();) {
            size_t n = 1;
            while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                n++;
            }
            ggml_reset(ctx_views.get());
            ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), src,  src->ne[0],  src->ne[1],  n, src->nb[1],  src->nb[2],  fills[i].expert*src->nb[2]);
            ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], fills[i].slot*bank->nb[2]);
            ggml_backend_view_init(src_view);
            ggml_backend_view_init(dst_view);
            ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
            stats_seed.bytes += ggml_nbytes(src_view);
            i += n;
        }
        sd.done |= 1u << b.ip;
    }

    void seed_end(group & g) {
        seed_state & sd = g.sd;
        if (sd.il < 0) {
            return;
        }
        const layer & l = layers[sd.il];
        moe_cache_lru & lru = g.lru;
        if (sd.done == (1u << l.experts.size()) - 1) {
            stats_seed.misses += sd.fills.size();
            seed_committed.insert(seed_committed.end(), sd.pending.begin(), sd.pending.end());
        } else {
            // a host lookup of another layer may have reassigned a slot since the plan, its new owner stays
            for (const auto & f : sd.fills) {
                if (lru.slot_map[sd.il][f.expert] == f.slot) {
                    lru.slot_map[sd.il][f.expert] = lru.empty;
                }
                if (lru.key_of[f.slot] == lru.make_key(sd.il, f.expert)) {
                    lru.key_of[f.slot] = -1;
                }
            }
            if (g.gen == sd.gen) {
                if (sd.done == 0) {
                    for (const auto & f : sd.fills) {
                        const int32_t k = sd.old_key_of[f.slot];
                        lru.key_of[f.slot] = k;
                        if (k >= 0) {
                            lru.slot_map[lru.key_layer(k)][lru.key_expert(k)] = f.slot;
                        }
                    }
                }
                lru.prev    = sd.old_prev;
                lru.next    = sd.old_next;
                lru.list_of = sd.old_list_of;
                std::copy(sd.old_head.begin(), sd.old_head.end(), lru.head);
                std::copy(sd.old_tail.begin(), sd.old_tail.end(), lru.tail);
                for (const auto & u : sd.old_use) {
                    lru.crf[u.key]      = u.crf;
                    lru.last_use[u.key] = u.last_use;
                }
            }
            lru.n_filled = (int32_t) std::count_if(lru.key_of.begin(), lru.key_of.end(), [](int32_t k) { return k >= 0; });
            g.gen++;
            g.dev.host_newer = true;
        }
        sd.il = -1;
        sd.fills.clear();
        sd.pending.clear();
        sd.old_use.clear();
    }

    void seed_end() {
        for (group & g : groups) {
            seed_end(g);
        }
    }

    // fill the empty cache once at load, so the first prompt finds as many experts in device memory as a layer split would keep
    // (without it the first prompt uploads nearly every expert): every cached layer gets an equal share of the slots, its lowest
    // expert ids (no routing is known yet, a later prompt seeds the experts it uses)
    // off unless LLAMA_MOE_CACHE_WARM is set to a non-zero value: --fit sets it when it picks the cache over a layer split that
    // a prompt-only launch would keep (the case where the empty cache costs the first prompt against the split); after a full
    // fill later 8K prompts on an RTX 4090 ran 2% slower (MTP), so it is not worth it where the split was never the choice
    // g.layers holds the physical layers only, a looped layer shares the slots of its phys_il
    // only for a group whose slots hold at least LLAMA_MOE_CACHE_WARM_MIN (default 0.75) of its experts: an unrouted fill hits about
    // that share, below it the first prompt still uploads most experts (RTX 5060 Ti, 58-65%: no gain, and 1-2% slower later prompts)
    void warm() {
        if (no_alloc) {
            return;
        }
        // read at each call: --fit decides after its memory measurements, which create (no_alloc) contexts first
        const char * env_warm = getenv("LLAMA_MOE_CACHE_WARM");
        if (env_warm == nullptr || atoi(env_warm) == 0) {
            return;
        }
        const char * env_min = getenv("LLAMA_MOE_CACHE_WARM_MIN");
        const double min_share = env_min != nullptr ? atof(env_min) : 0.75;
        const int64_t t0 = ggml_time_us();
        const size_t bytes0 = stats_seed.bytes;
        int32_t n_layers = 0;
        for (group & g : groups) {
            if (g.n_slots == 0 || g.lru.n_filled > 0 || g.dev_newer || g.layers.empty()) {
                continue;
            }
            // the banks of the borrowed layers exist only in the graphs of the small ubatches
            if (is_borrowed(layers[g.layers[0]].ig)) {
                continue;
            }
            const double share = (double) g.n_slots/((double) g.layers.size()*g.ref[0]->ne[2]);
            if (share < min_share) {
                LLAMA_LOG_INFO("%s: the MoE cache holds %.0f%% of the experts of %d layers, below %.0f%%: not filled at load\n",
                    __func__, 100.0*share, (int32_t) g.layers.size(), 100.0*min_share);
                continue;
            }
            ggml_backend_t backend = devices[g.id].backend;
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                if (l.phys_il != il || l.experts.empty()) {
                    continue;
                }
                const int64_t n_expert = l.experts[0]->ne[2];
                const std::vector<int32_t> counts(n_expert, 1);
                const std::vector<bool>    staged(n_expert, true);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    GGML_ASSERT(g.banks[ip]->nb[2] == l.experts[ip]->nb[2]);
                    seed(backend, l.experts[ip], l.experts[ip], counts, staged);
                }
                n_layers++;
            }
            seed_end(g);
            ggml_backend_synchronize(backend);
        }
        if (n_layers > 0) {
            LLAMA_LOG_INFO("%s: filled the MoE cache for %d layers with %.2f MiB of experts in %.2f s (LLAMA_MOE_CACHE_WARM=0 disables)\n",
                __func__, n_layers, (stats_seed.bytes - bytes0)/1024.0/1024.0, (ggml_time_us() - t0)/1e6);
        }
    }

    // see llama_moe_cache::hold_host_locks
    struct host_locks {
        moe_cache_pins pins;
        std::vector<std::pair<host_unmap_t, void *>> mapped;

        ~host_locks() {
            for (const auto & [unmap, buf] : mapped) {
                unmap(buf);
                llama_moe_cache_locked_files::get().remove(buf);
                llama_moe_cache_locked_files::plain().remove(buf);
            }
        }
    };

    std::shared_ptr<void> hold_host_locks() const {
        auto res = std::make_shared<host_locks>();
        res->pins.share(pins);
        std::set<std::pair<ggml_backend_dev_t, ggml_backend_buffer_t>> seen;
        for (const group & g : groups) {
            if (no_alloc || g.n_slots == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(devices[g.id].backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto host_map   = (host_map_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_map");
            auto host_unmap = (host_unmap_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_unmap");
            if (host_map == nullptr || host_unmap == nullptr) {
                continue;
            }
            for (int32_t il : g.layers) {
                if (layers[il].host_dev.empty()) {
                    continue; // not mapped by init_device_lookup
                }
                for (const ggml_tensor * t : layers[il].experts) {
                    if (!seen.insert({ dev, t->buffer }).second) {
                        continue;
                    }
                    void * base = ggml_backend_buffer_get_base(t->buffer);
                    bool registered = false;
                    host_map(dev, base, ggml_backend_buffer_get_size(t->buffer), &registered);
                    if (registered) {
                        res->mapped.emplace_back(host_unmap, base);
                        llama_moe_cache_locked_files::of(t->buffer).add(base, ggml_backend_buffer_get_size(t->buffer));
                    }
                }
            }
        }
        return res;
    }

    // LLAMA_KV_LEND_CARRY: see llama_moe_cache::carry_export
    llama_moe_cache_carry carry_export() {
        llama_moe_cache_carry res;
        if (no_alloc) {
            return res;
        }
        for (group & g : groups) {
            auto & cg = res.groups.emplace_back();
            cg.layers = g.layers;
            if (g.n_slots == 0) {
                continue;
            }
            // the host must hold the newest state: a layer being seeded is committed, the lookups of the device read back
            seed_end(g);
            if (g.dev_newer) {
                download_lookup(g);
            }
            download(g);
            const moe_cache_lru & lru = g.lru;
            cg.n_expert = lru.n_expert;
            cg.crf      = lru.crf;
            cg.last_use = lru.last_use;
            cg.clock    = lru.clock;
            // the order of victim(): the greatest age/2^class goes first, so the least goes last
            std::vector<std::pair<double, int32_t>> order;
            for (int32_t s = 0; s < lru.n_slots; ++s) {
                const int32_t key = lru.key_of[s];
                if (key < 0) {
                    continue;
                }
                const int64_t age = lru.clock[lru.key_layer(key)] - lru.last_use[key];
                order.emplace_back(std::ldexp((double) age, -lru.list_of[s]), s);
            }
            std::sort(order.begin(), order.end());
            for (const auto & [score, s] : order) {
                cg.keys.emplace_back(lru.key_of[s], lru.list_of[s]);
            }
        }
        return res;
    }

    // LLAMA_KV_LEND_CARRY: see llama_moe_cache::carry_import
    size_t carry_import(const llama_moe_cache_carry & carry, size_t & n_carried, size_t & n_dropped) {
        n_carried = 0;
        n_dropped = carry.n_keys();
        // with direct I/O the host experts are read from the files, not from memory
        if (no_alloc || reader) {
            return 0;
        }
        static const bool verify = [] {
            const char * e = getenv("LLAMA_KV_LEND_CARRY_VERIFY");
            return e != nullptr && atoi(e) != 0;
        }();
        size_t bytes = 0;
        std::vector<std::pair<int32_t, int32_t>> placed; // (group, slot), for the check
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            moe_cache_lru & lru = g.lru;
            if (g.n_slots == 0 || lru.n_filled > 0) {
                continue;
            }
            // the old groups that share a layer with this group: the layers moved to the compute buffer can differ between the two caches,
            // the experts of a layer that this group does not hold are left out below
            std::vector<const llama_moe_cache_carry::group *> src;
            for (const auto & cg : carry.groups) {
                if (!cg.keys.empty() && !cg.layers.empty() && cg.n_expert == lru.n_expert && cg.crf.size() == lru.crf.size() &&
                        cg.last_use.size() == lru.last_use.size() && cg.clock.size() == lru.clock.size() &&
                        std::any_of(cg.layers.begin(), cg.layers.end(), [&](int32_t il) {
                            return std::find(g.layers.begin(), g.layers.end(), il) != g.layers.end();
                        })) {
                    src.push_back(&cg);
                }
            }
            if (src.empty()) {
                continue;
            }
            // one order over the old groups: the one victim() would evict last first
            std::vector<std::pair<double, std::pair<int32_t, int8_t>>> merged;
            for (const auto * cg : src) {
                for (const auto & [key, cls] : cg->keys) {
                    const int64_t age = cg->clock[lru.key_layer(key)] - cg->last_use[key];
                    merged.push_back({ std::ldexp((double) age, -cls), { key, cls } });
                }
            }
            std::stable_sort(merged.begin(), merged.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
            // the experts the new slots hold: the first of the old order that a layer of this group owns
            std::vector<std::pair<int32_t, int8_t>> keep;
            for (const auto & [score, kc] : merged) {
                const auto & [key, cls] = kc;
                if ((int32_t) keep.size() >= g.n_slots) {
                    break;
                }
                const int32_t il = lru.key_layer(key);
                if (il < 0 || (size_t) il >= layers.size() || layers[il].ig != (int32_t) ig || layers[il].phys_il != il ||
                        lru.slot_map[il] == nullptr || layers[il].experts.size() != g.banks.size() || cls < 0 || cls >= moe_cache_lru::n_class) {
                    continue;
                }
                keep.emplace_back(key, cls);
            }
            if (keep.empty()) {
                continue;
            }
            const int32_t n_exp = lru.n_expert;
            for (const auto * cg : src) {
                for (int32_t il : cg->layers) {
                    std::copy_n(cg->crf.begin()      + (size_t) il*n_exp, n_exp, lru.crf.begin()      + (size_t) il*n_exp);
                    std::copy_n(cg->last_use.begin() + (size_t) il*n_exp, n_exp, lru.last_use.begin() + (size_t) il*n_exp);
                    lru.clock[il] = cg->clock[il];
                }
            }
            // slots in key order, so a run of experts of a layer goes up as one copy per bank; the LRU lists are linked below
            std::sort(keep.begin(), keep.end());
            ggml_backend_t backend = devices[g.id].backend;
            for (size_t i = 0; i < keep.size(); ) {
                const int32_t il = lru.key_layer(keep[i].first);
                const int32_t e0 = lru.key_expert(keep[i].first);
                size_t n = 1;
                while (i + n < keep.size() && keep[i + n].first == keep[i].first + (int32_t) n && lru.key_layer(keep[i + n].first) == il) {
                    n++;
                }
                const int32_t s0 = (int32_t) i;
                const layer & ly = layers[il];
                for (size_t ip = 0; ip < ly.experts.size(); ++ip) {
                    const ggml_tensor * wt   = ly.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    const size_t es = wt->nb[2];
                    GGML_ASSERT(bank->nb[2] == es);
                    ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) wt->data + (size_t) e0*es, (size_t) s0*es, n*es);
                    bytes += n*es;
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows*sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank, ly.scales[ip][k].data() + (size_t) e0*rows, (size_t) s0*scale_size, n*scale_size);
                        }
                    }
                }
                for (size_t j = 0; j < n; ++j) {
                    const int32_t s = s0 + (int32_t) j;
                    lru.slot_map[il][e0 + (int32_t) j] = s;
                    lru.key_of[s] = keep[i + j].first;
                    lru.n_filled++;
                    if (verify) {
                        placed.emplace_back((int32_t) ig, s);
                    }
                }
                i += n;
            }
            // each class list ends with its most recently used slot, as after use()
            std::vector<int32_t> by_use(keep.size());
            for (size_t i = 0; i < keep.size(); ++i) {
                by_use[i] = (int32_t) i;
            }
            std::stable_sort(by_use.begin(), by_use.end(), [&](int32_t a, int32_t b) {
                return lru.last_use[keep[a].first] < lru.last_use[keep[b].first];
            });
            for (int32_t s : by_use) {
                lru.move(s, keep[s].second);
            }
            n_carried += keep.size();
            g.gen++;
            g.dev.host_newer = true; // the lookups of the device read the carried state
        }
        n_dropped -= n_carried;
        for (const device & d : devices) {
            ggml_backend_synchronize(d.backend);
        }
        if (verify) {
            // every carried slot of every bank holds the bytes of its host expert
            size_t n_bad = 0;
            std::vector<uint8_t> buf;
            for (const auto & [ig, s] : placed) {
                const group & g = groups[ig];
                const int32_t key = g.lru.key_of[s];
                const layer & ly = layers[g.lru.key_layer(key)];
                const int32_t e = g.lru.key_expert(key);
                for (size_t ip = 0; ip < ly.experts.size(); ++ip) {
                    const size_t es = ly.experts[ip]->nb[2];
                    buf.resize(es);
                    ggml_backend_tensor_get(g.banks[ip], buf.data(), (size_t) s*es, es);
                    n_bad += memcmp(buf.data(), (const uint8_t *) ly.experts[ip]->data + (size_t) e*es, es) != 0;
                }
            }
            LLAMA_LOG_INFO("llama_moe_cache: carry check: %zu experts, %zu bank copies differ from the host experts\n", placed.size(), n_bad);
        }
        return bytes;
    }

    // call only after the seeding ubatch has completed on the devices
    void seed_verify() {
        if (seed_committed.empty()) {
            return;
        }
        std::vector<uint8_t> buf;
        size_t n_bad     = 0;
        size_t n_checked = 0;
        for (const auto & r : seed_committed) {
            const binding * pb = find_binding_any(r.w);
            if (pb == nullptr) {
                continue;
            }
            const binding & b = *pb;
            const group   & g = groups[layers[b.il].ig];
            if (g.dev_newer || g.dev.dev_newer || g.lru.key_of[r.slot] != g.lru.make_key(b.il, r.expert)) {
                continue;
            }
            n_checked++;
            const size_t size = r.w->nb[2];
            GGML_ASSERT(r.bank->nb[2] == size && r.w->data != nullptr);
            buf.resize(size);
            ggml_backend_tensor_get(r.bank, buf.data(), (size_t) r.slot*r.bank->nb[2], size);
            if (memcmp(buf.data(), (const uint8_t *) r.w->data + (size_t) r.expert*size, size) != 0) {
                n_bad++;
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: seed check: %zu expert copies verified, %zu mismatches, %zu evicted since\n",
            n_checked, n_bad, seed_committed.size() - n_checked);
        seed_checked    += n_checked;
        seed_mismatches += n_bad;
        seed_committed.clear();
    }

    void set_seed_counts(const ggml_tensor * w, const std::vector<int32_t> & counts) {
        const binding * pb = find_binding_any(w);
        if (pb == nullptr) {
            return;
        }
        seed_counts.resize(layers.size());
        seed_counts[pb->il] = counts;
        if (!lend.empty()) {
            lend_counts.resize(layers.size());
            lend_counts[pb->il] = counts;
        }
    }

    const std::vector<int32_t> * get_seed_counts(const ggml_tensor * w) const {
        const binding * pb = find_binding_any(w);
        if (pb == nullptr || (size_t) pb->il >= seed_counts.size()) {
            return nullptr;
        }
        const auto & c = seed_counts[pb->il];
        return (int64_t) c.size() == w->ne[2] ? &c : nullptr;
    }

    void clear_seed_counts() {
        seed_counts.clear();
    }

    bool has_seed_counts() const {
        return std::any_of(seed_counts.begin(), seed_counts.end(), [](const std::vector<int32_t> & c) { return !c.empty(); });
    }

    // experts not in host memory are read into a staging buffer, the upload is synchronous so that the buffer can be reused
    // in chunks, so that the buffer stays small (on wasm32 the heap does not shrink)
    void read_upload(const ggml_tensor * w, size_t w_offs, ggml_tensor * dst, size_t offs, size_t size) {
        static constexpr size_t chunk = 4ull*1024*1024;
        staging.resize(std::min(size, chunk));
        for (size_t done = 0; done < size; done += chunk) {
            const size_t n = std::min(size - done, chunk);
            ggml_backend_tensor_get(w, staging.data(), w_offs + done, n);
            ggml_backend_tensor_set(dst, staging.data(), offs + done, n);
        }
    }

    // the devices that cache host experts, if their compute buffer has no size limit
    // with a limit, all chunks are reallocated when one grows, and some backends give all buffers the same address, so borrow_prepare would not see that the banks are lost
    std::vector<ggml_backend_t> borrow_backends() const {
        std::vector<ggml_backend_t> res;
        borrow_was_asked = true;
        for (size_t id = 0; id < devices.size(); ++id) {
            if (std::none_of(groups.begin(), groups.end(), [&](const group & g) { return g.id == (int32_t) id && g.host && g.n_slots > 0; })) {
                continue;
            }
            if (ggml_backend_buft_get_max_size(devices[id].buft) != SIZE_MAX) {
                LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: it has a size limit\n", __func__, ggml_backend_buft_name(devices[id].buft));
                continue;
            }
            res.push_back(devices[id].backend);
        }
        return res;
    }

    // zero and unfilled slots keep a unit input scale: activations are divided by it
    static void set_unit_input_scales(const group & g) {
        for (const auto & banks : g.scale_banks) {
            if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
            }
        }
    }

    // point the slot maps of layers ils to the empty slot of group g, and clear their CPU maps
    void reset_layers(group & g, const std::vector<int32_t> & ils) {
        for (int32_t il : ils) {
            layer & l = layers[il];
            int32_t * slots = (int32_t *) l.slot_map->data;
            std::fill(slots, slots + l.slot_map->ne[1], g.lru.empty);
            g.lru.slot_map[il] = slots;
            if (l.cpu_map != nullptr) {
                int32_t * cpu_map = (int32_t *) l.cpu_map->data;
                for (int32_t e : l.cpu_experts) {
                    cpu_map[e] = -1;
                }
            }
            l.cpu_experts.clear();
            l.cpu_acc = 0;
        }
    }

    // empty the slots of group g
    void reset_group(group & g) {
        g.lru.reset_slots(g.n_slots);
        reset_layers(g, g.layers);
    }

    // move the last layers of the largest group of device id to a new group in size bytes of its compute buffer
    // as many layers move as keep the share of cached experts of both groups about the same
    // plan_only: only the size of the experts that would move is set
    void borrow_create(int32_t id, size_t size, bool plan_only) {
        const char * name = ggml_backend_buft_name(devices[id].buft);
        // layers that share their experts (inkling2_loop, metis16) cannot be split
        auto shared = [&](const group & g) {
            return std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t il) {
                return std::any_of(layers[il].experts.begin(), layers[il].experts.end(), [&](const ggml_tensor * w) { return find_binding(w, il)->il != il; });
            });
        };
        // experts outside host memory need the regular cache for every ubatch
        int32_t igs = -1;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.id == id && g.host && g.n_slots > 0 && g.layers.size() > 1 && !shared(g) && (igs < 0 || g.host_bytes > groups[igs].host_bytes)) {
                igs = (int32_t) ig;
            }
        }
        if (igs < 0) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no group of the cache can be split\n", __func__, name);
            return;
        }
        group & gs = groups[igs];

        // the main graph does not use the nextn layers
        const int32_t n_layers = (int32_t) std::count_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) { return il < n_layer_main; });
        const int32_t n_expert = (int32_t) gs.ref[0]->ne[2];

        // slot_bytes leaves out the alignment and padding of the banks, the sizing margin covers them
        size_t slot_bytes = 0;
        for (size_t ip = 0; ip < gs.ref.size(); ++ip) {
            slot_bytes += gs.ref[ip]->nb[2] + (gs.scale_rows[ip][0] + gs.scale_rows[ip][1])*sizeof(float);
        }
        const int32_t n_keep = (gs.n_slots + n_expert - 1)/n_expert; // enough layers for the slots of the source
        if (n_layers - n_keep < 1) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no layer to move (%d slots for %d layers)\n", __func__, name, gs.n_slots, n_layers);
            return;
        }
        const int32_t n_fit  = (int32_t) std::clamp<int64_t>((int64_t) (size/slot_bytes) - n_zero - 1, 0, (int64_t) n_layers*n_expert);
        int32_t n_move = std::min<int32_t>(n_layers - n_keep, (int32_t) std::lround((double) n_layers*n_fit/(gs.n_slots + n_fit)));

        // the large ubatches run the final layer only for their outputs, so the last layers cost them the least
        std::vector<int32_t> order;
        for (auto it = gs.layers.rbegin(); it != gs.layers.rend(); ++it) {
            if (*it < n_layer_main) {
                order.push_back(*it);
            }
        }
        // the large ubatches upload every used expert of a moved layer at each visit, so the layers with the fewest visits move first
        static const int by_visits = [] {
            const char * env = getenv("LLAMA_MOE_BORROW_VISITS");
            return env != nullptr ? atoi(env) : 0;
        }();
        if (by_visits > 0) {
            std::vector<int32_t> n_visits(layers.size(), 0);
            for (const layer & l : layers) {
                if (l.phys_il >= 0) {
                    n_visits[l.phys_il]++;
                }
            }
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return n_visits[a] < n_visits[b]; });
            if (by_visits > 1) {
                n_move = std::min<int32_t>(n_move, (int32_t) std::count_if(order.begin(), order.end(), [&](int32_t il) { return n_visits[il] == n_visits[order[0]]; }));
            }
        }
        // with fewer slots, the small ubatches that the source serves would run the moved layers from the host experts
        const int32_t n_min  = (int32_t) std::max<int64_t>(n_expert_used, std::min<int64_t>({ (int64_t) borrow_n_tokens*n_expert_used, n_expert, gs.n_slots }));
        if (n_fit < n_min || n_move < 1) {
            // n_move >= 1 needs n_fit >= n_slots/(2*n_layers - 1)
            const int64_t n_need = std::max<int64_t>(n_min, ((int64_t) gs.n_slots + 2*n_layers - 2)/(2*n_layers - 1));
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: %.2f MiB are free during generation and one layer needs %.2f MiB\n", __func__, name,
                    size/1024.0/1024.0, (n_need + n_zero + 1)*slot_bytes/1024.0/1024.0);
            return;
        }
        const int32_t n_slots = std::min(n_fit, n_move*n_expert);
        devices[id].borrow.n_bytes = n_slots*slot_bytes;
        if (plan_only) {
            return;
        }

        group gb;
        gb.id         = id;
        gb.ref        = gs.ref;
        gb.scale_rows = gs.scale_rows;
        gb.n_slots    = n_slots;
        order.resize(std::min<size_t>(order.size(), (size_t) n_move));
        std::sort(order.begin(), order.end());
        gb.layers = std::move(order);
        if (by_visits > 0) {
            std::string names;
            for (int32_t il : gb.layers) {
                names += (names.empty() ? "" : ", ") + std::to_string(il);
            }
            LLAMA_LOG_INFO("%s: %s: moving the layers with the fewest visits (LLAMA_MOE_BORROW_VISITS=%d): %s\n", __func__, name, by_visits, names.c_str());
        }
        gs.layers.erase(std::remove_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) {
            return std::find(gb.layers.begin(), gb.layers.end(), il) != gb.layers.end();
        }), gs.layers.end());
        // nothing of the moved layers stays cached, else an eviction in the source could write the slot map of a moved layer (see plan)
        // (the source holds experts only after a resize, which left the newest state on the host)
        GGML_ASSERT((gs.lru.n_filled == 0 || resize_on) && !gs.dev.dev_newer && !gs.dev_newer);
        for (int32_t s = 0; gs.lru.n_filled > 0 && s < gs.n_slots; ++s) {
            const int32_t key = gs.lru.key_of[s];
            if (key >= 0 && std::find(gb.layers.begin(), gb.layers.end(), gs.lru.key_layer(key)) != gb.layers.end()) {
                gs.lru.key_of[s] = -1;
                gs.lru.n_filled--;
                gs.lru.unlink(s);
                gs.lru.link_head(s, 0);
                gs.gen++;
                gs.dev.host_newer = true;
            }
        }
        gb.lru.init(layers.size(), n_expert, gb.n_slots);

        const int32_t ib = (int32_t) groups.size();
        groups.push_back(std::move(gb));
        // the moved layers keep their bindings, get_experts gives them the banks of each graph
        for (int32_t il : groups[ib].layers) {
            layers[il].ig = ib;
        }
        // looped layers follow the layer that owns their experts
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig == ib) {
                layers[il].ig = ib;
            }
        }
        reset_layers(groups[ib], groups[ib].layers);
        devices[id].borrow.ig = ib;
        LLAMA_LOG_INFO("%s: %s: moved %zu layers (%s) to the compute buffer, %d slots, for ubatches of up to %u tokens\n", __func__,
            name, groups[ib].layers.size(), ggml_type_name(groups[ib].ref.back()->type), groups[ib].n_slots, borrow_n_tokens);
        // like the source, the moved layers are looked up within the graph, with their own state on the device
        // the device memory estimate (-fit) does not borrow, so without room for that state they are looked up on the host
        if (groups[igs].dev.ok) {
            try {
                init_dev(ib, false);
            } catch (const std::exception & e) {
                LLAMA_LOG_WARN("%s: %s: %s, the moved layers are looked up on the host\n", __func__, name, e.what());
                groups[ib].dev = {};
            }
        }
    }

    // once per context, before any graph is computed: the context does not create its scheduler again (see llama_context::sched_new)
    void borrow(ggml_backend_t backend, size_t size, bool plan_only) {
        const auto it = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it == devices.end()) {
            return;
        }
        const int32_t id = (int32_t) (it - devices.begin());
        GGML_ASSERT(devices[id].borrow.ig < 0);
        borrow_create(id, size, plan_only);
    }

    size_t borrow_size(ggml_backend_dev_t dev) const {
        size_t res = 0;
        for (const device & d : devices) {
            if (dev == nullptr || ggml_backend_get_device(d.backend) == dev) {
                res += d.borrow.n_bytes;
            }
        }
        return res;
    }

    bool borrow_active() const {
        return std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.borrow.ig >= 0; });
    }

    // the banks are the first leafs of the graphs of small ubatches, so the graph allocator puts them at the start of the compute buffer
    // as outputs they are not overwritten within a graph, so they keep the experts from one small graph to the next
    void build_borrow(const llm_graph_context & g, bool decoder) {
        borrow_build = nullptr;
        if (!borrow_active()) {
            return;
        }
        auto inp = std::make_unique<borrow_input>(this);
        const bool small = decoder && !g.cparams.training && g.ubatch.n_tokens > 0 && g.ubatch.n_tokens <= borrow_n_tokens;
        for (size_t id = 0; id < devices.size() && small; ++id) {
            const int32_t ig = devices[id].borrow.ig;
            if (ig < 0) {
                continue;
            }
            const group & gb = groups[ig];
            ggml_backend_t backend = devices[id].backend;
            auto add = [&](ggml_tensor * t) {
                ggml_set_output(t);
                ggml_backend_sched_set_tensor_backend(g.sched, t, backend);
                ggml_build_forward_expand(g.gf, t);
                return t;
            };
            const int64_t n_total = gb.n_slots + n_zero + 1;
            for (size_t ip = 0; ip < gb.ref.size(); ++ip) {
                const ggml_tensor * t = gb.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(g.ctx0, t->type, t->ne[0], t->ne[1], n_total);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%d.%s", ig, t->name);
                inp->devs[id].banks.push_back(add(bank));
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const int64_t rows = gb.scale_rows[ip][k];
                    if (rows > 0) {
                        scale_banks[k] = rows == 1 ? ggml_new_tensor_1d(g.ctx0, GGML_TYPE_F32, n_total) : ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, rows, n_total);
                        ggml_format_name(scale_banks[k], "moe_cache.%d.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        add(scale_banks[k]);
                    }
                }
                inp->devs[id].scale_banks.push_back(scale_banks);
            }
        }
        borrow_build = static_cast<const borrow_input *>(g.res->add_input(std::move(inp)));
    }

    // before each compute: a graph without the banks of a device overwrites them, a graph with them may have to fill them again
    void borrow_prepare(const borrow_input & inp) {
        borrow_build = nullptr;
        for (size_t id = 0; id < devices.size(); ++id) {
            borrowed & b = devices[id].borrow;
            if (b.ig < 0) {
                continue;
            }
            const auto & db = inp.devs[id];
            if (db.banks.empty()) {
                b.buf = nullptr;
                continue;
            }
            group & g = groups[b.ig];
            const ggml_tensor * first = db.banks[0];
            GGML_ASSERT(first->buffer != nullptr && first->data != nullptr && first->ne[2] == g.n_slots + n_zero + 1);

            // copy() uploads the misses to the banks of this graph
            g.banks       = db.banks;
            g.scale_banks = db.scale_banks;
            if (first->buffer == b.buf && first->data == b.data && ggml_backend_buffer_get_size(first->buffer) == b.buf_size) {
                continue;
            }
            // no large graph ran since the last small one, yet the banks moved or the buffer was reallocated
            const bool moved = b.buf != nullptr;

            // the previous graph may still be writing there
            ggml_backend_synchronize(devices[id].backend);

            // the zero slots must read zero, and CUDA MMQ reads past the end of an expert
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                ggml_backend_tensor_memset(g.banks[ip], 0, 0, ggml_nbytes(g.banks[ip]));
                for (ggml_tensor * scale_bank : g.scale_banks[ip]) {
                    if (scale_bank != nullptr) {
                        ggml_backend_tensor_memset(scale_bank, 0, 0, ggml_nbytes(scale_bank));
                    }
                }
            }
            set_unit_input_scales(g);
            // the use statistics of the experts stay (see reset_slots), so get those of the device first
            download(g);
            reset_group(g);
            // the next lookup within the graph uploads the empty slots (see upload)
            g.dev.host_newer = true;

            b.buf      = first->buffer;
            b.data     = first->data;
            b.buf_size = ggml_backend_buffer_get_size(first->buffer);
            devices[id].n_fill++;

            const size_t offset = (const char *) first->data - (const char *) ggml_backend_buffer_get_base(first->buffer);
            LLAMA_LOG_DEBUG("%s: %s: filling the banks of %zu layers at offset %zu\n", __func__, ggml_backend_buft_name(devices[id].buft), g.layers.size(), offset);
            if (moved && !borrow_warned) {
                LLAMA_LOG_WARN("%s: %s: the MoE cache banks moved in the compute buffer between small ubatches (now at offset %zu), they may be filled again at every step\n",
                    __func__, ggml_backend_buft_name(devices[id].buft), offset);
                borrow_warned = true;
            }
        }
    }

    // host-side only, with the upload paths of copy(), recording the LRU directly
    size_t warmup_group(int32_t ig) {
        group & g = groups[ig];
        const int32_t id = g.id;
        ggml_backend_t backend = devices[id].backend;
        const int32_t n_expert = g.ref[0]->ne[2];
        size_t group_bytes = 0;
        int32_t slot = 0;
        for (int32_t il : g.layers) {
            if (slot >= g.n_slots) {
                break;
            }
            layer & l = layers[il];
            const int32_t count = std::min<int32_t>(n_expert, g.n_slots - slot);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                const bool use_reader = reader && !pins.has(w);
                if (!g.host) {
                    read_upload(w, 0, bank, (size_t) slot*expert_size, (size_t) count*expert_size);
                } else if (use_reader) {
                    uploads.push_back({ bank, (size_t) slot*expert_size, (const uint8_t *) w->data, (size_t) count*expert_size });
                    reader->upload(backend, uploads);
                    uploads.clear();
                } else {
                    ggml_backend_tensor_set_async(backend, bank, w->data, (size_t) slot*expert_size, (size_t) count*expert_size);
                }
                group_bytes += (size_t) count*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data(), (size_t) slot*scale_size, (size_t) count*scale_size);
                        group_bytes += (size_t) count*scale_size;
                    }
                }
            }
            // one use per expert: crf = 1, class 0, without advancing the clocks
            for (int32_t e = 0; e < count; ++e) {
                const int32_t s = slot + e;
                const int32_t key = g.lru.make_key(il, e);
                g.lru.use(il, key);
                g.lru.key_of[s] = key;
                g.lru.slot_map[il][e] = s;
                g.lru.move(s, g.lru.class_of(key));
                g.lru.n_filled++;
            }
            slot += count;
        }
        ggml_backend_synchronize(backend);
        g.dev.host_newer = true;
        return group_bytes;
    }

    void warmup() {
        if (warmup_done) {
            return;
        }
        warmup_done = true;
        // off unless LLAMA_MOE_CACHE_WARMUP is set to a non-zero value: warm() fills the cache where --fit found that it pays
        // (LLAMA_MOE_CACHE_WARM), and a cache that is made again after the reserve would be filled twice
        const char * env_warmup = getenv("LLAMA_MOE_CACHE_WARMUP");
        if (env_warmup == nullptr || atoi(env_warmup) == 0) {
            return;
        }
        if (groups.empty()) {
            return;
        }
        const int64_t t_all = ggml_time_us();
        size_t total_bytes = 0;
        int32_t n_slots_total = 0;
        int32_t n_slots_populated = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: no slots\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
                continue;
            }
            n_slots_total += g.n_slots;
            if (is_borrowed((int32_t) ig)) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: borrowed, its banks exist only in small-ubatch graphs\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
                continue;
            }
            if (g.lru.n_filled > 0) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: already filled (%d/%d slots)\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft), g.lru.n_filled, g.n_slots);
                continue;
            }
            total_bytes += warmup_group((int32_t) ig);
            n_slots_populated += g.lru.n_filled;
        }
        if (n_slots_total > 0) {
            LLAMA_LOG_INFO("%s: populated %d/%d MoE cache slots, %.2f GiB in %.2f s\n",
                __func__, n_slots_populated, n_slots_total, total_bytes/1024.0/1024.0/1024.0, (ggml_time_us() - t_all)/1000000.0);
        }
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (lend_n > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: prompt loans: %lld, returns %lld, at most %.2f MiB lent, %.2f MiB of experts restored, %.2f ms host\n",
                (long long) lend_n, (long long) lend_n_return, lend_bytes_max/1048576.0, lend_restored/1048576.0, lend_t_us/1000.0);
        }
        if (device_lookup && !no_alloc) {
            stats st;
            for (const group & g : groups) {
                if (!g.dev_lookup || g.n_slots == 0 || g.state == nullptr) {
                    continue;
                }
                uint64_t cnt[2] = { 0, 0 };
                ggml_backend_tensor_get(g.state, cnt, 2*sizeof(int32_t), sizeof(cnt));
                st.hits   += cnt[0];
                st.misses += cnt[1];
                st.bytes  += cnt[1]*g.expert_bytes;
            }
            log("device lookups (ubatch <= 32)", st);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (stats_upload.misses > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts uploaded, %.2f MiB\n", stats_upload.misses, stats_upload.bytes/1024.0/1024.0);
        }
        if (n_large_ubatches > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu ubatches, copies per ubatch: %.1f from the cache, %.1f uploads, in %.1f batched calls\n",
                n_large_ubatches, (double) stats_copy.calls/n_large_ubatches, (double) stats_upload.calls/n_large_ubatches, (double) n_batches/n_large_ubatches);
            LLAMA_LOG_INFO("llama_moe_cache: large batches: per ubatch: %.1f MiB from the cache, %.1f MiB uploaded\n",
                stats_copy.bytes/1048576.0/n_large_ubatches, stats_upload.bytes/1048576.0/n_large_ubatches);
        }
        if (stats_seed.misses > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts admitted to the cache, %.2f MiB\n", stats_seed.misses, stats_seed.bytes/1024.0/1024.0);
        }
        if (seed_unstaged > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu expert tensor seeds skipped (planned expert not staged)\n", seed_unstaged);
        }
        if (seed_check) {
            LLAMA_LOG_INFO("llama_moe_cache: seed check total: %zu expert copies verified, %zu mismatches\n", seed_checked, seed_mismatches);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
        for (const device & d : devices) {
            if (d.borrow.ig >= 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %s compute buffer: %zu layers, %d slots, filled %lld times\n", ggml_backend_buft_name(d.buft),
                    groups[d.borrow.ig].layers.size(), groups[d.borrow.ig].n_slots, (long long) d.n_fill);
            }
        }
        if (early.stat_lookups > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: early-resident: %zu lookups (%zu async-ids, %zu zero-miss skipped, %zu up+down DMA, %zu down DMA, %zu serial)\n",
                early.stat_lookups, early.stat_async_ids, early.stat_zero_skip,
                early.stat_dma_up_down, early.stat_dma_down, early.stat_serial);
        }
        if (early.stat_scope_declined > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: early-resident: %zu layer lookups built on the stock single pass by the safe scope (DSpark/DFlash target or looped multi-token ubatch)\n",
                early.stat_scope_declined);
        }
        if (early.stat_verify > 0) {
            LLAMA_LOG_WARN("llama_moe_cache: early-resident verify: %zu lookups, host shadow mismatches %zu (%zu selected), device map mismatches %zu (%zu selected)\n",
                early.stat_verify, early.stat_verify_shadow, early.stat_verify_shadow_sel, early.stat_verify_dev, early.stat_verify_dev_sel);
        }
    }

    // the weight that an expert tensor reads: a looped layer may hold its own view of the weight of an earlier layer
    static const ggml_tensor * early_weight_root(const ggml_tensor * t) {
        while (t->view_src != nullptr && t->view_offs == 0) {
            t = t->view_src;
        }
        return t;
    }

    void init_early_resident(ggml_backend_buffer_type_t buft_host_fallback) {
        auto make_ctx = [](size_t n_t) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_t * ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            return ggml_context_ptr(ggml_init(params));
        };

        device & d = devices[0];
        size_t n_early_owners = 0;
        size_t n_early_visits = 0;
        size_t dev_map_bytes  = 0;
        size_t scale_bytes    = 0;
        int64_t max_exp       = 0;

        // the layers that read each expert weight: more than one for looped layers, also if the cache does not share their slots
        std::unordered_map<const ggml_tensor *, int32_t> n_readers;
        for (const layer & l : layers) {
            if (l.ig >= 0 && !l.experts.empty()) {
                n_readers[early_weight_root(l.experts[0])]++;
            }
        }

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0 || !g.host || g.dev.ok || g.dev_lookup) {
                continue;
            }
            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_layer  = (int64_t) layers.size();
            g.early.ctx = make_ctx(1 + layers.size());
            if (!g.early.ctx) {
                continue;
            }
            g.early.dev_map = ggml_new_tensor_2d(g.early.ctx.get(), GGML_TYPE_I32, n_expert, n_layer);
            ggml_format_name(g.early.dev_map, "moe_cache.%zu.early_map", ig);

            {
                ggml_context_ptr probe_ctx = make_ctx(3);
                if (!probe_ctx) {
                    g.early = {};
                    continue;
                }
                ggml_tensor * pv  = ggml_view_2d(probe_ctx.get(), g.early.dev_map, 1, n_expert, sizeof(int32_t), 0);
                ggml_tensor * pid = ggml_new_tensor_1d(probe_ctx.get(), GGML_TYPE_I32, n_expert_used);
                ggml_tensor * pgr = ggml_get_rows(probe_ctx.get(), pv, pid);
                if (!ggml_backend_supports_op(d.backend, pgr)) {
                    g.early = {};
                    continue;
                }
            }

            for (size_t il = 0; il < layers.size(); ++il) {
                if (layers[il].ig != (int32_t) ig) {
                    continue;
                }
                const int32_t pil = layers[il].phys_il >= 0 ? layers[il].phys_il : (int32_t) il;
                if (pil != (int32_t) il) {
                    g.early.looped = true;
                }
                if (layers[pil].dev_slot_map == nullptr) {
                    layers[pil].dev_slot_map = ggml_view_2d(g.early.ctx.get(), g.early.dev_map, 1, n_expert, sizeof(int32_t),
                        (size_t) pil * (size_t) n_expert * sizeof(int32_t));
                    ggml_format_name(layers[pil].dev_slot_map, "moe_cache.dev_slot_map-%d", pil);
                }
                layers[il].dev_slot_map = layers[pil].dev_slot_map;
                n_early_visits++;
            }

            g.early.buf = llama_memory_bufs::alloc_buf(g.early.ctx.get(), d.buft, no_alloc, "MoE cache resident map");
            if (!no_alloc && !g.early.buf) {
                for (size_t il = 0; il < layers.size(); ++il) {
                    if (layers[il].ig == (int32_t) ig) {
                        layers[il].dev_slot_map = nullptr;
                    }
                }
                g.early = {};
                continue;
            }
            if (no_alloc) {
                const size_t sz = ggml_backend_alloc_ctx_tensors_from_buft_size(g.early.ctx.get(), d.buft);
                d.buf_size    += sz;
                dev_map_bytes += sz;
            } else {
                ggml_backend_buffer_clear(g.early.buf.get(), 0xff);
                const size_t sz = ggml_backend_buffer_get_size(g.early.buf.get());
                d.buf_size    += sz;
                dev_map_bytes += sz;
                g.early.shadow.assign((size_t) n_expert * (size_t) n_layer, -1);
                g.early.sync_gen = g.gen;
            }
            ggml_backend_buffer_set_usage(g.early.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            g.early.ok = true;
            for (int32_t il : g.layers) {
                if (n_readers[early_weight_root(layers[il].experts[0])] > 1) {
                    g.early.looped = true;
                }
            }
            n_early_owners += g.layers.size();
            max_exp = std::max(max_exp, n_expert);
            for (int32_t il : g.layers) {
                for (size_t ip = 0; ip < layers[il].scales.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        scale_bytes += GGML_PAD(layers[il].scales[ip][k].size() * sizeof(float), 64);
                    }
                }
            }
        }

        if (n_early_owners == 0) {
            return;
        }

        ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
        ggml_backend_buffer_type_t pin_buft = ggml_backend_dev_host_buffer_type(dev);
        if (pin_buft == nullptr) {
            pin_buft = buft_host_fallback;
        }

        early.n_stages    = std::max<size_t>(64, 2 * layers.size());
        early.max_ids     = max_batch * (int64_t) n_expert_used;
        early.max_expert  = max_exp;
        early.ids_stride  = GGML_PAD((size_t) early.max_ids    * sizeof(int32_t), 64);
        early.map_stride  = GGML_PAD((size_t) early.max_expert * sizeof(int32_t), 64);
        early.off_ids     = 64;
        early.off_miss    = early.off_ids  + early.n_stages * early.ids_stride;
        early.off_dev_row = early.off_miss + early.n_stages * early.map_stride;
        const size_t off_scales = early.off_dev_row + early.n_stages * early.map_stride;
        const bool   pin_scales = scale_bytes > 0 && scale_bytes <= 16u * 1024u * 1024u;
        const size_t total_host = off_scales + (pin_scales ? scale_bytes : 0);

        early.host_ctx = make_ctx(1);
        ggml_new_tensor_1d(early.host_ctx.get(), GGML_TYPE_I8, (int64_t) total_host);
        early.host_buf = llama_memory_bufs::alloc_buf(early.host_ctx.get(), pin_buft, no_alloc, "MoE cache early staging");
        if (!no_alloc && !early.host_buf && pin_buft != buft_host_fallback) {
            pin_buft       = buft_host_fallback;
            early.host_buf = llama_memory_bufs::alloc_buf(early.host_ctx.get(), pin_buft, no_alloc, "MoE cache early staging");
        }
        if (!no_alloc && !early.host_buf) {
            for (group & g : groups) {
                g.early.ok = false;
            }
            return;
        }

        if (no_alloc) {
            early.host_buf_size = ggml_backend_alloc_ctx_tensors_from_buft_size(early.host_ctx.get(), pin_buft);
            return;
        }

        early.host_base     = (uint8_t *) ggml_backend_buffer_get_base(early.host_buf.get());
        early.host_buf_size = ggml_backend_buffer_get_size(early.host_buf.get());
        memset(early.host_base, 0xff, off_scales);
        early.neg_one_ptr = (int32_t *) early.host_base;
        early.stages.resize(early.n_stages);

        if (pin_scales) {
            size_t cur_off = off_scales;
            for (const group & g : groups) {
                if (!g.early.ok) {
                    continue;
                }
                for (int32_t il : g.layers) {
                    layer & pl = layers[il];
                    pl.pinned_scales.assign(pl.scales.size(), { nullptr, nullptr });
                    for (size_t ip = 0; ip < pl.scales.size(); ++ip) {
                        for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                            const size_t nb = pl.scales[ip][k].size() * sizeof(float);
                            if (nb > 0) {
                                float * dst_s = (float *) (early.host_base + cur_off);
                                memcpy(dst_s, pl.scales[ip][k].data(), nb);
                                pl.pinned_scales[ip][k] = dst_s;
                                cur_off += GGML_PAD(nb, 64);
                            }
                        }
                    }
                }
            }
        }

        {
            ggml_backend_dev_props props = {};
            ggml_backend_dev_get_props(dev, &props);
            if (props.caps.async && props.caps.events) {
                early.ev_ids.reset(ggml_backend_event_new(dev));
            }
        }

        LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_EARLY_RESIDENT=1 active for %zu layers (%zu visits, %.1f KiB device map, %.1f KiB host staging)\n",
            __func__, n_early_owners, n_early_visits, dev_map_bytes / 1024.0, early.host_buf_size / 1024.0);
        {
            const llama_moe_early_opts & o = llama_moe_early_opts_get();
            LLAMA_LOG_WARN("%s: early-resident scope=%s no_skip=%d no_dma=%d sync_ids=%d verify=%d (LLAMA_MOE_CACHE_EARLY_SCOPE / _NO_SKIP / _NO_DMA / _SYNC_IDS / _VERIFY)\n",
                __func__, o.scope_all ? "all" : "safe", (int) o.no_skip, (int) o.no_dma, (int) o.sync_ids, o.verify);
        }
    }

    void sync_early_group(group & g) {
        if (!g.early.ok || no_alloc || g.early.sync_gen == g.gen) {
            return;
        }
        ggml_backend_t backend = devices[g.id].backend;
        ggml_backend_synchronize(backend);

        const int32_t n_expert = g.lru.n_expert;
        std::fill(g.early.shadow.begin(), g.early.shadow.end(), -1);
        for (int32_t il : g.layers) {
            const int32_t * slots = g.lru.slot_map[il];
            if (slots == nullptr) {
                continue;
            }
            int32_t * row = g.early.shadow.data() + (size_t) il * (size_t) n_expert;
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t s = slots[e];
                row[e] = (s >= 0 && s < g.n_slots) ? s : -1;
            }
        }
        ggml_backend_tensor_set(g.early.dev_map, g.early.shadow.data(), 0, ggml_nbytes(g.early.dev_map));
        g.early.sync_gen = g.gen;
    }

    void prepare_early_graph(int32_t ig) {
        if (ig < 0 || ig >= (int32_t) groups.size() || !groups[ig].early.ok) {
            return;
        }
        sync_early_group(groups[ig]);
    }

    static bool is_early_view_op(ggml_op op) {
        return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
    }

    bool early_readback(
            ggml_backend_t backend,
            const ggml_cgraph * split_graph,
            const ggml_cgraph * next_graph,
            const ggml_tensor * next_weight,
            const ggml_tensor * next_weight_cpy,
            int * node_after,
            const ggml_tensor ** out_src,
            void ** out_dst,
            ggml_backend_event_t * out_event) {
        if (!early.host_buf || !early.ev_ids || !split_graph || !next_graph || !next_weight || !next_weight_cpy) {
            return false;
        }
        if (llama_moe_early_opts_get().sync_ids) {
            return false; // LLAMA_MOE_CACHE_EARLY_SYNC_IDS: copy_early_resident reads the ids with a full synchronize
        }
        const auto it = layer_of.find(next_weight);
        if (it == layer_of.end() || it->second.second) {
            return false;
        }
        const int32_t il = it->second.first;
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return false;
        }
        const group & g = groups[layers[il].ig];
        if (!g.early.ok || backend != devices[g.id].backend) {
            return false;
        }

        const int next_n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(next_graph));
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < next_n && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(next_graph), i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == next_weight_cpy) {
                lookup = node;
            }
        }
        if (lookup == nullptr) {
            return false;
        }
        const ggml_tensor * sel = lookup->src[1];
        if (sel == nullptr || sel->type != GGML_TYPE_I32 || !ggml_is_contiguous(sel) ||
                ggml_nelements(sel) <= 0 || ggml_nelements(sel) > early.max_ids) {
            return false;
        }
        for (int i = 0; i < next_n; ++i) {
            const ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(next_graph), i);
            if (node == sel || node == sel->view_src) {
                return false;
            }
        }

        const ggml_tensor * base = sel->view_src ? sel->view_src : sel;
        const int split_n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(split_graph));
        bool base_produced = false;
        int  j_last        = -1;
        for (int j = 0; j < split_n; ++j) {
            const ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(split_graph), j);
            if (!is_early_view_op(node->op) && (node == base || node->view_src == base)) {
                base_produced = true;
                j_last        = j;
            } else if (node == sel || node == base) {
                j_last = j;
            }
        }
        if (!base_produced || j_last < 0 || j_last + 1 >= split_n) {
            return false;
        }

        const size_t slot = (early.ids_cursor++) % early.n_stages;
        *node_after       = j_last + 1;
        *out_src          = sel;
        *out_dst          = early.ids_ptr(slot);
        *out_event        = early.ev_ids.get();

        early.armed_graph    = next_graph;
        early.armed_weight   = next_weight;
        early.armed_ids_slot = slot;
        early.armed_n_elem   = ggml_nelements(sel);
        return true;
    }

    static int find_early_pass_b_sum(ggml_cgraph * graph, const ggml_tensor * dst, bool * out_closed) {
        if (out_closed) {
            *out_closed = false;
        }
        const int n_nodes = ggml_graph_n_nodes(graph);
        const int limit   = std::min(n_nodes, 64);
        bool in_sub[64]   = {};

        auto idx_before = [&](const ggml_tensor * t, int end) -> int {
            if (t == nullptr) {
                return -1;
            }
            for (int p = 0; p < end; ++p) {
                if (ggml_graph_node(graph, p) == t) {
                    return p;
                }
            }
            return -1;
        };

        int i_sum = -1;
        for (int i = 0; i < limit; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                in_sub[i] = true;
                continue;
            }
            bool dep = false;
            if (node->view_src != nullptr) {
                const int pv = idx_before(node->view_src, i);
                dep = pv >= 0 && in_sub[pv];
            }
            for (int s = 0; s < GGML_MAX_SRC && !dep; ++s) {
                const int ps = idx_before(node->src[s], i);
                dep = ps >= 0 && in_sub[ps];
            }
            if (!dep) {
                continue;
            }
            if (node->op == GGML_OP_ADD && node->view_src != nullptr && node->view_src == node->src[0] &&
                    idx_before(node->src[0], i) < 0) {
                const int p1 = idx_before(node->src[1], i);
                if (p1 >= 0 && in_sub[p1]) {
                    i_sum = i;
                    break;
                }
            }
            in_sub[i] = true;
        }
        if (i_sum <= 0) {
            return 0;
        }

        if (out_closed) {
            bool closed = true;
            for (int p = 0; p < i_sum && closed; ++p) {
                const ggml_tensor * t = ggml_graph_node(graph, p);
                if (t->op == GGML_OP_NONE) {
                    continue;
                }
                if (!in_sub[p] || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    closed = false;
                    break;
                }
                if (!is_early_view_op(t->op) && t->view_src != nullptr && idx_before(t->view_src, i_sum) < 0) {
                    closed = false;
                    break;
                }
            }
            for (int j = i_sum + 1; j < n_nodes && closed; ++j) {
                const ggml_tensor * u = ggml_graph_node(graph, j);
                if (u->view_src != nullptr && idx_before(u->view_src, i_sum) >= 0) {
                    closed = false;
                    break;
                }
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (u->src[s] != nullptr && idx_before(u->src[s], i_sum) >= 0) {
                        closed = false;
                        break;
                    }
                }
            }
            *out_closed = closed;
        }
        return i_sum;
    }

    static int find_early_down_boundary(ggml_cgraph * graph, const group & g, int i_limit) {
        if (g.banks.size() < 2) {
            return 0;
        }
        const ggml_tensor * down_bank = g.banks.back();
        auto root_of = [](const ggml_tensor * t) {
            while (t != nullptr && t->view_src != nullptr) {
                t = t->view_src;
            }
            return t;
        };
        const int end = std::min(i_limit, ggml_graph_n_nodes(graph));
        bool seen_up = false;
        for (int i = 0; i < end; ++i) {
            const ggml_tensor * t = ggml_graph_node(graph, i);
            if (is_early_view_op(t->op) || t->op == GGML_OP_NONE) {
                continue;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * base = root_of(t->src[s]);
                if (base == nullptr) {
                    continue;
                }
                if (base == down_bank) {
                    return seen_up && s == 0 && t->op == GGML_OP_MUL_MAT_ID ? i : 0;
                }
                if (t->op == GGML_OP_MUL_MAT_ID && s == 0) {
                    for (size_t ip = 0; ip + 1 < g.banks.size(); ++ip) {
                        if (base == g.banks[ip]) {
                            seen_up = true;
                        }
                    }
                }
            }
        }
        return 0;
    }

    bool ensure_early_queue(ggml_backend_t backend) {
        if (!early.queue_tried) {
            early.queue_tried = true;
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_dev_props props = {};
            ggml_backend_dev_get_props(dev, &props);
            if (props.caps.async && props.caps.events) {
                early.queue.reset(ggml_backend_dev_init(dev, "copy"));
                early.ev_start.reset(ggml_backend_event_new(dev));
                early.ev_up_ready.reset(ggml_backend_event_new(dev));
                early.ev_down_ready.reset(ggml_backend_event_new(dev));
                if (early.queue && early.ev_start && early.ev_up_ready && early.ev_down_ready) {
                    early.queue_ok = true;
                } else {
                    early.queue.reset();
                }
            }
        }
        return early.queue_ok;
    }

    // true if the lookup of slot map dst in this split is the miss lookup of the two-pass early graph (build_lookup names it
    // ffn_moe_slots_miss), false if the graph was built with the stock single-pass lookup (ffn_moe_slots)
    static bool early_lookup_in_graph(ggml_cgraph * graph, const ggml_tensor * dst) {
        const int n_nodes = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                return strncmp(node->name, "ffn_moe_slots_miss", 18) == 0;
            }
        }
        return false;
    }

    // LLAMA_MOE_CACHE_EARLY_VERIFY: before the plan of layer il (owner pil), Pass A of this split has read the device map row
    // of pil, which must say: slot s for every expert the LRU holds in slot s, -1 for the others. Level 1 checks the host shadow that
    // the device row is uploaded from (no sync), level 2 also reads the device row back (synchronizes, after Pass A ran).
    void verify_early_row(const group & g, int32_t il, int32_t pil, ggml_backend_t backend, int64_t n_tokens) {
        const int32_t n_expert = g.lru.n_expert;
        const int32_t * slots  = g.lru.slot_map[pil];
        if (slots == nullptr || g.early.shadow.size() < (size_t) (pil + 1) * (size_t) n_expert) {
            return;
        }
        early.stat_verify++;
        auto expect = [&](int32_t e) {
            const int32_t s = slots[e];
            return s >= 0 && s < g.n_slots ? s : -1;
        };
        auto selected = [&](int32_t e) {
            return std::find(ids.begin(), ids.end(), e) != ids.end();
        };
        auto report = [&](const char * what, int32_t e, int32_t have) {
            if (early.stat_verify_logged++ < 16) {
                LLAMA_LOG_WARN("llama_moe_cache: early-resident verify: %s mismatch, layer %d (owner %d) expert %d: map %d, LRU %d%s, %lld tokens, gen %llu\n",
                    what, il, pil, e, have, expect(e), selected(e) ? " (selected)" : "", (long long) n_tokens, (unsigned long long) g.gen);
            }
        };
        const int32_t * row = g.early.shadow.data() + (size_t) pil * (size_t) n_expert;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (row[e] != expect(e)) {
                early.stat_verify_shadow++;
                early.stat_verify_shadow_sel += selected(e) ? 1 : 0;
                report("shadow", e, row[e]);
            }
        }
        if (llama_moe_early_opts_get().verify >= 2 && !no_alloc && g.early.dev_map != nullptr) {
            early.verify_row.resize((size_t) n_expert);
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(g.early.dev_map, early.verify_row.data(), (size_t) pil * (size_t) n_expert * sizeof(int32_t),
                (size_t) n_expert * sizeof(int32_t));
            for (int32_t e = 0; e < n_expert; ++e) {
                if (early.verify_row[e] != expect(e)) {
                    early.stat_verify_dev++;
                    early.stat_verify_dev_sel += selected(e) ? 1 : 0;
                    report("device", e, early.verify_row[e]);
                }
            }
        }
    }

    bool copy_early_resident(
            int32_t il,
            int32_t pil,
            layer & l,
            group & g,
            ggml_backend_t backend,
            const ggml_tensor * src,
            ggml_tensor * dst,
            ggml_cgraph * graph,
            ggml_backend_sched_t sched) {
        GGML_ASSERT(backend == devices[g.id].backend);
        GGML_ASSERT(!g.dev_newer);
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        const bool async_ids = early.armed_graph == graph && early.armed_weight == src;
        early.armed_graph  = nullptr;
        early.armed_weight = nullptr;

        if (g.early.sync_gen != g.gen) {
            sync_early_group(g);
        }

        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        const int32_t n_used = l.n_used > 0 ? l.n_used : layers[pil].n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel) / n_used;

        ids.resize(ggml_nelements(sel));
        if (async_ids) {
            GGML_ASSERT(early.armed_n_elem == ggml_nelements(sel));
            ggml_backend_event_synchronize(early.ev_ids.get());
            memcpy(ids.data(), early.ids_ptr(early.armed_ids_slot), (size_t) early.armed_n_elem * sizeof(int32_t));
            early.stat_async_ids++;
        } else {
            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
            ggml_backend_synchronize(backend);
        }

        if (n_tokens > 2) {
            early.hit_slot_next.assign((size_t) g.n_slots + 2, 0);
            const int32_t * cur_slots = g.lru.slot_map[pil];
            for (int32_t e : ids) {
                const int32_t s = cur_slots[e];
                if (s >= 0 && s < g.n_slots) {
                    early.hit_slot_next[(size_t) s + 1] = 1;
                }
            }
        }
        early.prev_key_of = g.lru.key_of;

        if (llama_moe_early_opts_get().verify > 0) {
            verify_early_row(g, il, pil, backend, n_tokens);
        }

        auto n_cpu = [](size_t) -> size_t { return 0; };
        size_t n_hit = 0;
        if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, 0, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        g.gen++;
        g.early.sync_gen = g.gen;
        early.stat_lookups++;

        if (fills.empty()) {
            stats & st = ids.size() <= (size_t) 8 * n_expert_used ? stats_small : stats_large;
            st.hits += n_hit;

            bool closed = false;
            const int i_sum = find_early_pass_b_sum(graph, dst, &closed);
            if (!llama_moe_early_opts_get().no_skip && sched != nullptr && closed && i_sum > 0 &&
                    ggml_backend_sched_set_split_offset(sched, graph, i_sum + 1)) {
                early.stat_zero_skip++;
                return true;
            }

            const size_t stage_slot = (early.stage_cursor++) % early.n_stages;
            int32_t * miss_map = early.miss_ptr(stage_slot);
            auto & dirty = early.stages[stage_slot].dirty_experts;
            for (int32_t e : dirty) {
                miss_map[e] = -1;
            }
            dirty.clear();
            ggml_backend_tensor_set_async(backend, dst, miss_map, 0, ggml_nbytes(l.slot_map));
            return true;
        }

        const size_t stage_slot = (early.stage_cursor++) % early.n_stages;
        const int32_t n_expert  = g.lru.n_expert;

        for (const auto & f : fills) {
            const int32_t old_key = early.prev_key_of[f.slot];
            if (old_key >= 0) {
                const int32_t v_pil = g.lru.key_layer(old_key);
                const int32_t v_exp = g.lru.key_expert(old_key);
                g.early.shadow[(size_t) v_pil * (size_t) n_expert + (size_t) v_exp] = -1;
                if (v_pil != pil) {
                    ggml_backend_tensor_set_async(backend, g.early.dev_map, early.neg_one_ptr,
                        ((size_t) v_pil * (size_t) n_expert + (size_t) v_exp) * sizeof(int32_t), sizeof(int32_t));
                }
            }
        }
        for (const auto & f : fills) {
            g.early.shadow[(size_t) pil * (size_t) n_expert + (size_t) f.expert] = f.slot;
        }
        int32_t * dev_row = early.dev_row_ptr(stage_slot);
        memcpy(dev_row, g.early.shadow.data() + (size_t) pil * (size_t) n_expert, (size_t) n_expert * sizeof(int32_t));
        ggml_backend_tensor_set_async(backend, g.early.dev_map, dev_row,
            (size_t) pil * (size_t) n_expert * sizeof(int32_t), (size_t) n_expert * sizeof(int32_t));

        int32_t * miss_map = early.miss_ptr(stage_slot);
        auto & dirty = early.stages[stage_slot].dirty_experts;
        for (int32_t e : dirty) {
            miss_map[e] = -1;
        }
        dirty.clear();
        for (const auto & f : fills) {
            miss_map[f.expert] = f.slot;
            dirty.push_back(f.expert);
        }
        ggml_backend_tensor_set_async(backend, dst, miss_map, 0, ggml_nbytes(l.slot_map));

        const layer & owner_l = layers[pil];
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_buffer_type_t dev_host_buft = ggml_backend_dev_host_buffer_type(dev);

        bool all_pinned = owner_l.experts.size() >= 2;
        for (const ggml_tensor * w : owner_l.experts) {
            if ((reader && !pins.has(w)) ||
                    (w->buffer == nullptr || (ggml_backend_buffer_get_type(w->buffer) != dev_host_buft && !pins.has(w)))) {
                all_pinned = false;
                break;
            }
        }
        const bool use_dma = !llama_moe_early_opts_get().no_dma && all_pinned && ensure_early_queue(backend);

        bool adj_overread = false;
        if (use_dma && n_tokens > 2) {
            for (const auto & f : fills) {
                if ((size_t) f.slot < early.hit_slot_next.size() && early.hit_slot_next[f.slot]) {
                    adj_overread = true;
                    break;
                }
            }
        }

        if (use_dma) {
            if (async_ids && !adj_overread) {
                ggml_backend_event_wait(early.queue.get(), early.ev_ids.get());
            } else {
                ggml_backend_event_record(early.ev_start.get(), backend);
                ggml_backend_event_wait(early.queue.get(), early.ev_start.get());
            }
        }

        size_t bytes = 0;
        for (size_t ip = 0; ip < owner_l.experts.size(); ++ip) {
            const ggml_tensor * w    = owner_l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool   use_reader  = reader && !pins.has(w);

            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() &&
                        fills[i + n].expert == fills[i].expert + (int32_t) n &&
                        fills[i + n].slot   == fills[i].slot   + (int32_t) n) {
                    n++;
                }
                const uint8_t * w_src = (const uint8_t *) w->data + fills[i].expert * expert_size;
                if (use_reader) {
                    uploads.push_back({ bank, fills[i].slot * expert_size, w_src, n * expert_size });
                } else {
                    ggml_backend_tensor_set_async(use_dma ? early.queue.get() : backend, bank, w_src,
                        fills[i].slot * expert_size, n * expert_size);
                }
                bytes += n * expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows       = g.scale_rows[ip][k];
                        const size_t  scale_size = (size_t) rows * sizeof(float);
                        const float * s_base     = ip < owner_l.pinned_scales.size() && owner_l.pinned_scales[ip][k] != nullptr
                            ? owner_l.pinned_scales[ip][k]
                            : owner_l.scales[ip][k].data();
                        ggml_backend_tensor_set_async(backend, scale_bank, s_base + fills[i].expert * rows,
                            fills[i].slot * scale_size, n * scale_size);
                        bytes += n * scale_size;
                    }
                }
                i += n;
            }

            if (use_dma && ip + 2 == owner_l.experts.size()) {
                ggml_backend_event_record(early.ev_up_ready.get(), early.queue.get());
                ggml_backend_event_wait(backend, early.ev_up_ready.get());
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        if (use_dma) {
            ggml_backend_event_record(early.ev_down_ready.get(), early.queue.get());
            const int i_sum     = find_early_pass_b_sum(graph, dst, nullptr);
            const int down_join = find_early_down_boundary(graph, g, i_sum > 0 ? i_sum : n_nodes);
            if (sched != nullptr && down_join > 0 &&
                    ggml_backend_sched_set_copy_wait(sched, graph, down_join, early.ev_down_ready.get())) {
                if (async_ids && !adj_overread) {
                    early.stat_dma_up_down++;
                } else {
                    early.stat_dma_down++;
                }
            } else {
                ggml_backend_event_wait(backend, early.ev_down_ready.get());
                if (async_ids && !adj_overread) {
                    early.stat_dma_up_down++;
                } else {
                    early.stat_serial++;
                }
            }
        } else {
            early.stat_serial++;
        }

        stats & st = ids.size() <= (size_t) 8 * n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size();
        st.bytes  += bytes;
        return true;
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, enum llama_context_type ctx_type, bool can_resize) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, ctx_type, can_resize)) {
    // the part of the experts in host memory that the slots of the devices can hold
    double host = 0.0, cached = 0.0;
    for (const auto & layer : model.layers) {
        for (const ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
            host += t != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer) ? (double) ggml_nbytes(t) : 0.0;
        }
    }
    for (const auto & [buft, n] : memory_breakdown()) {
        cached += ggml_backend_buft_is_host(buft) ? 0.0 : (double) n;
    }
    pc = llama_moe_prompt_cpu::create(host > 0.0 ? cached/host : 0.0);
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_prompt_cpu_copy_graph(ggml_context * ctx, ggml_tensor * t, std::unordered_map<const ggml_tensor *, ggml_tensor *> & map) {
    return llama_moe_cache_copy_graph(ctx, t, map);
}

size_t llama_moe_cache::n_seed(const ggml_tensor * w) const {
    size_t res = 0;
    for (const auto & l : pimpl->layers) {
        if (l.ig >= 0 && std::find(l.experts.begin(), l.experts.end(), w) != l.experts.end()) {
            res = std::max(res, impl::seed_max(pimpl->groups[l.ig], (int32_t) (&l - pimpl->layers.data())));
        }
    }
    return res;
}

llama_moe_prompt_cpu * llama_moe_cache::prompt_cpu() const {
    return pc.get();
}

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

size_t llama_moe_cache::prompt_lend(ggml_backend_t backend, size_t bytes, double max_frac) {
    return pimpl->prompt_lend(backend, bytes, max_frac);
}

bool llama_moe_cache::prompt_return() {
    return pimpl->prompt_return();
}

const std::vector<llama_moe_cache::stage_place> & llama_moe_cache::prompt_stage(ggml_backend_t backend, size_t bytes, double max_frac) {
    return pimpl->prompt_stage(backend, bytes, max_frac);
}

bool llama_moe_cache::resizable() const {
    return pimpl->resize_on;
}

bool llama_moe_cache::resize_lost() const {
    return std::any_of(pimpl->groups.begin(), pimpl->groups.end(), [](const auto & g) { return g.dev_again; });
}

bool llama_moe_cache::resize(size_t size, size_t & n_moved, size_t & n_dropped) {
    return pimpl->resize(size, n_moved, n_dropped);
}

size_t llama_moe_cache::device_size() const {
    size_t res = 0;
    for (const auto & d : pimpl->devices) {
        res += d.buf_size;
    }
    return res;
}

size_t llama_moe_cache::n_cached() {
    size_t res = 0;
    for (size_t ig = 0; ig < pimpl->groups.size(); ++ig) {
        auto & g = pimpl->groups[ig];
        if (g.n_slots > 0) {
            pimpl->seed_end(g);
            if (g.dev_newer) {
                pimpl->download_lookup(g);
            }
            pimpl->download(g);
        }
        // the large ubatches and a new compute buffer overwrite the borrowed banks: the next small graph fills them again
        if (!pimpl->is_borrowed((int32_t) ig) || pimpl->devices[g.id].borrow.buf != nullptr) {
            res += g.lru.n_filled;
        }
    }
    return res;
}

bool llama_moe_cache::prompt_return(size_t reserve) {
    return pimpl->prompt_return(reserve);
}

bool llama_moe_cache::prompt_lendable() const {
    return pimpl->lend_on && !pimpl->reader && !pimpl->lend_stuck;
}

size_t llama_moe_cache::idle_fill(size_t max_bytes) {
    return pimpl->idle_fill(max_bytes);
}

bool llama_moe_cache::prompt_loaned() const {
    return !pimpl->lend.empty();
}

size_t llama_moe_cache::prompt_lent() const {
    return pimpl->lend_bytes;
}

void llama_moe_cache::prepare(int64_t n_tokens) {
    pimpl->prepare(n_tokens);
}

ggml_tensor * llama_moe_cache::get_resident(const ggml_tensor * t) const {
    return pimpl->get_resident(t);
}

// smallest budget that gives every group of CPU-resident expert layers on dev the slots for the experts of one token
// once: the later visits of a looped layer hold views of its weights (llama_model_shared_host_views), so the weights behind the views are compared
static size_t llama_moe_cache_min_size_dev(const llama_model & model, ggml_backend_dev_t dev, bool once) {
    const int32_t n_expert_used = model.hparams.n_expert_used_max();
    const size_t  alignment     = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(dev));

    // same grouping as the constructor, the budget is split by the size of the experts
    // a looped layer whose expert tensors are those of an earlier layer reads the slots of that layer (phys_il), its experts count once
    std::vector<std::vector<ggml_tensor *>> refs;
    std::vector<size_t> group_bytes;
    std::vector<std::vector<ggml_tensor *>> counted; // the expert weights already counted
    size_t host_bytes = 0;
    // sized for the target context, the one fit gives the cache to: the embedded NextN/MTP layers are not cached there
    size_t il_begin = 0;
    size_t il_end   = model.layers.size();
    llama_moe_cache_layer_range(model, LLAMA_CONTEXT_TYPE_DEFAULT, il_begin, il_end);
    for (size_t il = il_begin; il < il_end; ++il) {
        auto experts = llama_moe_cache_layer_experts(model.layers[il]);
        if (experts.empty() || model.dev_layer(il) != dev ||
            !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_cpu_weight)) {
            continue;
        }
        auto it = std::find_if(refs.begin(), refs.end(), [&](const std::vector<ggml_tensor *> & ref) { return llama_moe_cache_same_layout(ref, experts); });
        if (it == refs.end()) {
            refs.push_back(experts);
            group_bytes.push_back(0);
            it = refs.end() - 1;
        }
        if (std::find(counted.begin(), counted.end(), experts) != counted.end()) {
            continue;
        }
        if (once && std::any_of(counted.begin(), counted.end(), [&](const std::vector<ggml_tensor *> & c) { return llama_moe_cache_same_roots(c, experts); })) {
            continue;
        }
        counted.push_back(experts);
        for (const ggml_tensor * t : experts) {
            group_bytes[it - refs.begin()] += ggml_nbytes(t);
            host_bytes                     += ggml_nbytes(t);
        }
    }

    size_t res = 0;
    for (size_t ig = 0; ig < refs.size(); ++ig) {
        size_t need = 0; // n_expert_used slots + the extra slot
        for (const ggml_tensor * t : refs[ig]) {
            need += GGML_PAD(t->nb[2]*(n_expert_used + 1), alignment);
        }
        res = std::max(res, (size_t) std::ceil((double) need*host_bytes/group_bytes[ig]) + 1);
    }
    return res;
}

size_t llama_model_moe_cache_min_size(const llama_model * model) {
    if (model->hparams.n_expert == 0 || model->hparams.n_expert_used_max() == 0 || model->devices.size() != 1 ||
            model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return 0;
    }
    // same devices as the cache itself
    const auto dev_type = ggml_backend_dev_type(model->devices[0].dev);
    if (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU && dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return 0;
    }
    // LLAMA_MOE_CACHE_MIN_ONCE=0: every visit of a looped layer counts, which asked for up to 2.1x the cache that is needed (Inkling-2-Mini)
    // a file whose layer of an own size is inside the loop needed less by that count: the smaller one, so no cache that started before is refused
    const size_t every = llama_moe_cache_min_size_dev(*model, model->devices[0].dev, false);
    const char * LLAMA_MOE_CACHE_MIN_ONCE = getenv("LLAMA_MOE_CACHE_MIN_ONCE");
    // not set: once per layer on CUDA, where it was measured, and =1 on every device
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(model->devices[0].dev);
    const bool cuda = reg != nullptr && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
    if (LLAMA_MOE_CACHE_MIN_ONCE != nullptr ? atoi(LLAMA_MOE_CACHE_MIN_ONCE) == 0 : !cuda) {
        return every;
    }
    return std::min(every, llama_moe_cache_min_size_dev(*model, model->devices[0].dev, true));
}

bool llama_moe_cache::required(const llama_model & model) {
    for (const auto & layer : model.layers) {
        const auto experts = llama_moe_cache_layer_experts(layer);
        if (std::any_of(experts.begin(), experts.end(), llama_moe_cache_needs_cache)) {
            return true;
        }
    }
    return false;
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    const auto * pb = pimpl->find_binding_any(w);
    return pb != nullptr ? pimpl->get_experts(*pb) : nullptr;
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, int32_t il) const {
    return pimpl->get_experts(w, il);
}

bool llama_moe_cache::in_compute_buffer(const ggml_tensor * w) const {
    const auto * pb = pimpl->find_binding_any(w);
    return pb != nullptr && pimpl->is_borrowed(pimpl->layers[pb->il].ig);
}

bool llama_moe_cache::host_locked(const ggml_tensor * w) const {
    const auto * pb = pimpl->find_binding_any(w);
    return pb != nullptr && !pimpl->layers[pb->il].host_dev.empty();
}

std::vector<ggml_tensor *> llama_moe_cache::get_experts_all(const ggml_tensor * w) const {
    std::vector<ggml_tensor *> res;
    const auto it = pimpl->bindings.find(w);
    if (it != pimpl->bindings.end()) {
        for (const auto & b : it->second) {
            if (ggml_tensor * cached = pimpl->get_experts(b)) {
                res.push_back(cached);
            }
        }
    }
    return res;
}

void llama_moe_cache::set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const {
    const auto * b = pimpl->find_binding(w, il);
    if (b == nullptr || !pimpl->is_borrowed(pimpl->layers[b->il].ig)) {
        return;
    }
    ggml_backend_t backend = pimpl->backend(b->il);
    GGML_ASSERT(ggml_backend_supports_op(backend, mm));
    ggml_backend_sched_set_tensor_backend(g.sched, mm, backend);
}

bool llama_moe_cache::is_slot_map(const ggml_tensor * t) const {
    return pimpl->layer_of.find(t) != pimpl->layer_of.end() || (pc && pc->is_input(t));
}

ggml_tensor * llama_moe_cache::build_seed_ids(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    if (!pimpl->seeds(layer, g.n_tokens)) {
        return selected_experts;
    }
    ggml_tensor * res = ggml_cont(g.ctx0, selected_experts);
    ggml_set_output(res);
    g.cb(res, "ffn_moe_topk_out", layer.il);
    return res;
}

bool llama_moe_cache::can_prefetch(const llm_graph_context & g, int32_t il) const {
    if (g.cparams.moe_random_routing || il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return false;
    }
    const int32_t ig = pimpl->layers[il].ig;
    return ig >= 0 && pimpl->lookup_in_graph(g, ig);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    const bool dev = pimpl->use_device(il, g.n_tokens);

    bool needs_cache = false;
    for (const ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        needs_cache = needs_cache || llama_moe_cache_needs_cache(w);
    }
    auto skip = [&]() -> llama_moe_cache_lookup {
        if (needs_cache) {
            throw std::runtime_error(format("layer %d: experts not in host memory need the MoE cache: a ubatch of at most %d tokens, a cache that holds its experts and a device that runs the lookup",
                il, (int) impl::max_batch));
        }
        return {};
    };

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        auto input = std::make_unique<impl::input>(pimpl.get(), ig, in_graph);
        input->spare = impl::host_threads_spare(g.cparams, g.ubatch.n_tokens);
        g.res->add_input(std::move(input));
    }
    // LLAMA_MOE_PROMPT_LEND_RETRY_SAFE: a small graph of a lent group that reads the host slot map registers too, so it is
    // not reused once the last window of the group comes back
    if (ig >= 0 && !pimpl->groups[ig].dev.ok && pimpl->lend_retry_safe && pimpl->lend_on && pimpl->groups[ig].dev_lookup &&
            g.n_tokens <= impl::max_batch) {
        g.res->add_input(std::make_unique<impl::input>(pimpl.get(), ig, in_graph));
    }

    // the device lookup and the lookup within the graph never share a group (see the state on the device in the constructor)
    GGML_ASSERT(!(dev && in_graph));

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !dev && !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = dev ? nullptr : pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (!dev && slot_map == nullptr) {
        return skip();
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w, il);
        if (experts == nullptr) {
            return skip();
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT, il) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT,  il) : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps || layer.weight_before_ffn ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        ggml_tensor * mm  = ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s);
        g.set_prec_mm_id(mm, w);
        if (!ggml_backend_supports_op(pimpl->backend(il), mm)) {
            return skip();
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (dev) {
        ggml_tensor * res = pimpl->lookup(ctx0, il, ids, g.n_tokens);
        if (res == nullptr || !ggml_backend_supports_op(pimpl->backend(il), res)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend(il));
        g.cb(res, "ffn_moe_lookup", il);

        pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

        // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
        ggml_build_forward_expand(g.gf, res);

        ggml_tensor * slots = ggml_view_2d(ctx0, res, ids->ne[0], ids->ne[1], res->nb[1], 0);
        g.cb(slots, "ffn_moe_slots", il);

        return { il, slots, nullptr };
    }

    if (in_graph) {
        // the layers that can have a CPU part leave the CPU share of their misses to the host, as with a slot map
        const bool share = cpu_map != nullptr && pimpl->groups[ig].dev.carry != nullptr && selected_experts->ne[1] <= impl::pool_max_tokens();
        if (share) {
            pimpl->hp.n_threads_next.store(impl::host_threads(g.cparams, g.ubatch.n_tokens));
        }

        // looped layers share the cache entries of the layer that owns their experts
        const int32_t key_il = pimpl->layers[il].phys_il >= 0 ? pimpl->layers[il].phys_il : il;
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        // LLAMA_MOE_CACHE_IDS_IN_PLACE=1 (default off): the lookup reads the selected experts where the top-k left them, no copy of them before it
        static const bool ids_in_place = [] { const char * env = getenv("LLAMA_MOE_CACHE_IDS_IN_PLACE"); return env != nullptr && atoi(env) != 0; }();
        ggml_tensor * assign = nullptr;
        if (ids_in_place && ids != selected_experts) {
            assign = pimpl->build_assign(ctx0, pimpl->groups[ig], key_il, selected_experts, share);
            if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
                assign = nullptr;
            }
        }
        if (assign == nullptr) {
            assign = pimpl->build_assign(ctx0, pimpl->groups[ig], key_il, ids, share);
        }
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return skip();
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w, il), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        // without side streams they come after the host call instead, see llama_moe_cache_lookup::late
        const bool one_stream = pimpl->hp.one_stream;
        if (!(one_stream && share)) {
            ggml_build_forward_expand(g.gf, filled);
        } else {
            ggml_build_forward_expand(g.gf, assign);
        }

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], key_il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        if (!(one_stream && share)) {
            ggml_build_forward_expand(g.gf, book);
        }

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        // one pass without side streams: nothing runs next to the copies
        const bool two_pass = !layer.biases && g.loras->empty() && !one_stream;

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }
        if (share) {
            res.host_ids = plane(assign, 4);
            if (one_stream) {
                res.late[0] = filled;
                res.late[1] = book;
            }
        }

        return res;
    }

    // the safe scope leaves DSpark / DFlash targets and multi-token ubatches of looped groups on the stock single pass
    bool early_scope = true;
    bool early_exports = false;
    if (!dev && !in_graph && ig >= 0 && pimpl->groups[ig].early.ok) {
        early_exports = impl::exports_layer_inp(g.cparams);
        early_scope   = llama_moe_early_scope_ok(llama_moe_early_opts_get().scope_all, early_exports, pimpl->groups[ig].early.looped,
            selected_experts->ne[1]);
        if (!early_scope) {
            pimpl->early.stat_scope_declined++;
        }
    }

    if (!dev && !in_graph && ig >= 0 && pimpl->groups[ig].early.ok && early_scope &&
            slot_map != nullptr && cpu_map == nullptr && !layer.biases && g.loras->empty() &&
            g.cparams.cb_eval == nullptr && selected_experts->ne[1] >= 1 && selected_experts->ne[1] <= llama_moe_early_max_tokens()) {
        const int32_t pil = pimpl->layers[il].phys_il >= 0 ? pimpl->layers[il].phys_il : il;
        ggml_tensor * dev_map_view = pimpl->layers[pil].dev_slot_map;
        if (dev_map_view != nullptr) {
            ggml_tensor * ids_1d     = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));
            ggml_tensor * slots_hit  = ggml_get_rows(ctx0, dev_map_view, ids_1d);
            ggml_tensor * slots_miss = ggml_get_rows(ctx0, slot_map,     ids_1d);
            if (ggml_backend_supports_op(pimpl->backend(il), slots_hit) &&
                    ggml_backend_supports_op(pimpl->backend(il), slots_miss)) {
                g.res->add_input(std::make_unique<impl::early_input>(pimpl.get(), ig, early_exports));
                ggml_backend_sched_set_tensor_backend(g.sched, slots_hit,  pimpl->backend(il));
                ggml_backend_sched_set_tensor_backend(g.sched, slots_miss, pimpl->backend(il));
                g.cb(slots_hit,  "ffn_moe_slots",      il);
                g.cb(slots_miss, "ffn_moe_slots_miss", il);

                pimpl->layers[il].n_used  = (int32_t) selected_experts->ne[0];
                pimpl->layers[pil].n_used = (int32_t) selected_experts->ne[0];

                ggml_build_forward_expand(g.gf, slots_hit);

                llama_moe_cache_lookup res;
                res.il         = il;
                res.slots      = ggml_reshape_2d(ctx0, slots_hit,  selected_experts->ne[0], selected_experts->ne[1]);
                res.slots_miss = ggml_reshape_2d(ctx0, slots_miss, selected_experts->ne[0], selected_experts->ne[1]);
                return res;
            }
        }
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return skip();
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    ggml_build_forward_expand(g.gf, slots);

    // Keep the gate and up matmuls adjacent for fusion. The in-graph fill already visits both weight views.
    if (layer.gate_exps && layer.up_exps) {
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.gate_exps, il));
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.up_exps,   il));
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    // the misses that a lookup within the graph leaves to the host: the call comes before the experts of the device,
    // so that the host computes its experts while the device computes the others
    ggml_tensor * ticket = nullptr;
    ggml_tensor * input  = nullptr;
    ggml_tensor * sel    = nullptr;
    if (lookup.host_ids != nullptr) {
        input = ggml_is_contiguous(cur) ? cur : ggml_cont(g.ctx0, cur);
        sel   = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(g.ctx0, selected_experts);

        // no part for a graph that is only measured
        const auto * part = pimpl->hp.base != nullptr ? pimpl->get_host_part(g.ctx0, lookup.il, input, sel, build, user_data) : nullptr;
        if (part != nullptr || pimpl->hp.base == nullptr) {
            ticket = pimpl->build_host_call(g.ctx0, lookup.host_ids, sel, input, part);
            ggml_backend_sched_set_tensor_backend(g.sched, ticket, pimpl->backend(lookup.il));
            g.cb(ticket, "ffn_moe_host_call", lookup.il);
            ggml_build_forward_expand(g.gf, ticket);
        }
    }

    for (ggml_tensor * t : lookup.late) {
        if (t != nullptr) {
            ggml_build_forward_expand(g.gf, t);
        }
    }

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        const int32_t ig = lookup.il >= 0 && lookup.il < (int32_t) pimpl->layers.size() ? pimpl->layers[lookup.il].ig : -1;
        const bool is_early = ig >= 0 && pimpl->groups[ig].early.ok;
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        if (is_early) {
            ggml_build_forward_expand(g.gf, lookup.slots_miss);
            ggml_tensor * miss_experts = build(cur, selected_experts, lookup.slots_miss, true, user_data);
            experts = ggml_add_inplace(g.ctx0, experts, miss_experts);
            g.cb(experts, "ffn_moe_down_merged", lookup.il);
            ggml_build_forward_expand(g.gf, experts);
        } else {
            experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
            g.cb(experts, "ffn_moe_down_merged", lookup.il);
        }
    }
    if (ticket != nullptr) {
        experts = pimpl->build_host_add(g.ctx0, experts, ticket, lookup.host_ids, sel, input);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    } else if (lookup.host_ids != nullptr) {
        // the experts of the host read a tensor that is not in host memory: they are computed in the graph, as with a slot map
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.host_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
    return pimpl->get_scales(w, kind, il);
}

bool llama_moe_cache::early_resident() const {
    return pimpl->early.enabled && pimpl->early.ev_ids != nullptr;
}

bool llama_moe_cache::early_readback(ggml_backend_t backend, const ggml_cgraph * split_graph, const ggml_cgraph * next_graph,
        const ggml_tensor * next_weight, const ggml_tensor * next_weight_cpy, int * node_after, const ggml_tensor ** src, void ** dst,
        ggml_backend_event_t * event) {
    return pimpl->early_readback(backend, split_graph, next_graph, next_weight, next_weight_cpy, node_after, src, dst, event);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_t sched) {
    pimpl->early.copy_sched = sched; // the scheduler of this copy, for the early-resident lookup
    const bool handled = pimpl->copy(backend, src, dst, graph);
    if (pimpl->dma.count) {
        pimpl->dma.submit(backend, graph, sched);
    }
    return handled;
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, std::vector<ggml_backend_copy_region> * regions) {
    return pimpl->copy_experts(backend, w, dst, e, last, regions);
}

void llama_moe_cache::count_batch(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions) {
    pimpl->count_batch(w, regions);
}

void llama_moe_cache::count_large_ubatch() {
    pimpl->n_large_ubatches++;
}

void llama_moe_cache::count_upload(const ggml_tensor * w, size_t n_experts, size_t bytes) {
    pimpl->count_upload(w, n_experts, bytes);
}

bool llama_moe_cache::has_loop_copies(const ggml_tensor * w) const {
    return pimpl->has_loop_copies(w);
}

void llama_moe_cache::count_loop_copies(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions, bool batched) {
    pimpl->count_loop_copies(w, regions, batched);
}

void llama_moe_cache::seed(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, const std::vector<int32_t> & counts, const std::vector<bool> & staged) {
    pimpl->seed(backend, w, dst, counts, staged);
}

void llama_moe_cache::seed_slots(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & counts, const std::vector<bool> & staged,
        std::vector<std::pair<int32_t, int32_t>> & fills) {
    pimpl->seed_slots(backend, w, counts, staged, fills);
}

bool llama_moe_cache::seed_check() const {
    return pimpl->seed_check;
}

void llama_moe_cache::seed_verify() {
    pimpl->seed_verify();
}

void llama_moe_cache::warm() {
    pimpl->warm();
}

std::shared_ptr<void> llama_moe_cache::hold_host_locks() const {
    return pimpl->hold_host_locks();
}

llama_moe_cache_carry llama_moe_cache::carry_export() {
    return pimpl->carry_export();
}

size_t llama_moe_cache::carry_import(const llama_moe_cache_carry & carry, size_t & n_carried, size_t & n_dropped) {
    return pimpl->carry_import(carry, n_carried, n_dropped);
}

void llama_moe_cache::seed_end() {
    pimpl->seed_end();
}

void llama_moe_cache::set_seed_counts(const ggml_tensor * w, const std::vector<int32_t> & counts) {
    pimpl->set_seed_counts(w, counts);
}

const std::vector<int32_t> * llama_moe_cache::get_seed_counts(const ggml_tensor * w) const {
    return pimpl->get_seed_counts(w);
}

void llama_moe_cache::clear_seed_counts() {
    pimpl->clear_seed_counts();
}

bool llama_moe_cache::has_seed_counts() const {
    return pimpl->has_seed_counts();
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

bool llama_moe_cache::has_device_mapping(const ggml_tensor * w) const {
    const auto it = pimpl->bindings.find(w);
    if (it == pimpl->bindings.end()) {
        return false;
    }
    // w has one binding per device; any device with a registered mapping of w counts
    for (const auto & b : it->second) {
        const auto & layer = pimpl->layers[b.il];
        if (size_t(b.ip) < layer.host_dev.size() && size_t(b.ip) < layer.experts.size() &&
                layer.experts[b.ip] == w && layer.host_dev[b.ip] != nullptr) {
            return true;
        }
    }
    return false;
}

bool llama_moe_cache::direct_io() const {
    return pimpl->reader != nullptr;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

void llama_moe_cache::warmup() {
    pimpl->warmup();
}

uint32_t llama_moe_cache::borrow_n_tokens() const {
    return pimpl->borrow_n_tokens;
}

uint32_t llama_moe_cache::borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev) {
    if (model.hparams.n_expert == 0 || ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) != SIZE_MAX) {
        return 0;
    }
    uint32_t n_tokens = (uint32_t) impl::max_batch;
    while (n_tokens > 0 && impl::offloads(dev, model.hparams.n_expert_used_max(), n_tokens)) {
        n_tokens--;
    }
    return n_tokens;
}

std::vector<ggml_backend_t> llama_moe_cache::borrow_backends() const {
    return pimpl->borrow_backends();
}

void llama_moe_cache::borrow(ggml_backend_t backend, size_t size, bool plan_only) {
    pimpl->borrow(backend, size, plan_only);
}

size_t llama_moe_cache::borrow_size(ggml_backend_dev_t dev) const {
    return pimpl->borrow_size(dev);
}

bool llama_moe_cache::borrow_active() const {
    return pimpl->borrow_active();
}

bool llama_moe_cache::borrow_asked() const {
    return pimpl->borrow_was_asked;
}

void llama_moe_cache::borrow_invalidate() {
    for (auto & d : pimpl->devices) {
        d.borrow.buf = nullptr;
    }
}

void llama_moe_cache::build_borrow(const llm_graph_context & g, bool decoder) const {
    pimpl->build_borrow(g, decoder);
}

llama_test_moe_cache_borrow_info llama_moe_cache::borrow_info(ggml_backend_dev_t dev) const {
    llama_test_moe_cache_borrow_info res = {};
    res.n_tokens = pimpl->borrow_n_tokens;
    for (const auto & d : pimpl->devices) {
        if (ggml_backend_get_device(d.backend) != dev) {
            continue;
        }
        if (d.borrow.ig >= 0) {
            res.n_layers = (int32_t) pimpl->groups[d.borrow.ig].layers.size();
        }
        res.n_fill = d.n_fill;
    }
    return res;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->hp.buf) {
        res[ggml_backend_buffer_get_type(pimpl->hp.buf.get())] += pimpl->hp.size;
    }
    if (pimpl->early.host_buf) {
        res[ggml_backend_buffer_get_type(pimpl->early.host_buf.get())] += pimpl->early.host_buf_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

size_t llama_get_memory_available() {
    return llama_moe_cache_mem_available();
}

uint32_t llama_model_moe_cache_borrow_n_tokens(const llama_model * model, ggml_backend_dev_t dev) {
    return llama_moe_cache::borrow_n_tokens(*model, dev);
}
