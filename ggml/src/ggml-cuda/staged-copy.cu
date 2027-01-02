// SPDX-License-Identifier: AGPL-3.0-only
#include "staged-copy.h"

#if !defined(GGML_USE_MUSA)

#include "common-context.cuh"
#ifdef GGML_USE_HIP
#include "pcie-link.h"
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#if defined(__x86_64__)
#include <emmintrin.h>
#endif

// A direct copy leaves pageable memory registered with the driver, which then stops all queues whenever the kernel moves or reclaims those pages.
// On an R9700 behind Thunderbolt every saved chat that came back that way was followed by wrong K/V values (unslothai/unsloth#24619), cause not proven.
// NVIDIA: batch-copy.cu would pin the memory of the whole chat for each save and restore, page by page.

static constexpr int    STAGED_N_SLOTS   = 4;
static constexpr size_t STAGED_MIN_BYTES = 64*1024; // a single copy of less than this goes through the runtime's own buffer
static constexpr int    STAGED_MAX_THREADS = 4;

#ifdef GGML_USE_HIP
// PCIe 3.0 x4 has 3.9 GB/s. Thunderbolt and USB4 are no faster, and not every kernel marks a card behind them as removable.
static constexpr double STAGED_SLOW_LINK_GBPS = 4.0;
static constexpr size_t STAGED_SMALL_WRITE = 16*1024; // GPU_FORCE_BLIT_COPY_SIZE of ROCm

static ggml_pcie_link staged_link(const int device) {
#ifdef __linux__
    char id[32] = {};
    if (hipDeviceGetPCIBusId(id, sizeof(id), ggml_cuda_info().devices[device].physical_device) != hipSuccess) {
        return {};
    }
    std::string bus = id; // sysfs writes the hexadecimal digits small
    std::transform(bus.begin(), bus.end(), bus.begin(), [](unsigned char c) { return (char) tolower(c); });
    return ggml_pcie_link_read(bus);
#else
    GGML_UNUSED(device);
    return {};
#endif
}
#endif

#ifdef GGML_USE_HIP
// 1: every copy, 0: none, -1: the link decides
static int staged_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_HIP_STAGED_COPY");
        return getenv("GGML_CUDA_NO_PINNED") != nullptr ? 0 : e != nullptr && *e != 0 ? (atoi(e) != 0 ? 1 : 0) : -1;
    }();
    return mode;
}
#endif

bool ggml_cuda_staged_copy_enabled(const int device, const bool many) {
#ifdef GGML_USE_HIP
    const int mode = staged_mode();
    if (mode >= 0) {
        return mode == 1;
    }
    static const std::vector<ggml_pcie_link> links = [] {
        std::vector<ggml_pcie_link> res;
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
            res.push_back(staged_link(i));
        }
        return res;
    }();
    if (device < 0 || (size_t) device >= links.size()) {
        return false;
    }
    const ggml_pcie_link & link = links[device];
    return link.external || (many && link.gbps > 0.0 && link.gbps < STAGED_SLOW_LINK_GBPS && !GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[device].cc));
#else
    GGML_UNUSED(device);
    GGML_UNUSED(many);
    return false;
#endif
}

size_t ggml_cuda_staged_copy_write_max(const int device) {
    if (ggml_cuda_staged_copy_enabled(device, true)) {
        return SIZE_MAX;
    }
#if defined(GGML_USE_HIP) && defined(__linux__)
    // ROCm 10.0 and 10.1 on RDNA3: of several small direct writes before one wait, a later one can read old bytes of the runtime's buffer (ROCm/rocm-systems#14886)
    if (staged_mode() < 0 && !GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[device].cc)) {
        return STAGED_SMALL_WRITE;
    }
#endif
    return 0;
}

bool ggml_cuda_staged_copy_state_enabled() {
#if !defined(GGML_USE_HIP) && defined(__linux__) && defined(__x86_64__)
    static const bool res = [] {
        const char * e = getenv("GGML_CUDA_STAGED_COPY");
        // with fewer threads the processor moves the data slower than the card reads pinned memory
        return getenv("GGML_CUDA_NO_PINNED") == nullptr && (e != nullptr && *e != 0 ? atoi(e) != 0 : std::thread::hardware_concurrency() >= 2*STAGED_MAX_THREADS);
    }();
    return res;
#else
    return false;
#endif
}

#ifdef GGML_USE_HIP
#define STAGED_ENV "GGML_HIP_STAGED_COPY"
#else
#define STAGED_ENV "GGML_CUDA_STAGED_COPY"
#endif

// a quarter of the buffer: GGML_HIP_STAGED_COPY_MIB or GGML_CUDA_STAGED_COPY_MIB for all of it (default 8)
static size_t staged_slot_size() {
    static const size_t size = [] {
        const char * e = getenv(STAGED_ENV "_MIB");
        return (size_t) std::min(256, std::max(1, e != nullptr && *e != 0 ? atoi(e) : 8))*1024*1024/STAGED_N_SLOTS;
    }();
    return size;
}

namespace {

struct staged_state {
    std::mutex   mutex; // one copy at a time
    char *       buf = nullptr;
    bool         failed = false;
    bool         ready[GGML_CUDA_MAX_DEVICES] = {};
    cudaEvent_t  events[GGML_CUDA_MAX_DEVICES][STAGED_N_SLOTS] = {};

    bool init(const int device) {
        if (failed) {
            return false;
        }
        if (buf == nullptr && cudaMallocHost((void **) &buf, STAGED_N_SLOTS*staged_slot_size()) != cudaSuccess) {
            (void) cudaGetLastError();
            buf    = nullptr;
            failed = true;
            return false;
        }
        if (!ready[device]) {
            for (cudaEvent_t & event : events[device]) {
                CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
            ready[device] = true;
        }
        return true;
    }
};

// past the processor's cache: a normal copy reads each line of the target before it writes it
void staged_copy_to_host(char * dst, const char * src, size_t size) {
#if !defined(GGML_USE_HIP) && defined(__x86_64__)
    if (size >= 4096) {
        const size_t head = -(uintptr_t) dst & 63;
        memcpy(dst, src, head);
        dst += head, src += head, size -= head;
        for (; size >= 64; dst += 64, src += 64, size -= 64) {
            const __m128i a = _mm_loadu_si128((const __m128i *) src + 0);
            const __m128i b = _mm_loadu_si128((const __m128i *) src + 1);
            const __m128i c = _mm_loadu_si128((const __m128i *) src + 2);
            const __m128i d = _mm_loadu_si128((const __m128i *) src + 3);
            _mm_stream_si128((__m128i *) dst + 0, a);
            _mm_stream_si128((__m128i *) dst + 1, b);
            _mm_stream_si128((__m128i *) dst + 2, c);
            _mm_stream_si128((__m128i *) dst + 3, d);
        }
        _mm_sfence();
    }
#endif
    memcpy(dst, src, size);
}

// what one filled slot holds
struct staged_part {
    char * dev;
    char * host;
    size_t offset; // in the slot
    size_t size;
};

} // namespace

bool ggml_cuda_staged_overlaps(const ggml_cuda_staged_seg * segs, const size_t n_segs, const bool host) {
    std::vector<std::pair<const char *, const char *>> ranges;
    ranges.reserve(n_segs);
    for (size_t i = 0; i < n_segs; ++i) {
        if (segs[i].size > 0) {
            const char * p = host ? segs[i].host : segs[i].dev;
            ranges.emplace_back(p, p + segs[i].size);
        }
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            return true;
        }
    }
    return false;
}

bool ggml_cuda_staged_copy(const int device, const bool to_host, const ggml_cuda_staged_seg * segs, const size_t n_segs, const bool many) {
    if (!ggml_cuda_staged_copy_enabled(device, many) && !(many && (ggml_cuda_staged_copy_state_enabled() || (!to_host && ggml_cuda_staged_copy_write_max(device) > 0)))) {
        return false;
    }
    size_t total = 0;
    const char * host = nullptr;
    for (size_t i = 0; i < n_segs; ++i) {
        total += segs[i].size;
        host   = host == nullptr && segs[i].size > 0 ? segs[i].host : host;
    }
    if (total == 0 || (total < STAGED_MIN_BYTES && n_segs == 1)) {
        return false;
    }
    cudaPointerAttributes attr = {};
    if (cudaPointerGetAttributes(&attr, host) != cudaSuccess) {
        (void) cudaGetLastError();
    } else if (attr.type == cudaMemoryTypeHost && attr.devicePointer != nullptr) {
        return false; // pinned already
    }

    static staged_state & st = *new staged_state; // never destroyed: copies may still come from static destructors
    std::lock_guard<std::mutex> guard(st.mutex);
    if (!st.init(device)) {
        return false;
    }
    cudaStream_t stream = cudaStreamPerThread; // the one of the direct copies: a stream of its own costs RAM for another queue
    const size_t slot_size = staged_slot_size();

    std::vector<staged_part> parts;
    std::vector<size_t>      slot_begin = { 0 }; // first part of each slot
    size_t used = 0;
    for (size_t i = 0; i < n_segs; ++i) {
        for (size_t done = 0; done < segs[i].size;) {
            if (used == slot_size) {
                slot_begin.push_back(parts.size());
                used = 0;
            }
            const size_t n = std::min(segs[i].size - done, slot_size - used);
            parts.push_back({ segs[i].dev + done, segs[i].host + done, used, n });
            used += n;
            done += n;
        }
    }
    slot_begin.push_back(parts.size());
    const size_t n_fill = slot_begin.size() - 1;

    // this thread gives the copies to the card in order, the others move the data between the slots and the caller's memory
    std::mutex              m;
    std::condition_variable cv;
    std::vector<char>       issued(n_fill, 0); // the copy of the card is in the stream
    std::vector<char>       moved (n_fill, 0); // the processor has moved the data
    std::atomic<size_t>     next { 0 };        // taken in order, so any number of threads gets through

    const auto move = [&](const size_t f) {
        char * slot = st.buf + (f % STAGED_N_SLOTS)*slot_size;
        for (size_t p = slot_begin[f]; p < slot_begin[f + 1]; ++p) {
            if (to_host) {
                staged_copy_to_host(parts[p].host, slot + parts[p].offset, parts[p].size);
            } else {
                memcpy(slot + parts[p].offset, parts[p].host, parts[p].size);
            }
        }
    };
    const auto wait_card = [&](const size_t f) {
        CUDA_CHECK(cudaEventSynchronize(st.events[device][f % STAGED_N_SLOTS]));
    };
    const auto work = [&](const bool set_device) {
        if (set_device) {
            ggml_cuda_set_device(device);
        }
        for (size_t f; (f = next.fetch_add(1)) < n_fill;) {
            {
                std::unique_lock<std::mutex> lock(m);
                cv.wait(lock, [&] { return to_host ? issued[f] != 0 : f < (size_t) STAGED_N_SLOTS || issued[f - STAGED_N_SLOTS] != 0; });
            }
            if (to_host || f >= (size_t) STAGED_N_SLOTS) {
                wait_card(f);
            }
            move(f);
            {
                std::lock_guard<std::mutex> lock(m);
                moved[f] = 1;
            }
            cv.notify_all();
        }
    };

    int nth = std::max(1, std::min<int>({ STAGED_MAX_THREADS, (int) std::thread::hardware_concurrency()/2, (int) n_fill/2 }));
    if (to_host && nth > 1 && ggml_cuda_staged_overlaps(segs, n_segs, true)) {
        nth = 1; // the last piece wins, as with the direct copies
    }
    std::vector<std::thread> threads;
    if (n_fill > 1) {
        try {
            for (int i = 0; i < nth; ++i) {
                threads.emplace_back(work, true);
            }
        } catch (const std::system_error &) { // a limit of the user or of the container
            if (threads.empty()) {
                return false;
            }
            nth = (int) threads.size();
        }
    } else if (!to_host) {
        work(false);
    }
    for (size_t f = 0; f < n_fill; ++f) {
        {
            std::unique_lock<std::mutex> lock(m);
            cv.wait(lock, [&] { return to_host ? f < (size_t) STAGED_N_SLOTS || moved[f - STAGED_N_SLOTS] != 0 : moved[f] != 0; });
        }
        char * slot = st.buf + (f % STAGED_N_SLOTS)*slot_size;
        for (size_t p = slot_begin[f]; p < slot_begin[f + 1];) {
            // neighbours on the card are one copy
            size_t q = p + 1;
            size_t n = parts[p].size;
            while (q < slot_begin[f + 1] && parts[q].dev == parts[p].dev + n) {
                n += parts[q++].size;
            }
            if (to_host) {
                CUDA_CHECK(cudaMemcpyAsync(slot + parts[p].offset, parts[p].dev, n, cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(parts[p].dev, slot + parts[p].offset, n, cudaMemcpyHostToDevice, stream));
            }
            p = q;
        }
        CUDA_CHECK(cudaEventRecord(st.events[device][f % STAGED_N_SLOTS], stream));
        {
            std::lock_guard<std::mutex> lock(m);
            issued[f] = 1;
        }
        cv.notify_all();
    }
    if (n_fill == 1 && to_host) {
        work(false);
    }
    for (std::thread & t : threads) {
        t.join();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    static bool logged = false; // under the lock
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: copies through a pinned buffer (" STAGED_ENV "=0 turns it off): engaged (%s, %zu pieces, %.1f MiB, %d threads)\n", __func__, to_host ? "to the host" : "to the card", n_segs, total/1024.0/1024.0, nth);
    }
    return true;
}

#else

bool ggml_cuda_staged_copy_enabled(int, bool) {
    return false;
}

size_t ggml_cuda_staged_copy_write_max(int) {
    return 0;
}

bool ggml_cuda_staged_overlaps(const ggml_cuda_staged_seg *, size_t, bool) {
    return false;
}

bool ggml_cuda_staged_copy_state_enabled() {
    return false;
}

bool ggml_cuda_staged_copy(int, bool, const ggml_cuda_staged_seg *, size_t, bool) {
    return false;
}

#endif
