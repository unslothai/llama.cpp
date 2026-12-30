// SPDX-License-Identifier: AGPL-3.0-only
#include "staged-copy.h"

#if !defined(GGML_USE_MUSA)

#include "common-context.cuh"

#include <algorithm>
#include <condition_variable>
#include <cctype>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <emmintrin.h>
#endif

// A direct copy between the card and pageable host memory leaves that memory registered with the driver for as long as it is mapped. From then on the
// driver stops all queues of the process whenever the kernel changes one of those pages: when it packs them into huge pages, when they are given back,
// when they are reclaimed. A checkpoint of 200 MiB stopped the card for 0.1 to 0.2 s that way, and for seconds when the RAM was short.
// Copies through a pinned buffer that stays never register the caller's memory.
// On an R9700 behind Thunderbolt (Linux, IOMMU on) every saved chat that came back from RAM was followed by wrong K/V values and "non-finite logits"
// (unslothai/unsloth#24619). Never seen on a card in a slot. The direct copies are the likely cause, so such cards use the buffer for single tensors too.
// Saved chats use it on every card but RDNA2 (RX 6000): on an R9700 a save took 74 ms instead of 121 and a restore 52 instead of 94, on a Radeon PRO
// W6800 it was slower than the direct copy. Loading a model stays as it was.
//
// NVIDIA: batch-copy.cu pins the memory of the whole chat for each save and restore. With 4 KiB pages that is a large part of the time. On an RTX 4090
// saves of 436 MiB in llama-server took 116 ms this way instead of 173, and restores of 47,400 tokens 88 ms instead of 161 (medians).

static constexpr int    STAGED_N_SLOTS   = 4;
static constexpr size_t STAGED_MIN_BYTES = 64*1024; // a single copy of less than this goes through the runtime's own buffer
static constexpr int    STAGED_MAX_THREADS = 4;

#ifdef GGML_USE_HIP
// Linux marks a PCI device below an external port (Thunderbolt, USB4) as removable
static bool staged_card_is_external(const int device) {
#ifdef __linux__
    char id[32] = {};
    if (hipDeviceGetPCIBusId(id, sizeof(id), ggml_cuda_info().devices[device].physical_device) != hipSuccess) {
        return false;
    }
    std::string bus = id; // sysfs writes the hexadecimal digits small
    std::transform(bus.begin(), bus.end(), bus.begin(), [](unsigned char c) { return (char) tolower(c); });
    std::ifstream file("/sys/bus/pci/devices/" + bus + "/removable");
    std::string   word;
    return (file >> word) && word == "removable";
#else
    GGML_UNUSED(device);
    return false;
#endif
}
#endif

bool ggml_cuda_staged_copy_enabled(const int device, const bool many) {
#ifdef GGML_USE_HIP
    static const int mode = [] {
        const char * e = getenv("GGML_HIP_STAGED_COPY");
        return getenv("GGML_CUDA_NO_PINNED") != nullptr ? 0 : e != nullptr && *e != 0 ? (atoi(e) != 0 ? 1 : 0) : -1;
    }();
    if (mode >= 0) {
        return mode == 1;
    }
#ifdef __linux__
    if (many && !GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[device].cc)) {
        return true;
    }
#endif
    static const std::vector<bool> external = [] {
        std::vector<bool> res;
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
            res.push_back(staged_card_is_external(i));
        }
        return res;
    }();
    return device >= 0 && (size_t) device < external.size() && external[device];
#else
    GGML_UNUSED(device);
    GGML_UNUSED(many);
    return false;
#endif
}

bool ggml_cuda_staged_copy_state_enabled() {
#if !defined(GGML_USE_HIP) && defined(__linux__) && defined(__x86_64__)
    static const bool res = [] {
        const char * e = getenv("GGML_CUDA_STAGED_COPY");
        // fewer threads than STAGED_MAX_THREADS move the data slower than the card reads pinned memory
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

// Slot to the caller's memory, past the processor's cache. A normal copy reads each line of the target before it writes it. The card has just written the
// slot to RAM, so that is a quarter of all traffic. Ryzen 7 5700X: 436 MiB into memory that is there took 47 ms instead of 66 with memcpy.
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

bool ggml_cuda_staged_copy(const int device, const bool to_host, const ggml_cuda_staged_seg * segs, const size_t n_segs, const bool many) {
    if (!ggml_cuda_staged_copy_enabled(device, many) && !(many && ggml_cuda_staged_copy_state_enabled())) {
        return false;
    }
    size_t total = 0;
    const char * host = nullptr;
    for (size_t i = 0; i < n_segs; ++i) {
        total += segs[i].size;
        host   = host == nullptr && segs[i].size > 0 ? segs[i].host : host;
    }
    // several small pieces that are given to the runtime before one wait can also read old bytes of its buffer (ROCm/rocm-systems#14886)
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

    // cut the segments into slots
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

    // This thread gives the copies to the card, in order. The others move the data between the slots and the caller's memory.
    //   to the host: card -> slot (event), slot -> host
    //   to the card: host -> slot, slot -> card (event)
    std::mutex              m;
    std::condition_variable cv;
    std::vector<char>       issued(n_fill, 0); // the copy of the card is in the stream
    std::vector<char>       moved (n_fill, 0); // the processor has moved the data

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
    const auto work = [&](const int ith, const int nth, const bool set_device) {
        if (set_device) {
            ggml_cuda_set_device(device);
        }
        for (size_t f = ith; f < n_fill; f += nth) {
            {
                // to the host: the card's copy into this slot is under way. to the card: the slot's last copy is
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

    const int nth = std::max(1, std::min<int>({ STAGED_MAX_THREADS, (int) std::thread::hardware_concurrency()/2, (int) n_fill/2 }));
    std::vector<std::thread> threads;
    if (n_fill > 1) {
        for (int i = 0; i < nth; ++i) {
            threads.emplace_back(work, i, nth, true);
        }
    } else if (!to_host) {
        work(0, 1, false);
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
        work(0, 1, false);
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

bool ggml_cuda_staged_copy_state_enabled() {
    return false;
}

bool ggml_cuda_staged_copy(int, bool, const ggml_cuda_staged_seg *, size_t, bool) {
    return false;
}

#endif
