// SPDX-License-Identifier: AGPL-3.0-only
//
// Building the Vulkan kernels costs seconds: Shaderc turns GLSL into SPIR-V, then the driver compiles that. The drivers keep
// their part between starts, nobody kept the SPIR-V. Two helpers, without Vulkan, so that tests/test-vk-kernels.cpp needs no GPU:
//
// shader_file: the SPIR-V of earlier starts, in one file per ggml build
//   GGML_VK_KERNEL_CACHE_DIR=DIR  the folder of the files; not set: nothing is read or written
//   GGML_VK_KERNEL_CACHE=0        off, also with a folder
//   GGML_VK_KERNEL_CACHE_MIB=N    limit for one file and for all files in the folder together (default 64)
//   A file is written beside its place and renamed. Anything that is not exactly the file of this build (foreign, damaged,
//   cut off, too large) is ignored.
//
// builder: threads of low priority that build kernels before a step needs them. GGML_VK_PREPARE_KERNELS=0 turns it off.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <unistd.h>
#ifdef __linux__
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace ggml_vk_kernels {

namespace fs = std::filesystem;

static constexpr char     MAGIC[8]    = { 'G', 'G', 'V', 'K', 'S', 'P', '0', '1' };
static constexpr size_t   N_FILES     = 4; // files kept in the folder
static constexpr uint32_t SPIRV_MAGIC = 0x07230203;
static constexpr uint64_t HASH_START  = 1469598103934665603ull;

inline uint64_t hash(const void * data, size_t size, uint64_t h = HASH_START) { // FNV-1a
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < size; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

inline uint64_t hash(const std::string & s, uint64_t h = HASH_START) {
    const uint64_t n = s.size(); // the length too, so that two strings do not run together
    return hash(s.data(), s.size(), hash(&n, sizeof(n), h));
}

// a shader is known by two hashes of the text it is made of
struct shader_id {
    uint64_t a = 0, b = 0;
    bool operator==(const shader_id & o) const { return a == o.a && b == o.b; }
};
struct shader_id_hash {
    size_t operator()(const shader_id & id) const { return (size_t) id.a; }
};
using shader_map = std::unordered_map<shader_id, std::vector<uint32_t>, shader_id_hash>;

inline shader_id id_of(const std::string & text) {
    return { hash(text), hash(text, 0x9e3779b97f4a7c15ull) };
}

struct file_header {
    char     magic[8];
    uint64_t key;
    uint64_t size;     // of the data that follows
    uint64_t checksum; // of the data that follows
};
static_assert(sizeof(file_header) == 32, "no padding");

struct settings {
    fs::path dir; // empty: off
    uint64_t max_bytes = 0;
};

inline settings get_settings() {
    settings s;
    const char * on  = getenv("GGML_VK_KERNEL_CACHE");
    const char * mib = getenv("GGML_VK_KERNEL_CACHE_MIB");
    if (on != nullptr && atoi(on) == 0) {
        return s;
    }
#ifdef _WIN32
    const wchar_t * dir = _wgetenv(L"GGML_VK_KERNEL_CACHE_DIR"); // user names outside the code page
#else
    const char * dir = getenv("GGML_VK_KERNEL_CACHE_DIR");
#endif
    if (dir != nullptr && dir[0] != 0) {
        s.dir = dir;
    }
    const long long n = mib != nullptr ? atoll(mib) : 64;
    s.max_bytes = n > 0 ? (uint64_t) std::min(n, 4096ll) << 20 : 0;
    if (s.max_bytes == 0) {
        s.dir.clear();
    }
    return s;
}

inline fs::path file_path(const fs::path & dir, uint64_t key) {
    char name[64];
    snprintf(name, sizeof(name), "ggml-vk-%016llx.bin", (unsigned long long) key);
    return dir / name;
}

inline FILE * open_file(const fs::path & path, bool write) {
#ifdef _WIN32
    return _wfopen(path.c_str(), write ? L"wb" : L"rb");
#else
    return fopen(path.c_str(), write ? "wb" : "rb");
#endif
}

// one entry: the id, the number of words, the words
inline std::vector<uint8_t> pack(const shader_map & shaders) {
    size_t size = 0;
    for (const auto & [id, words] : shaders) {
        size += 24 + words.size()*sizeof(uint32_t);
    }
    std::vector<uint8_t> data(size);
    uint8_t * p = data.data();
    for (const auto & [id, words] : shaders) {
        const uint64_t head[3] = { id.a, id.b, words.size() };
        memcpy(p, head, sizeof(head));
        memcpy(p + sizeof(head), words.data(), words.size()*sizeof(uint32_t));
        p += sizeof(head) + words.size()*sizeof(uint32_t);
    }
    return data;
}

inline shader_map unpack(const std::vector<uint8_t> & data) {
    shader_map shaders;
    size_t pos = 0;
    while (pos < data.size()) {
        uint64_t head[3];
        if (data.size() - pos < sizeof(head)) {
            return {};
        }
        memcpy(head, data.data() + pos, sizeof(head));
        pos += sizeof(head);
        if (head[2] < 5 || head[2] > (data.size() - pos)/sizeof(uint32_t)) {
            return {};
        }
        std::vector<uint32_t> words((size_t) head[2]);
        memcpy(words.data(), data.data() + pos, words.size()*sizeof(uint32_t));
        pos += words.size()*sizeof(uint32_t);
        if (words[0] != SPIRV_MAGIC) {
            return {};
        }
        shaders[{ head[0], head[1] }] = std::move(words);
    }
    return shaders;
}

// the shaders in the file of this key, none if there is no file or it is not whole
inline shader_map read(const settings & s, uint64_t key) {
    if (s.dir.empty()) {
        return {};
    }
    // A refused allocation while merging the previous file must also close it.
    const auto close_file = [](FILE * f) { fclose(f); };
    std::unique_ptr<FILE, decltype(close_file)> f(open_file(file_path(s.dir, key), false), close_file);
    if (f == nullptr) {
        return {};
    }
    std::vector<uint8_t> data;
    file_header h = {};
    bool ok = fread(&h, sizeof(h), 1, f.get()) == 1 && memcmp(h.magic, MAGIC, sizeof(MAGIC)) == 0 && h.key == key && h.size <= s.max_bytes;
    if (ok) {
        // the length before the memory: the size field of a damaged file can be anything up to the limit
        std::error_code ec;
        const auto n = fs::file_size(file_path(s.dir, key), ec);
        ok = !ec && n == h.size + sizeof(h);
    }
    if (ok) {
        data.resize((size_t) h.size);
        ok = fread(data.data(), 1, data.size(), f.get()) == data.size() && hash(data.data(), data.size()) == h.checksum;
    }
    f.reset();
    return ok ? unpack(data) : shader_map();
}

enum class own_file { NO, SHADERS, TMP };

// only the names that file_path() and write() make: ggml-vk-<16 hex digits>.bin, and that with .<process>-<number>.tmp behind it
inline own_file own_name(const fs::path & path) {
    const fs::path file = path.filename();
    const auto & s = file.native(); // char or wchar_t
    size_t i = 0;
    const auto text = [&](const char * t) {
        for (; *t != 0; ++t, ++i) {
            if (i >= s.size() || s[i] != (fs::path::value_type) *t) {
                return false;
            }
        }
        return true;
    };
    const auto digits = [&](bool hex) {
        const size_t beg = i;
        while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || (hex && s[i] >= 'a' && s[i] <= 'f'))) {
            ++i;
        }
        return i - beg;
    };
    if (!text("ggml-vk-") || digits(true) != 16 || !text(".bin")) {
        return own_file::NO;
    }
    if (i == s.size()) {
        return own_file::SHADERS;
    }
    return text(".") && digits(false) > 0 && text("-") && digits(false) > 0 && text(".tmp") && i == s.size() ? own_file::TMP : own_file::NO;
}

// remove files from the oldest on, until at most N_FILES and max_bytes are left. Never the file `keep`, and no file that is not ours
inline void trim(const settings & s, const fs::path & keep) {
    struct entry { fs::file_time_type time; uint64_t size; fs::path path; };
    std::vector<entry> v;
    std::error_code ec;
    const auto now = fs::file_time_type::clock::now();
    for (fs::directory_iterator it(s.dir, ec), end; !ec && it != end; it.increment(ec)) {
        const own_file own = own_name(it->path());
        if (own == own_file::NO) {
            continue;
        }
        std::error_code e1, e2;
        const auto t = fs::last_write_time(it->path(), e1);
        const auto n = fs::file_size(it->path(), e2);
        if (e1 || e2) {
            continue;
        }
        if (own == own_file::TMP) { // left over by a process that was ended while it wrote
            if (now - t > std::chrono::hours(1)) {
                fs::remove(it->path(), e1);
            }
        } else if (it->path().filename() != keep.filename()) {
            v.push_back({ t, n, it->path() });
        }
    }
    std::sort(v.begin(), v.end(), [](const entry & a, const entry & b) { return a.time > b.time; });
    std::error_code ek;
    const auto n_keep = fs::file_size(keep, ek);
    uint64_t sum = ek ? 0 : n_keep;
    size_t   n   = 1;
    for (const auto & e : v) {
        sum += e.size;
        if (++n > N_FILES || sum > s.max_bytes) {
            fs::remove(e.path, ec);
        }
    }
}

// false: nothing was changed (off, too large, folder not writable, disk full)
inline bool write(const settings & s, uint64_t key, const shader_map & shaders) {
    if (s.dir.empty()) {
        return false;
    }
    const std::vector<uint8_t> data = pack(shaders);
    if (data.empty() || data.size() > s.max_bytes) {
        return false;
    }
    std::error_code ec;
    fs::create_directories(s.dir, ec);
    const fs::path path = file_path(s.dir, key);
    fs::path tmp = path;
#ifdef _WIN32
    const long long pid = _getpid();
#else
    const long long pid = getpid();
#endif
    static std::atomic<int> count { 0 };
    tmp += "." + std::to_string(pid) + "-" + std::to_string(count++) + ".tmp";

    file_header h = {};
    memcpy(h.magic, MAGIC, sizeof(MAGIC));
    h.key      = key;
    h.size     = data.size();
    h.checksum = hash(data.data(), data.size());

    FILE * f = open_file(tmp, true);
    if (f == nullptr) {
        return false;
    }
    bool ok = fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(data.data(), 1, data.size(), f) == data.size();
    ok = fclose(f) == 0 && ok;
    if (ok) {
        // replaces the old file, a reader sees the old or the new one. Windows refuses while another process reads the old one
        for (int i = 0; i < 20; ++i) {
            fs::rename(tmp, path, ec);
            if (!ec) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ok = !ec;
    }
    if (!ok) {
        fs::remove(tmp, ec);
        return false;
    }
    try {
        trim(s, path);
    } catch (const std::bad_alloc &) {
        // the file is there, the next save counts the others
    }
    return true;
}

// Threads that must be gone before the process ends or the backend is unloaded.
class workers {
public:
    std::mutex              mutex;
    std::condition_variable cv;
    std::atomic<bool>       stop { false };

    // The caller holds the mutex. Both building ahead and saving the file are optional.
    // If a thread cannot start, leave the file dirty for the next add or begin.
    bool start(std::function<void()> f) {
        try {
            threads.emplace_back(std::move(f));
            return true;
        } catch (const std::system_error &) {
            static const bool fallback = [] {
                const char * env = getenv("GGML_VK_WORKER_FALLBACK");
                return env == nullptr || std::strcmp(env, "0") != 0;
            }();
            if (!fallback) {
                throw;
            }
            return false;
        }
    }

    size_t size() const { return threads.size(); }

    void join() {
        if (threads.empty()) {
            return;
        }
        // when a process ends on Windows its other threads are gone already, perhaps with the lock: do not wait for it forever
        bool locked = false;
        for (int i = 0; i < 1000 && !(locked = mutex.try_lock()); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        stop = true;
        if (locked) {
            mutex.unlock();
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
        threads.clear();
        stop = false;
    }

private:
    std::vector<std::thread> threads;
};

// The shaders of this process and of the file. The file is written once no shader was added for `quiet`: a server is often
// ended without freeing its contexts.
class shader_file {
public:
    shader_file(settings set, uint64_t key, std::chrono::milliseconds quiet = std::chrono::milliseconds(3000)) :
        set(std::move(set)), key(key), quiet(quiet), shaders(read(this->set, key)), n_read(shaders.size()) {}
    ~shader_file() { w.join(); }

    bool enabled() const { return !set.dir.empty(); }
    size_t n_from_file() const { return n_read; }

    bool find(const std::string & text, std::vector<uint32_t> & words) {
        if (!enabled()) {
            return false;
        }
        const shader_id id = id_of(text);
        std::lock_guard<std::mutex> guard(w.mutex);
        const auto it = shaders.find(id);
        if (it == shaders.end()) {
            return false;
        }
        used.insert(id);
        words = it->second;
        return true;
    }

    void add(const std::string & text, const std::vector<uint32_t> & words) {
        if (!enabled() || words.size() < 5) {
            return;
        }
        const shader_id id = id_of(text);
        std::vector<uint32_t> copy = words; // before the entry: one without words would spoil the file
        std::lock_guard<std::mutex> guard(w.mutex);
        used.insert(id);
        shaders[id] = std::move(copy);
        dirty = true;
        last  = std::chrono::steady_clock::now();
        if (users > 0 && w.size() == 0) {
            w.start([this] { run(); });
        }
        w.cv.notify_all();
    }

    // a context begins or ends. The last end writes what is not written yet
    void begin() {
        std::lock_guard<std::mutex> guard(users_mutex);
        std::lock_guard<std::mutex> g(w.mutex);
        users++;
        dirty = dirty || unsaved;
        if (dirty && w.size() == 0) {
            w.start([this] { run(); });
        }
    }
    void end() {
        std::lock_guard<std::mutex> guard(users_mutex);
        {
            std::lock_guard<std::mutex> g(w.mutex);
            if (--users > 0) {
                return;
            }
        }
        w.join();
    }
    void at_exit() { w.join(); }

private:
    void run() {
        std::unique_lock<std::mutex> lock(w.mutex);
        while (true) {
            w.cv.wait(lock, [&] { return w.stop || dirty; });
            while (!w.stop && std::chrono::steady_clock::now() < last + quiet) {
                w.cv.wait_for(lock, quiet);
            }
            if (!dirty && !unsaved) {
                return;
            }
            const bool last_try = w.stop;
            dirty   = false;
            unsaved = false;
            try {
                shader_map out = shaders;
                const auto keep = used;
                lock.unlock();
                save(out, keep);
                lock.lock();
            } catch (const std::bad_alloc &) {
                // Saving is optional: the shaders stay in memory. The next one that is added, or the last end, tries again with all of them.
                // One that was added during this save has set dirty already.
                static const bool fallback = [] {
                    const char * env = getenv("GGML_VK_SAVE_FALLBACK");
                    return env == nullptr || std::strcmp(env, "0") != 0;
                }();
                if (!fallback) {
                    throw;
                }
                if (!lock.owns_lock()) {
                    lock.lock();
                }
                unsaved = true;
                if (last_try) {
                    return; // the next begin starts a thread for them
                }
            }
        }
    }

    void save(shader_map & out, const std::unordered_set<shader_id, shader_id_hash> & keep) {
        // what another process wrote since
        for (auto & [id, words] : read(set, key)) {
            out.emplace(id, words);
        }
        if (!write(set, key, out)) {
            // too large: only what this process used
            for (auto it = out.begin(); it != out.end();) {
                it = keep.count(it->first) ? std::next(it) : out.erase(it);
            }
            write(set, key, out);
        }
    }

    const settings set;
    const uint64_t key;
    const std::chrono::milliseconds quiet;

    std::mutex users_mutex; // held while the thread is ended
    int        users = 0;

    // under w.mutex
    shader_map shaders;
    std::unordered_set<shader_id, shader_id_hash> used;
    bool dirty   = false; // shaders to write
    bool unsaved = false; // a save failed, the shaders of it are not in the file
    std::chrono::steady_clock::time_point last;
    const size_t n_read;

    workers w;
};

inline void lower_thread_priority() {
#if defined(_WIN32)
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__) && defined(SYS_gettid)
    setpriority(PRIO_PROCESS, (id_t) syscall(SYS_gettid), 10);
#endif
}

class builder {
public:
    explicit builder(size_t n_threads) : n_threads(n_threads) {}
    ~builder() { at_exit(); }

    bool enabled() const { return n_threads > 0; }

    // jobs of a lower rank are done first. Dropped when no context is there. A job must not throw
    void add(int group, int rank, std::function<void()> job) {
        if (!enabled()) {
            return;
        }
        std::lock_guard<std::mutex> guard(w.mutex);
        if (users == 0) {
            return;
        }
        const auto queued = jobs.emplace(rank, std::make_pair(group, std::move(job)));
        n_jobs = jobs.size();
        if (w.size() < std::min(n_threads, jobs.size() + n_busy)) {
            if (!w.start([this] { run(); }) && w.size() == 0) {
                // No worker can take this job. Drop its captures after unlocking.
                // A step that needs the pipeline will build it on demand.
                job = std::move(queued->second.second);
                jobs.erase(queued);
                n_jobs = jobs.size();
                return;
            }
        }
        w.cv.notify_one();
    }

    // a step needs this group now: its jobs come first
    void hurry(int group) {
        if (n_jobs > 0) {
            urgent = group;
        }
    }

    size_t n_open() const { return n_jobs; }

    // a context begins or ends. The last end waits for the kernels in work and drops the others
    void begin() {
        std::lock_guard<std::mutex> guard(users_mutex);
        std::lock_guard<std::mutex> g(w.mutex);
        users++;
    }
    void end() {
        std::lock_guard<std::mutex> guard(users_mutex);
        std::multimap<int, std::pair<int, std::function<void()>>> dropped;
        {
            std::lock_guard<std::mutex> g(w.mutex);
            if (--users > 0) {
                return;
            }
            dropped.swap(jobs);
            n_jobs = 0;
        }
        w.join();
    }
    void at_exit() { w.join(); }

private:
    void run() {
        lower_thread_priority();
        std::unique_lock<std::mutex> lock(w.mutex);
        while (true) {
            w.cv.wait(lock, [&] { return w.stop || !jobs.empty(); });
            if (w.stop) {
                return;
            }
            auto it = std::find_if(jobs.begin(), jobs.end(), [&](const auto & j) { return j.second.first == urgent; });
            if (it == jobs.end()) {
                it = jobs.begin();
            }
            std::function<void()> job = std::move(it->second.second);
            jobs.erase(it);
            n_jobs = jobs.size();
            n_busy++;
            lock.unlock();
            job();
            job = nullptr; // what it holds is freed without the lock
            lock.lock();
            n_busy--;
        }
    }

    const size_t n_threads;

    std::mutex users_mutex; // held while the threads are ended
    int        users = 0;

    std::multimap<int, std::pair<int, std::function<void()>>> jobs; // under w.mutex
    size_t              n_busy = 0;
    std::atomic<size_t> n_jobs { 0 };
    std::atomic<int>    urgent { -1 };

    workers w;
};

} // namespace ggml_vk_kernels
