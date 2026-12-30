// SPDX-License-Identifier: AGPL-3.0-only
// The Vulkan backend's shader file (whole files come back, anything else is ignored) and its kernel builder. No GPU needed.
#include "../ggml/src/ggml-vulkan/ggml-vulkan-kernels.h"

#include <fstream>
#include <new>

#ifdef __linux__
#include <sys/resource.h>
#include <sys/wait.h>
#endif

using namespace ggml_vk_kernels;

// memory runs out for the threads of the backend, not for this test
static thread_local bool  is_test_thread = false;
static std::atomic<bool>  refuse_memory { false };
static std::atomic<int>   n_refused { 0 };

#ifdef __GNUC__
#define NOINLINE __attribute__((noinline)) // gcc takes an inlined free() for a mismatch
#else
#define NOINLINE
#endif
NOINLINE void * operator new(size_t size) {
    if (refuse_memory && !is_test_thread && size >= 1000) {
        n_refused++;
        throw std::bad_alloc();
    }
    if (void * p = malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
NOINLINE void * operator new(size_t size, const std::nothrow_t &) noexcept { return malloc(size ? size : 1); }
NOINLINE void operator delete(void * p) noexcept { free(p); }
NOINLINE void operator delete(void * p, const std::nothrow_t &) noexcept { free(p); }
NOINLINE void operator delete(void * p, size_t) noexcept { free(p); }

static int n_fail = 0;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #x); n_fail++; } } while (0)

static std::vector<uint32_t> make(size_t n, uint32_t seed) {
    std::vector<uint32_t> d(n);
    for (size_t i = 0; i < n; ++i) {
        d[i] = (uint32_t) i*2654435761u + seed;
    }
    d[0] = SPIRV_MAGIC;
    return d;
}

static shader_map shaders(int n, size_t words, uint32_t seed) {
    shader_map m;
    for (int i = 0; i < n; ++i) {
        m[id_of("shader " + std::to_string(i))] = make(words + (size_t) i, seed + (uint32_t) i);
    }
    return m;
}

static std::vector<char> slurp(const fs::path & p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static void spit(const fs::path & p, const std::vector<char> & d) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(d.data(), (std::streamsize) d.size());
}

static size_t count(const fs::path & dir, const char * ext) {
    size_t n = 0;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        n += e.path().extension() == ext;
    }
    return n;
}

static void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

// files of the user in the folder of the cache, with names that look like ours. All are old, and the folder has too many files
static void test_foreign_files(settings s) {
    std::error_code ec;
    fs::create_directories(s.dir, ec);
    const auto old = fs::file_time_type::clock::now() - std::chrono::hours(48);
    const std::vector<std::string> foreign = { "ggml-vk-notes.tmp", "ggml-vk-backup.bin", "ggml-vk-0123456789abcdef.bin.bak", "ggml-vk-0123456789abcdeg.bin",
        "ggml-vk-0123456789abcdef0.bin", "ggml-vk-0123456789abcdef.tmp", "ggml-vk-.bin", "ggml-vk-0123456789abcdef.bin.1-x.tmp", "keep.bin" };
    const std::string left = "ggml-vk-0123456789abcdef.bin.123-4.tmp"; // by a process that was ended
    for (const auto & name : foreign) {
        spit(s.dir/name, { 'm', 'i', 'n', 'e' });
        fs::last_write_time(s.dir/name, old, ec);
    }
    spit(s.dir/left, { 'x' });
    fs::last_write_time(s.dir/left, old, ec);
    for (uint64_t key = 1; key <= N_FILES + 3; ++key) {
        CHECK(write(s, key, shaders(2, 100, 1)));
        sleep_ms(20);
    }
    for (const auto & name : foreign) {
        CHECK(fs::exists(s.dir/name));
    }
    CHECK(!fs::exists(s.dir/left));
    size_t n_own = 0;
    for (const auto & e : fs::directory_iterator(s.dir, ec)) {
        n_own += std::find(foreign.begin(), foreign.end(), e.path().filename().string()) == foreign.end();
    }
    CHECK(n_own == N_FILES);
}

static void test_file(settings s) {
    std::error_code ec;
    const uint64_t key = 0x1234;
    const auto a = shaders(10, 1000, 1);
    const auto b = shaders(5, 2000, 2);

    // no folder yet, then a round trip, then a replacement
    CHECK(read(s, key).empty());
    CHECK(write(s, key, a) && read(s, key) == a);
    CHECK(write(s, key, b) && read(s, key) == b);
    CHECK(count(s.dir, ".bin") == 1 && count(s.dir, ".tmp") == 0);

    // the file of another build, also under this name
    CHECK(read(s, key + 1).empty());
    fs::copy_file(file_path(s.dir, key), file_path(s.dir, key + 1), ec);
    CHECK(!ec && read(s, key + 1).empty());
    fs::remove(file_path(s.dir, key + 1), ec);

    // damaged: every byte of the headers, a sample of the data, each cut, longer than it says, empty
    const auto good = slurp(file_path(s.dir, key));
    size_t n_seen = 0;
    for (size_t i = 0; i < good.size(); i += i < 80 ? 1 : 997) {
        auto d = good;
        d[i] ^= 0x10;
        spit(file_path(s.dir, key), d);
        n_seen += !read(s, key).empty();
    }
    for (size_t n : { (size_t) 0, (size_t) 7, (size_t) 31, (size_t) 32, (size_t) 63, good.size() - 1 }) {
        spit(file_path(s.dir, key), std::vector<char>(good.begin(), good.begin() + (long) n));
        n_seen += !read(s, key).empty();
    }
    auto longer = good;
    longer.push_back(0);
    spit(file_path(s.dir, key), longer);
    n_seen += !read(s, key).empty();
    CHECK(n_seen == 0);
    // and a damaged file is replaced by the next write
    CHECK(write(s, key, a) && read(s, key) == a);

    // entries that do not fit their data, though the checksum of the file is right
    std::vector<uint8_t> data = pack(a);
    CHECK(unpack(data) == a);
    for (uint64_t n : { (uint64_t) 0, (uint64_t) 4, (uint64_t) data.size(), UINT64_MAX, UINT64_MAX/4 + 7 }) {
        auto d = data;
        memcpy(d.data() + 16, &n, sizeof(n));
        CHECK(unpack(d).empty());
    }
    data.resize(data.size() - 1);
    CHECK(unpack(data).empty());

    // too large: neither written nor read
    CHECK(!write(s, key, shaders(1, 300000, 3)) && read(s, key) == a);
    settings tiny = s;
    tiny.max_bytes = 1000;
    CHECK(read(tiny, key).empty());

    // off, and a folder that cannot be made
    settings off;
    CHECK(!write(off, key, a) && read(off, key).empty());
    settings bad = s;
    bad.dir = file_path(s.dir, key) / "x";
    CHECK(!write(bad, key, a) && read(bad, key).empty());

    // bounded: many builds leave N_FILES files at most and never more than the limit, the newest stays, other files stay
    spit(s.dir / "keep.bin", { 'x' });
    for (uint64_t k = 1; k <= 10; ++k) {
        CHECK(write(s, k, b) && read(s, k) == b);
        sleep_ms(15);
    }
    CHECK(count(s.dir, ".bin") == N_FILES + 1);
    CHECK(!read(s, 10).empty() && read(s, 1).empty());
    settings tight = s;
    tight.max_bytes = 50000;
    CHECK(write(tight, 21, a) && count(s.dir, ".bin") == 2 && read(s, 21) == a);
    CHECK(fs::exists(s.dir / "keep.bin"));

    // several processes at once: every reader sees nothing or one whole file
    std::vector<std::thread> t;
    std::atomic<int> n_bad{0};
    for (int i = 0; i < 4; ++i) {
        t.emplace_back([&, i] {
            for (int j = 0; j < 50; ++j) {
                write(s, key, i % 2 ? a : b);
                const auto r = read(s, key);
                n_bad += !(r.empty() || r == a || r == b);
            }
        });
    }
    for (auto & x : t) {
        x.join();
    }
    const auto last = read(s, key);
    CHECK(n_bad == 0 && (last == a || last == b) && count(s.dir, ".tmp") == 0);
}

static void test_shader_file(const settings & s) {
    const auto quiet = std::chrono::milliseconds(100);
    const auto x = make(500, 7), y = make(600, 8), z = make(700, 9);
    std::vector<uint32_t> w;
    {
        shader_file f(s, 77, quiet);
        CHECK(f.enabled() && f.n_from_file() == 0 && !f.find("x", w));
        f.add("early", y); // before a context is there: written with the next one
        CHECK(count(s.dir, ".bin") == 0);
        f.begin();
        f.add("x", x);
        CHECK(f.find("x", w) && w == x);
        sleep_ms(600); // written without an end, as for a server that is killed
        CHECK(read(s, 77).size() == 2);
        f.begin();
        f.end();
        f.add("y", y);
        f.end(); // the last context: written at once
        CHECK(read(s, 77).size() == 3);
    }
    {
        // two processes: each keeps what the other wrote
        shader_file f(s, 77, quiet), g(s, 77, quiet);
        CHECK(f.n_from_file() == 3 && f.find("x", w) && w == x && !f.find("z", w));
        f.begin();
        g.begin();
        f.add("z", z);
        g.add("v", z);
        f.end();
        g.end();
        CHECK(read(s, 77).size() == 5);
        // nothing new: the file is not touched
        const auto t = fs::last_write_time(file_path(s.dir, 77));
        sleep_ms(20);
        f.begin();
        f.end();
        CHECK(fs::last_write_time(file_path(s.dir, 77)) == t);
    }
    {
        // over the limit: what this process used stays
        settings tight = s;
        tight.max_bytes = 8000;
        shader_file f(tight, 77, quiet);
        CHECK(f.n_from_file() == 0); // 5 shaders are over this limit
        shader_file g(s, 77, quiet);
        CHECK(g.n_from_file() == 5);
    }
    {
        settings limit = s;
        limit.max_bytes = file_size(file_path(s.dir, 77)); // room for no other
        shader_file f(limit, 77, quiet);
        CHECK(f.n_from_file() == 5 && f.find("x", w));
        f.begin();
        f.add("new", y);
        f.end();
        CHECK(read(s, 77).size() == 2);
    }
    {
        shader_file f(settings(), 77, quiet);
        f.begin();
        f.add("x", x);
        CHECK(!f.enabled() && !f.find("x", w));
        f.end();
    }
}

static void test_builder() {
    std::atomic<int> n{0};
    builder off(0);
    off.begin();
    off.add(1, 0, [&] { n++; });
    off.end();
    CHECK(!off.enabled() && n == 0);

    builder b(3);
    b.add(1, 0, [&] { n++; }); // no context: dropped
    sleep_ms(20);
    CHECK(n == 0 && b.n_open() == 0);

    b.begin();
    b.begin();
    for (int i = 0; i < 100; ++i) {
        b.add(i % 7, i % 5, [&] { n++; });
    }
    b.end(); // not the last one
    for (int i = 0; i < 500 && n < 100; ++i) {
        sleep_ms(10);
    }
    CHECK(n == 100 && b.n_open() == 0);
    b.end();

    // the last end waits for the jobs in work and drops the others; the builder can be used again
    for (int round = 0; round < 3; ++round) {
        std::atomic<int> n_begun{0}, n_done{0};
        auto held = std::make_shared<int>(1);
        b.begin();
        for (int i = 0; i < 50; ++i) {
            b.add(0, 0, [&, held] { n_begun++; sleep_ms(30); n_done++; });
        }
        sleep_ms(10);
        b.end();
        CHECK(n_begun == n_done && n_done <= 6 && b.n_open() == 0 && held.use_count() == 1);
    }

    // one thread: by rank, and the group in a hurry first
    builder one(1);
    std::vector<int> seen;
    std::atomic<bool> go{false};
    one.begin();
    one.add(0, 0, [&] { while (!go) { sleep_ms(1); } });
    for (int i = 0; i < 6; ++i) {
        one.add(10 + i, 6 - i, [&, i] { seen.push_back(i); });
    }
    sleep_ms(20);
    one.hurry(12);
    go = true;
    for (int i = 0; i < 500 && one.n_open() > 0; ++i) {
        sleep_ms(10);
    }
    one.end();
    CHECK((seen == std::vector<int>{ 2, 5, 4, 3, 1, 0 }));
}

#ifdef __linux__
// the system refuses new threads, as with a full process limit: nothing may throw into the thread that asked. In a child, the
// limit does not count for root and cannot be raised again for everybody
static void refuse_threads(bool on) {
    static rlimit old;
    if (on) {
        getrlimit(RLIMIT_NPROC, &old);
        rlimit none = old;
        none.rlim_cur = 0;
        setrlimit(RLIMIT_NPROC, &none);
    } else {
        setrlimit(RLIMIT_NPROC, &old);
    }
}

static bool threads_are_refused() {
    try {
        std::thread([] {}).join();
    } catch (const std::system_error &) {
        return true;
    }
    return false;
}

static void in_child(const char * name, const settings & s, void (*f)(const settings &)) {
    const pid_t pid = fork();
    if (pid == 0) {
        n_fail = 0;
        if (geteuid() == 0 && setuid(65534) != 0) {
            _exit(77);
        }
        try {
            f(s);
        } catch (const std::exception & e) {
            fprintf(stderr, "%s: threw %s\n", name, e.what());
            n_fail++;
        }
        fflush(nullptr);
        _exit(n_fail ? 1 : 0);
    }
    int status = 0;
    CHECK(pid > 0 && waitpid(pid, &status, 0) == pid);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 77) {
        printf("%s: skipped, no other user here\n", name);
        return;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "%s: FAILED\n", name);
        n_fail++;
    }
}

static void test_no_threads(const settings & s) {
    // no thread at all: the job is dropped with what it holds, the step that needs the kernel builds it; later jobs run again
    std::atomic<int> n{0};
    auto held = std::make_shared<int>(1);
    unsetenv("GGML_VK_WORKER_FALLBACK");
    refuse_threads(true);
    if (!threads_are_refused()) {
        printf("no threads: skipped, this system does not keep the limit\n");
        return;
    }
    refuse_threads(false);
    builder b(3);
    b.begin();
    refuse_threads(true);
    for (int i = 0; i < 5; ++i) {
        b.add(i, 0, [&, held] { n++; });
    }
    CHECK(b.n_open() == 0 && held.use_count() == 1 && n == 0);
    refuse_threads(false);
    b.add(1, 0, [&, held] { n++; });
    for (int i = 0; i < 500 && n < 1; ++i) {
        sleep_ms(10);
    }
    CHECK(n == 1);
    b.end();
    CHECK(held.use_count() == 1);

    // one thread there, no second one: the jobs wait for the first
    builder c(3);
    std::atomic<bool> go{false};
    n = 0;
    c.begin();
    c.add(0, 0, [&] { while (!go) { sleep_ms(1); } n++; });
    refuse_threads(true);
    for (int i = 0; i < 5; ++i) {
        c.add(i, 0, [&] { n++; });
    }
    go = true;
    for (int i = 0; i < 500 && n < 6; ++i) {
        sleep_ms(10);
    }
    CHECK(n == 6);
    c.end();
    refuse_threads(false);

    // the shader file: found in memory, written once a thread starts
    std::vector<uint32_t> w;
    const auto x = make(100, 1);
    shader_file f(s, 99, std::chrono::milliseconds(20));
    f.begin();
    refuse_threads(true);
    f.add("x", x);
    CHECK(f.find("x", w) && w == x && count(s.dir, ".bin") == 0);
    refuse_threads(false);
    f.add("y", x);
    f.end();
    CHECK(read(s, 99).size() == 2);
}

static void wait_refused(int n) {
    for (int i = 0; i < 500 && n_refused < n; ++i) {
        sleep_ms(10);
    }
    CHECK(n_refused >= n);
    sleep_ms(20);
}

// memory runs out while the file is written: the process goes on, and the next save has every shader
static void test_no_memory(const settings & s) {
    std::vector<uint32_t> w;
    const auto x = make(500, 1), y = make(600, 2), z = make(700, 3);
    CHECK(write(s, 55, { { id_of("older"), make(800, 4) } }));
    {
        shader_file f(s, 55, std::chrono::milliseconds(20));
        f.begin();
        refuse_memory = true;
        f.add("x", x);
        wait_refused(1);
        f.add("y", y);
        wait_refused(2);
        CHECK(f.find("x", w) && w == x && f.find("y", w) && w == y);
        CHECK(read(s, 55).size() == 1); // the old file is whole
        refuse_memory = false;
        f.add("z", z);
        for (int i = 0; i < 500 && read(s, 55).size() < 4; ++i) {
            sleep_ms(10);
        }
        CHECK(read(s, 55).size() == 4);

        // no shader comes after the save that failed: the last end writes it
        const int n = n_refused;
        refuse_memory = true;
        f.add("last", x);
        wait_refused(n + 1);
        refuse_memory = false;
        f.end();
        CHECK(read(s, 55).size() == 5);

        // also the last end has no memory: the next context writes it
        f.begin();
        refuse_memory = true;
        f.add("later", y);
        f.end();
        refuse_memory = false;
        CHECK(read(s, 55).size() == 5);
        f.begin();
        f.end();
        CHECK(read(s, 55).size() == 6);
    }
    CHECK(count(s.dir, ".tmp") == 0);
}

static void test_no_threads_as_before(const settings &) {
    setenv("GGML_VK_WORKER_FALLBACK", "0", 1);
    builder b(3);
    b.begin();
    refuse_threads(true);
    if (!threads_are_refused()) {
        return;
    }
    bool threw = false;
    try {
        b.add(1, 0, [] {});
    } catch (const std::system_error &) {
        threw = true;
    }
    refuse_threads(false);
    CHECK(threw);
}
#endif

int main() {
    is_test_thread = true;
    std::error_code ec;
    settings s;
    const auto now = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    s.dir       = fs::temp_directory_path() / fs::u8path("vk-kernels-t\xc3\xa4st-") ;
    s.dir      += now;
    s.max_bytes = 1 << 20;
    test_file(s);
    s.dir += "-b";
    test_shader_file(s);
    fs::remove_all(s.dir, ec);
    s.dir = fs::temp_directory_path() / fs::u8path("vk-kernels-t\xc3\xa4st-");
    s.dir += now;
    fs::remove_all(s.dir, ec);
    s.dir += "-f";
    test_foreign_files(s);
    fs::remove_all(s.dir, ec);
    test_builder();
#ifdef __linux__
    s.dir += "-c";
    fs::create_directories(s.dir, ec);
    fs::permissions(s.dir, fs::perms::all, ec); // the child may be another user
    in_child("no threads", s, test_no_threads);
    in_child("no memory", s, test_no_memory);
    in_child("no threads, GGML_VK_WORKER_FALLBACK=0", s, test_no_threads_as_before);
    fs::remove_all(s.dir, ec);
#endif
    printf("test-vk-kernels: %s\n", n_fail ? "FAILED" : "OK");
    return n_fail ? 1 : 0;
}
