// SPDX-License-Identifier: AGPL-3.0-only
// buffers for checkpoints and cached prompts: sizes around the limits of the huge page and thread paths, several threads at once, reuse, and
// a buffer that several threads fill with pages must hold what was written, in its first and its last byte
#include "common.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <malloc.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifndef TEST_SET_EXACT_LIMIT // for a tree without it
#define TEST_SET_EXACT_LIMIT(n) common_state_set_limit(n, true)
#endif

#undef NDEBUG
#include <cassert>

static void fill_and_check(size_t size, uint8_t v) {
    uint8_t * p = static_cast<uint8_t *>(common_state_alloc(size));
    assert(p != nullptr);
    memset(p, v, size);
    for (size_t i = 0; i < size; i += 4093) {
        assert(p[i] == v);
    }
    assert(p[size - 1] == v);
    common_state_free(p, size);
}

// /proc/buddyinfo cannot be read, as in many containers: nobody knows if there are free huge pages, and a search for one can take seconds. So a new buffer
// does not ask for them, whatever memory is free, and its small pages are made before the copy. The same where one memory node has no free huge pages, however
// many another one has ("node"), and where they are gone when the server goes on with a buffer ("gone"). An own process each, the choice is made once
static int test_no_huge_pages(const std::string & mode) {
    (void) mode; // Linux only
#if defined(__linux__)
    const std::string node = "test-state-alloc-" + mode + "-buddyinfo.txt";
    const auto free_huge = [&](int n0, int n1) {
        std::ofstream(node) << "Node 0, zone   Normal   9 0 0 0 0 0 0 0 0 0 " << n0 << "\nNode 1, zone   Normal   9 0 0 0 0 0 0 0 0 0 " << n1 << std::endl;
    };
    free_huge(mode == "gone" ? 100000 : 0, 100000);
    setenv("LLAMA_STATE_BUDDYINFO", mode == "hidden" ? "/nonexistent/buddyinfo" : node.c_str(), 1);
    for (const char * name : { "LLAMA_STATE_POPULATE", "LLAMA_STATE_HUGEPAGE", "LLAMA_STATE_POOL_MIB" }) {
        unsetenv(name);
    }
    const std::string thp = "test-state-alloc-" + mode + ".txt";
    std::ofstream(thp) << "always defer defer+madvise [madvise] never" << std::endl;
    setenv("LLAMA_STATE_THP_DEFRAG", thp.c_str(), 1); // a request for a huge page may search for one
    const size_t size = size_t(72) << 20;
    if (mode == "gone") {
        const bool begun = common_state_prepare({ size }, size_t(1) << 30);
        assert(begun);
        free_huge(0, 100000);
    }
    void * ptr = common_state_alloc(size);
    std::remove(thp.c_str());
    std::remove(node.c_str());

    // threads make the pages while the caller goes on
    void * one = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    const bool   known = one != MAP_FAILED && madvise(one, 4096, 23) == 0; // MADV_POPULATE_WRITE, the kernel knows it since 5.14
    const size_t want  = size - (mode == "gone" ? size_t(8) << 20 : 0);

    // the mapping that holds the last byte: "gone" has its first 8 MiB in huge pages
    const uintptr_t last = (uintptr_t) ptr + size - 1;
    std::string flags;
    size_t rss  = 0;
    size_t huge = 0;
    for (int i = 0; i < 200 && (i == 0 || (known && !flags.empty() && rss < want)); i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(i > 0 ? 50 : 0));
        std::ifstream f("/proc/self/smaps");
        std::string line;
        bool is_here = false;
        while (std::getline(f, line)) {
            unsigned long long beg = 0;
            unsigned long long end = 0;
            if (sscanf(line.c_str(), "%llx-%llx ", &beg, &end) == 2) {
                is_here = beg <= last && last < end;
            } else if (is_here && line.rfind("Rss:", 0) == 0) {
                rss = strtoull(line.c_str() + 4, nullptr, 10) << 10;
            } else if (is_here && line.rfind("AnonHugePages:", 0) == 0) {
                huge = strtoull(line.c_str() + 14, nullptr, 10) << 10;
            } else if (is_here && line.rfind("VmFlags:", 0) == 0) {
                flags = line + " ";
            }
        }
    }
    printf("%s: %.0f MiB there, %.0f of it in huge pages, %s\n", mode.c_str(), rss / 1024.0 / 1024.0, huge / 1024.0 / 1024.0, flags.c_str());
    if (!flags.empty()) {
        assert(flags.find(" hg ") == std::string::npos);
        assert(!known || rss >= want);
    }
    memset(ptr, 1, size);
    common_state_free(ptr, size);
    common_state_trim();
#endif
    return 0;
}

// no huge page may be left to the copy, where the kernel may compact for seconds for each of them. "rest": the server was idle for a moment and began
// the buffer, "unasked": the kernel may give huge pages also to those who did not ask, and the server wants none. An own process for each
static int test_left_to_the_copy(const std::string & mode) {
#if defined(__linux__)
    const bool rest = mode == "rest";
    std::string thp;
    std::getline(std::ifstream("/sys/kernel/mm/transparent_hugepage/enabled"), thp);
    if (thp.empty() || thp.find("[never]") != std::string::npos) {
        printf("%s: no huge pages here\n", mode.c_str());
        return 0;
    }
    const std::string file = "test-state-alloc-" + mode + ".txt";
    std::ofstream(file) << (rest ? "always defer defer+madvise [madvise] never" : "Node 0, zone   Normal   9 0 0 0 0 0 0 0 0 0 0") << std::endl;
    setenv("LLAMA_STATE_THP_DEFRAG", rest ? file.c_str() : "/nonexistent/defrag", 1);
    setenv("LLAMA_STATE_BUDDYINFO",  rest ? "/nonexistent/buddyinfo" : file.c_str(), 1);
    for (const char * name : { "LLAMA_STATE_POPULATE", "LLAMA_STATE_HUGEPAGE", "LLAMA_STATE_POOL_MIB" }) {
        unsetenv(name);
    }
    const size_t size = size_t(200) << 20;
    if (rest) {
        setenv("LLAMA_STATE_POPULATE", "0", 1); // asks for huge pages though /proc/buddyinfo is hidden
        const bool begun = common_state_prepare({ size }, size_t(1) << 30);
        assert(begun);
    }
    char * ptr = static_cast<char *>(common_state_alloc(size));

    // blocks of 2 MiB without a page: the copy would get a huge page there, if small pages are not asked for
    size_t n_missing = 0;
    for (size_t off = 0; off < size; off += size_t(2) << 20) {
        unsigned char here = 0;
        const int err = mincore(ptr + off, 4096, &here);
        assert(err == 0);
        n_missing += (here & 1) == 0;
    }
    std::ifstream f("/proc/self/smaps");
    std::string line;
    std::string flags; // of the mapping that holds the last byte
    bool is_here = false;
    while (std::getline(f, line)) {
        unsigned long long beg = 0;
        unsigned long long end = 0;
        if (sscanf(line.c_str(), "%llx-%llx ", &beg, &end) == 2) {
            is_here = beg <= (uintptr_t) (ptr + size - 1) && (uintptr_t) (ptr + size - 1) < end;
        } else if (is_here && line.rfind("VmFlags:", 0) == 0) {
            flags = line + " ";
        }
    }
    printf("%s: %zu of 100 blocks left to the copy, %s\n", mode.c_str(), n_missing, flags.c_str());
    const bool small = flags.empty() || flags.find(" nh ") != std::string::npos;
    assert(rest ? n_missing == 0 || small : small); // rest: small pages after a slow one
    memset(ptr, 3, size);
    common_state_free(ptr, size);
    common_state_trim();
    std::remove(file.c_str());
#else
    (void) mode;
#endif
    return 0;
}

// new memory comes slowly and hardly any is free: the cached model files make room for a new buffer, all splits, but not a file that is mapped, and not when enough is free
static int test_files() {
#if defined(__linux__)
    const size_t size = size_t(64) << 20;
    const std::vector<std::string> names = { "test-state-alloc-files-00001-of-00002.gguf", "test-state-alloc-files-00002-of-00002.gguf" };
    std::vector<int>    fds;
    for (const auto & name : names) {
        std::ofstream(name, std::ios::binary) << std::string(size, 'x');
        fds.push_back(open(name.c_str(), O_RDWR));
        assert(fds.back() >= 0 && fsync(fds.back()) == 0);
    }
    const auto n_cached = [&](int fd) {
        void * ptr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        assert(ptr != MAP_FAILED);
        std::vector<unsigned char> here(size / 4096);
        const int err = mincore(ptr, size, here.data());
        assert(err == 0);
        munmap(ptr, size);
        size_t n = 0;
        for (unsigned char c : here) {
            n += c & 1;
        }
        return n;
    };
    const auto save = [&](const char * mem_free) {
        std::ofstream("test-state-alloc-files.txt") << "MemTotal: 16000000 kB\nMemFree: " << mem_free << " kB\nMemAvailable: 9000000 kB\n";
        common_state_free(common_state_alloc(size), size);
        common_state_trim();
    };
    setenv("LLAMA_STATE_MEMINFO", "test-state-alloc-files.txt", 1);
    setenv("LLAMA_STATE_TEST_SLOW", "1", 1);
    setenv("LLAMA_STATE_BUDDYINFO", "/nonexistent/buddyinfo", 1);
    setenv("LLAMA_STATE_POPULATE", "0", 1);
    std::ofstream("test-state-alloc-files-thp.txt") << "always defer defer+madvise [madvise] never" << std::endl;
    setenv("LLAMA_STATE_THP_DEFRAG", "test-state-alloc-files-thp.txt", 1); // the new buffer asks for huge pages first, whatever this system is set to
    posix_fadvise(fds[0], 0, 0, POSIX_FADV_DONTNEED);
    const bool can_drop = n_cached(fds[0]) == 0; // not on a tmpfs
    { std::ifstream f(names[0], std::ios::binary); std::string all(size, 0); f.read(&all[0], size); }
    const size_t n0 = n_cached(fds[0]);
    const size_t n1 = n_cached(fds[1]);
    printf("files: %zu + %zu pages cached, the system can give them back: %d\n", n0, n1, can_drop);
    if (can_drop && n0 > 0 && n1 > 0) {
        common_state_set_files({ names[0] });
        save("8000000"); // enough is free
        assert(n_cached(fds[0]) == n0 && n_cached(fds[1]) == n1);
        volatile char * used = static_cast<volatile char *>(mmap(nullptr, size, PROT_READ, MAP_SHARED, fds[1], 0)); // the weights are read from it
        assert(used != MAP_FAILED && used[0] == 'x');
        save("100000");
        printf("files: %zu + %zu pages left, the second file is mapped\n", n_cached(fds[0]), n_cached(fds[1]));
        assert(n_cached(fds[0]) == 0 && n_cached(fds[1]) == n1);
        munmap(const_cast<char *>(used), size);
        common_state_set_files({ names[0] });
        save("100000");
        printf("files: %zu + %zu pages left\n", n_cached(fds[0]), n_cached(fds[1]));
        assert(n_cached(fds[1]) == 0);
    }
    for (size_t i = 0; i < names.size(); i++) {
        close(fds[i]);
        std::remove(names[i].c_str());
    }
    std::remove("test-state-alloc-files.txt");
    std::remove("test-state-alloc-files-thp.txt");
#endif
    return 0;
}

// a page that takes longer now and then must not send the buffers after it to small pages for 30 s, a kernel that is slow for every page must.
// An own process for each, the switches are read once
static int test_stall(const std::string & mode) {
#if defined(__linux__)
    const bool all = mode == "stall-all";
    const bool old = mode == "stall-old";
    const std::string free_huge = "test-state-alloc-" + mode + "-buddyinfo.txt"; // enough huge pages are free, whatever this system has
    std::ofstream(free_huge) << "Node 0, zone   Normal   9 0 0 0 0 0 0 0 0 0 100000" << std::endl;
    setenv("LLAMA_STATE_BUDDYINFO",  free_huge.c_str(), 1);
    const std::string defrag = "test-state-alloc-" + mode + ".txt";
    std::ofstream(defrag) << "always defer defer+madvise [madvise] never" << std::endl;
    setenv("LLAMA_STATE_THP_DEFRAG", defrag.c_str(), 1); // a request for a huge page may search for one
    setenv("LLAMA_STATE_TEST_STALL", all ? "1,2000" : "20,2000", 1);
    setenv("LLAMA_STATE_HUGE_STALL", old ? "0" : "1", 1);
    for (const char * name : { "LLAMA_STATE_POPULATE", "LLAMA_STATE_HUGEPAGE", "LLAMA_STATE_POOL_MIB" }) {
        unsetenv(name);
    }
    std::string thp;
    std::getline(std::ifstream("/sys/kernel/mm/transparent_hugepage/enabled"), thp);
    if (thp.empty() || thp.find("[never]") != std::string::npos) {
        printf("%s: no huge pages to wait for here\n", mode.c_str());
        std::remove(free_huge.c_str());
        std::remove(defrag.c_str());
        return 0;
    }
    const size_t size = size_t(200) << 20;
    uint8_t * a = static_cast<uint8_t *>(common_state_alloc(size)); // 5 slow pages of 100, or all of them
    uint8_t * b = static_cast<uint8_t *>(common_state_alloc(size));
    std::remove(free_huge.c_str());
    std::remove(defrag.c_str());
    memset(a, 1, size);
    memset(b, 2, size);
    std::ifstream f("/proc/self/smaps");
    std::string line;
    bool is_here = false;
    bool is_huge = false;
    while (std::getline(f, line)) {
        unsigned long long beg = 0;
        unsigned long long end = 0;
        if (sscanf(line.c_str(), "%llx-%llx ", &beg, &end) == 2) {
            is_here = beg <= (uintptr_t) b + size / 2 && (uintptr_t) b + size / 2 < end;
        } else if (is_here && line.rfind("VmFlags:", 0) == 0) {
            is_huge = (line + " ").find(" hg ") != std::string::npos;
        }
    }
    printf("%s: the next buffer asks for %s pages\n", mode.c_str(), is_huge ? "huge" : "small");
    assert(is_huge == (!all && !old));
    for (size_t i = 0; i < size; i += 4093) {
        assert(a[i] == 1 && b[i] == 2);
    }
    common_state_free(a, size);
    common_state_free(b, size);
    common_state_trim();
#else
    (void) mode;
#endif
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]).rfind("stall", 0) == 0) {
        return test_stall(argv[1]);
    }
    if (argc > 1 && std::string(argv[1]) == "files") {
        return test_files();
    }
    if (argc > 1 && (std::string(argv[1]) == "rest" || std::string(argv[1]) == "unasked")) {
        return test_left_to_the_copy(argv[1]);
    }
    if (argc > 1 && (std::string(argv[1]) == "hidden" || std::string(argv[1]) == "node" || std::string(argv[1]) == "gone")) {
        return test_no_huge_pages(argv[1]);
    }
    const size_t mib = size_t(1) << 20;
    std::vector<size_t> sizes = { 1, 4096, 4*mib - 1, 4*mib, 4*mib + 1, 6*mib, 18*mib - 1, 18*mib, 18*mib + 1, 34*mib, 35*mib + 7, 66*mib, 67*mib, 73*mib + 12345, 130*mib + 1 };
    for (int round = 0; round < 3; round++) {
        for (size_t s : sizes) {
            fill_and_check(s, (uint8_t) (s + round));
        }
        common_state_trim(); // the next round gets new memory again
    }

    // several requests at once, each with its own buffers
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; t++) {
        threads.emplace_back([&sizes, t] {
            for (size_t i = 0; i < sizes.size(); i++) {
                fill_and_check(sizes[(i + t * 4) % sizes.size()], (uint8_t) (i * 16 + t));
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }
    common_state_trim();

    // buffers made ready before they are needed: each size gets its own, a second look finds nothing to do, and a buffer taken before it is
    // finished is as good as any other
    common_state_set_limit(1024*mib);
    const std::vector<size_t> next = { 118*mib + 5, 0, 70*mib, 1*mib, 70*mib };
    int n_steps = 0;
    while (common_state_prepare(next, SIZE_MAX)) {
        n_steps++;
    }
    // LLAMA_STATE_POOL_MIB=0, LLAMA_STATE_HUGEPAGE=0 or another system: nothing is made ready, the calls below only must not break anything
    if (n_steps > 0) {
        assert(!common_state_prepare(next, SIZE_MAX));
        assert(common_state_trim() == 260*mib);
    }
    for (const int n : { 1, 3, 15, 1000 }) {
        for (int i = 0; i < n && common_state_prepare(next, SIZE_MAX); i++) {
        }
        void * other = common_state_alloc(20*mib); // fits none of them
        fill_and_check(70*mib, 0x5a);
        fill_and_check(118*mib + 5, 0xa5);
        common_state_free(other, 20*mib);
        common_state_trim();
        assert(common_state_trim() == 0);
    }
    // more than the limit allows: the ones that fit are made
    const std::vector<size_t> large = { 4096*mib, 40*mib };
    while (common_state_prepare(large, 512*mib)) {
    }
    // trimming down to a number of bytes
    assert(common_state_trim(40*mib) == 0);
    if (n_steps > 0) {
        assert(common_state_trim(39*mib) == 40*mib);

        // room for a buffer of 100 MiB inside of 200: the oldest that does not serve one of the sizes goes
        while (common_state_prepare({ 30*mib, 90*mib, 60*mib }, SIZE_MAX)) {
        }
        assert(common_state_trim(200*mib, { 58*mib, 100*mib }) == 90*mib);
        assert(common_state_trim(0, { 58*mib }) == 0);
        // a buffer for other sizes than before makes room for itself
        while (common_state_prepare({ 180*mib }, 200*mib)) {
        }
        assert(common_state_trim(200*mib) == 0);
        assert(common_state_trim() == 180*mib);
        // the caller's limit counts, not how much freed memory is kept: else all of a large buffer is made in one call, while a request waits
        common_state_set_limit(100*mib);
        while (common_state_prepare({ 150*mib }, 200*mib)) {
        }
        assert(common_state_trim() == 150*mib);
    }
    assert(common_state_trim() == 0);
    printf("state buffers: OK, %.0f MiB given back\n", common_state_trim() / 1024.0 / 1024.0);
#if defined(__linux__)
    // LLAMA_SERVER_IDLE_SAVE: --cache-ram is the limit for states and kept buffers together, so a small state must not take the whole buffer
    // that a large one has left
    if (n_steps > 0) {
        common_state_trim();
        TEST_SET_EXACT_LIMIT(1024*mib);
        common_state_free(common_state_alloc(96*mib), 96*mib);
        void * small = common_state_alloc(50*mib);
        const size_t held = malloc_usable_size(small);
        printf("a state of 50 MiB after one of 96 MiB holds %zu MiB\n", held/mib);
        common_state_free(small, 50*mib);
        void * again = common_state_alloc(50*mib - 7); // the same size of buffer: it is used again
        assert(again == small);
        common_state_free(again, 50*mib - 7);
        common_state_trim();
        assert(held <= 52*mib);
    }
    // states that are only there because there is room for them: kept buffers give way, and all together stay below the peak that they had without them
    if (n_steps > 0) {
        common_state_trim();
        common_state_set_limit(1024*mib);
        const size_t size = 400*mib; // more than any peak above
        void * live[2] = { common_state_alloc(size), common_state_alloc(size) };
        common_state_free(common_state_alloc(size), size);
        assert(common_state_set_extra(0, 0) == size); // none of them: the free buffer stays
        void * extra = common_state_alloc(48*mib);
        common_state_no_keep(extra);
        assert(common_state_set_extra(48*mib, 48*mib) == 0);
        common_state_free(extra, 48*mib);
        assert(common_state_set_extra(0, 0) == 0); // the extra one is not kept
        common_state_free(common_state_alloc(size), size);
        assert(common_state_trim() == 0); // back at the peak: not kept either
        common_state_free(live[0], size);
        assert(common_state_trim() == size); // below it: kept
        common_state_free(live[1], size);
        common_state_trim();
    }
#endif
    return 0;
}
