// SPDX-License-Identifier: AGPL-3.0-only
// The system can refuse a new thread (a limit of the user or of the container, no memory). Work that several threads share must then be done
// by those that did start, with the same result, and the process must go on: a std::thread that is destroyed before its join() ends it.
// pthread_create and operator new of this program fail on request. Each case runs in a process of its own.
#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-graph.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <new>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <pthread.h>
#include <sys/wait.h>
#include <unistd.h>

int test_llama_archs_main(int argc, char ** argv);
#define main test_llama_archs_main
#include "test-llama-archs.cpp"
#undef main

static thread_local int n_threads_left = -1; // -1: no limit, for the threads that this thread starts
static thread_local int n_news_left    = -1; // the same for operator new
static int n_refused = 0;

extern "C" int pthread_create(pthread_t * thread, const pthread_attr_t * attr, void * (*fn)(void *), void * arg) {
    static const auto real = (int (*)(pthread_t *, const pthread_attr_t *, void * (*)(void *), void *)) dlsym(RTLD_NEXT, "pthread_create");
    if (n_threads_left == 0) {
        n_refused++;
        return EAGAIN;
    }
    n_threads_left -= n_threads_left > 0;
    return real(thread, attr, fn, arg);
}

#define NOINLINE __attribute__((noinline)) // gcc takes an inlined free() for a mismatch
NOINLINE void * operator new(size_t size) {
    if (n_news_left == 0) {
        n_news_left = -1; // one failure
        n_refused++;
        throw std::bad_alloc();
    }
    n_news_left -= n_news_left > 0;
    if (void * p = malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
NOINLINE void * operator new(size_t size, const std::nothrow_t &) noexcept { return malloc(size ? size : 1); }
NOINLINE void operator delete(void * p) noexcept { free(p); }
NOINLINE void operator delete(void * p, const std::nothrow_t &) noexcept { free(p); }
NOINLINE void operator delete(void * p, size_t) noexcept { free(p); }

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #x); _exit(1); } } while (0)

// a buffer for a checkpoint or a cached prompt, its pages are made by several threads
static void case_state_buffer() {
    const size_t size = size_t(100) << 20;
    // no free 2 MiB blocks: the threads make 4 KiB pages. With such blocks one thread takes them, unless a fault is slow
    const std::string path = "test-helper-threads-buddyinfo-" + std::to_string(getpid());
    std::ofstream(path) << "Node 0, zone   Normal   9 9 9 9 9 9 9 9 9 0 0\n";
    setenv("LLAMA_STATE_BUDDYINFO", path.c_str(), 1);
    std::string mode;
    std::getline(std::ifstream("/sys/kernel/mm/transparent_hugepage/defrag"), mode);
    // the kernel makes huge pages later or never there, and nobody looks for free blocks
    const bool no_threads = mode.find("[defer]") != std::string::npos || mode.find("[never]") != std::string::npos;
    for (int n = 0; n < 4; ++n) {
        n_threads_left = n;
        char * p = (char *) common_state_alloc(size);
        n_threads_left = -1;
        memset(p, n, size);
        common_state_free(p, size);
        common_state_trim();
    }
    CHECK(n_refused > 0 || no_threads);
    n_refused = 0;
    int n_thrown = 0;
    for (int n = 0; n < 12; ++n) {
        char * p = nullptr;
        n_news_left = n;
        try {
            p = (char *) common_state_alloc(size);
        } catch (const std::bad_alloc &) {
            n_thrown++; // the server knows this one
        }
        n_news_left = -1;
        if (p) {
            memset(p, n, size);
            common_state_free(p, size);
        }
        common_state_trim();
    }
    printf("%d allocations refused, %d of them reported\n", n_refused, n_thrown);
    remove(path.c_str());
    CHECK(n_refused > 0);
}

// the rows of a host table for a prompt
static void case_host_rows() {
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() + (4096*1024 + 64)*sizeof(float), nullptr, false }));
    ggml_tensor * tab = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1024, 4096);
    std::vector<int32_t> ids(2048);
    for (int64_t i = 0; i < ggml_nelements(tab); ++i) {
        ((float *) tab->data)[i] = (float) i;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = (int32_t) ((i*7) % 4096);
    }
    for (int n = 0; n < 3; ++n) {
        std::vector<float> out(ids.size()*1024);
        n_threads_left = n;
        llm_graph_host_get_rows(tab, ids.data(), ids.size(), out.data());
        n_threads_left = -1;
        for (size_t i = 0; i < ids.size(); ++i) {
            CHECK(memcmp(out.data() + i*1024, (const float *) tab->data + (size_t) ids[i]*1024, 1024*sizeof(float)) == 0);
        }
    }
    CHECK(n_refused > 0);
}

// a prompt of n_tokens in one micro-batch: the masks of the attention (LLAMA_KQ_MASK_FAST) or of the blocks of Qwen4 are filled by several threads
static void prompt_masks(llm_arch arch, uint32_t n_tokens) {
    const gguf_context_ptr gguf = get_gguf_ctx(arch, true);
    llama_model_ptr model = get_model(gguf.get(), nullptr, 1, 1.0f, {});
    std::vector<std::vector<float>> logits;
    for (const int n : { -1, 0, 1 }) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = n_tokens;
        cp.n_threads = cp.n_threads_batch = 2;
        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
        CHECK(lctx);
        ggml_threadpool_params tpp = ggml_threadpool_params_default(2);
        ggml_threadpool_t tp = ggml_threadpool_new(&tpp); // the threads that compute are there already
        llama_attach_threadpool(lctx.get(), tp, tp);
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        std::vector<llama_token> tokens(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            tokens[i] = (llama_token) (2 + (i*i + 3*i) % (n_vocab - 2));
        }
        CHECK(llama_decode(lctx.get(), llama_batch_get_one(tokens.data(), 1)) == 0); // with OpenMP its threads start here
        llama_memory_clear(llama_get_memory(lctx.get()), true);
        n_threads_left = n;
        const int res = llama_decode(lctx.get(), llama_batch_get_one(tokens.data(), n_tokens));
        n_threads_left = -1;
        CHECK(res == 0);
        const float * l = llama_get_logits_ith(lctx.get(), -1);
        logits.emplace_back(l, l + n_vocab);
        lctx.reset();
        ggml_threadpool_free(tp);
    }
    CHECK(n_refused > 0);
    CHECK(logits[1] == logits[0] && logits[2] == logits[0]);
}

// the threads that compute the graphs, as a pool of the program and for one graph (OpenMP brings threads of its own)
static void case_cpu_pool() {
    ggml_context_ptr ctx(ggml_init({ size_t(4) << 20, nullptr, false }));
    ggml_tensor * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 512, 256);
    for (int64_t i = 0; i < ggml_nelements(a); ++i) {
        ((float *) a->data)[i] = (float) i;
    }
    ggml_tensor * b = ggml_add(ctx.get(), a, a);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_build_forward_expand(gf, b);
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    ggml_backend_cpu_set_n_threads(cpu.get(), 4);
    for (int n = 0; n < 4; ++n) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(4);
        n_refused = 0;
        n_threads_left = n;
        ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
        n_threads_left = -1;
        CHECK((tp == nullptr) == (n_refused > 0));
        ggml_threadpool_free(tp);
        if (n == 0 && tp != nullptr) {
            printf("the threads of this build come from OpenMP\n");
            return;
        }

        const int n_pool = n_refused;
        n_refused = 0;
        n_threads_left = n;
        ggml_status res = ggml_backend_graph_compute(cpu.get(), gf);
        n_threads_left = -1;
        if (n_pool > 0) {
            CHECK((res == GGML_STATUS_FAILED) == (n_refused > 0));
            res = ggml_backend_graph_compute(cpu.get(), gf); // the threads are there again
        }
        CHECK(res == GGML_STATUS_SUCCESS);
        for (int64_t i = 0; i < ggml_nelements(a); ++i) {
            CHECK(((float *) b->data)[i] == 2.0f*(float) i);
        }
        printf("a pool of 4 threads with %d to be had: %s\n", n, n_pool ? "refused, the process goes on" : "made");
    }
}

int main() {
    setenv("LLAMA_STATE_POPULATE", "4", 1);
    setenv("LLAMA_STATE_HUGEPAGE", "1", 1);
    setenv("LLAMA_KQ_MASK_FAST", "1", 1);
    setenv("LLAMA_QSA_COMPACT_INDEXER", "0", 1);

    const struct { const char * name; std::function<void()> fn; } cases[] = {
        { "state buffer",                  case_state_buffer },
        { "rows of a host table",          case_host_rows },
        { "CPU threads",                   case_cpu_pool },
        { "attention mask",                [] { prompt_masks(LLM_ARCH_LLAMA, 2048); } },
        { "blocks of the Qwen4 attention", [] { prompt_masks(LLM_ARCH_QWEN4EXP, 4096); } },
    };
    int n_fail = 0;
    for (const auto & c : cases) {
        fflush(nullptr);
        const pid_t pid = fork();
        if (pid == 0) {
            init_normal_pool(1, 1.0f);
            c.fn();
            fflush(nullptr);
            _exit(0);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        printf("%-32s %s%s\n", c.name, ok ? "OK" : "FAILED", WIFSIGNALED(status) ? ": the process was ended" : "");
        n_fail += !ok;
    }
    printf("test-helper-threads: %s\n", n_fail ? "FAILED" : "OK");
    return n_fail ? 1 : 0;
}
