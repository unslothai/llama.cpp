// SPDX-License-Identifier: AGPL-3.0-only
// The slot's device argmax (common_gpu_argmax_init) is a sampler chain, and llama_set_sampler runs the chain's backend
// init, which may run once per chain (llama_sampler_chain_backend_init asserts on a second init). llama-server attached
// the same chain again after a "backend_sampling" request or a TTS task took the slot's sampler, and aborted.
// This checks the mechanism the server fix relies on, on the CPU: a second init of one chain aborts, and a new chain
// after it initialises cleanly (what LLAMA_SERVER_ARGMAX_REATTACH, on by default, does).

#include "sampling.h"
#include "llama.h"
#include "ggml-cpu.h"

#include <cstdio>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#include <csignal>
#endif

static void init_once(llama_sampler * chain) {
    chain->iface->backend_init(chain, ggml_backend_cpu_buffer_type(), 1);
}

int main() {
#ifdef _WIN32
    printf("skipped on Windows (needs fork)\n");
    return 0;
#else
    int fails = 0;

    // old path: the same chain twice, in a child
    const pid_t pid = fork();
    if (pid == 0) {
        llama_sampler * a = common_gpu_argmax_init();
        init_once(a);
        init_once(a); // aborts
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    const bool aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
    printf("same chain initialised twice: %s\n", aborted ? "aborts (the server crash)" : "did NOT abort");
    fails += !aborted;

    // new path: drop the initialised chain, initialise a new one
    llama_sampler * a = common_gpu_argmax_init();
    init_once(a);
    llama_sampler_free(a);
    llama_sampler * b = common_gpu_argmax_init();
    init_once(b);
    printf("new chain after the first: initialised, and the CPU refuses it as before: %s\n", common_gpu_argmax_ok(b) ? "no" : "yes");
    fails += common_gpu_argmax_ok(b);
    llama_sampler_free(b);

    printf(fails ? "FAIL\n" : "OK\n");
    return fails ? 1 : 0;
#endif
}
