// SPDX-License-Identifier: AGPL-3.0-only
// An RPC server that is gone when the client ends: to free a buffer and to read the memory of the device must not abort the
// client (llama-server prints its memory table and frees its model after the last request).
//
// The server runs in a child process, which is killed. Not on Windows (no fork).

#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <cstdio>
#include <string>

#ifdef _WIN32
int main() {
    printf("skipped: no fork\n");
    return 0;
}
#else
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>

int main() {
    const std::string endpoint = "127.0.0.1:" + std::to_string(20000 + getpid()*7 % 12000);

    const pid_t server = fork(); // before any thread is started
    if (server < 0) {
        printf("FAIL: no child process\n");
        return 1;
    }
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
    if (reg == nullptr) {
        printf("skipped: no RPC backend\n");
        return 0;
    }
    if (server == 0) {
        auto start = (decltype(ggml_backend_rpc_start_server) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_start_server");
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        start(endpoint.c_str(), nullptr, 1, 1, &dev);
        return 1;
    }

    auto add = (decltype(ggml_backend_rpc_add_server) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_add_server");
    ggml_backend_reg_t remote = nullptr;
    for (int i = 0; i < 100 && remote == nullptr; i++) {
        usleep(100*1000);
        remote = add(endpoint.c_str());
    }
    ggml_backend_dev_t    dev    = remote != nullptr ? ggml_backend_reg_dev_get(remote, 0) : nullptr;
    ggml_backend_buffer_t buffer = dev != nullptr ? ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), 1024) : nullptr;
    size_t free  = 0;
    size_t total = 0;
    if (dev != nullptr) {
        ggml_backend_dev_memory(dev, &free, &total);
    }
    kill(server, SIGKILL);
    waitpid(server, nullptr, 0);
    if (buffer == nullptr || total == 0) {
        printf("FAIL: the server on %s was not used\n", endpoint.c_str());
        return 1;
    }

    for (int i = 0; i < 2; i++) { // over the connection that broke, then without one
        free = total = 1;
        ggml_backend_dev_memory(dev, &free, &total);
        if (free != 0 || total != 0) {
            printf("FAIL: memory of a server that is gone: %zu of %zu\n", free, total);
            return 1;
        }
        if (i == 0) {
            ggml_backend_buffer_free(buffer);
        }
    }
    printf("OK\n");
    return 0;
}
#endif
