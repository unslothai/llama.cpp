// SPDX-License-Identifier: AGPL-3.0-only
// The first matrix product of new CPU threads, with every processor variant that this machine can run (the others are named).
// In a CPU library that is loaded with dlopen, the first use of a thread local variable allocates memory in the middle of the product,
// and glibc overwrites XMM16-31 there. The Linux ROCm packages crashed or left out values, because their compiler kept the size of a
// thread's share in XMM16.
//
// test-cpu-new-threads [folder with the CPU libraries; default: the folder of this program]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

// 54 small products, each on new threads: no thread pool is set
static bool run_products(ggml_backend_dev_t dev, const std::string & name) {
    ggml_backend_t cpu = ggml_backend_dev_init(dev, nullptr);
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads");
    if (!cpu || !set_n_threads) {
        printf("%s: FAIL, no CPU backend\n", name.c_str());
        return false;
    }
    set_n_threads(cpu, 8);
    printf("%s: ", name.c_str());
    fflush(stdout); // a crash leaves the name of the library

    int n_right = 0, n_run = 0;
    for (int k : { 1, 2 }) for (int m : { 1, 3, 16 }) for (int n : { 1, 7, 3072 }) for (int rep = 0; rep < 3; rep++) {
        ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * c = ggml_mul_mat(ctx, a, b);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);

        // small multiples of 1/2: the sums are exact
        std::vector<float> va(k*m), vb(k*n), vc(m*n);
        for (size_t i = 0; i < va.size(); i++) { va[i] = float(i + 1); }
        for (size_t i = 0; i < vb.size(); i++) { vb[i] = float(i % 50)*0.5f - 3.0f; }
        ggml_backend_tensor_set(a, va.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, vb.data(), 0, ggml_nbytes(b));

        bool ok = ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get(c, vc.data(), 0, ggml_nbytes(c));
        for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) {
            float want = 0.0f;
            for (int q = 0; q < k; q++) { want += va[i*k + q]*vb[j*k + q]; }
            ok = ok && vc[j*m + i] == want;
        }
        n_run++;
        n_right += ok;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(cpu);
    printf("%d of %d products right%s\n", n_right, n_run, n_right == n_run ? "" : ", FAIL");
    return n_right == n_run;
}

int main(int argc, char ** argv) {
#if defined(__GLIBC__)
    mallopt(M_PERTURB, 165); // new memory is filled with a pattern, so the registers never hold a harmless value by chance
#endif
    namespace fs = std::filesystem;
    const fs::path dir = argc > 1 ? fs::path(argv[1]) : fs::absolute(argv[0]).parent_path();

    std::vector<fs::path> libs;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        const std::string f = e.path().filename().string();
        const std::string ext = e.path().extension().string();
        if (f.find("ggml-cpu-") != std::string::npos && (ext == ".so" || ext == ".dll")) {
            libs.push_back(e.path());
        }
    }
    std::sort(libs.begin(), libs.end());

    int n_ok = 0, n_bad = 0;
    std::string skipped;
    for (const auto & lib : libs) {
        const std::string name = lib.filename().string();
        ggml_backend_reg_t reg = ggml_backend_load(lib.string().c_str());
        if (!reg) {
            skipped += " " + name;
            continue;
        }
        (run_products(ggml_backend_reg_dev_get(reg, 0), name) ? n_ok : n_bad)++;
        ggml_backend_unload(reg);
    }
    if (libs.empty()) { // one CPU backend: linked, or a single library
        if (argc > 1) {
            ggml_backend_load_all_from_path(argv[1]);
        } else {
            ggml_backend_load_all();
        }
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) {
            printf("FAIL, no CPU backend\n");
            return 1;
        }
        (run_products(dev, "the CPU backend") ? n_ok : n_bad)++;
    }
    if (!skipped.empty()) {
        printf("not tested, this processor cannot run them:%s\n", skipped.c_str());
    }
    printf("%d right, %d not right\n", n_ok, n_bad);
    return n_bad == 0 && n_ok > 0 ? 0 : 1;
}
