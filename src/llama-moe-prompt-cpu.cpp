// SPDX-License-Identifier: AGPL-3.0-only
#include "llama-moe-prompt-cpu.h"

#include "llama-adapter.h"
#include "llama-graph.h"
#include "llama-helper-threads.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_set>

size_t llama_moe_prompt_cpu_split(const std::vector<int32_t> & n_tokens, const llama_moe_prompt_cpu_cost & cost, size_t n_more) {
    const double all  = (n_tokens.size() + n_more)*cost.upload;
    double       best = 0.9*all;
    size_t       res  = 0;
    double       sum  = 0.0;
    for (size_t k = 1; k <= n_tokens.size(); ++k) {
        sum += n_tokens[k - 1];
        const double cpu = cost.start + k*cost.cpu_expert + sum*cost.cpu_token;
        if (cpu >= best) {
            break; // it only grows
        }
        const double t = std::max(cpu, (n_tokens.size() + n_more - k)*cost.upload) + sum*cost.row;
        if (t < best) {
            best = t;
            res  = k;
        }
    }
    return res;
}

static double env_float(const char * name, double def) {
    const char * e = getenv(name);
    return e != nullptr && *e != '\0' ? atof(e) : def;
}

static int64_t env_int(const char * name, int64_t def) {
    const char * e = getenv(name);
    return e != nullptr && *e != '\0' ? atoll(e) : def;
}

// the reshape that build_ids adds, for the copy dst of its map
static bool is_map_ids(const ggml_tensor * t, const ggml_tensor * dst) {
    return t->op == GGML_OP_RESHAPE && t->src[4] != nullptr && t->src[0]->op == GGML_OP_GET_ROWS && t->src[0]->src[0] == dst;
}

struct llama_moe_prompt_cpu::impl {
    static constexpr int64_t n_chunk = 256; // selections per CPU graph

    // rows of the host buffer: at most a batch (init), the graphs read the first of them (set_rows)
    int64_t       n_rows_max = std::clamp<int64_t>(env_int("LLAMA_MOE_PROMPT_CPU_ROWS", 16384), 1, 65536);
    int64_t       n_rows_cur = 0;
    const int64_t n_force    = env_int("LLAMA_MOE_PROMPT_CPU_FORCE", 0);
    const bool    keep       = env_int("LLAMA_MOE_PROMPT_CPU_KEEP", 0) != 0; // 1: the experts that the cache admits at the end of a prompt are uploaded, not computed: 1.6x fewer tok/s at 512
    const int64_t n_thr_env  = env_int("LLAMA_MOE_PROMPT_CPU_THREADS", 0);
    const int64_t n_max_env  = env_int("LLAMA_MOE_PROMPT_CPU_MAX", 0);
    const bool    log_layers = env_int("LLAMA_MOE_PROMPT_CPU_LOG", 0) != 0;
    const int     grid       = (int) std::clamp<int64_t>(env_int("LLAMA_MOE_PROMPT_CPU_GRID", 4), 1, 64);
    const int     n_adapt    = (int) std::clamp<int64_t>(env_int("LLAMA_MOE_PROMPT_CPU_ADAPT", 6), 0, 1024);

    // Layers of about the same number of tokens (a power of two) have one plan. It is measured on the first n_adapt split layers of that size and
    // kept from then on: the CPU and the device round an expert's output differently, so a split that moves with every layer's timing would
    // change the text from run to run.
    struct tuning {
        std::vector<double> cpu;      // measured against planned time of the CPU
        std::vector<double> upload;   // device time per uploaded expert, its share of the products included, against the planned upload
        double              f_cpu = 1.0;
        double              f_dev = 1.0;
        int                 n     = 0;
    };
    std::unordered_map<int, tuning> tune;
    tuning * tuned  = nullptr; // of the running job, while it is measured
    double   plan_cpu = 0.0, plan_start = 0.0, plan_up = 0.0; // ms
    int64_t  t_split = 0, us_job = 0, n_job_up = 0, n_job_cpu = 0;

    double on_grid(double x) const {
        return std::exp2(std::round(std::log2(std::max(x, 1e-9))*grid)/grid);
    }

    // the chain of the experts for n_chunk selections, one expert each
    struct chain {
        ggml_context_ptr ctx;
        ggml_cgraph *    graph = nullptr;
        ggml_tensor *    all   = nullptr; // [n_embd, any] the input of all tokens, its data is set for each job
        ggml_tensor *    tok   = nullptr; // [n_chunk] the row of all of each selection
        ggml_tensor *    sel   = nullptr; // [1, n_chunk] its expert
        ggml_tensor *    ids   = nullptr; // [1, n_chunk] its expert, -1 for no selection
        ggml_tensor *    out   = nullptr; // [n_embd, 1, n_chunk]
    };

    struct layer {
        ggml_tensor *                    map    = nullptr; // host weight I32 [1, n_expert]
        ggml_tensor *                    rows   = nullptr; // host weight F32 [n_embd, n_rows_max + 1], all the layers have the same memory
        std::vector<const ggml_tensor *> ws;               // its expert tensors
        bool                             tried  = false;
        ggml_backend_t                   backend = nullptr; // of its graph nodes
        chain                            cpu;
        std::vector<int32_t>             left;             // [n_expert] tokens of the experts of the CPU
    };

    std::unordered_map<int32_t, layer>               layers;
    std::unordered_map<const ggml_tensor *, int32_t> of_input;
    std::unordered_map<const ggml_tensor *, int32_t> of_weight;

    int64_t                  n_embd = 0;
    ggml_backend_ptr         io;        // reads the input next to the uploads of the backend of the graph
    ggml_backend_buffer_ptr  buf_rows;
    ggml_context_ptr         ctx;       // the maps and rows
    std::vector<ggml_backend_buffer_ptr> buf_maps;
    ggml_backend_buffer_ptr  buf_in;    // the input of the experts, then the router weights
    size_t                   size_in = 0;
    ggml_backend_buffer_ptr  scratch;   // the nodes of the chains, one is computed at a time
    std::vector<ggml_backend_buffer_ptr> scratch_old;

    // CPU backend with its own threads
    ggml_backend_ptr         cpu;
    ggml_threadpool_t        tp      = nullptr;
    int32_t                  tp_size = 0;
    int32_t                  n_threads = 1;
    decltype(ggml_threadpool_new) *             tp_new  = nullptr;
    decltype(ggml_threadpool_free) *            tp_free = nullptr;
    decltype(ggml_backend_cpu_set_threadpool) * tp_set  = nullptr;
    ggml_backend_set_n_threads_t                set_n_threads = nullptr;

    // the job of one layer: written by the caller while no job runs
    struct selection {
        int32_t tok;
        int32_t k;
        int32_t expert;
    };
    struct job {
        layer *                l = nullptr;
        std::vector<selection> sel;   // by expert
        std::vector<int32_t>   row;   // the row of the result of each token, 0 = none (a row of zeros)
        int64_t                n_tokens = 0;
        int64_t                n_rows   = 0;
        int64_t                n_used   = 0;
        size_t                 off_w    = 0;
    } jb;

    std::thread             worker;
    std::mutex              mtx;
    std::condition_variable cv;
    bool                    stop     = false;
    bool                    queued   = false;
    std::atomic<bool>       input_ok { true };
    std::atomic<bool>       done     { true };
    std::atomic<bool>       failed   { false };

    // The speeds that the split is planned with, measured once and rounded to a power of two: the CPU and the device give an expert's
    // output in different last bits, so a split that follows the timing of each layer would change the text from run to run.
    double link_bps = 1e9*env_float("LLAMA_MOE_PROMPT_CPU_LINK_GBPS", 0.0); // of the link
    double cal      = env_float("LLAMA_MOE_PROMPT_CPU_COST", 0.0);          // CPU time of an expert against 45 GB/s of weights and 180 GB/s per token

    // counters
    int64_t n_jobs = 0, n_layers = 0, n_miss = 0, n_cpu = 0, n_sel = 0, us_cpu = 0, us_wait = 0;

    ~impl() {
        wait_done();
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv.notify_all();
            worker.join();
        }
        cpu.reset();
        if (tp != nullptr) {
            tp_free(tp);
        }
        if (n_layers > 0) {
            LLAMA_LOG_INFO("LLAMA_MOE_PROMPT_CPU: %lld of %lld layers split, %lld of %lld uncached experts on the CPU for %lld selections, "
                "CPU %.1f ms, waited %.1f ms for it\n",
                (long long) n_jobs, (long long) n_layers, (long long) n_cpu, (long long) n_miss, (long long) n_sel, us_cpu/1e3, us_wait/1e3);
        }
    }

    void fit_rows(layer & l) const {
        if (l.rows != nullptr) {
            l.rows->ne[1] = n_rows_cur + 1;
            l.rows->nb[2] = l.rows->nb[3] = l.rows->nb[1]*l.rows->ne[1];
        }
    }

    // a split layer was measured: t_dev is when the device was done with its part, both from the end of the split
    void measured(double ms_dev) {
        tuning & t = *tuned;
        tuned = nullptr;
        if (plan_cpu > 0.0 && plan_up > 0.0 && n_job_up > 0) {
            t.cpu.push_back(us_job/1e3/plan_cpu);
            t.upload.push_back(ms_dev/n_job_up/plan_up);
            t.n++;
            auto median = [](std::vector<double> v) {
                std::nth_element(v.begin(), v.begin() + v.size()/2, v.end());
                return v[v.size()/2];
            };
            t.f_cpu = std::clamp(on_grid(median(t.cpu)), 1.0/16, 16.0);
            t.f_dev = std::clamp(on_grid(median(t.upload)), 1.0/4, 16.0);
            if (t.n == n_adapt) {
                LLAMA_LOG_INFO("LLAMA_MOE_PROMPT_CPU: layers of about 2^%d tokens: CPU %.2f and device %.2f times the planned time\n",
                    (int) std::lround(std::log2((double) jb.n_tokens)), t.f_cpu, t.f_dev);
            }
        }
    }

    void wait_done() {
        while (!done.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&] { return done.load(); });
        }
    }

    void wait_input() {
        if (!input_ok.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&] { return input_ok.load(); });
        }
    }

    void signal(std::atomic<bool> & flag) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            flag.store(true, std::memory_order_release);
        }
        cv.notify_all();
    }

    void loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] { return stop || queued; });
                if (stop) {
                    return;
                }
                queued = false;
            }
            ggml_backend_synchronize(io.get());
            signal(input_ok);
            compute();
            signal(done);
        }
    }

    void set_threads() {
        if (n_threads > tp_size) {
            ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
            ggml_threadpool_t old = tp;
            tp      = tp_new(&tpp);
            tp_size = n_threads;
            tp_set(cpu.get(), tp);
            if (old != nullptr) {
                tp_free(old);
            }
        }
        set_n_threads(cpu.get(), n_threads);
    }

    void compute() {
        const int64_t t0 = ggml_time_us();
        set_threads();

        float * res = (float *) ggml_backend_buffer_get_base(buf_rows.get());
        memset(res + n_embd, 0, jb.n_rows*n_embd*sizeof(float));

        const uint8_t * in = (const uint8_t *) ggml_backend_buffer_get_base(buf_in.get());
        const float   * w  = (const float *) (in + jb.off_w);
        chain & c = jb.l->cpu;
        for (size_t first = 0; first < jb.sel.size(); first += n_chunk) {
            const int64_t n = std::min<int64_t>(n_chunk, jb.sel.size() - first);
            for (int64_t i = 0; i < n_chunk; ++i) {
                const selection s = i < n ? jb.sel[first + i] : selection { 0, 0, -1 };
                ((int32_t *) c.tok->data)[i] = s.tok;
                ((int32_t *) c.sel->data)[i] = std::max(s.expert, 0);
                ((int32_t *) c.ids->data)[i] = s.expert;
            }
            if (ggml_backend_graph_compute(cpu.get(), c.graph) != GGML_STATUS_SUCCESS) {
                if (!failed.exchange(true)) {
                    LLAMA_LOG_ERROR("LLAMA_MOE_PROMPT_CPU: failed to compute experts on the CPU, the results are invalid\n");
                }
                std::fill(res + n_embd, res + (jb.n_rows + 1)*n_embd, NAN);
                return;
            }
            for (int64_t i = 0; i < n; ++i) {
                const selection & s = jb.sel[first + i];
                const float   f   = w[(int64_t) s.tok*jb.n_used + s.k];
                const float * src = (const float *) c.out->data + i*n_embd;
                float       * dst = res + (int64_t) jb.row[s.tok]*n_embd;
                for (int64_t j = 0; j < n_embd; ++j) {
                    dst[j] += f*src[j];
                }
            }
        }
        us_job  = ggml_time_us() - t0;
        us_cpu += us_job;
    }

    bool init_cpu() {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            return false;
        }
        tp_new        = (decltype(tp_new))  ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
        tp_free       = (decltype(tp_free)) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
        tp_set        = (decltype(tp_set))  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (tp_new == nullptr || tp_free == nullptr || tp_set == nullptr || set_n_threads == nullptr) {
            return false;
        }
        cpu.reset(ggml_backend_dev_init(dev, nullptr));
        return cpu != nullptr;
    }

    // the chain of a layer, from the graph that the model builds for the host experts
    bool init_chain(ggml_context * ctx0, layer & l, llama_moe_cache_build_experts_t build, void * user_data) {
        ggml_tensor * t_in  = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_chunk);
        ggml_tensor * t_sel = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_chunk);
        ggml_tensor * t_ids = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_chunk);
        ggml_tensor * t_out = build(t_in, t_sel, t_ids, false, user_data);

        std::unordered_set<const ggml_tensor *> seen;
        std::vector<const ggml_tensor *> stack = { t_out };
        while (!stack.empty()) {
            const ggml_tensor * t = stack.back();
            stack.pop_back();
            if (t != nullptr && seen.insert(t).second) {
                stack.push_back(t->view_src);
                stack.insert(stack.end(), std::begin(t->src), std::end(t->src));
            }
        }
        const size_t n_nodes = seen.size() + 8;

        chain c;
        ggml_init_params params = { n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
        c.ctx.reset(ggml_init(params));
        ggml_context * ctx_c = c.ctx.get();
        c.all = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, n_embd, 1);
        c.tok = ggml_new_tensor_1d(ctx_c, GGML_TYPE_I32, n_chunk);
        c.sel = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, 1, n_chunk);
        c.ids = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, 1, n_chunk);
        // the data of all moves with each job: the context has no buffer for it, the CPU reads its data
        ggml_tensor * in = ggml_reshape_3d(ctx_c, ggml_get_rows(ctx_c, c.all, c.tok), n_embd, 1, n_chunk);
        std::unordered_map<const ggml_tensor *, ggml_tensor *> map = { { t_in, in }, { t_sel, c.sel }, { t_ids, c.ids } };
        c.out = llama_moe_prompt_cpu_copy_graph(ctx_c, t_out, map);
        if (c.out == nullptr || c.out->type != GGML_TYPE_F32 || c.out->view_src != nullptr || !ggml_is_contiguous(c.out) ||
                c.out->ne[0] != n_embd || ggml_nrows(c.out) != n_chunk) {
            return false;
        }
        c.graph = ggml_new_graph_custom(ctx_c, n_nodes, false);
        ggml_build_forward_expand(c.graph, c.out);

        // the inputs and nodes one after the other in the scratch memory that all the chains share
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        const size_t align = ggml_backend_buft_get_alignment(buft);
        std::vector<ggml_tensor *> ts = { c.tok, c.sel, c.ids };
        size_t size = 0;
        for (int i = 0; i < ggml_graph_n_nodes(c.graph); ++i) {
            ts.push_back(ggml_graph_node(c.graph, i));
        }
        for (const ggml_tensor * t : ts) {
            size += t->view_src == nullptr ? GGML_PAD(ggml_nbytes(t), align) : 0;
        }
        if (!scratch || ggml_backend_buffer_get_size(scratch.get()) < size) {
            if (scratch) {
                scratch_old.push_back(std::move(scratch));
            }
            scratch.reset(ggml_backend_buft_alloc_buffer(buft, size));
            if (!scratch) {
                return false;
            }
        }
        size_t used = 0;
        for (ggml_tensor * t : ts) {
            if (t->view_src != nullptr) {
                if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                    return false;
                }
                continue;
            }
            if (ggml_backend_tensor_alloc(scratch.get(), t, (uint8_t *) ggml_backend_buffer_get_base(scratch.get()) + used) != GGML_STATUS_SUCCESS) {
                return false;
            }
            used += GGML_PAD(ggml_nbytes(t), align);
        }
        l.cpu = std::move(c);
        return true;
    }

    static ggml_backend_buffer_type_t host_buft(ggml_backend_t backend) {
        ggml_backend_buffer_type_t res = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        return res != nullptr && ggml_backend_buft_is_host(res) ? res : ggml_backend_cpu_buffer_type();
    }

    // the host memory that the backend and the CPU share, once
    bool init(ggml_backend_t backend, int64_t n_embd_new, int64_t n_batch, int64_t n_ubatch) {
        if (n_embd != 0) {
            return n_embd == n_embd_new && ggml_backend_get_device(io.get()) == ggml_backend_get_device(backend);
        }
        ggml_backend_buffer_type_t buft = host_buft(backend);
        n_rows_max = std::clamp<int64_t>(n_rows_max, 1, std::max(n_batch, n_ubatch));
        n_rows_cur = std::min(n_rows_max, n_ubatch);
        buf_rows.reset(ggml_backend_buft_alloc_buffer(buft, (n_rows_max + 1)*n_embd_new*sizeof(float)));
        io.reset(ggml_backend_dev_init(ggml_backend_get_device(backend), nullptr));
        ctx.reset(ggml_init({ 2*1024*ggml_tensor_overhead(), nullptr, true }));
        if (!buf_rows || !io || !ctx || !init_cpu()) {
            return false;
        }
        ggml_backend_buffer_set_usage(buf_rows.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        memset(ggml_backend_buffer_get_base(buf_rows.get()), 0, ggml_backend_buffer_get_size(buf_rows.get()));
        if (!llama_thread_start(worker, [this] { loop(); })) {
            LLAMA_LOG_WARN("LLAMA_MOE_PROMPT_CPU: no thread for the CPU part, the device computes all experts\n");
            return false;
        }
        n_embd = n_embd_new;
        LLAMA_LOG_INFO("LLAMA_MOE_PROMPT_CPU: uncached experts with few tokens of a prompt ubatch are computed on the CPU, up to %lld rows (%.1f MiB)\n",
            (long long) n_rows_max, ggml_backend_buffer_get_size(buf_rows.get())/1048576.0);
        return true;
    }

    // the two speeds, before the first split
    void measure(layer & l, const std::vector<int32_t> & experts, const ggml_tensor * cur, double expert_bytes) {
        auto round = [this](double x) { return on_grid(x); };
        if (link_bps > 0.0 && cal > 0.0) {
            return;
        }
        void * in = ggml_backend_buffer_get_base(buf_in.get());
        const size_t size = std::min<size_t>(ggml_nbytes(cur), 16u << 20);
        double read_us = 1e30;
        for (int i = 0; i < 3; ++i) {
            const int64_t t0 = ggml_time_us();
            ggml_backend_tensor_get_async(io.get(), cur, in, 0, size);
            ggml_backend_synchronize(io.get());
            read_us = std::min<double>(read_us, std::max<int64_t>(ggml_time_us() - t0, 1));
        }
        if (link_bps <= 0.0) {
            link_bps = 1e9*round(size/read_us/1e3);
        }
        if (cal <= 0.0) {
            // 32 experts with 8 tokens each
            const int64_t n_tok = size/(n_embd*sizeof(float));
            chain & c = l.cpu;
            c.all->data  = in;
            c.all->ne[1] = n_tok;
            c.all->nb[2] = c.all->nb[3] = c.all->nb[1]*n_tok;
            set_threads();
            double best = 1e30;
            for (int i = 0; i < 4; ++i) {
                for (int64_t j = 0; j < n_chunk; ++j) {
                    const int32_t e = experts[(i*32 + j/8) % experts.size()];
                    ((int32_t *) c.tok->data)[j] = (int32_t) (j % n_tok);
                    ((int32_t *) c.sel->data)[j] = e;
                    ((int32_t *) c.ids->data)[j] = e;
                }
                const int64_t t0 = ggml_time_us();
                if (ggml_backend_graph_compute(cpu.get(), c.graph) != GGML_STATUS_SUCCESS) {
                    break;
                }
                if (i > 0) { // the first one starts the threads
                    best = std::min<double>(best, ggml_time_us() - t0);
                }
            }
            // rather too slow than too fast: a CPU that is late holds up the device
            cal = std::clamp(round((grid > 1 ? 1.05 : 1.19)*best/(1e6*expert_bytes*(32/45e9 + n_chunk/180e9))), 1.0/16, 1024.0);
        }
        LLAMA_LOG_INFO("LLAMA_MOE_PROMPT_CPU: planned with a link of %.1f GB/s and a CPU cost of %.3g\n", link_bps/1e9, cal);
    }

    // the split of a layer. ids: the experts of all tokens of the graph
    void split(llama_moe_cache & cache, layer & l, ggml_backend_t backend, const std::vector<int32_t> & ids, int64_t n_used, const std::vector<ggml_tensor *> & cur, seed_mode seed) {
        const ggml_tensor * w0 = l.ws.front();
        const int32_t n_expert = (int32_t) w0->ne[2];
        const int64_t n_tokens = (int64_t) ids.size()/n_used;

        std::vector<int32_t> counts(n_expert, 0);
        for (const int32_t id : ids) {
            GGML_ASSERT(id >= 0 && id < n_expert);
            counts[id]++;
        }

        // the experts that the cache admits, in the order of llama_moe_cache::seed
        std::vector<bool> admit(n_expert, false);
        if (keep && seed != SEED_NONE) {
            std::vector<int32_t> last;
            if (seed == SEED_COUNTS && cache.get_seed_counts(w0) != nullptr) {
                last = *cache.get_seed_counts(w0);
            }
            if (last.empty()) {
                last.assign(n_expert, 0);
                for (size_t i = ids.size() - ggml_nelements(cur.back())/n_embd*n_used; i < ids.size(); ++i) {
                    last[ids[i]]++;
                }
            }
            std::vector<int32_t> top;
            for (int32_t e = 0; e < n_expert; ++e) {
                if (last[e] > 0 && (seed == SEED_LAST || counts[e] > 0)) {
                    top.push_back(e);
                }
            }
            const size_t n = std::min(top.size(), cache.n_seed(w0));
            std::partial_sort(top.begin(), top.begin() + n, top.end(), [&](int32_t a, int32_t b) { return last[a] != last[b] ? last[a] > last[b] : a < b; });
            for (size_t i = 0; i < n; ++i) {
                admit[top[i]] = true;
            }
        }

        std::vector<int32_t> order;
        size_t n_admit = 0;
        std::vector<ggml_backend_copy_region> cached;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (counts[e] > 0 && cache.copy_experts(backend, w0, const_cast<ggml_tensor *>(w0), e, e, &cached) <= 0) {
                if (admit[e]) {
                    n_admit++;
                } else {
                    order.push_back(e);
                }
            }
        }
        n_layers++;
        n_miss += order.size() + n_admit;
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return counts[a] != counts[b] ? counts[a] < counts[b] : a < b; });

        // the tokens of each expert
        std::vector<int32_t> first(n_expert + 1, 0);
        for (int32_t e = 0; e < n_expert; ++e) {
            first[e + 1] = first[e] + counts[e];
        }
        std::vector<int32_t> at(first.begin(), first.end() - 1);
        std::vector<int32_t> pos(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            pos[at[ids[i]]++] = (int32_t) i;
        }

        double expert_bytes = 0.0;
        for (const ggml_tensor * w : l.ws) {
            expert_bytes += w->nb[2];
        }
        const size_t bytes_cur = n_tokens*n_embd*sizeof(float);

        size_t n_take = 0;
        if (n_force > 0) {
            while (n_take < order.size() && counts[order[n_take]] <= n_force) {
                n_take++;
            }
        } else if (!order.empty()) {
            measure(l, order, cur[0], expert_bytes);
            llama_moe_prompt_cpu_cost cost;
            cost.upload     = 1e3*expert_bytes/link_bps;
            cost.cpu_expert = cal*1e3*expert_bytes/45e9;
            cost.cpu_token  = cal*1e3*expert_bytes/180e9;
            cost.row        = 1e3*n_embd*sizeof(float)/link_bps;
            cost.start      = 1e3*bytes_cur/link_bps;
            if (n_adapt > 0) {
                tuning & t = tune[(int) std::lround(std::log2((double) n_tokens))];
                cost.cpu_expert *= t.f_cpu;
                cost.cpu_token  *= t.f_cpu;
                cost.upload     *= t.f_dev;
                tuned = t.n < n_adapt ? &t : nullptr;
            }
            std::vector<int32_t> n(order.size());
            for (size_t i = 0; i < order.size(); ++i) {
                n[i] = counts[order[i]];
            }
            n_take = llama_moe_prompt_cpu_split(n, cost, n_admit);
        }

        // their selections and the rows of their tokens, as long as these fit
        jb.sel.clear();
        jb.n_rows = 0;
        size_t n_taken = 0;
        for (; n_taken < n_take; ++n_taken) {
            const int32_t e = order[n_taken];
            int64_t n_new = 0;
            for (int32_t i = first[e]; i < first[e + 1]; ++i) {
                n_new += jb.row[pos[i]/n_used] == 0;
            }
            if (jb.n_rows + n_new > n_rows_cur) {
                break;
            }
            for (int32_t i = first[e]; i < first[e + 1]; ++i) {
                const int32_t t = (int32_t) (pos[i]/n_used);
                if (jb.row[t] == 0) {
                    jb.row[t] = (int32_t) ++jb.n_rows;
                }
                jb.sel.push_back({ t, (int32_t) (pos[i]%n_used), e });
            }
            l.left[e] = counts[e];
            ((int32_t *) l.map->data)[e] = -1;
        }
        jb.n_tokens = n_tokens;
        jb.n_used   = n_used;
        jb.off_w    = GGML_PAD(bytes_cur, 64);
        n_cpu += n_taken;
        n_sel += jb.sel.size();
        n_job_cpu = n_taken;
        n_job_up  = order.size() + n_admit - n_taken;
        if (link_bps > 0.0 && cal > 0.0) {
            // against the first plan: the factors are of it
            plan_start = 1e3*bytes_cur/link_bps;
            plan_cpu   = cal*1e3*expert_bytes*(n_taken/45e9 + jb.sel.size()/180e9);
            plan_up    = 1e3*expert_bytes/link_bps;
        }
    }
};

llama_moe_prompt_cpu::llama_moe_prompt_cpu() : pimpl(new impl()) {
}

llama_moe_prompt_cpu::~llama_moe_prompt_cpu() = default;

std::unique_ptr<llama_moe_prompt_cpu> llama_moe_prompt_cpu::create(double cached_frac) {
    if (env_int("LLAMA_MOE_PROMPT_CPU", 0) != 1) {
        return nullptr;
    }
    if (100.0*cached_frac >= (double) env_int("LLAMA_MOE_PROMPT_CPU_CACHED_MAX", 60)) {
        LLAMA_LOG_INFO("LLAMA_MOE_PROMPT_CPU: the MoE cache holds %.0f%% of the experts: prompts upload the others, the CPU computes none\n", 100.0*cached_frac);
        return nullptr;
    }
    return std::unique_ptr<llama_moe_prompt_cpu>(new llama_moe_prompt_cpu());
}

ggml_tensor * llama_moe_prompt_cpu::build_ids(const llm_graph_context & g, const llama_moe_cache & cache, const llama_moe_cache_layer & layer, ggml_tensor * selected,
        ggml_tensor * cur, ggml_tensor * weights, llama_moe_cache_build_experts_t build, void * user_data) {
    const int32_t il       = layer.il;
    const int64_t n_used   = selected->ne[0];
    const int64_t n_tokens = selected->ne[1];
    if (il < 0 || n_tokens <= llama_moe_cache::n_small_max || layer.weight_before_ffn || layer.biases || !g.loras->empty() ||
            (g.hdmd != nullptr && !g.hdmd->rot.empty()) || g.cparams.moe_cache_cpu_share != 0.0f || g.cparams.moe_random_routing || cache.direct_io()) {
        return nullptr;
    }
    // a layer without a cache has no backend
    if (cache.get_experts(layer.down_exps, il) == nullptr) {
        return nullptr;
    }
    ggml_backend_t backend = cache.backend(il);
    if (backend == nullptr || cur->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || ggml_nelements(weights) != n_used*n_tokens || ggml_nelements(cur) != cur->ne[0]*n_tokens) {
        return nullptr;
    }

    // their matmuls give zero for the id -1 at any batch size (RPC: for tests)
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const char * name = reg != nullptr ? ggml_backend_reg_name(reg) : "";
    if (strcmp(name, "CUDA") != 0 && strcmp(name, "ROCm") != 0 && strcmp(name, "RPC") != 0) {
        return nullptr;
    }

    std::vector<const ggml_tensor *> ws;
    for (ggml_tensor * w : { layer.gate_up_exps, layer.up_exps, layer.gate_exps, layer.down_exps }) {
        if (w == nullptr) {
            continue;
        }
        if (w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer) || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || w->ne[3] != 1) {
            return nullptr;
        }
        ws.push_back(w);
    }
    // the device computes the experts of a ubatch of this size from the host memory
    ggml_tensor * x = ggml_new_tensor_3d(g.ctx0, GGML_TYPE_F32, ws.front()->ne[0], 1, n_tokens);
    if (!ggml_backend_offload_op(backend, ggml_mul_mat_id(g.ctx0, const_cast<ggml_tensor *>(ws.front()), x, selected))) {
        return nullptr;
    }

    impl & p = *pimpl;
    if (!p.init(backend, cur->ne[0], g.cparams.n_batch, g.cparams.n_ubatch)) {
        return nullptr;
    }
    impl::layer & l = p.layers[il];
    if (!l.tried) {
        l.tried = true;
        const int64_t n_expert = ws.front()->ne[2];
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(impl::host_buft(backend), n_expert*sizeof(int32_t)));
        if (p.init_chain(g.ctx0, l, build, user_data) && buf) {
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            l.map  = ggml_new_tensor_2d(p.ctx.get(), GGML_TYPE_I32, 1, n_expert);
            l.rows = ggml_new_tensor_2d(p.ctx.get(), GGML_TYPE_F32, p.n_embd, p.n_rows_max + 1);
            ggml_format_name(l.map,  "moe_prompt_cpu.%d.map",  il);
            ggml_format_name(l.rows, "moe_prompt_cpu.%d.rows", il);
            GGML_ASSERT(ggml_backend_tensor_alloc(buf.get(), l.map, ggml_backend_buffer_get_base(buf.get())) == GGML_STATUS_SUCCESS);
            GGML_ASSERT(ggml_backend_tensor_alloc(p.buf_rows.get(), l.rows, ggml_backend_buffer_get_base(p.buf_rows.get())) == GGML_STATUS_SUCCESS);
            p.buf_maps.push_back(std::move(buf));
            p.of_input[l.map]  = il;
            p.of_input[l.rows] = il;
            for (const ggml_tensor * w : ws) {
                p.of_weight[w] = il;
            }
            l.ws = ws;
            p.fit_rows(l);
        } else {
            LLAMA_LOG_WARN("LLAMA_MOE_PROMPT_CPU: layer %d stays on the device\n", il);
        }
    }
    if (l.map == nullptr) {
        return nullptr;
    }
    l.backend = backend;
    p.n_threads = (int32_t) (p.n_thr_env > 0 ? p.n_thr_env : std::max(1, g.cparams.n_threads_batch));

    if (!ggml_is_contiguous(cur)) {
        cur = ggml_cont(g.ctx0, cur);
    }
    if (!ggml_is_contiguous(weights)) {
        weights = ggml_cont(g.ctx0, weights);
    }
    ggml_tensor * sel = ggml_is_contiguous(selected) ? selected : ggml_cont(g.ctx0, selected);

    // the row of the CPU result of each token, written by the callback: a leaf on the device
    ggml_tensor * row = ggml_new_tensor_1d(g.ctx0, GGML_TYPE_I32, n_tokens);
    ggml_backend_sched_set_tensor_backend(g.sched, row, backend);
    g.cb(row, "ffn_moe_prompt_row", il);

    ggml_tensor * ids = ggml_get_rows(g.ctx0, l.map, ggml_reshape_1d(g.ctx0, sel, n_used*n_tokens));
    ggml_backend_sched_set_tensor_backend(g.sched, ids, backend);
    g.cb(ids, "ffn_moe_prompt_map", il);
    if (selected->flags & GGML_TENSOR_FLAG_OUTPUT) {
        ggml_set_output(ids); // the routing kept for a later seed (llama_context::moe_cache_ids)
    }
    ids = ggml_reshape_2d(g.ctx0, ids, n_used, n_tokens);
    ids->flags |= selected->flags & GGML_TENSOR_FLAG_OUTPUT;
    // for the callback, the graph keeps them until then
    ids->src[1] = sel;
    ids->src[2] = cur;
    ids->src[3] = weights;
    ids->src[4] = row;
    g.cb(ids, "ffn_moe_prompt_ids", il);
    ggml_build_forward_expand(g.gf, ids);
    return ids;
}

ggml_tensor * llama_moe_prompt_cpu::build_out(const llm_graph_context & g, const llama_moe_cache & cache, int32_t il, ggml_tensor * ids, ggml_tensor * out) {
    // the experts of the device first: the scheduler waits for the CPU at the next node
    ggml_build_forward_expand(g.gf, out);
    ggml_tensor * part = ggml_get_rows(g.ctx0, pimpl->layers.at(il).rows, ids->src[4]);
    ggml_backend_sched_set_tensor_backend(g.sched, part, cache.backend(il));
    g.cb(part, "ffn_moe_prompt_cpu", il);
    return ggml_add(g.ctx0, out, part);
}

void llama_moe_prompt_cpu::pin(ggml_backend_sched_t sched, ggml_cgraph * graph) const {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        if (t->op != GGML_OP_GET_ROWS) {
            continue;
        }
        const auto it = pimpl->of_input.find(t->src[0]);
        if (it == pimpl->of_input.end()) {
            continue;
        }
        const impl::layer & l = pimpl->layers.at(it->second);
        ggml_backend_sched_set_tensor_backend(sched, t, l.backend);
        if (t->src[0] == l.rows) {
            ggml_backend_sched_set_tensor_backend(sched, t->src[1], l.backend);
        }
    }
}

bool llama_moe_prompt_cpu::is_input(const ggml_tensor * t) const {
    return pimpl->of_input.count(t) > 0;
}

const ggml_tensor * llama_moe_prompt_cpu::map_weight(const ggml_tensor * src) const {
    const auto it = pimpl->of_input.find(src);
    return it != pimpl->of_input.end() && pimpl->layers.at(it->second).map == src ? pimpl->layers.at(it->second).ws.front() : nullptr;
}

const std::vector<int32_t> * llama_moe_prompt_cpu::left_out(const ggml_tensor * w) const {
    const auto it = pimpl->of_weight.find(w);
    if (it == pimpl->of_weight.end()) {
        return nullptr;
    }
    const auto & left = pimpl->layers.at(it->second).left;
    return left.empty() ? nullptr : &left;
}

ggml_tensor * llama_moe_prompt_cpu::map_ids(const ggml_tensor * dst, ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (is_map_ids(ggml_graph_node(graph, i), dst)) {
            return ggml_graph_node(graph, i);
        }
    }
    GGML_ABORT("LLAMA_MOE_PROMPT_CPU: the split of a map has no ids");
}

void llama_moe_prompt_cpu::wait_input() {
    pimpl->wait_input();
}

bool llama_moe_prompt_cpu::copy(llama_moe_cache & cache, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, bool routed, seed_mode seed) {
    impl & p = *pimpl;
    const auto it = p.of_input.find(src);
    if (it == p.of_input.end()) {
        return false;
    }
    impl::layer & l = p.layers.at(it->second);

    if (src == l.rows) {
        const int64_t t0 = ggml_time_us();
        int64_t t_dev = 0;
        if (!p.jb.sel.empty() && (p.tuned != nullptr || p.log_layers)) {
            ggml_backend_synchronize(backend);
            t_dev = ggml_time_us();
        }
        p.wait_done();
        const int64_t t1 = ggml_time_us();
        p.us_wait += t1 - t0;
        if (t_dev > 0) {
            if (p.log_layers) {
                LLAMA_LOG_INFO("LLAMA_MOE_PROMPT_CPU: layer %d: %lld tokens, %lld experts on the CPU (%lld selections, %lld rows), %lld uploaded: device %.2f ms, "
                    "CPU %.2f ms (planned %.2f + %.2f input), done after %.2f ms, upload planned %.3f ms each\n", it->second, (long long) p.jb.n_tokens, (long long) p.n_job_cpu,
                    (long long) p.jb.sel.size(), (long long) p.jb.n_rows, (long long) p.n_job_up, (t_dev - p.t_split)/1e3, p.us_job/1e3, p.plan_cpu, p.plan_start,
                    (t1 - p.t_split)/1e3, p.plan_up);
            }
            if (p.tuned != nullptr) {
                p.measured((t_dev - p.t_split)/1e3);
            }
        }
        // row 0 is zero
        GGML_ASSERT(p.jb.n_rows < dst->ne[1]);
        ggml_backend_tensor_set_async(backend, dst, src->data, 0, (p.jb.n_rows + 1)*src->nb[1]);
        return true;
    }

    // a graph that failed can leave a job behind
    p.wait_done();

    // the ubatches of the graph, in the order in which they run
    std::vector<ggml_tensor *> ids, cur, weights, row;
    int64_t n_tokens = 0;
    int64_t n_used   = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        if (!is_map_ids(t, dst)) {
            continue;
        }
        ids.push_back(t->src[1]);
        cur.push_back(t->src[2]);
        weights.push_back(t->src[3]);
        row.push_back(t->src[4]);
        n_used    = t->ne[0];
        n_tokens += t->ne[1];
    }
    GGML_ASSERT(!ids.empty());

    // the last upload of the map, the rows and their numbers read host memory that is written below
    std::vector<int32_t> ids_host(n_used*n_tokens);
    size_t off = 0;
    for (const ggml_tensor * t : ids) {
        ggml_backend_tensor_get_async(backend, t, ids_host.data() + off, 0, ggml_nbytes(t));
        off += ggml_nelements(t);
    }
    ggml_backend_synchronize(backend);

    int32_t * map = (int32_t *) l.map->data;
    std::iota(map, map + l.map->ne[1], 0);
    l.left.assign(l.map->ne[1], 0);
    p.jb.l      = &l;
    p.jb.n_rows = 0;
    p.jb.sel.clear();
    p.jb.row.assign(n_tokens, 0);
    p.tuned     = nullptr;

    // the input of all tokens, then their router weights
    const size_t size_in = GGML_PAD(n_tokens*p.n_embd*sizeof(float), 64) + n_tokens*n_used*sizeof(float);
    if (routed && p.size_in < size_in) {
        ggml_backend_buffer_type_t buft = impl::host_buft(backend);
        p.buf_in.reset(ggml_backend_buft_alloc_buffer(buft, size_in));
        p.size_in = p.buf_in ? size_in : 0;
    }
    if (routed && p.buf_in) {
        p.split(cache, l, backend, ids_host, n_used, cur, seed);
    }

    if (!p.jb.sel.empty()) {
        // on a queue of its own, next to the uploads: the device has computed them (synchronized above) and does not reuse them before wait_input
        uint8_t * in = (uint8_t *) ggml_backend_buffer_get_base(p.buf_in.get());
        l.cpu.all->data  = in;
        l.cpu.all->ne[1] = n_tokens;
        l.cpu.all->nb[2] = l.cpu.all->nb[3] = l.cpu.all->nb[1]*n_tokens;
        size_t off_c = 0;
        size_t off_w = p.jb.off_w;
        for (size_t k = 0; k < cur.size(); ++k) {
            ggml_backend_tensor_get_async(p.io.get(), weights[k], in + off_w, 0, ggml_nbytes(weights[k]));
            ggml_backend_tensor_get_async(p.io.get(), cur[k],     in + off_c, 0, ggml_nbytes(cur[k]));
            off_w += ggml_nbytes(weights[k]);
            off_c += ggml_nbytes(cur[k]);
        }
        p.n_jobs++;
        p.input_ok = false;
        p.done     = false;
        {
            std::lock_guard<std::mutex> lk(p.mtx);
            p.queued = true;
        }
        p.cv.notify_all();
    }

    ggml_backend_tensor_set_async(backend, dst, map, 0, ggml_nbytes(l.map));
    off = 0;
    for (ggml_tensor * t : row) {
        ggml_backend_tensor_set_async(backend, t, p.jb.row.data() + off, 0, ggml_nbytes(t));
        off += ggml_nelements(t);
    }
    p.t_split = ggml_time_us();
    return true;
}

int64_t llama_moe_prompt_cpu::max_tokens(double upload_bytes) const {
    if (pimpl->n_max_env > 0) {
        return pimpl->n_max_env;
    }
    // Streaming every uncached expert ahead of the device takes about their upload time F, whatever the length; waiting for the routing costs time per
    // token, so it wins up to a length that grows with F
    const double link = pimpl->link_bps > 0.0 ? pimpl->link_bps : 12e9;
    return std::clamp<int64_t>((int64_t) (3.4*1e3*upload_bytes/link), 3072, 20480);
}

void llama_moe_prompt_cpu::set_rows(int64_t n_tokens) {
    impl & p = *pimpl;
    if (p.n_embd == 0) {
        return;
    }
    p.n_rows_cur = std::clamp<int64_t>(n_tokens, 1, p.n_rows_max);
    for (auto & [il, l] : p.layers) {
        p.fit_rows(l);
    }
}
