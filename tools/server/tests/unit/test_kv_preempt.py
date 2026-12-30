# SPDX-License-Identifier: AGPL-3.0-only AND MIT
# Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
import threading
import time
import pytest
from utils import *

server = ServerPreset.tinyllama2()

# 4 slots share a 256 cell pool: every request fits on its own, but together they do not
N_CTX = 256
N_SLOTS = 4


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = N_SLOTS
    server.n_ctx = N_CTX
    server.kv_unified = True
    server.server_metrics = True
    server.temperature = 0.0
    yield


def run_completions(n_predict_vals):
    # the prompts of one request start together, separate requests may arrive too late to fill the pool
    def run(n_predict):
        n_prompts = n_predict_vals.count(n_predict)
        res = server.make_request("POST", "/completion", {"prompt": ["A"] * n_prompts, "n_predict": n_predict})
        bodies = res.body if isinstance(res.body, list) else [res.body] * n_prompts
        results = []
        for body in bodies:
            result = ServerResponse()
            result.headers = res.headers
            result.status_code = res.status_code
            result.body = body
            results.append(result)
        return results

    lengths = sorted(set(n_predict_vals))
    results = dict(zip(lengths, parallel_function_calls([(run, (n_predict,)) for n_predict in lengths])))
    return [results[n_predict].pop() for n_predict in n_predict_vals]


def get_preempt_metrics():
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    values = {}
    for line in res.body.splitlines():
        for name in ("kv_preemptions_total", "kv_preempted_tokens_total"):
            if line.startswith(f"llamacpp:{name} "):
                values[name] = float(line.split(" ", 1)[1])
    return values


def stream_completion(n_predict):
    chunks = list(server.make_stream_request("POST", "/completion", data={
        "prompt": "A",
        "n_predict": n_predict,
        "stream": True,
    }))
    return chunks


# negative control: without preemption the pool is aborted as a whole
def test_kv_preempt_off_fails():
    server.no_kv_unified_preempt = True
    server.start()
    results = run_completions([70, 70, 70, 70])
    assert any(res.status_code != 200 for res in results)
    assert get_preempt_metrics() == {"kv_preemptions_total": 0, "kv_preempted_tokens_total": 0}


@pytest.mark.parametrize(
    "n_predict_vals,expect_preempt",
    [
        ([70, 70, 70, 70], True),
        ([90, 90, 40, 90], True),
        ([90, 90, 90, 90], True),
        ([80, 40, 80, 80], False),  # the short request ends in time, the pool is enough
    ],
)
def test_kv_preempt_completes_all(n_predict_vals, expect_preempt):
    server.start()
    results = run_completions(n_predict_vals)
    for res, n_predict in zip(results, n_predict_vals):
        assert res.status_code == 200
        assert res.body["timings"]["predicted_n"] == n_predict
        assert len(res.body["content"]) > 0
    metrics = get_preempt_metrics()
    assert (metrics["kv_preemptions_total"] > 0) == expect_preempt
    assert (metrics["kv_preempted_tokens_total"] > 0) == expect_preempt


def test_kv_preempt_streams_without_errors():
    server.start()
    n_predict_vals = [90, 90, 90, 90]
    results = parallel_function_calls([(stream_completion, (n,)) for n in n_predict_vals])
    for chunks, n_predict in zip(results, n_predict_vals):
        assert chunks is not None
        assert all("error" not in chunk for chunk in chunks)
        assert chunks[-1]["stop"]
        assert chunks[-1]["timings"]["predicted_n"] == n_predict
        assert len("".join(c["content"] for c in chunks)) > 0


def test_kv_preempt_no_pressure_is_unchanged():
    server.start()
    results = run_completions([20, 20, 20, 20])
    for res in results:
        assert res.status_code == 200
        assert res.body["timings"]["predicted_n"] == 20
    assert get_preempt_metrics() == {"kv_preemptions_total": 0, "kv_preempted_tokens_total": 0}


# a group of completions shares its prompt and cannot be paused: a pausable request waits for it instead of failing
def test_kv_preempt_waits_for_group():
    server.start()
    for _ in range(8):
        tasks = [
            (server.make_request, ("POST", "/completion", {"prompt": "A", "n_predict": 125, "n_cmpl": 2})),
            (server.make_request, ("POST", "/completion", {"prompt": "A", "n_predict": 90})),
        ]
        group, single = parallel_function_calls(tasks)
        assert group.status_code == 200
        assert single.status_code == 200
        assert single.body["timings"]["predicted_n"] == 90


MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"


@pytest.mark.parametrize("spec_type", ["draft-simple", "ngram-mod"])
@pytest.mark.parametrize("n_predict_vals", [[70, 70, 70, 70], [90, 90, 90, 90]])
def test_kv_preempt_with_speculative_decoding(spec_type, n_predict_vals):
    global server
    server = ServerPreset.stories15m_moe()
    server.n_slots = N_SLOTS
    server.n_ctx = N_CTX
    server.kv_unified = True
    server.fa = "off"
    server.temperature = 0.0
    server.spec_type = spec_type
    server.spec_draft_n_min = 4
    server.spec_draft_n_max = 8
    if spec_type == "draft-simple":
        server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.start()
    results = run_completions(n_predict_vals)
    for res, n_predict in zip(results, n_predict_vals):
        assert res.status_code == 200
        assert res.body["timings"]["predicted_n"] == n_predict


# short requests keep coming, a bigger request that arrives while a request is paused must not wait for them to stop
def test_kv_preempt_does_not_starve_a_request():
    server.start()
    t_end = time.time() + 8
    n_done = [0] * 3  # short requests completed by each client
    n_overtaken = []

    def short(k):
        while time.time() < t_end:
            res = server.make_request("POST", "/completion", {"prompt": f"{k} " + "the cat sat on a mat " * 5, "n_predict": 60})
            assert res.status_code == 200
            n_done[k] += 1

    threads = [threading.Thread(target=short, args=(k,)) for k in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.5)
    while time.time() < t_end - 1:
        n_start = sum(n_done)
        res = server.make_request("POST", "/completion", {"prompt": "big " + "a dog ran to the park and " * 12, "n_predict": 40})
        assert res.status_code == 200
        n_overtaken.append(sum(n_done) - n_start)
    for t in threads:
        t.join()
    assert get_preempt_metrics()["kv_preemptions_total"] > 0
    assert n_overtaken
    # count the requests that end first instead of the seconds, which depend on the load of the machine
    assert max(n_overtaken) <= 2 * N_SLOTS


# the tokens that are recomputed after a pause are not prompt tokens: they must not show in the timings and the metrics
def test_kv_preempt_timings():
    server.start()
    tasks = [
        (server.make_request, ("POST", "/completion", {
            "prompt": f"{i} Once upon a time, there was a", "n_predict": 110, "cache_prompt": False,
        }))
        for i in range(4)
    ]
    results = parallel_function_calls(tasks)
    assert get_preempt_metrics()["kv_preemptions_total"] > 0
    for res in results:
        assert res.status_code == 200
        assert res.body["timings"]["prompt_n"] == res.body["tokens_evaluated"]
        assert res.body["timings"]["predicted_n"] == 110
        assert res.body["timings"]["predicted_per_second"] > 0
    n_prompt = sum(res.body["tokens_evaluated"] for res in results)
    for line in server.make_request("GET", "/metrics").body.splitlines():
        if line.startswith("llamacpp:prompt_tokens_total "):
            assert float(line.split(" ", 1)[1]) == n_prompt


# two chats overlap and do not fit together: the paused one resumes when the other one ends and needs its cells.
# the ended chat goes to the prompt cache first, so its next turn reads only the new tokens
@pytest.mark.parametrize("cache_idle_slots", [True, False])
def test_kv_preempt_keeps_the_chat_that_ended(cache_idle_slots):
    server.cache_ram = 100
    server.no_cache_idle_slots = not cache_idle_slots
    server.start()
    prompts = [list(range(300 + 100 * i, 360 + 100 * i)) for i in range(2)]
    started = threading.Event()
    results = [None, None]
    t_end = [0.0, 0.0]

    def chat(i):
        if i == 1:
            assert started.wait(30)
        tokens = []
        for chunk in server.make_stream_request("POST", "/completion", data={
            "prompt": prompts[i], "n_predict": 100, "ignore_eos": True, "return_tokens": True, "stream": True,
        }):
            assert "error" not in chunk
            tokens += chunk.get("tokens", [])
            started.set()
        results[i] = tokens
        t_end[i] = time.time()

    threads = [threading.Thread(target=chat, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [len(tokens) for tokens in results] == [100, 100]
    assert get_preempt_metrics()["kv_preemptions_total"] > 0

    first = t_end.index(min(t_end))
    prompt = prompts[first] + results[first] + list(range(500, 510))
    res = server.make_request("POST", "/completion", {"prompt": prompt, "n_predict": 4})
    assert res.status_code == 200
    if cache_idle_slots:
        assert res.body["timings"]["prompt_n"] <= 16
    else:
        assert res.body["timings"]["prompt_n"] == len(prompt)


# a paused stream is silent for as long as the others need, its client has to be told: the notices are those of a parked slot
def test_kv_preempt_tells_a_streaming_client():
    server.start()

    def read_stream(_):
        url = f"http://{server.server_host}:{server.server_port}/completion"
        body = {"prompt": "A", "n_predict": 100, "stream": True, "ignore_eos": True}
        with requests.post(url, json=body, stream=True, timeout=120) as res:
            assert res.status_code == 200
            return [line.decode() for line in res.iter_lines() if line]

    streams = parallel_function_calls([(read_stream, (i,)) for i in range(N_SLOTS)])

    assert get_preempt_metrics()["kv_preemptions_total"] > 0
    told = [[line for line in lines if line.startswith(": ") and "keepalive" not in line] for lines in streams]
    assert any(told)
    for lines, notices in zip(streams, told):
        assert notices == [": preempted", ": resumed", ": recomputed"] * (len(notices) // 3)
        assert not any("error" in line for line in lines)
        # nothing is written between the two notices
        for i, line in enumerate(lines):
            if line == ": preempted":
                after = next(x for x in lines[i + 1:] if x != ": preempt-keepalive")
                assert after == ": resumed"


# SPDX-SnippetBegin
# Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
@pytest.mark.parametrize("passes", [False, True])
def test_a_short_request_may_pass_a_paused_one(monkeypatch, passes):
    global server
    monkeypatch.setenv("LLAMA_SERVER_PASS_PAUSED", "1" if passes else "0")
    server.n_ctx = 512
    server.n_slots = 4
    server.server_slots = True
    server.start()
    done = {}

    def ask(name, n_predict, prompt="Once upon a time there was a little"):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt, "n_predict": n_predict, "ignore_eos": True, "temperature": 0.0, "cache_prompt": False,
        })
        done[name] = (time.time(), res.status_code, res.body.get("tokens_predicted"))

    writers = [threading.Thread(target=ask, args=(f"writer {i}", 440)) for i in range(2)]
    for t in writers:
        t.start()
    while not any(s["is_processing"] and s.get("n_prompt_tokens") == 0 and s["next_token"][0]["n_decoded"] > 0
                  for s in server.make_request("GET", "/slots").body):
        assert any(t.is_alive() for t in writers)
    ask("short", 4)
    # too long to fit next to the paused request, it waits as before
    ask("long", 300)
    for t in writers:
        t.join()
    assert all(code == 200 for _, code, _ in done.values())
    assert [done[k][2] for k in ("writer 0", "writer 1", "short", "long")] == [440, 440, 4, 300]
    first_writer = min(done["writer 0"][0], done["writer 1"][0])
    assert (done["short"][0] < first_writer) == passes
    assert done["long"][0] > first_writer


# a client that sends the whole context as the limit may pass too. When its reply gets long, the older requests still come first
# SPDX-SnippetEnd
def test_a_request_without_a_real_limit_passes_but_ends_last(monkeypatch):
    global server
    monkeypatch.setenv("LLAMA_SERVER_PASS_PAUSED", "32")
    server.n_ctx = 512
    server.n_slots = 4
    server.server_slots = True
    server.start()
    done = {}

    def ask(name, n_predict):
        res = server.make_request("POST", "/completion", data={
            "prompt": "Once upon a time there was a little", "n_predict": n_predict, "ignore_eos": True, "temperature": 0.0, "cache_prompt": False,
        })
        done[name] = (time.time(), res.status_code, res.body.get("tokens_predicted"))

    def busy():
        return [s for s in server.make_request("GET", "/slots").body if s["is_processing"] and s["next_token"][0]["n_decoded"] > 0]

    writers = [threading.Thread(target=ask, args=(f"writer {i}", 440)) for i in range(2)]
    for t in writers:
        t.start()
    while not any(s.get("n_prompt_tokens") == 0 for s in busy()):
        assert any(t.is_alive() for t in writers)
    newest = threading.Thread(target=ask, args=("newest", 512))
    newest.start()
    # it runs before any of the older ones has ended
    while len(busy()) < 3:
        assert not done
    # and waits behind them after the 32 tokens that were counted for it
    most = 0
    while not done:
        most = max([most, *(s["next_token"][0]["n_decoded"] for s in busy() if s["params"]["n_predict"] == 512)])
    assert most in (32, 33)
    for t in [*writers, newest]:
        t.join()
    assert all(code == 200 for _, code, _ in done.values())
    assert [done[f"writer {i}"][2] for i in range(2)] == [440, 440]
    assert done["newest"][2] > 440
    assert done["newest"][0] > max(done["writer 0"][0], done["writer 1"][0])
