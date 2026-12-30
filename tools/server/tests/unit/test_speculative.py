# SPDX-License-Identifier: AGPL-3.0-only AND MIT
# Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
import pytest
from utils import *

# We use a F16 MOE gguf as main model, and q4_0 as draft model

server = ServerPreset.stories15m_moe()

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"

def create_server():
    global server
    server = ServerPreset.stories15m_moe()
    # set default values
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 4
    server.spec_draft_n_max = 8
    server.fa = "off"


@pytest.fixture(autouse=True)
def fixture_create_server():
    return create_server()


def test_accepted_draft_at_context_limit():
    # The fixture already has the 128-context Stories draft. Use it on both sides
    # so the two positions right at the boundary are accepted without synthetic ids.
    server.model_file = server.model_draft
    server.model_hf_repo = server.model_hf_file = None
    server.n_ctx = 256
    server.n_slots = 1
    server.spec_draft_n_min = 1
    server.spec_draft_n_max = 2
    server.enable_ctx_shift = False
    server.start()
    seed = server.make_request("POST", "/tokenize", data={
        "content": "Once upon a time there was a little girl", "add_special": True,
    }).body["tokens"]
    prompt = seed[:1] + (seed[1:] * 124)[:123]
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "temperature": 0.0, "n_predict": 12, "return_tokens": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["draft_n_accepted"] == 2
    assert res.body["truncated"]
    assert len(res.body["tokens"]) == 128 - len(prompt)


def test_with_and_without_draft():
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.2,
        "top_k": 5,
        "seed": 4242,
        "n_predict": 16,
        "return_tokens": True,
    }

    server.model_draft = None  # disable draft model
    server.spec_type = None
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    tokens_no_draft = res.body["tokens"]
    server.stop()

    # create new server with draft model
    create_server()
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    tokens_draft = res.body["tokens"]

    assert tokens_no_draft == tokens_draft

    server.stop()
    create_server()
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [0.0] * server.spec_draft_n_max
    server.start()
    res = server.make_request("POST", "/completion", data=request)

    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["timings"]["draft_n_accepted"] == 0
    assert res.body["tokens"] == tokens_no_draft


def test_different_draft_min_draft_max():
    global server
    test_values = [
        (1, 2),
        (1, 4),
        (4, 8),
        (4, 12),
        (8, 16),
    ]
    last_content = None
    for draft_min, draft_max in test_values:
        server.stop()
        server.spec_draft_n_min = draft_min
        server.spec_draft_n_max = draft_max
        server.start()
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "temperature": 0.0,
            "top_k": 1,
            "n_predict": 16,
        })
        assert res.status_code == 200
        if last_content is not None:
            assert last_content == res.body["content"]
        last_content = res.body["content"]


def test_synth_is_deterministic():
    global server
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [0.75 ** (i + 1) for i in range(server.spec_draft_n_max)]
    server.start()

    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.2,
        "top_k": 5,
        "seed": 4242,
        "n_predict": 32,
    }
    responses = [server.make_request("POST", "/completion", data=request) for _ in range(2)]

    for res in responses:
        assert res.status_code == 200
        assert res.body["timings"]["draft_n"] > 0
    assert responses[0].body["timings"]["draft_n"] == responses[1].body["timings"]["draft_n"]
    assert responses[0].body["timings"]["draft_n_accepted"] == responses[1].body["timings"]["draft_n_accepted"]


def test_synth_ignores_target_tokens():
    global server
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [1.0] * server.spec_draft_n_max
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 32,
    })

    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["timings"]["draft_n_accepted"] == res.body["timings"]["draft_n"]

    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 6,
        "grammar": 'root ::= "a"{5,5}',
    })
    assert res.status_code == 200, res.body

    res = server.make_request("POST", "/completion", data={
        "prompt": "Respond with only: OK",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 64,
        "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    assert res.body["tokens_predicted"] == 64
    assert res.body["stop_type"] == "limit"


def test_draft_n_ubatch_smaller_than_target():
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 16,
    }

    # draft with the default ubatch size of the draft context
    server.start()
    res_default = server.make_request("POST", "/completion", data=request)
    server.stop()
    assert res_default.status_code == 200
    assert res_default.body["timings"]["draft_n"] > 0

    # a smaller draft ubatch splits the draft batches into more ubatches, but must not change the result
    server.spec_draft_n_ubatch = 8
    server.start()
    res_small = server.make_request("POST", "/completion", data=request)
    server.stop()
    assert res_small.status_code == 200
    assert res_small.body["timings"]["draft_n"] > 0
    assert res_small.body["tokens"] == res_default.body["tokens"]


def test_stop_on_last_context_token():
    # Use the 128-token Stories fixture as the only model. No draft is needed.
    server.model_file = server.model_draft
    server.model_hf_repo = server.model_hf_file = None
    server.model_draft = server.spec_type = None
    server.n_slots = 1
    server.n_ctx = 256
    server.enable_ctx_shift = False
    server.start()
    seed = server.make_request("POST", "/tokenize", data={
        "content": "Once upon a time there was a little girl", "add_special": True,
    }).body["tokens"]
    prompt = seed[:1] + (seed[1:] * 128)[:123]
    req = {"prompt": prompt, "temperature": 0.0, "n_predict": 8, "cache_prompt": False}
    ref = server.make_request("POST", "/completion", data=req).body
    assert ref["tokens_predicted"] == 4 and ref["content"]
    assert ref["stop_type"] == "limit" and ref["truncated"]
    req["stop"] = [ref["content"]]
    res = server.make_request("POST", "/completion", data=req).body
    assert res["content"] == "" and res["stopping_word"] == ref["content"]
    assert res["stop_type"] == "word" and not res["truncated"]
    chunks = list(server.make_stream_request("POST", "/v1/completions", data={**req, "stream": True}))
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_slot_ctx_not_exceeded():
    global server
    server.n_ctx = 256
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Hello " * 248,
        "temperature": 0.0,
        "top_k": 1,
        "speculative.p_min": 0.0,
    })
    assert res.status_code == 200
    assert len(res.body["content"]) > 0


def test_with_ctx_shift():
    global server
    server.n_ctx = 256
    server.enable_ctx_shift = True
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Hello " * 248,
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 256,
        "speculative.p_min": 0.0,
    })
    assert res.status_code == 200
    assert len(res.body["content"]) > 0
    assert res.body["tokens_predicted"] == 256
    assert res.body["truncated"] == True


@pytest.mark.parametrize("n_slots,n_requests", [
    (1, 2),
    (2, 2),
])
def test_multi_requests_parallel(n_slots: int, n_requests: int):
    global server
    server.n_slots = n_slots
    server.start()
    tasks = []
    for _ in range(n_requests):
        tasks.append((server.make_request, ("POST", "/completion", {
            "prompt": "I believe the meaning of life is",
            "temperature": 0.0,
            "top_k": 1,
        })))
    results = parallel_function_calls(tasks)
    for res in results:
        assert res.status_code == 200
        assert match_regex("(wise|kind|owl|answer)+", res.body["content"])


def test_draft_token_probs():
    # tokens accepted from the draft must carry the target model's probabilities,
    # same as without speculative decoding (#24271)
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 16,
        "n_probs": 4,
    }

    server.model_draft = None  # disable draft model
    server.spec_type = None
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    probs_no_draft = res.body["completion_probabilities"]
    server.stop()

    create_server()
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    probs_draft = res.body["completion_probabilities"]

    assert len(probs_draft) == len(probs_no_draft)
    for tok_draft, tok_no_draft in zip(probs_draft, probs_no_draft):
        assert tok_draft["id"] == tok_no_draft["id"]
        assert len(tok_draft["top_logprobs"]) == len(tok_no_draft["top_logprobs"])
        assert abs(tok_draft["logprob"] - tok_no_draft["logprob"]) < 0.25
    # real logprobs are not all exactly 0.0 (prob 1.0)
    assert any(tok["logprob"] < -1e-4 for tok in probs_draft)


# SPDX-SnippetBegin
# Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sampling", [{"temperature": 0.0}, {"temperature": 1.0, "top_k": 20, "top_p": 0.95}])
def test_draft_post_sampling_probs(stream, sampling):
    # every token that went through the verifier reports the probability the sampling chain gave it and the alternatives,
    # not 1.0 and an empty list. The two values follow from each other: a listed token has the listed probability
    global server
    n_draft = n_rows = 0
    server.start()
    for seed in range(4):
        data = {
            "prompt": "I believe the meaning of life is", "n_predict": 24, "n_probs": 5, "seed": seed,
            "post_sampling_probs": True, "cache_prompt": False, "stream": stream, **sampling,
        }
        rows = []
        if stream:
            for ev in server.make_stream_request("POST", "/completion", data=data):
                n = len(ev.get("tokens") or [])
                if ev["stop"]:
                    n_draft += ev["timings"]["draft_n"]
                elif n:
                    assert len(ev.get("completion_probabilities") or []) == n
                    rows += ev["completion_probabilities"]
        else:
            res = server.make_request("POST", "/completion", data=data)
            assert res.status_code == 200
            n_draft += res.body["timings"]["draft_n"]
            rows = res.body["completion_probabilities"]
            assert len(rows) == res.body["tokens_predicted"]
        for row in rows:
            assert 0.0 < row["prob"] <= 1.0
            top = row["top_probs"]
            assert 1 <= len(top) <= 5
            assert [p["prob"] for p in top] == sorted((p["prob"] for p in top), reverse=True)
            listed = [p["prob"] for p in top if p["id"] == row["id"]]
            if listed:
                assert row["prob"] == pytest.approx(listed[0])
            else:
                assert row["prob"] <= top[-1]["prob"] + 1e-6
        n_rows += len(rows)
    assert n_draft > 0 and n_rows > 0


def test_draft_post_sampling_probs_match_a_single_draw():
    # the row of a verified token is the row the same request gets for this token alone, without a draft
    global server
    server.start()
    sampling = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "n_probs": 5, "post_sampling_probs": True, "cache_prompt": False, "return_tokens": True}
    prompt = server.make_request("POST", "/tokenize", data={"content": "I believe the meaning of life is", "add_special": True}).body["tokens"]
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 16, "seed": 3, **sampling})
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    tokens = res.body["tokens"]
    rows = res.body["completion_probabilities"]
    assert len(rows) == len(tokens)
    for i, row in enumerate(rows):
        one = server.make_request("POST", "/completion", data={"prompt": prompt + tokens[:i], "n_predict": 1, "seed": 3, **sampling})
        assert one.status_code == 200
        want = {p["id"]: p["prob"] for p in one.body["completion_probabilities"][0]["top_probs"]}
        assert abs(row["top_probs"][0]["prob"] - max(want.values())) < 0.02
        for p in row["top_probs"]:
            if p["id"] in want:
                assert abs(p["prob"] - want[p["id"]]) < 0.02
# SPDX-SnippetEnd


def test_mtp_draft_matches_target():
    # greedy tokens are identical with and without the MTP head of small-test, and the draft is actually used
    global server
    server = ServerPreset.small_test()
    server.start()
    req = {"prompt": "<|im_start|>user\nList three colors.<|im_end|>\n<|im_start|>assistant\n", "n_predict": 48, "temperature": 0.0, "top_k": 1, "return_tokens": True}
    res = server.make_request("POST", "/completion", data=req)
    assert res.status_code == 200
    tokens_no_draft = res.body["tokens"]
    server.stop()
    server.spec_type = "draft-mtp"
    server.start()
    res = server.make_request("POST", "/completion", data=req)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["tokens"] == tokens_no_draft


def test_mtp_repeated_request_is_identical():
    # the MTP drafter keeps no state from an earlier request, so a repeated request drafts and samples the same tokens
    global server
    server = ServerPreset.small_test()
    server.spec_type = "draft-mtp"
    server.start()
    req = {"prompt": "<|im_start|>user\nList three colors.<|im_end|>\n<|im_start|>assistant\n", "n_predict": 128, "temperature": 1.0, "seed": 44, "ignore_eos": True, "cache_prompt": False, "return_tokens": True}
    res_a = server.make_request("POST", "/completion", data=req)
    assert res_a.status_code == 200
    assert res_a.body["timings"]["draft_n"] > 0
    res_b = server.make_request("POST", "/completion", data=req)
    assert res_b.status_code == 200
    assert res_b.body["tokens"] == res_a.body["tokens"]
    assert res_b.body["timings"]["draft_n"] == res_a.body["timings"]["draft_n"]
    assert res_b.body["timings"]["draft_n_accepted"] == res_a.body["timings"]["draft_n_accepted"]


@pytest.mark.parametrize("idle_save", [0, 1, 2])
def test_mtp_state_comes_back_with_a_cached_prompt(monkeypatch, idle_save):
    # Compare a continuation with the same one after an unrelated chat used the slot.
    import time
    monkeypatch.setenv("LLAMA_SERVER_IDLE_SAVE", str(idle_save))

    def complete(prompt, n):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt, "n_predict": n, "temperature": 0.0,
            "cache_prompt": True, "ignore_eos": True, "return_tokens": True,
        })
        assert res.status_code == 200
        return res.body

    def chats(detour):
        global server
        server = ServerPreset.small_test()
        server.spec_type = "draft-mtp"
        server.n_slots = 1
        server.cache_ram = 512
        server.start()
        try:
            out = []
            for i, topic in ((9, "Say hello in French."), (20, "Write a list of fruits."), (25, "What is a book?")):
                first = f"<|im_start|>user\n{topic}<|im_end|>\n<|im_start|>assistant\n"
                head = complete(first, 12)["tokens"]
                if detour:
                    if idle_save:
                        time.sleep(0.2)  # allow idle staging to start
                    complete(f"Weather report {i}: rain in the north, sun in the south, wind from the west.", 6)
                res = complete([first, *head, "<|im_end|>\n<|im_start|>user\nGo on.<|im_end|>\n<|im_start|>assistant\n"], 48)
                assert res["timings"]["cache_n"] >= len(head)  # the first turn was not read again
                assert res["timings"]["draft_n"] > 0
                out.append((res["tokens"], res["timings"]["draft_n"], res["timings"]["draft_n_accepted"]))
        finally:
            server.stop()
        return out

    straight, resumed = chats(False), chats(True)
    assert [r[0] for r in resumed] == [r[0] for r in straight]
    assert resumed == straight


def test_mtp_cached_prompt_from_disk_drafts_alike_after_any_chat(tmp_path, monkeypatch):
    # a state on the disk has no hidden row of the drafter: the drafts must not depend on the chat that was in the slot before
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_P_MIN", "0.5")  # a small change of the drafter's chances shows in the length of the drafts
    def complete(prompt, n):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt, "n_predict": n, "temperature": 0.0,
            "cache_prompt": True, "ignore_eos": True, "return_tokens": True,
        })
        assert res.status_code == 200
        return res.body

    def chats(before, name):
        global server
        server = ServerPreset.small_test()
        server.spec_type = "draft-mtp"
        server.n_slots = 1
        server.cache_ram = 512
        (tmp_path / name).mkdir()
        server.cache_disk = str(tmp_path / name)
        server.cache_disk_min_tokens = 0
        server.start()
        try:
            out = []
            for topic in ("Say hello in French.", "Write a list of fruits.", "What is a book?", "Name three rivers.", "Count to ten."):
                first = f"<|im_start|>user\n{topic}<|im_end|>\n<|im_start|>assistant\n"
                head = complete(first, 12)["tokens"]
                server.stop()  # writes the idle chat to the disk
                server.start()
                complete(before, 6)
                # all but the last token come from the disk, the drafter reads that one beside its last row
                res = complete([first, *head], 48)
                out.append((res["tokens"], res["timings"]["cache_n"], res["timings"]["draft_n"], res["timings"]["draft_n_accepted"]))
        finally:
            server.stop()
        return out

    a = chats("Weather report: rain in the north, sun in the south, wind from the west.", "a")
    b = chats("def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n", "b")
    assert all(x[1] > 0 for x in a)
    assert a == b


def ngram_mtp_server():
    global server
    server = ServerPreset.small_test()
    server.spec_type = "ngram-mod,draft-mtp"
    server.n_slots = 1
    server.spec_ngram_mod_n_min = 4
    server.spec_ngram_mod_n_max = 16
    server.start()


def seeded(prompt, n, seed):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n, "temperature": 1.0, "seed": seed, "cache_prompt": False, "ignore_eos": True, "return_tokens": True,
    })
    assert res.status_code == 200
    return res.body["tokens"], res.body["timings"]["draft_n"], res.body["timings"]["draft_n_accepted"]


def test_ngram_mod_same_seed_same_reply(monkeypatch):
    # the table of the n-gram drafter knows the first reply: a request with a fixed seed must not see it
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_SAMPLING", "probabilistic")
    ngram_mtp_server()
    for seed, topic in ((7, "Count to twenty."), (8, "Write a list of fruits."), (9, "What is a book?")):
        prompt = f"<|im_start|>user\n{topic} Answer in short sentences, one after another, and number each of them please.<|im_end|>\n<|im_start|>assistant\n"
        assert seeded(prompt, 96, seed) == seeded(prompt, 96, seed)


def test_ngram_mod_learns_from_the_chat(monkeypatch):
    # with a seed the table is made from the prompt of the request: it knows all earlier turns, as the shared one does
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_SAMPLING", "probabilistic")
    first = "<|im_start|>user\nRepeat this: " + " ".join(f"{i} apples and {i + 1} pears" for i in range(1, 30)) + "<|im_end|>\n<|im_start|>assistant\n"

    def chat(switch):
        monkeypatch.setenv("LLAMA_SPEC_SEEDED_NGRAM", switch)
        ngram_mtp_server()
        try:
            ids = server.make_request("POST", "/tokenize", data={"content": first, "add_special": True, "parse_special": True}).body["tokens"]
            again = server.make_request("POST", "/tokenize", data={"content": "<|im_end|>\n<|im_start|>user\nOnce more.<|im_end|>\n<|im_start|>assistant\n", "parse_special": True}).body["tokens"]
            out = [seeded(ids, 96, 5)]
            ids = ids + out[0][0] + again
            # the model writes the first reply again: a grammar would take the probabilities of the drafts away, so the start is given
            out.append(seeded(ids + out[0][0][:40], 96, 5))
        finally:
            server.stop()
        return out

    assert chat("1") == chat("0")


@pytest.mark.parametrize("params", [{"temperature": 0.0}, {"temperature": 0.8, "mirostat": 2, "mirostat_tau": 1.0}], ids=["greedy", "mirostat"])
def test_mtp_confidence_after_sampling(monkeypatch, params):
    # both let the drafter choose its best token: its confidence (p_min) must not be that of the temperature of an earlier request
    global server
    server = ServerPreset.small_test()
    server.n_slots = 1
    server.spec_type = "draft-mtp"
    server.spec_draft_n_max = 3
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_SAMPLING", "probabilistic")
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_P_MIN", "0.5")
    server.start()

    def generate(**params):
        res = server.make_request("POST", "/completion", data={
            "prompt": "<|im_start|>user\nList three colors.<|im_end|>\n<|im_start|>assistant\n",
            "n_predict": 48, "seed": 42, "ignore_eos": True, "cache_prompt": False, "return_tokens": True, **params,
        })
        assert res.status_code == 200
        timing = res.body["timings"]
        return res.body["tokens"], timing.get("draft_n", 0), timing.get("draft_n_accepted", 0)

    alone = generate(**params)
    assert generate(temperature=0.2)[1] > 0
    assert generate(**params) == alone
