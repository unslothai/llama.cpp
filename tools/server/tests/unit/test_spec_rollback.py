# SPDX-License-Identifier: AGPL-3.0-only
import pytest
from utils import *

# a memory that refuses to remove the rejected tokens of a draft ends that one request, not the server
# LLAMA_SERVER_ROLLBACK_REFUSE=N refuses the Nth rollback

server = ServerPreset.stories15m_moe()

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"
ERROR_TEXT = "could not be removed from the model's memory"
PROMPTS = ["Once upon a time there was a little girl", "I believe the meaning of life is", "The dog went to the park and"]
N_PREDICT = 32


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.stories15m_moe()
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 1
    server.spec_draft_n_max = 4
    server.n_slots = 3
    server.n_ctx = 768
    server.fa = "off"
    yield
    server.stop()


def complete(prompt: str, n_predict: int = N_PREDICT, **kwargs):
    return server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "return_tokens": True, "cache_prompt": True, **kwargs,
    })


def complete_all():
    return parallel_function_calls([(complete, (p,)) for p in PROMPTS])


def reference() -> list:
    """the replies without a refusal"""
    server.start()
    res = complete_all()
    assert all(r.status_code == 200 for r in res)
    assert sum(r.body["timings"]["draft_n"] - r.body["timings"]["draft_n_accepted"] for r in res) > 0  # drafts are rejected
    server.stop()
    return [r.body["tokens"] for r in res]


@pytest.mark.parametrize("n_refuse", [1, 2, 7])
def test_refused_rollback_ends_one_request(monkeypatch, n_refuse):
    want = reference()

    monkeypatch.setenv("LLAMA_SERVER_ROLLBACK_REFUSE", str(n_refuse))
    server.start()
    res = complete_all()

    failed = [i for i, r in enumerate(res) if r.status_code != 200]
    assert len(failed) <= 1
    for i in failed:
        assert res[i].status_code == 500
        assert ERROR_TEXT in res[i].body["error"]["message"]
    for i, r in enumerate(res):
        if i not in failed:
            assert r.body["tokens"] == want[i]

    # the server is alive and the slot starts from a clean state
    again = complete_all()
    assert [r.status_code for r in again] == [200] * len(PROMPTS)
    assert [r.body["tokens"] for r in again] == want


def test_refused_rollback_of_a_stream(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER_ROLLBACK_REFUSE", "3")
    server.n_slots = 1
    server.start()
    error = None
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt": PROMPTS[0], "n_predict": 64, "temperature": 0.0, "ignore_eos": True, "stream": True,
    }):
        if "error" in data:
            error = data["error"]
            break
    assert error is not None and ERROR_TEXT in error["message"]
    assert complete(PROMPTS[0]).status_code == 200


def test_refused_rollback_after_the_reply(monkeypatch):
    # the last rollback of a reply only trims its cached prompt: the reply is delivered, the cache is dropped
    server.n_slots = 1
    server.start()
    want = complete(PROMPTS[0], n_predict=8).body["tokens"]
    assert complete(PROMPTS[0], n_predict=8).body["timings"]["cache_n"] > 0
    server.stop()

    codes = []
    for n_refuse in range(1, 30):
        monkeypatch.setenv("LLAMA_SERVER_ROLLBACK_REFUSE", str(n_refuse))
        server.start()
        res = complete(PROMPTS[0], n_predict=8)
        codes.append(res.status_code)
        nxt = complete(PROMPTS[0], n_predict=8)
        assert nxt.status_code == 200 and nxt.body["tokens"] == want
        server.stop()
        if res.status_code == 200:
            assert res.body["tokens"] == want
            assert nxt.body["timings"]["cache_n"] == 0
            break
        assert ERROR_TEXT in res.body["error"]["message"]
    assert codes[-1] == 200 and codes[0] == 500, codes
