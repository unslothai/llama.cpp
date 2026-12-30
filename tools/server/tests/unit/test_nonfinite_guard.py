# SPDX-License-Identifier: AGPL-3.0-only
import os
import shutil
import sys

import numpy as np
import pytest

from utils import *

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "gguf-py"))
from gguf import GGUFReader  # noqa: E402

# A request whose hidden state turns non-finite samples from NaN logits: without the guard the server streams one
# garbage token per step until n_predict, and the slot keeps the poisoned state for the next request of the
# conversation. Here one token embedding of stories260K is NaN, so any prompt holding that token poisons the slot.

MODEL_URL = "https://huggingface.co/ggml-org-dev/stories260K/resolve/main/stories260K.gguf"
POISON_TOKEN = 300
PREFIX = "Once upon a time, there was a little girl"
N_PREDICT = 64
ERROR_TEXT = "non-finite logits"

server: ServerProcess


def clean_model() -> str:
    os.makedirs("./tmp", exist_ok=True)
    return download_file(MODEL_URL, "./tmp/stories260K.gguf")


def poisoned_model(token: int = POISON_TOKEN) -> str:
    src = clean_model()
    dst = f"./tmp/stories260K-nan-token-{token}.gguf"
    if not os.path.exists(dst):
        shutil.copyfile(src, dst + ".part")
        reader = GGUFReader(dst + ".part", "r+")
        embd = next(t for t in reader.tensors if t.name == "token_embd.weight")
        assert embd.tensor_type.name == "F32"
        embd.data[token, :] = np.nan
        reader.data.flush()
        del reader
        os.replace(dst + ".part", dst)
    return dst


def output_rows_model(name: str, edit) -> str:
    # stories260K with rows of its (untied, F32) output matrix edited, so only the logits of those tokens change
    src = clean_model()
    dst = f"./tmp/stories260K-{name}.gguf"
    if not os.path.exists(dst):
        shutil.copyfile(src, dst + ".part")
        reader = GGUFReader(dst + ".part", "r+")
        out = next(t for t in reader.tensors if t.name == "output.weight")
        assert out.tensor_type.name == "F32"
        edit(out.data)
        reader.data.flush()
        del reader
        os.replace(dst + ".part", dst)
    return dst


@pytest.fixture(autouse=True)
def create_server(monkeypatch):
    # pin-set trees clamp K/V writes on CUDA (LLAMA_KV_FINITE), which would hide the poisoned embedding; ignored elsewhere
    monkeypatch.setenv("LLAMA_KV_FINITE", "0")
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = poisoned_model()
    server.n_ctx = 512
    server.n_slots = 1
    server.n_predict = N_PREDICT
    server.cache_ram = 100
    yield
    server.stop()


def tokens(text: str) -> list[int]:
    return server.make_request("POST", "/tokenize", data={"content": text}).body["tokens"]


def poisoned_prompt() -> list[int]:
    return tokens(PREFIX) + [POISON_TOKEN] + tokens(" who liked to play")


def complete(prompt, temperature: float):
    return server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": N_PREDICT,
        "temperature": temperature,
        "seed": 42,
        "cache_prompt": True,
    })


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_nonfinite_logits_end_the_task(temperature):
    server.start()
    res = complete(poisoned_prompt(), temperature)
    assert res.status_code == 500
    assert ERROR_TEXT in res.body["error"]["message"]

    # streamed: an error event right away instead of N_PREDICT garbage tokens
    content = ""
    error = None
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt": poisoned_prompt(),
        "n_predict": N_PREDICT,
        "temperature": temperature,
        "seed": 42,
        "stream": True,
    }):
        if "error" in data:
            error = data["error"]
            break
        content += data.get("content", "")
    assert error is not None and ERROR_TEXT in error["message"]
    assert content == ""


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_nonfinite_slot_state_is_dropped(temperature):
    server.start()
    assert complete(poisoned_prompt(), temperature).status_code == 500

    # the next request of the conversation shares PREFIX with the poisoned one, but the slot state was dropped
    # (and not saved to the prompt cache): nothing is reused and the text is that of a clean evaluation
    res = complete(tokens(PREFIX), temperature)
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == 0
    assert len(res.body["content"]) > 0

    ref = server.make_request("POST", "/completion", data={
        "prompt": tokens(PREFIX),
        "n_predict": N_PREDICT,
        "temperature": temperature,
        "seed": 42,
        "cache_prompt": False,
    })
    assert ref.status_code == 200
    assert res.body["content"] == ref.body["content"]


@pytest.mark.parametrize("n_slots,slot_poison,slot_clean", [
    (1, 0, 0),  # freed cells of the same slot
    (2, 0, 1),  # freed cells of another slot in a unified cache, whose own cells stay
])
@pytest.mark.parametrize("fa", ["off", "on"])  # V is stored transposed without flash attention
def test_nonfinite_cells_do_not_reach_later_requests(fa, n_slots, slot_poison, slot_clean):
    # A freed cell stays in the KV window of later requests and its rows still go through the attention math: the mask is added
    # to KQ, NaN + -INF = NaN. The cells of the failed request must be zeroed, not only freed.
    server.fa = fa
    server.n_slots = n_slots
    server.kv_unified = True
    server.start()

    def clean() -> str:
        res = server.make_request("POST", "/completion", data={
            "prompt": tokens(PREFIX),
            "id_slot": slot_clean,
            "n_predict": N_PREDICT,
            "temperature": 0.0,
            "cache_prompt": False,
        })
        assert res.status_code == 200, res.body
        return res.body["content"]

    expected = clean()
    assert len(expected) > 0

    res = server.make_request("POST", "/completion", data={
        "prompt": [POISON_TOKEN] + tokens(PREFIX) * 8,
        "id_slot": slot_poison,
        "n_predict": N_PREDICT,
        "temperature": 0.0,
        "cache_prompt": False,
    })
    assert res.status_code == 500
    assert ERROR_TEXT in res.body["error"]["message"]

    assert clean() == expected


def test_nonfinite_cells_shared_by_two_slots_are_zeroed():
    # two replies to one prompt share its cells: the first slot that is reset must leave them, the last one zeroes them
    server.fa = "off"
    server.n_slots = 2
    server.kv_unified = True
    server.start()
    expected = [server.make_request("POST", "/completion", data={"prompt": tokens(PREFIX), "id_slot": i, "temperature": 0.0, "cache_prompt": False}).body["content"] for i in range(2)]
    assert len(expected[0]) > 0

    res = server.make_request("POST", "/completion", data={"prompt": [POISON_TOKEN] + tokens(PREFIX) * 8, "n_cmpl": 2, "temperature": 0.0, "cache_prompt": False})
    assert res.status_code == 500

    for i in range(2):
        res = server.make_request("POST", "/completion", data={"prompt": tokens(PREFIX), "id_slot": i, "temperature": 0.0, "cache_prompt": False})
        assert res.status_code == 200, res.body
        assert res.body["content"] == expected[i]


def test_nonfinite_guard_off(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER_NONFINITE_GUARD", "0")
    server.start()
    res = complete(poisoned_prompt(), 0.0)
    assert res.status_code == 200
    assert res.body["tokens_predicted"] == N_PREDICT

    # the slot kept the state of the request and reuses its prefix
    res = complete(tokens(PREFIX), 0.0)
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] > 0


def test_nonfinite_logits_during_speculative_decoding():
    # the NaN row belongs to a token the model generates, so the hidden state turns NaN in the middle of the
    # generation, where the draft tokens are verified (the first sampled token never goes through that path)
    global server
    server.model_file = clean_model()
    server.start()
    prompt = tokens(PREFIX)
    ref = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 8, "temperature": 0.0, "return_tokens": True,
    })
    generated = ref.body["tokens"]
    server.stop()
    token = next(t for t in generated[2:] if t not in prompt and t not in generated[:2])

    server.model_file = poisoned_model(token)
    server.model_draft = clean_model()
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 1
    server.spec_draft_n_max = 8
    server.start()
    content = ""
    error = None
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": N_PREDICT,
        "temperature": 0.0,
        "stream": True,
    }):
        if "error" in data:
            error = data["error"]
            break
        content += data.get("content", "")
    assert error is not None and ERROR_TEXT in error["message"]
    assert len(content) < len(ref.body["content"]) + 32


def nan_rows(w):
    w[[7, 123, 400], :] = np.nan


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_nonfinite_partial_nan_logits(temperature):
    # three NaN logits in an otherwise finite row: the argmax comparisons skip NaN, so a greedy pick alone looks valid
    server.model_file = output_rows_model("nan-rows", nan_rows)
    server.start()
    res = complete(tokens(PREFIX), temperature)
    assert res.status_code == 500
    assert ERROR_TEXT in res.body["error"]["message"]


def huge_rows(w):
    row = w[400, :].copy()
    w[400, :] = row * 1e30
    w[401, :] = row * -1e30


def test_huge_finite_logits_pass():
    # not a goal of the guard: huge but finite logits (about +-1e30) are valid floats, so the task must go on as usual
    server.model_file = output_rows_model("huge-rows", huge_rows)
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": tokens(PREFIX),
        "n_predict": 8,
        "temperature": 0.0,
        "return_tokens": True,
    })
    assert res.status_code == 200
    assert res.body["tokens"][0] in (400, 401)
