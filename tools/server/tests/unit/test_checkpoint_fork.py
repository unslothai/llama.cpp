# SPDX-License-Identifier: AGPL-3.0-only
# A chat that is compacted rewrites what follows its fixed start, so its prompt parts from the cached one at the same place every time. The first time
# that start is evaluated again, a checkpoint is made at its end, and the later prompts go back to it (LLAMA_SERVER_CKPT_FORK_MIN, 0 = off).
# LLAMA_TEST_SWA_MODEL / LLAMA_TEST_RS_MODEL: small GGUFs with a sliding window / recurrent rows (test-llama-archs writes them)
import base64
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests
from utils import *

_ENV = ("LLAMA_SERVER_CKPT_FORK_MIN", "LLAMA_SERVER_CKPT_INCALL", "LLAMA_ARG_CTX_CHECKPOINTS", "LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT", "LLAMA_MEDIA_MARKER")
_MODELS = [("LLAMA_TEST_SWA_MODEL", "gemma4"), ("LLAMA_TEST_RS_MODEL", "qwen35")]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.n_slots = 1
    server.n_ctx = 8192
    server.n_ubatch = 64
    server.n_batch = 256
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    for name in _ENV:
        os.environ.pop(name, None)
    os.remove(server.log_path)


def _start(var: str, arch: str, **env):
    server.model_file = test_model_path(var)
    server.override_kv = f"{arch}.context_length=int:65536"
    if arch == "gemma4":
        server.override_kv += ",gemma4.attention.sliding_window=int:128"
    os.environ.update(env)
    server.start()


def _forks() -> int:
    time.sleep(0.2)
    return open(server.log_path, errors="replace").read().count("a checkpoint is made at their end")


def _run(prompt, cache: bool = True, slot: int = 0):
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 12, "id_slot": slot, "temperature": 0.0, "cache_prompt": cache,
                                                           "ignore_eos": True, "return_tokens": True}, timeout=90)
    assert res.status_code == 200, res.body
    return res.body["tokens"], res.body["timings"]["cache_n"]


def _part(seed: int, n: int) -> list:
    return [10 + (seed * k + k * k + 7 * seed) % 100 for k in range(n)]


def _compacted(i: int, n_start: int, n_rest: int = 900) -> list:
    return _part(3, n_start) + [120 + i] + _part(11 + i, n_rest)  # the token after the start is another one every time


@pytest.mark.parametrize("incall", ["0", "1"])
@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_fixed_start_is_evaluated_again_once(var, arch, on, incall):
    _start(var, arch, LLAMA_SERVER_CKPT_FORK_MIN="512" if on else "0", LLAMA_SERVER_CKPT_INCALL=incall)
    n_start = 700
    got = [_run(_compacted(i, n_start)) for i in range(4)]
    cached = [n for _, n in got]
    assert cached[:2] == [0, 0]
    if on:
        assert all(n_start - 1 <= n <= n_start for n in cached[2:]), cached  # a sliding window goes back to one token before its checkpoint
        assert _forks() == 1
    else:
        assert cached[2:] == [0, 0]
        assert _forks() == 0
    for i, (tokens, _) in enumerate(got):
        assert tokens == _run(_compacted(i, n_start), cache=False)[0], i


# A chat that only grows, a short shared start and an edit near a checkpoint get no extra checkpoint.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_no_extra_checkpoint_where_little_is_evaluated_again(var, arch):
    _start(var, arch)
    chat = _part(3, 700)
    for i in range(3):
        chat = chat + _run(chat)[0] + _part(20 + i, 300)
    _run(chat[:-2] + _part(5, 40))
    for i in range(3):
        _run(_compacted(i, 400)[1:])
    assert _forks() == 0


# The checkpoint at the end of the fixed start outlives a chat that fills the list, and one whose checkpoints are thinned out behind an older one.
@pytest.mark.parametrize("room,step,first", [("4", "8192", 0), ("32", "256", 300)])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_checkpoint_of_the_start_is_kept(var, arch, room, step, first):
    _start(var, arch, LLAMA_ARG_CTX_CHECKPOINTS=room, LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=step)
    n_start, n_rest = 1100, 150  # the next checkpoints lie closer than the spacing of 256
    if first:
        _run(_part(3, first))
    for i in range(2):
        _run(_compacted(i, n_start, n_rest))
    assert _forks() == 1
    chat = _compacted(1, n_start, n_rest)
    for i in range(12):
        chat = chat + _part(30 + i, 200)
        _run(chat)
    tokens, cached = _run(_compacted(2, n_start, n_rest))
    assert n_start - 1 <= cached <= n_start
    assert _forks() == 1
    assert tokens == _run(_compacted(2, n_start, n_rest), cache=False)[0]


# Behind the fixed start, a place a little further back gets no checkpoint, one far back does. It is kept as well as the one at the start.
@pytest.mark.parametrize("n_more,n_forks", [(600, 1), (2100, 2)])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_second_fork(var, arch, n_more, n_forks):
    _start(var, arch, LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="4096")
    longer = _part(3, 1100) + _part(7, n_more)
    _run(_part(3, 300))
    _run(_compacted(0, 1100, 150))
    _run(longer + _part(20, 150))  # parts from the last one at 1100
    chat = longer + [126] + _part(21, 150)  # and this one behind it
    _run(chat)
    assert _forks() == n_forks
    for i in range(6 if n_more > 2000 else 12):
        chat = chat + _part(30 + i, 400)
        _run(chat)
    _, cached = _run(longer + [127] + _part(22, 150))
    n_far = 1100 + n_more if n_forks == 2 else 1100
    assert n_far - 1 <= cached <= n_far
    _, cached = _run(_compacted(2, 1100, 150))
    assert 1099 <= cached <= 1100
    assert _forks() == n_forks


# Two chats at once, each with a start of its own.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_two_chats_at_once(var, arch):
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 16384
    _start(var, arch)

    def chat(slot: int):
        prompts = [_part(3 + slot, 700) + [120 + i] + _part(11 + i, 900) for i in range(5)]
        return prompts, [_run(p, slot=slot) for p in prompts]

    with ThreadPoolExecutor(2) as pool:
        both = list(pool.map(chat, range(2)))
    for prompts, got in both:
        assert all(699 <= n <= 700 for _, n in got[2:]), [n for _, n in got]
        for p, (tokens, _) in zip(prompts, got):
            assert tokens == _run(p, cache=False, slot=3)[0]


# Another chat takes the slot, the first one comes back from the prompt cache and goes on, and its next compaction finds the checkpoint of its start.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_chat_comes_back_after_another_one(var, arch):
    server.cache_ram = 512
    _start(var, arch)
    for i in range(2):
        _run(_compacted(i, 700))
    got = []
    for i in range(1, 4):
        _run(_part(50 + i, 1300))
        assert _run(_compacted(i, 700) + _part(60, 100))[1] > 1500
        got.append(_run(_compacted(i + 1, 700)))
    assert all(699 <= n <= 700 for _, n in got), [n for _, n in got]
    assert _forks() == 1
    for i, (tokens, _) in enumerate(got):
        assert tokens == _run(_compacted(i + 2, 700), cache=False)[0], i


# The state of a draft model goes back together with the one of the model.
@pytest.mark.parametrize("var,arch,draft", [("LLAMA_TEST_SWA_MODEL", "gemma4", "LLAMA_TEST_SWA_MODEL"), ("LLAMA_TEST_RS_MODEL", "qwen35", "LLAMA_TEST_SWA_MODEL"),
                                            ("LLAMA_TEST_RS_MODEL", "qwen35", "LLAMA_TEST_RS_MODEL")])
def test_with_a_draft_model(var, arch, draft):
    server.model_draft = test_model_path(draft)
    server.spec_type = "draft-simple"
    server.spec_draft_n_max = 3
    _start(var, arch)
    got = [_run(_compacted(i, 700)) for i in range(4)]
    assert all(699 <= n <= 700 for _, n in got[2:]), [n for _, n in got]
    for i, (tokens, _) in enumerate(got):
        assert tokens == _run(_compacted(i, 700), cache=False)[0], i


# A picture in front of the place where the prompts part, and one behind it.
@pytest.mark.parametrize("before", [True, False])
def test_with_a_picture(before):
    global server
    os.environ["LLAMA_MEDIA_MARKER"] = "<__media__>"
    os.environ["LLAMA_SERVER_CKPT_FORK_MIN"] = "128"
    server = ServerPreset.tinygemma3()
    server.n_ctx, server.n_slots, server.n_batch, server.n_ubatch = 8192, 1, 512, 512  # a picture has to fit in one ubatch
    server.override_kv = "gemma3.context_length=int:65536,gemma3.attention.sliding_window=int:32"
    server.temperature, server.debug = 0.0, True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()
    res = requests.get("https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/11_truck.png")
    res.raise_for_status()
    picture = base64.b64encode(res.content).decode()

    def prompt(i: int) -> dict:
        start = " ".join(f"tool {k} reads file {k * 7}" for k in range(40)) + "\n"
        tail = f"{'abcd'[i]} notes: " + " ".join(f"fact {k * (i + 3)}" for k in range(300))
        text = start + "<__media__>\n" + tail if before else start + tail + " <__media__>\n what is it"
        return {"prompt_string": text, "multimodal_data": [picture]}

    got = [_run(prompt(i)) for i in range(4)]
    assert _forks() >= 1
    assert got[2][1] > 128 and got[3][1] > 128, [n for _, n in got]
    for i, (tokens, _) in enumerate(got):
        assert tokens == _run(prompt(i), cache=False)[0], i
