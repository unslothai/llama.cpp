# SPDX-License-Identifier: AGPL-3.0-only
# A chat that the prompt cache does not take (no RAM, or larger than --cache-ram) stays in its slot, and gives its cells to a prompt that needs them.
# LLAMA_SERVER_RAM_MARGIN_MIB makes the RAM short. LLAMA_TEST_SWA_MODEL / LLAMA_TEST_RS_MODEL: small GGUFs (test-llama-archs writes them)
import os
import random
import tempfile

import pytest
from utils import *
from concurrent.futures import ThreadPoolExecutor

_ENV = ("LLAMA_ARG_PREEMPT_RAM", "LLAMA_SERVER_PREEMPT_EVERY", "LLAMA_SERVER_RAM_MARGIN_MIB", "LLAMA_SERVER_RAM_KEEP_CKPT", "LLAMA_ARG_OVERRIDE_KV")
MODELS = [("LLAMA_TEST_SWA_MODEL", "gemma4"), ("LLAMA_TEST_RS_MODEL", "qwen35")]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.n_slots = 2
    server.kv_unified = True
    server.n_ctx = 4096
    server.n_ubatch = 64
    server.n_batch = 64
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    os.environ["LLAMA_SERVER_RAM_MARGIN_MIB"] = "1000000000"
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    for name in _ENV:
        os.environ.pop(name, None)
    os.remove(server.log_path)


def _start(var: str, arch: str):
    server.model_file = test_model_path(var)
    server.override_kv = f"{arch}.context_length=int:65536"
    if arch == "gemma4":
        server.override_kv += ",gemma4.attention.sliding_window=int:128"
    server.start()


def _complete(prompt: list, n: int = 8, cache: bool = True, full: bool = False):
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": cache, "ignore_eos": True, "return_tokens": True}, timeout=90)
    assert res.status_code == 200
    return res.body if full else res.body["timings"]


def _tokens(seed: int, n: int):
    rng = random.Random(seed)
    return [rng.randrange(10, 120) for _ in range(n)]  # the small models have 128 tokens


# a short request in between (a title): the chat stays in its slot when there is no RAM for a copy
@pytest.mark.parametrize("var,arch", MODELS)
def test_chat_stays_after_a_short_request(var, arch):
    _start(var, arch)
    prompt = _tokens(100, 1500)
    _complete(prompt)
    for i in range(3):
        n_last = len(prompt)
        _complete(_tokens(500 + i, 60))
        prompt = prompt + _tokens(300 + i, 150)
        t = _complete(prompt)
        assert t["cache_n"] >= n_last - 80, (i, t)


# the same with RAM, but a --cache-ram that is too small for the chat
@pytest.mark.parametrize("var,arch", MODELS)
def test_chat_larger_than_the_cache_stays(var, arch):
    del os.environ["LLAMA_SERVER_RAM_MARGIN_MIB"]
    server.cache_ram = 1
    server.n_ctx = 16384
    _start(var, arch)
    prompt = _tokens(100, 6000)
    _complete(prompt)
    for i in range(3):
        n_last = len(prompt)
        _complete(_tokens(500 + i, 60))
        prompt = prompt + _tokens(300 + i, 150)
        t = _complete(prompt)
        assert t["cache_n"] >= n_last - 80, (i, t)
    assert "exceeds cache size limit" in open(server.log_path, errors="replace").read()


# without --kv-unified every slot has its own cells, the chat stays there anyway
@pytest.mark.parametrize("var,arch", MODELS)
def test_own_cells_for_every_slot(var, arch):
    server.kv_unified = False
    server.n_ctx = 8192
    _start(var, arch)
    prompt = _tokens(100, 1500)
    _complete(prompt)
    _complete(_tokens(500, 60))
    t = _complete(prompt + _tokens(300, 150))
    assert t["cache_n"] >= len(prompt) - 80, t


# three chats, cells for one and a half: a new chat gets the cells of the idle one, its reply is the one it gives alone
@pytest.mark.parametrize("var,arch", MODELS)
def test_a_new_chat_takes_the_cells(var, arch):
    _start(var, arch)
    chats = [_tokens(seed, 2600) for seed in (100, 300, 500)]
    alone = [_complete(c, 32, cache=False, full=True)["tokens"] for c in chats]
    for _ in range(2):
        for c, want in zip(chats, alone):
            r = _complete(c, 32, full=True)
            assert r["timings"]["cache_n"] + r["timings"]["prompt_n"] == 2600
            assert r["tokens"] == want


# an idle chat holds cells while two others run at once and are parked every 100 tokens: all of them end with the reply they give alone
@pytest.mark.parametrize("var,arch", MODELS)
def test_parked_chats_come_back(var, arch):
    server.n_slots = 3
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "256"
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "100"
    _start(var, arch)
    chats = [_tokens(seed, 1200) for seed in (100, 300, 500)]
    alone = [_complete(c, 600, cache=False, full=True)["tokens"] for c in chats]
    _complete(chats[0])
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(lambda c: _complete(c, 600, full=True)["tokens"], chats[1:]))
    assert res == alone[1:]
    assert _complete(chats[0], 600, full=True)["tokens"] == alone[0]
    assert "preempted on request" in open(server.log_path, errors="replace").read()


# a request for two replies shares the cells of its prompt between two slots, next to an idle chat that the cache did not take
@pytest.mark.parametrize("var,arch", MODELS)
def test_two_replies_to_one_prompt(var, arch):
    server.n_slots = 3
    _start(var, arch)
    chat, other = _tokens(100, 1500), _tokens(300, 2000)
    alone = _complete(other, 64, cache=False, full=True)["tokens"]
    first = _complete(chat, 32, full=True)["tokens"]
    for _ in range(2):
        res = server.make_request("POST", "/completion", data={"prompt": other, "n_predict": 64, "n_cmpl": 2, "temperature": 0.0, "cache_prompt": True, "ignore_eos": True, "return_tokens": True}, timeout=90)
        assert res.status_code == 200
        assert [r["tokens"] for r in res.body] == [alone] * 2
        assert _complete(chat, 32, full=True)["tokens"] == first


# An edited last message keeps the start of the chat in its slot. The old version of it is saved to the cache, but not in the place of another chat.
# LLAMA_SERVER_CACHE_KEEP_CKPT=0: the other chat goes for it, so that this tests something
@pytest.mark.parametrize("keep", [None, "0"])
def test_edited_message_does_not_push_out_another_chat(keep):
    os.environ.pop("LLAMA_SERVER_RAM_MARGIN_MIB")
    server.model_hf_repo = ServerPreset.tinyllama2().model_hf_repo
    server.offline = False
    server.override_kv = "llama.context_length=int:65536"
    server.n_slots = 1
    server.kv_unified = False
    server.n_ctx = 4096
    server.cache_ram = 1  # MiB, one chat takes about 0.7 of it

    def ask(messages: list):
        res = server.make_request("POST", "/chat/completions", data={"messages": messages, "max_tokens": 4, "temperature": 0.0, "cache_prompt": True}, timeout=90)
        assert res.status_code == 200
        return res.body["timings"]

    def text(seed: int, n: int):
        rng = random.Random(seed)
        return " ".join(rng.choice(["one", "day", "a", "girl", "saw", "big", "red", "ball", "and", "dog", "ran", "home"]) for _ in range(n))

    if keep is not None:
        os.environ["LLAMA_SERVER_CACHE_KEEP_CKPT"] = keep
    try:
        server.start()
        chats = [[{"role": "user", "content": text(i, 500)}, {"role": "assistant", "content": "yes"}, {"role": "user", "content": text(10 + i, 250)}] for i in range(2)]
        first = [ask(chat) for chat in chats]
        n_first = first[0]["cache_n"] + first[0]["prompt_n"]
        edited = chats[1][:2] + [{"role": "user", "content": text(20, 250)}]
        t = ask(edited)
        assert t["cache_n"] > t["prompt_n"] > 256, t
        t = ask(chats[0] + [{"role": "assistant", "content": "yes"}, {"role": "user", "content": "go on"}])
        assert t["cache_n"] >= n_first - 16 if keep is None else t["cache_n"] < n_first // 2, (n_first, t)
    finally:
        os.environ.pop("LLAMA_SERVER_CACHE_KEEP_CKPT", None)
