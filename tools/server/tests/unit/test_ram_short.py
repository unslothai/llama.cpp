# SPDX-License-Identifier: AGPL-3.0-only
# On a PC that is short of RAM the next turn of a chat still starts where the last one ended, also for a hybrid model and one with a sliding window.
# LLAMA_SERVER_RAM_MARGIN_MIB makes the RAM short. LLAMA_TEST_SWA_MODEL / LLAMA_TEST_RS_MODEL: small GGUFs (test-llama-archs writes them)
import os
import random
import tempfile

import pytest
from utils import *

_ENV = ("LLAMA_SERVER_RAM_MARGIN_MIB", "LLAMA_SERVER_RAM_KEEP_CKPT", "LLAMA_ARG_OVERRIDE_KV")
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


def _complete(prompt: list, n: int = 8):
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": True, "ignore_eos": True}, timeout=90)
    assert res.status_code == 200
    return res.body["timings"]


def _tokens(seed: int, n: int):
    rng = random.Random(seed)
    return [rng.randrange(10, 120) for _ in range(n)]  # the small models have 128 tokens


# the reply comes back changed (its reasoning is left out), so the end of the last prompt is what the two prompts share
@pytest.mark.parametrize("var,arch", MODELS)
def test_next_turn_starts_at_a_checkpoint(var, arch):
    _start(var, arch)
    prompt = _tokens(100, 1500)
    _complete(prompt, 200)
    for i in range(6):
        n_last = len(prompt)
        prompt = prompt + _tokens(300 + i, 150)
        t = _complete(prompt, 200)
        assert t["cache_n"] >= n_last - 80, (i, t)


# with one slot the chat that leaves is copied to the prompt cache, down to the same 512 MiB of free RAM
@pytest.mark.parametrize("keep", [None, "0"])
def test_two_chats_in_turn_on_one_slot(keep):
    if keep is not None:
        os.environ["LLAMA_SERVER_RAM_KEEP_CKPT"] = keep
    server.n_slots = 1
    _start(*MODELS[1])
    chats = [_tokens(500, 1500), _tokens(600, 1500)]
    for chat in chats:
        _complete(chat)
    for i in range(4):
        n_last = len(chats[i % 2])
        chats[i % 2] = chats[i % 2] + _tokens(700 + i, 150)
        t = _complete(chats[i % 2])
        assert t["cache_n"] >= n_last - 80 if keep is None else t["cache_n"] == 0, (i, t)


# the old behaviour, so that this file tests something
def test_switch_off():
    os.environ["LLAMA_SERVER_RAM_KEEP_CKPT"] = "0"
    _start(*MODELS[1])
    prompt = _tokens(100, 1500)
    _complete(prompt, 200)
    assert _complete(prompt + _tokens(300, 150))["cache_n"] == 0
