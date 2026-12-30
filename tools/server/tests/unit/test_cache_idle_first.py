# SPDX-License-Identifier: AGPL-3.0-only
# A task that continues a saved prompt: the idle slots are saved and cleared before that prompt is restored, so that its cells do not come after theirs.
import os
import re
import tempfile

import pytest
from utils import *

A = [1] + [10 + (3 * k + k * k) % 100 for k in range(300)]
B = [1] + [10 + (7 * k + 5 * k * k) % 100 for k in range(400)]
C = [1] + [10 + (11 * k + 2 * k * k) % 100 for k in range(200)]
MORE = [15 + k % 60 for k in range(20)]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.kv_unified = True
    server.n_ctx = 2048
    server.override_kv = "llama.context_length=int:65536"
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    os.remove(server.log_path)


def _ask(prompt, slot):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 24, "temperature": 0.0, "id_slot": slot, "cache_prompt": True, "ignore_eos": True, "return_tokens": True,
    })
    assert res.status_code == 200, res.body
    return res.body


@pytest.mark.parametrize("cache_ram, first", [(100, None), (100, "0"), (1, None)])
def test_idle_slots_go_before_the_restore(monkeypatch, cache_ram, first):
    monkeypatch.delenv("LLAMA_SERVER_CACHE_IDLE_FIRST", raising=False)
    if first is not None:
        monkeypatch.setenv("LLAMA_SERVER_CACHE_IDLE_FIRST", first)
    server.cache_ram = cache_ram
    server.start()
    a = _ask(A, 0)
    _ask(C, 0)
    _ask(B, 1)
    with open(server.log_path) as f:
        n_log = len(f.read())
    again = _ask(A + a["tokens"] + MORE, 0)
    fresh = _ask(A + a["tokens"] + MORE, 1)
    assert again["tokens"] == fresh["tokens"]
    with open(server.log_path) as f:
        log = f.read()[n_log:]
    cleared = re.search(r"clearing prompt with (?!0 )\d+ tokens", log)
    restored = log.find("prompt cache restore took")
    if cache_ram == 100:
        assert again["timings"]["cache_n"] >= len(A)
        assert cleared and restored >= 0
        assert (cleared.start() < restored) == (first is None)
