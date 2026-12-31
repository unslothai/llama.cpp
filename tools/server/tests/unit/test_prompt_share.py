# SPDX-License-Identifier: AGPL-3.0-only
import json
import pytest
import requests
from utils import *

# the prompts of several chats share the prompt steps (LLAMA_SERVER_PROMPT_SHARE)

server = ServerPreset.tinyllama2()
LONG = [10 + i % 200 for i in range(1800)]
LONG2 = LONG[::-1]
SHORT = [30 + i for i in range(20)]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 3
    server.n_ctx = 6144
    server.kv_unified = True
    server.n_batch = 64
    server.n_ubatch = 32
    yield
    server.stop()


def stream(prompts: list) -> tuple:
    """several prompts at once, they arrive in this order: (events in order without times, tokens per prompt)"""
    res = requests.post(f"http://{server.server_host}:{server.server_port}/completion", stream=True, timeout=(DEFAULT_HTTP_TIMEOUT, 120), json={
        "prompt": prompts, "n_predict": 8, "temperature": 0.0, "return_tokens": True, "stream": True, "return_progress": True, "cache_prompt": False,
    })
    assert res.status_code == 200
    events, tokens = [], [[] for _ in prompts]
    for raw in res.iter_lines():
        if not raw.startswith(b"data: ") or raw == b"data: [DONE]":
            continue
        data = json.loads(raw[6:])
        assert "error" not in data, data
        index = data["index"]
        if "prompt_progress" in data:
            events.append((index, "read", data["prompt_progress"]["processed"]))
        else:
            events.append((index, "text", data["content"]))
            tokens[index] += data.get("tokens", [])
    return events, tokens


def run(monkeypatch, share: str, prompts: list) -> tuple:
    monkeypatch.setenv("LLAMA_SERVER_PROMPT_SHARE", share)
    server.start()
    try:
        return stream(prompts)
    finally:
        server.stop()


def first(events: list, index: int, kind: str) -> int:
    return next(i for i, e in enumerate(events) if e[0] == index and e[1] == kind and e[2] != 0)


def read_until(events: list, index: int) -> int:
    return max(i for i, e in enumerate(events) if e[0] == index and e[1] == "read")


def test_short_prompt_goes_ahead(monkeypatch):
    off, want = run(monkeypatch, "0", [LONG, SHORT])
    on, tokens = run(monkeypatch, "25", [LONG, SHORT])
    assert first(off, 1, "text") > read_until(off, 0)
    # it is answered while most of the long prompt is still to be read
    assert first(on, 1, "text") < read_until(on, 0) // 2
    assert tokens == want


def test_long_prompts_share_the_steps(monkeypatch):
    off, want = run(monkeypatch, "0", [LONG, LONG2])
    on, tokens = run(monkeypatch, "25", [LONG, LONG2])
    assert first(off, 1, "read") > read_until(off, 0)
    assert first(on, 1, "read") < read_until(on, 0)
    # the one that came first is still the first to answer
    assert first(on, 0, "text") < first(on, 1, "text")
    assert tokens == want


def test_long_prompts_that_do_not_fit_wait(monkeypatch):
    server.n_ctx = 2048
    events, tokens = run(monkeypatch, "25", [LONG[:1500], LONG2[:1400], SHORT])
    assert first(events, 2, "text") < read_until(events, 0)
    assert first(events, 1, "read") > read_until(events, 0)
    assert all(len(t) == 8 for t in tokens)


def test_one_prompt_alone_is_read_as_before(monkeypatch):
    off = run(monkeypatch, "0", [LONG])
    assert run(monkeypatch, "25", [LONG]) == off
    assert read_until(off[0], 0) >= 28
