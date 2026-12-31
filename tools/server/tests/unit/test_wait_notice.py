# SPDX-License-Identifier: AGPL-3.0-only
import json
import pytest
import requests
from utils import *

# a prompt that gets no rows because another prompt fills whole batches is told so with the notices of a parked slot

server = ServerPreset.tinyllama2()
PROMPTS = [[10 + i % 200 for i in range(1500)], [30 + i for i in range(20)]]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_ctx = 2048
    server.kv_unified = True
    server.n_batch = server.n_ubatch = 32
    yield
    server.stop()


def stream(prompts: list) -> tuple:
    """(all SSE lines in order as (kind, value), tokens per prompt)"""
    res = requests.post(f"http://{server.server_host}:{server.server_port}/completion", stream=True, timeout=(DEFAULT_HTTP_TIMEOUT, 120), json={
        "prompt": prompts, "n_predict": 8, "temperature": 0.0, "return_tokens": True, "stream": True, "return_progress": True,
    })
    assert res.status_code == 200
    lines, tokens = [], [[] for _ in prompts]
    for raw in res.iter_lines():
        line = raw.decode()
        if line.startswith(":"):
            lines.append(("comment", line))
        elif line.startswith("data: ") and line != "data: [DONE]":
            data = json.loads(line[6:])
            lines.append(("data", data["index"]))
            if "prompt_progress" not in data:
                tokens[data["index"]] += data.get("tokens", [])
    return lines, tokens


def test_waiting_prompt_is_told(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER_PROMPT_SHARE", "0") # else the short prompt goes ahead
    monkeypatch.setenv("LLAMA_SERVER_WAIT_NOTICE", "0")
    server.start()
    lines, want = stream(PROMPTS)
    assert not [x for x in lines if x[0] == "comment"]
    server.stop()

    monkeypatch.setenv("LLAMA_SERVER_WAIT_NOTICE", "1")
    server.start()
    lines, tokens = stream(PROMPTS)
    assert tokens == want
    assert [x[1] for x in lines if x[0] == "comment"] == [": preempted 1", ": resumed 1"]
    # nothing of the waiting prompt comes before its turn
    assert lines.index(("comment", ": preempted 1")) < lines.index(("comment", ": resumed 1")) < lines.index(("data", 1))


def test_prompt_with_a_turn_is_not_told(monkeypatch):
    monkeypatch.setenv("LLAMA_SERVER_WAIT_NOTICE", "1")
    server.n_batch = server.n_ubatch = 512
    server.start()
    lines, _ = stream([PROMPTS[1], PROMPTS[1][::-1]])
    assert not [x for x in lines if x[0] == "comment"]


def test_long_prompt_is_told_beside_a_prompt_share(monkeypatch):
    # there is no room for both prompts, so the second one gets no share and waits for the whole first one
    monkeypatch.setenv("LLAMA_SERVER_PROMPT_SHARE", "25")
    for notice in ("0", "1"):
        monkeypatch.setenv("LLAMA_SERVER_WAIT_NOTICE", notice)
        server.start()
        lines, tokens = stream([PROMPTS[0], PROMPTS[0][:1400][::-1]])
        server.stop()
        assert all(len(t) == 8 for t in tokens)
        # the first prompt has 47 batches with one progress event each
        early = lines[:[i for i, x in enumerate(lines) if x == ("data", 0)][30]]
        assert (("comment", ": preempted 1") in early) == (notice == "1")
        assert ("data", 1) not in early
