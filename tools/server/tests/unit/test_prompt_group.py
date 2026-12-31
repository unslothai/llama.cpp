# SPDX-License-Identifier: AGPL-3.0-only
import json
import re
import threading
import pytest
import requests
from utils import *

# a prompt is read in smaller batches while another chat writes (LLAMA_SERVER_PROMPT_GROUP_SHARED)

server = ServerPreset.tinyllama2()
LONG = [10 + i % 200 for i in range(1800)]
SHORT = [30 + i for i in range(20)]
GROUP = "LLAMA_SERVER_PROMPT_GROUP_SHARED"
SUMMARY = re.compile(GROUP + r": (\d+) prompt batches beside writing chats, the largest (\d+) tokens; (\d+) others, the largest (\d+)")


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_ctx = 6144
    server.kv_unified = True
    server.n_batch = 256
    server.n_ubatch = 32
    server.log_path = str(tmp_path / "server.log")
    yield
    server.stop()


def stream(prompt: list, n_predict: int, id_slot: int, started: threading.Event | None = None,
           first_read: threading.Event | None = None) -> tuple:
    """(processed prompt tokens after each batch, tokens written)"""
    res = requests.post(f"http://{server.server_host}:{server.server_port}/completion", stream=True, timeout=(DEFAULT_HTTP_TIMEOUT, 120), json={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "return_tokens": True, "stream": True, "return_progress": True,
        "cache_prompt": False, "ignore_eos": True, "id_slot": id_slot,
    })
    assert res.status_code == 200
    read, tokens = [], []
    for raw in res.iter_lines():
        if not raw.startswith(b"data: ") or raw == b"data: [DONE]":
            continue
        data = json.loads(raw[6:])
        assert "error" not in data, data
        if "prompt_progress" in data:
            read.append(data["prompt_progress"]["processed"])
            if first_read and read[-1] > 0:
                first_read.set()
        else:
            tokens += data.get("tokens", [])
            if started and tokens:
                started.set()
    return read, tokens


def steps(read: list) -> list:
    return [b - a for a, b in zip([0] + read, read) if b > a]


def run(monkeypatch, group: str | None, beside: bool, share: str = "0") -> tuple:
    """a long prompt, alone or beside a chat that writes: (batches of the long prompt, its tokens, tokens of the other chat, log)"""
    monkeypatch.setenv("LLAMA_SERVER_WRITE_SHARE", share)
    monkeypatch.delenv(GROUP, raising=False)
    if group is not None:
        monkeypatch.setenv(GROUP, group)
    server.start()
    try:
        other, started = [], threading.Event()
        t = threading.Thread(target=lambda: other.append(stream(SHORT, 1500, 0, started)))
        if beside:
            t.start()
            assert started.wait(60)
        read, tokens = stream(LONG, 8, 1)
        if beside:
            t.join(120)
            assert len(other) == 1 and len(other[0][1]) == 1500
        # the next request makes sure that the server was idle and has written its summary
        stream(SHORT, 1, 0)
    finally:
        server.stop()
    with open(server.log_path) as f:
        log = f.read()
    return steps(read), tokens, other[0][1] if beside else [], log


def test_off_is_the_same_as_without_the_switch(monkeypatch):
    want = run(monkeypatch, None, False)
    assert max(want[0]) == 256
    for group in ("0", "64"):  # alone the prompt keeps the large batch
        got = run(monkeypatch, group, False)
        assert got[:2] == want[:2]
        assert not SUMMARY.search(got[3])


@pytest.mark.parametrize("share", ["0", "25"])
def test_smaller_batches_beside_a_writing_chat(monkeypatch, share):
    off = run(monkeypatch, None, True, share)
    on = run(monkeypatch, "64", True, share)
    assert GROUP not in off[3]
    assert max(off[0]) > 200
    # the rows of the writing chat are part of the batch, as with a small --batch-size
    assert max(on[0]) <= 64
    assert len(on[0]) >= 1800 / 64
    m = [int(x) for x in SUMMARY.search(on[3]).groups()]
    assert m[0] >= 1800 / 64 and m[1] <= 64
    # same text of both chats
    assert on[1:3] == off[1:3]
    if share != "0":
        assert re.search(r"LLAMA_SERVER_WRITE_SHARE: \d+ prompt steps and \d+ writing steps taken apart", on[3])


def test_a_prompt_that_starts_alone(monkeypatch):
    # the second chat comes when the first batch of the long prompt is done, goes ahead of the rest and then writes beside it
    monkeypatch.setenv("LLAMA_SERVER_PROMPT_SHARE", "25")
    monkeypatch.setenv(GROUP, "32")
    server.start()
    for _ in range(10):
        first, res = threading.Event(), []
        t = threading.Thread(target=lambda: res.append(stream(LONG, 8, 1, first_read=first)))
        t.start()
        assert first.wait(60)
        stream(SHORT, 400, 0)
        t.join(120)
        sizes = steps(res[0][0])
        assert sizes[0] == 256
        small = next((i for i, n in enumerate(sizes) if n <= 32), len(sizes))
        if small < len(sizes) - 5:
            break  # else the long prompt was read before the other chat came
    assert small < len(sizes) - 5
    assert max(sizes[small:]) <= 32
