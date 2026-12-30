# SPDX-License-Identifier: AGPL-3.0-only
# LLAMA_SERVER_CACHE_WAIT: a saved chat that fits into the KV cache alone, but not beside the chat that writes, waits for that chat and is
# restored then, instead of being read again from the start.
import os
import tempfile
import threading
import time

import pytest
from utils import *

A = [1] + [20 + i * 7 % 200 for i in range(419)]
B = [1] + [25 + i * 11 % 200 for i in range(159)]
C = [1] + [30 + i * 13 % 200 for i in range(399)]
NEXT = [40, 41, 42, 43, 44, 45]


@pytest.fixture(autouse=True)
def create_server(monkeypatch):
    global server
    monkeypatch.setenv("LLAMA_ARG_PREEMPT_RAM", "64")  # the saved chat is only tried again at the start of its request with parks
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.kv_unified = True
    server.n_batch = server.n_ubatch = 64
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    os.remove(server.log_path)


def _log() -> str:
    with open(server.log_path) as f:
        return f.read()


def _start(monkeypatch, wait, n_ctx=512):
    server.n_ctx = n_ctx
    if wait is None:
        monkeypatch.delenv("LLAMA_SERVER_CACHE_WAIT", raising=False)
    else:
        monkeypatch.setenv("LLAMA_SERVER_CACHE_WAIT", str(wait))
    server.start()


def _body(prompt, n, **kw):
    return {"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": True, "ignore_eos": True, "return_tokens": True, **kw}


def _complete(prompt, n=4, **kw):
    res = server.make_request("POST", "/completion", data=_body(prompt, n, **kw), timeout=90)
    assert res.status_code == 200, res.body
    return res.body


class Writer:
    """a streamed reply in the background, `writes` is set with its first token"""

    def __init__(self, prompt, n, stop_after=None):
        self.writes, self.tokens, self.last, self.t_end = threading.Event(), [], None, None
        self.thread = threading.Thread(target=self._run, args=(prompt, n, stop_after))
        self.thread.start()
        assert self.writes.wait(60)

    def _run(self, prompt, n, stop_after):
        for data in server.make_stream_request("POST", "/completion", data=_body(prompt, n, stream=True)):
            self.tokens += data.get("tokens", [])
            self.last = data
            if data.get("tokens"):
                self.writes.set()
            if stop_after is not None and len(self.tokens) >= stop_after:
                break  # the client goes away
        self.t_end = time.time()

    def join(self):
        self.thread.join(90)
        assert not self.thread.is_alive()
        return self


def _two(n_b=300, n_a=4):
    """A is read and saved, B writes, A comes back: (timings of A, its tokens, B)"""
    _complete(A, 1)
    b = Writer(B, n_b)
    a = _complete(A + NEXT, n_a)
    t_a = time.time()
    b.join()
    return a, b, t_a


def test_saved_chat_waits_for_the_writer(monkeypatch):
    res = {}
    for wait in (None, 0, 60000):
        _start(monkeypatch, wait)
        a, b, t_a = _two()
        res[wait] = (a["tokens"], b.tokens)
        assert len(b.tokens) == 300
        if wait:
            assert a["timings"]["cache_n"] == len(A) and a["timings"]["prompt_n"] == len(NEXT)
            assert b.t_end <= t_a
            assert "waits for it, at most 60.0 s" in _log()
        else:
            assert a["timings"]["cache_n"] < 64
            assert "LLAMA_SERVER_CACHE_WAIT" not in _log()
        server.stop()
        open(server.log_path, "w").close()
    assert res[None] == res[0] == res[60000]


def test_the_wait_has_an_end(monkeypatch):
    _start(monkeypatch, 2)
    a, b, _ = _two(n_b=250)
    assert a["timings"]["cache_n"] < 64
    assert len(b.tokens) == 250
    log = _log()
    assert log.count("waits for it, at most") == 1  # once per request
    assert "no longer waits for it" in log


def test_default_limit_is_a_tenth_of_the_reading(monkeypatch):
    _start(monkeypatch, 1)
    _complete(A, 1)
    b = Writer(B, -1, stop_after=300)  # no token limit: nobody knows how long it writes
    a = _complete(A + NEXT)
    b.join()
    assert a["timings"]["cache_n"] < 64
    line = next(x for x in _log().splitlines() if "waits for it, at most" in x)
    assert float(line.split("at most ")[1].split(" s")[0]) <= 1.0


@pytest.mark.parametrize("who", ["reader", "writer"])
def test_a_closed_page_ends_the_wait(monkeypatch, who):
    _start(monkeypatch, 60000)
    _complete(A, 1)
    if who == "writer":
        b = Writer(B, 300, stop_after=5)
        a = _complete(A + NEXT)
        assert a["timings"]["cache_n"] == len(A)
        b.join()
        return
    b = Writer(B, 300)
    with pytest.raises(Exception):
        requests.post(f"http://{server.server_host}:{server.server_port}/completion", json=_body(A + NEXT, 4), timeout=(5, 0.03))
    assert "waits for it, at most" in _log()
    b.join()
    assert len(b.tokens) == 300
    # the saved chat is still there for the next request
    a = _complete(A + NEXT)
    assert a["timings"]["cache_n"] >= len(A)


def test_fits_beside_the_writer(monkeypatch):
    _start(monkeypatch, 60000, n_ctx=1024)
    a, b, _ = _two(n_b=200)
    assert a["timings"]["cache_n"] == len(A)
    assert "waits for it, at most" not in _log()


def test_two_saved_chats_wait(monkeypatch):
    server.n_slots = 3
    _start(monkeypatch, 60000)
    _complete(A, 1)
    _complete(C, 1)
    b = Writer(B, 300)
    res = parallel_function_calls([(_complete, (A + NEXT, 4)), (_complete, (C + NEXT, 4))])
    b.join()
    assert all(r is not None and len(r["tokens"]) == 4 for r in res)
    assert len(b.tokens) == 300
    assert max(r["timings"]["cache_n"] for r in res) >= 400


def test_short_request_is_not_held(monkeypatch):
    server.n_slots = 3
    _start(monkeypatch, 60000)
    _complete(A, 1)
    b = Writer(B, 250)
    done = {}

    def back():
        done["a"] = _complete(A + NEXT)

    t = threading.Thread(target=back)
    t.start()
    time.sleep(0.05)
    short = _complete([1, 50, 51, 52], 2)
    assert len(short["tokens"]) == 2
    t.join(90)
    b.join()
    assert len(done["a"]["tokens"]) == 4 and len(b.tokens) == 250
