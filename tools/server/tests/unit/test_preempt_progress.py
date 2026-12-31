# SPDX-License-Identifier: AGPL-3.0-only
# [TAG_PREEMPT] progress and state of requests that wait beside parked ones: every accepted request ends, whatever holds the cells
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import pytest
import requests
from utils import *

server: ServerProcess

_ENV = ("LLAMA_ARG_PREEMPT_RAM", "LLAMA_SERVER_PREEMPT_TRIM_CKPT", "LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT",
        "LLAMA_KV_LEND", "LLAMA_KV_LEND_ANY_DEVICE", "LD_PRELOAD", "NOMEM_FILE", "LLAMA_ARG_KV_RESIDENT_SEQS", "LLAMA_SERVER_PASS_PAUSED",
        "LLAMA_SERVER_PREEMPT_RESUME_ROOM")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_ctx = 3072  # 1.9 MiB, a slot takes at most 2048 cells (the training context)
    server.n_slots = 3
    server.n_batch = 256
    server.kv_unified = True
    server.server_slots = True
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    server.n_threads = 2
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    for name in _ENV:
        os.environ.pop(name, None)
    if server.log_path and os.path.exists(server.log_path):
        os.remove(server.log_path)


def _toks(seed: int, n: int) -> list:
    r = random.Random(seed)
    return [r.randrange(260, 500) for _ in range(n)]


def _log() -> str:
    time.sleep(0.2)
    return open(server.log_path, errors="replace").read()


def _complete(prompt: list, n: int, id_slot: int = -1, timeout: float = 60, **extra):
    return server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "id_slot": id_slot, "temperature": 0.0, "seed": 42,
                                                           "cache_prompt": True, "ignore_eos": True, "return_tokens": True, **extra}, timeout=timeout)


def _log_find(pattern: str, timeout: float = 20) -> list:
    """All matches in the server log, once there is one: the log is written by its own thread and can lag on a loaded host."""
    t = time.time()
    while True:
        found = re.findall(pattern, _log())
        if found or time.time() - t > timeout:
            return found


class _Bg(threading.Thread):
    def __init__(self, *args, **kwargs):
        super().__init__(daemon=True)
        self.args, self.kwargs, self.res = args, kwargs, None
        self.start()

    def run(self):
        try:
            self.res = _complete(*self.args, **self.kwargs)
        except Exception as e:
            self.res = e

    def ok(self, n: int, timeout: float = 90) -> list:
        self.join(timeout)
        assert self.res is not None and not isinstance(self.res, Exception), f"no answer: {self.res!r}"
        assert self.res.status_code == 200, self.res.body
        assert len(self.res.body["tokens"]) == n
        return self.res.body["tokens"]


# Two requests that outgrow the cache together: slot 1 is parked while slot 0 goes on.
def _one_runs_one_is_parked(n_prompt: int, n_predict: int):
    a = _Bg(_toks(1, n_prompt), n_predict, 0)
    _wait(lambda: a.res is not None or _slots()[0]["is_processing"], "the first request never started")
    b = _Bg(_toks(2, n_prompt), n_predict, 1)
    _wait(lambda: a.res is not None or _slots()[1]["is_preempted"], "the second request was never parked")
    return a, b


# The parking side of LLAMA_SERVER_PASS_PAUSED, with plenty of room for parked states and with room for one whole cache.
@pytest.mark.parametrize("switch,ram,passes", [("0", "64", False), ("1", "64", True), ("1", "2", True)])
def test_a_short_request_may_pass_a_parked_one(switch, ram, passes):
    os.environ["LLAMA_SERVER_PASS_PAUSED"] = switch
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = ram
    server.start()
    a, b = _one_runs_one_is_parked(20, 1900)
    c = _Bg(_toks(3, 20), 8)
    c.ok(8)
    early = a.res is None
    # too long to fit next to the parked one, it waits as before
    d = _Bg(_toks(4, 20), 1400)
    a.ok(1900)
    b.ok(1900)
    d.ok(1400)
    assert early == passes
    log = _log()
    assert log.count("starts although slot 1 is parked") == passes
    assert ("requests are parked, 256 tokens are counted" in log) == passes
    assert "Context size has been exceeded" not in log


# A client that sends the whole context as the limit may pass too. After the 32 tokens counted for it, it is parked behind the older ones.
def test_a_request_without_a_real_limit_passes_a_parked_one_but_ends_last():
    os.environ["LLAMA_SERVER_PASS_PAUSED"] = "32"
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.start()
    a, b = _one_runs_one_is_parked(20, 1900)
    c = _Bg(_toks(3, 20), 3072)
    a.ok(1900)
    b.ok(1900)
    assert c.res is None
    c.join(90)
    assert c.res.status_code == 200 and len(c.res.body["tokens"]) > 1900
    log = _log()
    assert log.count("tokens written while an older request is parked, parking this one") == 1
    assert "Context size has been exceeded" not in log


# A hybrid model with two recurrent state rows for three slots: the third request waits while two run, and takes the row of the parked one. The three
# are sent as one, or the small model ends before the last one comes. None has a limit it ends at, so each counts with 8 tokens and fills its slot (256).
@pytest.mark.parametrize("switch", ["0", "8"])
def test_a_request_passes_a_parked_one_on_two_state_rows(switch):
    from unit.test_preempt import _generated_model, _scratch
    server.model_file = _generated_model("qwen35", "qwen35-dense")
    server.model_hf_repo = server.model_hf_file = None
    server.n_ctx = 256  # the context is a multiple of this
    server.n_batch = 64
    os.environ["LLAMA_SERVER_PASS_PAUSED"] = switch
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "2"
    try:
        server.start()
        res = _complete([[t] * 16 for t in (1, 2, 3)], 384)
        assert res.status_code == 200, res.body
        assert [len(r["tokens"]) for r in res.body] == [240] * 3
        log = _log()
        assert "2 recurrent state rows for 3 slots" in log
        assert ("starts although slot" in log) == (switch == "8")
        assert ("tokens written while an older request is parked, parking this one" in log) == (switch == "8")
        assert "Context size has been exceeded" not in log
    finally:
        server.stop()
        while _scratch:
            os.remove(_scratch.pop())


# Three requests fill the cache and the newest one is parked. The oldest one ends, and now the two others fit, but both have the whole context as their
# limit, so they could outgrow the cache once more. With LLAMA_SERVER_PREEMPT_RESUME_ROOM the parked one comes back at once, without it only at the end.
def test_a_parked_request_without_a_real_limit_comes_back_when_it_fits():
    texts = []
    for switch in ("0", "256"):
        os.environ["LLAMA_SERVER_PREEMPT_RESUME_ROOM"] = switch
        os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
        server.start()
        a = _Bg(_toks(1, 20), 1200, 0)
        _wait(lambda: a.res is not None or _slots()[0]["is_processing"], "the first request never started")
        rest = []
        for i in (1, 2):
            rest.append(_Bg(_toks(i + 1, 20), 3072, i))
            _wait(lambda: rest[-1].res is not None or _slots()[i]["is_processing"], "a request never started")
        a.ok(1200)
        for r in rest:
            r.join(90)
            assert r.res is not None and r.res.status_code == 200
        texts.append([r.res.body["tokens"] for r in rest])
        log = _log()
        server.stop()
        assert all(len(t) > 1900 for t in texts[-1])
        assert "Context size has been exceeded" not in log
        back = re.search(r"id +2 \| [^\n]*resumed after", log)
        end = re.search(r"id +1 \| [^\n]*stop processing", log)
        assert back and end
        assert (back.start() < end.start()) == (switch == "256")
        open(server.log_path, "w").close()
    assert texts[0] == texts[1]


# A writes while B reads. Later B is parked while writing, or both keep writing
# but the swap budget admits no more requests. Only runnable prompts get a turn.
@pytest.mark.parametrize("share", [0, 5, 25])
@pytest.mark.parametrize("slots,ram", [(2, 64), (3, 64), (4, 64), (4, 2)])
def test_write_share_skips_held_prompts(monkeypatch, slots, ram, share):
    park = ram != 2
    server.n_ctx = 1024 if park else 3072  # with 3072 cells, 2 MiB holds one full swap
    server.n_slots = slots
    server.n_ubatch = 128
    monkeypatch.setenv("LLAMA_ARG_PREEMPT_RAM", str(ram))
    monkeypatch.setenv("LLAMA_SERVER_PASS_PAUSED", "0")
    monkeypatch.setenv("LLAMA_SERVER_WRITE_SHARE", str(share))
    server.start()

    def writing(i):
        s = _slots()[i]
        return s["is_processing"] and s["next_token"][0]["n_decoded"] > 0

    a = _Bg(_toks(1, 20), 850, 0)
    _wait(lambda: a.res is not None or writing(0), "no writer")
    b = _Bg(_toks(2, 512), 480, 1)
    _wait(lambda: a.res is not None or b.res is not None or (_slots()[1]["is_preempted"] if park else writing(1)), "no second writer")
    waiting = [_Bg(_toks(3 + i, 256), 8, i) for i in range(2, slots)]
    a.ok(850)
    b.ok(480)
    for c in waiting:
        c.ok(8)
    log = _log()
    if log.split("stop processing:", 1)[0].count("processing task, is_child") < min(slots, 3):
        pytest.skip("the host was too busy to line up the requests")
    assert ("resumed after" in log) == park
    if waiting:
        assert ("prompt held: slot 1" if park else "request waits: 2 requests in flight") in log
    # Every prompt-only turn must read at least one prompt. Even counting the
    # prompts read in mixed steps, the old planner took more turns than this.
    planned = sum(map(int, re.findall(r"LLAMA_SERVER_WRITE_SHARE: (\d+) prompt steps", log)))
    assert (planned > 0) == (share > 0)
    actual = log.count("cached n_tokens =")
    assert planned <= actual


def _slots():
    return server.make_request("GET", "/slots").body


def _head_parked_beside_waiting_prompt(n_a: int = 500):
    """Slot 0 runs, slot 1 is parked, and a new turn of slot 2's chat waits on its cached cells. The state lasts until slot 0 ends,
    so on a loaded host the last request can come too late: then the whole round is played again."""
    warm, pa, pb = _toks(3, 1500), _toks(1, 1000), _toks(2, 1700)
    for _ in range(8):
        assert _complete(warm, 1, 2).status_code == 200
        a = _Bg(pa, n_a, 0)
        _wait(lambda: a.res is not None or _slots()[0]["is_processing"], "the first request never started")
        b = _Bg(pb, 300, 1)
        _wait(lambda: a.res is not None or _slots()[1]["is_preempted"], "the second request was never parked")
        c = _Bg(warm + _toks(4, 10), 8, 2)
        _wait(lambda: a.res is not None or _slots()[2]["is_processing"], "the third request never started")
        s = _slots()
        if s[1]["is_preempted"] and s[2]["is_processing"] and s[0]["is_processing"]:
            return a, b, c
        for r in (a, b, c):
            r.join(120)
    pytest.skip("the host is too loaded to line up the three requests")


def _wait(cond, what: str, timeout: float = 60):
    t = time.time()
    while not cond():
        assert time.time() - t < timeout, what
        time.sleep(0.01)


# The budget holds one full-size state, so two requests run and the third waits. It waits on a slot that still holds its previous
# chat; when the first request ends, the parked second one needs those cells, and the budget cannot swap them out beside it.
def test_waiting_prompt_does_not_block_the_parked_head():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "2"
    server.start()
    assert "up to 2 requests run at once" in _log()

    a, b, c = _head_parked_beside_waiting_prompt()

    a.ok(500)
    b.ok(300)
    c.ok(8)


# The waiting request's cached prompt must not take the swap that a running one was promised: that one would then find no room
# when the cache fills and end with "Context size has been exceeded".
def test_waiting_prompt_does_not_spend_a_running_requests_swap():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "2"
    server.start()

    warm, pa, pb = _toks(3, 1900), _toks(1, 300), _toks(2, 300)
    assert _complete(warm, 1, 2).status_code == 200

    a = _Bg(pa, 1600, 0)
    _wait(lambda: _slots()[0]["is_processing"], "the first request never started")
    b = _Bg(pb, 1600, 1)
    _wait(lambda: _slots()[1]["is_processing"], "the second request never started")
    c = _Bg(warm + _toks(4, 10), 8, 2)

    a.ok(1600)
    b.ok(1600)
    c.ok(8)
    log = _log()
    assert "Context size has been exceeded" not in log
    assert "preempted: " in log


# With a large budget the head takes the cells of a waiting prompt at once: nobody is running, so there is no turn to wait for.
def test_parked_head_does_not_idle_beside_a_waiting_prompt():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.start()

    a, b, c = _head_parked_beside_waiting_prompt()

    a.ok(500)
    b.ok(300)
    c.ok(8)

    log = _log()
    ends = [float(m[1]) * 60 + float(m[2]) for m in re.finditer(r"^\S*?(\d+)\.(\d+\.\d+)\.\d+ .*id +0 .*stop processing", log, re.M)]
    back = [float(m[1]) * 60 + float(m[2]) for m in re.finditer(r"^\S*?(\d+)\.(\d+\.\d+)\.\d+ .*id +1 .*resumed after", log, re.M)]
    assert ends and back
    assert back[0] - ends[-1] < 1.0, f"the parked request came back {back[0] - ends[-1]:.1f} s after the last running one ended"


# A new turn that drops the end of the previous one (a template that removes past reasoning) goes back to a context checkpoint on a
# sliding-window model. Under pressure the slot is trimmed ahead of the batch builder, which must keep that checkpoint.
def test_trim_under_pressure_keeps_the_context_checkpoint():
    global server
    log_path = server.log_path
    server = ServerPreset.tinygemma3()
    server.log_path = log_path
    server.mmproj_url = None
    server.override_kv = "gemma3.attention.sliding_window=int:256"  # the model's own window is larger than the context
    server.n_ctx = 2048
    server.n_slots = 2
    server.n_batch = 256
    server.n_ubatch = 128
    server.kv_unified = True
    server.debug = True
    server.n_threads = 2
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    os.environ["LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT"] = "128"
    server.start()

    prompt = _toks(1, 600)
    # the reply fills the cache, so the next turn starts under pressure
    assert _complete(prompt, 1420, 0, timeout=240).status_code == 200
    res = _complete(prompt + _toks(5, 60), 4, 0, timeout=240)
    assert res.status_code == 200
    assert "trimmed to the" in _log(), "the slot was not trimmed ahead of the batch builder"
    assert res.body["timings"]["cache_n"] > 500, res.body["timings"]


# A chat that has just ended gives its cells, its state row or its window to a request that is parked or waits, with no new task in between that would save
# the idle slots. Its next turn must still find its prompt in the prompt cache. "pause": the pause and recompute of --kv-unified-preempt instead of the swap.
@pytest.mark.parametrize("room", ["cells", "rows", "window", "pause"])
def test_finished_chat_is_saved_before_its_room_is_taken(room):
    toks = _toks
    if room in ("rows", "window"):
        toks = lambda seed, n: [t % 90 + 3 for t in _toks(seed, n)]  # noqa: E731
        server.model_hf_repo = server.model_hf_file = None
        server.model_file = test_model_path("LLAMA_TEST_RS_MODEL" if room == "rows" else "LLAMA_TEST_SWA_MODEL")
        server.override_kv = "qwen35.context_length=int:65536" if room == "rows" else "gemma4.context_length=int:65536,gemma4.attention.sliding_window=int:384"
        os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "2" if room == "rows" else "1"
    server.n_ctx = 8192 if room in ("rows", "window") else 2048
    server.n_slots = 3
    server.n_batch = 128
    server.n_ubatch = 64  # the window cache gets 512 cells: one window of 384, not two
    if room != "pause":
        os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.start()

    prompt = toks(1, 900)
    others = [(1000, 200)] if room != "rows" else [(300, 700), (300, 300)]  # two rows: the third chat waits for the one of the first
    for _ in range(8):
        a = _Bg(prompt, 300, 0)
        _wait(lambda: a.res is not None or _slots()[0]["is_processing"], "the first request never started")
        rest = [(_Bg(toks(2 + i, n), n_gen, 1 + i), n_gen) for i, (n, n_gen) in enumerate(others)]
        turn = prompt + a.ok(300)
        for r, n_gen in rest:
            r.ok(n_gen)
        if re.search(r"purging slot 0 with 1[12]\d\d tokens", _log()):
            break
    else:
        pytest.skip("the host is too loaded to line up the requests")
    res = _complete(turn + toks(9, 30), 4, 0)
    assert res.status_code == 200, res.body
    assert res.body["timings"]["cache_n"] > 1000, res.body["timings"]


# A parked slot keeps its tokens but holds no cells: a new prompt that starts like the parked one must not take the tokens without
# the cells (the batch builder aborts the process on a cached prefix with no cells).
def test_parked_slot_is_no_prompt_donor():
    server.n_ctx = 3072
    server.no_cache_idle_slots = True
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.start()
    assert "prompt sharing between slots is enabled" in _log()

    shared = _toks(7, 900)
    ref = _complete(shared + _toks(8, 40), 16, 2).body["tokens"]
    server.stop()
    server.start()

    for _ in range(8):
        a = _Bg(_toks(1, 1000), 600, 0)
        _wait(lambda: a.res is not None or _slots()[0]["is_processing"], "the first request never started")
        b = _Bg(shared + _toks(2, 800), 300, 1)
        _wait(lambda: a.res is not None or _slots()[1]["is_preempted"], "the second request was never parked")
        c = _Bg(shared + _toks(8, 40), 16, 2)
        _wait(lambda: a.res is not None or c.res is not None or _slots()[2]["is_processing"], "the third request never started")
        lined_up = _slots()[1]["is_preempted"]
        a.ok(600)
        b.ok(300)
        assert c.ok(16) == ref
        if lined_up:
            return
    pytest.skip("the host is too loaded to line up the three requests")


# While the KV tail is lent (LLAMA_KV_LEND) the cache starts with a part of the context's cells; a parked state can still become as
# large as the whole context, so the admission bound must not count the part.
def test_admission_bound_counts_the_lent_cells():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "2"
    server.start()
    full = _log_find(r"up to (\d+) requests run at once")
    server.stop()
    os.environ["LLAMA_KV_LEND"] = "512"
    os.environ["LLAMA_KV_LEND_ANY_DEVICE"] = "1"
    server.start()
    assert _log_find("KV lend: on")
    lent = _log_find(r"KV lend: on(?:.|\n)*up to (\d+) requests run at once")
    assert full and lent and lent[-1] == full[-1]
    # parks and growths together
    refs = [_complete(_toks(20 + i, 700), 500).body["tokens"] for i in range(3)]
    runs = [_Bg(_toks(20 + i, 700), 500) for i in range(3)]
    assert [r.ok(500) for r in runs] == refs


# A request that had to wait for a slot can start behind a newer one with the same prompt. The newer one waits for it at the admission
# bound, so it must not wait for the newer one's prompt.
def test_older_request_does_not_wait_for_a_newer_donor():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"  # below one full-size state: one request runs at a time
    server.start()
    assert _log_find("up to 1 requests run at once")

    for i in range(8):
        prompt = _toks(100 + i, 900)
        running = _Bg(_toks(2, 100), 1500, 0)
        _wait(lambda: running.res is not None or _slots()[0]["is_processing"], "the first request never started")
        older = _Bg(prompt, 8, 0)  # its slot is busy
        time.sleep(0.2)
        newer = _Bg(prompt + _toks(3, 20), 8, 1)
        _wait(lambda: running.res is not None or _slots()[1]["is_processing"], "the newer request never started")
        lined_up = running.res is None
        running.ok(1500)
        older.ok(8)
        newer.ok(8)
        if lined_up:
            return
    pytest.skip("the host is too loaded to line up the three requests")


# An n_cmpl > 1 request cannot be parked. Started beside a request too large for the budget, one of the two is cut off when the cache is full.
# The first holds more than 1 MiB (1638 cells) from its first token on. Together the two need 1700 + g + y and 800 + 2 y cells, y after g tokens of
# the first: the cache of 3072 is full before the first ends (340 tokens) as long as the second starts within its first 200 tokens.
def test_n_cmpl_request_waits_at_the_admission_bound():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"  # below one full-size state: one request runs at a time
    server.start()
    n_beside = 0
    for i in range(8):
        first = _Bg(_toks(20 + i, 1700), 340, 0)
        _wait(lambda: first.res is not None or _slots()[0]["is_processing"], "the first request never started")
        second = _Bg(_toks(40 + i, 800), 500, timeout=120, n_cmpl=2)
        _wait(lambda: first.res is not None or any(s["is_processing"] for s in _slots()[1:]), "the second request never got a slot")
        s = _slots()[0]
        n_beside += first.res is None and s["is_processing"] and s["next_token"][0]["n_decoded"] <= 200
        first.ok(340)
        second.join(120)
        assert not isinstance(second.res, Exception) and second.res is not None, f"no answer: {second.res!r}"
        assert second.res.status_code == 200, second.res.body
        if n_beside == 2:
            return
    if n_beside == 0:
        pytest.skip("the host is too loaded to start the second request in time")


# No parking needed. A batch that does not fit the cache is split; when the cut is inside an n_cmpl > 1 prompt, its members must not start
# before the rest of the prompt is processed. The 700 token request ends with the first part, so the rest fits afterwards.
def test_n_cmpl_members_start_after_the_whole_prompt():
    server.n_ctx = 2048
    server.n_slots = 5
    server.n_batch = 2048
    server.n_ubatch = 128
    server.start()
    prompt = _toks(3, 900)
    ref = _complete(prompt, 20).body["tokens"]
    data = {"prompt": prompt, "n_predict": 20, "n_cmpl": 2, "temperature": 0.0, "seed": 42, "ignore_eos": True, "return_tokens": True, "cache_prompt": False}
    for i in range(10):
        runs = [_Bg(_toks(10 + i, 700), 250)]
        time.sleep(0.12)
        runs.append(_Bg(_toks(50 + i, 500), 1))  # a long step, so that the next two start in one batch
        time.sleep(0.006)
        runs.append(_Bg(_toks(80 + i, 700), 1))
        res = server.make_request("POST", "/completion", data=data, timeout=120)
        assert res.status_code == 200, res.body
        members = res.body if isinstance(res.body, list) else res.body["results"]
        assert [m["tokens"] for m in members] == [ref, ref]
        for r in runs:
            r.join(120)
    assert "inconsistent sequence positions" not in _log()


class _Stream:
    """Clients that send short requests one after another, so that newer requests keep arriving and the cache is hardly ever empty."""
    def __init__(self, n_clients: int, n_cmpl: int = 1, toks=_toks):
        self.stop, self.n_cmpl, self.toks, self.status = False, n_cmpl, toks, []
        self.threads = [threading.Thread(target=self.run, args=(i,), daemon=True) for i in range(n_clients)]
        for t in self.threads:
            t.start()

    def data(self, i: int) -> dict:
        # every client of an n_cmpl > 1 stream sends the same prompt, so that a slot already holds it when the request starts
        return {"prompt": self.toks(80 if self.n_cmpl > 1 else 81 + i, 60), "n_predict": 25, "n_cmpl": self.n_cmpl, "temperature": 0.0, "ignore_eos": True, "cache_prompt": True}

    def run(self, i: int):
        while not self.stop:
            try:
                res = server.make_request("POST", "/completion", data=self.data(i), timeout=60)
                self.status.append((res.status_code, "" if res.status_code == 200 else str(res.body)))
            except Exception as e:
                self.status.append((0, repr(e)))
            if self.status[-1][0] != 200:
                time.sleep(0.05)

    def end(self) -> list:
        self.stop = True
        for t in self.threads:
            t.join(90)
            assert not t.is_alive(), "a short request got no answer"
        return self.status


# n_cmpl > 1 requests cannot be parked. A steady stream of them, each starting on a slot that holds its prompt, must not keep an older parked request out.
def test_stream_of_n_cmpl_requests_does_not_starve_a_parked_one():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.n_ctx = 256
    server.n_slots = 4
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()
    for i in range(4):
        assert _complete(_toks(80, 60), 5, i).status_code == 200
    runs = [_Bg(_toks(60 + i, 120), 120) for i in range(2)]
    time.sleep(0.01)
    stream = _Stream(5, 2)
    for r in runs:
        r.ok(120)
    stream.end()
    assert _log_find("preempted: |preempted as"), "nobody was parked"


# An n_cmpl > 1 request needs its slots at once. Single requests of different length, one after another, took every slot that got free, so it never started.
def test_stream_of_single_requests_does_not_pass_an_n_cmpl_request():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.n_ctx = 2048
    server.n_slots = 2
    server.start()
    done, stop, errors = [], [False], []

    def client(i: int):
        r = random.Random(i)
        while not stop[0]:
            res = _complete(_toks(60 + i, 30), r.randrange(200, 300) if i < 2 else r.randrange(5, 12), timeout=170)
            if res.status_code != 200:
                errors.append(res.body)
            done.append(i)

    clients = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(5)]
    for c in clients:
        c.start()
    t = time.time()
    while len(done) < 5 and time.time() - t < 60:
        time.sleep(0.005)
    n_before = len(done)
    f = _Bg(_toks(70, 40), 20, n_cmpl=2, timeout=170)
    while f.is_alive() and len(done) - n_before < 400 and time.time() - t < 150:
        time.sleep(0.005)
    n_passed = len(done) - n_before
    stop[0] = True
    for c in clients:
        c.join(180)
        assert not c.is_alive(), "a single request got no answer"
    f.join(180)
    assert f.res is not None and not isinstance(f.res, Exception) and f.res.status_code == 200, f"no answer: {f.res!r}"
    assert not errors
    assert n_passed < 40, f"{n_passed} newer requests were answered before it"


# The newer requests go on as soon as the n_cmpl > 1 request they wait for is cancelled, and at once when it cannot start for want of slots that end.
@pytest.mark.parametrize("case", ["cancelled", "endless"])
def test_requests_go_on_beside_an_n_cmpl_request_that_does_not_start(case):
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.n_ctx = 512 if case == "endless" else 2048
    server.n_slots = 2
    server.enable_ctx_shift = case == "endless"
    server.n_predict = -1  # the preset ends every request after a few tokens
    server.start()
    url = f"http://{server.server_host}:{server.server_port}/completion"

    # n_probs makes its tokens slow, so that it is still running when the others are answered
    first = {"prompt": _toks(71, 40), "n_predict": -1 if case == "endless" else 1900, "temperature": 0.0, "ignore_eos": True, "stream": True, "n_probs": 100}
    with requests.post(url, json=first, stream=True, timeout=60) as r:
        lines = r.iter_lines()
        next(lines)
        reader = threading.Thread(target=lambda: [None for _ in lines], daemon=True)
        reader.start()
        family = {"prompt": _toks(72, 40), "n_predict": 20, "n_cmpl": 2}
        if case == "cancelled":
            with pytest.raises(requests.exceptions.ReadTimeout):  # the client gives up while it waits for its slots
                requests.post(url, json=family, timeout=0.3)
        else:
            bg = threading.Thread(target=lambda: requests.post(url, json=family, timeout=300), daemon=True)  # it outlasts the next request
            bg.start()
            time.sleep(0.3)
        assert _complete(_toks(73, 40), 10).status_code == 200
        assert reader.is_alive(), "the first request ended before the last one was answered"


# A request gets its id before its sampling parameters are read, and joins the queue after that. Behind two newer ones it made three requests in flight, one
# more than the budget has a swap for: with one of them parked, the other two need more cells than there are, and one was ended with an error.
def test_request_that_joins_behind_newer_ones_does_not_break_the_admission_bound():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    server.n_ctx = 1536  # a full state is just below 1 MiB, so one parked request beside one that runs; two of the 900 tokens below do not fit the budget
    server.start()
    assert _log_find("up to 2 requests run at once")
    n_slow, delay, n_lined_up = 1000, 0.05, 0
    for i in range(16):
        prompts = [_toks(200 + 10*i + k, 900) for k in range(3)]
        slow = [["some words that take a while to turn into tokens " * 5, 0.0]] * n_slow  # no bias at all, but it has to be read
        late = _Bg(prompts[0], 300, 0, logit_bias=slow, timeout=170)
        time.sleep(delay)
        newer = [_Bg(p, 300, k + 1, n_probs=100, timeout=170) for k, p in enumerate(prompts[1:])]
        newer_first, s = False, _slots()
        while not s[0]["is_processing"] and late.res is None and any(b.res is None for b in newer):
            newer_first |= s[1]["is_processing"] and s[2]["is_processing"]
            time.sleep(0.002)
            s = _slots()
        together = all(x["is_processing"] for x in s)
        older = together and s[0]["id_task"] < min(s[1]["id_task"], s[2]["id_task"])
        got = [b.ok(300, 170) for b in [late, *newer]]
        assert got == [_complete(p, 300, cache_prompt=False).body["tokens"] for p in prompts]
        n_lined_up += newer_first and older
        if n_lined_up == 2:
            return
        if together and not older:
            delay += 0.05                # its id was given after theirs
        elif not newer_first:
            n_slow = min(2*n_slow, 64000)  # it joined before them
        elif not together:
            n_slow = n_slow*2//3         # it joined after one of them had ended
    if n_lined_up == 0:
        pytest.skip("the late request never joined behind the two newer ones")


# Requests that ask for one slot, one after another. Each time that slot got free the next of them went ahead of every request that came before it.
@pytest.mark.parametrize("n_cmpl", [1, 2])
def test_stream_for_one_slot_does_not_pass_an_older_request(n_cmpl):
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.n_ctx = 2048
    server.n_slots = 2
    server.start()
    done, stop, errors = [], [False], []

    def client(i: int):
        while not stop[0]:
            res = _complete(_toks(60 + i, 30), 40, i % 2, timeout=170)
            if res.status_code != 200:
                errors.append(res.body)
            done.append(i)

    clients = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(8)]
    for c in clients:
        c.start()
    _wait(lambda: len(done) >= 8, "the stream never started")
    n_before = len(done)
    older = _Bg(_toks(70, 40), 20, n_cmpl=n_cmpl, timeout=170)
    t = time.time()
    while older.is_alive() and len(done) - n_before < 400 and time.time() - t < 120:
        time.sleep(0.005)
    n_passed = len(done) - n_before
    stop[0] = True
    for c in clients:
        c.join(180)
        assert not c.is_alive(), "a request of the stream got no answer"
    older.join(180)
    assert older.res is not None and not isinstance(older.res, Exception) and older.res.status_code == 200, f"no answer: {older.res!r}"
    assert not errors
    assert n_passed < 40, f"{n_passed} newer requests were answered before it"


# The oldest request is parked only for others that take its cells. An n_cmpl > 1 request that waits for its start takes none, and neither do its
# members: once the oldest one reached the last cells of the cache, it was parked for them and came straight back, for ever.
def test_oldest_request_is_not_parked_for_an_n_cmpl_request_that_waits():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.n_ctx = 512
    server.n_slots = 4
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()
    n_lined_up = 0
    for i in range(12):
        a = _Bg(_toks(90 + 3*i, 200), 308, 0)  # ends at 508 of the 512 cells
        _wait(lambda: a.res is not None or _slots()[0]["is_processing"], "the first request never started")
        b = _Bg(_toks(91 + 3*i, 200), 200, 1)
        _wait(lambda: a.res is not None or _slots()[1]["is_preempted"], "the second request was never parked")
        f = _Bg(_toks(92 + 3*i, 60), 20, n_cmpl=2)
        _wait(lambda: a.res is not None or any(s["is_processing"] for s in _slots()[2:]), "the third request never got a slot")
        n_lined_up += a.res is None
        a.ok(308)
        b.ok(200)
        f.join(90)
        assert f.res is not None and not isinstance(f.res, Exception) and f.res.status_code == 200, f"no answer: {f.res!r}"
        if n_lined_up == 4:
            break
    if n_lined_up == 0:
        pytest.skip("the host is too loaded to line up the three requests")
    assert len(re.findall("resumed after", _log())) < 200


# LD_PRELOAD: while the file $NOMEM_FILE exists, no tensor buffer above 100 kB can be allocated, as if another program had taken the memory
_NOMEM_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <unistd.h>
void * ggml_backend_alloc_ctx_tensors_from_buft(void * ctx, void * buft) {
    void * (*real)(void *, void *) = (void * (*)(void *, void *)) dlsym(RTLD_NEXT, "ggml_backend_alloc_ctx_tensors_from_buft");
    size_t (*size)(void *)         = (size_t (*)(void *)) dlsym(RTLD_DEFAULT, "ggml_backend_buffer_get_size");
    void   (*release)(void *)      = (void (*)(void *)) dlsym(RTLD_DEFAULT, "ggml_backend_buffer_free");
    void * buf = real(ctx, buft);
    if (buf && getenv("NOMEM_FILE") && access(getenv("NOMEM_FILE"), F_OK) == 0 && size(buf) > 100000) {
        release(buf);
        return NULL;
    }
    return buf;
}
"""


def _start_lent_without_memory(tmp_path, n_batch=128):
    """The server with a lent KV of 256 cells that cannot grow while the returned file exists."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None or not sys.platform.startswith("linux"):
        pytest.skip("refuses the memory with LD_PRELOAD: needs Linux and a C compiler")
    (tmp_path / "nomem.c").write_text(_NOMEM_C)
    subprocess.run([cc, "-shared", "-fPIC", "-o", str(tmp_path / "nomem.so"), str(tmp_path / "nomem.c"), "-ldl"], check=True)
    full = tmp_path / "full"
    full.unlink(missing_ok=True)
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    os.environ["LLAMA_KV_LEND"] = "256"
    os.environ["LLAMA_KV_LEND_ANY_DEVICE"] = "1"
    os.environ["LD_PRELOAD"] = str(tmp_path / "nomem.so")
    os.environ["NOMEM_FILE"] = str(full)
    server.n_ctx = 2048
    server.n_slots = 4
    server.n_batch = n_batch  # the lent cache starts with at least two batches
    server.n_ubatch = n_batch
    server.start()
    assert _log_find(r"KV lend: on, 256 of 2048 cells", timeout=60), f"the KV is not lent: {_log()[-3000:]}"
    full.touch()
    return full


# A lent KV that cannot grow for want of memory has fewer cells than the context. A parked request that ends past them must still come back: only a
# decode tries the growth again, so with nobody running it waited for ever, with every newer request behind it. It comes back once the older ones
# have ended or were rotated out, whatever arrives after it, and is ended with the memory error if the KV still cannot grow.
@pytest.mark.parametrize("n_cmpl", [1, 2])
@pytest.mark.parametrize("model", ["plain", "rows", "window"])
def test_parked_request_ends_while_the_lent_kv_cannot_grow(tmp_path, model, n_cmpl):
    if model != "plain":
        # fewer recurrent state rows, or sliding windows, than slots
        server.model_hf_repo = server.model_hf_file = None
        server.model_file = test_model_path("LLAMA_TEST_RS_MODEL" if model == "rows" else "LLAMA_TEST_SWA_MODEL")
        server.override_kv = f"{'qwen35' if model == 'rows' else 'gemma4'}.context_length=int:65536"
        os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "2" if model == "rows" else "1"
    full = _start_lent_without_memory(tmp_path)

    # two requests that end at 420 cells, and a stream of short ones that starts while the first two run
    toks = _toks if model == "plain" else lambda seed, n: [t % 90 + 3 for t in _toks(seed, n)]
    runs = [_Bg(toks(60 + i, 120), 300) for i in range(2)]
    time.sleep(0.01)
    stream = _Stream(5, n_cmpl, toks)
    for r in runs:
        r.join(90)
        assert r.res is not None and not isinstance(r.res, Exception), f"no answer: {r.res!r}"
        assert r.res.status_code == 500 and "device memory" in str(r.res.body), r.res.body
    time.sleep(1)
    status = stream.end()
    assert [s for s in status if s[0] == 200], "no short request was answered"
    # the short ones fit; only n_cmpl > 1 requests that fill the cache together can be ended, with the reason
    assert not [s for s in status if s[0] != 200 and not (n_cmpl > 1 and "device memory" in s[1])], status
    log = _log()
    assert "KV lend: growth failed" in log
    # with two state rows the two long requests take both, and what comes later waits for a row instead of being parked
    assert model == "rows" or re.search("preempted: |preempted as", log)
    assert len(re.findall("resumed after", log)) < 500, "parked and resumed without a step in between"

    full.unlink()
    time.sleep(1.1)  # a failed growth is tried again after a second
    _Bg(toks(70, 120), 300).ok(300)
    assert _log_find("KV lend: growth 1")


# The parked request needs more cells than the KV has, and a newer one waits for it on a slot that holds the prompt of its last turn. Once nobody runs,
# that prompt must go too: the parked request comes back in an empty cache only, and the newer one waits for it.
@pytest.mark.parametrize("n_cmpl", [1, 2])
def test_waiting_request_on_cells_does_not_block_a_parked_one_past_the_cells(tmp_path, n_cmpl):
    _start_lent_without_memory(tmp_path, n_batch=100)
    chat = _toks(80, 40)  # fits beside the first request to its end, so it stays in its slot
    n_lined_up = 0
    for i in range(12):
        assert _complete(chat, 4, 2).status_code == 200
        a = _Bg(_toks(90 + i, 10), 180, 0)
        _wait(lambda: a.res is not None or _slots()[0]["is_processing"], "the first request never started")
        b = _Bg(_toks(60 + i, 300), 50, 1)  # parked after two batches: it needs 300 of the 256 cells
        _wait(lambda: a.res is not None or b.res is not None or _slots()[1]["is_preempted"], "the second request was never parked")
        c = _Bg(chat, 4, 2 if n_cmpl == 1 else -1, n_cmpl=n_cmpl)
        _wait(lambda: a.res is not None or any(s["is_processing"] for s in _slots()[2:]), "the third request never got a slot")
        s = _slots()
        n_lined_up += s[0]["is_processing"] and s[1]["is_preempted"]
        a.ok(180)
        for r in (b, c):
            r.join(60)
            assert r.res is not None and not isinstance(r.res, Exception), f"no answer: {r.res!r}"
        assert b.res.status_code == 500 and "device memory" in str(b.res.body), b.res.body
        assert c.res.status_code == 200, c.res.body
        if n_lined_up == 2:
            break
    if n_lined_up == 0:
        pytest.skip("the host is too loaded to line up the three requests")


# Memory that comes back in time: the first request still runs, so its own decode grows the KV and both finish. This passes without the resume in an
# empty cache too; the test above is the one that needs it.
def test_parked_request_finishes_once_the_lent_kv_can_grow_again(tmp_path):
    for _ in range(6):
        full = _start_lent_without_memory(tmp_path)
        runs = [_Bg(_toks(60 + i, 120), 300) for i in range(2)]
        while not any(r.res for r in runs):
            log = open(server.log_path, errors="replace").read()
            if "KV lend: growth failed" in log and re.search("preempted: |preempted as", log):
                break
            time.sleep(0.001)
        # the memory comes back while the second request is parked and the first still runs; the server stands still meanwhile, because it
        # does not try a failed growth again within a second and the first one would end before
        os.kill(server.process.pid, signal.SIGSTOP)
        full.unlink()
        time.sleep(1.2)
        os.kill(server.process.pid, signal.SIGCONT)
        for r in runs:
            r.join(60)
            assert r.res is not None and not isinstance(r.res, Exception), f"no answer: {r.res!r}"
        if runs[0].res.status_code == 200:
            for r in runs:
                r.ok(300)
            assert _log_find("KV lend: growth failed") and _log_find("KV lend: growth 1") and _log_find("resumed after")
            return
        server.stop()  # too late: the first one had ended with the memory error
    pytest.skip("the memory never came back in time")
