# SPDX-License-Identifier: AGPL-3.0-only
# pin-kvu-rsrows: with --kv-unified, --preempt-ram and --kv-resident-seqs N, a hybrid (recurrent) model allocates state rows
# for N sequences instead of one per slot; a prompt waits for a free row and parked slots come back when one is free.
# Set LLAMA_TEST_RS_MODEL to a small hybrid GGUF (e.g. a tiny random qwen35) to run these.
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from utils import *

pytestmark = pytest.mark.skipif(not os.environ.get("LLAMA_TEST_RS_MODEL") and os.environ.get("LLAMA_TEST_MODELS_REQUIRED") != "1", reason="LLAMA_TEST_RS_MODEL not set")

server: ServerProcess

_PROMPTS = [
    "Once upon a time there was a brave knight who",
    "The quick brown fox jumps over the lazy dog and",
    "In a small village by the sea there lived a fisherman who",
    "Far away beyond the mountains a young girl found",
]

_ENV = ("LLAMA_ARG_PREEMPT_RAM", "LLAMA_ARG_KV_RESIDENT_SEQS", "LLAMA_KVU_RSROWS", "LLAMA_SERVER_PREEMPT_EVERY")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = test_model_path("LLAMA_TEST_RS_MODEL")
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 1024
    server.temperature = 0.0
    server.seed = 42
    server.server_slots = True
    server.debug = True  # the RS buffer and state row lines are info level
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    for name in _ENV:
        os.environ.pop(name, None)
    server.stop()
    if server.log_path and os.path.exists(server.log_path):
        os.remove(server.log_path)


def _complete(prompt: str, n: int = 32) -> list:
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": False,
                                                           "ignore_eos": True, "return_tokens": True})
    assert res.status_code == 200, res.body
    return res.body["tokens"]


def _log() -> str:
    """The server log once its writer thread has stopped growing it: on a loaded host the log lags the response that came from it."""
    deadline = time.time() + 5.0
    last = -1
    while time.time() < deadline:
        size = os.path.getsize(server.log_path)
        if size == last:
            break
        last = size
        time.sleep(0.1)
    return open(server.log_path, errors="replace").read()


def _rs_mib() -> float:
    m = re.search(r"RS buffer size = +([\d.]+) MiB", _log())
    assert m, "no RS buffer line"
    return float(m.group(1))


def _start(n_slots: int, resident: int | None, **env):
    server.n_slots = n_slots
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "512"
    if resident:
        os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = str(resident)
    for k, v in env.items():
        os.environ[k] = v
    server.start()


@pytest.mark.parametrize("resident", [1, 2])
def test_rsrows_replies_match_each_prompt_alone(resident):
    _start(4, resident)
    assert f"{resident} recurrent state rows for 4 slots" in _log()

    alone = [_complete(p) for p in _PROMPTS]
    with ThreadPoolExecutor(max_workers=len(_PROMPTS)) as ex:
        together = list(ex.map(_complete, _PROMPTS))
    assert together == alone
    assert "Context size has been exceeded" not in _log()


def test_rsrows_size_and_kill_switch():
    _start(1, None)
    np1 = _rs_mib()
    ref = _complete(_PROMPTS[0])
    server.stop()

    _start(4, 1)
    assert _rs_mib() == np1
    assert _complete(_PROMPTS[0]) == ref
    server.stop()

    for name in _ENV:
        os.environ.pop(name, None)
    _start(4, 1, LLAMA_KVU_RSROWS="0")
    assert _rs_mib() == 4 * np1
    assert "recurrent state rows for 4 slots" not in _log()
    assert _complete(_PROMPTS[0]) == ref


def test_rsrows_forced_parks_keep_replies():
    # every slot is parked every 8 tokens and comes back when a row is free
    _start(2, 1)
    alone = [_complete(p) for p in _PROMPTS[:2]]
    server.stop()

    _start(2, 1, LLAMA_SERVER_PREEMPT_EVERY="8")
    with ThreadPoolExecutor(max_workers=2) as ex:
        together = list(ex.map(_complete, _PROMPTS[:2]))
    assert together == alone
    assert "preempted on request" in _log()


def _family(n_cmpl: int, n: int = 24, prompt: str = _PROMPTS[0]):
    return server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "n_cmpl": n_cmpl, "temperature": 0.0,
                                                           "cache_prompt": False, "ignore_eos": True, "return_tokens": True}, timeout=60)


def _results(body) -> list:
    return body if isinstance(body, list) else body.get("results", [body])


# An n_cmpl family shares the parent's state row after the prompt, and each member then needs its own row (a family is never
# parked). It is admitted only when that many rows are free; a family larger than the rows can never run, so it is refused
# up front with a clear error instead of being accepted and stalling.
@pytest.mark.parametrize("resident,n_cmpl", [(1, 2), (1, 4), (2, 2), (2, 4)])
def test_rsrows_completion_family(resident, n_cmpl):
    _start(4, resident)
    alone = _complete(_PROMPTS[0], 24)

    res = _family(n_cmpl)
    if n_cmpl > resident:
        assert res.status_code == 400, res.body
        # Unsloth Studio looks for this wording in the server binary to know that parking is fixed there
        assert "recurrent state rows in parallel; this server keeps" in res.body["error"]["message"]
    else:
        assert res.status_code == 200, res.body
        out = _results(res.body)
        assert len(out) == n_cmpl
        assert all(r["tokens"] == alone for r in out)

    # the server goes on serving
    assert _complete(_PROMPTS[1], 8)
    assert "Context size has been exceeded" not in _log()


def test_rsrows_completion_family_waits_for_its_rows():
    # R=2 with another request holding a row: the family of 2 waits until both rows are free, then runs; nobody stalls
    _start(4, 2)
    alone = _complete(_PROMPTS[0], 24)
    long_alone = _complete(_PROMPTS[2], 96)

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_long = ex.submit(_complete, _PROMPTS[2], 96)
        f_fam = ex.submit(_family, 2)
        res = f_fam.result()
        assert f_long.result() == long_alone
    assert res.status_code == 200, res.body
    assert all(r["tokens"] == alone for r in _results(res.body))
    assert "Context size has been exceeded" not in _log()


# The recurrent row gate and the swap budget gate must not wait on each other. With a budget smaller than one full state only
# one request may be in flight beside the resident one; a newer request that lands on a slot still holding its previous
# prompt (and so a row) is held by the budget, and the older request on an empty slot must not be held for that row: the
# held slot's cached state is dropped so the older one runs, then the newer one.
def test_rsrows_and_swap_budget_do_not_deadlock():
    server.n_ctx = 8192
    server.n_slots = 2
    server.no_cache_idle_slots = True
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "1"
    server.start()
    assert "up to 1 requests run at once" in _log(), "the fixture's full state must exceed the 1 MiB budget"

    warm = _PROMPTS[3]
    res = server.make_request("POST", "/completion", data={"prompt": warm, "n_predict": 4, "id_slot": 1, "temperature": 0.0,
                                                           "cache_prompt": True, "ignore_eos": True})
    assert res.status_code == 200, res.body

    # one request, two prompts: both tasks are launched together; the older one takes the empty slot 0, the newer one
    # (continuing the cached prompt) slot 1
    res = server.make_request("POST", "/completion", data={"prompt": [_PROMPTS[0], warm + " and then"], "n_predict": 8,
                                                           "temperature": 0.0, "cache_prompt": True, "ignore_eos": True},
                              timeout=60)
    assert res.status_code == 200, res.body
    out = _results(res.body)
    assert len(out) == 2 and all(r["tokens_predicted"] == 8 for r in out)


# A request that starts on a slot with its own cached prompt already holds a state row. A steady stream of them must not pass an older request
# that waits for a row: here two slots are never idle, so the third one got its turn only when the stream ended.
@pytest.mark.parametrize("budget", ["512", "1"])
def test_rsrows_newer_requests_on_cached_slots_do_not_pass_an_older_one(budget):
    server.n_ctx = 8192 if budget == "1" else 1024  # 1 MiB holds no cached state, so it is dropped instead of parked
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = budget
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "2"
    server.start()
    chats = [_PROMPTS[0], _PROMPTS[1]]
    alone = [_complete(p, 12) for p in chats]
    long_alone = _complete(_PROMPTS[2], 48)

    def chat(i: int) -> list:
        res = server.make_request("POST", "/completion", data={"prompt": chats[i], "n_predict": 12, "id_slot": i, "temperature": 0.0, "cache_prompt": True,
                                                               "ignore_eos": True, "return_tokens": True}, timeout=60)
        assert res.status_code == 200, res.body
        return res.body["tokens"]

    for i in range(2):
        assert chat(i) == alone[i]

    done: list = []
    stop = [False]

    def stream(i: int):
        while not stop[0]:
            assert chat(i) == alone[i]
            done.append(i)

    with ThreadPoolExecutor(max_workers=7) as ex:
        streams = [ex.submit(stream, k % 2) for k in range(6)]  # three clients per slot: the next request is there before a slot is idle
        try:
            deadline = time.time() + 60
            while len(done) < 6 and time.time() < deadline and not any(s.done() for s in streams):
                time.sleep(0.01)
            n_before = len(done)
            f_long = ex.submit(_complete, _PROMPTS[2], 48)
            while not f_long.done() and len(done) - n_before < 200 and time.time() < deadline + 60:
                time.sleep(0.005)
            n_passed = len(done) - n_before
        finally:
            stop[0] = True
        for s in streams:
            s.result(timeout=60)
        assert f_long.result(timeout=60) == long_alone
    assert n_passed < 30, f"{n_passed} newer requests were answered before the older one"
    # the cached prompt is parked for the older request, or dropped where the budget holds no copy
    log = _log()
    assert re.search("parked before its start with its cached prompt" if budget == "512" else "drops its cached prompt .* needs its recurrent state row", log)


# Two running requests hold both state rows when the next turn of a third chat arrives. Its saved chat cannot be loaded then, only once a row is
# free: without that second try the whole chat was read again.
def test_rsrows_waiting_chat_gets_its_saved_prompt_back():
    server.n_ctx = 4096
    _start(4, 2)

    def turn(prompt: list, n: int):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": True, "ignore_eos": True,
                                                               "return_tokens": True}, timeout=60)
        assert res.status_code == 200, res.body
        return res.body

    def toks(seed: int, n: int) -> list:
        return [10 + (seed * 37 + 11 * k + k * k) % 110 for k in range(n)]

    n_waited = 0
    for i in range(6):
        chat = toks(10 * i + 1, 170)  # the tiny model has 256 positions
        chat = chat + turn(chat, 8)["tokens"] + toks(10 * i + 2, 12)
        n_log = len(_log())
        with ThreadPoolExecutor(max_workers=3) as ex:
            runs = [ex.submit(turn, toks(10 * i + 3 + k, 20), 230) for k in range(2)]
            deadline = time.time() + 30
            while sum(s["is_processing"] for s in server.make_request("GET", "/slots").body) < 2 and not any(r.done() for r in runs) and time.time() < deadline:
                time.sleep(0.002)
            second = ex.submit(turn, chat, 8).result()
            for r in runs:
                assert len(r.result()["tokens"]) == 230
        log = _log()[n_log:]
        # a restore without a row fails after the cells of the whole chat were taken, and wiping them again blocks the server
        assert "failed to restore state" not in log, "a chat was loaded although no recurrent state row was free"
        if "the saved chat is loaded when the request starts" not in log:
            continue  # a row was free: the requests did not line up
        n_waited += 1
        assert second["timings"]["prompt_n"] < 60, "the whole chat was read again"
        ref = server.make_request("POST", "/completion", data={"prompt": chat, "n_predict": 8, "temperature": 0.0, "cache_prompt": False, "ignore_eos": True,
                                                               "return_tokens": True}, timeout=60)
        assert second["tokens"] == ref.body["tokens"]
        if n_waited == 2:
            break
    if n_waited == 0:
        pytest.skip("the host is too loaded to line up the three requests")
