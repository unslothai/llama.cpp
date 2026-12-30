# SPDX-License-Identifier: AGPL-3.0-only
import base64
import json
import os
import re
import struct
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import tempfile
import pytest
import requests
from utils import *


server = ServerPreset.tinyllama2()

_scratch = []
_cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
_policy = os.environ.get("LLAMA_ARG_PREEMPT_POLICY")

_PROMPT_A = "Once upon a time there was a brave knight who"
_PROMPT_B = "The quick brown fox jumps over the lazy dog and"
_PROMPT_C = "In a small village by the sea there lived a fisherman who"


@pytest.fixture(autouse=True)
def create_server(request):
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.kv_unified = True
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "8192"
    # the suite was written for the recompute fallback; the tests named *recompute_off* cover the default (swap parks only)
    os.environ["LLAMA_ARG_PREEMPT_RECOMPUTE"] = "1"
    server.server_slots = True
    server.server_metrics = True
    server.temperature = 0.0
    server.seed = 42
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    # a failed test shows the end of the server log, which CI does not keep otherwise
    rep = getattr(request.node, "rep_call", None)
    if rep is not None and rep.failed and server.log_path and os.path.exists(server.log_path):
        with open(server.log_path, errors="replace") as f:
            tail = f.readlines()[-300:]
        print(f"---- last {len(tail)} lines of the server log ({server.log_path}) ----")
        print("".join(tail))
    if _cuda_devices is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = _cuda_devices
    if _scratch:
        server.stop()
    while _scratch:
        os.remove(_scratch.pop())
    for name in ("LLAMA_SERVER_PREEMPT_EVERY",
                 "LLAMA_SERVER_PREEMPT_PLANNER", "LLAMA_ARG_PREEMPT_RAM", "LLAMA_SERVER_PREEMPT_FAIL_SAVE", "LLAMA_ARG_SPEC_DRAFT_P_MIN", "LLAMA_ARG_SPEC_DRAFT_SAMPLING", "LLAMA_ARG_LOG_VERBOSITY",
                 "LLAMA_BATCH_DEBUG", "LLAMA_ARG_CTX_CHECKPOINTS",
                 "LLAMA_MEDIA_MARKER", "LLAMA_ARG_PREEMPT_POLICY", "LLAMA_ARG_PREEMPT_RECOMPUTE"):
        os.environ.pop(name, None)
    for name in ("LLAMA_DSV4_PREEMPT_POOL", "LLAMA_DSV4_UNIFIED_KV"):  # [TAG_PREEMPT_DSV4_POOL]
        os.environ.pop(name, None)
    if _policy is not None:
        os.environ["LLAMA_ARG_PREEMPT_POLICY"] = _policy


def _start(**kwargs):
    """Start the server with these settings; its log starts empty again on every start."""
    for key, value in kwargs.items():
        setattr(server, key, value)
    server.start()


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


def _startup_log() -> str:
    """The server log up to its last startup line: the log is written by its own thread, so it can lag the server being up,
    and a capability banner missing from a lagging log is not a missing capability."""
    deadline = time.time() + 60.0
    while True:
        text = open(server.log_path, errors="replace").read()
        if "listening on " in text:
            return text
        if time.time() > deadline:
            pytest.fail("the server log never reached its last startup line")  # ty: ignore[invalid-argument-type]
        time.sleep(0.05)


def _complete(n_predict: int, prompt="Hi how are you", id_slot: int = -1, delay: float = 0.0, after_slot_busy=None,
              timeout: float = DEFAULT_REQUEST_TIMEOUT):
    time.sleep(delay)
    if after_slot_busy is not None:
        for _ in range(200):
            slots = server.make_request("GET", "/slots").body
            if any(s["id"] == after_slot_busy and s["is_processing"] for s in slots):
                break
            time.sleep(0.02)
    return server.make_request("POST", "/completion", data={
        "n_predict": n_predict, "prompt": prompt, "id_slot": id_slot,
        "ignore_eos": True, "return_tokens": True, "temperature": 0.0, "seed": 42,
    }, timeout=timeout)


def _complete_all(n_predict: int, prompts=(_PROMPT_A, _PROMPT_B), timeout: float = DEFAULT_REQUEST_TIMEOUT):
    return parallel_function_calls([(_complete, (n_predict, prompt, -1, 0.0, None, timeout)) for prompt in prompts])


def _server_progress():
    """What every slot has prefilled and decoded so far: it changes while the server is working, however slow the host."""
    return tuple((s["id"], s.get("id_task"), s.get("n_prompt_tokens_processed", 0), s.get("n_prompt_tokens", 0),
                  s.get("next_token", [{}])[0].get("n_decoded", 0), s.get("n_preempt", 0))
                 for s in server.make_request("GET", "/slots").body)


def _await(cond, what: str, alive=None, stall: float = 120.0, poll: float = 0.02) -> None:
    """Wait for cond() as long as the server keeps making progress, so a slow runner is only slower: fail if the request
    it depends on ends first (alive() false) or nothing has moved for `stall` seconds, never on a wall-clock deadline."""
    last, t_last, t_check = None, time.time(), 0.0
    while not cond():
        if alive is not None and not alive():
            if cond():
                return
            pytest.fail(f"{what}: the request it waits on ended first")  # ty: ignore[invalid-argument-type]
        now = time.time()
        if now - t_check >= 0.5:
            t_check = now
            cur = _server_progress()
            if cur != last:
                last, t_last = cur, now
            elif now - t_last > stall:
                pytest.fail(f"{what}: the server made no progress for {stall:.0f} s")  # ty: ignore[invalid-argument-type]
        time.sleep(poll)


def _wait_processing(slot_ids, alive=None, stall: float = 120.0):
    """Return once every one of these slots is processing, waiting as long as the server keeps making progress (see _await);
    alive() false (the request that was to make them busy has ended) fails at once instead of polling for what cannot happen."""
    def processing():
        slots = server.make_request("GET", "/slots").body
        return all(any(s["id"] == i and s["is_processing"] for s in slots) for i in slot_ids)

    _await(processing, f"slots {slot_ids} processing", alive=alive, stall=stall, poll=0.005)


_LAUNCH_RE  = re.compile(r"id +(\d+) \| task \d+ \| processing task")
_RELEASE_RE = re.compile(r"id +(\d+) \| task \d+ \| stop processing")


def _require_overlap(slot: int, what: str) -> None:
    """Fail, naming the setup and not the scheduler, unless another slot's request was launched while this slot's last one was
    in flight. The server writes its log in order, so that launch must fall between this slot's last launch and its release: a
    client delay that lets the earlier request end first leaves nothing to preempt, and a run like that exercised nothing."""
    start, end, others = None, None, []
    for i, line in enumerate(_log().splitlines()):
        if m := _LAUNCH_RE.search(line):
            if int(m.group(1)) == slot:
                start, end = i, None
            else:
                others.append(i)
        elif (m := _RELEASE_RE.search(line)) and int(m.group(1)) == slot and start is not None:
            end = i
    if start is None or not any(start < i and (end is None or i < end) for i in others):
        pytest.fail(f"precondition not met, the case was not exercised: {what}; slot {slot} ended before any other "  # ty: ignore[invalid-argument-type]
                    f"request was launched (the client was too slow to overlap them)")


def _require_pressure(bodies, what: str) -> None:
    """Fail, naming the setup, when none of these completed requests was parked: two requests that both finished whole without a
    park never needed more cells than the pool has (one that did would have been refused or truncated), so the newer one came
    when the older was too near its end, and the policy under test was never asked."""
    if sum(body["preempt"]["parks"] for body in bodies) == 0:
        pytest.fail(f"precondition not met, the case was not exercised: {what}; nothing was parked, so the pool was never "  # ty: ignore[invalid-argument-type]
                    f"short (the client was too slow to overlap them)")


def _complete_overlapping(n_predict, n_prompt, timeout: float = DEFAULT_REQUEST_TIMEOUT):
    """A leader on slot 0 and a follower on slot 1 that certainly overlap: the follower is sent once the leader is seen processing, so the lengths and not the client's speed decide what the pool has to hold."""
    leader = _prompt_of(n_prompt[0], _PROMPT_A)
    other  = _prompt_of(n_prompt[1], _PROMPT_B)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(_complete, n_predict[0], leader, 0, 0.0, None, timeout)
        _wait_processing([0], alive=lambda: not first.done())
        second = _complete(n_predict[1], other, 1, 0.0, None, timeout)
    _require_overlap(0, "the follower on slot 1 beside the leader on slot 0")
    return [first.result(), second]


def _complete_together(n_predict: int, n_prompt, timeout: float = DEFAULT_REQUEST_TIMEOUT):
    """Both prompts in one request, so they are queued at once and overlap whatever the client's or the host's speed."""
    return server.make_request("POST", "/completion", data={
        "n_predict": n_predict, "prompt": [_prompt_of(n_prompt[0], _PROMPT_A), _prompt_of(n_prompt[1], _PROMPT_B)],
        "ignore_eos": True, "return_tokens": True, "temperature": 0.0, "seed": 42, "cache_prompt": False,
    }, timeout=timeout)


def _wait_preempted(timeout: float = 30.0) -> bool:
    """True once some slot is parked: its cells are in host RAM and it wants them back. False once the server has gone
    `timeout` seconds without progress and without parking: a slow host only takes longer."""
    last, t_last = None, time.time()
    while True:
        slots = server.make_request("GET", "/slots").body
        if any(s["is_preempted"] for s in slots):
            return True
        cur = _server_progress()
        if cur != last:
            last, t_last = cur, time.time()
        elif time.time() - t_last > timeout:
            return False
        time.sleep(0.005)


def _prompt_of(n_tokens: int, text: str) -> list:
    """A prompt of exactly n_tokens tokens, as ids: no BOS is added to one of those."""
    base = server.make_request("POST", "/tokenize", data={"content": text}).body["tokens"]
    assert base
    return (base * (n_tokens // len(base) + 1))[:n_tokens]


def _assert_completed(results, n_predict: int):
    for res in results:
        assert res.status_code == 200, res.body
        assert res.body["timings"]["predicted_n"] == n_predict


_PARK_MARKERS = ("preempted:", "preempted as a last resort", "preempted on request")


def _assert_nothing_parked(text: str):
    assert not any(m in text for m in _PARK_MARKERS), "nothing could be parked here"


def _assert_recovered(text: str, parked: str = "preempted:"):
    """Nothing was ended for want of cells: a slot was parked and came back."""
    assert "Context size has been exceeded" not in text
    assert parked in text
    assert "resumed after" in text


def _metrics() -> dict:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    return {
        name[len("llamacpp:"):]: float(value)
        for name, value in (line.split(" ", 1) for line in res.body.splitlines() if line.startswith("llamacpp:"))
    }


def test_forced_parks_do_not_change_the_output():
    _start(n_ctx=512)
    reference = _complete(64)
    assert reference.status_code == 200
    server.stop()

    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    _start()
    preempted = _complete(64)
    assert preempted.status_code == 200
    assert preempted.body["timings"]["predicted_n"] == 64
    assert preempted.body["content"] == reference.body["content"]
    assert preempted.body["tokens"] == reference.body["tokens"]

    text = _log()
    assert text.count("preempted on request") >= 6
    assert text.count("resumed after") >= 6
    # parks are synchronous: the cells are released only once the copy is in host RAM, never while a copy is in flight
    assert "park issued in" not in text and "restore issued in" not in text
    assert server.make_request("GET", "/props").body["preempt"]["async"] is False


def test_cancelling_a_parked_request_frees_its_memory_and_the_reused_slot_starts_clean():
    """P0: a request cancelled while parked returns its host RAM and its cells, and a later request on the same slot id
    cannot pick up the parked state of the cancelled one."""
    _serve_with_training_context(16384)
    _start(n_ctx=8192, cache_ram=0)
    prompt_x = _prompt_of(40, "Once upon a time there was")
    prompt_y = _prompt_of(4000, "The quick brown fox")
    reference_y = _complete(32, prompt_y, id_slot=1)
    assert reference_y.status_code == 200

    with ThreadPoolExecutor(1) as pool:
        x = pool.submit(_complete, 7000, prompt_x, 0)
        _await(lambda: _n_decoded(_slot_view(0)) >= 3000, "the first request decoding", alive=lambda: not x.done(), poll=0.002)
        # 40 + 7000 beside 4000 + 1000 do not fit 8192 cells: the newer request is parked, and dropped while it waits;
        # a parked stream pings every second here, which is when the server sees the client gone
        url = f"http://{server.server_host}:{server.server_port}/completion"
        parked = False
        with requests.post(url, json={"prompt": prompt_y, "id_slot": 1, "n_predict": 1000, "ignore_eos": True,
                                      "temperature": 0.0, "seed": 42, "stream": True, "sse_ping_interval": 1},
                           stream=True, timeout=60) as r:
            for line in r.iter_lines(decode_unicode=True):
                if line and line.startswith(": preempted"):
                    parked = True
                    break
        assert parked, "the newer request was not parked"
        _await(lambda: not _slot_view(1)["is_processing"], "the cancelled slot coming back", poll=0.01)
        x = x.result()
    assert x.status_code == 200 and x.body["timings"]["predicted_n"] == 7000
    assert "released while parked" in _log(), "the request was not cancelled while parked"

    assert _slot_view(1)["is_preempted"] is False
    metrics = _metrics()
    assert metrics["preempt_ram_bytes"] == 0, "a cancelled parked request kept its host RAM"
    assert metrics["requests_preempted"] == 0

    # its cells came back: one request can take the whole pool without parking anybody
    res = _complete(3, _prompt_of(8100, "whole pool"), id_slot=0)
    assert res.status_code == 200, res.body
    assert res.body["preempt"]["parks"] == 0
    assert "Context size has been exceeded" not in _log()

    # the same slot id gets the next request's own output
    res = _complete(32, prompt_y, id_slot=1)
    assert res.status_code == 200
    assert res.body["tokens"] == reference_y.body["tokens"]
    assert res.body["preempt"]["parks"] == 0


@pytest.mark.parametrize("park", ["swap", "recompute"])
def test_a_stream_through_parks_has_no_lost_or_repeated_text(park):
    """P0: the resumed stream carries every token once: swap restores the cells, recompute replays the committed tokens
    with emission off."""
    _start(n_ctx=512)
    reference = _complete(64, _PROMPT_A)
    assert reference.status_code == 200
    server.stop()

    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    if park == "recompute":
        os.environ["LLAMA_SERVER_PREEMPT_FAIL_SAVE"] = "1"
    _start(n_ctx=512)
    pieces, tokens = [], []
    final = None
    for data in server.make_stream_request("POST", "/completion", data={
        "n_predict": 64, "prompt": _PROMPT_A, "ignore_eos": True, "return_tokens": True, "temperature": 0.0, "seed": 42,
        "stream": True,
    }):
        pieces.append(data.get("content", ""))
        tokens.extend(data.get("tokens", []))
        if data.get("stop"):
            final = data
    assert final is not None
    assert "".join(pieces) == reference.body["content"]
    assert tokens == reference.body["tokens"]
    assert final["preempt"]["parks"] >= 6
    assert final["preempt"]["recomputes"] == (1 if park == "recompute" else 0)


@pytest.mark.parametrize("park", ["swap", "recompute"])
def test_an_mtp_draft_and_its_target_park_and_resume_together(park):
    """P0: parks fall between steps, after the verify has committed target and draft; target and draft states go back
    together, so a forced park every few tokens leaves the output and the drafts unchanged."""
    path = os.environ.get("LLAMA_SERVER_TEST_MTP_MODEL")
    if not path:
        pytest.skip("set LLAMA_SERVER_TEST_MTP_MODEL to a gguf carrying an MTP head")  # ty: ignore[too-many-positional-arguments]
    server.model_file = path
    server.model_hf_repo = server.model_hf_file = None
    server.spec_type = "draft-mtp"
    _start(n_ctx=1024, n_gpu_layer=0)
    reference = _complete(64, "Once upon a time")
    assert reference.status_code == 200, reference.body
    server.stop()

    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "5"
    if park == "recompute":
        os.environ["LLAMA_SERVER_PREEMPT_FAIL_SAVE"] = "1"
    _start(n_ctx=1024, n_gpu_layer=0)
    res = _complete(64, "Once upon a time")
    assert res.status_code == 200, res.body
    assert res.body["preempt"]["parks"] >= 4
    if park == "swap":
        assert res.body["tokens"] == reference.body["tokens"]
        assert res.body["timings"]["draft_n_accepted"] == reference.body["timings"]["draft_n_accepted"]
    else:
        # a re-prefill is not byte-exact with MTP in general, but every token is emitted once and the run completes
        assert res.body["timings"]["predicted_n"] == 64
        assert res.body["preempt"]["recomputes"] == 1


@pytest.mark.parametrize("park", ["swap", "recompute"])
def test_a_decode_that_runs_out_of_cells_mid_batch_resumes_from_what_was_committed(park):
    """P0: a real out-of-cells decode in the middle of a batch of several ubatches. llama_decode() reports it before any
    ubatch runs (nothing of the batch is committed); the last resort rewinds every resident to what its memory holds
    (seq_pos_max), parks, and the outputs equal a run on a pool that never filled."""
    n_predict = 460
    _start(n_ctx=2048, n_batch=512, n_ubatch=64)
    reference = _complete_together(n_predict, (500, 200))
    assert reference.status_code == 200, reference.body
    server.stop()

    os.environ["LLAMA_SERVER_PREEMPT_PLANNER"] = "off"
    if park == "recompute":
        os.environ["LLAMA_SERVER_PREEMPT_FAIL_SAVE"] = "1"
    _start(n_ctx=1024, n_batch=512, n_ubatch=64)
    response = _complete_together(n_predict, (500, 200))
    assert response.status_code == 200, response.body
    text = _log()
    _assert_recovered(text, "preempted as a last resort")
    assert "last resort: batch given up" in text
    for got, want in zip(response.body, reference.body):
        assert got["tokens"] == want["tokens"]
        assert got["content"] == want["content"]
    if park == "recompute":
        assert sum(b["preempt"]["recomputes"] for b in response.body) >= 1


def test_every_park_frees_the_cells_it_was_chosen_for():
    """P0: a victim is chosen by the cells only it holds (llama_memory_n_cells_used reclaimable), and the park is checked
    against the pool: the server logs the cells the pool actually lost, never fewer than the victim was charged."""
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    _start(n_ctx=512)
    res = _complete_all(48)
    _assert_completed(res, 48)
    text = _log()
    freed = [int(m) for m in re.findall(r"park freed (\d+) of (?:\d+) cells", text)]
    assert freed, "no park reported what it freed"
    assert all(n > 0 for n in freed)
    assert "park freed fewer cells than it was chosen for" not in text


@pytest.mark.parametrize("park", ["swap", "recompute"])
def test_a_park_keeps_the_sampler_grammar_penalties_and_stop_state(park):
    """P0: a resume, recompute included, re-samples nothing: the RNG, the penalty window, the grammar and the stop-string
    matcher carry on where they were, so a probabilistic constrained stream equals the one never parked."""
    data = {
        "n_predict": 80, "prompt": _PROMPT_A, "return_tokens": True,
        "temperature": 0.9, "top_k": 20, "seed": 1234, "repeat_penalty": 1.3, "repeat_last_n": 32,
        "presence_penalty": 0.4, "frequency_penalty": 0.2, "grammar": "root ::= [a-z ,.]+",
    }
    _start(n_ctx=512)
    reference = server.make_request("POST", "/completion", data=data)
    assert reference.status_code == 200, reference.body
    words = reference.body["content"].split(" ")
    assert len(words) > 8, reference.body["content"]
    # a stop string found well after the first parks, so the matcher's partial state crosses one
    stop = " " + words[len(words) // 2] + " " + words[len(words) // 2 + 1]
    with_stop = dict(data, stop=[stop], stream=True)
    ref_stream = "".join(d.get("content", "") for d in server.make_stream_request("POST", "/completion", data=with_stop))
    server.stop()

    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "5"
    if park == "recompute":
        os.environ["LLAMA_SERVER_PREEMPT_FAIL_SAVE"] = "2"
    _start(n_ctx=512)
    got = server.make_request("POST", "/completion", data=data)
    assert got.status_code == 200, got.body
    assert got.body["tokens"] == reference.body["tokens"]
    assert got.body["content"] == reference.body["content"]
    assert got.body["preempt"]["parks"] >= 10
    if park == "recompute":
        assert got.body["preempt"]["recomputes"] == 1
    pieces, final = [], None
    for d in server.make_stream_request("POST", "/completion", data=with_stop):
        pieces.append(d.get("content", ""))
        if d.get("stop"):
            final = d
    assert "".join(pieces) == ref_stream
    assert final is not None and final.get("stopping_word") == stop
    assert final["preempt"]["parks"] >= 1


@pytest.mark.parametrize("knob", ["planner", "last-resort", "last-resort-unlimited"])
def test_two_generations_that_do_not_fit_together_both_finish(knob):
    if knob.startswith("last-resort"):
        os.environ["LLAMA_SERVER_PREEMPT_PLANNER"] = "off"
    if knob == "last-resort-unlimited":
        os.environ["LLAMA_ARG_PREEMPT_RAM"] = "-1"
    n_ctx = 1024
    _start(n_ctx=n_ctx)

    # one request with both prompts: queued at once, so they overlap whatever the client's speed; 500 + 200 + 2 * 460 > 1024
    n_predict = 460
    response = _complete_together(n_predict, (500, 200))
    assert response.status_code == 200, response.body

    text = _log()
    _assert_recovered(text, "preempted as a last resort" if knob.startswith("last-resort") else "preempted:")
    for body in response.body:
        assert body["timings"]["predicted_n"] == n_predict
        assert body["truncated"] is False
        assert len(body["tokens"]) == n_predict

    if knob.startswith("last-resort"):
        assert "preempted:" not in text, "the planner was off, nothing may be parked ahead of the decode"
        assert "last resort: batch given up" in text
    if knob == "planner":
        metrics = _metrics()
        assert metrics["n_preempt_total"] >= 1
        assert metrics["n_resume_total"] == metrics["n_preempt_total"]
        assert metrics["requests_preempted"] == 0
        assert metrics["preempt_ram_bytes"] == 0


@pytest.mark.parametrize("knob", ["ram-0", "family"])
def test_a_request_that_cannot_be_helped_gets_the_context_error_and_the_server_lives(knob):
    if knob == "ram-0":
        os.environ["LLAMA_ARG_PREEMPT_RAM"] = "0"
        # upstream's pause and recompute would help this pair, turn it off to get the error path
        server.no_kv_unified_preempt = True
    else:
        os.environ["LLAMA_SERVER_PREEMPT_PLANNER"] = "off"
    _start(n_ctx=256)

    if knob == "ram-0":
        assert _complete_together(110, (120, 60)).status_code != 200
    else:
        res = server.make_request("POST", "/completion", data={
            "n_predict": 160, "n_cmpl": 2, "prompt": _PROMPT_A,
            "ignore_eos": True, "temperature": 0.0, "seed": 42,
        })
        assert res.status_code == 500
        assert "Context size has been exceeded" in res.body["error"]["message"]

    text = _log()
    assert "Context size has been exceeded" in text
    _assert_nothing_parked(text)
    assert "GGML_ASSERT" not in text
    after = _complete(8)
    assert after.status_code == 200
    assert after.body["timings"]["predicted_n"] == 8


@pytest.mark.parametrize("kv_unified_preempt", [True, False])
def test_a_server_that_never_asked_for_parking_behaves_as_upstream(kv_unified_preempt):
    """--preempt-ram defaults to 0, so a unified-cache server started without it parks nothing: a full cache is left to
    upstream's --kv-unified-preempt (pause and recompute, on by default), or fails the requests with --no-kv-unified-preempt."""
    os.environ.pop("LLAMA_ARG_PREEMPT_RAM", None)
    server.no_kv_unified_preempt = not kv_unified_preempt
    _start(n_ctx=256)

    text = _log()
    assert "preemption:" not in text, "a server that did not ask for parking announced it"

    response = _complete_together(110, (120, 60))

    text = _log()
    if kv_unified_preempt:
        assert response.status_code == 200, response.body
        assert "Context size has been exceeded" not in text
        assert "recomputed" in text and "resuming the request" in text
    else:
        assert response.status_code != 200
        assert "Context size has been exceeded" in text
    _assert_nothing_parked(text)
    assert "last resort" not in text, "the retry ladder consulted the planner"
    assert "GGML_ASSERT" not in text

    metrics = _metrics()
    assert metrics["n_preempt_total"] == 0
    assert metrics["preempt_ram_bytes"] == 0
    assert (metrics["kv_preemptions_total"] >= 1) == kv_unified_preempt

    after = _complete(8)
    assert after.status_code == 200
    assert after.body["timings"]["predicted_n"] == 8


@pytest.mark.parametrize("planner", ["on", "off"])
def test_a_late_prompt_and_a_generating_slot_both_finish(planner):
    if planner == "off":
        os.environ["LLAMA_SERVER_PREEMPT_PLANNER"] = "off"
    # a long leader: the follower is sent once the leader is seen processing, and a short one could finish before the follower arrives
    _start(n_ctx=2048)

    n_b = 1500
    n_predict_a = 1900
    n_predict_b = 500
    assert 8 + n_predict_a + n_b + n_predict_b > 2048
    results = _complete_overlapping((n_predict_a, n_predict_b), (8, n_b))

    text = _log()
    assert "Context size has been exceeded" not in text
    assert ("preempted as a last resort" if planner == "off" else "preempted:") in text
    for res, n_predict in zip(results, (n_predict_a, n_predict_b)):
        assert res.status_code == 200, res.body
        assert res.body["timings"]["predicted_n"] == n_predict
    assert results[1].body["timings"]["prompt_n"] == n_b


def test_a_prompt_parked_before_its_first_token_is_issued_whole():
    _start(n_ctx=256, n_batch=256)

    n_prompt = 240
    n_predict = 4
    together = _complete_all(n_predict, [_prompt_of(n_prompt, _PROMPT_A), _prompt_of(n_prompt, _PROMPT_B)])

    assert "cannot fit the pool" not in _log()
    _assert_completed(together, n_predict)
    for res in together:
        assert res.body["timings"]["prompt_n"] == n_prompt, "the prompt was not issued once and whole"


def test_a_resident_cycling_through_context_shifts_is_rotated_out_for_a_parked_head():
    _start(n_slots=3, n_ctx=384, enable_ctx_shift=True)

    n_predict = 9000
    _assert_completed(_complete_all(n_predict, (_PROMPT_A, _PROMPT_B, _PROMPT_C), timeout=1800), n_predict)

    text = _log()
    _assert_recovered(text, "rotated out after")
    assert "slot context shift" in text


@pytest.mark.parametrize("policy", ["fcfs"])
def test_a_parked_head_that_needs_the_whole_pool_is_rotated_in(policy):
    os.environ["LLAMA_ARG_PREEMPT_POLICY"] = policy
    _start(n_ctx=512, n_batch=512, cache_ram=0, enable_ctx_shift=True, n_predict=-1)
    head = _prompt_of(506, _PROMPT_B)
    alone = _raw_completion(1, head, 1, timeout=60)
    assert alone.status_code == 200, alone.body

    stop = threading.Event()

    def lead():
        with requests.post(server.make_url("/completion"), json={
            "n_predict": -1, "prompt": _prompt_of(320, _PROMPT_A), "id_slot": 0, "cache_prompt": False,
            "ignore_eos": True, "temperature": 0.0, "seed": 42, "stream": True,
        }, stream=True, timeout=120) as res:
            for _ in res.iter_lines():
                if stop.is_set():
                    break

    leader = threading.Thread(target=lead, daemon=True)
    leader.start()
    try:
        _await(lambda: _n_decoded(_slot_view(0)) > 40, "the leader decoding 40 tokens", alive=leader.is_alive, poll=0.005)
        res = _raw_completion(1, head, 1, timeout=600)
    finally:
        stop.set()
        leader.join(30)
    assert res.status_code == 200, res.body
    assert res.body["timings"]["predicted_n"] == 1
    text = _log()
    assert "Context size has been exceeded" not in text
    assert "rotated out after" in text


def test_a_park_whose_host_allocation_fails_is_parked_by_recompute():
    os.environ["LLAMA_SERVER_PREEMPT_FAIL_SAVE"] = "1"
    _start(n_ctx=1024, n_slots=2)

    leader = _prompt_of(500, _PROMPT_A)
    other = _prompt_of(200, _PROMPT_B)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(_complete, 460, leader, 0)
        _wait_processing([0], alive=lambda: not first.done())
        second = _complete(400, other, 1)
    results = [first.result(), second]
    _require_overlap(0, "the request on slot 1 beside the one on slot 0")

    text = _log()
    assert "could not take the host memory" in text, "the injected allocation failure never fired"
    assert "tokens to re-prefill" in text, "the failed save did not fall back to recompute"
    assert "Context size has been exceeded" not in text
    for res, n_predict in zip(results, (460, 400)):
        assert res.status_code == 200, res.body
        assert res.body["timings"]["predicted_n"] == n_predict


@pytest.mark.parametrize("policy", ["fcfs"])
def test_a_resident_that_cannot_be_swapped_out_is_rotated_by_recompute(policy):
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    os.environ["LLAMA_ARG_PREEMPT_POLICY"] = policy
    _start(n_ctx=2048, n_slots=2, n_batch=2048, enable_ctx_shift=True)

    def unending_request():
        return server.make_request("POST", "/completion", data={
            "n_predict": 100000, "prompt": _PROMPT_A, "n_keep": 1, "n_discard": 64,
            "ignore_eos": True, "temperature": 0.0, "seed": 42,
        }, timeout=600)

    unending = []

    def run_unending():
        try:
            unending.append(unending_request())
        except requests.exceptions.RequestException:
            pass

    t = threading.Thread(target=run_unending)
    t.start()

    try:
        _await(lambda: "slot context shift" in open(server.log_path, errors="replace").read(),
               "the resident reaching the end of the pool", alive=t.is_alive, poll=0.05)

        waiting = server.make_request("POST", "/completion", data={
            "n_predict": 8, "prompt": _prompt_of(1800, _PROMPT_C),
            "ignore_eos": True, "temperature": 0.0, "seed": 42,
        }, timeout=300)

        assert waiting.status_code == 200, waiting.body
        assert waiting.body["timings"]["predicted_n"] == 8, "the second request never made progress"
        assert not unending, "the first request ended before the second made progress"
    finally:
        server.stop()
        t.join(60)

    text = _log()
    assert "slot context shift" in text
    assert re.search(r"rotated out after .* cells dropped", text), "the rotation did not fall back to recompute"
    assert "Context size has been exceeded" not in text


def test_a_started_slot_is_counted_by_the_cells_it_holds_not_by_the_prompt_it_keeps():
    _start(n_ctx=1024, n_slots=3)

    # tokenized before anything runs, so no request waits on /tokenize inside the overlap window
    ids = _prompt_of(500, _PROMPT_C)
    long_prompts = [_prompt_of(200, _PROMPT_A), _prompt_of(200, _PROMPT_B)]

    with ThreadPoolExecutor(4) as pool:
        first = pool.submit(_complete, 460, ids, 0)
        _wait_processing([0], alive=lambda: not first.done())
        follower = pool.submit(_complete, 8, ids[:8], 0)
        long_ones = [pool.submit(_complete, 400, long_prompts[0], 1),
                     pool.submit(_complete, 400, long_prompts[1], 2)]
    results = [first.result(), follower.result(), long_ones[0].result(), long_ones[1].result()]

    text = _log()
    # a park is counted in its request's response, which a poll of /slots can miss between two reads
    assert any(r.body.get("preempt", {}).get("parks", 0) > 0 for r in results if r.status_code == 200), \
        "the pool never came under pressure, so no slot was waiting for the cells slot 0 keeps"
    # no "trimmed to the" requirement: when the batch builder reaches the started slot before the planner needs its cells, the
    # stale cells are gone without a trim, which is correct; a slot counted by the prompt it kept fails the completions below
    assert "resume failed" not in text
    assert "Context size has been exceeded" not in text
    for res, n_predict in zip(results, (460, 8, 400, 400)):
        assert res.status_code == 200, res.body
        assert res.body["timings"]["predicted_n"] == n_predict


def test_a_recurrent_model_is_served_without_preemption():
    server.model_file = os.environ.get("LLAMA_SERVER_TEST_RECURRENT_MODEL")
    if server.model_file:
        server.model_hf_repo = server.model_hf_file = None
    else:
        server.model_hf_repo = "Felladrin/gguf-mamba-130m-hf"
        server.model_hf_file = "mamba-130m-hf.Q2_K.gguf"
        server.offline = False
    server.n_ctx = 1024
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    server.start(timeout_seconds=300)

    # Not "Once upon a time": on CUDA this Q2_K model decodes bytes the content parser refuses, also on master.
    results = _complete_all(64, ["The quick brown fox", "Hello world"])
    _assert_completed(results, 64)

    text = _log()
    assert "preemption: off, the recurrent cache holds one state per sequence" in text
    _assert_nothing_parked(text)
    assert "Context size has been exceeded" not in text


def _stream_completion(n_predict: int, prompt: str | list[int]) -> tuple[list[str], dict]:
    """One streaming completion: its SSE comment lines and the last response object."""
    url = f"http://{server.server_host}:{server.server_port}/completion"
    res = requests.post(url, json={
        "prompt": prompt, "n_predict": n_predict, "ignore_eos": True,
        "temperature": 0.0, "seed": 42, "stream": True,
    }, stream=True, timeout=600)
    assert res.status_code == 200, res.text
    comments, datas = [], []
    for raw in res.iter_lines():
        line = raw.decode("utf-8")
        if line.startswith(":"):
            comments.append(line)
        elif line.startswith("data: ") and line[6:] != "[DONE]":
            datas.append(json.loads(line[6:]))
    return comments, datas[-1]


@pytest.mark.parametrize("planner", ["on", "off"])
def test_a_budget_that_holds_no_sequence_parks_by_dropping_the_cells(planner):
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    if planner == "off":
        os.environ["LLAMA_SERVER_PREEMPT_PLANNER"] = "off"
    # Two generations that overflow the pool together, each longer than the ~1500 tokens the 1 MiB budget holds when they do.
    # With 4000 each in 6144 cells they overflow unless the second starts ~1900 tokens after the first (2000 in 3840 allowed
    # only ~180, which a slow client exceeded), and the shorter one then holds over 2100 tokens, so the park drops its cells.
    # A longer training context lets one slot take 4000 tokens.
    # One batch for the re-prefill: this prompt in 32-token batches hangs the CUDA build with graphs on, also on master.
    _serve_with_training_context(8192)
    _start(n_ctx=6144, n_batch=4096)

    n_predict = 4000
    if planner == "on":
        results = parallel_function_calls([(_stream_completion, (n_predict, p)) for p in (_PROMPT_A, _PROMPT_B)])
        for comments, final in results:
            assert "error" not in final, final
            assert final["tokens_predicted"] == n_predict
        comments = [c for cs, _ in results for c in cs]
        assert ": preempted" in comments and ": resumed" in comments, comments
    else:
        # one request with both prompts: queued at once, whatever the client's speed
        res = _complete_together(n_predict, (8, 8))
        assert res.status_code == 200, res.body
        assert [r["tokens_predicted"] for r in res.body] == [n_predict, n_predict], res.body

    text = _log()
    assert "Context size has been exceeded" not in text
    assert "tokens to re-prefill" in text, "no park fell back to recompute"
    if planner == "off":
        assert "preempted as a last resort by dropping its cells" in text


_IMG_URL = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/11_truck.png"


def test_a_media_chunk_is_reserved_whole_before_it_is_decoded():
    os.environ["LLAMA_MEDIA_MARKER"] = "<__media__>"
    server.model_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    server.model_hf_file = None
    server.model_alias = "tinygemma3"
    _start(n_ctx=400, n_batch=64, n_ubatch=64)

    image = base64.b64encode(requests.get(_IMG_URL, timeout=60).content).decode()
    prompt = {"prompt_string": "<__media__>\nWhat is in this image?", "multimodal_data": [image]}
    results = parallel_function_calls([
        (server.make_request, ("POST", "/completion", {
            "prompt": prompt, "n_predict": 4, "temperature": 0.0, "seed": 42,
        })) for _ in range(2)
    ])

    text = _log()
    assert "failed to process mtmd chunk" not in text
    assert "preempted:" in text, "nothing was parked to make room for a chunk"
    for res in results:
        assert res.status_code == 200, res.body
        assert res.body["timings"]["prompt_n"] > 64, "the chunk fits one batch, so it never spans several decodes"


def test_an_mtp_draft_stays_inside_the_reservation_it_was_priced_for():
    path = os.environ.get("LLAMA_SERVER_TEST_MTP_MODEL")
    if not path:
        pytest.skip("set LLAMA_SERVER_TEST_MTP_MODEL to a gguf carrying an MTP head")  # ty: ignore[too-many-positional-arguments]
    server.model_file = path
    server.model_hf_repo = server.model_hf_file = None
    server.spec_type = "draft-mtp"
    os.environ["LLAMA_ARG_SPEC_DRAFT_P_MIN"] = "0.0"
    os.environ["LLAMA_ARG_LOG_VERBOSITY"] = "5"
    _start(n_ctx=2048, n_slots=2, n_batch=2048, n_gpu_layer=99, spec_draft_n_max=128, spec_draft_n_min=1)

    n_prompt = 2045
    res = server.make_request("POST", "/completion", data={
        "prompt": _prompt_of(n_prompt, _PROMPT_C), "n_predict": 2, "ignore_eos": True,
        "temperature": 0.0, "seed": 42, "cache_prompt": False,
    }, timeout=600)

    assert res.status_code == 200, res.body
    assert res.body["timings"]["prompt_n"] == n_prompt
    assert res.body["tokens_predicted"] == 2

    text = _log()
    assert "truncating draft to" not in text, "the draft was scheduled past the tokens the planner reserved"
    assert "llama_decode[" not in text
    assert "Context size has been exceeded" not in text


def test_a_hybrid_model_parks_synchronously():
    path = os.environ.get("LLAMA_SERVER_TEST_HYBRID_MODEL")
    if not path:
        pytest.skip("set LLAMA_SERVER_TEST_HYBRID_MODEL to a hybrid attention/recurrent gguf")  # ty: ignore[too-many-positional-arguments]
    server.model_file = path
    server.model_hf_repo = server.model_hf_file = None
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    _start(n_ctx=1024, n_gpu_layer=99)

    res = _complete(24, "Once upon a time")
    assert res.status_code == 200, res.body
    assert res.body["timings"]["predicted_n"] == 24

    text = _log()
    _assert_recovered(text, "preempted on request")


def _usable_model(src: str) -> str:
    """A copy the server loads with several slots: the generated files carry pooling and decoder keys with their "not set" values, and the server
    refuses the first and takes one slot for the second, so these keys get a name nobody reads."""
    data = bytearray(open(src, "rb").read())
    for key in (b".pooling_type", b".decoder_start_token_id", b".decoder_block_count"):
        i = data.find(key)
        if i > 0:
            data[i:i + len(key)] = key[:-1] + b"X"
    fd, path = tempfile.mkstemp(suffix=".gguf")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    _scratch.append(path)
    return path


def _generated_model(arch: str, name: str) -> str:
    """A model made by test-llama-archs beside the server binary; LLAMA_SERVER_TEST_GENERATED_MODELS names a directory that already holds it."""
    have = os.environ.get("LLAMA_SERVER_TEST_GENERATED_MODELS")
    if have:
        return _usable_model(os.path.join(have, f"{name}.gguf"))
    gen = os.path.join(os.path.dirname(os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")),
                       "test-llama-archs.exe" if os.name == "nt" else "test-llama-archs")
    if not os.path.exists(gen):
        pytest.skip("build test-llama-archs, or set LLAMA_SERVER_TEST_GENERATED_MODELS to a directory of its models")  # ty: ignore[too-many-positional-arguments]
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([gen, "-a", f"^{arch}$", "-s", "2981215097", "-o", out], check=True, capture_output=True, timeout=300)
        return _usable_model(os.path.join(out, f"{name}.gguf"))


@pytest.mark.parametrize("arch,name,shared", [("deepseek4", "deepseek4-moe", False), ("llama", "llama-dense", True)])
def test_only_a_cache_whose_sequences_share_cells_is_parked(arch, name, shared):
    server.model_file = _generated_model(arch, name)
    server.model_hf_repo = server.model_hf_file = None
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    if not shared:
        # [TAG_PREEMPT_DSV4_POOL] the per-sequence DeepSeek V4 layout this case is about; the row-pool layout parks (next test)
        os.environ["LLAMA_DSV4_UNIFIED_KV"] = "0"
    _start(n_ctx=256, n_batch=128, n_ubatch=64, fa="on", n_gpu_layer=0)
    assert server.make_request("GET", "/props").body["preempt"]["enabled"] is shared

    results = parallel_function_calls([(_raw_completion, (80, [1] * 140)) for _ in range(2)])
    _assert_completed(results, 80)
    parks = [(res.body.get("preempt") or {}).get("parks", 0) for res in results]

    text = _log()
    assert "Context size has been exceeded" not in text
    if shared:
        assert sum(parks) >= 1, parks
        _assert_recovered(text)
    else:
        assert parks == [0, 0], parks
        _assert_nothing_parked(text)


# [TAG_PREEMPT_DSV4_POOL] DeepSeek V4 / V4.1 with --kv-unified and several slots share one row pool (LLAMA_DSV4_UNIFIED_KV, on by
# default). Two requests that each fit the context but not together must both finish: the server parks one on the pool.
# LLAMA_DSV4_PREEMPT_POOL=0 is the kill switch: the cache reports no shared pool and nothing is parked, as before. A tree
# without the row pools reports no shared pool either, so this test skips there.
@pytest.mark.parametrize("arch,name,switch", [
    ("deepseek4", "deepseek4-moe", None),
    ("deepseek41", "deepseek41-moe", None),
    ("deepseek41", "deepseek41-moe", "0"),
])
def test_dsv4_row_pool_is_parked(arch, name, switch):
    server.model_file = _generated_model(arch, name)
    server.model_hf_repo = server.model_hf_file = None
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    if switch is not None:
        os.environ["LLAMA_DSV4_PREEMPT_POOL"] = switch
    _start(n_ctx=256, n_batch=128, n_ubatch=64, fa="on", n_gpu_layer=0)
    enabled = server.make_request("GET", "/props").body["preempt"]["enabled"]
    if switch == "0":
        assert enabled is False
        assert "preemption: off, this cache keeps its own cells per sequence" in _startup_log()
        return
    if not enabled and "(unified, shared by all sequences)" not in _startup_log():
        pytest.skip("this tree has no unified DeepSeek V4 row pools")  # ty: ignore[too-many-positional-arguments]
    assert enabled is True

    results = parallel_function_calls([(_raw_completion, (80, [1] * 140)) for _ in range(2)])
    _assert_completed(results, 80)
    parks = [(res.body.get("preempt") or {}).get("parks", 0) for res in results]

    text = _log()
    assert "Context size has been exceeded" not in text
    assert sum(parks) >= 1, parks
    _assert_recovered(text)



def _shift_completion(n_predict: int):
    """A completion whose context shifts, on a token prompt so its length is exact."""
    return server.make_request("POST", "/completion", data={
        "prompt": [1] + list(range(10, 70)), "n_predict": n_predict, "n_keep": 16, "n_discard": 64,
        "ignore_eos": True, "return_tokens": True, "cache_prompt": False, "temperature": 0.0, "seed": 42,
    })


def test_a_park_right_after_a_context_shift_does_not_change_the_output():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "0"
    _start(n_ctx=256, n_batch=32, n_ubatch=32, enable_ctx_shift=True, cache_ram=0)

    n_predict = 320
    reference = _shift_completion(n_predict)
    assert reference.status_code == 200, reference.body
    assert reference.body["timings"]["predicted_n"] == n_predict
    n_prompt = reference.body["timings"]["prompt_n"]
    server.stop()

    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "8192"
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = str(256 - n_prompt)
    _start()

    parked = _shift_completion(n_predict)
    assert parked.status_code == 200, parked.body
    assert parked.body["timings"]["predicted_n"] == n_predict

    text = _log()
    assert "slot context shift" in text
    _assert_recovered(text, "preempted on request")
    first_diff = next((i for i, (a, b) in enumerate(zip(reference.body["tokens"], parked.body["tokens"])) if a != b), None)
    assert first_diff is None, f"the parked run diverged at token {first_diff}"


def test_a_sibling_prompt_with_an_invalid_token_is_refused_before_anything_streams():
    _start(n_ctx=256, n_slots=2, n_batch=256)

    res = server.make_request("POST", "/completion", data={
        "prompt": [[1] * 240, [1] * 240, [9999999]], "n_predict": 4, "temperature": 0.0, "seed": 42,
    })
    assert res.status_code == 400, res.body
    assert "invalid tokens" in str(res.body)

    text = _log()
    _assert_nothing_parked(text)


def test_a_recompute_park_bounds_its_draft_by_the_tokens_it_comes_back_with():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "1"
    server.spec_type = "ngram-mod"
    _start(n_ctx=2048, n_slots=2, n_batch=2048, n_ubatch=512, spec_ngram_mod_n_max=128, spec_ngram_mod_n_min=1)

    prompt = [1] + list(range(10, 110)) * 19 + list(range(10, 109))
    assert len(prompt) == 2000
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 24, "ignore_eos": True, "temperature": 0.0, "seed": 42, "cache_prompt": False,
    })
    assert res.status_code == 200, res.body
    assert res.body["tokens_predicted"] == 24

    text = _log()
    assert "tokens to re-prefill" in text
    assert "cannot fit the pool" not in text
    assert "Context size has been exceeded" not in text


def test_a_ram_park_does_not_restart_a_probabilistic_draft():
    """A park that keeps the state in host RAM resumes the slot as it was, draft sampler included: the sampled output is that of a run never parked."""
    os.environ["LLAMA_ARG_SPEC_DRAFT_SAMPLING"] = "probabilistic"
    os.environ["LLAMA_ARG_SPEC_DRAFT_P_MIN"] = "0.0"

    def run(park_every):
        if park_every:
            os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = str(park_every)
        else:
            os.environ.pop("LLAMA_SERVER_PREEMPT_EVERY", None)
        server.spec_type = "draft-simple"
        server.model_draft_hf_repo = server.model_hf_repo
        _start(n_ctx=512, spec_draft_n_max=4, spec_draft_n_min=1)
        res = server.make_request("POST", "/completion", data={
            "prompt": "Once upon a time", "n_predict": 48, "ignore_eos": True,
            "temperature": 0.8, "seed": 123, "cache_prompt": False, "return_tokens": True,
        })
        server.stop()
        assert res.status_code == 200, res.body
        return res.body

    plain = run(0)
    parked = run(8)
    assert parked["preempt"]["parks"] > 0 and parked["preempt"]["recomputes"] == 0, parked["preempt"]
    assert parked["tokens"] == plain["tokens"]


def test_a_recompute_park_is_reported_to_the_client_and_to_metrics():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    _start(n_ctx=2048, n_batch=2048)

    n_predict = 24
    prompt = _prompt_of(1950, _PROMPT_C)
    comments, final = _stream_completion(n_predict, prompt)

    assert "error" not in final, final
    assert final["tokens_predicted"] == n_predict
    assert final["preempt"]["parks"] >= 2, final["preempt"]
    assert final["preempt"]["recomputes"] == final["preempt"]["parks"], final["preempt"]

    resumed = [i for i, c in enumerate(comments) if c.startswith(": resumed")]
    assert len(resumed) == final["preempt"]["recomputes"], comments
    for i in resumed:
        assert comments[i + 1].startswith(": recomputed"), comments

    metrics = _metrics()
    assert metrics["preempt_recompute_total"] == final["preempt"]["recomputes"]
    assert metrics["preempt_recompute_total"] == metrics["n_preempt_total"]

    plain = server.make_request("POST", "/completion", data={
        "n_predict": 4, "prompt": _PROMPT_B, "temperature": 0.0, "seed": 42,
    })
    assert plain.status_code == 200, plain.body
    assert plain.body["preempt"] == {"parks": 0, "recomputes": 0}


def test_a_recompute_restore_does_not_count_its_replay_as_prompt():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    _start(n_ctx=2048, n_batch=2048)

    n_prompt = 1950
    n_predict = 24
    assert _complete(n_predict, _prompt_of(n_prompt, _PROMPT_A)).status_code == 200
    res = _complete(n_predict, _prompt_of(n_prompt, _PROMPT_C))

    assert res.status_code == 200, res.body
    assert res.body["preempt"]["recomputes"] >= 1, res.body["preempt"]

    timings = res.body["timings"]
    assert timings["cache_n"] == 0, timings
    assert timings["prompt_n"] == n_prompt, timings
    assert timings["predicted_n"] == n_predict, timings


def test_slots_reports_the_recomputes_of_the_current_task():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    _start(n_ctx=2048, n_batch=2048)

    done = []
    prompt = _prompt_of(1950, _PROMPT_C)
    t = threading.Thread(target=lambda: done.append(_complete(64, prompt)))
    t.start()

    seen = 0
    try:
        while seen == 0 and t.is_alive():
            res = server.make_request("GET", "/slots")
            assert res.status_code == 200
            for slot in res.body:
                assert slot["n_recompute"] <= slot["n_preempt"]
                seen = max(seen, slot["n_recompute"])
            time.sleep(0.02)
    finally:
        t.join(1800)

    assert seen > 0, "no slot ever reported a recompute park"
    assert done and done[0].status_code == 200, done
    assert done[0].body["preempt"]["recomputes"] >= seen


def test_a_swap_park_is_not_reported_as_a_recompute():
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    _start(n_ctx=512)

    comments, final = _stream_completion(24, _PROMPT_A)

    assert final["preempt"]["parks"] >= 1, final["preempt"]
    assert final["preempt"]["recomputes"] == 0, final["preempt"]
    assert ": resumed" in comments and not any(c.startswith(": recomputed") for c in comments), comments
    assert _metrics()["preempt_recompute_total"] == 0


def _stream_responses(n_predict: int, prompt: str) -> dict:
    """One streaming /v1/responses request: the data of its final event (response.incomplete when max_output_tokens ends it)."""
    url = f"http://{server.server_host}:{server.server_port}/v1/responses"
    res = requests.post(url, json={
        "model": "test", "input": prompt, "max_output_tokens": n_predict,
        "temperature": 0.0, "stream": True,
    }, stream=True, timeout=600)
    assert res.status_code == 200, res.text
    completed = None
    for raw in res.iter_lines():
        line = raw.decode("utf-8")
        if line.startswith("data: "):
            data = json.loads(line[6:])
            if data.get("type") in ("response.completed", "response.incomplete"):
                completed = data
    assert completed is not None, "the stream never reached response.completed or response.incomplete"
    return completed


def test_a_streamed_response_carries_the_preempt_record_where_a_plain_one_does():
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    _start(n_ctx=512)

    completed = _stream_responses(24, _PROMPT_A)

    assert completed["response"]["preempt"]["parks"] >= 1, completed["response"]
    assert completed["response"]["preempt"]["recomputes"] == 0, completed["response"]

    plain = server.make_request("POST", "/v1/responses", data={
        "model": "test", "input": _PROMPT_B, "max_output_tokens": 4, "temperature": 0.0,
    })
    assert plain.status_code == 200, plain.body
    assert sorted(plain.body["preempt"]) == sorted(completed["response"]["preempt"]) == ["parks", "recomputes"]


def test_two_image_chats_that_outgrow_the_parking_budget_both_finish():
    os.environ["LLAMA_MEDIA_MARKER"] = "<__media__>"
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    server.model_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    server.model_hf_file = None
    server.model_alias = "tinygemma3"
    _start(n_ctx=1024, n_slots=2, n_batch=64, n_ubatch=64)

    image = base64.b64encode(requests.get(_IMG_URL, timeout=60).content).decode()
    prompt = {"prompt_string": "<__media__>\nWhat is in this image?", "multimodal_data": [image]}
    n_predict = 700
    results = parallel_function_calls([
        (server.make_request, ("POST", "/completion", {
            "prompt": prompt, "n_predict": n_predict, "ignore_eos": True, "temperature": 0.0, "seed": 42,
        })) for _ in range(2)
    ])

    text = _log()
    assert "Context size has been exceeded" not in text
    assert "failed to process mtmd chunk" not in text
    assert "tokens to re-prefill" in text, "no park fell back to recompute"
    for res in results:
        assert res.status_code == 200, res.body
        assert res.body["tokens_predicted"] == n_predict


def test_a_park_during_the_prefill_does_not_count_the_restarted_prompt_twice():
    os.environ["LLAMA_SERVER_PREEMPT_FAIL_SAVE"] = "1"
    # 64-token chunks: the follower's first chunk fits beside the resident long before its 1500 tokens do, so it is parked mid-prefill
    # over a window of ~1000 resident steps rather than the few that separate one 256-token chunk fitting from two
    _start(n_ctx=2048, n_batch=64)

    n_prompt = 1500
    n_predict = 8
    follower_prompt = _prompt_of(n_prompt, _PROMPT_B)  # tokenized before the resident starts, not inside the window

    resident = []
    t = threading.Thread(target=lambda: resident.append(_complete(1900, _PROMPT_A)), daemon=True)
    t.start()

    _await(lambda: any(s.get("n_prompt_tokens", 0) >= 1000 for s in server.make_request("GET", "/slots").body),
           "the resident growing into the pool", alive=t.is_alive, poll=0.005)

    comments, final = _stream_completion(n_predict, follower_prompt)
    t.join(120)

    assert resident and resident[0].status_code == 200, resident
    assert "error" not in final, final
    assert comments and comments[0] == ": preempted", comments

    parks = [(int(cells), int(again)) for cells, again in re.findall(
        r"preempted: (\d+) cells dropped .*? (\d+) tokens to re-prefill", _log())]
    assert any(0 < cells < again for cells, again in parks), parks

    timings = final["timings"]
    assert timings["prompt_n"] == n_prompt, timings
    assert timings["cache_n"] == 0, timings
    assert timings["predicted_n"] == n_predict, timings


def _slot_view(slot_id: int) -> dict:
    return next(s for s in server.make_request("GET", "/slots").body if s["id"] == slot_id)


def _n_decoded(slot: dict) -> int:
    return slot.get("next_token", [{}])[0].get("n_decoded", 0) if slot.get("is_processing") else 0


def _raw_completion(n_predict: int, prompt, id_slot: int = -1, timeout: float = DEFAULT_REQUEST_TIMEOUT):
    return server.make_request("POST", "/completion", data={
        "n_predict": n_predict, "prompt": prompt, "id_slot": id_slot, "cache_prompt": False,
        "ignore_eos": True, "temperature": 0.0, "seed": 42,
    }, timeout=timeout)


def _serve_with_training_context(n_ctx_train: int):
    """Serve a copy of the model that claims a longer training context, which caps the slot context: a generation that outlasts the 2 s a parked head waits needs more than 2048 tokens."""
    _start(n_ctx=256)
    path = server.make_request("GET", "/props").body["model_path"]
    server.stop()
    with open(path, "rb") as f:
        data = bytearray(f.read())
    key = b"llama.context_length"
    at = data.find(key) + len(key)
    assert at > len(key) and struct.unpack_from("<I", data, at)[0] == 4, "not a uint32 llama.context_length"
    struct.pack_into("<I", data, at + 4, n_ctx_train)
    fd, out = tempfile.mkstemp(suffix=".gguf")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    _scratch.append(out)
    server.model_file = out
    server.model_hf_repo = server.model_hf_file = None


def test_a_started_prompt_keeps_the_chunks_cache_reuse_shifts_in():
    """Trimming a started slot to its common prefix ahead of the batch builder must not discard what --cache-reuse would shift back in."""
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    _start(n_ctx=512, n_batch=64, n_ubatch=32, cache_ram=0)

    def run(prompt, id_slot, n_cache_reuse=0):
        res = server.make_request("POST", "/completion", data={
            "n_predict": 1, "prompt": prompt, "id_slot": id_slot, "cache_prompt": True,
            "n_cache_reuse": n_cache_reuse, "temperature": 0.0, "seed": 42,
        })
        assert res.status_code == 200, res.body
        return res.body["timings"]

    run([1] * 50 + [2] * 50 + [3] * 200, 0)
    run([4] * 180, 1)
    timings = run([1] * 50 + [3] * 200, 0, n_cache_reuse=50)

    assert timings["cache_n"] > 200, f"the reusable chunk was trimmed away: {timings}"


def test_a_parked_head_is_not_overtaken_by_a_stream_of_short_requests():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "48"
    # On CUDA a prompt chunk across position 2048 of this model hangs llama_decode (also on base), so run on CPU; the code under test is host-side.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _serve_with_training_context(8192)
    _start(n_ctx=8192, n_slots=4, n_batch=1024)

    short_prompt = _prompt_of(1700, _PROMPT_B)
    head_prompt = _prompt_of(7200, _PROMPT_A)
    n_short, n_head = 32, 100
    t_stream_max = 240.0

    stop = threading.Event()
    shorts = []
    lock = threading.Lock()

    def stream(id_slot):
        while not stop.is_set():
            res = _raw_completion(n_short, short_prompt, id_slot)
            with lock:
                shorts.append((time.time(), res))

    workers = [threading.Thread(target=stream, args=(i % 3,), daemon=True) for i in range(6)]
    for w in workers:
        w.start()

    try:
        _await(lambda: len(shorts) >= 6, "the short-request stream starting", poll=0.01)
        # overtaken, the head waits until the stream stops: give it a span many short requests long, as slow as the host is
        t_first_short = max((r.body["timings"]["prompt_ms"] + r.body["timings"]["predicted_ms"]) / 1e3 for _, r in list(shorts))
        t_stream_max = max(t_stream_max, 30 * t_first_short)
        t_head = time.time()
        with ThreadPoolExecutor(1) as pool:
            fut = pool.submit(_raw_completion, n_head, head_prompt, 3, t_stream_max + 600)
            while not fut.done() and time.time() - t_head < t_stream_max:
                time.sleep(0.05)
            stopped_early = not fut.done()
            stop.set()
            head = fut.result()
    finally:
        stop.set()
        for w in workers:
            w.join(120)

    assert head.status_code == 200, head.body
    assert head.body["timings"]["predicted_n"] == n_head
    for _, res in shorts:
        assert res.status_code == 200, res.body
        assert res.body["timings"]["predicted_n"] == n_short

    text = _log()
    assert "Context size has been exceeded" not in text
    assert not stopped_early, f"the head was still waiting when the stream was stopped after {t_stream_max} s"
    assert "prompt held:" in text, "no prompt was held back for the head"
    waits = [float(w) for w in re.findall(r"id +3 \| task \d+ \| resumed after ([\d.]+) s", text)]
    assert waits, "the head was never parked and resumed"
    # overtaken by the stream, the head would wait until the stream stopped (t_stream_max); waiting its turn, a few short requests' worth
    t_short = max(
        (res.body["timings"]["prompt_ms"] + res.body["timings"]["predicted_ms"]) / 1e3 for _, res in shorts
    )
    t_bound = max(10.0, 3 * t_short)
    assert max(waits) < t_bound, f"the head waited {waits} s behind requests that came after it (bound {t_bound:.1f} s, a short request took up to {t_short:.1f} s)"


@pytest.mark.slow
@pytest.mark.parametrize("policy", ["fcfs"])
def test_a_long_resident_that_never_shifts_is_rotated_out_for_an_aged_head(policy):
    os.environ["LLAMA_ARG_PREEMPT_POLICY"] = policy
    _serve_with_training_context(16384)
    _start(n_ctx=16384, n_slots=2, n_batch=2048)

    done = {}

    def run(name, n_predict, prompt, id_slot):
        res = _raw_completion(n_predict, prompt, id_slot, timeout=1800)
        done[name] = (time.time(), res)

    a = threading.Thread(target=run, args=("a", 16000, _prompt_of(64, _PROMPT_A), 0))
    t_a = time.time()
    a.start()
    _await(lambda: _n_decoded(_slot_view(0)) >= 2000, "the resident decoding 2000 tokens", alive=a.is_alive, poll=0.01)
    t_per_token = (time.time() - t_a) / 2000
    b = threading.Thread(target=run, args=("b", 8000, _prompt_of(1500, _PROMPT_B), 1))
    b.start()
    a.join(1800)
    b.join(1800)

    for name in ("a", "b"):
        assert done[name][1].status_code == 200, done[name][1].body
    assert done["a"][1].body["timings"]["predicted_n"] == 16000
    assert done["b"][1].body["timings"]["predicted_n"] == 8000

    text = _log()
    assert "Context size has been exceeded" not in text
    assert "slot context shift" not in text
    waits = [float(w) for w in re.findall(r"id +1 \| task \d+ \| resumed after ([\d.]+) s", text)]
    assert waits, "the second request was never parked"
    # waiting for the resident to end would take its remaining 14000 tokens; a rotation takes a small part of that, on any host
    t_bound = max(90.0, 0.5 * 14000 * t_per_token)
    assert max(waits) < t_bound, f"the parked request waited {waits} s behind a resident that ends by itself (bound {t_bound:.0f} s)"


@pytest.mark.parametrize("ram", ["8192", "0", "unset"])
def test_props_reports_the_preemption_setup(ram):
    if ram == "unset":
        os.environ.pop("LLAMA_ARG_PREEMPT_RAM", None)
    else:
        os.environ["LLAMA_ARG_PREEMPT_RAM"] = ram
    _start(n_ctx=256)

    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    preempt = res.body["preempt"]
    assert sorted(preempt) == ["async", "enabled", "granularity", "notices", "policy", "ram_mib", "recompute", "recurrent"]
    assert preempt["recompute"] is True  # the fixture turns it on; the server default is off
    assert preempt["enabled"] is (ram == "8192")
    assert preempt["ram_mib"] == (8192 if ram == "8192" else 0)
    assert preempt["async"] is False
    assert preempt["notices"] == 2
    assert preempt["recurrent"] is False
    assert preempt["granularity"] == 1
    assert preempt["policy"] == "fcfs"


def test_props_reports_preemption_off_without_a_unified_cache():
    _start(n_ctx=256, kv_unified=False)
    preempt = server.make_request("GET", "/props").body["preempt"]
    assert preempt["enabled"] is False
    assert preempt["ram_mib"] == 8192
    assert preempt["async"] is False


def test_a_multi_prompt_oai_completion_counts_the_parks_of_every_prompt():
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    _start()

    body = {"prompt": [_PROMPT_A, _PROMPT_B], "max_tokens": 40, "temperature": 0.0}

    per_prompt = server.make_request("POST", "/completion", data=body)
    assert per_prompt.status_code == 200, per_prompt.body
    counts = [r["preempt"] for r in per_prompt.body]
    assert all(c["parks"] > 0 for c in counts), counts

    merged = server.make_request("POST", "/v1/completions", data=body)
    assert merged.status_code == 200, merged.body
    assert len(merged.body["choices"]) == 2
    assert merged.body["preempt"]["parks"] == sum(c["parks"] for c in counts), (merged.body["preempt"], counts)
    assert merged.body["preempt"]["recomputes"] == sum(c["recomputes"] for c in counts), (merged.body["preempt"], counts)


def _cached(n_predict: int, prompt: list, id_slot: int, timeout: float = DEFAULT_REQUEST_TIMEOUT):
    return server.make_request("POST", "/completion", data={
        "n_predict": n_predict, "prompt": prompt, "id_slot": id_slot, "cache_prompt": True,
        "ignore_eos": True, "temperature": 0.0, "seed": 42,
    }, timeout=timeout)


def test_a_started_slot_replacing_its_prompt_does_not_purge_an_idle_slot():
    _start(n_ctx=256, n_batch=128, n_ubatch=64, cache_ram=0)
    results = [_cached(1, [tok] * 100, slot) for slot, tok in ((0, 11), (1, 12), (0, 13), (1, 12))]
    for res in results:
        assert res.status_code == 200, res.body
    assert results[3].body["timings"]["prompt_n"] == 1, results[3].body["timings"]
    text = _log()
    assert "purging slot" not in text
    _assert_nothing_parked(text)


def test_an_idle_slot_inside_the_margin_keeps_its_cache():
    _start(n_ctx=256, n_batch=128, n_ubatch=64, cache_ram=0)
    first = [11] * 120
    assert _cached(1, first, 0).status_code == 200
    assert _cached(12, [12] * 120, 1).status_code == 200
    res = _cached(1, first, 0)
    assert res.status_code == 200, res.body
    assert res.body["timings"]["prompt_n"] == 1, res.body["timings"]
    assert "purging slot" not in _log()


def test_a_started_slot_that_fits_once_trimmed_parks_nobody():
    _start(n_ctx=1024, n_slots=3, n_batch=512, n_ubatch=512, cache_ram=0)
    old = [100 + i % 50 for i in range(600)]
    idle = [300 + i % 30 for i in range(60)]
    assert _cached(1, old, 0).status_code == 200
    assert _cached(1, idle, 2).status_code == 200
    # both prompts in one request, so they overlap whatever the client's speed: the new one takes the never-used slot 1, the one
    # sharing old[:300] takes slot 0, and before slot 0 is trimmed 600 + 336 + 90 + 60 cells exceed the pool
    response = server.make_request("POST", "/completion", data={
        "prompt": [[200 + i for i in range(90)], old[:300] + [400 + i % 100 for i in range(336)]],
        "n_predict": 4, "cache_prompt": True, "ignore_eos": True, "temperature": 0.0, "seed": 42,
    })
    assert response.status_code == 200, response.body
    assert [body["id_slot"] for body in response.body] == [1, 0], [body["id_slot"] for body in response.body]
    for body in response.body:
        assert body["tokens_predicted"] == 4, body
        assert body["preempt"]["parks"] == 0, body["preempt"]
    rerun = _cached(1, idle, 2)
    assert rerun.body["timings"]["cache_n"] == 59, rerun.body["timings"]
    text = _log()
    assert "purging slot" not in text
    _assert_nothing_parked(text)


def _reparked_mid_reprefill(text: str) -> list:
    """(slot, cells parked, tokens it was re-prefilling) for every park that hit a slot before its re-prefill finished."""
    pending, res = {}, []
    for line in text.splitlines():
        m = re.search(r"id +(\d+) \| task \d+ \| resumed after [\d.]+ s: (\d+) tokens to re-prefill", line)
        if m:
            pending[m.group(1)] = int(m.group(2))
            continue
        m = re.search(r"id +(\d+) \| task \d+ \| (?:preempted|rotated out)[^:]*: (\d+) cells", line)
        if m and m.group(1) in pending:
            need = pending.pop(m.group(1))
            if int(m.group(2)) < need:
                res.append((m.group(1), int(m.group(2)), need))
    return res


def test_a_resumed_re_prefill_keeps_its_room_until_it_is_done():
    os.environ["LLAMA_SERVER_PREEMPT_FAIL_SAVE"] = "2"
    _start(n_ctx=1024, n_slots=4, n_batch=128, n_ubatch=128)
    prompts = [[10 + 20 * i + k % 20 for k in range(40)] for i in range(4)]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda i: server.make_request("POST", "/completion", data={
            "n_predict": 900, "prompt": prompts[i], "id_slot": i, "cache_prompt": False,
            "ignore_eos": True, "temperature": 0.0, "seed": 42}), range(4)))
    _assert_completed(results, 900)
    text = _log()
    assert "tokens to re-prefill on resume" in text, "nothing was parked by dropping its cells"
    assert _reparked_mid_reprefill(text) == []


def _oai_n(prompt: list, n: int, max_tokens: int, timeout: float = DEFAULT_REQUEST_TIMEOUT):
    return server.make_request("POST", "/v1/completions", data={
        "prompt": prompt, "n": n, "max_tokens": max_tokens, "ignore_eos": True,
        "temperature": 0.0, "seed": 42, "cache_prompt": False,
    }, timeout=timeout)


def test_a_single_request_beside_an_n_2_request_is_parked_so_both_finish():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    _start(n_ctx=1024, n_slots=3, n_batch=128, n_ubatch=128)
    with ThreadPoolExecutor(1) as pool:
        single = pool.submit(_cached, 300, [100 + k % 50 for k in range(600)], 0)
        _wait_processing([0], alive=lambda: not single.done())
        family = _oai_n([200 + k % 50 for k in range(200)], 2, 250)
        single = single.result()
    _require_overlap(0, "the n = 2 request beside the single one on slot 0")
    assert single.status_code == 200, single.body
    assert single.body["timings"]["predicted_n"] == 300
    assert family.status_code == 200, family.body
    assert [c["finish_reason"] for c in family.body["choices"]] == ["length", "length"]
    _assert_recovered(_log())


def test_two_n_2_requests_that_do_not_fit_together_end_only_one():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    _start(n_ctx=1024, n_slots=4, n_batch=128, n_ubatch=128)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(_oai_n, [100 + k % 50 for k in range(200)], 2, 250)
        _await(lambda: sum(s["is_processing"] for s in server.make_request("GET", "/slots").body) >= 2,
               "the first family on its two slots", alive=lambda: not first.done(), poll=0.005)
        second = pool.submit(_oai_n, [200 + k % 50 for k in range(200)], 2, 250)
        results = [first.result(), second.result()]
    assert sorted(r.status_code for r in results) == [200, 500], [r.body for r in results]
    ok = next(r for r in results if r.status_code == 200)
    assert [c["finish_reason"] for c in ok.body["choices"]] == ["length", "length"]
    assert "ending it alone" in _log()


@pytest.mark.parametrize("policy", ["fcfs"])
def test_an_n_2_prompt_that_parked_an_older_request_is_not_held_behind_it(policy):
    os.environ["LLAMA_ARG_PREEMPT_POLICY"] = policy
    _start(n_ctx=1024, n_slots=3, n_batch=128, cache_ram=0)
    with ThreadPoolExecutor(1) as pool:
        single = pool.submit(_raw_completion, 300, [100 + k % 50 for k in range(600)], 0, 900)
        _await(lambda: _n_decoded(_slot_view(0)) > 4, "the single request decoding", alive=lambda: not single.done(), poll=0.002)
        family = _oai_n([200 + k % 50 for k in range(800)], 2, 1, timeout=900)
        single = single.result()
    assert single.status_code == 200, single.body
    assert single.body["timings"]["predicted_n"] == 300
    assert family.status_code == 200, family.body
    assert [c["finish_reason"] for c in family.body["choices"]] == ["length", "length"]
    _assert_recovered(_log())


def test_a_started_request_reusing_a_long_prefix_does_not_park_an_older_generating_one():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    _start(n_ctx=1024, n_slots=2, n_batch=128, n_ubatch=128, cache_ram=0)
    earlier = [200 + k % 50 for k in range(600)]
    assert _cached(1, earlier, 1).status_code == 200
    with ThreadPoolExecutor(1) as pool:
        older = pool.submit(_cached, 600, [100 + k % 50 for k in range(40)], 0)
        _await(lambda: _n_decoded(_slot_view(0)) >= 280, "the older request decoding 280 tokens", alive=lambda: not older.done(), poll=0.002)
        newer = _cached(4, earlier + [300 + k % 50 for k in range(300)], 1)
        older = older.result()
    # launched beside an older request holding 320+ cells, the newer one's 904 exceed the pool
    _require_overlap(0, "the newer request on slot 1 beside the older one decoding on slot 0")
    for res, n_predict in ((older, 600), (newer, 4)):
        assert res.status_code == 200, res.body
        assert res.body["timings"]["predicted_n"] == n_predict
    _require_pressure((older.body, newer.body), "the newer request reusing a long prefix beside the older one")
    # the suite also runs under LLAMA_ARG_PREEMPT_POLICY=cost, which may park the older request, the cheaper one, instead
    if server.make_request("GET", "/props").body["preempt"]["policy"] == "fcfs":
        assert older.body["preempt"]["parks"] == 0, "the older generating request was parked for a newer one"
        assert newer.body["preempt"]["parks"] > 0


@pytest.mark.parametrize("policy", ["fcfs"])
def test_the_policy_decides_whether_the_newest_or_the_cheapest_slot_is_parked(policy):
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    os.environ["LLAMA_ARG_PREEMPT_POLICY"] = policy
    _start(n_ctx=1024, n_slots=3, n_batch=128, n_ubatch=128, cache_ram=0)
    assert server.make_request("GET", "/props").body["preempt"]["policy"] == policy
    assert _cached(1, [300 + k % 50 for k in range(150)], 2).status_code == 200
    with ThreadPoolExecutor(1) as pool:
        older = pool.submit(_cached, 600, [100 + k % 50 for k in range(40)], 0)
        _await(lambda: _n_decoded(_slot_view(0)) >= 20, "the older request decoding 20 tokens", alive=lambda: not older.done(), poll=0.005)
        newer = _cached(500, [200 + k % 50 for k in range(300)], 1)
        older = older.result()
    _require_overlap(0, "the newer request on slot 1 beside the older one decoding on slot 0")
    for res, n_predict in ((older, 600), (newer, 500)):
        assert res.status_code == 200, res.body
        assert res.body["timings"]["predicted_n"] == n_predict
    _require_pressure((older.body, newer.body), "the newer request beside the older one")
    if policy == "fcfs":
        assert older.body["preempt"]["parks"] == 0, "the older request was parked for a newer one"
        assert newer.body["preempt"]["parks"] > 0
    text = _log()
    assert 0 <= text.find("purging slot 2") < text.find("preempted:"), "a running slot was parked while an idle one held cells"


def test_fcfs_resumes_parked_requests_in_arrival_order():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    os.environ["LLAMA_ARG_PREEMPT_POLICY"] = "fcfs"
    _start(n_ctx=1024, n_slots=3, n_batch=128, n_ubatch=128)
    assert server.make_request("GET", "/props").body["preempt"]["policy"] == "fcfs"
    # three prompts in one request: queued at once in this order, so they overlap whatever the client's speed; each fits alone
    # (40 + 700 cells), together they need 2220 of 1024
    response = server.make_request("POST", "/completion", data={
        "prompt": [[100 * (i + 1) + k % 50 for k in range(40)] for i in range(3)],
        "n_predict": 700, "cache_prompt": True, "ignore_eos": True, "temperature": 0.0, "seed": 42,
    })
    assert response.status_code == 200, response.body
    results = response.body
    for body in results:
        assert body["timings"]["predicted_n"] == 700, body
    assert results[0]["preempt"]["parks"] == 0, "the oldest request was parked"
    oldest, middle, newest = (body["id_slot"] for body in results)
    text = _log()
    resumed = [int(m) for m in re.findall(r"id +(\d+) \| task \d+ \| resumed after", text)]
    assert resumed, "nothing was parked"
    parked = [int(m) for m in re.findall(r"id +(\d+) \| task \d+ \| preempted:", text)]
    assert oldest not in parked, parked
    assert parked[0] == newest, (parked, newest)
    if middle in parked:
        assert resumed.index(middle) < resumed.index(newest), resumed


def test_fcfs_runs_the_oldest_to_the_end_of_the_window_beside_a_held_prompt(monkeypatch):
    # with LLAMA_SERVER_PASS_PAUSED the short request would pass the parked one instead of being held
    monkeypatch.setenv("LLAMA_SERVER_PASS_PAUSED", "0")
    os.environ["LLAMA_ARG_PREEMPT_POLICY"] = "fcfs"
    # a long window: the tiny model decodes thousands of tokens a second, and the park must last long enough to be seen;
    # not longer, since a loaded CI runner prefills and decodes it hundreds of times slower
    _serve_with_training_context(4096)
    _start(n_ctx=4096, n_slots=3, n_batch=256, n_ubatch=256, cache_ram=0)
    with ThreadPoolExecutor(2) as pool:
        # a livelock never ends, so the bound is the test's verdict; it is generous for a loaded host
        oldest = pool.submit(lambda: server.make_request("POST", "/completion", timeout=600, data={
            "n_predict": 100000, "prompt": [100 + k % 50 for k in range(20)], "id_slot": 0, "cache_prompt": True,
            "ignore_eos": True, "temperature": 0.0, "seed": 42}))
        _await(lambda: _n_decoded(_slot_view(0)) >= 100, "the oldest generating 100 tokens", alive=lambda: not oldest.done())
        # 120 cells and growing beside 4016: it cannot fit, so it is parked and is owed the cells first
        parked = pool.submit(_cached, 16, [200 + k % 50 for k in range(4000)], 1)
        assert _wait_preempted(120), "the second request was never parked, so the case was not reached"
        # held behind the parked one: a running slot, but no candidate, so the oldest is the only one left to pick
        held = _cached(16, [300 + k % 50 for k in range(30)], 2)
        oldest = oldest.result()
        parked = parked.result()
    for res in (oldest, parked, held):
        assert res.status_code == 200, res.body
    assert oldest.body["stop_type"] == "limit", oldest.body
    # a slow host may rotate the oldest out once for the head parked 30 s; the livelock parks it thousands of times
    assert oldest.body["preempt"]["parks"] <= 2, f"the oldest was parked {oldest.body['preempt']['parks']} times"
    assert parked.body["preempt"]["parks"] > 0
    assert "prompt held" in _log(), "no prompt was held behind the parked one, so the case was not reached"


def test_a_started_slot_trimmed_below_its_sliding_window_prefills_again(monkeypatch):
    # the case needs a whole 512-token chunk beside the writing chat
    monkeypatch.delenv("LLAMA_SERVER_PROMPT_GROUP_SHARED", raising=False)
    server.model_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    server.model_hf_file = None
    server.model_alias = "tinygemma3"
    server.override_kvs = ["gemma3.attention.sliding_window=int:32"]
    # Once the busy slot holds 80 cells, its cells, the stale 450 and the follower's first 512-token chunk overflow the 1024-cell pool, so
    # the planner trims the follower's started slot before the batch builder would; the busy slot (40 + 200 cells beside the stale 450)
    # never grows enough to purge the stale cache first. Its tail past the wait is 160 tokens, as before round 15 (170), not the 700 a
    # slow runner (1.6 s a step on the Windows CI runner) spent past the 600 s read timeout, and both requests are bounded below it.
    _start(n_ctx=1024, n_slots=2, n_batch=512, n_ubatch=64, cache_ram=0, n_threads=4)
    stale = [100 + k % 50 for k in range(450)]
    follower = stale[:40] + [400 + k % 50 for k in range(500)]
    assert _cached(1, stale, 1).status_code == 200
    with ThreadPoolExecutor(1) as pool:
        busy = pool.submit(_cached, 200, [300 + k % 50 for k in range(40)], 0, 450.0)
        _await(lambda: _n_decoded(_slot_view(0)) >= 40, "the busy slot filling the pool", alive=lambda: not busy.done())
        # 40 tokens in common, far below the 32 newest cells the window kept of the stale 450
        res = _cached(16, follower, 1, 450.0)
        try:
            busy = busy.result(timeout=480.0)
        except Exception as e:
            pytest.fail(f"the busy 200-token request did not finish ({type(e).__name__}: {e}); see the server log below")  # ty: ignore[invalid-argument-type]
    for r in (res, busy):
        assert r.status_code == 200, r.body
    text = _log()
    assert "trimmed to the" in text, "the started slot was not trimmed, so the case was not reached"
    assert "should not happen" not in text


@pytest.mark.parametrize("policy", ["fcfs"])
def test_a_prompt_dropped_in_its_prefill_waits_until_it_fits_whole(policy):
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    os.environ["LLAMA_ARG_PREEMPT_POLICY"] = policy
    _serve_with_training_context(8192)
    _start(n_ctx=4096, n_slots=2, n_batch=256, n_ubatch=256, cache_ram=0)
    assert server.make_request("GET", "/props").body["preempt"]["policy"] == policy
    with ThreadPoolExecutor(1) as pool:
        older = pool.submit(_cached, 1500, [100 + k % 50 for k in range(1500)], 0)
        _await(lambda: _n_decoded(_slot_view(0)) >= 100, "the older request decoding 100 tokens", alive=lambda: not older.done(), poll=0.005)
        newer = _cached(4, [200 + k % 50 for k in range(2500)], 1)
        older = older.result()
    for res, n_predict in ((older, 1500), (newer, 4)):
        assert res.status_code == 200, res.body
        assert res.body["timings"]["predicted_n"] == n_predict
    parked = older if older.body["preempt"]["parks"] > 0 else newer
    assert parked.body["preempt"]["parks"] == 1, (older.body["preempt"], newer.body["preempt"])


def test_oversubscribed_bounded_chats_are_not_time_sliced():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    _start(n_ctx=2048, n_slots=4, n_batch=256, n_ubatch=256, cache_ram=0)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda i: _cached(800, [50 + 100 * i + k % 50 for k in range(200)], i), range(4)))
    _assert_completed(results, 800)
    text = _log()
    assert "Context size has been exceeded" not in text
    assert "rotated out after" not in text
    parks = [r.body["preempt"]["parks"] for r in results]
    assert 1 <= sum(parks) <= 4, parks
    assert max(parks) == 1, f"a chat was resumed into room the residents still needed and parked again: {parks}"


# The contract the Studio side reads (keep in step with its server-preempt patch): /props.preempt {enabled, ram_mib,
# notices, policy}; it arms only on enabled, ram_mib != 0 and notices >= 2. The server itself reports enabled false
# without --kv-unified, with one slot, with --preempt-ram 0 (the default), on a cache whose sequences do not share cells
# (deepseek4 with LLAMA_DSV4_UNIFIED_KV=0; its row pools do share) and on a pure recurrent model; -1 means no limit. --help names the flags.
_STUDIO_KEYS = {"enabled", "ram_mib", "notices", "policy"}


@pytest.mark.parametrize("case,enabled,ram_mib", [
    ("default", False, 0), ("ram", True, 8192), ("unlimited", True, -1), ("ram-0", False, 0),
    ("one-slot", False, 8192), ("split-cache", False, 8192), ("deepseek4", False, 64), ("deepseek4-pool", True, 64), ("recurrent", False, 8192),
])
def test_studio_contract_props(case, enabled, ram_mib):
    if case == "default":
        os.environ.pop("LLAMA_ARG_PREEMPT_RAM", None)
    elif case in ("unlimited", "ram-0"):
        os.environ["LLAMA_ARG_PREEMPT_RAM"] = "-1" if case == "unlimited" else "0"
    elif case.startswith("deepseek4"):
        os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
        if case == "deepseek4":
            os.environ["LLAMA_DSV4_UNIFIED_KV"] = "0"
        server.model_file = _generated_model("deepseek4", "deepseek4-moe")
        server.model_hf_repo = server.model_hf_file = None
    elif case == "recurrent":
        server.model_hf_repo, server.model_hf_file = "Felladrin/gguf-mamba-130m-hf", "mamba-130m-hf.Q2_K.gguf"
        server.offline = False
    if case == "one-slot":
        server.n_slots = 1
    if case == "split-cache":
        server.kv_unified = False
    _start(n_ctx=256, **({"fa": "on", "n_gpu_layer": 0} if case.startswith("deepseek4") else {}))
    preempt = server.make_request("GET", "/props").body["preempt"]
    assert _STUDIO_KEYS <= set(preempt), preempt
    assert preempt["enabled"] is enabled
    assert preempt["ram_mib"] == ram_mib
    assert preempt["notices"] == 2
    assert preempt["policy"] == "fcfs"
    studio_arms = preempt["enabled"] is True and preempt["ram_mib"] != 0 and preempt["notices"] >= 2
    assert studio_arms is enabled


def test_studio_contract_help():
    path = os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")
    out = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=60)
    text = out.stdout + out.stderr
    assert "--preempt-ram N" in text
    assert "--preempt-policy {fcfs}" in text
    assert "default: 0 - disabled, -1 - no limit" in text
    assert "--preempt-async" not in text


@pytest.mark.parametrize("park", ["swap", "recompute"])
def test_studio_contract_stream_comments(park):
    """The SSE comment lines, raw: ': preempted' / ': resumed' (+ ': recomputed' after a re-prefill), an index suffix
    when the request has more than one prompt, and nothing of it in the data events."""
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    if park == "recompute":
        os.environ["LLAMA_SERVER_PREEMPT_FAIL_SAVE"] = "1"
    _start(n_ctx=512)
    url = f"http://{server.server_host}:{server.server_port}/completion"
    for prompts in ([_PROMPT_A], [_PROMPT_A, _PROMPT_B]):
        comments, contents = [], []
        with requests.post(url, json={"prompt": prompts if len(prompts) > 1 else prompts[0], "n_predict": 32,
                                      "ignore_eos": True, "temperature": 0.0, "stream": True}, stream=True, timeout=120) as r:
            for line in r.iter_lines(decode_unicode=True):
                if line.startswith(":"):
                    comments.append(line)
                elif line.startswith("data: ") and line != "data: [DONE]":
                    contents.append(json.loads(line[6:]).get("content", ""))
        notices = [c for c in comments if c.startswith((": preempted", ": resumed", ": recomputed"))]
        assert notices, comments
        pattern = r": (preempted|resumed|recomputed) [01]$" if len(prompts) > 1 else r": (preempted|resumed|recomputed)$"
        assert all(re.match(pattern, c) for c in notices), notices
        assert sum(c.startswith(": preempted") for c in notices) == sum(c.startswith(": resumed") for c in notices)
        if park == "recompute" and len(prompts) == 1:
            assert any(c.startswith(": recomputed") for c in notices), notices
        assert not any("preempt" in c for c in contents)



# --preempt-recompute (default off): parks are swaps only, so the output is exact; a request the budget could not swap out
# later waits in the queue instead, and nothing is truncated or re-prefilled.
def _stream_notices(n_predict: int, prompts: list) -> tuple:
    url = f"http://{server.server_host}:{server.server_port}/completion"
    comments, finals, errors = [], [], []
    with requests.post(url, json={"prompt": prompts, "n_predict": n_predict, "ignore_eos": True, "temperature": 0.0,
                                  "stream": True, "return_tokens": True, "cache_prompt": False}, stream=True, timeout=600) as r:
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith(":"):
                comments.append(line)
            elif line.startswith("data: ") and line != "data: [DONE]":
                d = json.loads(line[6:])
                if "error" in d:
                    errors.append(d["error"])
                elif d.get("stop"):
                    finals.append(d)
    return comments, finals, errors


@pytest.mark.parametrize("recompute", ["off", "on"])
def test_a_budget_that_holds_no_sequence_with_recompute_off_queues_instead_of_truncating(recompute):
    """1 MiB of --preempt-ram holds ~1500 tokens of this model; two generations of 4000 overflow 6144 cells (as in
    test_a_budget_that_holds_no_sequence_parks_by_dropping_the_cells). Off (the default): no recompute park, the newer
    request waits until the older one is done, both finish whole. On: the existing path, a park drops its cells."""
    if recompute == "off":
        os.environ.pop("LLAMA_ARG_PREEMPT_RECOMPUTE", None)
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "1"
    _serve_with_training_context(8192)
    _start(n_ctx=6144, n_batch=4096)
    assert server.make_request("GET", "/props").body["preempt"]["recompute"] is (recompute == "on")
    n_predict = 4000
    comments, finals, errors = _stream_notices(n_predict, [_PROMPT_A, _PROMPT_B])
    text = _log()
    assert errors == [], errors
    assert len(finals) == 2
    assert all(f["timings"]["predicted_n"] == n_predict for f in finals)
    assert "Context size has been exceeded" not in text
    recomputes = sum((f.get("preempt") or {}).get("recomputes", 0) for f in finals)
    if recompute == "off":
        assert "swap parks only (--preempt-recompute is off)" in text
        assert "request waits:" in text, "the newer request was not queued"
        assert not any(c.startswith(": recomputed") for c in comments), comments
        assert recomputes == 0
        assert "tokens to re-prefill" not in text
    else:
        assert "tokens to re-prefill" in text, "no park fell back to recompute"
        assert any(c.startswith(": recomputed") for c in comments), comments
        assert recomputes >= 1


def test_a_forced_park_the_budget_cannot_swap_with_recompute_off_keeps_the_output_exact():
    """Forced parks that the budget refuses are not turned into recompute parks: the request stays resident and its
    tokens equal a never-parked run."""
    os.environ.pop("LLAMA_ARG_PREEMPT_RECOMPUTE", None)
    _start(n_ctx=512)
    reference = _complete(64, _PROMPT_A)
    server.stop()
    os.environ["LLAMA_SERVER_PREEMPT_EVERY"] = "8"
    os.environ["LLAMA_SERVER_PREEMPT_FAIL_SAVE"] = "1"  # the first swap fails: off, it must not fall back to a recompute
    _start(n_ctx=512)
    res = _complete(64, _PROMPT_A)
    assert res.status_code == 200
    assert res.body["tokens"] == reference.body["tokens"]
    assert res.body["preempt"]["recomputes"] == 0
    assert res.body["preempt"]["parks"] >= 5  # the later swaps still happen


def test_recompute_off_is_the_server_default_and_studio_contract_keys_stay():
    os.environ.pop("LLAMA_ARG_PREEMPT_RECOMPUTE", None)
    _start(n_ctx=256)
    preempt = server.make_request("GET", "/props").body["preempt"]
    assert preempt["recompute"] is False
    assert _STUDIO_KEYS <= set(preempt)
    path = os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")
    out = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=60)
    assert "--preempt-recompute" in out.stdout + out.stderr
