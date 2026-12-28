# SPDX-License-Identifier: AGPL-3.0-only
# A chat that is compacted rewrites what follows its fixed start, so its prompt parts from the cached one at the same place every time. The first time
# that start is evaluated again, a checkpoint is made at its end, and the later prompts go back to it (LLAMA_SERVER_CKPT_FORK_MIN, 0 = off).
# LLAMA_TEST_SWA_MODEL / LLAMA_TEST_RS_MODEL: small GGUFs with a sliding window / recurrent rows (test-llama-archs writes them)
import base64
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests
from utils import *

_ENV = ("LLAMA_SERVER_CKPT_FORK_MIN", "LLAMA_SERVER_CKPT_FORK_RAM_MIB", "LLAMA_ARG_PREEMPT_RAM", "LLAMA_ARG_KV_WINDOW", "LLAMA_SERVER_CKPT_INCALL", "LLAMA_ARG_CTX_CHECKPOINTS", "LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT", "LLAMA_MEDIA_MARKER", "LLAMA_STATE_POOL_MIB")
_UB = 65  # an ubatch and one token: the checkpoint is made at the last end of an ubatch before the place where the prompts part, a sliding window goes back to one before it
_MODELS = [("LLAMA_TEST_SWA_MODEL", "gemma4"), ("LLAMA_TEST_RS_MODEL", "qwen35")]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.n_slots = 1
    server.n_ctx = 8192
    server.n_ubatch = 64
    server.n_batch = 256
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    os.environ["LLAMA_SERVER_CKPT_FORK_RAM_MIB"] = "1024"  # most prompts here are too short to have a checkpoint that could make room, see test_no_more_memory
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    for name in _ENV:
        os.environ.pop(name, None)
    os.remove(server.log_path)


def _start(var: str, arch: str, swa: str = "128", **env):
    server.model_file = test_model_path(var)
    server.override_kv = f"{arch}.context_length=int:65536"
    if arch == "gemma4":
        server.override_kv += f",gemma4.attention.sliding_window=int:{swa}"
    os.environ.update(env)
    server.start()


def _forks() -> int:
    time.sleep(0.2)
    return open(server.log_path, errors="replace").read().count("a checkpoint is made at their end")


def _run(prompt, cache: bool = True, slot: int = 0):
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 12, "id_slot": slot, "temperature": 0.0, "cache_prompt": cache,
                                                           "ignore_eos": True, "return_tokens": True}, timeout=90)
    assert res.status_code == 200, res.body
    return res.body["tokens"], res.body["timings"]["cache_n"]


# The logits of these random weights are almost flat, and their last bits depend on how a prompt was split into batches, with and without the extra
# checkpoint. Where two replies part, the two tokens have to be as good as equal.
def _check(prompt: list, tokens: list, want: list):
    k = next((i for i, (a, b) in enumerate(zip(tokens, want)) if a != b), None)
    if k is not None:
        res = server.make_request("POST", "/completion", data={"prompt": prompt + want[:k], "n_predict": 1, "temperature": 0.0, "cache_prompt": False, "n_probs": 40}, timeout=180)
        prob = {t["id"]: t["logprob"] for t in res.body["completion_probabilities"][0]["top_logprobs"]}
        assert abs(prob[want[k]] - prob[tokens[k]]) < 5e-4, (k, want[k], tokens[k])


def _part(seed: int, n: int) -> list:
    return [10 + (seed * k + k * k + 7 * seed) % 100 for k in range(n)]


def _compacted(i: int, n_start: int, n_rest: int = 900) -> list:
    return _part(3, n_start) + [120 + i] + _part(11 + i, n_rest)  # the token after the start is another one every time


@pytest.mark.parametrize("incall", ["0", "1"])
@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_fixed_start_is_evaluated_again_once(var, arch, on, incall):
    _start(var, arch, LLAMA_SERVER_CKPT_FORK_MIN="512" if on else "0", LLAMA_SERVER_CKPT_INCALL=incall)
    n_start = 700
    got = [_run(_compacted(i, n_start)) for i in range(4)]
    cached = [n for _, n in got]
    assert cached[:2] == [0, 0]
    if on:
        assert all(n_start - _UB <= n <= n_start for n in cached[2:]), cached
        assert _forks() == 1
    else:
        assert cached[2:] == [0, 0]
        assert _forks() == 0
    for i, (tokens, _) in enumerate(got):
        _check(_compacted(i, n_start), tokens, _run(_compacted(i, n_start), cache=False)[0])


# The extra checkpoint cuts the prompt where an ubatch ends anyway: the request that makes it computes the same ubatches as without it.
@pytest.mark.parametrize("n_start", [700, 960, 1100, 1300])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_same_ubatches(var, arch, n_start):
    replies = {}
    for on in (False, True):
        _start(var, arch, LLAMA_SERVER_CKPT_FORK_MIN="512" if on else "0")
        replies[on] = [_run(_compacted(i, n_start)) for i in range(2)]
        assert _forks() == (1 if on else 0)
        if on:
            assert n_start - _UB <= _run(_compacted(2, n_start))[1] <= n_start
        server.stop()
    assert replies[True] == replies[False]


# A chat that only grows, a short shared start and an edit near a checkpoint get no extra checkpoint.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_no_extra_checkpoint_where_little_is_evaluated_again(var, arch):
    _start(var, arch)
    chat = _part(3, 700)
    for i in range(3):
        chat = chat + _run(chat)[0] + _part(20 + i, 300)
    _run(chat[:-2] + _part(5, 40))
    for i in range(3):
        _run(_compacted(i, 400)[1:])
    assert _forks() == 0


# The checkpoint at the end of the fixed start outlives a chat that fills the list, and one whose checkpoints are thinned out behind an older one.
@pytest.mark.parametrize("room,step,first", [("4", "8192", 0), ("32", "256", 300)])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_checkpoint_of_the_start_is_kept(var, arch, room, step, first):
    _start(var, arch, LLAMA_ARG_CTX_CHECKPOINTS=room, LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=step)
    n_start, n_rest = 1100, 150  # the next checkpoints lie closer than the spacing of 256
    if first:
        _run(_part(3, first))
    for i in range(2):
        _run(_compacted(i, n_start, n_rest))
    assert _forks() == 1
    chat = _compacted(1, n_start, n_rest)
    for i in range(12):
        chat = chat + _part(30 + i, 200)
        _run(chat)
    tokens, cached = _run(_compacted(2, n_start, n_rest))
    assert n_start - _UB <= cached <= n_start
    assert _forks() == 1
    _check(_compacted(2, n_start, n_rest), tokens, _run(_compacted(2, n_start, n_rest), cache=False)[0])


# Behind the fixed start, a place a little further back gets no checkpoint, one far back does. It is kept as well as the one at the start.
@pytest.mark.parametrize("n_more,n_forks", [(600, 1), (2100, 2)])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_second_fork(var, arch, n_more, n_forks):
    _start(var, arch, LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="4096")
    longer = _part(3, 1100) + _part(7, n_more)
    _run(_part(3, 300))
    _run(_compacted(0, 1100, 150))
    _run(longer + _part(20, 150))  # parts from the last one at 1100
    chat = longer + [126] + _part(21, 150)  # and this one behind it
    _run(chat)
    assert _forks() == n_forks
    for i in range(6 if n_more > 2000 else 12):
        chat = chat + _part(30 + i, 400)
        _run(chat)
    _, cached = _run(longer + [127] + _part(22, 150))
    n_far = 1100 + n_more if n_forks == 2 else 1100
    assert n_far - _UB <= cached <= n_far
    _, cached = _run(_compacted(2, 1100, 150))
    assert 1100 - _UB <= cached <= 1100
    assert _forks() == n_forks


# Two chats at once, each with a start of its own.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_two_chats_at_once(var, arch):
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 16384
    _start(var, arch)

    def chat(slot: int):
        prompts = [_part(3 + slot, 700) + [120 + i] + _part(11 + i, 900) for i in range(5)]
        return prompts, [_run(p, slot=slot) for p in prompts]

    with ThreadPoolExecutor(2) as pool:
        both = list(pool.map(chat, range(2)))
    for prompts, got in both:
        assert all(700 - _UB <= n <= 700 for _, n in got[2:]), [n for _, n in got]
        for p, (tokens, _) in zip(prompts, got):
            _check(p, tokens, _run(p, cache=False, slot=3)[0])


# Another chat takes the slot, the first one comes back from the prompt cache and goes on, and its next compaction finds the checkpoint of its start.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_chat_comes_back_after_another_one(var, arch):
    server.cache_ram = 512
    _start(var, arch)
    for i in range(2):
        _run(_compacted(i, 700))
    got = []
    for i in range(1, 4):
        _run(_part(50 + i, 1300))
        assert _run(_compacted(i, 700) + _part(60, 100))[1] > 1500
        got.append(_run(_compacted(i + 1, 700)))
    assert all(700 - _UB <= n <= 700 for _, n in got), [n for _, n in got]
    assert _forks() == 1
    for i, (tokens, _) in enumerate(got):
        _check(_compacted(i + 2, 700), tokens, _run(_compacted(i + 2, 700), cache=False)[0])


# Another slot starts and this one is cleared. The chat comes back from the oldest saved prompt with its start, which is from before the checkpoint.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_oldest_saved_prompt_has_no_checkpoint(var, arch):
    server.n_slots, server.kv_unified, server.n_ctx, server.cache_ram = 2, True, 16384, 512
    _start(var, arch)
    for i in range(3):
        _run(_compacted(i, 700))
    for i in range(3, 5):
        _run(_part(50 + i, 1300), slot=1)
        tokens, cached = _run(_compacted(i, 700))
        assert 700 - _UB <= cached <= 700
        _check(_compacted(i, 700), tokens, _run(_compacted(i, 700), cache=False)[0])


# The state of a draft model goes back together with the one of the model.
@pytest.mark.parametrize("var,arch,draft", [("LLAMA_TEST_SWA_MODEL", "gemma4", "LLAMA_TEST_SWA_MODEL"), ("LLAMA_TEST_RS_MODEL", "qwen35", "LLAMA_TEST_SWA_MODEL"),
                                            ("LLAMA_TEST_RS_MODEL", "qwen35", "LLAMA_TEST_RS_MODEL")])
def test_with_a_draft_model(var, arch, draft):
    server.model_draft = test_model_path(draft)
    server.spec_type = "draft-simple"
    server.spec_draft_n_max = 3
    _start(var, arch)
    got = [_run(_compacted(i, 700)) for i in range(4)]
    assert all(700 - _UB <= n <= 700 for _, n in got[2:]), [n for _, n in got]
    for i, (tokens, _) in enumerate(got):
        _check(_compacted(i, 700), tokens, _run(_compacted(i, 700), cache=False)[0])


# A picture in front of the place where the prompts part, and one behind it.
@pytest.mark.parametrize("before", [True, False])
def test_with_a_picture(before):
    global server
    os.environ["LLAMA_MEDIA_MARKER"] = "<__media__>"
    os.environ["LLAMA_SERVER_CKPT_FORK_MIN"] = "128"
    server = ServerPreset.tinygemma3()
    server.n_ctx, server.n_slots, server.n_batch, server.n_ubatch = 8192, 1, 512, 512  # a picture has to fit in one ubatch
    server.override_kv = "gemma3.context_length=int:65536,gemma3.attention.sliding_window=int:32"
    server.temperature, server.debug = 0.0, True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()
    res = requests.get("https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/11_truck.png")
    res.raise_for_status()
    picture = base64.b64encode(res.content).decode()

    def prompt(i: int) -> dict:
        start = " ".join(f"tool {k} reads file {k * 7}" for k in range(40)) + "\n"
        tail = f"{'abcd'[i]} notes: " + " ".join(f"fact {k * (i + 3)}" for k in range(300))
        text = start + "<__media__>\n" + tail if before else start + tail + " <__media__>\n what is it"
        return {"prompt_string": text, "multimodal_data": [picture]}

    got = [_run(prompt(i)) for i in range(4)]
    assert _forks() >= 1
    assert got[2][1] > 128 and got[3][1] > 128, [n for _, n in got]
    for i, (tokens, _) in enumerate(got):
        _check(prompt(i), tokens, _run(prompt(i), cache=False)[0])


def _saved() -> list:
    time.sleep(0.2)
    found = re.findall(r"saved states of all chats: (\d+) bytes, without the checkpoints where prompts part (\d+)", open(server.log_path, errors="replace").read())
    return [(int(a), int(b)) for a, b in found]


def _grow(chat: list, seed: int, n: int, step: int = 400) -> list:
    for i in range(n):
        chat = chat + _part(seed + i, step)
        _run(chat)
    return chat


# A chat that grows and is compacted three times. The saved states never take more than their peak without the extra checkpoints, which is also what a
# server takes that never makes one. A checkpoint in the middle of a chat made the room.
@pytest.mark.parametrize("cache_ram", [0, 2, 512])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_no_more_memory(var, arch, cache_ram):
    cached, peak, replies = {}, {}, {}
    for on in (False, True):
        server.cache_ram = cache_ram
        _start(var, arch, LLAMA_SERVER_CKPT_FORK_MIN="512" if on else "100000000", LLAMA_SERVER_CKPT_FORK_RAM_MIB="0", LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="256")
        cached[on], replies[on] = [], []
        for i in range(4):
            tokens, n = _run(_compacted(i, 1100, 300))
            cached[on].append(n)
            replies[on].append((_compacted(i, 1100, 300), tokens))
            _grow(_compacted(i, 1100, 300), 30 + 10 * i, 6)
        saved = _saved()
        peak[on] = max(a for a, _ in saved)
        assert peak[on] <= max(b for _, b in saved)
        if on:
            assert _forks() == 1
            for (prompt, tokens), (_, want) in zip(replies[True], replies[False]):
                _check(prompt, tokens, want)
        server.stop()
        open(server.log_path, "w").close()
    assert cached[False][1:] == [0, 0, 0]
    assert all(1100 - _UB <= n <= 1100 for n in cached[True][2:]), cached
    assert peak[True] <= peak[False], peak


# The process holds the buffers of freed states for reuse, up to a limit (LLAMA_STATE_POOL_MIB). The extra checkpoint takes the place of such buffers, it
# does not come on top of them.
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="freed states are only kept on Linux")
def test_kept_buffers_make_room():
    server.cache_ram, server.n_ctx = 0, 16384
    _start("LLAMA_TEST_SWA_MODEL", "gemma4", LLAMA_STATE_POOL_MIB="40", LLAMA_SERVER_CKPT_FORK_RAM_MIB="0", LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="256", swa="4096")  # checkpoints of 8 to 10 MiB
    for i in range(4):
        _, cached = _run(_compacted(i, 5000, 300))
        assert i < 2 or cached >= 5000 - _UB
        _grow(_compacted(i, 5000, 300), 30 + 10 * i, 6)
    time.sleep(0.2)
    found = re.findall(r"(\d+) for these checkpoints, (\d+) in kept buffers", open(server.log_path, errors="replace").read())
    found = [(int(a), int(b)) for a, b in found]
    limit = 40 * 1024 * 1024
    assert max(b for a, b in found if a == 0) > limit - 12 * 1024 * 1024  # they fill the limit without the extra one
    assert any(a > 0 for a, _ in found)
    assert all(a + b <= limit for a, b in found if a > 0), [x for x in found if x[0] > 0]


# A chat that is compacted and edited in the middle. What an edit evaluates again without the extra checkpoint, it evaluates with it, plus at most the
# 512 tokens to the checkpoint before one that was given up.
@pytest.mark.parametrize("step", [150, 400, 700])
@pytest.mark.parametrize("cache_ram", [0, 512])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_edit_in_the_middle(var, arch, cache_ram, step):
    read, replies = {}, {}
    for on in (False, True):
        server.cache_ram = cache_ram
        _start(var, arch, LLAMA_SERVER_CKPT_FORK_MIN="512" if on else "100000000", LLAMA_SERVER_CKPT_FORK_RAM_MIB="0", LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="128")
        read[on], replies[on] = [], []
        for i in range(4):
            for n_keep in (0, 2900, 2300, 1700):
                chat = _compacted(i, 1100, 300) if n_keep == 0 else chat[:n_keep] + _part(70 + i, 40)
                while len(chat) < 3500:
                    tokens, cached = _run(chat)
                    read[on].append(len(chat) - cached)
                    replies[on].append((chat, tokens))
                    chat = chat + _part(30 + len(chat) % 50, step)
        if on:
            for (prompt, tokens), (_, want) in zip(replies[True], replies[False]):
                _check(prompt, tokens, want)
        server.stop()
    more = [a - b for a, b in zip(read[True], read[False])]
    assert max(more) <= 513, more
    assert sum(read[True]) <= sum(read[False]), more


# Too short to have a checkpoint to give up: no room, so nothing changes.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_no_room(var, arch):
    server.cache_ram = 0
    _start(var, arch, LLAMA_SERVER_CKPT_FORK_RAM_MIB="0")
    got = [_run(_compacted(i, 700)) for i in range(4)]
    assert _forks() == 0
    assert [n for _, n in got] == [0, 0, 0, 0]
    assert all(a <= b for a, b in _saved())


# A short list keeps what it had: the extra checkpoint does not count, only its bytes do.
@pytest.mark.parametrize("room", ["1", "2", "3", "4", "5"])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_short_list(var, arch, room):
    _start(var, arch, LLAMA_ARG_CTX_CHECKPOINTS=room, LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="256")
    got = []
    for i in range(4):
        got.append(_run(_compacted(i, 1100)))
        chat = _grow(_compacted(i, 1100), 40, 3)
        assert _run(chat + _part(9, 50))[1] > len(chat) - 200  # the next turn
    assert all(n >= 1100 - _UB for _, n in got[2:]), got
    for i, (tokens, _) in enumerate(got):
        _check(_compacted(i, 1100), tokens, _run(_compacted(i, 1100), cache=False)[0])


# More starts than the two that are kept: each chat has one of its own, nothing breaks and the replies are right.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_many_starts(var, arch):
    _start(var, arch, LLAMA_ARG_CTX_CHECKPOINTS="4", LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="256")
    base = _part(3, 5200)
    prompts = [base[:n] + [120 + i % 6] + _part(40 + i, 300) for i, n in enumerate([700, 700, 2900, 2900, 5100, 5100, 700, 2900, 5100])]
    got = [_run(p) for p in prompts]
    for p, (tokens, _) in zip(prompts, got):
        _check(p, tokens, _run(p, cache=False)[0])


# The cells of the middle of the chat are dropped while it writes: its checkpoints are gone, the next compaction starts anew.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_context_shift(var, arch):
    server.enable_ctx_shift = True
    server.n_ctx = 2048
    server.n_predict = 600
    _start(var, arch)
    for i in range(3):
        tokens = _run(_compacted(i, 700))[0]
        res = server.make_request("POST", "/completion", data={"prompt": _compacted(i, 700), "n_predict": 600, "id_slot": 0, "ignore_eos": True}, timeout=90)
        assert res.status_code == 200, res.body
        _check(_compacted(i, 700), tokens, _run(_compacted(i, 700), cache=False)[0])


# Two replies of one compacted prompt, and the chat goes on in the slot of the second one.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_two_replies(var, arch):
    server.n_slots, server.kv_unified, server.n_ctx = 4, True, 16384
    _start(var, arch)
    for i in range(4):
        res = server.make_request("POST", "/completion", data={"prompt": _compacted(i, 700), "n_predict": 12, "n": 2, "temperature": 0.0, "ignore_eos": True, "return_tokens": True}, timeout=90)
        assert res.status_code == 200, res.body
        want = _run(_compacted(i, 700), cache=False, slot=3)[0]
        assert all(r["tokens"] == want for r in (res.body if isinstance(res.body, list) else [res.body]))


# The slot is saved to a file and read into another one.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_slot_file(var, arch, tmp_path):
    server.n_slots, server.n_ctx, server.slot_save_path = 2, 16384, str(tmp_path)
    _start(var, arch)
    for i in range(3):
        _run(_compacted(i, 700))
    for action, slot in (("save", 0), ("restore", 1)):
        res = server.make_request("POST", f"/slots/{slot}?action={action}", data={"filename": "chat.bin"})
        assert res.status_code == 200, res.body
    for i in (3, 4):  # the file does not hold the checkpoint of the start, the other slot does
        tokens, cached = _run(_compacted(i, 700), slot=1)
        assert 700 - _UB <= cached <= 700, i
        _check(_compacted(i, 700), tokens, _run(_compacted(i, 700), cache=False)[0])


# Four chats share a KV cache that holds two: they are paused or parked in host RAM in turn while they are compacted.
@pytest.mark.parametrize("on", ["512", "0"])
@pytest.mark.parametrize("ram", ["0", "512"])
@pytest.mark.parametrize("var,arch", _MODELS)
def test_parked_chats(var, arch, ram, on):
    server.n_slots, server.kv_unified, server.n_ctx = 4, True, 4096
    _start(var, arch, LLAMA_ARG_PREEMPT_RAM=ram, LLAMA_SERVER_CKPT_FORK_MIN=on)

    def ask(prompt: list, cache: bool, slot: int = -1):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 200, "id_slot": slot, "temperature": 0.0, "cache_prompt": cache,
                                                               "ignore_eos": True, "return_tokens": True}, timeout=180)
        assert res.status_code == 200, res.body
        return res.body["tokens"]

    prompts = [[_part(3 + c, 700) + [120 + i] + _part(11 + i, 500) for i in range(3)] for c in range(4)]
    with ThreadPoolExecutor(4) as pool:
        both = list(pool.map(lambda ps: [ask(p, True) for p in ps], prompts))
    for ps, got in zip(prompts, both):
        for p, tokens in zip(ps, got):
            _check(p, tokens, ask(p, False))


# Old tokens in a smaller type (--kv-window): the replies are those of a prompt that is read from the first token.
def test_kv_window():
    server.fa = "on"
    _start("LLAMA_TEST_RS_MODEL", "qwen35", LLAMA_ARG_KV_WINDOW="512", LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="256")
    got = []
    for i in range(4):
        got.append(_run(_compacted(i, 1100))[0])
        _grow(_compacted(i, 1100), 40, 2)
    for i, tokens in enumerate(got):
        _check(_compacted(i, 1100), tokens, _run(_compacted(i, 1100), cache=False)[0])


# A request that was paused and read again keeps the checkpoint of its start when the list is full later.
@pytest.mark.parametrize("var,arch", _MODELS)
def test_checkpoint_is_kept_over_a_pause(var, arch):
    server.n_slots = 2
    server.kv_unified = True
    server.n_ctx = 6144
    _start(var, arch, LLAMA_ARG_CTX_CHECKPOINTS="6", LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="64", LLAMA_ARG_PREEMPT_RAM="0")

    def prompt(slot: int, i: int) -> list:
        return _part(3 + slot, 700) + [120 + i] + _part(11 + i, 900)

    for slot in range(2):
        for i in range(2):
            _run(prompt(slot, i), slot=slot)
    with ThreadPoolExecutor(2) as pool:
        both = list(pool.map(lambda slot: server.make_request("POST", "/completion", data={
            "prompt": prompt(slot, 1), "n_predict": 1700, "id_slot": slot, "temperature": 0.0, "ignore_eos": True}, timeout=180), range(2)))
    assert all(res.status_code == 200 for res in both)
    assert "resuming the request" in open(server.log_path, errors="replace").read()
    for slot in range(2):
        chat = prompt(slot, 1)
        for i in range(5):
            chat = chat + _part(30 + i, 200)
            _run(chat, slot=slot)
        assert 700 - _UB <= _run(prompt(slot, 3), slot=slot)[1] <= 700, slot
