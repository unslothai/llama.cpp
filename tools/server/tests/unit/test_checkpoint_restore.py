# SPDX-License-Identifier: AGPL-3.0-only
# A checkpoint that cannot be restored must not end the server: one chat processes its prompt again, or one request ends with an error.
# LLAMA_SERVER_CKPT_FAIL_EVERY=N makes every Nth restore fail. LLAMA_TEST_SWA_MODEL / LLAMA_TEST_RS_MODEL: small GGUFs with a sliding window /
# recurrent rows (test-llama-archs writes them)
import os
import tempfile
import time

import pytest
from utils import *

_ENV = ("LLAMA_SERVER_CKPT_FAIL_EVERY", "LLAMA_ARG_PREEMPT_RAM", "LLAMA_ARG_OVERRIDE_KV", "LLAMA_SERVER_CKPT_KEEP_RESTORED", "LLAMA_ARG_CTX_CHECKPOINTS")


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
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    for name in _ENV:
        os.environ.pop(name, None)
    os.remove(server.log_path)


def _log() -> str:
    time.sleep(0.2)
    return open(server.log_path, errors="replace").read()


def _model(var: str, arch: str):
    server.model_file = test_model_path(var)
    server.override_kv = f"{arch}.context_length=int:65536"
    if arch == "gemma4":
        server.override_kv += ",gemma4.attention.sliding_window=int:128"


def _complete(prompt: list, n: int, id_slot: int = 0, cache: bool = True):
    return server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "id_slot": id_slot, "temperature": 0.0, "cache_prompt": cache,
                                                           "ignore_eos": True, "return_tokens": True}, timeout=90)


# The next turn of a chat goes back to a checkpoint, as its window or its recurrent state has moved past the common prefix.
@pytest.mark.parametrize("parking", [False, True])
@pytest.mark.parametrize("var,arch", [("LLAMA_TEST_SWA_MODEL", "gemma4"), ("LLAMA_TEST_RS_MODEL", "qwen35")])
def test_chat_reads_its_prompt_again_when_its_checkpoint_does_not_load(var, arch, parking):
    _model(var, arch)
    os.environ["LLAMA_SERVER_CKPT_FAIL_EVERY"] = "1"
    if parking:
        os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    server.start()
    prompt = [10 + (3 * k + k * k) % 100 for k in range(400)]
    res = _complete(prompt, 40)
    assert res.status_code == 200, res.body
    longer = prompt + res.body["tokens"] + [15 + k % 60 for k in range(460)]  # the window moves far past the first prompt
    assert _complete(longer, 20).status_code == 200
    edited = prompt[:380] + [20 + k % 50 for k in range(60)]
    res = _complete(edited, 20)
    assert res.status_code == 200, res.body
    log = _log()
    assert "the whole prompt is processed again" in log or "dropping the cached prompt" in log
    assert res.body["timings"]["prompt_n"] == len(edited)  # nothing of the broken state is used
    fresh = _complete(edited, 20, cache=False)
    assert res.body["tokens"] == fresh.body["tokens"]


# Without partial removal a rejected draft goes back to the state before it. If that fails, only its own request ends.
def test_failed_restore_after_a_rejected_draft_ends_one_request():
    _model("LLAMA_TEST_RS_MODEL", "qwen35")
    os.environ["LLAMA_SERVER_CKPT_FAIL_EVERY"] = "9"
    server.model_draft = test_model_path("LLAMA_TEST_SWA_MODEL")  # another random model, so its drafts are rejected
    server.spec_type = "draft-simple"
    server.spec_draft_n_max = 3
    server.start()
    n_ok, errors = 0, []
    for i in range(8):
        prompt = [10 + (7 * i + 3 * k + k * k) % 100 for k in range(60)]
        res = _complete(prompt, 1 + 2*i, cache=False)
        if res.status_code == 200:
            n_ok += 1
            assert len(res.body["tokens"]) == 1 + 2*i
        else:
            errors.append(res.body["error"]["message"])
    assert errors, "no draft was rejected"
    assert all("after a rejected draft" in e for e in errors), errors
    assert n_ok > 0
    assert server.process.poll() is None
    assert server.make_request("GET", "/health").status_code == 200


# A new chat that shares the start of the last one goes back to the checkpoint there. The memory then equals that checkpoint, so it is not copied again.
# A sliding window goes back to one token before its checkpoint, so it needs a new copy and nothing changes for it.
# It stays in the list: every later chat, edit and regenerated reply finds it, also with room for one or two checkpoints only.
@pytest.mark.parametrize("room", ["32", "2", "1"])
@pytest.mark.parametrize("var,arch,same", [("LLAMA_TEST_SWA_MODEL", "gemma4", False), ("LLAMA_TEST_RS_MODEL", "qwen35", True)])
def test_restored_checkpoint_is_not_copied_again(var, arch, same, room):
    _model(var, arch)
    os.environ["LLAMA_ARG_CTX_CHECKPOINTS"] = room
    start = [10 + (3 * k + k * k) % 100 for k in range(256)]
    chats = [start] + [start + [20 + (7 * i + 5 * k) % 90 for k in range(12 + 8 * i)] for i in range(5)]
    chats += [chats[2], chats[2], chats[4][:-3] + [44, 45, 46]]  # regenerate twice, edit the last message
    texts, cached, copies = {}, {}, {}
    for keep in ("1", "0"):
        os.environ["LLAMA_SERVER_CKPT_KEEP_RESTORED"] = keep
        open(server.log_path, "w").close()
        server.start()
        # long enough for the window to leave the shared start: the window cache of two slots has 512 cells, start + end + 200 tokens still fitted
        res = [_complete(c, 400) for c in chats]
        assert all(r.status_code == 200 for r in res)
        cached[keep] = [r.body["timings"]["cache_n"] for r in res]
        log = _log()
        assert ("kept the restored context checkpoint" in log) == (same and keep == "1")
        assert "restored context checkpoint" in log
        copies[keep] = log.count("created context checkpoint")
        texts[keep] = [r.body["tokens"] for r in res]
        assert [t[:24] for t in texts[keep]] == [_complete(c, 24, cache=False).body["tokens"] for c in chats]
        server.stop()
    assert texts["1"] == texts["0"]
    assert all(a >= b for a, b in zip(cached["1"], cached["0"])), cached  # never reads more again than before
    assert not same or room == "1" or all(n > 0 for n in cached["1"][1:]), cached
    assert copies["1"] < copies["0"] if same else copies["1"] == copies["0"], copies
