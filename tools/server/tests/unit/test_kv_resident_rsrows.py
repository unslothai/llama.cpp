# SPDX-License-Identifier: AGPL-3.0-only
# pin-kvu-fast-rsrows: with --kv-unified, --preempt-ram and --kv-resident-seqs N, a hybrid (recurrent) model allocates state rows
# for N sequences instead of one per slot; a prompt waits for a free row and parked slots come back when one is free.
# Set LLAMA_TEST_RS_MODEL to a small hybrid GGUF (e.g. a tiny random qwen35) to run these.
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor

import pytest
from utils import *

pytestmark = pytest.mark.skipif(not os.environ.get("LLAMA_TEST_RS_MODEL"), reason="LLAMA_TEST_RS_MODEL not set")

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
    server.model_file = os.environ.get("LLAMA_TEST_RS_MODEL")
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 1024
    server.temperature = 0.0
    server.seed = 42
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
