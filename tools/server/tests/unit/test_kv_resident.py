# SPDX-License-Identifier: AGPL-3.0-only
# --kv-resident-seqs: with --kv-unified and --preempt-ram, the SWA cache holds the windows of N sequences; more run while their
# windows fit and the others are parked until there is room.
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from utils import *


server = ServerPreset.tinyllama2()

_PROMPTS = [
    "Once upon a time there was a brave knight who",
    "The quick brown fox jumps over the lazy dog and",
    "In a small village by the sea there lived a fisherman who",
    "Far away beyond the mountains a young girl found",
]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 512
    server.temperature = 0.0
    server.seed = 42
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    for name in ("LLAMA_ARG_PREEMPT_RAM", "LLAMA_ARG_KV_RESIDENT_SEQS", "LLAMA_KVU_RESIDENT"):
        os.environ.pop(name, None)
    server.stop()
    if server.log_path and os.path.exists(server.log_path):
        os.remove(server.log_path)


def _complete(prompt: str, n: int = 24) -> str:
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": False})
    assert res.status_code == 200, res.body
    return res.body["content"]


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


@pytest.mark.parametrize("resident", [1, 2])
def test_resident_cap_replies_match_each_prompt_alone(resident):
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "512"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = str(resident)
    server.start()

    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert res.body["preempt"]["enabled"] is True
    assert res.body["preempt"]["resident"] == resident

    alone = [_complete(p) for p in _PROMPTS]
    with ThreadPoolExecutor(max_workers=len(_PROMPTS)) as ex:
        together = list(ex.map(_complete, _PROMPTS))
    assert together == alone
    # this model has no sliding-window layers: the option is accepted and changes nothing
    assert f"--kv-resident-seqs {resident} has no effect here" in _log()


def test_resident_cap_needs_preempt_ram():
    # without --preempt-ram nothing parks the other slots, so the cap is not passed to the context
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "1"
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert "resident" not in res.body["preempt"]
    with ThreadPoolExecutor(max_workers=2) as ex:
        out = list(ex.map(_complete, _PROMPTS[:2]))
    assert all(out)


def test_resident_cap_kill_switch():
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "512"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "1"
    os.environ["LLAMA_KVU_RESIDENT"] = "0"
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert "resident" not in res.body["preempt"]
    assert "--kv-resident-seqs" not in _log()


# A sliding-window model whose SWA cache is sized for one window while 16 users run: the SWA cache runs out of cells, a batch
# fails to find a slot, the server parks and resumes slots by their windows. Set LLAMA_TEST_SWA_MODEL to a small iSWA GGUF
# (e.g. a tiny random gemma-4) to run it.
@pytest.mark.skipif(not os.environ.get("LLAMA_TEST_SWA_MODEL") and os.environ.get("LLAMA_TEST_MODELS_REQUIRED") != "1", reason="LLAMA_TEST_SWA_MODEL not set")
def test_resident_swa_pool_parks_without_errors():
    global server
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = test_model_path("LLAMA_TEST_SWA_MODEL")
    server.n_slots = 16
    server.n_ctx = 4096
    server.n_batch = 2048
    server.n_ubatch = 32
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "512"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "1"
    server.start()

    prompts = [" ".join(f"w{(i * 7 + j) % 50}" for j in range(40 + i)) for i in range(16)]

    def run(p):
        res = server.make_request("POST", "/completion", data={"prompt": p, "n_predict": 64, "temperature": 0.0, "cache_prompt": False})
        return res.status_code, res.body

    for _ in range(3):
        with ThreadPoolExecutor(max_workers=len(prompts)) as ex:
            out = list(ex.map(run, prompts))
        assert all(code == 200 for code, _ in out), [b for code, b in out if code != 200][:2]

    log = _log()
    assert "holds the windows" in log
    assert "inconsistent sequence positions" not in log


# A hybrid model with sliding-window layers (recurrent state beside an iSWA cache, llama_memory_hybrid_iswa) gets its SWA
# cache sized for N windows too, so the server must see that pool as well: the windows gate parks and resumes slots by it.
# LLAMA_KVU_RSROWS=0 keeps the recurrent rows one per slot, so the SWA pool is the one that runs out. Set
# LLAMA_TEST_HYBRID_SWA_MODEL to a small hybrid iSWA GGUF (e.g. a tiny random inkling2) to run it.
@pytest.mark.skipif(not os.environ.get("LLAMA_TEST_HYBRID_SWA_MODEL") and os.environ.get("LLAMA_TEST_MODELS_REQUIRED") != "1", reason="LLAMA_TEST_HYBRID_SWA_MODEL not set")
def test_resident_hybrid_swa_pool_is_seen():
    global server
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = test_model_path("LLAMA_TEST_HYBRID_SWA_MODEL")
    server.n_slots = 16
    server.n_ctx = 4096
    server.n_batch = 2048
    server.n_ubatch = 32
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "512"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "1"
    os.environ["LLAMA_KVU_RSROWS"] = "0"
    try:
        server.start()
    finally:
        os.environ.pop("LLAMA_KVU_RSROWS", None)

    log = _log()
    assert "holds the windows" in log
    assert "has no effect here" not in log

    prompts = [" ".join(f"w{(i * 7 + j) % 50}" for j in range(40 + i)) for i in range(16)]

    def run(p):
        res = server.make_request("POST", "/completion", data={"prompt": p, "n_predict": 48, "temperature": 0.0, "cache_prompt": False})
        return res.status_code, res.body

    for _ in range(2):
        with ThreadPoolExecutor(max_workers=len(prompts)) as ex:
            out = list(ex.map(run, prompts))
        assert all(code == 200 for code, _ in out), [b for code, b in out if code != 200][:2]
        assert all(b["tokens_predicted"] == 48 for _, b in out)

    log = _log()
    assert "inconsistent sequence positions" not in log
