# SPDX-License-Identifier: AGPL-3.0-only
# "checkpoint_gap" of a slot save leaves out context checkpoints that are close behind one that is kept: a smaller file, and going back to an earlier
# message after the restore reads at most that many tokens more.
# LLAMA_TEST_SWA_MODEL / LLAMA_TEST_RS_MODEL: small GGUFs with a sliding window / recurrent rows (test-llama-archs writes them)
import os
import re
import tempfile
import time

import pytest
from utils import *

_MODELS = [("LLAMA_TEST_SWA_MODEL", "gemma4"), ("LLAMA_TEST_RS_MODEL", "qwen35")]


@pytest.fixture(autouse=True)
def create_server(tmp_path):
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
    server.slot_save_path = str(tmp_path)
    os.environ["LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT"] = "0"
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    os.environ.pop("LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT", None)
    os.remove(server.log_path)


def _run(prompt):
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 8, "id_slot": 0, "temperature": 0.0, "cache_prompt": True,
                                                           "ignore_eos": True, "return_tokens": True}, timeout=90)
    assert res.status_code == 200, res.body
    return res.body["tokens"], res.body["timings"]["cache_n"]


def _part(seed: int, n: int) -> list:
    return [10 + (seed * k + k * k + 7 * seed) % 100 for k in range(n)]


def _save(name: str, **fields) -> tuple:
    res = server.make_request("POST", "/slots/0?action=save", data={"filename": name, **fields})
    assert res.status_code == 200, res.body
    size = os.path.getsize(os.path.join(server.slot_save_path, name))
    assert res.body["n_written"] == size
    time.sleep(0.2)
    return size, int(re.findall(r"appended (\d+) context checkpoint", open(server.log_path, errors="replace").read())[-1])


def _go_back(name: str, prompt) -> tuple:
    res = server.make_request("POST", "/slots/0?action=restore", data={"filename": name})
    assert res.status_code == 200, res.body
    assert res.body["n_read"] == os.path.getsize(os.path.join(server.slot_save_path, name))
    return _run(prompt)


@pytest.mark.parametrize("var,arch", _MODELS)
def test_checkpoint_gap(var, arch):
    server.model_file = test_model_path(var)
    server.override_kv = f"{arch}.context_length=int:65536"
    if arch == "gemma4":
        server.override_kv += ",gemma4.attention.sliding_window=int:128"
    server.start()

    chat, ends = [], []
    for i in range(10):
        chat = chat + _part(20 + i, 150 + 40 * (i % 3))
        chat = chat + _run(chat)[0]
        ends.append(len(chat))

    full = _save("full.bin")
    assert _save("zero.bin", checkpoint_gap=0) == full
    gap = 500
    small = _save("small.bin", checkpoint_gap=gap)
    last = _save("last.bin", checkpoint_gap=1000000)
    assert full[1] > small[1] > last[1] >= 2
    assert full[0] > small[0] > last[0]

    # the next message, and every earlier one written again
    lost = []
    for n in reversed([0, *ends]):
        prompt = chat[:n] + _part(77, 60)
        cached = _go_back("full.bin", prompt)[1]
        lost.append(cached - _go_back("small.bin", prompt)[1])
    assert max(lost) <= gap, lost
    assert max(lost) > 0, lost
    assert lost[0] == 0, lost
