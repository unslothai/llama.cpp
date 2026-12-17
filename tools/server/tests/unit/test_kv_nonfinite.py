# SPDX-License-Identifier: AGPL-3.0-only
import os
import shutil
import sys

import numpy as np
import pytest

from utils import *

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "gguf-py"))
from gguf import GGUFReader  # noqa: E402

# A request whose hidden state turns non-finite (here: a token with a NaN embedding row) writes NaN K/V rows into the
# cache. Those cells stay behind after the request ends, either freed but inside the padded KV window of the next
# ubatch, or still owned by another sequence of a unified cache. Without flash attention the mask is added to KQ
# (NaN + -INF = NaN), so every later request that reads the window decodes from NaN logits.
# The clamp that keeps the rows finite is on by default only where the backend folds it into the cache write (CUDA,
# ROCm, MUSA); LLAMA_KV_FINITE=1 turns it on here too.

MODEL_URL = "https://huggingface.co/ggml-org-dev/stories260K/resolve/main/stories260K.gguf"
POISON_TOKEN = 300

server: ServerProcess


def poisoned_model() -> str:
    os.makedirs("./tmp", exist_ok=True)
    src = download_file(MODEL_URL, "./tmp/stories260K.gguf")
    dst = "./tmp/stories260K-nan-token.gguf"
    if not os.path.exists(dst):
        shutil.copyfile(src, dst + ".part")
        reader = GGUFReader(dst + ".part", "r+")
        embd = next(t for t in reader.tensors if t.name == "token_embd.weight")
        assert embd.tensor_type.name == "F32"
        embd.data[POISON_TOKEN, :] = np.nan
        reader.data.flush()
        del reader
        os.replace(dst + ".part", dst)
    return dst


@pytest.fixture(autouse=True)
def create_server(monkeypatch):
    global server
    if "LLAMA_KV_FINITE" not in os.environ:
        monkeypatch.setenv("LLAMA_KV_FINITE", "1")
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = poisoned_model()
    server.n_ctx = 512
    server.n_predict = 16
    server.temperature = 0.0
    server.ctk = "f16"
    server.ctv = "f16"
    yield
    server.stop()


PROMPT = "Once upon a time"


def complete(prompt, id_slot: int) -> str:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "cache_prompt": False,
        "n_predict": 16,
        "temperature": 0.0,
    })
    assert res.status_code == 200
    return res.body["content"]


@pytest.mark.parametrize("fa,n_slots,kv_unified,slot_poison,slot_clean", [
    ("off", 1, False, 0, 0),  # freed cells of the same sequence
    ("off", 2, True,  0, 1),  # live cells of another sequence in a unified cache
    ("on",  1, False, 0, 0),
    ("on",  2, True,  0, 1),
])
def test_nonfinite_kv_does_not_leak_into_later_requests(fa, n_slots, kv_unified, slot_poison, slot_clean):
    global server
    server.fa = fa
    server.n_slots = n_slots
    server.kv_unified = kv_unified
    server.start()

    expected = complete(PROMPT, slot_clean)
    assert len(expected) > 0

    # the poison token early in a long prompt leaves NaN K/V rows in most of the cells it used
    tokens = server.make_request("POST", "/tokenize", data={"content": PROMPT * 20}).body["tokens"]
    complete([POISON_TOKEN] + tokens, slot_poison)

    assert complete(PROMPT, slot_clean) == expected
