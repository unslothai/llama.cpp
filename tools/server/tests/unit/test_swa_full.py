# SPDX-License-Identifier: AGPL-3.0-only
import pytest
from utils import *

# --swa-full keeps every cell of a sliding window model, so a chat can be cut back to any position

server = ServerPreset.tinygemma3()
WINDOW = 256


@pytest.fixture(autouse=True)
def create_server(monkeypatch):
    global server
    server = ServerPreset.tinygemma3()
    server.override_kv = f"gemma3.attention.sliding_window=int:{WINDOW}"
    server.n_ctx = 4096
    server.n_ubatch = 64
    server.kv_unified = True
    monkeypatch.setenv("LLAMA_ARG_SWA_FULL", "1")
    yield
    server.stop()


def chat(seed: int, n: int) -> list:
    return [1000 + (i * 7919 + seed * 104729) % 50000 for i in range(n)]


def ask(prompt: list, id_slot: int, cache_prompt: bool = True) -> tuple:
    """(cached tokens, the probabilities of the best tokens for the first token)"""
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": id_slot, "n_predict": 1, "temperature": 0.0, "n_probs": 10, "cache_prompt": cache_prompt,
    })
    assert res.status_code == 200
    return res.body["timings"]["cache_n"], {x["id"]: x["logprob"] for x in res.body["completion_probabilities"][0]["top_logprobs"]}


def check_cut(prompt: list, id_slot: int, n_cut: int):
    n_cached, got = ask(prompt, id_slot)
    assert n_cached >= n_cut - 1
    _, want = ask(prompt, id_slot, cache_prompt=False)
    assert got == pytest.approx(want, abs=0.1)


def test_cut_back_after_another_chat_took_cells():
    server.n_slots = 2
    server.cache_ram = 0
    server.start()
    a, b = chat(1, 600), chat(2, 1000)
    ask(a, 0)
    ask(b, 1)
    # fills the cells that the cut frees, then goes on where the cells of the other chat start
    ask(a[:100] + chat(3, 800), 0)
    check_cut(b[:320] + chat(4, 30), 1, 320)


def test_cut_back_after_the_prompt_cache():
    server.n_slots = 1
    server.start()
    b = chat(2, 1000)
    ask(b, 0)
    ask(chat(5, 50), 0)
    check_cut(b[:760] + chat(4, 30), 0, 760)
