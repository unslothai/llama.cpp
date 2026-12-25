# SPDX-License-Identifier: AGPL-3.0-only
import pytest
from utils import *

server = ServerPreset.stories15m_moe()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.stories15m_moe()
    server.n_ctx = 256
    server.n_slots = 3
    server.kv_unified = True


def test_kv_full_terminates_one_slot():
    global server
    # by default the newest request is paused instead, see test_kv_preempt.py
    server.no_kv_unified_preempt = True
    server.start()
    plan = [("Hello", 150, 100), ("Once", 20, 40), ("The", 20, 40)]  # word, prompt tokens, n_predict
    tasks = []
    for word, n_prompt, n_predict in plan:
        toks = server.make_request("POST", "/tokenize", data={"content": (word + " ") * n_prompt}).body["tokens"][:n_prompt]
        tasks.append((server.make_request, ("POST", "/completion", {
            "prompt": toks,
            "n_predict": n_predict,
            "ignore_eos": True,
            "temperature": 0.0,
            "top_k": 1,
        })))
    results = parallel_function_calls(tasks)
    assert results[0].status_code != 200
    assert "Context size has been exceeded" in results[0].body["error"]["message"]
    for res in results[1:]:
        assert res.status_code == 200, res.body
        assert res.body["tokens_predicted"] == 40
