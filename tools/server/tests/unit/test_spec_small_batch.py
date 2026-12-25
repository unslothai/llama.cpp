# SPDX-License-Identifier: AGPL-3.0-only
# The drafts of all slots go into one batch. Together they may want more rows than --batch-size has: one n-gram draft is 1 + 64
# rows, so 1 slot is enough with a batch of 32, and 4 slots with 256. The server cuts the drafts, it used to abort with "batch
# must be large enough to hold the sampled and draft tokens". The replies are the ones without a drafter.
import os

import pytest
from utils import *

server: ServerProcess

_PROMPTS = ["Once upon a time there was", "One day a little girl named Lily", "The big dog ran to the park and", "Tom and his mom went to"]


def _complete(prompt: str, n: int):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": False, "ignore_eos": True, "return_tokens": True})
    assert res.status_code == 200, res.body
    return res.body["tokens"], res.body["timings"].get("draft_n", 0)


def _together(prompts: list, n: int):
    replies = parallel_function_calls([(_complete, (p, n)) for p in prompts])
    assert all(r is not None for r in replies), "a request got no reply"
    return replies


# n-gram drafts of 64 tokens
@pytest.mark.parametrize("n_slots,n_batch", [(1, 32), (4, 32), (4, 256), (4, 260)])
def test_ngram_drafts_fit_the_batch(n_slots: int, n_batch: int):
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = n_slots
    server.n_ctx = 512*n_slots
    server.n_predict = 200
    server.n_batch = n_batch
    prompts = _PROMPTS[:n_slots]
    server.start()
    plain = [_complete(p, 200)[0] for p in prompts]
    server.stop()

    server.spec_type = "ngram-mod"
    server.start()
    assert [_complete(p, 200)[0] for p in prompts] == plain
    # the same requests again, together: the n-gram table holds the replies, so every slot drafts as much as it can
    for _ in range(2):
        replies = _together(prompts, 200)
        assert [r[0] for r in replies] == plain
        drafts = [r[1] for r in replies]
        assert sum(drafts) > 0 and (n_batch < 256 or min(drafts) > 0), f"not enough drafts: {drafts}"


# a drafter with a context of its own on a hybrid model, which goes back to a checkpoint after a rejected draft. With 4 to 7 rows
# for 4 slots no slot gets a draft while all of them write (the MTP snapshots need more than 4 rows). See test_spec_family_state.py for the model
@pytest.mark.skipif(not os.environ.get("LLAMA_TEST_MTP_RS_MODEL"), reason="LLAMA_TEST_MTP_RS_MODEL not set")
@pytest.mark.parametrize("spec_type,n_batch", [("draft-mtp", 6), ("draft-mtp", 16), ("ngram-mod", 4), ("ngram-mod", 6), ("ngram-mod", 16)])
def test_hybrid_drafts_fit_the_batch(spec_type: str, n_batch: int):
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ.get("LLAMA_TEST_MTP_RS_MODEL")
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 8192
    server.n_predict = 300
    server.n_batch = n_batch
    prompts = [p + " who" for p in _PROMPTS]
    n = [300, 260, 220, 180]  # the slots end one after the other, so the last ones get more rows
    server.start()
    plain = [_complete(p, k)[0] for p, k in zip(prompts, n)]
    server.stop()

    server.spec_type = spec_type
    if spec_type == "draft-mtp":
        server.spec_draft_n_max = 3
    server.start()
    drafted = 0
    for _ in range(2):
        replies = parallel_function_calls([(_complete, (p, k)) for p, k in zip(prompts, n)])
        assert all(r is not None for r in replies), "a request got no reply"
        assert [r[0] for r in replies] == plain
        drafted += sum(r[1] for r in replies)
    assert drafted > 0
