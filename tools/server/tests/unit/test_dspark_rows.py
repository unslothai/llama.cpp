# SPDX-License-Identifier: AGPL-3.0-only
# The DSpark head reads the context features of the last prompt token before its first draft. The other answers of a request with
# n > 1 get the cells of the first one and read no token themselves, so the row has to come with the cells. Without it they lose the
# first draft, or take a row that an older chat left at the same position.
# LLAMA_TEST_DSPARK_TARGET / LLAMA_TEST_DSPARK_DRAFT: a small target and its DSpark drafter whose drafts are accepted part of the time.
import os

import pytest
from utils import *

pytestmark = pytest.mark.skipif(not (os.environ.get("LLAMA_TEST_DSPARK_TARGET") and os.environ.get("LLAMA_TEST_DSPARK_DRAFT")) and os.environ.get("LLAMA_TEST_MODELS_REQUIRED") != "1", reason="LLAMA_TEST_DSPARK_TARGET / LLAMA_TEST_DSPARK_DRAFT not set")

server: ServerProcess


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = test_model_path("LLAMA_TEST_DSPARK_TARGET")
    server.model_draft = test_model_path("LLAMA_TEST_DSPARK_DRAFT")
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 1024
    server.n_batch = 128
    server.temperature = 0.0
    server.spec_type = "draft-dspark"
    server.spec_draft_n_max = 2
    yield
    server.stop()


def run(prompt, n_cmpl=1, n=3, cache_prompt=False):
    data = {"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": cache_prompt, "ignore_eos": True, "return_tokens": True}
    if n_cmpl > 1:
        data["n_cmpl"] = n_cmpl
    res = server.make_request("POST", "/completion", data=data, timeout=120)
    assert res.status_code == 200, res.body
    body = res.body
    body = body if isinstance(body, list) else body.get("results", [body])
    return [(r["tokens"], r["timings"].get("draft_n", 0), r["timings"].get("draft_n_accepted", 0)) for r in body]


@pytest.mark.parametrize("n", [3, 40])
def test_dspark_answers_of_one_request_draft_alike(n):
    server.start()
    alone = run("List the four seasons in order.", n=n)[0]
    assert alone[1] > 0
    # other chats of about the same length leave rows of their own in every slot
    run("Name the three primary colors.!", n_cmpl=4, n=n)
    answers = run("List the four seasons in order.", n_cmpl=4, n=n)
    assert answers == [alone] * 4
