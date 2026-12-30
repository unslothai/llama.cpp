# SPDX-License-Identifier: AGPL-3.0-only
# A separate draft model with sampled drafts on a hybrid target: a rejected draft restores a checkpoint, and the stream that
# decides about the next draft must go on from where it was (the default). LLAMA_SPEC_REJECT_RNG_CARRY=0 rewinds it, so the
# next draft is tested with the same numbers again. The server logs the restores that found the stream moved.
# Set LLAMA_TEST_MTP_RS_MODEL to a small hybrid GGUF (see test_spec_family_state.py) to run these; it drafts for itself.
import os
import tempfile

import pytest
from utils import *

pytestmark = pytest.mark.skipif(not os.environ.get("LLAMA_TEST_MTP_RS_MODEL"), reason="LLAMA_TEST_MTP_RS_MODEL not set")

server: ServerProcess

_ENV = ("LLAMA_SPEC_REJECT_RNG_CARRY", "LLAMA_ARG_SPEC_DRAFT_SAMPLING")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ.get("LLAMA_TEST_MTP_RS_MODEL")
    server.model_draft = server.model_file
    server.n_slots = 1
    server.n_ctx = 2048
    server.spec_type = "draft-simple"
    server.spec_draft_n_max = 3
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    os.environ["LLAMA_ARG_SPEC_DRAFT_SAMPLING"] = "probabilistic"
    yield
    for name in _ENV:
        os.environ.pop(name, None)
    server.stop()
    if server.log_path and os.path.exists(server.log_path):
        os.remove(server.log_path)


@pytest.mark.parametrize("value,carried", [(None, True), ("1", True), ("0", False)])
def test_rejection_stream_goes_on_after_a_restore(value: str | None, carried: bool):
    os.environ.pop("LLAMA_SPEC_REJECT_RNG_CARRY", None)
    if value is not None:
        os.environ["LLAMA_SPEC_REJECT_RNG_CARRY"] = value
    server.start(timeout_seconds=120)
    n_draft = n_accepted = 0
    for seed in range(4):
        res = server.make_request("POST", "/completion", data={
            "prompt": "Once upon a time", "n_predict": 96, "temperature": 1.0, "seed": seed, "ignore_eos": True, "cache_prompt": False,
        }, timeout=300)
        assert res.status_code == 200, res.body
        n_draft += res.body["timings"]["draft_n"]
        n_accepted += res.body["timings"]["draft_n_accepted"]
    assert 0 < n_accepted < n_draft, "the run needs rejected drafts"
    server.stop()
    with open(server.log_path) as f:
        assert ("rejection stream carried across" in f.read()) == carried
