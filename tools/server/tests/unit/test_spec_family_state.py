# SPDX-License-Identifier: AGPL-3.0-only
# An n_cmpl family copies the parent's cells to each member after the prompt. With MTP speculative decoding the member also
# needs the parent's speculative state: the MTP head pairs the first token of the next batch with the last target row of the
# sequence. Without it a member drafts its first step from a zero or stale row, keeps that pairing in its draft cache, and so
# drafts and accepts other tokens than the parent and than the same prompt alone. The CPU verify is exact, so the tokens agree
# and the draft counts show it, which is what this checks.
# Set LLAMA_TEST_MTP_RS_MODEL to a small hybrid GGUF with an MTP (nextn) block whose drafts are accepted part of the time
# (e.g. a tiny random qwen35 with one nextn layer and a low-rank LM head) to run these.
import os
import tempfile

import pytest
from utils import *

pytestmark = pytest.mark.skipif(not os.environ.get("LLAMA_TEST_MTP_RS_MODEL") and os.environ.get("LLAMA_TEST_MODELS_REQUIRED") != "1", reason="LLAMA_TEST_MTP_RS_MODEL not set")

server: ServerProcess

_PROMPTS = [
    "Once upon a time there was a brave knight who",
    "In a small village by the sea there lived a fisherman who",
]

_ENV = ("LLAMA_ARG_PREEMPT_RAM", "LLAMA_ARG_KV_RESIDENT_SEQS", "LLAMA_SPEC_FAMILY_STATE")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = test_model_path("LLAMA_TEST_MTP_RS_MODEL")
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 4096
    server.temperature = 0.0
    server.seed = 42
    server.spec_type = "draft-mtp"
    server.spec_draft_n_max = 3
    server.override_kv = "qwen35.context_length=int:4096"  # the tiny fixture says 256
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    for name in _ENV:
        os.environ.pop(name, None)
    server.stop()
    if server.log_path and os.path.exists(server.log_path):
        os.remove(server.log_path)


def _request(prompt: str, n_cmpl: int = 1, n: int = 64):
    data = {"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": False, "ignore_eos": True, "return_tokens": True}
    if n_cmpl > 1:
        data["n_cmpl"] = n_cmpl
    res = server.make_request("POST", "/completion", data=data, timeout=120)
    assert res.status_code == 200, res.body
    body = res.body
    return body if isinstance(body, list) else body.get("results", [body])


def _run(r: dict) -> tuple:
    t = r.get("timings", {})
    return r["tokens"], t.get("draft_n"), t.get("draft_n_accepted")


def _start(resident: int | None, **env):
    if resident:
        os.environ["LLAMA_ARG_PREEMPT_RAM"] = "512"
        os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = str(resident)
    for k, v in env.items():
        os.environ[k] = v
    server.start()


# every member of a greedy family drafts, accepts and returns what the same prompt does alone, with or without resident rows
@pytest.mark.parametrize("resident", [None, 2])
def test_spec_family_members_draft_as_the_prompt_alone(resident):
    _start(resident)
    for prompt in _PROMPTS:
        alone = _run(_request(prompt)[0])
        assert alone[1] and alone[2], f"the fixture must draft and accept: {alone[1:]}"
        members = [_run(r) for r in _request(prompt, n_cmpl=2)]
        assert len(members) == 2
        for m in members:
            assert m == alone, f"member {m[1:]} vs alone {alone[1:]}"


# the kill switch brings the old behaviour back: a member drafts its first step without the parent's row
def test_spec_family_kill_switch():
    _start(None, LLAMA_SPEC_FAMILY_STATE="0")
    differs = False
    for prompt in _PROMPTS:
        alone = _run(_request(prompt)[0])
        members = [_run(r) for r in _request(prompt, n_cmpl=2)]
        assert all(m[0] == alone[0] for m in members)  # the CPU verify is exact: same tokens either way
        differs |= any(m[1:] != alone[1:] for m in members)
    assert differs, "with LLAMA_SPEC_FAMILY_STATE=0 a member should draft differently (the fixture does not show the defect)"
