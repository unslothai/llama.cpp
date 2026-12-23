# SPDX-License-Identifier: AGPL-3.0-only
import pytest
from utils import *

# Several slots drafting into a unified KV cache that runs full: a KV-full decode halves n_batch, and a sub-batch
# that leaves a speculative block outside used to abort every slot ("speculative batch index ...").

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"

def create_server(kind: str, n_slots: int, n_ctx: int) -> ServerProcess:
    if kind == "draft":
        server = ServerPreset.stories15m_moe()
        server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
        server.spec_type = "draft-simple"
        server.spec_draft_n_min = 2
        server.spec_draft_n_max = 6
        server.fa = "off"
    else:
        server = ServerPreset.small_test()
        server.spec_type = "draft-mtp"
        server.spec_draft_n_max = 3
    server.n_slots = n_slots
    server.n_ctx = n_ctx
    server.kv_unified = True
    return server


@pytest.mark.parametrize("kind", ["draft", "mtp"])
@pytest.mark.parametrize("n_slots", [2, 3, 4])
def test_spec_kv_full(kind: str, n_slots: int):
    # the slots together ask for 1.3x the cache, so it fills up while every slot is drafting
    n_ctx = 512
    n_prompt = int(0.7 * n_ctx) // n_slots
    n_predict = int(0.6 * n_ctx) // n_slots
    server = create_server(kind, n_slots, n_ctx)
    server.start()
    try:
        words = ["Hello", "Once", "The", "Tom"]
        prompts = []
        for i in range(n_slots):
            text = (words[i % len(words)] + " ") * n_prompt
            toks = server.make_request("POST", "/tokenize", data={"content": text}).body["tokens"]
            prompts.append(toks[:n_prompt])
        tasks = [(server.make_request, ("POST", "/completion", {
            "prompt": p,
            "n_predict": n_predict,
            "ignore_eos": True,
            "temperature": 0.0,
            "top_k": 1,
        })) for p in prompts]
        results = parallel_function_calls(tasks)
    finally:
        server.stop()
    for res in results:
        if res.status_code != 200:
            msg = res.body["error"]["message"]
            assert "speculative batch index" not in msg, msg
            assert "Context size has been exceeded" in msg, msg
