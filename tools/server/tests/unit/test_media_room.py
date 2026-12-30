# SPDX-License-Identifier: AGPL-3.0-only
# A picture that is read in several batches while idle chats fill the shared cache: the reply is the one of an empty server. The text model has
# a sliding window and reads the picture causally, so once a part of the picture was read, the window has lost the text before it.
# The projector is a llava-style one with random weights: 576 rows for a picture.
import base64
import os
import sys

import numpy as np
import pytest

from utils import *

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "gguf-py"))
from gguf import GGUFReader, GGUFWriter  # noqa: E402

TEXT_URL = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/tinygemma3-Q8_0.gguf"
MARKER = "<__media__>"
N_ROWS = 576

server: ServerProcess


def mmproj(n_text: int) -> str:
    path = f"./tmp/mmproj-mlp-{n_text}.gguf"
    if os.path.exists(path):
        return path
    rng = np.random.default_rng(42)
    n, n_ff, n_head, n_layer, patch = 64, 128, 2, 2, 4
    size = int(N_ROWS ** 0.5) * patch
    w = GGUFWriter(path + ".part", "clip")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", "mlp")
    for key, val in {"embedding_length": n, "attention.head_count": n_head, "feed_forward_length": n_ff, "block_count": n_layer,
                     "projection_dim": n_text, "image_size": size, "patch_size": patch}.items():
        w.add_uint32(f"clip.vision.{key}", val)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    w.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])

    def add(name, *shape, mean=0.0):  # numpy order
        w.add_tensor(name, (mean + 0.02 * rng.standard_normal(shape)).astype(np.float32))

    add("v.class_embd", n)
    add("v.patch_embd.weight", n, 3, patch, patch)
    add("v.position_embd.weight", N_ROWS + 1, n)
    add("v.pre_ln.weight", n, mean=1.0)
    add("v.pre_ln.bias", n)
    for il in range(n_layer):
        for x in ("attn_q", "attn_k", "attn_v", "attn_out"):
            add(f"v.blk.{il}.{x}.weight", n, n)
            add(f"v.blk.{il}.{x}.bias", n)
        for x in ("ln1", "ln2"):
            add(f"v.blk.{il}.{x}.weight", n, mean=1.0)
            add(f"v.blk.{il}.{x}.bias", n)
        add(f"v.blk.{il}.ffn_up.weight", n_ff, n)
        add(f"v.blk.{il}.ffn_up.bias", n_ff)
        add(f"v.blk.{il}.ffn_down.weight", n, n_ff)
        add(f"v.blk.{il}.ffn_down.bias", n)
    add("mm.0.weight", n_text, n)
    add("mm.0.bias", n_text)
    add("mm.2.weight", n_text, n_text)
    add("mm.2.bias", n_text)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(path + ".part", path)
    return path


@pytest.fixture(autouse=True)
def create_server(monkeypatch):
    global server
    os.makedirs("./tmp", exist_ok=True)
    text = download_file(TEXT_URL)
    embd = next(t for t in GGUFReader(text).tensors if t.name == "token_embd.weight")
    monkeypatch.setenv("LLAMA_MEDIA_MARKER", MARKER)
    monkeypatch.setenv("LLAMA_ARG_MMPROJ", mmproj(int(embd.shape[0])))
    server = ServerPreset.tinygemma3()
    server.model_hf_repo = None
    server.model_file = text
    server.override_kv = "gemma3.attention.sliding_window=int:32"
    server.n_ctx, server.n_batch, server.n_ubatch = 2048, 64, 64
    server.n_slots, server.kv_unified, server.cache_ram, server.ctx_checkpoints = 2, True, 0, 0


def ask_picture():
    from PIL import Image
    import io
    out = io.BytesIO()
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (96, 96, 3), dtype=np.uint8)).save(out, "PNG")
    return server.make_request("POST", "/completion", data={
        "id_slot": 1, "n_predict": 4, "temperature": 0.0, "n_probs": 5, "ignore_eos": True,
        "prompt": {"prompt_string": "The little dog ran over the green hill and saw a red house near the river, then it sat down: " + MARKER + " What is it?",
                   "multimodal_data": [base64.b64encode(out.getvalue()).decode()]},
    })


def test_long_picture_when_an_idle_chat_fills_the_cache():
    server.start()
    alone = ask_picture()
    assert alone.status_code == 200, alone.body
    assert alone.body["tokens_evaluated"] > N_ROWS
    server.stop()

    server.start()
    # all but the last parts of the picture fit beside this chat
    n_idle = 2048 - alone.body["tokens_evaluated"] + 60
    res = server.make_request("POST", "/completion", data={"id_slot": 0, "prompt": [100 + i % 900 for i in range(n_idle)], "n_predict": 1})
    assert res.status_code == 200
    res = ask_picture()
    assert res.status_code == 200, res.body
    assert res.body["content"] == alone.body["content"]
    for a, b in zip(alone.body["completion_probabilities"], res.body["completion_probabilities"]):
        assert a["id"] == b["id"]
        assert abs(a["logprob"] - b["logprob"]) < 2e-3
