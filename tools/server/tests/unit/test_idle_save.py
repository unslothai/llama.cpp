# SPDX-License-Identifier: AGPL-3.0-only
# LLAMA_SERVER_IDLE_SAVE=1: an idle server saves the chat of its slot in steps, so that another chat does not wait for it.
# 2 (test knob): the copy takes three steps and stops after each, as if a request had come; every request to the server lets it do one more.
# Whatever comes between two steps, replies and the number of tokens read again must be those of a server without it.
# LLAMA_TEST_RS_MODEL: a small GGUF with recurrent rows (test-llama-archs writes it)
import base64
import os
import re
import signal
import tempfile
import time

import pytest
from utils import *

A = [10 + (3 * k + k * k) % 100 for k in range(300)]
B = [10 + (7 * k + 5 * k * k) % 100 for k in range(260)]
C = [10 + (11 * k + 2 * k * k) % 100 for k in range(300)]
MORE = [15 + k % 60 for k in range(40)]


@pytest.fixture(autouse=True)
def cleanup():
    yield
    os.environ.pop("LLAMA_SERVER_IDLE_SAVE", None)


class Server:
    def __init__(self, idle_save: int, model: str, n_slots: int, **options):
        self.p = ServerPreset.tinyllama2()
        if model == "recurrent":
            self.p.model_hf_repo = None
            self.p.model_file = test_model_path("LLAMA_TEST_RS_MODEL")
            self.p.override_kv = "qwen35.context_length=int:65536"
        else:
            self.p.override_kv = "llama.context_length=int:65536"
        self.p.n_slots = n_slots
        self.p.kv_unified = n_slots > 1
        self.p.n_ctx = 8192
        self.p.temperature = 0.0
        self.p.seed = 42
        self.p.server_slots = True
        self.p.cache_ram = 100
        self.p.debug = True
        for k, v in options.items():
            setattr(self.p, k, v)
        fd, self.p.log_path = tempfile.mkstemp(suffix=".log")
        os.close(fd)
        os.environ["LLAMA_SERVER_IDLE_SAVE"] = str(idle_save)
        self.p.start()
        self.replies = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.stop()
        os.remove(self.p.log_path)

    def ask(self, prompt: list, n: int = 16, id_slot: int = -1) -> list:
        res = self.p.make_request("POST", "/completion", data={"prompt": prompt, "id_slot": id_slot, "n_predict": n, "temperature": 0.0, "cache_prompt": True, "ignore_eos": True, "return_tokens": True}, timeout=90)
        assert res.status_code == 200, res.body
        self.replies.append((res.body["tokens"], res.body["timings"]["cache_n"], res.body["timings"]["prompt_n"]))
        time.sleep(0.2)  # the server is idle: one step
        return prompt + res.body["tokens"]

    def step(self, n: int):
        for _ in range(n):
            assert self.p.make_request("GET", "/slots").status_code == 200
            time.sleep(0.2)

    def slot(self, action: str):
        assert self.p.make_request("POST", f"/slots/0?action={action}", data={"filename": "a.bin"}).status_code == 200
        time.sleep(0.2)

    def log(self) -> str:
        return open(self.p.log_path, errors="replace").read()


models = pytest.mark.parametrize("model,n_slots", [("llama", 1), ("llama", 2), ("recurrent", 1), ("recurrent", 2)])


# another chat comes after one, two or all three steps
@models
@pytest.mark.parametrize("n_steps", [1, 2, 3])
def test_another_chat_comes_during_the_save(model, n_slots, n_steps):
    replies = []
    for idle_save in (0, 2):
        with Server(idle_save, model, n_slots) as s:
            a = s.ask(A)
            s.step(n_steps - 1)
            s.ask(B)
            log = s.log()
            s.step(n_steps - 1)
            s.ask(a + MORE)
            replies.append(s.replies)
            done = re.findall(r"\(([\d.]+) of ([\d.]+) MiB copied before\)", log)
            if idle_save == 0:
                assert not done
            else:
                assert len(done) == 1
                assert float(done[0][0]) / float(done[0][1]) == pytest.approx(n_steps / 3, abs=0.02)
                assert ("prompt is already in the cache" in log) == (n_steps == 3)  # nothing left to copy for the other chat
    assert replies[0] == replies[1]
    assert replies[1][2][1] >= len(A)  # the saved chat came back


# the copy that was begun is of no use when the same chat goes on
@models
def test_same_chat_goes_on_during_the_save(model, n_slots):
    replies = []
    for idle_save in (0, 2, 1):
        with Server(idle_save, model, n_slots) as s:
            a = s.ask(A)
            a = s.ask(a + MORE)
            s.step(1)
            a = s.ask(a + MORE)
            s.step(1)
            s.ask(B)
            s.ask(a + MORE)
            replies.append(s.replies)
    assert replies[0] == replies[1] == replies[2]


# the cells of the slot are replaced by those of a chat of the same length, or removed
@models
@pytest.mark.parametrize("action", ["restore", "erase"])
def test_slot_changes_during_the_save(model, n_slots, action, tmp_path):
    replies = []
    for idle_save in (0, 2):
        with Server(idle_save, model, n_slots, slot_save_path=str(tmp_path)) as s:
            a = s.ask(A, id_slot=0)
            s.slot("save")
            s.slot("erase")
            c = s.ask(C, id_slot=0)
            s.slot(action)
            s.ask(B)
            s.ask(a + MORE)
            s.ask(c + MORE)
            replies.append(s.replies)
    assert replies[0] == replies[1]


# an erased chat is gone, also when its copy was complete: it can be erased because its state is broken
@models
def test_erased_chat_does_not_come_back(model, n_slots, tmp_path):
    replies = []
    for idle_save in (0, 1):
        with Server(idle_save, model, n_slots, slot_save_path=str(tmp_path)) as s:
            a = s.ask(A, id_slot=0)
            a = s.ask(a + MORE, id_slot=0)
            s.step(1)
            s.slot("erase")
            s.ask(a + MORE, id_slot=0)
            replies.append(s.replies)
    assert replies[0] == replies[1]
    assert replies[1][2][1] == 0  # nothing of it was reused


# a chat that is larger than the whole cache is not copied for nothing
def test_chat_larger_than_the_cache():
    replies = []
    for idle_save in (0, 1):
        with Server(idle_save, "llama", 1, cache_ram=1) as s:
            a = s.ask([10 + (3 * k + k * k) % 100 for k in range(3000)], 4)
            s.step(1)
            assert "removing oldest" not in s.log() and "copied before" not in s.log()
            s.ask(B)
            assert "exceeds cache size limit" in s.log()
            s.ask(a + MORE, 4)
            replies.append(s.replies)
    assert replies[0] == replies[1]


# pictures: the tokens of a chat hold a place for them, two chats with the same words and other pictures are two chats
def test_chats_with_pictures():
    urls = [f"https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/{x}.png" for x in ("11_truck", "91_cat")]
    images = []
    for url in urls:
        res = requests.get(url)
        res.raise_for_status()
        images.append("data:image/png;base64," + base64.b64encode(res.content).decode())
    replies = []
    for idle_save in (0, 1, 2):
        os.environ["LLAMA_SERVER_IDLE_SAVE"] = str(idle_save)
        p = ServerPreset.tinygemma3()
        p.n_slots, p.n_ctx, p.temperature, p.server_slots, p.cache_ram = 1, 2048, 0.0, True, 500
        p.start()
        try:
            chats = [[{"role": "user", "content": [{"type": "text", "text": "What is this:\n"}, {"type": "image_url", "image_url": {"url": x}}]}] for x in images]
            out = []
            for turn in range(3):
                for chat in chats:
                    res = p.make_request("POST", "/chat/completions", data={"messages": chat, "max_tokens": 12, "temperature": 0.0, "ignore_eos": True})
                    assert res.status_code == 200, res.body
                    text = res.body["choices"][0]["message"]["content"]
                    out.append((text, res.body["timings"]["cache_n"], res.body["timings"]["prompt_n"]))
                    chat += [{"role": "assistant", "content": text}, {"role": "user", "content": "And what else?"}]
                    time.sleep(0.2)
                    p.make_request("GET", "/slots")
                    time.sleep(0.2)
        finally:
            p.stop()
        replies.append(out)
    assert replies[0] == replies[1] == replies[2]


# the server stops while a copy is under way
@pytest.mark.skipif(os.name == "nt", reason="needs SIGTERM")
def test_server_stops_during_the_save():
    with Server(2, "llama", 1) as s:
        s.ask(A)
        proc = s.p.process
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == 0


# a full cache: the idle save takes no other chat's place, and the limit holds
@pytest.mark.parametrize("idle_save", [1, 2])
def test_save_does_not_push_out_another_chat(idle_save):
    replies = []
    long_a, long_b = [10 + (3 * k + k * k) % 100 for k in range(1200)], [10 + (7 * k + 5 * k * k) % 100 for k in range(700)]
    for mode in (0, idle_save):
        with Server(mode, "llama", 1, cache_ram=1) as s:
            a = s.ask(long_a, 4)
            s.step(2)
            b = s.ask(long_b, 4)
            s.step(2)
            if mode:
                assert "removing oldest entry" not in s.log()
            a = s.ask(a + MORE, 4)
            s.step(2)
            s.ask(b + MORE, 4)
            sizes = [float(x) for x in re.findall(r"cache state: \d+ prompts, ([\d.]+) MiB", s.log())]
            assert sizes and max(sizes) <= 1.0
            replies.append(s.replies)
    assert replies[0] == replies[1]


# -sm tensor: the rows of the K/V lie on two devices (here two rpc servers on the CPU), and a step ends inside of a row
@pytest.mark.skipif("LLAMA_TEST_RPC_SERVER" not in os.environ, reason="needs LLAMA_TEST_RPC_SERVER=path of the rpc server")
def test_split_over_devices(monkeypatch):
    import subprocess
    ports = [50152, 50153]
    procs = [subprocess.Popen([os.environ["LLAMA_TEST_RPC_SERVER"], "-H", "127.0.0.1", "-p", str(p), "-t", "1"]) for p in ports]
    try:
        time.sleep(2)
        monkeypatch.setenv("LLAMA_ARG_RPC", ",".join(f"127.0.0.1:{p}" for p in ports))
        monkeypatch.setenv("LLAMA_ARG_SPLIT_MODE", "tensor")
        monkeypatch.setenv("LLAMA_ARG_TENSOR_SPLIT", "1,1")
        replies = []
        for idle_save in (0, 1, 2):
            with Server(idle_save, "llama", 1, n_gpu_layer=99) as s:
                a = s.ask(A)
                s.step(3)
                s.ask(B)
                s.ask(a + MORE)
                replies.append(s.replies)
        assert replies[0] == replies[1] == replies[2]
    finally:
        for p in procs:
            p.kill()
