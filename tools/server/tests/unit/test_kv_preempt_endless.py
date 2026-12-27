# SPDX-License-Identifier: AGPL-3.0-only
# --kv-unified-preempt pauses the newest request when the unified KV cache is full, until enough of the others end.
# Where a request may never end the pause is off by default: the whole server would wait for it.
import base64
import json
import math
import struct
import threading
import time
import pytest
from websockets.sync.client import connect
from utils import *

N_CTX = 256
SHIFT_OFF = "context shift is on, so a full KV cache does not pause requests"
CAN_WAIT = "a paused request and all new ones can wait forever"

server: ServerProcess


def start(preset, tmp_path, **kwargs):
    global server
    server = preset()
    server.n_slots = 4
    server.n_ctx = N_CTX
    server.kv_unified = True
    server.server_metrics = True
    server.temperature = 0.0
    server.n_predict = -1
    server.log_path = str(tmp_path / "server.log")
    for k, v in kwargs.items():
        setattr(server, k, v)
    server.start()


def log() -> str:
    with open(server.log_path) as f:
        return f.read()


def n_paused() -> float:
    for line in server.make_request("GET", "/metrics").body.splitlines():
        if line.startswith("llamacpp:kv_preemptions_total "):
            return float(line.split(" ", 1)[1])
    raise AssertionError("no metric")


def complete(out: dict, key: str, prompt: str, n_predict: int, timeout: float):
    try:
        out[key] = server.make_request("POST", "/completion", {"prompt": prompt, "n_predict": n_predict, "ignore_eos": True}, timeout=timeout)
    except Exception as e:  # the client gives up: the request was left waiting
        out[key] = e


def wait_log(text: str, timeout: float = 30):
    end = time.time() + timeout
    while text not in log():
        assert time.time() < end, f"not in the log: {text}"
        time.sleep(0.05)


def run_behind_endless(full: str, timeout: float) -> dict:
    """ an endless request that keeps shifting its context, then one that does not fit beside it, then a short one after the log says `full`. The clients leave in reverse order, the short one is not let in by one that left """
    out: dict = {}
    threads = []
    for key, prompt, n_predict, seen in [("endless", "Once upon a time", -1, "slot context shift"), ("newer", "The little dog ran to", 120, full), ("short", "Tom and Lily", 10, "")]:
        threads.append(threading.Thread(target=complete, args=(out, key, prompt, n_predict, timeout + {"endless": 10, "newer": 3, "short": 0}[key])))
        threads[-1].start()
        wait_log(seen)
    for t in threads:
        t.join()
    return out


def answered(res) -> bool:
    return isinstance(res, ServerResponse) and res.status_code == 200


def test_context_shift_does_not_pause(tmp_path):
    start(ServerPreset.tinyllama2, tmp_path, enable_ctx_shift=True)
    out = run_behind_endless(full="failed to find free space in the KV cache", timeout=20)
    # the short request is answered, the full cache ends the endless one, the newer one or both
    assert answered(out["short"]), out
    failed = [r for r in out.values() if isinstance(r, ServerResponse) and r.status_code != 200]
    assert len(failed) >= 1 and all("Context size has been exceeded" in r.body["error"]["message"] for r in failed), out
    assert n_paused() == 0
    assert SHIFT_OFF in log()


@pytest.mark.parametrize("pass_paused", ["0", "1"])
def test_context_shift_with_the_flag_pauses(tmp_path, monkeypatch, pass_paused):
    # asked for by the user: kept with a warning. This is the wait that the default avoids
    monkeypatch.setenv("LLAMA_SERVER_PASS_PAUSED", pass_paused)
    start(ServerPreset.tinyllama2, tmp_path, enable_ctx_shift=True, kv_unified_preempt=True)
    text = log()
    assert CAN_WAIT in text and SHIFT_OFF not in text
    out = run_behind_endless(full="pausing the request", timeout=10)
    # only a short request may pass the paused one, and only with the switch
    assert answered(out["short"]) == (pass_paused == "1"), out
    assert not any(isinstance(r, ServerResponse) for k, r in out.items() if k != "short" or pass_paused == "0"), out
    assert "pausing the request" in log()


def test_four_chats_all_finish(tmp_path):
    start(ServerPreset.tinyllama2, tmp_path)
    text = log()
    assert SHIFT_OFF not in text and CAN_WAIT not in text
    out: dict = {}
    threads = [threading.Thread(target=complete, args=(out, str(i), f"{i} Once upon a time", 110, 300)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(answered(r) and r.body["timings"]["predicted_n"] == 110 for r in out.values()), out
    assert "Context size has been exceeded" not in log()
    assert n_paused() > 0


def test_chats_finish_beside_a_live_transcription(tmp_path):
    # the stream stays open, but between two pieces of sound its slot is not waited for
    start(ServerPreset.tinylfm3omni, tmp_path, jinja=True, reasoning="off", n_ctx=512)
    pcm = struct.pack("<16000h", *[int(8000*math.sin(2*math.pi*440*i/16000)) for i in range(16000)])
    url = server.make_url("/v1/realtime?intent=transcription").replace("http://", "ws://", 1)
    with connect(url, max_size=None, open_timeout=60) as ws:
        assert json.loads(ws.recv(timeout=60))["type"] == "session.created"
        ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}))
        time.sleep(1)
        out: dict = {}
        threads = [threading.Thread(target=complete, args=(out, str(i), f"{i} Once upon a time", 220, 60)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(answered(r) for r in out.values()), out
        assert n_paused() > 0
