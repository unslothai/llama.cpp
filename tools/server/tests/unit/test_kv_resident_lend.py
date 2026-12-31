# SPDX-License-Identifier: AGPL-3.0-only
# --kv-resident-seqs beside a lent KV tail (LLAMA_KV_LEND): a growth makes the memory again, which must keep the resident sizes
# LLAMA_TEST_SWA_MODEL / LLAMA_TEST_RS_MODEL: small GGUFs with a sliding window / recurrent rows (test-llama-archs writes them)
import os
import random
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from utils import *

_ENV = ("LLAMA_ARG_PREEMPT_RAM", "LLAMA_ARG_KV_RESIDENT_SEQS", "LLAMA_KV_LEND", "LLAMA_KV_LEND_ANY_DEVICE", "LLAMA_KV_LEND_GROW_ANY", "LLAMA_SERVER_PREEMPT_EVERY", "LLAMA_ARG_OVERRIDE_KV")


@pytest.mark.parametrize("var,arch", [("LLAMA_TEST_SWA_MODEL", "gemma4"), ("LLAMA_TEST_RS_MODEL", "qwen35")])
@pytest.mark.parametrize("lend", [False, True])
@pytest.mark.parametrize("resident", [1, 2])
def test_resident_cap_with_parks(var, arch, lend, resident):
    test_model_path(var)
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ[var]
    server.override_kv = f"{arch}.context_length=int:65536"
    if arch == "gemma4":
        # a window well below the context: with the model's own one every sequence count gives the same SWA cache, and no case below can fail
        server.override_kv += ",gemma4.attention.sliding_window=int:256"
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 256 * 12
    server.n_ubatch = 64
    server.n_batch = 256
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "256"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = str(resident)
    if lend:
        os.environ["LLAMA_KV_LEND"] = "256"
        os.environ["LLAMA_KV_LEND_ANY_DEVICE"] = "1"

    def complete(i: int) -> list:
        res = server.make_request("POST", "/completion", data={"prompt": [10 + (7 * i + 3 * k + k * k) % 100 for k in range(120 + 10 * i)], "n_predict": 100, "temperature": 0.0,
                                                               "cache_prompt": False, "ignore_eos": True, "return_tokens": True}, timeout=90)
        assert res.status_code == 200, res.body
        return res.body["tokens"]

    try:
        server.start()
        alone = [complete(i) for i in range(5)]
        with ThreadPoolExecutor(5) as ex:
            together = list(ex.map(complete, range(5)))
        time.sleep(0.2)
        log = open(server.log_path, errors="replace").read()
        assert "Context size has been exceeded" not in log
        # the gate for the capped pool is on, with the KV tail lent too
        assert ("SWA cache of" if arch == "gemma4" else "recurrent state rows for") in log
        # no slot is swapped out and back in without a step in between
        assert len(re.findall(r"resumed after", log)) < 200
        if lend:
            assert "KV lend: on" in log and "KV lend: growth" in log
        if arch == "qwen35":
            assert together == alone  # batches do not change this model's numbers on the CPU
    finally:
        server.stop()
        for name in _ENV:
            os.environ.pop(name, None)
        os.remove(server.log_path)


# A chat whose next turn starts goes back to a checkpoint of its window. With one window for four slots the running requests can leave no room for it, by a
# single cell: that ended the whole server. Now the prompt is processed again. Short chats on a window of 128 tokens hit it within seconds.
def test_short_chats_on_one_window_do_not_end_the_server():
    test_model_path("LLAMA_TEST_SWA_MODEL")
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ["LLAMA_TEST_SWA_MODEL"]
    server.override_kv = "gemma4.context_length=int:65536,gemma4.attention.sliding_window=int:128"
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 2048
    server.n_ubatch = 64
    server.n_batch = 64
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "64"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "1"

    def chats(i: int, end: float) -> int:
        r, n = random.Random(i), 0
        while time.time() < end:
            prompt = [10 + r.randrange(100) for _ in range(r.randrange(55, 110))]
            for _ in range(4):
                res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": r.choice([2, 8, 20]), "temperature": 0.0, "cache_prompt": True,
                                                                       "ignore_eos": True, "return_tokens": True}, timeout=60)
                assert res.status_code == 200, res.body
                prompt = prompt + res.body["tokens"][:-r.randrange(1, 6)] + [10 + r.randrange(100) for _ in range(r.randrange(1, 12))]
                n += 1
        return n

    try:
        for i in range(2):  # the layout in the cache differs from start to start
            server.start()
            end = time.time() + 25
            with ThreadPoolExecutor(6) as ex:
                answered = sum(ex.map(lambda k: chats(10*i + k, end), range(6)))
            assert server.process.poll() is None and answered > 50
            time.sleep(0.2)
            assert "resumed after" in open(server.log_path, errors="replace").read()  # the chats did take turns
            server.stop()
    finally:
        server.stop()
        for name in _ENV:
            os.environ.pop(name, None)
        os.remove(server.log_path)


# Two requests that start side by side on one window grow until their windows fill its cache. The second prompt was then read two tokens per step, each after
# eight failed tries, and the first request got one token per batch meanwhile. Now the newer request is parked, or, with drafts, reads in narrower steps.
@pytest.mark.parametrize("n_ubatch,drafts", [(256, False), (512, False), (512, True)])
def test_second_chat_on_one_window_reads_its_prompt_at_speed(n_ubatch, drafts):
    test_model_path("LLAMA_TEST_SWA_MODEL")
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ["LLAMA_TEST_SWA_MODEL"]
    server.override_kv = "gemma4.context_length=int:65536,gemma4.attention.sliding_window=int:256"
    server.n_slots = 2
    server.kv_unified = True
    server.n_ctx = 16384
    server.n_ubatch = n_ubatch
    server.n_batch = 512
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    server.server_slots = True
    if drafts:
        server.spec_type = "ngram-mod"
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "256"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "1"

    def complete(i: int, n_prompt: int, n_predict: int) -> float:
        res = server.make_request("POST", "/completion", data={"prompt": [10 + (7 * i + 3 * k + k * k) % 100 for k in range(n_prompt)], "n_predict": n_predict, "id_slot": i,
                                                               "temperature": 0.0, "cache_prompt": False, "ignore_eos": True, "return_tokens": True}, timeout=120)
        assert res.status_code == 200, res.body
        assert len(res.body["tokens"]) == n_predict
        return time.time()

    try:
        server.start()
        with ThreadPoolExecutor(2) as ex:
            first = ex.submit(complete, 0, 600, 11000 if drafts else 3000)
            while server.make_request("GET", "/slots").body[0].get("next_token", [{}])[0].get("n_decoded", 0) < (2000 if drafts else 300):  # by then the reply repeats itself, so drafts are in every batch
                assert not first.done()
                time.sleep(0.05)
            second = ex.submit(complete, 1, 4000, 1).result()
            assert first.result() > second or not drafts
        time.sleep(0.2)
        log = open(server.log_path, errors="replace").read()
        # 4000 tokens are 8 batches: a few narrower tries each at most
        assert log.count("retrying with smaller batch size") < 300
        # a cache of three windows has room for both and a narrower step, one of two windows has not
        assert ("resumed after" in log) == (n_ubatch == 256)
    finally:
        server.stop()
        for name in _ENV:
            os.environ.pop(name, None)
        os.remove(server.log_path)


# With fewer recurrent state rows than slots no request waits for another one's prompt: the copy would share that slot's row while it needs
# its own at once, and a waiting slot can hold the row its donor waits for.
def test_no_prompt_donor_with_fewer_rows_than_slots():
    test_model_path("LLAMA_TEST_RS_MODEL")
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ["LLAMA_TEST_RS_MODEL"]
    server.override_kv = "qwen35.context_length=int:65536"
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 4096
    server.n_ubatch = 64
    server.n_batch = 256
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "256"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "2"
    shared = [10 + (3 * k + k * k) % 100 for k in range(600)]

    def complete(i: int) -> list:
        res = server.make_request("POST", "/completion", data={"prompt": shared + [20 + i] * (5 + i), "n_predict": 60, "temperature": 0.0,
                                                               "cache_prompt": True, "ignore_eos": True, "return_tokens": True}, timeout=90)
        assert res.status_code == 200, res.body
        return res.body["tokens"]

    try:
        server.start()
        with ThreadPoolExecutor(4) as ex:
            together = list(ex.map(complete, range(4)))
        assert together == [complete(i) for i in range(4)]
        time.sleep(0.2)
        assert "of the prompt from slot" not in open(server.log_path, errors="replace").read()
    finally:
        server.stop()
        for name in _ENV:
            os.environ.pop(name, None)
        os.remove(server.log_path)


# The same two requests with a lent KV tail that holds both: each batch that found no room for its windows doubled the KV, up to the whole context,
# and took that memory from the MoE cache, though the windows keep their cells in a growth.
@pytest.mark.parametrize("grow_any", [False, True])
def test_no_room_for_a_window_does_not_grow_the_lent_kv(grow_any):
    test_model_path("LLAMA_TEST_SWA_MODEL")
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ["LLAMA_TEST_SWA_MODEL"]
    server.override_kv = "gemma4.context_length=int:65536,gemma4.attention.sliding_window=int:256"
    server.n_slots = 2
    server.kv_unified = True
    server.n_ctx = 16384
    server.n_ubatch = 512
    server.n_batch = 512
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    server.server_slots = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "256"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "1"
    os.environ["LLAMA_KV_LEND"] = "8192"
    os.environ["LLAMA_KV_LEND_ANY_DEVICE"] = "1"
    if grow_any:
        os.environ["LLAMA_KV_LEND_GROW_ANY"] = "1"  # as before, so the case is still one

    def complete(i: int, n_prompt: int, n_predict: int) -> None:
        res = server.make_request("POST", "/completion", data={"prompt": [10 + (7 * i + 3 * k + k * k) % 100 for k in range(n_prompt)], "n_predict": n_predict, "id_slot": i,
                                                               "temperature": 0.0, "cache_prompt": False, "ignore_eos": True, "return_tokens": True}, timeout=120)
        assert res.status_code == 200, res.body
        assert len(res.body["tokens"]) == n_predict

    try:
        server.start()
        with ThreadPoolExecutor(2) as ex:
            first = ex.submit(complete, 0, 600, 3000)
            while server.make_request("GET", "/slots").body[0].get("next_token", [{}])[0].get("n_decoded", 0) < 300:
                assert not first.done()
                time.sleep(0.05)
            ex.submit(complete, 1, 2000, 20).result()
            first.result()
        time.sleep(0.2)
        log = open(server.log_path, errors="replace").read()
        assert "KV lend: on" in log
        assert "retrying with smaller batch size" in log
        assert ("KV lend: growth" in log) == grow_any
    finally:
        server.stop()
        for name in _ENV:
            os.environ.pop(name, None)
        os.remove(server.log_path)


# A parked slot holds no window: counted as if it did (its state compared with the pause of --kv-unified-preempt), its own window keeps it
# out and it never comes back.
@pytest.mark.parametrize("window", [128, 256])
def test_parked_slot_does_not_hold_its_window(window):
    test_model_path("LLAMA_TEST_SWA_MODEL")
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ["LLAMA_TEST_SWA_MODEL"]
    server.override_kv = f"gemma4.context_length=int:65536,gemma4.attention.sliding_window=int:{window}"
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 3072
    server.n_ubatch = 64
    server.n_batch = 256
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "256"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "1"
    os.environ["LLAMA_KV_LEND"] = "256"
    os.environ["LLAMA_KV_LEND_ANY_DEVICE"] = "1"

    def complete(i: int) -> int:
        res = server.make_request("POST", "/completion", data={"prompt": [10 + (7 * i + 3 * k + k * k) % 100 for k in range(400)], "n_predict": 200, "id_slot": i,
                                                               "temperature": 0.0, "ignore_eos": True, "return_tokens": True}, timeout=60)
        assert res.status_code == 200, res.body
        return len(res.body["tokens"])

    try:
        server.start()
        with ThreadPoolExecutor(3) as ex:
            assert list(ex.map(complete, range(3))) == [200] * 3
        time.sleep(0.2)
        assert "resumed after" in open(server.log_path, errors="replace").read(), "nothing was parked"
    finally:
        server.stop()
        for name in _ENV:
            os.environ.pop(name, None)
        os.remove(server.log_path)


# An n_cmpl > 1 prompt with a cached prefix holds one row already, but each member needs one: it waits like a prompt without any.
def test_n_cmpl_with_a_cached_prefix_waits_for_its_rows():
    test_model_path("LLAMA_TEST_RS_MODEL")
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ["LLAMA_TEST_RS_MODEL"]
    server.override_kv = "qwen35.context_length=int:65536"
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 4096
    server.n_ubatch = 64
    server.n_batch = 256
    server.temperature = 0.0
    server.seed = 42
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    os.environ["LLAMA_ARG_PREEMPT_RAM"] = "256"
    os.environ["LLAMA_ARG_KV_RESIDENT_SEQS"] = "2"
    prompt = [10 + (3 * k + k * k) % 100 for k in range(600)]

    def complete(tokens: list, n: int, **kwargs):
        return server.make_request("POST", "/completion", data={"prompt": tokens, "n_predict": n, "temperature": 0.0, "cache_prompt": True, "ignore_eos": True,
                                                                "return_tokens": True, **kwargs}, timeout=120)

    try:
        server.start()
        ref = complete(prompt, 200).body["tokens"]
        with ThreadPoolExecutor(1) as ex:
            other = ex.submit(complete, [11 + k % 90 for k in range(300)], 1500)
            time.sleep(0.5)
            res = complete(prompt + ref[:20], 40, n_cmpl=2)
            assert res.status_code == 200, res.body
            members = res.body if isinstance(res.body, list) else res.body["results"]
            assert [m["tokens"] for m in members] == [ref[20:60]] * 2
            assert other.result().status_code == 200
        time.sleep(0.2)
        # started without a row for each member, it pushed the older request out in the middle of a step
        assert "failed to prepare recurrent ubatches" not in open(server.log_path, errors="replace").read()
    finally:
        server.stop()
        for name in _ENV:
            os.environ.pop(name, None)
        os.remove(server.log_path)
