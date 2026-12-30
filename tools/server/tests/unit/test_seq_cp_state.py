# SPDX-License-Identifier: AGPL-3.0-only
import pytest
from utils import *

# A request with n_cmpl > 1 copies the state of its slot to the other slots. With separate caches (no --kv-unified) the copy is
# carried out by the next decode. When the answers end on their first token, the next request comes before that decode: a chat
# that is restored from the prompt cache into the copied slot was then overwritten, and its answer continued the other prompt.

CHAT = "Lily had a red ball. She took the red ball to the park. In the park there was a big dog named Max. Max wanted"
FISH = "There was a little fish who lived in the deep blue sea. The fish wanted to see the moon. One night the fish"
FILL = [
    "A bird sat in a tall tree. The bird had a nest with three eggs. It was raining and the wind was strong",
    "Ben got a new toy truck for his birthday. The truck was yellow. He played with the truck all day",
]

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.temperature = 0.0


def _complete(prompt: str, n_predict: int = 24, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "cache_prompt": True,
        **kwargs,
    })
    assert res.status_code == 200
    return res.body


@pytest.mark.parametrize("kv_unified", [False, True])
def test_cached_chat_after_a_copied_slot(kv_unified: bool):
    global server
    server.kv_unified = kv_unified
    server.start()

    want = _complete(CHAT)["content"]
    assert _complete(FISH)["content"] != want

    for _ in range(2):
        # both slots are used again, the chat stays in the prompt cache only
        for prompt in FILL:
            _complete(prompt)

        answers = _complete(FISH, n_predict=1, n_cmpl=2)
        assert len(answers) == 2

        body = _complete(CHAT)
        assert body["timings"]["prompt_n"] < 10  # restored from the prompt cache, not read again
        assert body["content"] == want
