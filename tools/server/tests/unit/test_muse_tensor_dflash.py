"""Integration check for a running local Muse DFlash2 router on two GPUs."""

import json
import os
import unittest
import urllib.request


class TestMuseTensorDFlash(unittest.TestCase):
    @unittest.skipUnless(os.getenv("LLAMA_TEST_MUSE_TP") == "1", "requires live Muse TP2")
    def test_draft_verification(self):
        base = "http://127.0.0.1:8000/v1"
        name = "Muse-Glimmer-1.5-30B"
        with urllib.request.urlopen(base + "/models", timeout=10) as response:
            model = next(m for m in json.load(response)["data"] if m["id"] == name)
        args = model["status"]["args"]
        self.assertEqual(args[args.index("--split-mode") + 1], "tensor")
        self.assertEqual(args[args.index("--tensor-split") + 1], "1,1")
        self.assertIn(args[args.index("--spec-type") + 1], ("draft-dflash", "draft-dflash2"))
        payload = {
            "model": name,
            "messages": [{"role": "user", "content": "Count from one to twenty in English."}],
            "temperature": 0, "max_tokens": 1536, "stream": False,
        }
        request = urllib.request.Request(base + "/chat/completions",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
        self.assertEqual(result["model"], name)
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.assertIn("twenty", result["choices"][0]["message"]["content"].lower())
        timings = result["timings"]
        self.assertGreater(timings["draft_n_accepted"], 0)
        self.assertLessEqual(timings["draft_n_accepted"], timings["draft_n"])
        print(timings)


if __name__ == "__main__":
    unittest.main()
