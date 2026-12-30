# SPDX-License-Identifier: AGPL-3.0-only
"""Mixed compressed-tensors checkpoints: NVFP4 next to FP8 per row and next to weights packed as integers.

The tensors are small and made here, in the layout of unsloth/Qwen3.6-35B-A3B-NVFP4 and unsloth/gemma-4-E2B-it-NVFP4.
Run from the repository root:
    python -m unittest discover -s tests -p 'test_conversion_nvfp4_mixed.py' -v
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import traceback
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

from conversion.base import gguf
from conversion.gemma import Gemma4Model
from conversion.qwen import Qwen2MoeModel

FP8 = {"format": "float-quantized", "weights": {"type": "float", "num_bits": 8, "strategy": "channel", "block_structure": None, "group_size": None}}
NVFP4 = {"format": "nvfp4-pack-quantized", "weights": {"type": "float", "num_bits": 4, "strategy": "tensor_group", "group_size": 16}}
PLE = "model.language_model.embed_tokens_per_layer.weight"


def pack_int32(values: torch.Tensor, num_bits: int, dim: int = 1) -> torch.Tensor:
    """as compressed_tensors.pack_to_int32: the first value in the lowest bits, padded with zeros"""
    if dim == 0:
        return pack_int32(values.T, num_bits).T.contiguous()
    n = 32 // num_bits
    x = values.to(torch.int64) + (1 << (num_bits - 1))
    x = torch.nn.functional.pad(x, (0, -x.shape[1] % n)).reshape(x.shape[0], -1, n)
    x = (x << (torch.arange(n) * num_bits)).sum(-1)
    return torch.where(x >= 1 << 31, x - (1 << 32), x).to(torch.int32)


class TestMixedNVFP4(unittest.TestCase):
    def convert(self, model_class, tensors, groups, ftype=gguf.LlamaFileType.ALL_F32, **hparams):
        hparams = {
            "num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 1, "num_key_value_heads": 1,
            "quantization_config": {"quant_method": "compressed-tensors", "format": "mixed-precision", "config_groups": groups},
            **hparams,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(hparams))
            save_file(tensors, str(path / "model.safetensors"))
            try:
                model = model_class(path, ftype, path / "out.gguf", hparams=hparams)
                model.prepare_tensors()
                return {
                    name: (info.dtype, gguf.LazyNumpyTensor.to_eager(info.tensor).copy())
                    for name, info in model.gguf_writer.tensors[0].items()
                }
            except Exception as e:
                # traceback locals keep the safetensors mmap open, which blocks cleanup on Windows
                traceback.clear_frames(e.__traceback__)
                raise

    def nvfp4(self, prefix: str, rows: int = 4):
        gen = torch.Generator().manual_seed(1)
        return {
            prefix + ".weight_packed": torch.randint(0, 256, (rows, 32), dtype=torch.uint8, generator=gen),
            prefix + ".weight_scale": torch.full((rows, 4), 0.5).to(torch.float8_e4m3fn),
            prefix + ".weight_global_scale": torch.tensor([4.0]),
            prefix + ".input_global_scale": torch.tensor([1.0]),
        }

    def fp8(self, prefix: str):
        weight = (torch.arange(256, dtype=torch.float32).reshape(4, 64) / 16).to(torch.float8_e4m3fn)
        scale = torch.tensor([[1.0], [2.0], [0.5], [4.0]])
        return {prefix + ".weight": weight, prefix + ".weight_scale": scale}, weight.float() * scale

    def packed(self, num_bits: int, cols: int = 63, zero_point: bool = False, per_row: bool = True):
        gen = torch.Generator().manual_seed(2)
        half = 1 << (num_bits - 1)
        values = torch.randint(-half, half, (5, cols), generator=gen)
        scale = torch.tensor([[0.5], [0.25], [2.0], [1.0], [0.125]]) if per_row else torch.tensor([[0.5]])
        zero = torch.randint(-half, half, (5, 1), generator=gen) if zero_point else torch.zeros((5, 1), dtype=torch.int64)
        tensors = {
            PLE + "_packed": pack_int32(values, num_bits),
            PLE + "_scale": scale.to(torch.bfloat16),
            PLE + "_shape": torch.tensor([5, cols]),
        }
        if zero_point:
            tensors[PLE + "_zero_point"] = pack_int32(zero, num_bits, dim=0)
        return tensors, ((values - zero) * scale).float()

    def packed_group(self, num_bits: int = 8, strategy: str = "channel", int_type: str = "int"):
        return {"format": "pack-quantized", "weights": {"type": int_type, "num_bits": num_bits, "strategy": strategy, "group_size": None}}

    def gemma(self, extra, groups, **kwargs):
        layer = "model.language_model.layers.0."
        attn, want = self.fp8(layer + "self_attn.q_proj")
        tensors = {**attn, **self.nvfp4(layer + "mlp.up_proj"), layer + "self_attn.k_scale": torch.tensor([1.0]), layer + "self_attn.v_scale": torch.tensor([1.0]), **extra}
        result = self.convert(Gemma4Model, tensors, {"group_0": FP8, "group_1": NVFP4, **groups}, model_type="gemma4_text", head_dim=64, global_head_dim=64,
                              rope_parameters={"full_attention": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25}, "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}, **kwargs)
        self.assertEqual(result["blk.0.ffn_up.weight"][0], gguf.GGMLQuantizationType.NVFP4)
        np.testing.assert_array_equal(result["blk.0.ffn_up.scale"][1], [0.25])
        np.testing.assert_array_equal(result["blk.0.attn_q.weight"][1], want.numpy())
        return result

    def test_fp8_per_row(self):
        layer = "model.layers.0."
        attn, want = self.fp8(layer + "self_attn.o_proj")
        result = self.convert(Qwen2MoeModel, {**attn, **self.nvfp4(layer + "mlp.shared_expert.up_proj")}, {"group_0": FP8, "group_1": NVFP4}, model_type="qwen2_moe", num_experts=2)
        self.assertEqual(result["blk.0.ffn_up_shexp.weight"][0], gguf.GGMLQuantizationType.NVFP4)
        np.testing.assert_array_equal(result["blk.0.ffn_up_shexp.scale"][1], [0.25])
        np.testing.assert_array_equal(result["blk.0.attn_output.weight"][1], want.numpy())

    def test_gemma4_experts(self):
        layer = "model.language_model.layers.0."
        extra = {k: v for e in range(2) for p in ("gate_proj", "up_proj", "down_proj") for k, v in self.nvfp4(f"{layer}experts.{e}.{p}").items()}
        extra[layer + "router.per_expert_scale"] = torch.tensor([1.0, 2.0])
        result = self.gemma(extra, {}, num_experts=2)
        for name, scale in (("gate", [0.25, 0.25]), ("up", [0.25, 0.25]), ("down", [0.25, 0.5])):
            self.assertEqual(result[f"blk.0.ffn_{name}_exps.weight"][0], gguf.GGMLQuantizationType.NVFP4)
            np.testing.assert_array_equal(result[f"blk.0.ffn_{name}_exps.scale"][1], scale)

    def test_packed_int(self):
        for num_bits in (8, 4):
            for zero_point in (False, True):
                for per_row in (True, False):
                    with self.subTest(num_bits=num_bits, zero_point=zero_point, per_row=per_row):
                        extra, want = self.packed(num_bits, zero_point=zero_point, per_row=per_row)
                        result = self.gemma(extra, {"group_2": self.packed_group(num_bits, "channel" if per_row else "tensor")})
                        np.testing.assert_array_equal(result["per_layer_token_embd.weight"][1], want.numpy())
                        self.assertEqual(len([n for n in result if n.startswith("per_layer")]), 1)

    def test_packed_int_refused(self):
        extra, _ = self.packed(8)
        for groups in ({}, {"group_2": self.packed_group(strategy="group")}, {"group_2": self.packed_group(int_type="float")},
                       {"group_2": self.packed_group(8), "group_3": self.packed_group(4)}):
            with self.subTest(groups=groups):
                with self.assertRaisesRegex(NotImplementedError, "[Pp]acked"):
                    self.gemma(extra, groups)


if __name__ == "__main__":
    unittest.main()
