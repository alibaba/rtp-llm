"""Unit tests for MegaCSAAdapter geometry/ABI checks and weights."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtp_kernel
import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode import mega_weights as mw
from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_adapter import MegaCSAAdapter
from rtp_llm.models_py.modules.dsv4.fp8.test import mega_attention_test_utils as mu
from rtp_llm.utils.model_weight import W


class MegaCSAWeightsAndRuntimeTest(unittest.TestCase):
    def test_weights_layout_scales_geometry_and_abi_checks(self) -> None:
        packed = mw.MegaCSAWeights.from_layer_weights(mu.make_meta_layer_weights("csa"))
        self.assertEqual(
            (
                tuple(packed.front_fp8.shape),
                tuple(packed.front_sf.shape),
                tuple(packed.front_bf16.shape),
                tuple(packed.wq_b_fp8.shape),
                tuple(packed.wq_b_sf.shape),
                packed.front_sf.dtype,
            ),
            (
                (2048, mw.DIM),
                (16, 56),
                (2624, mw.DIM),
                (73728, mw.Q_LORA_RANK),
                (576, 12),
                torch.float8_e8m0fnu,
            ),
        )
        weights = mu.make_meta_layer_weights("csa")
        scales = {
            W.v4_attn_wq_a_s: mu.ue8m0_scale((12, 56), None, 0),
            W.v4_attn_wkv_s: mu.ue8m0_scale((4, 56), None, 1),
            W.v4_attn_wq_b_s: mu.ue8m0_scale((512, 12), None, 2),
            W.v4_indexer_wq_b_s: mu.ue8m0_scale((64, 12), None, 3),
        }
        weights.update(scales)
        raw_p = mw.MegaCSAWeights.from_layer_weights(weights)
        weights.update({k: mu.pack_deepgemm_scale(v) for k, v in scales.items()})
        dg_p = mw.MegaCSAWeights.from_layer_weights(weights)
        exp_f = torch.cat((scales[W.v4_attn_wq_a_s], scales[W.v4_attn_wkv_s]), 0).view(
            torch.uint8
        )
        exp_q = torch.cat(
            (scales[W.v4_indexer_wq_b_s], scales[W.v4_attn_wq_b_s]), 0
        ).view(torch.uint8)
        for p in (raw_p, dg_p):
            self.assertTrue(
                torch.equal(p.front_sf.view(torch.uint8), exp_f)
                and torch.equal(p.wq_b_sf.view(torch.uint8), exp_q)
            )
        self.assertEqual(
            mw._cat_rows(
                "rows", (torch.tensor([[1.0], [2.0]]), torch.tensor([[3.0]])), (3, 1)
            )
            .flatten()
            .tolist(),
            [1.0, 2.0, 3.0],
        )

        attn = SimpleNamespace(
            tp_size=2,
            tp_rank=0,
            compress_ratio=4,
            dim=mw.DIM,
            q_lora_rank=mw.Q_LORA_RANK,
            n_heads=mw.MAIN_HEADS,
            head_dim=mw.HEAD_DIM,
            rope_head_dim=mw.ROPE_DIM,
            n_groups=mw.O_GROUPS,
            o_lora_rank=mw.O_LORA_RANK,
            indexer=SimpleNamespace(n_heads=mw.INDEX_HEADS, head_dim=mw.INDEX_HEAD_DIM),
        )
        with self.assertRaisesRegex(ValueError, "tp_size=2"):
            MegaCSAAdapter._validate_geometry(SimpleNamespace(attn=attn))
        syms = (
            "geometry_csa",
            "hc_reduce_fuse_out",
            "front_mixed_gemm_csa",
            "wq_b_proj_gemm_merged_csa",
            "mqa_logits_fp8_decode_out",
            "mla_o_inv_rope_quant",
        )
        old_abi = SimpleNamespace(
            **{n: (lambda: {}) if n == "geometry_csa" else (lambda: None) for n in syms}
        )
        ad = MegaCSAAdapter.__new__(MegaCSAAdapter)
        ad._runtime_checked = False
        with patch.object(rtp_kernel, "dsv4_mega", old_abi, create=True), patch(
            "torch.cuda.get_device_capability", return_value=(10, 3)
        ):
            with self.assertRaisesRegex(RuntimeError, "ABI is incompatible"):
                ad._require_runtime(torch.device("cuda:0"))


if __name__ == "__main__":
    unittest.main()
