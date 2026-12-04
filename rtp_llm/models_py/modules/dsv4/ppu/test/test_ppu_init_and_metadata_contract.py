"""Contract regressions for PpuDeepSeekV4Model.__init__ and PpuDecodeMetadataGraph."""

from __future__ import annotations

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.model_desc.deepseek_v4_ppu import base_model as ppu_base_model
from rtp_llm.models_py.model_desc.deepseek_v4_ppu import model as ppu_model_mod
from rtp_llm.models_py.model_desc.deepseek_v4_ppu.model import PpuDeepSeekV4Model
from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as ku
from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_fmha_impl import (
    DSv4DecodeFmhaImplConfigFP8,
)
from rtp_llm.models_py.modules.dsv4.ppu.metadata.ppu_decode_metadata import (
    PpuDecodeMetadataGraph,
)


class PpuInitAndMetadataContractTest(unittest.TestCase):
    def test_ppu_model_init_accepts_base_keyword_args(self) -> None:
        params = list(inspect.signature(PpuDeepSeekV4Model.__init__).parameters)[:6]
        expected = [
            "self",
            "model_config",
            "parallelism_config",
            "weights",
            "moe_config",
            "max_generate_batch_size",
        ]
        self.assertEqual(params, expected)

        mc = SimpleNamespace(
            _ppu_prefill_chunk_size=128,
            moe_prefill_max_tokens_per_rank=2048,
            max_seq_len=4096,
        )
        pc, wt, moe_cfg, prov = object(), object(), object(), object()
        calls = []

        def fake_super_init(
            model_obj,
            model_config,
            parallelism_config,
            weights,
            moe_config,
            max_generate_batch_size,
            *,
            platform_provider=None,
            **kw,
        ):
            del model_obj, kw
            calls.append(
                (
                    model_config,
                    parallelism_config,
                    weights,
                    moe_config,
                    max_generate_batch_size,
                    platform_provider,
                )
            )

        with patch.object(ppu_base_model.DeepSeekV4Model, "__init__", fake_super_init):
            m = PpuDeepSeekV4Model(
                model_config=mc,
                parallelism_config=pc,
                weights=wt,
                moe_config=moe_cfg,
                max_generate_batch_size=16,
                platform_provider=prov,
            )
            self.assertTrue(m._prefill_scheduler_chunked)
            self.assertEqual(m._prefill_scheduler_token_capacity, 2048)
            self.assertEqual(calls[-1], (mc, pc, wt, moe_cfg, 16, prov))

            prov_calls = []

            def fake_build_provider(a, b, c, d):
                prov_calls.append((a, b, c, d))
                return prov

            with patch.object(ppu_model_mod, "build_provider", fake_build_provider):
                PpuDeepSeekV4Model(
                    model_config=mc,
                    parallelism_config=pc,
                    weights=wt,
                    moe_config=moe_cfg,
                    max_generate_batch_size=16,
                )
            self.assertEqual(prov_calls, [(mc, pc, moe_cfg, 16)])

    def test_ppu_decode_metadata_graph_init_does_not_collide_with_super_update(
        self,
    ) -> None:
        self.assertTrue(torch.cuda.is_available())
        dev = torch.device("cuda:0")
        cfg = DSv4DecodeFmhaImplConfigFP8(
            max_batch_size=2,
            q_len=1,
            window_size=16,
            head_dim=512,
            max_seq_len=64,
            compress_ratios=[4],
            index_topk=16,
            paged_pool_specs={ku.SWA_KV: (16, 16, 4)},
            group_tags=[ku.SWA_KV],
        )
        attn = SimpleNamespace(
            is_prefill=False,
            is_target_verify=False,
            sequence_lengths=torch.tensor([2, 4], dtype=torch.int32),
            sequence_lengths_plus_1_device=torch.tensor(
                [3, 5], dtype=torch.int32, device=dev
            ),
            prefix_lengths=torch.zeros(2, dtype=torch.int32),
            kv_cache_kernel_block_id_device=torch.arange(
                1, 9, dtype=torch.int32, device=dev
            ).view(2, 4),
        )
        graph = PpuDecodeMetadataGraph(
            cfg,
            dev,
            {ku.SWA_KV: attn},
            fused_state_slots=False,
            shared_rope_tables=(),
            mask_inactive=False,
        )
        self.assertEqual(graph.metadata.start_pos.tolist(), [2, 4])
        self.assertEqual(tuple(graph._positions.shape), (2,))
        self.assertTrue(callable(graph._update))

    def test_shared_and_ppu_attention_softmax_scale_and_rope_parity(self) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as idx_score
        from rtp_llm.models_py.modules.dsv4.fp8 import attention as shared_attn_m
        from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8 import (
            attention as ppu_attn_m,
        )
        from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8 import (
            indexer as ppu_idx_m,
        )
        from rtp_llm.utils.model_weight import W

        bf16, f8, ue = torch.bfloat16, torch.float8_e4m3fn, torch.float8_e8m0fnu

        def _weights(coff: int):
            rows = coff * 512
            return {
                W.v4_attn_wkv_w: torch.zeros(512, 128, dtype=f8),
                W.v4_attn_wkv_s: torch.ones(4, 1, dtype=ue),
                W.v4_attn_kv_norm: torch.ones(512, dtype=bf16),
                W.v4_attn_wq_a_w: torch.zeros(128, 128, dtype=f8),
                W.v4_attn_wq_a_s: torch.ones(1, 1, dtype=ue),
                W.v4_attn_wq_b_w: torch.zeros(2048, 128, dtype=f8),
                W.v4_attn_wq_b_s: torch.ones(16, 1, dtype=ue),
                W.v4_attn_wo_a_w: torch.zeros(128, 2048, dtype=f8),
                W.v4_attn_wo_a_s: torch.ones(1, 16, dtype=ue),
                W.v4_attn_wo_b_w: torch.zeros(128, 128, dtype=f8),
                W.v4_attn_wo_b_s: torch.ones(1, 1, dtype=ue),
                W.v4_attn_q_norm: torch.ones(128, dtype=bf16),
                W.v4_attn_sink: torch.zeros(4, dtype=torch.float32),
                W.v4_compressor_ape: torch.zeros(4, rows, dtype=torch.float32),
                W.v4_compressor_wkv: torch.zeros(rows, 128, dtype=bf16),
                W.v4_compressor_wgate: torch.zeros(rows, 128, dtype=bf16),
                W.v4_compressor_norm: torch.ones(512, dtype=bf16),
                W.v4_indexer_wq_b_w: torch.zeros(512, 128, dtype=f8),
                W.v4_indexer_wq_b_s: torch.ones(4, 1, dtype=ue),
                W.v4_indexer_weights_proj_w: torch.zeros(4, 128, dtype=bf16),
                W.v4_indexer_compressor_ape: torch.zeros(4, 256, dtype=torch.float32),
                W.v4_indexer_compressor_wkv: torch.zeros(256, 128, dtype=bf16),
                W.v4_indexer_compressor_wgate: torch.zeros(256, 128, dtype=bf16),
                W.v4_indexer_compressor_norm: torch.ones(128, dtype=bf16),
            }

        common = dict(
            layer_id=0,
            dim=128,
            n_heads=4,
            q_lora_rank=128,
            head_dim=512,
            rope_head_dim=64,
            o_lora_rank=128,
            o_groups=1,
            window_size=128,
            compress_rope_theta=160000.0,
            rope_theta=10000.0,
            rope_factor=16.0,
            beta_fast=32,
            beta_slow=1,
            original_seq_len=32768,
            max_batch_size=8,
            max_seq_len=65536,
            index_n_heads=4,
            index_head_dim=128,
            index_topk=64,
            norm_eps=1e-6,
            tp_size=1,
            tp_rank=0,
        )
        expected_scale = 512**-0.5
        noop_lin = lambda w, s: torch.nn.Module()
        noop_stk = lambda wow, wos, ng, r, k: (wow.view(ng, r, k), wos)
        with (
            patch.object(shared_attn_m, "_v4_fp8_linear", noop_lin),
            patch.object(shared_attn_m, "_prepare_wo_a_stacked", noop_stk),
            patch.object(idx_score, "has_fp8_paged_mqa_logits", lambda: True),
            patch.object(ppu_attn_m, "_base_v4_fp8_linear", noop_lin),
            patch.object(ppu_attn_m, "_prepare_wo_a_stacked", noop_stk),
            patch.object(ppu_idx_m, "_base_v4_fp8_linear", noop_lin),
            patch.object(ppu_idx_m, "has_fp8_paged_mqa_logits", lambda: True),
        ):
            for ratio in (0, 4, 128):
                lw = _weights(2 if ratio == 4 else 1)
                shared = shared_attn_m.AttentionFP8(
                    compress_ratio=ratio, layer_weights=lw, **common
                )
                ppu = ppu_attn_m.AttentionFP8(
                    compress_ratio=ratio, layer_weights=lw, **common
                )
                self.assertEqual(shared.softmax_scale, expected_scale)
                self.assertEqual(ppu.softmax_scale, expected_scale)
                self.assertEqual(shared.softmax_scale, ppu.softmax_scale)
                self.assertEqual(shared._rope_o_seq_len, ppu._rope_o_seq_len)

            lw0 = _weights(1)
            shared_co = shared_attn_m.CommitOnlyAttentionFP8(
                compress_ratio=0, layer_weights=lw0, **common
            )
            ppu_co = ppu_attn_m.CommitOnlyAttentionFP8(
                compress_ratio=0, layer_weights=lw0, **common
            )
            self.assertEqual(shared_co.softmax_scale, expected_scale)
            self.assertEqual(ppu_co.softmax_scale, expected_scale)
            self.assertEqual(shared_co._rope_o_seq_len, 0)
            self.assertEqual(ppu_co._rope_o_seq_len, 0)

    def test_ppu_block_accepts_expert_load_through_shared_decode_loop(self) -> None:
        from rtp_llm.models_py.modules.dsv4.ppu.block import PpuBlock
        from rtp_llm.models_py.modules.dsv4.ppu.decode import (
            forward as ppu_decode_forward,
        )

        class _DummyHC:
            def pre_norm(self, x, norm, **_kw):
                del norm
                return x, None, None

            def post(self, out, res, post, comb):
                del post, comb
                return res + out

        class _DummyAttn:
            forward_decode_with_hc_pre = None
            prefill_fast_protocol = "none"
            _cp_ctx = None

            def forward_decode(self, xp, attn_metadata, kv_cache=None):
                del attn_metadata, kv_cache
                return xp

            def __call__(self, xp, positions, kv_cache=None, block_tables_by_type=None):
                del positions, kv_cache, block_tables_by_type
                return xp

        class _DummyFfn:
            forward_with_hc_pre = None
            forward_with_hc = None
            strategy_name = "ppu"

            def __call__(self, xp, input_ids, *, is_decode_forward=False):
                del input_ids, is_decode_forward
                return xp

        blk = PpuBlock.__new__(PpuBlock)
        torch.nn.Module.__init__(blk)
        blk.layer_id = 0
        blk.tp_size = 1
        blk.tp_rank = 0
        blk.dim = 4
        blk.attn = _DummyAttn()
        blk.ffn = _DummyFfn()
        blk.attn_norm = torch.nn.Identity()
        blk.ffn_norm = torch.nn.Identity()
        blk.attn_hc = _DummyHC()
        blk.ffn_hc = _DummyHC()

        v4 = SimpleNamespace(
            embed=lambda ids: torch.ones((*ids.shape, 4)),
            hc_mult=2,
            layers=[blk],
            capture_aux_hidden_layer_ids=(),
            _mtp_hidden_buffer=None,
            _hc_head_reduce=lambda hidden: hidden.mean(dim=-2),
            norm=lambda hidden: hidden,
        )
        meta = SimpleNamespace(
            batch_size=1, q_len_per_req=2, active_token_mask=None, is_cuda_graph=False
        )
        for expert_counts in (None, torch.zeros((1, 4), dtype=torch.int32)):
            out = ppu_decode_forward.forward_layers(
                v4,
                None,
                torch.tensor([1, 2]),
                meta,
                expert_token_counts=expert_counts,
            )
            self.assertEqual(tuple(out.shape), (1, 2, 4))

        prefill_out = blk.forward_prefill_fast(
            torch.ones((2, 2, 4)),
            torch.tensor([1, 2]),
            torch.tensor([0, 1]),
            torch.tensor([0, 2]),
            expert_load=object(),
        )
        self.assertEqual(tuple(prefill_out.shape), (2, 2, 4))
        self.assertIn(
            "expert_load",
            inspect.signature(PpuBlock._forward_prefill_fast_fp8).parameters,
        )


if __name__ == "__main__":
    unittest.main()
