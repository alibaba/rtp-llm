"""Unit and SM10x GPU tests for FlashAttn4PagedShortGraphImpl."""

import math
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_impl import flash_attn_4
from rtp_llm.models_py.modules.factory.attention.cuda_impl.flash_attn_4 import (
    FlashAttn4PagedShortGraphImpl,
    _load_fa4_fwd,
    _sm10x_short_graph_num_splits,
)
from rtp_llm.models_py.utils.arch import is_sm10x
from rtp_llm.ops import KvCacheDataType, RopeConfig, RopeStyle


class FlashAttn4SupportAndSplitsTest(unittest.TestCase):
    def _make_inputs(self, *, is_cuda_graph: bool = True, query_width: int = 8):
        return SimpleNamespace(
            is_prefill=True,
            is_cuda_graph=is_cuda_graph,
            input_lengths=torch.tensor([query_width, query_width], dtype=torch.int32),
            prefix_lengths=torch.tensor([64, 128], dtype=torch.int32),
            kv_cache_kernel_block_id_device=torch.ones((2, 4), dtype=torch.int32),
        )

    def _make_config(
        self,
        *,
        is_causal: bool = False,
        kv_cache_dtype=KvCacheDataType.FP8,
        dtype=torch.bfloat16,
        need_rope_kv_cache: bool = True,
        rope_style=RopeStyle.Base,
    ):
        rc = RopeConfig()
        rc.style = rope_style
        rc.dim = 128
        rc.base = 8000000
        return SimpleNamespace(
            use_mla=False,
            is_causal=is_causal,
            need_rope_kv_cache=need_rope_kv_cache,
            kv_cache_dtype=kv_cache_dtype,
            dtype=dtype,
            head_num=64,
            kv_head_num=8,
            size_per_head=128,
            kernel_tokens_per_block=64,
            max_seq_len=32768,
            gen_num_per_cycle=8,
            rope_config=rc,
        )

    def test_support_gates_sm10x_non_causal_short_graph(self) -> None:
        fake_fwd = mock.Mock()
        with (
            mock.patch.object(flash_attn_4, "triton", object()),
            mock.patch.object(flash_attn_4, "is_sm10x", return_value=True),
            mock.patch.object(flash_attn_4, "_load_fa4_fwd", return_value=fake_fwd),
            mock.patch.object(
                flash_attn_4,
                "_resolve_rope_cache",
                return_value=(torch.empty((16, 128)), 128),
            ),
        ):
            self.assertTrue(
                FlashAttn4PagedShortGraphImpl.support(
                    self._make_config(is_causal=False, kv_cache_dtype=KvCacheDataType.FP8),
                    self._make_inputs(),
                )
            )
            self.assertTrue(
                FlashAttn4PagedShortGraphImpl.support(
                    self._make_config(is_causal=False, kv_cache_dtype=KvCacheDataType.BASE),
                    self._make_inputs(),
                )
            )
            # Causal stays on TRTLLMGen; eager stays on FlashInfer.
            self.assertFalse(
                FlashAttn4PagedShortGraphImpl.support(
                    self._make_config(is_causal=True), self._make_inputs()
                )
            )
            self.assertFalse(
                FlashAttn4PagedShortGraphImpl.support(
                    self._make_config(is_causal=False),
                    self._make_inputs(is_cuda_graph=False),
                )
            )
            self.assertFalse(
                FlashAttn4PagedShortGraphImpl.support(
                    self._make_config(rope_style=RopeStyle.Mrope), self._make_inputs()
                )
            )
            # FP8 KV requires BF16 compute dtype.
            self.assertFalse(
                FlashAttn4PagedShortGraphImpl.support(
                    self._make_config(
                        kv_cache_dtype=KvCacheDataType.FP8, dtype=torch.float16
                    ),
                    self._make_inputs(),
                )
            )

    def test_env_disable_switch(self) -> None:
        with (
            mock.patch.dict(os.environ, {"RTP_LLM_DISABLE_FA4_SHORT_GRAPH": "1"}),
            mock.patch.object(flash_attn_4, "triton", object()),
            mock.patch.object(flash_attn_4, "is_sm10x", return_value=True),
            mock.patch.object(flash_attn_4, "_load_fa4_fwd", return_value=mock.Mock()),
        ):
            self.assertFalse(
                FlashAttn4PagedShortGraphImpl.support(
                    self._make_config(), self._make_inputs()
                )
            )

    def test_flags_advertise_in_graph_device_metadata(self) -> None:
        self.assertTrue(FlashAttn4PagedShortGraphImpl.cuda_graph_device_metadata_only)
        self.assertTrue(FlashAttn4PagedShortGraphImpl.cuda_graph_uses_device_metadata)
        self.assertTrue(FlashAttn4PagedShortGraphImpl.cuda_graph_preparation_in_graph)
        self.assertTrue(FlashAttn4PagedShortGraphImpl.skip_host_block_table_mirror_d2h)

    def test_split_heuristic_targets_sm10x_occupancy(self) -> None:
        # L20D / B200 ~132 SMs with 8 KV heads:
        self.assertEqual(_sm10x_short_graph_num_splits(1, 8, 132), 8)
        self.assertEqual(_sm10x_short_graph_num_splits(4, 8, 132), 4)
        self.assertEqual(_sm10x_short_graph_num_splits(8, 8, 132), 2)
        self.assertEqual(_sm10x_short_graph_num_splits(16, 8, 132), 1)
        self.assertEqual(_sm10x_short_graph_num_splits(32, 8, 132), 1)
        for bad in ((0, 8, 132), (1, 0, 132), (1, 8, 0)):
            with self.assertRaises(ValueError):
                _sm10x_short_graph_num_splits(*bad)


@unittest.skipUnless(
    torch.cuda.is_available() and is_sm10x() and _load_fa4_fwd() is not None,
    "Requires SM10x GPU with FlashAttention-4 CuTe installed",
)
class FlashAttn4Sm10xGpuTest(unittest.TestCase):
    @staticmethod
    def _ref_rope(x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rope_dim: int) -> torch.Tensor:
        out = x.clone().float()
        if rope_dim <= 0:
            return out
        half = rope_dim // 2
        cs = cos_sin.index_select(0, positions.long()).float()
        cos = cs[:, :half].unsqueeze(1)
        sin = cs[:, half:rope_dim].unsqueeze(1)
        first = out[..., :half].clone()
        second = out[..., half:rope_dim].clone()
        out[..., :half] = first * cos - second * sin
        out[..., half:rope_dim] = second * cos + first * sin
        return out

    @staticmethod
    def _ref_step(
        qkv: torch.Tensor,
        kv_cache_base: torch.Tensor,
        cos_sin: torch.Tensor,
        prefix_lengths: torch.Tensor,
        input_lengths: torch.Tensor,
        block_table: torch.Tensor,
        *,
        head_num: int,
        kv_head_num: int,
        head_dim: int,
        rope_dim: int,
        page_size: int,
        query_width: int,
        is_fp8: bool,
    ) -> torch.Tensor:
        B = prefix_lengths.numel()
        ref_cache = kv_cache_base.clone()
        q_dim = head_num * head_dim
        kv_dim = kv_head_num * head_dim
        q_all = qkv[:, :q_dim].view(B, query_width, head_num, head_dim)
        k_all = qkv[:, q_dim : q_dim + kv_dim].view(B, query_width, kv_head_num, head_dim)
        v_all = qkv[:, q_dim + kv_dim :].view(B, query_width, kv_head_num, head_dim)
        scale = head_dim**-0.5
        rep = head_num // kv_head_num
        out = torch.zeros((B, query_width, head_num, head_dim), dtype=torch.bfloat16, device=qkv.device)
        for b in range(B):
            in_len = int(input_lengths[b].item())
            pref_len = int(prefix_lengths[b].item())
            if in_len <= 0:
                continue
            pos = torch.arange(pref_len, pref_len + in_len, device=qkv.device, dtype=torch.int64)
            qb = FlashAttn4Sm10xGpuTest._ref_rope(q_all[b, :in_len], cos_sin, pos, rope_dim)
            kb = FlashAttn4Sm10xGpuTest._ref_rope(k_all[b, :in_len], cos_sin, pos, rope_dim)
            vb = v_all[b, :in_len].float()
            if is_fp8:
                qb = qb.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                kb_store = kb.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                vb_store = vb.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            else:
                qb = qb.to(torch.bfloat16).float()
                kb_store = kb.to(torch.bfloat16)
                vb_store = vb.to(torch.bfloat16)
            for i in range(in_len):
                p = int(pos[i].item())
                pid = int(block_table[b, p // page_size].item())
                slot = p % page_size
                ref_cache[pid, 0, :, slot, :] = kb_store[i]
                ref_cache[pid, 1, :, slot, :] = vb_store[i]
            total_len = pref_len + in_len
            npages = (total_len + page_size - 1) // page_size
            pages = block_table[b, :npages].long()
            k_full = (
                ref_cache[pages, 0]
                .transpose(1, 2)
                .reshape(-1, kv_head_num, head_dim)[:total_len]
                .float()
                .repeat_interleave(rep, dim=1)
            )
            v_full = (
                ref_cache[pages, 1]
                .transpose(1, 2)
                .reshape(-1, kv_head_num, head_dim)[:total_len]
                .float()
                .repeat_interleave(rep, dim=1)
            )
            scores = torch.einsum("qhd,khd->hqk", qb, k_full) * scale
            probs = torch.softmax(scores, dim=-1)
            out[b, :in_len] = torch.einsum("hqk,khd->qhd", probs, v_full).to(torch.bfloat16)
        return out.view(B * query_width, head_num * head_dim)

    def _run_case(self, *, kv_cache_dtype, rope_dim: int = 128) -> None:
        device = torch.device("cuda:0")
        B, Q, Hq, Hkv, D, PS = 4, 8, 64, 8, 128, 64
        num_pages = 256
        max_pages = 32
        is_fp8 = kv_cache_dtype == KvCacheDataType.FP8
        cache_dt = torch.float8_e4m3fn if is_fp8 else torch.bfloat16

        rc = RopeConfig()
        rc.style = RopeStyle.Base if rope_dim > 0 else RopeStyle.No
        rc.dim = rope_dim
        rc.base = 8000000
        attn_cfg = SimpleNamespace(
            use_mla=False,
            is_causal=False,
            need_rope_kv_cache=True,
            kv_cache_dtype=kv_cache_dtype,
            dtype=torch.bfloat16,
            head_num=Hq,
            kv_head_num=Hkv,
            size_per_head=D,
            kernel_tokens_per_block=PS,
            max_seq_len=4096,
            gen_num_per_cycle=Q,
            softmax_extra_scale=1.0,
            q_scaling=1.0,
            rope_config=rc,
        )

        torch.manual_seed(42)
        prefix_d = torch.tensor([120, 512, 0, 260], dtype=torch.int32, device=device)
        input_d = torch.tensor([Q, Q, 0, Q], dtype=torch.int32, device=device)
        pt_d = (
            torch.arange(B * max_pages, dtype=torch.int32, device=device).view(B, max_pages)
            % num_pages
        )
        attn_inputs = SimpleNamespace(
            is_prefill=True,
            is_cuda_graph=True,
            input_lengths=torch.full((B,), Q, dtype=torch.int32),
            prefix_lengths=torch.full((B,), 64, dtype=torch.int32),
            input_lengths_device=input_d,
            prefix_lengths_device=prefix_d,
            kv_cache_kernel_block_id_device=pt_d,
            cache_store_inputs=None,
        )

        self.assertTrue(FlashAttn4PagedShortGraphImpl.support(attn_cfg, attn_inputs))
        impl = FlashAttn4PagedShortGraphImpl(attn_cfg, attn_inputs)

        qkv = torch.randn((B * Q, (Hq + 2 * Hkv) * D), dtype=torch.bfloat16, device=device) * 0.4
        kv_base_init = (
            torch.randn((num_pages, 2, Hkv, PS, D), dtype=torch.bfloat16, device=device) * 0.4
        ).to(cache_dt)
        kv_base = kv_base_init.clone()
        kv_cache = SimpleNamespace(kv_cache_base=kv_base)

        # Warmup eager forward & validate numerical match vs FP32 reference.
        out = impl.forward(qkv, kv_cache)
        torch.cuda.synchronize()
        ref = self._ref_step(
            qkv,
            kv_base_init,
            impl._dummy_cos_sin,
            prefix_d,
            input_d,
            pt_d,
            head_num=Hq,
            kv_head_num=Hkv,
            head_dim=D,
            rope_dim=rope_dim,
            page_size=PS,
            query_width=Q,
            is_fp8=is_fp8,
        )
        out_4d = out.view(B, Q, Hq, D)
        ref_4d = ref.view(B, Q, Hq, D)
        tol = 0.03 if is_fp8 else 0.005
        active_diff = (out_4d[[0, 1, 3]].float() - ref_4d[[0, 1, 3]].float()).abs().max().item()
        self.assertLess(active_diff, tol, f"active diff too large: {active_diff}")
        self.assertFalse(torch.isnan(out_4d[2]).any().item())

        # Capture CUDA Graph, then mutate device metadata in-place and replay with ZERO prepare!
        kv_base.copy_(kv_base_init)
        impl.forward(qkv, kv_cache)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = impl.forward(qkv, kv_cache)

        # Dynamic replay with different lengths, different padded slot, shifted page table, ZERO host plan!
        kv_base.copy_(kv_base_init)
        prefix_d.copy_(torch.tensor([300, 64, 900, 0], dtype=torch.int32, device=device))
        input_d.copy_(torch.tensor([Q, Q, Q, 0], dtype=torch.int32, device=device))
        pt_d.copy_(
            (torch.arange(B * max_pages, dtype=torch.int32, device=device).view(B, max_pages) + 5)
            % num_pages
        )
        impl.prepare_cuda_graph(attn_inputs)  # no-op
        graph.replay()
        torch.cuda.synchronize()

        ref_g = self._ref_step(
            qkv,
            kv_base_init,
            impl._dummy_cos_sin,
            prefix_d,
            input_d,
            pt_d,
            head_num=Hq,
            kv_head_num=Hkv,
            head_dim=D,
            rope_dim=rope_dim,
            page_size=PS,
            query_width=Q,
            is_fp8=is_fp8,
        )
        out_g4 = out_g.view(B, Q, Hq, D)
        ref_g4 = ref_g.view(B, Q, Hq, D)
        diff_g = (out_g4[[0, 1, 2]].float() - ref_g4[[0, 1, 2]].float()).abs().max().item()
        self.assertLess(diff_g, tol, f"graph replay diff too large: {diff_g}")
        self.assertFalse(torch.isnan(out_g4[3]).any().item())

    def test_bf16_full_rope_and_cuda_graph_replay(self) -> None:
        self._run_case(kv_cache_dtype=KvCacheDataType.BASE, rope_dim=128)

    def test_fp8_full_rope_and_cuda_graph_replay(self) -> None:
        self._run_case(kv_cache_dtype=KvCacheDataType.FP8, rope_dim=128)

    def test_fp8_partial_rope_and_cuda_graph_replay(self) -> None:
        self._run_case(kv_cache_dtype=KvCacheDataType.FP8, rope_dim=64)

    def test_bf16_no_rope_and_cuda_graph_replay(self) -> None:
        self._run_case(kv_cache_dtype=KvCacheDataType.BASE, rope_dim=0)


if __name__ == "__main__":
    unittest.main()
