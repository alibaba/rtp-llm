"""FlashMLA sparse FP8 decode layout acceptance tests."""

from __future__ import annotations

import unittest
from typing import Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8.test.fp8_test_utils import alloc_hca_kv_cache

HEAD_DIM, NOPE_DIM, NUM_HEADS, TOPK, FP8_MAX = 512, 448, 64, 128, 448.0
COMPRESSOR_ENTRIES, SWA_ENTRIES = (1, 2, 32, 64), (128, 130, 132, 134)


def _pack_model1_fp8_cache(kv_bf16: torch.Tensor, epb: int) -> torch.Tensor:
    num_tokens = int(kv_bf16.shape[0])
    num_blocks = (num_tokens + epb - 1) // epb
    _, backing = alloc_hca_kv_cache(num_blocks, epb, kv_bf16.device)
    kv_fp32 = kv_bf16.to(torch.float32)
    nope_chunks, scale_chunks = [], []
    for start in range(0, NOPE_DIM, 64):
        tile = kv_fp32[:, start : start + 64]
        exponent = torch.ceil(
            torch.log2(
                torch.clamp(tile.abs().max(dim=-1, keepdim=True).values, min=1e-4)
                / FP8_MAX
            )
        )
        nope_chunks.append(
            torch.clamp(tile / torch.exp2(exponent), -FP8_MAX, FP8_MAX)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        scale_chunks.append(
            torch.clamp(exponent.squeeze(-1) + 127, 0, 255).to(torch.uint8)
        )
    nope_bytes = torch.cat(nope_chunks, dim=-1).contiguous()
    scale_bytes = torch.zeros(num_tokens, 8, dtype=torch.uint8, device=kv_bf16.device)
    scale_bytes[:, : len(scale_chunks)] = torch.stack(scale_chunks, dim=-1)
    rope_bytes = (
        kv_bf16[:, NOPE_DIM:].contiguous().view(torch.uint8).reshape(num_tokens, 128)
    )
    for slot in range(num_tokens):
        blk, pos = slot // epb, slot % epb
        backing[blk, pos * 576 : pos * 576 + NOPE_DIM].copy_(nope_bytes[slot])
        backing[blk, pos * 576 + NOPE_DIM : (pos + 1) * 576].copy_(rope_bytes[slot])
        backing[blk, epb * 576 + pos * 8 : epb * 576 + (pos + 1) * 8].copy_(
            scale_bytes[slot]
        )
    stride = int(backing.stride(0))
    return backing.as_strided((num_blocks, epb, 584), (stride, 584, 1)).unsqueeze(-2)


def _call_flash_mla(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    *,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    from rtp_llm.models_py.utils.flash_mla_legacy import (  # type: ignore[import-not-found]
        flash_mla_with_kvcache,
        get_mla_metadata,
    )

    bsz, q_len, num_heads, _ = q.shape
    sched_meta, _ = get_mla_metadata(
        cache_seqlens=None,
        num_q_tokens_per_head_k=bsz * q_len * num_heads,
        topk=indices.shape[-1],
        num_heads_q=num_heads,
        num_heads_k=1,
        is_fp8_kvcache=True,
    )
    out, _ = flash_mla_with_kvcache(
        q=q,
        k_cache=k_cache,
        block_table=None,
        head_dim_v=HEAD_DIM,
        cache_seqlens=None,
        tile_scheduler_metadata=sched_meta,
        num_splits=None,
        is_fp8_kvcache=True,
        indices=indices,
        softmax_scale=HEAD_DIM**-0.5,
        topk_length=None,
        attn_sink=torch.zeros(num_heads, dtype=torch.float32, device=q.device),
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=None,
    )
    torch.cuda.synchronize()
    return out


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class FlashMlaDecodeKernelLayoutTest(unittest.TestCase):
    def setUp(self) -> None:
        import rtp_llm.models_py.utils.flash_mla_legacy  # noqa: F401

        torch.manual_seed(20240527)

    def test_swa_padded_stride_entries(self) -> None:
        for ring_entries in SWA_ENTRIES:
            for bsz, q_len, num_blocks, topk in (
                (1, 1, 3, 64),
                (2, 1, 4, TOPK),
                (2, 2, 5, 64),
            ):
                with self.subTest(
                    ring_entries=ring_entries,
                    bsz=bsz,
                    q_len=q_len,
                    num_blocks=num_blocks,
                    topk=topk,
                ):
                    q = torch.randn(
                        bsz,
                        q_len,
                        NUM_HEADS,
                        HEAD_DIM,
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    _, backing = alloc_hca_kv_cache(
                        num_blocks, ring_entries, torch.device("cuda")
                    )
                    swa_cache = backing.as_strided(
                        (num_blocks, ring_entries, 584),
                        (int(backing.stride(0)), 584, 1),
                    ).unsqueeze(-2)
                    out = _call_flash_mla(
                        q,
                        swa_cache,
                        torch.randint(
                            0,
                            num_blocks * ring_entries,
                            (bsz, q_len, topk),
                            dtype=torch.int32,
                            device="cuda",
                        ),
                    )
                    self.assertEqual(
                        tuple(out.shape), (bsz, q_len, NUM_HEADS, HEAD_DIM)
                    )
                    self.assertTrue(torch.isfinite(out).all().item())

    def test_dual_pool_layouts_are_result_consistent(self) -> None:
        q = torch.randn(1, 1, NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        swa_kv = torch.randn(134, HEAD_DIM, dtype=torch.bfloat16, device="cuda") * 0.5
        cmp_kv = torch.randn(TOPK, HEAD_DIM, dtype=torch.bfloat16, device="cuda") * 0.5
        swa_idx = torch.cat(
            [
                torch.arange(0, TOPK - 4, dtype=torch.int32, device="cuda"),
                torch.tensor([128, 129, 132, 133], dtype=torch.int32, device="cuda"),
            ]
        ).view(1, 1, TOPK)
        cmp_idx = torch.arange(TOPK - 1, -1, -1, dtype=torch.int32, device="cuda").view(
            1, 1, TOPK
        )
        run = lambda ce, re: _call_flash_mla(
            q,
            _pack_model1_fp8_cache(swa_kv, re),
            swa_idx,
            extra_k_cache=_pack_model1_fp8_cache(cmp_kv, ce),
            extra_indices=cmp_idx,
        )
        baseline = run(32, 128).detach().clone()
        self.assertTrue(
            torch.isfinite(baseline).all().item()
            and baseline.float().abs().max().item() > 0.0
        )
        for ce in COMPRESSOR_ENTRIES:
            for re in SWA_ENTRIES:
                with self.subTest(compressed_entries=ce, ring_entries=re):
                    out = run(ce, re)
                    self.assertEqual(tuple(out.shape), (1, 1, NUM_HEADS, HEAD_DIM))
                    self.assertTrue(
                        torch.isfinite(out).all().item()
                        and out.float().abs().max().item() > 0.0
                    )
                    torch.testing.assert_close(out, baseline, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
