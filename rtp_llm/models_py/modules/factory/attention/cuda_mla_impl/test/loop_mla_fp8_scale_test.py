import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
    flashmla_sparse_cp_impl,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
    SparseMlaFp8Op,
    SparseMlaImpl,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_mla_cp import (
    upconvert_contiguous_mla_rows,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
    MlaKVCacheWriteOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.rope_emb_new import (
    NewMlaRotaryEmbeddingOp,
)
from rtp_llm.models_py.triton_kernels.sparse_mla import cp_cache_fusion
from rtp_llm.models_py.triton_kernels.sparse_mla.fused_qk_rope_cat_cache_mla import (
    fused_qk_rope_cat_cache_mla,
)
from rtp_llm.ops import KvCacheDataType
from rtp_llm.ops.compute_ops import LayerKVCache

PAGE_SIZE = 64
ROW_BYTES = 656
KV_LORA = 512
ROPE_DIM = 64
NUM_HEADS = 64
TOPK = 128


def _replicated_cp_write_op(writer, restore, slots):
    op = object.__new__(flashmla_sparse_cp_impl.SparseMlaFp8CPOp)
    op.kv_cache_sharded = False
    op.rank_major_slot_mapping = None
    op.kv_restore_unpad_indices = restore
    op.mla_params = SimpleNamespace(slot_mapping=slots)
    op.kv_cache_write_op = writer
    return op


class LoopMlaFp8ScaleRoutingTest(unittest.TestCase):
    def test_replicated_cp_routes_both_scale_modes_to_indexed_writer(self):
        compressed = torch.empty((2, KV_LORA), dtype=torch.bfloat16)
        rotary = torch.empty((2, ROPE_DIM), dtype=torch.bfloat16)
        restore = torch.tensor([1, 0], dtype=torch.int32)
        slots = torch.tensor([1, 2], dtype=torch.int64)
        packed = torch.empty((1, PAGE_SIZE, ROW_BYTES), dtype=torch.uint8)
        cache = SimpleNamespace(kv_cache_base=packed)
        for power_of_two_scales in (False, True):
            with self.subTest(power_of_two_scales=power_of_two_scales):
                writer = SimpleNamespace(
                    kv_cache_type="fp8_ds_mla",
                    power_of_two_scales=power_of_two_scales,
                    forward=Mock(),
                )
                op = _replicated_cp_write_op(writer, restore, slots)
                with (
                    patch.object(
                        flashmla_sparse_cp_impl, "cp_opt_enabled", return_value=True
                    ),
                    patch.object(
                        cp_cache_fusion, "try_indexed_cache_write", return_value=True
                    ) as indexed,
                ):
                    op._write_gathered_kv(compressed, rotary, cache)
                indexed.assert_called_once_with(
                    compressed,
                    rotary,
                    restore,
                    slots,
                    packed,
                    power_of_two_scales=power_of_two_scales,
                )
                writer.forward.assert_not_called()


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "requires SM10x paged two-bank FlashMLA",
)
class LoopMlaFp8ScaleTest(unittest.TestCase):
    def setUp(self):
        self.writer = MlaKVCacheWriteOp(KvCacheDataType.FP8, power_of_two_scales=True)
        self.impl = object.__new__(SparseMlaImpl)
        self.impl.fmha_impl = SparseMlaFp8Op(
            NUM_HEADS, KV_LORA, ROPE_DIM, 128, PAGE_SIZE, 1 / math.sqrt(576), TOPK
        )
        self.impl.kv_lora_rank = KV_LORA
        self.impl._loop_bank_sched_meta = {}
        self.slots = torch.tensor([64, 65], device="cuda", dtype=torch.int64)
        self.indices = torch.full((1, TOPK), -1, device="cuda", dtype=torch.int32)
        self.indices[0, :2] = self.slots

    def empty_cache(self):
        cache = LayerKVCache()
        cache.kv_cache_base = torch.zeros(
            (2, PAGE_SIZE, ROW_BYTES), device="cuda", dtype=torch.uint8
        )
        return cache

    def write(self, cache, compressed, rotary):
        self.writer.forward(
            compressed,
            rotary,
            cache,
            SimpleNamespace(slot_mapping=self.slots),
        )

    def upconvert(self, global_cache, swa_cache):
        packed = torch.empty(
            (1, PAGE_SIZE, ROW_BYTES), device="cuda", dtype=torch.uint8
        )
        packed[0, :2].copy_(global_cache.kv_cache_base[1, :2])
        packed[0, 2:4].copy_(swa_cache.kv_cache_base[1, :2])
        target = torch.empty((4, 576), device="cuda", dtype=torch.bfloat16)
        upconvert_contiguous_mla_rows(packed, target)
        return target

    def attend(self, query, global_cache, swa_cache):
        return self.impl._attend_loop_banks(
            query,
            global_cache.kv_cache_base,
            swa_cache.kv_cache_base,
            self.indices,
            self.indices,
        )

    def test_replicated_cp_indexed_write_matches_native_fp8_layout(self):
        amplitudes = torch.tensor(
            [
                [3.0, 5.0, 0.0, 448.0],
                [5.0, -3.0, 7.0, 224.0],
                [3.0, 0.0, -5.0, 896.0],
                [-5.0, 7.0, 3.0, 0.0],
            ],
            device="cuda",
            dtype=torch.bfloat16,
        )
        # CP splits gathered packed rows without making each half contiguous.
        gathered = torch.empty(
            (4, KV_LORA + ROPE_DIM), device="cuda", dtype=torch.bfloat16
        )
        compressed, rotary = gathered.split((KV_LORA, ROPE_DIM), dim=1)
        compressed.copy_(amplitudes.repeat_interleave(128, dim=1))
        compressed[:, 1::2].mul_(0.25)
        rotary.copy_(
            (torch.arange(rotary.numel(), device="cuda").reshape_as(rotary) - 64) / 16
        )
        restore = torch.tensor([1, 0, -1, 2], device="cuda", dtype=torch.int32)
        slots = torch.tensor(
            [PAGE_SIZE - 1, -1, PAGE_SIZE, PAGE_SIZE + 7],
            device="cuda",
            dtype=torch.int64,
        )
        selected = slots >= 0
        active_slots = slots[selected]
        touched = torch.zeros(2 * PAGE_SIZE, device="cuda", dtype=torch.bool)
        touched[active_slots] = True
        restored_ckv, restored_rotary = compressed[restore], rotary[restore]
        raw_scales = (
            amplitudes[restore[selected]].abs().float() * (1.0 / 448.0)
        ).clamp_min(torch.finfo(torch.float32).tiny)
        rounded_scales = torch.exp2(torch.ceil(torch.log2(raw_scales)))
        self.assertTrue(torch.ne(raw_scales, rounded_scales).any().item())
        sentinel = 0xA5
        for power_of_two_scales in (False, True):
            with self.subTest(power_of_two_scales=power_of_two_scales):
                writer = MlaKVCacheWriteOp(
                    KvCacheDataType.FP8, power_of_two_scales=power_of_two_scales
                )
                actual, native = self.empty_cache(), self.empty_cache()
                actual.kv_cache_base.fill_(sentinel)
                native.kv_cache_base.fill_(sentinel)
                op = _replicated_cp_write_op(writer, restore, slots)
                writer.forward(restored_ckv, restored_rotary, native, op.mla_params)
                with (
                    patch.object(
                        flashmla_sparse_cp_impl, "cp_opt_enabled", return_value=True
                    ),
                    patch.object(
                        writer,
                        "forward",
                        side_effect=AssertionError("Indexed CP write fell back"),
                    ),
                ):
                    op._write_gathered_kv(compressed, rotary, actual)
                actual_flat = actual.kv_cache_base.reshape(-1, ROW_BYTES)
                written = actual_flat[active_slots]
                native_rows = native.kv_cache_base.reshape(-1, ROW_BYTES)[active_slots]
                self.assertTrue(torch.eq(actual_flat[~touched], sentinel).all().item())
                # E4M3 values and BF16 RoPE must match the CUDA writer bitwise.
                torch.testing.assert_close(
                    written[:, :512], native_rows[:, :512], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    written[:, 528:], native_rows[:, 528:], rtol=0, atol=0
                )
                scales = written[:, 512:528].view(torch.float32)
                native_scales = native_rows[:, 512:528].view(torch.float32)
                expected = rounded_scales if power_of_two_scales else raw_scales
                torch.testing.assert_close(scales, expected, rtol=0, atol=0)
                # Native legacy uses division while indexed legacy multiplies
                # by a reciprocal. Rounded power-of-two scales must be exact.
                torch.testing.assert_close(
                    scales,
                    native_scales,
                    rtol=0 if power_of_two_scales else 1e-6,
                    atol=0,
                )

    def test_requantizes_non_power_of_two_input_before_both_readers(self):
        global_cache, swa_cache = self.empty_cache(), self.empty_cache()
        g = torch.full((2, KV_LORA), 3.0, device="cuda", dtype=torch.bfloat16)
        s = torch.full_like(g, 5.0)
        rotary = torch.zeros((2, ROPE_DIM), device="cuda", dtype=torch.bfloat16)
        query = torch.zeros((1, NUM_HEADS, 576), device="cuda", dtype=torch.bfloat16)
        self.write(global_cache, g, rotary)
        self.write(swa_cache, s, rotary)

        decoded = self.upconvert(global_cache, swa_cache)
        torch.testing.assert_close(
            decoded[:, :KV_LORA], torch.cat((g, s)), atol=0, rtol=0
        )
        result = self.attend(query, global_cache, swa_cache)
        torch.testing.assert_close(result, torch.full_like(result, 4), atol=0, rtol=0)

    def test_random_rotated_values_match_cp_sparse_reader_and_graph_replay(self):
        from flash_mla import flash_mla_sparse_fwd

        generator = torch.Generator(device="cuda").manual_seed(1917)

        def rand(shape):
            return torch.randn(shape, device="cuda", generator=generator)

        pos = torch.tensor([19, 20], device="cuda", dtype=torch.int32)
        theta = 10000.0 ** (-torch.arange(32, device="cuda") / 32)
        phase = torch.arange(21, device="cuda")[:, None] * theta[None, :]
        cos_sin = torch.cat((phase.cos(), phase.sin()), dim=1)
        rotary_op = NewMlaRotaryEmbeddingOp(cos_sin, is_neox_style=True)
        amplitudes = torch.tensor([0.03, 0.5, 2.0, 5.0], device="cuda")
        g = (rand((2, 4, 128)) * amplitudes[None, :, None]).flatten(1).bfloat16()
        s = (
            (rand((2, 4, 128)) * amplitudes.flip(0)[None, :, None])
            .flatten(1)
            .bfloat16()
        )
        g[0, :128] = 0
        rope_global = rand((2, ROPE_DIM)).bfloat16()
        rope_window = rand((2, ROPE_DIM)).bfloat16()
        raw_query = (rand((2, NUM_HEADS, 576)) * 0.4).bfloat16()
        global_cache, swa_cache = self.empty_cache(), self.empty_cache()
        torch_global, triton_swa = self.empty_cache(), self.empty_cache()

        def forward():
            q_global, k_global = raw_query.clone(), rope_global.clone()
            fused_qk_rope_cat_cache_mla(
                q_global,
                g,
                k_global,
                global_cache.kv_cache_base,
                self.slots,
                pos,
                cos_sin,
                KV_LORA,
                ROPE_DIM,
                is_neox_style=True,
                kv_cache_type=self.writer.kv_cache_type,
                power_of_two_scales=self.writer.power_of_two_scales,
            )
            q_window, k_window = raw_query.clone(), rope_window.clone()
            rotary_op.forward(
                q_window[:, :, KV_LORA:],
                k_window,
                SimpleNamespace(positions_d=pos),
            )
            self.write(swa_cache, s, k_window)
            return (
                self.attend(q_window[1:], global_cache, swa_cache),
                q_window,
                q_global,
            )

        def check(result, query, fused_query):
            # The independent RoPE paths can differ by a BF16 rounding on rotation.
            torch.testing.assert_close(query, fused_query, atol=0.008, rtol=0.008)
            self.write(torch_global, g, rope_global)
            # Compare all four E4M3 tiles and their FP32 scales across writers.
            norope_bytes = KV_LORA + 16
            torch.testing.assert_close(
                global_cache.kv_cache_base[1, :2, :norope_bytes],
                torch_global.kv_cache_base[1, :2, :norope_bytes],
                atol=0,
                rtol=0,
            )
            q_tmp, k_tmp = raw_query.clone(), rope_window.clone()
            fused_qk_rope_cat_cache_mla(
                q_tmp,
                s,
                k_tmp,
                triton_swa.kv_cache_base,
                self.slots,
                pos,
                cos_sin,
                KV_LORA,
                ROPE_DIM,
                is_neox_style=True,
                kv_cache_type=self.writer.kv_cache_type,
                power_of_two_scales=True,
            )
            torch.testing.assert_close(
                swa_cache.kv_cache_base[1, :2, :norope_bytes],
                triton_swa.kv_cache_base[1, :2, :norope_bytes],
                atol=0,
                rtol=0,
            )

            kv = self.upconvert(global_cache, swa_cache)
            self.assertTrue(torch.isfinite(kv).all().item())
            self.assertTrue(torch.count_nonzero(kv[:, KV_LORA:]).item())
            joint = torch.full((1, 1, 2 * TOPK), -1, device="cuda", dtype=torch.int32)
            joint[0, 0, :4] = torch.arange(4, device="cuda")
            query = query[1:].contiguous()
            scale = self.impl.fmha_impl.scale
            expected, _, _ = flash_mla_sparse_fwd(
                query, kv.unsqueeze(1), joint, scale, d_v=KV_LORA
            )
            logits = torch.einsum("qhd,kd->qhk", query.float(), kv.float()) * scale
            dense = logits.softmax(-1) @ kv[:, :KV_LORA].float()
            torch.testing.assert_close(expected.float(), dense, atol=0.025, rtol=0.015)
            torch.testing.assert_close(result, expected, atol=0.025, rtol=0.015)
            # Incorrectly collapsing the same two logical positions across banks
            # must produce a different result for this input.
            global_only = logits[..., :2].softmax(-1) @ kv[:2, :KV_LORA].float()
            self.assertGreater((dense - global_only).abs().max().item(), 0.1)

        check(*forward())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward()

        # Replay with changed Q and both changed KV banks in the same addresses.
        raw_query.copy_((rand(raw_query.shape) * 0.35).bfloat16())
        g.mul_(0.625)
        s.mul_(1.375)
        graph.replay()
        check(*captured)


if __name__ == "__main__":
    unittest.main()
