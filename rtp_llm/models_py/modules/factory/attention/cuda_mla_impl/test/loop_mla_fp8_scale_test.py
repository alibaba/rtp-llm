import math
import platform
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
    round_mla_query_to_unit_fp8_,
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
    def test_v32_worker_rejects_unsupported_platforms_and_sm90_local_heads(self):
        from rtp_llm.models_py.utils import flash_mla_v32

        with (
            patch.object(flash_mla_v32.platform, "machine", return_value="aarch64"),
            patch.object(torch.version, "cuda", "13.0"),
            self.assertRaisesRegex(RuntimeError, "CUDA13 x86"),
        ):
            flash_mla_v32.load_v32_sparse_decode(16)
        with (
            patch.object(flash_mla_v32.platform, "machine", return_value="x86_64"),
            patch.object(torch.version, "cuda", "13.0"),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            self.assertRaisesRegex(RuntimeError, "64 or 128 local heads"),
        ):
            flash_mla_v32.load_v32_sparse_decode(16)

    def test_replicated_cp_routes_all_scale_modes_to_indexed_writer(self):
        compressed = torch.empty((2, KV_LORA), dtype=torch.bfloat16)
        rotary = torch.empty((2, ROPE_DIM), dtype=torch.bfloat16)
        restore = torch.tensor([1, 0], dtype=torch.int32)
        slots = torch.tensor([1, 2], dtype=torch.int64)
        packed = torch.empty((1, PAGE_SIZE, ROW_BYTES), dtype=torch.uint8)
        cache = SimpleNamespace(kv_cache_base=packed)
        for power_of_two_scales, unit_fp8_scales in (
            (False, False),
            (True, False),
            (False, True),
        ):
            with self.subTest(
                power_of_two_scales=power_of_two_scales,
                unit_fp8_scales=unit_fp8_scales,
            ):
                writer = SimpleNamespace(
                    kv_cache_type="fp8_ds_mla",
                    power_of_two_scales=power_of_two_scales,
                    unit_fp8_scales=unit_fp8_scales,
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
                    unit_fp8_scales=unit_fp8_scales,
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

    def test_unit_fp8_query_and_cache_writers_match_direct_cast(self):
        generator = torch.Generator(device="cuda").manual_seed(559)

        def rand(shape):
            return torch.randn(shape, device="cuda", generator=generator).bfloat16()

        ck = rand((3, KV_LORA)) * 0.03
        ck[0, :128] = 0
        kr = rand((3, ROPE_DIM)) * 0.1
        q = rand((3, NUM_HEADS, KV_LORA + ROPE_DIM)) * 0.35
        slots = torch.tensor([63, 64, -1], device="cuda", dtype=torch.int64)
        positions = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
        angles = torch.tensor([0.0, 0.25, 0.5], device="cuda")[:, None].expand(-1, 32)
        cos_sin = torch.cat((angles.cos(), angles.sin()), dim=1)
        fused = self.empty_cache()
        unfused = self.empty_cache()
        indexed = self.empty_cache()
        for cache in (fused, unfused, indexed):
            cache.kv_cache_base.fill_(17)

        fused_qk_rope_cat_cache_mla(
            q[..., KV_LORA - 192 :].contiguous(),
            ck,
            kr,
            fused.kv_cache_base,
            slots,
            positions,
            cos_sin,
            KV_LORA,
            ROPE_DIM,
            is_neox_style=False,
            kv_cache_type="fp8_ds_mla",
            unit_fp8_scales=True,
        )
        writer = MlaKVCacheWriteOp(KvCacheDataType.FP8, unit_fp8_scales=True)
        writer.forward(ck, kr, unfused, SimpleNamespace(slot_mapping=slots))
        restore = torch.tensor([-2, 0, 2], dtype=torch.int32, device="cuda")
        reversed_slots = torch.tensor([64, 63, -1], dtype=torch.int64, device="cuda")
        self.assertTrue(
            cp_cache_fusion.try_indexed_cache_write(
                ck,
                kr,
                restore,
                reversed_slots,
                indexed.kv_cache_base,
                unit_fp8_scales=True,
            )
        )
        self.assertTrue(torch.equal(fused.kv_cache_base, unfused.kv_cache_base))
        self.assertTrue(torch.equal(indexed.kv_cache_base, unfused.kv_cache_base))

        memory = fused.kv_cache_base.flatten(0, 1)
        rows = memory.index_select(0, slots[:2])
        expected_latent = ck[:2].to(torch.float8_e4m3fn)
        self.assertTrue(torch.equal(rows[:, :512], expected_latent.view(torch.uint8)))
        scales = rows[:, 512:528].contiguous().view(torch.float32)
        self.assertTrue(torch.equal(scales, torch.ones_like(scales)))
        expected_rope = kr[:2].to(torch.float8_e4m3fn).to(torch.bfloat16)
        stored_rope = rows[:, 528:].contiguous().view(torch.bfloat16)
        self.assertTrue(torch.equal(stored_rope, expected_rope))
        self.assertTrue(torch.all(memory[:63] == 17).item())
        self.assertTrue(torch.all(memory[65:] == 17).item())
        padded = self.empty_cache().kv_cache_base
        padded[0, :2].copy_(rows)
        upconverted = torch.empty(
            (2, KV_LORA + ROPE_DIM), dtype=torch.bfloat16, device="cuda"
        )
        upconvert_contiguous_mla_rows(padded, upconverted)
        expected_kv = torch.cat(
            (expected_latent.to(torch.bfloat16), expected_rope), dim=-1
        )
        self.assertTrue(torch.equal(upconverted, expected_kv))

        original = q.clone()
        expected_q = q.to(torch.float8_e4m3fn).to(torch.bfloat16)
        address = q.data_ptr()
        round_mla_query_to_unit_fp8_(q)
        self.assertEqual(q.data_ptr(), address)
        self.assertTrue(torch.equal(q, expected_q))
        self.assertFalse(torch.equal(q, original))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            round_mla_query_to_unit_fp8_(q)
        q.copy_(original * 0.73)
        expected_replay = q.to(torch.float8_e4m3fn).to(torch.bfloat16)
        graph.replay()
        self.assertEqual(q.data_ptr(), address)
        self.assertTrue(torch.equal(q, expected_replay))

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

    @unittest.skipUnless(
        platform.machine() == "x86_64"
        and (torch.version.cuda or "").startswith("13.")
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 3),
        "isolated V3.2 reader is packaged for CUDA13 x86",
    )
    def test_native_v32_reads_arbitrary_scales_in_g_s_and_replicated_cp(self):
        from flash_mla import get_mla_metadata
        from rtp_llm.models_py.utils.flash_mla_v32 import load_v32_sparse_decode

        decode = load_v32_sparse_decode(NUM_HEADS)
        self.impl.fmha_impl.glm54_v32_decode = decode
        self.writer = MlaKVCacheWriteOp(KvCacheDataType.FP8)
        g, s = self.empty_cache(), self.empty_cache()
        g_rows = torch.full((2, KV_LORA), 3.0, device="cuda", dtype=torch.bfloat16)
        s_rows = torch.full_like(g_rows, 5.0)
        rope = torch.zeros((2, ROPE_DIM), device="cuda", dtype=torch.bfloat16)
        q = torch.zeros((1, NUM_HEADS, 576), device="cuda", dtype=torch.bfloat16)
        self.write(g, g_rows, rope)
        self.write(s, s_rows, rope)

        self.impl.fmha_impl._sched_meta = get_mla_metadata()[0]
        single = self.impl.fmha_impl._forward_with_kvcache(
            q, g.kv_cache_base, self.indices.unsqueeze(1), 0, self.indices.unsqueeze(1)
        )
        dual = self.attend(q, g, s)
        torch.testing.assert_close(single, torch.full_like(single, 3), rtol=0, atol=0.02)
        torch.testing.assert_close(dual, torch.full_like(dual, 4), rtol=0, atol=0.02)

        cp = object.__new__(flashmla_sparse_cp_impl.SparseMlaFp8CPOp)
        cp.glm54_v32_decode = decode
        cp.num_heads = NUM_HEADS
        cp.kv_lora_rank = KV_LORA
        cp.top_k = TOPK
        cp.scale = self.impl.fmha_impl.scale
        cp.use_cuda_graph = False
        cp.kv_cache_sharded = False
        cp._convert_topk_indices_to_global = lambda _: self.indices.unsqueeze(1)
        cp._refresh_fp8_kernel_metadata(1)
        actual = cp._attend_with_kvcache(q, g, self.indices, 0)
        torch.testing.assert_close(single, actual, rtol=0, atol=0)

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


class Glm54PackedAttentionIndicesTest(unittest.TestCase):
    def test_forward_reads_fresh_bf16_only_for_an_entire_no_prefix_batch(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
            flashmla_sparse_impl as mla,
        )

        dtype = torch.bfloat16
        q = torch.zeros(3, 64, 256, dtype=dtype)
        q_absorbed = torch.zeros(3, 64, 576, dtype=dtype)
        k = torch.full((3, 512), 0.34765625, dtype=dtype)
        rope = torch.full((3, 64), 0.15234375, dtype=dtype)
        topk = torch.tensor([[0, -1], [0, -1], [0, 1]], dtype=torch.int32)
        expected_slots = [[0, -1], [1, -1], [1, 2]]
        params = SimpleNamespace(
            batch_indice_d=torch.tensor([0, 1, 1]),
            qo_indptr_d=torch.tensor([0, 1, 3]),
            slot_mapping=torch.arange(3),
        )
        kv = SimpleNamespace(kv_cache_base=torch.empty(1, 64, 656, dtype=torch.uint8))
        op = SparseMlaFp8Op(64, 512, 64, 192, 64, 1.0, 2048)
        op.glm54_packed_attention = Mock()
        op.glm54_packed_attention.attend.return_value = torch.empty(3, 64, 512)
        op._convert_topk_indices_to_global = Mock(return_value=topk.unsqueeze(1))
        impl = object.__new__(SparseMlaImpl)
        impl.fmha_impl = op
        impl.fmha_params = impl.rope_params = params
        impl.nope_head_dim, impl.kv_lora_rank = 192, 512
        impl._fuse_qk_rope_cat_cache_mla = False
        impl.rope_impl = Mock()
        impl.kv_cache_write_op = Mock()
        impl._apply_input_bmm = Mock(return_value=q_absorbed)
        impl._apply_output_bmm = lambda output, _: output
        impl.write_cache_store_impl = None

        for prefix_lengths in ([0, 0], [0, 4]):
            with self.subTest(prefix_lengths=prefix_lengths):
                impl.attn_inputs = SimpleNamespace(
                    is_prefill=True, prefix_lengths=torch.tensor(prefix_lengths)
                )
                op.plan(params, None, impl.attn_inputs)
                with (
                    patch.object(mla.common, "apply_write_cache_store"),
                    patch.object(
                        mla, "flashmla_bf16_bank",
                        return_value=(torch.empty(3, 64, 512), None),
                    ) as fresh,
                ):
                    impl.forward(q, k, rope, kv, 0, topk)
                impl.kv_cache_write_op.forward.assert_called_with(
                    k, rope, kv, params, slot_mapping_override=None
                )
                if any(prefix_lengths):
                    fresh.assert_not_called()
                    args, kwargs = op.glm54_packed_attention.attend.call_args
                    self.assertIs(args[1], kv.kv_cache_base)
                    self.assertFalse(kwargs["decode_phase"])
                else:
                    fresh.assert_called_once()
                    args = fresh.call_args.args
                    self.assertIs(args[0], q_absorbed)
                    torch.testing.assert_close(
                        args[1].squeeze(1), torch.cat((k, rope), dim=-1), atol=0, rtol=0
                    )
                    self.assertEqual(args[2].tolist(), expected_slots)
                    op.glm54_packed_attention.attend.assert_not_called()

    def test_replicated_cp_fresh_forward_restores_rank_major_bf16_rows(self):
        op = object.__new__(flashmla_sparse_cp_impl.SparseMlaFp8CPOp)
        op.glm54_packed_attention = Mock()
        op.glm54_fresh_prefill = True
        op.kv_cache_sharded = False
        op.kv_restore_unpad_indices = torch.tensor([1, 3, 0])
        op.total_local_ids = torch.arange(2)
        op.total_local_ids_is_identity = True
        op.precomputed_req_ids = torch.tensor([0, 1])
        op.mla_params = SimpleNamespace(
            prefill_ragged_kv_len_indptr_d=torch.tensor([0, 1, 3], dtype=torch.int32)
        )
        op.scale = 0.0625
        op.write_gathered_kv = Mock()
        q = torch.zeros(2, 64, 576, dtype=torch.bfloat16)
        rank_major = (
            torch.arange(4, dtype=torch.bfloat16).div(7).view(4, 1).expand(4, 576)
        ).contiguous()
        topk = torch.tensor([[0, -1], [0, 1]], dtype=torch.int32)
        expected_output = torch.zeros(2, 64, 512)
        with (
            patch.object(flashmla_sparse_cp_impl, "cp_opt_enabled", return_value=True),
            patch.object(flashmla_sparse_cp_impl, "all_gather", return_value=rank_major),
            patch.object(
                flashmla_sparse_cp_impl, "attend_bf16_banks", return_value=expected_output
            ) as attend,
        ):
            output = op.forward(q, rank_major[:2, :512], rank_major[:2, 512:], topk, None)
        self.assertIs(output, expected_output)
        op.write_gathered_kv.assert_called_once()
        args = attend.call_args.args
        self.assertEqual(args[2].tolist(), [[0, -1], [1, 2]])
        torch.testing.assert_close(
            args[1].squeeze(1), rank_major[op.kv_restore_unpad_indices], atol=0, rtol=0
        )

    def test_fresh_prefill_maps_multiple_requests_and_masks_padded_request(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import (
            fresh_mla_indices,
        )

        actual = fresh_mla_indices(
            torch.tensor([[0, 1, 2], [-1, 0, 2], [0, 1, 2], [0, 1, 2]]),
            torch.tensor([1, 0, -1, 4]),
            torch.tensor([0, 2, 5]),
        )
        self.assertEqual(actual.tolist(), [[2, 3, 4], [-1, 0, -1], [-1] * 3, [-1] * 3])


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3),
    "requires SM103 for the native GLM5.4 packed reader",
)
class Glm54PackedAttentionTest(unittest.TestCase):
    def setup_inputs(self, query_rows, cache_pages=2):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import (
            Glm54PackedAttention,
        )

        rng = torch.Generator(device="cuda").manual_seed(592)
        dtype = torch.bfloat16
        query = torch.randn(query_rows, 64, 576, device="cuda", generator=rng).to(dtype)
        keys = torch.randn(cache_pages, 64, 512, device="cuda", generator=rng).to(dtype)
        rope = torch.randn(cache_pages, 64, 64, device="cuda", generator=rng).to(dtype)
        cache = torch.empty(cache_pages, 64, 656, device="cuda", dtype=torch.uint8)
        scales = torch.rand(cache_pages, 64, 4, device="cuda", generator=rng) / 100
        scales[0, 63, 0] = 3.0 / 448.0
        keys[0, 63, 0] = 288
        values = keys.to(torch.float8_e4m3fn)
        cache[:, :, :512].copy_(values.view(torch.uint8))
        cache[:, :, 512:528].view(torch.float32).copy_(scales)
        cache[:, :, 528:].view(dtype).copy_(rope)
        reference = torch.cat(
            ((values.float().view(cache_pages, 64, 4, 128) * scales[..., None])
             .view(cache_pages * 64, 512).to(dtype), rope.view(cache_pages * 64, 64)),
            dim=-1,
        ).unsqueeze(1)
        indices = torch.full((query_rows, 2048), -1, device="cuda", dtype=torch.int32)
        indices[:, :4] = torch.tensor([63, 64, 127, 1], device="cuda")
        indices[0].fill_(-1)
        if query_rows > 1:
            indices[1].fill_(-1)
        window = torch.full((query_rows, 128), -1, device="cuda", dtype=torch.int32)
        if query_rows > 1:
            window[1:, :2] = torch.tensor([63, 126], device="cuda")
        return Glm54PackedAttention(), query, cache, reference, indices, window

    def test_vectorized_selected_gather_masks_tail_and_strided_pages_bitwise(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import dequantize_selected_rows
        _, _, cache, reference, _, _ = self.setup_inputs(1, 4)
        # Keep page and row strides larger than the logical packed page width.
        storage = torch.zeros((8, 128, 656), dtype=torch.uint8, device="cuda")
        strided = storage[::2, ::2]
        strided.copy_(cache)
        for source in (cache, strided, strided.unsqueeze(2)):
            for count in (0, 1, 3, 5, 63, 65, 129):
                slots = torch.randint(-3, 260, (1, count * 2), device="cuda", dtype=torch.int32)[:, ::2]
                if count:
                    slots[0, -1] = 2**31 - 1
                rows, remapped = dequantize_selected_rows(source, slots)
                valid = (slots >= 0) & (slots < 256)
                expected = reference[slots.flatten().clamp(0, 255).long()].clone()
                expected.masked_fill_(~valid.flatten()[:, None, None], 0)
                torch.testing.assert_close(rows.view(torch.uint16), expected.view(torch.uint16), rtol=0, atol=0)
                expected_map = torch.arange(count, device="cuda", dtype=torch.int32).view_as(slots).masked_fill(~valid, -1)
                torch.testing.assert_close(remapped, expected_map, rtol=0, atol=0)

    def test_fused_valid_rows_matches_integer_reference_and_graph_updates(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import (
            _valid_selected_rows,
        )
        for device in ("cpu", "cuda"):
            for dtype in (torch.int32, torch.int64):
                for rows, width, second_width in ((0, 0, 0), (3, 0, 5), (3, 5, 0), (10, 2048, 128), (20, 7, 129)):
                    a_storage = torch.randint(-3, 9, (rows, width * 2), device=device, dtype=dtype)
                    b_storage = torch.randint(-3, 9, (rows, second_width * 2), device=device, dtype=dtype)
                    a, b = a_storage[:, ::2], b_storage[:, ::2]
                    if rows:
                        a[0].fill_(-1)
                        b[0].fill_(2**31 - 1)
                    for other in (None, b):
                        for limit in (0, 6, 2**31 + 1):
                            expected = ((a >= 0) & (a < limit)).any(1)
                            if other is not None:
                                expected |= ((other >= 0) & (other < 6)).any(1)
                            actual = _valid_selected_rows(a, limit, other, 6)
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        a = torch.full((20, 2048), -1, device="cuda", dtype=torch.int32)
        b = torch.full((20, 128), -1, device="cuda", dtype=torch.int64)
        _valid_selected_rows(a, 4096, b, 256)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = _valid_selected_rows(a, 4096, b, 256)
        for bank in (a, b, a, b):
            a.fill_(-1); b.fill_(-1)
            bank[::2, -1] = 0
            graph.replay()
            expected = ((a >= 0) & (a < 4096)).any(1) | ((b >= 0) & (b < 256)).any(1)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_decode_query_tiles_are_bitwise_identical_to_original_tiling(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import glm54_packed_attention as packed
        for rows in (10, 12, 14, 16, 17, 18, 19, 20, 31, 32, 33, 60, 64, 65, 72, 84, 96, 108, 120, 129, 257):
            reader, q, cache, reference, slots, window = self.setup_inputs(rows, 32)
            slots.copy_(torch.arange(2048, device=q.device, dtype=torch.int32).flip(0))
            slots[0].fill_(-1)
            window.copy_(torch.arange(1920, 2048, device=q.device, dtype=torch.int32))
            window[0].fill_(-1)
            for other in (None, window):
                kwargs = dict(decode_phase=True, window_cache=cache if other is not None else None, window_slots=other)
                with patch.object(packed, "SELECTED_DECODE_QUERY_TILE", 16):
                    expected = reader.attend(q, cache, slots, 0.0625, **kwargs)
                actual = reader.attend(q, cache, slots, 0.0625, **kwargs)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_packed_attention_return_is_owned_across_subsequent_calls(self):
        for rows, decode in ((14, True), (84, True), (129, True), (14, False)):
            reader, q, cache, _, slots, window = self.setup_inputs(rows)
            kwargs = dict(decode_phase=decode, window_cache=cache, window_slots=window)
            first = reader.attend(q, cache, slots, 0.0625, **kwargs)
            expected = first.clone()
            q.mul_(0.5)
            cache[:, :, 512:528].view(torch.float32).mul_(2)
            slots.fill_(0)
            second = reader.attend(q, cache, slots, 0.0625, **kwargs)
            self.assertNotEqual(first.data_ptr(), second.data_ptr())
            torch.testing.assert_close(first, expected, rtol=0, atol=0)

    def test_full_decode_tile_graph_replays_keep_original_results(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import glm54_packed_attention as packed
        for rows in (60, 120):
            reader, q, cache, _, slots, window = self.setup_inputs(rows)
            kwargs = dict(decode_phase=True, window_cache=cache, window_slots=window)
            def run():
                return reader.attend(q, cache, slots, 0.0625, **kwargs)
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = run()
            for iteration in range(5):
                q.normal_()
                slots.random_(-1, 128)
                window.random_(-1, 128)
                slots[:2].fill_(-1)
                window[:1].fill_(-1)
                cache[:, :, 512:528].view(torch.float32).fill_(0.005 * (iteration + 1))
                graph.replay()
                with patch.object(packed, "SELECTED_DECODE_QUERY_TILE", 16):
                    expected = run()
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_fused_bank_mask_preserves_bits_strides_and_graph_updates(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import (
            _normalize_bf16_bank,
        )
        for rows, heads, strided in ((0, 8, False), (1, 1, False), (3, 8, True), (16, 64, False)):
            factor = 2 if strided else 1
            out = torch.randint(-32768, 32768, (rows, heads, 512 * factor), device="cuda", dtype=torch.int16).view(torch.bfloat16)[..., ::factor]
            lse = torch.randint(-(2**31), 2**31 - 1, (rows, heads * factor), device="cuda", dtype=torch.int32).view(torch.float32)[:, ::factor]
            valid = torch.arange(rows, device="cuda") % 2 == 0
            old_out, old_lse = out.clone(), lse.clone()
            def check():
                actual, actual_lse = _normalize_bf16_bank(out, lse, valid)
                expected = out.masked_fill(~valid[:, None, None], 0)
                expected_lse = lse.masked_fill(~valid[:, None], float("-inf"))
                self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
                self.assertTrue(torch.equal(actual_lse.view(torch.int32), expected_lse.view(torch.int32)))
            check()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual, actual_lse = _normalize_bf16_bank(out, lse, valid)
            for _ in range(3):
                valid.logical_not_()
                graph.replay()
                expected = out.masked_fill(~valid[:, None, None], 0)
                expected_lse = lse.masked_fill(~valid[:, None], float("-inf"))
                self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
                self.assertTrue(torch.equal(actual_lse.view(torch.int32), expected_lse.view(torch.int32)))
            self.assertTrue(torch.equal(out.view(torch.int16), old_out.view(torch.int16)))
            self.assertTrue(torch.equal(lse.view(torch.int32), old_lse.view(torch.int32)))

    def test_selected_reader_uses_full_fp32_scale_and_masks_invalid_slots(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import (
            dequantize_selected_rows,
        )

        _, _, cache, reference, _, _ = self.setup_inputs(1)
        indices = torch.tensor([[63, -1, 64, 128]], device="cuda", dtype=torch.int32)
        result, remapped = dequantize_selected_rows(cache.unsqueeze(2), indices)
        self.assertEqual(remapped.tolist(), [[0, -1, 2, -1]])
        self.assertEqual(result[0, 0, 0].item(), 1.9296875)
        for actual, expected in ((result[0], reference[63]), (result[2], reference[64])):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(result[[1, 3]].count_nonzero().item(), 0)

    def test_prefill_lse_merge_preserves_both_banks_and_empty_rows(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import (
            attend_bf16_banks,
            flashmla_bf16_bank,
        )

        q = torch.zeros(3, 64, 576, device="cuda", dtype=torch.bfloat16)
        g = q.new_full((2, 1, 576), 3)
        w = q.new_full((1, 1, 576), 12)
        g_slots = torch.full((3, 2048), -1, device=q.device, dtype=torch.int32)
        w_slots = torch.full((3, 128), -1, device=q.device, dtype=torch.int32)
        g_slots[0, :2] = torch.tensor([0, 1], device=q.device)
        w_slots[:2, 0] = 0
        _, lse = flashmla_bf16_bank(q, g, g_slots, 0.0625)
        self.assertAlmostEqual(lse[0, 0].item(), math.log(2), places=6)
        actual = attend_bf16_banks(q, g, g_slots, 0.0625, w, w_slots)
        expected = torch.tensor([6, 12, 0], device=q.device, dtype=q.dtype)
        torch.testing.assert_close(actual, expected[:, None, None].expand_as(actual), atol=0, rtol=0)

    def reference_split(self, query, decoded, indices, window):
        from rtp_llm.models_py.triton_kernels.sparse_mla.glm54_packed_split_decode import (
            SparseDecodeWorkspace,
            sparse_mla_decode,
        )

        active = (indices >= 0).any(1)
        if window is not None:
            active |= (window >= 0).any(1)
        return sparse_mla_decode(
            q=query,
            num_heads=query.shape[1],
            kv_a=decoded,
            idx_a=indices,
            kv_b=decoded if window is not None else None,
            idx_b=window,
            sm_scale=0.0625,
            d_v=512,
            workspace=SparseDecodeWorkspace(),
            valid_rows=active,
        )

    def test_verify_tiles_keep_full_batch_split_schedule(self):
        reader, q, cache, reference, slots, window = self.setup_inputs(19)
        for w in (None, window):
            actual = reader.attend(
                q, cache, slots, 0.0625, decode_phase=True,
                window_cache=cache if w is not None else None, window_slots=w,
            )
            expected = self.reference_split(q, reference, slots, w)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_verify_full_topk_and_window_keep_each_split(self):
        reader, q, cache, reference, slots, window = self.setup_inputs(17, 32)
        slots.copy_(torch.arange(2048, device=q.device, dtype=torch.int32).flip(0))
        window.copy_(torch.arange(1920, 2048, device=q.device, dtype=torch.int32))
        actual = reader.attend(
            q, cache, slots, 0.0625, decode_phase=True,
            window_cache=cache, window_slots=window,
        )
        expected = self.reference_split(q, reference, slots, window)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_large_decode_uses_sparse_kernel_and_two_bank_merge(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import (
            attend_bf16_banks,
        )

        reader, q, cache, reference, slots, window = self.setup_inputs(65)
        with patch.object(reader, "_split", side_effect=AssertionError("unexpected split")):
            actual = reader.attend(
                q, cache, slots, 0.0625, decode_phase=True,
                window_cache=cache, window_slots=window,
            )
        expected = attend_bf16_banks(q, reference, slots, 0.0625, reference, window)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_graph_replays_split_with_updated_query_slots_and_scales(self):
        reader, q, cache, reference, slots, window = self.setup_inputs(3)

        def run():
            return reader.attend(
                q, cache, slots, 0.0625, decode_phase=True,
                window_cache=cache, window_slots=window,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run()

        for sign in (1, -1):
            q.mul_(sign)
            slots[0, 1] = 127
            window[0, 2] = 126
            cache[0, 63, 512:528].view(torch.float32).mul_(2)
            reference[63, :, :512].mul_(2)
            graph.replay()
            expected = self.reference_split(q, reference, slots, window)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)



class DecodeCacheFusionTest(unittest.TestCase):
    def test_contiguous_write_matches_explicit_slots(self):
        from rtp_llm.models_py.triton_kernels.sparse_mla.fused_qk_rope_cat_cache_mla import fused_qk_rope_cat_cache_mla
        torch.manual_seed(5412)
        for rows in (0, 1, 10, 12, 14, 16, 18, 20, 60, 72, 84, 96, 108, 120):
            for mode in ("auto", "fp8", "pow2", "unit"):
                for neox, block_size in ((False, 1), (True, 1), (False, 16), (True, 16)):
                    with self.subTest(rows=rows, mode=mode, neox=neox, block_size=block_size):
                        q = torch.randn(rows, 17, 576, device="cuda", dtype=torch.bfloat16)
                        kv = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
                        pe = torch.randn(rows, 64, device="cuda", dtype=torch.bfloat16)
                        pos = torch.arange(rows, device="cuda", dtype=torch.int32) % 31
                        phase = torch.randn(31, 32, device="cuda")
                        rope = torch.cat((phase.cos(), phase.sin()), dim=-1)
                        slots = torch.arange(rows, device="cuda", dtype=torch.int64)
                        ignored_slots = torch.full_like(slots, -1)
                        shape = ((rows + block_size - 1) // block_size + 1, block_size, 576 if mode == "auto" else 656)
                        cache = torch.zeros(shape, device="cuda", dtype=torch.bfloat16 if mode == "auto" else torch.uint8)
                        expected_cache, actual_cache = cache.clone(), cache.clone()
                        expected_q, actual_q = q.clone(), q.clone()
                        expected_pe, actual_pe = pe.clone(), pe.clone()
                        kwargs = dict(kv_lora_rank=512, rope_head_dim=64, is_neox_style=neox,
                                      kv_cache_type="auto" if mode == "auto" else "fp8_ds_mla",
                                      power_of_two_scales=mode == "pow2", unit_fp8_scales=mode == "unit")
                        fused_qk_rope_cat_cache_mla(expected_q, kv, expected_pe, expected_cache, slots, pos, rope, **kwargs)
                        fused_qk_rope_cat_cache_mla(actual_q, kv, actual_pe, actual_cache, ignored_slots, pos, rope,
                                                  contiguous_write_slots=True, **kwargs)
                        for actual, expected in ((actual_q, expected_q), (actual_pe, expected_pe), (actual_cache, expected_cache)):
                            self.assertTrue(torch.equal(actual, expected))
                        # Existing paged writes must still preserve the -1 sentinel.
                        untouched = cache.clone()
                        fused_qk_rope_cat_cache_mla(q.clone(), kv, pe.clone(), untouched, ignored_slots, pos, rope, **kwargs)
                        self.assertTrue(torch.equal(untouched, cache))

    def test_sparse_mla_caller_selects_contiguous_only_for_pinned_fusion(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import flashmla_sparse_impl as module
        q = torch.zeros(3, 2, 576, dtype=torch.bfloat16)
        kv = torch.zeros(3, 512, dtype=torch.bfloat16)
        pe = torch.zeros(3, 64, dtype=torch.bfloat16)
        slots = torch.tensor([17, -1, 39], dtype=torch.int64)
        indices = torch.zeros(3, 1, 8, dtype=torch.int32)
        cache = SimpleNamespace(kv_cache_base=torch.zeros(4, 16, 576, dtype=torch.bfloat16))
        for pinned in (False, True):
            for fused in (False, True):
                with self.subTest(pinned=pinned, fused=fused):
                    working = SimpleNamespace(write=Mock(), layer_cache=Mock(return_value=cache.kv_cache_base), physical_indices=indices)
                    impl = SimpleNamespace(
                        pinned_mla_groups={0: (working, 2)} if pinned else {},
                        rope_params=SimpleNamespace(slot_mapping=slots, positions_d=torch.arange(3)),
                        prefetch_kv=Mock(), _fuse_qk_rope_cat_cache_mla=fused,
                        nope_head_dim=512, kv_lora_rank=512, rope_head_dim=64,
                        _cos_sin_cache=torch.zeros(3, 64), _is_neox_style=True, _kv_cache_type="auto",
                        kv_cache_write_op=SimpleNamespace(power_of_two_scales=False, unit_fp8_scales=False, forward=Mock()),
                        rope_impl=SimpleNamespace(forward=Mock()),
                        _apply_input_bmm=lambda x, layer: x, _apply_output_bmm=lambda x, layer: x,
                        write_cache_store_impl=None, attn_inputs=SimpleNamespace(),
                        fmha_impl=SimpleNamespace(expects_paged_kv=True, forward=Mock(return_value=q)),
                    )
                    with patch.object(module, "fused_qk_rope_cat_cache_mla") as writer, patch.object(module.common, "apply_write_cache_store"), patch.object(module.torch, "arange", wraps=torch.arange) as arange:
                        module.SparseMlaImpl.forward(impl, q, kv, pe, cache, 0, indices)
                    if fused:
                        self.assertEqual(writer.call_count, 1)
                        self.assertEqual(writer.call_args.kwargs["contiguous_write_slots"], pinned)
                        self.assertIs(writer.call_args.kwargs["slot_mapping"], slots)
                        arange.assert_not_called()
                    else:
                        writer.assert_not_called()
                        override = impl.kv_cache_write_op.forward.call_args.kwargs["slot_mapping_override"]
                        if pinned:
                            self.assertTrue(torch.equal(override, torch.arange(3)))
                        else:
                            self.assertIsNone(override)
                    if pinned:
                        impl.prefetch_kv.assert_called_once_with(0, indices)
                        self.assertIs(working.write.call_args.args[1], slots)
                    else:
                        impl.prefetch_kv.assert_not_called()

    def test_contiguous_cache_graph_dynamic_inputs_and_capacity(self):
        from rtp_llm.models_py.triton_kernels.sparse_mla.fused_qk_rope_cat_cache_mla import fused_qk_rope_cat_cache_mla
        rows = 20
        q = torch.randn(rows, 3, 576, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
        pe = torch.randn(rows, 64, device="cuda", dtype=torch.bfloat16)
        slots = torch.arange(rows, device="cuda", dtype=torch.int64)
        pos = torch.arange(rows, device="cuda", dtype=torch.int32)
        rope = torch.randn(128, 64, device="cuda", dtype=torch.float32)
        for mode in ("auto", "fp8", "pow2", "unit"):
            cache = torch.zeros((2, 16, 576 if mode == "auto" else 656), device="cuda",
                                dtype=torch.bfloat16 if mode == "auto" else torch.uint8)
            kwargs = dict(kv_lora_rank=512, rope_head_dim=64, is_neox_style=True,
                          kv_cache_type="auto" if mode == "auto" else "fp8_ds_mla",
                          power_of_two_scales=mode == "pow2", unit_fp8_scales=mode == "unit")
            def run():
                out_q, out_pe = q.clone(), pe.clone()
                fused_qk_rope_cat_cache_mla(out_q, kv, out_pe, cache, slots, pos, rope,
                                          contiguous_write_slots=True, **kwargs)
                return out_q, out_pe
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual_q, actual_pe = run()
            for step in range(5):
                q.normal_(); kv.normal_(); pe.normal_(); pos.add_(1)
                expected_q, expected_pe, expected_cache = q.clone(), pe.clone(), torch.zeros_like(cache)
                fused_qk_rope_cat_cache_mla(expected_q, kv, expected_pe, expected_cache, slots, pos, rope, **kwargs)
                graph.replay()
                self.assertTrue(torch.equal(actual_q, expected_q))
                self.assertTrue(torch.equal(actual_pe, expected_pe))
                self.assertTrue(torch.equal(cache, expected_cache))
            with self.assertRaises(AssertionError):
                fused_qk_rope_cat_cache_mla(q, kv, pe, cache[:1], slots, pos, rope,
                                          contiguous_write_slots=True, **kwargs)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Glm54CmpCanonicalWriterTest(unittest.TestCase):
    def test_cache_matches_ordinary_writer_with_graph_replay(self):
        from rtp_llm.models_py.triton_kernels.common.fused_strided_rmsnorm import fused_strided_rmsnorm
        from rtp_llm.models_py.triton_kernels.sparse_mla.fused_qk_rope_cat_cache_mla import write_glm5_cmp_kv_pow2
        torch.manual_seed(1361)
        for rows in (1, 14, 84):
            for neox in (False, True):
                for pow2 in (False, True):
                    with self.subTest(rows=rows, neox=neox, pow2=pow2):
                        proj = torch.randn(rows, 2624, device="cuda", dtype=torch.bfloat16)
                        weight = torch.randn(512, device="cuda", dtype=torch.bfloat16)
                        rope = torch.randn(128, 64, device="cuda")
                        positions = torch.arange(rows, device="cuda", dtype=torch.int32)
                        slots = torch.randperm(128, device="cuda")[:rows].clone()
                        if rows > 1:
                            slots[-1] = -1
                        cache = torch.full((2, 64, 656), 23, device="cuda", dtype=torch.uint8)
                        def run():
                            write_glm5_cmp_kv_pow2(proj, weight, rope, positions, slots, cache,
                                kv_epsilon=1e-6, is_neox_style=neox, power_of_two_scales=pow2)
                        stream = torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            run()
                        torch.cuda.current_stream().wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            run()
                        for step in range(3):
                            proj.normal_(); positions.add_(1)
                            expected = torch.full_like(cache, 23)
                            kv = fused_strided_rmsnorm(proj[:, 2048:2560], weight, 1e-6)
                            q = torch.zeros(rows, 64, 256, device="cuda", dtype=torch.bfloat16)
                            fused_qk_rope_cat_cache_mla(q, kv, proj[:, 2560:].clone(), expected,
                                slots, positions, rope, 512, 64, neox, kv_cache_type="fp8_ds_mla",
                                power_of_two_scales=pow2)
                            graph.replay()
                            self.assertTrue(torch.equal(cache, expected))

    def test_cmp_residual_rounding_with_capture_and_cross_stream_reuse(self):
        from rtp_llm.models_py.modules.hybrid.glm5_cmp import Glm5Cmp
        cmp = object.__new__(Glm5Cmp)
        cmp.config = SimpleNamespace(_glm_loop_checkpoint=True)
        cmp._zero_residuals = {}
        hidden = torch.randn(84, 6144, device="cuda", dtype=torch.bfloat16)
        residual = torch.randn_like(hidden)
        first, zero = cmp._norm_inputs(hidden, residual)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            cmp._norm_inputs(hidden, residual)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rounded, cached_zero = cmp._norm_inputs(hidden, residual)
        self.assertEqual(zero.data_ptr(), cached_zero.data_ptr())
        for step in range(3):
            hidden.normal_(); residual.normal_()
            expected = hidden + residual
            graph.replay()
            self.assertTrue(torch.equal(rounded, expected))
            self.assertEqual(int(torch.count_nonzero(cached_zero)), 0)



@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10,
                     "RTP CMP kernels require SM10")
class Glm5CmpDeferredKvTest(unittest.TestCase):
    def test_deferred_write_preserves_cache_and_q_during_graph_replay(self):
        import rtp_kernel.glm5 as ops
        from rtp_llm.models_py.modules.hybrid.glm5_cmp import Glm5Cmp

        for count in (16, 96):
            for power_of_two in (False, True):
                with self.subTest(count=count, power_of_two=power_of_two):
                    torch.manual_seed(874 + count)
                    projected = torch.randn(count, 2624, device="cuda", dtype=torch.bfloat16)
                    positions = torch.arange(count, device="cuda", dtype=torch.int32)
                    slots = positions.to(torch.int64)
                    angles = torch.randn(count + 4, 32, device="cuda")
                    norm = lambda n: SimpleNamespace(weight=torch.randn(n, device="cuda", dtype=torch.bfloat16), variance_epsilon=1e-6)
                    cmp = Glm5Cmp.__new__(Glm5Cmp)
                    cmp.config = SimpleNamespace(_glm_loop_checkpoint=True)
                    cmp.ops = ops
                    cmp.self_attn = SimpleNamespace(q_a_layernorm=norm(2048), kv_a_layernorm=norm(512))
                    impl = SimpleNamespace(fmha_params=SimpleNamespace(positions_d=positions),
                                           _cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=1),
                                           kv_cache_write_op=SimpleNamespace(power_of_two_scales=power_of_two),
                                           rope_impl=SimpleNamespace(is_neox_style=False))
                    reference = torch.zeros((2, 64, 656), device="cuda", dtype=torch.uint8)
                    actual = torch.zeros_like(reference)
                    cmp._project_q_and_write_kv(impl, projected, actual, slots)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        q, scale, _ = cmp._project_q_and_write_kv(
                            impl, projected, actual, slots, defer_cache_write=True)
                        # Q-path consumers run before the independent KV write.
                        q_consumed = q.view(torch.uint8).clone()
                        cmp._write_canonical_kv(impl, projected, actual, slots)
                    for step in range(3):
                        projected.normal_()
                        positions.copy_((torch.arange(count, device="cuda", dtype=torch.int32) + step) % (count + 4))
                        slots.copy_(torch.arange(count, device="cuda", dtype=torch.int64).roll(step))
                        slots[0] = -1
                        reference.zero_(); actual.zero_()
                        ref_q, ref_scale, _ = cmp._project_q_and_write_kv(impl, projected, reference, slots)
                        graph.replay()
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                        torch.testing.assert_close(q_consumed, ref_q.view(torch.uint8), rtol=0, atol=0)
                        torch.testing.assert_close(scale, ref_scale, rtol=0, atol=0)

if __name__ == "__main__":
    unittest.main()
