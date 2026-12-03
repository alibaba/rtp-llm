"""Execute NVFP4 MLA cache writes, BF16 prefill / FP8 decode reads, and FlashMLA."""

from datetime import timedelta
from types import SimpleNamespace
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from flash_mla import flash_mla_sparse_fwd, flash_mla_with_kvcache, get_mla_metadata

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
    flashmla_sparse_cp_impl,
    flashmla_sparse_impl,
    nvfp4_sparse_mla_op,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.layered_prefill_cache import (
    ContiguousPrefillCache,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
    MlaKVCacheWriteOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.nvfp4_mla_cache import (
    FP8_MLA_ROW_BYTES,
    MLA_BF16_DIM,
    MLA_NOPE_BYTES,
    MLA_ROPE_BYTES,
    MLA_ROW_BYTES,
    gather_padded_nvfp4_mla_rows,
    gather_selected_mla_fp8,
    transcode_flat_nvfp4_mla_to_bf16,
    transcode_paged_nvfp4_mla_to_bf16,
    write_nvfp4_mla_cache,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.pinned_mla_cache import (
    PinnedMlaWorkingSet,
)
from rtp_llm.ops import KvCacheDataType
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.test.utils.port_util import PortManager


def _e2m1_qdq_rne_ref(x_scaled: torch.Tensor) -> torch.Tensor:
    """Mirror Megatron-Bridge ``_e2m1_qdq_rne_torch`` (RNE E2M1 with forced +0)."""
    ax = x_scaled.abs().clamp(max=6.0)
    q = torch.where(ax > 5.0, 6.0, 4.0)
    q = torch.where(ax < 3.5, 3.0, q)
    q = torch.where(ax <= 2.5, 2.0, q)
    q = torch.where(ax < 1.75, 1.5, q)
    q = torch.where(ax <= 1.25, 1.0, q)
    q = torch.where(ax < 0.75, 0.5, q)
    q = torch.where(ax <= 0.25, 0.0, q)
    return torch.where(q == 0.0, torch.zeros_like(q), torch.where(x_scaled < 0.0, -q, q))


def _megatron_bridge_nvfp4_block16_no_gsf_ref(value: torch.Tensor) -> torch.Tensor:
    """Mirror Megatron-Bridge ``nvfp4_block16_no_gsf`` (single-level block-16, no GSF)."""
    cols = value.shape[-1]
    blocks = value.reshape(-1, cols).float().view(-1, cols // 16, 16)
    block_amax = blocks.abs().amax(dim=-1).clamp_min(1e-12)
    sf = (block_amax / 6.0).clamp(1.0 / 512.0, 448.0).to(torch.float8_e4m3fn).float()
    x_scaled = (blocks / sf.unsqueeze(-1)).clamp(-6.0, 6.0)
    return (_e2m1_qdq_rne_ref(x_scaled) * sf.unsqueeze(-1)).reshape(value.shape).to(
        value.dtype
    )


def _megatron_bridge_fp8_group128_ref(value: torch.Tensor) -> torch.Tensor:
    """Mirror Megatron-Bridge ``fp8_group128_activation`` (UE8M0 ceiling scales)."""
    cols = value.shape[-1]
    blocks = value.reshape(-1, cols).float().view(-1, cols // 128, 128)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    bits = (amax / 448.0).contiguous().view(torch.int32)
    scale = (
        (bits & 0x7F800000) + ((bits & 0x007FFFFF) != 0).to(torch.int32) * 0x00800000
    ).view(torch.float32)
    quantized = (blocks / scale).to(torch.float8_e4m3fn).float()
    return (quantized * scale).reshape(value.shape).to(value.dtype)


def _quant_segment_nvfp4_ref(
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack single-level block-16 NVFP4 (nvfp4_block16_no_gsf, no row scale)."""
    width = values.shape[-1]
    prefix = values.shape[:-1]
    groups = values.float().reshape(*prefix, width // 16, 16)
    abs_groups = groups.abs()
    block_amax = abs_groups.amax(dim=-1).clamp_min(1e-12)
    # Match PyTorch CUDA aten::div.Scalar: block_amax / 6.0 == block_amax * float32(1/6).
    group_scale = (
        (block_amax * 0.1666666716337204)
        .clamp(min=1.0 / 512.0, max=448.0)
        .to(torch.float8_e4m3fn)
    )
    scaled_abs = (abs_groups / group_scale.float().unsqueeze(-1)).clamp(max=6.0)

    bins = torch.where(scaled_abs > 5.0, 7, 6)
    bins = torch.where(scaled_abs < 3.5, 5, bins)
    bins = torch.where(scaled_abs <= 2.5, 4, bins)
    bins = torch.where(scaled_abs < 1.75, 3, bins)
    bins = torch.where(scaled_abs <= 1.25, 2, bins)
    bins = torch.where(scaled_abs < 0.75, 1, bins)
    bins = torch.where(scaled_abs <= 0.25, 0, bins).to(torch.uint8)
    sign_bits = torch.where((groups < 0.0) & (bins != 0), 8, 0).to(torch.uint8)
    encoded = (bins | sign_bits).reshape(*prefix, width)
    packed = encoded[..., 0::2] | (encoded[..., 1::2] << 4)
    return packed, group_scale.view(torch.uint8)


def _dequant_segment_nvfp4_ref(rows: torch.Tensor, width: int) -> torch.Tensor:
    rows = rows.contiguous()
    scale_start = width // 2
    scale_end = scale_start + width // 16
    packed = rows[..., :scale_start]
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    code = (codes & 7).float()
    value = torch.where(code < 4, code / 2, torch.where(code < 7, code - 2, 6))
    value = torch.where((codes & 8) != 0, -value, value)
    blocks = rows[..., scale_start:scale_end].view(torch.float8_e4m3fn).float()
    grouped = value.reshape(*rows.shape[:-1], width // 16, 16)
    return (grouped * blocks.unsqueeze(-1)).flatten(-2)


def _pack_nvfp4_mla_rows_ref(
    nope: torch.Tensor, rope: torch.Tensor, *, deinterleave_rope: bool = True
) -> torch.Tensor:
    prefix = nope.shape[:-1]
    result = torch.zeros((*prefix, MLA_ROW_BYTES), dtype=torch.uint8, device=nope.device)
    np_v, np_bs = _quant_segment_nvfp4_ref(nope)
    result[..., :256] = np_v
    result[..., 256:MLA_NOPE_BYTES] = np_bs
    rope_in = (
        torch.cat((rope[..., 0::2], rope[..., 1::2]), dim=-1)
        if deinterleave_rope
        else rope
    )
    rp_v, rp_bs = _quant_segment_nvfp4_ref(rope_in)
    result[..., MLA_NOPE_BYTES : MLA_NOPE_BYTES + 32] = rp_v
    result[..., MLA_NOPE_BYTES + 32 : MLA_NOPE_BYTES + MLA_ROPE_BYTES] = rp_bs
    return result


def _nvfp4_mla_rows_to_fp8_ref(
    packed: torch.Tensor, *, deinterleave_rope: bool = True
) -> torch.Tensor:
    nope_bf16 = (
        _dequant_segment_nvfp4_ref(packed[..., :MLA_NOPE_BYTES], 512)
        .to(torch.bfloat16)
        .float()
    )
    rope_de = _dequant_segment_nvfp4_ref(
        packed[..., MLA_NOPE_BYTES : MLA_NOPE_BYTES + MLA_ROPE_BYTES], 64
    )
    if deinterleave_rope:
        rope_de = torch.stack((rope_de[..., :32], rope_de[..., 32:]), dim=-1).flatten(-2)
    rope = rope_de.to(torch.bfloat16)

    groups = nope_bf16.unflatten(-1, (-1, 128))
    raw_scale = groups.abs().amax(-1).clamp_min(1e-4) / 448.0
    bits = raw_scale.contiguous().view(torch.int32)
    exp = (bits & 0x7F800000) + ((bits & 0x007FFFFF) != 0).to(torch.int32) * 0x00800000
    scales = exp.view(torch.float32)
    fp8_vals = (
        (groups / scales.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .flatten(-2)
        .to(torch.float8_e4m3fn)
    )
    return torch.cat(
        (
            fp8_vals.view(torch.uint8),
            scales.contiguous().view(torch.uint8),
            rope.contiguous().view(torch.uint8),
        ),
        dim=-1,
    )


def _nvfp4_mla_rows_to_bf16_qad_ref(
    packed: torch.Tensor, *, deinterleave_rope: bool = True
) -> torch.Tensor:
    """Reference matching Megatron-Bridge mla_cache_backend (NVFP4 + FP8 kv_c Q/DQ)."""
    fp8_rows = _nvfp4_mla_rows_to_fp8_ref(packed, deinterleave_rope=deinterleave_rope)
    fp8_vals = fp8_rows[..., :512].contiguous().view(torch.float8_e4m3fn).float()
    scales = fp8_rows[..., 512:528].contiguous().view(torch.float32)
    rope = fp8_rows[..., 528:].contiguous().view(torch.bfloat16)
    nope_qad = (
        (fp8_vals.unflatten(-1, (4, 128)) * scales.unsqueeze(-1))
        .flatten(-2)
        .to(torch.bfloat16)
    )
    return torch.cat((nope_qad, rope), dim=-1)


@skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class Nvfp4MlaCacheTest(TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.device = torch.device("cuda", torch.cuda.current_device())

    def _rows(self, n):
        nope = torch.randn((n, 512), device=self.device, dtype=torch.bfloat16)
        rope = torch.randn((n, 64), device=self.device, dtype=torch.bfloat16)
        return nope, rope

    def _plan(self, op, query_request_ids, block_table, attn_inputs=None):
        params = SimpleNamespace(
            batch_indice_h=query_request_ids.cpu(), batch_indice_d=query_request_ids
        )
        op.plan(params, block_table, attn_inputs)

    def _ref_attention(self, q, fp8_pages, physical, scale):
        result, _ = flash_mla_with_kvcache(
            q=q.unsqueeze(0),
            k_cache=fp8_pages,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=get_mla_metadata()[0],
            is_fp8_kvcache=True,
            indices=physical.unsqueeze(0),
            softmax_scale=scale,
        )
        return result.squeeze(0)

    def _ref_attention_bf16(self, q, bf16_kv, indices_2d, scale):
        out, _, _ = flash_mla_sparse_fwd(
            q,
            bf16_kv.unsqueeze(1),
            indices_2d.unsqueeze(1),
            scale,
            d_v=512,
        )
        return out

    def _compare_fp8_rows(self, got, expected):
        torch.testing.assert_close(got[..., 528:], expected[..., 528:])
        torch.testing.assert_close(
            got[..., 512:528].contiguous().view(torch.float32),
            expected[..., 512:528].contiguous().view(torch.float32),
            rtol=1e-6,
            atol=0,
        )
        torch.testing.assert_close(
            got[..., :512].contiguous().view(torch.float8_e4m3fn).float(),
            expected[..., :512].contiguous().view(torch.float8_e4m3fn).float(),
        )

    def _set_exact_448_boundary_row(self, row: torch.Tensor) -> None:
        """Write raw NVFP4 NoPE bytes producing exact [448, 224, 112, 56] groups."""
        row[:256].fill_(0x66)  # E2M1 = 4.0
        row[1:256:4] = 0xE6  # mix +4.0 and -4.0
        for grp, blk_scale in enumerate((112.0, 56.0, 28.0, 14.0)):
            scale_u8 = torch.tensor(
                blk_scale, dtype=torch.float8_e4m3fn, device=row.device
            ).view(torch.uint8)
            row[256 + grp * 8 : 256 + (grp + 1) * 8].fill_(scale_u8.item())

    def test_write_and_select_respect_paged_strides_and_padding(self):
        backing = torch.full(
            (3, 65, MLA_ROW_BYTES), 0xAA, device=self.device, dtype=torch.uint8
        )
        cache = backing[:, :64]
        nope, rope = self._rows(5)
        # Edge-case blocks for nvfp4_block16_no_gsf:
        #   block 0: zero + -0.0 (1e-12 floor, 1/512 scale clamp, forced +0)
        #   block 1: tiny 1e-7 values (1/512 scale clamp)
        #   block 2: huge 4096.0 values (448.0 scale clamp + E2M1 6.0 clamp)
        #   block 3: exact RNE E2M1 tie boundaries with scale == 1.0
        nope[3].zero_()
        nope[3, :16] = torch.tensor(
            [0.0, -0.0] * 8, dtype=torch.bfloat16, device=self.device
        )
        nope[3, 16:32] = 1e-7
        nope[3, 32:48] = 4096.0
        tie_block = torch.tensor(
            [
                6.0,
                -6.0,
                0.25,
                -0.25,
                0.75,
                -0.75,
                1.25,
                -1.25,
                1.75,
                -1.75,
                2.5,
                -2.5,
                3.5,
                -3.5,
                5.0,
                -5.0,
            ],
            dtype=torch.bfloat16,
            device=self.device,
        )
        nope[3, 48:64] = tie_block
        rope[3].zero_()
        rope[3, 0:32:2] = tie_block
        rope[3, 1:32:2] = -0.0
        rope[3, 32:64:2] = 4096.0

        slots = torch.tensor([0, 63, 65, 191, -1], device=self.device)
        write_nvfp4_mla_cache(nope, rope, cache, slots)
        self.assertTrue(torch.all(backing[:, 64] == 0xAA).item())
        self.assertTrue(torch.all(backing[0, 1] == 0xAA).item())
        written = torch.stack([cache[0, 0], cache[0, 63], cache[1, 1], cache[2, 63]])
        # Verify 12B zero alignment pad (bytes 324..335) and bit-exact packing.
        self.assertTrue(
            torch.all(written[:, MLA_NOPE_BYTES + MLA_ROPE_BYTES :] == 0).item()
        )
        # Forced +0: block 0 of row 3 (all 0.0 / -0.0) must encode as 0x00, not 0x88.
        self.assertTrue(torch.all(written[3, :8] == 0).item())
        expected_pack = _pack_nvfp4_mla_rows_ref(nope, rope)
        torch.testing.assert_close(written, expected_pack[:4], rtol=0, atol=0)

        # Direct bit-exact check against Megatron-Bridge mla_cache_backend math.
        got_bf16 = transcode_flat_nvfp4_mla_to_bf16(written.unsqueeze(1))
        mb_nope = _megatron_bridge_fp8_group128_ref(
            _megatron_bridge_nvfp4_block16_no_gsf_ref(nope[:4])
        )
        rope_de = torch.cat((rope[:4, 0::2], rope[:4, 1::2]), dim=-1)
        mb_rope_de = _megatron_bridge_nvfp4_block16_no_gsf_ref(rope_de)
        mb_rope = torch.stack((mb_rope_de[:, :32], mb_rope_de[:, 32:]), dim=-1).flatten(
            -2
        )
        self.assertTrue(torch.equal(got_bf16, torch.cat((mb_nope, mb_rope), dim=-1)))

        physical = torch.tensor(
            [[191, 0, 63, -1], [63, 65, 191, -1]], device=self.device
        )
        fp8, remap = gather_selected_mla_fp8(cache, physical)
        torch.testing.assert_close(
            remap,
            torch.tensor(
                [[0, 1, 2, -1], [4, 5, 6, -1]], device=self.device, dtype=torch.int32
            ),
        )
        selected_src = expected_pack[[3, 0, 1, 1, 2, 3]]
        expected = _nvfp4_mla_rows_to_fp8_ref(selected_src)
        got = fp8.view(-1, FP8_MLA_ROW_BYTES)[[0, 1, 2, 4, 5, 6]]
        self._compare_fp8_rows(got, expected)

    def test_interleaved_rope_matches_training_deinterleaved_nvfp4_blocks(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.rope_emb_new import (
            NewMlaRotaryEmbeddingOp,
        )

        tokens, heads = 6, 4
        inv_freq = 1.0 / (
            8_000_000.0
            ** (torch.arange(0, 64, 2, dtype=torch.float32, device=self.device) / 64.0)
        )
        pos = torch.arange(tokens, dtype=torch.int32, device=self.device)
        freqs = torch.outer(pos.float(), inv_freq)
        cos_sin_cache = torch.cat(
            (torch.cos(freqs), torch.sin(freqs)), dim=-1
        ).contiguous()

        q_raw = torch.randn(
            (tokens, heads, 64), device=self.device, dtype=torch.bfloat16
        )
        k_raw = torch.randn((tokens, 64), device=self.device, dtype=torch.bfloat16)
        k_raw[:, 0::2] *= 0.05
        k_raw[:, 1::2] *= 32.0
        nope = torch.randn((tokens, 512), device=self.device, dtype=torch.bfloat16)

        cos_fp32 = torch.cat((torch.cos(freqs), torch.cos(freqs)), dim=-1)
        sin_fp32 = torch.cat((torch.sin(freqs), torch.sin(freqs)), dim=-1)

        def ref_rope_fp32(x):
            x_de = torch.cat((x[..., 0::2], x[..., 1::2]), dim=-1)
            x_rot = torch.cat((-x_de[..., 32:], x_de[..., :32]), dim=-1)
            c = cos_fp32.unsqueeze(1) if x.ndim == 3 else cos_fp32
            s = sin_fp32.unsqueeze(1) if x.ndim == 3 else sin_fp32
            return (x_de.float() * c + x_rot.float() * s).to(x.dtype)

        q_ref = ref_rope_fp32(q_raw)
        k_ref = ref_rope_fp32(k_raw)
        k_ref_q = _pack_nvfp4_mla_rows_ref(nope, k_ref, deinterleave_rope=False)
        k_ref_unpacked = _nvfp4_mla_rows_to_fp8_ref(k_ref_q, deinterleave_rope=False)[
            :, 528:
        ].view(torch.bfloat16)
        ref_dots = torch.einsum("thd,sd->ths", q_ref.float(), k_ref_unpacked.float())

        q_rt = q_raw.clone()
        k_rt = k_raw.clone()
        rope_op = NewMlaRotaryEmbeddingOp(
            cos_sin_cache=cos_sin_cache, is_neox_style=False
        )
        rope_op.forward(q_rt, k_rt, SimpleNamespace(positions_d=pos))
        cache = torch.zeros(
            (1, 64, MLA_ROW_BYTES), dtype=torch.uint8, device=self.device
        )
        write_nvfp4_mla_cache(
            nope,
            k_rt,
            cache,
            torch.arange(tokens, dtype=torch.int64, device=self.device),
            deinterleave_rope=True,
        )
        fp8_staged, _ = gather_selected_mla_fp8(
            cache,
            torch.arange(tokens, dtype=torch.int32, device=self.device).unsqueeze(0),
            deinterleave_rope=True,
        )
        k_rt_unpacked = (
            fp8_staged[0, :tokens, 0, 528:].contiguous().view(torch.bfloat16)
        )
        torch.testing.assert_close(
            torch.cat((k_rt_unpacked[:, 0::2], k_rt_unpacked[:, 1::2]), dim=-1),
            k_ref_unpacked,
            rtol=0,
            atol=0,
        )
        rt_dots = torch.einsum("thd,sd->ths", q_rt.float(), k_rt_unpacked.float())
        torch.testing.assert_close(rt_dots, ref_dots, rtol=1e-5, atol=1e-5)

        cos_bf16 = cos_fp32.to(torch.bfloat16)
        sin_bf16 = sin_fp32.to(torch.bfloat16)

        def ref_rope_bf16(x):
            x_de = torch.cat((x[..., 0::2], x[..., 1::2]), dim=-1)
            x_rot = torch.cat((-x_de[..., 32:], x_de[..., :32]), dim=-1)
            c = cos_bf16.unsqueeze(1) if x.ndim == 3 else cos_bf16
            s = sin_bf16.unsqueeze(1) if x.ndim == 3 else sin_bf16
            return x_de * c + x_rot * s

        q_mb = ref_rope_bf16(q_raw)
        k_mb = ref_rope_bf16(k_raw)
        k_mb_unpacked = _nvfp4_mla_rows_to_fp8_ref(
            _pack_nvfp4_mla_rows_ref(nope, k_mb, deinterleave_rope=False),
            deinterleave_rope=False,
        )[:, 528:].view(torch.bfloat16)
        mb_dots = torch.einsum("thd,sd->ths", q_mb.float(), k_mb_unpacked.float())

        wrong_staged = _nvfp4_mla_rows_to_fp8_ref(
            _pack_nvfp4_mla_rows_ref(nope, k_rt, deinterleave_rope=False),
            deinterleave_rope=False,
        )[:, 528:].view(torch.bfloat16)
        wrong_dots = torch.einsum("thd,sd->ths", q_rt.float(), wrong_staged.float())

        err_deinterleaved = (rt_dots - mb_dots).norm().item()
        err_interleaved_bug = (wrong_dots - mb_dots).norm().item()
        cos_sim = torch.nn.functional.cosine_similarity(
            rt_dots.flatten(), mb_dots.flatten(), dim=0
        ).item()
        self.assertGreater(cos_sim, 0.999)
        self.assertLess(err_deinterleaved, err_interleaved_bug * 0.5)

    def test_sparse_decode_multichunk_and_cuda_graph_selected_fp8(self):
        nope, rope = self._rows(192)
        cache = _pack_nvfp4_mla_rows_ref(nope, rope).view(3, 64, MLA_ROW_BYTES)
        fp8_pages = _nvfp4_mla_rows_to_fp8_ref(cache).unsqueeze(2)
        table = torch.tensor([[2, 0], [1, 2]], dtype=torch.int32, device=self.device)
        row_to_request = torch.tensor(
            [0, 0, 1, 1], dtype=torch.int32, device=self.device
        )
        q = torch.randn((4, 64, 576), dtype=torch.bfloat16, device=self.device)
        topk = torch.arange(64, dtype=torch.int32, device=self.device).repeat(4, 1)
        topk[::2] += 51
        topk[:, 2] = -1
        topk[3].fill_(-1)
        op = flashmla_sparse_impl.SparseMlaNvfp4Op(
            64,
            512,
            64,
            128,
            64,
            1.0,
            64,
            use_cuda_graph=True,
        )
        self.assertIsInstance(op, flashmla_sparse_impl.SparseMlaOp)
        self.assertNotIsInstance(op, flashmla_sparse_impl.SparseMlaFp8Op)
        self.assertTrue(op.expects_paged_kv)
        self._plan(op, row_to_request, table, SimpleNamespace(is_prefill=True))
        self.assertIsNone(op._gather)
        self.assertIn((4, 64, 64), op._nvfp4_executor._chunk_sched_metas)
        physical = op._convert_topk_indices_to_global(topk).squeeze(1)
        expected = self._ref_attention(q, fp8_pages, physical, op.scale)

        def forward():
            return op.forward(q, cache, topk)

        torch.testing.assert_close(forward(), expected, rtol=0.02, atol=0.01)

        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            forward()
        torch.cuda.current_stream().wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warmup):
            captured = forward()

        topk[:] = 3
        topk[1, 5:17] = -1
        physical = op._convert_topk_indices_to_global(topk).squeeze(1)
        expected = self._ref_attention(q, fp8_pages, physical, op.scale)
        # Re-planning with the captured shape succeeds; changing q_len fails in plan().
        self._plan(op, row_to_request, table, SimpleNamespace(is_prefill=False))
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=0.02, atol=0.01)
        with self.assertRaisesRegex(ValueError, "CUDA graph replay changed scheduler"):
            self._plan(op, row_to_request[:2], table, SimpleNamespace(is_prefill=False))

        # Multi-chunk layer_id=0 regression: 5 queries with chunk_rows=2 runs
        # chunks of lengths (2, 2, 1) on layer_id=0 and must reuse immutable
        # chunk scheduler metadata without wiping it between equal-size chunks.
        q5 = torch.randn((5, 64, 576), dtype=torch.bfloat16, device=self.device)
        req5 = torch.tensor([0, 0, 1, 1, 0], dtype=torch.int32, device=self.device)
        topk5 = torch.arange(64, dtype=torch.int32, device=self.device).repeat(5, 1)
        topk5[::2] += 40
        topk5[:, 5] = -1
        eager_op = flashmla_sparse_impl.SparseMlaNvfp4Op(
            64,
            512,
            64,
            128,
            64,
            1.0,
            64,
            use_cuda_graph=False,
        )
        self._plan(eager_op, req5, table, SimpleNamespace(is_prefill=False))
        self.assertIsNone(eager_op._gather)
        physical5 = eager_op._convert_topk_indices_to_global(topk5).squeeze(1)
        expected5 = self._ref_attention(q5, fp8_pages, physical5, eager_op.scale)
        with patch.object(nvfp4_sparse_mla_op, "MAX_NVFP4_MLA_SELECTED_ROWS", 128):
            out0 = eager_op.forward(q5, cache, topk5, layer_id=0)
            out1 = eager_op.forward(q5, cache, topk5, layer_id=1)
        torch.testing.assert_close(out0, expected5, rtol=0.02, atol=0.01)
        torch.testing.assert_close(out1, expected5, rtol=0.02, atol=0.01)

    def test_bf16_activation_and_pinned_working_set(self):
        nope, rope = self._rows(128)
        packed = _pack_nvfp4_mla_rows_ref(nope, rope).view(2, 64, MLA_ROW_BYTES)
        pinned = torch.empty(packed.shape, dtype=torch.uint8, pin_memory=True)
        pinned.copy_(packed)
        work = PinnedMlaWorkingSet([pinned], 64, 64, self.device)
        logical = torch.full((1, 1, 64), -1, dtype=torch.int32, device=self.device)
        logical[0, 0, :3] = torch.tensor([127, 29, 103], device=self.device)
        physical = work.begin(logical)

        new_nope, new_rope = self._rows(1)
        scratch = torch.empty(
            (1, 1, MLA_ROW_BYTES), dtype=torch.uint8, device=self.device
        )
        write_nvfp4_mla_cache(
            new_nope,
            new_rope,
            scratch,
            torch.zeros((1,), dtype=torch.int64, device=self.device),
        )
        work.write(
            0,
            torch.tensor([29], dtype=torch.int32, device=self.device),
            scratch.flatten(0, 1),
        )
        packed[0, 29] = _pack_nvfp4_mla_rows_ref(new_nope, new_rope)[0]
        fp8 = _nvfp4_mla_rows_to_fp8_ref(packed).unsqueeze(2)
        q = torch.randn((1, 64, 576), dtype=torch.bfloat16, device=self.device)
        op = flashmla_sparse_impl.SparseMlaNvfp4Op(64, 512, 64, 128, 64, 1.0, 64)
        got = op.forward(q, work.layer_cache(0), logical, physical_indices=physical)
        want = self._ref_attention(q, fp8, logical.squeeze(1), op.scale)
        self.assertEqual(got.dtype, torch.bfloat16)
        torch.testing.assert_close(got, want, rtol=0.02, atol=0.01)

    def test_cp_packed_padding_and_rank_major_index_mapping(self):
        nope, rope = self._rows(16)
        rows = _pack_nvfp4_mla_rows_ref(nope, rope)
        cache = rows.view(8, 2, MLA_ROW_BYTES)
        # Include an empty middle request to exercise _find_req_for_rows.
        table = torch.tensor(
            [[4, 6], [-1, -1], [7, -1]], dtype=torch.int32, device=self.device
        )
        actual_lens = torch.tensor([3, 0, 1], dtype=torch.int32, device=self.device)
        starts = torch.tensor([0, 4, 4], dtype=torch.int32, device=self.device)
        local = gather_padded_nvfp4_mla_rows(
            cache, table, actual_lens, starts, total_rows=6
        )
        torch.testing.assert_close(local[[0, 1, 2, 4]], rows[[8, 9, 12, 14]])
        self.assertTrue(torch.all(local[[3, 5]] == 0).item())
        prealloc = torch.full_like(local, 0xCC)
        local_inplace = gather_padded_nvfp4_mla_rows(
            cache, table, actual_lens, starts, total_rows=6, out=prealloc
        )
        self.assertIs(local_inplace, prealloc)
        self.assertTrue(torch.equal(local_inplace, local))
        empty_bt = torch.empty((3, 0), dtype=torch.int32, device=self.device)
        zeroed = gather_padded_nvfp4_mla_rows(
            cache, empty_bt, actual_lens, starts, total_rows=6, out=prealloc
        )
        self.assertIs(zeroed, prealloc)
        self.assertTrue(torch.all(zeroed == 0).item())

        remote_rows = rows[:6]
        combined = torch.cat((local, remote_rows)).unsqueeze(1)
        op = flashmla_sparse_cp_impl.SparseMlaNvfp4CPOp(64, 512, 64, 128, 64, 1.0, 128)
        self.assertIsInstance(op, flashmla_sparse_cp_impl.SparseMlaCPOpBase)
        self.assertNotIsInstance(op, flashmla_sparse_cp_impl.SparseMlaFp8CPOp)
        self.assertFalse(op.supports_cross_layer_prefetch)
        fp8_cp = flashmla_sparse_cp_impl.SparseMlaFp8CPOp(
            64, 512, 64, 128, 64, 1.0, 128
        )
        self.assertIsInstance(fp8_cp, flashmla_sparse_cp_impl.SparseMlaCPOpBase)
        self.assertTrue(fp8_cp.supports_cross_layer_prefetch)

        op.precomputed_kv_offsets = torch.tensor(
            [0, 5], device=self.device, dtype=torch.int32
        )
        op.sharded_kv_restore_indices = torch.tensor(
            [0, 1, 2, 6, 7, 4, 10], device=self.device, dtype=torch.int32
        )
        q = torch.randn((2, 64, 576), device=self.device, dtype=torch.bfloat16)
        topk = torch.full((2, 128), -1, dtype=torch.int32, device=self.device)
        topk[0, :3] = torch.tensor([4, 0, 3], device=self.device)
        topk[1, :2] = torch.tensor([1, 0], device=self.device)
        expected_ids = topk.clone()
        expected_ids[0, :3] = torch.tensor([7, 0, 6], device=self.device)
        expected_ids[1, :2] = torch.tensor([10, 4], device=self.device)
        for deinterleave in (True, False):
            with self.subTest(phase="flat_bf16", deinterleave_rope=deinterleave):
                got_flat = transcode_flat_nvfp4_mla_to_bf16(
                    combined, deinterleave_rope=deinterleave
                )
                want_bf16 = _nvfp4_mla_rows_to_bf16_qad_ref(
                    combined.squeeze(1), deinterleave_rope=deinterleave
                )
                self.assertEqual(tuple(got_flat.shape), (12, MLA_BF16_DIM))
                self.assertEqual(got_flat.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(got_flat, want_bf16))
                self.assertTrue((got_flat[[3, 5]] == 0).all().item())
        bf16_ref = _nvfp4_mla_rows_to_bf16_qad_ref(combined.squeeze(1))
        want_bf16_attn = self._ref_attention_bf16(q, bf16_ref, expected_ids, op.scale)
        fp8_pages = torch.zeros(
            (1, 64, 1, FP8_MLA_ROW_BYTES), device=self.device, dtype=torch.uint8
        )
        fp8_pages[0, :12] = _nvfp4_mla_rows_to_fp8_ref(combined)
        want_fp8_attn = self._ref_attention(q, fp8_pages, expected_ids, op.scale)
        with patch.object(
            nvfp4_sparse_mla_op,
            "gather_selected_mla_fp8",
            side_effect=AssertionError("CP flat unique prefill must use BF16 path"),
        ):
            result = op._attend_nvfp4_cp(q, None, topk, combined, None)
        torch.testing.assert_close(result, want_bf16_attn, rtol=0, atol=0)
        torch.testing.assert_close(result, want_fp8_attn, rtol=0.02, atol=0.01)

    def test_gather_selected_mla_fp8_matches_reference_with_tail_and_448_boundary(
        self,
    ):
        nope, rope = self._rows(256)
        cache = _pack_nvfp4_mla_rows_ref(nope, rope).view(4, 64, MLA_ROW_BYTES)
        self._set_exact_448_boundary_row(cache[0, 8])
        flat_cache = cache.view(-1, MLA_ROW_BYTES)

        small_physical = torch.tensor(
            [[8, -1, 7]], dtype=torch.int32, device=self.device
        )
        # 33 * 63 = 2079 rows (multi-CTA, non-multiple of 4 for partial tail CTA).
        large_physical = torch.randint(
            0, 256, (33, 63), dtype=torch.int32, device=self.device
        )
        large_physical[0, :4] = torch.tensor(
            [8, 7, -1, 15], dtype=torch.int32, device=self.device
        )
        large_physical[-1, -2:] = torch.tensor(
            [-1, 8], dtype=torch.int32, device=self.device
        )

        for label, physical in (
            ("small_partial_cta", small_physical),
            ("multi_cta_tail", large_physical),
        ):
            flat_physical = physical.reshape(-1)
            total_count = flat_physical.numel()
            valid_mask = flat_physical >= 0
            expected_remap = torch.where(
                valid_mask,
                torch.arange(total_count, dtype=torch.int32, device=self.device),
                -1,
            ).view_as(physical)

            for deinterleave in (True, False):
                with self.subTest(shape=label, deinterleave_rope=deinterleave):
                    fp8, remap = gather_selected_mla_fp8(
                        cache, physical, deinterleave_rope=deinterleave
                    )
                    self.assertTrue(torch.equal(remap, expected_remap))

                    flat_fp8 = fp8.view(-1, FP8_MLA_ROW_BYTES)[:total_count]
                    # Exact 448 * 2^k boundary row must keep [1.0, 0.5, 0.25, 0.125] scales.
                    boundary_scales = (
                        flat_fp8[0, 512:528].contiguous().view(torch.float32)
                    )
                    torch.testing.assert_close(
                        boundary_scales,
                        torch.tensor(
                            [1.0, 0.5, 0.25, 0.125],
                            dtype=torch.float32,
                            device=self.device,
                        ),
                        rtol=0,
                        atol=0,
                    )
                    # Every valid row must match the IEEE-754 reference bit-exact.
                    ref_valid = _nvfp4_mla_rows_to_fp8_ref(
                        flat_cache[flat_physical[valid_mask].long()],
                        deinterleave_rope=deinterleave,
                    )
                    self.assertTrue(torch.equal(flat_fp8[valid_mask], ref_valid))

    def test_unique_paged_prefill_hbm_and_staging_tables(self):
        nope, rope = self._rows(320)
        cache = _pack_nvfp4_mla_rows_ref(nope, rope).view(5, 64, MLA_ROW_BYTES)
        self._set_exact_448_boundary_row(cache[3, 7])
        self._set_exact_448_boundary_row(cache[4, 5])

        # Empty total_kv_len returns empty output without launching the kernel.
        empty_bt = torch.empty((0, 2), dtype=torch.int32, device=self.device)
        empty_indptr = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.assertEqual(
            tuple(transcode_paged_nvfp4_mla_to_bf16(cache, empty_bt, empty_indptr, 0).shape),
            (0, MLA_BF16_DIM),
        )

        # 5 requests with empty requests at start, middle, and end.
        indptr = torch.tensor(
            [0, 0, 96, 96, 200, 200], dtype=torch.int32, device=self.device
        )
        hbm_table = torch.tensor(
            [[-1, -1], [3, 1], [-1, -1], [2, 4], [-1, -1]],
            dtype=torch.int32,
            device=self.device,
        )
        staged_cache = torch.stack([cache[3], cache[1], cache[2], cache[4]], dim=0)
        staged_table = torch.tensor(
            [[-1, -1], [0, 1], [-1, -1], [2, 3], [-1, -1]],
            dtype=torch.int32,
            device=self.device,
        )

        for label, src_cache, table in (
            ("hbm", cache, hbm_table),
            ("staging", staged_cache, staged_table),
        ):
            for deinterleave in (True, False):
                with self.subTest(table=label, deinterleave_rope=deinterleave):
                    got_rows = transcode_paged_nvfp4_mla_to_bf16(
                        src_cache, table, indptr, 200, deinterleave_rope=deinterleave
                    )
                    self.assertEqual(tuple(got_rows.shape), (200, MLA_BF16_DIM))
                    self.assertEqual(got_rows.dtype, torch.bfloat16)
                    expected = _nvfp4_mla_rows_to_bf16_qad_ref(
                        torch.cat(
                            [cache[3], cache[1, :32], cache[2], cache[4, :40]], dim=0
                        ),
                        deinterleave_rope=deinterleave,
                    )
                    self.assertTrue(torch.equal(got_rows, expected))

        # End-to-end SparseMlaNvfp4Op HBM prefill matches BF16 sparse_fwd bit-exact
        # (and FP8 _forward_selected within tolerance).
        op_table = torch.tensor(
            [[3, 1], [-1, -1], [2, 4]], dtype=torch.int32, device=self.device
        )
        op_indptr = torch.tensor(
            [0, 96, 96, 200], dtype=torch.int32, device=self.device
        )
        op_seq_lens = op_indptr[1:] - op_indptr[:-1]
        q_req_ids = torch.tensor(
            [0] * 5 + [2] * 3, dtype=torch.int32, device=self.device
        )
        q = torch.randn((8, 64, 576), dtype=torch.bfloat16, device=self.device)
        topk = torch.arange(128, dtype=torch.int32, device=self.device).repeat(8, 1)
        topk[:5] += 40
        topk[5:] += 30
        topk = torch.where(topk < op_seq_lens[q_req_ids.long(), None], topk, -1)
        topk[:, 3] = -1

        op = flashmla_sparse_impl.SparseMlaNvfp4Op(
            64, 512, 64, 128, 64, 1.0, 128, use_cuda_graph=False
        )
        params = SimpleNamespace(
            batch_indice_h=q_req_ids.cpu(),
            batch_indice_d=q_req_ids,
            prefill_ragged_kv_len_indptr_d=op_indptr,
        )
        op.plan(params, op_table, SimpleNamespace(is_prefill=True))
        self.assertIsNotNone(op._gather)
        self.assertEqual(op._gather.total_kv_len, 200)

        with patch.object(
            nvfp4_sparse_mla_op,
            "gather_selected_mla_fp8",
            side_effect=AssertionError("prefill unique path must not expand T*topk"),
        ):
            got_unique = op.forward(q, cache, topk, layer_id=0)

        ref_bf16 = _nvfp4_mla_rows_to_bf16_qad_ref(
            torch.cat([cache[3], cache[1, :32], cache[2], cache[4, :40]], dim=0)
        )
        ref_offsets = op_indptr[:-1][q_req_ids.long()].unsqueeze(1)
        ref_remapped = torch.where(topk >= 0, topk + ref_offsets, -1).to(torch.int32)
        want_bf16 = self._ref_attention_bf16(q, ref_bf16, ref_remapped, op.scale)
        torch.testing.assert_close(got_unique, want_bf16, rtol=0, atol=0)

        physical = op._convert_topk_indices_to_global(topk)
        got_selected = op._forward_selected(q, cache, physical, None)
        torch.testing.assert_close(got_unique, got_selected, rtol=0.02, atol=0.01)

    def test_layered_prefill_cache_staging_block_zero_unique_paged(self):
        nope, rope = self._rows(320)
        hbm_cache = _pack_nvfp4_mla_rows_ref(nope, rope).view(5, 64, MLA_ROW_BYTES)
        # Page 0 is reserved by BlockPool; fill with sentinel to catch stale reads.
        hbm_cache[0].fill_(0xAA)
        host_cache = torch.empty(
            hbm_cache.shape, dtype=torch.uint8, pin_memory=True
        )
        host_cache.copy_(hbm_cache)

        hbm_table_cpu = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        hbm_table = hbm_table_cpu.to(self.device)
        indptr_h = torch.tensor([0, 128, 256], dtype=torch.int32)
        indptr_d = indptr_h.to(self.device)

        q = torch.randn((4, 64, 576), dtype=torch.bfloat16, device=self.device)
        req_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=self.device)
        topk = torch.arange(128, dtype=torch.int32, device=self.device).repeat(4, 1)
        topk[0, 64:] = -1
        topk[2, 96:] = -1

        op = flashmla_sparse_impl.SparseMlaNvfp4Op(
            64, 512, 64, 128, 64, 1.0, 128, use_cuda_graph=False
        )
        params = SimpleNamespace(
            batch_indice_h=req_ids.cpu(),
            batch_indice_d=req_ids,
            prefill_ragged_kv_len_indptr_h=indptr_h,
            prefill_ragged_kv_len_indptr_d=indptr_d,
        )
        attn_inputs = SimpleNamespace(
            is_prefill=True,
            cache_store_inputs=None,
            kv_cache_kernel_block_id_host=hbm_table_cpu,
            kv_cache_block_id_host=hbm_table_cpu,
        )
        op.plan(params, hbm_table, attn_inputs)
        self.assertIsNotNone(op._gather)
        self.assertEqual(op._gather.total_kv_len, 256)

        fmha = SimpleNamespace(
            attn_inputs=attn_inputs,
            fmha_impl=op,
            fmha_params=params,
            rope_params=SimpleNamespace(
                slot_mapping=torch.tensor(
                    [1 * 64 + 63, 3 * 64 + 63],
                    dtype=torch.int64,
                    device=self.device,
                )
            ),
            write_cache_store_impl=None,
        )
        staged_mgr = ContiguousPrefillCache(
            [hbm_cache, host_cache],
            [0, 1],
            staging_tokens=4 * 64,
            hbm_layers=1,
            staging_layers=1,
        )
        staged_mgr.begin_forward(fmha)
        try:
            staged_mgr.before_layer(0)
            staged_mgr.prefetch_owner(0)
            hbm_out = op.forward(q, hbm_cache, topk, layer_id=0)

            staged_mgr.before_layer(1)
            backing_view = LayerKVCache()
            backing_view.kv_cache_base = host_cache
            with staged_mgr.attention(1, fmha, backing_view) as staged_kv:
                self.assertEqual(int(op.block_table[0, 0].item()), 0)
                with patch.object(
                    nvfp4_sparse_mla_op,
                    "gather_selected_mla_fp8",
                    side_effect=AssertionError(
                        "staged prefill must take BF16 unique path"
                    ),
                ):
                    staged_out = op.forward(
                        q, staged_kv.kv_cache_base, topk, layer_id=1
                    )
            self.assertIs(op.block_table, hbm_table)
        finally:
            staged_mgr.end_forward()

        self.assertGreater(staged_out[0].float().norm().item(), 0.0)
        torch.testing.assert_close(staged_out, hbm_out, rtol=0, atol=0)


def _cp_nvfp4_worker(rank: int, port: int) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
        device_id=device,
    )
    try:
        with patch.object(
            collective_torch, "_get_group", return_value=dist.group.WORLD
        ):
            pcfg = SimpleNamespace(
                tp_rank=rank,
                tp_size=2,
                prefill_cp_config=SimpleNamespace(kv_cache_sharded=True),
            )
            op = flashmla_sparse_cp_impl.SparseMlaNvfp4CPOp(
                64, 512, 64, 128, 4, 1.0, 128, parallelism_config=pcfg
            )
            op.attn_inputs = SimpleNamespace(is_prefill=True, cache_store_inputs=None)
            op.kv_cache_write_op = MlaKVCacheWriteOp(KvCacheDataType.NVFP4)
            op.block_table = torch.tensor([[1, 0]], dtype=torch.int32, device=device)
            op._gather = SimpleNamespace(total_kv_len=8, batch_size=1)
            op.kv_restore_unpad_indices = torch.arange(
                8, dtype=torch.int64, device=device
            )
            # 8 logical tokens sharded across rank 0 (page 1 slots 0..3 + page 0
            # slot 0) and rank 1 (page 1 slots 0..2).
            op.sharded_slot_mapping = torch.tensor(
                [4, 5, 6, 7, -1, -1, -1, 0]
                if rank == 0
                else [-1, -1, -1, -1, 4, 5, 6, -1],
                dtype=torch.int64,
                device=device,
            )
            op.mla_params = SimpleNamespace(slot_mapping=op.sharded_slot_mapping)
            op.sharded_actual_local_kv_lens = torch.tensor(
                [5 if rank == 0 else 3], dtype=torch.int32, device=device
            )
            op.sharded_local_kv_lens = torch.tensor(
                [8], dtype=torch.int32, device=device
            )
            op.sharded_workspace_starts = torch.tensor(
                [0], dtype=torch.int32, device=device
            )
            op.sharded_total_local_kv_len = 8
            op.sharded_kv_restore_indices = torch.tensor(
                [0, 1, 2, 3, 8, 9, 10, 4], dtype=torch.int32, device=device
            )
            op.total_local_ids = torch.arange(int(rank == 0), device=device)
            op.total_local_ids_is_identity = True
            op.precomputed_kv_offsets = torch.zeros(
                int(rank == 0), dtype=torch.int32, device=device
            )

            def rank_kv(owner):
                generator = torch.Generator(device).manual_seed(320 + owner)
                nope = torch.randn(
                    (4, 512), generator=generator, device=device, dtype=torch.bfloat16
                )
                rope = torch.randn(
                    (4, 64), generator=generator, device=device, dtype=torch.bfloat16
                )
                return nope, rope

            local_nope, local_rope = rank_kv(rank)
            cache = SimpleNamespace(
                kv_cache_base=torch.zeros(
                    (2, 4, MLA_ROW_BYTES), dtype=torch.uint8, device=device
                )
            )
            q = torch.randn(
                (int(rank == 0), 64, 576), dtype=torch.bfloat16, device=device
            )
            topk = torch.full(
                (int(rank == 0), 128), -1, dtype=torch.int32, device=device
            )
            if rank == 0:
                topk[0, :4] = torch.tensor([7, 4, 0, 6], device=device)

            def forward():
                return op.forward(
                    q,
                    local_nope,
                    local_rope,
                    topk,
                    op.total_local_ids,
                    kv_cache=cache,
                )

            def reference():
                n0, r0 = rank_kv(0)
                n1, r1 = rank_kv(1)
                all_packed = _pack_nvfp4_mla_rows_ref(
                    torch.cat((n0, n1), dim=0), torch.cat((r0, r1), dim=0)
                )
                ordered = all_packed[[7, 4, 0, 6]]
                reference_indices = torch.full_like(topk, -1)
                reference_indices[0, :4] = torch.arange(
                    4, device=device, dtype=torch.int32
                )
                bf16_kv = _nvfp4_mla_rows_to_bf16_qad_ref(ordered)
                expected_bf16, _, _ = flash_mla_sparse_fwd(
                    q,
                    bf16_kv.unsqueeze(1),
                    reference_indices.unsqueeze(1),
                    op.scale,
                    d_v=512,
                )
                fp8 = torch.zeros(
                    (1, 64, 1, FP8_MLA_ROW_BYTES), dtype=torch.uint8, device=device
                )
                fp8[0, :4, 0] = _nvfp4_mla_rows_to_fp8_ref(ordered)
                expected_fp8, _ = flash_mla_with_kvcache(
                    q=q.unsqueeze(0),
                    k_cache=fp8,
                    block_table=None,
                    cache_seqlens=None,
                    head_dim_v=512,
                    tile_scheduler_metadata=get_mla_metadata()[0],
                    is_fp8_kvcache=True,
                    indices=reference_indices.unsqueeze(0),
                    softmax_scale=op.scale,
                )
                return expected_bf16, expected_fp8.squeeze(0)

            # 1) Full eager path: real 2-GPU write_kv + history all_gather.
            got = forward()
            if rank == 0:
                want_bf16, want_fp8 = reference()
                torch.testing.assert_close(got, want_bf16, atol=0, rtol=0)
                torch.testing.assert_close(got, want_fp8, atol=0.01, rtol=0.02)
            else:
                assert got is None

            # 2) Pre-gathered packed history skips write_kv & history collective.
            prepared = op._gather_cp_history(cache)
            got_prepared = op.forward(
                q,
                None,
                None,
                topk,
                op.total_local_ids,
                kv_cache=cache,
                prepared_kv=prepared,
            )
            if rank == 0:
                torch.testing.assert_close(got_prepared, want_bf16, atol=0, rtol=0)
            else:
                assert got_prepared is None

            # 3) CUDA graph capture + replay on both ranks (with empty-Q rank 1).
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                forward()
            stream.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, stream=stream):
                    got = forward()
                cache.kv_cache_base.zero_()
                graph.replay()
                if rank == 0:
                    torch.testing.assert_close(got, want_bf16, atol=0, rtol=0)
                    torch.testing.assert_close(got, want_fp8, atol=0.01, rtol=0.02)
                else:
                    assert got is None
                torch.cuda.synchronize(device)
            finally:
                del graph
    finally:
        dist.destroy_process_group()


class Nvfp4MlaCpCollectiveTest(TestCase):
    @skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
    def test_sharded_prefill_collective_with_empty_query_rank(self):
        ports, locks = PortManager().get_consecutive_ports(1)
        try:
            mp.spawn(_cp_nvfp4_worker, args=(ports[0],), nprocs=2, join=True)
        finally:
            for lock in locks:
                lock.__exit__(None, None, None)


if __name__ == "__main__":
    main()
