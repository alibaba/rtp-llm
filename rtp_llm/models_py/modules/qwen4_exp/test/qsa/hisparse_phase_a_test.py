"""CPU-runnable Phase A HiSparse verification suite (TRITON_INTERPRET + offline SM100/SM103 compile).

Verifies without a GPU:
  1. Cold prefill (prefix_len=0) and all-resident prefill bypass HostPagedReader;
     host-backed prefix prefill activates it; redundant pre-RoPE validate_only
     resolve is removed while fail-closed RoPE write masking is preserved.
  2. GDN flashinfer_gdn_decode stays enabled on clean rows when qsa_host_row_errors
     is present, and maps errored rows fail-closed to (-1, -1) in
     fill_paged_decode_indices (verified via TRITON_INTERPRET + SM100/SM103 compile).
  3. Grouped QSA kernel (grouped_sparse_paged_fmha.py) supports HiSparse physical
     locators + separate hot-KV scratch pool on SM100 (10, 0), SM103 (10, 3), and
     SM120 (12, 0), matches FP32 reference & scalar fallback under TRITON_INTERPRET,
     dispatches from HostPagedReader.read(), and compiles cleanly on SM100 & SM103
     with bounded register spills (USE_SCRATCH_DELTA=True).
  4. Per-layer LayerHotCache isolation, in-place clear(), and zero-sync counter reads.
"""

from dataclasses import dataclass
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", tempfile.gettempdir())

import torch
import triton

from rtp_llm.models_py.kernels.cuda.qsa import grouped_sparse_paged_fmha as grouped_qsa
from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
    _merge_sparse_paged_splits_kernel,
    _sparse_paged_online_split_kernel,
    sparse_paged_gqa_attn,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa import fmha_validation
from rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader import (
    HostPagedReader,
    LayerHotCache,
    attention_kv_geometry,
    read_counter_tensor,
    required_host_payload_bytes,
    validate_host_preflight,
)
from rtp_llm.models_py.triton_kernels.fla.flashinfer_decode import (
    _fill_paged_decode_indices_kernel,
    fill_paged_decode_indices,
)


def _reference_physical_locators(
    q: torch.Tensor,
    resident: torch.Tensor,
    scratch: torch.Tensor,
    lengths: torch.Tensor,
    locators: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """Exact FP32 attention over direct physical locators spanning resident + scratch pools."""
    batch, q_heads, query_len, head_dim = q.shape
    kv_heads = resident.shape[2]
    group = q_heads // kv_heads
    resident_pages = resident.shape[0]
    scratch_pages = scratch.shape[0]
    scale = 1.0 / (head_dim ** 0.5)
    out = torch.zeros((batch, q_heads, query_len, head_dim), dtype=torch.float32)
    for b in range(batch):
        for s in range(query_len):
            if int(lengths[b, s].item()) <= 0:
                continue
            locs = locators[b, s]
            pages = locs // page_size
            valid = (
                (locs >= 0)
                & (pages > 0)
                & (pages < resident_pages + scratch_pages)
                & (pages != resident_pages)
            )
            idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            v_locs = locs[idx]
            v_pages = pages[idx]
            v_offs = v_locs % page_size
            for h in range(q_heads):
                kvh = h // group
                keys = []
                vals = []
                for p, off in zip(v_pages.tolist(), v_offs.tolist()):
                    if p < resident_pages:
                        keys.append(resident[p, 0, kvh, off].float())
                        vals.append(resident[p, 1, kvh, off].float())
                    else:
                        keys.append(scratch[p - resident_pages, 0, kvh, off].float())
                        vals.append(scratch[p - resident_pages, 1, kvh, off].float())
                k_mat = torch.stack(keys, dim=0)
                v_mat = torch.stack(vals, dim=0)
                scores = torch.matmul(q[b, h, s].float(), k_mat.T) * scale
                probs = torch.softmax(scores, dim=-1)
                out[b, h, s] = torch.matmul(probs, v_mat)
    return out.to(torch.bfloat16)


class _FakeCudaTensor:
    """Minimal tensor proxy reporting is_cuda=True for CPU-only dispatch tests."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self):
        return torch.device("cuda:0")

    def contiguous(self):
        return self

    def __getattr__(self, name):
        return getattr(self._t, name)


@dataclass
class _StubRopeParams:
    kv_cache_offset: torch.Tensor


class ColdPrefillAndDryRunBypassTest(unittest.TestCase):
    def _make_stub_impl(self, *, prefixes, host_table, is_prefill=True, is_target_verify=False):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import (
            SparseGqaFmhaImpl,
        )

        impl = SparseGqaFmhaImpl.__new__(SparseGqaFmhaImpl)
        impl.is_prefill = is_prefill
        impl.is_target_verify = is_target_verify
        impl.batch_invariant = False
        impl.head_num = 24
        impl.kv_head_num = 2
        impl.head_dim = 256
        impl.attn_configs = SimpleNamespace(indexer_topk=512)
        impl._host_reader = None
        impl.attn_inputs = SimpleNamespace(
            is_cuda_graph=False,
            prefix_lengths=torch.tensor(prefixes, dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor(host_table, dtype=torch.int32),
            qsa_host_pages=torch.zeros((len(prefixes), len(host_table[0]), 32), dtype=torch.uint8),
            qsa_host_row_generations=torch.arange(1, len(prefixes) + 1, dtype=torch.int64),
            qsa_host_row_errors=torch.zeros((len(prefixes),), dtype=torch.int32),
        )
        impl.rope_params = _StubRopeParams(
            kv_cache_offset=torch.arange(len(prefixes) * 4, dtype=torch.int32).view(len(prefixes), 1, 2, 2)
        )
        return impl

    def test_turn0_cold_prefill_bypasses_host_reader_and_paged_prefill(self):
        impl = self._make_stub_impl(prefixes=[0, 0], host_table=[[1, 2], [3, 4]])
        kv_cache = SimpleNamespace(
            qsa_host_offsets=(0, 0),
            seq_size_per_block=128,
            kv_cache_base=torch.empty((8, 2, 2, 128, 256), dtype=torch.bfloat16),
        )
        with patch(
            "rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader.HostPagedReader"
        ) as reader_cls:
            impl.prepare_host_reader(kv_cache, tokens=64, atom_tokens=4)
            reader_cls.assert_not_called()
        self.assertIsNone(impl._host_reader)
        self.assertFalse(fmha_validation.uses_paged_prefill(impl))

    def test_all_resident_prefix_prefill_bypasses_host_reader(self):
        # prefix_len=256 spans pages [0, 1]; both are GPU-resident (> 0).
        impl = self._make_stub_impl(prefixes=[256, 128], host_table=[[5, 6, 7], [8, 9, 0]])
        kv_cache = SimpleNamespace(
            qsa_host_offsets=(0, 0),
            seq_size_per_block=128,
            kv_cache_base=torch.empty((16, 2, 2, 128, 256), dtype=torch.bfloat16),
        )
        with patch(
            "rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader.HostPagedReader"
        ) as reader_cls:
            impl.prepare_host_reader(kv_cache, tokens=64, atom_tokens=4)
            reader_cls.assert_not_called()
        self.assertIsNone(impl._host_reader)
        self.assertTrue(fmha_validation.uses_paged_prefill(impl))

    def test_host_backed_prefix_prefill_activates_host_reader(self):
        # prefix_len=256 spans pages [0, 1]; page 0 is on Host (<= 0).
        impl = self._make_stub_impl(prefixes=[256], host_table=[[0, 6, 7]])
        kv_cache = SimpleNamespace(
            qsa_host_offsets=(0, 0),
            seq_size_per_block=128,
            kv_cache_base=torch.empty((16, 2, 2, 128, 256), dtype=torch.bfloat16),
        )
        sentinel = object()
        with patch(
            "rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader.HostPagedReader",
            return_value=sentinel,
        ) as reader_cls:
            impl.prepare_host_reader(kv_cache, tokens=64, atom_tokens=4)
            reader_cls.assert_called_once()
        self.assertIs(impl._host_reader, sentinel)

    def test_checked_rope_params_skips_redundant_validate_only_resolve_but_masks_errored_rows(self):
        impl = self._make_stub_impl(prefixes=[256, 256], host_table=[[0, 6], [0, 7]], is_prefill=False)
        impl._host_reader = MagicMock()
        impl._host_preflight_validated = True
        impl.attn_inputs.qsa_host_row_errors = torch.tensor([0, 2], dtype=torch.int32)
        orig_offset = torch.tensor(
            [[[[10, 12], [11, 13]]], [[[20, 22], [21, 23]]]], dtype=torch.int32
        )
        impl.rope_params = _StubRopeParams(kv_cache_offset=orig_offset)

        masked = impl._checked_rope_params(kv_cache=MagicMock(), plan=MagicMock())
        # Must NOT invoke redundant validate_only=True full resolve.
        impl._host_reader.resolve.assert_not_called()
        # Clean row 0 keeps its live offsets; errored row 1 is routed to dummy page 0.
        self.assertTrue(torch.equal(masked.kv_cache_offset[0], orig_offset[0]))
        self.assertEqual(masked.kv_cache_offset[1].flatten().tolist(), [0, 0, 1, 1])

    def test_checked_rope_params_masks_errored_rows_even_when_host_reader_is_none(self):
        # Prefill bypass sets _host_reader=None; pre-existing row_errors must still suppress live writes.
        impl = self._make_stub_impl(prefixes=[0, 0], host_table=[[5, 6], [7, 8]], is_prefill=True)
        impl._host_reader = None
        impl.attn_inputs.qsa_host_row_errors = torch.tensor([0, 3], dtype=torch.int32)
        orig_offset = torch.tensor(
            [[[[10, 12], [11, 13]]], [[[20, 22], [21, 23]]]], dtype=torch.int32
        )
        impl.rope_params = _StubRopeParams(kv_cache_offset=orig_offset)

        masked = impl._checked_rope_params(kv_cache=None, plan=None)
        self.assertTrue(torch.equal(masked.kv_cache_offset[0], orig_offset[0]))
        self.assertEqual(masked.kv_cache_offset[1].flatten().tolist(), [0, 0, 1, 1])

    def test_validate_host_preflight_catches_all_zero_and_truncated_host_pages_and_skips_padding(self):
        # 5 rows, 3 columns, page_tokens=128, resident_pages=16.
        kv_cache = SimpleNamespace(
            qsa_host_offsets=(4096, 0),
            seq_size_per_block=128,
            kv_cache_base=torch.empty((16, 2, 2, 128, 256), dtype=torch.bfloat16),
        )
        req_bytes = required_host_payload_bytes(kv_cache, kv_heads=2, head_dim=256)
        self.assertEqual(req_bytes, 4096 + 128 * 4 * 256 * 2)

        records = torch.zeros((5, 3, 4), dtype=torch.int64)
        generations = torch.tensor([11, 12, 13, 0, 15], dtype=torch.int64)
        device_table = torch.tensor(
            [
                [0, 5, 0],   # Row 0: col 0 valid host, col 1 resident, col 2 beyond visible -> clean
                [0, 5, 0],   # Row 1: col 0 non-resident with ALL-ZERO descriptor -> STALE (2)
                [0, 5, 0],   # Row 2: col 0 positive-but-truncated payload_bytes -> INVALID (3)
                [0, 0, 0],   # Row 3: padded CUDA Graph row (generation==0, visible==1) -> clean (0)
                [0, 5, 0],   # Row 4: col 0 misaligned address (0x1008) -> INVALID (3)
            ],
            dtype=torch.int32,
        )
        visible = torch.tensor([200, 200, 200, 1, 200], dtype=torch.int32)
        errors = torch.zeros((5,), dtype=torch.int32)

        # Row 0 col 0: valid aligned descriptor with exact required_payload_bytes.
        records[0, 0] = torch.tensor([0x1000, 7, req_bytes, 11], dtype=torch.int64)
        # Row 1 col 0: deliberately all-zero (missing descriptor for visible host page).
        # Row 2 col 0: positive but truncated (req_bytes - 16).
        records[2, 0] = torch.tensor([0x2000, 7, req_bytes - 16, 13], dtype=torch.int64)
        # Row 4 col 0: unaligned address.
        records[4, 0] = torch.tensor([0x1008, 7, req_bytes, 15], dtype=torch.int64)

        attn = SimpleNamespace(
            is_prefill=False,
            qsa_host_pages=records.view(torch.uint8),
            qsa_host_row_generations=generations,
            qsa_host_row_errors=errors,
            kv_cache_kernel_block_id_device=device_table,
            sequence_lengths_plus_1_device=visible,
        )
        validate_host_preflight(
            attn,
            page_tokens=128,
            resident_pages=16,
            required_payload_bytes=req_bytes,
        )
        self.assertEqual(errors.tolist(), [0, 2, 3, 0, 3])

    def test_attention_kv_geometry_supports_qwen4_exp_attention_without_attn_configs(self):
        # Real Qwen4ExpAttention has head_num, num_key_value_groups, head_dim and NO attn_configs.
        qwen4_attn_stub = SimpleNamespace(
            head_num=24,
            num_key_value_groups=12,
            head_dim=256,
        )
        self.assertFalse(hasattr(qwen4_attn_stub, "attn_configs"))
        kv_heads, head_dim = attention_kv_geometry(qwen4_attn_stub)
        self.assertEqual((kv_heads, head_dim), (2, 256))

        layer_cache = SimpleNamespace(
            qsa_host_offsets=(4096, 0),
            seq_size_per_block=128,
            kv_cache_base=torch.empty((16, 2, 2, 128, 256), dtype=torch.bfloat16),
        )
        req_bytes = required_host_payload_bytes(layer_cache, kv_heads, head_dim)
        self.assertEqual(req_bytes, 4096 + 128 * 4 * 256 * 2)

        # Objects with attn_configs continue to resolve via attn_configs.
        legacy_attn_stub = SimpleNamespace(
            attn_configs=SimpleNamespace(kv_head_num=1, size_per_head=128)
        )
        self.assertEqual(attention_kv_geometry(legacy_attn_stub), (1, 128))

    def test_validate_host_preflight_target_verify_suffix_and_active_write_and_slots(self):
        # Verify Target Verify (is_prefill=True, is_target_verify=True):
        #   - active write / suffix pages (col >= prefix_len // page_tokens) MUST be resident GPU (> 0)
        #     even if a valid host descriptor is present!
        #   - live rows with invalid persistent cache_slots (< 0 or >= slot_cap) are caught pre-GDN/RoPE!
        req_bytes = 4096 + 128 * 4 * 256 * 2
        records = torch.zeros((6, 4, 4), dtype=torch.int64)
        generations = torch.tensor([21, 22, 23, 24, 25, 0], dtype=torch.int64)
        prefix_lens = torch.tensor([256, 256, 256, 150, 256, 0], dtype=torch.int32)
        input_lens = torch.tensor([4, 4, 4, 4, 4, 0], dtype=torch.int32)
        cache_slots = torch.tensor([0, 1, 2, 3, -1, -1], dtype=torch.int32)
        device_table = torch.tensor(
            [
                [0, 0, 5, 0],   # Row 0: cols 0,1 valid Host prefix, col 2 resident suffix write -> CLEAN (0)
                [0, 0, 0, 0],   # Row 1: col 2 active suffix write page is non-resident EVEN WITH present=True -> INVALID (3)
                [0, 0, 5, 0],   # Row 2: col 1 sealed prefix page missing Host descriptor -> STALE (2)
                [0, 0, 0, 0],   # Row 3: prefix=150 (write_first_page=1), col 1 active write non-resident w/ present=True -> INVALID (3)
                [0, 0, 5, 0],   # Row 4: clean pages but cache_slots[4] == -1 (< 0) -> INVALID (3)
                [0, 0, 0, 0],   # Row 5: padded row (gen==0, input_len==0, slot==-1) -> CLEAN (0)
            ],
            dtype=torch.int32,
        )
        # Valid host descriptors on prefix pages (and deliberately on Row 1 col 2 & Row 3 col 1 active write pages!).
        for r, g in ((0, 21), (1, 22), (4, 25)):
            records[r, 0] = torch.tensor([0x1000, 7, req_bytes, g], dtype=torch.int64)
            records[r, 1] = torch.tensor([0x2000, 8, req_bytes, g], dtype=torch.int64)
        records[1, 2] = torch.tensor([0x3000, 9, req_bytes, 22], dtype=torch.int64)  # Present on active write col 2!
        records[2, 0] = torch.tensor([0x1000, 7, req_bytes, 23], dtype=torch.int64)  # Col 1 deliberately all-zero.
        records[3, 0] = torch.tensor([0x1000, 7, req_bytes, 24], dtype=torch.int64)
        records[3, 1] = torch.tensor([0x2000, 8, req_bytes, 24], dtype=torch.int64)  # Present on active write col 1!

        errors = torch.zeros((6,), dtype=torch.int32)
        attn = SimpleNamespace(
            is_prefill=True,
            is_target_verify=True,
            is_cuda_graph=True,
            qsa_host_pages=records.view(torch.uint8),
            qsa_host_row_generations=generations,
            qsa_host_row_errors=errors,
            kv_cache_kernel_block_id_device=device_table,
            prefix_lengths_device=prefix_lens,
            input_lengths_device=input_lens,
            qsa_host_cache_slots=cache_slots,
            qsa_host_cache_slot_capacity=6,
        )
        validate_host_preflight(
            attn,
            page_tokens=128,
            resident_pages=16,
            required_payload_bytes=req_bytes,
        )
        self.assertEqual(errors.tolist(), [0, 3, 2, 3, 3, 0])

    def test_validate_host_preflight_offline_compile_sm100_and_sm103(self):
        env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
        code = """
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader import _validate_host_preflight

for arch in (100, 103):
    target = GPUTarget("cuda", arch, 32)
    for is_prefill in (False, True):
        for check_slots in (False, True):
            sig = dict(
                records="*i64", generations="*i64", device_table="*i32",
                prefix_or_seq="*i32", input_lengths="*i32", cache_slots="*i32",
                errors="*i32",
                page_tokens="i32", resident_pages="i32",
                required_payload_bytes="i64", slot_capacity="i32",
            )
            compiled = triton.compile(
                ASTSource(
                    _validate_host_preflight,
                    sig,
                    constexprs=dict(
                        IS_PREFILL=is_prefill,
                        CHECK_SLOTS=check_slots,
                        C=256,
                        TILE=128,
                    ),
                ),
                target=target,
            )
            assert compiled.asm["cubin"], f"SM{arch} prefill={is_prefill} slots={check_slots} missing cubin"
"""
        subprocess.run([sys.executable, "-c", code], env=env, check=True)


class FlashInferGdnRowErrorsTest(unittest.TestCase):
    def test_fill_paged_decode_indices_preserves_clean_rows_and_masks_errored_rows(self):
        block_map = torch.tensor(
            [[11, 12, 13], [21, 22, 23], [31, 32, 33]], dtype=torch.int32
        )
        seq_plus_1 = torch.tensor([129, 130, 1], dtype=torch.int32)
        alog = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.bfloat16)

        base_r, base_w, base_alog = fill_paged_decode_indices(
            block_map, seq_plus_1, 128, A_log=alog
        )
        clean_errors = torch.zeros(3, dtype=torch.int32)
        clean_r, clean_w, clean_alog = fill_paged_decode_indices(
            block_map, seq_plus_1, 128, A_log=alog, row_errors=clean_errors
        )
        self.assertTrue(torch.equal(clean_r, base_r))
        self.assertTrue(torch.equal(clean_w, base_w))
        self.assertTrue(torch.equal(clean_alog, base_alog))

        # Row 1 has a QSA host error -> fail-closed (-1, -1); row 0 stays identical.
        mixed_errors = torch.tensor([0, 2, 0], dtype=torch.int32)
        mix_r, mix_w, _ = fill_paged_decode_indices(
            block_map, seq_plus_1, 128, A_log=alog, row_errors=mixed_errors
        )
        self.assertEqual(mix_r.tolist(), [base_r[0].item(), -1, base_r[2].item()])
        self.assertEqual(mix_w.tolist(), [base_w[0].item(), -1, base_w[2].item()])

    def test_fill_paged_decode_indices_rejects_non_contiguous_row_errors(self):
        block_map = torch.ones((3, 2), dtype=torch.int32)
        seq_plus_1 = torch.tensor([129, 130, 131], dtype=torch.int32)
        non_contig = torch.zeros((6,), dtype=torch.int32)[::2]
        self.assertFalse(non_contig.is_contiguous())
        with self.assertRaises(ValueError):
            fill_paged_decode_indices(block_map, seq_plus_1, 128, row_errors=non_contig)

    def test_gdn_decode_adapter_dispatches_flashinfer_when_row_errors_present(self):
        from rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_adapter import (
            Qwen4FlashInferGdnDecode,
        )

        adapter = Qwen4FlashInferGdnDecode.__new__(Qwen4FlashInferGdnDecode)
        adapter.head_k_dim = 128
        adapter.head_v_dim = 128
        adapter.ssm_state_dtype = torch.float32
        adapter.local_num_k_heads = 2
        adapter.local_num_v_heads = 4
        adapter.alog = torch.zeros(4, dtype=torch.float32)
        adapter.dt_bias = torch.zeros(4, dtype=torch.float32)
        adapter._is_target_verify = lambda inputs, meta: False
        ssm_state = torch.zeros((4, 4, 128, 128), dtype=torch.float32)
        adapter._get_ssm_states = lambda kv: ssm_state

        row_errors = torch.zeros(2, dtype=torch.int32)
        inputs = SimpleNamespace(
            qsa_host_row_errors=row_errors,
            kv_cache_kernel_block_id_device=torch.ones((2, 2), dtype=torch.int32),
            sequence_lengths_plus_1_device=torch.tensor([10, 20], dtype=torch.int32),
        )
        mixed_qkv = _FakeCudaTensor(
            torch.zeros((2, (2 + 2 + 4) * 128), dtype=torch.bfloat16)
        )
        a = torch.zeros((2, 4), dtype=torch.bfloat16)
        b = torch.zeros((2, 4), dtype=torch.bfloat16)
        fake_out = torch.ones((2, 1, 4, 128), dtype=torch.bfloat16)

        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch(
                "rtp_llm.models_py.triton_kernels.fla.flashinfer_decode.flashinfer_gdn_decode",
                return_value=fake_out,
            ) as mock_fi,
        ):
            out = adapter._fla(mixed_qkv, b, a, torch.empty(1), 128, inputs, None)

        mock_fi.assert_called_once()
        self.assertIs(mock_fi.call_args.kwargs["row_errors"], row_errors)
        self.assertEqual(tuple(out.shape), (2, 4, 128))

    def test_fill_paged_decode_indices_offline_compile_sm100_and_sm103(self):
        env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
        code = """
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from rtp_llm.models_py.triton_kernels.fla.flashinfer_decode import _fill_paged_decode_indices_kernel

for arch in (100, 103):
    target = GPUTarget("cuda", arch, 32)
    for has_err in (False, True):
        sig = dict(
            seq_ptr="*i32", map_ptr="*i32", read_ptr="*i32", write_ptr="*i32",
            alog_in_ptr="*bf16", alog_out_ptr="*fp32", row_errors_ptr="*i32",
            seq_size="i32", map_stride="i32", alog_stride="i32",
            n_pages="i32", batch="i32", hv="i32",
        )
        src = ASTSource(
            _fill_paged_decode_indices_kernel,
            sig,
            constexprs=dict(BLOCK=256, CAST_ALOG=True, HAS_ROW_ERRORS=has_err),
        )
        compiled = triton.compile(src, target=target)
        assert compiled.asm["cubin"], f"SM{arch} has_err={has_err} missing cubin"
"""
        subprocess.run([sys.executable, "-c", code], env=env, check=True)


class GroupedQsaPhysicalLocatorsTest(unittest.TestCase):
    def test_grouped_physical_locators_triton_interpret_parity(self):
        torch.manual_seed(42)
        batch, q_heads, kv_heads, query_len, head_dim = 4, 12, 1, 1, 256
        page_size = 128
        resident_pages = 6
        scratch_pages = 5
        width = 2051
        splits = 8

        q = torch.randn((batch, q_heads, query_len, head_dim), dtype=torch.bfloat16) * 0.5
        resident = torch.randn(
            (resident_pages, 2, kv_heads, page_size, head_dim), dtype=torch.bfloat16
        ) * 0.5
        scratch = torch.randn(
            (scratch_pages, 2, kv_heads, page_size, head_dim), dtype=torch.bfloat16
        ) * 0.5
        # Sentinel pages (page 0 in resident, page 0 in scratch) filled with NaN
        # to prove masked/invalid locators never read them.
        resident[0].fill_(float("nan"))
        scratch[0].fill_(float("nan"))
        table = torch.ones((batch, 4), dtype=torch.int32)
        lengths = torch.tensor([[300], [300], [0], [300]], dtype=torch.int32)
        locators = torch.full((batch, query_len, width), -1, dtype=torch.int32)
        # Row 0: mixed resident pages [1..5] + scratch hot pages [resident_pages+1..resident_pages+4].
        row0_locs = [1 * page_size + i for i in range(64)] + [
            (resident_pages + 1) * page_size + i for i in range(64)
        ] + [(resident_pages + 2) * page_size + i for i in range(32)]
        locators[0, 0, : len(row0_locs)] = torch.tensor(row0_locs, dtype=torch.int32)
        # Row 1: scratch-only hot pages + invalid sentinel page (resident_pages) mixed in.
        row1_locs = [
            (resident_pages + 3) * page_size + i for i in range(80)
        ] + [resident_pages * page_size + 5, 0, (resident_pages + scratch_pages + 2) * page_size]
        locators[1, 0, : len(row1_locs)] = torch.tensor(row1_locs, dtype=torch.int32)
        # Row 2: zero-length row (resolver always emits -1 locators; grouped also gates on length > 0).
        # Row 3: all -1 (errored row, must output exact 0).

        partial_grouped = torch.empty((batch, q_heads, query_len, splits, head_dim + 2), dtype=torch.float32)
        grouped_qsa.grouped_sparse_paged_split(
            q,
            resident,
            table,
            lengths,
            locators,
            partial_grouped,
            page_size=page_size,
            splits=splits,
            physical_locators=True,
            scratch=(scratch, None),
        )
        out_grouped = torch.empty_like(q)
        _merge_sparse_paged_splits_kernel[(batch * q_heads * query_len,)](
            partial_grouped,
            out_grouped,
            out_grouped,
            D=head_dim,
            NUM_SPLITS=splits,
            HEADS=q_heads,
            QUERIES=query_len,
            WITH_GATE=False,
        )

        # Build an equivalent single-pool layout and logical block table covering
        # the exact same valid resident + scratch pages, and run the baseline
        # grouped kernel (PHYSICAL_LOCATORS=False, SEPARATE_SCRATCH=False).
        # Under TRITON_INTERPRET=1 (where numpy lacks native bf16 in tl.dot),
        # both execute identical tl.dot math, so bit-exact equality proves the
        # physical-locator + separate-scratch addressing & masking are exact.
        unified_cache = torch.cat([resident, scratch[1:]], dim=0)
        unified_table = torch.tensor(
            [
                [1, resident_pages, resident_pages + 1, 0],
                [resident_pages + 2, 0, 0, 0],
                [1, 0, 0, 0],
                [1, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        logical_sel = torch.full((batch, query_len, width), -1, dtype=torch.int32)
        # Map row0_locs to logical pages 0 (resident p1), 1 (scratch p1), 2 (scratch p2).
        row0_logical = list(range(64)) + [1 * page_size + i for i in range(64)] + [
            2 * page_size + i for i in range(32)
        ]
        logical_sel[0, 0, : len(row0_logical)] = torch.tensor(row0_logical, dtype=torch.int32)
        # Map row1_locs valid entries to logical page 0 (scratch p3); invalid entries stay -1.
        logical_sel[1, 0, :80] = torch.arange(80, dtype=torch.int32)
        unified_lengths = torch.tensor([[3 * page_size], [page_size], [0], [page_size]], dtype=torch.int32)

        partial_unified = torch.empty_like(partial_grouped)
        grouped_qsa.grouped_sparse_paged_split(
            q,
            unified_cache,
            unified_table,
            unified_lengths,
            logical_sel,
            partial_unified,
            page_size=page_size,
            splits=splits,
            physical_locators=False,
            scratch=None,
        )
        out_unified = torch.empty_like(q)
        _merge_sparse_paged_splits_kernel[(batch * q_heads * query_len,)](
            partial_unified,
            out_unified,
            out_unified,
            D=head_dim,
            NUM_SPLITS=splits,
            HEADS=q_heads,
            QUERIES=query_len,
            WITH_GATE=False,
        )
        torch.testing.assert_close(out_grouped, out_unified, atol=0.0, rtol=0.0)
        self.assertTrue(torch.equal(out_grouped[2], torch.zeros_like(out_grouped[2])))
        self.assertTrue(torch.equal(out_grouped[3], torch.zeros_like(out_grouped[3])))

        # Also verify exact FP32 numerical parity against PyTorch reference via
        # the FP32 scalar split kernel over the exact same physical locators + scratch.
        partial_scalar = torch.empty_like(partial_grouped)
        _sparse_paged_online_split_kernel[(query_len * splits, batch, q_heads)](
            q,
            resident,
            resident,
            scratch,
            scratch,
            table,
            lengths,
            locators,
            partial_scalar,
            *q.stride()[:3],
            *resident.stride()[:4],
            0, 0, 0, 0,
            *table.stride(),
            *lengths.stride(),
            *locators.stride()[:2],
            width,
            int(table.shape[1]),
            resident_pages,
            scratch_pages,
            scratch.stride(0),
            scratch.stride(0),
            HAS_COUNT=False,
            PHYSICAL_LOCATORS=True,
            SEPARATE_SCRATCH=True,
            FP8_CACHE=False,
            H_Q=q_heads,
            H_KV=kv_heads,
            QUERY_LEN=query_len,
            PAGE_SIZE=page_size,
            D=head_dim,
            SCALE=1.0 / (head_dim ** 0.5),
            BLOCK_K=64,
            NUM_SPLITS=splits,
            BLOCKS_PER_SPLIT=triton.cdiv(width, 64 * splits),
        )
        out_scalar = torch.empty_like(q)
        _merge_sparse_paged_splits_kernel[(batch * q_heads * query_len,)](
            partial_scalar,
            out_scalar,
            out_scalar,
            D=head_dim,
            NUM_SPLITS=splits,
            HEADS=q_heads,
            QUERIES=query_len,
            WITH_GATE=False,
        )
        expected = _reference_physical_locators(q, resident, scratch, lengths, locators, page_size)
        torch.testing.assert_close(out_scalar, expected, atol=2e-3, rtol=1e-2)

    def test_dispatch_gate_admits_sm100_and_sm103_hisparse_bf16_decode(self):
        batch, heads, kv_heads, query_len, dim = 8, 24, 2, 1, 256
        q = _FakeCudaTensor(torch.zeros((batch, heads, query_len, dim), dtype=torch.bfloat16))
        cache = _FakeCudaTensor(torch.zeros((16, 2, kv_heads, 128, dim), dtype=torch.bfloat16))
        scratch = _FakeCudaTensor(torch.zeros((10, 2, kv_heads, 128, dim), dtype=torch.bfloat16))
        table = _FakeCudaTensor(torch.ones((batch, 4), dtype=torch.int32))
        lengths = _FakeCudaTensor(torch.full((batch, query_len), 256, dtype=torch.int32))
        locators = _FakeCudaTensor(torch.zeros((batch, query_len, 2051), dtype=torch.int32))
        partial = _FakeCudaTensor(torch.zeros((batch, heads, query_len, 8, 258), dtype=torch.float32))
        output = _FakeCudaTensor(torch.zeros_like(q._t))

        for cap in ((10, 0), (10, 3), (12, 0)):
            with patch.object(torch.cuda, "get_device_capability", return_value=cap):
                self.assertTrue(
                    grouped_qsa.is_supported(
                        q,
                        cache,
                        table,
                        lengths,
                        locators,
                        partial,
                        page_size=128,
                        splits=8,
                        block_k=64,
                        physical_locators=True,
                        scratch=(scratch, None),
                    ),
                    f"grouped QSA must support HiSparse BF16 decode on {cap}",
                )
                # Verify sparse_paged_gqa_attn actually routes into grouped_sparse_paged_split
                # (NOT scalar _sparse_paged_online_split_kernel) when _physical_locators=True!
                with (
                    patch.object(grouped_qsa, "grouped_sparse_paged_split") as mock_grouped,
                    patch(
                        "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha._merge_sparse_paged_splits_kernel"
                    ),
                ):
                    sparse_paged_gqa_attn(
                        q,
                        cache,
                        table,
                        lengths,
                        locators,
                        page_size=128,
                        kv_head_num=kv_heads,
                        _physical_locators=True,
                        _output_workspace=(output, partial),
                        _scratch=(scratch, None),
                    )
                    mock_grouped.assert_called_once()
                    self.assertTrue(mock_grouped.call_args.kwargs["physical_locators"])
                    self.assertEqual(mock_grouped.call_args.kwargs["scratch"], (scratch, None))

        # Verify SM100 (GB200) BF16 decode is admitted for physical_locators=False too,
        # while non-Blackwell capabilities (e.g., Hopper SM90) stay strictly OFF.
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
            self.assertTrue(
                grouped_qsa.is_supported(
                    q, cache, table, lengths, locators, partial,
                    page_size=128, splits=8, block_k=64,
                    physical_locators=False, scratch=None,
                )
            )
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
            self.assertFalse(
                grouped_qsa.is_supported(
                    q, cache, table, lengths, locators, partial,
                    page_size=128, splits=8, block_k=64,
                    physical_locators=False, scratch=None,
                )
            )
            self.assertFalse(
                grouped_qsa.is_supported(
                    q, cache, table, lengths, locators, partial,
                    page_size=128, splits=8, block_k=64,
                    physical_locators=True, scratch=(scratch, None),
                )
            )

        # Verify SM100, SM103 AND SM120 exclude FP8 KV for physical_locators=True,
        # and SM100/SM103 exclude multi-query (q_len=2).
        cache_fp8 = _FakeCudaTensor(torch.zeros((16, 2, kv_heads, 128, dim), dtype=torch.float8_e4m3fn))
        scale_fp8 = _FakeCudaTensor(torch.ones((16, 2, kv_heads, 128), dtype=torch.float32))
        scratch_fp8 = _FakeCudaTensor(torch.zeros((10, 2, kv_heads, 128, dim), dtype=torch.float8_e4m3fn))
        scratch_scale = _FakeCudaTensor(torch.ones((10, 2, kv_heads, 128), dtype=torch.float32))
        q_multi = _FakeCudaTensor(torch.zeros((batch, heads, 2, dim), dtype=torch.bfloat16))
        lengths_m = _FakeCudaTensor(torch.full((batch, 2), 256, dtype=torch.int32))
        locators_m = _FakeCudaTensor(torch.zeros((batch, 2, 2051), dtype=torch.int32))
        partial_m = _FakeCudaTensor(torch.zeros((batch, heads, 2, 8, 258), dtype=torch.float32))
        for cap in ((10, 0), (10, 3), (12, 0)):
            with patch.object(torch.cuda, "get_device_capability", return_value=cap):
                self.assertFalse(
                    grouped_qsa.is_supported(
                        q, cache_fp8, table, lengths, locators, partial,
                        page_size=128, splits=8, block_k=64, scale=scale_fp8,
                        physical_locators=True, scratch=(scratch_fp8, scratch_scale),
                    ),
                    f"FP8 physical_locators must stay on scalar FP32-dequant path on {cap}",
                )
        for cap in ((10, 0), (10, 3)):
            with patch.object(torch.cuda, "get_device_capability", return_value=cap):
                self.assertFalse(
                    grouped_qsa.is_supported(
                        q_multi, cache, table, lengths_m, locators_m, partial_m,
                        page_size=128, splits=8, block_k=64,
                        physical_locators=True, scratch=(scratch, None),
                    )
                )

    def test_grouped_physical_locators_offline_compile_sm100_and_sm103_bounded_spills(self):
        env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
        code = """
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from rtp_llm.models_py.kernels.cuda.qsa import grouped_sparse_paged_fmha as grouped_qsa

kernel = grouped_qsa._grouped_sparse_paged_split_kernel
kv_heads, page_size, dim = 2, 128, 256
cp, ckv, ch, ct = 2 * kv_heads * page_size * dim, kv_heads * page_size * dim, page_size * dim, dim
for arch in (100, 103):
    target = GPUTarget("cuda", arch, 32)
    for separate_scratch, use_delta in ((False, False), (True, True)):
        constants = dict(
            QB=24 * dim, QH=dim, QS=dim, CP=cp, CKV=ckv, CH=ch, CT=ct,
            BTW=128, S=1, PAGE=page_size, PAGES=1024, WIDTH=2051, ROW_WIDTH=2051,
            HAS_COUNT=False, BK=64, NS=8, NB=triton.cdiv(2051, 64 * 8),
            HQ=24, HG=12, FP8_CACHE=False, SP=0, SKV=0, SH=0, ST=0,
            ROTATE_TILES=False, FP16_PV=False, DRAFT_CU=None, DRAFT_INPUT=False,
            DRAFT_QS=0, DRAFT_LENGTHS=None, DRAFT_PREFIX=None,
            PHYSICAL_LOCATORS=True, SEPARATE_SCRATCH=separate_scratch,
            USE_SCRATCH_DELTA=use_delta,
        )
        # Match runtime Triton specialization: SCP/SSP are int32 strides while
        # pointer deltas are int64.
        sig = dict(
            q="*bf16", cache="*bf16", scale="*bf16", table="*i32",
            lengths="*i32", selected="*i32", partial="*fp32",
            scratch_cache="*bf16", scratch_scale="*bf16",
            scratch_pages="i32", SCP="i32", SSP="i32",
            scratch_delta="i64", scratch_scale_delta="i64",
        )
        compiled = triton.compile(
            ASTSource(kernel, sig, constexprs=constants),
            target=target,
            options={"num_warps": 4, "num_stages": 2, "enable_fp_fusion": False},
        )
        assert compiled.asm["cubin"], f"SM{arch} missing cubin"
        shared = compiled.metadata.shared
        assert 0 < shared <= 64 * 1024, f"SM{arch} unexpected shared={shared}"
        n_spills = getattr(compiled, "n_spills", 0)
        assert n_spills <= 128, f"SM{arch} excessive n_spills={n_spills}"
"""
        subprocess.run([sys.executable, "-c", code], env=env, check=True)


class LayerHotCacheAndCountersTest(unittest.TestCase):
    def test_per_layer_hot_cache_isolation_slicing_and_in_place_clear(self):
        cache_l0 = LayerHotCache(
            max_batch=8,
            hot_pages_per_row=4,
            page_tokens=128,
            atom_tokens=4,
            kv_heads=2,
            head_dim=256,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
        cache_l4 = LayerHotCache(
            max_batch=8,
            hot_pages_per_row=4,
            page_tokens=128,
            atom_tokens=4,
            kv_heads=2,
            head_dim=256,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
        self.assertNotEqual(cache_l0.kv.data_ptr(), cache_l4.kv.data_ptr())
        self.assertEqual(cache_l0.hot_atoms, 128)

        kv4, kv4_flat, scale4, meta4 = cache_l0.view_for_batch(4)
        self.assertEqual(tuple(kv4.shape), (1 + 4 * 4, 2, 2, 128, 256))
        self.assertEqual(tuple(kv4_flat.shape), (17, 2 * 2 * 128 * 256))
        self.assertIsNone(scale4)
        self.assertEqual(tuple(meta4[0].shape), (4, 128))
        self.assertEqual(meta4[4][0].tolist(), list(range(128)))

        # Mutate metadata and verify clear() resets in place without changing addresses.
        addr_ptr = cache_l0.slot_addr.data_ptr()
        lru_ptr = cache_l0.lru_slots.data_ptr()
        cache_l0.slot_addr.fill_(999)
        cache_l0.slot_generation.fill_(77)
        cache_l0.slot_atom_in_page.fill_(3)
        cache_l0.slot_logical_atom.fill_(42)
        cache_l0.lru_slots.fill_(0)
        cache_l0.clear()
        self.assertEqual(cache_l0.slot_addr.data_ptr(), addr_ptr)
        self.assertEqual(cache_l0.lru_slots.data_ptr(), lru_ptr)
        self.assertEqual(cache_l0.slot_addr.count_nonzero().item(), 0)
        self.assertEqual(cache_l0.slot_generation.count_nonzero().item(), 0)
        self.assertTrue((cache_l0.slot_atom_in_page == -1).all())
        self.assertTrue((cache_l0.slot_logical_atom == -1).all())
        self.assertEqual(cache_l0.lru_slots[0].tolist(), list(range(128)))

    def test_zero_sync_counter_read_reset_and_uint64_unsigned_decode(self):
        counters = torch.tensor(
            [120, 540, -(1 << 63), -1], dtype=torch.int64
        )
        stats = read_counter_tensor(counters, reset=False)
        self.assertEqual(
            stats,
            {
                "resident_hits": 120,
                "hot_cache_hits": 540,
                "host_misses": 1 << 63,
                "host_miss_bytes": (1 << 64) - 1,
            },
        )
        read_counter_tensor(counters, reset=True)
        self.assertEqual(counters.tolist(), [0, 0, 0, 0])

    def test_bounded_single_cache_per_layer_and_frozen_graph_pointer_immutability(self):
        class _FakeWorkspace:
            def __init__(self, *args):
                self.args = args
                self.counters = torch.zeros((4,), dtype=torch.int64)

            def reset_hot_cache(self):
                pass

        shared_caches = {}
        kv_pool = torch.empty((16, 2, 1, 128, 32), dtype=torch.bfloat16)
        layer0 = SimpleNamespace(tag="main", layer_id=0)
        layer4 = SimpleNamespace(tag="main", layer_id=4)

        with patch("rtp_llm.ops.compute_ops.QsaHostGatherWorkspace", _FakeWorkspace):
            # Capture largest bucket B=8 with fixed hot_pages independent of columns.
            r_graph = HostPagedReader(
                batch=8, columns=128, queries=1, width=2051, page_tokens=128, atom_tokens=4,
                q_heads=12, kv_heads=1, head_dim=32, kv_pool=kv_pool,
                max_slots=8, persistent=True, is_cuda_graph=True,
                layer_hot_caches=shared_caches,
            )
            r_graph.preallocate_layer(layer0, freeze=True)
            r_graph.preallocate_layer(layer4, freeze=True)
            self.assertEqual(len(shared_caches), 2)
            frozen0 = shared_caches[("main", 0, torch.bfloat16)]
            self.assertTrue(frozen0.frozen)
            self.assertEqual(frozen0.max_slots, 8)
            self.assertEqual(frozen0.hot_pages_per_row, 34)
            frozen0_kv_ptr = frozen0.kv.data_ptr()
            frozen0_addr_ptr = frozen0.slot_addr.data_ptr()

            # Varying eager columns (4, 16, 64, 1024) reuse the exact same single cache per layer.
            for cols in (4, 16, 64, 1024):
                r_eager = HostPagedReader(
                    batch=4, columns=cols, queries=1, width=2051, page_tokens=128, atom_tokens=4,
                    q_heads=12, kv_heads=1, head_dim=32, kv_pool=kv_pool,
                    max_slots=8, persistent=True, is_cuda_graph=False,
                    layer_hot_caches=shared_caches,
                )
                cache, use_slots = r_eager._get_layer_hot_cache(layer0)
                self.assertTrue(use_slots)
                self.assertIs(cache, frozen0)
            self.assertEqual(len(shared_caches), 2)

            # Oversized eager call (batch > 8) MUST NOT replace or free frozen graph cache.
            r_big = HostPagedReader(
                batch=12, columns=128, queries=1, width=2051, page_tokens=128, atom_tokens=4,
                q_heads=12, kv_heads=1, head_dim=32, kv_pool=kv_pool,
                max_slots=12, persistent=True, is_cuda_graph=False,
                layer_hot_caches=shared_caches,
            )
            ephem, use_slots = r_big._get_layer_hot_cache(layer0)
            self.assertFalse(use_slots)
            self.assertIsNot(ephem, frozen0)
            self.assertIs(shared_caches[("main", 0, torch.bfloat16)], frozen0)
            self.assertEqual(frozen0.kv.data_ptr(), frozen0_kv_ptr)
            self.assertEqual(frozen0.slot_addr.data_ptr(), frozen0_addr_ptr)
            self.assertEqual(len(shared_caches), 2)

            # Ragged eager prefill (persistent=False) never inserts into shared_caches.
            r_ragged = HostPagedReader(
                batch=1, columns=128, queries=8, width=2051, page_tokens=128, atom_tokens=4,
                q_heads=12, kv_heads=1, head_dim=32, kv_pool=kv_pool,
                max_slots=1, persistent=False, is_cuda_graph=False,
                layer_hot_caches=shared_caches,
            )
            ephem_rag, use_slots_rag = r_ragged._get_layer_hot_cache(layer0)
            self.assertFalse(use_slots_rag)
            self.assertIsNot(ephem_rag, frozen0)
            self.assertEqual(len(shared_caches), 2)

            # Oversized CUDA Graph bucket must fail closed instead of replacing frozen cache.
            with self.assertRaises(RuntimeError):
                HostPagedReader(
                    batch=16, columns=128, queries=1, width=2051, page_tokens=128, atom_tokens=4,
                    q_heads=12, kv_heads=1, head_dim=32, kv_pool=kv_pool,
                    max_slots=8, persistent=True, is_cuda_graph=True,
                    layer_hot_caches=shared_caches,
                )

            # Eager overflow (batch > slot_cap) must fall back to ephemeral 1:1 scratch
            # (persistent=False, effective_slots=None) instead of widening max_slots.
            overflow_caches = {}
            r_overflow = HostPagedReader(
                batch=12, columns=128, queries=1, width=2051, page_tokens=128, atom_tokens=4,
                q_heads=12, kv_heads=1, head_dim=32, kv_pool=kv_pool,
                max_slots=8, persistent=True, is_cuda_graph=False,
                layer_hot_caches=overflow_caches,
            )
            self.assertFalse(r_overflow.persistent)
            _, use_slots_ovf = r_overflow._get_layer_hot_cache(layer0)
            self.assertFalse(use_slots_ovf)
            self.assertEqual(len(overflow_caches), 0)

            # MTP draft (queries=1) freezes LayerHotCache sized for max_persistent_queries=4
            # (gamma=3) so sp_prefill_draft_model_ (queries=4) shares the exact frozen cache!
            mtp_caches = {}
            r_draft_decode = HostPagedReader(
                batch=8, columns=128, queries=1, width=2051, page_tokens=128, atom_tokens=4,
                q_heads=12, kv_heads=1, head_dim=32, kv_pool=kv_pool,
                max_slots=8, max_persistent_queries=4, persistent=True, is_cuda_graph=True,
                layer_hot_caches=mtp_caches,
            )
            r_draft_decode.preallocate_layer(layer0, freeze=True)
            frozen_mtp = mtp_caches[("main", 0, torch.bfloat16)]
            self.assertTrue(frozen_mtp.frozen)
            self.assertEqual(frozen_mtp.hot_pages_per_row, 65)

            r_draft_commit = HostPagedReader(
                batch=8, columns=128, queries=4, width=2051, page_tokens=128, atom_tokens=4,
                q_heads=12, kv_heads=1, head_dim=32, kv_pool=kv_pool,
                max_slots=8, max_persistent_queries=4, persistent=True, is_cuda_graph=True,
                layer_hot_caches=mtp_caches,
            )
            commit_cache, use_slots_commit = r_draft_commit._get_layer_hot_cache(layer0)
            self.assertTrue(use_slots_commit)
            self.assertIs(commit_cache, frozen_mtp)
            self.assertEqual(len(mtp_caches), 1)

            # initCapture max_bs warmup probe (RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD=1) with
            # batch > slot_cap uses ephemeral scratch without freezing oversized cache.
            warmup_caches = {}
            with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
                r_warmup = HostPagedReader(
                    batch=16, columns=128, queries=1, width=2051, page_tokens=128, atom_tokens=4,
                    q_heads=12, kv_heads=1, head_dim=32, kv_pool=kv_pool,
                    max_slots=8, persistent=True, is_cuda_graph=True,
                    layer_hot_caches=warmup_caches,
                )
            self.assertFalse(r_warmup.persistent)
            self.assertEqual(len(warmup_caches), 0)

        # Verify bounded 12-layer BF16 TP4 persistent HBM budget (hot_pages_per_row=34, 256 KiB/page).
        page_bytes_tp4 = 2 * 2 * 128 * 256 * 2
        gib = 1024 ** 3
        hbm_b32 = 12 * (1 + 32 * 34) * page_bytes_tp4 / gib
        hbm_b64 = 12 * (1 + 64 * 34) * page_bytes_tp4 / gib
        hbm_b128 = 12 * (1 + 128 * 34) * page_bytes_tp4 / gib
        self.assertLess(hbm_b32, 3.3)
        self.assertLess(hbm_b64, 6.5)
        self.assertLess(hbm_b128, 12.8)

    def test_qwen4_initialize_clears_hot_cache_only_when_kv_cache_is_none(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader import (
            apply_qsa_init_resource,
        )

        sentinel = object()
        model = SimpleNamespace(
            _qsa_layer_hot_caches={("main", 0, torch.bfloat16): sentinel},
            _qsa_hisparse_counters=torch.zeros((4,), dtype=torch.int64),
            _qsa_stats_poller=["poller"],
            _qsa_max_persistent_queries=1,
        )
        # Non-None kv_cache (e.g. sp_prefill_draft_model_ second initialize) preserves frozen caches!
        res_live = SimpleNamespace(
            kv_cache=object(), is_speculative=True, max_persistent_queries=4
        )
        apply_qsa_init_resource(model, res_live)
        self.assertIs(model._qsa_layer_hot_caches[("main", 0, torch.bfloat16)], sentinel)
        self.assertEqual(model._qsa_max_persistent_queries, 4)

        # None kv_cache (decodeWarmUp teardown) releases warmup hot caches before real KV sizing!
        res_reset = SimpleNamespace(
            kv_cache=None, is_speculative=False, max_persistent_queries=1
        )
        apply_qsa_init_resource(model, res_reset)
        self.assertEqual(len(model._qsa_layer_hot_caches), 0)
        self.assertIsNone(model._qsa_hisparse_counters)
        self.assertIsNone(model._qsa_stats_poller)
        self.assertEqual(model._qsa_max_persistent_queries, 1)


class BatchedHostPrefillStagingTest(unittest.TestCase):
    """Phase B P0-B: Logical-locator _scratch parity, SM100/SM103 compile, and once-per-layer staging."""

    def _run_logical_online_kernel(
        self,
        q: torch.Tensor,
        resident: torch.Tensor,
        resident_scale: torch.Tensor | None,
        scratch: torch.Tensor | None,
        scratch_scale: torch.Tensor | None,
        block_table: torch.Tensor,
        kv_lens: torch.Tensor,
        selected: torch.Tensor,
        *,
        page_size: int,
        splits: int = 2,
        block_k: int = 16,
    ) -> torch.Tensor:
        batch, q_heads, query_len, head_dim = q.shape
        kv_heads = resident.shape[2]
        cache_blocks = resident.shape[0]
        scratch_blocks = 0 if scratch is None else scratch.shape[0]
        fp8 = resident_scale is not None
        scale_ptr = resident_scale if fp8 else resident
        scale_strides = resident_scale.stride() if fp8 else (0, 0, 0, 0)
        scratch_ptr = scratch if scratch is not None else resident
        scratch_scale_ptr = (
            scratch_scale if (scratch is not None and fp8) else scale_ptr
        )
        selected_width = int(selected.shape[-1])
        partial = torch.empty(
            (batch, q_heads, query_len, splits, head_dim + 2), dtype=torch.float32
        )
        _sparse_paged_online_split_kernel[(query_len * splits, batch, q_heads)](
            q,
            resident,
            scale_ptr,
            scratch_ptr,
            scratch_scale_ptr,
            block_table,
            kv_lens,
            selected,
            partial,
            *q.stride()[:3],
            *resident.stride()[:4],
            *scale_strides,
            *block_table.stride(),
            *kv_lens.stride(),
            *selected.stride()[:2],
            selected_width,
            int(block_table.shape[1]),
            cache_blocks,
            scratch_blocks,
            scratch_ptr.stride(0),
            scratch_scale_ptr.stride(0),
            HAS_COUNT=False,
            PHYSICAL_LOCATORS=False,
            SEPARATE_SCRATCH=scratch is not None,
            FP8_CACHE=fp8,
            H_Q=q_heads,
            H_KV=kv_heads,
            QUERY_LEN=query_len,
            PAGE_SIZE=page_size,
            D=head_dim,
            SCALE=1.0 / float(head_dim) ** 0.5,
            BLOCK_K=block_k,
            NUM_SPLITS=splits,
            BLOCKS_PER_SPLIT=triton.cdiv(selected_width, block_k * splits),
        )
        out = torch.empty_like(q)
        _merge_sparse_paged_splits_kernel[(batch * q_heads * query_len,)](
            partial,
            out,
            out,
            D=head_dim,
            NUM_SPLITS=splits,
            HEADS=q_heads,
            QUERIES=query_len,
            WITH_GATE=False,
        )
        return out

    def test_logical_locator_scratch_matches_all_resident_bit_exact_bf16_and_fp8(self):
        if os.environ.get("TRITON_INTERPRET") != "1":
            self.skipTest("Requires TRITON_INTERPRET=1 on CPU")
        torch.manual_seed(2026)
        batch, q_heads, kv_heads, query_len, page_size, head_dim = 2, 6, 1, 4, 8, 32
        # Build an all-resident pool with 8 pages (0=dummy, 1..7 live) and split pages 1,2,3
        # into separate staging_kv[1..3] (virtual IDs resident_pages + 1..3), leaving pages 4..7 resident.
        full_pages = 8
        q = torch.randn((batch, q_heads, query_len, head_dim), dtype=torch.bfloat16)
        kv_lens = torch.tensor([[32, 32, 32, 32], [24, 24, 24, 24]], dtype=torch.int32)
        selected = torch.tensor(
            [
                [
                    [0, 3, 7, 8, 12, 15, 16, 20, 24, 27, 30, 31, -1, -1, -1, -1],
                    [1, 4, 9, 13, 17, 21, 25, 29, -1, -1, -1, -1, -1, -1, -1, -1],
                    [2, 5, 10, 14, 18, 22, 26, 28, -1, -1, -1, -1, -1, -1, -1, -1],
                    [0, 8, 16, 24, 7, 15, 23, 31, -1, -1, -1, -1, -1, -1, -1, -1],
                ],
                [
                    [0, 5, 8, 11, 16, 20, 23, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                    [2, 6, 9, 14, 18, 21, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                    [1, 7, 10, 15, 19, 22, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                    [3, 4, 12, 13, 17, 20, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                ],
            ],
            dtype=torch.int32,
        )
        # Logical columns: row 0 -> [1, 4, 2, 5], row 1 -> [3, 6, 7, 0].
        resident_bt = torch.tensor([[1, 4, 2, 5], [3, 6, 7, 0]], dtype=torch.int32)
        # Patched block table maps staged pages 1->full_pages+1, 2->full_pages+2, 3->full_pages+3.
        patched_bt = torch.tensor(
            [[full_pages + 1, 4, full_pages + 2, 5], [full_pages + 3, 6, 7, 0]],
            dtype=torch.int32,
        )

        # BF16 bit-exact check.
        full_bf16 = torch.randn(
            (full_pages, 2, kv_heads, page_size, head_dim), dtype=torch.bfloat16
        )
        resident_bf16 = full_bf16.clone()
        resident_bf16[1:4].fill_(99.0)  # Poison evicted pages so any accidental resident read fails!
        staging_bf16 = torch.zeros(
            (4, 2, kv_heads, page_size, head_dim), dtype=torch.bfloat16
        )
        staging_bf16[1:4].copy_(full_bf16[1:4])
        ref_bf16 = self._run_logical_online_kernel(
            q, full_bf16, None, None, None, resident_bt, kv_lens, selected, page_size=page_size
        )
        got_bf16 = self._run_logical_online_kernel(
            q, resident_bf16, None, staging_bf16, None, patched_bt, kv_lens, selected, page_size=page_size
        )
        torch.testing.assert_close(got_bf16, ref_bf16, atol=0.0, rtol=0.0)

        # FP8 E4M3 + FP32 scale bit-exact check.
        full_fp8 = (
            torch.randn((full_pages, 2, kv_heads, page_size, head_dim), dtype=torch.float32)
            .clamp(-4.0, 4.0)
            .to(torch.float8_e4m3fn)
        )
        full_scale = torch.rand((full_pages, 2, kv_heads, page_size), dtype=torch.float32) + 0.25
        resident_fp8 = full_fp8.clone()
        resident_scale = full_scale.clone()
        resident_fp8[1:4].zero_()
        resident_scale[1:4].fill_(123.0)
        staging_fp8 = torch.zeros(
            (4, 2, kv_heads, page_size, head_dim), dtype=torch.float8_e4m3fn
        )
        staging_scale = torch.zeros((4, 2, kv_heads, page_size), dtype=torch.float32)
        staging_fp8[1:4].copy_(full_fp8[1:4])
        staging_scale[1:4].copy_(full_scale[1:4])
        ref_fp8 = self._run_logical_online_kernel(
            q, full_fp8, full_scale, None, None, resident_bt, kv_lens, selected, page_size=page_size
        )
        got_fp8 = self._run_logical_online_kernel(
            q, resident_fp8, resident_scale, staging_fp8, staging_scale, patched_bt, kv_lens, selected, page_size=page_size
        )
        torch.testing.assert_close(got_fp8, ref_fp8, atol=0.0, rtol=0.0)

        # Fail-closed check: zeroed patched_bt row and dummy scratch page (full_pages) both output exact 0.
        errored_bt = torch.tensor([[0, 0, 0, 0], [full_pages, full_pages, 0, 0]], dtype=torch.int32)
        errored_out = self._run_logical_online_kernel(
            q, resident_bf16, None, staging_bf16, None, errored_bt, kv_lens, selected, page_size=page_size
        )
        self.assertTrue(bool((errored_out == 0).all().item()))

    def test_logical_locator_scratch_compiles_offline_sm100_and_sm103(self):
        env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
        code = """
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
    _sparse_paged_online_split_kernel,
)

for arch in (100, 103):
    target = GPUTarget("cuda", arch, 32)
    for fp8 in (False, True):
        cache_ty = "*fp8e4nv" if fp8 else "*bf16"
        scale_ty = "*fp32" if fp8 else cache_ty
        src = ASTSource(
            fn=_sparse_paged_online_split_kernel,
            signature={
                "q_ptr": "*bf16",
                "cache_ptr": cache_ty,
                "cache_scale_ptr": scale_ty,
                "scratch_ptr": cache_ty,
                "scratch_scale_ptr": scale_ty,
                "block_table_ptr": "*i32",
                "kv_lens_ptr": "*i32",
                "selected_ptr": "*i32",
                "partial_ptr": "*fp32",
                "stride_q_b": "i64",
                "stride_q_h": "i64",
                "stride_q_s": "i64",
                "stride_cache_page": "i64",
                "stride_cache_kv": "i64",
                "stride_cache_h": "i64",
                "stride_cache_token": "i64",
                "stride_scale_page": "i64",
                "stride_scale_kv": "i64",
                "stride_scale_h": "i64",
                "stride_scale_token": "i64",
                "stride_bt_b": "i64",
                "stride_bt_block": "i64",
                "stride_len_b": "i64",
                "stride_len_s": "i64",
                "stride_sel_b": "i64",
                "stride_sel_s": "i64",
                "selected_width": "i32",
                "max_blocks": "i32",
                "cache_blocks": "i32",
                "scratch_blocks": "i32",
                "stride_scratch_page": "i64",
                "stride_scratch_scale_page": "i64",
            },
            constexprs={
                "HAS_COUNT": False,
                "PHYSICAL_LOCATORS": False,
                "SEPARATE_SCRATCH": True,
                "FP8_CACHE": fp8,
                "H_Q": 24,
                "H_KV": 2,
                "QUERY_LEN": 16,
                "PAGE_SIZE": 128,
                "D": 256,
                "SCALE": 1.0 / 16.0,
                "BLOCK_K": 64,
                "NUM_SPLITS": 8,
                "BLOCKS_PER_SPLIT": 5,
            },
        )
        compiled = triton.compile(src, target=target)
        assert compiled.asm["cubin"], f"SM{arch} fp8={fp8} missing cubin"
"""
        subprocess.run([sys.executable, "-c", code], env=env, check=True)

    def test_forward_ragged_paged_stages_once_per_layer_and_chunks_by_cap(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader import (
            plan_prefill_host_chunks,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import (
            SparseGqaFmhaImpl,
        )

        # Verify pure chunking planner.
        self.assertEqual(plan_prefill_host_chunks([4, 4, 4], max_staging_pages=12), [(0, 3, 12)])
        self.assertEqual(
            plan_prefill_host_chunks([5, 5, 4, 2], max_staging_pages=8),
            [(0, 1, 5), (1, 2, 5), (2, 4, 6)],
        )
        self.assertEqual(
            plan_prefill_host_chunks([2, 15, 3], max_staging_pages=8),
            [(0, 1, 2), (1, 2, 15), (2, 3, 3)],
        )

        # Build a 2-request continuation prefill with 16 queries each (previously 4 tiled calls!).
        impl = SparseGqaFmhaImpl.__new__(SparseGqaFmhaImpl)
        impl.is_prefill = True
        impl.is_target_verify = False
        impl.batch_invariant = False
        impl.head_num = 4
        impl.kv_head_num = 1
        impl.head_dim = 16
        impl.q_width = 64
        impl.attn_configs = SimpleNamespace(indexer_topk=512)
        impl.attn_inputs = SimpleNamespace(
            is_cuda_graph=False,
            prefix_lengths=torch.tensor([256, 256], dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor(
                [[0, 0, 5, 0], [0, 0, 6, 0]], dtype=torch.int32
            ),
            qsa_host_pages=torch.zeros((2, 4, 32), dtype=torch.uint8),
            qsa_host_row_generations=torch.tensor([11, 12], dtype=torch.int64),
            qsa_host_row_errors=torch.zeros((2,), dtype=torch.int32),
        )

        stage_calls = []
        attn_calls = []
        tiled_calls = []

        class _FakeReader:
            queries = 8

            def stage_prefill_chunk(self, kv_cache, **kwargs):
                stage_calls.append((tuple(kwargs["device_table"].shape), kwargs["staging_capacity"]))
                patched = kwargs["device_table"].clone()
                scratch = (torch.zeros((1 + kwargs["staging_capacity"], 2, 1, 128, 16)), None)
                return patched, scratch

        impl._host_reader = _FakeReader()
        impl._paged_kv_scale_args = lambda kv_cache: {}
        impl._read_host_paged = lambda *a, **kw: (tiled_calls.append(1) or a[0])

        req0 = SimpleNamespace(
            start=0, end=16, prefix=256,
            kv_lens=torch.full((1, 16), 272, dtype=torch.int32),
            selected_indices=torch.zeros((1, 16, 8), dtype=torch.int32),
        )
        req1 = SimpleNamespace(
            start=16, end=32, prefix=256,
            kv_lens=torch.full((1, 16), 272, dtype=torch.int32),
            selected_indices=torch.zeros((1, 16, 8), dtype=torch.int32),
        )
        plan = SimpleNamespace(
            tokens=32,
            page_size=128,
            block_table=torch.tensor([[0, 0, 5, 0], [0, 0, 6, 0]], dtype=torch.int32),
            requests=[req0, req1],
        )
        kv_cache = SimpleNamespace(kv_cache_base=torch.zeros((16, 2, 1, 128, 16), dtype=torch.bfloat16))
        q = torch.randn((32, 64), dtype=torch.bfloat16)

        def _fake_sparse_paged_gqa_attn(req_q, *args, **kwargs):
            attn_calls.append((tuple(req_q.shape), kwargs.get("validate_selected"), kwargs.get("_scratch") is not None))
            return torch.ones_like(req_q)

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha.sparse_paged_gqa_attn",
            side_effect=_fake_sparse_paged_gqa_attn,
        ):
            out = impl._forward_ragged_paged(q, kv_cache, plan)

        # Single stage call for BOTH requests combined (4 total prefix pages), ZERO tiled fallback,
        # and ONE full-request attention call per request (query_len=16, NOT tile=8)!
        self.assertEqual(stage_calls, [((2, 4), 4)])
        self.assertEqual(tiled_calls, [])
        self.assertEqual(
            attn_calls,
            [((1, 4, 16, 16), False, True), ((1, 4, 16, 16), False, True)],
        )
        self.assertEqual(tuple(out.shape), (32, 64))
        self.assertTrue(bool((out == 1).all().item()))

        # Now cap staging to 2 pages -> splits into 2 chunks of 1 request each, still ZERO tiled calls!
        stage_calls.clear()
        attn_calls.clear()
        with patch.dict(os.environ, {"QWEN4_HISPARSE_PREFILL_STAGING_PAGES": "2"}):
            with patch(
                "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha.sparse_paged_gqa_attn",
                side_effect=_fake_sparse_paged_gqa_attn,
            ):
                impl._forward_ragged_paged(q, kv_cache, plan)
        self.assertEqual(stage_calls, [((1, 4), 2), ((1, 4), 2)])
        self.assertEqual(tiled_calls, [])

        # Cap staging to 1 page (< req prefix 2 pages) -> falls back cleanly to tiled reader!
        stage_calls.clear()
        attn_calls.clear()
        with patch.dict(os.environ, {"QWEN4_HISPARSE_PREFILL_STAGING_PAGES": "1"}):
            impl._forward_ragged_paged(q, kv_cache, plan)
        self.assertEqual(stage_calls, [])
        self.assertEqual(len(tiled_calls), 4)

    def test_forward_ragged_paged_handles_none_req_prefix_and_uses_floor_sealed_pages(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import (
            SparseGqaFmhaImpl,
        )

        impl = SparseGqaFmhaImpl.__new__(SparseGqaFmhaImpl)
        impl.is_prefill = True
        impl.is_target_verify = False
        impl.batch_invariant = False
        impl.head_num = 4
        impl.kv_head_num = 1
        impl.head_dim = 16
        impl.q_width = 64
        impl.attn_configs = SimpleNamespace(indexer_topk=512)
        impl.attn_inputs = SimpleNamespace(
            is_cuda_graph=False,
            prefix_lengths=torch.tensor([130], dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor([[0, 7, 0, 0]], dtype=torch.int32),
            qsa_host_pages=torch.zeros((1, 4, 32), dtype=torch.uint8),
            qsa_host_row_generations=torch.tensor([21], dtype=torch.int64),
            qsa_host_row_errors=torch.zeros((1,), dtype=torch.int32),
        )

        captured = []

        class _CapturingReader:
            queries = 8

            def stage_prefill_chunk(self, kv_cache, **kwargs):
                captured.append(
                    (kwargs["prefix_pages"].tolist(), int(kwargs["staging_capacity"]))
                )
                return kwargs["device_table"].clone(), (
                    torch.zeros((2, 2, 1, 128, 16), dtype=torch.bfloat16),
                    None,
                )

        impl._host_reader = _CapturingReader()
        impl._paged_kv_scale_args = lambda kv_cache: {}

        # Case 1: real IncrementalPrefillInputs with req.prefix=None (where plan.prefixes_host
        # returns (None,)!) + unaligned prefixes_device=[130], page_size=128 -> MUST fall back to
        # prefixes_device and floor to 1 sealed Host page (NOT crash on int(None) or ceil=2!).
        from rtp_llm.models_py.modules.qwen4_exp.qsa.fmha_plans import (
            IncrementalPrefillInputs,
            PrefillRequest,
        )

        req_none = PrefillRequest(
            start=0,
            end=4,
            kv_lens=torch.full((1, 4), 134, dtype=torch.int32),
            selected_indices=torch.zeros((1, 4, 8), dtype=torch.int32),
            prefix=None,
        )
        plan_none = IncrementalPrefillInputs(
            batch=1,
            tokens=4,
            block_table=torch.tensor([[0, 7, 0, 0]], dtype=torch.int32),
            page_size=128,
            requests=(req_none,),
            selected_indices=torch.zeros((4, 8), dtype=torch.int32),
            prefixes_device=torch.tensor([130], dtype=torch.int32),
            cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
        )
        self.assertEqual(plan_none.prefixes_host, (None,))
        kv_cache = SimpleNamespace(
            kv_cache_base=torch.zeros((16, 2, 1, 128, 16), dtype=torch.bfloat16)
        )
        q = torch.randn((4, 64), dtype=torch.bfloat16)

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha.sparse_paged_gqa_attn",
            side_effect=lambda req_q, *a, **kw: torch.zeros_like(req_q),
        ):
            impl._forward_ragged_paged(q, kv_cache, plan_none)
        self.assertEqual(captured, [([1], 1)])

        # Case 2: explicit unaligned req.prefix=130 without prefixes_device -> ALSO floors to 1!
        captured.clear()
        req_unaligned = SimpleNamespace(
            start=0,
            end=4,
            prefix=130,
            kv_lens=torch.full((1, 4), 134, dtype=torch.int32),
            selected_indices=torch.zeros((1, 4, 8), dtype=torch.int32),
        )
        plan_unaligned = SimpleNamespace(
            tokens=4,
            page_size=128,
            block_table=torch.tensor([[0, 7, 0, 0]], dtype=torch.int32),
            requests=[req_unaligned],
        )
        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha.sparse_paged_gqa_attn",
            side_effect=lambda req_q, *a, **kw: torch.zeros_like(req_q),
        ):
            impl._forward_ragged_paged(q, kv_cache, plan_unaligned)
        self.assertEqual(captured, [([1], 1)])


if __name__ == "__main__":
    unittest.main()
