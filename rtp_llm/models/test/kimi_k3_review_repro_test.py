"""Regression checks for K3 cache metadata and FP8 phase gates."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models_py.distributed.collective_torch import Fp8Activation
from rtp_llm.models_py.model_desc.kimi_k3 import (
    KimiK3DecoderLayer,
    KimiK3Model,
    _ensure_host_prefill_metadata,
)
from rtp_llm.models_py.modules.factory.attention.cuda_kda_impl import (
    plan_state_sequences,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_comm_fusion import (
    Fp8CollectiveProjection,
)
from rtp_llm.models_py.modules.kimi_k3.attention import KimiK3MLA
from rtp_llm.models_py.modules.kimi_k3.residual import KimiK3AttentionResidual
from rtp_llm.models_py.triton_kernels.causal_conv1d.paged_short_conv_prefill import (
    paged_short_conv_prefill,
    prepare_paged_short_conv_metadata,
)
from rtp_llm.models_py.triton_kernels.causal_conv1d.prefill_state_alias import (
    prefill_conv_alias_sources,
)
from rtp_llm.ops import HybridAttentionType
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs


class _LinearMetadataProbe(nn.Module):
    layer_type = HybridAttentionType.LINEAR

    def __init__(self):
        super().__init__()
        self.attention = nn.Identity()

    def forward(self, hidden, *args):
        return hidden


class K3HostMetadataReproTest(unittest.TestCase):
    @staticmethod
    def _model_and_input_copies(*, tagged, device_metadata):
        model = KimiK3Model.__new__(KimiK3Model)
        nn.Module.__init__(model)
        model.tp_size = 1
        model.tp_rank = 0
        model.num_blocks = 0
        model.kv_cache = None
        model.prefill_query_cp = False
        model.config = NS(is_mtp=False, k3_runtime_config=NS(dsa=None))
        model._setup_dsa()
        model.dsa_workspace = object()
        model._prepare_dsa = lambda inputs, is_cuda_graph: object()
        model.layers = nn.ModuleList([_LinearMetadataProbe()])
        attn = PyAttentionInputs()
        attn.is_prefill = True
        device = "cuda" if device_metadata else "cpu"
        attn.input_lengths = torch.tensor([3, 5], device=device, dtype=torch.int32)
        attn.cu_seqlens_device = torch.tensor(
            [0, 3, 8], device="cuda", dtype=torch.int32
        )
        attn.cu_seqlens = (
            torch.empty(0, dtype=torch.int32)
            if device_metadata
            else attn.cu_seqlens_device.cpu()
        )
        attn.prefix_lengths = torch.tensor([64, 0], device=device, dtype=torch.int32)
        attn.kv_cache_kernel_block_id = torch.tensor(
            [[1, 2], [3, 4]], device=device, dtype=torch.int32
        )
        attn.kv_cache_block_id = attn.kv_cache_kernel_block_id
        attn.kv_cache_kernel_block_id_device = attn.kv_cache_kernel_block_id.cuda()
        attn.kv_cache_block_id_device = attn.kv_cache_kernel_block_id_device
        input_ids = torch.zeros(8, device="cuda", dtype=torch.int32)
        value = {"linear": attn, "full": attn} if tagged else attn
        # The bound constructor copies the C++ attention structures. Prepare
        # and forward therefore receive independent fields sharing tensor storage.
        prepare_inputs = PyModelInputs(input_ids=input_ids, attention_inputs=value)
        forward_inputs = PyModelInputs(input_ids=input_ids, attention_inputs=value)
        return model, prepare_inputs, forward_inputs

    def test_native_input_copies_preserve_prepared_host_metadata(self):
        for tagged in (False, True):
            with self.subTest(tagged=tagged):
                model, prepare_inputs, forward_inputs = self._model_and_input_copies(
                    tagged=tagged, device_metadata=True
                )
                hidden = torch.ones((8, 128), device="cuda", dtype=torch.bfloat16)
                with patch("torch.cat", wraps=torch.cat) as copy_metadata:
                    fmha = model.prepare_fmha_impl(prepare_inputs)
                    actual = model._forward_layers(hidden, forward_inputs, fmha)
                torch.testing.assert_close(actual, hidden)
                self.assertEqual(copy_metadata.call_count, 1)
                value = forward_inputs.attention_inputs
                groups = value.values() if tagged else (value,)
                for attn in groups:
                    self.assertEqual(attn.cu_seqlens.tolist(), [0, 3, 8])
                    self.assertEqual(attn.kv_cache_block_id.tolist(), [[1, 2], [3, 4]])
                    self.assertTrue(attn.cu_seqlens.is_pinned())
                    self.assertEqual(attn.prefix_lengths.device.type, "cpu")
                    self.assertEqual(attn.kv_cache_kernel_block_id.device.type, "cpu")
                    self.assertTrue(attn.cu_seqlens_device.is_cuda)
                    self.assertTrue(attn.kv_cache_kernel_block_id_device.is_cuda)
                self.assertIsNone(model._prepared_host_inputs)

    def test_host_prefill_metadata_needs_no_copy_or_handoff(self):
        for tagged in (False, True):
            with self.subTest(tagged=tagged):
                model, prepare_inputs, forward_inputs = self._model_and_input_copies(
                    tagged=tagged, device_metadata=False
                )
                hidden = torch.ones((8, 128), device="cuda", dtype=torch.bfloat16)
                with patch(
                    "torch.cat", side_effect=AssertionError("unexpected metadata copy")
                ):
                    fmha = model.prepare_fmha_impl(prepare_inputs)
                    self.assertIsNone(model._prepared_host_inputs)
                    actual = model._forward_layers(hidden, forward_inputs, fmha)
                torch.testing.assert_close(actual, hidden)

    def test_direct_forward_preserves_existing_attention_input_views(self):
        for tagged in (False, True):
            with self.subTest(tagged=tagged):
                model, inputs, _ = self._model_and_input_copies(
                    tagged=tagged, device_metadata=True
                )
                original = inputs.attention_inputs
                hidden = torch.ones((8, 128), device="cuda", dtype=torch.bfloat16)
                with patch("torch.cat", wraps=torch.cat) as copy_metadata:
                    actual = model._forward_layers(hidden, inputs, fmha_impl=None)
                torch.testing.assert_close(actual, hidden)
                self.assertEqual(copy_metadata.call_count, 1)
                value = inputs.attention_inputs
                if tagged:
                    for tag, attn in original.items():
                        self.assertIs(value[tag], attn)
                else:
                    self.assertIs(value, original)
                groups = value.values() if tagged else (value,)
                for attn in groups:
                    self.assertEqual(attn.cu_seqlens.tolist(), [0, 3, 8])
                    self.assertTrue(attn.cu_seqlens.is_pinned())
                    self.assertTrue(attn.cu_seqlens_device.is_cuda)
                self.assertIsNone(model._prepared_host_inputs)

    def test_nonordinary_stages_do_not_handoff_host_metadata(self):
        for phase in ("decode", "verify", "draft_update"):
            with self.subTest(phase=phase):
                model, inputs, _ = self._model_and_input_copies(
                    tagged=False, device_metadata=True
                )
                inputs.attention_inputs.is_prefill = phase != "decode"
                inputs.attention_inputs.is_target_verify = phase == "verify"
                inputs.attention_inputs.is_draft_extend = phase == "draft_update"
                with patch(
                    "torch.cat", side_effect=AssertionError("unexpected metadata copy")
                ):
                    model.prepare_fmha_impl(inputs)
                self.assertIsNone(model._prepared_host_inputs)

    def test_graph_and_failed_prepare_clear_previous_host_handoff(self):
        model, inputs, _ = self._model_and_input_copies(
            tagged=False, device_metadata=True
        )
        model.prepare_fmha_impl(inputs)
        with patch.object(
            model, "_prepare_dsa", side_effect=RuntimeError("prepare failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "prepare failed"):
                model.prepare_fmha_impl(inputs)
        self.assertIsNone(model._prepared_host_inputs)
        # Capture preparation must not leave eager metadata for graph forwards.
        model, inputs, _ = self._model_and_input_copies(
            tagged=False, device_metadata=True
        )
        model.prepare_fmha_impl(inputs)
        self.assertIsNotNone(model._prepared_host_inputs)
        model.prepare_fmha_impl(inputs, is_cuda_graph=True)
        self.assertIsNone(model._prepared_host_inputs)

    def test_forward_discards_metadata_from_another_attention_impl(self):
        model, prepare_inputs, forward_inputs = self._model_and_input_copies(
            tagged=False, device_metadata=True
        )
        model.prepare_fmha_impl(prepare_inputs)
        hidden = torch.ones((8, 128), device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "requires CPU cu_seqlens"):
            model._forward_layers(hidden, forward_inputs, fmha_impl=object())
        self.assertIsNone(model._prepared_host_inputs)

    def test_paged_convolution_requires_prefix_and_table_host_mirrors(self):
        attn = PyAttentionInputs()
        attn.is_prefill = True
        for device_prefix, device_table in ((True, False), (False, True)):
            with self.subTest(device_prefix=device_prefix, device_table=device_table):
                attn.prefix_lengths = torch.tensor(
                    [64], dtype=torch.int32, device="cuda" if device_prefix else "cpu"
                )
                attn.kv_cache_kernel_block_id = torch.tensor(
                    [[1, 2]],
                    dtype=torch.int32,
                    device="cuda" if device_table else "cpu",
                )
                _ensure_host_prefill_metadata(NS(attention_inputs=attn))
                self.assertEqual(attn.prefix_lengths.device.type, "cpu")
                self.assertEqual(attn.kv_cache_kernel_block_id.device.type, "cpu")
                self.assertEqual(attn.prefix_lengths.tolist(), [64])
                self.assertEqual(attn.kv_cache_kernel_block_id.tolist(), [[1, 2]])
                if device_prefix:
                    self.assertTrue(attn.prefix_lengths.is_pinned())
                if device_table:
                    self.assertTrue(attn.kv_cache_kernel_block_id.is_pinned())

    def test_tagged_host_mirrors_are_shared_and_prepared_only_once(self):
        attn = PyAttentionInputs()
        attn.is_prefill = True
        attn.cu_seqlens_device = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
        attn.prefix_lengths = torch.tensor([64], device="cuda", dtype=torch.int32)
        attn.kv_cache_kernel_block_id = torch.tensor(
            [[1, 2]], device="cuda", dtype=torch.int32
        )
        attn.kv_cache_kernel_block_id_device = attn.kv_cache_kernel_block_id
        inputs = PyModelInputs(attention_inputs={"linear": attn, "full": attn})
        _ensure_host_prefill_metadata(inputs)
        linear, full = (
            inputs.attention_inputs["linear"],
            inputs.attention_inputs["full"],
        )
        self.assertEqual(linear.cu_seqlens.tolist(), [0, 4])
        self.assertEqual(linear.cu_seqlens.data_ptr(), full.cu_seqlens.data_ptr())
        self.assertEqual(
            linear.kv_cache_kernel_block_id_device.data_ptr(),
            attn.kv_cache_kernel_block_id.data_ptr(),
        )
        with patch("torch.cat", side_effect=AssertionError("metadata copied twice")):
            _ensure_host_prefill_metadata(inputs)


class K3PrefillStateReproTest(unittest.TestCase):
    def test_cached_state_matches_whole_sequence_convolution(self):
        torch.manual_seed(0)
        values = torch.randn((256, 384), device="cuda", dtype=torch.bfloat16)
        weights = torch.randn((384, 4), device="cuda", dtype=torch.bfloat16)
        states = torch.zeros((3, 3, 384), device="cuda", dtype=torch.bfloat16)
        outputs = []
        for prefix, table in ((0, [-1, 2, -1, -1]), (128, [-1, 2, -1, 1])):
            cu = torch.tensor([0, 128], dtype=torch.int32)
            attn = PyAttentionInputs()
            attn.prefix_lengths = torch.tensor([prefix], dtype=torch.int32)
            attn.kv_cache_kernel_block_id = torch.tensor([table], dtype=torch.int32)
            plan_state_sequences([0, 128], [prefix], [table], 64)
            outputs.append(
                paged_short_conv_prefill(
                    values[prefix : prefix + 128],
                    weights,
                    states,
                    attn.kv_cache_kernel_block_id.cuda(),
                    attn.prefix_lengths.cuda(),
                    cu.cuda(),
                    64,
                    prepare_paged_short_conv_metadata(cu, values.device),
                )
            )
        cu = torch.tensor([0, 256], dtype=torch.int32)
        expected = paged_short_conv_prefill(
            values,
            weights,
            None,
            None,
            torch.zeros(1, device="cuda", dtype=torch.int32),
            cu.cuda(),
            64,
            prepare_paged_short_conv_metadata(cu, values.device),
        )
        for plane in range(3):
            torch.testing.assert_close(
                torch.cat([output[plane] for output in outputs]),
                expected[plane],
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(states[2], values[125:128], rtol=0, atol=0)
        torch.testing.assert_close(states[1], values[253:256], rtol=0, atol=0)

    def test_zero_block_cannot_supply_a_cached_prefix(self):
        self.assertIsNone(
            plan_state_sequences([0, 64], [0], [[0] * 4], 64)[0].initial_block
        )
        for prefix in (64, 128):
            with self.subTest(prefix=prefix):
                with self.assertRaisesRegex(ValueError, "missing its initial state"):
                    prefill_conv_alias_sources([prefix], [0, 64], [[0] * 4], 64)
                with self.assertRaisesRegex(
                    ValueError, "Virtual KDA request cannot have cached history"
                ):
                    plan_state_sequences([0, 64], [prefix], [[0] * 4], 64)

                prefill_conv_alias_sources([prefix], [0, 64], [[1] * 4], 64)
                plan_state_sequences([0, 64], [prefix], [[1] * 4], 64)


class K3DecodeFp8PhaseReproTest(unittest.TestCase):
    def test_fp8_production_matches_prefill_and_verify_consumers(self):
        rows, hidden_size = 4096, 7168
        collective = Fp8CollectiveProjection.__new__(Fp8CollectiveProjection)
        collective.enable_ag = True
        collective.decode_staging = True
        collective.world_size = 2
        collective.max_m = rows * collective.world_size
        # No communicator is needed: rejection precedes communication/GEMM.
        attention = KimiK3MLA.__new__(KimiK3MLA)
        nn.Module.__init__(attention)
        attention._fp8_collective = collective
        attention._fp8_input_collective = collective
        layer = KimiK3DecoderLayer.__new__(KimiK3DecoderLayer)
        nn.Module.__init__(layer)
        layer.index = 0
        layer.block_size = 1
        layer.attention = attention
        weight = torch.ones(hidden_size, device="cuda", dtype=torch.bfloat16)
        layer.attention_residual = KimiK3AttentionResidual(weight, weight, 1e-6)
        layer.attention_norm = NS(weight=weight, variance_epsilon=1e-6)
        hidden = torch.ones((rows, hidden_size), device="cuda", dtype=torch.bfloat16)
        anchors = torch.zeros(
            (rows, 1, hidden_size), device="cuda", dtype=torch.bfloat16
        )
        inputs = NS(is_prefill=True, is_draft_extend=False)
        metadata = NS(is_target_verify=False, query_layout=None, outer_layout=None)

        class ProjectionBoundary(Exception):
            pass

        for decode_staging, verify, quantized in (
            (True, False, False),
            (False, False, True),
            (True, True, True),
        ):
            with self.subTest(decode_staging=decode_staging, verify=verify):
                collective.decode_staging = decode_staging
                metadata.is_target_verify = verify
                layer.attention_residual.configure_verify_fp8(decode_staging)

                def consume(value, *args):
                    self.assertEqual(type(value) is Fp8Activation, quantized)
                    self.assertEqual(
                        collective.eligible_ag(value, inputs, metadata), quantized
                    )
                    raise ProjectionBoundary

                with patch.object(attention, "forward", side_effect=consume):
                    with self.assertRaises(ProjectionBoundary):
                        layer(hidden, anchors, None, None, inputs, metadata, None)
        fp8 = Fp8Activation(
            torch.empty((1, 128), device="cuda", dtype=torch.float8_e4m3fn),
            torch.empty((1, 4), device="cuda", dtype=torch.int32),
        )
        metadata.is_target_verify = False
        self.assertFalse(collective.eligible_ag(fp8, inputs, metadata))
        self.assertTrue(collective.eligible_ag(fp8, inputs, NS(is_target_verify=True)))
        collective.decode_staging = False
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            self.assertTrue(collective.eligible_ag(fp8, inputs, metadata))


class K3ReviewFindingsReproTest(unittest.TestCase):
    """Bazel remote reproduction tests for M2/M3/M4 code-review findings."""

    def test_paged_short_conv_prefill_output_plane_uses_int64_offset(self):
        import re

        from rtp_llm.models_py.triton_kernels.causal_conv1d.paged_short_conv_prefill import (
            _paged_short_conv_prefill_kernel,
        )

        # stride_o_p = 2^30 fits in i32, so 2 * stride_o_p overflows i32 unless
        # output_plane is widened to tl.int64 before multiplication.
        tokens = 128 * 1024
        proj = 8192
        stride_o_p = tokens * proj
        compiled = _paged_short_conv_prefill_kernel.warmup(
            torch.bfloat16,  # x
            torch.bfloat16,  # weight
            torch.bfloat16,  # conv_state
            torch.int32,  # block_map
            torch.int32,  # prefix_lengths
            torch.int32,  # query_start_loc
            torch.int32,  # batch_ptr
            torch.int32,  # token_chunk_offset_ptr
            torch.bfloat16,  # output
            torch.bfloat16,  # aux
            torch.bfloat16,  # packed_aux
            torch.bfloat16,  # current_conv_state
            torch.int32,  # continuation_mask
            3 * proj,  # stride_x_t
            1,  # stride_x_d
            4,  # stride_w_d
            1,  # stride_w_w
            0,  # stride_s_b
            0,  # stride_s_w
            0,  # stride_s_d
            0,  # stride_bm_b
            0,  # stride_bm_page
            stride_o_p,  # stride_o_p
            proj,  # stride_o_t
            1,  # stride_o_d
            0,  # stride_aux_t
            0,  # stride_aux_h
            0,  # stride_pa_t
            0,  # stride_pa_h
            0,  # stride_cs_b
            0,  # stride_cs_w
            0,  # stride_cs_d
            0,  # max_block_count
            0,  # physical_block_count
            PROJECTION_SIZE=proj,
            D=3 * proj,
            W=4,
            BW=4,
            BT=64,
            BD=64,
            PAGE_SIZE=64,
            HAS_CACHE=False,
            HAS_CURRENT_STATE=False,
            HAS_RAW_AUX=False,
            AUX_HEADS=0,
            AUX_BLOCK=1,
            grid=(1, 1),
        )
        ttir = compiled.asm["ttir"]
        # Store into output (2D tensor<64x64x...>) must use i64 pointer offsets.
        store_offsets = re.findall(
            r"\btt\.addptr\b[^\n]*,\s*tensor<64x64xi(\d+)>", ttir
        )
        self.assertTrue(store_offsets, "Expected 64x64 addptr in TTIR")
        self.assertEqual(
            set(store_offsets),
            {"64"},
            f"Expected 64-bit offsets for paged_short_conv_prefill output, got {store_offsets}",
        )

    def test_normalize_sparse_partial_uses_int64_row_offset(self):
        import re

        from rtp_llm.models_py.triton_kernels.mla.dsa_kv_chunk import _normalize_partial

        compiled = _normalize_partial.warmup(
            torch.bfloat16,  # Output
            torch.float32,  # LSE
            torch.float32,  # NormalLSE
            torch.int32,  # Lengths
            1.0,  # LSE_SCALE
            128 * 512,  # o0
            512,  # o1
            128,  # l0
            1,  # l1
            HEADS=128,
            HBLOCK=128,
            DIM=512,
            BLOCK=512,
            HAS_LENGTHS=False,
            grid=(40000,),
        )
        ttir = compiled.asm["ttir"]
        # Output addptr with 1D vector of 512 offsets must be i64.
        vec_offsets = re.findall(r"\btt\.addptr\b[^\n]*,\s*tensor<512xi(\d+)>", ttir)
        self.assertTrue(vec_offsets, "Expected 512-wide addptr in _normalize_partial")
        self.assertEqual(
            set(vec_offsets),
            {"64"},
            f"Expected 64-bit pointer offsets in _normalize_partial, got {vec_offsets}",
        )

    def test_indexer_topk_keys_sanitize_and_pack_use_int64_offsets(self):
        import re

        from rtp_llm.models_py.kernels.cuda.indexer_topk_keys import _pack, _sanitize

        rows, cols = 32768, 131072
        san_ttir = _sanitize.warmup(
            torch.float32,
            torch.int32,
            torch.int32,
            torch.int32,
            rows,
            cols,
            cols,
            cols,
            False,
            False,
            256,
            grid=((rows * cols + 255) // 256,),
        ).asm["ttir"]
        san_offsets = re.findall(
            r"\btt\.addptr\b[^\n]*,\s*tensor<256xi(\d+)>", san_ttir
        )
        self.assertTrue(san_offsets)
        self.assertEqual(set(san_offsets), {"64"}, f"_sanitize offsets={san_offsets}")

        pack_ttir = _pack.warmup(
            torch.float32,
            torch.int32,
            torch.int64,
            rows,
            cols,
            cols,
            cols,
            256,
            grid=((rows * cols + 255) // 256,),
        ).asm["ttir"]
        pack_offsets = re.findall(
            r"\btt\.addptr\b[^\n]*,\s*tensor<256xi(\d+)>", pack_ttir
        )
        self.assertTrue(pack_offsets)
        self.assertEqual(set(pack_offsets), {"64"}, f"_pack offsets={pack_offsets}")

    def test_fp8_attn_res_support_checks_contiguity_and_optional_output_norm(self):
        from rtp_llm.models_py.triton_kernels.common.activation import (
            is_fp8_attn_res_supported,
        )

        x = torch.ones((4, 7168), device="cuda", dtype=torch.bfloat16)
        anchors = torch.ones((4, 1, 7168), device="cuda", dtype=torch.bfloat16)
        proj = torch.ones((7168,), device="cuda", dtype=torch.bfloat16)
        non_contig = torch.ones((7168, 2), device="cuda", dtype=torch.bfloat16)[:, 0]
        self.assertFalse(non_contig.is_contiguous())
        self.assertFalse(
            is_fp8_attn_res_supported(x, anchors, non_contig, proj, proj, None, 1, 0)
        )
        self.assertTrue(
            is_fp8_attn_res_supported(x, anchors, proj, proj, None, None, 1, 0)
        )

    def test_nvfp4_public_entry_validation(self):
        from rtp_llm.models_py.triton_kernels.common.nvfp4 import (
            pull_nvfp4_rows,
            quantize_nvfp4_from_partials,
        )

        # 16B-aligned slice (offset by 8 bf16 elements = 16 bytes) must be rejected
        base = torch.ones((4, 136), device="cuda", dtype=torch.bfloat16)
        unaligned = base[:, 8:]
        self.assertEqual(unaligned.data_ptr() % 32, 16)
        amax = torch.ones((1,), device="cuda", dtype=torch.float32)
        with self.assertRaises(ValueError):
            quantize_nvfp4_from_partials(unaligned, amax)

        # pull_nvfp4_rows with width not divisible by 512 (256 % 512 != 0)
        fake_act = NS(
            values=torch.zeros((4, 128), device="cuda", dtype=torch.uint8),
            block_scales=torch.zeros((4, 16), device="cuda", dtype=torch.uint8),
            scale=torch.ones((1,), device="cuda", dtype=torch.float32),
        )
        src = NS(shape=(4, 256), wire=object(), unpack=lambda w: fake_act)
        target = NS(
            values=torch.zeros((4, 128), device="cuda", dtype=torch.uint8),
            block_scales=torch.zeros((128, 16), device="cuda", dtype=torch.uint8),
            scale=torch.ones((4,), device="cuda", dtype=torch.float32),
        )
        seg = NS(source_offset=0, destination_offset=0, rows=4)
        with self.assertRaises(ValueError):
            pull_nvfp4_rows(src, target, seg)

    def test_fp8_row_gather_validates_peer_scales_and_empty_rows(self):
        from rtp_llm.models_py.triton_kernels.mla.fp8_row_gather import Fp8RowGather

        seg = NS(peer=0, source_offset=0, destination_offset=0, rows=2)
        plan = NS(local_rows=2, to_natural=(seg,))
        dev = torch.device("cuda")
        bad_width_peer = (
            torch.zeros((2, 256), device=dev, dtype=torch.float8_e4m3fn),
            torch.zeros((2, 4), device=dev, dtype=torch.int32),
        )
        with self.assertRaises(ValueError):
            Fp8RowGather(plan, [bad_width_peer], width=256, device=dev)

        bad_stride_peer = (
            torch.zeros((8, 512), device=dev, dtype=torch.float8_e4m3fn),
            torch.zeros((1, 8), device=dev, dtype=torch.int32),
        )
        with self.assertRaises(ValueError):
            Fp8RowGather(plan, [bad_stride_peer], width=512, device=dev)

    def test_layernorm_gated_int64_padding_and_guards(self):
        import re

        from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
            layer_norm_gated_fwd_kernel,
        )
        from rtp_llm.models_py.triton_kernels.mla.rmsnorm import (
            fused_q_kv_rmsnorm,
            grouped_q_kv_rmsnorm,
            rounded_add_rmsnorm,
        )

        # 1) fused_q_kv_rmsnorm(quantize_q=True) must fill padding rows with 0x7F7F7F7F
        M = 3
        q = torch.ones((M, 512), device="cuda", dtype=torch.bfloat16)
        kv = torch.ones((M, 512), device="cuda", dtype=torch.bfloat16)
        w = torch.ones((512,), device="cuda", dtype=torch.bfloat16)
        orig_new_empty = torch.Tensor.new_empty

        def dirty_new_empty(self_t, *args, **kwargs):
            t = orig_new_empty(self_t, *args, **kwargs)
            if t.dtype == torch.int32:
                t.fill_(0x12345678)
            return t

        with patch.object(torch.Tensor, "new_empty", dirty_new_empty):
            _, _, (_, q_scales_view), _ = fused_q_kv_rmsnorm(
                q, kv, w, w, 1e-6, quantize_q=True
            )
        # Underlying storage has 4 aligned rows (shape (1, 4)); padding row 3 must be 0x7F7F7F7F
        raw_scales = q_scales_view._base
        self.assertEqual(raw_scales.shape, (1, 4))
        self.assertEqual(int(raw_scales[0, 3].item()), 0x7F7F7F7F)

        # 2) rounded_add_rmsnorm rejects non-contiguous inputs
        non_contig = torch.ones((4, 256), device="cuda", dtype=torch.bfloat16)[:, :128]
        w128 = torch.ones((128,), device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            rounded_add_rmsnorm(non_contig, non_contig.contiguous(), w128, 1e-6)

        # 3) grouped_q_kv_rmsnorm rejects kv_suffix wider than kv
        q_in = torch.ones((2, 256), device="cuda", dtype=torch.bfloat16)
        kv_in = torch.ones((2, 128), device="cuda", dtype=torch.bfloat16)
        kv_suf = torch.ones((2, 256), device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            grouped_q_kv_rmsnorm(
                q_in,
                kv_in,
                torch.ones(256, device="cuda", dtype=torch.bfloat16),
                torch.ones(128, device="cuda", dtype=torch.bfloat16),
                1e-6,
                kv_suffix=kv_suf,
            )

        # 4) layer_norm_gated_fwd_kernel without HAS_ROW_INDICES uses i64 for o_g
        lg_ttir = layer_norm_gated_fwd_kernel.warmup(
            torch.bfloat16,  # x
            torch.bfloat16,  # g
            torch.bfloat16,  # y
            torch.bfloat16,  # w
            None,  # b
            None,  # residual
            None,  # residual_out
            None,  # mean
            None,  # rstd
            1e-6,  # eps
            4096,  # T
            None,  # row_indices
            4096,  # input_tokens
            128,  # H
            16384,  # g_stride_n
            128,  # D
            32,  # BT
            128,  # BD
            "sigmoid",  # ACTIVATION
            True,  # IS_RMS_NORM
            launch_pdl=False,
            grid=(1,),
        ).asm["ttir"]
        g_offsets = re.findall(
            r"\btt\.addptr\b[^\n]*,\s*tensor<32x128xi(\d+)>", lg_ttir
        )
        self.assertTrue(
            g_offsets, "Expected 32x128 addptr in layer_norm_gated_fwd_kernel"
        )
        self.assertIn("64", g_offsets)

    def test_page_rr_fia2a_prepare_signature_excludes_rank_local_table_shape(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.page_rr_fia2a_backend import (
            PageRRFIA2AMLABackend,
        )

        dev = torch.device("cuda")
        backend = object.__new__(PageRRFIA2AMLABackend)
        backend.communicator = NS(
            rank=0, size=2, local_heads=8, group=object(), device=dev
        )
        backend.workspace = NS(
            prepared=set(),
            acquire=lambda rows, splits, fused: NS(
                capacity=16,
                output=torch.zeros((rows, 16, 512), device=dev, dtype=torch.bfloat16),
                lse=torch.zeros((rows, 16), device=dev, dtype=torch.float32),
            ),
            acquire_all_to_all=lambda rows: None,
        )
        backend.sm_count = 4
        backend.token_major = True
        backend.dtype = torch.float8_e4m3fn
        backend.page_size = 64
        backend.heads = 16
        backend.scan_lengths = None
        backend._shape = None

        m1 = NS(
            local_causal_lens=torch.full((2, 1), 64, device=dev, dtype=torch.int32),
            query_block_tables=torch.zeros((2, 8), device=dev, dtype=torch.int32),
        )
        m2 = NS(
            local_causal_lens=torch.full((2, 1), 64, device=dev, dtype=torch.int32),
            query_block_tables=torch.zeros((2, 16), device=dev, dtype=torch.int32),
        )
        barrier_calls = []
        with (
            patch(
                "rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.page_rr_fia2a_backend._compile_producer",
                return_value=object(),
            ),
            patch("torch.cuda.synchronize"),
            patch(
                "torch.distributed.barrier",
                side_effect=lambda **kw: barrier_calls.append(kw),
            ),
        ):
            backend.prepare(m1, 1.0, 1.0)
            backend.prepare(m2, 1.0, 1.0)
        self.assertEqual(
            len(barrier_calls),
            1,
            "Changing rank-local table.shape[1] must not re-trigger dist.barrier()",
        )

    def test_dsa_kv_execution_waits_external_event_during_graph_capture(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.dsa_kv_chunk_execution import (
            DsaKVExecution,
        )

        execution = object.__new__(DsaKVExecution)
        execution.owner = NS(device=torch.device("cuda"))
        execution.graph = True
        execution.metadata_ready = torch.cuda.Event(external=True)
        execution.metadata_stream = -1  # distinct from current stream
        execution.metadata_waited = False
        execution.blocks = []
        execution.workspace = object()
        execution.stages = None
        execution.shapes = {}

        waited = []
        fake_stream = NS(
            cuda_stream=12345,
            wait_event=lambda ev: waited.append(ev),
        )
        with (
            patch("torch.cuda.current_stream", return_value=fake_stream),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            execution.begin()
        self.assertEqual(waited, [execution.metadata_ready])

    def test_page_rr_sparse_mla_empty_blocks_preserves_query_cp_heads(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_page_rr_impl import (
            PageRRSparseMlaOp,
            QueryCpLayout,
        )

        op = object.__new__(PageRRSparseMlaOp)
        op.num_heads = 96
        op.communicator = QueryCpLayout(96)
        op.mega_a2a = None
        op.workspace_owner = NS(value_dim=512)
        op.kernel_heads = 96
        q = torch.zeros((4, 96, 576), device="cuda", dtype=torch.bfloat16)
        op.params = NS(
            is_prefill=False,
            query_cp=False,
            shard_rank=1,
            shard_size=4,
            sfa_execution=NS(
                blocks=[],
                begin=lambda: None,
                finish=lambda: None,
            ),
        )
        out = op.forward(q, None, None, 0, prepared_query=True)
        self.assertEqual(tuple(out.shape), (4, 96, 512))

    def test_kda_prefill_fla_handles_paged_conv_tuple(self):
        from rtp_llm.models_py.modules.factory.attention.kda_impl import KdaPrefill

        impl = object.__new__(KdaPrefill)
        impl.use_paged_conv = True
        impl.local_num_k_heads = 2
        impl.local_num_v_heads = 2
        impl.head_k_dim = 4
        impl.head_v_dim = 4
        impl.ssm_state_dtype = torch.float32
        impl.alog = torch.zeros(2, device="cuda", dtype=torch.float32)
        impl.dt_bias = torch.zeros(2, device="cuda", dtype=torch.float32)
        q = torch.zeros((4, 8), device="cuda", dtype=torch.bfloat16)
        k = torch.zeros((4, 8), device="cuda", dtype=torch.bfloat16)
        v = torch.zeros((4, 8), device="cuda", dtype=torch.bfloat16)
        g = torch.zeros((4, 8), device="cuda", dtype=torch.float32)
        beta = torch.zeros((4, 2), device="cuda", dtype=torch.bfloat16)
        attn_inputs = NS(
            input_lengths=torch.tensor([4], device="cuda", dtype=torch.int32),
            cu_seqlens_device=torch.tensor([0, 4], device="cuda", dtype=torch.int32),
        )
        dummy_out = torch.zeros((1, 4, 2, 4), device="cuda", dtype=torch.bfloat16)
        with patch.dict(
            "sys.modules",
            {
                "fla.ops.kda": NS(chunk_kda=lambda *a, **kw: (dummy_out, None, None)),
                "rtp_llm.models_py.triton_kernels.kda": NS(
                    chunk_kda=lambda *a, **kw: (dummy_out, None, None)
                ),
            },
        ):
            out = impl._fla((q, k, v), g, beta, None, None, attn_inputs, 64)
        self.assertEqual(tuple(out.shape), (4, 2, 4))

    def test_kda_attention_decode_nvfp4_handles_plain_tensor(self):
        from rtp_llm.models_py.modules.hybrid.kda_attention import KdaAttention

        attn = object.__new__(KdaAttention)
        nn.Module.__init__(attn)
        attn.tp_size = 2
        attn.hidden_size = 128
        attn._decode_nvfp4_ag = lambda pkt: (_ for _ in ()).throw(
            AssertionError("must not call _decode_nvfp4_ag on plain Tensor")
        )
        attn._fp8_input_collective = None
        attn._fp8_collective = None
        attn._bf16_collective = None
        attn._nvfp4_prefill_ag = None
        attn._ag_local_fp8_overlap = False

        class _Sentinel(Exception):
            pass

        attn.input = lambda x: (_ for _ in ()).throw(_Sentinel())
        hidden = torch.zeros((2, 128), device="cuda", dtype=torch.bfloat16)
        attn_inputs = NS(is_prefill=False, is_draft_extend=False)
        metadata = NS(is_target_verify=False, query_layout=None, outer_layout=None)
        with (
            patch(
                "rtp_llm.models_py.modules.hybrid.kda_attention.all_gather",
                return_value=hidden,
            ),
            self.assertRaises(_Sentinel),
        ):
            attn.forward(hidden, None, None, attn_inputs, metadata)

    def test_kimi_k31_dsa_decode_role_handles_ordinary_prefill(self):
        from rtp_llm.models_py.modules.kimi_k3.dsa import KimiK31DSA

        dsa = object.__new__(KimiK31DSA)
        nn.Module.__init__(dsa)
        dsa.prologue = "multi_stream"
        dsa.prefill_query_cp = False
        dsa.tp_size = 2
        dsa._bf16_collective = None
        dsa._fp8_output_gate = False
        dsa._mtp_bf16_collectives = None
        dsa._decode_nvfp4_ag = None
        dsa._decode_prologue = lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("ordinary prefill must not enter _decode_prologue")
        )

        class _PrefillReached(Exception):
            pass

        dsa.input = lambda x: (_ for _ in ()).throw(_PrefillReached())
        hidden = torch.zeros((4, 128), device="cuda", dtype=torch.bfloat16)
        attn_inputs = NS(is_prefill=True, is_draft_extend=False)
        metadata = NS(is_target_verify=False, query_layout=None, outer_layout=None)
        with (
            patch(
                "rtp_llm.models_py.modules.kimi_k3.dsa.all_gather",
                return_value=hidden,
            ),
            self.assertRaises(_PrefillReached),
        ):
            dsa.forward(hidden, None, None, attn_inputs, metadata)

    def test_kimi_k3_mla_gate_stream_records_stream_on_main_stream(self):
        mla = object.__new__(KimiK3MLA)
        nn.Module.__init__(mla)
        mla.tp_size = 1
        mla.q_rank = 4
        mla.kv_rank = 4
        mla.suffix_dim = 4
        mla.heads = 1
        mla.v_dim = 16
        mla._fp8_input_collective = None
        mla._fp8_collective = None
        mla._bf16_collective = None
        mla._mtp_bf16_collectives = None
        mla._fp8_output_gate = False
        mla._gate_stream = torch.cuda.Stream()
        mla._gate_start = torch.cuda.Event()
        mla._gate_done = torch.cuda.Event()
        call_order = []

        def spy_qkv(x):
            call_order.append("qkv")
            return x

        def spy_gate(x):
            call_order.append("gate")
            return torch.ones((4, 16), device="cuda", dtype=torch.bfloat16)

        mla.qkv_input = spy_qkv
        mla.gate_input = spy_gate
        mla._attend = lambda qkv, fmha, cache: torch.zeros(
            (4, 16), device="cuda", dtype=torch.bfloat16
        )
        mla.output = lambda x: x
        recorded = []
        orig_record = torch.Tensor.record_stream

        def spy_record(self_t, stream):
            recorded.append((self_t.shape, stream.cuda_stream))
            return orig_record(self_t, stream)

        hidden = torch.ones((4, 16), device="cuda", dtype=torch.bfloat16)
        main_stream = torch.cuda.current_stream(hidden.device).cuda_stream
        attn_inputs = NS(is_prefill=False, is_draft_extend=False, valid_token_mask=None)
        metadata = NS(is_target_verify=False)
        with (
            patch("torch.cuda.get_device_capability", return_value=(10, 3)),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch.object(torch.Tensor, "record_stream", spy_record),
            patch(
                "rtp_llm.models_py.modules.kimi_k3.attention.gate_sigmoid_mul",
                return_value=torch.zeros((4, 16), device="cuda", dtype=torch.bfloat16),
            ),
        ):
            mla.forward(hidden, None, None, attn_inputs, metadata)
        self.assertEqual(call_order, ["qkv", "gate"])
        self.assertEqual(
            recorded,
            [(torch.Size([4, 16]), main_stream)],
            f"Expected only gate.record_stream(main_stream={main_stream}) in eager, got {recorded}",
        )

        # During CUDA Graph capture, skip record_stream so graph pool reuses buffers.
        recorded.clear()
        with (
            patch("torch.cuda.get_device_capability", return_value=(10, 3)),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch.object(torch.Tensor, "record_stream", spy_record),
            patch(
                "rtp_llm.models_py.modules.kimi_k3.attention.gate_sigmoid_mul",
                return_value=torch.zeros((4, 16), device="cuda", dtype=torch.bfloat16),
            ),
        ):
            mla.forward(hidden, None, None, attn_inputs, metadata)
        self.assertEqual(recorded, [])

    def test_m4_and_m3_p2_guards_and_exports(self):
        import rtp_llm.models as models_pkg
        from rtp_llm.models_py.modules.hybrid.natural_outer_layout import (
            NaturalOuterLayout,
        )

        self.assertIsNotNone(models_pkg.KimiK31)
        self.assertIsNotNone(models_pkg.KimiK31Mtp)

        # NaturalOuterLayout fast path must still set rankmajor_to_natural
        dev = torch.device("cuda")
        zigzag = NS(
            size=2,
            rank=0,
            device=dev,
            lengths=[4],
            prefixes=[0],
            physical_rows=4,
            local_rows=2,
            true_rows=4,
            all_valid=True,
            natural_all_valid=True,
            padding_mask=torch.ones(4, device=dev, dtype=torch.bool),
            natural_valid=torch.ones(4, device=dev, dtype=torch.bool),
            cu_host=torch.tensor([0, 4], dtype=torch.int32),
            cu_device=torch.tensor([0, 4], device=dev, dtype=torch.int32),
            lengths_host=torch.tensor([4], dtype=torch.int32),
            lengths_device=torch.tensor([4], device=dev, dtype=torch.int32),
            restore=torch.arange(4, device=dev, dtype=torch.long),
            rankmajor_requests=torch.zeros(4, device=dev, dtype=torch.int32),
            rankmajor_positions=torch.arange(4, device=dev, dtype=torch.int32),
        )
        layout = NaturalOuterLayout(zigzag)
        self.assertIsNotNone(layout.rankmajor_to_natural)

        # KimiK3AttentionResidual must reject unsupported also_quantize fallback
        w = torch.ones(128, device="cuda", dtype=torch.bfloat16)
        res = KimiK3AttentionResidual(w, w, 1e-6)
        hidden = torch.ones((4, 128), device="cuda", dtype=torch.bfloat16)
        anchors = torch.ones((4, 2, 128), device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            res(hidden, anchors, also_quantize=True)


if __name__ == "__main__":
    unittest.main()
