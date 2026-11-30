"""CPU + H20 SM90 GPU unit tests for SM90 FP8 ragged prefill FMHA."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.factory.attention.cuda_impl import (
    py_flashinfer_mha,
    sm90_fp8_prefill_fmha,
    trt,
)
from rtp_llm.models_py.utils.arch import is_sm90
from rtp_llm.ops import AttentionConfigs, FMHAConfig, KvCacheDataType, RopeStyle


def _make_attn_configs(
    *,
    dtype: torch.dtype = torch.bfloat16,
    kv_cache_dtype: KvCacheDataType = KvCacheDataType.BASE,
    head_num: int = 6,
    kv_head_num: int = 1,
    head_dim: int = 256,
    is_causal: bool = True,
    rope_style: RopeStyle = RopeStyle.Base,
    tokens_per_block: int = 64,
) -> AttentionConfigs:
    cfg = AttentionConfigs()
    cfg.dtype = dtype
    cfg.kv_cache_dtype = kv_cache_dtype
    cfg.head_num = head_num
    cfg.kv_head_num = kv_head_num
    cfg.size_per_head = head_dim
    cfg.is_causal = is_causal
    cfg.q_scaling = 1.0
    cfg.softmax_extra_scale = 1.0
    cfg.use_mla = False
    cfg.sliding_window = 0
    cfg.use_logn_attn = False
    cfg.kernel_tokens_per_block = tokens_per_block
    cfg.rope_config.style = rope_style
    return cfg


def _make_prefill_inputs(
    input_lengths: list[int],
    prefix_lengths: list[int] | None = None,
    is_cuda_graph: bool = False,
    device: str | torch.device = "cpu",
) -> SimpleNamespace:
    inp = torch.tensor(input_lengths, dtype=torch.int32)
    pfx = (
        torch.tensor(prefix_lengths, dtype=torch.int32)
        if prefix_lengths is not None
        else torch.zeros(len(input_lengths), dtype=torch.int32)
    )
    cu = torch.zeros(len(input_lengths) + 1, dtype=torch.int32, device=device)
    if len(input_lengths) > 0:
        torch.cumsum(inp.to(device=device), dim=0, out=cu[1:])
    return SimpleNamespace(
        is_prefill=True,
        is_cuda_graph=is_cuda_graph,
        input_lengths=inp,
        prefix_lengths=pfx,
        cu_seqlens_device=cu,
        sequence_lengths=torch.empty(0, dtype=torch.int32),
        kv_cache_kernel_block_id=torch.empty(0, dtype=torch.int32),
        kv_cache_kernel_block_id_device=torch.empty(0, dtype=torch.int32),
    )


def _make_decode_inputs(
    batch_size: int,
    q_len: int = 1,
    is_cuda_graph: bool = False,
) -> SimpleNamespace:
    cu = torch.arange(batch_size + 1, dtype=torch.int32) * q_len
    return SimpleNamespace(
        is_prefill=False,
        is_cuda_graph=is_cuda_graph,
        decode_cu_seqlens=cu,
        sequence_lengths=torch.full((batch_size,), 512, dtype=torch.int32),
        input_lengths=torch.full((batch_size,), q_len, dtype=torch.int32),
    )


class TestSM90FP8PrefillGating(unittest.TestCase):
    def test_default_off_and_opt_in_gating(self):
        cfg = _make_attn_configs()
        inputs = _make_prefill_inputs([4096])
        fmha_default = FMHAConfig()
        fmha_on = FMHAConfig()
        fmha_on.enable_sm90_fp8_prefill = True
        with (
            mock.patch.object(sm90_fp8_prefill_fmha, "is_sm90", return_value=True),
            mock.patch.object(
                sm90_fp8_prefill_fmha,
                "BatchPrefillWithRaggedKVCacheWrapper",
                mock.MagicMock(),
            ),
            mock.patch.object(sm90_fp8_prefill_fmha, "HAS_TRITON", True),
        ):
            for default_cfg in (
                None,
                SimpleNamespace(),
                SimpleNamespace(enable_sm90_fp8_prefill=None),
                fmha_default,
            ):
                self.assertFalse(
                    sm90_fp8_prefill_fmha.is_sm90_fp8_prefill_enabled(
                        fmha_config=default_cfg
                    )
                )
                self.assertFalse(
                    sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                        cfg, inputs, fmha_config=default_cfg
                    )
                )

            for on_cfg in (
                fmha_on,
                SimpleNamespace(enable_sm90_fp8_prefill=True),
            ):
                self.assertTrue(
                    sm90_fp8_prefill_fmha.is_sm90_fp8_prefill_enabled(
                        fmha_config=on_cfg
                    )
                )
                self.assertTrue(
                    sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                        cfg, inputs, fmha_config=on_cfg
                    )
                )

    def test_fmha_config_gating(self):
        cfg = _make_attn_configs()
        inputs = _make_prefill_inputs([4096])
        fmha_off = FMHAConfig()
        fmha_off.enable_sm90_fp8_prefill = False
        fmha_on = FMHAConfig()
        fmha_on.enable_sm90_fp8_prefill = True

        with (
            mock.patch.object(sm90_fp8_prefill_fmha, "is_sm90", return_value=True),
            mock.patch.object(
                sm90_fp8_prefill_fmha,
                "BatchPrefillWithRaggedKVCacheWrapper",
                mock.MagicMock(),
            ),
            mock.patch.object(sm90_fp8_prefill_fmha, "HAS_TRITON", True),
        ):
            for off_cfg in (
                fmha_off,
                SimpleNamespace(enable_sm90_fp8_prefill=False),
            ):
                self.assertFalse(
                    sm90_fp8_prefill_fmha.is_sm90_fp8_prefill_enabled(
                        fmha_config=off_cfg
                    )
                )
                self.assertFalse(
                    sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                        cfg, inputs, fmha_config=off_cfg
                    )
                )

            for on_cfg in (
                fmha_on,
                SimpleNamespace(enable_sm90_fp8_prefill=True),
            ):
                self.assertTrue(
                    sm90_fp8_prefill_fmha.is_sm90_fp8_prefill_enabled(
                        fmha_config=on_cfg
                    )
                )
                self.assertTrue(
                    sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                        cfg, inputs, fmha_config=on_cfg
                    )
                )

    def test_min_seqlen_and_eligibility_gates(self):
        cfg = _make_attn_configs()
        self.assertEqual(sm90_fp8_prefill_fmha.DEFAULT_SM90_FMHA_FP8_MIN_SEQLEN, 2048)
        fmha_on = FMHAConfig()
        fmha_on.enable_sm90_fp8_prefill = True
        with (
            mock.patch.object(sm90_fp8_prefill_fmha, "is_sm90", return_value=True),
            mock.patch.object(
                sm90_fp8_prefill_fmha,
                "BatchPrefillWithRaggedKVCacheWrapper",
                mock.MagicMock(),
            ),
            mock.patch.object(sm90_fp8_prefill_fmha, "HAS_TRITON", True),
        ):
            self.assertFalse(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    cfg, _make_prefill_inputs([4096])
                )
            )
            self.assertFalse(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    cfg, _make_prefill_inputs([2047]), fmha_config=fmha_on
                )
            )
            self.assertFalse(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    cfg, _make_prefill_inputs([1024, 1024]), fmha_config=fmha_on
                )
            )
            self.assertTrue(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    cfg, _make_prefill_inputs([2048]), fmha_config=fmha_on
                )
            )
            self.assertTrue(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    cfg, _make_prefill_inputs([3900]), fmha_config=fmha_on
                )
            )
            self.assertFalse(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    cfg,
                    _make_prefill_inputs([4096], prefix_lengths=[16]),
                    fmha_config=fmha_on,
                )
            )
            self.assertFalse(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    cfg,
                    _make_prefill_inputs([4096], is_cuda_graph=True),
                    fmha_config=fmha_on,
                )
            )
            self.assertFalse(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    cfg, _make_prefill_inputs([4096, 0]), fmha_config=fmha_on
                )
            )
            self.assertFalse(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    _make_attn_configs(head_dim=96),
                    _make_prefill_inputs([4096]),
                    fmha_config=fmha_on,
                )
            )
            self.assertFalse(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    _make_attn_configs(kv_cache_dtype=KvCacheDataType.FP8),
                    _make_prefill_inputs([4096]),
                    fmha_config=fmha_on,
                )
            )

    def test_non_sm90_excluded(self):
        cfg = _make_attn_configs()
        inputs = _make_prefill_inputs([8000])
        fmha_on = FMHAConfig()
        fmha_on.enable_sm90_fp8_prefill = True
        with mock.patch.object(sm90_fp8_prefill_fmha, "is_sm90", return_value=False):
            self.assertFalse(
                sm90_fp8_prefill_fmha.should_use_sm90_fp8_prefill(
                    cfg, inputs, fmha_config=fmha_on
                )
            )


class TestSM90FP8PrefillIntegration(unittest.TestCase):
    def test_trt_impl_default_off_opt_in_and_fmha_config(self):
        cfg = _make_attn_configs(rope_style=RopeStyle.No)
        inputs = _make_prefill_inputs([4096])
        qkv = torch.randn(4096, 8 * 256, dtype=torch.bfloat16)

        mock_bf16_op = mock.MagicMock()
        mock_bf16_op.forward.return_value = torch.empty(
            4096, 6 * 256, dtype=torch.bfloat16
        )
        mock_fp8_op = mock.MagicMock()
        mock_fp8_op.forward.return_value = torch.empty(
            4096, 6 * 256, dtype=torch.bfloat16
        )

        fmha_default = FMHAConfig()
        fmha_off = FMHAConfig()
        fmha_off.enable_sm90_fp8_prefill = False
        fmha_on = FMHAConfig()
        fmha_on.enable_sm90_fp8_prefill = True

        with (
            mock.patch.object(trt, "TRTLLMFMHAv2PrefillOp", return_value=mock_bf16_op),
            mock.patch.object(trt, "FusedRopeKVCachePrefillOpQKVOut"),
            mock.patch.object(
                trt.common, "create_write_cache_store_impl", return_value=None
            ),
            mock.patch.object(trt.common, "apply_write_cache_store"),
            mock.patch.object(
                trt, "SM90FP8RaggedPrefillOp", return_value=mock_fp8_op
            ) as fp8_cls,
            mock.patch.object(sm90_fp8_prefill_fmha, "is_sm90", return_value=True),
            mock.patch.object(
                sm90_fp8_prefill_fmha,
                "BatchPrefillWithRaggedKVCacheWrapper",
                mock.MagicMock(),
            ),
            mock.patch.object(sm90_fp8_prefill_fmha, "HAS_TRITON", True),
        ):
            # Default disabled when fmha_config is None or default FMHAConfig.
            for cfg_default in (None, fmha_default, fmha_off):
                mock_bf16_op.reset_mock()
                mock_fp8_op.reset_mock()
                fp8_cls.reset_mock()
                impl_off = trt.FlashInferTRTLLMFMHAv2PrefillImpl(
                    cfg, inputs, fmha_config=cfg_default
                )
                fp8_cls.assert_not_called()
                impl_off.forward(qkv, None, layer_idx=0)
                self.assertEqual(mock_bf16_op.forward.call_count, 1)
                self.assertEqual(mock_fp8_op.forward.call_count, 0)

            # Opt-in explicit fmha_config=True.
            mock_bf16_op.reset_mock()
            mock_fp8_op.reset_mock()
            fp8_cls.reset_mock()
            impl = trt.FlashInferTRTLLMFMHAv2PrefillImpl(
                cfg, inputs, fmha_config=fmha_on
            )
            fp8_cls.assert_called_once_with(cfg)
            mock_fp8_op.prepare.assert_called_once_with(inputs)

            impl.forward(qkv, None, layer_idx=0)
            impl.forward(qkv, None, layer_idx=1)

            self.assertEqual(mock_bf16_op.forward.call_count, 0)
            self.assertEqual(mock_fp8_op.forward.call_count, 2)

    def test_py_flashinfer_prefill_impl_routing(self):
        cfg = _make_attn_configs(rope_style=RopeStyle.No)
        inputs = _make_prefill_inputs([4096])
        qkv = torch.randn(4096, 8 * 256, dtype=torch.bfloat16)

        mock_bf16_op = mock.MagicMock()
        mock_bf16_op.forward.return_value = torch.empty(
            4096, 6, 256, dtype=torch.bfloat16
        )
        mock_fp8_op = mock.MagicMock()
        mock_fp8_op.forward_qkv.return_value = torch.empty(
            4096, 6, 256, dtype=torch.bfloat16
        )
        fmha_default = FMHAConfig()
        fmha_off = FMHAConfig()
        fmha_off.enable_sm90_fp8_prefill = False
        fmha_on = FMHAConfig()
        fmha_on.enable_sm90_fp8_prefill = True

        with (
            mock.patch.object(
                py_flashinfer_mha,
                "PyFlashinferPrefillAttnOp",
                return_value=mock_bf16_op,
            ),
            mock.patch.object(py_flashinfer_mha, "KVCacheWriteOp"),
            mock.patch.object(
                py_flashinfer_mha.common,
                "create_write_cache_store_impl",
                return_value=None,
            ),
            mock.patch.object(py_flashinfer_mha.common, "apply_write_cache_store"),
            mock.patch.object(
                py_flashinfer_mha, "SM90FP8RaggedPrefillOp", return_value=mock_fp8_op
            ),
            mock.patch.object(sm90_fp8_prefill_fmha, "is_sm90", return_value=True),
            mock.patch.object(
                sm90_fp8_prefill_fmha,
                "BatchPrefillWithRaggedKVCacheWrapper",
                mock.MagicMock(),
            ),
            mock.patch.object(sm90_fp8_prefill_fmha, "HAS_TRITON", True),
        ):
            impl_default = py_flashinfer_mha.PyFlashinferPrefillImpl(cfg, inputs)
            impl_default.forward(qkv, None, layer_idx=0)
            self.assertEqual(mock_bf16_op.forward.call_count, 1)
            self.assertEqual(mock_fp8_op.forward_qkv.call_count, 0)

            impl_cfg_default = py_flashinfer_mha.PyFlashinferPrefillImpl(
                cfg, inputs, fmha_config=fmha_default
            )
            impl_cfg_default.forward(qkv, None, layer_idx=0)
            self.assertEqual(mock_bf16_op.forward.call_count, 2)

            impl_cfg_off = py_flashinfer_mha.PyFlashinferPrefillImpl(
                cfg, inputs, fmha_config=fmha_off
            )
            impl_cfg_off.forward(qkv, None, layer_idx=0)
            self.assertEqual(mock_bf16_op.forward.call_count, 3)

            impl_off = py_flashinfer_mha.PyFlashinferPrefillImpl(
                cfg,
                inputs,
                fmha_config=SimpleNamespace(enable_sm90_fp8_prefill=False),
            )
            impl_off.forward(qkv, None, layer_idx=0)
            self.assertEqual(mock_bf16_op.forward.call_count, 4)

            impl_cfg_on = py_flashinfer_mha.PyFlashinferPrefillImpl(
                cfg, inputs, fmha_config=fmha_on
            )
            impl_cfg_on.forward(qkv, None, layer_idx=1)
            impl_cfg_on.forward(qkv, None, layer_idx=2)
            self.assertEqual(mock_fp8_op.forward_qkv.call_count, 2)
            self.assertEqual(mock_bf16_op.forward.call_count, 4)

    def test_zero_d2h_sync_per_head_scale_tensors_passed_to_fa3(self):
        cfg = _make_attn_configs(head_num=6, kv_head_num=1, head_dim=256)
        fake_ws = torch.zeros(1024, dtype=torch.uint8)
        fake_wrapper = mock.MagicMock()

        q = torch.randn(32, 6, 256, dtype=torch.bfloat16)
        k = torch.randn(32, 1, 256, dtype=torch.bfloat16)
        v = torch.randn(32, 1, 256, dtype=torch.bfloat16)

        q_fp8 = torch.zeros_like(q, dtype=torch.float8_e4m3fn)
        k_fp8 = torch.zeros_like(k, dtype=torch.float8_e4m3fn)
        v_fp8 = torch.zeros_like(v, dtype=torch.float8_e4m3fn)
        sq = torch.ones(6, dtype=torch.float32)
        sk = torch.ones(1, dtype=torch.float32)
        sv = torch.ones(1, dtype=torch.float32)

        with (
            mock.patch.object(
                py_flashinfer_mha,
                "get_py_flashinfer_workspace_buffer",
                return_value=fake_ws,
            ),
            mock.patch.object(
                py_flashinfer_mha, "release_py_flashinfer_workspace_buffer"
            ),
            mock.patch.object(
                sm90_fp8_prefill_fmha,
                "BatchPrefillWithRaggedKVCacheWrapper",
                return_value=fake_wrapper,
            ) as wrapper_cls,
            mock.patch.object(
                sm90_fp8_prefill_fmha,
                "fused_qkv_dynamic_fp8_quant",
                return_value=(q_fp8, k_fp8, v_fp8, sq, sk, sv),
            ),
        ):
            op = sm90_fp8_prefill_fmha.SM90FP8RaggedPrefillOp(cfg)
            wrapper_cls.assert_called_once_with(fake_ws, kv_layout="NHD", backend="fa3")
            out = op.forward_qkv(q, k, v)
            self.assertEqual(out.shape, (32, 6, 256))
            self.assertEqual(out.dtype, torch.bfloat16)

            run_args, run_kwargs = fake_wrapper.run.call_args
            # Positional args: q_fp8, k_fp8, v_fp8, scale_q[H_q], scale_k[H_kv], scale_v[H_kv]
            self.assertEqual(len(run_args), 6)
            self.assertIsInstance(run_args[3], torch.Tensor)
            self.assertEqual(tuple(run_args[3].shape), (6,))
            self.assertEqual(run_args[3].dtype, torch.float32)
            self.assertEqual(tuple(run_args[4].shape), (1,))
            self.assertEqual(tuple(run_args[5].shape), (1,))
            self.assertIn("out", run_kwargs)
            del op

    def test_py_flashinfer_decode_backend_auto(self):
        cfg = _make_attn_configs(head_num=6, kv_head_num=1, head_dim=256)
        inputs = _make_decode_inputs(1)
        mock_wrapper_cls = mock.MagicMock()
        with (
            mock.patch.object(
                py_flashinfer_mha,
                "get_py_flashinfer_workspace_buffer",
                return_value=torch.zeros(16, dtype=torch.uint8),
            ),
            mock.patch.object(
                py_flashinfer_mha, "release_py_flashinfer_workspace_buffer"
            ),
            mock.patch.object(
                py_flashinfer_mha,
                "BatchDecodeWithPagedKVCacheWrapper",
                mock_wrapper_cls,
            ),
        ):
            op = py_flashinfer_mha.PyFlashinferDecodeAttnOp(cfg, inputs)
            mock_wrapper_cls.assert_called_once()
            self.assertEqual(mock_wrapper_cls.call_args.kwargs["backend"], "auto")
            del op


class TestTritonKernelAndQuantMath(unittest.TestCase):
    def test_triton_kernels_defined_and_sm90_offline_compile(self):
        if not sm90_fp8_prefill_fmha.HAS_TRITON:
            self.skipTest("Triton is not installed in this environment")

        self.assertTrue(hasattr(sm90_fp8_prefill_fmha, "_qkv_absmax_stage1_kernel"))
        self.assertTrue(hasattr(sm90_fp8_prefill_fmha, "_qkv_quant_stage2_kernel"))

        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        from triton.compiler import compile as triton_compile

        target = GPUTarget("cuda", 90, 32)
        names1 = [
            "q_ptr",
            "k_ptr",
            "v_ptr",
            "partial_amax_ptr",
            "seq_len",
            "head_dim",
            "num_q_heads",
            "num_kv_heads",
            "sq_n",
            "sq_h",
            "sk_n",
            "sk_h",
            "sv_n",
            "sv_h",
        ]
        sig1 = {
            k: (
                "*bf16"
                if k in ("q_ptr", "k_ptr", "v_ptr")
                else "*fp32" if k == "partial_amax_ptr" else "i32"
            )
            for k in names1
        }
        attrs1 = {
            (i,): [["tt.divisibility", 16]]
            for i, k in enumerate(names1)
            if k not in ("seq_len", "num_q_heads", "num_kv_heads")
        }
        res1 = triton_compile(
            ASTSource(
                fn=sm90_fp8_prefill_fmha._qkv_absmax_stage1_kernel,
                signature=sig1,
                constexprs={
                    "NUM_SPLITS": 32,
                    "BLOCK_M": 16,
                    "BLOCK_D": 256,
                    "EVEN_D": True,
                },
                attrs=attrs1,
            ),
            target=target,
            options={"num_warps": 8},
        )
        self.assertIn("ld.global.v4.b32", res1.asm.get("ptx", ""))
        self.assertNotIn("st.local", res1.asm.get("ptx", ""))

        names2 = [
            "q_ptr",
            "k_ptr",
            "v_ptr",
            "partial_amax_ptr",
            "q_out_ptr",
            "k_out_ptr",
            "v_out_ptr",
            "scales_ptr",
            "seq_len",
            "head_dim",
            "num_q_heads",
            "num_kv_heads",
            "sq_n",
            "sq_h",
            "sk_n",
            "sk_h",
            "sv_n",
            "sv_h",
            "oq_n",
            "oq_h",
            "ok_n",
            "ok_h",
            "ov_n",
            "ov_h",
        ]
        sig2 = {
            k: (
                "*bf16"
                if k in ("q_ptr", "k_ptr", "v_ptr")
                else (
                    "*fp8e4nv"
                    if k in ("q_out_ptr", "k_out_ptr", "v_out_ptr")
                    else "*fp32" if k in ("partial_amax_ptr", "scales_ptr") else "i32"
                )
            )
            for k in names2
        }
        attrs2 = {
            (i,): [["tt.divisibility", 16]]
            for i, k in enumerate(names2)
            if k not in ("seq_len", "num_q_heads", "num_kv_heads")
        }
        res2 = triton_compile(
            ASTSource(
                fn=sm90_fp8_prefill_fmha._qkv_quant_stage2_kernel,
                signature=sig2,
                constexprs={
                    "NUM_SPLITS": 32,
                    "BLOCK_M": 16,
                    "BLOCK_D": 256,
                    "EVEN_D": True,
                    "FP8_MAX": 448.0,
                    "EPS": 1e-12,
                },
                attrs=attrs2,
            ),
            target=target,
            options={"num_warps": 8},
        )
        self.assertIn("ld.global.v4.b32", res2.asm.get("ptx", ""))
        self.assertIn("st.global.v4.b32", res2.asm.get("ptx", ""))
        self.assertNotIn("st.local", res2.asm.get("ptx", ""))

    def test_per_head_fp8_quant_math_reference(self):
        torch.manual_seed(0)
        qkv = torch.randn(128, 8, 256, dtype=torch.bfloat16)
        qkv[:, 2, :] = 0.0  # all-zero head must not produce NaN/Inf
        qkv[:, 5, :] *= 15.0  # outlier head

        fp8_max = 448.0
        amax = qkv.float().abs().amax(dim=(0, 2))
        has_nz = amax > 1e-12
        scale = torch.where(has_nz, amax / fp8_max, torch.ones_like(amax))
        inv_scale = torch.where(
            has_nz, fp8_max / amax.clamp(min=1e-12), torch.zeros_like(amax)
        )
        q_fp8 = (
            (qkv.float() * inv_scale[None, :, None])
            .clamp(-fp8_max, fp8_max)
            .to(torch.float8_e4m3fn)
        )
        dequant = q_fp8.float() * scale[None, :, None]
        self.assertFalse(torch.isnan(dequant).any().item())
        self.assertFalse(torch.isinf(dequant).any().item())
        cos = F.cosine_similarity(
            qkv.float().flatten(), dequant.flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.999)


@unittest.skipUnless(
    torch.cuda.is_available()
    and is_sm90()
    and sm90_fp8_prefill_fmha.HAS_TRITON
    and sm90_fp8_prefill_fmha.BatchPrefillWithRaggedKVCacheWrapper is not None,
    "SM90 CUDA, Triton, and FlashInfer are required",
)
class TestSM90FP8PrefillCudaParity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        self.device = torch.device("cuda", torch.cuda.current_device())

    def _sdpa_ragged_ref(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_lens: list[int],
    ) -> torch.Tensor:
        outs = []
        offset = 0
        for s in seq_lens:
            qi = q[offset : offset + s].unsqueeze(0).transpose(1, 2)
            ki = k[offset : offset + s].unsqueeze(0).transpose(1, 2)
            vi = v[offset : offset + s].unsqueeze(0).transpose(1, 2)
            oi = F.scaled_dot_product_attention(
                qi, ki, vi, is_causal=True, enable_gqa=(q.shape[1] != k.shape[1])
            )
            outs.append(oi.transpose(1, 2).squeeze(0))
            offset += s
        return torch.cat(outs, dim=0)

    def test_sm90_fp8_ragged_prefill_parity(self):
        configs = [
            (6, 1, 256, [2048]),
            (6, 1, 256, [2048, 512]),
            (16, 4, 128, [2048, 512]),
        ]
        for head_num, kv_head_num, head_dim, seq_lens in configs:
            with self.subTest(
                head_num=head_num,
                kv_head_num=kv_head_num,
                head_dim=head_dim,
                seq_lens=seq_lens,
            ):
                cfg = _make_attn_configs(
                    head_num=head_num,
                    kv_head_num=kv_head_num,
                    head_dim=head_dim,
                    rope_style=RopeStyle.No,
                )
                inputs = _make_prefill_inputs(seq_lens, device=self.device)
                total = sum(seq_lens)
                q = torch.randn(
                    total, head_num, head_dim, dtype=torch.bfloat16, device=self.device
                )
                k = torch.randn(
                    total,
                    kv_head_num,
                    head_dim,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                v = torch.randn(
                    total,
                    kv_head_num,
                    head_dim,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                # Exercise all-zero Q head edge case safely.
                q[:, 1, :] = 0.0

                op = sm90_fp8_prefill_fmha.SM90FP8RaggedPrefillOp(cfg)
                op.prepare(inputs)
                out_qkv = op.forward_qkv(q, k, v)
                qkv_packed = torch.cat(
                    [
                        q.reshape(total, head_num * head_dim),
                        k.reshape(total, kv_head_num * head_dim),
                        v.reshape(total, kv_head_num * head_dim),
                    ],
                    dim=-1,
                )
                out_packed = op.forward(qkv_packed).reshape(total, head_num, head_dim)
                del op

                ref = self._sdpa_ragged_ref(q, k, v, seq_lens)
                self.assertEqual(out_qkv.shape, ref.shape)
                self.assertTrue(torch.isfinite(out_qkv).all())
                self.assertTrue(torch.isfinite(out_packed).all())
                torch.testing.assert_close(out_packed, out_qkv, atol=0, rtol=0)

                cos = F.cosine_similarity(
                    out_qkv.float().flatten(), ref.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos, 0.995)


if __name__ == "__main__":
    unittest.main()
