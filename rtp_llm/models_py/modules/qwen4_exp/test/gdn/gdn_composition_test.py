import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rtp_llm.models_py.triton_kernels.common.layernorm_gated import RmsNormGated
from rtp_llm.models_py.triton_kernels.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule,
)
from rtp_llm.models_py.triton_kernels.fla.gdn_gating import fused_gdn_gating
from rtp_llm.models_py.triton_kernels.fla.utils import get_abs_err, get_err_ratio


def assert_close(prefix, ref, actual, ratio):
    # The generic FLA helper can downgrade errors in CI; this gate is always strict.
    assert torch.isfinite(ref).all() and torch.isfinite(actual).all(), prefix
    absolute = get_abs_err(ref, actual)
    error = get_err_ratio(ref, actual)
    assert absolute <= 1e-6 or error < ratio, f"{prefix}: abs={absolute}, ratio={error}"


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None, "NVIDIA CUDA is required"
)
class GdnCompositionTest(unittest.TestCase):
    def test_composed_decode_preserves_state_and_norm_hooks(self):
        from rtp_llm.models_py.model_desc.qwen3_next import (
            Qwen3NextGatedDeltaNet,
            Qwen3NextGatedDeltaNetDecode,
        )

        torch.manual_seed(398)
        for steps, hook_kind in (
            (1, None),
            (3, None),
            (3, "module"),
            (3, "instance"),
            (3, "class"),
            (3, "global"),
        ):
            with self.subTest(steps=steps, hook=hook_kind):
                batch, heads, value_heads, dim = 3, 2, 6, 128
                qkv = torch.randn(
                    batch,
                    steps,
                    heads * 2 + value_heads,
                    dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                q, k, v = torch.split(qkv, [heads, heads, value_heads], dim=2)
                mixed = qkv.reshape(batch * steps, -1)
                a = torch.randn(
                    batch * steps, value_heads, device="cuda", dtype=torch.bfloat16
                )
                b = torch.randn_like(a)
                a_log = torch.randn(value_heads, device="cuda")
                dt = torch.randn_like(a_log)
                z = torch.randn(
                    batch * steps,
                    value_heads * dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                weight = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
                initial = (
                    torch.randn(
                        1 + batch * (steps + 2), value_heads, dim, dim, device="cuda"
                    )
                    * 0.1
                )
                state = initial.clone()
                block_map = torch.arange(
                    1, initial.shape[0], device="cuda", dtype=torch.int32
                ).reshape(batch, steps + 2)
                lengths = torch.full((batch,), 129, device="cuda", dtype=torch.int32)
                norm = RmsNormGated(
                    weight, group_size=dim, eps=1e-6, activation="sigmoid"
                )
                inputs = SimpleNamespace(
                    is_prefill=steps > 1,
                    is_target_verify=steps > 1,
                    sequence_lengths_plus_1_device=lengths,
                    linear_replay=None,
                )
                meta = SimpleNamespace(
                    is_target_verify=steps > 1, is_cp_linear_attn=False
                )
                cache = SimpleNamespace(
                    kv_cache_base=state, seq_size_per_block=128, linear_replay=None
                )

                def recurrence(*args):
                    g, beta = fused_gdn_gating(a_log, a, b, dt)
                    output, _ = fused_recurrent_gated_delta_rule(
                        q,
                        k,
                        v,
                        g.view(batch, steps, value_heads),
                        beta.view(batch, steps, value_heads),
                        initial_state=state,
                        block_map=block_map,
                        seq_size_per_block=128,
                        sequence_lengths=lengths,
                        use_qk_l2norm_in_kernel=True,
                    )
                    return output.reshape(batch * steps, value_heads, dim)

                decoder = SimpleNamespace(
                    _is_target_verify=lambda *_: steps > 1,
                    _conv1d=lambda value, *_: value,
                    _get_bs_from_attenion_input=lambda *_: (batch, steps),
                    _get_ssm_states=lambda *_: state,
                    _get_fla_block_map=lambda *_: block_map,
                    _fla=recurrence,
                    head_k_dim=dim,
                    head_v_dim=dim,
                    local_num_k_heads=heads,
                    local_num_v_heads=value_heads,
                    alog=a_log,
                    dt_bias=dt,
                )
                owner = SimpleNamespace(
                    _input_project=lambda *_, **__: (None, None),
                    fix_query_key_value_ordering=lambda *_: (mixed, z, b, a),
                    decode_gdn=partial(Qwen3NextGatedDeltaNetDecode.forward, decoder),
                    norm=norm,
                    out_proj=torch.nn.Identity(),
                    parallelism_config=SimpleNamespace(get_attn_tp_size=lambda: 1),
                    local_num_v_heads=value_heads,
                    head_v_dim=dim,
                )
                owner._validate_forward_inputs = partial(
                    Qwen3NextGatedDeltaNet._validate_forward_inputs, owner
                )
                owner._forward_from_projected = partial(
                    Qwen3NextGatedDeltaNet._forward_from_projected, owner
                )
                owner._try_forward_linear_replay_norm_quant = partial(
                    Qwen3NextGatedDeltaNet._try_forward_linear_replay_norm_quant, owner
                )
                owner._try_forward_fused_decode_norm_quant = partial(
                    Qwen3NextGatedDeltaNet._try_forward_fused_decode_norm_quant, owner
                )
                owner._prepare_fused_gdn_target = partial(
                    Qwen3NextGatedDeltaNet._prepare_fused_gdn_target, owner
                )
                owner._output_project = partial(
                    Qwen3NextGatedDeltaNet._output_project, owner
                )
                handles = []
                patcher = None
                hooked_calls = []
                if hook_kind == "module":
                    handles.append(
                        norm.register_forward_hook(lambda *args: hooked_calls.append(1))
                    )
                elif hook_kind == "global":
                    handles.append(
                        torch.nn.modules.module.register_module_forward_hook(
                            lambda module, args, result: (
                                hooked_calls.append(1) if module is norm else None
                            )
                        )
                    )
                elif hook_kind == "instance":
                    original_forward = norm.forward

                    def replaced(*args, **kwargs):
                        hooked_calls.append(1)
                        return original_forward(*args, **kwargs) + 0.25

                    patcher = patch.object(norm, "forward", replaced)
                elif hook_kind == "class":
                    original_forward = RmsNormGated.forward

                    def replaced(instance, *args, **kwargs):
                        hooked_calls.append(1)
                        return original_forward(instance, *args, **kwargs) + 0.25

                    patcher = patch.object(RmsNormGated, "forward", replaced)
                # Explicit conv/FLA/norm composition is the reference for the
                # model wiring; it does not invoke either production forward.
                expected = norm(
                    recurrence().reshape(batch * steps, value_heads * dim), z
                ).clone()
                expected_state = state.clone()
                if hook_kind in ("instance", "class"):
                    expected += 0.25
                hooked_calls.clear()
                try:
                    if patcher is not None:
                        patcher.start()
                    state.copy_(initial)
                    actual = Qwen3NextGatedDeltaNet.forward(
                        owner, mixed, None, cache, inputs, meta
                    )
                    assert_close(
                        "composed output", expected.float(), actual.float(), 0.005
                    )
                    assert_close("composed cache", expected_state, state, 0.005)
                    if hook_kind is not None:
                        self.assertEqual(len(hooked_calls), 1)
                finally:
                    if patcher is not None:
                        patcher.stop()
                    for handle in handles:
                        handle.remove()

    @staticmethod
    def _build_sm120_adapter_and_base(
        num_k_heads: int = 4,
        num_v_heads: int = 8,
        head_dim: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ):
        from rtp_llm.models_py.model_desc.qwen3_next import (
            Qwen3NextGatedDeltaNetPrefill,
        )
        from rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_adapter import (
            Qwen4Sm120GdnPrefill,
        )
        from rtp_llm.ops import DataType, LinearAttentionConfig, ParallelismConfig
        from rtp_llm.utils.model_weight import W

        cfg = LinearAttentionConfig()
        cfg.linear_num_key_heads = num_k_heads
        cfg.linear_num_value_heads = num_v_heads
        cfg.linear_key_head_dim = head_dim
        cfg.linear_value_head_dim = head_dim
        cfg.linear_conv_kernel_dim = 4
        cfg.ssm_state_dtype = DataType.TYPE_BF16
        cfg.conv_state_dtype = DataType.TYPE_BF16

        par = ParallelismConfig()
        par.tp_size = 1
        par.tp_rank = 0

        qkv_size = head_dim * num_k_heads * 2 + head_dim * num_v_heads
        weights = {
            W.linear_attn_conv1d_w: torch.randn(
                qkv_size, 1, 4, dtype=dtype, device="cuda"
            )
            * 0.1,
            W.linear_attn_dt_b: torch.randn(num_v_heads, dtype=dtype, device="cuda")
            * 0.1,
            W.linear_attn_alog: torch.randn(
                num_v_heads, dtype=torch.float32, device="cuda"
            )
            * 0.2,
        }
        adapter = Qwen4Sm120GdnPrefill(cfg, par, weights).to("cuda")
        base = Qwen3NextGatedDeltaNetPrefill(cfg, par, weights).to("cuda")
        return adapter, base, qkv_size, num_k_heads, num_v_heads, head_dim

    def test_sm120_gdn_prefill_forwards_precomputed_qkv_and_cu_seqlens(self):
        from rtp_llm.models_py.model_desc.qwen3_next import (
            Qwen3NextGatedDeltaNetPrefill,
        )

        torch.manual_seed(404)
        adapter, base, qkv_size, kh, vh, dim = self._build_sm120_adapter_and_base()
        tokens = 8
        mixed_qkv = (
            torch.randn(tokens, qkv_size, device="cuda", dtype=torch.bfloat16) * 0.2
        )
        a = torch.randn(tokens, vh, device="cuda", dtype=torch.bfloat16) * 0.2
        b = torch.randn_like(a)
        cu_seqlens_host = torch.tensor([0, 5, 8], dtype=torch.int32)
        cu_seqlens_dev = cu_seqlens_host.to("cuda")
        attn_inputs = SimpleNamespace(
            input_lengths=torch.tensor([5, 3], dtype=torch.int32),
            input_lengths_host=None,
            prefix_lengths=torch.zeros(2, dtype=torch.int32),
            prefix_lengths_host=None,
            cu_seqlens=cu_seqlens_host,
            cu_seqlens_device=cu_seqlens_dev,
            kv_cache_kernel_block_id_device=None,
            prefix_lengths_device=None,
            context_parallel_info=None,
            is_cuda_graph=False,
            cache_store_inputs=None,
            cache_store_writer=None,
        )
        attn_meta = SimpleNamespace(
            get_prefill_conv1d_meta=lambda: None,
            get_aiter_gdn_prefill_metadata=lambda *_: None,
            is_cuda_graph=False,
            _cuda_gdn_prefill_cache={},
        )

        expected_default = base.forward(mixed_qkv, b, a, attn_inputs, None, attn_meta)
        actual_default = adapter.forward(mixed_qkv, b, a, attn_inputs, None, attn_meta)
        assert_close(
            "sm120 fallback default forward",
            expected_default.float(),
            actual_default.float(),
            0.005,
        )

        custom_cu = torch.tensor([0, 3, 8], device="cuda", dtype=torch.int32)
        expected_cu = base.forward(
            mixed_qkv, b, a, attn_inputs, None, attn_meta, cu_seqlens=custom_cu
        )
        actual_cu = adapter.forward(
            mixed_qkv, b, a, attn_inputs, None, attn_meta, cu_seqlens=custom_cu
        )
        assert_close(
            "sm120 fallback custom cu_seqlens forward",
            expected_cu.float(),
            actual_cu.float(),
            0.005,
        )

        q = torch.randn(1, tokens, kh, dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, tokens, kh, dim, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, tokens, vh, dim, device="cuda", dtype=torch.bfloat16)
        precomputed = (q, k, v)
        seen = {}
        orig_super_fla = Qwen3NextGatedDeltaNetPrefill._fla

        def capture_super_fla(
            inst,
            mqkv,
            bb,
            aa,
            kv_cache_tensor,
            seq_size_per_block,
            ai,
            am,
            precomputed_qkv=None,
            cu_seqlens=None,
        ):
            seen["precomputed_qkv"] = precomputed_qkv
            seen["cu_seqlens"] = cu_seqlens
            return orig_super_fla(
                inst,
                mqkv,
                bb,
                aa,
                kv_cache_tensor,
                seq_size_per_block,
                ai,
                am,
                precomputed_qkv=precomputed_qkv,
                cu_seqlens=cu_seqlens,
            )

        with patch.object(Qwen3NextGatedDeltaNetPrefill, "_fla", capture_super_fla):
            out = adapter._fla(
                mixed_qkv,
                b,
                a,
                None,
                1,
                attn_inputs,
                attn_meta,
                precomputed_qkv=precomputed,
                cu_seqlens=custom_cu,
            )
        self.assertIs(seen["precomputed_qkv"], precomputed)
        self.assertIs(seen["cu_seqlens"], custom_cu)
        self.assertEqual(out.shape, (tokens, vh, dim))

    def test_sm120_gdn_prefill_skips_fused_conv1d_when_dsl_eligible(self):
        import rtp_llm.models_py.modules.qwen4_exp.gdn_prefill_adapter as adapter_mod
        from rtp_llm.models_py.model_desc.qwen3_next import (
            Qwen3NextGatedDeltaNetPrefill,
        )

        torch.manual_seed(405)
        adapter, _, qkv_size, kh, vh, dim = self._build_sm120_adapter_and_base()
        tokens = 2048
        mixed_qkv = (
            torch.randn(tokens, qkv_size, device="cuda", dtype=torch.bfloat16) * 0.2
        )
        conv_out = torch.randn_like(mixed_qkv)
        a = torch.randn(tokens, vh, device="cuda", dtype=torch.bfloat16) * 0.2
        b = torch.randn_like(a)
        cu_seqlens_dev = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
        attn_inputs = SimpleNamespace(
            input_lengths=torch.tensor([tokens], dtype=torch.int32),
            input_lengths_host=None,
            prefix_lengths=torch.tensor([0], dtype=torch.int32),
            prefix_lengths_host=None,
            prefix_lengths_device=torch.tensor([0], device="cuda", dtype=torch.int32),
            kv_cache_kernel_block_id_device=torch.zeros(
                (1, 16), device="cuda", dtype=torch.int32
            ),
            cu_seqlens=None,
            cu_seqlens_device=cu_seqlens_dev,
            context_parallel_info=None,
            is_cuda_graph=False,
            cache_store_inputs=None,
            cache_store_writer=None,
        )
        attn_meta = SimpleNamespace(
            get_prefill_conv1d_meta=lambda: None,
            get_aiter_gdn_prefill_metadata=lambda *_: None,
            is_cuda_graph=False,
            _cuda_gdn_prefill_cache={},
        )
        kv_cache = SimpleNamespace(
            kv_cache_base=torch.zeros((2, 16), device="cuda", dtype=torch.bfloat16),
            seq_size_per_block=128,
        )

        prep_seen = {}
        conv_calls = []
        fake_qkv = (
            torch.zeros(tokens, kh, dim, device="cuda", dtype=torch.bfloat16),
            torch.zeros(tokens, kh, dim, device="cuda", dtype=torch.bfloat16),
            torch.zeros(tokens, vh, dim, device="cuda", dtype=torch.bfloat16),
            torch.ones(tokens, vh, device="cuda", dtype=torch.float32),
            torch.ones(tokens, vh, device="cuda", dtype=torch.float32),
        )
        expected_out = torch.randn(tokens, vh, dim, device="cuda", dtype=torch.bfloat16)

        def fake_prepare(mqkv, *args):
            prep_seen["mixed_qkv"] = mqkv
            return fake_qkv

        def fake_conv(mqkv, *args, **kwargs):
            conv_calls.append(mqkv)
            return conv_out

        fake_states = torch.zeros((2, 1), device="cuda", dtype=torch.bfloat16)
        fake_kernel = MagicMock()

        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
            patch.object(adapter_mod, "sm120_dsl_available", return_value=True),
            patch.object(
                Qwen3NextGatedDeltaNetPrefill, "_try_forward_fused_conv1d_qkv"
            ) as super_fused,
            patch.object(adapter, "_conv1d", side_effect=fake_conv),
            patch.object(adapter, "_get_ssm_states", return_value=fake_states),
            patch.object(adapter_mod, "load_initial_state_from_block_map") as load_mock,
            patch.object(adapter_mod, "store_page_checkpoints_kernel", fake_kernel),
            patch(
                "rtp_llm.models_py.triton_kernels.fla.gdn_prefill_prepare.is_supported",
                return_value=True,
            ),
            patch(
                "rtp_llm.models_py.triton_kernels.fla.gdn_prefill_prepare.prepare_sm120_prefill",
                side_effect=fake_prepare,
            ),
            patch.object(
                adapter_mod,
                "sm120_prefill_prepared",
                return_value=(expected_out.unsqueeze(0), None, None, None),
            ) as sm120_mock,
        ):
            actual = adapter.forward(mixed_qkv, b, a, attn_inputs, kv_cache, attn_meta)

        super_fused.assert_not_called()
        self.assertEqual(len(conv_calls), 1)
        self.assertIs(conv_calls[0], mixed_qkv)
        self.assertIs(prep_seen["mixed_qkv"], conv_out)
        load_mock.assert_called_once()
        sm120_mock.assert_called_once()
        self.assertTrue(torch.equal(actual, expected_out))

        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
            patch.object(adapter_mod, "sm120_dsl_available", return_value=True),
            patch.object(
                Qwen3NextGatedDeltaNetPrefill,
                "_try_forward_fused_conv1d_qkv",
                return_value=("q", "k", "v"),
            ) as super_fused_cu,
        ):
            res = adapter._try_forward_fused_conv1d_qkv(
                mixed_qkv,
                None,
                128,
                attn_inputs,
                cu_seqlens=cu_seqlens_dev,
            )
        super_fused_cu.assert_called_once()
        self.assertEqual(res, ("q", "k", "v"))


if __name__ == "__main__":
    unittest.main()
