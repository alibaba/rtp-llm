import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from rtp_llm.config.mega_moe import MegaMoeExecutionPolicy
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.model_desc.generic_moe import GenericMoeLayer, GenericMoeModel
from rtp_llm.models_py.model_desc.generic_moe_mtp import GenericMoeMTPModel
from rtp_llm.models_py.model_desc.glm5 import (
    DecodeLayerOutput,
    Glm5ModelBase,
    Glm5MoeDecoderLayer,
    Glm5MoeLayer,
    Glm5MoeModel,
)
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import AttnImplFactory, MlaAttention
from rtp_llm.models_py.modules.factory.attention import attn_factory
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm53_prefill_workspace import (
    Glm53PrefillWorkspace,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import FusedMoe
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe import (
    MegaMoeExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.fp8_fp4_router import (
    MegaMoeRouter,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
    CudaFp8GEMMLinear,
)
from rtp_llm.models_py.modules.hybrid.glm5_cmp import Glm5Cmp, should_enable_glm5_cmp
from rtp_llm.ops import (
    ActivationType,
    HWKernelConfig,
    KvCacheDataType,
    ParallelismConfig,
    RoleType,
)
from rtp_llm.utils.model_weight import W


def fp8_attention_projections():
    def linear():
        return SimpleNamespace(
            weight=torch.empty(2, 2, dtype=torch.float8_e4m3fn),
            weight_scales=torch.ones(1, 1),
        )

    return SimpleNamespace(
        has_indexer=True,
        fused_qkv_a_proj=linear(),
        q_b_proj=linear(),
        o_proj=linear(),
        indexer=SimpleNamespace(wk=linear(), wq_b=linear(), bf16_indexer_key=None),
    )


class RecordingLayer(nn.Module):
    def __init__(self, has_indexer, step):
        super().__init__()
        self.self_attn = MlaAttention.__new__(MlaAttention)
        nn.Module.__init__(self.self_attn)
        self.self_attn.has_indexer = has_indexer
        self.step = step
        self.calls = []

    def forward(self, hidden, residual, fmha, **kwargs):
        self.calls.append(kwargs)
        return DecodeLayerOutput(
            hidden + self.step,
            residual + self.step,
            torch.full((hidden.shape[0], 2), self.step, dtype=torch.int32),
        )


class Glm5FmhaDispatchTest(unittest.TestCase):
    def test_loop_clone_keeps_independent_cmp_without_mutating_pass1(self):
        layer = Glm5MoeDecoderLayer.__new__(Glm5MoeDecoderLayer)
        nn.Module.__init__(layer)
        layer.layer_idx = 26
        layer.self_attn = nn.Module()
        layer.self_attn.layer_idx = 26
        layer.self_attn.indexer = nn.Identity()
        layer.self_attn.has_indexer = True
        coordinator = object()
        factory = Mock(return_value=coordinator)
        layer.cmp = SimpleNamespace(clone_for_layer_repeat=factory)
        original_indexer = layer.self_attn.indexer
        clone = layer.clone_for_layer_repeat(54)
        self.assertIs(clone.cmp, coordinator)
        factory.assert_called_once_with(54, clone.self_attn)
        self.assertEqual(clone.self_attn.layer_idx, 54)
        self.assertFalse(clone.self_attn.has_indexer)
        self.assertIsNone(clone.self_attn.indexer)
        self.assertIs(layer.self_attn.indexer, original_indexer)
        self.assertTrue(layer.self_attn.has_indexer)
        self.assertEqual(layer.self_attn.layer_idx, 26)

    def test_source_indexer_semantics_reach_target_and_nextn_attention(self):
        # Both target and NextN construct this attention class. Stop at the
        # Indexer constructor so the CPU test observes its actual arguments.
        for source in (None, False, True):
            for layer_idx in (3, 78):
                with self.subTest(source=source, layer_idx=layer_idx):
                    attn = SimpleNamespace(
                        head_num=64,
                        nope_head_dim=128,
                        rope_head_dim=64,
                        kv_lora_rank=512,
                        v_head_dim=128,
                        q_lora_rank=1536,
                        kernel_tokens_per_block=64,
                        is_sparse=True,
                    )
                    if source is not None:
                        attn.glm54_indexer_source_semantics = source
                    parallel = SimpleNamespace(get_attn_tp_size=lambda: 1)
                    with patch(
                        "rtp_llm.models_py.modules.hybrid.mla_attention.Indexer",
                        side_effect=LookupError("indexer constructor reached"),
                    ) as indexer:
                        with self.assertRaisesRegex(LookupError, "constructor reached"):
                            MlaAttention(
                                attn,
                                parallel,
                                {},
                                layer_idx,
                                1e-5,
                                None,
                                global_weights={},
                                stable_topk=True,
                            )
                    self.assertEqual(
                        indexer.call_args.args[4], 1e-6 if source else 1e-5
                    )
                    self.assertEqual(
                        indexer.call_args.kwargs["scale_fmt"],
                        "ue8m0" if source else "none",
                    )
                    self.assertTrue(indexer.call_args.kwargs["stable_topk"])

    def test_cmp_requires_fp8_kv_cache_before_loading_operators(self):
        for cache_type, torch_dtype, cache_width, enabled in (
            (KvCacheDataType.BASE, torch.bfloat16, 576, False),
            (KvCacheDataType.FP8, torch.uint8, 656, True),
        ):
            for reuse_topk in (False, True):
                with self.subTest(cache_type=cache_type, reuse_topk=reuse_topk):
                    cmp = Glm5Cmp(
                        layer_idx=0,
                        config=SimpleNamespace(
                            model_type="glm_5",
                            moe_layer_index=[0],
                            attn_config=SimpleNamespace(
                                use_mla=True,
                                kernel_tokens_per_block=64,
                                kv_cache_dtype=cache_type,
                            ),
                        ),
                        parallelism_config=SimpleNamespace(
                            tp_size=1, get_attn_tp_size=lambda: 1
                        ),
                        self_attn=fp8_attention_projections(),
                        input_layernorm=None,
                        mlp=None,
                        post_attention_layernorm=None,
                    )
                    cache = SimpleNamespace(
                        kv_cache_base=torch.empty(2, 64, cache_width, dtype=torch_dtype)
                    )
                    fmha = SimpleNamespace(
                        weights=object(),
                        fmha_params=SimpleNamespace(
                            expanded_seq_lens=torch.ones(2, dtype=torch.int32)
                        ),
                        attn_inputs=SimpleNamespace(
                            is_prefill=False,
                            kv_cache_kernel_block_id_device=torch.zeros(
                                2, 1, dtype=torch.int32
                            ),
                        ),
                    )
                    with (
                        patch(
                            "rtp_llm.models_py.modules.hybrid.glm5_cmp._load_ops"
                        ) as load_ops,
                        patch.object(cmp, "_initialize_for_cmp") as initialize,
                    ):
                        selected = should_enable_glm5_cmp(
                            [SimpleNamespace(cmp=cmp)],
                            1,
                            torch.empty(2, 6144, dtype=torch.bfloat16),
                            fmha,
                            SimpleNamespace(get_layer_cache=lambda *_: cache),
                            force_reuse_topk_indices=reuse_topk,
                        )
                    self.assertEqual(selected, enabled)
                    if enabled:
                        self.assertIsNone(cmp._disabled_reason)
                        load_ops.assert_called_once()
                        initialize.assert_called_once_with(load_ops.return_value)
                    else:
                        self.assertIn("FP8 KV cache", cmp._disabled_reason)
                        load_ops.assert_not_called()
                        initialize.assert_not_called()

    def make_capture_model(self, layer_ids):
        class FinalNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, hidden, residual):
                self.calls += 1
                return (hidden + residual) / 2, residual

        config = ModelConfig()
        config.num_layers = 2
        config.vocab_size = 8
        config.hidden_size = 4
        config.layernorm_eps = 1e-6
        config.hidden_state_capture_layer_ids = layer_ids
        embedding = nn.Embedding(8, 4)
        with torch.no_grad():
            embedding.weight.copy_(torch.arange(32).reshape(8, 4))
        package = "rtp_llm.models_py.model_desc.glm5."
        with (
            patch(package + "Embedding", return_value=embedding),
            patch(package + "RMSResNorm", return_value=FinalNorm()),
            patch(
                package + "Glm5MoeDecoderLayer",
                side_effect=lambda *args, **kwargs: RecordingLayer(True, args[4] + 1),
            ),
        ):
            weights = Mock(weights=[{}, {}], global_weights={})
            return Glm5MoeModel(config, ParallelismConfig(), weights, None, 4)

    def test_capture_capability_initialized_by_constructor(self):
        for layer_ids in ([], [1, 0]):
            with self.subTest(layer_ids=layer_ids):
                self.assertTrue(
                    self.make_capture_model(layer_ids).supports_hidden_state_capture
                )

    def test_capture_preserves_layer_order_final_norm_and_cp_mtp_hidden(self):
        model = self.make_capture_model([1, 0])
        model._cp_mtp_handoff_enabled = True
        fmha = {"default": object(), "indexer_kv": object()}
        first_output = None
        for step, token_ids in enumerate(([0, 1], [2])):
            progress = []
            inputs = SimpleNamespace(
                input_ids=torch.tensor(token_ids),
                capture_hidden_states=True,
                prefill_layer_progress=progress.append,
            )
            embedded = model.embed_tokens(inputs.input_ids)
            final = (embedded + 6) / 2
            with patch(
                "rtp_llm.models_py.model_desc.glm5.should_enable_glm5_cmp",
                return_value=False,
            ):
                output = model(inputs, fmha).hidden_states
            self.assertEqual(progress, [-1, 0, 1])
            expected = torch.cat([embedded + 6, embedded + 2, final], dim=-1)
            torch.testing.assert_close(output, expected)
            self.assertEqual(model.norm.calls, step + 1)
            torch.testing.assert_close(
                model.get_mtp_target_hidden_states(len(token_ids)), final
            )
            if first_output is None:
                first_output = output
                first_expected = expected.clone()
        torch.testing.assert_close(first_output, first_expected)

    def test_capture_disabled_or_unconfigured_returns_only_final_hidden(self):
        for layer_ids, requested in (([1, 0], False), ([], True)):
            with self.subTest(layer_ids=layer_ids, requested=requested):
                model = self.make_capture_model(layer_ids)
                inputs = SimpleNamespace(
                    input_ids=torch.tensor([0, 1]),
                    capture_hidden_states=requested,
                    prefill_layer_progress=None,
                )
                with patch(
                    "rtp_llm.models_py.model_desc.glm5.should_enable_glm5_cmp",
                    return_value=False,
                ):
                    output = model(
                        inputs, {"default": object(), "indexer_kv": object()}
                    ).hidden_states
                expected = (model.embed_tokens(inputs.input_ids) + 6) / 2
                torch.testing.assert_close(output, expected)
                self.assertEqual(model.norm.calls, 1)

    def test_dense_layer_honors_explicit_fusion_config(self):
        class Attention(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

        config = SimpleNamespace(
            hidden_size=512,
            quant_config=None,
            attn_config=SimpleNamespace(use_mla=False),
            getAttentionConfigs=lambda _: None,
            layernorm_eps=1e-6,
            moe_layer_index=[],
            activation_type=ActivationType.Swiglu,
        )
        projection = CudaFp8GEMMLinear.__new__(CudaFp8GEMMLinear)
        nn.Module.__init__(projection)
        projection.K = 512
        projection.scale_ue8m0 = True
        weights = {W.pre_ln_gamma: torch.ones(4), W.post_ln_gamma: torch.ones(4)}
        factory = "rtp_llm.models_py.modules.hybrid.dense_mlp.LinearFactory."
        for enabled, hidden_size in ((False, 512), (True, 512), (True, 384)):
            config.hidden_size = hidden_size
            with self.subTest(enabled=enabled, hidden_size=hidden_size):
                hw = HWKernelConfig()
                hw.enable_fuse_kernels = enabled
                hw.enable_glm5_cmp = False
                with (
                    patch(
                        "rtp_llm.models_py.model_desc.glm5.CausalAttention", Attention
                    ),
                    patch(
                        "rtp_llm.models_py.modules.hybrid.dense_mlp.CudaFp8GEMMLinear",
                        CudaFp8GEMMLinear,
                    ),
                    patch(factory + "create_merged_linear", return_value=projection),
                    patch(
                        factory + "create_linear_from_weights", return_value=projection
                    ),
                ):
                    layer = Glm5MoeDecoderLayer(
                        config,
                        ParallelismConfig(),
                        weights,
                        {},
                        layer_idx=0,
                        moe_config=None,
                        hw_kernel_config=hw,
                    )
                self.assertEqual(layer.mlp._fuse_silu_quant, enabled)
                self.assertEqual(
                    layer._fuse_post_norm_quant, enabled and hidden_size % 512 == 0
                )

    def test_decoder_attention_preserves_quantized_input_and_topk(self):
        class FakeMla(nn.Module):
            def forward(self, **kwargs):
                return attention(**kwargs), topk

        class FakeCausal(nn.Module):
            def forward(self, **kwargs):
                return attention(**kwargs)

        hidden = torch.ones(2, 4)
        residual = torch.zeros_like(hidden)
        normalized = torch.full_like(hidden, 2)
        normalized_residual = torch.full_like(hidden, 3)
        fp8, scale = object(), object()
        topk = torch.tensor([[1], [2]])
        prev_topk = torch.tensor([[3], [4]])
        fmha, kv = object(), object()

        for fused in (False, True):
            for mla in (False, True):
                with self.subTest(fused=fused, mla=mla):
                    attention = Mock(return_value=hidden)
                    layer = Glm5MoeDecoderLayer.__new__(Glm5MoeDecoderLayer)
                    nn.Module.__init__(layer)
                    layer.self_attn = FakeMla() if mla else FakeCausal()
                    layer._fuse_input_norm_quant = fused
                    layer._fuse_input_scale_ue8m0 = False
                    layer.input_layernorm = Mock(
                        weight=SimpleNamespace(data=torch.ones(4)),
                        variance_epsilon=1e-6,
                        return_value=(normalized, normalized_residual),
                    )
                    layer._fwd_mlp_or_moe = Mock(side_effect=lambda x, r: (x, r))
                    with (
                        patch(
                            "rtp_llm.models_py.model_desc.glm5.MlaAttention", FakeMla
                        ),
                        patch(
                            "rtp_llm.models_py.model_desc.glm5.fused_add_rmsnorm_fp8_quant_with_bf16_output",
                            return_value=(normalized, fp8, scale),
                        ),
                    ):
                        out = layer(
                            hidden,
                            residual,
                            fmha,
                            kv,
                            prev_topk,
                            force_reuse_topk_indices=True,
                        )
                    kwargs = attention.call_args.kwargs
                    self.assertIs(kwargs["hidden_states"], normalized)
                    self.assertIs(kwargs["fmha_impl"], fmha)
                    self.assertIs(kwargs["kv_cache"], kv)
                    if fused:
                        self.assertIs(kwargs["x_fp8"], fp8)
                        self.assertIs(kwargs["x_scale"], scale)
                    else:
                        self.assertNotIn("x_fp8", kwargs)
                        self.assertNotIn("x_scale", kwargs)
                    if mla:
                        self.assertIs(kwargs["prev_topk_indices"], prev_topk)
                        self.assertTrue(kwargs["force_reuse_topk_indices"])
                        self.assertTrue(kwargs["return_topk"])
                    else:
                        self.assertNotIn("prev_topk_indices", kwargs)
                    self.assertIs(out.topk_indices, topk if mla else None)
                    self.assertIs(
                        out.residual, residual if fused else normalized_residual
                    )

    def test_loop_router_precision_covers_generic_mega_and_mtp(self):
        from rtp_llm.models_py.modules.factory.linear.glm54_router_linear import (
            Glm54RouterLinear,
        )

        for layer_cls, model_type in (
            (GenericMoeLayer, "glm_5"),
            (Glm5MoeLayer, "glm_5"),
            (Glm5MoeLayer, "glm_5_mtp"),
        ):
            for loop in (False, True):
                with self.subTest(layer=layer_cls, model=model_type, loop=loop):
                    config = SimpleNamespace(
                        model_type=model_type,
                        _glm_loop_checkpoint=loop,
                        hidden_size=2,
                        inter_size=4,
                        expert_num=2,
                        eplb_config=SimpleNamespace(phy_exp_num=lambda n: n),
                        moe_k=1,
                        quant_config=None,
                        moe_style=0,
                    )
                    parallel = SimpleNamespace(
                        role_type=RoleType.PREFILL,
                        prefill_cp_config=SimpleNamespace(is_enabled=lambda: True),
                        get_attn_tp_size=lambda: 1,
                        get_ffn_tp_size=lambda: 1,
                        ep_size=1,
                    )
                    gate = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
                    gate.weight.data.copy_(torch.tensor([[1, 0.002], [1, 0.003]]))
                    backend = Mock(includes_shared_expert=False)
                    with (
                        patch("rtp_llm.models_py.model_desc.generic_moe.SelectTopk"),
                        patch(
                            "rtp_llm.models_py.model_desc.generic_moe.LinearFactory.create_linear_from_weights",
                            return_value=gate,
                        ),
                        patch.object(
                            layer_cls, "_create_fused_moe", return_value=backend
                        ),
                    ):
                        layer = layer_cls(
                            config,
                            parallel,
                            {},
                            SimpleNamespace(
                                fake_balance_expert=False, moe_strategy="auto"
                            ),
                        )
                    self.assertEqual(isinstance(layer.gate, Glm54RouterLinear), loop)
                    inputs = torch.ones((1, 2), dtype=torch.bfloat16)
                    logits = layer._gate_logits(inputs)
                    if loop:
                        self.assertGreater(logits[0, 1], logits[0, 0])
                        self.assertEqual(logits.dtype, torch.float32)
                    else:
                        self.assertEqual(logits[0, 1], logits[0, 0])

    def test_factory_fallback_respects_shared_expert_ownership(self):
        for gated in (False, True):
            with self.subTest(gated=gated):
                quant = object()
                config = SimpleNamespace(
                    model_type="glm_5",
                    hidden_size=4,
                    inter_size=8,
                    expert_num=8,
                    eplb_config=SimpleNamespace(phy_exp_num=lambda n: n),
                    moe_k=2,
                    quant_config=quant,
                    moe_style=2,
                    activation_type="silu",
                )
                parallel = SimpleNamespace(
                    role_type=RoleType.DECODE,
                    get_attn_tp_size=lambda: 1,
                    get_ffn_tp_size=lambda: 1,
                    ep_size=2,
                )
                weights = {W.shared_expert_gate: torch.ones(4, 1)} if gated else {}
                adapter = SimpleNamespace(has_shared_expert_gate=False)
                backend = Mock(
                    includes_shared_expert=not gated,
                    expert_num=8,
                    topk_ids_dtype=torch.int64,
                )

                # The main factory consumes shared weights only for fused strategies.
                def create(selected, layer_weights):
                    self.assertEqual(selected.has_shared_expert_gate, gated)
                    return backend

                package = "rtp_llm.models_py.model_desc.generic_moe."
                with (
                    patch(
                        package + "LinearFactory.create_linear_from_weights"
                    ) as linear,
                    patch(package + "SelectTopk"),
                    patch(package + "MoEConfigAdapter", return_value=adapter),
                    patch(package + "FusedMoeFactory") as factory,
                    patch(package + "DenseMLP") as shared,
                ):
                    factory.return_value.create_fused_moe.side_effect = create
                    layer = Glm5MoeLayer(
                        config,
                        parallel,
                        weights,
                        SimpleNamespace(fake_balance_expert=False, moe_strategy="auto"),
                    )
                    self.assertEqual(layer.fused_moe.includes_shared_expert, not gated)
                    self.assertEqual(layer.add_shared_expert, gated)
                    self.assertEqual(layer.shared_expert is None, not gated)
                    self.assertEqual(shared.call_count, int(gated))
                    if gated:
                        self.assertIs(linear.call_args.kwargs["quant_config"], quant)
                        self.assertIsNone(linear.call_args.kwargs["hw_kernel_config"])

    def test_mtp_indexer_sharing_is_selected_by_model_capability(self):
        from rtp_llm.models_py.model_desc.generic_moe_mtp import (
            _mtp_indexer_share_active,
        )

        model = SimpleNamespace(
            model_type="glm_5_mtp", attn_config=SimpleNamespace(is_sparse=True)
        )
        parallel = SimpleNamespace(
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: False)
        )
        self.assertTrue(_mtp_indexer_share_active(model, parallel, 1, 512))
        model._glm_loop_checkpoint = True
        self.assertFalse(_mtp_indexer_share_active(model, parallel, 1, 512))
        model._glm_loop_index_share_for_mtp_iteration = True
        self.assertTrue(_mtp_indexer_share_active(model, parallel, 1, 512))
        self.assertFalse(_mtp_indexer_share_active(model, parallel, 2, 512))
        self.assertFalse(_mtp_indexer_share_active(model, parallel, 1, 0))
        parallel.prefill_cp_config.is_enabled = lambda: True
        self.assertFalse(_mtp_indexer_share_active(model, parallel, 1, 512))
        parallel.prefill_cp_config.is_enabled = lambda: False
        model.attn_config.is_sparse = False
        self.assertFalse(_mtp_indexer_share_active(model, parallel, 1, 512))
        model.attn_config.is_sparse = True
        model.model_type = "deepseek-v3-mtp"
        self.assertFalse(_mtp_indexer_share_active(model, parallel, 1, 512))

    def make_moe_layer(self, *, fused_shared=False, cp_prefill=False, ffn_tp_size=1):
        config = SimpleNamespace(
            model_type="glm_5",
            swiglu_limit=0.0,
            hidden_size=4,
            inter_size=8,
            expert_num=256,
            moe_k=8,
            moe_style=2,
            quant_config=None,
            activation_type="silu",
            moe_n_group=1,
            moe_topk_group=1,
            has_moe_norm=True,
            routed_scaling_factor=2.5,
            eplb_config=SimpleNamespace(phy_exp_num=lambda n: n),
        )
        parallel = SimpleNamespace(
            role_type=RoleType.PREFILL if cp_prefill else RoleType.DECODE,
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp_prefill),
            get_attn_tp_size=lambda: 1,
            get_ffn_tp_size=lambda: ffn_tp_size,
            ep_size=2,
        )
        executor = MegaMoeExecutor.__new__(MegaMoeExecutor)
        nn.Module.__init__(executor)
        executor.cfg = SimpleNamespace(mega_moe_policy=MegaMoeExecutionPolicy())
        executor._is_decode_role = not cp_prefill
        executor._mega_buf = SimpleNamespace(num_max_tokens_per_rank=8)
        executor.forward = Mock(return_value=torch.full((3, 4), 2.0))
        executor.forward_prepacked = Mock(return_value=torch.full((3, 4), 2.0))
        executor.includes_shared_expert = fused_shared
        backend = FusedMoe(
            MegaMoeRouter(SimpleNamespace(tp_size=1), FusedMoEQuantConfig()),
            executor,
            256,
            "mega_moe",
        )
        package = "rtp_llm.models_py.model_desc.generic_moe."
        with (
            patch(
                package + "LinearFactory.create_linear_from_weights",
                return_value=Mock(),
            ),
            patch(package + "SelectTopk"),
            patch(package + "GroupTopK", return_value=Mock()),
            patch(
                package + "DenseMLP", return_value=Mock(return_value=torch.ones(3, 4))
            ),
            patch(
                "rtp_llm.models_py.model_desc.glm5.FusedMoeFactory.create_fused_moe",
                return_value=backend,
            ),
            patch(
                "rtp_llm.models_py.model_desc.glm5.MoEConfigAdapter",
                return_value=SimpleNamespace(),
            ),
        ):
            layer = Glm5MoeLayer(
                config,
                parallel,
                {W.e_score_correction_b: torch.zeros(256)},
                SimpleNamespace(fake_balance_expert=False, moe_strategy="mega_moe"),
                layer_idx=7,
            )
        self.assertIsInstance(layer, GenericMoeLayer)
        return layer

    def test_common_routing_preserves_fixed_gate_rows_and_fp32_scores(self):
        layer = self.make_moe_layer(cp_prefill=True)
        hidden = torch.ones(3, 4)
        logits = torch.ones(3, 256, dtype=torch.bfloat16)
        with patch(
            "rtp_llm.models_py.model_desc.glm5.fixed_m_linear", return_value=logits
        ) as linear:
            ids, weights = layer._route(hidden)
        linear.assert_called_once_with(layer.gate, hidden, 8192, fuse_pad=True)
        self.assertEqual(ids.dtype, torch.int64)
        self.assertEqual(weights.dtype, torch.float32)
        topk_args = layer.group_topk.call_args.kwargs
        self.assertEqual(topk_args["scores"].dtype, torch.float32)
        self.assertEqual(topk_args["routed_scaling_factor"], 2.5)
        with patch(
            "rtp_llm.models_py.model_desc.glm5.fixed_m_linear",
            side_effect=AssertionError("empty gate must not pad"),
        ):
            layer.gate.return_value = torch.empty(0, 256, dtype=torch.bfloat16)
            self.assertEqual(layer._gate_logits(hidden[:0]).shape, (0, 256))

    def test_common_shared_merge_preserves_legacy_shared_expert_signature(self):
        class LegacySharedExpert(nn.Module):
            def forward(self, hidden_states, skip_allreduce=False):
                self.skip_allreduce = skip_allreduce
                return torch.ones_like(hidden_states)

        for quant, scale in (
            (None, None),
            (torch.ones(3, 4), None),
            (None, torch.ones(3, 1)),
        ):
            with self.subTest(quant=quant is not None, scale=scale is not None):
                layer = self.make_moe_layer(ffn_tp_size=2)
                layer.shared_expert = LegacySharedExpert()
                with patch(
                    "rtp_llm.models_py.model_desc.generic_moe.all_reduce",
                    side_effect=lambda x, group: x * 3,
                ):
                    result = layer._add_shared_expert(
                        torch.zeros(3, 4), torch.full((3, 4), 2.0), quant, scale
                    )
                torch.testing.assert_close(result, torch.full((3, 4), 5.0))
                self.assertTrue(layer.shared_expert.skip_allreduce)

    def test_common_shared_merge_forwards_quant_inputs_and_reduces_only_shared(self):
        layer = self.make_moe_layer(ffn_tp_size=2)
        layer.gate.return_value = torch.zeros(3, 256, dtype=torch.bfloat16)
        hidden = torch.zeros(3, 4)
        quant = torch.ones(3, 4)
        scale = torch.ones(3, 1)
        with patch(
            "rtp_llm.models_py.model_desc.generic_moe.all_reduce",
            side_effect=lambda x, group: x * 3,
        ) as reduce:
            result = layer(hidden, x_fp8=quant, x_scale=scale)
        torch.testing.assert_close(result, torch.full((3, 4), 5.0))
        reduce.assert_called_once()
        torch.testing.assert_close(reduce.call_args.args[0], torch.ones(3, 4))
        self.assertIs(layer.shared_expert.call_args.kwargs["x_fp8"], quant)
        self.assertIs(layer.shared_expert.call_args.kwargs["x_scale"], scale)
        self.assertTrue(layer.shared_expert.call_args.kwargs["skip_allreduce"])

    def test_fused_shared_prepack_has_no_placeholder_or_double_execution(self):
        layer = self.make_moe_layer(fused_shared=True)
        self.assertIsNone(layer.shared_expert)
        cmp = Glm5Cmp.__new__(Glm5Cmp)
        cmp.config, cmp.mlp = layer.config, layer
        cmp._is_moe_layer, cmp._router_weight = True, torch.ones(256, 4)
        self.assertIsNone(cmp._static_moe_prepack_disabled_reason())
        result = layer.forward_prepacked(
            torch.zeros(3, 4), torch.zeros(3, 8), torch.ones(3, 8)
        )
        torch.testing.assert_close(result, torch.full((3, 4), 2.0))
        layer.fused_moe.fused_experts.forward_prepacked.assert_called_once()
        layer.fused_moe.fused_experts.forward.assert_not_called()

    def test_graph_clone_preserves_common_routing_and_collective_state(self):
        layer = self.make_moe_layer(ffn_tp_size=2)
        backend = self.make_moe_layer().fused_moe
        with patch.object(
            layer.fused_moe, "clone_for_cuda_graph", return_value=backend
        ) as clone_backend:
            clone = layer.clone_for_cuda_graph(share_mega_buf=True)
        clone_backend.assert_called_once_with(share_mega_buf=True)
        self.assertIs(clone.fused_moe, backend)
        self.assertIsNot(clone.fused_moe, layer.fused_moe)
        self.assertIs(clone.group_topk, layer.group_topk)
        self.assertEqual(clone.layer_idx, 7)
        self.assertTrue(clone.use_ep_shared_allreduce)
        self.assertFalse(clone.use_unified_tp_allreduce)

    def test_layered_glm5_keeps_both_routes_sparse_for_short_non_cp_prefill(self):
        model = Glm5MoeModel.__new__(Glm5MoeModel)
        nn.Module.__init__(model)
        model._layered_prefill_cache = object()
        model.config = object()
        model.parallelism_config = SimpleNamespace(
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: False)
        )
        model.weight, model.fmha_config, model.py_hw_kernel_config = (
            object(),
            None,
            None,
        )
        routes = {
            tag: SimpleNamespace(is_prefill=True) for tag in ("default", "indexer_kv")
        }
        with patch.object(
            AttnImplFactory, "get_fmha_impl", side_effect=lambda **kw: kw
        ):
            implementations = model.prepare_fmha_impl(
                SimpleNamespace(attention_inputs=routes)
            )
        for tag, implementation in implementations.items():
            self.assertIs(implementation["attn_inputs"], routes[tag])
            self.assertTrue(implementation["force_sparse_prefill"])

        class Candidate:
            @staticmethod
            def support(config, inputs):
                return True

            @staticmethod
            def support_parallelism_config(config):
                return True

            def __init__(self, *_args, **_kwargs):
                pass

        class Dense(Candidate):
            is_sparse = staticmethod(lambda: False)

        class Sparse(Candidate):
            is_sparse = staticmethod(lambda: True)

        short_inputs = SimpleNamespace(
            is_prefill=True, cu_kv_seqlens_device=torch.tensor([0, 4])
        )
        config = SimpleNamespace(is_sparse=True, indexer_topk=8)
        weight = SimpleNamespace(weights=[], get_global_weight_or_none=lambda _: None)
        with patch.object(attn_factory, "PREFILL_MLA_IMPS", [Dense, Sparse]):
            self.assertIsInstance(
                attn_factory.get_mla_impl(
                    config,
                    weight,
                    short_inputs,
                    parallelism_config=model.parallelism_config,
                ),
                Dense,
            )
            self.assertIsInstance(
                attn_factory.get_mla_impl(
                    config,
                    weight,
                    short_inputs,
                    parallelism_config=model.parallelism_config,
                    force_sparse_prefill=True,
                ),
                Sparse,
            )

    def test_pinned_decode_context_keeps_main_eager_attention_selection(self):
        model = Glm5MoeModel.__new__(Glm5MoeModel)
        nn.Module.__init__(model)
        working = SimpleNamespace(
            backing=[torch.empty((2, 4, 1))], hbm_tokens=16, device=torch.device("cpu")
        )
        model._pinned_mla_state = (None, {0: (working, 0)})
        indexer = SimpleNamespace(is_prefill=True)
        primary = SimpleNamespace(
            is_prefill=True,
            is_target_verify=False,
            is_draft_extend=False,
            kv_cache_kernel_block_id=torch.tensor([[1, 2, 5]], dtype=torch.int32),
            prefix_lengths=torch.tensor([0]),
            input_lengths=torch.tensor([4]),
        )
        model_inputs = SimpleNamespace(
            attention_inputs={"default": primary, "indexer_kv": indexer}
        )
        with patch.object(GenericMoeModel, "prepare_fmha_impl", return_value="dense"):
            self.assertEqual(model.prepare_fmha_impl(model_inputs), "dense")
        with self.assertRaisesRegex(RuntimeError, "requires eager execution"):
            model.prepare_fmha_impl(model_inputs, is_cuda_graph=True)

        model.config = model.parallelism_config = model.weight = object()
        model.fmha_config = model.py_hw_kernel_config = None
        primary.input_lengths[0] = 12
        writer = object()
        with patch.object(
            AttnImplFactory,
            "get_fmha_impl",
            side_effect=lambda **kwargs: SimpleNamespace(
                write_cache_store_impl=writer, **kwargs
            ),
        ):
            routes = model.prepare_fmha_impl(model_inputs)
        default = routes["default"]
        self.assertFalse(default.force_sparse_prefill)
        self.assertIs(default.pinned_mla_context.writer, writer)
        self.assertIsNone(default.write_cache_store_impl)
        # Compact page 0 is reserved for invalid entries.
        self.assertEqual(
            default.attn_inputs.kv_cache_kernel_block_id.tolist(), [[1, 2, 3]]
        )
        self.assertEqual(primary.kv_cache_kernel_block_id.tolist(), [[1, 2, 5]])
        self.assertIs(routes["indexer_kv"].attn_inputs, indexer)

    def test_loop_draft_eager_and_graph_ignore_only_target_swa_tag(self):
        model = GenericMoeMTPModel.__new__(GenericMoeMTPModel)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(
            _glm_loop_checkpoint=True,
            is_mtp=True,
            attn_config=SimpleNamespace(use_mla=True, is_sparse=True),
        )
        model.kv_cache = None
        model.parallelism_config = object()
        model.weight, model.fmha_config, model.py_hw_kernel_config = (
            object(),
            None,
            None,
        )
        for graph in (False, True):
            for prefill in (False, True):
                routes = {
                    tag: SimpleNamespace(is_prefill=prefill)
                    for tag in ("default", "indexer_kv", "loop_swa_kv")
                }
                with patch.object(
                    AttnImplFactory, "get_fmha_impl", side_effect=lambda **kw: kw
                ):
                    result = model.prepare_fmha_impl(
                        SimpleNamespace(attention_inputs=routes), graph, "legacy"
                    )
                self.assertEqual(set(result), {"default", "indexer_kv"})
                self.assertEqual(set(routes), {"default", "indexer_kv", "loop_swa_kv"})
                for tag in result:
                    self.assertIs(result[tag]["attn_inputs"], routes[tag])
                    self.assertEqual(result[tag]["is_cuda_graph"], graph)
                    self.assertEqual(result[tag]["cuda_graph_selection_mode"], "legacy")
                    self.assertEqual(result[tag]["force_sparse_prefill"], prefill)
        for tags in (("default", "loop_swa_kv"), ("default", "indexer_kv", "unknown")):
            with self.assertRaisesRegex(RuntimeError, "requires exactly"):
                model.prepare_fmha_impl(
                    SimpleNamespace(attention_inputs={tag: object() for tag in tags}),
                    True,
                )

    def test_specialized_models_delegate_main_fmha_with_valid_super_dispatch(self):
        sentinel = object()
        for model_type in (Glm5MoeModel, GenericMoeMTPModel):
            with self.subTest(model=model_type.__name__):
                self.assertTrue(issubclass(model_type, GenericMoeModel))
                model = model_type.__new__(model_type)
                nn.Module.__init__(model)
                model.config = SimpleNamespace(
                    attn_config=SimpleNamespace(use_mla=False, is_sparse=False)
                )
                inputs = SimpleNamespace()
                with patch.object(
                    GptModelBase, "prepare_fmha_impl", return_value=sentinel
                ) as prepare:
                    self.assertIs(
                        model.prepare_fmha_impl(inputs, True, "legacy"), sentinel
                    )
                    prepare.assert_called_once_with(inputs, True, "legacy")

    def test_shared_loop_routes_only_owned_groups_and_carries_topk(self):
        for model_type in (Glm5MoeModel, GenericMoeMTPModel):
            with self.subTest(model=model_type.__name__):
                model = model_type.__new__(model_type)
                nn.Module.__init__(model)
                model.layers = nn.ModuleList(
                    [RecordingLayer(True, 1), RecordingLayer(False, 2)]
                )
                model.layer_num = 2
                model.kv_cache = SimpleNamespace(
                    get_layer_cache_groups=lambda idx: [
                        SimpleNamespace(tag=tag)
                        for tag in (
                            ("default", "indexer_kv") if idx == 0 else ("default",)
                        )
                    ]
                )
                hidden = torch.zeros(3, 4)
                with patch(
                    "rtp_llm.models_py.model_desc.glm5.should_enable_glm5_cmp",
                    return_value=False,
                ):
                    result = model._forward_decoder_layers(
                        hidden, {"default": object(), "indexer_kv": object()}
                    )
                self.assertTrue(torch.equal(result.hidden_states, hidden + 3))
                self.assertTrue(torch.equal(result.residual, hidden + 3))
                self.assertEqual(
                    set(model.layers[0].calls[0]["kv_cache"]), {"default", "indexer_kv"}
                )
                self.assertEqual(set(model.layers[1].calls[0]["kv_cache"]), {"default"})
                self.assertIsNone(model.layers[0].calls[0]["prev_topk_indices"])
                self.assertEqual(
                    model.layers[1].calls[0]["prev_topk_indices"].tolist(), [[1, 1]] * 3
                )
                self.assertEqual(result.topk_indices.tolist(), [[2, 2]] * 3)

    def test_shared_loop_preserves_draft_reuse_and_cacheless_warmup(self):
        model = GenericMoeMTPModel.__new__(GenericMoeMTPModel)
        nn.Module.__init__(model)
        model.layers = nn.ModuleList([RecordingLayer(True, 1)])
        model.layer_num = 1
        model.kv_cache = None
        seed = torch.ones(3, 2, dtype=torch.int32)
        with patch(
            "rtp_llm.models_py.model_desc.glm5.should_enable_glm5_cmp",
            return_value=False,
        ) as select_cmp:
            model._forward_decoder_layers(
                torch.zeros(3, 4), object(), seed, force_reuse_topk_indices=True
            )
        call = model.layers[0].calls[0]
        self.assertIs(call["prev_topk_indices"], seed)
        self.assertTrue(call["force_reuse_topk_indices"])
        self.assertIsNone(call["kv_cache"])
        self.assertTrue(select_cmp.call_args.kwargs["force_reuse_topk_indices"])


class Glm53PrefillWorkspaceTest(unittest.TestCase):
    def test_scatter_reuses_compact_storage_and_release_allows_new_shape(self):
        workspace = Glm53PrefillWorkspace()
        q = workspace.q_transformed(
            3, 2, 8, dtype=torch.bfloat16, device=torch.device("cpu")
        )
        scatter = workspace.scatter_output(3, 2, 4)
        self.assertEqual(q.data_ptr(), scatter.data_ptr())
        self.assertTrue(scatter.is_contiguous())
        scatter.fill_(7)
        torch.testing.assert_close(
            q.flatten()[:24], torch.full((24,), 7, dtype=q.dtype)
        )
        with self.assertRaises(RuntimeError):
            workspace.scatter_output(3, 2, 9)
        with self.assertRaises(RuntimeError):
            workspace.q_transformed(4, 2, 8, dtype=q.dtype, device=q.device)
        workspace.release()
        with self.assertRaises(RuntimeError):
            workspace.scatter_output(3, 2, 4)
        fresh = workspace.q_transformed(4, 1, 8, dtype=torch.float32, device=q.device)
        self.assertEqual(fresh.shape, (4, 1, 8))
        self.assertEqual(fresh.dtype, torch.float32)


class Glm5CmpCallContractTest(unittest.TestCase):
    def setUp(self):
        self.cmp = Glm5Cmp(
            layer_idx=0,
            config=SimpleNamespace(
                model_type="glm_5_mtp",
                moe_layer_index=[0],
                gen_num_per_cycle=3,
                attn_config=SimpleNamespace(
                    use_mla=True,
                    kernel_tokens_per_block=64,
                    kv_cache_dtype=KvCacheDataType.FP8,
                ),
            ),
            parallelism_config=SimpleNamespace(tp_size=1, get_attn_tp_size=lambda: 1),
            self_attn=fp8_attention_projections(),
            input_layernorm=None,
            mlp=object(),
            post_attention_layernorm=None,
        )

    def inputs(self, rows, requests=None, prefill=False):
        return SimpleNamespace(
            weights=object(),
            fmha_params=SimpleNamespace(
                expanded_seq_lens=torch.ones(rows, dtype=torch.int32)
            ),
            attn_inputs=SimpleNamespace(
                is_prefill=prefill,
                is_target_verify=False,
                kv_cache_kernel_block_id_device=torch.ones(
                    (requests or rows, 2), dtype=torch.int32
                ),
            ),
        )

    def test_native_glm54_target_and_draft_accept_v32_but_reject_unit_scales(self):
        for model_type in ("glm_5", "glm_5_mtp"):
            self.cmp.config.model_type = model_type
            self.cmp.config._glm_loop_checkpoint = True
            self.cmp.config.attn_config.mla_fp8_glm54_unit_scales = False
            self.assertIsNone(self.cmp._static_disabled_reason())
            self.cmp.config.attn_config.mla_fp8_glm54_unit_scales = True
            self.cmp._disabled_reason = self.cmp._static_disabled_reason()
            self.assertIn("unit-scale", self.cmp._disabled_reason)
            with patch("rtp_llm.models_py.modules.hybrid.glm5_cmp._load_ops") as load_ops:
                self.assertFalse(should_enable_glm5_cmp(
                    [SimpleNamespace(cmp=self.cmp)], 1,
                    torch.empty(2, 6144, dtype=torch.bfloat16), self.inputs(2), None,
                ))
            load_ops.assert_not_called()

    def test_bf16_indexer_key_does_not_require_unused_fp8_projection(self):
        self.cmp.self_attn.indexer.bf16_indexer_key = torch.empty(128, 6144, dtype=torch.bfloat16)
        del self.cmp.self_attn.indexer.wk
        self.assertIsNone(self.cmp._static_disabled_reason())

    def test_source_fp32_projection_keeps_explicit_quantization_contract(self):
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.glm54_source_fp32_linear import CudaGlm54SourceFp32Linear
        source = object.__new__(CudaGlm54SourceFp32Linear)
        self.cmp.self_attn.fused_qkv_a_proj = source
        self.assertIn("source-FP32", self.cmp._static_disabled_reason())

    def test_non_fp8_projections_disable_cmp_before_loading_operators(self):
        for projection in ("fused_qkv_a_proj", "q_b_proj", "o_proj", "wk", "wq_b"):
            for missing_scale in (False, True):
                with self.subTest(projection=projection, missing_scale=missing_scale):
                    self.cmp.self_attn = fp8_attention_projections()
                    owner = (
                        self.cmp.self_attn.indexer
                        if projection in ("wk", "wq_b")
                        else self.cmp.self_attn
                    )
                    linear = getattr(owner, projection)
                    if missing_scale:
                        del linear.weight_scales
                    else:
                        linear.weight = linear.weight.to(torch.bfloat16)
                    self.cmp._disabled_reason = self.cmp._static_disabled_reason()
                    self.assertIn("FP8 attention", self.cmp._disabled_reason)
                    with patch(
                        "rtp_llm.models_py.modules.hybrid.glm5_cmp._load_ops"
                    ) as load_ops:
                        self.assertFalse(
                            should_enable_glm5_cmp(
                                [SimpleNamespace(cmp=self.cmp)],
                                1,
                                torch.empty(2, 6144),
                                self.inputs(2),
                                None,
                            )
                        )
                    load_ops.assert_not_called()

    def test_missing_cmp_module_falls_back_and_is_not_retried(self):
        with (
            patch.object(self.cmp, "_unsupported_call_reason", return_value=None),
            patch(
                "rtp_llm.models_py.modules.hybrid.glm5_cmp._load_ops",
                side_effect=ImportError("missing optional operators"),
            ) as load_ops,
        ):
            for _ in range(2):
                self.assertFalse(
                    should_enable_glm5_cmp(
                        [SimpleNamespace(cmp=self.cmp)],
                        1,
                        torch.empty(2, 6144),
                        self.inputs(2),
                        None,
                    )
                )
        load_ops.assert_called_once()
        self.assertIsNone(self.cmp.ops)

    def test_decode_row_boundary_and_prefill_fallback(self):
        for rows in (0, 1, 256, 257):
            with self.subTest(rows=rows):
                reason = self.cmp._unsupported_call_reason(
                    torch.empty(rows, 6144), self.inputs(rows), object()
                )
                self.assertEqual(reason is None, rows in (1, 256))
        reason = self.cmp._unsupported_call_reason(
            torch.empty(4, 6144), self.inputs(4, prefill=True), object()
        )
        self.assertIn("ordinary prefill", reason)

    def test_reuse_does_not_require_indexer_metadata(self):
        fmha = self.inputs(2)
        fmha.fmha_params.expanded_seq_lens = None
        hidden = torch.empty(2, 6144)
        self.assertIn(
            "Indexer", self.cmp._unsupported_call_reason(hidden, fmha, object())
        )
        self.assertIsNone(
            self.cmp._unsupported_reuse_call_reason(hidden, fmha, object())
        )

    def test_clone_shares_weights_but_resets_events_and_checks_draft_width(self):
        self.cmp._router_weight = torch.ones(1)
        self.cmp._events = object()
        self.cmp._moe_prepack_abi_validated = True
        clone = self.cmp.clone_for_cuda_graph(mlp=object(), draft_prefill=True)
        self.assertIs(clone._router_weight, self.cmp._router_weight)
        self.assertIs(clone.self_attn, self.cmp.self_attn)
        self.assertIsNone(clone._events)
        self.assertFalse(clone._moe_prepack_abi_validated)
        self.assertIsNotNone(self.cmp._events)
        for rows in (6, 8):
            reason = clone._unsupported_call_reason(
                torch.empty(rows, 6144),
                self.inputs(rows, requests=2, prefill=True),
                object(),
            )
            self.assertEqual(reason is None, rows == 8)


class GlmLoopPositionTransportTest(unittest.TestCase):
    def test_only_formal_main_and_draft_expose_cpp_graph_hook(self):
        for model_type in (Glm5MoeModel, GenericMoeMTPModel):
            for formal in (False, True):
                model = object.__new__(model_type)
                nn.Module.__init__(model)
                model.config = SimpleNamespace(_glm_loop_checkpoint=formal)
                Glm5ModelBase._configure_glm_loop_graph_positions(model)
                self.assertEqual(
                    hasattr(model, "cuda_graph_position_id_len_factor"), formal
                )
                if formal:
                    self.assertEqual(model.cuda_graph_position_id_len_factor(), 3)


class Glm54OptimizationContractTest(unittest.TestCase):
    def test_decode_router_respects_disabled_fusion(self):
        layer = Glm5MoeLayer.__new__(Glm5MoeLayer)
        nn.Module.__init__(layer)
        layer.fuse_router_pad = False
        layer.gate_chunk_rows = 0
        layer.correction_bias = torch.zeros(256)
        layer.group_topk = nn.Identity()
        layer.top_k = 8
        layer.config = SimpleNamespace(moe_n_group=1, moe_topk_group=1)
        hidden = SimpleNamespace(is_cuda=True)
        expected = object()
        with (
            patch(
                "rtp_llm.models_py.model_desc.glm5.moe_decode_forward",
                return_value=True,
            ),
            patch.object(GenericMoeLayer, "_route", return_value=expected) as fallback,
        ):
            self.assertIs(layer._route(hidden), expected)
        fallback.assert_called_once_with(hidden)

    def test_projection_stream_is_model_owned_and_disabled_layers_stay_disabled(self):
        from rtp_llm.models_py.modules.hybrid.cmp_moe_streams import CmpMoeStreams

        def initialize():
            layers = []
            for enabled in (True, False, True):
                layer = nn.Module()
                layer.self_attn = SimpleNamespace(
                    _glm54_projection_streams=CmpMoeStreams() if enabled else None
                )
                layers.append(layer)
            model = SimpleNamespace(config=SimpleNamespace())
            with patch(
                "rtp_llm.models_py.model_desc.glm5.build_execution_layers",
                return_value=layers,
            ):
                Glm5ModelBase._initialize_decoder_layers(model)
            self.assertIsNone(layers[1].self_attn._glm54_projection_streams)
            self.assertIs(
                layers[0].self_attn._glm54_projection_streams,
                layers[2].self_attn._glm54_projection_streams,
            )
            return layers[0].self_attn._glm54_projection_streams

        self.assertIsNot(initialize(), initialize())




@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Glm54MoeCmpReplayTest(unittest.TestCase):
    def test_shared_expert_overlap_matches_serial_across_graph_replays(self):
        from rtp_llm.models_py.modules.hybrid.cmp_moe_streams import CmpMoeStreams
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import chunked_layer

        class Routed(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(512, 512, bias=False, device="cuda", dtype=torch.bfloat16)

            def forward(self, *, hidden_states, **kwargs):
                return self.linear(hidden_states)

        layer = Glm5MoeLayer.__new__(Glm5MoeLayer)
        nn.Module.__init__(layer)
        layer._glm54_cmp_moe = True
        layer._cmp_moe_streams = CmpMoeStreams()
        layer.shared_expert = nn.Linear(512, 512, bias=False, device="cuda", dtype=torch.bfloat16)
        layer.fused_moe = Routed()
        layer.shared_expert_gate = None
        layer.use_ep_shared_allreduce = False
        layer.use_unified_tp_allreduce = False
        layer._route = lambda x: (None, None)
        for rows in (1, 10, 20, 60, 120, 128):
            with self.subTest(rows=rows), torch.inference_mode():
                x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
                phase = chunked_layer._MOE_DECODE_FORWARD.set(True)
                try:
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        layer(x)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        actual = layer(x)
                    for scale in (1.0, -0.5, 0.0, 2.0):
                        x.normal_().mul_(scale)
                        graph.replay()
                        expected = layer._forward_routed(x) + layer.shared_expert(x)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                finally:
                    chunked_layer._MOE_DECODE_FORWARD.reset(phase)

    def test_prepacked_shared_expert_overlap_matches_serial_for_target_verify(self):
        from rtp_llm.models_py.modules.hybrid.cmp_moe_streams import CmpMoeStreams
        class Routed(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(512, 512, bias=False, device="cuda", dtype=torch.bfloat16)
            def forward_prepacked(self, hidden_states):
                return self.linear(hidden_states)
        layer = Glm5MoeLayer.__new__(Glm5MoeLayer)
        nn.Module.__init__(layer)
        layer._cmp_moe_streams = CmpMoeStreams()
        layer.fake_balance_expert = None
        layer.shared_expert = nn.Linear(512, 512, bias=False, device="cuda", dtype=torch.bfloat16)
        layer.fused_moe = Routed()
        for rows in (14, 32, 33, 84, 120, 128):
            with self.subTest(rows=rows), torch.inference_mode():
                x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
                ids = torch.zeros(rows, 8, device="cuda", dtype=torch.int64)
                weights = torch.ones(rows, 8, device="cuda")
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    layer.forward_prepacked(x, ids, weights)
                torch.cuda.current_stream().wait_stream(stream)
                self.assertIsNotNone(layer._cmp_moe_streams._stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = layer.forward_prepacked(x, ids, weights)
                for scale in (1.0, -0.5, 0.0, 2.0):
                    x.normal_().mul_(scale)
                    graph.replay()
                    expected = layer.fused_moe.forward_prepacked(x) + layer.shared_expert(x)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_prefill_and_hooks_keep_serial_forward(self):
        from rtp_llm.models_py.modules.hybrid.cmp_moe_streams import CmpMoeStreams
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import chunked_layer
        layer = Glm5MoeLayer.__new__(Glm5MoeLayer)
        nn.Module.__init__(layer)
        layer._glm54_cmp_moe = True
        layer._cmp_moe_streams = CmpMoeStreams()
        layer.shared_expert = nn.Identity()
        layer.use_ep_shared_allreduce = False
        layer.use_unified_tp_allreduce = False
        x = torch.ones(10, 8, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode(), patch.object(GenericMoeLayer, "forward", return_value=x) as serial:
            phase = chunked_layer._MOE_DECODE_FORWARD.set(False)
            try:
                self.assertIs(layer(x), x)
            finally:
                chunked_layer._MOE_DECODE_FORWARD.reset(phase)
            handle = layer.shared_expert.register_forward_hook(lambda *args: None)
            phase = chunked_layer._MOE_DECODE_FORWARD.set(True)
            try:
                self.assertIs(layer(x), x)
            finally:
                chunked_layer._MOE_DECODE_FORWARD.reset(phase)
                handle.remove()
            self.assertEqual(serial.call_count, 2)
            self.assertIsNone(layer._cmp_moe_streams._stream)





class SparseMlaDeviceMetadataContractTest(unittest.TestCase):
    def test_decode_contract_requires_complete_device_inputs_and_exact_backend(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
            SparseMlaImpl, SparseMlaFp8Op,
        )
        impl = object.__new__(SparseMlaImpl)
        impl.fmha_impl = object.__new__(SparseMlaFp8Op)
        impl.fmha_params = SimpleNamespace(multi_token_decode_total_tokens=12)
        tensor = torch.ones(2, dtype=torch.int32, device="cuda")
        attn = SimpleNamespace(is_prefill=False, is_target_verify=False, is_draft_extend=False,
                              kv_cache_kernel_block_id_device=tensor.reshape(2, 1),
                              sequence_lengths_plus_1_device=tensor,
                              input_lengths_device=tensor, prefix_lengths_device=tensor)
        self.assertFalse(impl.requires_cuda_graph_host_metadata(attn))
        for phase in ("is_target_verify", "is_draft_extend"):
            attn.is_prefill = True
            setattr(attn, phase, True)
            self.assertFalse(impl.requires_cuda_graph_host_metadata(attn))
            for field in ("input_lengths_device", "prefix_lengths_device", "kv_cache_kernel_block_id_device"):
                saved = getattr(attn, field)
                setattr(attn, field, saved.cpu())
                self.assertTrue(impl.requires_cuda_graph_host_metadata(attn))
                setattr(attn, field, saved)
            setattr(attn, phase, False)
        self.assertTrue(impl.requires_cuda_graph_host_metadata(attn))
        class Child(SparseMlaImpl):
            pass
        child = object.__new__(Child)
        child.fmha_impl, child.fmha_params = impl.fmha_impl, impl.fmha_params
        attn.is_prefill = False
        self.assertTrue(child.requires_cuda_graph_host_metadata(attn))


if __name__ == "__main__":
    unittest.main()
