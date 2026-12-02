"""Exercise the real GLM5 loop orchestration with small tied-weight layers."""

import json
import tempfile
import unittest
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.model_config import ModelConfig, build_model_config
from rtp_llm.models_py.model_desc import glm5 as gm
from rtp_llm.ops import (
    ParallelismConfig,
    ProfilingDebugLoggingConfig,
    RoleType,
    TaskType,
)
from rtp_llm.ops.compute_ops import PyAttentionInputs
from rtp_llm.utils.dsa_indexing import dsa_layer_has_indexer
from rtp_llm.utils.glm5_layer_repeat import (
    build_execution_layers,
    checkpoint_layer_config,
    configure_glm5_layer_repeat,
    expand_repeated_layer_weights,
)
from rtp_llm.utils.model_weight import W


class ToyAttention(gm.MlaAttention):
    def __init__(self, i, has_indexer=True, *, source_id=None):
        nn.Module.__init__(self)
        self.layer_idx = i
        self.has_indexer = has_indexer
        source_id = i if source_id is None else source_id
        self.weight = nn.Parameter(
            torch.tensor([1 + source_id / 100]), requires_grad=False
        )
        self.scale = 0.95 if source_id % 2 else 1.0
        self.indexer = nn.Linear(1, 1, bias=False) if has_indexer else None
        if self.indexer is not None:
            self.indexer.layer_idx = i
            self.indexer.bf16_indexer_key = None

    def forward(self, hidden, cache):
        if cache.layer_id != self.layer_idx:
            raise AssertionError("attention/cache layer ID mismatch")
        hidden = hidden * self.scale + self.weight
        cache.value = hidden.clone()
        return hidden


class ToyLayer(gm.Glm5MoeDecoderLayer):
    def __init__(self, i, has_indexer=True, *, source_id=None):
        nn.Module.__init__(self)
        self.layer_idx = i
        self.self_attn = ToyAttention(i, has_indexer, source_id=source_id)
        self.mlp = nn.Linear(1, 1, bias=False)
        self.input_layernorm = nn.Identity()
        self.post_attention_layernorm = nn.Identity()
        self.cmp = None
        self._drain_kv_prefetch_before_moe = False

    def forward(self, hidden, residual, fmha_impl, kv_cache, **kwargs):
        if self.self_attn.has_indexer:
            if kv_cache["indexer_kv"].layer_id != self.layer_idx:
                raise AssertionError("indexer/cache layer ID mismatch")
            topk = self.layer_idx
        else:
            if "indexer_kv" in kv_cache or kwargs["prev_topk_indices"] is None:
                raise AssertionError("shared indexer must receive previous top-k")
            topk = kwargs["prev_topk_indices"]
        cache = kv_cache["default"]
        if self.self_attn.has_indexer:
            # Reuse a single scratch buffer to detect stale first-pass selections.
            topk = fmha_impl["indexer_kv"].scratch.fill_(self.layer_idx)
        if "loop_pass1_cache" in kwargs:
            source = kwargs["loop_pass1_cache"]
            assert cache.tag == "loop_swa_kv"
            assert source.layer_id == self.layer_idx - 28
            assert kwargs["loop_swa_inputs"] is not None
            assert kwargs["force_reuse_topk_indices"]
            torch.testing.assert_close(topk, source.topk)
        cache.topk = topk.clone()
        cache.used_cmp = kwargs.get("enable_cmp", False)
        updated = self.self_attn(hidden + residual, cache)
        return gm.DecodeLayerOutput(updated * 0.75, updated * 0.25, topk)


class IdentityNorm(nn.Module):
    def forward(self, hidden, residual):
        return hidden + residual, residual


def runtime_config(*, expand=True):
    c = ModelConfig()
    c.model_type = "glm_5"
    c.num_layers = 78
    c.hidden_size = 1
    c.moe_layer_index = list(range(3, 78))
    c.attn_config.use_mla = True
    c.attn_config.is_sparse = True
    c.attn_config.kv_cache_dtype = gm.KvCacheDataType.FP8
    c.index_topk_freq = 4
    c.index_skip_topk_offset = 3
    c._glm5_loop_layer_range = (26, 54)
    if expand:
        configure_glm5_layer_repeat(c)
    return c


def toy_gate_weights(name, hidden_size=1):
    if name == W.glm5_loop_gate_norm:
        return torch.ones(2, hidden_size)
    if name == W.glm5_loop_gate_weight:
        return torch.tensor([-1.0, 2.0]).reshape(2, 1, 1).repeat(1, 1, hidden_size)
    return torch.ones(hidden_size)


class Glm5LayerRepeatModelTest(unittest.TestCase):
    def test_loop_backend_rejects_base_kv_before_initializing_layers(self):
        config = runtime_config()
        for repeated, dtype, reject in (
            (True, gm.KvCacheDataType.BASE, True),
            (True, gm.KvCacheDataType.FP8, False),
            (False, gm.KvCacheDataType.BASE, False),
        ):
            with self.subTest(repeated=repeated, dtype=dtype):
                config._glm5_layer_source_ids = tuple(range(106)) if repeated else None
                config.attn_config.kv_cache_dtype = dtype
                with patch.object(
                    gm.Glm5ModelBase,
                    "__init__",
                    side_effect=RuntimeError("backend initialization"),
                ) as initialize:
                    if reject:
                        with self.assertRaisesRegex(ValueError, "fp8_kv_cache 1"):
                            gm.Glm5MoeModel(config, None, None, None, 1)
                        initialize.assert_not_called()
                    else:
                        with self.assertRaisesRegex(
                            RuntimeError, "backend initialization"
                        ):
                            gm.Glm5MoeModel(config, None, None, None, 1)
                        initialize.assert_called_once()

    def test_damp_gates_update_each_token_and_use_per_pass_weights(self):
        previous = torch.tensor([[3.0, 4.0], [-3.0, 4.0]], dtype=torch.bfloat16)
        candidate = torch.tensor([[7.0, -1.0], [1.0, 8.0]], dtype=torch.bfloat16)
        norm = torch.tensor([2.0, 0.5])
        for projection in (torch.tensor([[-1.0, 0.0]]), torch.tensor([[2.0, 1.0]])):
            gate = gm.Glm5LoopDampGate(norm, projection, 1e-6)
            x = previous.float()
            rms = torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
            beta = torch.sigmoid((x * norm / rms) @ projection.T)
            self.assertNotEqual(beta[0].item(), beta[1].item())
            expected = (x + beta * (candidate.float() - x)).to(previous.dtype)
            torch.testing.assert_close(gate(previous, candidate), expected)

    def test_damp_gate_rejects_malformed_checkpoint_tensors(self):
        with self.assertRaisesRegex(ValueError, "loop gate"):
            gm.Glm5LoopDampGate(torch.ones(4), torch.ones(2, 4), 1e-6)

    def test_checkpoint_damp_gate_preserves_activation_dtype_rounding(self):
        dtype = torch.bfloat16
        # The first row distinguishes the default RMSNorm epsilon from the
        # decoder norm's 1e-6. Both rows expose a premature FP32 blend.
        previous = torch.tensor(
            [[0.00012, -0.00021, 0.00007, 0.00043], [0.012, -0.021, 0.007, 0.043]],
            dtype=dtype,
        )
        output = torch.tensor([[7.0, -1.0, 8.0, 9.0]] * 2, dtype=dtype)
        gate = gm.Glm5CheckpointDampGate(
            torch.tensor([[-1.7, 0.61, 0.9, 0.22]], dtype=dtype),
            torch.tensor([1.3], dtype=dtype),
        )
        expected = torch.tensor(
            [
                [4.9375, -0.70703125, 5.65625, 6.375],
                [4.5, -0.65234375, 5.15625, 5.78125],
            ],
            dtype=dtype,
        )

        torch.testing.assert_close(gate(previous, output), expected, rtol=0, atol=0)

    def test_loop_selects_sparse_prefill_and_needs_swa_metadata(self):
        model = gm.Glm5MoeModel.__new__(gm.Glm5MoeModel)
        nn.Module.__init__(model)
        model._loop_gates = nn.ModuleList()
        group_inputs = {
            tag: PyAttentionInputs() for tag in ("default", "indexer_kv", "loop_swa_kv")
        }
        group_inputs["default"].is_prefill = True
        inputs = SimpleNamespace(attention_inputs=group_inputs)
        implementations = {"default": object(), "indexer_kv": object()}
        with patch.object(
            model, "_create_tagged_fmha", return_value=implementations
        ) as prepare:
            self.assertIs(model.prepare_fmha_impl(inputs), implementations)
            prepare.assert_called_once_with(
                group_inputs,
                force_sparse_prefill=True,
                is_cuda_graph=False,
                cuda_graph_selection_mode=None,
            )
            del group_inputs["loop_swa_kv"]
            with self.assertRaisesRegex(RuntimeError, "loop_swa_kv"):
                model.prepare_fmha_impl(inputs)

    def test_checkpoint_draft_forces_sparse_prefill_with_or_without_pinning(self):
        model = gm.Glm5ModelBase.__new__(gm.Glm5ModelBase)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(_glm_loop_checkpoint=True, is_mtp=True)
        attention = {tag: PyAttentionInputs() for tag in ("default", "indexer_kv")}
        attention["default"].is_prefill = True
        attention["indexer_kv"].is_prefill = True
        inputs = SimpleNamespace(attention_inputs=attention)
        writer = object()
        implementation = SimpleNamespace(
            write_cache_store_impl=writer, prefetch_kv=Mock()
        )
        fmha = {"default": implementation, "indexer_kv": object()}
        staging = SimpleNamespace(inputs=PyAttentionInputs())
        with (
            patch.object(model, "_create_tagged_fmha", return_value=fmha) as prepare,
            patch(
                "rtp_llm.models_py.modules.factory.attention.cuda_mla_impl."
                "pinned_mla_cache.PinnedMlaContextCache.from_attention",
                return_value=staging,
            ),
        ):
            self.assertIs(model.prepare_fmha_impl(inputs), fmha)
            prepare.assert_called_once_with(
                attention,
                force_sparse_prefill=True,
                is_cuda_graph=False,
                cuda_graph_selection_mode=None,
            )

            prepare.reset_mock()
            groups = {0: (object(),)}
            model._pinned_mla_state = (None, groups)
            self.assertIs(model.prepare_fmha_impl(inputs), fmha)
            prepare.assert_called_once_with(
                {"default": staging.inputs, "indexer_kv": attention["indexer_kv"]},
                force_sparse_prefill=True,
            )
            self.assertIs(staging.writer, writer)
            self.assertIs(implementation.pinned_mla_context, staging)

            prepare.reset_mock()
            attention["default"].is_draft_extend = True
            self.assertIs(
                model.prepare_fmha_impl(
                    inputs, is_cuda_graph=True, cuda_graph_selection_mode="draft_extend"
                ),
                fmha,
            )
            prepare.assert_called_once_with(
                attention,
                force_sparse_prefill=True,
                is_cuda_graph=True,
                cuda_graph_selection_mode="draft_extend",
            )
            self.assertIs(implementation.pinned_mla_groups, groups)

    def test_weight_and_parameter_estimates_keep_physical_layers(self):
        config = runtime_config(expand=False)
        config.task_type = TaskType.LANGUAGE_MODEL
        config.max_seq_len = 256
        config.hidden_size = 64
        config.vocab_size = 128
        config.attn_config.kv_head_num = 1
        config.attn_config.size_per_head = 16
        config.moe_style = 1
        config.expert_num = 4
        config.moe_inter_size = 16
        config.inter_size = 32
        config.expert_weight_dtype = "fp4"
        weight_bytes = config.eval_model_weight_size()
        per_rank_bytes = config.eval_model_weight_size_per_rank(1, 4)
        parameters = config.model_param_count()
        kv_bytes = config._eval_kv_cache_mem_size()
        self.assertGreater(weight_bytes, 0)
        self.assertGreater(kv_bytes, 0)

        configure_glm5_layer_repeat(config)

        self.assertEqual(config.eval_model_weight_size(), weight_bytes)
        self.assertEqual(config.eval_model_weight_size_per_rank(1, 4), per_rank_bytes)
        self.assertEqual(config.model_param_count(), parameters)
        self.assertEqual(
            config._eval_kv_cache_mem_size() * (78 * 256),
            kv_bytes * (78 * 256 + 28 * 128),
        )

    def test_capture_override_accepts_logical_layer_ids(self):
        with tempfile.TemporaryDirectory() as ckpt_path:
            args = ModelArgs()
            args.model_type = "glm_5"
            args.ckpt_path = args.tokenizer_path = ckpt_path
            kv_config = KVCacheConfig()
            debug_config = ProfilingDebugLoggingConfig()
            config = runtime_config(expand=False)
            args.json_model_override_args = json.dumps(
                {"hidden_state_capture_layer_ids": [105, 54, 26]}
            )

            build_model_config(config, args, kv_config, debug_config)

            self.assertEqual(config.num_layers, 106)
            self.assertEqual(config.hidden_state_capture_layer_ids, [105, 54, 26])
            args.json_model_override_args = json.dumps(
                {"hidden_state_capture_layer_ids": [106]}
            )
            with self.assertRaisesRegex(ValueError, "out-of-range"):
                build_model_config(
                    runtime_config(expand=False), args, kv_config, debug_config
                )

    def test_cpp_config_and_checkpoint_view(self):
        c = runtime_config()
        self.assertEqual(c.num_layers, 106)
        source = checkpoint_layer_config(c)
        self.assertEqual(source.num_layers, 78)
        source.embedding_size = 2048
        self.assertEqual(c.embedding_size, 2048)
        self.assertEqual(len(source.indexer_types), 78)

    def test_real_checkpoint_weight_info_keeps_78_layers(self):
        from rtp_llm.config.kv_cache_config import KVCacheConfig
        from rtp_llm.models.deepseek_v2 import DeepSeekV2Weight
        from rtp_llm.ops import HWKernelConfig, ParallelismConfig

        c = runtime_config()
        parallel = ParallelismConfig()
        parallel.local_world_size = 1
        parallel.world_size = 1
        info = DeepSeekV2Weight(c, parallel, HWKernelConfig(), KVCacheConfig())
        self.assertEqual(info._num_layers, 78)
        self.assertEqual(info.moe_layer_index_, list(range(3, 78)))
        self.assertEqual(c.num_layers, 106)

    def test_loader_expands_only_after_loading_source_weights(self):
        from rtp_llm.model_loader.loader import ModelLoader

        loader = ModelLoader.__new__(ModelLoader)
        loader.model_config = runtime_config()
        source = [dict(weight=torch.ones(1)) for _ in range(78)]
        weights = SimpleNamespace(weights=source)
        loader._load_config = SimpleNamespace(is_ft_style_weight=True)
        loader._model_weights_info = SimpleNamespace(weights=[])
        loader._load_from_ft_style = Mock(return_value=weights)
        loader._load_dynamic_weights = Mock()
        loader._init_eplb_weight = Mock()
        result = loader.load_weights("cpu")
        self.assertEqual(len(result.weights), 106)
        for logical_id, source_id in enumerate(
            loader.model_config._glm5_layer_source_ids
        ):
            self.assertIs(result.weights[logical_id], source[source_id])
        loader._load_from_ft_style.assert_called_once_with("cpu")

    def test_real_model_constructor_builds_each_source_only_once(self):
        c = runtime_config()
        weights = SimpleNamespace(
            weights=[{"source": i} for i in range(78)],
            global_weights={},
            get_global_weight=toy_gate_weights,
        )
        expand_repeated_layer_weights(c, weights)
        constructed = []

        def base_init(model, config, parallelism, model_weights, **kwargs):
            nn.Module.__init__(model)
            model.config = config
            model.parallelism_config = parallelism
            model.weight = model_weights
            model.py_hw_kernel_config = kwargs.get("py_hw_kernel_config")
            model.layer_num = config.num_layers

        def create(config, parallel, layer_weights, globals_, idx, *args, **kwargs):
            constructed.append((idx, layer_weights["source"]))
            return ToyLayer(idx)

        with (
            patch.object(gm.GptModelBase, "__init__", base_init),
            patch.object(gm, "Glm5MoeDecoderLayer", side_effect=create),
            patch.object(gm, "Embedding", return_value=nn.Identity()),
            patch.object(gm, "RMSResNorm", return_value=IdentityNorm()),
        ):
            model = gm.Glm5MoeModel(c, None, weights, None, 1)
        self.assertEqual(len(model.layers), 106)
        self.assertEqual([source for _, source in constructed], list(range(78)))
        self.assertEqual([layer.layer_idx for layer in model.layers], list(range(106)))
        self.assertIs(model.layers[26].mlp, model.layers[54].mlp)
        self.assertIsNot(model.layers[26].self_attn, model.layers[54].self_attn)

    def test_non_ft_loader_expands_after_source_postprocessing(self):
        from rtp_llm.model_loader.loader import ModelLoader

        loader = ModelLoader.__new__(ModelLoader)
        loader.model_config = runtime_config()
        weights = SimpleNamespace(weights=[{} for _ in range(78)])
        loader._load_config = SimpleNamespace(is_ft_style_weight=False)
        loader._model_weights_info = SimpleNamespace(weights=[])
        loader._load_weight = Mock(return_value=weights)
        loader.force_clean_cuda_memory = Mock()
        seen = []
        loader._load_dynamic_weights = Mock(
            side_effect=lambda w, d: seen.append(len(w.weights))
        )
        loader._init_eplb_weight = Mock(
            side_effect=lambda w, d: seen.append(len(w.weights))
        )
        result = loader.load_weights("cpu")
        self.assertEqual(seen, [78, 78])
        self.assertEqual(len(result.weights), 106)
        loader.force_clean_cuda_memory.assert_called_once_with()

    def test_static_expert_layout_uses_checkpoint_layers(self):
        from rtp_llm.model_loader.loader import ModelLoader

        c = runtime_config()
        c.expert_num = 4
        loader = ModelLoader.__new__(ModelLoader)
        loader.model_config = c
        loader._weights_info = SimpleNamespace(
            model_config=checkpoint_layer_config(c),
            expert_num_=4,
            phy_exp_num_=4,
            ep_size=1,
            num_nodes=1,
            enable_eplb_=False,
            moe_layer_index_=list(range(3, 78)),
            layer_range=range(78),
        )
        placement = [
            [(expert + layer) % 4 for expert in range(4)] for layer in range(78)
        ]
        with (
            tempfile.NamedTemporaryFile(mode="w", suffix=".json") as f,
            patch("rtp_llm.model_loader.loader.CkptDatabase"),
        ):
            json.dump(placement, f)
            f.flush()
            c.phy2log_path = f.name
            balancer, actual = loader.create_eplb()
        self.assertIsNone(balancer)
        self.assertEqual(actual, placement)
        self.assertEqual(c.num_layers, 106)

    def test_mtp_keeps_checkpoint_offset_with_repeat_enabled(self):
        from rtp_llm.models.deepseek_v2 import DeepSeekV2
        from rtp_llm.models.glm5 import Glm5Mtp

        c = ModelConfig()
        c.num_layers = 78
        with (
            patch.object(DeepSeekV2, "_create_config", return_value=c),
            patch("rtp_llm.models.glm5.os.path.exists", return_value=False),
        ):
            draft = Glm5Mtp._create_config("unused")
            draft._glm5_loop_layer_range = (26, 54)
            configure_glm5_layer_repeat(draft)
        self.assertEqual(draft.num_layers, 1)
        self.assertEqual(draft.mtp_layer_offset, 78)
        self.assertIs(checkpoint_layer_config(draft), draft)
        self.assertFalse(hasattr(draft, "_glm5_layer_source_ids"))

    def test_clone_without_indexer_and_cuda_graph_preserves_logical_id(self):
        layer = ToyLayer(27)
        layer.self_attn.indexer = None
        layer._fuse_input_norm_quant = False
        layer._fuse_input_scale_ue8m0 = False
        layer._fuse_post_norm_quant = False
        layer._fuse_post_norm_quant_moe = False
        repeated = layer.clone_for_layer_repeat(28)
        graph = repeated.clone_for_cuda_graph()
        self.assertIsNone(repeated.self_attn.indexer)
        self.assertEqual(layer.self_attn.layer_idx, 27)
        self.assertEqual(graph.self_attn.layer_idx, 28)
        self.assertIs(graph.mlp, layer.mlp)
        self.assertIs(graph.self_attn.weight, layer.self_attn.weight)

    def test_second_pass_drops_cmp_and_indexer(self):
        layer = ToyLayer(26)
        attention = layer.self_attn
        projection = SimpleNamespace(weight=torch.ones(1), weight_scales=torch.ones(1))
        attention.fused_qkv_a_proj = attention.q_b_proj = attention.o_proj = projection
        attention.indexer.wk = attention.indexer.wq_b = projection
        attention.indexer.weights_proj = nn.Linear(2, 2, bias=False)
        weight = torch.ones((6144, 256), dtype=torch.bfloat16).T
        weight[0, 0] = 5
        self.assertFalse(weight.is_contiguous())
        layer.mlp.gate = SimpleNamespace(weight=weight)
        layer.cmp = gm.Glm5Cmp(
            layer_idx=layer.layer_idx,
            config=runtime_config(),
            parallelism_config=ParallelismConfig(),
            self_attn=attention,
            input_layernorm=layer.input_layernorm,
            mlp=layer.mlp,
            post_attention_layernorm=layer.post_attention_layernorm,
        )
        repeated = layer.clone_for_layer_repeat(54)
        self.assertIsNone(repeated.cmp)
        self.assertIsNone(repeated.self_attn.indexer)
        self.assertFalse(repeated.self_attn.has_indexer)
        self.assertIs(layer.cmp.self_attn, layer.self_attn)
        self.assertIsNotNone(layer.self_attn.indexer)
        self.assertIs(repeated.mlp, layer.mlp)

    def test_hard_prefill_budget_keeps_moe_phase_and_plans_actual_cp_rows(self):
        for role, bounded, cp, is_prefill, plan, expected in (
            (RoleType.PREFILL, True, False, False, None, (True, None, True)),
            (RoleType.PDFUSION, True, False, False, (128, True), (True, 128, True)),
            (RoleType.PDFUSION, True, True, True, (64, True), (False, None, True)),
            (RoleType.PDFUSION, True, True, False, (128, False), (True, 128, True)),
            (RoleType.PDFUSION, False, False, False, (128, True), (False, 128, False)),
            (RoleType.DECODE, True, False, False, None, (True, None, False)),
        ):
            with self.subTest(role=role, bounded=bounded, cp=cp, is_prefill=is_prefill):
                model = gm.Glm5MoeModel.__new__(gm.Glm5MoeModel)
                nn.Module.__init__(model)
                model.parallelism_config = SimpleNamespace(
                    role_type=role,
                    prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp),
                )
                model._eager_decode_moe_capacity = (
                    64 if bounded and role != RoleType.DECODE else None
                )
                model._moe_forward_plan = plan
                model.layers = []
                model.layer_num = 0
                model.kv_cache = None
                hidden_states = torch.zeros(128, 1)
                fmha = SimpleNamespace(
                    attn_inputs=SimpleNamespace(is_prefill=is_prefill)
                )
                with (
                    patch.object(gm, "should_enable_glm5_cmp", return_value=False),
                    patch.object(
                        gm, "synchronized_moe_chunk_plan", return_value=nullcontext()
                    ) as planner,
                ):
                    gm.Glm5ModelBase._forward_decoder_layers(model, hidden_states, fmha)
                is_decode, synchronized_tokens, eager_split = expected
                planner.assert_called_once_with(
                    [],
                    128,
                    hidden_states.device,
                    is_decode_forward=is_decode,
                    synchronized_tokens=synchronized_tokens,
                    allow_eager_decode_chunking=eager_split,
                )

    def test_pregraph_plan_rejects_replay_on_every_rank_for_wide_decode(self):
        for capacity, largest, any_prefill, allow_graph in (
            (64, 128, False, False),
            (64, 64, False, True),
            (64, 64, True, False),
            (None, 128, False, True),
        ):
            for local_rows in (largest, 0):
                with self.subTest(
                    capacity=capacity, largest=largest, local_rows=local_rows
                ):
                    model = SimpleNamespace(
                        moe_config=SimpleNamespace(moe_strategy="mega_moe"),
                        _eager_decode_moe_capacity=capacity,
                    )
                    with (
                        patch("torch.distributed.get_backend", return_value="gloo"),
                        patch.object(
                            gm,
                            "synchronize_moe_forward_plan",
                            return_value=(largest, any_prefill),
                        ),
                    ):
                        self.assertEqual(
                            gm.Glm5ModelBase.prepare_moe_forward(
                                model, local_rows, False
                            ),
                            allow_graph,
                        )
                    self.assertEqual(model._moe_forward_plan, (largest, any_prefill))

    def test_forward_gates_both_passes_and_reuses_corresponding_global_cache(self):
        c = runtime_config()
        layers = build_execution_layers(
            c,
            lambda i: ToyLayer(
                i, dsa_layer_has_indexer(c, i), source_id=c._glm5_layer_source_ids[i]
            ),
            lambda layer, i: layer.clone_for_layer_repeat(i),
        )
        self.assertEqual(len(layers), 106)
        self.assertEqual(
            len({layer.self_attn.weight.data_ptr() for layer in layers}), 78
        )
        first, repeated = layers[26], layers[54]
        self.assertIsNot(first.self_attn, repeated.self_attn)
        self.assertEqual(
            (first.self_attn.layer_idx, repeated.self_attn.layer_idx), (26, 54)
        )
        self.assertEqual(first.self_attn.indexer.layer_idx, 26)
        self.assertIsNone(repeated.self_attn.indexer)
        self.assertIs(first.self_attn.weight, repeated.self_attn.weight)
        self.assertIs(first.mlp, repeated.mlp)
        caches = [
            SimpleNamespace(
                tag="loop_swa_kv" if 54 <= i < 82 else "default",
                layer_id=i,
                value=None,
            )
            for i in range(106)
        ]
        indexer_caches = [
            SimpleNamespace(tag="indexer_kv", layer_id=i) for i in range(106)
        ]
        model = gm.Glm5MoeModel.__new__(gm.Glm5MoeModel)
        nn.Module.__init__(model)
        model.config = c
        dtype = torch.bfloat16
        model.layers = nn.ModuleList(layers).to(dtype=dtype)
        model.layer_num = c.num_layers
        model.embed_tokens = nn.Identity()
        model.norm = IdentityNorm()
        model._loop_gates = nn.ModuleList(
            gm.Glm5LoopDampGate(norm, proj, 1e-6)
            for norm, proj in zip(
                toy_gate_weights(W.glm5_loop_gate_norm),
                toy_gate_weights(W.glm5_loop_gate_weight),
            )
        )
        model._init_capture_context(
            model._capture_canonical_layer, model._capture_canonical_final
        )

        def layer_caches(i):
            if dsa_layer_has_indexer(c, i):
                return [caches[i], indexer_caches[i]]
            return [caches[i]]

        model.kv_cache = SimpleNamespace(
            get_layer_cache_groups=layer_caches,
            get_layer_cache=lambda i, tag: caches[i],
        )
        for i, layer in enumerate(layers):
            if not 54 <= i < 82:
                layer.cmp = SimpleNamespace(
                    _disabled_reason=None,
                    ops=object(),
                    has_indexer=layer.self_attn.has_indexer,
                    _unsupported_call_reason=Mock(return_value=None),
                )
        selections = {}

        def observe_loop_topk(layer, args, kwargs):
            layer_id = layer.layer_idx
            if not 54 <= layer_id < 82:
                return
            group_start = 54 + ((layer_id - 54) // 4) * 4
            selection = kwargs["prev_topk_indices"]
            if layer_id == group_start:
                selections[group_start] = weakref.ref(selection)
            self.assertIs(selections[group_start](), selection)

        def check_loop_topk_lifetime(layer_id):
            for group_start, selection in selections.items():
                self.assertEqual(
                    selection() is None,
                    layer_id >= group_start + 3,
                    f"Top-k for group {group_start} after layer {layer_id}",
                )

        for layer in layers[54:82]:
            layer.register_forward_pre_hook(observe_loop_topk, with_kwargs=True)
        inputs = SimpleNamespace(
            input_ids=torch.tensor([[0.0], [-200.0]], dtype=dtype),
            capture_hidden_states=False,
            prefill_layer_progress=check_loop_topk_lifetime,
            attention_inputs={"loop_swa_kv": PyAttentionInputs()},
        )
        fmha = {
            "default": SimpleNamespace(),
            "indexer_kv": SimpleNamespace(scratch=torch.empty(2, 1, dtype=torch.int32)),
        }
        output = model.forward(inputs, fmha).hidden_states
        self.assertEqual(len(selections), 7)
        for i, cache in enumerate(caches):
            self.assertEqual(cache.used_cmp, not 54 <= i < 82, f"layer {i}")
        for i in (0, 82):
            validate = layers[i].cmp._unsupported_call_reason
            validate.assert_called_once()
            self.assertIs(validate.call_args.args[2], caches[i])
        expected_hidden = inputs.input_ids
        expected_residual = torch.zeros_like(expected_hidden)
        expected_topk_layer = None
        order = (*range(54), *range(26, 54), *range(54, 78))
        for i, (cache, source) in enumerate(zip(caches, order)):
            expected_input = expected_hidden + expected_residual
            if i == 82:
                validate = layers[i].cmp._unsupported_call_reason
                torch.testing.assert_close(
                    validate.call_args.args[0], expected_input, atol=0, rtol=0
                )
            if i == 26:
                self.assertGreater(expected_residual.abs().max().item(), 0)
            if i in (26, 54):
                pass_input = expected_input.float()
            scale = 0.95 if source % 2 else 1.0
            weight = torch.tensor(1 + source / 100, dtype=dtype)
            candidate = expected_input * scale + weight
            torch.testing.assert_close(cache.value, candidate, rtol=0, atol=0)
            expected_hidden = candidate * 0.75
            expected_residual = candidate * 0.25
            if dsa_layer_has_indexer(c, i):
                expected_topk_layer = i
            if 54 <= i < 82:
                torch.testing.assert_close(cache.topk, caches[source].topk)
            else:
                self.assertTrue(torch.all(cache.topk == expected_topk_layer))
            if i in (53, 81):
                step = -1 if i == 53 else 2
                beta = torch.sigmoid(
                    step * pass_input / torch.sqrt(pass_input.square() + 1e-6)
                )
                self.assertNotEqual(beta[0].item(), beta[1].item())
                self.assertGreater(expected_residual.abs().max().item(), 0)
                pass_output = (expected_hidden + expected_residual).float()
                expected_hidden = (pass_input + beta * (pass_output - pass_input)).to(
                    dtype
                )
                expected_residual = torch.zeros_like(expected_hidden)
        expected = expected_hidden + expected_residual
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.assertEqual(len({cache.value.data_ptr() for cache in caches}), 106)

        staged_layers = []
        read_layers = []

        @contextmanager
        def stage(layer_cache, entry):
            self.assertEqual(entry, layer_cache.layer_id)
            staged_layers.append(layer_cache.layer_id)
            yield layer_cache

        def read(layer_cache):
            read_layers.append(layer_cache.layer_id)
            return layer_cache

        fmha["default"] = SimpleNamespace(
            pinned_mla_context=SimpleNamespace(attention=stage, read=read)
        )
        model._pinned_mla_state = (
            None,
            {i: i for i in (*range(54), *range(82, 106))},
        )
        selections.clear()
        pinned = model.forward(inputs, fmha).hidden_states
        self.assertEqual(len(selections), 7)
        torch.testing.assert_close(pinned, expected, rtol=0, atol=0)
        self.assertEqual(staged_layers, [*range(54), *range(82, 106)])
        self.assertEqual(read_layers, list(range(26, 54)))

    def test_checkpoint_loop_reuses_topk_across_shared_region_boundaries(self):
        config = runtime_config(expand=False)
        config._glm_loop_checkpoint = True
        config.index_skip_topk_offset = 2
        configure_glm5_layer_repeat(config)
        model = gm.Glm5MoeModel.__new__(gm.Glm5MoeModel)
        nn.Module.__init__(model)
        model.config = config
        layers = build_execution_layers(
            config,
            lambda i: ToyLayer(i, dsa_layer_has_indexer(config, i)),
            lambda layer, i: layer.clone_for_layer_repeat(i),
        )
        # Include the first Coda group and the full indexer that follows it.
        model.layers = nn.ModuleList(layers[:86])
        model.layer_num = len(model.layers)
        model._loop_gates = nn.ModuleList(
            gm.Glm5CheckpointDampGate(torch.ones(1, 1), torch.zeros(1))
            for _ in range(2)
        )
        caches = [
            SimpleNamespace(
                tag="loop_swa_kv" if 54 <= i < 82 else "default",
                layer_id=i,
            )
            for i in range(model.layer_num)
        ]

        def layer_caches(i):
            if dsa_layer_has_indexer(config, i):
                return [caches[i], SimpleNamespace(tag="indexer_kv", layer_id=i)]
            return [caches[i]]

        model.kv_cache = SimpleNamespace(
            get_layer_cache_groups=layer_caches,
            get_layer_cache=lambda i, tag: caches[i],
        )
        fmha = {
            "default": SimpleNamespace(),
            "indexer_kv": SimpleNamespace(scratch=torch.empty(1, 1, dtype=torch.int32)),
        }
        model._forward_decoder_layers(
            torch.zeros(1, 1), fmha, loop_swa_inputs=PyAttentionInputs()
        )

        self.assertEqual(
            [caches[i].topk.item() for i in (26, 54, 53, 81, 82, 84, 85)],
            [25, 25, 53, 53, 53, 53, 85],
        )

    def test_forward_injects_vision_features_only_at_selected_rows(self):
        config = runtime_config(expand=False)
        config.mm_model_config.is_multimodal = True
        embedding_table = torch.arange(18, dtype=torch.float32).reshape(6, 3) + 1
        weights = SimpleNamespace(get_global_weight=lambda _: embedding_table)
        parallelism = ParallelismConfig()
        parallelism.world_size = parallelism.local_world_size = 1
        parallelism.tp_size = 1

        def lookup(output, ids, table, positions, token_types, text_mask):
            output.copy_(table[ids])

        def pass_through(hidden, *args, **kwargs):
            return gm.DecodeLayerOutput(hidden, torch.zeros_like(hidden), None)

        ids = torch.tensor([3, 1, 0, 0, 2, 0])
        text_only = embedding_table[ids]
        first_image = torch.tensor([[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0]])
        second_image = torch.tensor([[-7.0, -8.0, -9.0]])
        mixed = text_only.clone()
        mixed[2:4] = first_image
        mixed[5:6] = second_image
        inputs = SimpleNamespace(
            input_ids=ids,
            capture_hidden_states=False,
            prefill_layer_progress=None,
            combo_position_ids=torch.arange(len(ids)),
            embedding_inputs=SimpleNamespace(
                combo_tokens_type_ids=None,
                text_tokens_mask=None,
            ),
            multimodal_inputs=SimpleNamespace(
                multimodal_features=[first_image, second_image],
                mm_features_locs=torch.tensor([2, 5]),
            ),
        )
        fmha = {"default": object(), "indexer_kv": object()}
        with (
            patch.object(gm.Glm5MoeModel, "_initialize_decoder_layers"),
            patch.object(
                gm.Glm5MoeModel, "_forward_decoder_layers", side_effect=pass_through
            ),
            patch.object(gm, "RMSResNorm", return_value=IdentityNorm()),
            patch(
                "rtp_llm.models_py.modules.base.common.embedding.rtp_llm_ops.embedding",
                side_effect=lookup,
            ),
        ):
            model = gm.Glm5MoeModel(config, parallelism, weights, None, 1)
            torch.testing.assert_close(model.forward(inputs, fmha).hidden_states, mixed)
            config._glm_loop_checkpoint = True
            with self.assertRaisesRegex(RuntimeError, "interleaved MRoPE"):
                model.forward(inputs, fmha)
            inputs.multimodal_inputs.multimodal_features = []
            torch.testing.assert_close(
                model.forward(inputs, fmha).hidden_states, text_only
            )
            inputs.multimodal_inputs = None
            torch.testing.assert_close(
                model.forward(inputs, fmha).hidden_states, text_only
            )


if __name__ == "__main__":
    unittest.main()
