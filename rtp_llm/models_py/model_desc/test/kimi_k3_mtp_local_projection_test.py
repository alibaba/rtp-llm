import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.models_py.model_desc.kimi_k3 import KimiK3Model
from rtp_llm.models_py.model_desc.kimi_k3_mtp import KimiK3MtpModel
from rtp_llm.models_py.modules import Embedding, RMSNorm
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear
from rtp_llm.models_py.modules.kimi_k3.attention import KimiK3MLA
from rtp_llm.ops import CPRotateMethod, ParallelismConfig, RoleType
from rtp_llm.utils.model_weight import W


class KimiK3MtpLocalProjectionTest(unittest.TestCase):
    def _target_model(self, dtype, role, tp_size=4):
        model = object.__new__(KimiK3Model)
        nn.Module.__init__(model)
        model.tp_size = tp_size
        model.parallelism_config = SimpleNamespace(role_type=role)
        model.config = SimpleNamespace(
            hidden_size=7168,
            k3_runtime_config=SimpleNamespace(attn_res_block_size=0),
            attention_projection_quant_config=(
                Fp8BlockWiseQuantConfig() if dtype == torch.float8_e4m3fn else None
            ),
        )
        model._max_moe_tokens = 262144
        model._projection_staging_tokens = model._max_moe_tokens
        model._fp8_collective = None
        model._bf16_collective_decided = False
        attention = object.__new__(KimiK3MLA)
        nn.Module.__init__(attention)
        attention._fp8_collective = None
        attention._fp8_input_collective = None
        attention.input = SimpleNamespace(
            weight=torch.empty(1, dtype=dtype),
            scale_ue8m0=dtype == torch.float8_e4m3fn,
        )
        attention.output = SimpleNamespace(
            weight=torch.empty(1, dtype=dtype),
            scale_ue8m0=dtype == torch.float8_e4m3fn,
        )
        layer = nn.Module()
        layer.attention = attention
        layer.block_size = 0
        layer.mlp = nn.Identity()
        model.layers = nn.ModuleList([layer])
        return model

    def test_fp8_target_automatically_initializes_both_collectives_at_resolved_capacity(
        self,
    ):
        for role in (RoleType.PREFILL, RoleType.DECODE):
            with self.subTest(role=role):
                model = self._target_model(torch.float8_e4m3fn, role)
                group = object()
                with (
                    patch(
                        "rtp_llm.models_py.model_desc.kimi_k3._get_group",
                        return_value=group,
                    ),
                    patch(
                        "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_comm_fusion.Fp8CollectiveProjection"
                    ) as collective,
                ):
                    model._initialize_fp8_collective()
                    # Repeated model initialization must retain captured workspaces.
                    model._initialize_fp8_collective()
                collective.assert_called_once_with(
                    group,
                    model.layers[0].attention.input.weight.device,
                    max_m=262144,
                    hidden_size=7168,
                    enable_ag=True,
                    enable_rs=True,
                    decode_staging=role == RoleType.DECODE,
                )
                self.assertIs(model._fp8_collective, collective.return_value)
                self.assertIs(
                    model.layers[0].attention._fp8_collective,
                    collective.return_value,
                )
                self.assertIs(
                    model.layers[0].attention._fp8_input_collective,
                    collective.return_value,
                )

    def test_bf16_target_and_single_rank_do_not_initialize_fp8_collectives(self):
        models = (
            self._target_model(torch.bfloat16, RoleType.PREFILL),
            self._target_model(torch.float8_e4m3fn, RoleType.PREFILL, tp_size=1),
        )
        with patch(
            "rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_comm_fusion.Fp8CollectiveProjection"
        ) as collective:
            for model in models:
                model._initialize_fp8_collective()
                self.assertIsNone(model._fp8_collective)
                self.assertIsNone(model.layers[0].attention._fp8_collective)
                self.assertIsNone(model.layers[0].attention._fp8_input_collective)
        collective.assert_not_called()

    def test_fp8_target_rejects_mixed_projection_precision(self):
        model = self._target_model(torch.float8_e4m3fn, RoleType.PREFILL)
        model.layers[0].attention.output = CudaF16Linear(
            torch.empty((1, 1), dtype=torch.bfloat16)
        )
        with self.assertRaisesRegex(ValueError, "grouped E4M3 projections"):
            model._initialize_fp8_collective()

    def test_moe_workspace_uses_resolved_k3_capacity_for_every_role(self):
        from rtp_llm.models_py.model_desc import kimi_k3

        for tp, role, capacity in (
            (4, RoleType.DECODE, 192),
            (8, RoleType.PREFILL, 4096),
            (4, RoleType.PDFUSION, 262144),
        ):
            with self.subTest(tp=tp, role=role, capacity=capacity):
                config = SimpleNamespace(
                    num_layers=1,
                    vocab_size=16,
                    capture_aux_hidden_layer_ids=[],
                    moe_prefill_max_tokens_per_rank=262144,
                    max_seq_len=1048576,
                    gen_num_per_cycle=2,
                    is_mtp=False,
                    k3_runtime_config=SimpleNamespace(attn_res_block_size=0, dsa=None),
                    layernorm_eps=1e-5,
                )
                parallel = SimpleNamespace(
                    role_type=role,
                    tp_size=tp,
                    tp_rank=0,
                    dp_size=8 // tp,
                    ep_size=8,
                    pp_size=1,
                    get_attn_tp_size=lambda: tp,
                    enable_sp=True,
                    prefill_cp_config=ParallelismConfig().prefill_cp_config,
                )
                weights = SimpleNamespace(
                    weights=[{}],
                    get_global_weight=lambda _: torch.ones(1),
                )
                layer = nn.Identity()
                layer.layer_type = object()
                with (
                    patch.object(kimi_k3, "Embedding", return_value=nn.Identity()),
                    patch.object(kimi_k3, "RMSNorm", return_value=nn.Identity()),
                    patch.object(
                        kimi_k3, "KimiK3DecoderLayer", return_value=layer
                    ) as ctor,
                ):
                    kimi_k3.KimiK3Model(
                        config,
                        parallel,
                        weights,
                        63,
                        max_moe_tokens=capacity,
                        prefill_kv_workspace_budget_bytes=6 * 1024**3,
                    )
                # Neither the generic field nor a second Decode formula
                # may replace the K3 loader's resolved physical capacity.
                self.assertEqual(ctor.call_args.args[-1], capacity // tp)

    def _bf16_mtp_model(self, device="cpu"):
        model = object.__new__(KimiK3MtpModel)
        nn.Module.__init__(model)
        model.tp_size = 8
        parallel = ParallelismConfig()
        parallel.world_size = parallel.local_world_size = parallel.tp_size = 8
        parallel.role_type = RoleType.PREFILL
        model.parallelism_config = parallel
        model.config = SimpleNamespace(
            hidden_size=8,
            is_mtp=True,
            k3_runtime_config=SimpleNamespace(attn_res_block_size=0, dsa=None),
        )
        model._max_moe_tokens = 64
        model._projection_staging_tokens = model._max_moe_tokens
        model._fp8_collective = None
        model._bf16_collective_decided = False
        model._decode_bf16_collectives = None
        model.prefill_query_cp = False
        model.kv_cache = None
        model._setup_dsa()
        model.register_buffer("_mtp_prefill_last_hidden_buffer", None, persistent=False)
        model._mtp_prefill_last_hidden_valid_rows = 0
        attention = nn.Module()
        attention.input = CudaF16Linear(
            torch.ones(8, 8, dtype=torch.bfloat16, device=device)
        )
        attention.output = CudaF16Linear(
            torch.ones(8, 8, dtype=torch.bfloat16, device=device)
        )
        attention._bf16_collective = None
        attention._fp8_collective = None
        attention._fp8_input_collective = None
        attention._mtp_bf16_collectives = None
        layer = nn.Module()
        layer.attention = attention
        layer.block_size = 0
        model.layers = nn.ModuleList([layer])
        return model

    def test_draft_update_uses_runtime_layout(self):
        model = self._bf16_mtp_model()
        model.tp_size = 1
        with (
            patch.object(KimiK3Model, "initialize", return_value=True),
            patch.object(model, "_initialize_mtp_last_handoff"),
        ):
            for packed in (True, False, None):
                resources = SimpleNamespace(packed_mtp_draft_update=packed)
                with self.subTest(packed=packed):
                    self.assertTrue(model.initialize(resources))
                    self.assertIs(model._packed_draft_update, packed is True)

    def test_bf16_draft_prefill_collective_checks_topology(self):
        init_resource = SimpleNamespace(
            kv_cache=None, is_decode_role=False, is_speculative=True
        )
        for tp_size in (8, 6):
            with self.subTest(tp_size=tp_size):
                model = self._bf16_mtp_model(device="cuda")
                model.tp_size = tp_size
                group = object()
                with (
                    patch(
                        "rtp_llm.models_py.model_desc.module_base.GptModelBase.initialize",
                        return_value=True,
                    ),
                    patch(
                        "rtp_llm.models_py.modules.kimi_k3.kernel_jit_warmup.warmup_kimi_k3_kernel_jit",
                    ),
                    patch("torch.cuda.get_device_capability", return_value=(10, 3)),
                    patch(
                        "rtp_llm.models_py.model_desc.kimi_k3._get_group",
                        return_value=group,
                    ),
                    patch(
                        "rtp_llm.models_py.model_desc.kimi_k3.agree_on_optional_collective",
                        return_value=True,
                    ) as exchange,
                    patch(
                        "rtp_llm.models_py.modules.factory.linear.impl.cuda.bf16_comm_fusion.Bf16CollectiveProjection",
                    ) as collective,
                ):
                    self.assertTrue(model.initialize(init_resource))
                attention = model.layers[0].attention
                self.assertIsNone(model._fp8_collective)
                if tp_size == 6:
                    exchange.assert_not_called()
                    collective.assert_not_called()
                    self.assertIsNone(attention._bf16_collective)
                    continue
                exchange.assert_called_once_with(group, True, "k3_bf16_projection")
                collective.assert_called_once_with(
                    group,
                    attention.input.weight.device,
                    max_m=64,
                    hidden_size=8,
                    output_projections=[attention.output],
                    decode_staging=False,
                )
                self.assertIs(attention._bf16_collective, collective.return_value)

    def test_local_projection_matches_full_projection_slice(self):
        for rank in range(4):
            with self.subTest(tp_rank=rank):
                self._assert_local_projection_matches_full_projection_slice(rank)

    def _assert_local_projection_matches_full_projection_slice(self, rank):
        torch.manual_seed(20260928)
        model = object.__new__(KimiK3MtpModel)
        nn.Module.__init__(model)
        model.tp_size = 4
        model.tp_rank = rank
        model._query_layout = None
        model.kv_cache = None
        full_embedding = nn.Embedding(128, 16)
        local_width = full_embedding.weight.shape[1] // model.tp_size
        local_weight = (
            full_embedding.weight.detach()
            .narrow(1, model.tp_rank * local_width, local_width)
            .contiguous()
        )
        model.embed_tokens = Embedding(
            SimpleNamespace(),
            SimpleNamespace(get_attn_tp_size=lambda: model.tp_size),
            local_weight,
        )
        model.enorm = nn.LayerNorm(16)
        model.hnorm = nn.LayerNorm(16)
        model.eh_proj = nn.Linear(32, 16, bias=False)
        inputs = SimpleNamespace(
            input_ids=torch.randint(0, 128, (32,)),
            combo_position_ids=torch.arange(32),
            input_hiddens=torch.randn(32, 16),
            multimodal_inputs=SimpleNamespace(multimodal_features=[]),
            attention_inputs={"default": SimpleNamespace(valid_token_mask=None)},
        )
        embedding = full_embedding(inputs.input_ids)
        full = model.eh_proj(
            torch.cat(
                (
                    model.enorm(embedding),
                    model.hnorm(inputs.input_hiddens),
                ),
                dim=-1,
            )
        )
        expected = full.narrow(0, rank * 8, 8)

        def embedding_kernel(output, ids, weight, *_):
            output.copy_(torch.nn.functional.embedding(ids, weight))

        def gather_hidden_shards(local):
            torch.testing.assert_close(
                local,
                embedding.narrow(1, model.tp_rank * local_width, local_width),
                rtol=0,
                atol=0,
            )
            return torch.cat(embedding.split(local_width, dim=1), dim=0)

        with (
            patch(
                "rtp_llm.models_py.modules.base.common.embedding.rtp_llm_ops.embedding",
                side_effect=embedding_kernel,
            ),
            patch.object(
                model, "_gather_modeling_boundary", side_effect=gather_hidden_shards
            ) as gather,
            patch.object(
                model.enorm, "forward", wraps=model.enorm.forward
            ) as normalize,
        ):
            actual = model._project_local_mtp_input(inputs)
        gather.assert_called_once()
        normalize.assert_called_once()
        local = normalize.call_args.args[0]
        torch.testing.assert_close(local, embedding.narrow(0, rank * 8, 8))
        self.assertEqual(
            local.untyped_storage().nbytes(), local.numel() * local.element_size()
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def _position_zero_projection_model(self, parallel):
        """Construct the real projection stack without unrelated decoder layers."""
        hidden_size = 16
        full_embedding = (
            torch.arange(32 * hidden_size, device="cuda", dtype=torch.float32)
            .reshape(32, hidden_size)
            .add_(1)
            .div_(hidden_size)
            .bfloat16()
        )
        config = SimpleNamespace(
            num_layers=0,
            vocab_size=32,
            hidden_size=hidden_size,
            is_mtp=True,
            layernorm_eps=1e-6,
            capture_aux_hidden_layer_ids=[],
            k3_runtime_config=SimpleNamespace(attn_res_block_size=0, dsa=None),
        )
        shard_width = hidden_size // parallel.tp_size
        weights = {
            W.embedding: full_embedding[
                :, parallel.tp_rank * shard_width : (parallel.tp_rank + 1) * shard_width
            ].contiguous(),
            W.final_ln_gamma: torch.ones(
                hidden_size, dtype=torch.bfloat16, device="cuda"
            ),
        }
        model = object.__new__(KimiK3MtpModel)
        KimiK3Model.__init__(
            model,
            config,
            parallel,
            SimpleNamespace(weights=[], get_global_weight=weights.__getitem__),
            2,
            max_moe_tokens=8,
        )
        model.enorm = RMSNorm(weights[W.final_ln_gamma], config.layernorm_eps)
        model.hnorm = RMSNorm(weights[W.final_ln_gamma], config.layernorm_eps)
        # Select only the embedding contribution so zeroing it cannot be hidden
        # by the target hidden-state half of the actual MTP projection.
        model.eh_proj = CudaF16Linear(
            torch.cat(
                (
                    torch.eye(hidden_size, dtype=torch.bfloat16, device="cuda"),
                    torch.zeros(
                        (hidden_size, hidden_size), dtype=torch.bfloat16, device="cuda"
                    ),
                ),
                dim=0,
            )
        )
        return model, full_embedding

    def _k31_query_cp_target_parallel(self):
        parallel = ParallelismConfig()
        parallel.tp_size = parallel.world_size = parallel.local_world_size = 2
        parallel.ep_size = 2
        parallel.role_type = RoleType.PREFILL
        parallel.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
        parallel.prefill_cp_config.kv_cache_sharded = True
        parallel.prefill_cp_config.preserve_tp_layout = True
        return parallel

    def test_k31_query_cp_target_routes_draft_position_zero_through_global_sp(self):
        """The supported K3.1 draft configuration must bypass the CP helper branch."""
        from rtp_llm.models.kimi_k3.kimi_k31 import KimiK31Mtp

        self.assertTrue(torch.cuda.is_available(), "requires the CUDA CI worker")
        target = self._k31_query_cp_target_parallel()
        self.assertTrue(target.prefill_cp_config.is_enabled())
        self.assertTrue(target.prefill_cp_config.preserve_tp_layout)
        draft = KimiK31Mtp.speculative_parallelism_config(target)
        self.assertFalse(draft.prefill_cp_config.is_enabled())
        self.assertFalse(draft.prefill_cp_config.preserve_tp_layout)
        self.assertTrue(draft.prefill_cp_config.kv_cache_sharded)
        model, full_embedding = self._position_zero_projection_model(draft)
        self.assertFalse(model.prefill_query_cp)
        self.assertIsNone(model.dsa_workspace)
        self.assertIsNone(model._query_layout)
        inputs = SimpleNamespace(
            input_ids=torch.tensor([3, 4, 5, 0], dtype=torch.int32, device="cuda"),
            combo_position_ids=torch.tensor(
                [0, 1, 2, 0], dtype=torch.int32, device="cuda"
            ),
            input_hiddens=torch.zeros((4, 16), dtype=torch.bfloat16, device="cuda"),
            multimodal_inputs=SimpleNamespace(multimodal_features=[]),
        )
        embedding = torch.nn.functional.embedding(inputs.input_ids, full_embedding)
        expected = model.eh_proj(
            torch.cat(
                (model.enorm(embedding), model.hnorm(inputs.input_hiddens)), dim=-1
            )
        )[:2]

        def gather_hidden_shards(local):
            # Only replace the cross-rank transport on this one-GPU target;
            # embedding, SP slicing, normalization and projection run normally.
            torch.testing.assert_close(local, embedding[:, :8], rtol=0, atol=0)
            return torch.cat(embedding.split(8, dim=1), dim=0)

        with patch.object(
            model, "_gather_modeling_boundary", side_effect=gather_hidden_shards
        ) as gather:
            actual = model._project_local_mtp_input(inputs)
        gather.assert_called_once()
        self.assertGreater(torch.count_nonzero(actual[0]).item(), 0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0.015625)


    def test_prefill_sp_local_embedding_uses_all_to_all_for_tp4_and_tp8(self):
        """Prefill SP embedding exchanges only local rows via all_to_all (0-ULP exact)."""
        for tp_size in (4, 8):
            local_rows = 64
            physical_rows = tp_size * local_rows
            hidden_size = 32
            local_width = hidden_size // tp_size
            torch.manual_seed(1000 + tp_size)
            full_embedding = torch.randn(128, hidden_size, dtype=torch.bfloat16)
            ids = torch.randint(0, 128, (physical_rows,), dtype=torch.int32)
            input_hiddens = torch.randn(physical_rows, hidden_size, dtype=torch.bfloat16)
            expected_full_embed = torch.nn.functional.embedding(ids, full_embedding)

            # Precompute each rank's local hidden shard [tp_size, local_rows, local_width]
            all_send_shards = [
                expected_full_embed.narrow(1, r * local_width, local_width)
                .contiguous()
                .view(tp_size, local_rows, local_width)
                for r in range(tp_size)
            ]

            for rank in range(tp_size):
                with self.subTest(tp_size=tp_size, rank=rank):
                    model = object.__new__(KimiK3MtpModel)
                    nn.Module.__init__(model)
                    model.tp_size = tp_size
                    model.tp_rank = rank
                    model._query_layout = None
                    model.kv_cache = None
                    model.media_token_id = 7
                    local_weight = (
                        full_embedding.narrow(1, rank * local_width, local_width)
                        .contiguous()
                    )
                    model.embed_tokens = Embedding(
                        SimpleNamespace(),
                        SimpleNamespace(get_attn_tp_size=lambda tp=tp_size: tp),
                        local_weight,
                    )
                    model.enorm = nn.Identity()
                    model.hnorm = nn.Identity()
                    model.eh_proj = nn.Identity()
                    inputs = SimpleNamespace(
                        input_ids=ids,
                        combo_position_ids=torch.arange(physical_rows),
                        input_hiddens=input_hiddens,
                        multimodal_inputs=SimpleNamespace(multimodal_features=[]),
                    )

                    def embedding_kernel(output, tok_ids, weight, *_):
                        output.copy_(torch.nn.functional.embedding(tok_ids, weight))

                    def fake_all_to_all(send_tensor, r=rank):
                        self.assertEqual(
                            tuple(send_tensor.shape), (tp_size, local_rows, local_width)
                        )
                        torch.testing.assert_close(
                            send_tensor, all_send_shards[r], rtol=0, atol=0
                        )
                        return torch.stack(
                            [all_send_shards[src][r] for src in range(tp_size)], dim=0
                        ).contiguous()

                    with (
                        patch(
                            "rtp_llm.models_py.modules.base.common.embedding.rtp_llm_ops.embedding",
                            side_effect=embedding_kernel,
                        ),
                        patch.object(
                            model,
                            "_all_to_all_embedding_shards",
                            side_effect=fake_all_to_all,
                        ) as a2a,
                        patch.object(
                            model, "_gather_modeling_boundary"
                        ) as gather,
                    ):
                        actual = model._project_local_mtp_input(inputs)
                    a2a.assert_called_once()
                    gather.assert_not_called()
                    expected_local_e = expected_full_embed.narrow(
                        0, rank * local_rows, local_rows
                    )
                    expected_local_h = input_hiddens.narrow(
                        0, rank * local_rows, local_rows
                    )
                    expected = torch.cat((expected_local_e, expected_local_h), dim=-1)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_decode_collectives_retain_boundary_gather_for_mtp_embedding(self):
        """Decode path with Bf16TpCollectives must keep boundary gather even at local_rows>=64."""
        model = self._bf16_mtp_model()
        model.tp_size = 4
        model.tp_rank = 1
        model._query_layout = None
        model.layers[0].attention._mtp_bf16_collectives = object()
        model.embed_tokens = Embedding(
            SimpleNamespace(),
            SimpleNamespace(get_attn_tp_size=lambda: 4),
            torch.ones(16, 4, dtype=torch.bfloat16),
        )
        inputs = SimpleNamespace(
            input_ids=torch.zeros(256, dtype=torch.int32),
            multimodal_inputs=SimpleNamespace(multimodal_features=[]),
        )
        self.assertIsNone(model._embed_local_sp_inputs(inputs, 64))

    def test_prefill_sp_local_embedding_cuda_fused_rmsnorm_and_multimodal(self):
        """Real CUDA test: forward_local_sp + multimodal mask + fused_q_kv_rmsnorm == full gather."""
        self.assertTrue(torch.cuda.is_available(), "requires CUDA CI worker")
        tp_size = 8
        local_rows = 64
        physical_rows = tp_size * local_rows
        hidden_size = 64
        local_width = hidden_size // tp_size
        torch.manual_seed(20261205)
        full_embedding = torch.randn(
            128, hidden_size, device="cuda", dtype=torch.bfloat16
        )
        ids = torch.randint(0, 128, (physical_rows,), device="cuda", dtype=torch.int32)
        text_mask = torch.ones(physical_rows, device="cuda", dtype=torch.int32)
        text_mask[::17] = 0
        media_id = 11
        masked_ids = ids.masked_fill(text_mask == 0, media_id)
        input_hiddens = torch.randn(
            physical_rows, hidden_size, device="cuda", dtype=torch.bfloat16
        )
        expected_full_embed = torch.nn.functional.embedding(masked_ids, full_embedding)
        all_send_shards = [
            expected_full_embed.narrow(1, r * local_width, local_width)
            .contiguous()
            .view(tp_size, local_rows, local_width)
            for r in range(tp_size)
        ]

        rank = 5
        model = object.__new__(KimiK3MtpModel)
        nn.Module.__init__(model)
        model.tp_size = tp_size
        model.tp_rank = rank
        model._query_layout = None
        model.kv_cache = None
        model.media_token_id = media_id
        model.embed_tokens = Embedding(
            SimpleNamespace(),
            SimpleNamespace(get_attn_tp_size=lambda: tp_size),
            full_embedding.narrow(1, rank * local_width, local_width).contiguous(),
        )
        enorm_w = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
        hnorm_w = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
        model.enorm = RMSNorm(enorm_w, 1e-6)
        model.hnorm = RMSNorm(hnorm_w, 1e-6)
        model.eh_proj = nn.Identity()

        inputs = SimpleNamespace(
            input_ids=ids,
            combo_position_ids=torch.arange(physical_rows, device="cuda"),
            input_hiddens=input_hiddens,
            multimodal_inputs=SimpleNamespace(multimodal_features=[torch.zeros(1)]),
            embedding_inputs=SimpleNamespace(text_tokens_mask=text_mask),
        )

        def fake_all_to_all(send_tensor):
            torch.testing.assert_close(
                send_tensor, all_send_shards[rank], rtol=0, atol=0
            )
            return torch.stack(
                [all_send_shards[src][rank] for src in range(tp_size)], dim=0
            ).contiguous()

        with patch.object(
            model, "_all_to_all_embedding_shards", side_effect=fake_all_to_all
        ) as a2a:
            actual = model._project_local_mtp_input(inputs)
        a2a.assert_called_once()
        # Compare against reference fused_q_kv_rmsnorm on sliced full embedding
        from rtp_llm.models_py.triton_kernels.mla.rmsnorm import fused_q_kv_rmsnorm

        expected = fused_q_kv_rmsnorm(
            expected_full_embed.narrow(0, rank * local_rows, local_rows),
            input_hiddens.narrow(0, rank * local_rows, local_rows),
            enorm_w,
            hnorm_w,
            1e-6,
            packed_output=True,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


    def _make_sp_last_hidden_model(self, tp_size: int, tp_rank: int, norm_weight: torch.Tensor):
        model = self._bf16_mtp_model(device=str(norm_weight.device))
        model.tp_size = tp_size
        model.tp_rank = tp_rank
        model._query_layout = None
        model.norm = RMSNorm(norm_weight.clone(), 1e-6)
        return model

    def test_sp_last_hidden_only_matches_full_gather_tp4_and_tp8(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for tp_size, seq_len, row_indices in (
            (4, 256, [255]),
            (8, 512, [511]),
            (8, 512, [0, 63, 64, 200, 511]),
            # Padded SP layout: 100 valid tokens padded to 104 (local_rows=13, tp=8)
            (8, 104, [12, 49, 99]),
            (4, 100, [0, 24, 25, 74, 99]),
        ):
            torch.manual_seed(17 + tp_size + seq_len)
            hidden_size = 32
            local_rows = seq_len // tp_size
            full_recurrent = torch.randn(
                seq_len, hidden_size, dtype=torch.bfloat16, device=device
            )
            norm_weight = torch.randn(
                hidden_size, dtype=torch.bfloat16, device=device
            )
            last_rows = torch.tensor(row_indices, dtype=torch.int32, device=device)

            local_contribs = []
            for rank in range(tp_size):
                model = self._make_sp_last_hidden_model(tp_size, rank, norm_weight)
                captured = {}

                def fake_all_reduce(t, _cap=captured):
                    _cap["local"] = t.clone()
                    return t

                model._all_reduce_sp_last_hidden = fake_all_reduce
                shard = full_recurrent.narrow(0, rank * local_rows, local_rows)
                model._gather_sp_last_hidden(shard, last_rows)
                local_contribs.append(captured["local"])

            reduced = torch.stack(local_contribs, dim=0).sum(dim=0)
            expected_recurrent = full_recurrent.index_select(0, last_rows.to(torch.long))
            self.assertTrue(torch.equal(reduced, expected_recurrent))

            model0 = self._make_sp_last_hidden_model(tp_size, 0, norm_weight)
            model0._project_local_mtp_input = lambda _inputs: torch.empty(0, device=device)
            model0._forward_layers = lambda _h, _i, _f, **kw: full_recurrent.narrow(
                0, 0, local_rows
            )
            gather_called = {"n": 0}

            def fail_if_full_gather(t):
                gather_called["n"] += 1
                raise AssertionError("full _gather_modeling_boundary must be skipped")

            model0._gather_modeling_boundary = fail_if_full_gather
            model0._all_reduce_sp_last_hidden = lambda _local: reduced.clone()
            inp = SimpleNamespace(last_hidden_row_indexes=last_rows)
            out = model0.forward(inp)
            self.assertEqual(gather_called["n"], 0)
            self.assertTrue(out.is_last_hidden_only)
            self.assertTrue(torch.equal(out.mtp_target_hidden_states, expected_recurrent))
            self.assertTrue(torch.equal(out.hidden_states, model0.norm(expected_recurrent)))

    def test_sp_last_hidden_only_falls_back_when_unset_or_decode_collectives(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        hidden_size = 16
        seq_len = 32
        tp_size = 4
        local_rows = seq_len // tp_size
        full_recurrent = torch.randn(
            seq_len, hidden_size, dtype=torch.bfloat16, device=device
        )
        norm_weight = torch.ones(hidden_size, dtype=torch.bfloat16, device=device)

        for reason, inp, with_collectives in (
            ("no_indexes", SimpleNamespace(last_hidden_row_indexes=None), False),
            (
                "empty_indexes",
                SimpleNamespace(
                    last_hidden_row_indexes=torch.empty(0, dtype=torch.int32, device=device)
                ),
                False,
            ),
            (
                "decode_collectives",
                SimpleNamespace(
                    last_hidden_row_indexes=torch.tensor([31], dtype=torch.int32, device=device)
                ),
                True,
            ),
        ):
            model = self._make_sp_last_hidden_model(tp_size, 0, norm_weight)
            model._project_local_mtp_input = lambda _inputs: torch.empty(0, device=device)
            model._forward_layers = lambda _h, _i, _f, **kw: full_recurrent.narrow(
                0, 0, local_rows
            )
            if with_collectives:
                model.layers[0].attention._mtp_bf16_collectives = object()
            gathered = {"called": False}

            def mock_gather(_t):
                gathered["called"] = True
                return full_recurrent

            model._gather_modeling_boundary = mock_gather
            out = model.forward(inp)
            self.assertTrue(gathered["called"], f"Expected full gather fallback for {reason}")
            self.assertFalse(out.is_last_hidden_only, f"Unexpected last_hidden_only for {reason}")
            self.assertEqual(out.hidden_states.shape, (seq_len, hidden_size))

    def test_cp_zigzag_to_sp_local_matches_full_allgather_tp2_tp4_tp8(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        def build_zigzag_cp_layout(seq_lens: list[int], cp_size: int):
            chunk_lens = []
            pad_lens = []
            for sl in seq_lens:
                unit = 2 * cp_size
                padded = ((sl + unit - 1) // unit) * unit
                chunk_lens.append(padded // cp_size)
                pad_lens.append(padded - sl)
            total_chunk = sum(chunk_lens)
            qkv = torch.empty((cp_size, total_chunk), dtype=torch.int32)
            chunk_off = 0
            seq_off = 0
            for cl in chunk_lens:
                pair = cl // 2
                qkv_len = cl * cp_size
                for r in range(cp_size):
                    even_s = r * pair + seq_off
                    odd_s = qkv_len - pair * (r + 1) + seq_off
                    qkv[r, chunk_off : chunk_off + pair] = torch.arange(even_s, even_s + pair, dtype=torch.int32)
                    qkv[r, chunk_off + pair : chunk_off + 2 * pair] = torch.arange(odd_s, odd_s + pair, dtype=torch.int32)
                chunk_off += cl
                seq_off += qkv_len
            flat = qkv.reshape(-1)
            restore = torch.empty_like(flat)
            restore[flat.to(torch.long)] = torch.arange(flat.numel(), dtype=torch.int32)
            mask = torch.ones(flat.numel(), dtype=torch.int32)
            off = 0
            for cl, pl in zip(chunk_lens, pad_lens):
                padded = cl * cp_size
                if pl > 0:
                    mask[off + padded - pl : off + padded] = 0
                off += padded
            return restore, mask, total_chunk

        for label, tp_size, seq_lens in (
            ("fast_tp2_single", 2, [64]),
            ("fast_tp4_single", 4, [256]),
            ("fast_tp8_single", 8, [512]),
            ("general_tp8_unaligned_single", 8, [100]),
            ("general_tp4_multi_req_padded", 4, [17, 64, 33]),
            ("general_tp8_multi_req_padded", 8, [1, 19, 128, 77, 5]),
        ):
            torch.manual_seed(99 + tp_size + sum(seq_lens))
            hidden_size = 24
            valid_tokens = sum(seq_lens)
            restore_cpu, mask_cpu, chunk_len = build_zigzag_cp_layout(seq_lens, tp_size)
            cp_ranks = [
                torch.randn(chunk_len, hidden_size, dtype=torch.bfloat16, device=device)
                for _ in range(tp_size)
            ]
            all_hidden = torch.cat(cp_ranks, dim=0)
            valid_idx = torch.nonzero(mask_cpu, as_tuple=False).squeeze(-1)
            combined_idx = restore_cpu.index_select(0, valid_idx).to(device=device, dtype=torch.long)
            global_hidden = all_hidden.index_select(0, combined_idx)
            sp_padded = ((valid_tokens + tp_size - 1) // tp_size) * tp_size
            sp_local_rows = sp_padded // tp_size
            if sp_padded > valid_tokens:
                global_padded = torch.cat(
                    [global_hidden, torch.zeros(sp_padded - valid_tokens, hidden_size, dtype=torch.bfloat16, device=device)],
                    dim=0,
                )
            else:
                global_padded = global_hidden

            recorded_sends = [None] * tp_size
            recorded_send_splits = [None] * tp_size
            recorded_recv_splits = [None] * tp_size
            actual_lens = torch.tensor(seq_lens, dtype=torch.int32)

            models = [self._bf16_mtp_model(device=device) for _ in range(tp_size)]
            for r, m in enumerate(models):
                m.tp_size = tp_size
                m.tp_rank = r
                m._query_layout = None

                def capture_a2a(recv_buf, send_buf, recv_splits, send_splits, _r=r):
                    recorded_sends[_r] = send_buf.clone()
                    recorded_send_splits[_r] = list(send_splits)
                    recorded_recv_splits[_r] = list(recv_splits)
                    return recv_buf

                m._all_to_all_cp_to_sp = capture_a2a
                m.restore_cp_hidden_to_sp_local(
                    cp_ranks[r], restore_cpu, mask_cpu, valid_tokens, actual_lens
                )

            for s_r in range(tp_size):
                for d_r in range(tp_size):
                    self.assertEqual(
                        recorded_send_splits[s_r][d_r],
                        recorded_recv_splits[d_r][s_r],
                        f"{label}: split mismatch s={s_r} d={d_r}",
                    )

            send_chunks = [
                torch.split(recorded_sends[r], recorded_send_splits[r], dim=0)
                for r in range(tp_size)
            ]
            for r, m in enumerate(models):
                def exec_a2a(recv_buf, send_buf, recv_splits, send_splits, _r=r):
                    parts = [send_chunks[src][_r] for src in range(tp_size)]
                    cat = torch.cat(parts, dim=0) if parts else recv_buf.new_empty((0, hidden_size))
                    recv_buf.copy_(cat)
                    return recv_buf

                m._all_to_all_cp_to_sp = exec_a2a
                got = m.restore_cp_hidden_to_sp_local(
                    cp_ranks[r], restore_cpu, mask_cpu, valid_tokens, actual_lens
                )
                expected = global_padded.narrow(0, r * sp_local_rows, sp_local_rows)
                self.assertEqual(tuple(got.shape), (sp_local_rows, hidden_size), label)
                self.assertTrue(torch.equal(got, expected), f"{label} rank={r} mismatch!")

if __name__ == "__main__":
    unittest.main()
