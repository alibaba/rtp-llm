"""GLM DSpark decoder using the engine's committed-context KV cache."""

import copy
import logging
from types import SimpleNamespace
from typing import Any, Optional, Tuple

import torch
from rtp_llm.device.device_type import is_hip
from rtp_llm.models_py.model_desc.block_map import select_block_map_for_layer
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import (
    CausalAttention,
    DenseMLP,
    Embedding,
    LinearFactory,
    RMSNorm,
)
from rtp_llm.models_py.modules.factory.attention.common import (
    create_write_cache_store_impl,
)
from rtp_llm.models_py.modules.hybrid.gated_residual import (
    GatedResidual,
    inject_into_residual,
)
from rtp_llm.models_py.speculative.dspark_proposer_mixin import (
    DSparkProposerMixin,
    device_metadata_tensor,
    optional_tensor,
)
from rtp_llm.models_py.triton_kernels.common.dflash_attention import (
    DFlashCacheLayout,
    dflash_write_paged_kv,
)
from rtp_llm.ops import KvCacheDataType, RoleType
from rtp_llm.ops.compute_ops import PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W
from torch import nn

from .commit_kv import can_use_fused_commit_kv, fused_commit_kv
from .context import _RopePositions, _TorchMhaRotaryEmbeddingOp
from .convolution import DraftBlockConvolution


def _mixer(weights, prefix, config, *, final=False):
    raw = config.glm53_dspark_config
    return GatedResidual(
        weights[prefix + ".hc_norm.weight"],
        weights[prefix + ".input_mix_weight_down.weight"],
        weights[prefix + ".input_mix_weight_up.weight"],
        None if final else weights[prefix + ".block_inject_weight.weight"],
        hc_mult=int(raw["hc_count"]),
        norm_eps=config.layernorm_eps,
    )


def _is_prefill_role(parallelism_config) -> bool:
    role_type = getattr(parallelism_config, "role_type", None)
    return (
        role_type == RoleType.PREFILL
        or str(role_type).upper().rsplit(".", 1)[-1] == "PREFILL"
    )


class Glm53DSparkLayer(nn.Module):
    def __init__(self, config, parallelism, index, weights, hw_kernel_config=None):
        super().__init__()
        prefix = f"layers.{index}."
        raw = config.glm53_dspark_config
        self.attn_mixer = _mixer(weights, prefix + "attn_hyper_connection", config)
        self.mlp_mixer = _mixer(weights, prefix + "mlp_hyper_connection", config)
        self.self_attn = CausalAttention(
            config.getAttentionConfigs(parallelism.get_attn_tp_size()),
            parallelism,
            weights,
            config.layernorm_eps,
            None,
            hw_kernel_config,
            index,
        )
        self.mlp = DenseMLP(
            config.activation_type, parallelism, weights, None, hw_kernel_config
        )

        def convolution(name):
            return DraftBlockConvolution(
                weights[prefix + name + ".base_kernel"],
                weights[prefix + name + ".kernel_projection.weight"],
                int(raw["block_size"]),
                int(raw["conv_group_size"]),
            )

        self.attention_conv = convolution("attention_conv")
        self.mlp_conv = convolution("mlp_conv")

    def forward_step(
        self,
        residual: torch.Tensor,
        pending_out: Optional[torch.Tensor],
        pending_injection: Optional[torch.Tensor],
        fmha_impl,
        kv_cache,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one layer, fusing previous residual injection with attn_mixer norm."""
        if pending_out is not None and pending_injection is not None:
            mixed, residual, injection = self.attn_mixer.forward_with_injection(
                residual, pending_out, pending_injection
            )
        else:
            mixed, residual, injection = self.attn_mixer(residual)
        mixed, output_kernel = self.attention_conv.prepare(mixed)
        mixed = self.self_attn(mixed, fmha_impl, kv_cache)
        mixed = self.attention_conv.finish(mixed, output_kernel)
        mixed, residual, injection = self.mlp_mixer.forward_with_injection(
            residual, mixed, injection
        )
        mixed, output_kernel = self.mlp_conv.prepare(mixed)
        mixed = self.mlp_conv.finish(self.mlp(mixed), output_kernel)
        return residual, mixed, injection

    def forward(self, hidden, fmha_impl, kv_cache):
        residual, mixed, injection = self.forward_step(
            hidden, None, None, fmha_impl, kv_cache
        )
        return inject_into_residual(residual, mixed, injection)


class Glm53DSparkModel(DSparkProposerMixin, GptModelBase):
    """Reuse DSpark cache/metadata while owning the GLM draft backbone.

    Context features bypass the draft convolutions and hyper-connections.
    Proposal rows occupy the scratch tail after the committed prefix; the next
    commit replaces accepted rows with target-derived K/V before another round.
    """

    # Neither Propose nor Commit consumes host context_total_kv_length. Opting
    # into device-only attention metadata avoids prefix_lengths.sum().item()
    # stream syncs in PyWrappedModel and lets device-only backends (Commit stub
    # and SM90 FA3 short-graph Propose) run without host mirror D2H copies.
    supports_device_only_attention_metadata = True
    supports_device_only_commit_metadata = True

    def __init__(
        self,
        config,
        parallelism_config,
        weights,
        max_generate_batch_size,
        quant_config=None,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        if quant_config is not None:
            raise NotImplementedError("GLM DSpark requires BF16 draft weights")
        if config.attn_config.kv_cache_dtype == KvCacheDataType.FP8 and is_hip():
            raise NotImplementedError("GLM DSpark FP8 KV cache requires CUDA")
        if parallelism_config.pp_size != 1:
            raise NotImplementedError("GLM DSpark requires PP=1")
        self._commit_only_prefill = _is_prefill_role(parallelism_config)
        cp = getattr(parallelism_config, "prefill_cp_config", None)
        cp_enabled = cp is not None and bool(cp.is_enabled())
        if cp_enabled and not self._commit_only_prefill:
            raise NotImplementedError("GLM DSpark prefill CP requires RoleType.PREFILL")
        raw = config.glm53_dspark_config
        if not raw:
            raise ValueError("GLM DSpark requires its checkpoint configuration")
        if int(config.gen_num_per_cycle) != int(raw["block_size"]):
            raise ValueError(
                "GLM DSpark proposal width must equal checkpoint block_size"
            )
        if not config.dspark_sample_from_anchor:
            raise ValueError("GLM DSpark samples the anchor slot")
        GptModelBase.__init__(
            self,
            config,
            parallelism_config,
            weights,
            max_generate_batch_size,
            fmha_config,
            py_hw_kernel_config,
        )
        self.max_generate_batch_size = max_generate_batch_size
        self.hc_count = int(raw["hc_count"])
        self.tp_size = int(getattr(parallelism_config, "tp_size", 1) or 1)
        self.tp_rank = int(getattr(parallelism_config, "tp_rank", 0) or 0)
        self._dspark_commit_cp_enabled = cp_enabled and self.tp_size > 1
        self._dspark_kv_cache_sharded = (
            bool(getattr(cp, "kv_cache_sharded", False))
            if self._dspark_commit_cp_enabled
            else False
        )
        self._commit_cache_ptrs_key: Optional[Tuple[int, ...]] = None
        self._commit_cache_ptrs: Optional[torch.Tensor] = None

        self._init_glm53_dspark_context(
            config, parallelism_config, weights, py_hw_kernel_config
        )
        self._dspark_confidence_enabled = (
            bool(config.dspark_confidence_enabled) and not self._commit_only_prefill
        )

        if self._commit_only_prefill:
            logging.info(
                "[Glm53DSparkModel] PREFILL role: enabling commit-only draft path"
            )
            self.embed_tokens = None
            self.layers = nn.ModuleList()
            self.final_mixer = None
            return

        self.embed_tokens = Embedding(
            config, parallelism_config, weights.get_global_weight(W.embedding)
        )
        self.layers = nn.ModuleList(
            Glm53DSparkLayer(
                config,
                parallelism_config,
                idx,
                weights.weights[idx],
                py_hw_kernel_config,
            )
            for idx in range(self.layer_num)
        )
        self.final_mixer = _mixer(weights.global_weights, "norm", config, final=True)
        if self._dspark_confidence_enabled:
            confidence_weight = weights.get_global_weight(W.dspark_confidence_head)
            confidence_bias = weights.get_global_weight("confidence_head.proj.bias")
            expected_shape = (1, config.hidden_size + config.dspark_markov_rank)
            if (
                tuple(confidence_weight.shape) != expected_shape
                or confidence_weight.dtype != torch.float32
                or tuple(confidence_bias.shape) != (1,)
            ):
                raise ValueError(
                    "GLM DSpark confidence requires FP32 weight "
                    f"{expected_shape} and bias [1]"
                )
            self._dspark_confidence_hidden_weight = confidence_weight[
                :, : config.hidden_size
            ].contiguous()
            self._dspark_confidence_bias = confidence_bias.float().contiguous()

    def clone_for_cuda_graph(self) -> "Glm53DSparkModel":
        """Share immutable BF16 weights and the KV arena, isolate runtime state.

        Proposal and commit own separate PyWrappedModel/CUDA graph instances.
        Reinitializing the base avoids copying populated FMHA/aux-state caches;
        rebuilding the full draft would unnecessarily duplicate merged weights.
        """
        clone = object.__new__(type(self))
        GptModelBase.__init__(
            clone,
            self.config,
            self.parallelism_config,
            self.weight,
            self.max_generate_batch_size,
            self.fmha_config,
            self.py_hw_kernel_config,
        )
        for name in (
            "max_generate_batch_size",
            "micro_batch_size",
            "device_type",
            "hc_count",
            "tp_size",
            "tp_rank",
            "_commit_only_prefill",
            "_dspark_commit_cp_enabled",
            "_dspark_kv_cache_sharded",
            "_dspark_confidence_enabled",
            "attn_configs",
            "_stacked_k_norm_gamma",
        ):
            setattr(clone, name, getattr(self, name))
        clone.kv_cache = self.kv_cache
        clone.init_dspark_proposer(
            width=self._dspark_width,
            query_width=self._dspark_query_width,
            noise_token_id=self._dspark_noise_token_id,
            aux_feature_dim=self._dspark_aux_feature_dim,
            hidden_dim=self._dspark_hidden_dim,
        )

        def clone_module(module):
            if module is None:
                return None
            result = copy.copy(module)
            if isinstance(module, nn.Module):
                # Module wrappers, hook registries and child registries belong
                # to the clone. Weight tensors (including merged read-only
                # projections and convolution kernels) retain their storage.
                for key, value in module.__dict__.items():
                    if isinstance(value, dict):
                        result.__dict__[key] = value.copy()
                result._modules = {
                    key: clone_module(child) for key, child in module._modules.items()
                }
            if isinstance(module, GatedResidual):
                counters = module._persistent_counters
                result._persistent_counters = (
                    torch.zeros_like(counters) if counters is not None else None
                )
            return result

        for name in (
            "embed_tokens",
            "layers",
            "final_mixer",
            "fc",
            "hidden_norm",
            "context_k_norms",
            "context_kv_projection",
        ):
            setattr(clone, name, clone_module(getattr(self, name)))
        clone.context_rope = clone_module(self.context_rope)
        if hasattr(clone.context_rope, "params"):
            clone.context_rope.params = None
        clone._commit_cache_ptrs = None
        clone._commit_cache_ptrs_key = None
        if self._dspark_confidence_enabled:
            clone._dspark_confidence_hidden_weight = (
                self._dspark_confidence_hidden_weight
            )
            clone._dspark_confidence_bias = self._dspark_confidence_bias
        clone.train(self.training)
        return clone

    def _init_glm53_dspark_context(
        self, config, parallelism_config, weights, py_hw_kernel_config
    ) -> None:
        """Initialize the context commit projections (works for both full and commit-only)."""
        proposal_width = int(config.gen_num_per_cycle)
        query_width = proposal_width + int(not config.dspark_sample_from_anchor)
        self.init_dspark_proposer(
            width=proposal_width,
            query_width=query_width,
            noise_token_id=config.dspark_noise_token_id,
            aux_feature_dim=len(config.dspark_target_layer_ids) * config.hidden_size,
            hidden_dim=config.hidden_size,
        )
        self.attn_configs = config.getAttentionConfigs(
            parallelism_config.get_attn_tp_size()
        )
        if self.attn_configs.is_causal:
            raise ValueError("GLM DSpark proposal attention must be non-causal")
        self.fc = LinearFactory.create_linear_from_weights(
            weights.global_weights, W.dspark_fc_w
        )
        self.hidden_norm = RMSNorm(
            weights.get_global_weight(W.dspark_hidden_norm_gamma),
            eps=config.layernorm_eps,
        )

        heads = self.attn_configs.head_num
        head_dim = self.attn_configs.size_per_head
        q_cols = heads * head_dim
        context_kv_weights = []
        k_norm_gammas = []
        self.context_k_norms = nn.ModuleList()
        for layer_weights in weights.weights[: self.layer_num]:
            if "dspark_context_kv_w" in layer_weights:
                context_kv_weights.append(layer_weights["dspark_context_kv_w"])
            else:
                qkv = layer_weights[W.attn_qkv_w]
                context_kv_weights.append(qkv[:, q_cols:])
            k_gamma = layer_weights[W.k_ln_gamma]
            k_norm_gammas.append(k_gamma)
            self.context_k_norms.append(RMSNorm(k_gamma, eps=config.layernorm_eps))
        self.context_kv_projection = LinearFactory.create_linear(
            torch.cat(context_kv_weights, dim=1),
            None,
            None,
            None,
            py_hw_kernel_config,
        )
        self._stacked_k_norm_gamma = (
            torch.stack(
                [g.reshape(head_dim) for g in k_norm_gammas], dim=0
            ).contiguous()
            if k_norm_gammas
            else None
        )

        if is_hip():
            self.context_rope = _TorchMhaRotaryEmbeddingOp(self.attn_configs)
        else:
            from rtp_llm.models_py.modules.factory.attention.cuda_impl.flashinfer_rotary_emb import (
                MhaRotaryEmbeddingOp,
            )

            self.context_rope = MhaRotaryEmbeddingOp(self.attn_configs)

    def _forward_device(self) -> torch.device:
        if self.embed_tokens is not None:
            return self.embed_tokens.weight.device
        return self.hidden_norm.weight.device

    @staticmethod
    def _make_commit_fmha_stub() -> Any:
        return SimpleNamespace(
            prepare_cuda_graph=lambda _attention_inputs: None,
            support_cuda_graph=lambda: True,
            cuda_graph_uses_device_metadata=True,
            cuda_graph_preparation_in_graph=True,
        )

    def prepare_commit_fmha_impl(
        self, inputs: PyModelInputs, is_cuda_graph: bool = False
    ) -> Any:
        """Commit never calls FMHA; avoid allocating/refreshing unused backends."""
        del inputs
        if not is_cuda_graph:
            return None
        return self._make_commit_fmha_stub()

    def prepare_fmha_impl(
        self, inputs: PyModelInputs, is_cuda_graph: bool = False
    ) -> Any:
        if self._commit_only_prefill:
            return self.prepare_commit_fmha_impl(inputs, is_cuda_graph=is_cuda_graph)
        return super().prepare_fmha_impl(inputs, is_cuda_graph=is_cuda_graph)

    def compute_draft_outputs(self, hidden: torch.Tensor) -> PyModelOutputs:
        outputs = super().compute_draft_outputs(hidden)
        if self._dspark_confidence_enabled:
            # GLM's head consumes the final mixer output, unlike V4.1's
            # pre-norm head. The sampler adds the previous sampled token's
            # Markov contribution and BF16 output rounding before sigmoid.
            outputs.dspark_confidence_hidden_logits = torch.nn.functional.linear(
                outputs.hidden_states.float(),
                self._dspark_confidence_hidden_weight,
                self._dspark_confidence_bias,
            )
        return outputs

    def dspark_empty_outputs(
        self, batch_size: int, device: torch.device
    ) -> PyModelOutputs:
        outputs = super().dspark_empty_outputs(batch_size, device)
        if self._dspark_confidence_enabled:
            outputs.dspark_confidence_hidden_logits = torch.zeros(
                (batch_size * self._dspark_query_width, 1),
                dtype=torch.float32,
                device=device,
            )
        return outputs

    def map_commit_rows(
        self,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        committed_ends: torch.Tensor,
        row_count: int,
        inputs: PyModelInputs,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        """Map CP zigzag rank-local target features back to (req_id, global_pos)."""
        attention_inputs = self.dspark_attention_inputs(inputs)
        cp_info = getattr(attention_inputs, "context_parallel_info", None)
        if not getattr(self, "_dspark_commit_cp_enabled", False) or cp_info is None:
            return super().map_commit_rows(
                starts, lengths, committed_ends, row_count, inputs
            )
        padding_mask = optional_tensor(
            getattr(cp_info, "prefill_qkv_padding_mask", None)
        )
        if padding_mask is None or int(padding_mask.numel()) == 0:
            return super().map_commit_rows(
                starts, lengths, committed_ends, row_count, inputs
            )
        from rtp_llm.models_py.modules.dsv4.cp import build_cp_context

        device = committed_ends.device
        prefix_lengths = device_metadata_tensor(attention_inputs, "prefix_lengths")
        cp_ctx = build_cp_context(
            cp_info,
            self.tp_size,
            self.tp_rank,
            row_count,
            device,
            position_offset=prefix_lengths if prefix_lengths is not None else 0,
            kv_cache_sharded=self._dspark_kv_cache_sharded,
        )
        positions = cp_ctx.global_positions
        valid = cp_ctx.local_is_real.to(positions.device)
        req = cp_ctx.req_id_per_token
        if req is None:
            req = torch.zeros_like(valid, dtype=torch.int32)
        req32 = req.to(device=positions.device, dtype=torch.int32)
        pos32 = positions.to(torch.int32)
        req32 = torch.where(valid, req32, torch.full_like(req32, -1))
        pos32 = torch.where(valid, pos32, torch.full_like(pos32, -1))
        return req32.contiguous(), pos32.contiguous(), cp_ctx

    def _get_commit_cache_ptrs(
        self, caches: list[torch.Tensor], device: torch.device
    ) -> torch.Tensor:
        key = tuple(c.data_ptr() for c in caches)
        if (
            getattr(self, "_commit_cache_ptrs_key", None) != key
            or getattr(self, "_commit_cache_ptrs", None) is None
        ):
            self._commit_cache_ptrs = torch.tensor(
                key, dtype=torch.int64, device=device
            )
            self._commit_cache_ptrs_key = key
        return self._commit_cache_ptrs

    @staticmethod
    def _map_cp_sharded_commit_targets(
        req_ids: torch.Tensor,
        positions: torch.Tensor,
        block_table: torch.Tensor,
        *,
        kernel_tokens_per_block: int,
        owner_tokens_per_block: int,
        cp_size: int,
        cp_rank: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project global (req_id, pos) onto rank-local PageRR write targets."""
        kernel_tpb = int(kernel_tokens_per_block)
        owner_tpb = (
            int(owner_tokens_per_block) if owner_tokens_per_block > 0 else kernel_tpb
        )
        if kernel_tpb <= 0 or owner_tpb <= 0 or owner_tpb % kernel_tpb != 0:
            raise ValueError(
                f"owner_tokens_per_block ({owner_tpb}) must be a positive multiple "
                f"of kernel_tokens_per_block ({kernel_tpb})"
            )
        bpk = owner_tpb // kernel_tpb
        table_rows = int(block_table.shape[0])
        table_cols = int(block_table.shape[1])
        if table_rows == 0 or table_cols == 0:
            return torch.full_like(req_ids, -1), torch.full_like(positions, -1)

        req64 = req_ids.to(torch.int64)
        pos64 = positions.to(torch.int64)
        valid = (req64 >= 0) & (req64 < table_rows) & (pos64 >= 0)
        safe_pos = torch.where(valid, pos64, torch.zeros_like(pos64))
        owner_block = safe_pos // owner_tpb
        owned = (owner_block % int(cp_size)) == int(cp_rank)
        local_owner_block = owner_block // int(cp_size)
        kernel_in_owner = (safe_pos % owner_tpb) // kernel_tpb
        local_kernel_col = local_owner_block * bpk + kernel_in_owner
        valid = valid & owned & (local_kernel_col < table_cols)

        safe_req = torch.where(valid, req64, torch.zeros_like(req64))
        safe_col = torch.where(
            valid, local_kernel_col, torch.zeros_like(local_kernel_col)
        )
        block_id = block_table[safe_req, safe_col]
        valid = valid & (block_id > 0)

        local_write_pos = (local_kernel_col * kernel_tpb + (safe_pos % kernel_tpb)).to(
            positions.dtype
        )
        write_req_ids = torch.where(
            valid, req_ids, torch.full_like(req_ids, -1)
        ).contiguous()
        write_positions = torch.where(
            valid, local_write_pos, torch.full_like(positions, -1)
        ).contiguous()
        return write_req_ids, write_positions

    def commit_feature_rows(
        self,
        main_x,
        context_req_ids,
        context_positions,
        committed_ends,
        inputs,
        commit_ctx=None,
    ):
        # The row mapping marks rows outside live windows with -1. They must
        # never write a real request's cache page, including during graph replay.
        table = self._block_table(inputs)
        hidden = self.hidden_norm(main_x)
        if commit_ctx is not None:
            # GLM 5.3's 8-layer stacked KV (16384) is wider than hidden (6144),
            # so norm-then-gather-then-project transmits 2.67x less over NVLink
            # than proj-then-gather while preserving rank-local fc reduction.
            from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

            hidden = all_gather(hidden.contiguous(), group=Group.TP)
            context_req_ids = all_gather(context_req_ids.contiguous(), group=Group.TP)
            context_positions = all_gather(
                context_positions.contiguous(), group=Group.TP
            )
        head_dim = self.attn_configs.size_per_head
        kv_heads = self.attn_configs.kv_head_num
        rows = int(hidden.shape[0])
        if (
            int(context_req_ids.numel()) != rows
            or int(context_positions.numel()) != rows
        ):
            raise ValueError(
                "GLM DSpark commit row metadata mismatch: "
                f"hidden_rows={rows}, req_ids={int(context_req_ids.numel())}, "
                f"positions={int(context_positions.numel())}"
            )
        projected_kv = self.context_kv_projection(hidden)
        expected_kv_width = self.layer_num * 2 * kv_heads * head_dim
        if (
            projected_kv.ndim != 2
            or int(projected_kv.shape[0]) != rows
            or int(projected_kv.shape[1]) != expected_kv_width
        ):
            raise ValueError(
                "GLM DSpark commit KV projection shape mismatch: "
                f"got {tuple(projected_kv.shape)}, expected ({rows}, {expected_kv_width})"
            )
        all_kv = projected_kv.view(rows, self.layer_num, 2, kv_heads, head_dim)
        caches = [
            self.kv_cache.get_layer_cache(index).kv_cache_base
            for index in range(self.layer_num)
        ]
        write_req_ids = context_req_ids
        write_positions = context_positions
        if (
            commit_ctx is not None
            and getattr(self, "_dspark_kv_cache_sharded", False)
            and self.tp_size > 1
        ):
            kernel_tpb = (
                int(caches[0].shape[3])
                if caches and caches[0].ndim >= 4
                else int(self.attn_configs.kernel_tokens_per_block)
            )
            owner_tpb = int(
                getattr(self.attn_configs, "tokens_per_block", kernel_tpb) or kernel_tpb
            )
            write_req_ids, write_positions = self._map_cp_sharded_commit_targets(
                context_req_ids,
                context_positions,
                table,
                kernel_tokens_per_block=kernel_tpb,
                owner_tokens_per_block=owner_tpb,
                cp_size=self.tp_size,
                cp_rank=self.tp_rank,
            )
        cos_sin_cache = getattr(self.context_rope, "cos_sin_cache", None)
        rope_config = getattr(self.attn_configs, "rope_config", None)
        rope_dim = (
            int(getattr(rope_config, "dim", head_dim)) if rope_config else head_dim
        )
        stacked_k_norm = getattr(self, "_stacked_k_norm_gamma", None)
        if can_use_fused_commit_kv(
            all_kv,
            stacked_k_norm,
            cos_sin_cache,
            caches,
            table,
            write_req_ids,
            context_positions,
            rope_dim,
            write_positions=write_positions,
        ):
            cache_ptrs = self._get_commit_cache_ptrs(caches, all_kv.device)
            fused_commit_kv(
                all_kv,
                stacked_k_norm,
                cos_sin_cache,
                cache_ptrs,
                caches[0],
                table,
                write_req_ids,
                context_positions,
                rope_dim=rope_dim,
                eps=float(getattr(self.config, "layernorm_eps", 1e-5)),
                write_positions=write_positions,
            )
        else:
            safe_positions = context_positions.clamp_min(0)
            dummy_q = hidden.new_zeros((hidden.shape[0], 1, head_dim))
            layout = DFlashCacheLayout.CUDA
            if is_hip():
                vectorized = self.fmha_config is None or self.fmha_config.use_asm_pa
                layout = (
                    DFlashCacheLayout.AITER_VECTOR
                    if vectorized
                    else DFlashCacheLayout.AITER
                )
            for index in range(self.layer_num):
                key, value = all_kv[:, index].unbind(1)
                key = self.context_k_norms[index](key.reshape(-1, head_dim)).view(
                    -1, kv_heads, head_dim
                )
                self.context_rope._apply_rope(
                    dummy_q, key, _RopePositions(safe_positions)
                )
                dflash_write_paged_kv(
                    key,
                    value,
                    caches[index],
                    table,
                    write_req_ids,
                    write_positions,
                    cache_layout=layout,
                )
        writer = create_write_cache_store_impl(
            self.dspark_attention_inputs(inputs), self.kv_cache
        )
        if writer is not None:
            for index in range(self.layer_num):
                writer(self.kv_cache.get_layer_cache(index))

    def _forward_query_hidden(self, inputs, fmha_impl, query_ids):
        if getattr(self, "_commit_only_prefill", False):
            raise RuntimeError(
                "GLM DSpark PREFILL commit-only worker cannot execute proposals"
            )
        if query_ids.numel() == 0:
            return self.embed_tokens.weight.new_empty((0, self.config.hidden_size))
        hidden = self.embed_tokens(query_ids.reshape(-1))
        # Flatten stream-major [rows, hc_count, hidden_size], matching training.
        hidden = hidden.unsqueeze(-2).expand(-1, self.hc_count, -1).flatten(-2)
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)
        residual = hidden
        pending_out = None
        pending_injection = None
        for index, layer in enumerate(self.layers):
            select_block_map_for_layer(inputs.attention_inputs, index)
            residual, pending_out, pending_injection = layer.forward_step(
                residual,
                pending_out,
                pending_injection,
                fmha_impl,
                self.kv_cache.get_layer_cache(index),
            )
        if pending_out is not None and pending_injection is not None:
            return self.final_mixer.forward_with_injection(
                residual, pending_out, pending_injection
            )[0]
        return self.final_mixer(residual)[0]

    def cuda_graph_input_hidden_size(self) -> int:
        return self._dspark_aux_feature_dim

    def combine_hidden_states(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc(features)

    def _block_table(self, inputs: PyModelInputs) -> torch.Tensor:
        attention = self.dspark_attention_inputs(inputs)
        table = attention.kv_cache_kernel_block_id_device
        if table is None or table.numel() == 0:
            table = attention.kv_cache_kernel_block_id.to(
                device=self._forward_device(), non_blocking=True
            )
        return table[0] if table.dim() == 3 else table

    def forward_query_block(
        self,
        query_ids: torch.Tensor,
        query_positions: torch.Tensor,
        prefix_lengths: torch.Tensor,
        active_requests: torch.Tensor,
        inputs: PyModelInputs,
        fmha_impl: Any,
    ) -> torch.Tensor:
        del prefix_lengths, active_requests

        # The target owns the engine input geometry, so an MRoPE target can
        # publish three position ids per token into the shared attention input.
        # This GLM draft uses scalar RoPE. The FMHA implementation has already
        # retained the shared tensor during prepare_fmha_impl(), therefore rebind
        # is too late here: update the consumed prefix in-place for the duration
        # of the draft layers, then restore it for the target verify path.
        attention = self.dspark_attention_inputs(inputs)
        position_ids = getattr(attention, "combo_position_ids", None)
        restore_position_ids = None
        position_slice = None
        draft_positions = query_positions.reshape(-1)
        if (
            isinstance(position_ids, torch.Tensor)
            and position_ids.numel() > 0
            and draft_positions.numel() > 0
        ):
            if (
                position_ids.dim() != 1
                or position_ids.numel() < draft_positions.numel()
            ):
                raise RuntimeError(
                    "GLM DSpark position ids must be a flat buffer with at least "
                    f"one entry per query token: got shape={tuple(position_ids.shape)}, "
                    f"query_tokens={draft_positions.numel()}"
                )
            position_slice = position_ids.narrow(0, 0, draft_positions.numel())
            restore_position_ids = position_slice.clone()
            position_slice.copy_(
                draft_positions.to(
                    device=position_ids.device,
                    dtype=position_ids.dtype,
                )
            )

        try:
            return self._forward_query_hidden(inputs, fmha_impl, query_ids)
        finally:
            if restore_position_ids is not None:
                position_slice.copy_(restore_position_ids)

    @torch.inference_mode()
    def forward_propose(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        device = self._forward_device()
        if self.kv_cache is None:
            tokens = int(inputs.input_ids.numel())
            batch = max(
                (tokens + self._dspark_query_width - 1) // self._dspark_query_width,
                1,
            )
            return self.dspark_empty_outputs(batch, device)
        return self.run_propose_step(inputs, fmha_impl, device)

    @torch.inference_mode()
    def forward_commit(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        del fmha_impl
        device = self._forward_device()
        if self.kv_cache is None:
            return PyModelOutputs(
                torch.empty(
                    (0, self.config.hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                )
            )
        return self.run_commit_step(inputs, device)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del inputs, fmha_impl
        raise RuntimeError(
            "Glm53DSparkModel requires a fixed forward_propose or "
            "forward_commit entrypoint"
        )

    def dspark_attention_inputs(self, inputs: PyModelInputs):
        attention = inputs.attention_inputs
        select_block_map_for_layer(attention, 0)
        return attention
