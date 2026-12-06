"""Inkling-2 / Inkling-2-Loop (DFlash + RNN-Markov DSpark) Python model."""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2.kv_cache import FULL_KV_TAG, SCONV_STATE_TAG
from rtp_llm.models.inkling2.mtp import INKLING2_MTP_W, get_inkling2_mtp_config
from rtp_llm.models.inkling2.weight import INKLING2_W
from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.model_desc.block_map import (
    get_attention_inputs_value,
    select_attention_inputs_for_tag,
)
from rtp_llm.models_py.model_desc.inkling2.model import Inkling2GraphOwner
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import Embedding, FusedSiluAndMul, RMSNorm
from rtp_llm.models_py.modules.base.common.kvcache_store import (
    create_write_cache_store_impl,
)
from rtp_llm.models_py.modules.dsv41.cp import (
    build_cp_context_for_forward,
    build_cp_full_prefill_positions,
    cp_all_gather_full_varlen,
)
from rtp_llm.models_py.modules.inkling2.mtp_kernels import (
    dflash_block_paged_attn,
    gather_f_rnn,
    mix_rmsnorm,
    rmsnorm_neox_rope,
    scatter_draft_kv,
    scatter_f_rnn,
)
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import (
    PyAttentionInputs,
    PyModelInitResources,
    PyModelInputs,
    PyModelOutputs,
)
from rtp_llm.utils.model_weight import W


def _resolve_block_table(attn: PyAttentionInputs, device: torch.device) -> torch.Tensor:
    table = attn.kv_cache_kernel_block_id_device
    if table is None or not torch.is_tensor(table) or table.numel() == 0:
        host_table = attn.kv_cache_kernel_block_id
        if host_table is None or not torch.is_tensor(host_table):
            return torch.empty((0, 0), dtype=torch.int32, device=device)
        table = host_table.to(device=device, non_blocking=True)
    if table.ndim == 3:
        table = table[0]
    elif table.ndim == 1:
        table = table.unsqueeze(0)
    return table if table.dtype == torch.int32 else table.to(torch.int32)


def _resolve_prefix_lengths_device(
    attn: PyAttentionInputs, device: torch.device
) -> Optional[torch.Tensor]:
    """Return non-empty CUDA prefix_lengths tensor, falling back to host prefix_lengths."""
    pref_dev = attn.prefix_lengths_device
    if pref_dev is not None and torch.is_tensor(pref_dev) and pref_dev.numel() > 0:
        return pref_dev
    pref_host = attn.prefix_lengths
    if pref_host is not None and torch.is_tensor(pref_host) and pref_host.numel() > 0:
        return pref_host.to(device=device, non_blocking=True)
    return None


def _resolve_prefill_commit_coords(
    attn: PyAttentionInputs,
    num_tokens: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-token ``(req_ids, positions)`` for non-CP eager prefill commits."""
    cu_dev = attn.cu_seqlens_device
    if cu_dev is None or cu_dev.numel() < 2:
        cu_host = attn.cu_seqlens
        if cu_host is not None and cu_host.numel() >= 2:
            cu_dev = cu_host.to(device=device, non_blocking=True)
        else:
            cu_dev = None

    in_lens_dev = attn.input_lengths_device
    if in_lens_dev is None or in_lens_dev.numel() == 0:
        in_lens_host = attn.input_lengths
        if in_lens_host is not None and in_lens_host.numel() > 0:
            in_lens_dev = in_lens_host.to(device=device, non_blocking=True)
        else:
            in_lens_dev = None

    pref_dev = _resolve_prefix_lengths_device(attn, device)

    if in_lens_dev is not None:
        batch_size = int(in_lens_dev.numel())
    elif cu_dev is not None:
        batch_size = int(cu_dev.numel()) - 1
    elif pref_dev is not None:
        batch_size = int(pref_dev.numel())
    else:
        batch_size = 1

    if batch_size <= 1:
        prefix0 = (
            pref_dev[0].to(torch.int64)
            if pref_dev is not None and pref_dev.numel() > 0
            else torch.zeros((), dtype=torch.int64, device=device)
        )
        req_ids = torch.zeros(num_tokens, dtype=torch.int64, device=device)
        positions = prefix0 + torch.arange(num_tokens, dtype=torch.int64, device=device)
        return req_ids, positions

    if cu_dev is not None and int(cu_dev.numel()) >= batch_size + 1:
        cu_starts = cu_dev[:batch_size].to(torch.int64)
        lengths = (cu_dev[1 : batch_size + 1] - cu_dev[:batch_size]).to(torch.int64)
    elif in_lens_dev is not None:
        lengths = in_lens_dev[:batch_size].to(torch.int64)
        cu_end = torch.cumsum(lengths, dim=0)
        cu_starts = cu_end - lengths
    else:
        raise RuntimeError(
            "Inkling2MtpModel batched prefill commit requires cu_seqlens or input_lengths"
        )

    prefixes = (
        pref_dev[:batch_size].to(torch.int64)
        if pref_dev is not None and int(pref_dev.numel()) >= batch_size
        else torch.zeros(batch_size, dtype=torch.int64, device=device)
    )
    req_ids = torch.repeat_interleave(
        torch.arange(batch_size, dtype=torch.int64, device=device), lengths
    )
    if int(req_ids.numel()) != num_tokens:
        raise RuntimeError(
            f"Inkling2MtpModel prefill commit token count mismatch: "
            f"sum(input_lengths)={req_ids.numel()} vs input_hiddens={num_tokens}"
        )
    tok_idx = torch.arange(num_tokens, dtype=torch.int64, device=device)
    positions = prefixes.index_select(0, req_ids) + (
        tok_idx - cu_starts.index_select(0, req_ids)
    )
    return req_ids, positions


class Inkling2MtpLayer(nn.Module):
    """Single Inkling-2 DFlash decoder layer with fused QKV / ctx KV / GateUp GEMMs."""

    def __init__(
        self,
        *,
        layer_id: int,
        hidden_size: int,
        local_num_heads: int,
        local_num_kv_heads: int,
        head_dim: int,
        local_inter_size: int,
        is_local: bool,
        sliding_window_size: int,
        rms_norm_eps: float,
        attn_tp_size: int,
        ffn_tp_size: int,
        layer_weights: Mapping[str, torch.Tensor],
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.hidden_size = int(hidden_size)
        self.local_num_heads = int(local_num_heads)
        self.local_num_kv_heads = int(local_num_kv_heads)
        self.head_dim = int(head_dim)
        self.local_q_dim = self.local_num_heads * self.head_dim
        self.local_kv_dim = self.local_num_kv_heads * self.head_dim
        self.local_inter_size = int(local_inter_size)
        self.is_local = bool(is_local)
        self.sliding_window_size = int(sliding_window_size)
        self.rms_norm_eps = float(rms_norm_eps)
        self.attn_tp_size = int(attn_tp_size)
        self.ffn_tp_size = int(ffn_tp_size)
        self.attn_scale = 1.0 / math.sqrt(float(self.head_dim))

        # Parameter tensors follow [out_features, in_features] BF16 layout directly.
        self.register_buffer(
            "dflare_norm_w",
            layer_weights[INKLING2_MTP_W.dflare_norm].to(torch.bfloat16).contiguous(),
            persistent=False,
        )
        self.input_layernorm = RMSNorm(
            layer_weights[W.pre_ln_gamma].to(torch.bfloat16).contiguous(),
            eps=self.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(
            layer_weights[W.post_ln_gamma].to(torch.bfloat16).contiguous(),
            eps=self.rms_norm_eps,
        )

        w_qkv = torch.cat(
            [
                layer_weights[INKLING2_MTP_W.q_proj].to(torch.bfloat16),
                layer_weights[INKLING2_MTP_W.k_proj].to(torch.bfloat16),
                layer_weights[INKLING2_MTP_W.v_proj].to(torch.bfloat16),
            ],
            dim=0,
        ).contiguous()
        self.register_buffer("w_qkv", w_qkv, persistent=False)
        self.register_buffer(
            "w_o",
            layer_weights[INKLING2_MTP_W.o_proj].to(torch.bfloat16).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "q_norm_w",
            layer_weights[INKLING2_MTP_W.q_norm].to(torch.bfloat16).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "k_norm_w",
            layer_weights[INKLING2_MTP_W.k_norm].to(torch.bfloat16).contiguous(),
            persistent=False,
        )

        w_kv_ctx = torch.cat(
            [
                layer_weights[INKLING2_MTP_W.k_proj_ctx].to(torch.bfloat16),
                layer_weights[INKLING2_MTP_W.v_proj_ctx].to(torch.bfloat16),
            ],
            dim=0,
        ).contiguous()
        self.register_buffer("w_kv_ctx", w_kv_ctx, persistent=False)
        self.register_buffer(
            "k_norm_ctx_w",
            layer_weights[INKLING2_MTP_W.k_norm_ctx].to(torch.bfloat16).contiguous(),
            persistent=False,
        )

        w_gate_up = torch.cat(
            [
                layer_weights[INKLING2_MTP_W.gate_proj].to(torch.bfloat16),
                layer_weights[INKLING2_MTP_W.up_proj].to(torch.bfloat16),
            ],
            dim=0,
        ).contiguous()
        self.register_buffer("w_gate_up", w_gate_up, persistent=False)
        self.register_buffer(
            "w_down",
            layer_weights[INKLING2_MTP_W.down_proj].to(torch.bfloat16).contiguous(),
            persistent=False,
        )
        self.act = FusedSiluAndMul()

    def project_and_scatter_context_kv(
        self,
        targets: torch.Tensor,
        alpha_i: torch.Tensor,
        rope_inv_freq: torch.Tensor,
        positions: torch.Tensor,
        req_ids: torch.Tensor,
        kv_cache_base: torch.Tensor,
        kv_block_table: torch.Tensor,
    ) -> None:
        num_tokens = int(targets.shape[0])
        if num_tokens == 0:
            return
        ctx_h = mix_rmsnorm(targets, alpha_i, self.dflare_norm_w, eps=self.rms_norm_eps)
        kv_ctx = F.linear(ctx_h, self.w_kv_ctx)
        k_ctx, v_ctx = kv_ctx.split(self.local_kv_dim, dim=-1)
        k_ctx = k_ctx.contiguous().view(
            num_tokens, self.local_num_kv_heads, self.head_dim
        )
        v_ctx = v_ctx.contiguous().view(
            num_tokens, self.local_num_kv_heads, self.head_dim
        )
        rmsnorm_neox_rope(
            k_ctx,
            self.k_norm_ctx_w,
            rope_inv_freq,
            positions,
            eps=self.rms_norm_eps,
            inplace=True,
        )
        scatter_draft_kv(
            k_ctx,
            v_ctx,
            kv_cache_base,
            kv_block_table,
            req_ids,
            positions,
        )

    def forward_query_block(
        self,
        hidden_states: torch.Tensor,
        *,
        batch_size: int,
        width: int,
        flat_positions: torch.Tensor,
        bases: torch.Tensor,
        rope_inv_freq: torch.Tensor,
        kv_cache_base: torch.Tensor,
        kv_block_table: torch.Tensor,
    ) -> torch.Tensor:
        """Run one DFlash transformer block on flat ``[B * W, H]`` query tokens."""
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        qkv = F.linear(normed, self.w_qkv)
        q_raw, k_raw, v_raw = qkv.split(
            (self.local_q_dim, self.local_kv_dim, self.local_kv_dim), dim=-1
        )
        total_q = batch_size * width
        q = rmsnorm_neox_rope(
            q_raw.contiguous().view(total_q, self.local_num_heads, self.head_dim),
            self.q_norm_w,
            rope_inv_freq,
            flat_positions,
            eps=self.rms_norm_eps,
            inplace=False,
        ).view(batch_size, width, self.local_num_heads, self.head_dim)
        k_q = rmsnorm_neox_rope(
            k_raw.contiguous().view(total_q, self.local_num_kv_heads, self.head_dim),
            self.k_norm_w,
            rope_inv_freq,
            flat_positions,
            eps=self.rms_norm_eps,
            inplace=False,
        ).view(batch_size, width, self.local_num_kv_heads, self.head_dim)
        v_q = v_raw.contiguous().view(
            batch_size, width, self.local_num_kv_heads, self.head_dim
        )

        attn_out = dflash_block_paged_attn(
            q,
            k_q,
            v_q,
            kv_cache_base,
            kv_block_table,
            bases,
            sliding_window_size=self.sliding_window_size,
            is_local=self.is_local,
            scale=self.attn_scale,
        ).view(total_q, self.local_q_dim)

        o_proj = F.linear(attn_out, self.w_o)
        if self.attn_tp_size > 1:
            o_proj = collective_torch.all_reduce(o_proj, group=Group.TP)
        hidden_mid = residual + o_proj

        mlp_in = self.post_attention_layernorm(hidden_mid)
        gate_up = F.linear(mlp_in, self.w_gate_up)
        act = self.act(gate_up)
        mlp_out = F.linear(act, self.w_down)
        if self.ffn_tp_size > 1:
            mlp_out = collective_torch.all_reduce(mlp_out, group=Group.TP)
        return hidden_mid + mlp_out


class Inkling2MtpModel(GptModelBase):
    """Unified Inkling-2 and Inkling-2-Loop DSpark speculative draft model.

    Implements the dual DSpark engine entrypoints:
    - ``forward_commit``: consumes target hidden states across
      ``mtp_config["target_layer_ids"]``, scatters draft context K/V into
      ``full_kv`` and per-token ``f_rnn`` states into layer 0 ``sconv_state``
      (with CP all-gather + unpad/restore and PD CacheStore publication during
      prefill, and zero-D2H CUDA-Graph safety during target-verify decode).
    - ``forward_propose``: executes ``B * block_size`` block-anchored DFlash
      non-causal attention, returning ``hidden_states [B * block_size, H]`` and
      ``mtp_target_hidden_states [B * block_size, H]`` carrying ``f_rnn`` for
      C++ RNN-Markov sampling.
    """

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        max_generate_batch_size: int = 128,
        fmha_config: Any = None,
        py_hw_kernel_config: Any = None,
        moe_config: Any = None,
        exec_ctx: Any = None,
    ) -> None:
        del moe_config, exec_ctx
        super().__init__(
            config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        self.mtp_cfg = get_inkling2_mtp_config(config)
        self.num_layers = int(self.mtp_cfg["num_layers"])
        self.hidden_size = int(self.mtp_cfg["hidden_size"])
        self.num_heads = int(self.mtp_cfg["num_attention_heads"])
        self.num_kv_heads = int(self.mtp_cfg["num_key_value_heads"])
        self.head_dim = int(self.mtp_cfg["head_dim"])
        self.inter_size = int(self.mtp_cfg["intermediate_size"])
        self.block_size = int(self.mtp_cfg["block_size"])
        self.sliding_window_size = int(self.mtp_cfg["sliding_window_size"])
        self.rope_theta = float(self.mtp_cfg["rope_theta"])
        self.rms_norm_eps = float(self.mtp_cfg["rms_norm_eps"])
        self.num_context_features = int(self.mtp_cfg["num_context_features"])
        self.local_layer_ids = frozenset(
            int(i)
            for i in (
                self.mtp_cfg["local_layer_ids"]
                if "local_layer_ids" in self.mtp_cfg
                else []
            )
        )

        self.attn_tp_size = int(parallelism_config.get_attn_tp_size())
        self.ffn_tp_size = int(parallelism_config.get_ffn_tp_size())
        if self.num_heads % self.attn_tp_size != 0:
            raise ValueError(
                f"Inkling2Mtp num_heads={self.num_heads} not divisible by attn_tp_size={self.attn_tp_size}"
            )
        if self.num_kv_heads % self.attn_tp_size != 0:
            raise ValueError(
                f"Inkling2Mtp num_kv_heads={self.num_kv_heads} not divisible by attn_tp_size={self.attn_tp_size}"
            )
        if self.inter_size % self.ffn_tp_size != 0:
            raise ValueError(
                f"Inkling2Mtp inter_size={self.inter_size} not divisible by ffn_tp_size={self.ffn_tp_size}"
            )

        local_heads = self.num_heads // self.attn_tp_size
        local_kv_heads = self.num_kv_heads // self.attn_tp_size
        local_inter = self.inter_size // self.ffn_tp_size

        embed_w = weights.get_global_weight(W.embedding).to(torch.bfloat16).contiguous()
        self.embed_tokens = Embedding(config, parallelism_config, embed_w)
        target_device = embed_w.device

        self.embed_norm = RMSNorm(
            weights.get_global_weight(INKLING2_W.embed_norm_weight)
            .to(device=target_device, dtype=torch.bfloat16)
            .contiguous(),
            eps=self.rms_norm_eps,
        )
        self.final_norm = RMSNorm(
            weights.get_global_weight(W.final_ln_gamma)
            .to(device=target_device, dtype=torch.bfloat16)
            .contiguous(),
            eps=self.rms_norm_eps,
        )
        self.register_buffer(
            "mask_embed",
            weights.get_global_weight(INKLING2_MTP_W.mask_embed)
            .to(device=target_device, dtype=torch.bfloat16)
            .contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "markov_dflare_norm",
            weights.get_global_weight(INKLING2_MTP_W.markov_dflare_norm)
            .to(device=target_device, dtype=torch.bfloat16)
            .contiguous(),
            persistent=False,
        )

        fuse_raw = weights.get_global_weight(INKLING2_MTP_W.fuse_weight).to(
            device=target_device, dtype=torch.float32
        )
        expected_fuse_shape = (self.num_layers + 1, self.num_context_features)
        if tuple(fuse_raw.shape) != expected_fuse_shape:
            raise ValueError(
                f"Inkling2Mtp fuse_weight shape {tuple(fuse_raw.shape)} != {expected_fuse_shape}"
            )
        fuse_alpha = torch.softmax(fuse_raw, dim=-1).to(torch.bfloat16).contiguous()
        self.register_buffer("fuse_alpha", fuse_alpha, persistent=False)

        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0, self.head_dim, 2, dtype=torch.float32, device=target_device
                )
                / float(self.head_dim)
            )
        )
        self.register_buffer("rope_inv_freq", inv_freq.contiguous(), persistent=False)

        self.layers = nn.ModuleList(
            [
                Inkling2MtpLayer(
                    layer_id=layer_id,
                    hidden_size=self.hidden_size,
                    local_num_heads=local_heads,
                    local_num_kv_heads=local_kv_heads,
                    head_dim=self.head_dim,
                    local_inter_size=local_inter,
                    is_local=(layer_id in self.local_layer_ids),
                    sliding_window_size=self.sliding_window_size,
                    rms_norm_eps=self.rms_norm_eps,
                    attn_tp_size=self.attn_tp_size,
                    ffn_tp_size=self.ffn_tp_size,
                    layer_weights=weights.weights[layer_id],
                ).to(target_device)
                for layer_id in range(self.num_layers)
            ]
        )

        self.tokens_per_block = int(config.attn_config.tokens_per_block or 64)
        self._expected_cache_tags: Tuple[str, ...] = (FULL_KV_TAG, SCONV_STATE_TAG)

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        ok = super().initialize(init_resource)
        if self.kv_cache is not None and self.kv_cache.layer_count > 0:
            entries = int(self.kv_cache.get_entries_per_block(SCONV_STATE_TAG))
            if entries <= 0:
                sconv0 = self.kv_cache.get_layer_cache(0, SCONV_STATE_TAG)
                entries = int(sconv0.seq_size_per_block)
            if entries > 0:
                self.tokens_per_block = entries
        return ok

    def cuda_graph_input_hidden_size(self) -> int:
        return self.num_context_features * self.hidden_size

    @property
    def supports_device_only_attention_metadata(self) -> bool:
        return True

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Optional[Inkling2GraphOwner]:
        del inputs, cuda_graph_selection_mode
        if not is_cuda_graph:
            return None
        return Inkling2GraphOwner(self._expected_cache_tags)

    def _embed_lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.is_cuda and self.embed_tokens.weight.is_cuda:
            return self.embed_tokens(token_ids.to(torch.int32).contiguous())
        return F.embedding(token_ids.to(torch.long), self.embed_tokens.weight)

    @staticmethod
    def _resolve_bases(
        attn: PyAttentionInputs,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        pref_dev = attn.prefix_lengths_device
        if (
            pref_dev is not None
            and torch.is_tensor(pref_dev)
            and int(pref_dev.numel()) >= batch_size
        ):
            p = pref_dev[:batch_size]
            return p if p.dtype == torch.int32 else p.to(torch.int32)
        pref_host = attn.prefix_lengths
        if (
            pref_host is not None
            and torch.is_tensor(pref_host)
            and int(pref_host.numel()) >= batch_size
        ):
            if pref_host.is_cuda:
                p = pref_host[:batch_size]
                return p if p.dtype == torch.int32 else p.to(torch.int32)
            if not torch.cuda.is_current_stream_capturing():
                return pref_host[:batch_size].to(device=device, dtype=torch.int32)
        return torch.zeros(batch_size, dtype=torch.int32, device=device)

    @torch.inference_mode()
    def forward_commit(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        del fmha_impl
        device = self.embed_tokens.weight.device
        input_hiddens = inputs.input_hiddens
        if (
            self.kv_cache is None
            or input_hiddens is None
            or not torch.is_tensor(input_hiddens)
            or input_hiddens.numel() == 0
        ):
            rows = 0
            stride = self.num_context_features * self.hidden_size
            if (
                torch.is_tensor(input_hiddens)
                and stride > 0
                and input_hiddens.numel() > 0
            ):
                rows = int(input_hiddens.numel()) // stride
            return PyModelOutputs(
                torch.zeros(
                    (rows, self.hidden_size), dtype=torch.bfloat16, device=device
                )
            )

        targets = input_hiddens.to(device=device, dtype=torch.bfloat16).reshape(
            -1, self.num_context_features, self.hidden_size
        )
        t_local = int(targets.shape[0])
        if t_local == 0:
            return PyModelOutputs(
                torch.empty((0, self.hidden_size), dtype=torch.bfloat16, device=device)
            )

        attn_val = get_attention_inputs_value(inputs)
        kv_attn = select_attention_inputs_for_tag(attn_val, FULL_KV_TAG)
        sconv_attn = select_attention_inputs_for_tag(attn_val, SCONV_STATE_TAG)
        kv_bt = _resolve_block_table(kv_attn, device)
        sconv_bt = _resolve_block_table(sconv_attn, device)
        if int(kv_bt.shape[0]) == 0:
            return PyModelOutputs(
                torch.zeros(
                    (t_local, self.hidden_size), dtype=torch.bfloat16, device=device
                )
            )

        is_prefill = bool(kv_attn.is_prefill)
        is_target_verify = bool(kv_attn.is_target_verify)

        cp_prefill_enabled = (
            is_prefill
            and not is_target_verify
            and self.parallelism_config.prefill_cp_config.is_enabled()
        )
        cp_info = kv_attn.context_parallel_info
        cp_mask = cp_info.prefill_qkv_padding_mask if cp_info is not None else None
        use_cp_prefill = bool(
            cp_prefill_enabled and cp_mask is not None and int(cp_mask.numel()) > 0
        )

        if use_cp_prefill:
            assert cp_info is not None
            cp_ctx = build_cp_context_for_forward(
                cp_info,
                cp_size=int(self.parallelism_config.tp_size),
                cp_rank=int(self.parallelism_config.tp_rank),
                num_tokens=t_local,
                device=device,
                prefix_lengths=_resolve_prefix_lengths_device(kv_attn, device),
                prefix_lengths_host=kv_attn.prefix_lengths,
                chunk_lengths_device=cp_info.prefill_cp_chunk_lengths,
            )
            targets_commit = cp_all_gather_full_varlen(
                targets.reshape(t_local, self.num_context_features * self.hidden_size),
                cp_ctx,
            ).view(-1, self.num_context_features, self.hidden_size)
            positions, req_ids, _, _ = build_cp_full_prefill_positions(cp_ctx, device)
        elif is_prefill and not is_target_verify:
            targets_commit = targets
            req_ids, positions = _resolve_prefill_commit_coords(
                kv_attn, t_local, device
            )
        else:
            batch_size = int(kv_bt.shape[0])
            if t_local % batch_size != 0:
                raise RuntimeError(
                    f"Inkling2MtpModel verify commit rows {t_local} not divisible by batch {batch_size}"
                )
            width = t_local // batch_size
            bases = self._resolve_bases(kv_attn, batch_size, device).to(torch.int64)
            req_ids = (
                torch.arange(batch_size, dtype=torch.int64, device=device)
                .unsqueeze(1)
                .expand(batch_size, width)
                .reshape(-1)
            )
            positions = (
                bases.unsqueeze(1)
                + torch.arange(width, dtype=torch.int64, device=device).unsqueeze(0)
            ).reshape(-1)
            targets_commit = targets

        # 1. Context K/V projection + scatter into each layer's full_kv cache.
        for layer_id, layer in enumerate(self.layers):
            kv_cache = self.kv_cache.get_layer_cache(layer_id, FULL_KV_TAG)
            layer.project_and_scatter_context_kv(
                targets_commit,
                self.fuse_alpha[layer_id],
                self.rope_inv_freq,
                positions,
                req_ids,
                kv_cache.kv_cache_base,
                kv_bt,
            )

        # 2. Compute and scatter per-token f_rnn into layer 0 sconv_state.
        f_rnn = mix_rmsnorm(
            targets_commit,
            self.fuse_alpha[self.num_layers],
            self.markov_dflare_norm,
            eps=self.rms_norm_eps,
        )
        sconv0_cache = self.kv_cache.get_layer_cache(0, SCONV_STATE_TAG)
        scatter_f_rnn(
            f_rnn,
            sconv0_cache.kv_cache_base,
            sconv_bt,
            req_ids,
            positions,
            self.tokens_per_block,
        )

        # 3. Publish prefill KV + f_rnn blocks for PD disaggregated serving.
        if is_prefill and not is_target_verify:
            for tag, tag_attn in (
                (FULL_KV_TAG, kv_attn),
                (SCONV_STATE_TAG, sconv_attn),
            ):
                writer = create_write_cache_store_impl(tag_attn, self.kv_cache)
                if writer is not None:
                    for layer_id in range(self.num_layers):
                        writer(self.kv_cache.get_layer_cache(layer_id, tag))

        out_hidden = (
            f_rnn if int(f_rnn.shape[0]) == t_local else targets[:, 0, :].contiguous()
        )
        return PyModelOutputs(out_hidden)

    @torch.inference_mode()
    def forward_propose(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        del fmha_impl
        device = self.embed_tokens.weight.device
        width = self.block_size
        ids = inputs.input_ids
        num_tokens = int(ids.numel()) if ids is not None else 0

        if self.kv_cache is None:
            fallback_rows = max(num_tokens, width)
            zeros = torch.zeros(
                (fallback_rows, self.hidden_size), dtype=torch.bfloat16, device=device
            )
            return PyModelOutputs(zeros, zeros.clone())

        if num_tokens == 0:
            empty = torch.empty(
                (0, self.hidden_size), dtype=torch.bfloat16, device=device
            )
            return PyModelOutputs(empty, empty)

        if num_tokens % width != 0:
            raise RuntimeError(
                f"Inkling2MtpModel propose input_ids={num_tokens} not divisible by block_size={width}"
            )
        batch_size = num_tokens // width

        attn_val = get_attention_inputs_value(inputs)
        kv_attn = select_attention_inputs_for_tag(attn_val, FULL_KV_TAG)
        sconv_attn = select_attention_inputs_for_tag(attn_val, SCONV_STATE_TAG)
        kv_bt = _resolve_block_table(kv_attn, device)
        sconv_bt = _resolve_block_table(sconv_attn, device)

        if int(kv_bt.shape[0]) == 0:
            zeros = torch.zeros(
                (num_tokens, self.hidden_size), dtype=torch.bfloat16, device=device
            )
            return PyModelOutputs(zeros, zeros)

        bases = self._resolve_bases(kv_attn, batch_size, device)
        flat_positions = (
            bases.unsqueeze(1)
            + torch.arange(width, dtype=torch.int32, device=device).unsqueeze(0)
        ).reshape(-1)

        ids_2d = ids.to(device=device).reshape(batch_size, width)
        anchor_emb = self.embed_norm(self._embed_lookup(ids_2d[:, 0].contiguous()))

        hidden_3d = torch.empty(
            (batch_size, width, self.hidden_size),
            dtype=torch.bfloat16,
            device=device,
        )
        hidden_3d[:, 0, :].copy_(anchor_emb)
        if width > 1:
            hidden_3d[:, 1:, :].copy_(self.mask_embed.view(1, 1, self.hidden_size))
        hidden_states = hidden_3d.reshape(batch_size * width, self.hidden_size)

        sconv0_cache = self.kv_cache.get_layer_cache(0, SCONV_STATE_TAG)
        f_rnn = gather_f_rnn(
            sconv0_cache.kv_cache_base,
            sconv_bt,
            bases,
            self.hidden_size,
            self.tokens_per_block,
        )

        for layer_id, layer in enumerate(self.layers):
            kv_cache = self.kv_cache.get_layer_cache(layer_id, FULL_KV_TAG)
            hidden_states = layer.forward_query_block(
                hidden_states,
                batch_size=batch_size,
                width=width,
                flat_positions=flat_positions,
                bases=bases,
                rope_inv_freq=self.rope_inv_freq,
                kv_cache_base=kv_cache.kv_cache_base,
                kv_block_table=kv_bt,
            )

        out_hidden = self.final_norm(hidden_states).contiguous()
        f_rnn_expanded = (
            f_rnn.unsqueeze(1)
            .expand(batch_size, width, self.hidden_size)
            .reshape(batch_size * width, self.hidden_size)
            .contiguous()
        )
        return PyModelOutputs(out_hidden, f_rnn_expanded)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del inputs, fmha_impl
        raise RuntimeError(
            "Inkling2MtpModel requires forward_propose or forward_commit"
        )


__all__ = ["Inkling2MtpLayer", "Inkling2MtpModel"]
