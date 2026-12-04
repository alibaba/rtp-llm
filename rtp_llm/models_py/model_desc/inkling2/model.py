"""Unified Inkling-2 Python model (linear Small 48P->48L and looped Mini 24P->48L)."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import torch
import torch.distributed as dist
from torch import nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.inkling2.desc import Inkling2LayerStep, get_inkling2_config, get_inkling2_logical_schedule
from rtp_llm.models.inkling2.kv_cache import FULL_KV_TAG, SCONV_STATE_TAG, SWA_KV_TAG, resolve_local_kv_heads
from rtp_llm.models.inkling2.weight import INKLING2_W
from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.cpu_status import create_cpu_tp_status
from rtp_llm.models_py.distributed.rank_layout import Group
from rtp_llm.models_py.model_desc.block_map import get_attention_inputs_value, get_primary_attention_inputs, select_attention_inputs_for_tag
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.base import Embedding, MultimodalEmbeddingInjector, RMSNorm
from rtp_llm.models_py.modules.base.common.kvcache_store import create_write_cache_store_impl
from rtp_llm.models_py.modules.inkling2 import (
    BlockAttentionResidual, Inkling2Attention, Inkling2AttnResState,
    Inkling2DynamicShortConvolution, Inkling2ShortConvolution, Inkling2SparseMoe,
    LayerSconvStates, MessageAttentionResidual, MessageGate,
    prepare_sconv_prefill_seq_idx, slice_layer_sconv_states,
)
from rtp_llm.models_py.modules.inkling2.attn_res import fused_message_gate_batched
from rtp_llm.models_py.modules.inkling2.sconv import Inkling2SconvCaller
from rtp_llm.ops import ParallelismConfig, RoleType
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W

_MIN_ATTN_RES_MAX_BLOCKS = 9


@dataclass
class _ResolvedTagMeta:
    is_prefill: bool
    is_target_verify: bool
    block_table: Optional[torch.Tensor]
    cu_seqlens_q: Optional[torch.Tensor]
    prefix_lens: Optional[torch.Tensor]
    kv_lens: Optional[torch.Tensor]
    past_lens: Optional[torch.Tensor]
    positions: Optional[torch.Tensor]
    batch_indices: Optional[torch.Tensor]
    seq_idx: Optional[torch.Tensor]
    q_len_per_req: int
    max_q_len: Optional[int] = None
    max_kv_len: Optional[int] = None


@dataclass(frozen=True)
class _StepPlan:
    step: Inkling2LayerStep
    phys_layer: "Inkling2DecoderLayer"
    kv_tag: str
    kv_layer: LayerKVCache
    sconv_layer: LayerKVCache
    sconv_states: LayerSconvStates
    kv_bs: int
    sconv_bs: int
    is_loop_snap: bool
    is_loop_restore: bool
    sconv_needed: int = 0
    sconv_base_ptr: int = 0
    sconv_row_stride: int = 0


def _prepare_inkling2_cpu_target_status(parallelism: ParallelismConfig) -> Optional[Any]:
    if int(parallelism.tp_size) <= 1 or not dist.is_initialized():
        return None
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    group = collective_torch._get_group(Group.TP)
    if not rtp_llm_ops.cpu_status_size(dist.get_world_size(group)):
        return None
    return create_cpu_tp_status(group, rtp_llm_ops)


@dataclass
class _SconvTargetTransaction:
    batch_size: int
    q_len: int
    staged: torch.Tensor
    past_lens: torch.Tensor
    block_table: torch.Tensor
    sconv_block_size: int
    layer_ptrs: torch.Tensor
    layer_row_strides: torch.Tensor
    layer_needed: torch.Tensor
    max_needed: int
    accept_len: Optional[torch.Tensor] = None
    undo_buf: Optional[torch.Tensor] = None
    tentative_committed: bool = False
    graph_key: Optional[int] = None

    def reset_commit_flags(self) -> None:
        self.accept_len = None
        self.tentative_committed = False


if _HAS_TRITON:

    @triton.jit(do_not_specialize=("block_size",))
    def _target_sconv_tx_kernel(
        layer_ptrs_ptr, layer_row_strides_ptr, layer_needed_ptr, staged_ptr, undo_ptr,
        past_lens_ptr, accept_len_ptr, block_table_ptr,
        stride_stg_l: tl.int64, stride_stg_b: tl.int64, stride_stg_q: tl.int64, stride_stg_slot: tl.int64,
        stride_undo_l: tl.int64, stride_undo_b: tl.int64, stride_undo_which: tl.int64, stride_undo_slot: tl.int64,
        stride_bt_b: tl.int64, block_size, Q_LEN: tl.constexpr, BLOCK_D: tl.constexpr, OP_MODE: tl.constexpr,
    ):
        l, b, pid_d = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2)
        needed = tl.load(layer_needed_ptr + l).to(tl.int64)
        d_start = pid_d * BLOCK_D
        if d_start >= needed:
            return
        d_offs = d_start + tl.arange(0, BLOCK_D)
        d_mask = d_offs < needed
        past, acc = tl.load(past_lens_ptr + b).to(tl.int64), tl.load(accept_len_ptr + b).to(tl.int64)
        if past < 0 or acc <= 0:
            return
        acc = tl.minimum(acc, Q_LEN)
        cache_base = tl.load(layer_ptrs_ptr + l).to(tl.pointer_type(tl.bfloat16))
        row_stride = tl.load(layer_row_strides_ptr + l).to(tl.int64)

        steps_to_end = block_size - 1 - (past % block_size)
        if steps_to_end < (acc - 1):
            blk_mid = tl.load(block_table_ptr + b * stride_bt_b + (past // block_size)).to(tl.int64)
            if blk_mid >= 0:
                c_mid = cache_base + blk_mid * row_stride + d_offs
                u_mid = undo_ptr + l * stride_undo_l + b * stride_undo_b + d_offs
                s_mid = staged_ptr + l * stride_stg_l + b * stride_stg_b + steps_to_end * stride_stg_q + d_offs
                for s in tl.static_range(3):
                    if OP_MODE == 0:
                        tl.store(u_mid + s * stride_undo_slot, tl.load(c_mid + s * needed, mask=d_mask, other=0.0), mask=d_mask)
                    elif OP_MODE == 1:
                        tl.store(c_mid + s * needed, tl.load(s_mid + s * stride_stg_slot, mask=d_mask, other=0.0), mask=d_mask)
                    else:
                        tl.store(c_mid + s * needed, tl.load(u_mid + s * stride_undo_slot, mask=d_mask, other=0.0), mask=d_mask)

        qt_last = acc - 1
        blk_last = tl.load(block_table_ptr + b * stride_bt_b + ((past + qt_last) // block_size)).to(tl.int64)
        if blk_last >= 0:
            c_last = cache_base + blk_last * row_stride + d_offs
            u_last = undo_ptr + l * stride_undo_l + b * stride_undo_b + stride_undo_which + d_offs
            s_last = staged_ptr + l * stride_stg_l + b * stride_stg_b + qt_last * stride_stg_q + d_offs
            for s in tl.static_range(3):
                if OP_MODE == 0:
                    tl.store(u_last + s * stride_undo_slot, tl.load(c_last + s * needed, mask=d_mask, other=0.0), mask=d_mask)
                elif OP_MODE == 1:
                    tl.store(c_last + s * needed, tl.load(s_last + s * stride_stg_slot, mask=d_mask, other=0.0), mask=d_mask)
                else:
                    tl.store(c_last + s * needed, tl.load(u_last + s * stride_undo_slot, mask=d_mask, other=0.0), mask=d_mask)


def _run_target_sconv_tx_kernel(tx: _SconvTargetTransaction, live_batch: int, op_mode: int) -> None:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for Inkling2 speculative SConv commit")
    num_layers = int(tx.layer_ptrs.numel())
    if num_layers == 0 or live_batch <= 0:
        return
    block_d = 1024
    assert tx.accept_len is not None
    undo = tx.undo_buf if tx.undo_buf is not None else tx.staged
    su = (undo.stride(0), undo.stride(1), undo.stride(2), undo.stride(3)) if tx.undo_buf is not None else (0, 0, 0, 0)
    _target_sconv_tx_kernel[(num_layers, live_batch, (tx.max_needed + block_d - 1) // block_d)](
        tx.layer_ptrs, tx.layer_row_strides, tx.layer_needed, tx.staged, undo,
        tx.past_lens, tx.accept_len, tx.block_table,
        tx.staged.stride(0), tx.staged.stride(1), tx.staged.stride(2), tx.staged.stride(3),
        *su, tx.block_table.stride(0), int(tx.sconv_block_size),
        Q_LEN=int(tx.q_len), BLOCK_D=block_d, OP_MODE=int(op_mode), num_warps=8,
    )


class _StaticSconvCaller(Inkling2SconvCaller):
    sconv_caps = (False, True, False)

    def __init__(self, conv: Inkling2ShortConvolution, which: str) -> None:
        self.conv, self.which = conv, which

    def __call__(self, x: torch.Tensor, **sconv_kwargs: Any) -> torch.Tensor:
        state_cache = sconv_kwargs["states"].k if self.which == "k" else sconv_kwargs["states"].v
        if sconv_kwargs["is_prefill"]:
            return self.conv.forward_prefill(
                x, sconv_kwargs["cu_seqlens"], state_cache=state_cache,
                block_table=sconv_kwargs["block_table"], prefix_lens=sconv_kwargs["prefix_lens"],
                block_size=sconv_kwargs["block_size"], seq_idx=sconv_kwargs["seq_idx"],
            )
        q_len = int(sconv_kwargs["q_len_per_req"])
        in_x = x.view(-1, q_len, x.shape[-1]) if q_len > 1 else x
        inter_key = "k_inter_out" if self.which == "k" else "v_inter_out"
        out = self.conv.forward_decode(
            in_x, state_cache, block_table=sconv_kwargs["block_table"], past_lens=sconv_kwargs["past_lens"],
            block_size=sconv_kwargs["block_size"],
            update_state=bool(sconv_kwargs["update_state"] if "update_state" in sconv_kwargs else True),
            intermediate_states_out=sconv_kwargs[inter_key] if inter_key in sconv_kwargs else None,
        )
        return out.view(-1, x.shape[-1]) if q_len > 1 else out


class _DynamicSconvCaller(Inkling2SconvCaller):
    sconv_caps = (True, True, True)

    def __init__(self, conv: Inkling2DynamicShortConvolution, which: str) -> None:
        self.conv, self.which = conv, which

    def unwrap_dynamic(self) -> Inkling2DynamicShortConvolution:
        return self.conv

    def __call__(self, x: torch.Tensor, dynamic_input: Optional[torch.Tensor] = None,
                 dyn_w: Optional[torch.Tensor] = None, **sconv_kwargs: Any) -> torch.Tensor:
        if dynamic_input is None and dyn_w is None:
            raise ValueError("Dynamic short convolution requires dynamic_input or dyn_w")
        state_cache = sconv_kwargs["states"].k if self.which == "k" else sconv_kwargs["states"].v
        if sconv_kwargs["is_prefill"]:
            dw = dyn_w.view(-1, self.conv.num_kv_heads, 4) if dyn_w is not None else None
            return self.conv.forward_prefill(
                x, dynamic_input if dynamic_input is not None else x, sconv_kwargs["cu_seqlens"],
                state_cache=state_cache, block_table=sconv_kwargs["block_table"],
                prefix_lens=sconv_kwargs["prefix_lens"], block_size=sconv_kwargs["block_size"],
                seq_idx=sconv_kwargs["seq_idx"], dyn_w=dw,
            )
        q_len = int(sconv_kwargs["q_len_per_req"])
        dw = dyn_w.view(-1, q_len, self.conv.num_kv_heads, 4) if dyn_w is not None else None
        in_x = x.view(-1, q_len, x.shape[-1]) if q_len > 1 else x
        in_dyn = (dynamic_input.view(-1, q_len, dynamic_input.shape[-1]) if q_len > 1 else dynamic_input) if dynamic_input is not None else in_x
        inter_key = "k_inter_out" if self.which == "k" else "v_inter_out"
        out = self.conv.forward_decode(
            in_x, in_dyn, state_cache, block_table=sconv_kwargs["block_table"], past_lens=sconv_kwargs["past_lens"],
            block_size=sconv_kwargs["block_size"],
            update_state=bool(sconv_kwargs["update_state"] if "update_state" in sconv_kwargs else True),
            intermediate_states_out=sconv_kwargs[inter_key] if inter_key in sconv_kwargs else None, dyn_w=dw,
        )
        return out.view(-1, x.shape[-1]) if q_len > 1 else out


class Inkling2GraphOwner:
    def __init__(self, expected_tags: Tuple[str, ...]) -> None:
        self.expected_tags = tuple(expected_tags)
        self.replays = 0

    def support_cuda_graph(self) -> bool:
        return True

    def prepare_cuda_graph(self, attention_inputs_by_tag: Any) -> None:
        for tag in self.expected_tags:
            select_attention_inputs_for_tag(attention_inputs_by_tag, tag)
        self.replays += 1


class Inkling2DecoderLayer(nn.Module):
    def __init__(
        self, *, phys_idx: int, is_local: bool, is_loop_core: bool, cfg: Dict[str, Any],
        model_config: ModelConfig, parallelism_config: ParallelismConfig,
        layer_weights: Dict[str, torch.Tensor], target_device: torch.device, dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.phys_idx, self.is_local, self.is_loop_core, self.dtype = int(phys_idx), bool(is_local), bool(is_loop_core), dtype
        hidden_size = int(model_config.hidden_size)
        self.hidden_size = hidden_size
        rms_eps = float(model_config.layernorm_eps)
        self._rms_eps = rms_eps
        normalize_values = bool(cfg["attn_res_normalize_values"])
        sconv_kernel = int(cfg["sconv_kernel_size"])

        attn_tp_size, attn_tp_rank = int(parallelism_config.get_attn_tp_size()), int(parallelism_config.get_attn_tp_rank())
        ep_size, ep_rank = int(parallelism_config.ep_size), int(parallelism_config.ep_rank)
        if self.is_local:
            num_heads, num_kv_heads, head_dim = int(cfg["swa_num_attention_heads"]), int(cfg["swa_num_key_value_heads"]), int(cfg["swa_head_dim"])
        else:
            num_heads, num_kv_heads, head_dim = int(model_config.attn_config.head_num), int(model_config.attn_config.kv_head_num), int(model_config.attn_config.size_per_head)
        local_kv_heads = resolve_local_kv_heads(num_kv_heads, attn_tp_size)
        self.local_kv_dim = local_kv_heads * head_dim

        if self.phys_idx >= 1:
            self.attn_res_attn: Optional[BlockAttentionResidual] = BlockAttentionResidual(
                hidden_size, num_queries=1 if self.is_local else 3, eps=rms_eps, normalize_values=normalize_values,
            ).to(target_device)
            self.attn_res_attn.query.data.copy_(layer_weights[INKLING2_W.attn_res_attn_query].to(device=target_device, dtype=torch.float32))
        else:
            self.attn_res_attn = None

        self.attn_res_mlp = BlockAttentionResidual(hidden_size, num_queries=1, eps=rms_eps, normalize_values=normalize_values).to(target_device)
        self.attn_res_mlp.query.data.copy_(layer_weights[INKLING2_W.attn_res_mlp_query].to(device=target_device, dtype=torch.float32))

        if self.is_local:
            self.attn_norm: Optional[RMSNorm] = RMSNorm(layer_weights[INKLING2_W.attn_norm_weight].to(device=target_device, dtype=dtype), eps=rms_eps)
            self.q_input_norm = self.k_input_norm = self.v_input_norm = None
            self.register_buffer("qkv_norm_weights", None, persistent=False)
        else:
            self.attn_norm = None
            qn, kn, vn = [layer_weights[k].to(device=target_device, dtype=dtype) for k in (INKLING2_W.q_input_norm_weight, INKLING2_W.k_input_norm_weight, INKLING2_W.v_input_norm_weight)]
            self.q_input_norm, self.k_input_norm, self.v_input_norm = RMSNorm(qn, eps=rms_eps), RMSNorm(kn, eps=rms_eps), RMSNorm(vn, eps=rms_eps)
            self.register_buffer("qkv_norm_weights", torch.stack([qn, kn, vn], dim=0).contiguous(), persistent=False)

        self.mlp_norm = RMSNorm(layer_weights[INKLING2_W.mlp_norm_weight].to(device=target_device, dtype=dtype), eps=rms_eps)

        self.controllers = nn.ModuleDict()
        self.register_buffer("qkv_down_weights_t", None, persistent=False)
        self.register_buffer("qkv_fg_weights", None, persistent=False)
        if self.is_loop_core:
            gate_rank = int(cfg["loop_config"]["gate_rank"])
            for key, ctrl_name in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
                w_f = layer_weights[INKLING2_W.controller_key(ctrl_name, "forget_weight")]
                w_g = layer_weights[INKLING2_W.controller_key(ctrl_name, "gain_weight")]
                fg_dtype = w_f.dtype if (w_f.dtype == w_g.dtype and w_f.dtype in (torch.bfloat16, torch.float32)) else torch.float32
                gate = MessageGate(hidden_size, gate_rank=gate_rank, eps=rms_eps, down_dtype=dtype, fg_dtype=fg_dtype).to(target_device)
                gate.down_weight.data.copy_(layer_weights[INKLING2_W.controller_key(ctrl_name, "down_weight")].to(device=target_device, dtype=dtype))
                gate.forget_weight.data.copy_(w_f.to(device=target_device, dtype=fg_dtype))
                gate.gain_weight.data.copy_(w_g.to(device=target_device, dtype=fg_dtype))
                gate.pack_weights()
                self.controllers[key] = gate
            self.pack_qkv_controllers()

        if self.is_local:
            self.k_sconv: nn.Module = Inkling2ShortConvolution(self.local_kv_dim, kernel_size=sconv_kernel).to(target_device)
            self.k_sconv.load_checkpoint_weight(layer_weights[INKLING2_W.k_sconv_weight].to(target_device))
            self.v_sconv: nn.Module = Inkling2ShortConvolution(self.local_kv_dim, kernel_size=sconv_kernel).to(target_device)
            self.v_sconv.load_checkpoint_weight(layer_weights[INKLING2_W.v_sconv_weight].to(target_device))
            k_caller: Callable[..., torch.Tensor] = _StaticSconvCaller(self.k_sconv, "k")
            v_caller: Callable[..., torch.Tensor] = _StaticSconvCaller(self.v_sconv, "v")
        else:
            k_dyn = Inkling2DynamicShortConvolution(self.local_kv_dim, hidden_size, local_kv_heads, kernel_size=sconv_kernel, proj_dtype=dtype).to(target_device)
            k_dyn.load_checkpoint_weights(layer_weights[INKLING2_W.k_sconv_static_w].to(target_device), layer_weights[INKLING2_W.k_sconv_weight_proj].to(target_device))
            v_dyn = Inkling2DynamicShortConvolution(self.local_kv_dim, hidden_size, local_kv_heads, kernel_size=sconv_kernel, proj_dtype=dtype).to(target_device)
            v_dyn.load_checkpoint_weights(layer_weights[INKLING2_W.v_sconv_static_w].to(target_device), layer_weights[INKLING2_W.v_sconv_weight_proj].to(target_device))
            self.k_sconv, self.v_sconv = k_dyn, v_dyn
            k_caller, v_caller = _DynamicSconvCaller(k_dyn, "k"), _DynamicSconvCaller(v_dyn, "v")

        self.self_attn = Inkling2Attention(
            hidden_size=hidden_size, num_heads=num_heads, num_kv_heads=num_kv_heads, is_local=self.is_local,
            head_dim=head_dim, d_rel=int(cfg["d_rel"]), rel_extent=int(cfg["rel_extent"]),
            sliding_window_size=int(cfg["sliding_window_size"]), qk_l2_clip_threshold=float(cfg["qk_l2_clip_threshold"]),
            rel_l2_clip_threshold=float(cfg["rel_l2_clip_threshold"]), log_scaling_n_floor=cfg["log_scaling_n_floor"],
            log_scaling_alpha=float(cfg["log_scaling_alpha"]), rms_norm_eps=rms_eps, tp_size=attn_tp_size,
            tp_rank=attn_tp_rank, reduce_results=True, k_sconv=k_caller, v_sconv=v_caller,
            layer_idx=self.phys_idx, dtype=dtype, device=target_device,
        )
        self.self_attn.load_weights(
            wq_du=layer_weights[INKLING2_W.attn_wq_du].to(target_device),
            wk_dv=layer_weights[INKLING2_W.attn_wk_dv].to(target_device),
            wv_dv=layer_weights[INKLING2_W.attn_wv_dv].to(target_device),
            wr_du=layer_weights[INKLING2_W.attn_wr_du].to(target_device),
            gate_attn=layer_weights[INKLING2_W.attn_gate_attn].to(target_device),
            attn_sink_proj=layer_weights[INKLING2_W.attn_sink_proj].to(target_device),
            wo_ud=layer_weights[INKLING2_W.attn_wo_ud].to(target_device),
            q_l2_clip_scale=layer_weights[INKLING2_W.attn_q_l2_clip_scale].to(target_device),
            rel_l2_clip_scale=layer_weights[INKLING2_W.attn_rel_l2_clip_scale].to(target_device),
            rel_logits_proj=layer_weights[INKLING2_W.attn_rel_logits_proj].to(target_device),
        )

        self.attn_sconv = Inkling2ShortConvolution(hidden_size, kernel_size=sconv_kernel).to(target_device)
        self.attn_sconv.load_checkpoint_weight(layer_weights[INKLING2_W.attn_sconv_weight].to(target_device))
        self.mlp_sconv = Inkling2ShortConvolution(hidden_size, kernel_size=sconv_kernel).to(target_device)
        self.mlp_sconv.load_checkpoint_weight(layer_weights[INKLING2_W.mlp_sconv_weight].to(target_device))

        moe_weights: Dict[str, torch.Tensor] = {
            "gate_weight": layer_weights[INKLING2_W.moe_gate_weight].to(target_device),
            "w13_weight": layer_weights[INKLING2_W.moe_w13_weight].to(target_device),
            "w13_scale": layer_weights[INKLING2_W.moe_w13_scale].to(target_device),
            "w2_weight": layer_weights[INKLING2_W.moe_w2_weight].to(target_device),
            "w2_scale": layer_weights[INKLING2_W.moe_w2_scale].to(target_device),
        }
        for src_k, dst_k in (
            (INKLING2_W.moe_gate_bias, "gate_bias"), (INKLING2_W.moe_w13_amax, "w13_amax"),
            (INKLING2_W.moe_w13_denom, "w13_denom"), (INKLING2_W.moe_w2_amax, "w2_amax"), (INKLING2_W.moe_w2_denom, "w2_denom"),
        ):
            if src_k in layer_weights:
                moe_weights[dst_k] = layer_weights[src_k].to(target_device)

        self.mlp = Inkling2SparseMoe.from_layer_weights(
            moe_weights, scheme=None, top_k=int(model_config.moe_k), route_scale=float(cfg["route_scale"]),
            gate_softcap=float(cfg["mlp_gate_softcap"]), up_softcap=float(cfg["mlp_up_softcap"]),
            ep_rank=ep_rank, ep_size=ep_size, tp_rank=attn_tp_rank, tp_size=attn_tp_size,
            dp_rank=int(parallelism_config.dp_rank), dp_size=int(parallelism_config.dp_size),
            cp_enabled=False, reduce_group=Group.TP,
        )

    def pack_qkv_controllers(self) -> None:
        if not self.is_loop_core:
            return
        gates = tuple(cast(MessageGate, self.controllers[k]) for k in ("q", "k", "v"))
        for g in gates:
            g.pack_weights()
        self.qkv_down_weights_t = torch.stack([g.down_weight.data for g in gates], dim=0).transpose(1, 2).contiguous()
        self.qkv_fg_weights = torch.stack([g._fg_weight_packed for g in gates], dim=0).contiguous()

    def _prepare_attn_inputs(
        self, state: Inkling2AttnResState, messages: Optional[torch.Tensor], init_hidden_states: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.attn_res_attn is None:
            assert self.attn_norm is not None
            return self.attn_norm(init_hidden_states if init_hidden_states is not None else state.partial.to(self.dtype)), None, None
        active = state.active_states
        if self.is_local:
            assert self.attn_norm is not None
            nw = self.attn_norm.weight.data
            if messages is None:
                return self.attn_res_attn(active, norm_weights=nw, out_dtype=self.dtype).squeeze(0), None, None
            h_raw = self.attn_res_attn(active).squeeze(0)
            qkv_h = fused_message_gate_batched(h_raw, messages[:3], self.qkv_down_weights_t, self.qkv_fg_weights, norm_weights=nw, eps=self._rms_eps, out_dtype=self.dtype)
            return qkv_h[0], qkv_h[1], qkv_h[2]
        if messages is None:
            qkv = self.attn_res_attn(active, norm_weights=self.qkv_norm_weights, out_dtype=self.dtype)
            return qkv[0], qkv[1], qkv[2]
        h3 = self.attn_res_attn(active)
        qkv_h = fused_message_gate_batched(h3, messages[:3], self.qkv_down_weights_t, self.qkv_fg_weights, norm_weights=self.qkv_norm_weights, eps=self._rms_eps, out_dtype=self.dtype)
        return qkv_h[0], qkv_h[1], qkv_h[2]

    def _prepare_mlp_input(self, state: Inkling2AttnResState, messages: Optional[torch.Tensor]) -> torch.Tensor:
        active = state.active_states
        if messages is None:
            return self.attn_res_mlp(active, norm_weights=self.mlp_norm.weight.data, out_dtype=self.dtype).squeeze(0)
        ctrl_mlp = cast(MessageGate, self.controllers["mlp"])
        return ctrl_mlp(self.attn_res_mlp(active).squeeze(0), messages[3], norm_weight=self.mlp_norm.weight.data, out_dtype=self.dtype)

    def forward_step(
        self, *, step: Inkling2LayerStep, state: Inkling2AttnResState, messages: Optional[torch.Tensor],
        kv_cache_layer: LayerKVCache, sconv_states: LayerSconvStates, kv_meta: _ResolvedTagMeta, sconv_meta: _ResolvedTagMeta,
        sconv_block_size: int, kv_block_size: int, sconv_kwargs: Dict[str, Any],
        stage_max_tokens: Optional[int] = None, sconv_stage: Optional[torch.Tensor] = None, init_hidden_states: Optional[torch.Tensor] = None,
    ) -> None:
        q_h, k_h, v_h = self._prepare_attn_inputs(state, messages, init_hidden_states=init_hidden_states)
        if kv_meta.is_prefill != sconv_meta.is_prefill:
            raise RuntimeError(f"Prefill mode mismatch between KV ({kv_meta.is_prefill}) and sconv ({sconv_meta.is_prefill})")
        assert sconv_meta.block_table is not None and kv_meta.block_table is not None and kv_meta.positions is not None and kv_meta.kv_lens is not None

        if kv_meta.is_prefill:
            assert sconv_meta.cu_seqlens_q is not None
            sconv_kwargs["states"] = sconv_states
            attn_raw = self.self_attn(
                q_h, kv_meta.positions, kv_cache_layer, kv_meta.block_table, kv_meta.kv_lens, is_prefill=True,
                cu_seqlens_q=kv_meta.cu_seqlens_q, batch_indices=kv_meta.batch_indices, k_hidden_states=k_h,
                v_hidden_states=v_h, block_size=kv_block_size, max_q_len=kv_meta.max_q_len, sconv_kwargs=sconv_kwargs,
            )
            pf_kw = dict(state_cache=None, block_table=sconv_meta.block_table, prefix_lens=sconv_meta.prefix_lens, block_size=sconv_block_size, seq_idx=sconv_meta.seq_idx)
            if step.is_block_boundary:
                res_dst = state.commit_block()
                if res_dst.is_contiguous():
                    self.attn_sconv.forward_prefill(attn_raw, sconv_meta.cu_seqlens_q, **{**pf_kw, "state_cache": sconv_states.attn, "out": res_dst})
                else:
                    res_dst.copy_(self.attn_sconv.forward_prefill(attn_raw, sconv_meta.cu_seqlens_q, **{**pf_kw, "state_cache": sconv_states.attn}))
            else:
                res_dst = state.partial
                if res_dst.is_contiguous():
                    self.attn_sconv.forward_prefill_residual_update(attn_raw, sconv_meta.cu_seqlens_q, res_dst, residual_src=res_dst, **{**pf_kw, "state_cache": sconv_states.attn})
                else:
                    res_dst.add_(self.attn_sconv.forward_prefill(attn_raw, sconv_meta.cu_seqlens_q, **{**pf_kw, "state_cache": sconv_states.attn}))

            mlp_raw = self.mlp(self._prepare_mlp_input(state, messages), stage_max_tokens=stage_max_tokens)
            if state.partial.is_contiguous():
                self.mlp_sconv.forward_prefill_residual_update(mlp_raw, sconv_meta.cu_seqlens_q, state.partial, residual_src=state.partial, **{**pf_kw, "state_cache": sconv_states.mlp})
            else:
                state.add_mlp_output(self.mlp_sconv.forward_prefill(mlp_raw, sconv_meta.cu_seqlens_q, **{**pf_kw, "state_cache": sconv_states.mlp}))
            return

        assert sconv_meta.past_lens is not None
        q_len = sconv_meta.q_len_per_req
        sconv_kwargs["states"] = sconv_states
        update_sconv_state = sconv_stage is None
        if sconv_stage is not None:
            d_kv, h_dim = self.local_kv_dim, self.hidden_size
            sconv_kwargs["update_state"] = False
            sconv_kwargs["k_inter_out"] = sconv_stage[:, :, :, 0:d_kv]
            sconv_kwargs["v_inter_out"] = sconv_stage[:, :, :, d_kv : 2 * d_kv]
            attn_inter_out: Optional[torch.Tensor] = sconv_stage[:, :, :, 2 * d_kv : 2 * d_kv + h_dim]
            mlp_inter_out: Optional[torch.Tensor] = sconv_stage[:, :, :, 2 * d_kv + h_dim : 2 * d_kv + 2 * h_dim]
        else:
            sconv_kwargs["update_state"] = True
            sconv_kwargs.pop("k_inter_out", None)
            sconv_kwargs.pop("v_inter_out", None)
            attn_inter_out = mlp_inter_out = None

        attn_raw = self.self_attn(
            q_h, kv_meta.positions, kv_cache_layer, kv_meta.block_table, kv_meta.kv_lens, is_prefill=False,
            batch_indices=kv_meta.batch_indices, k_hidden_states=k_h, v_hidden_states=v_h,
            block_size=kv_block_size, max_kv_len=kv_meta.max_kv_len, sconv_kwargs=sconv_kwargs,
        )
        attn_in = attn_raw.view(-1, q_len, self.hidden_size) if q_len > 1 else attn_raw
        dec_base = dict(block_table=sconv_meta.block_table, past_lens=sconv_meta.past_lens, block_size=sconv_block_size, update_state=update_sconv_state)
        if step.is_block_boundary:
            res_dst = state.commit_block()
            if res_dst.is_contiguous():
                dst_view = res_dst.view(-1, q_len, self.hidden_size) if q_len > 1 else res_dst
                self.attn_sconv.forward_decode(attn_in, sconv_states.attn, **dec_base, intermediate_states_out=attn_inter_out, out=dst_view)
            else:
                attn_out = self.attn_sconv.forward_decode(attn_in, sconv_states.attn, **dec_base, intermediate_states_out=attn_inter_out)
                res_dst.copy_(attn_out.view(-1, self.hidden_size) if q_len > 1 else attn_out)
        else:
            res_dst = state.partial
            if res_dst.is_contiguous():
                dst_view = res_dst.view(-1, q_len, self.hidden_size) if q_len > 1 else res_dst
                self.attn_sconv.forward_decode_residual_update(attn_in, sconv_states.attn, dst_view, residual_src=dst_view, **dec_base, intermediate_states_out=attn_inter_out)
            else:
                attn_out = self.attn_sconv.forward_decode(attn_in, sconv_states.attn, **dec_base, intermediate_states_out=attn_inter_out)
                res_dst.add_(attn_out.view(-1, self.hidden_size) if q_len > 1 else attn_out)

        mlp_raw = self.mlp(self._prepare_mlp_input(state, messages), stage_max_tokens=stage_max_tokens)
        mlp_in_sconv = mlp_raw.view(-1, q_len, self.hidden_size) if q_len > 1 else mlp_raw
        if state.partial.is_contiguous():
            mlp_dst_view = state.partial.view(-1, q_len, self.hidden_size) if q_len > 1 else state.partial
            self.mlp_sconv.forward_decode_residual_update(mlp_in_sconv, sconv_states.mlp, mlp_dst_view, residual_src=mlp_dst_view, **dec_base, intermediate_states_out=mlp_inter_out)
            return
        mlp_out = self.mlp_sconv.forward_decode(mlp_in_sconv, sconv_states.mlp, **dec_base, intermediate_states_out=mlp_inter_out)
        state.add_mlp_output(mlp_out.view(-1, self.hidden_size) if q_len > 1 else mlp_out)


class Inkling2Model(GptModelBase):
    def __init__(
        self, config: ModelConfig, parallelism_config: ParallelismConfig, weights: ModelWeights,
        max_generate_batch_size: int = 128, fmha_config: Any = None, py_hw_kernel_config: Any = None,
        moe_config: Any = None, exec_ctx: Any = None,
    ) -> None:
        del moe_config, exec_ctx
        super().__init__(config, parallelism_config, weights, max_generate_batch_size=max_generate_batch_size, fmha_config=fmha_config, py_hw_kernel_config=py_hw_kernel_config)
        self._cpu_target_status: Optional[Any] = None
        self.inkling2_cfg = get_inkling2_config(config)
        self.schedule = tuple(get_inkling2_logical_schedule(config))
        self.num_physical_layers = int(self.inkling2_cfg["num_physical_layers"])
        self.num_logical_layers = int(self.inkling2_cfg["num_logical_layers"])
        self.hidden_size = int(config.hidden_size)
        self.dtype = torch.bfloat16

        self.is_loop = bool(self.inkling2_cfg["loop_config"] is not None)
        if self.is_loop:
            loop_cfg = self.inkling2_cfg["loop_config"]
            self.core_start, self.core_end = int(loop_cfg["core_start"]), int(loop_cfg["core_end"])
            self.num_loop_layers = self.core_end - self.core_start
        else:
            self.core_start, self.core_end, self.num_loop_layers = -1, -1, 0

        self.n_layers_per_block = int(self.inkling2_cfg["n_layers_per_attn_res_block"])
        self.max_attn_res_blocks = max(_MIN_ATTN_RES_MAX_BLOCKS, (self.num_logical_layers // max(1, self.n_layers_per_block)) + 2)
        self.final_logit_softcapping = float(self.inkling2_cfg["final_logit_softcapping"])
        self.unpadded_vocab_size = int(
            (self.inkling2_cfg["unpadded_vocab_size"] if "unpadded_vocab_size" in self.inkling2_cfg else None)
            or config.vocab_size
        )

        g = weights.global_weights
        embed_weight = g[W.embedding]
        target_device = embed_weight.device
        self.model_device = target_device
        rms_eps = float(config.layernorm_eps)
        normalize_values = bool(self.inkling2_cfg["attn_res_normalize_values"])

        self.embed_tokens = Embedding(config, parallelism_config, embed_weight)
        self.embed_norm = RMSNorm(g[INKLING2_W.embed_norm_weight].to(device=target_device, dtype=self.dtype), eps=rms_eps)
        self.multimodal_embedding_injector = MultimodalEmbeddingInjector()
        self.attn_res_output = BlockAttentionResidual(self.hidden_size, num_queries=1, eps=rms_eps, normalize_values=normalize_values).to(target_device)
        self.attn_res_output.query.data.copy_(g[INKLING2_W.attn_res_output_query].to(device=target_device, dtype=torch.float32))
        self.final_norm = RMSNorm(g[W.final_ln_gamma].to(device=target_device, dtype=self.dtype), eps=rms_eps)

        if self.is_loop:
            self.message_attn_res: Optional[MessageAttentionResidual] = MessageAttentionResidual(
                num_loop_layers=self.num_loop_layers, hidden_size=self.hidden_size, num_messages=4, eps=rms_eps, normalize_values=normalize_values,
            ).to(target_device)
            self.message_attn_res.query.data.copy_(g[INKLING2_W.loop_cross_pass_queries].to(device=target_device, dtype=torch.float32))
        else:
            self.message_attn_res = None

        local_set = set(int(i) for i in self.inkling2_cfg["local_layer_ids"])
        self.has_local_layers = any(s.is_local for s in self.schedule)
        self.has_global_layers = any(not s.is_local for s in self.schedule)
        self.layers = nn.ModuleList([
            Inkling2DecoderLayer(
                phys_idx=pid, is_local=(pid in local_set), is_loop_core=(self.is_loop and self.core_start <= pid < self.core_end),
                cfg=self.inkling2_cfg, model_config=config, parallelism_config=parallelism_config,
                layer_weights=weights.weights[pid], target_device=target_device, dtype=self.dtype,
            )
            for pid in range(self.num_physical_layers)
        ])

        tags = ([SWA_KV_TAG] if self.has_local_layers else []) + ([FULL_KV_TAG] if self.has_global_layers else []) + [SCONV_STATE_TAG]
        self._expected_cache_tags = tuple(tags)
        self._decode_attn_res_states: Dict[Tuple[int, torch.device], Inkling2AttnResState] = {}
        self._skip_loop_partial_snap = bool(self.is_loop and (self.core_start % max(1, self.n_layers_per_block) == 0))
        self._cached_kv_cache_ref: Any = None
        self._cached_step_plans: Tuple[_StepPlan, ...] = ()
        self._cached_sconv_layer_ptrs: Optional[torch.Tensor] = None
        self._cached_sconv_layer_row_strides: Optional[torch.Tensor] = None
        self._cached_sconv_layer_needed: Optional[torch.Tensor] = None
        self._cached_sconv_max_needed: int = 0

        self.dp_rank, self.dp_size, self.ep_size = int(parallelism_config.dp_rank), int(parallelism_config.dp_size), int(parallelism_config.ep_size)
        self.cp_enabled = False
        cap_bs_raw = py_hw_kernel_config.decode_capture_batch_sizes if py_hw_kernel_config is not None else None
        valid_cap_bs = [int(b) for b in cap_bs_raw if 0 < int(b) <= int(max_generate_batch_size)] if cap_bs_raw else []
        self._has_hw_capture_cfg = py_hw_kernel_config is not None
        self._dp_ep_capture_max_bs = max(valid_cap_bs) if valid_cap_bs else int(max_generate_batch_size)
        self._dp_ep_capture_max_tokens = 0

        mtp_cfg = self.inkling2_cfg["mtp_config"] if "mtp_config" in self.inkling2_cfg else None
        if (
            self._mtp_aux_capture_layer_ids
            and mtp_cfg is not None
            and "target_layer_ids" in mtp_cfg
            and mtp_cfg["target_layer_ids"]
        ):
            raw_tids = tuple(int(lid) for lid in mtp_cfg["target_layer_ids"])
            if len(raw_tids) == len(self._mtp_aux_capture_layer_ids):
                self._mtp_aux_capture_layer_ids = raw_tids

        self._mtp_target_hidden_valid_tokens = 0
        self._speculative_commit_enabled = False
        self._sconv_transaction: Optional[_SconvTargetTransaction] = None
        self._sconv_graph_transactions: Dict[int, _SconvTargetTransaction] = {}
        self._sconv_eager_staging_buf: Optional[torch.Tensor] = None
        self._sconv_eager_undo_buf: Optional[torch.Tensor] = None
        need_status = parallelism_config.role_type in (RoleType.DECODE, RoleType.PDFUSION) and not bool(config.is_mtp) and bool(self._mtp_aux_capture_layer_ids)
        self._cpu_target_status = _prepare_inkling2_cpu_target_status(parallelism_config) if need_status else None
        self._checkpoint_hook: Optional[Callable[[str, torch.Tensor], None]] = None
        self._init_capture_context(canonical_layer=lambda h, residual=None: h, canonical_final=lambda h, residual=None: h)

    def initialize(self, init_params: Any) -> Any:
        self._cached_kv_cache_ref = None
        self._cached_step_plans = ()
        self._cached_sconv_layer_ptrs = self._cached_sconv_layer_row_strides = self._cached_sconv_layer_needed = None
        self._cached_sconv_max_needed = 0
        return super().initialize(init_params)

    def close(self) -> None:
        if self._cpu_target_status is not None:
            self._cpu_target_status.close()

    def __del__(self) -> None:
        try:
            status = self._cpu_target_status
        except AttributeError:
            status = None
        if status is not None:
            try:
                status.close(True)
            except Exception:
                pass

    def has_mtp_hidden_buffer(self) -> bool:
        return bool(self._mtp_aux_capture_layer_ids)

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        hidden = self._mtp_target_hidden_states
        if hidden is None:
            return None
        req = int(self._mtp_target_hidden_valid_tokens) if int(num_tokens) < 0 else int(num_tokens)
        if req > int(hidden.shape[0]):
            raise RuntimeError(f"requested {req} MTP target rows from {hidden.shape[0]} captured rows")
        return hidden[:req]

    def requires_speculative_target_commit(self) -> bool:
        enabled = (self.parallelism_config.role_type in (RoleType.DECODE, RoleType.PDFUSION)) and not bool(self.config.is_mtp)
        self._speculative_commit_enabled = enabled
        return enabled

    def has_speculative_target_status_reducer(self) -> bool:
        return self._cpu_target_status is not None

    def reduce_speculative_target_prepare_status(self, local_ok: bool) -> bool:
        return bool(local_ok) if self._cpu_target_status is None else self._cpu_target_status.reduce(local_ok)

    @staticmethod
    def _is_target_verify_inputs(inputs: PyModelInputs) -> bool:
        return bool(get_primary_attention_inputs(inputs).is_target_verify)

    def _release_sconv_transaction(self) -> None:
        if self._sconv_transaction is not None:
            self._sconv_transaction.reset_commit_flags()
        self._sconv_transaction = None

    def on_cuda_graph_warmup(self, inputs: PyModelInputs) -> None:
        if self._is_target_verify_inputs(inputs):
            self._sconv_transaction = None

    def on_cuda_graph_capture(self, graph_key: int, inputs: PyModelInputs) -> None:
        if not self._is_target_verify_inputs(inputs):
            return
        tx = self._sconv_transaction
        if tx is not None:
            tx.graph_key = int(graph_key)
            tx.reset_commit_flags()
            self._sconv_graph_transactions[int(graph_key)] = tx
            self._sconv_transaction = None

    def on_cuda_graph_replay(self, graph_key: int, inputs: PyModelInputs) -> None:
        if not self._is_target_verify_inputs(inputs):
            return
        graph_id = int(graph_key)
        tx = self._sconv_graph_transactions[graph_id] if graph_id in self._sconv_graph_transactions else None
        if tx is not None:
            tx.reset_commit_flags()
            self._sconv_transaction = tx

    def prepare_speculative_target_commit(self, accept_len: torch.Tensor) -> str:
        tx = self._sconv_transaction
        if tx is None:
            return ""
        if tx.accept_len is not None or tx.tentative_committed:
            return "Inkling2 speculative SConv target transaction was already prepared"
        if accept_len.dim() != 1 or accept_len.dtype != torch.int32 or not (0 < int(accept_len.numel()) <= tx.batch_size) or accept_len.device != tx.staged.device:
            return f"Inkling2 speculative SConv target commit requires device-local int32 accept_len [1..{tx.batch_size}]"
        tx.accept_len = accept_len.contiguous()
        live_b = int(tx.accept_len.numel())
        if int(self.parallelism_config.tp_size) > 1:
            num_l = int(tx.layer_ptrs.numel())
            need_shape = (num_l, live_b, 2, 3, tx.max_needed)
            buf = self._sconv_eager_undo_buf
            if buf is None or buf.shape[0] != num_l or buf.shape[1] < live_b or buf.shape[4] != tx.max_needed or buf.device != tx.staged.device:
                buf = torch.empty(need_shape, dtype=self.dtype, device=tx.staged.device)
                self._sconv_eager_undo_buf = buf
            tx.undo_buf = buf[:, :live_b]
            _run_target_sconv_tx_kernel(tx, live_b, op_mode=0)
        return ""

    def finish_speculative_target_commit(self, commit: bool) -> str:
        tx = self._sconv_transaction
        if tx is None:
            return ""
        if commit:
            if tx.accept_len is None:
                return "Inkling2 finish_speculative_target_commit(True) called before prepare"
            _run_target_sconv_tx_kernel(tx, int(tx.accept_len.numel()), op_mode=1)
            tx.tentative_committed = True
            return ""
        if tx.tentative_committed and tx.undo_buf is not None and tx.accept_len is not None:
            _run_target_sconv_tx_kernel(tx, int(tx.accept_len.numel()), op_mode=2)
        self._release_sconv_transaction()
        return ""

    def finalize_speculative_target_commit(self) -> str:
        self._release_sconv_transaction()
        return ""

    def _ensure_step_plans(self) -> Tuple[_StepPlan, ...]:
        assert self.kv_cache is not None
        if self.kv_cache is self._cached_kv_cache_ref and self._cached_step_plans:
            return self._cached_step_plans
        plans, layer_ptrs, layer_row_strides, layer_needed, max_needed = [], [], [], [], 0
        for step in self.schedule:
            phys_layer = self.layers[step.physical_idx]
            kv_tag = SWA_KV_TAG if step.is_local else FULL_KV_TAG
            kv_layer, sconv_states, kv_bs, sconv_bs, needed, base_ptr, row_stride = self._get_step_caches_with_meta(
                step.logical_idx, kv_tag, phys_layer.local_kv_dim
            )
            layer_ptrs.append(base_ptr)
            layer_row_strides.append(row_stride)
            layer_needed.append(needed)
            max_needed = max(max_needed, needed)
            plans.append(_StepPlan(
                step=step, phys_layer=phys_layer, kv_tag=kv_tag, kv_layer=kv_layer,
                sconv_layer=self.kv_cache.get_layer_cache(step.logical_idx, SCONV_STATE_TAG),
                sconv_states=sconv_states, kv_bs=kv_bs, sconv_bs=sconv_bs,
                is_loop_snap=self.is_loop and step.physical_idx == self.core_start and step.pass_idx == 0,
                is_loop_restore=self.is_loop and step.pass_idx > 0 and step.loop_layer_idx == 0,
                sconv_needed=needed, sconv_base_ptr=base_ptr, sconv_row_stride=row_stride,
            ))
        dev = self.model_device
        self._cached_sconv_layer_ptrs = torch.tensor(layer_ptrs, dtype=torch.int64, device=dev)
        self._cached_sconv_layer_row_strides = torch.tensor(layer_row_strides, dtype=torch.int64, device=dev)
        self._cached_sconv_layer_needed = torch.tensor(layer_needed, dtype=torch.int32, device=dev)
        self._cached_sconv_max_needed = max_needed
        self._cached_step_plans = tuple(plans)
        self._cached_kv_cache_ref = self.kv_cache
        return self._cached_step_plans

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False, cuda_graph_selection_mode: Optional[str] = None) -> Any:
        del inputs, cuda_graph_selection_mode
        return Inkling2GraphOwner(self._expected_cache_tags) if is_cuda_graph else None

    def _select_block_table(self, attn_in: PyAttentionInputs) -> Optional[torch.Tensor]:
        k_bt = attn_in.kv_cache_kernel_block_id_device
        bt = k_bt if (k_bt is not None and k_bt.numel() > 0) else attn_in.kv_cache_block_id_device
        return bt.unsqueeze(0) if (bt is not None and bt.ndim == 1) else bt

    def _get_or_create_decode_state(self, hidden_states: torch.Tensor) -> Inkling2AttnResState:
        key = (int(hidden_states.shape[0]), hidden_states.device)
        state = self._decode_attn_res_states[key] if key in self._decode_attn_res_states else None
        if state is None:
            state = Inkling2AttnResState(
                hidden_states, max_blocks=self.max_attn_res_blocks, n_layers_per_block=self.n_layers_per_block,
                state_dtype=torch.float32, enable_loop_buffers=self.is_loop,
            )
            if not torch.cuda.is_current_stream_capturing():
                self._decode_attn_res_states[key] = state
            return state
        state.reset(hidden_states)
        return state

    def _resolve_positions(
        self, *, attn_in: PyAttentionInputs, model_inputs: PyModelInputs, num_tokens: int, batch_size: int,
        is_prefill: bool, cu_seqlens_q: Optional[torch.Tensor], prefix_lens: Optional[torch.Tensor],
        past_lens: Optional[torch.Tensor], batch_indices: Optional[torch.Tensor], q_len_per_req: int, device: torch.device,
    ) -> torch.Tensor:
        for cand in (attn_in.combo_position_ids, model_inputs.combo_position_ids):
            if cand is not None and cand.numel() >= num_tokens:
                pos = cand[:num_tokens]
                if pos.device == device:
                    return pos if pos.dtype == torch.int32 else pos.to(torch.int32)
                if not torch.cuda.is_current_stream_capturing():
                    return pos.to(device=device, dtype=torch.int32)
        if is_prefill:
            assert cu_seqlens_q is not None and batch_indices is not None
            rel = torch.arange(num_tokens, dtype=torch.int32, device=device) - cu_seqlens_q[:-1][batch_indices]
            return (prefix_lens[batch_indices] + rel) if prefix_lens is not None else rel
        assert past_lens is not None
        if q_len_per_req == 1 and num_tokens == batch_size:
            return past_lens
        return past_lens.repeat_interleave(q_len_per_req) + torch.arange(q_len_per_req, dtype=torch.int32, device=device).repeat(batch_size)

    @staticmethod
    def _resolve_cpu_max_q_len(attn_in: PyAttentionInputs, batch_size: int, num_tokens: int) -> Optional[int]:
        if batch_size <= 1:
            return num_tokens
        cu_host = attn_in.cu_seqlens
        if cu_host is not None and not cu_host.is_cuda and cu_host.numel() >= batch_size + 1:
            return int((cu_host[1 : batch_size + 1] - cu_host[:batch_size]).max().item())
        in_host = attn_in.input_lengths
        if in_host is not None and not in_host.is_cuda and in_host.numel() >= batch_size:
            return int(in_host[:batch_size].max().item())
        return None

    @staticmethod
    def _resolve_i32_vec(dev_t: Optional[torch.Tensor], host_t: Optional[torch.Tensor], n: int, device: torch.device, allow_host: bool = True) -> Optional[torch.Tensor]:
        if dev_t is not None and dev_t.numel() >= n:
            s = dev_t[:n]
            return s if s.dtype == torch.int32 else s.to(torch.int32)
        if allow_host and host_t is not None and host_t.numel() >= n and not torch.cuda.is_current_stream_capturing():
            return host_t[:n].to(device=device, dtype=torch.int32)
        return None

    def _resolve_tag_meta(
        self, attn_in: PyAttentionInputs, model_inputs: PyModelInputs, num_tokens: int, device: torch.device, *,
        need_positions: bool = True, need_kv_lens: bool = True, need_past_lens: bool = True,
        shared_seq_idx_cache: Optional[Dict[int, torch.Tensor]] = None,
    ) -> _ResolvedTagMeta:
        is_target_verify = bool(attn_in.is_target_verify)
        is_prefill = bool(attn_in.is_prefill) and not is_target_verify
        block_table = self._select_block_table(attn_in)

        if is_prefill:
            cu_dev, cu_host, in_dev = attn_in.cu_seqlens_device, attn_in.cu_seqlens, attn_in.input_lengths_device
            if cu_dev is not None and cu_dev.numel() >= 2:
                cu_seqlens_q = cu_dev if cu_dev.dtype == torch.int32 else cu_dev.to(torch.int32)
            elif cu_host is not None and cu_host.numel() >= 2:
                cu_seqlens_q = cu_host.to(device=device, dtype=torch.int32)
            elif in_dev is not None and in_dev.numel() >= 1:
                cu_seqlens_q = torch.zeros(int(in_dev.numel()) + 1, dtype=torch.int32, device=device)
                cu_seqlens_q[1:] = (in_dev if in_dev.dtype == torch.int32 else in_dev.to(torch.int32)).cumsum(0)
            else:
                cu_seqlens_q = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)

            batch_size = int(cu_seqlens_q.shape[0]) - 1
            prefix_lens = self._resolve_i32_vec(attn_in.prefix_lengths_device, attn_in.prefix_lengths, batch_size, device)
            if prefix_lens is None:
                prefix_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)
            kv_lens = (prefix_lens + (cu_seqlens_q[1:] - cu_seqlens_q[:-1])).to(torch.int32) if need_kv_lens else None

            cu_key = id(cu_seqlens_q)
            if shared_seq_idx_cache is not None and cu_key in shared_seq_idx_cache:
                seq_idx = shared_seq_idx_cache[cu_key]
            else:
                seq_idx = prepare_sconv_prefill_seq_idx(cu_seqlens_q, num_tokens)
                if shared_seq_idx_cache is not None:
                    shared_seq_idx_cache[cu_key] = seq_idx

            positions = self._resolve_positions(
                attn_in=attn_in, model_inputs=model_inputs, num_tokens=num_tokens, batch_size=batch_size,
                is_prefill=True, cu_seqlens_q=cu_seqlens_q, prefix_lens=prefix_lens, past_lens=None,
                batch_indices=seq_idx, q_len_per_req=0, device=device,
            ) if need_positions else None
            max_q_len = self._resolve_cpu_max_q_len(attn_in, batch_size, num_tokens) if need_positions else None
            return _ResolvedTagMeta(True, False, block_table, cu_seqlens_q, prefix_lens, kv_lens, None, positions, seq_idx, seq_idx, 0, max_q_len, None)

        seq_p1, pref_dev = attn_in.sequence_lengths_plus_1_device, attn_in.prefix_lengths_device
        if block_table is not None and block_table.numel() > 0:
            batch_size = int(block_table.shape[0])
        elif seq_p1 is not None and seq_p1.numel() > 0:
            batch_size = int(seq_p1.shape[0])
        elif pref_dev is not None and pref_dev.numel() > 0:
            batch_size = int(pref_dev.shape[0])
        else:
            batch_size = num_tokens

        if is_target_verify:
            q_len = max(1, num_tokens // max(1, batch_size))
            past_lens = self._resolve_i32_vec(pref_dev, attn_in.prefix_lengths, batch_size, device)
            if past_lens is None:
                past_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)
            kv_lens = None
            if need_kv_lens:
                q_lens = self._resolve_i32_vec(attn_in.input_lengths_device, attn_in.input_lengths, batch_size, device)
                if q_lens is None:
                    q_lens = torch.full((batch_size,), q_len, dtype=torch.int32, device=device)
                kv_lens = (past_lens + q_lens).to(torch.int32)
            batch_indices = torch.arange(batch_size, dtype=torch.int32, device=device).repeat_interleave(q_len) if (need_positions and num_tokens != batch_size) else None
        else:
            q_len = 1
            kv_lens = self._resolve_i32_vec(seq_p1, None, batch_size, device, allow_host=False)
            if kv_lens is None:
                p_vec = self._resolve_i32_vec(pref_dev, attn_in.sequence_lengths, batch_size, device)
                kv_lens = (p_vec + 1) if p_vec is not None else torch.ones(batch_size, dtype=torch.int32, device=device)
            past_lens = (kv_lens - 1).to(torch.int32) if (need_past_lens or need_positions) else None
            batch_indices = None

        positions = self._resolve_positions(
            attn_in=attn_in, model_inputs=model_inputs, num_tokens=num_tokens, batch_size=batch_size,
            is_prefill=False, cu_seqlens_q=None, prefix_lens=None, past_lens=past_lens,
            batch_indices=batch_indices, q_len_per_req=q_len, device=device,
        ) if need_positions else None

        max_kv_len = None
        if need_kv_lens and batch_size > 0 and not torch.cuda.is_current_stream_capturing():
            seq_host = attn_in.sequence_lengths
            if seq_host is not None and not seq_host.is_cuda and seq_host.numel() >= batch_size:
                max_kv_len = int(seq_host[:batch_size].max().item()) + (q_len if is_target_verify else 1)

        return _ResolvedTagMeta(False, is_target_verify, block_table, None, None, kv_lens, past_lens, positions, batch_indices, None, q_len, None, max_kv_len)

    @staticmethod
    def _view_layer_sconv_cache(kv_cache_base: torch.Tensor, d_kv: int, hidden_size: int) -> torch.Tensor:
        if kv_cache_base.ndim == 3:
            return kv_cache_base
        if kv_cache_base.ndim != 2:
            raise ValueError(f"Expected 2D or 3D sconv_state cache, got {tuple(kv_cache_base.shape)}")
        needed = 2 * d_kv + 2 * hidden_size
        min_elems = 3 * needed
        num_blocks, stride_elems = kv_cache_base.shape
        if stride_elems < min_elems:
            raise ValueError(f"sconv_state stride {stride_elems} < required 3 * {needed} = {min_elems}")
        return (kv_cache_base if stride_elems == min_elems else kv_cache_base[:, :min_elems]).view(num_blocks, 3, needed)

    def _begin_aux_capture(self, num_tokens: int, device: torch.device, is_target_verify: bool) -> Optional[torch.Tensor]:
        if not self._mtp_aux_capture_layer_ids:
            return None
        width = len(self._mtp_aux_capture_layer_ids) * self.hidden_size
        buf = self._mtp_target_graph_buffer if is_target_verify else self._mtp_target_prompt_buffer
        if buf is None or int(buf.shape[0]) < num_tokens or int(buf.shape[1]) != width or buf.dtype != self.dtype or buf.device != device:
            buf = torch.empty((num_tokens, width), dtype=self.dtype, device=device)
            if is_target_verify:
                self._mtp_target_graph_buffer = buf
            else:
                self._mtp_target_prompt_buffer = buf
        return buf[:num_tokens]

    def _word_embedding(self, inputs: PyModelInputs) -> torch.Tensor:
        if inputs.input_ids.numel() > 0:
            emb_in = inputs.embedding_inputs
            raw_emb = self.embed_tokens(
                inputs.input_ids, inputs.combo_position_ids,
                emb_in.combo_tokens_type_ids if emb_in is not None else None,
                emb_in.text_tokens_mask if emb_in is not None else None,
            )
            hidden_states = self.embed_norm(raw_emb)
        elif inputs.input_hiddens is not None and inputs.input_hiddens.numel() > 0:
            hidden_states = self.embed_norm(inputs.input_hiddens.to(self.dtype))
        else:
            dev = inputs.input_ids.device if inputs.input_ids.is_cuda else self.embed_tokens.weight.device
            return torch.empty((0, self.hidden_size), dtype=self.dtype, device=dev)

        mm_inputs = inputs.multimodal_inputs
        if mm_inputs is not None and mm_inputs.multimodal_features:
            hidden_states = self.multimodal_embedding_injector(hidden_states, mm_inputs.multimodal_features, mm_inputs.mm_features_locs)
        return hidden_states

    def _get_step_caches_with_meta(self, logical_idx: int, kv_tag: str, d_kv: int) -> Tuple[LayerKVCache, LayerSconvStates, int, int, int, int, int]:
        assert self.kv_cache is not None
        kv_layer = self.kv_cache.get_layer_cache(logical_idx, kv_tag)
        sconv_layer = self.kv_cache.get_layer_cache(logical_idx, SCONV_STATE_TAG)
        base = sconv_layer.kv_cache_base
        sconv_states = slice_layer_sconv_states(self._view_layer_sconv_cache(base, d_kv, self.hidden_size), d_kv, self.hidden_size)
        return kv_layer, sconv_states, int(kv_layer.seq_size_per_block), int(sconv_layer.seq_size_per_block), 2 * d_kv + 2 * self.hidden_size, int(base.data_ptr()), int(base.stride(0))

    def _alloc_sconv_staging(self, batch_size: int, q_len: int, device: torch.device, capturing: bool) -> torch.Tensor:
        num_l, max_needed = self.num_logical_layers, self._cached_sconv_max_needed
        shape = (num_l, batch_size, q_len, 3, max_needed)
        if capturing:
            return torch.empty(shape, dtype=self.dtype, device=device)
        buf = self._sconv_eager_staging_buf
        if buf is None or buf.shape[0] != num_l or buf.shape[1] < batch_size or buf.shape[2] < q_len or buf.shape[4] != max_needed or buf.device != device:
            buf = torch.empty(shape, dtype=self.dtype, device=device)
            self._sconv_eager_staging_buf = buf
        return buf[:, :batch_size, :q_len]

    def _build_cache_store_writers(self, attn_val: Any) -> Dict[str, Any]:
        if self.kv_cache is None:
            return {}
        writers: Dict[str, Any] = {}
        for tag in self._expected_cache_tags:
            tag_in = select_attention_inputs_for_tag(attn_val, tag)
            if bool(tag_in.is_prefill) and not bool(tag_in.is_target_verify):
                writer = create_write_cache_store_impl(tag_in, self.kv_cache)
                if writer is not None:
                    writers[tag] = writer
        return writers

    def _run_layer_loop_and_head(
        self, *, step_plans: Tuple[_StepPlan, ...], state: Inkling2AttnResState, attn_val: Any,
        sconv_meta: _ResolvedTagMeta, aux_buf: Optional[torch.Tensor], aux_slots: Dict[int, int],
        need_layer_bf16: bool, capture: Any, step_fn: Any, num_tokens: int, capturing: bool,
    ) -> PyModelOutputs:
        skip_partial, msg_attn_res, hook = self._skip_loop_partial_snap, self.message_attn_res, self._checkpoint_hook
        cache_store_writers = self._build_cache_store_writers(attn_val) if sconv_meta.is_prefill else {}

        for plan in step_plans:
            step = plan.step
            if plan.is_loop_snap:
                state.save_snapshot(skip_partial_copy=skip_partial)
            elif plan.is_loop_restore:
                state.restore_snapshot(save_prev_pass=True, skip_first_loop_block=1, restore_partial=not skip_partial)

            if aux_buf is not None and step.logical_idx in aux_slots:
                start = aux_slots[step.logical_idx] * self.hidden_size
                aux_buf[:, start : start + self.hidden_size].copy_(state.partial.to(aux_buf.dtype))

            messages = msg_attn_res(state.prev_pass_states, step.loop_layer_idx) if (msg_attn_res is not None and step.pass_idx > 0) else None
            step_fn(plan, step, messages)

            if cache_store_writers:
                for writer, layer_cache in (
                    (
                        cache_store_writers[plan.kv_tag] if plan.kv_tag in cache_store_writers else None,
                        plan.kv_layer,
                    ),
                    (
                        cache_store_writers[SCONV_STATE_TAG] if SCONV_STATE_TAG in cache_store_writers else None,
                        plan.sconv_layer,
                    ),
                ):
                    if writer is not None:
                        writer(layer_cache)

            if need_layer_bf16:
                layer_out_bf16 = state.partial.to(self.dtype)
                capture.capture_layer(step.logical_idx, layer_out_bf16)
                if hook is not None:
                    hook(f"logical_{step.logical_idx}", layer_out_bf16)

        final_hidden = self.attn_res_output(state.active_states, norm_weights=self.final_norm.weight.data, out_dtype=self.dtype).squeeze(0)
        if hook is not None:
            hook("final_hidden", final_hidden)
        if aux_buf is not None and self.num_logical_layers in aux_slots:
            start = aux_slots[self.num_logical_layers] * self.hidden_size
            aux_buf[:, start : start + self.hidden_size].copy_(final_hidden)

        outputs = capture.finalize(final_hidden)
        if aux_buf is not None:
            self._mtp_target_hidden_states = aux_buf
            if not capturing:
                self._mtp_target_hidden_valid_tokens = num_tokens
            outputs.mtp_target_hidden_states = aux_buf
        return outputs

    def _resolve_dp_ep_stage_max_tokens(self, local_tokens: int, q_len: int, device: torch.device, capturing: bool) -> Optional[int]:
        if self.dp_size <= 1 or self.ep_size <= 1 or not torch.distributed.is_initialized():
            return None
        if capturing:
            if self._has_hw_capture_cfg:
                cap_tokens = max(local_tokens, self._dp_ep_capture_max_bs * max(1, q_len), self._dp_ep_capture_max_tokens)
            elif self._dp_ep_capture_max_tokens > 0:
                cap_tokens = max(local_tokens, self._dp_ep_capture_max_tokens)
            else:
                cap_tokens = Inkling2SparseMoe._resolve_stage_pad_tokens(local_tokens, device, None, True)
            self._dp_ep_capture_max_tokens = cap_tokens
            return cap_tokens
        return Inkling2SparseMoe._resolve_stage_pad_tokens(local_tokens, device, None, False)

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        hidden_states = self._word_embedding(inputs)
        if self._checkpoint_hook is not None:
            self._checkpoint_hook("post_embed_norm", hidden_states)
        if self.kv_cache is None:
            return PyModelOutputs(hidden_states)

        num_tokens, device, capturing = int(hidden_states.shape[0]), hidden_states.device, torch.cuda.is_current_stream_capturing()
        step_plans = self._ensure_step_plans()
        if num_tokens == 0:
            stage_max_tokens = self._resolve_dp_ep_stage_max_tokens(0, 1, device, capturing)
            if stage_max_tokens is not None and stage_max_tokens > 0:
                zero_h = hidden_states.reshape(0, self.hidden_size)
                for plan in step_plans:
                    _ = plan.phys_layer.mlp(zero_h, stage_max_tokens=stage_max_tokens)
            return PyModelOutputs(hidden_states)

        attn_val = get_attention_inputs_value(inputs)
        meta_by_tag: Dict[str, _ResolvedTagMeta] = {}
        shared_seq_idx_cache: Dict[int, torch.Tensor] = {}
        resolved_by_key: Dict[Tuple[int, bool], _ResolvedTagMeta] = {}
        for tag in self._expected_cache_tags:
            tag_in = select_attention_inputs_for_tag(attn_val, tag)
            need_full = tag != SCONV_STATE_TAG
            cache_key = (id(tag_in), need_full)
            if cache_key not in resolved_by_key:
                resolved_by_key[cache_key] = self._resolve_tag_meta(
                    tag_in, inputs, num_tokens, device, need_positions=need_full, need_kv_lens=need_full,
                    need_past_lens=not need_full, shared_seq_idx_cache=shared_seq_idx_cache,
                )
            meta_by_tag[tag] = resolved_by_key[cache_key]

        sconv_meta = meta_by_tag[SCONV_STATE_TAG]
        capture = self.capture_context(bool(inputs.capture_hidden_states))
        need_layer_bf16 = bool(capture.enabled) or (self._checkpoint_hook is not None)
        aux_buf = self._begin_aux_capture(num_tokens, device, sconv_meta.is_target_verify)
        aux_slots = {int(lid): idx for idx, lid in enumerate(self._mtp_aux_capture_layer_ids)} if aux_buf is not None else {}
        stage_max_tokens = self._resolve_dp_ep_stage_max_tokens(num_tokens, max(1, int(sconv_meta.q_len_per_req)), device, capturing)

        sconv_staged: Optional[torch.Tensor] = None
        if sconv_meta.is_prefill:
            state = Inkling2AttnResState(hidden_states, max_blocks=self.max_attn_res_blocks, n_layers_per_block=self.n_layers_per_block, state_dtype=torch.float32, enable_loop_buffers=self.is_loop)
            sconv_kwargs: Dict[str, Any] = {
                "is_prefill": True, "states": None, "cu_seqlens": sconv_meta.cu_seqlens_q,
                "block_table": sconv_meta.block_table, "prefix_lens": sconv_meta.prefix_lens, "block_size": 0, "seq_idx": sconv_meta.seq_idx,
            }
        else:
            state = self._get_or_create_decode_state(hidden_states)
            sconv_kwargs = {
                "is_prefill": False, "states": None, "block_table": sconv_meta.block_table,
                "past_lens": sconv_meta.past_lens, "block_size": 0, "q_len_per_req": sconv_meta.q_len_per_req,
            }
            if self._speculative_commit_enabled and sconv_meta.is_target_verify:
                assert sconv_meta.past_lens is not None and sconv_meta.block_table is not None
                tx_batch, tx_q_len = int(sconv_meta.past_lens.shape[0]), int(sconv_meta.q_len_per_req)
                sconv_staged = self._alloc_sconv_staging(tx_batch, tx_q_len, device, capturing)
                assert self._cached_sconv_layer_ptrs is not None and self._cached_sconv_layer_row_strides is not None and self._cached_sconv_layer_needed is not None
                self._sconv_transaction = _SconvTargetTransaction(
                    batch_size=tx_batch, q_len=tx_q_len, staged=sconv_staged, past_lens=sconv_meta.past_lens,
                    block_table=sconv_meta.block_table, sconv_block_size=int(step_plans[0].sconv_bs),
                    layer_ptrs=self._cached_sconv_layer_ptrs, layer_row_strides=self._cached_sconv_layer_row_strides,
                    layer_needed=self._cached_sconv_layer_needed, max_needed=self._cached_sconv_max_needed,
                )

        def _run_step(plan, step, messages):
            sconv_kwargs["block_size"] = plan.sconv_bs
            plan.phys_layer.forward_step(
                step=step, state=state, messages=messages, kv_cache_layer=plan.kv_layer, sconv_states=plan.sconv_states,
                kv_meta=meta_by_tag[plan.kv_tag], sconv_meta=sconv_meta, sconv_block_size=plan.sconv_bs, kv_block_size=plan.kv_bs,
                sconv_kwargs=sconv_kwargs, stage_max_tokens=stage_max_tokens,
                sconv_stage=(sconv_staged[step.logical_idx] if sconv_staged is not None else None),
                init_hidden_states=(hidden_states if step.physical_idx == 0 else None),
            )

        return self._run_layer_loop_and_head(
            step_plans=step_plans, state=state, attn_val=attn_val, sconv_meta=sconv_meta,
            aux_buf=aux_buf, aux_slots=aux_slots, need_layer_bf16=need_layer_bf16,
            capture=capture, step_fn=_run_step, num_tokens=num_tokens, capturing=capturing,
        )

    def _apply_logit_softcap_and_vocab_mask(self, logits: torch.Tensor) -> torch.Tensor:
        out = logits.float()
        if self.final_logit_softcapping > 0.0:
            cap = self.final_logit_softcapping
            out = cap * torch.tanh(out / cap)
        else:
            out = out.clone()
        local_vocab = int(out.shape[-1])
        tp_rank = int(self.parallelism_config.tp_rank or 0) if self.parallelism_config is not None else 0
        vocab_start = tp_rank * local_vocab
        if self.unpadded_vocab_size < vocab_start + local_vocab:
            if vocab_start >= self.unpadded_vocab_size:
                out.fill_(float("-inf"))
            else:
                out[..., self.unpadded_vocab_size - vocab_start :].fill_(float("-inf"))
        return out if out.is_contiguous() else out.contiguous()

    def _post_process_local_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return self._apply_logit_softcap_and_vocab_mask(logits)
