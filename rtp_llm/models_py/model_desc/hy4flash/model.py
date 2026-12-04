"""Hy4-flash framework-facing python model (M2b: materialization + paged
prefill/decode through the hy4flash KV pool bridge).

Mirrors the DeepSeekV4Model contract (deepseek_v4_model.py): GptModelBase
subclass owning a module transformer; ``_initialize_impl`` materializes it
from the framework's ``ModelWeights`` (W-keyed dicts) once the loader has
run, and binds the engine ``LayeredKVCache``.  FP8 e4m3 128x128-block
attention tensors are dequantized to BF16 here for the oracle-precision
bring-up path (scales are BF16 in the Hy4 checkpoint — ``scale.float()``
before the multiply).  The MoE expert tensors pass through as the raw fp8
kernels + block scales (the fused DeepGEMM executor is the default
production path; the ``rtp_fused_moe`` opt-in key was removed 2026-11-20 —
a checkpoint without raw fp8 expert tensors still dequantizes to BF16).

Engram hash tables are host-staged at initialize (dsv41
``_load_extra_weights`` precedent).  Forward dispatches prefill and decode
onto ``rtp_llm.models_py.modules.hy4flash.paged`` (the ``OracleKVCache`` ->
``LayerKVCache`` bridge); every pool/wiring mismatch fails loud with
``HY4_PAGED_*`` tags — no silent degradation.

Module-TP/EP (P3): ``_thread_parallelism`` mirrors the framework
parallelism onto ``hy4_args`` (attn-tp for the head split, ep for the
expert window) and refuses the combinations the eager collectives cannot
serve (ep != tp or dp > 1 with ep > 1). Under EP the raw expert kernels
arrive rank-local (MoeAtomicWeight stacked_ckpt_keys +
``get_selected_experts``) while their scale companions stay FULL —
``_slice_expert_scale`` cuts them to the same window before the dequant.
"""

import logging
import os
import socket
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist

from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.paged import (
    paged_forward,
    prepare_image_plan,
    select_primary_attention_inputs,
)
from rtp_llm.models_py.modules.hy4flash.transformer import Hy4Transformer
from rtp_llm.models_py.utils.arch import get_sm
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W

try:
    _ = torch.UntypedStorage.from_file
    _HAS_STORAGE_FROM_FILE = True
except AttributeError:
    _HAS_STORAGE_FROM_FILE = False

_FP8_SCALE_KEYS = {
    W.hy4_q_a_w: W.hy4_q_a_s,
    W.hy4_kv_a_w: W.hy4_kv_a_s,
    W.hy4_q_b_w: W.hy4_q_b_s,
    W.hy4_o_w: W.hy4_o_s,
    W.hy4_gate_w: W.hy4_gate_s,
    W.hy4_dense_w1: W.hy4_dense_s1,
    W.hy4_dense_w2: W.hy4_dense_s2,
    W.hy4_dense_w3: W.hy4_dense_s3,
    W.hy4_shared_w1: W.hy4_shared_s1,
    W.hy4_shared_w2: W.hy4_shared_s2,
    W.hy4_shared_w3: W.hy4_shared_s3,
    W.hy4_routed_expert_down_w: W.hy4_routed_expert_down_s,
    W.hy4_routed_expert_up_w: W.hy4_routed_expert_up_s,
}
_GRAPH_TAGS = ("hy_kv", "indexer_kv", "swa_kv")


def _active_graph_tags(args) -> tuple:
    tags = []
    if any(args.is_indexed(i) for i in range(args.n_layers)):
        tags.append("hy_kv")
    if any(args.has_own_indexer(i) for i in range(args.n_layers)):
        tags.append("indexer_kv")
    if any(not args.is_indexed(i) for i in range(args.n_layers)):
        tags.append("swa_kv")
    return tuple(tags)


def _expand_block_scale(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    block = 128
    s = scale.float()
    s = s.repeat_interleave(block, dim=0)[:rows]
    s = s.repeat_interleave(block, dim=1)[:, :cols]
    return s


def _slice_expert_scale(
    scale: torch.Tensor, kernel: torch.Tensor, args
) -> torch.Tensor:
    """Row-slice a FULL [E, ...] expert scale to the rank's local window.

    The expert scale companions (hy4_moe_gate_up_s / hy4_moe_down_s) are
    plain AtomicWeights — they never ride ``get_selected_experts``, so under
    EP every rank receives the full [E, blocks] tensor while the kernels
    arrive expert-local. The local window is the contiguous block
    ``ep_rank * E_local`` (the identity-phy2log mapping the loader uses);
    indexing the local kernel rows against the unsliced scale would use the
    WRONG expert's scale on every rank but ep_rank 0 — silent corruption,
    hence this explicit cut with a shape contract that fails loud.
    """
    n_local = int(kernel.shape[0])
    n_scale = int(scale.shape[0])
    if n_scale == n_local:
        return scale
    if n_scale != int(args.n_routed_experts):
        raise ValueError(
            f"HY4_MOE_SCALE_ROWS: expert scale rows {n_scale} match neither "
            f"the local kernel experts {n_local} nor the global expert count "
            f"{args.n_routed_experts}"
        )
    start = int(args.ep_rank) * n_local
    return scale[start : start + n_local]


def _executor_usable(args, raw: Dict) -> bool:
    """Availability triage for the fused DeepGEMM executor arm: the raw
    fp8 stacks must be present, the geometry 128-aligned (the executor's
    grouped-GEMM contract), and the runtime able to build it (CUDA +
    deep_gemm). Anything else takes the dequantized eager arm — with a
    warning when raw fp8 WAS present, so the lane loss is observable."""
    if W.hy4_moe_gate_up_w not in raw or W.hy4_moe_gate_up_s not in raw:
        return False
    expert_hidden = args.routed_expert_hidden or args.dim
    geometry_ok = args.moe_inter_dim % 128 == 0 and expert_hidden % 128 == 0
    runtime_ok = torch.cuda.is_available()
    if runtime_ok:
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm

        runtime_ok = has_deep_gemm()
    if not (geometry_ok and runtime_ok):
        logging.warning(
            "HY4_FUSED_MOE_FALLBACK: raw fp8 expert stacks present but the "
            "DeepGEMM executor is unusable here (geometry_ok=%s, "
            "runtime_ok=%s) — dequantizing to the eager oracle arm",
            geometry_ok,
            runtime_ok,
        )
    return geometry_ok and runtime_ok


def _sparse_expert_weights(args, raw: Dict, lw: Dict) -> None:
    """Fill the l-MoE expert entries of ``lw`` from the raw layer dict.

    Fused path (DEFAULT): the raw e4m3 kernels + fp32 block
    scales pass through under the executor contract keys — no dequant
    (Hy4LatentMoe adapts the half order and the UE8M0 scale format for
    DeepGEMM; the gate/up halves stay checkpoint gate-first order here, the
    swap lives with the fused builder in the module). Single-GPU lane —
    ep_size > 1 is refused by the module.

    No raw fp8 tensors present (a non-FP8 checkpoint), or the executor is
    unusable in this context (CPU-only fixture, missing deep_gemm,
    non-128-aligned geometry): dequantize to bf16 into the module's generic
    W.moe_w1/W.moe_w2 entries and mark ``args.fused_moe_executor = False``
    (desc-set plumbing block.py threads into Hy4LatentMoe) — the eager arm.
    The fallback WARNS when raw fp8 was present but unusable, so a real
    deployment silently losing the fused lane is visible in the logs.
    """
    if W.hy4_moe_gate_up_s2 in raw and W.hy4_moe_down_s2 in raw:
        up_kernel = raw[W.hy4_moe_gate_up_w]
        down_kernel = raw[W.hy4_moe_down_w]
        lw[W.moe_w1] = up_kernel
        lw[W.moe_s1] = _slice_expert_scale(raw[W.hy4_moe_gate_up_s], up_kernel, args)
        lw[W.moe_w1_s2] = _slice_expert_scale(
            raw[W.hy4_moe_gate_up_s2], up_kernel, args
        )
        if W.hy4_moe_gate_up_i_s in raw:
            lw[W.moe_w1_i_s] = _slice_expert_scale(
                raw[W.hy4_moe_gate_up_i_s], up_kernel, args
            )
        lw[W.moe_w2] = down_kernel
        lw[W.moe_s2] = _slice_expert_scale(raw[W.hy4_moe_down_s], down_kernel, args)
        lw[W.moe_w2_s2] = _slice_expert_scale(raw[W.hy4_moe_down_s2], down_kernel, args)
        if W.hy4_moe_down_i_s in raw:
            lw[W.moe_w2_i_s] = _slice_expert_scale(
                raw[W.hy4_moe_down_i_s], down_kernel, args
            )
        return
    if _executor_usable(args, raw):
        # Scale companions arrive FULL [E, blocks] under module-EP (they are
        # plain AtomicWeights — they never ride get_selected_experts). The
        # fused builder consumes them RAW, so the window cut must happen
        # HERE exactly like the eager branch below; skipping it crashed the
        # requant at E_local vs E (full-model TP8+EP8 first light) and, on
        # shapes that pass, would silently dequant with the WRONG expert's
        # scale on every rank but ep_rank 0.
        up_kernel = raw[W.hy4_moe_gate_up_w]
        down_kernel = raw[W.hy4_moe_down_w]
        lw[W.moe_w1] = up_kernel
        lw[W.moe_s1] = _slice_expert_scale(raw[W.hy4_moe_gate_up_s], up_kernel, args)
        lw[W.moe_w2] = down_kernel
        lw[W.moe_s2] = _slice_expert_scale(raw[W.hy4_moe_down_s], down_kernel, args)
        return
    # Dequant arm: tell block.py's Hy4LatentMoe construction to stay eager
    # (desc-set plumbing — never read from any config surface).
    args.fused_moe_executor = False
    for name, kernel_key, scale_key in (
        (W.moe_w1, W.hy4_moe_gate_up_w, W.hy4_moe_gate_up_s),
        (W.moe_w2, W.hy4_moe_down_w, W.hy4_moe_down_s),
    ):
        if kernel_key in raw:
            kernel = raw[kernel_key]
            scale = raw[scale_key] if scale_key in raw else None
            if scale is not None:
                scale = _slice_expert_scale(scale, kernel, args)
            lw[name] = (
                _dequant_block_fp8(kernel, scale) if scale is not None else kernel
            )
    # The per-expert dequant transients leave large transient allocations;
    # release the caching-allocator blocks before the next layer piles on
    # (the loader side keeps its own ~68 GiB of live tensors around).
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _dequant_block_fp8(kernel: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """e4m3 [R, C] (or [E, R, C]) + block scales [ceil(R/128), ceil(C/128)]
    (or [E, ...], BF16) -> bf16 dequantized tensor.

    Chunked over the leading (expert) axis: the full-tensor fp32 expansion
    of a 512-expert [E, 3072, 1536] kernel needs ~28 GiB of transients and
    OOMs a card that already holds the loaded weights (smoke r10). The
    per-expert path peaks at ~50 MiB. Sub-block mini shapes are handled by
    the row/col slicing."""
    if kernel.dim() == 2:
        s = _expand_block_scale(scale, kernel.shape[0], kernel.shape[1])
        return (kernel.float() * s).to(torch.bfloat16)
    if kernel.dim() == 3:
        out = torch.empty(kernel.shape, dtype=torch.bfloat16, device=kernel.device)
        for expert in range(kernel.shape[0]):
            k_e = kernel[expert].float()
            s_e = _expand_block_scale(scale[expert], kernel.shape[1], kernel.shape[2])
            out[expert] = (k_e * s_e).to(torch.bfloat16)
        return out
    raise ValueError(f"unexpected fp8 tensor rank {kernel.dim()}")


class Hy4FlashModel(GptModelBase):
    """Framework-facing Hy4-flash model (oracle bring-up path)."""

    def __init__(
        self,
        config,
        parallelism_config,
        weight,
        max_generate_batch_size: int = 8,
        fmha_config=None,
        py_hw_kernel_config=None,
        moe_config=None,
        repeat_layer_weights: bool = False,
    ):
        super().__init__(
            config,
            parallelism_config,
            weight,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        self._local_rank = 0
        self._local_world_size = 1
        self._world_rank = 0
        self._world_size = 1
        self._dp_capture_pad_tokens = 0
        self.hy4_args = Hy4Args.from_model_config(config)
        self._thread_parallelism(parallelism_config)
        if moe_config is not None:
            # The engine MoeConfig owns the fused executor's masked-path
            # budget; mirror the adapter default when the field is absent.
            self.hy4_args.masked_max_token_num = int(moe_config.masked_max_token_num)
        # On SM9x/SM100/SM103, CUDA Graph decode/sp_verify already selects
        # DeepGemmHybridExecutor.execute_masked unconditionally via
        # _is_cuda_graph_warmup_or_capture() regardless of masked_max_token_num.
        # Setting masked_max_token_num = 0 on non-SM120 keeps all eager prefills
        # (cold or prefix-cache hit, regardless of q_len) on execute_contiguous
        # so silu+fp8_quant rounding never switches between baseline and cached
        # requests. SM120 still uses its masked_max_token_num policy.
        enable_cuda_graph = bool(
            py_hw_kernel_config is not None and py_hw_kernel_config.enable_cuda_graph
        )
        if torch.cuda.is_available() and get_sm()[0] != 12:
            self.hy4_args.masked_max_token_num = 0
        elif enable_cuda_graph and self.hy4_args.ep_size > 1:
            self.hy4_args.masked_max_token_num = max(
                int(self.hy4_args.masked_max_token_num),
                64 * int(self.hy4_args.ep_size),
            )
        # Thread the engine's graph flag into the fused executor's config
        # (branch review P1): the duck config previously hardcoded False,
        # so every captured model ran the executor's non-graph-optimized
        # dispatch. The HWKernelConfig carries the server's
        # --enable_cuda_graph binding through the desc. SM120 GATE: the
        # executor's graph-optimized dispatch (and the strategy-level
        # ``not enable_cuda_graph or sm == 12`` eligibility check,
        # deepgemm_hybrid_executor.py:204) is SM120-only — on SM9x/SM103
        # threading True here made the whole fp8_per_block_no_dp strategy
        # REJECT at load ("No suitable MOE strategy", r4/r5/r9 root cause)
        # instead of taking the non-optimized dispatch the graph contract
        # already proved green. The flag means "use the graph-optimized
        # dispatch", not "the engine has graphs".
        if enable_cuda_graph and get_sm()[0] == 12:
            self.hy4_args.fused_moe_cuda_graph = True
        self._ckpt_path: str = config.ckpt_path
        self._repeat_layer_weights: bool = bool(repeat_layer_weights)
        self.transformer: Optional[Hy4Transformer] = None
        self._engram_layers = ()
        self._image_plan: Optional[Any] = None

    def _thread_parallelism(self, parallelism_config) -> None:
        """Thread the framework parallelism into ``hy4_args``.

        Accepted topologies:
          * TP + EP (default): ``not cp_enabled, dp == 1, ep == tp`` (reduces over Group.TP)
          * DP + EP: ``attn_tp == 1, not cp_enabled, dp >= 1, ep == dp`` (Group.STAGE AllGather+ReduceScatter)
          * CP + EP: ``cp_enabled, attn_tp == 1, dp == 1, ep == raw_tp`` (Group.STAGE AllGather+ReduceScatter)
          * ``ep == 1`` with single-rank/DP/CP attention (failing loud on ``cp and (dp>1 or attn_tp>1)``)
        """
        args = self.hy4_args
        if parallelism_config is None:
            return
        args.tp_size = int(parallelism_config.get_attn_tp_size() or 1)
        args.tp_rank = int(parallelism_config.get_attn_tp_rank() or 0)
        raw_tp_size = int(parallelism_config.tp_size or args.tp_size)
        raw_tp_rank = int(parallelism_config.tp_rank or args.tp_rank)
        try:
            prefill_cp_cfg = parallelism_config.prefill_cp_config
        except AttributeError:
            prefill_cp_cfg = None
        cp_enabled = (
            bool(prefill_cp_cfg.is_enabled()) if prefill_cp_cfg is not None else False
        )
        try:
            cp_kv_sharded = (
                bool(prefill_cp_cfg.kv_cache_sharded)
                if prefill_cp_cfg is not None
                else False
            )
        except AttributeError:
            cp_kv_sharded = False
        if cp_enabled and cp_kv_sharded:
            raise ValueError(
                "HY4_CP_SHARDED_KV_UNSUPPORTED: Hy4-Flash CP+EP prefill requires "
                "prefill_cp_kv_cache_sharded=0 (replicated full KV pools per CP rank)"
            )
        args.cp_enabled = cp_enabled
        args.cp_size = raw_tp_size if cp_enabled else 1
        args.cp_rank = raw_tp_rank if cp_enabled else 0
        args.ep_size = int(parallelism_config.ep_size or 1)
        args.ep_rank = int(parallelism_config.ep_rank or 0)
        args.dp_size = int(parallelism_config.dp_size or 1)
        args.dp_rank = int(parallelism_config.dp_rank or 0)
        self._local_rank = int(parallelism_config.local_rank or 0)
        self._local_world_size = int(parallelism_config.local_world_size or 1)
        self._world_rank = int(parallelism_config.world_rank or 0)
        self._world_size = int(parallelism_config.world_size or 1)
        if args.cp_enabled and (args.dp_size > 1 or args.tp_size > 1):
            raise ValueError(
                "HY4_MODULE_TP_UNSUPPORTED: CP requires dp=1 and attn_tp=1 "
                f"(got cp={args.cp_size} tp={args.tp_size} dp={args.dp_size})"
            )
        if args.ep_size > 1:
            is_dp_ep = (
                args.tp_size == 1
                and not args.cp_enabled
                and args.dp_size >= 1
                and args.ep_size == args.dp_size
            )
            is_cp_ep = (
                args.cp_enabled
                and args.tp_size == 1
                and args.dp_size == 1
                and args.ep_size == raw_tp_size
            )
            is_tp_ep = (
                not args.cp_enabled
                and args.dp_size == 1
                and args.ep_size == args.tp_size
            )
            if not (is_dp_ep or is_cp_ep or is_tp_ep):
                raise ValueError(
                    "HY4_MODULE_TP_UNSUPPORTED: module-EP supports TP=EP "
                    "(dp=1), DP=EP (attn_tp=1), or CP=EP (attn_tp=1, dp=1); "
                    f"got ep={args.ep_size} tp={args.tp_size} dp={args.dp_size} "
                    f"cp={args.cp_enabled}/{args.cp_size}"
                )
        if args.tp_size > 1 or args.ep_size > 1 or args.dp_size > 1 or args.cp_enabled:
            logging.info(
                "[Hy4FlashModel] parallelism: tp=%d/%d ep=%d/%d dp=%d/%d cp=%s(%d/%d)",
                args.tp_rank,
                args.tp_size,
                args.ep_rank,
                args.ep_size,
                args.dp_rank,
                args.dp_size,
                args.cp_enabled,
                args.cp_rank,
                args.cp_size,
            )

    def has_mtp_hidden_buffer(self) -> bool:
        return bool(self.hy4_args.cp_enabled)

    def set_dp_capture_pad_tokens(self, pad_tokens: int) -> None:
        pad = int(pad_tokens)
        if pad <= 0:
            return
        self._dp_capture_pad_tokens = pad
        if self.transformer is not None:
            for block in self.transformer.blocks:
                block.mlp._dp_capture_pad_tokens = pad

    # ------------------------------------------------------------------
    # materialization
    # ------------------------------------------------------------------
    def _layer_weights(self, layer_id: int) -> Dict[str, torch.Tensor]:
        raw = self.weight.weights[layer_id]
        args = self.hy4_args
        lw: Dict[str, torch.Tensor] = {}
        # fp8 trio (layers >= 1 use the generic keys): keep native block-128
        # FP8 + scale on SM90+/SM103 when DeepGEMM can execute them directly
        # (2x less VRAM & HBM bandwidth); fall back to BF16 dequant on CPU,
        # non-128-aligned mini shapes, or when DeepGEMM is unavailable.
        from rtp_llm.models_py.modules.hy4flash.attention import (
            _attn_fp8_runtime_ok,
            attn_fp8_usable,
        )

        def _assign_fp8_or_dequant(name: str) -> None:
            if name not in raw:
                return
            scale_key = _FP8_SCALE_KEYS[name] if name in _FP8_SCALE_KEYS else None
            if scale_key is not None and scale_key in raw:
                if attn_fp8_usable(raw[name], raw[scale_key]):
                    lw[name] = raw[name]
                    lw[scale_key] = raw[scale_key]
                else:
                    lw[name] = _dequant_block_fp8(raw[name], raw[scale_key])
            else:
                lw[name] = raw[name]

        for name in (
            args.q_b_key(layer_id),
            args.gate_key(layer_id),
            args.o_key(layer_id),
        ):
            _assign_fp8_or_dequant(name)

        # q_a + kv_a: kv_a has 576 rows (non-128 multiple), which execute natively
        # through concatenated 128-row-padded [q_a; kv_a_pad] DeepGEMM on CUDA.
        if (
            W.hy4_q_a_s in raw
            and W.hy4_kv_a_s in raw
            and attn_fp8_usable(raw[W.hy4_q_a_w], raw[W.hy4_q_a_s])
            and raw[W.hy4_kv_a_w].is_cuda
            and raw[W.hy4_kv_a_w].dtype == torch.float8_e4m3fn
            and raw[W.hy4_kv_a_w].dim() == 2
            and (int(raw[W.hy4_kv_a_w].shape[1]) % 128) == 0
            and _attn_fp8_runtime_ok(raw[W.hy4_kv_a_w].device)
        ):
            lw[W.hy4_q_a_w] = raw[W.hy4_q_a_w]
            lw[W.hy4_q_a_s] = raw[W.hy4_q_a_s]
            lw[W.hy4_kv_a_w] = raw[W.hy4_kv_a_w]
            lw[W.hy4_kv_a_s] = raw[W.hy4_kv_a_s]
        else:
            _assign_fp8_or_dequant(W.hy4_q_a_w)
            _assign_fp8_or_dequant(W.hy4_kv_a_w)

        plain_keys = [
            W.hy4_kv_kc,
            W.hy4_kv_vc,
            W.mla_q_a_ln_gamma,
            W.mla_kv_a_ln_gamma,
            W.pre_ln_gamma,
            W.post_ln_gamma,
            W.hy4_post_proj_norm,
            W.hy4_attn_sink,
            W.hy4_hc_attn_fn,
            W.hy4_hc_attn_base,
            W.hy4_hc_attn_scale,
            W.hy4_hc_ffn_fn,
            W.hy4_hc_ffn_base,
            W.hy4_hc_ffn_scale,
        ]
        if args.has_own_indexer(layer_id):
            plain_keys += [
                W.hy4_indexer_wq,
                W.hy4_indexer_head_w,
                W.hy4_indexer_wk,
                W.hy4_indexer_token_norm,
                W.hy4_indexer_kv_proj,
                W.hy4_indexer_kgate,
                W.hy4_indexer_key_norm,
                W.hy4_indexer_key_norm_b,
                W.hy4_indexer_ape,
            ]
        if args.is_sparse_mlp(layer_id):
            plain_keys += [
                W.moe_gate,
                W.hy4_moe_norm,
            ]
            for fp8_k in (
                W.hy4_routed_expert_down_w,
                W.hy4_routed_expert_up_w,
                W.hy4_shared_w1,
                W.hy4_shared_w2,
                W.hy4_shared_w3,
            ):
                _assign_fp8_or_dequant(fp8_k)
        else:
            plain_keys += [
                W.hy4_post_fc2_norm,
            ]
            for fp8_k in (W.hy4_dense_w1, W.hy4_dense_w2, W.hy4_dense_w3):
                _assign_fp8_or_dequant(fp8_k)
        for name in plain_keys:
            if name in raw:
                lw[name] = raw[name]
        if args.is_sparse_mlp(layer_id):
            # 3D fused experts: raw fp8 (hy4 namespace) + block scales ->
            # bf16 (default) or raw pass-through (fused path).
            _sparse_expert_weights(args, raw, lw)
            if W.e_score_correction_b in raw:
                lw[W.e_score_correction_b] = raw[W.e_score_correction_b]
        return lw

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        try:
            return self._initialize_impl(init_resource)
        except BaseException as e:
            import traceback

            logging.error(
                "[Hy4FlashModel] initialize() raised %s: %s\n%s",
                type(e).__name__,
                e,
                traceback.format_exc(),
            )
            raise

    def _initialize_impl(self, init_resource: PyModelInitResources) -> bool:
        # Bind the engine KV cache (None for the warmup-only PyWrappedModel;
        # SimpleNamespace stand-ins in tests set kv_cache=None).
        self.kv_cache = init_resource.kv_cache
        # CudaGraphRunner initializes again on the same py_instance after FP8
        # weight stacks have been released; Hy4Transformer reads self.kv_cache
        # dynamically at forward() time, so updating kv_cache is sufficient.
        if self.transformer is not None:
            return True
        mw = self.weight
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            total = 0
            per_layer = []
            for layer_dict in self.weight.weights:
                layer_bytes = sum(
                    t.numel() * t.element_size() for t in layer_dict.values()
                )
                total += layer_bytes
                per_layer.append(round(layer_bytes / 2**30, 2))
            global_bytes = sum(
                t.numel() * t.element_size()
                for t in self.weight.global_weights.values()
            )
            logging.info(
                "[Hy4FlashModel] mw memory audit: layers=%d mw_total=%.2f GiB "
                "globals=%.2f GiB torch_allocated=%.2f GiB per_layer_gib=%s",
                len(per_layer),
                total / 2**30,
                global_bytes / 2**30,
                torch.cuda.memory_allocated() / 2**30,
                per_layer,
            )
        gw = {
            W.embedding: mw.global_weights[W.embedding],
            W.final_ln_gamma: mw.global_weights[W.final_ln_gamma],
            W.hy4_hc_head_fn: mw.global_weights[W.hy4_hc_head_fn],
            W.hy4_hc_head_base: mw.global_weights[W.hy4_hc_head_base],
            W.hy4_hc_head_scale: mw.global_weights[W.hy4_hc_head_scale],
        }
        layer_weights = [self._layer_weights(i) for i in range(self.hy4_args.n_layers)]
        engram_layers = {}
        if self.hy4_args.engram_layer_ids and self._ckpt_path:
            engram_layers = self._load_engram_layers()
        # Release replaced raw FP8 checkpoint tensors per layer as soon as each
        # block materializes its packed copy, keeping peak VRAM flat across
        # 78-layer models instead of doubling all layers simultaneously.
        fp8_raw_pairs = (
            (W.hy4_moe_gate_up_w, W.hy4_moe_gate_up_s),
            (W.hy4_moe_down_w, W.hy4_moe_down_s),
            *_FP8_SCALE_KEYS.items(),
        )
        nvfp4_extra_scales = (
            W.hy4_moe_gate_up_s2,
            W.hy4_moe_gate_up_i_s,
            W.hy4_moe_down_s2,
            W.hy4_moe_down_i_s,
        )
        released = 0

        def _release_raw_layer(layer_id: int) -> None:
            nonlocal released
            layer_weights[layer_id].clear()
            if layer_id < len(self.weight.weights):
                layer_dict = self.weight.weights[layer_id]
                for kernel_key, scale_key in fp8_raw_pairs:
                    entry = layer_dict[kernel_key] if kernel_key in layer_dict else None
                    if entry is not None and (
                        entry.dtype in (torch.float8_e4m3fn, torch.uint8)
                        or scale_key in layer_dict
                    ):
                        del layer_dict[kernel_key]
                        released += 1
                        if scale_key in layer_dict:
                            del layer_dict[scale_key]
                            released += 1
                for extra_key in nvfp4_extra_scales:
                    if extra_key in layer_dict:
                        del layer_dict[extra_key]
                        released += 1
            if torch.cuda.is_available() and (layer_id + 1) % 8 == 0:
                torch.cuda.empty_cache()

        self.transformer = Hy4Transformer(
            self.hy4_args,
            gw,
            layer_weights,
            engram_layers=engram_layers,
            on_layer_materialized=_release_raw_layer,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        post_alloc_gib = (
            torch.cuda.memory_allocated() / 2**30
            if torch.cuda.is_available() and torch.cuda.is_initialized()
            else 0.0
        )
        logging.info(
            "[Hy4FlashModel] materialized: layers=%d indexed=%d heads=%d/%d "
            "engram=%s torch_allocated=%.2f GiB",
            self.hy4_args.n_layers,
            sum(1 for t in self.hy4_args.layer_types if t == "indexed_attention"),
            self.hy4_args.heads,
            self.hy4_args.swa_heads,
            self.hy4_args.engram_layer_ids,
            post_alloc_gib,
        )
        if released:
            logging.info(
                "[Hy4FlashModel] raw fp8 weight stacks released: %d entries",
                released,
            )
        return True

    def _load_engram_layers(self):
        """Host-load engram weights + tables from the raw checkpoint.

        When multiple ranks share a host with replicated Engram tables
        (``tp_size == 1`` and ``local_world_size > 1``, e.g. ``DP+EP`` or
        ``CP+EP``), node local rank 0 reads & chunk-quantizes each table once
        into a shared ``/dev/shm`` mapping, peers attach via ``MAP_SHARED``,
        and the files are immediately unlinked after barrier so 8 ranks share
        one physical ~66 GiB copy without leaking shm on exit/crash.
        """
        import hashlib
        import shutil

        from rtp_llm.models_py.modules.hy4flash.engram import Hy4EngramLayer

        def _move_weights(raw_w: Dict[str, Any], dev: torch.device) -> Dict[str, Any]:
            return {
                key: (
                    value.to(device=dev, non_blocking=True)
                    if torch.is_tensor(value)
                    else [v.to(device=dev, non_blocking=True) for v in value]
                )
                for key, value in raw_w.items()
            }

        def _open_shm_qs(
            q_path: str, s_path: str, rows: int, cols: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            q_stor = torch.UntypedStorage.from_file(
                q_path, shared=True, nbytes=rows * cols
            )
            s_stor = torch.UntypedStorage.from_file(
                s_path, shared=True, nbytes=rows * 4
            )
            q_tensor = torch.empty((), dtype=torch.float8_e4m3fn).set_(
                q_stor, 0, (rows, cols), (cols, 1)
            )
            s_tensor = torch.empty((), dtype=torch.float32).set_(
                s_stor, 0, (rows,), (1,)
            )
            return q_tensor, s_tensor

        device = self.weight.global_weights[W.embedding].device

        def _quantize_into_shm(
            bf16_table: torch.Tensor, q_tensor: torch.Tensor, s_tensor: torch.Tensor
        ) -> None:
            info = torch.finfo(torch.float8_e4m3fn)
            rows = int(bf16_table.shape[0])
            if device.type == "cuda":
                chunk = 4_194_304  # ~1.54 GiB fp32 transient on GPU
                for begin in range(0, rows, chunk):
                    end = min(begin + chunk, rows)
                    t = bf16_table[begin:end].to(device=device, dtype=torch.float32)
                    cs = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
                    q_chunk = (
                        (t / cs).clamp(-info.max, info.max).to(torch.float8_e4m3fn)
                    )
                    s_chunk = cs.squeeze(-1)
                    q_tensor[begin:end].copy_(q_chunk, non_blocking=False)
                    s_tensor[begin:end].copy_(s_chunk, non_blocking=False)
                    del t, cs, q_chunk, s_chunk
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                return
            chunk = 4_194_304
            for begin in range(0, rows, chunk):
                end = min(begin + chunk, rows)
                t = bf16_table[begin:end].float()
                cs = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
                q_tensor[begin:end] = (
                    (t / cs).clamp(-info.max, info.max).to(torch.float8_e4m3fn)
                )
                s_tensor[begin:end] = cs.squeeze(-1)
                del t, cs

        def _detect_gpu_numa_node(dev: torch.device) -> int:
            if dev.type != "cuda" or not torch.cuda.is_available():
                return 0
            try:
                dev_idx = (
                    int(dev.index)
                    if dev.index is not None
                    else int(torch.cuda.current_device())
                )
                props = torch.cuda.get_device_properties(dev_idx)
                try:
                    domain = int(props.pci_domain_id)
                except AttributeError:
                    domain = 0
                try:
                    bus = int(props.pci_bus_id)
                except AttributeError:
                    bus = -1
                try:
                    pdev = int(props.pci_device_id)
                except AttributeError:
                    pdev = -1
                if bus >= 0 and pdev >= 0:
                    sysfs = f"/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{pdev:02x}.0/numa_node"
                    if os.path.exists(sysfs):
                        with open(sysfs, "r", encoding="utf-8") as f:
                            val = int(f.read().strip())
                        if val >= 0:
                            return val
            except Exception:
                pass
            return 0

        def _numa_allowed_cpus(numa_id: int):
            try:
                path = f"/sys/devices/system/node/node{int(numa_id)}/cpulist"
                if not os.path.exists(path):
                    return None
                with open(path, "r", encoding="utf-8") as f:
                    spec = f.read().strip()
                cpus: set[int] = set()
                for part in spec.split(","):
                    part = part.strip()
                    if not part:
                        continue
                    if "-" in part:
                        a, b = part.split("-", 1)
                        cpus.update(range(int(a), int(b) + 1))
                    else:
                        cpus.add(int(part))
                try:
                    allowed = os.sched_getaffinity(0)
                except AttributeError:
                    allowed = cpus
                target = cpus & allowed
                return target if target else None
            except Exception:
                return None

        def _clone_weights(moved_w: Dict[str, Any]) -> Dict[str, Any]:
            return {
                key: (
                    value.clone()
                    if torch.is_tensor(value)
                    else [v.clone() for v in value]
                )
                for key, value in moved_w.items()
            }

        def _copy_resize_rows(src: torch.Tensor, dst: torch.Tensor) -> None:
            src_rows = int(src.shape[0])
            dst_rows = int(dst.shape[0])
            if src_rows <= 0 or dst_rows <= 0:
                return
            pos = 0
            while pos < dst_rows:
                take = min(src_rows, dst_rows - pos)
                dst[pos : pos + take].copy_(src[:take])
                pos += take

        def _clone_engram_prequant_layer(
            lid: int,
            first_layer: Hy4EngramLayer,
            cols: int,
            cloned_w: Dict[str, Any],
            cloned_lk: torch.Tensor,
        ) -> Hy4EngramLayer:
            dst_rows = sum(self.hy4_args.engram_head_vocab_flat(lid))
            q_dst = torch.empty(
                (dst_rows, cols),
                dtype=torch.float8_e4m3fn,
                device=first_layer.table_q.device,
            )
            s_dst = torch.empty(
                (dst_rows,),
                dtype=torch.float32,
                device=first_layer.table_s.device,
            )
            _copy_resize_rows(first_layer.table_q, q_dst)
            _copy_resize_rows(first_layer.table_s, s_dst)
            return Hy4EngramLayer(
                self.hy4_args,
                lid,
                cloned_w,
                None,
                cloned_lk,
                prequant_qs=(q_dst, s_dst),
            )

        weight_map = _ckpt_weight_map(self._ckpt_path)
        share_shm = (
            self.hy4_args.tp_size == 1
            and self.hy4_args.engram_fp8_embedding
            and self._local_world_size > 1
            and dist.is_initialized()
            and dist.get_world_size() > 1
            and _HAS_STORAGE_FROM_FILE
        )
        hostname = socket.gethostname()
        ckpt_tag = hashlib.md5(self._ckpt_path.encode("utf-8")).hexdigest()[:8]
        out = {}
        remaining_layers = list(self.hy4_args.engram_layer_ids)
        repeat_engram = bool(self._repeat_layer_weights and len(remaining_layers) > 1)
        if not share_shm:
            if repeat_engram:
                first_lid = remaining_layers[0]
                repeat_lids = remaining_layers[1:]
                logging.warning(
                    "[Hy4FlashModel] repeat_layer_weights: loading only Engram layer %d "
                    "from disk and cloning into layers %s",
                    first_lid,
                    repeat_lids,
                )
                prefix = f"model.layers.{first_lid}.engram_layer."
                raw_weights, table, lookup = _read_engram_tensors(
                    self._ckpt_path, weight_map, prefix, self.hy4_args
                )
                moved_weights = _move_weights(raw_weights, device)
                full_shape, full_device = tuple(table.shape), table.device
                cols = int(table.shape[1])
                first_layer = Hy4EngramLayer(
                    self.hy4_args, first_lid, moved_weights, table, lookup
                )
                out[first_lid] = first_layer
                can_clone_prequant = (
                    self.hy4_args.tp_size == 1
                    and self.hy4_args.engram_fp8_embedding
                    and first_layer.table_q is not None
                    and first_layer.table_s is not None
                )
                if can_clone_prequant:
                    table = None
                for lid in repeat_lids:
                    dst_rows = sum(self.hy4_args.engram_head_vocab_flat(lid))
                    cloned_w = _clone_weights(moved_weights)
                    cloned_lk = lookup.clone()
                    if can_clone_prequant:
                        out[lid] = _clone_engram_prequant_layer(
                            lid, first_layer, cols, cloned_w, cloned_lk
                        )
                    else:
                        dst_table = torch.empty(
                            (dst_rows, cols), dtype=table.dtype, device=table.device
                        )
                        _copy_resize_rows(table, dst_table)
                        out[lid] = Hy4EngramLayer(
                            self.hy4_args, lid, cloned_w, dst_table, cloned_lk
                        )
                table = None
                logging.info(
                    "[Hy4FlashModel] engram layer %d host-loaded & cloned into %s: "
                    "source table %s on %s (shard rows [%d, %d) at tp %d/%d)",
                    first_lid,
                    repeat_lids,
                    full_shape,
                    full_device,
                    first_layer.row_start,
                    first_layer.row_end,
                    self.hy4_args.tp_rank,
                    self.hy4_args.tp_size,
                )
                self._engram_layers = tuple(out)
                return out
            for layer_id in remaining_layers:
                prefix = f"model.layers.{layer_id}.engram_layer."
                weights, table, lookup = _read_engram_tensors(
                    self._ckpt_path, weight_map, prefix, self.hy4_args
                )
                weights = _move_weights(weights, device)
                full_shape, full_device = tuple(table.shape), table.device
                layer = Hy4EngramLayer(self.hy4_args, layer_id, weights, table, lookup)
                out[layer_id] = layer
                table = None
                logging.info(
                    "[Hy4FlashModel] engram layer %d host-loaded: table %s on %s "
                    "(shard rows [%d, %d) at tp %d/%d)",
                    layer_id,
                    full_shape,
                    full_device,
                    layer.row_start,
                    layer.row_end,
                    self.hy4_args.tp_rank,
                    self.hy4_args.tp_size,
                )
            self._engram_layers = tuple(out)
            return out

        from rtp_llm.utils.ckpt_file_info import get_safetensors_header

        if self._local_rank == 0:
            _reap_stale_engram_shm_files()

        my_numa = _detect_gpu_numa_node(device)
        topo_gathered = [None] * dist.get_world_size()
        dist.all_gather_object(
            topo_gathered, (hostname, self._local_rank, int(my_numa))
        )
        host_numa_peers: Dict[int, list[int]] = {}
        for entry in topo_gathered:
            if entry is not None and entry[0] == hostname:
                host_numa_peers.setdefault(int(entry[2]), []).append(int(entry[1]))
        host_numa_nodes = sorted(host_numa_peers.keys()) or [0]
        for nid in host_numa_nodes:
            host_numa_peers[nid].sort()

        if repeat_engram:
            first_lid = remaining_layers[0]
            repeat_lids = remaining_layers[1:]
            if self._local_rank == 0:
                logging.warning(
                    "[Hy4FlashModel] repeat_layer_weights: loading only Engram layer %d "
                    "from disk and cloning into layers %s",
                    first_lid,
                    repeat_lids,
                )
            host_use_shm = False
            host_shm_numa = False
            if self._local_rank == 0:
                first_key = (
                    f"model.layers.{first_lid}.engram_layer."
                    + "multi_head_embedding.embedding.weight"
                )
                first_shard = weight_map[first_key] if first_key in weight_map else None
                rows_est, cols_est = 165_000_000, 96
                if first_shard:
                    hdr, _ = get_safetensors_header(
                        os.path.join(self._ckpt_path, first_shard)
                    )
                    meta = hdr[first_key] if first_key in hdr else None
                    meta_shape = (
                        meta["shape"] if (meta is not None and "shape" in meta) else ()
                    )
                    if len(meta_shape) >= 2:
                        rows_est = int(meta["shape"][0])
                        cols_est = int(meta["shape"][1])
                per_layer_bf16 = rows_est * cols_est * 2
                per_layer_shm = rows_est * (cols_est + 4)
                total_shm = sum(
                    sum(self.hy4_args.engram_head_vocab_flat(lid)) * (cols_est + 4)
                    for lid in remaining_layers
                )
                shm_reserve = 32 << 30
                host_reserve = 96 << 30
                per_writer_peak = per_layer_bf16 + per_layer_shm + (4 << 30)
                mem_avail = _read_host_mem_available_bytes()
                shm_free = shutil.disk_usage("/dev/shm").free
                n_numas = len(host_numa_nodes)
                if (
                    n_numas > 1
                    and shm_free > shm_reserve
                    and (shm_free - shm_reserve) >= n_numas * total_shm
                    and (
                        mem_avail <= 0
                        or (mem_avail - host_reserve) >= n_numas * per_writer_peak
                    )
                ):
                    host_use_shm = True
                    host_shm_numa = True
                elif shm_free > shm_reserve and (shm_free - shm_reserve) >= total_shm:
                    host_use_shm = True
                    host_shm_numa = False
                else:
                    host_use_shm = False
                    host_shm_numa = False

            plan_gathered = [None] * dist.get_world_size()
            dist.all_gather_object(
                plan_gathered,
                (hostname, self._local_rank, 1, host_use_shm, host_shm_numa),
            )
            leaders = [
                entry for entry in plan_gathered if entry is not None and int(entry[1]) == 0
            ]
            if leaders:
                # Replicate and fallback collective branches run on WORLD, so all hosts
                # must agree on host_use_shm and host_shm_numa.
                host_use_shm = all(bool(entry[3]) for entry in leaders)
                host_shm_numa = host_use_shm and all(bool(entry[4]) for entry in leaders)

            my_shm_group = int(my_numa) if (host_use_shm and host_shm_numa) else 0
            if host_use_shm:
                if host_shm_numa:
                    peers = (
                        host_numa_peers[int(my_numa)]
                        if int(my_numa) in host_numa_peers
                        else []
                    )
                    owns_first = bool(peers and peers[0] == self._local_rank)
                else:
                    owns_first = self._local_rank == 0
                prefix = f"model.layers.{first_lid}.engram_layer."
                raw_weights, table, lookup = _read_engram_tensors(
                    self._ckpt_path,
                    weight_map,
                    prefix,
                    self.hy4_args,
                    load_table=owns_first,
                )
                moved_first_w = _move_weights(raw_weights, device)
                created_paths: list[str] = []
                my_opened: Dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                my_payloads: Dict[
                    tuple[int, int], tuple[str, Optional[str], Optional[str], int, int]
                ] = {}
                try:
                    if owns_first:
                        rows, cols = int(table.shape[0]), int(table.shape[1])
                        target_cpus = (
                            _numa_allowed_cpus(my_numa) if host_shm_numa else None
                        )
                        prev_cpus = None
                        try:
                            set_affinity_fn = os.sched_setaffinity
                        except AttributeError:
                            set_affinity_fn = None
                        if target_cpus is not None and set_affinity_fn is not None:
                            try:
                                prev_cpus = os.sched_getaffinity(0)
                                set_affinity_fn(0, target_cpus)
                            except OSError:
                                prev_cpus = None
                        try:
                            q_path = (
                                f"/dev/shm/hy4_eng_{os.getpid()}_{ckpt_tag}"
                                f"_n{my_shm_group}_l{first_lid}.q"
                            )
                            s_path = (
                                f"/dev/shm/hy4_eng_{os.getpid()}_{ckpt_tag}"
                                f"_n{my_shm_group}_l{first_lid}.s"
                            )
                            q_first, s_first = _open_shm_qs(q_path, s_path, rows, cols)
                            created_paths.extend([q_path, s_path])
                            _quantize_into_shm(table, q_first, s_first)
                            table = None
                            my_opened[first_lid] = (q_first, s_first)
                            my_payloads[(my_shm_group, first_lid)] = (
                                "shm",
                                q_path,
                                s_path,
                                rows,
                                cols,
                            )
                            for lid in repeat_lids:
                                dst_rows = sum(
                                    self.hy4_args.engram_head_vocab_flat(lid)
                                )
                                dq_path = (
                                    f"/dev/shm/hy4_eng_{os.getpid()}_{ckpt_tag}"
                                    f"_n{my_shm_group}_l{lid}.q"
                                )
                                ds_path = (
                                    f"/dev/shm/hy4_eng_{os.getpid()}_{ckpt_tag}"
                                    f"_n{my_shm_group}_l{lid}.s"
                                )
                                q_dst, s_dst = _open_shm_qs(
                                    dq_path, ds_path, dst_rows, cols
                                )
                                created_paths.extend([dq_path, ds_path])
                                _copy_resize_rows(q_first, q_dst)
                                _copy_resize_rows(s_first, s_dst)
                                my_opened[lid] = (q_dst, s_dst)
                                my_payloads[(my_shm_group, lid)] = (
                                    "shm",
                                    dq_path,
                                    ds_path,
                                    dst_rows,
                                    cols,
                                )
                        finally:
                            table = None
                            if prev_cpus is not None:
                                try:
                                    os.sched_setaffinity(0, prev_cpus)
                                except OSError:
                                    pass

                    gathered = [None] * dist.get_world_size()
                    dist.all_gather_object(
                        gathered, (hostname, self._local_rank, my_payloads)
                    )
                    host_payloads: Dict[
                        tuple[int, int],
                        tuple[str, Optional[str], Optional[str], int, int],
                    ] = {}
                    for entry in gathered:
                        if entry is not None and entry[0] == hostname:
                            host_payloads.update(entry[2])

                    for idx, lid in enumerate(remaining_layers):
                        leader_payload = (
                            host_payloads[(my_shm_group, lid)]
                            if (my_shm_group, lid) in host_payloads
                            else None
                        )
                        if leader_payload is None and host_shm_numa:
                            leader_payload = (
                                host_payloads[(0, lid)]
                                if (0, lid) in host_payloads
                                else None
                            )
                        if leader_payload is None:
                            raise RuntimeError(
                                f"hy4 engram shared load: missing layer {lid} payload (numa={my_shm_group}) on {hostname}"
                            )
                        mode, q_path, s_path, rows, cols = leader_payload
                        if lid in my_opened:
                            q_t, s_t = my_opened[lid]
                        else:
                            q_t, s_t = _open_shm_qs(q_path, s_path, rows, cols)
                        w_for_layer = (
                            moved_first_w if idx == 0 else _clone_weights(moved_first_w)
                        )
                        lk_for_layer = lookup if idx == 0 else lookup.clone()
                        layer = Hy4EngramLayer(
                            self.hy4_args,
                            lid,
                            w_for_layer,
                            None,
                            lk_for_layer,
                            prequant_qs=(q_t, s_t),
                        )
                        out[lid] = layer
                        logging.info(
                            "[Hy4FlashModel] engram layer %d %s-loaded (repeat=%s): table (%d, %d) "
                            "on local_rank %d/%d (numa=%d)",
                            lid,
                            mode,
                            idx > 0,
                            rows,
                            cols,
                            self._local_rank,
                            self._local_world_size,
                            my_shm_group,
                        )
                    dist.barrier()
                finally:
                    for p in created_paths:
                        try:
                            if os.path.exists(p):
                                os.unlink(p)
                        except OSError:
                            pass
                self._engram_layers = tuple(out)
                return out

            # Fallback when /dev/shm lacks space for all Engram layers: stagger rank-local
            # single-layer disk loads across local ranks, quantize on host, and clone tails.
            prefix = f"model.layers.{first_lid}.engram_layer."
            for active_local_rank in range(self._local_world_size):
                if self._local_rank == active_local_rank:
                    raw_weights, table, lookup = _read_engram_tensors(
                        self._ckpt_path,
                        weight_map,
                        prefix,
                        self.hy4_args,
                        load_table=True,
                    )
                    moved_first_w = _move_weights(raw_weights, device)
                    cols = int(table.shape[1])
                    first_layer = Hy4EngramLayer(
                        self.hy4_args, first_lid, moved_first_w, table, lookup
                    )
                    table = None
                    out[first_lid] = first_layer
                    for lid in repeat_lids:
                        out[lid] = _clone_engram_prequant_layer(
                            lid,
                            first_layer,
                            cols,
                            _clone_weights(moved_first_w),
                            lookup.clone(),
                        )
                dist.barrier()
            self._engram_layers = tuple(out)
            return out

        while remaining_layers:
            host_wave_size = 1
            host_use_shm = False
            host_shm_numa = False
            if self._local_rank == 0:
                first_key = (
                    f"model.layers.{remaining_layers[0]}.engram_layer."
                    + "multi_head_embedding.embedding.weight"
                )
                first_shard = weight_map[first_key] if first_key in weight_map else None
                rows_est, cols_est = 165_000_000, 96
                if first_shard:
                    hdr, _ = get_safetensors_header(
                        os.path.join(self._ckpt_path, first_shard)
                    )
                    meta = hdr[first_key] if first_key in hdr else None
                    meta_shape = (
                        meta["shape"] if (meta is not None and "shape" in meta) else ()
                    )
                    if len(meta_shape) >= 2:
                        rows_est = int(meta["shape"][0])
                        cols_est = int(meta["shape"][1])
                per_layer_bf16 = rows_est * cols_est * 2
                per_layer_shm = rows_est * (cols_est + 4)
                shm_reserve = 32 << 30
                host_reserve = 96 << 30
                per_writer_peak = per_layer_bf16 + per_layer_shm + (4 << 30)
                mem_avail = _read_host_mem_available_bytes()
                shm_free = shutil.disk_usage("/dev/shm").free
                n_numas = len(host_numa_nodes)
                per_layer_shm_numa = per_layer_shm * max(n_numas, 1)
                max_by_shm_numa = (
                    (shm_free - shm_reserve) // max(1, per_layer_shm_numa)
                    if shm_free > shm_reserve
                    else 0
                )
                max_by_mem_numa = (
                    max(
                        1,
                        (mem_avail - host_reserve) // max(1, n_numas * per_writer_peak),
                    )
                    if mem_avail > 0
                    else 1
                )
                max_by_mem = (
                    max(1, (mem_avail - host_reserve) // per_writer_peak)
                    if mem_avail > 0
                    else 1
                )
                max_by_shm = (
                    (shm_free - shm_reserve) // max(1, per_layer_shm)
                    if shm_free > shm_reserve
                    else 0
                )
                if (
                    n_numas > 1
                    and max_by_shm_numa >= 1
                    and (
                        mem_avail <= 0
                        or (mem_avail - host_reserve) >= n_numas * per_writer_peak
                    )
                ):
                    min_peers = min(
                        len(host_numa_peers[nid]) for nid in host_numa_nodes
                    )
                    host_wave_size = max(
                        1,
                        min(
                            min_peers,
                            len(remaining_layers),
                            max_by_mem_numa,
                            max_by_shm_numa,
                        ),
                    )
                    host_use_shm = True
                    host_shm_numa = True
                elif max_by_shm >= 1:
                    host_wave_size = max(
                        1,
                        min(
                            self._local_world_size,
                            len(remaining_layers),
                            max_by_mem,
                            max_by_shm,
                        ),
                    )
                    host_use_shm = True
                    host_shm_numa = False
                else:
                    host_wave_size = max(
                        1,
                        min(self._local_world_size, len(remaining_layers), max_by_mem),
                    )
                    host_use_shm = False
                    host_shm_numa = False

            plan_gathered = [None] * dist.get_world_size()
            dist.all_gather_object(
                plan_gathered,
                (
                    hostname,
                    self._local_rank,
                    host_wave_size,
                    host_use_shm,
                    host_shm_numa,
                ),
            )
            leaders = [
                entry for entry in plan_gathered if entry is not None and int(entry[1]) == 0
            ]
            leader_waves = [int(entry[2]) for entry in leaders]
            wave_size = min(leader_waves) if leader_waves else 1
            if leaders:
                host_use_shm = all(bool(entry[3]) for entry in leaders)
                host_shm_numa = host_use_shm and all(bool(entry[4]) for entry in leaders)

            wave_layers = remaining_layers[:wave_size]
            remaining_layers = remaining_layers[wave_size:]
            my_shm_group = int(my_numa) if (host_use_shm and host_shm_numa) else 0
            if host_use_shm and host_shm_numa:
                my_owned = set()
                peers = (
                    host_numa_peers[int(my_numa)]
                    if int(my_numa) in host_numa_peers
                    else []
                )
                if peers:
                    for idx, lid in enumerate(wave_layers):
                        if peers[idx % len(peers)] == self._local_rank:
                            my_owned.add(lid)
            else:
                my_owned = {
                    lid
                    for idx, lid in enumerate(wave_layers)
                    if idx % self._local_world_size == self._local_rank
                }
            created_paths: list[str] = []
            try:
                weights_by_lid: Dict[int, Dict[str, Any]] = {}
                lookup_by_lid: Dict[int, Any] = {}
                local_tables: Dict[int, torch.Tensor] = {}
                my_opened: Dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                my_payloads: Dict[
                    tuple[int, int], tuple[str, Optional[str], Optional[str], int, int]
                ] = {}
                for lid in wave_layers:
                    prefix = f"model.layers.{lid}.engram_layer."
                    owns = lid in my_owned
                    raw_weights, table, lookup = _read_engram_tensors(
                        self._ckpt_path,
                        weight_map,
                        prefix,
                        self.hy4_args,
                        load_table=owns,
                    )
                    weights_by_lid[lid] = _move_weights(raw_weights, device)
                    lookup_by_lid[lid] = lookup
                    if owns:
                        rows, cols = int(table.shape[0]), int(table.shape[1])
                        if host_use_shm:
                            q_path = (
                                f"/dev/shm/hy4_eng_{os.getpid()}_{ckpt_tag}"
                                f"_n{my_shm_group}_l{lid}.q"
                            )
                            s_path = (
                                f"/dev/shm/hy4_eng_{os.getpid()}_{ckpt_tag}"
                                f"_n{my_shm_group}_l{lid}.s"
                            )
                            target_cpus = (
                                _numa_allowed_cpus(my_numa) if host_shm_numa else None
                            )
                            prev_cpus = None
                            try:
                                set_affinity_fn = os.sched_setaffinity
                            except AttributeError:
                                set_affinity_fn = None
                            if target_cpus is not None and set_affinity_fn is not None:
                                try:
                                    prev_cpus = os.sched_getaffinity(0)
                                    set_affinity_fn(0, target_cpus)
                                except OSError:
                                    prev_cpus = None
                            try:
                                q_t, s_t = _open_shm_qs(q_path, s_path, rows, cols)
                                created_paths.extend([q_path, s_path])
                                _quantize_into_shm(table, q_t, s_t)
                            finally:
                                if prev_cpus is not None:
                                    try:
                                        os.sched_setaffinity(0, prev_cpus)
                                    except OSError:
                                        pass
                            table = None
                            my_opened[lid] = (q_t, s_t)
                            my_payloads[(my_shm_group, lid)] = (
                                "shm",
                                q_path,
                                s_path,
                                rows,
                                cols,
                            )
                        else:
                            local_tables[lid] = table
                            table = None
                            my_payloads[(0, lid)] = ("local", None, None, rows, cols)

                gathered = [None] * dist.get_world_size()
                dist.all_gather_object(
                    gathered, (hostname, self._local_rank, my_payloads)
                )
                host_payloads: Dict[
                    tuple[int, int], tuple[str, Optional[str], Optional[str], int, int]
                ] = {}
                for entry in gathered:
                    if entry is not None and entry[0] == hostname:
                        host_payloads.update(entry[2])

                for lid in wave_layers:
                    leader_payload = (
                        host_payloads[(my_shm_group, lid)]
                        if (my_shm_group, lid) in host_payloads
                        else None
                    )
                    if leader_payload is None and host_shm_numa:
                        leader_payload = (
                            host_payloads[(0, lid)]
                            if (0, lid) in host_payloads
                            else None
                        )
                    if leader_payload is None:
                        raise RuntimeError(
                            f"hy4 engram shared load: missing layer {lid} payload (numa={my_shm_group}) on {hostname}"
                        )
                    mode, q_path, s_path, rows, cols = leader_payload
                    if mode == "shm":
                        if lid in my_opened:
                            q_t, s_t = my_opened[lid]
                        else:
                            q_t, s_t = _open_shm_qs(q_path, s_path, rows, cols)
                        layer = Hy4EngramLayer(
                            self.hy4_args,
                            lid,
                            weights_by_lid[lid],
                            None,
                            lookup_by_lid[lid],
                            prequant_qs=(q_t, s_t),
                        )
                    else:
                        if lid in local_tables:
                            table = local_tables.pop(lid)
                        else:
                            _, table, _ = _read_engram_tensors(
                                self._ckpt_path,
                                weight_map,
                                f"model.layers.{lid}.engram_layer.",
                                self.hy4_args,
                                load_table=True,
                            )
                        layer = Hy4EngramLayer(
                            self.hy4_args,
                            lid,
                            weights_by_lid[lid],
                            table,
                            lookup_by_lid[lid],
                        )
                        table = None
                    out[lid] = layer
                    logging.info(
                        "[Hy4FlashModel] engram layer %d %s-loaded: table (%d, %d) "
                        "on local_rank %d/%d (numa=%d)",
                        lid,
                        mode,
                        rows,
                        cols,
                        self._local_rank,
                        self._local_world_size,
                        my_shm_group,
                    )
                dist.barrier()
            finally:
                for p in created_paths:
                    try:
                        if os.path.exists(p):
                            os.unlink(p)
                    except OSError:
                        pass
        self._engram_layers = tuple(out)
        return out

    def prepare_fmha_impl(
        self, inputs: PyModelInputs, is_cuda_graph: bool = False, **kwargs
    ) -> Optional[Any]:
        """Attention-metadata owner factory (the CudaGraphRunner contract)."""
        del kwargs
        if is_cuda_graph and self.hy4_args.dp_size > 1 and inputs.input_ids is not None:
            cur = int(inputs.input_ids.shape[0])
            if cur > self._dp_capture_pad_tokens:
                self.set_dp_capture_pad_tokens(cur)
        if not is_cuda_graph:
            return None
        return Hy4FlashGraphOwner(_active_graph_tags(self.hy4_args))

    def cuda_graph_position_id_len_factor(self) -> int:
        """MROPE combo_position_ids carry 3 ints/token — the decode graph
        capture must size its position mirror buffer by this factor
        (PyWrappedModel.h:466 hook; qwen4_exp_mtp precedent). Derived from
        the desc's rope_config.index_factor (set to 3 for the MROPE
        mm_position_ids_style)."""
        try:
            return int(self.config.attn_config.rope_config.index_factor)
        except AttributeError:
            return 1

    def cuda_graph_engram_window_size(self) -> int:
        """Engine engram capture-window width (CudaGraphRunner hook).

        Returns 4 when the model declares Engram layers (Hy4-flash), or 0 when
        no Engram layers are present (Hy4-FP8) so the runner skips allocating
        and validating ``engram_token_windows``."""
        return 4 if self.hy4_args.engram_layer_ids else 0

    def needs_context_total_kv_length(self) -> bool:
        """Hy4FlashModel never reads ``context_total_kv_length`` on prefill,
        multimodal, verify, or decode — skip the ``prefix_lengths.sum().item()``
        stream sync in ``PyWrappedModel::buildPyAttentionInputs``."""
        return False

    def eager_outputs_owned(self) -> bool:
        return not bool(self.hy4_args.cp_enabled)

    def needs_host_attention_mirrors(self) -> bool:
        """CUDA Graph decode/verify replay reads only device-resident metadata
        (``kv_cache_kernel_block_id_device``, ``prefix_lengths_device``,
        ``sequence_lengths_plus_1_device``, ``combo_position_ids``) — skip
        ``host_mirror_copy``, ``stridedCopyHost(D2H)``, and CPU
        ``forward_event_.synchronize()`` in ``CudaGraphRunner``."""
        return False

    @property
    def supports_device_only_attention_metadata(self) -> bool:
        return True

    def needs_prepare_cuda_graph_callback(self) -> bool:
        """``CudaGraphRunner`` validates exact tagged attention keys in C++ on
        every replay and ``Hy4FlashGraphOwner`` performs no replay staging —
        skip acquiring the Python GIL and boxing ``attention_inputs_by_tag``."""
        return False

    def supports_native_bf16_lm_head(self) -> bool:
        """Uses unmodified BF16 ``lm_head`` projection with no logit postprocess
        hook — allow ``PyWrappedModel::forwardPostLayers`` zero-GIL C++ path."""
        return True

    def needs_target_verify_seq_len_plus_1(self) -> bool:
        """Target-verify and DSpARK decode/commit read ``prefix_lengths_device``
        directly; skip unused ``prefix_lengths + 1`` GPU add."""
        return False

    # ------------------------------------------------------------------
    # forward (M2b: warmup + paged prefill/decode via the hy4flash paged
    # bridge; the KV pools persist prefill and feed decode)
    # ------------------------------------------------------------------
    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        if self.transformer is None:
            raise RuntimeError(
                "HY4FLASH_MODEL_NOT_INITIALIZED: forward before initialize()"
            )
        if self.kv_cache is None:
            # warmup-only PyWrappedModel (cache_manager==nullptr)
            T = max(int(inputs.input_ids.numel()), 1)
            device = self.transformer.embed.device
            hidden = torch.zeros(
                T, self.hy4_args.dim, dtype=torch.bfloat16, device=device
            )
            return PyModelOutputs(hidden)
        self._image_plan = None
        try:
            if inputs.multimodal_inputs is not None:
                self._image_plan = prepare_image_plan(
                    inputs, self.transformer.embed.device
                )
            hidden = paged_forward(self, inputs)
            if bool(self.hy4_args.cp_enabled):
                primary = select_primary_attention_inputs(inputs)
                if (
                    primary is not None
                    and bool(primary.is_prefill)
                    and not bool(primary.is_target_verify)
                ):
                    return PyModelOutputs(hidden, hidden)
            return PyModelOutputs(hidden)
        finally:
            # Request-local feature rows must not outlive the forward.
            self._image_plan = None


class Hy4FlashGraphOwner:
    "Per-graph-instance hy4 attention metadata owner."
    __slots__ = (
        "expected_tags",
        "_expected_len",
        "_expected_sorted",
        "replays",
    )
    cuda_graph_uses_device_metadata = True
    skip_host_block_table_mirror_d2h = True

    def __init__(self, expected_tags):
        self.expected_tags = tuple(str(tag) for tag in expected_tags)
        self._expected_sorted = tuple(sorted(self.expected_tags))
        self._expected_len = len(set(self.expected_tags))
        self.replays = 0

    def support_cuda_graph(self) -> bool:
        return True

    def prepare_cuda_graph(self, attention_inputs_by_tag) -> None:
        """Called by CudaGraphRunner::callPrepareCudaGraph between every
        replay (single-object form: receives the whole by-tag dict)."""
        if len(attention_inputs_by_tag) != self._expected_len or not all(
            tag in attention_inputs_by_tag for tag in self.expected_tags
        ):
            tags = tuple(sorted(str(tag) for tag in attention_inputs_by_tag))
            if tags != self._expected_sorted:
                raise RuntimeError(
                    "HY4_GRAPH_TAG_SET: live attention tags "
                    f"{tags} != captured {self._expected_sorted}"
                )
        self.replays += 1
        if self.replays == 1 or self.replays % 1000 == 0:
            logging.debug(
                "[Hy4FlashGraphOwner] prepare_cuda_graph replay #%d tags=%s",
                self.replays,
                self._expected_sorted,
            )


def _ckpt_weight_map(ckpt_path: str):
    """Tensor name -> shard file map from the checkpoint index."""
    import json
    import os

    index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"hy4 engram load: no index at {index_path}")
    with open(index_path) as reader:
        return json.load(reader)["weight_map"]


from rtp_llm.utils.ckpt_file_info import SAFETENSORS_DTYPES as _SAFETENSORS_DTYPES
from rtp_llm.utils.ckpt_file_info import pread_tensor_bytes as _pread_tensor_bytes
from rtp_llm.utils.ckpt_file_info import (
    read_safetensors_header_fd as _read_safetensors_header,
)


def _reap_stale_engram_shm_files() -> None:
    """Safely remove orphaned ``/dev/shm/hy4_eng_<dead_pid>_*`` files owned by this UID."""
    shm_dir = "/dev/shm"
    try:
        entries = os.listdir(shm_dir)
    except OSError:
        return
    uid = os.geteuid()
    reaped = 0
    for name in entries:
        if not name.startswith("hy4_eng_"):
            continue
        parts = name.split("_", 3)
        if len(parts) < 3 or not parts[2].isdigit():
            continue
        pid = int(parts[2])
        if pid <= 0 or pid == os.getpid():
            continue
        path = os.path.join(shm_dir, name)
        try:
            st = os.lstat(path)
            if st.st_uid != uid:
                continue
        except OSError:
            continue
        try:
            os.kill(pid, 0)
            continue
        except ProcessLookupError:
            pass
        except OSError:
            continue
        try:
            os.unlink(path)
            reaped += 1
        except OSError:
            pass
    if reaped > 0:
        logging.info(
            "[Hy4FlashModel] reaped %d stale /dev/shm/hy4_eng_* files from dead PIDs",
            reaped,
        )


def _read_cgroup_stat_bytes(stat_path: str, key: str) -> int:
    try:
        with open(stat_path, "r", encoding="utf-8") as reader:
            for line in reader:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == key:
                    return max(0, int(parts[1]))
    except (OSError, ValueError):
        pass
    return 0


def _read_cgroup_mem_available_bytes(
    v2_dir: str = "/sys/fs/cgroup",
    v1_dir: str = "/sys/fs/cgroup/memory",
) -> int:
    """Return available container memory from cgroup v2 or v1 limits (0 if unlimited)."""
    unlimited_threshold = 1 << 60
    # Cgroup v2
    try:
        with open(os.path.join(v2_dir, "memory.max"), "r", encoding="utf-8") as f:
            raw_max = f.read().strip()
        if raw_max != "max":
            limit = int(raw_max)
            if 0 < limit < unlimited_threshold:
                with open(
                    os.path.join(v2_dir, "memory.current"), "r", encoding="utf-8"
                ) as f:
                    current = int(f.read().strip())
                inactive_file = _read_cgroup_stat_bytes(
                    os.path.join(v2_dir, "memory.stat"), "inactive_file"
                )
                return max(0, limit - max(0, current - inactive_file))
    except (OSError, ValueError):
        pass
    # Cgroup v1
    try:
        with open(
            os.path.join(v1_dir, "memory.limit_in_bytes"), "r", encoding="utf-8"
        ) as f:
            limit = int(f.read().strip())
        if 0 < limit < unlimited_threshold:
            with open(
                os.path.join(v1_dir, "memory.usage_in_bytes"), "r", encoding="utf-8"
            ) as f:
                usage = int(f.read().strip())
            inactive_file = _read_cgroup_stat_bytes(
                os.path.join(v1_dir, "memory.stat"), "total_inactive_file"
            )
            return max(0, limit - max(0, usage - inactive_file))
    except (OSError, ValueError):
        pass
    return 0


def _read_host_mem_available_bytes(
    proc_meminfo_path: str = "/proc/meminfo",
    cgroup_v2_dir: str = "/sys/fs/cgroup",
    cgroup_v1_dir: str = "/sys/fs/cgroup/memory",
) -> int:
    """Return min of /proc/meminfo MemAvailable and container cgroup available bytes."""
    host_avail = 0
    try:
        with open(proc_meminfo_path, "r", encoding="utf-8") as reader:
            for line in reader:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        host_avail = int(parts[1]) * 1024
                        break
    except (OSError, ValueError):
        pass
    cgroup_avail = _read_cgroup_mem_available_bytes(cgroup_v2_dir, cgroup_v1_dir)
    if host_avail > 0 and cgroup_avail > 0:
        return min(host_avail, cgroup_avail)
    return host_avail if host_avail > 0 else cgroup_avail


def _read_engram_shard(
    ckpt_path: str, shard: str, names: list
) -> Dict[str, torch.Tensor]:
    """Read requested engram tensors from one safetensors shard using parallel pread."""
    import math
    import os

    path = os.path.join(ckpt_path, shard)
    shard_tensors: Dict[str, torch.Tensor] = {}
    fallback_names: list = []
    fd = os.open(path, os.O_RDONLY)
    try:
        header, data_base = _read_safetensors_header(fd, path)
        for name in names:
            meta = header[name]
            dtype_key = meta["dtype"] if "dtype" in meta else None
            dtype = (
                _SAFETENSORS_DTYPES[dtype_key]
                if dtype_key in _SAFETENSORS_DTYPES
                else None
            )
            if dtype is None:
                fallback_names.append(name)
                continue
            begin, end = meta["data_offsets"]
            nbytes = int(end) - int(begin)
            shape = tuple(int(d) for d in meta["shape"])
            if nbytes != math.prod(shape) * dtype.itemsize:
                raise ValueError(
                    f"{path}:{name} byte span {nbytes} != shape {shape} * {dtype}"
                )
            tensor = torch.empty(shape, dtype=dtype, device="cpu")
            _pread_tensor_bytes(fd, data_base + int(begin), tensor, path, name, nbytes)
            shard_tensors[name] = tensor
    finally:
        os.close(fd)

    if fallback_names:
        from safetensors.torch import safe_open

        with safe_open(path, framework="pt") as reader:
            for name in fallback_names:
                shard_tensors[name] = reader.get_tensor(name)
    return shard_tensors


def _read_engram_tensors(
    ckpt_path, weight_map, prefix, args, *, load_table: bool = True
):
    """Read one engram layer's tensors from raw shards with parallel pread."""
    import concurrent.futures

    table_key = prefix + "multi_head_embedding.embedding.weight"
    wanted = [
        name
        for name in weight_map
        if name.startswith(prefix) and (load_table or name != table_key)
    ]
    if not wanted:
        raise KeyError(f"hy4 engram load: no tensors under {prefix!r}")
    tensors: Dict[str, torch.Tensor] = {}
    by_file: Dict[str, list] = {}
    for name in wanted:
        by_file.setdefault(weight_map[name], []).append(name)
    if len(by_file) > 1:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(by_file), 8)
        ) as shard_pool:
            futs = [
                shard_pool.submit(_read_engram_shard, ckpt_path, shard, names)
                for shard, names in by_file.items()
            ]
            for fut in futs:
                tensors.update(fut.result())
    else:
        for shard, names in by_file.items():
            tensors.update(_read_engram_shard(ckpt_path, shard, names))
    n = args.hc_mult
    weights = {
        "value_proj_w": tensors[prefix + "value_proj.weight"],
        "value_proj_b": tensors[prefix + "value_proj.bias"],
        "key_projs": [tensors[f"{prefix}key_projs.{c}.weight"] for c in range(n)],
        "key_biases": [tensors[f"{prefix}key_projs.{c}.bias"] for c in range(n)],
        "norm_key": [tensors[f"{prefix}norm_key.{c}.weight"] for c in range(n)],
        "norm_query": [tensors[f"{prefix}norm_query.{c}.weight"] for c in range(n)],
        "head_norms": [
            tensors[f"{prefix}lookup_per_head_norms.{h}.weight"]
            for h in range(_engram_head_count(args))
        ],
        "pre_gamma": tensors[prefix + "unified_pre_gamma"],
        "per_hc_scales": [
            tensors[f"{prefix}unified_per_hc_scales.{c}"] for c in range(n)
        ],
    }
    table = tensors[table_key] if load_table else None
    lookup = tensors[prefix + "lookup_table"]
    return weights, table, lookup


def _engram_head_count(args) -> int:
    return (args.engram_max_ngram - 1) * args.engram_n_head_per_ngram
