"""ERNIE-5.5 ECHO MTP draft framework model (GptModelBase subclass).

Consumes ``inputs.input_hiddens`` (``pre_hc [T, hc_mult*dim]`` BF16 = ``[T, 16384]``
from :class:`Ernie55Model` or the previous draft step), fuses shifted token
embeddings with the 4 conditioning streams in BF16 via
:meth:`Ernie55MtpTransformer.fuse_streams`, runs one paged D-attention +
latent-MoE block, and returns ``hc_head`` + ``shared_head.norm`` hidden
``[T, dim]`` (plus ``mtp_target_hidden_states = pre_hc_out [T, hc_mult*dim]``
for multi-step ``propose_step > 1`` draft chaining).

``_normalize_draft_prefill_positions`` normalizes shifted C++ draft-prefill
``combo_position_ids`` directly on GPU via Triton with 0 D2H syncs and 0 ATen ops.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.model_desc.ernie55.model import (
    Ernie55Model,
    _can_reuse_ernie55_transformer,
    _construct_ernie55_transformer,
)
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.ernie55.transformer import Ernie55MtpTransformer
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "batch_size",
        "num_targets",
        "l0",
        "l1",
        "l2",
        "l3",
        "l4",
        "l5",
        "l6",
        "l7",
        "p0",
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "p6",
        "p7",
    ]
)
def _ernie_mtp_norm_draft_pos_single_cta_kernel(
    combo_ptr,
    il_dev_ptr,
    pl_dev_ptr,
    t0_ptr,
    t1_ptr,
    t2_ptr,
    t3_ptr,
    num_tokens,
    batch_size,
    num_targets,
    l0,
    l1,
    l2,
    l3,
    l4,
    l5,
    l6,
    l7,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    USE_SCALAR_LP: tl.constexpr,
    HAS_PL_DEV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Single-CTA exact (+1)-shift verifier & in-place normalizer (0 syncs, 0 ATen)
    total_q = tl.zeros((), dtype=tl.int32)
    for b in range(0, batch_size):
        if USE_SCALAR_LP:
            lb = (
                l0
                if b == 0
                else (
                    l1
                    if b == 1
                    else (
                        l2
                        if b == 2
                        else (
                            l3
                            if b == 3
                            else (
                                l4
                                if b == 4
                                else (l5 if b == 5 else (l6 if b == 6 else l7))
                            )
                        )
                    )
                )
            )
        else:
            lb = tl.load(il_dev_ptr + b).to(tl.int32)
        total_q += lb

    if total_q != num_tokens:
        return

    t_offs = tl.arange(0, BLOCK_T)
    bad_count = tl.zeros((), dtype=tl.int32)
    for base in range(0, num_tokens, BLOCK_T):
        idx = base + t_offs
        mask = idx < num_tokens
        cu = tl.zeros((), dtype=tl.int32)
        logical = tl.zeros((BLOCK_T,), dtype=tl.int32)
        for b in range(0, batch_size):
            if USE_SCALAR_LP:
                lb = (
                    l0
                    if b == 0
                    else (
                        l1
                        if b == 1
                        else (
                            l2
                            if b == 2
                            else (
                                l3
                                if b == 3
                                else (
                                    l4
                                    if b == 4
                                    else (l5 if b == 5 else (l6 if b == 6 else l7))
                                )
                            )
                        )
                    )
                )
                pb = (
                    p0
                    if b == 0
                    else (
                        p1
                        if b == 1
                        else (
                            p2
                            if b == 2
                            else (
                                p3
                                if b == 3
                                else (
                                    p4
                                    if b == 4
                                    else (p5 if b == 5 else (p6 if b == 6 else p7))
                                )
                            )
                        )
                    )
                )
            else:
                lb = tl.load(il_dev_ptr + b).to(tl.int32)
                pb = (
                    tl.load(pl_dev_ptr + b).to(tl.int32)
                    if HAS_PL_DEV
                    else tl.zeros((), dtype=tl.int32)
                )
            in_b = (idx >= cu) & (idx < cu + lb)
            logical = tl.where(in_b, pb + (idx - cu), logical)
            cu += lb

        got = tl.load(combo_ptr + idx, mask=mask, other=0).to(tl.int32)
        diff = tl.where(mask & (got != (logical + 1)), 1, 0)
        bad_count += tl.sum(diff, axis=0)

    if bad_count != 0:
        return

    for base in range(0, num_tokens, BLOCK_T):
        idx = base + t_offs
        mask = idx < num_tokens
        new_vals = tl.load(combo_ptr + idx, mask=mask, other=1).to(tl.int32) - 1
        if num_targets >= 1:
            tl.store(t0_ptr + idx, new_vals.to(t0_ptr.dtype.element_ty), mask=mask)
        if num_targets >= 2:
            tl.store(t1_ptr + idx, new_vals.to(t1_ptr.dtype.element_ty), mask=mask)
        if num_targets >= 3:
            tl.store(t2_ptr + idx, new_vals.to(t2_ptr.dtype.element_ty), mask=mask)
        if num_targets >= 4:
            tl.store(t3_ptr + idx, new_vals.to(t3_ptr.dtype.element_ty), mask=mask)


def _normalize_draft_prefill_positions(inputs: PyModelInputs) -> None:
    """Normalize shifted C++ draft-prefill ``combo_position_ids`` back to logical
    draft-cache coordinates ``prefix_lengths[b] + offset`` with 0 D2H syncs on CUDA."""
    attn_map = inputs.attention_inputs
    if attn_map is None:
        return
    try:
        values = tuple(attn_map.values())
    except AttributeError:
        values = (attn_map,)
    if not values:
        return
    anchor = values[0]
    if not anchor.is_prefill or anchor.is_target_verify:
        return
    if anchor.context_parallel_info is not None:
        return
    combo = anchor.combo_position_ids
    if combo is None or combo.numel() == 0:
        return

    T = int(combo.numel())
    # CPU tensor fallback (unit tests on CPU without CUDA; zero GPU syncs)
    if not combo.is_cuda:
        il = anchor.input_lengths
        if il is None or il.numel() == 0:
            return
        il_cpu = il.detach().to(dtype=torch.long).reshape(-1)
        B = int(il_cpu.numel())
        pl = anchor.prefix_lengths
        pl_cpu = (
            pl.detach().to(dtype=torch.long).reshape(-1)
            if pl is not None and pl.numel() == B
            else torch.zeros(B, dtype=torch.long)
        )
        parts = [
            torch.arange(
                int(pl_cpu[b]), int(pl_cpu[b]) + int(il_cpu[b]), dtype=torch.long
            )
            for b in range(B)
        ]
        logical = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.long)
        combo_1d = combo.detach().to(dtype=torch.long).reshape(-1)
        if int(combo_1d.numel()) != int(logical.numel()):
            return
        if not torch.equal(combo_1d, logical + 1):
            return
        for v in values:
            vc = v.combo_position_ids
            if vc is not None and vc.numel() == T:
                vc.copy_(logical.to(dtype=vc.dtype).reshape_as(vc))
        ic = inputs.combo_position_ids
        if ic is not None and ic.numel() == T:
            ic.copy_(logical.to(dtype=ic.dtype).reshape_as(ic))
        return

    # Collect unique CUDA target tensors (in-place update)
    targets: List[torch.Tensor] = []
    seen_ptrs = set()
    for v in values:
        vc = v.combo_position_ids
        if vc is not None and vc.is_cuda and vc.numel() == T and vc.is_contiguous():
            if vc.data_ptr() not in seen_ptrs:
                seen_ptrs.add(vc.data_ptr())
                targets.append(vc)
    ic = inputs.combo_position_ids
    if ic is not None and ic.is_cuda and ic.numel() == T and ic.is_contiguous():
        if ic.data_ptr() not in seen_ptrs:
            seen_ptrs.add(ic.data_ptr())
            targets.append(ic)
    if not targets:
        return

    il_dev = anchor.input_lengths_device
    pl_dev = anchor.prefix_lengths_device
    has_il_dev = il_dev is not None and il_dev.is_cuda and il_dev.numel() > 0

    il_cpu = anchor.input_lengths
    pl_cpu = anchor.prefix_lengths
    has_il_cpu = il_cpu is not None and (not il_cpu.is_cuda) and il_cpu.numel() > 0

    if has_il_dev:
        assert il_dev is not None
        B = int(il_dev.numel())
        has_pl_dev = pl_dev is not None and pl_dev.is_cuda and pl_dev.numel() == B
        if len(targets) <= 4:
            pad_targets = targets + [targets[0]] * (4 - len(targets))
            _ernie_mtp_norm_draft_pos_single_cta_kernel[(1,)](
                combo,
                il_dev,
                pl_dev if has_pl_dev else il_dev,
                pad_targets[0],
                pad_targets[1],
                pad_targets[2],
                pad_targets[3],
                T,
                B,
                len(targets),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                USE_SCALAR_LP=False,
                HAS_PL_DEV=has_pl_dev,
                BLOCK_T=1024,
                num_warps=4,
            )
            return
    if not has_il_cpu:
        return

    assert il_cpu is not None
    il_list = [int(x) for x in il_cpu.reshape(-1).tolist()]
    B = len(il_list)
    if sum(il_list) != T or B == 0:
        return
    if pl_cpu is not None and (not pl_cpu.is_cuda) and pl_cpu.numel() == B:
        pl_list = [int(x) for x in pl_cpu.reshape(-1).tolist()]
    else:
        pl_list = [0] * B

    if B <= 8 and len(targets) <= 4:
        l_pad = il_list + [0] * (8 - B)
        p_pad = pl_list + [0] * (8 - B)
        pad_targets = targets + [targets[0]] * (4 - len(targets))
        _ernie_mtp_norm_draft_pos_single_cta_kernel[(1,)](
            combo,
            combo,
            combo,
            pad_targets[0],
            pad_targets[1],
            pad_targets[2],
            pad_targets[3],
            T,
            B,
            len(targets),
            l_pad[0],
            l_pad[1],
            l_pad[2],
            l_pad[3],
            l_pad[4],
            l_pad[5],
            l_pad[6],
            l_pad[7],
            p_pad[0],
            p_pad[1],
            p_pad[2],
            p_pad[3],
            p_pad[4],
            p_pad[5],
            p_pad[6],
            p_pad[7],
            USE_SCALAR_LP=True,
            HAS_PL_DEV=False,
            BLOCK_T=1024,
            num_warps=4,
        )
        return


class Ernie55MtpModel(Ernie55Model):
    """Framework model for the single-depth ERNIE-5.5 ECHO MTP draft."""

    def __init__(
        self,
        model_config,
        parallelism_config,
        weights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        Ernie55Model.enable_mtp_hidden()
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            moe_config,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        self.args.is_mtp = True
        self._capture_mtp_target_hidden = True
        self._mtp_last_hidden_states: Optional[torch.Tensor] = None
        if self.args.n_layers != 1 or list(self.args.compress_ratios) != [-2]:
            raise ValueError(
                f"Ernie55MtpModel requires a single D layer (compress_ratios=[-2]), "
                f"got n_layers={self.args.n_layers} ratios={self.args.compress_ratios}"
            )

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        GptModelBase.initialize(self, init_resource)
        self._capture_mtp_target_hidden = True
        max_q_len = self._resolve_max_q_len()
        if _can_reuse_ernie55_transformer(
            self.transformer,
            Ernie55MtpTransformer,
            self.args,
            self.weight,
            self.kv_cache,
            self._max_generate_batch_size,
            max_q_len,
        ):
            assert self.transformer is not None
            return True
        self.transformer = None
        self.transformer = _construct_ernie55_transformer(
            Ernie55MtpTransformer,
            self.args,
            self.weight,
            self.kv_cache,
            self._max_generate_batch_size,
            max_q_len,
        )
        logging.info(
            "Ernie55MtpModel initialized: dim=%d hc_mult=%d pre_hc_width=%d "
            "moe_latent=%d experts=%d topk=%d use_fused=%s",
            self.args.dim,
            self.args.hc_mult,
            self.args.hc_mult * self.args.dim,
            self.args.moe_latent_size,
            self.args.n_routed_experts,
            self.args.n_activated_experts,
            self.transformer.use_fused,
        )
        return True

    def _pre_hc_from_inputs(
        self, inputs: PyModelInputs, num_tokens: int
    ) -> torch.Tensor:
        width = int(self.args.hc_mult) * int(self.args.dim)
        if int(num_tokens) == 0:
            return torch.empty(
                (0, width),
                dtype=self.transformer.embed.dtype,
                device=self.transformer.embed.device,
            )
        pre_hc_in: Optional[torch.Tensor] = inputs.input_hiddens
        if pre_hc_in is None or pre_hc_in.numel() == 0:
            raise RuntimeError(
                "Ernie55MtpModel expected pre_hc conditioning streams in input_hiddens"
            )
        if pre_hc_in.dim() == 3 and tuple(pre_hc_in.shape[1:]) == (
            int(self.args.hc_mult),
            int(self.args.dim),
        ):
            pre_hc = pre_hc_in.reshape(-1, width)
        elif pre_hc_in.dim() >= 2:
            pre_hc = pre_hc_in.reshape(-1, int(pre_hc_in.size(-1)))
        else:
            raise RuntimeError(
                f"Ernie55MtpModel expected 2D [T, {width}] input_hiddens, "
                f"got shape {tuple(pre_hc_in.shape)}"
            )
        if int(pre_hc.size(-1)) != width:
            raise RuntimeError(
                f"Ernie55MtpModel expected input_hiddens width {width} "
                f"(hc_mult={self.args.hc_mult} * dim={self.args.dim}), "
                f"got {pre_hc.size(-1)}"
            )
        if int(pre_hc.size(0)) < int(num_tokens):
            raise RuntimeError(
                f"Ernie55MtpModel: input_hiddens has {pre_hc.size(0)} rows "
                f"but {num_tokens} tokens required"
            )
        sliced = pre_hc[: int(num_tokens)]
        return (
            sliced
            if sliced.device == self.transformer.embed.device
            else sliced.to(device=self.transformer.embed.device)
        )

    def _build_prepare_streams_fn(self, inputs: PyModelInputs):
        def _prepare(input_ids: torch.Tensor, _pos: torch.Tensor) -> torch.Tensor:
            pre_hc = self._pre_hc_from_inputs(inputs, int(input_ids.numel()))
            return self.transformer.fuse_streams(input_ids, pre_hc)

        return _prepare

    def get_mtp_last_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        """Return per-request final ``pre_hc [B, hc_mult * dim]`` gathered across CP ranks."""
        last = self._mtp_last_hidden_states
        if last is None:
            return None
        requested = int(num_tokens)
        if requested < 0:
            return last
        if requested > int(last.shape[0]):
            raise RuntimeError(
                f"Ernie55MtpModel requested {requested} last-hidden rows from "
                f"{last.shape[0]} captured rows"
            )
        return last[:requested]

    def needs_prepare_cuda_graph_callback(self) -> bool:
        """Graph metadata is prepared directly in C++ without entering Python."""
        return False

    def supports_native_bf16_lm_head(self) -> bool:
        """Delegate BF16 LM head + MultiMax correction directly to C++ forwardPostLayers."""
        return True

    def cuda_graph_draft_prefill_uses_request_lanes(self) -> bool:
        """Reserve fixed ``gen_num_per_cycle + 1`` lanes per request on ``sp_prefill_draft_``."""
        return True

    @staticmethod
    def _gather_local_last_by_request(
        hidden: torch.Tensor, attn: Any
    ) -> Optional[torch.Tensor]:
        if hidden.ndim != 2 or int(hidden.numel()) == 0 or attn is None:
            return None
        if not bool(attn.is_prefill) or bool(attn.is_target_verify):
            return None
        T = int(hidden.shape[0])
        il = attn.input_lengths
        if il is None or int(il.numel()) == 0:
            il = attn.input_lengths_device
        if il is not None and int(il.numel()) > 0:
            il_long = il.to(dtype=torch.long).reshape(-1)
            last_indices = il_long.cumsum(0) - 1
            if not il_long.is_cuda:
                if bool(((last_indices >= 0) & (last_indices < T)).all()):
                    return hidden.index_select(
                        0, last_indices.to(device=hidden.device)
                    ).contiguous()
            else:
                return hidden.index_select(
                    0, last_indices.to(device=hidden.device)
                ).contiguous()
        cu = attn.cu_seqlens
        if cu is not None and int(cu.numel()) >= 2:
            last_indices = cu[1:].to(device=hidden.device, dtype=torch.long) - 1
            return hidden.index_select(0, last_indices).contiguous()
        return None

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        if self.kv_cache is not None and fmha_impl is None:
            _normalize_draft_prefill_positions(inputs)
        self._last_cp_prefill_ctx = None
        try:
            outputs = super().forward(inputs, fmha_impl)
            cp_ctx = self._last_cp_prefill_ctx
            if cp_ctx is not None and outputs.mtp_target_hidden_states is not None:
                from rtp_llm.models_py.modules.dsv41.cp import cp_gather_last_by_request

                self._mtp_last_hidden_states = cp_gather_last_by_request(
                    outputs.mtp_target_hidden_states, cp_ctx
                )
            elif self._cp_enabled and outputs.mtp_target_hidden_states is not None:
                from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
                    primary_attention_inputs,
                )

                attn = primary_attention_inputs(inputs.attention_inputs, self.kv_cache)
                self._mtp_last_hidden_states = self._gather_local_last_by_request(
                    outputs.mtp_target_hidden_states, attn
                )
            else:
                self._mtp_last_hidden_states = None
            return outputs
        finally:
            self._last_cp_prefill_ctx = None
