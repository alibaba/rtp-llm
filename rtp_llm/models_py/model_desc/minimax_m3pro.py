"""Eager Python model composition for MiniMax-M3Pro."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import torch

# VERIFYDBG: forward-mode probe counter (see M3PRO_VERIFY_DEBUG).
_M3PRO_FWD_COUNT = 0
_M3PRO_KV_COUNT = 0
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models.minimax_m3pro_kv_cache import INDEX_K_TAG, INDEX_TAIL_TAG, MAIN_KV_TAG
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import Embedding, MultimodalEmbeddingInjector
from rtp_llm.models_py.modules.minimax_m3pro.decoder_layer import M3ProDecoderLayer
from rtp_llm.models_py.modules.minimax_m3pro.kv_cache_utils import (
    create_m3pro_cache_store_writer,
)
from rtp_llm.models_py.modules.minimax_m3pro.layer_stack import run_m3pro_layer_stack
from rtp_llm.models_py.modules.minimax_m3pro.lookahead import (
    LOOKAHEAD_DISTANCE,
    LOOKAHEAD_START_LAYER,
    EagerLookaheadSelectionRing,
)
from rtp_llm.models_py.modules.minimax_m3pro.model_attention import M3ProGemmaRMSResNorm
from rtp_llm.models_py.modules.minimax_m3pro.moe import (
    PREFILL_CHUNK_PLAN,
    prepare_m3pro_prefill_chunks,
)
from rtp_llm.models_py.modules.minimax_m3pro.runtime_metadata import (
    build_runtime_metadata,
)
from rtp_llm.models_py.modules.minimax_m3pro.vision_routing import (
    build_visual_routing_plan,
)
from rtp_llm.ops import MoeConfig, ParallelismConfig, RoleType
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W

# Opt-in: a captured DSpARK aux residual is written by the *next* layer's input
# norm (same BF16 residual sum) instead of a standalone aten::add. Read once per
# process; enabled only for Prefill with aux capture.
_DSPARK_AUX_NORM_FUSION = os.environ.get("RTP_LLM_M3PRO_DSPARK_AUX_FUSION", "0") == "1"


class MiniMaxM3ProModel(GptModelBase):
    """Model-owned M3Pro attention, lookahead, dense, and MoE composition."""

    requires_host_context_total_kv_length = False
    # The target-verify graph uses the device metadata and has no CPU replan.
    skip_cuda_graph_host_attention_mirrors = (
        os.environ.get("RTP_LLM_M3PRO_CUDA_GRAPH_DEVICE_ONLY_METADATA") == "1"
    )

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        moe_config: MoeConfig,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ) -> None:
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            max_generate_batch_size,
            fmha_config,
            py_hw_kernel_config,
        )
        # Sparse attention weights are replicated. Non-CP tensor parallelism
        # would duplicate complete outputs and therefore remains unsupported.
        if parallelism_config.get_attn_tp_size() != 1:
            raise RuntimeError(
                "M3Pro replicated attention does not support tensor parallelism"
            )
        # This instance owns the global layer ids its PP stage executes; the
        # embedding, final norm and KV layout follow that same stage-local view.
        layer_ids = self.layer_ids()
        self._layer_ids = tuple(layer_ids)
        self.embed_tokens = (
            Embedding(
                model_config,
                parallelism_config,
                weights.get_global_weight(W.embedding),
            )
            if 0 in layer_ids
            else None
        )
        self._vision_expert_choice = bool(model_config.mm_model_config.is_multimodal)
        self.multimodal_embedding_injector = (
            MultimodalEmbeddingInjector()
            if self.embed_tokens is not None
            and self._vision_expert_choice
            else None
        )
        enable_cuda_graph = bool(
            py_hw_kernel_config is not None and py_hw_kernel_config.enable_cuda_graph
        )
        # Eager PDFUSION can mix Prefill and Decode across DP peers, but all
        # peers still enter the same expert collectives and must agree on chunks.
        self._plan_eager_pdfusion_moe = (
            parallelism_config.role_type == RoleType.PDFUSION
            and parallelism_config.dp_size > 1
            and parallelism_config.dp_size == parallelism_config.ep_size
            and parallelism_config.ep_size == parallelism_config.world_size
            and not enable_cuda_graph
            and not self._mtp_aux_capture_layer_ids
        )
        self._gc_decode = moe_config.moe_strategy in ("gc_moe", "gc_moe_se")
        gc_workspaces = {}
        self.layers = nn.ModuleList(
            [
                M3ProDecoderLayer(
                    model_config,
                    parallelism_config,
                    weights.weights[layer_idx],
                    layer_idx,
                    moe_config,
                    max_generate_batch_size,
                    enable_cuda_graph=enable_cuda_graph,
                    hw_kernel_config=py_hw_kernel_config,
                    gc_workspaces=gc_workspaces,
                )
                for layer_idx in layer_ids
            ]
        )
        self.norm = (
            M3ProGemmaRMSResNorm(
                weights.get_global_weight(W.final_ln_gamma),
                eps=model_config.layernorm_eps,
            )
            if self.layer_num - 1 in layer_ids
            else None
        )
        self._selection_ring = EagerLookaheadSelectionRing(self.layer_num)
        self._forward_epoch = 0
        self._cache_epoch = 0
        self._verified_cp_moe_capacity = None
        self._use_cp_local_moe_plan = (
            os.environ.get("M3PRO_CP_PREFILL_LOCAL_MOE_PLAN") == "1"
        )
        self._mtp_pending_aux_slot = None
        self._init_capture_context(
            self._capture_canonical_layer,
            self._capture_canonical_final,
        )

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        initialized = super().initialize(init_resource)
        self._cache_epoch += 1
        self._verified_cp_moe_capacity = None
        self._selection_ring.abort_forward()
        return initialized

    def _capture_canonical_layer(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        if residual is None:
            raise ValueError("M3Pro capture requires a residual tensor")
        return hidden_states + residual

    def _capture_canonical_final(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor:
        if residual is None:
            raise ValueError("M3Pro finalization requires a residual tensor")
        return self.norm(hidden_states, residual)[0]

    def _defer_aux_capture(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> bool:
        """Reserve this boundary's aux slot for the next layer's input norm.

        Returns True when the slot is reserved (the caller must not materialise
        it), False when the boundary keeps the explicit residual add. The last
        layer of the stack always returns False: its boundary is consumed by the
        final norm inside ``CaptureContext.finalize``, which runs after
        ``finish_aux_hidden_capture`` and owns no capture target.
        """
        if residual is None or hidden_states.ndim != 2:
            return False
        if residual.shape != hidden_states.shape:
            return False
        if layer_idx + 1 >= len(self.layers):
            return False
        buffer = self._mtp_aux_capture_buffer
        if buffer is None:
            return False
        layer_ids = self._mtp_aux_capture_layer_ids
        index = self._mtp_aux_capture_index
        if not 0 <= index < len(layer_ids):
            return False
        rows = self._mtp_aux_capture_rows
        width = int(hidden_states.shape[-1])
        if rows <= 0 or int(buffer.shape[1]) != len(layer_ids) * width:
            return False
        if buffer.dtype != hidden_states.dtype or buffer.device != hidden_states.device:
            return False
        slot = buffer[:rows, index * width : (index + 1) * width]
        self._mtp_pending_aux_slot = (layer_idx, slot)
        self._mtp_aux_capture_index = index + 1
        return True

    def _take_aux_capture_slot(self, layer_idx: int):
        """Slot reserved for the boundary after ``layer_idx - 1`` (or None)."""
        pending = self._mtp_pending_aux_slot
        if pending is None or pending[0] + 1 != layer_idx:
            return None
        self._mtp_pending_aux_slot = None
        return pending[1]

    def _get_fmha_group_tags(self):
        return [MAIN_KV_TAG, INDEX_K_TAG, INDEX_TAIL_TAG]

    def has_mtp_hidden_buffer(self) -> bool:
        # m31 alignment (MiniMaxM31Model.has_mtp_hidden_buffer): the C++
        # PyWrappedModel ctor probes this method on CP+speculative-prefill
        # engines and refuses to construct the target model without the
        # rank-local MTP hidden buffer hand-off ("speculative prefill CP
        # requires the target model to provide a rank-local MTP hidden
        # buffer"). The factory wires capture_aux_hidden_layer_ids only when
        # sp_type=dspark, so this mirrors the m31 contract exactly.
        return bool(self._mtp_aux_capture_layer_ids)

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: str | None = None,
    ):
        del is_cuda_graph, cuda_graph_selection_mode
        tagged = inputs.attention_inputs
        if not isinstance(tagged, Mapping) or set(tagged) != {
            MAIN_KV_TAG,
            INDEX_K_TAG,
            INDEX_TAIL_TAG,
        }:
            raise RuntimeError("M3Pro requires Main KV, Index K and Index tail input groups")
        # M3 Pro owns its sparse attention implementation, so no generic FMHA
        # object is required.  During graph capture the lookahead ring runs
        # once in Python and records dependencies between fixed tensor
        # addresses; replay executes only the captured CUDA work.
        return None

    def _embedding(self, inputs: PyModelInputs) -> torch.Tensor:
        """Text-only path stays byte-identical; MM requests splice features."""
        injector = self.multimodal_embedding_injector
        multimodal_inputs = getattr(inputs, "multimodal_inputs", None)
        multimodal_features = getattr(multimodal_inputs, "multimodal_features", None)
        if injector is None or not multimodal_features:
            return self.embed_tokens(inputs.input_ids)
        pos_ids = getattr(inputs, "combo_position_ids", None)
        type_ids = inputs.embedding_inputs.combo_tokens_type_ids
        mask = inputs.embedding_inputs.text_tokens_mask
        inputs_embeds = self.embed_tokens(
            inputs.input_ids,
            pos_ids,
            type_ids,
            mask,
        )
        return injector(
            inputs_embeds,
            multimodal_features,
            multimodal_inputs.mm_features_locs,
        )

    def _pp_lookahead_boundary(self, inputs):
        """Resolve cross-stage lookahead activations for this stage's boundary.

        Consumers within LOOKAHEAD_DISTANCE of the stage split take their
        producer's pre-FFN activation from the upstream stage; producers within
        that distance owe theirs to the next stage (collected by the stack).
        """
        ids = self._layer_ids
        if not ids or ids[0] == 0:
            return None, {}
        stage_begin, stage_end = ids[0], ids[-1]
        upstream = getattr(inputs, "pp_intermediates", None) or {}
        seeds = {}
        for consumer_id in (stage_begin, stage_begin + 1):
            if (
                consumer_id <= stage_end
                and consumer_id >= LOOKAHEAD_START_LAYER
                and consumer_id - LOOKAHEAD_DISTANCE < stage_begin
            ):
                key = f"mtp_lookahead_hidden_{consumer_id}"
                activation = upstream.get(key)
                if activation is None or not activation.is_cuda:
                    raise RuntimeError(
                        "M3Pro PP stage starting at layer "
                        f"{stage_begin} requires upstream lookahead "
                        f"activation [{key}]"
                    )
                seeds[consumer_id] = activation
        return (seeds or None), {}

    def make_empty_intermediate_tensors(self, hidden_template):
        """Fabricate this stage's PP input boundary for stage-local warmup."""
        tensors = {
            "hidden_states": hidden_template,
            "residual": torch.zeros_like(hidden_template),
        }
        ids = self._layer_ids
        if ids and ids[0] != 0:
            stage_begin, stage_end = ids[0], ids[-1]
            for consumer_id in (stage_begin, stage_begin + 1):
                if (
                    consumer_id <= stage_end
                    and consumer_id >= LOOKAHEAD_START_LAYER
                    and consumer_id - LOOKAHEAD_DISTANCE < stage_begin
                ):
                    tensors[f"mtp_lookahead_hidden_{consumer_id}"] = torch.zeros_like(
                        hidden_template
                    )
            if self._mtp_aux_capture_layer_ids:
                previous_parts = sum(
                    1
                    for layer_id in self._mtp_aux_capture_layer_ids
                    if layer_id < stage_begin
                )
                if previous_parts:
                    tensors["mtp_aux_hidden_states"] = torch.zeros(
                        (
                            hidden_template.shape[0],
                            previous_parts * int(hidden_template.shape[-1]),
                        ),
                        dtype=hidden_template.dtype,
                        device=hidden_template.device,
                    )
        return tensors

    def _prepare_visual_routing(self, inputs, main_inputs, hidden_states, cp_context):
        if cp_context is not None:
            spans = cp_context.cp_info.prefill_mm_spans
        else:
            spans = inputs.multimodal_inputs.mm_features_spans
        if spans is None or not spans.numel():
            return None
        if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("M4 visual expert choice requires eager prefill")
        if cp_context is not None:
            lengths = cp_context.input_lengths_global_host
            prefixes = cp_context.prefix_lengths_host
        else:
            lengths = main_inputs.input_lengths.tolist()
            prefixes = main_inputs.prefix_lengths.tolist()
        return build_visual_routing_plan(
            spans,
            lengths,
            prefixes,
            hidden_states.shape[0],
            hidden_states.device,
            cp_context,
        )

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        self.prepare_fmha_impl(inputs)
        if self.kv_cache is None:
            raise RuntimeError("M3Pro requires initialized main/index KV caches")
        # The first target stage owns the embedding; later stages resume the
        # upstream hidden/residual pair. Only the activation tensors cross a
        # PP boundary; tokens, lengths and cache tables travel in every plan.
        if self.embed_tokens is not None:
            hidden_states = self._embedding(inputs)
            residual = torch.zeros_like(hidden_states)
        else:
            hidden_states = inputs.pp_intermediates["hidden_states"]
            residual = inputs.pp_intermediates["residual"]
        metadata = build_runtime_metadata(
            inputs,
            self.kv_cache,
            range(len(self.layers)),
            parallelism_config=self.parallelism_config,
        )
        lookahead_seeds, lookahead_spills = self._pp_lookahead_boundary(inputs)
        capture = self.capture_context(inputs.capture_hidden_states)
        cache_writer = create_m3pro_cache_store_writer(
            self.kv_cache, inputs.attention_inputs
        )

        capture_aux = bool(self._mtp_aux_capture_layer_ids)
        self._mtp_pending_aux_slot = None

        def after_layer(local_idx, layer_hidden, layer_residual):
            layer_id = self._layer_ids[local_idx]
            capture.capture_layer(layer_id, layer_hidden, layer_residual)
            if capture_aux and layer_id in self._mtp_aux_capture_layer_id_set:
                if not (
                    aux_fusion
                    and self._defer_aux_capture(local_idx, layer_hidden, layer_residual)
                ):
                    self.capture_aux_hidden(layer_id, layer_hidden, layer_residual)
            if cache_writer is not None:
                cache_writer(local_idx)

        main_inputs = inputs.attention_inputs[MAIN_KV_TAG]
        is_target_verify = bool(getattr(main_inputs, "is_target_verify", False))
        is_prefill = bool(main_inputs.is_prefill) and not is_target_verify
        if self._gc_decode and is_prefill:
            raise ValueError("M3Pro GC MoE requires a decode or target-verify forward")
        if (
            os.environ.get("M3PRO_VERIFY_DEBUG")
            and not torch.cuda.is_current_stream_capturing()
        ):
            import sys as _sys

            global _M3PRO_FWD_COUNT
            _M3PRO_FWD_COUNT += 1
            try:
                _ids = (
                    inputs.input_ids.detach().reshape(-1)[:12].cpu().tolist()
                    if inputs.input_ids is not None
                    else None
                )
                # fake-stream warmup ids start [0, 32, ...]; real requests do not
                _nonfake = _ids is not None and len(_ids) > 1 and _ids[1] != 32
                if _M3PRO_FWD_COUNT <= 40 or _nonfake:
                    print(
                        f"[M3PRO-VERIFYDBG] fwd#{_M3PRO_FWD_COUNT} is_prefill={bool(getattr(main_inputs, 'is_prefill', False))} "
                        f"is_target_verify={bool(getattr(main_inputs, 'is_target_verify', False))} "
                        f"ids_shape={tuple(inputs.input_ids.shape) if inputs.input_ids is not None else None} ids_head={_ids}",
                        file=_sys.stderr,
                        flush=True,
                    )
                # KV content probe: compare the verify's first table block with
                # the null block 0 to detect an empty/misaligned P/D KV load
                # under the merged (target+draft) cache layout.
                global _M3PRO_KV_COUNT
                _M3PRO_KV_COUNT += 1
                if _nonfake or _M3PRO_KV_COUNT <= 2:
                    try:
                        from rtp_llm.models_py.model_desc.block_map import (
                            get_layer_caches_for_groups,
                        )

                        _kv_stats = []
                        _b = 0
                        for _li in (0, min(30, self.layer_num - 1)):
                            _caches = get_layer_caches_for_groups(
                                self.kv_cache, _li, (MAIN_KV_TAG, INDEX_K_TAG, INDEX_TAIL_TAG)
                            )
                            _base = _caches[MAIN_KV_TAG].kv_cache_base
                            _b = int(_base.shape[0])
                            for _blk in (0, 1):
                                _row = _base[_blk].view(torch.uint8).float()
                                _nz = float((_row != 0).float().mean())
                                _mu = float(_row.mean())
                                _hex = (
                                    _base[_blk]
                                    .view(torch.uint8)[:24]
                                    .cpu()
                                    .numpy()
                                    .tobytes()
                                    .hex()
                                )
                                _kv_stats.append(
                                    f"L{_li}b{_blk}:nz{_nz:.3f}m{_mu:.1f}h{_hex}"
                                )
                        print(
                            f"[M3PRO-VERIFYDBG] verify KVPURE [{' '.join(_kv_stats)}] block_count={_b}",
                            file=_sys.stderr,
                            flush=True,
                        )
                    except Exception as _e:
                        print(
                            f"[M3PRO-VERIFYDBG] verify KVPURE logerr={_e}",
                            file=_sys.stderr,
                            flush=True,
                        )
            except Exception as _e:
                print(
                    f"[M3PRO-VERIFYDBG] fwd#{_M3PRO_FWD_COUNT} logerr={_e}",
                    file=_sys.stderr,
                    flush=True,
                )
        # DSpARK: capture target layer boundaries into the shared MTP hidden
        # buffer. The factory wires capture ids on this config only when
        # sp_type=dspark; every other path keeps the zero-cost default.
        if capture_aux:
            self.begin_aux_hidden_capture(
                hidden_states,
                main_inputs.is_target_verify,
                upstream_hidden=getattr(inputs, "pp_intermediates", {}).get(
                    "mtp_aux_hidden_states"
                ),
            )
        # DSpARK's verify forward is prefill-shaped and executes inside the
        # decode CUDA graph; the chunk planner's unpinned CPU tensor, EP
        # collective and .tolist() sync are illegal during capture (and the
        # verify's B*(gamma+1) rows never need chunking). Mirror the M3.1
        # target's guards.
        aux_fusion = _DSPARK_AUX_NORM_FUSION and capture_aux and is_prefill
        cp_context = metadata[0].cp_context if metadata else None
        visual = (
            self._prepare_visual_routing(inputs, main_inputs, hidden_states, cp_context)
            if self._vision_expert_choice and is_prefill
            else None
        )
        plan = (
            prepare_m3pro_prefill_chunks(
                self.layers,
                int(hidden_states.shape[0]),
                hidden_states.device,
                cp_context=cp_context if self._use_cp_local_moe_plan else None,
                verified_cp_capacity=self._verified_cp_moe_capacity,
                visual=visual,
            )
            if (is_prefill or self._plan_eager_pdfusion_moe)
            and not is_target_verify
            and not (hidden_states.is_cuda and torch.cuda.is_current_stream_capturing())
            else None
        )
        if plan is not None and plan.cp_capacity_verified:
            self._verified_cp_moe_capacity = plan.capacity
        plan_token = PREFILL_CHUNK_PLAN.set(plan)
        self._forward_epoch += 1
        try:
            hidden_states, residual = run_m3pro_layer_stack(
                self.layers,
                hidden_states,
                residual,
                metadata,
                self._selection_ring,
                forward_epoch=self._forward_epoch,
                cache_epoch=self._cache_epoch,
                is_prefill=is_prefill,
                after_layer=after_layer,
                input_capture=(self._take_aux_capture_slot if aux_fusion else None),
                layer_ids=self._layer_ids,
                lookahead_in=lookahead_seeds,
                lookahead_out=lookahead_spills,
                total_layers=self.layer_num,
            )
        finally:
            PREFILL_CHUNK_PLAN.reset(plan_token)
        if capture_aux:
            if self._mtp_pending_aux_slot is not None:
                raise RuntimeError(
                    "DSpARK aux capture fusion left a slot unwritten for "
                    f"boundary layer {self._mtp_pending_aux_slot[0]}"
                )
            self.finish_aux_hidden_capture()
        if self.norm is not None:
            outputs = capture.finalize(hidden_states, residual)
            if capture_aux:
                outputs.mtp_target_hidden_states = self._mtp_target_hidden_states
        else:
            # Non-last PP stage: emit the boundary tensors this stage owes the
            # downstream stage. The aux capture prefix feeds DSpARK commit on
            # the last stage; the lookahead activations complete the two
            # indexer selections whose producers live here.
            outputs = PyModelOutputs(hidden_states)
            intermediates = {
                "hidden_states": hidden_states,
                "residual": residual,
            }
            if capture_aux and self._mtp_aux_capture_buffer is not None:
                intermediates["mtp_aux_hidden_states"] = self._mtp_aux_capture_buffer
            for consumer_id, activation in lookahead_spills.items():
                intermediates[f"mtp_lookahead_hidden_{consumer_id}"] = activation
            outputs.pp_intermediates = intermediates
        if (
            os.environ.get("M3PRO_VERIFY_DEBUG")
            and bool(getattr(main_inputs, "is_target_verify", False))
            and not torch.cuda.is_current_stream_capturing()
        ):
            try:
                import sys as _sys

                _fields = []
                for _name in dir(outputs):
                    if _name.startswith("_"):
                        continue
                    try:
                        _v = getattr(outputs, _name)
                    except Exception:
                        continue
                    if torch.is_tensor(_v):
                        _fields.append(
                            f"{_name}={tuple(_v.shape)}mean{float(_v.abs().mean()) if _v.numel() else -1:.3f}"
                        )
                print(
                    f"[M3PRO-VERIFYDBG] verify RETURN fields=[{'; '.join(_fields[:8])}]",
                    file=_sys.stderr,
                    flush=True,
                )
            except Exception as _e:
                print(
                    f"[M3PRO-VERIFYDBG] verify RETURN logerr={_e}",
                    file=_sys.stderr,
                    flush=True,
                )
        return outputs


__all__ = ["MiniMaxM3ProModel"]
