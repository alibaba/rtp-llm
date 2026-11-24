"""DeepSeek V4.1 Flash target model on the V4 CP/EP and paged-cache runtime."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

from rtp_llm.models_py.model_desc.deepseek_v41_base_model import (
    DeepSeekV4Model,
    _is_decode_fmha,
)
from rtp_llm.models_py.modules.dsv41.engram_distributed import (
    EngramModelAttachment,
    EngramRuntime,
)
from rtp_llm.models_py.modules.dsv41.kv_cache_utils import as_tagged_attention_inputs
from rtp_llm.ops import RoleType


def _engram_phase(inputs):
    """Read optional phase flags from warmup inputs or tagged serving metadata."""
    try:
        metadata = inputs.attention_inputs
    except AttributeError:
        return False, False
    attn = as_tagged_attention_inputs(metadata)
    try:
        is_prefill = attn.is_prefill
    except AttributeError:
        is_prefill = False
    try:
        is_target_verify = attn.is_target_verify
    except AttributeError:
        is_target_verify = False
    return bool(is_prefill), bool(is_target_verify)


class _V41ImageEmbedding(torch.nn.Module):
    """Embedding wrapper splicing prepared image rows before the mHC expansion.

    Wrapping the embed call (instead of overriding the hidden preparation hook)
    keeps the prefill fast path enabled for image-carrying requests.
    """

    def __init__(self, base, owner):
        super().__init__()
        self.base = base
        self.owner = owner

    @property
    def weight(self):
        return self.base.weight

    def forward(self, input):
        hidden = self.base(input)
        return self.owner._inject_image_rows(hidden, input)


def configure_v41(model, model_config) -> None:
    config = dict(getattr(model_config, "deepseek_v41_config", None) or {})
    if not config:
        raise ValueError("DeepSeek V4.1 requires deepseek_v41_config")
    model._v4_args.v41_config = config
    # V4.1 routers have no token-to-expert hash layers.
    model._v4_args.n_hash_layers = 0


class DeepSeekV41Model(DeepSeekV4Model):
    def __init__(
        self, model_config, *args, engram_runtime: EngramRuntime | None = None, **kwargs
    ) -> None:
        super().__init__(model_config, *args, **kwargs)
        self._engram_runtime = (
            engram_runtime if engram_runtime is not None else EngramRuntime()
        )
        configure_v41(self, model_config)
        self._engram_attachment: EngramModelAttachment | None = None
        self._image_plan = None
        self._engram_forward_active = False
        self._engram_cpu_runtime = None

    def initialize_prefill_cp_collectives(self, device: torch.device) -> None:
        """Reserve the target's symmetric workspace before KV cache sizing."""
        from rtp_llm.models_py.modules.dsv41._cp_collectives import (
            SUPPORTED_CP_SIZES,
            initialize_prefill_cp_collectives,
        )

        parallelism = self.parallelism_config
        cp_size = self._prefill_cp_size
        if (
            parallelism.role_type != RoleType.PREFILL
            or cp_size not in SUPPORTED_CP_SIZES
            # Torch 2.11 sequences CUDA symmetric-memory rendezvous globally.
            # Keep the histories identical before Engram or Mega MoE setup.
            or parallelism.world_size != cp_size
        ):
            return
        initialize_prefill_cp_collectives(
            self, device, cp_size=cp_size, cp_rank=int(parallelism.tp_rank)
        )

    @property
    def _engram_hash_state(self):
        attachment = self._engram_attachment
        return attachment.hash_state if attachment is not None else None

    @property
    def _engram_layers(self):
        attachment = self._engram_attachment
        return attachment.layer_indices if attachment is not None else ()

    def cuda_graph_engram_window_size(self) -> int:
        return 4

    def _load_extra_weights(self, weights) -> None:
        from rtp_llm.models_py.modules.dsv41.engram import EngramLayout

        if not isinstance(self.v4.embed, _V41ImageEmbedding):
            self.v4.embed = _V41ImageEmbedding(self.v4.embed, self)
        config = self._v4_args.v41_config
        layout = EngramLayout(config)
        scale_group = None
        if layout.layer_ids:
            device = self.v4.embed.weight.device
            from rtp_llm.models_py.modules.dsv41._engram_scale_shards import (
                select_scale_group,
            )

            scale_group = select_scale_group(
                device,
                signature={
                    "checkpoint": config["checkpoint_path"],
                    "layers": [i for i in layout.layer_ids if i < len(self.v4.layers)],
                },
                enabled=(
                    os.getenv("DSV41_ENGRAM_SHARD_SCALES", "1") == "1"
                    and os.getenv("DSV41_ENGRAM_DEVICE_SCALES", "1") == "1"
                    and os.getenv("DSV41_ENGRAM_DIRECT_FP8", "1") == "1"
                    and layout.head_dim == 256
                    and layout.n_hash_cols == 24
                ),
            )
        attachment = EngramModelAttachment.bind(
            self, self._engram_runtime, scale_group=scale_group
        )
        if attachment.phase == "EMPTY":
            return
        logging.info(
            "DeepSeek V4.1 Engram initialized on layers %s (external=%s)",
            [layer_id for layer_id, _ in attachment.layer_indices],
            attachment.external,
        )

    def prepare_fmha_impl(self, inputs, is_cuda_graph: bool = False):
        attachment = self._engram_attachment
        if attachment is not None:
            is_prefill, is_target_verify = _engram_phase(inputs)
            attachment.require_ready(
                self,
                is_cuda_graph=is_cuda_graph,
                is_prefill=is_prefill,
                is_target_verify=is_target_verify,
            )
        return super().prepare_fmha_impl(inputs, is_cuda_graph=is_cuda_graph)

    def _prepare_engram(self, inputs) -> None:
        attachment = self._engram_attachment
        if attachment is None or not attachment.layer_indices:
            return
        hash_state = attachment.hash_state
        windows = inputs.engram_token_windows
        config = self._v4_args.v41_config
        windows = windows.to(device=self.v4.embed.weight.device, non_blocking=True)
        image_token = int(config.get("image_token_id", 129264))
        if windows.is_cuda:
            from rtp_llm.models_py.modules.dsv41 import _engram_triton

            hashes, token_mask = _engram_triton.hash_token_windows(
                windows,
                None,
                hash_state.prepare_device(windows.device),
                hash_state.layout,
                hash_state.pad_id,
                image_token=image_token,
            )
        else:
            hashes = hash_state.hash_token_windows(
                windows, dead_mask=windows == image_token
            )
            token_mask = (windows[:, 0] >= 0) & (windows[:, 0] != image_token)
        for layer_id, hash_index in attachment.layer_indices:
            layer = self.v4.layers[layer_id]
            layer.engram_hashes = hashes[:, hash_index].contiguous()
            layer.engram_token_mask = token_mask

    def _prepare_image_features(self, inputs) -> None:
        """Stash the gathered ViT features and their batch locations for the
        embedding wrapper. Under CP the locations stay in the pre-split batch
        coordinate space; the rank-local rows are derived in
        ``_image_row_indices`` from the CP shuffle metadata."""
        features = getattr(inputs.multimodal_inputs, "multimodal_features", None)
        if not features:
            self._image_plan = None
            return
        locs = inputs.multimodal_inputs.mm_features_locs
        if not locs.is_cuda:
            locs = locs.to(device=features[0].device, non_blocking=True)
        lengths = [int(feature.shape[0]) for feature in features]
        values = features[0] if len(features) == 1 else torch.cat(features)
        cp = getattr(
            as_tagged_attention_inputs(inputs.attention_inputs),
            "context_parallel_info",
            None,
        )
        spans = getattr(inputs.multimodal_inputs, "mm_features_spans", None)
        if spans is not None and spans.numel():
            # The engine has already split features and locations to CP-local rows.
            cp = None
        self._image_plan = (values, locs, lengths, cp)

    def _global_image_rows(self, total, locs, lengths, device):
        rows = torch.full((total,), -1, dtype=torch.int64, device=device)
        offset = 0
        for loc, length in zip(locs.tolist(), lengths):
            if loc >= 0 and length > 0 and loc < total:
                visible = min(length, total - loc)
                rows[loc : loc + visible] = torch.arange(
                    offset, offset + visible, device=device
                )
            offset += length
        return rows

    def _image_row_indices(self, num_tokens, device):
        """Map each (rank-local) token to its row in the concatenated image
        features; -1 for text rows. Reuses are handled by clamping to the
        visible window, so image spans may straddle any reuse boundary."""
        values, locs, lengths, cp = self._image_plan
        shuffle = (
            getattr(cp, "prefill_shuffle_indices", None) if cp is not None else None
        )
        if shuffle is None or not int(shuffle.numel()):
            return self._global_image_rows(num_tokens, locs, lengths, device)
        actual = cp.prefill_actual_input_lengths_cpu.tolist()
        num_decode = num_tokens - int(shuffle.numel())
        prefill_lengths = actual[num_decode:]
        total = num_decode + sum(prefill_lengths)
        rows = self._global_image_rows(total, locs, lengths, device)
        chunk = cp.prefill_cp_chunk_lengths.to(device=device, dtype=torch.int64)
        shuffle = shuffle.to(device=device, dtype=torch.int64)
        boundaries = torch.cumsum(chunk, 0)
        local_index = torch.arange(int(shuffle.numel()), device=device)
        request = torch.searchsorted(boundaries, local_index, right=True)
        offsets = [num_decode]
        for length in prefill_lengths[:-1]:
            offsets.append(offsets[-1] + length)
        request_offsets = torch.tensor(offsets, device=device, dtype=torch.int64)
        positions = request_offsets[request] + shuffle.clamp(min=0)
        # Zigzag shuffle indices live in the per-request PADDED coordinate
        # space (the odd pair reads from the padded tail, so entries can
        # reach the padded length): entries at or beyond the request's
        # actual length are CP padding. They must stay text rows, or the
        # gather below would read out of bounds on the last request and
        # silently cross into the next request's span otherwise.
        request_lengths = torch.tensor(
            prefill_lengths, device=device, dtype=torch.int64
        )
        padding = (shuffle < 0) | (shuffle >= request_lengths[request])
        local_rows = torch.where(
            padding,
            torch.full_like(positions, -1),
            rows[positions.clamp(max=rows.numel() - 1)],
        )
        if num_decode:
            local_rows = torch.cat(
                (
                    torch.full((num_decode,), -1, dtype=torch.int64, device=device),
                    local_rows,
                )
            )
        return local_rows

    def _inject_image_rows(self, hidden, input_ids):
        if self._image_plan is None:
            return hidden
        rows = self._image_row_indices(int(input_ids.numel()), hidden.device)
        selected = rows >= 0
        if not bool(selected.any()):
            return hidden
        values = self._image_plan[0]
        hidden.view(input_ids.numel(), -1)[selected] = values[
            rows[selected].to(device=values.device)
        ]
        return hidden

    @torch.inference_mode()
    def forward(self, inputs, fmha_impl: Any = None):
        attachment = self._engram_attachment
        layer_indices = attachment.layer_indices if attachment is not None else ()
        if attachment is not None:
            is_prefill, is_target_verify = _engram_phase(inputs)
            attachment.require_ready(
                self,
                capture_check=torch.cuda.is_current_stream_capturing,
                is_prefill=is_prefill,
                is_target_verify=is_target_verify,
            )
        from rtp_llm.models_py.modules.dsv41.engram import (
            EngramCPULookupPrefetch,
            EngramLookupPrefetch,
            engram_cpu_lookup_enabled,
            engram_lookup_prefetch_enabled,
        )

        if self._engram_forward_active:
            raise RuntimeError("DeepSeek V4.1 forward is not reentrant")
        try:
            previous_prefetch = self.v4._engram_lookup_prefetch
        except AttributeError:
            previous_prefetch = None
        self._engram_forward_active = True
        prefetch = None
        verify_prefetch = None
        try:
            if self.kv_cache is not None:
                self._prepare_engram(inputs)
                attn = as_tagged_attention_inputs(inputs.attention_inputs)
                try:
                    forked = fmha_impl._cuda_graph_engram_forked
                except AttributeError:
                    forked = None

                def is_target_verify():
                    try:
                        return attn.is_target_verify
                    except AttributeError:
                        return False

                if forked is not None and is_target_verify():
                    from rtp_llm.models_py.modules.dsv41._engram_decode_prefetch import (
                        DecodeEngramPrefetch,
                    )

                    # Hashing used only the captured history window. Fork its
                    # L1 gather before any main-stream work reads other inputs.
                    verify_prefetch = DecodeEngramPrefetch(self.v4, fmha_impl.metadata)
                    verify_prefetch.start_verify_lookup(forked)
                if (
                    not self._is_decode_role
                    and bool(attn.is_prefill)
                    and not is_target_verify()
                    and not _is_decode_fmha(fmha_impl)
                    and self.v4.embed.weight.is_cuda
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    external = attachment is not None and attachment.external
                    if not external and engram_cpu_lookup_enabled(
                        is_decode_role=self._is_decode_role
                    ):
                        try:
                            host_windows = inputs.engram_token_windows_host
                        except AttributeError:
                            host_windows = None
                        prefetch = EngramCPULookupPrefetch(
                            self,
                            host_windows,
                            int(self._v4_args.v41_config.get("image_token_id", 129264)),
                        )
                    elif engram_lookup_prefetch_enabled(
                        is_decode_role=self._is_decode_role, external=external
                    ):
                        prefetch = EngramLookupPrefetch(
                            (layer_id, self.v4.layers[layer_id])
                            for layer_id, _ in layer_indices
                        )
                        # GPU lookup starts after metadata and embedding; CPU
                        # lookup can safely run during those preceding steps.
            self.v4._engram_lookup_prefetch = verify_prefetch or prefetch
            self._prepare_image_features(inputs)
            return super().forward(inputs, fmha_impl)
        finally:
            try:
                if verify_prefetch is not None:
                    verify_prefetch.close()
                if prefetch is not None:
                    prefetch.clear()
            finally:
                self.v4._engram_lookup_prefetch = previous_prefetch
                self._engram_forward_active = False
                # Request-local rows must not keep whole prompt tensors live.
                for layer_id, _ in layer_indices:
                    layer = self.v4.layers[layer_id]
                    layer.engram_hashes = None
                    layer.engram_token_mask = None
                self._image_plan = None


__all__ = ["DeepSeekV41Model"]
