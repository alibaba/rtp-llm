"""Lazy predictor loading, side-stream overlap, runtime guards, keep audit."""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import torch

from .config import NormPredictorConfig
from .predictor import NormPredictorLayer
from .prune_topk_triton import prune_topk_inplace, prune_topk_supported
from .top_p import prune_routes

# Strategies whose kernels skip expert id -1 (verified for mega/mega_se; the
# eager local_loop matches ids per expert). Other strategies are rejected.
SUPPORTED_STRATEGIES = frozenset({"mega", "mega_se", "local_loop"})

# Per-device pending predictor result: (layer_id, side stream or None, norms).
_Pending = Tuple[int, Optional["torch.cuda.Stream"], torch.Tensor]


class NormPruningManager:
    def __init__(
        self,
        config: NormPredictorConfig,
        top_p: float,
        compute_dtype: torch.dtype,
        *,
        audit: bool = False,
        audit_interval: int = 500,
    ):
        if not 0.0 < float(top_p) <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        self.config = config
        self.top_p = float(top_p)
        self.compute_dtype = compute_dtype
        self.audit = bool(audit)
        self.audit_interval = max(int(audit_interval), 1)
        self._layers: Dict[int, NormPredictorLayer] = {}
        self._preloaded_device: Optional[torch.device] = None
        self._streams: Dict[torch.device, torch.cuda.Stream] = {}
        self._pending: Dict[torch.device, _Pending] = {}
        self._capture_stream_warned = False
        self._fused_fallback_warned = False
        self._calls = 0
        self._keep_sum: Dict[int, float] = {}
        self._keep_tokens: Dict[int, int] = {}
        self._cum_keep_sum = 0.0
        self._cum_tokens = 0
        self._topk = 0

    def applies(self, layer_id: int, dim: int, num_experts: int) -> bool:
        return (
            self.config.has_layer(int(layer_id))
            and int(dim) == self.config.hidden_size
            and int(num_experts) == self.config.num_experts
        )

    def validate_runtime(self, strategy_name: str, fake_balance_expert: bool) -> None:
        if fake_balance_expert:
            raise ValueError(
                "DSV4_NORM_TOPP cannot be combined with fake_balance_expert"
            )
        if strategy_name not in SUPPORTED_STRATEGIES:
            raise ValueError(
                f"DSV4_NORM_TOPP supports strategies {sorted(SUPPORTED_STRATEGIES)}, "
                f"got {strategy_name!r}: pruned slots carry expert id -1, which this "
                "strategy does not skip"
            )

    def _get_layer(self, layer_id: int, device: torch.device) -> NormPredictorLayer:
        layer_id = int(layer_id)
        layer = self._layers.get(layer_id)
        if layer is None:
            # MoE blocks are built inside a meta-device scope; construct the
            # predictor on CPU so .to(device) moves real data, not meta tensors.
            with torch.device("cpu"):
                layer = NormPredictorLayer.from_file(
                    self.config, layer_id, self.compute_dtype
                )
            self._layers[layer_id] = layer
        if next(layer.parameters()).device != device:
            layer.to(device)
        return layer

    def _overlap_enabled(self) -> bool:
        return os.environ.get("DSV4_NORM_PREDICTOR_OVERLAP", "1") != "0"

    @staticmethod
    def _capturing() -> bool:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    def _get_stream(self, device: torch.device) -> Optional["torch.cuda.Stream"]:
        stream = self._streams.get(device)
        if stream is not None:
            return stream
        if self._capturing():
            # Streams cannot be created inside graph capture; fall back to the
            # capturing stream so the graph still replays pruned routing.
            if not self._capture_stream_warned:
                self._capture_stream_warned = True
                logging.warning(
                    "[DSV4 norm-pruning] predictor side stream missing during "
                    "graph capture; predicting on the captured stream instead"
                )
            return None
        stream = torch.cuda.Stream(device=device, priority=-1)
        self._streams[device] = stream
        return stream

    def preload(self, device: torch.device) -> None:
        """Load every predictor layer and create the side stream up front."""
        device = torch.device(device)
        if self._preloaded_device == device:
            return
        for layer_id in self.config.layers:
            self._get_layer(layer_id, device)
        if device.type == "cuda":
            self._get_stream(device)
        self._preloaded_device = device
        logging.info(
            "[DSV4 norm-pruning] preloaded %d predictor layers on %s (overlap=%s)",
            len(self.config.layers),
            device,
            self._overlap_enabled(),
        )

    @torch.no_grad()
    def _predict(self, layer_id: int, x: torch.Tensor) -> torch.Tensor:
        predictor = self._get_layer(layer_id, x.device)
        predicted = predictor(x)
        return predicted if predicted.dtype == torch.float32 else predicted.float()

    @torch.no_grad()
    def start(self, layer_id: int, x: torch.Tensor) -> None:
        """Predict the norms now; fork a side stream so the gate can overlap."""
        layer_id = int(layer_id)
        device = x.device
        stream = None
        if self._overlap_enabled() and x.is_cuda:
            stream = self._get_stream(device)
        if stream is None:
            self._pending[device] = (layer_id, None, self._predict(layer_id, x))
            return
        main = torch.cuda.current_stream(device)
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            predicted = self._predict(layer_id, x)
        self._pending[device] = (layer_id, stream, predicted)

    @torch.no_grad()
    def finish_and_prune(
        self,
        layer_id: int,
        weights: torch.Tensor,
        indices: torch.Tensor,
        eplb_layer=None,
    ) -> None:
        """Join the predictor, then prune ``weights``/``indices`` in place.

        ``eplb_layer`` maps kept logical ids to physical ids in the same kernel;
        the native gate must then emit logical ids (map disabled).
        """
        layer_id = int(layer_id)
        device = weights.device
        entry = self._pending.pop(device, None)
        if entry is None or entry[0] != layer_id:
            raise RuntimeError(
                f"norm-pruning predictor was not started for layer {layer_id}"
            )
        _, stream, predicted = entry
        if stream is not None:
            torch.cuda.current_stream(device).wait_stream(stream)
        if prune_topk_supported(indices, weights, predicted):
            prune_topk_inplace(indices, weights, predicted, self.top_p, eplb_layer)
        else:
            if indices.is_cuda and not self._fused_fallback_warned:
                self._fused_fallback_warned = True
                logging.warning(
                    "[DSV4 norm-pruning] fused prune kernel unsupported for "
                    "indices=%s weights=%s norms=%s; using the torch fallback",
                    indices.dtype,
                    weights.dtype,
                    predicted.dtype,
                )
            pruned_weights, pruned_indices = prune_routes(
                weights, indices, predicted, self.top_p
            )
            weights.copy_(pruned_weights)
            indices.copy_(pruned_indices)
            if eplb_layer is not None:
                indices.copy_(eplb_layer.map_ids(indices))
        if self.audit and not self._capturing():
            self._record_keep(layer_id, indices)

    @torch.no_grad()
    def apply(
        self,
        layer_id: int,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        eplb_layer=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prune in place without overlapping the caller's gate."""
        self.start(layer_id, x)
        self.finish_and_prune(layer_id, weights, indices, eplb_layer)
        return weights, indices

    def _record_keep(self, layer_id: int, pruned_indices: torch.Tensor) -> None:
        kept = (pruned_indices >= 0).sum(dim=-1)
        tokens = int(kept.numel())
        if tokens == 0:
            return
        keep_sum = float(kept.double().sum().item())
        layer_id = int(layer_id)
        self._keep_sum[layer_id] = self._keep_sum.get(layer_id, 0.0) + keep_sum
        self._keep_tokens[layer_id] = self._keep_tokens.get(layer_id, 0) + tokens
        self._cum_keep_sum += keep_sum
        self._cum_tokens += tokens
        self._topk = int(pruned_indices.size(-1))
        self._calls += 1
        if self._calls % self.audit_interval:
            return
        cumulative_avg_keep = self._cum_keep_sum / self._cum_tokens
        per_layer = " ".join(
            f"L{layer}={self._keep_sum[layer] / self._keep_tokens[layer]:.2f}"
            for layer in sorted(self._keep_sum)
        )
        logging.info(
            "[DSV4 norm-pruning] calls=%d top_p=%.3f cumulative_avg_keep=%.3f "
            "prune_ratio=%.1f%% %s",
            self._calls,
            self.top_p,
            cumulative_avg_keep,
            100.0 * (1.0 - cumulative_avg_keep / max(self._topk, 1)),
            per_layer,
        )
