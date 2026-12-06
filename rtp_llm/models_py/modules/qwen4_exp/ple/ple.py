import math
from contextlib import contextmanager
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from rtp_llm.models_py.modules.hybrid.gated_residual import grouped_rms_norm
from rtp_llm.models_py.utils.device_capability import cached_device_capability


def _sm_supported(device: torch.device) -> bool:
    """SM90 (compute capability major 9) or the original SM120 (12, 0)."""
    cap = cached_device_capability(device)
    return cap is not None and (cap[0] == 9 or cap == (12, 0))


def _requires_restart_for_update(tensor: torch.Tensor) -> bool:
    try:
        return bool(tensor._rtp_requires_restart_for_update)
    except AttributeError:
        return False


class Qwen4ExpNGramEmbedding(nn.Module):
    """Hashed n-gram lookup feeding the PLE layer.

    Each token is hashed once per n-gram order (2..``ngram_size``) and per head,
    giving ``(ngram_size - 1) * heads_per_ngram`` ids whose embeddings are
    concatenated. ``vocab_sizes`` / ``offsets`` / ``multipliers`` come straight
    from the checkpoint rather than being recomputed, so the prime search and the
    splitmix64 seeding upstream uses never need reproducing.

    The table is row-split across ``shards`` (128 equal parts in the released
    checkpoint). Lookup walks the shards rather than materialising the full
    table, which for the released model would be 102GB.

    Shards can remain on the CPU while hash metadata and activations live on
    CUDA. Eager prefetch gathers selected rows on a side stream before the TP
    reduction. CUDA Graph captures hash and UVA lookup on the model stream so
    every replay reads its current token history without staging the table.
    """

    def __init__(
        self,
        shards: List[torch.Tensor],
        vocab_sizes: torch.Tensor,
        offsets: torch.Tensor,
        multipliers: torch.Tensor,
        *,
        ngram_size: int,
        eos_token_id: int,
        shard_indices: Optional[List[int]] = None,
        total_shards: Optional[int] = None,
        distributed_reduce: bool = False,
        weight_scale: Optional[torch.Tensor] = None,
        prefetch_budget_mb: int = 256,
    ):
        super().__init__()
        if not shards:
            raise ValueError("ngram embedding needs at least one shard")
        self.output_dtype = (
            torch.bfloat16
            if shards[0].dtype == torch.float8_e4m3fn
            else shards[0].dtype
        )
        self._cpu_weight_scale = None
        if shards[0].dtype == torch.float8_e4m3fn:
            if weight_scale is None or weight_scale.numel() != 1:
                raise ValueError("FP8 PLE table requires one global scale")
            if weight_scale.device.type != "cpu":
                raise ValueError("FP8 PLE scale validation requires a CPU scalar")
            if not bool(torch.isfinite(weight_scale).all()) or not bool(
                (weight_scale > 0).all()
            ):
                raise ValueError("FP8 PLE scale must be finite and positive")
            self._cpu_weight_scale = weight_scale.to(dtype=torch.bfloat16)
            weight_scale = weight_scale.to(
                device=vocab_sizes.device, dtype=torch.bfloat16
            )
        self.register_buffer("weight_scale", weight_scale)
        metadata = {
            "vocab_sizes": vocab_sizes,
            "offsets": offsets,
            "multipliers": multipliers,
        }
        for name, tensor in metadata.items():
            if tensor.dtype != torch.int64:
                raise TypeError(
                    f"qwen4_exp PLE {name} must stay int64, got {tensor.dtype}"
                )
            if tensor.ndim != 1:
                raise ValueError(
                    f"qwen4_exp PLE {name} must be one-dimensional, got "
                    f"shape {tuple(tensor.shape)}"
                )
        rows = shards[0].shape[0]
        if any(shard.device != shards[0].device for shard in shards):
            raise ValueError("ngram embedding shards must share a device")
        if any(shard.shape[0] != rows for shard in shards):
            raise ValueError("ngram embedding shards must have equal row counts")
        if ngram_size <= 1:
            raise ValueError(f"ngram_size must be greater than one, got {ngram_size}")
        heads = vocab_sizes.numel()
        if offsets.numel() != heads:
            raise ValueError(
                f"offsets ({offsets.numel()}) and vocab_sizes ({heads}) disagree"
            )
        if multipliers.numel() < ngram_size:
            raise ValueError(
                f"multipliers ({multipliers.numel()}) must cover ngram_size "
                f"{ngram_size}"
            )
        if heads % (ngram_size - 1) != 0:
            raise ValueError(
                f"{heads} ngram heads is not divisible by {ngram_size - 1} orders"
            )
        if shard_indices is None:
            shard_indices = list(range(len(shards)))
        if len(shard_indices) != len(shards):
            raise ValueError("shard_indices must have one entry per local shard")
        if len(set(shard_indices)) != len(shard_indices):
            raise ValueError("shard_indices must be unique")
        if total_shards is None:
            total_shards = len(shards)
        if total_shards <= 0 or any(
            index < 0 or index >= total_shards for index in shard_indices
        ):
            raise ValueError(
                f"shard_indices {shard_indices} are invalid for {total_shards} shards"
            )
        if len(shards) != total_shards and not distributed_reduce:
            raise ValueError(
                "a partial n-gram table requires distributed_reduce so remote "
                "shard lookups are combined across TP ranks"
            )
        total = int(offsets[-1].item() + vocab_sizes[-1].item())
        if rows * total_shards < total:
            raise ValueError(
                f"shards hold {rows * total_shards} rows but the hashed vocab needs "
                f"{total}"
            )

        if type(prefetch_budget_mb) is not int or prefetch_budget_mb <= 0:
            raise ValueError("prefetch_budget_mb must be a positive integer")
        self._cpu_uva_enabled = (
            shards[0].device.type == "cpu"
            and vocab_sizes.is_cuda
            and torch.version.hip is None
        )
        if self._cpu_uva_enabled:
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.gather import (
                prepare_cpu_uva_shards,
            )

            shards, self._cpu_uva_pointers = prepare_cpu_uva_shards(
                shards, shard_indices, total_shards, vocab_sizes.device
            )
        self.shards = shards
        self.shard_indices = tuple(shard_indices)
        self.total_shards = total_shards
        self.distributed_reduce = distributed_reduce
        self.shard_rows = rows
        self.ngram_size = ngram_size
        self.context_len = ngram_size - 1
        self.ngram_heads = heads
        self.heads_per_ngram = heads // (ngram_size - 1)
        self.eos_token_id = eos_token_id
        self.vocab_sizes = vocab_sizes
        self.offsets = offsets
        self.multipliers = multipliers
        self._triton_shard_ptrs: Optional[torch.Tensor] = None
        self._triton_shard_signature: Optional[tuple[int, ...]] = None
        self._closed = False
        self._graph_gather_required = False
        self._prefetcher = None
        if self._cpu_uva_enabled:
            from rtp_llm.models_py.modules.qwen4_exp.ple.ple_prefetch import (
                PLEPrefetcher,
            )

            self._prefetcher = PLEPrefetcher(
                self.shards,
                self.shard_indices,
                self.total_shards,
                self._cpu_uva_pointers,
                max_eager_bytes=prefetch_budget_mb * 1024 * 1024,
                scale=self.weight_scale,
            )

    @contextmanager
    def lookup_context(self, graph_required: bool):
        """Scope the lookup mode to one call, including exception unwinding."""
        previous = self._graph_gather_required
        self._graph_gather_required = graph_required
        try:
            yield
        finally:
            self._graph_gather_required = previous

    def resource_usage(self) -> dict[str, int]:
        storages = {
            shard.untyped_storage().data_ptr(): shard.untyped_storage()
            for shard in self.shards
            if shard.device.type == "cpu"
        }
        retained = (
            self._prefetcher.retained_eager_bytes if self._prefetcher is not None else 0
        )
        return {
            "cpu_table_bytes": sum(storage.nbytes() for storage in storages.values()),
            "eager_retained_bytes": retained,
        }

    def close(self) -> None:
        """Called after graph runners are destroyed; release lookup buffers."""
        if self._prefetcher is not None:
            self._prefetcher.close()
        self._prefetcher = None
        self._triton_shard_ptrs = None
        self._cpu_uva_pointers = None
        self.shards = []
        self._closed = True

    @property
    def supports_prefetch(self) -> bool:
        module_hooks = torch.nn.modules.module
        return (
            self._prefetcher is not None
            and type(self) is Qwen4ExpNGramEmbedding
            and type(self).forward is _NGRAM_FORWARD
            and "forward" not in self.__dict__
            and not self._forward_pre_hooks
            and not self._forward_hooks
            and not module_hooks._global_forward_pre_hooks
            and not module_hooks._global_forward_hooks
        )

    def start_prefetch(self, ids: torch.Tensor, *, slot=0):
        if not self.supports_prefetch:
            return None
        return self._prefetcher.start(ids, slot=slot)

    def consume_prefetch(self, prefetch):
        if self._prefetcher is None or prefetch.owner is not self._prefetcher:
            raise RuntimeError("PLE prefetch belongs to a different embedding")
        return prefetch.wait()

    def finish_prefetch(self) -> None:
        if self._prefetcher is not None:
            self._prefetcher.finish()

    def _shift_right_ignore_eos(
        self, token_ids: torch.Tensor, shift: int
    ) -> torch.Tensor:
        """Shift right by ``shift``, restarting at every EOS boundary."""
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            [
                eos_positions.new_full((batch_size, 1), -1),
                previous_eos_inclusive[:, :-1],
            ],
            dim=1,
        )
        position_in_segment = positions.unsqueeze(0) - (previous_eos + 1)
        source_positions = positions - shift
        gather_positions = (
            source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        )
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def hashed_ids(self, token_history: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Map a ``[B, context_len + seq_len]`` history to ``[B, seq_len, heads]``."""
        if token_history.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.hash import (
                try_hashed_ngram_ids,
            )

            result = try_hashed_ngram_ids(
                token_history,
                seq_len,
                self.vocab_sizes,
                self.offsets,
                self.multipliers,
                ngram_size=self.ngram_size,
                heads_per_ngram=self.heads_per_ngram,
                eos_token_id=self.eos_token_id,
            )
            if result is not None:
                return result
        shifted = [
            self._shift_right_ignore_eos(token_history, shift)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.multipliers[0]
            for position in range(1, ngram):
                mixed = torch.bitwise_xor(
                    mixed, shifted[position] * self.multipliers[position]
                )
            head_vocab = self.vocab_sizes[start:end].view(1, 1, -1)
            head_offsets = self.offsets[start:end].view(1, 1, -1)
            hashed = torch.remainder(mixed.unsqueeze(-1), head_vocab)
            blocks.append(hashed + head_offsets)
        return torch.cat(blocks, dim=-1)[:, -seq_len:]

    def hashed_ids_from_windows(self, token_windows: torch.Tensor) -> torch.Tensor:
        """Hash packed [N, >=ngram_size] engram_token_windows ([t, t-1, t-2, ...]).

        Negative entries (``-1`` sentinel for out-of-bounds or masked media tokens)
        map to ``eos_token_id`` with the exact same EOS reset semantics as
        :meth:`hashed_ids`.
        """
        if token_windows.ndim != 2 or int(token_windows.shape[1]) < self.ngram_size:
            raise ValueError(
                "qwen4_exp PLE token_windows must be 2-D with width >= "
                f"{self.ngram_size}, got shape {tuple(token_windows.shape)}"
            )
        if token_windows.shape[0] == 0:
            return torch.empty(
                (0, self.vocab_sizes.numel()),
                device=self.vocab_sizes.device,
                dtype=torch.int64,
            )
        if token_windows.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.hash import (
                try_hashed_engram_windows,
            )

            fused = try_hashed_engram_windows(
                token_windows,
                self.vocab_sizes,
                self.offsets,
                self.multipliers,
                ngram_size=self.ngram_size,
                heads_per_ngram=self.heads_per_ngram,
                eos_token_id=self.eos_token_id,
            )
            if fused is not None:
                return fused
        w = token_windows[:, : self.ngram_size].to(
            device=self.vocab_sizes.device, dtype=torch.int64
        )
        w = torch.where(w < 0, self.eos_token_id, w)
        return self.hashed_ids(w.flip(1), 1).squeeze(1)

    def forward_windows(self, token_windows: torch.Tensor) -> torch.Tensor:
        """Hash and gather embeddings for packed [N, >=ngram_size] token windows."""
        if (
            self.shards[0].device.type == "cpu"
            and self.ngram_size == 3
            and self.heads_per_ngram == 8
            and self._cpu_uva_pointers is not None
            and type(self) is Qwen4ExpNGramEmbedding
            and type(self).hashed_ids is _NGRAM_HASHED_IDS
            and type(self).gather is _NGRAM_GATHER
            and "hashed_ids" not in self.__dict__
            and "gather" not in self.__dict__
            and "hashed_ids_from_windows" not in self.__dict__
        ):
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.gather import (
                try_gather_hashed_engram_windows,
            )

            rows = try_gather_hashed_engram_windows(
                token_windows,
                self.vocab_sizes,
                self.offsets,
                self.multipliers,
                self.shards,
                self._cpu_uva_pointers,
                self.total_shards,
                self.eos_token_id,
                scale=self.weight_scale,
            )
            if rows is not None:
                return self._reduce_rows(rows)
        return self.gather(self.hashed_ids_from_windows(token_windows))

    def _gather_local(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        if self.shards[0].device.type == "cpu":
            if self._graph_gather_required and not self._cpu_uva_enabled:
                raise RuntimeError("PLE CPU graph lookup requires pinned NVIDIA UVA")
            if self._cpu_uva_enabled:
                from rtp_llm.models_py.kernels.cuda.qwen4_ple.gather import gather_local

                return gather_local(
                    ngram_ids,
                    self.shards,
                    self.shard_indices,
                    self.total_shards,
                    self._cpu_uva_pointers,
                    scale=self.weight_scale,
                )
            if ngram_ids.is_cuda and torch.version.hip is not None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "HIP CPU PLE lookup must be prepared outside capture"
                    )
                # Eager only. Graph replay uses prepare_cpu_graph_rows and a
                # stable device buffer; no host sync may enter capture.
                rows = self._gather_torch(ngram_ids.cpu())
                return rows.to(ngram_ids.device)
            if ngram_ids.is_cuda:
                raise RuntimeError(
                    "CPU PLE tables on CUDA require pinned NVIDIA UVA mapping"
                )
            # CPU-only component reference; never stages deployment rows via H2D.
            return self._gather_torch(ngram_ids)
        from rtp_llm.models_py.kernels.cuda.qwen4_ple.gather import (
            gather_local,
            is_supported,
        )

        if is_supported(ngram_ids, self.shards):
            signature = tuple(shard.data_ptr() for shard in self.shards)
            if self._triton_shard_signature != signature:
                pointers = [0] * self.total_shards
                for index, pointer in zip(self.shard_indices, signature):
                    pointers[index] = pointer
                self._triton_shard_ptrs = torch.tensor(
                    pointers, dtype=torch.int64, device=ngram_ids.device
                )
                self._triton_shard_signature = signature
            assert self._triton_shard_ptrs is not None
            return gather_local(
                ngram_ids,
                self.shards,
                self.shard_indices,
                self.total_shards,
                self._triton_shard_ptrs,
                scale=self.weight_scale,
            )
        if self._graph_gather_required:
            raise RuntimeError(
                "qwen4_exp PLE CUDA Graph requires the supported "
                "fixed-shape shard gather"
            )
        return self._gather_torch(ngram_ids)

    def _gather_torch(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        shard_idx = torch.div(ngram_ids, self.shard_rows, rounding_mode="floor")
        row_idx = ngram_ids - shard_idx * self.shard_rows
        out = torch.zeros(
            *ngram_ids.shape,
            self.shards[0].shape[-1],
            dtype=self.output_dtype,
            device=ngram_ids.device,
        )
        for global_index, shard in zip(self.shard_indices, self.shards):
            selected = shard_idx == global_index
            if shard.dtype == torch.float8_e4m3fn:
                values = shard.view(torch.uint8)[row_idx[selected]].view(
                    torch.float8_e4m3fn
                )
            else:
                values = shard[row_idx[selected]]
            values = values.to(self.output_dtype)
            if self.weight_scale is not None:
                scale = (
                    self._cpu_weight_scale
                    if values.device.type == "cpu"
                    else self.weight_scale
                )
                values = values * scale
            out[selected] = values
        return out

    def gather(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("PLE embedding is closed")
        return self._reduce_rows(self._gather_local(ngram_ids))

    def _reduce_rows(self, out: torch.Tensor) -> torch.Tensor:
        out = out.flatten(-2)
        if self.distributed_reduce:
            # Keep the correctness-only single-rank module importable without
            # loading the distributed runtime; production TP reaches this path.
            from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

            try:
                reduce = self.tp_all_reduce
            except AttributeError:
                reduce = None
            if reduce is not None:
                if out.ndim > 2 and out.is_contiguous():
                    orig_shape = out.shape
                    out = reduce(
                        out.reshape(-1, orig_shape[-1]), group=Group.TP
                    ).reshape(orig_shape)
                else:
                    out = reduce(out, group=Group.TP)
            else:
                out = all_reduce(out, group=Group.TP)
        return out

    def forward(self, token_history: torch.Tensor, seq_len: int) -> torch.Tensor:
        if self._graph_gather_required and self.shards[0].device.type == "cpu":
            if (
                token_history.dim() != 2
                or seq_len <= 0
                or token_history.shape[1] != self.context_len + seq_len
            ):
                raise RuntimeError("PLE CPU graph history geometry is invalid")
            # The constructor pinned and retained every table owner and mapped
            # its device address before capture. Capture hash + UVA gather on
            # the model stream so each replay reads its own current history.
            # Eager prefetch and its ready/consumed lifecycle remain unchanged.
            if (
                seq_len == 1
                and self.ngram_size == 3
                and self.heads_per_ngram == 8
                and self._cpu_uva_pointers is not None
                and type(self) is Qwen4ExpNGramEmbedding
                and type(self).hashed_ids is _NGRAM_HASHED_IDS
                and type(self).gather is _NGRAM_GATHER
                and "hashed_ids" not in self.__dict__
                and "gather" not in self.__dict__
            ):
                from rtp_llm.models_py.kernels.cuda.qwen4_ple.gather import try_gather_hashed_decode

                rows = try_gather_hashed_decode(
                    token_history,
                    self.vocab_sizes,
                    self.offsets,
                    self.multipliers,
                    self.shards,
                    self._cpu_uva_pointers,
                    self.total_shards,
                    self.eos_token_id,
                )
                if rows is not None:
                    return self._reduce_rows(rows)
        return self.gather(self.hashed_ids(token_history.long(), seq_len))


_NGRAM_FORWARD = Qwen4ExpNGramEmbedding.forward
_NGRAM_HASHED_IDS = Qwen4ExpNGramEmbedding.hashed_ids
_NGRAM_GATHER = Qwen4ExpNGramEmbedding.gather


class Qwen4ExpPLELayer(nn.Module):
    """Injects hashed n-gram features into every branch of the residual stream.

    Returns ``[B, S, hc_mult * hidden]``, which the decoder layer adds to the
    stream. The n-gram embedding is gated by the agreement between each branch's
    normalized activations and a per-branch key, then a dilated depthwise
    convolution mixes in local lexical context.
    """

    def __init__(
        self,
        ngram_embedding: Qwen4ExpNGramEmbedding,
        key_proj: torch.Tensor,
        value_proj: torch.Tensor,
        conv_weight: torch.Tensor,
        norm_key: torch.Tensor,
        norm_query: torch.Tensor,
        norm_conv: torch.Tensor,
        *,
        hc_mult: int,
        hidden_size: int,
        conv_kernel_size: int,
        norm_eps: float,
        projection_scales=None,
    ):
        super().__init__()
        hc_hidden = hc_mult * hidden_size
        if key_proj.shape[0] != hc_hidden:
            raise ValueError(f"key_proj out width {key_proj.shape[0]} != {hc_hidden}")
        if value_proj.shape[0] != hidden_size:
            raise ValueError(
                f"value_proj out width {value_proj.shape[0]} != {hidden_size}"
            )
        expected_conv = (hc_hidden, 1, conv_kernel_size)
        if tuple(conv_weight.shape) != expected_conv:
            raise ValueError(
                f"conv weight {tuple(conv_weight.shape)} != {expected_conv}"
            )

        self.ple_embedding = ngram_embedding
        self.hc_mult = hc_mult
        self.hidden_size = hidden_size
        self.hc_hidden_size = hc_hidden
        self.norm_eps = norm_eps
        # Dilation is the n-gram order, so the receptive field steps over whole
        # n-grams rather than adjacent tokens.
        self.conv_dilation = ngram_embedding.ngram_size
        self.short_conv_state_len = (conv_kernel_size - 1) * self.conv_dilation
        self.key_proj = key_proj
        self.value_proj = value_proj
        self._decode_kv_weight = None
        from rtp_llm.models_py.modules.base.common.fp8_linear import make_projection

        scales = projection_scales if projection_scales is not None else (None, None)
        self.key_projection = make_projection(key_proj, scales[0])
        self.value_projection = make_projection(value_proj, scales[1])
        for projection in (self.key_projection, self.value_projection):
            if projection is not None and getattr(projection, "use_scaled_mm", False):
                projection._qwen4_ple_unit_columns = projection.unit_scale.expand(
                    1, projection.weight.shape[0]
                ).contiguous()
        self.conv_weight = conv_weight
        self.norm_key = norm_key
        self.norm_query = norm_query
        self.norm_conv = norm_conv

    def pack_decode_projections(self) -> bool:
        """Pack qualified weights during assembly, before installing their views."""
        if self._decode_kv_weight is not None:
            return True
        key, value = self.key_proj, self.value_proj
        if not (
            self.key_projection is None
            and self.value_projection is None
            and key.shape == (10240, 2560)
            and value.shape == (2560, 2560)
            and key.is_cuda
            and torch.version.hip is None
            and cached_device_capability(key.device) == (9, 0)
            and all(
                w.device == key.device
                and w.dtype == torch.bfloat16
                and w.is_contiguous()
                and not w.requires_grad
                and not _requires_restart_for_update(w)
                for w in (key, value)
            )
        ):
            return False
        # As in vLLM's PLE layer, a single GEMM produces both projections.
        # Install the slices as the model's K/V weights so in-place updates
        # and the prefill path see the same storage as the packed decode GEMM.
        packed = torch.cat((key, value), dim=0)
        self.key_proj, self.value_proj = packed.split((10240, 2560), dim=0)
        self._decode_kv_weight = packed
        return True

    def _norm(self, x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        return grouped_rms_norm(x, gamma, self.hidden_size, self.norm_eps)

    def _bf16_prefill_enabled(self, hyper_states, embeddings, page_size):
        """Select the qualified single-request SM90 BF16 projection path."""
        return (
            page_size in (64, 128)
            and hyper_states.is_cuda
            and torch.version.hip is None
            and hyper_states.shape[0] == 1
            and 128 <= hyper_states.shape[1] <= 32768
            and hyper_states.shape[1] % 64 == 0
            and hyper_states.shape[2] == 10240
            and embeddings.shape == (1, hyper_states.shape[1], 2560)
            and self.key_projection is None
            and self.value_projection is None
            and self.key_proj.shape == (10240, 2560)
            and self.value_proj.shape == (2560, 2560)
            and self.conv_weight.shape == (10240, 1, 4)
            and self.conv_dilation == 3
            and all(
                weight.shape == (10240,)
                for weight in (self.norm_key, self.norm_query, self.norm_conv)
            )
            and all(
                tensor.device == hyper_states.device
                and tensor.dtype == torch.bfloat16
                and tensor.is_contiguous()
                and not tensor.requires_grad
                for tensor in (
                    hyper_states,
                    embeddings,
                    self.key_proj,
                    self.value_proj,
                    self.conv_weight,
                    self.norm_key,
                    self.norm_query,
                    self.norm_conv,
                )
            )
            and cached_device_capability(hyper_states.device) == (9, 0)
        )

    def _short_conv(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        hidden_states = hidden_states.transpose(1, 2)
        # Always pad then slice: the dilation means the kernel reaches further
        # back than a plain causal conv of the same width.
        hidden_states = F.pad(hidden_states, (self.short_conv_state_len, 0))
        hidden_states = hidden_states[..., -(self.short_conv_state_len + seq_len) :]
        hidden_states = F.silu(
            F.conv1d(
                hidden_states,
                self.conv_weight,
                groups=self.hc_hidden_size,
                dilation=self.conv_dilation,
            )
        )
        return hidden_states.transpose(1, 2)

    def _project_key_value(
        self, hyper_states, token_history, embeddings, *, decode=False
    ):
        seq_len = hyper_states.shape[1]
        if embeddings is None:
            embeddings = self.ple_embedding(token_history, seq_len)

        packed = self._decode_kv_weight
        if (
            decode
            and packed is not None
            and seq_len == 1
            and embeddings.shape == (hyper_states.shape[0], 1, packed.shape[1])
            and embeddings.device == packed.device
            and embeddings.dtype == packed.dtype
            and embeddings.is_contiguous()
            and not embeddings.requires_grad
        ):
            return F.linear(embeddings, packed).split(
                (self.hc_hidden_size, self.hidden_size), dim=-1
            )

        from rtp_llm.models_py.modules.base.common.fp8_linear import project_fp8_pair

        paired = project_fp8_pair(
            embeddings, self.key_projection, self.value_projection
        )
        if paired is not None:
            key, value = paired
        else:
            key = (
                self.key_projection(embeddings)
                if self.key_projection is not None
                else F.linear(embeddings, self.key_proj)
            )
            value = (
                self.value_projection(embeddings)
                if self.value_projection is not None
                else F.linear(embeddings, self.value_proj)
            )
        return key, value

    def _gated_values(
        self,
        hyper_states: torch.Tensor,
        token_history: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        *,
        embeddings: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Return the gated values and normalized convolution inputs."""
        key, value = self._project_key_value(hyper_states, token_history, embeddings)
        return self._gate_projected_values(key, value, hyper_states, padding_mask)

    def _gate_projected_values(self, key, value, hyper_states, padding_mask=None):
        if hyper_states.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.gate import try_ple_gate

            fused = try_ple_gate(
                key,
                value,
                hyper_states,
                self.norm_key,
                self.norm_query,
                self.norm_conv,
                self.norm_eps,
            )
            if fused is not None:
                gated_value, gated_value_normed = fused
                if padding_mask is not None:
                    keep = padding_mask.unsqueeze(-1).to(gated_value.dtype)
                    gated_value = gated_value * keep
                    gated_value_normed = gated_value_normed * keep
                return gated_value, gated_value_normed

        branches = (self.hc_mult, self.hidden_size)
        key_normed = self._norm(key, self.norm_key).unflatten(-1, branches)
        query_normed = self._norm(hyper_states, self.norm_query).unflatten(-1, branches)

        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(
            self.hidden_size
        )
        # Signed square root: compresses large agreements without losing sign.
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)

        gated_value_normed = self._norm(gated_value.flatten(-2), self.norm_conv)
        gated_value = gated_value.flatten(-2)
        if padding_mask is not None:
            keep = padding_mask.unsqueeze(-1).to(gated_value.dtype)
            gated_value = gated_value * keep
            gated_value_normed = gated_value_normed * keep
        return gated_value, gated_value_normed

    def forward(
        self,
        hyper_states: torch.Tensor,
        token_history: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        output, _ = self.prefill(hyper_states, token_history, padding_mask)
        return output

    def prefill(
        self,
        hyper_states: torch.Tensor,
        token_history: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        *,
        embeddings: Optional[torch.Tensor] = None,
        add_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run PLE prefill and return output plus the decode conv state."""
        gated_value, gated_value_normed = self._gated_values(
            hyper_states, token_history, padding_mask, embeddings=embeddings
        )
        if padding_mask is None and hyper_states.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.conv import try_ple_conv

            fused = try_ple_conv(
                gated_value,
                gated_value_normed,
                None,
                self.conv_weight,
                self.conv_dilation,
                residual=hyper_states if add_residual else None,
            )
            if fused is not None:
                return fused, self.prefill_conv_state(gated_value_normed)
        output = gated_value + self._short_conv(gated_value_normed)
        return (
            hyper_states + output if add_residual else output
        ), self.prefill_conv_state(gated_value_normed)

    def prefill_with_state(
        self,
        hyper_states: torch.Tensor,
        token_history: torch.Tensor,
        conv_buffer: torch.Tensor,
        *,
        embeddings: Optional[torch.Tensor] = None,
        add_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefix-reuse prefill: continue the conv from a cached state buffer.

        ``token_history`` carries the cached n-gram context followed by the new
        tokens, so this is the chunked form of :meth:`decode_step` and returns
        the state the next chunk/decode must resume from.
        """
        output, candidate_inputs = self.decode_chunk(
            hyper_states,
            token_history,
            conv_buffer,
            embeddings=embeddings,
            add_residual=add_residual,
        )
        state = torch.cat([conv_buffer, candidate_inputs], dim=1)[
            :, -self.short_conv_state_len :
        ]
        return output, state

    def _try_bf16_prefill_page_snapshots(
        self, hyper_states, embeddings, page_size, conv_buffer, add_residual
    ):
        """Eager SM120 route; all source-BF16 page GEMMs stay unchanged."""
        if not (
            hyper_states.is_cuda
            and torch.version.hip is None
            and torch.cuda.get_device_capability(hyper_states.device) == (12, 0)
            and not torch.cuda.is_current_stream_capturing()
            and hyper_states.shape == (1, 8192, 10240)
            and embeddings.shape == (1, 8192, 2560)
            and page_size == 128
            and self.key_projection is None
            and self.value_projection is None
            and self.key_proj.shape == (10240, 2560)
            and self.value_proj.shape == (2560, 2560)
            and self.conv_weight.shape == (10240, 1, 4)
            and self.conv_dilation == 3
            and self.short_conv_state_len == 9
            and all(
                x.dtype == torch.bfloat16
                and x.device == hyper_states.device
                and x.is_contiguous()
                and not x.requires_grad
                for x in (
                    hyper_states,
                    embeddings,
                    self.key_proj,
                    self.value_proj,
                    self.conv_weight,
                    self.norm_key,
                    self.norm_query,
                    self.norm_conv,
                )
            )
            and all(
                g.shape == (10240,)
                for g in (self.norm_key, self.norm_query, self.norm_conv)
            )
            and math.isfinite(self.norm_eps)
            and self.norm_eps >= 0
            and (
                conv_buffer is None
                or (conv_buffer.stride(-1) == 1 and not conv_buffer.requires_grad)
            )
        ):
            return None
        from rtp_llm.models_py.kernels.cuda.qwen4_ple.conv import try_ple_conv
        from rtp_llm.models_py.kernels.cuda.qwen4_ple.gate import try_ple_gate

        keys, values = [], []
        for start in range(0, hyper_states.shape[1], page_size):
            # Match _gated_values' source-BF16 input shape, stride and call order.
            page = embeddings[:, start : start + page_size].contiguous()
            keys.append(F.linear(page, self.key_proj))
            values.append(F.linear(page, self.value_proj))
        key = torch.cat(keys, 1)
        del keys
        value = torch.cat(values, 1)
        del values
        fused = try_ple_gate(
            key,
            value,
            hyper_states,
            self.norm_key,
            self.norm_query,
            self.norm_conv,
            self.norm_eps,
        )
        if fused is None:
            return None
        gated, normed = fused
        del fused, key, value
        output = try_ple_conv(
            gated,
            normed,
            conv_buffer,
            self.conv_weight,
            self.conv_dilation,
            residual=hyper_states if add_residual else None,
        )
        if output is None:
            return None
        del gated
        # Each view keeps normed alive until the existing runtime commits all pages.
        snapshots = [
            normed[:, end - self.short_conv_state_len : end]
            for end in range(page_size, hyper_states.shape[1] + 1, page_size)
        ]
        return output, snapshots

    def prefill_page_snapshots(
        self,
        hyper_states: torch.Tensor,
        token_history: torch.Tensor,
        page_size: int,
        conv_buffer: Optional[torch.Tensor] = None,
        *,
        embeddings: Optional[torch.Tensor] = None,
        add_residual: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Gather once while retaining every page's resumable prefill state.

        Projection quantization retains each page's scale domain and the
        original BF16 materialization boundaries. Supported inputs use batched
        projections and gate/convolution consumers; other inputs retain the
        page projection or full page-loop fallback. N-gram hashing, shard
        gather, and its TP reduction run once per request, including a partial
        final page and a reused prefix's left context. With ``add_residual``, the
        convolution epilogue also adds the outer residual after rounding the
        PLE output to BF16, as in vLLM's outer-residual PLE consumer.
        """
        if page_size <= 0:
            raise ValueError("PLE snapshot page size must be positive")
        batch, length, width = hyper_states.shape
        if conv_buffer is not None and (
            conv_buffer.shape != (batch, self.short_conv_state_len, width)
            or conv_buffer.device != hyper_states.device
            or conv_buffer.dtype != hyper_states.dtype
        ):
            raise ValueError("PLE snapshot convolution buffer geometry is invalid")
        if length <= 0:
            raise ValueError("PLE snapshot prefill must contain at least one token")
        if embeddings is None:
            embeddings = self.ple_embedding(token_history, length)
        batched_bf16 = self._try_bf16_prefill_page_snapshots(
            hyper_states, embeddings, page_size, conv_buffer, add_residual
        )
        if batched_bf16 is not None:
            return batched_bf16
        bf16_prefill = self._bf16_prefill_enabled(
            hyper_states, embeddings, page_size
        )
        if (
            batch == 1
            and width == 10240
            and hyper_states.is_cuda
            and hyper_states.dtype == torch.bfloat16
            and torch.version.hip is None
            and _sm_supported(hyper_states.device)
            and (
                bf16_prefill
                or (
                    self.key_projection is not None
                    and self.value_projection is not None
                    and self.key_projection.use_scaled_mm
                    and self.value_projection.use_scaled_mm
                )
            )
        ):
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.gate import try_ple_gate
            from rtp_llm.models_py.modules.base.common.fp8_linear import (
                project_fp8_pair,
            )

            from .ple_page_projection import project_pages_pair

            if bf16_prefill:
                # BF16 has no page-local activation-quantization domain. Keep
                # both projection outputs BF16 and share the existing tail.
                projected = (
                    F.linear(embeddings, self.key_proj),
                    F.linear(embeddings, self.value_proj),
                    None,
                )
            else:
                projected = project_pages_pair(
                    embeddings, self.key_projection, self.value_projection, page_size
                )
            projection_scales = None
            projection_done = projected is not None
            if projection_done:
                key, value, projection_scales = projected
            else:
                keys, values = [], []
                for start in range(0, length, page_size):
                    page = embeddings[
                        :, start : min(start + page_size, length)
                    ].contiguous()
                    pair = project_fp8_pair(
                        page, self.key_projection, self.value_projection
                    )
                    if pair is None:
                        break
                    keys.append(pair[0])
                    values.append(pair[1])
                else:
                    key = keys[0] if len(keys) == 1 else torch.cat(keys, 1)
                    value = values[0] if len(values) == 1 else torch.cat(values, 1)
                    projection_done = True
            if projection_done:
                fused = try_ple_gate(
                    key,
                    value,
                    hyper_states,
                    self.norm_key,
                    self.norm_query,
                    self.norm_conv,
                    self.norm_eps,
                    projection_scales=projection_scales,
                    page_size=page_size,
                )
                if fused is not None:
                    gated, normed = fused
                    from rtp_llm.models_py.kernels.cuda.qwen4_ple.conv import (
                        try_ple_conv,
                    )

                    output = try_ple_conv(
                        gated,
                        normed,
                        conv_buffer,
                        self.conv_weight,
                        self.conv_dilation,
                        residual=hyper_states if add_residual else None,
                        tune_bf16_prefill=bf16_prefill,
                    )
                    if output is not None:
                        snapshots = []
                        for start in range(0, length, page_size):
                            end = min(start + page_size, length)
                            if end >= self.short_conv_state_len:
                                snapshots.append(
                                    normed[:, end - self.short_conv_state_len : end]
                                )
                            else:
                                initial = (
                                    normed.new_zeros(
                                        (1, self.short_conv_state_len, width)
                                    )
                                    if conv_buffer is None
                                    else conv_buffer
                                )
                                snapshots.append(
                                    torch.cat((initial, normed[:, :end]), 1)[
                                        :, -self.short_conv_state_len :
                                    ]
                                )
                        return output, snapshots
                    if conv_buffer is None:
                        initial = normed.new_zeros(
                            (1, self.short_conv_state_len, width)
                        )
                    else:
                        initial = conv_buffer
                    history = torch.cat((initial, normed), dim=1)
                    convolved = F.silu(
                        F.conv1d(
                            history.transpose(1, 2),
                            self.conv_weight,
                            groups=self.hc_hidden_size,
                            dilation=self.conv_dilation,
                        )
                    ).transpose(1, 2)
                    snapshots = [
                        history[:, end : end + self.short_conv_state_len]
                        for end in range(page_size, length + 1, page_size)
                    ]
                    if length % page_size:
                        snapshots.append(
                            history[:, length : length + self.short_conv_state_len]
                        )
                    output = gated + convolved
                    return (
                        hyper_states + output if add_residual else output
                    ), snapshots
        outputs, snapshots = [], []
        for start in range(0, length, page_size):
            end = min(start + page_size, length)
            gated, normed = self._gated_values(
                hyper_states[:, start:end],
                token_history,
                embeddings=embeddings[:, start:end].contiguous(),
            )
            if conv_buffer is None:
                outputs.append(gated + self._short_conv(normed))
                conv_buffer = self.prefill_conv_state(normed)
            else:
                history = torch.cat((conv_buffer, normed), dim=1)
                convolved = F.silu(
                    F.conv1d(
                        history.transpose(1, 2),
                        self.conv_weight,
                        groups=self.hc_hidden_size,
                        dilation=self.conv_dilation,
                    )
                ).transpose(1, 2)
                outputs.append(gated + convolved)
                conv_buffer = history[:, -self.short_conv_state_len :]
            snapshots.append(conv_buffer)
        output = torch.cat(outputs, dim=1)
        return (hyper_states + output if add_residual else output), snapshots

    def prefill_conv_state(self, gated_value_normed: torch.Tensor) -> torch.Tensor:
        """The conv-input history decode must resume from: last state_len rows.

        Left-padded with zeros when the prompt is shorter than the state, exactly
        matching the zero left-context ``_short_conv`` assumes during prefill.
        """
        seq_len = gated_value_normed.shape[1]
        state_len = self.short_conv_state_len
        if seq_len >= state_len:
            return gated_value_normed[:, seq_len - state_len :]
        pad = gated_value_normed.new_zeros(
            gated_value_normed.shape[0], state_len - seq_len, self.hc_hidden_size
        )
        return torch.cat([pad, gated_value_normed], dim=1)

    def decode_step(
        self,
        hyper_state: torch.Tensor,
        token_history_step: torch.Tensor,
        conv_buffer: torch.Tensor,
        *,
        embeddings: Optional[torch.Tensor] = None,
        add_residual: bool = False,
        reuse_conv_buffer: bool = False,
    ) -> tuple:
        """One decode token: PLE output plus the rolled conv buffer (non-paged reference)."""
        key, value = self._project_key_value(
            hyper_state, token_history_step, embeddings, decode=True
        )
        if hyper_state.is_cuda and torch.version.hip is None:
            from .ple_decode_fusion_triton import try_ple_decode_fusion

            fused = try_ple_decode_fusion(
                key,
                value,
                hyper_state,
                self.norm_key,
                self.norm_query,
                self.norm_conv,
                conv_buffer,
                self.conv_weight,
                self.norm_eps,
                self.conv_dilation,
                add_residual=add_residual,
                reuse_history=reuse_conv_buffer,
            )
            if fused is not None:
                return fused
        gated_value, gated_value_normed = self._gate_projected_values(
            key, value, hyper_state
        )
        if hyper_state.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.conv import try_ple_conv

            fused = try_ple_conv(
                gated_value,
                gated_value_normed,
                conv_buffer,
                self.conv_weight,
                self.conv_dilation,
                residual=hyper_state if add_residual else None,
                roll_state=True,
            )
            if fused is not None:
                return fused
        conv_in = torch.cat([conv_buffer, gated_value_normed], dim=1).transpose(1, 2)
        conv_out = F.silu(
            F.conv1d(
                conv_in,
                self.conv_weight,
                groups=self.hc_hidden_size,
                dilation=self.conv_dilation,
            )
        ).transpose(1, 2)
        output = gated_value + conv_out
        new_buffer = torch.cat([conv_buffer, gated_value_normed], dim=1)[:, 1:]
        return (hyper_state + output if add_residual else output), new_buffer

    def decode_chunk(
        self,
        hyper_states: torch.Tensor,
        token_history: torch.Tensor,
        conv_buffer: torch.Tensor,
        *,
        embeddings: Optional[torch.Tensor] = None,
        add_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate a speculative decode chunk and return its convolution inputs.

        ``hyper_states`` contains the candidate rows ``[B, G, hc_hidden]`` and
        ``token_history`` contains the cached n-gram context followed by those
        same ``G`` token ids.  The returned second tensor is the normalized
        convolution input for each candidate row, not a materialised
        ``[B, G, state_len, hc_hidden]`` state tensor. The caller takes one
        sliding window per step from ``cat(conv_buffer, candidate_inputs)``
        and writes it into the corresponding candidate block.

        Concatenating the committed buffer with all candidate inputs and
        applying the dilated convolution once is numerically identical to
        calling :meth:`decode_step` in order.
        """
        if hyper_states.dim() != 3:
            raise ValueError(
                "qwen4_exp PLE decode chunk expects [B, G, hc_hidden] states"
            )
        batch_size, query_len, width = hyper_states.shape
        if query_len <= 0 or width != self.hc_hidden_size:
            raise ValueError(
                "qwen4_exp PLE decode chunk has invalid state geometry "
                f"{tuple(hyper_states.shape)}"
            )
        if token_history.dim() != 2 or tuple(token_history.shape) != (
            batch_size,
            self.ple_embedding.context_len + query_len,
        ):
            raise ValueError(
                "qwen4_exp PLE decode chunk token history must be "
                f"[{batch_size}, {self.ple_embedding.context_len + query_len}]"
            )
        if conv_buffer.dim() != 3 or tuple(conv_buffer.shape) != (
            batch_size,
            self.short_conv_state_len,
            self.hc_hidden_size,
        ):
            raise ValueError(
                "qwen4_exp PLE decode chunk conv buffer must be "
                f"[{batch_size}, {self.short_conv_state_len}, "
                f"{self.hc_hidden_size}]"
            )
        if (
            conv_buffer.device != hyper_states.device
            or token_history.device != hyper_states.device
        ):
            raise ValueError("qwen4_exp PLE decode chunk inputs must share one device")

        gated_value, candidate_inputs = self._gated_values(
            hyper_states, token_history, embeddings=embeddings
        )
        if hyper_states.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.conv import try_ple_conv

            fused = try_ple_conv(
                gated_value,
                candidate_inputs,
                conv_buffer,
                self.conv_weight,
                self.conv_dilation,
                residual=hyper_states if add_residual else None,
            )
            if fused is not None:
                return fused, candidate_inputs
        conv_in = torch.cat([conv_buffer, candidate_inputs], dim=1).transpose(1, 2)
        conv_out = F.silu(
            F.conv1d(
                conv_in,
                self.conv_weight,
                groups=self.hc_hidden_size,
                dilation=self.conv_dilation,
            )
        ).transpose(1, 2)
        if int(conv_out.shape[1]) != query_len:
            raise RuntimeError(
                "qwen4_exp PLE decode chunk convolution returned "
                f"{conv_out.shape[1]} rows, expected {query_len}"
            )
        output = gated_value + conv_out
        return (hyper_states + output if add_residual else output), candidate_inputs

    def prefill_ring(
        self,
        hyper_states: torch.Tensor,
        token_windows: torch.Tensor,
        page_size: int,
        conv_buffer: Optional[torch.Tensor] = None,
        *,
        embeddings: Optional[torch.Tensor] = None,
        add_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run PLE prefill from packed [L, >=3] engram windows and return (output, normed).

        ``hyper_states`` is ``[1, L, hc_hidden]``; ``normed`` is ``[1, L, hc_hidden]``
        so the caller can scatter per-page tail slots into the 16-slot ring pool.
        """
        if page_size <= 0:
            raise ValueError("PLE ring prefill page size must be positive")
        batch, length, width = hyper_states.shape
        if length <= 0:
            raise ValueError("PLE ring prefill must contain at least one token")
        if conv_buffer is not None and (
            conv_buffer.shape != (batch, self.short_conv_state_len, width)
            or conv_buffer.device != hyper_states.device
            or conv_buffer.dtype != hyper_states.dtype
        ):
            raise ValueError("PLE ring prefill conv_buffer geometry is invalid")
        if embeddings is None:
            embeddings = self.ple_embedding.forward_windows(token_windows).view(
                batch, length, -1
            )
        bf16_prefill = self._bf16_prefill_enabled(
            hyper_states, embeddings, page_size
        )
        if (
            batch == 1
            and width == 10240
            and hyper_states.is_cuda
            and hyper_states.dtype == torch.bfloat16
            and torch.version.hip is None
            and _sm_supported(hyper_states.device)
            and (
                bf16_prefill
                or (
                    self.key_projection is not None
                    and self.value_projection is not None
                    and self.key_projection.use_scaled_mm
                    and self.value_projection.use_scaled_mm
                )
            )
        ):
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.gate import try_ple_gate
            from rtp_llm.models_py.modules.base.common.fp8_linear import (
                project_fp8_pair,
            )

            from .ple_page_projection import project_pages_pair

            if bf16_prefill:
                projected = (
                    F.linear(embeddings, self.key_proj),
                    F.linear(embeddings, self.value_proj),
                    None,
                )
            else:
                projected = project_pages_pair(
                    embeddings, self.key_projection, self.value_projection, page_size
                )
            projection_scales = None
            projection_done = projected is not None
            if projection_done:
                key, value, projection_scales = projected
            else:
                keys, values = [], []
                for start in range(0, length, page_size):
                    page = embeddings[
                        :, start : min(start + page_size, length)
                    ].contiguous()
                    pair = project_fp8_pair(
                        page, self.key_projection, self.value_projection
                    )
                    if pair is None:
                        break
                    keys.append(pair[0])
                    values.append(pair[1])
                else:
                    key = keys[0] if len(keys) == 1 else torch.cat(keys, 1)
                    value = values[0] if len(values) == 1 else torch.cat(values, 1)
                    projection_done = True
            if projection_done:
                fused = try_ple_gate(
                    key,
                    value,
                    hyper_states,
                    self.norm_key,
                    self.norm_query,
                    self.norm_conv,
                    self.norm_eps,
                    projection_scales=projection_scales,
                    page_size=page_size,
                )
                if fused is not None:
                    gated, normed = fused
                    from rtp_llm.models_py.kernels.cuda.qwen4_ple.conv import (
                        try_ple_conv,
                    )

                    output = try_ple_conv(
                        gated,
                        normed,
                        conv_buffer,
                        self.conv_weight,
                        self.conv_dilation,
                        residual=hyper_states if add_residual else None,
                        tune_bf16_prefill=bf16_prefill,
                    )
                    if output is not None:
                        return output, normed

        gated_value, normed = self._gated_values(
            hyper_states, None, embeddings=embeddings
        )
        if hyper_states.is_cuda and torch.version.hip is None:
            from rtp_llm.models_py.kernels.cuda.qwen4_ple.conv import try_ple_conv

            fused = try_ple_conv(
                gated_value,
                normed,
                conv_buffer,
                self.conv_weight,
                self.conv_dilation,
                residual=hyper_states if add_residual else None,
            )
            if fused is not None:
                return fused, normed
        if conv_buffer is None:
            conv_out = self._short_conv(normed)
        else:
            conv_in = torch.cat([conv_buffer, normed], dim=1).transpose(1, 2)
            conv_out = F.silu(
                F.conv1d(
                    conv_in,
                    self.conv_weight,
                    groups=self.hc_hidden_size,
                    dilation=self.conv_dilation,
                )
            ).transpose(1, 2)
        output = gated_value + conv_out
        return (hyper_states + output if add_residual else output), normed

    def decode_step_ring(
        self,
        hyper_state: torch.Tensor,
        token_windows: torch.Tensor,
        state_pool: torch.Tensor,
        block_table: torch.Tensor,
        seq_lengths: torch.Tensor,
        page_size: int,
        *,
        pos_offset: int = 0,
        embeddings: Optional[torch.Tensor] = None,
        add_residual: bool = False,
    ) -> torch.Tensor:
        """Single-token decode reading/writing the 16-slot Token-Owning-Page ring."""
        batch = int(hyper_state.shape[0])
        if embeddings is None:
            embeddings = self.ple_embedding.forward_windows(token_windows).view(
                batch, 1, -1
            )
        elif embeddings.ndim == 2:
            embeddings = embeddings.view(batch, 1, -1)
        key, value = self._project_key_value(
            hyper_state, None, embeddings, decode=True
        )
        if hyper_state.is_cuda and torch.version.hip is None:
            from .ple_decode_fusion_triton import try_ple_decode_ring_fusion

            fused = try_ple_decode_ring_fusion(
                key,
                value,
                hyper_state,
                self.norm_key,
                self.norm_query,
                self.norm_conv,
                state_pool,
                block_table,
                seq_lengths,
                self.conv_weight,
                self.norm_eps,
                self.conv_dilation,
                page_size,
                pos_offset=pos_offset,
                add_residual=add_residual,
            )
            if fused is not None:
                return fused

        # Exact PyTorch ring fallback (CPU / non-SM90 / small test dims).
        gated_value, normed = self._gate_projected_values(key, value, hyper_state)
        device = hyper_state.device
        pool_rows = int(state_pool.shape[0])
        ring_size = int(state_pool.shape[1])
        table = block_table.to(device=device, dtype=torch.long)
        table_width = int(table.shape[1])
        pos = seq_lengths.to(device=device, dtype=torch.long) + pos_offset
        live = pos > 0
        row_idx = torch.arange(batch, device=device, dtype=torch.long)

        # Gather full [B, state_len, width] history from the ring so F.conv1d
        # works for any kernel_size / dilation.
        hist_rows = []
        for offset in range(self.short_conv_state_len, 0, -1):
            t_tap = pos - offset
            p_tap = torch.div(t_tap, page_size, rounding_mode="floor")
            in_bounds = live & (t_tap >= 0) & (p_tap < table_width)
            safe_p = torch.where(in_bounds, p_tap, 0)
            b_tap = table[row_idx, safe_p]
            valid = in_bounds & (b_tap > 0) & (b_tap < pool_rows)
            safe_b = torch.where(valid, b_tap, 0)
            safe_s = torch.where(valid, t_tap & (ring_size - 1), 0)
            gathered = state_pool[safe_b, safe_s].to(hyper_state.dtype)
            hist_rows.append(torch.where(valid[:, None], gathered, 0))
        conv_buffer = torch.stack(hist_rows, dim=1)

        conv_in = torch.cat([conv_buffer, normed], dim=1).transpose(1, 2)
        conv_out = F.silu(
            F.conv1d(
                conv_in,
                self.conv_weight,
                groups=self.hc_hidden_size,
                dilation=self.conv_dilation,
            )
        ).transpose(1, 2)
        output = gated_value + conv_out
        output = torch.where(live[:, None, None], output, 0)

        # Write current normed row to (block_table[b, pos // page_size], pos & 15)
        # without host syncs so small/CPU fallbacks remain CUDA-Graph capture-safe.
        w_page = torch.div(pos, page_size, rounding_mode="floor")
        w_in_bounds = live & (w_page < table_width)
        safe_wp = torch.where(w_in_bounds, w_page, 0)
        w_block = table[row_idx, safe_wp]
        w_valid = w_in_bounds & (w_block > 0) & (w_block < pool_rows)
        safe_wb = torch.where(w_valid, w_block, 0)
        safe_ws = torch.where(w_valid, pos & (ring_size - 1), 0)
        existing = state_pool[safe_wb, safe_ws]
        new_val = torch.where(
            w_valid[:, None],
            normed.squeeze(1).to(state_pool.dtype),
            existing,
        )
        flat_idx = safe_wb * ring_size + safe_ws
        state_pool.view(-1, self.hc_hidden_size).index_copy_(0, flat_idx, new_val)

        return hyper_state + output if add_residual else output

    def target_verify_ring(
        self,
        hyper_states: torch.Tensor,
        token_windows: torch.Tensor,
        state_pool: torch.Tensor,
        block_table: torch.Tensor,
        prefixes: torch.Tensor,
        page_size: int,
        *,
        embeddings: Optional[torch.Tensor] = None,
        add_residual: bool = False,
    ) -> torch.Tensor:
        """Transaction-free Target Verify over the 16-slot Token-Owning-Page ring.

        Reads committed positions ``[P-state_len .. P-1]`` from the ring and
        writes ``[P .. P+G-1]`` to strictly disjoint mod-16 slots.
        """
        if hyper_states.ndim != 3:
            raise ValueError(
                "qwen4_exp PLE target_verify_ring expects [B, G, hc_hidden] states"
            )
        batch, query_len, width = hyper_states.shape
        ring_size = int(state_pool.shape[1])
        if self.short_conv_state_len + query_len > ring_size:
            raise RuntimeError(
                "qwen4_exp PLE ring overflow: state_len + query_len = "
                f"{self.short_conv_state_len} + {query_len} > {ring_size}"
            )
        if embeddings is None:
            embeddings = self.ple_embedding.forward_windows(token_windows).view(
                batch, query_len, -1
            )
        elif embeddings.ndim == 2:
            embeddings = embeddings.view(batch, query_len, -1)
        key, value = self._project_key_value(
            hyper_states, None, embeddings, decode=False
        )
        if hyper_states.is_cuda and torch.version.hip is None:
            from .ple_decode_fusion_triton import try_ple_target_verify_ring_fusion

            fused = try_ple_target_verify_ring_fusion(
                key,
                value,
                hyper_states,
                self.norm_key,
                self.norm_query,
                self.norm_conv,
                state_pool,
                block_table,
                prefixes,
                self.conv_weight,
                self.norm_eps,
                self.conv_dilation,
                page_size,
                add_residual=add_residual,
            )
            if fused is not None:
                return fused

        # Exact PyTorch ring fallback (CPU / non-SM90 / small test dims).
        gated_value, normed = self._gate_projected_values(key, value, hyper_states)
        device = hyper_states.device
        pool_rows = int(state_pool.shape[0])
        table = block_table.to(device=device, dtype=torch.long)
        table_width = int(table.shape[1])
        pref = prefixes.to(device=device, dtype=torch.long)
        live = pref > 0
        row_idx = torch.arange(batch, device=device, dtype=torch.long)

        hist_rows = []
        for offset in range(self.short_conv_state_len, 0, -1):
            t_tap = pref - offset
            p_tap = torch.div(t_tap, page_size, rounding_mode="floor")
            in_bounds = live & (t_tap >= 0) & (p_tap < table_width)
            safe_p = torch.where(in_bounds, p_tap, 0)
            b_tap = table[row_idx, safe_p]
            valid = in_bounds & (b_tap > 0) & (b_tap < pool_rows)
            safe_b = torch.where(valid, b_tap, 0)
            safe_s = torch.where(valid, t_tap & (ring_size - 1), 0)
            gathered = state_pool[safe_b, safe_s].to(hyper_states.dtype)
            hist_rows.append(torch.where(valid[:, None], gathered, 0))
        conv_buffer = torch.stack(hist_rows, dim=1)

        conv_in = torch.cat([conv_buffer, normed], dim=1).transpose(1, 2)
        conv_out = F.silu(
            F.conv1d(
                conv_in,
                self.conv_weight,
                groups=self.hc_hidden_size,
                dilation=self.conv_dilation,
            )
        ).transpose(1, 2)
        output = gated_value + conv_out
        output = torch.where(live[:, None, None], output, 0)

        # Write all G verified candidate positions [P .. P + G - 1] to ring slots
        # without host syncs so fallbacks remain CUDA-Graph capture-safe.
        flat_pool = state_pool.view(-1, self.hc_hidden_size)
        for j in range(query_len):
            pos = pref + j
            w_page = torch.div(pos, page_size, rounding_mode="floor")
            w_in_bounds = live & (w_page < table_width)
            safe_wp = torch.where(w_in_bounds, w_page, 0)
            w_block = table[row_idx, safe_wp]
            w_valid = w_in_bounds & (w_block > 0) & (w_block < pool_rows)
            safe_wb = torch.where(w_valid, w_block, 0)
            safe_ws = torch.where(w_valid, pos & (ring_size - 1), 0)
            existing = state_pool[safe_wb, safe_ws]
            new_val = torch.where(
                w_valid[:, None],
                normed[:, j, :].to(state_pool.dtype),
                existing,
            )
            flat_idx = safe_wb * ring_size + safe_ws
            flat_pool.index_copy_(0, flat_idx, new_val)

        return hyper_states + output if add_residual else output
