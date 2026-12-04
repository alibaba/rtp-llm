"""LongCat-2.5 Over-Embedding module with Triton N-gram hashing & paged KV history."""

from __future__ import annotations

import functools
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    all_reduce,
    reduce_scatter,
)
from rtp_llm.models_py.modules import Embedding
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
    build_oe_hash_tables,
    compute_oe_ngram_ids_ragged,
    fused_oe_17way_mean,
    fused_oe_partial_mean,
    lookup_merged_sharded_oe,
    lookup_quantized_oe,
    quantize_oe_table,
    resolve_oe_gpu_shard,
    resolve_oe_quant_mode,
    write_and_compute_oe_ngram_ids_paged,
)
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs
from rtp_llm.utils.model_weight import W


@functools.singledispatch
def _parse_ignore_bounds(oe_ignore: Any) -> Tuple[int, int]:
    """Return contiguous ``(min_inc, max_exc)`` bounds for ``oe_ignore_tokens``."""
    return 0, 0


@_parse_ignore_bounds.register(range)
def _parse_ignore_bounds_range(oe_ignore: range) -> Tuple[int, int]:
    return (oe_ignore.start, oe_ignore.stop) if oe_ignore.stop > oe_ignore.start else (0, 0)


@_parse_ignore_bounds.register(dict)
def _parse_ignore_bounds_dict(oe_ignore: dict) -> Tuple[int, int]:
    if not oe_ignore:
        return 0, 0
    if "start" in oe_ignore and "end" in oe_ignore:
        s, e = int(oe_ignore["start"]), int(oe_ignore["end"])
        return (s, e) if e > s else (0, 0)
    return 0, 0


@_parse_ignore_bounds.register(tuple)
@_parse_ignore_bounds.register(list)
def _parse_ignore_bounds_seq(oe_ignore: Any) -> Tuple[int, int]:
    if not oe_ignore:
        return 0, 0
    if type(oe_ignore) is tuple and len(oe_ignore) == 2 and int(oe_ignore[1]) > int(oe_ignore[0]) + 1:
        return int(oe_ignore[0]), int(oe_ignore[1])
    vals = sorted({int(v) for v in oe_ignore})
    if not vals:
        return 0, 0
    if vals[-1] - vals[0] + 1 == len(vals):
        return vals[0], vals[-1] + 1
    raise ValueError(f"oe_ignore_tokens must resolve to a contiguous range; got {vals}")


class FusedOverEmbedding(nn.Module):
    """Fused word + 16-head N-gram Over-Embedding module for LongCat-2.5."""

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: ParallelismConfig,
        global_weights: Dict[str, torch.Tensor],
        sharded_oe_tables: Optional[Dict[int, torch.Tensor]] = None,
        shard_rank: Optional[int] = None,
        shard_world_size: Optional[int] = None,
        shard_group: Optional[Group] = Group.TP,
        all_reduce_fn: Optional[Callable[[torch.Tensor], Optional[torch.Tensor]]] = None,
        oe_quant_mode: Optional[str] = None,
        oe_gpu_shard: Optional[bool] = None,
        device_total_mem_bytes: Optional[int] = None,
    ):
        super().__init__()
        self.model_config = model_config
        self.parallelism_config = parallelism_config
        self.embed_tokens = Embedding(
            model_config, parallelism_config, global_weights[W.embedding]
        )

        extra = model_config.longcat_extra_config or {}
        self.oe_n = int(extra["oe_neighbor_num"] if "oe_neighbor_num" in extra else 5)
        self.oe_k = int(extra["oe_split_num"] if "oe_split_num" in extra else 4)
        self.oe_ratio = float(extra["oe_vocab_size_ratio"] if "oe_vocab_size_ratio" in extra else 0.0)
        self.n_grams = (self.oe_n - 1) * self.oe_k
        eos_val = extra["eos_token_id"] if "eos_token_id" in extra else 2
        self.eos_token_id: Optional[int] = int(eos_val) if eos_val is not None else None
        self.mm_pad_token_id = 221

        self.ignore_min, self.ignore_max = _parse_ignore_bounds(
            extra["oe_ignore_tokens"] if "oe_ignore_tokens" in extra else (199, 224)
        )
        self._ignore_ids_tensor: Optional[torch.Tensor] = None
        self.is_fused_over_embedding: bool = True
        self._dp_capture_pad_tokens: int = 0

        self.oe_proj_stacked = global_weights[W.lc_oe_proj_stacked].contiguous()
        self.oe_embed_merged: Optional[torch.Tensor] = (
            global_weights[W.lc_oe_embed_merged] if W.lc_oe_embed_merged in global_weights else None
        )
        self.oe_embed_merged_scales: Optional[torch.Tensor] = None
        try:
            self.ckpt_path = str(model_config.ckpt_path or "")
        except AttributeError:
            self.ckpt_path = ""
        target_device = self.oe_proj_stacked.device

        est_rows = int(int(model_config.vocab_size) * self.oe_ratio)
        oe_dim = int(self.oe_proj_stacked.shape[1])
        est_table_bytes = est_rows * oe_dim * 2 * self.n_grams
        self.oe_quant_mode = resolve_oe_quant_mode(
            model_config, est_table_bytes, quant_mode=oe_quant_mode
        )

        self.shard_group = shard_group
        self._all_reduce_fn = all_reduce_fn
        default_rank, default_world = self._infer_shard_rank_world(parallelism_config, shard_group)
        self.shard_rank = default_rank if shard_rank is None else int(shard_rank)
        self.shard_world_size = default_world if shard_world_size is None else int(shard_world_size)
        if self.shard_world_size < 1:
            raise ValueError(f"shard_world_size must be >= 1, got {self.shard_world_size}")
        if not (0 <= self.shard_rank < self.shard_world_size):
            raise ValueError(f"shard_rank must be in [0, {self.shard_world_size}), got {self.shard_rank}")

        should_gpu_shard = (
            resolve_oe_gpu_shard(
                oe_cpu_offload=False,
                world_size=self.shard_world_size,
                oe_num=self.n_grams,
                est_table_bytes=est_table_bytes,
                gpu_shard=oe_gpu_shard,
                device_total_mem_bytes=device_total_mem_bytes,
            )
            or self._is_presliced_oe_merged()
        )
        self.sharded_oe_tables: Dict[int, torch.Tensor] = {}
        self.sharded_oe_scales: Dict[int, torch.Tensor] = {}
        self._sharded_indices: Tuple[int, ...] = ()
        self._sharded_idx_tensor: Optional[torch.Tensor] = None
        self._sharded_proj_stacked: Optional[torch.Tensor] = None
        self._sharded_proj_2d: Optional[torch.Tensor] = None
        self._sharded_merged_table: Optional[torch.Tensor] = None
        self._sharded_merged_scales: Optional[torch.Tensor] = None
        self._sharded_table_offsets: Optional[torch.Tensor] = None

        pending_tables: Optional[Dict[int, torch.Tensor]] = (
            dict(sharded_oe_tables) if sharded_oe_tables is not None else None
        )
        streamed_keys: Optional[List[int]] = None
        if pending_tables is None and should_gpu_shard and self.oe_embed_merged is None:
            streamed_keys = self._stream_sharded_tables_from_ckpt(target_device=target_device)
        if pending_tables is None and streamed_keys is None and should_gpu_shard:
            pending_tables = self._build_sharded_tables_from_source(target_device=target_device)

        self._sharded_mode = (pending_tables is not None) or (streamed_keys is not None)
        if self._sharded_mode and (pending_tables is not None or streamed_keys is not None):
            offsets: List[int] = []
            if pending_tables is not None:
                sorted_keys = sorted(int(k) for k in pending_tables.keys())
                supported_q_dtypes = (torch.int8, torch.float8_e4m3fn)
                for j in sorted_keys:
                    if not (0 <= j < self.n_grams):
                        raise ValueError(f"sharded_oe_tables key {j} out of range [0, {self.n_grams})")
                    if pending_tables[j].dim() != 2:
                        raise ValueError(f"sharded_oe_tables[{j}] must be 2D")

                will_quant = (
                    bool(sorted_keys)
                    and self.oe_quant_mode in ("int8", "fp8")
                    and all(pending_tables[j].dtype not in supported_q_dtypes for j in sorted_keys)
                )
                if sorted_keys:
                    storage_dtype = (
                        (torch.int8 if self.oe_quant_mode == "int8" else torch.float8_e4m3fn)
                        if will_quant
                        else pending_tables[sorted_keys[0]].dtype
                    )
                    total_rows = sum(int(pending_tables[j].shape[0]) for j in sorted_keys)
                    merged_tbl = torch.empty((total_rows, oe_dim), device=target_device, dtype=storage_dtype)
                    merged_scales = (
                        torch.empty((total_rows,), device=target_device, dtype=torch.float32)
                        if will_quant
                        else None
                    )
                    row_off = 0
                    for j in sorted_keys:
                        tbl = pending_tables.pop(j)
                        n_rows = int(tbl.shape[0])
                        stored_tbl, stored_scales = self._maybe_quantize_table(tbl, target_device)
                        del tbl
                        merged_tbl.narrow(0, row_off, n_rows).copy_(stored_tbl)
                        self.sharded_oe_tables[j] = merged_tbl.narrow(0, row_off, n_rows)
                        if merged_scales is not None and stored_scales is not None:
                            merged_scales.narrow(0, row_off, n_rows).copy_(stored_scales)
                            self.sharded_oe_scales[j] = merged_scales.narrow(0, row_off, n_rows)
                        offsets.append(row_off)
                        row_off += n_rows
                    self._sharded_merged_table = merged_tbl
                    self._sharded_merged_scales = merged_scales
            else:
                sorted_keys = list(streamed_keys or [])
                row_off = 0
                for j in sorted_keys:
                    offsets.append(row_off)
                    row_off += int(self.sharded_oe_tables[j].shape[0])

            if sorted_keys:
                self._sharded_table_offsets = torch.tensor(offsets, device=target_device, dtype=torch.int64)
                idx_tensor = torch.tensor(sorted_keys, device=target_device, dtype=torch.int64)
                self._sharded_idx_tensor = idx_tensor
                self._sharded_proj_stacked = self.oe_proj_stacked.index_select(0, idx_tensor).contiguous()
                self._sharded_proj_2d = self._sharded_proj_stacked.reshape(
                    len(sorted_keys) * oe_dim, int(self._sharded_proj_stacked.shape[2])
                ).contiguous()
            self._sharded_indices = tuple(sorted_keys)
        elif self.oe_embed_merged is not None:
            self.oe_embed_merged, self.oe_embed_merged_scales = self._maybe_quantize_table(
                self.oe_embed_merged, target_device
            )

        use_merged_offsets = (self.oe_embed_merged is not None) and (not self._sharded_mode)
        self.mods, self.hash_weights, self.table_offsets = build_oe_hash_tables(
            vocab_size=int(model_config.vocab_size),
            oe_vocab_size_ratio=self.oe_ratio,
            oe_n=self.oe_n,
            oe_k=self.oe_k,
            merged_offsets=use_merged_offsets,
            device=target_device,
        )
        self._oe_proj_2d_src: Optional[torch.Tensor] = None
        self._oe_proj_2d_hidden: int = -1
        self._oe_proj_2d_cache: Optional[torch.Tensor] = None
        self._merged_zero_offsets: Optional[torch.Tensor] = (
            torch.zeros((self.n_grams,), device=target_device, dtype=torch.int64)
            if use_merged_offsets
            else None
        )

    @staticmethod
    def _infer_shard_rank_world(
        parallelism_config: ParallelismConfig, shard_group: Optional[Group]
    ) -> Tuple[int, int]:
        if shard_group == Group.STAGE:
            dp_size = int(parallelism_config.dp_size or 1)
            tp_size = int(parallelism_config.tp_size or 1)
            stage_size = dp_size * tp_size
            if stage_size > 1:
                return int(parallelism_config.dp_rank or 0) * tp_size + int(parallelism_config.tp_rank or 0), stage_size
            return int(parallelism_config.world_rank), int(parallelism_config.world_size)
        if shard_group == Group.DP:
            return int(parallelism_config.dp_rank), int(parallelism_config.dp_size)
        return int(parallelism_config.tp_rank), int(parallelism_config.tp_size)

    def _owned_sharded_indices(self) -> List[int]:
        return [j for j in range(self.n_grams) if j % self.shard_world_size == self.shard_rank]

    def _is_presliced_oe_merged(self) -> bool:
        if self.oe_embed_merged is None or self.shard_world_size <= 1:
            return False
        owned = self._owned_sharded_indices()
        mods_cpu, _, offs_cpu = build_oe_hash_tables(
            vocab_size=int(self.model_config.vocab_size),
            oe_vocab_size_ratio=self.oe_ratio,
            oe_n=self.oe_n,
            oe_k=self.oe_k,
            merged_offsets=True,
            device="cpu",
        )
        full_rows = int(offs_cpu[-1] + mods_cpu[-1]) if self.n_grams > 0 else 0
        owned_rows = sum(int(mods_cpu[j]) for j in owned)
        return owned_rows != full_rows and int(self.oe_embed_merged.shape[0]) == owned_rows

    def _maybe_quantize_table(
        self, tbl: torch.Tensor, target_device: torch.device
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        supported_q_dtypes = (torch.int8, torch.float8_e4m3fn)
        if self.oe_quant_mode in ("int8", "fp8") and tbl.dtype not in supported_q_dtypes:
            if tbl.device.type == "cpu" and target_device.type == "cuda":
                q_dtype = torch.int8 if self.oe_quant_mode == "int8" else torch.float8_e4m3fn
                rows, oe_dim = tbl.shape
                q_tbl = torch.empty((rows, oe_dim), device=target_device, dtype=q_dtype)
                q_sc = torch.empty((rows,), device=target_device, dtype=torch.float32)
                for start in range(0, rows, 131072):
                    end = min(start + 131072, rows)
                    q_c, sc_c = quantize_oe_table(tbl[start:end].to(device=target_device), self.oe_quant_mode)
                    q_tbl.narrow(0, start, end - start).copy_(q_c)
                    q_sc.narrow(0, start, end - start).copy_(sc_c)
                return q_tbl, q_sc
            q_tbl, q_sc = quantize_oe_table(tbl, self.oe_quant_mode)
            return q_tbl.to(device=target_device), q_sc.to(device=target_device)
        return (tbl if tbl.device == target_device else tbl.to(device=target_device)), None

    def _stream_sharded_tables_from_ckpt(self, target_device: torch.device) -> Optional[List[int]]:
        """Stream and quantize owned OE shards directly from safetensors slices to bound peak VRAM."""
        owned = self._owned_sharded_indices()
        if not owned:
            return []
        if not self.ckpt_path:
            return None
        index_path = os.path.join(self.ckpt_path, "model.safetensors.index.json")
        if not os.path.isfile(index_path):
            return None
        try:
            from safetensors import safe_open
            with open(index_path) as f:
                idx_data = json.load(f)
                weight_map = idx_data["weight_map"] if "weight_map" in idx_data else {}
        except Exception:
            return None

        oe_dim = int(self.oe_proj_stacked.shape[1])
        specs: List[Tuple[int, str, str, int, torch.dtype]] = []
        for j in owned:
            key = f"model.oe_embed_tokens{j}.weight"
            fname = weight_map[key] if key in weight_map else None
            if not fname:
                return None
            fpath = os.path.join(self.ckpt_path, fname)
            if not os.path.isfile(fpath) or not fpath.endswith(".safetensors"):
                return None
            with safe_open(fpath, framework="pt", device="cpu") as sf:
                sl = sf.get_slice(key)
                shape = tuple(int(d) for d in sl.get_shape())
                if len(shape) != 2 or shape[1] != oe_dim:
                    return None
                dt_str = str(sl.get_dtype())
                if dt_str in ("I8", "int8"):
                    src_dtype = torch.int8
                elif dt_str in ("F8_E4M3", "float8_e4m3fn"):
                    src_dtype = torch.float8_e4m3fn
                elif dt_str in ("BF16", "bfloat16"):
                    src_dtype = torch.bfloat16
                elif dt_str in ("F16", "float16"):
                    src_dtype = torch.float16
                else:
                    src_dtype = torch.float32
                specs.append((j, key, fpath, shape[0], src_dtype))

        supported_q_dtypes = (torch.int8, torch.float8_e4m3fn)
        all_prequant = all(sp[4] in supported_q_dtypes for sp in specs)
        will_quant = (self.oe_quant_mode in ("int8", "fp8")) and (not all_prequant)
        storage_dtype = (
            (torch.int8 if self.oe_quant_mode == "int8" else torch.float8_e4m3fn)
            if will_quant
            else (specs[0][4] if all_prequant else self.oe_proj_stacked.dtype)
        )
        total_rows = sum(sp[3] for sp in specs)
        merged_tbl = torch.empty((total_rows, oe_dim), device=target_device, dtype=storage_dtype)
        merged_scales = torch.empty((total_rows,), device=target_device, dtype=torch.float32) if will_quant else None

        row_off = 0
        chunk_rows = 131072
        for j, key, fpath, n_rows, _ in specs:
            with safe_open(fpath, framework="pt", device="cpu") as sf:
                sl = sf.get_slice(key)
                for start in range(0, n_rows, chunk_rows):
                    end = min(start + chunk_rows, n_rows)
                    chunk_dev = sl[start:end].to(device=target_device)
                    if will_quant:
                        q_c, sc_c = quantize_oe_table(chunk_dev, self.oe_quant_mode)
                        merged_tbl.narrow(0, row_off + start, end - start).copy_(q_c)
                        assert merged_scales is not None
                        merged_scales.narrow(0, row_off + start, end - start).copy_(sc_c)
                        del q_c, sc_c
                    else:
                        if chunk_dev.dtype != storage_dtype:
                            chunk_dev = chunk_dev.to(dtype=storage_dtype)
                        merged_tbl.narrow(0, row_off + start, end - start).copy_(chunk_dev)
                    del chunk_dev
            self.sharded_oe_tables[j] = merged_tbl.narrow(0, row_off, n_rows)
            if merged_scales is not None:
                self.sharded_oe_scales[j] = merged_scales.narrow(0, row_off, n_rows)
            row_off += n_rows
        self._sharded_merged_table = merged_tbl
        self._sharded_merged_scales = merged_scales
        return [sp[0] for sp in specs]

    def _build_sharded_tables_from_source(self, target_device: torch.device) -> Dict[int, torch.Tensor]:
        owned = self._owned_sharded_indices()
        if not owned or self.oe_embed_merged is None:
            self.oe_embed_merged = None
            return {}
        proj_dtype = self.oe_proj_stacked.dtype
        mods_cpu, _, offs_cpu = build_oe_hash_tables(
            vocab_size=int(self.model_config.vocab_size),
            oe_vocab_size_ratio=self.oe_ratio,
            oe_n=self.oe_n,
            oe_k=self.oe_k,
            merged_offsets=True,
            device="cpu",
        )
        full_rows = int(offs_cpu[-1] + mods_cpu[-1])
        owned_rows = sum(int(mods_cpu[j]) for j in owned)
        merged_rows = int(self.oe_embed_merged.shape[0])
        sharded: Dict[int, torch.Tensor] = {}
        if merged_rows == owned_rows and owned_rows != full_rows:
            acc = 0
            for j in owned:
                n_rows = int(mods_cpu[j])
                tbl_slice = self.oe_embed_merged[acc : acc + n_rows]
                acc += n_rows
                sharded[j] = tbl_slice if self.oe_quant_mode != "none" else tbl_slice.to(device=target_device, dtype=proj_dtype)
        elif merged_rows == full_rows:
            for j in owned:
                start = int(offs_cpu[j])
                tbl_slice = self.oe_embed_merged[start : start + int(mods_cpu[j])]
                sharded[j] = tbl_slice if self.oe_quant_mode != "none" else tbl_slice.to(device=target_device, dtype=proj_dtype).clone()
        else:
            raise ValueError(f"Unexpected lc_oe_embed_merged row count {merged_rows}: expected {full_rows} or {owned_rows}")
        self.oe_embed_merged = None
        return sharded

    def _compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        oe_kv_cache: Optional[LayerKVCache],
        oe_attn_inputs: Optional[PyAttentionInputs],
    ) -> torch.Tensor:
        if oe_kv_cache is None or oe_attn_inputs is None:
            return compute_oe_ngram_ids_ragged(
                input_ids,
                cu_seqlens=None,
                mods=self.mods,
                weights=self.hash_weights,
                table_offsets=self.table_offsets,
                eos_token_id=self.eos_token_id,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
            )

        oe_kv_view = oe_kv_cache.kv_cache_base.view(torch.int32).view(-1, oe_kv_cache.seq_size_per_block)
        if bool(oe_attn_inputs.is_prefill) or bool(oe_attn_inputs.is_target_verify):
            pref_dev = oe_attn_inputs.prefix_lengths_device
            if pref_dev is None:
                pref_cpu = oe_attn_inputs.prefix_lengths
                pref_dev = (
                    pref_cpu.to(device=input_ids.device, non_blocking=True)
                    if pref_cpu is not None and pref_cpu.numel() > 0
                    else torch.zeros(
                        (max(1, int(oe_attn_inputs.cu_seqlens_device.numel()) - 1),),
                        dtype=torch.int32,
                        device=input_ids.device,
                    )
                )
        if bool(oe_attn_inputs.is_prefill):
            ngram_ids = write_and_compute_oe_ngram_ids_paged(
                input_ids,
                oe_attn_inputs.cu_seqlens_device,
                pref_dev,
                oe_kv_view,
                oe_attn_inputs.kv_cache_kernel_block_id_device,
                self.mods,
                self.hash_weights,
                self.table_offsets,
                eos_token_id=self.eos_token_id,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
            )
            self._maybe_write_cache_store(oe_attn_inputs, oe_kv_cache)
            return ngram_ids

        if bool(oe_attn_inputs.is_target_verify):
            cu_verify = oe_attn_inputs.decode_cu_seqlens_device
            if cu_verify is None:
                cu_verify = oe_attn_inputs.cu_seqlens_device
            return write_and_compute_oe_ngram_ids_paged(
                input_ids,
                cu_verify,
                pref_dev,
                oe_kv_view,
                oe_attn_inputs.kv_cache_kernel_block_id_device,
                self.mods,
                self.hash_weights,
                self.table_offsets,
                eos_token_id=self.eos_token_id,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
            )

        return write_and_compute_oe_ngram_ids_paged(
            input_ids,
            None,
            oe_attn_inputs.sequence_lengths_plus_1_device,
            oe_kv_view,
            oe_attn_inputs.kv_cache_kernel_block_id_device,
            self.mods,
            self.hash_weights,
            self.table_offsets,
            eos_token_id=self.eos_token_id,
            ignore_min=self.ignore_min,
            ignore_max=self.ignore_max,
            decode_single_token=True,
            is_seq_len_plus_1=True,
        )

    @staticmethod
    def _maybe_write_cache_store(oe_attn_inputs: PyAttentionInputs, oe_kv_cache: LayerKVCache) -> None:
        if not oe_attn_inputs.is_prefill:
            return
        write_impl = common.create_write_cache_store_impl(oe_attn_inputs)
        if write_impl is not None:
            common.apply_write_cache_store(write_impl, oe_attn_inputs, oe_kv_cache)
        elif oe_attn_inputs.cache_store_inputs is not None and oe_attn_inputs.cache_store_writer is not None:
            oe_attn_inputs.cache_store_writer.write(oe_attn_inputs.cache_store_inputs, oe_kv_cache)

    def _get_oe_proj_2d(self, hidden_size: int) -> torch.Tensor:
        if (
            self._oe_proj_2d_cache is None
            or self._oe_proj_2d_src is not self.oe_proj_stacked
            or self._oe_proj_2d_cache.data_ptr() != self.oe_proj_stacked.data_ptr()
            or self._oe_proj_2d_hidden != hidden_size
        ):
            self._oe_proj_2d_src = self.oe_proj_stacked
            self._oe_proj_2d_hidden = hidden_size
            self._oe_proj_2d_cache = self.oe_proj_stacked.view(-1, hidden_size)
        return self._oe_proj_2d_cache

    def _lookup_oe(self, ngram_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        assert self.oe_embed_merged is not None
        token_major = not self._sharded_mode and self.oe_proj_stacked.dim() == 3 and self.oe_proj_stacked.is_contiguous()
        if token_major and ngram_ids.is_cuda and self.oe_embed_merged.is_cuda:
            if self._merged_zero_offsets is None or self._merged_zero_offsets.device != self.oe_embed_merged.device:
                self._merged_zero_offsets = torch.zeros(
                    (self.n_grams,), device=self.oe_embed_merged.device, dtype=torch.int64
                )
            return lookup_merged_sharded_oe(
                ngram_ids,
                self._merged_zero_offsets,
                self.oe_embed_merged,
                out_dtype=target_dtype,
                scales=self.oe_embed_merged_scales,
            )
        if self.oe_embed_merged_scales is not None:
            return lookup_quantized_oe(
                ngram_ids, self.oe_embed_merged, self.oe_embed_merged_scales, out_dtype=target_dtype
            )
        return F.embedding(ngram_ids, self.oe_embed_merged).to(target_dtype)

    def _needs_gather_scatter_sharded(self) -> bool:
        dp_size = int(self.parallelism_config.dp_size or 1)
        is_dp = dp_size > 1 and self.shard_group in (Group.STAGE, Group.DP)
        return (
            self._sharded_mode
            and self._all_reduce_fn is None
            and self.shard_world_size > 1
            and self.shard_group is not None
            and is_dp
        )

    def _compute_local_sharded_sum_merged(
        self, ids_2d: torch.Tensor, t_tokens: int, target_device: torch.device, hidden_size: int
    ) -> torch.Tensor:
        comm_dtype = self.oe_proj_stacked.dtype
        if (
            not self._sharded_indices
            or t_tokens == 0
            or self._sharded_merged_table is None
            or self._sharded_table_offsets is None
            or self._sharded_proj_2d is None
        ):
            return torch.zeros((t_tokens, hidden_size), device=target_device, dtype=comm_dtype)
        local_emb_2d = lookup_merged_sharded_oe(
            ids_2d,
            self._sharded_table_offsets,
            self._sharded_merged_table,
            out_dtype=comm_dtype,
            scales=self._sharded_merged_scales,
            owned_indices=self._sharded_idx_tensor,
        )
        return torch.mm(local_emb_2d, self._sharded_proj_2d)

    def _compute_sharded_partial(
        self, ngram_ids: torch.Tensor, target_device: torch.device, hidden_size: int
    ) -> torch.Tensor:
        comm_dtype = self.oe_proj_stacked.dtype
        if self._needs_gather_scatter_sharded():
            assert self.shard_group is not None
            t_r = int(ngram_ids.shape[1])
            local_ngrams_t = ngram_ids.transpose(0, 1).contiguous()
            capturing_or_warmup = (
                torch.cuda.is_current_stream_capturing()
                or (
                    "RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD" in os.environ
                    and os.environ["RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD"] == "1"
                )
            )
            if capturing_or_warmup:
                t_max = max(t_r, int(self._dp_capture_pad_tokens))
            else:
                t_tensor = torch.tensor([t_r], device=target_device, dtype=torch.int64)
                t_max = int(all_gather(t_tensor, group=self.shard_group).max().item())
            if t_max == 0:
                return torch.zeros((0, hidden_size), device=target_device, dtype=comm_dtype)
            send_ngrams = (
                F.pad(local_ngrams_t, (0, 0, 0, t_max - t_r), value=0)
                if t_r < t_max
                else local_ngrams_t
            )
            all_ids = all_gather(send_ngrams, group=self.shard_group)
            partial_all = self._compute_local_sharded_sum_merged(
                all_ids.transpose(0, 1), int(all_ids.shape[0]), target_device, hidden_size
            ).contiguous()
            return reduce_scatter(partial_all, group=self.shard_group)[:t_r]

        partial = self._compute_local_sharded_sum_merged(
            ngram_ids, int(ngram_ids.shape[1]), target_device, hidden_size
        )
        if self._all_reduce_fn is not None:
            reduced = self._all_reduce_fn(partial)
            if reduced is not None:
                partial = reduced
        elif self.shard_world_size > 1:
            if self.shard_group is None:
                raise ValueError("shard_group must be set when shard_world_size > 1")
            partial = all_reduce(partial, group=self.shard_group, inplace=True)
        return partial

    def forward(
        self,
        input_ids: torch.Tensor,
        oe_kv_cache: Optional[LayerKVCache] = None,
        oe_attn_inputs: Optional[PyAttentionInputs] = None,
        position_ids: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        text_tokens_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_ids.shape[0] == 0:
            tp_size = max(1, int(self.embed_tokens.tp_size))
            hidden_dim = int(self.embed_tokens.weight.size(-1)) * tp_size
            empty_emb = torch.empty(
                (0, hidden_dim), dtype=self.embed_tokens.weight.dtype, device=input_ids.device
            )
            if self._sharded_mode and self._needs_gather_scatter_sharded():
                self._compute_sharded_partial(
                    input_ids.new_empty((self.n_grams, 0), dtype=torch.int64),
                    empty_emb.device,
                    hidden_dim,
                )
            return empty_emb

        emb_input_ids = input_ids if input_ids.dtype == torch.int32 else input_ids.to(torch.int32)
        word_emb = self.embed_tokens(emb_input_ids, position_ids, token_type_ids, text_tokens_mask)

        oe_input_ids = input_ids
        if text_tokens_mask is not None and text_tokens_mask.numel() == input_ids.numel():
            oe_input_ids = torch.where(
                text_tokens_mask.bool(), input_ids, input_ids.new_full((), self.mm_pad_token_id)
            )

        ngram_ids = self._compute_ngram_ids(oe_input_ids, oe_kv_cache, oe_attn_inputs)
        ignore_mask = None
        if self._ignore_ids_tensor is not None:
            if self._ignore_ids_tensor.device != oe_input_ids.device:
                self._ignore_ids_tensor = self._ignore_ids_tensor.to(oe_input_ids.device)
            ignore_mask = torch.isin(oe_input_ids, self._ignore_ids_tensor)

        if self._sharded_mode:
            partial = self._compute_sharded_partial(ngram_ids, word_emb.device, word_emb.shape[1])
            return fused_oe_partial_mean(
                word_emb, partial, oe_input_ids, n_grams=self.n_grams,
                ignore_min=self.ignore_min, ignore_max=self.ignore_max, ignore_mask=ignore_mask,
            )

        oe_emb = self._lookup_oe(ngram_ids, self.oe_proj_stacked.dtype)
        t_tokens, hidden_size = int(word_emb.shape[0]), int(word_emb.shape[1])
        if oe_emb.dim() == 2 and self.oe_proj_stacked.is_contiguous():
            oe_sum = torch.mm(oe_emb, self._get_oe_proj_2d(hidden_size))
            return fused_oe_partial_mean(
                word_emb, oe_sum, oe_input_ids, n_grams=self.n_grams,
                ignore_min=self.ignore_min, ignore_max=self.ignore_max, ignore_mask=ignore_mask,
            )
        if self.oe_proj_stacked.is_contiguous() and (t_tokens == 1 or t_tokens >= 64):
            oe_emb_2d = (
                oe_emb.reshape(1, -1)
                if t_tokens == 1
                else oe_emb.transpose(0, 1).contiguous().reshape(t_tokens, -1)
            )
            oe_sum = torch.mm(oe_emb_2d, self._get_oe_proj_2d(hidden_size))
            return fused_oe_partial_mean(
                word_emb, oe_sum, oe_input_ids, n_grams=self.n_grams,
                ignore_min=self.ignore_min, ignore_max=self.ignore_max, ignore_mask=ignore_mask,
            )
        oe_proj_out = torch.bmm(oe_emb, self.oe_proj_stacked)
        return fused_oe_17way_mean(
            word_emb, oe_proj_out, oe_input_ids,
            ignore_min=self.ignore_min, ignore_max=self.ignore_max, ignore_mask=ignore_mask,
        )
