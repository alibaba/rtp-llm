"""Hy4-flash paged KV cache adapter (direct-paged prefill & decode)."""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import torch
from rtp_llm.models_py.modules.hy4flash.moe import stage_ep_step
from rtp_llm.models_py.modules.hy4flash.transformer import build_ngram_tokens
HY_KV_TAG = "hy_kv"
INDEXER_KV_TAG = "indexer_kv"
SWA_KV_TAG = "swa_kv"
DFLY_ANCHOR_TAG = "dfly_anchor"
HY_KV_ENTRY_BYTES_FP8 = 656
HY_INDEXER_KV_ENTRY_BYTES_FP8 = 132
HY_KV_ENTRY_BYTES_NVFP4 = 432
HY_INDEXER_KV_ENTRY_BYTES_NVFP4 = 80
_ALL_TAGS = (HY_KV_TAG, INDEXER_KV_TAG, SWA_KV_TAG, DFLY_ANCHOR_TAG)
_SHARED_INDEXER_ARANGE: Dict[torch.device, torch.Tensor] = {}
def _paged_error(tag: str, message: str) -> RuntimeError:
    return RuntimeError(f"{tag}: {message}")
def _entry_elems(args, tag: str, pool_base: Any = None) -> int:
    if tag == DFLY_ANCHOR_TAG:
        anchor_shard = int(args.anchor_shard_elems or 0)
        if anchor_shard > 0:
            return anchor_shard
        n_layers = max(1, int(args.n_layers))
        shard = (int(args.dim) + n_layers - 1) // n_layers
        return max(64, ((shard + 63) // 64) * 64)
    if tag == INDEXER_KV_TAG:
        anchor_shard = int(args.anchor_shard_elems or 0)
        if anchor_shard > 0:
            return anchor_shard
        if (pool_base is not None and torch.is_tensor(pool_base) and pool_base.dtype == torch.uint8):
            if pool_base.dim() == 3 and int(pool_base.shape[-1]) in (HY_INDEXER_KV_ENTRY_BYTES_NVFP4,
                HY_INDEXER_KV_ENTRY_BYTES_FP8,):
                return int(pool_base.shape[-1])
            if bool(args.nvfp4_kv_cache):
                return HY_INDEXER_KV_ENTRY_BYTES_NVFP4
            return HY_INDEXER_KV_ENTRY_BYTES_FP8
        if bool(args.nvfp4_kv_cache):
            return HY_INDEXER_KV_ENTRY_BYTES_NVFP4
        return int(args.indexer_head_dim)
    if (bool(args.nvfp4_kv_cache) or (pool_base is not None and torch.is_tensor(pool_base)
        and pool_base.dtype == torch.uint8 and pool_base.dim() == 3
        and int(pool_base.shape[-1]) == HY_KV_ENTRY_BYTES_NVFP4)) and tag in (HY_KV_TAG, SWA_KV_TAG):
        return HY_KV_ENTRY_BYTES_NVFP4
    if bool(args.fp8_kv_cache) and tag in (HY_KV_TAG, SWA_KV_TAG):
        return HY_KV_ENTRY_BYTES_FP8
    return int(args.kv_lora_rank) + int(args.qk_rope)
def _layer_tags(args, layer_id: int) -> Tuple[str, ...]:
    if args.is_dfly_args:
        return (HY_KV_TAG, DFLY_ANCHOR_TAG)
    if args.is_indexed(layer_id):
        if args.has_own_indexer(layer_id):
            return (HY_KV_TAG, INDEXER_KV_TAG)
        return (HY_KV_TAG,)
    return (SWA_KV_TAG,)
def normalize_kv_cache_base(tag: str, layer_id: int, base: Any) -> torch.Tensor:
    'Normalize contiguous 2-D ``[blocks, row]`` or 3-D ``[blocks, seq, entry]``'
    if not torch.is_tensor(base) or base.dim() not in (2, 3):
        raise _paged_error("HY4_PAGED_POOL_LAYOUT", f"tag={tag} layer {layer_id} kv_cache_base must be a 2-D "
            f"or 3-D tensor, got {type(base).__name__} " f"{tuple(base.shape) if torch.is_tensor(base) else ''}",)
    if not base.is_contiguous():
        raise _paged_error("HY4_PAGED_POOL_LAYOUT", f"tag={tag} layer {layer_id} kv_cache_base is not contiguous",)
    return base if base.dim() == 2 else base.view(int(base.shape[0]), -1)
class _LayerPool:
    "One (layer, tag) pool view + the batch's block-table rows [B, width]."
    def __init__(self, tag: str, layer_cache: Any, table: torch.Tensor, entry_elems: int):
        base = normalize_kv_cache_base(tag, layer_cache.layer_id, layer_cache.kv_cache_base)
        seq = int(layer_cache.seq_size_per_block or 0)
        row = int(base.shape[1])
        if seq <= 0 or row < seq * entry_elems or row % entry_elems != 0:
            raise _paged_error("HY4_PAGED_POOL_LAYOUT",
                f"tag={tag} layer {layer_cache.layer_id} pool row {row} cannot hold "
                f"{seq} tokens x {entry_elems} elements",)
        self.tag = tag
        self.layer_id = int(layer_cache.layer_id)
        self.flat = base.reshape(-1)
        self.dtype = base.dtype
        self.device = base.device
        self.seq = seq
        self.entry = entry_elems
        expected_fp8_bytes = (HY_INDEXER_KV_ENTRY_BYTES_FP8 if tag == INDEXER_KV_TAG else HY_KV_ENTRY_BYTES_FP8)
        expected_nvfp4_bytes = (HY_INDEXER_KV_ENTRY_BYTES_NVFP4 if tag == INDEXER_KV_TAG else HY_KV_ENTRY_BYTES_NVFP4)
        self.is_nvfp4 = (tag in (HY_KV_TAG, SWA_KV_TAG, INDEXER_KV_TAG) and self.dtype == torch.uint8
            and entry_elems == expected_nvfp4_bytes)
        self.is_fp8 = (tag in (HY_KV_TAG, SWA_KV_TAG, INDEXER_KV_TAG) and self.dtype == torch.uint8
            and not self.is_nvfp4)
        if self.is_fp8 and entry_elems != expected_fp8_bytes:
            raise _paged_error("HY4_PAGED_POOL_LAYOUT", f"tag={tag} layer {self.layer_id} uint8 pool requires "
                f"entry_elems in ({expected_fp8_bytes}, {expected_nvfp4_bytes}), got {entry_elems}",)
        if (tag in (HY_KV_TAG, SWA_KV_TAG, INDEXER_KV_TAG)
            and entry_elems in (expected_fp8_bytes, expected_nvfp4_bytes) and self.dtype != torch.uint8):
            raise _paged_error("HY4_PAGED_POOL_DTYPE",
                f"tag={tag} layer {self.layer_id} {entry_elems} B spec requires uint8 pool, got {self.dtype}",)
        self.row = row
        self.n_blocks = int(base.shape[0])
        if not torch.is_tensor(table) or table.dim() != 2:
            raise _paged_error("HY4_PAGED_BLOCK_TABLE", f"tag={tag} block table must be 2-D [batch, blocks], got "
                f"{tuple(table.shape) if torch.is_tensor(table) else table!r}",)
        if table.device != base.device:
            table = table.to(base.device)
        self.table = table
        self.width = int(table.shape[1])
        self._offsets_cache: Optional[torch.Tensor] = None
        self._flags_buf: Optional[torch.Tensor] = None
    @property
    def _offsets(self) -> torch.Tensor:
        if self._offsets_cache is None:
            self._offsets_cache = torch.arange(self.entry, device=self.device)
        return self._offsets_cache
    def _flat_index_with_mask(self, starts: torch.Tensor, count: int, pad_ends: Optional[torch.Tensor] = None,
        validate: bool = True,) -> Tuple[torch.Tensor, torch.Tensor]:
        'Per-request logical slots [starts_i, starts_i+count) -> (flat'
        starts = starts.reshape(-1).to(device=self.device, dtype=torch.long)
        slots = starts[:, None] + torch.arange(count, device=self.device)
        live = slots >= 0
        safe_slots = slots.clamp_min(0)
        blocks = safe_slots // self.seq
        if pad_ends is not None:
            pad_ends = pad_ends.reshape(-1).to(device=self.device, dtype=torch.long)
            live = live & (slots < pad_ends[:, None])
            pad_blocks = (pad_ends[:, None] - 1).clamp_min(0) // self.seq
            blocks = torch.where(slots < pad_ends[:, None], blocks, pad_blocks)
        blocks = blocks.clamp(min=0, max=self.width - 1)
        ids = torch.gather(self.table, 1, blocks).long()
        id_ok = (ids >= 0) & (ids < self.n_blocks)
        if validate:
            invalid_ids = live & (~id_ok)
            if bool(invalid_ids.any()):
                bad = int(ids[invalid_ids][0])
                raise _paged_error("HY4_PAGED_BLOCK_ID",
                    f"tag={self.tag} layer {self.layer_id}: block id {bad} outside pool "
                    f"[0, {self.n_blocks}) — freed/unaligned block table?",)
        safe_ids = torch.where(live & id_ok, ids, torch.zeros_like(ids))
        starts_flat = safe_ids * self.row + (safe_slots % self.seq) * self.entry
        return starts_flat.unsqueeze(-1) + self._offsets, (live & id_ok).unsqueeze(-1)
    def _flat_index(self, starts: torch.Tensor, count: int, pad_ends: Optional[torch.Tensor] = None,
        validate: bool = True,) -> torch.Tensor:
        idx, _ = self._flat_index_with_mask(starts, count, pad_ends, validate)
        return idx
    def write(self, starts: torch.Tensor, rows: torch.Tensor, validate: bool = True, allow_null: bool = False,
        ) -> None:
        'rows [B, count, entry] (or [B, count, 576] bf16 when is_fp8) ->'
        if rows.device != self.device:
            rows = rows.to(self.device)
        if (self.is_fp8 or self.is_nvfp4) and rows.dtype != torch.uint8:
            from rtp_llm.models_py.modules.hy4flash import paged_kernels
            if self.is_nvfp4:
                if self.tag == INDEXER_KV_TAG:
                    rows = (rows.contiguous().view(torch.uint8)
                        if rows.dtype == torch.bfloat16 and int(rows.shape[-1]) == 40
                        else paged_kernels.pack_indexer_kv_nvfp4(rows))
                else:
                    rows = paged_kernels.pack_mla_kv_nvfp4(rows[..., :512], rows[..., 512:])
            elif self.tag == INDEXER_KV_TAG:
                rows = (rows.contiguous().view(torch.uint8)
                    if rows.dtype == torch.bfloat16 and int(rows.shape[-1]) == 66
                    else paged_kernels.pack_indexer_kv_fp8(rows))
            else:
                rows = paged_kernels.pack_mla_kv_fp8(rows[..., :512], rows[..., 512:])
        if allow_null:
            starts_l = starts.reshape(-1).to(device=self.device, dtype=torch.long)
            slots = starts_l[:, None] + torch.arange(rows.shape[1], device=self.device)
            blocks = (slots // self.seq).clamp(min=0, max=self.width - 1)
            ids = torch.gather(self.table, 1, blocks).long()
            if validate:
                bad_mask = (ids != -1) & ((ids < 0) | (ids >= self.n_blocks))
                if bool(bad_mask.any()):
                    bad = int(ids[bad_mask][0])
                    raise _paged_error("HY4_PAGED_BLOCK_ID",
                        f"tag={self.tag} layer {self.layer_id}: block id {bad} outside pool "
                        f"[0, {self.n_blocks}) — freed/unaligned block table?",)
            valid = (slots >= 0) & (ids >= 0) & (ids < self.n_blocks)
            if not bool(valid.any()):
                return
            flat_pos = (ids[valid] * self.row + (slots[valid] % self.seq) * self.entry).unsqueeze(-1) + self._offsets
            self.flat[flat_pos] = rows[valid]
            return
        self.flat[self._flat_index(starts, rows.shape[1], None, validate)] = rows
    def _flags(self) -> torch.Tensor:
        'Per-batch bad-id flag buffer for the P3 kernel validation arm'
        B = self.table.shape[0]
        f = self._flags_buf
        if f is None or f.shape[0] != B or f.device != self.device:
            f = torch.zeros(B, dtype=torch.int32, device=self.device)
            self._flags_buf = f
        return f
    def write_pair(self, starts: torch.Tensor, latent: torch.Tensor, rope: Optional[torch.Tensor],
        validate: bool = True, allow_null: bool = False,) -> None:
        'P3 fused write: cat(latent, rope) + scatter in ONE Triton launch'
        from rtp_llm.models_py.modules.hy4flash import paged_kernels
        srcs = [latent, rope, self.table]
        is_idx_packed = (self.is_nvfp4 or self.is_fp8) and self.tag == INDEXER_KV_TAG
        idx_prepacked_cols = 40 if self.is_nvfp4 else 66
        if is_idx_packed:
            dtype_ok = (latent.dtype == torch.bfloat16 and rope is None
                and int(latent.shape[2]) in (128, idx_prepacked_cols)
                and self.entry == (HY_INDEXER_KV_ENTRY_BYTES_NVFP4 if self.is_nvfp4 else HY_INDEXER_KV_ENTRY_BYTES_FP8)
                )
        elif self.is_nvfp4 or self.is_fp8:
            dtype_ok = (latent.dtype == torch.bfloat16 and rope is not None and rope.dtype == torch.bfloat16
                and int(latent.shape[2]) == 512 and int(rope.shape[2]) == 64
                and self.entry == (HY_KV_ENTRY_BYTES_NVFP4 if self.is_nvfp4 else HY_KV_ENTRY_BYTES_FP8))
        else:
            dtype_ok = (latent.dtype == self.dtype and (rope is None or rope.dtype == self.dtype) and (
                latent.dim() == 3 and latent.shape[2] == self.entry if rope is None
                else latent.shape[2] + rope.shape[2] == self.entry))
        if (paged_kernels._paged_gate(*srcs) and dtype_ok and latent.device == self.device):
            flags = self._flags() if validate else None
            paged_kernels.paged_write(latent, rope, starts, self.table, self.flat, self.seq, self.row, self.width,
                self.n_blocks, self.entry, flags, validate=validate, allow_null=allow_null,)
            if validate and flags is not None and bool(flags.any()):
                raise _paged_error("HY4_PAGED_BLOCK_ID", f"tag={self.tag} layer {self.layer_id}: invalid block id in "
                    f"the write path (kernel flag; pool [0, {self.n_blocks}), " f"freed/unaligned block table?",)
            return
        if is_idx_packed:
            pack_fn = (paged_kernels.pack_indexer_kv_nvfp4 if self.is_nvfp4 else paged_kernels.pack_indexer_kv_fp8)
            rows = (latent.contiguous().view(torch.uint8) if int(latent.shape[2]) == idx_prepacked_cols
                else pack_fn(latent))
        elif self.is_nvfp4:
            rows = paged_kernels.pack_mla_kv_nvfp4(latent, rope)
        elif self.is_fp8:
            rows = paged_kernels.pack_mla_kv_fp8(latent, rope)
        else:
            rows = latent if rope is None else torch.cat([latent, rope], dim=-1)
        self.write(starts, rows, validate, allow_null=allow_null)
    def _unpack_rows(self, raw: torch.Tensor) -> torch.Tensor:
        from rtp_llm.models_py.modules.hy4flash import paged_kernels
        if self.is_nvfp4:
            fn = (paged_kernels.unpack_indexer_kv_nvfp4 if self.tag == INDEXER_KV_TAG
                else paged_kernels.unpack_mla_kv_nvfp4)
            return fn(raw)
        if self.is_fp8:
            fn = paged_kernels.unpack_indexer_kv_fp8 if self.tag == INDEXER_KV_TAG else paged_kernels.unpack_mla_kv_fp8
            return fn(raw)
        return raw
    def read(self, starts: torch.Tensor, ends: torch.Tensor, k_max: int, validate: bool = True,) -> torch.Tensor:
        '-> [B, k_max, entry] gathered rows (pool dtype/device), right-'
        from rtp_llm.models_py.modules.hy4flash import paged_kernels
        if paged_kernels._paged_gate(self.table, self.flat) and self.flat.is_cuda:
            flags = self._flags() if validate else None
            out = paged_kernels.paged_read(self.flat, starts, ends, self.table, k_max, self.seq, self.row, self.width,
                self.n_blocks, self.entry, flags, validate=validate,)
            if validate and flags is not None and bool(flags.any()):
                raise _paged_error("HY4_PAGED_BLOCK_ID", f"tag={self.tag} layer {self.layer_id}: invalid block id in "
                    f"the read path (kernel flag; pool [0, {self.n_blocks}), " f"freed/unaligned block table?",)
            return out
        idx, read_mask = self._flat_index_with_mask(starts, k_max, ends, validate)
        raw = torch.where(read_mask, self.flat[idx], self.flat.new_zeros(()))
        return self._unpack_rows(raw)
    def read_indices(self, indices: torch.Tensor, ends: torch.Tensor, validate: bool = True,) -> torch.Tensor:
        'Sparse gather: ``indices [B, M]`` int32/int64 logical slots ->'
        from rtp_llm.models_py.modules.hy4flash import paged_kernels
        idx_2d = indices
        if (paged_kernels._paged_gate(self.table, self.flat) and self.flat.is_cuda and idx_2d.is_cuda
            and idx_2d.dim() == 2):
            flags = self._flags() if validate else None
            out = paged_kernels.paged_read_indices(self.flat, idx_2d, ends, self.table, self.seq, self.row,
                self.width, self.n_blocks, self.entry, flags, validate=validate,)
            if validate and flags is not None and bool(flags.any()):
                raise _paged_error("HY4_PAGED_BLOCK_ID", f"tag={self.tag} layer {self.layer_id}: invalid block id in "
                    f"the sparse read path (kernel flag; pool [0, {self.n_blocks}), " f"freed/unaligned block table?",
                    )
            return out
        idx_l = idx_2d.to(device=self.device, dtype=torch.long)
        ends_l = ends.reshape(-1).to(device=self.device, dtype=torch.long)
        slot_ok = (idx_l >= 0) & (idx_l < ends_l[:, None])
        safe_slot = torch.where(slot_ok, idx_l, torch.zeros_like(idx_l))
        blocks = (safe_slot // self.seq).clamp(max=self.width - 1)
        ids = torch.gather(self.table, 1, blocks).long()
        if validate and bool((((ids < 0) | (ids >= self.n_blocks)) & slot_ok).any()):
            bad = int(ids[((ids < 0) | (ids >= self.n_blocks)) & slot_ok][0])
            raise _paged_error("HY4_PAGED_BLOCK_ID",
                f"tag={self.tag} layer {self.layer_id}: block id {bad} outside pool "
                f"[0, {self.n_blocks}) — freed/unaligned block table?",)
        safe_ids = ids.clamp(min=0, max=self.n_blocks - 1)
        starts_flat = safe_ids * self.row + (safe_slot % self.seq) * self.entry
        flat_idx = starts_flat.unsqueeze(-1) + self._offsets
        gathered = self.flat[flat_idx]
        return self._unpack_rows(torch.where(slot_ok.unsqueeze(-1), gathered, torch.zeros_like(gathered)))
@dataclass
@dataclass
class PackedPrefillPlan:
    B_req: int
    req_ranges: Tuple[Tuple[int, int, int, int], ...]
    req_totals: Tuple[int, ...]


@dataclass
class _CpSeg:
    req_idx: int
    s0: int
    s1: int
    q_start: int
    real_q: int
    kv_end: int


@dataclass
class CpPrefillPlan:
    cp_ctx: Optional[Any]
    B_req: int
    req_ranges: Tuple[Tuple[int, int, int, int], ...]
    req_totals: Tuple[int, ...]
    req_segs: Tuple[Tuple[_CpSeg, ...], ...]


def _build_packed_prefill_plan(prefix_host: torch.Tensor, lengths_host: torch.Tensor) -> PackedPrefillPlan:
    """Build a contiguous packed prefill plan across ``B_req >= 1`` requests."""
    b_req = int(prefix_host.shape[0])
    req_prefixes = [int(x) for x in prefix_host.reshape(-1)[:b_req].tolist()]
    req_lens = [int(x) for x in lengths_host.reshape(-1)[:b_req].tolist()]
    req_ranges = []
    req_totals = []
    off = 0
    for b in range(b_req):
        length = req_lens[b]
        prefix_b = req_prefixes[b]
        total_kv = prefix_b + length
        req_ranges.append((off, length, prefix_b, total_kv))
        req_totals.append(total_kv)
        off += length
    return PackedPrefillPlan(B_req=b_req, req_ranges=tuple(req_ranges), req_totals=tuple(req_totals),)


def _build_cp_prefill_plan(cp_ctx, prefix_host: torch.Tensor) -> CpPrefillPlan:
    cp_size = int(cp_ctx.cp_size)
    cp_rank = int(cp_ctx.cp_rank)
    chunk_len = int(cp_ctx.chunk_length)
    req_chunks = (
        list(cp_ctx.chunk_lengths_per_req)
        if cp_ctx.chunk_lengths_per_req
        else [chunk_len]
    )
    B_req = len(req_chunks)
    if cp_ctx.input_lengths_global_host is not None:
        req_lens = [int(x) for x in cp_ctx.input_lengths_global_host]
    elif B_req == 1:
        req_lens = [int(cp_ctx.seq_len_full)]
    else:
        raise _paged_error(
            "HY4_PAGED_CP_LENGTHS",
            "B>1 CP prefill requires prefill_actual_input_lengths_cpu",
        )
    req_prefixes = [int(x) for x in prefix_host.reshape(-1)[:B_req].tolist()]
    req_ranges = []
    req_totals = []
    req_segs = []
    full_off = 0
    local_base = 0
    for b in range(B_req):
        L_b = req_lens[b]
        P_b = req_prefixes[b]
        c_b = int(req_chunks[b])
        pair = c_b // 2
        padded_b = c_b * cp_size
        tot_b = P_b + L_b
        req_ranges.append((full_off, L_b, P_b, tot_b))
        req_totals.append(tot_b)
        segs_b = []
        start_e = cp_rank * pair
        real_e = max(0, min(L_b - start_e, pair))
        if real_e > 0:
            segs_b.append(
                _CpSeg(
                    req_idx=b,
                    s0=local_base,
                    s1=local_base + real_e,
                    q_start=P_b + start_e,
                    real_q=real_e,
                    kv_end=P_b + start_e + real_e,
                )
            )
        start_o = padded_b - (cp_rank + 1) * pair
        real_o = max(0, min(L_b - start_o, pair))
        if real_o > 0:
            segs_b.append(
                _CpSeg(
                    req_idx=b,
                    s0=local_base + pair,
                    s1=local_base + pair + real_o,
                    q_start=P_b + start_o,
                    real_q=real_o,
                    kv_end=P_b + start_o + real_o,
                )
            )
        req_segs.append(tuple(segs_b))
        full_off += L_b
        local_base += c_b
    return CpPrefillPlan(
        cp_ctx=cp_ctx,
        B_req=B_req,
        req_ranges=tuple(req_ranges),
        req_totals=tuple(req_totals),
        req_segs=tuple(req_segs),
    )


class PagedHy4Cache:
    'Direct-paged KV cache bridge onto the tagged LayerKVCache pools.'
    supports_direct_paged: bool = True
    supports_split_kv: bool = True
    supports_paged_indexer: bool = True
    def __init__(self, args, kv_cache: Any, attention_inputs: Mapping[str, Any], write_starts, q_len: int,
        device: torch.device, graph_mode: bool = False, packed_plan: Optional[PackedPrefillPlan] = None,
        cp_plan: Optional[CpPrefillPlan] = None, ends: Optional[torch.Tensor] = None,):
        self.args = args
        self.kv_cache = kv_cache
        self.attention_inputs = attention_inputs
        self.q_len = int(q_len)
        self.device = torch.device(device)
        self.packed_plan = packed_plan
        self.cp_plan = cp_plan
        self._active_prefill_plan = packed_plan if packed_plan is not None else cp_plan
        self.graph_mode = bool(graph_mode)
        if torch.is_tensor(write_starts):
            host_start = None
            self.write_starts_t = write_starts.reshape(-1).to(device=device, dtype=torch.long)
        else:
            from rtp_llm.models_py.modules.hy4flash import paged_kernels
            host_start = int(write_starts)
            self.write_starts_t = paged_kernels.scalar_i64_triton(host_start, device)
        self._host_start: Optional[int] = host_start
        self.batch = int(self.write_starts_t.shape[0])
        self._ends_buf: Optional[torch.Tensor] = ends
        self._zero_starts_cache: Optional[torch.Tensor] = None
        self._read_starts_cache: Optional[torch.Tensor] = None
        self._sliding_lens = None
        window = int(self.args.sliding_window)
        self._sliding_window = window
        self._window_cap = window - 1 + self.q_len if window > 0 else 0
        if self._active_prefill_plan is not None:
            self.K_max = (
                max(self._active_prefill_plan.req_totals)
                if self._active_prefill_plan.req_totals
                else 0
            )
        elif host_start is not None:
            self.K_max = host_start + self.q_len
        elif self.graph_mode:
            self.K_max = self._capture_k_max()
        else:
            self.K_max = int(self.ends.max())
        self.W_max = min(self.K_max, self._window_cap) if window > 0 else 0
        self._pools: Dict[Tuple[int, str], _LayerPool] = {}
        self._req_pools: Dict[Tuple[int, str, int], _LayerPool] = {}
        self._tag_tables: Dict[str, torch.Tensor] = {}
        self._validated_tags: Dict[Tuple[str, int], bool] = {}
        self._swa_needs_cur_kv_cache: Optional[bool] = None
        self._cur_table_cache: Dict[int, torch.Tensor] = {}
        self._indexer_arange: Optional[torch.Tensor] = None
        self._indexer_pos_view: Optional[torch.Tensor] = None
        self._req_indexer_pos: Dict[Tuple[int, int], torch.Tensor] = {}
        self._cp_scatter_meta: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._cp_ragged_attn_meta: Dict[Tuple[int, int], Tuple[Any, ...]] = {}
        self._cp_idx_groups_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._cp_swa_fold_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._sub_pools: Dict[Tuple[int, str, Tuple[int, ...]], _LayerPool] = {}
    def _expected_swa_tail_blocks(self, seq: int) -> int:
        if self._sliding_window <= 0 or seq <= 0:
            return 2
        win_blks = (self._sliding_window - 1 + seq - 1) // seq
        return max(2, win_blks + 1)
    def _swa_required_col_lo(self, end_b: int, n_cols: int, seq: int) -> int:
        tail_blocks = self._expected_swa_tail_blocks(seq)
        if self.cp_plan is not None and self._sliding_window > 0:
            win_start = max(0, int(end_b) - self._sliding_window)
            return min(max(0, n_cols - 1), win_start // seq)
        if self._active_prefill_plan is not None:
            return max(0, n_cols - tail_blocks)
        if (self._host_start is not None and (int(end_b) - self._host_start) > tail_blocks * seq):
            return max(0, n_cols - tail_blocks)
        read_start_b = max(0, int(end_b) - self.q_len - max(self._sliding_window - 1, 0))
        return min(max(0, n_cols - 1), read_start_b // seq)
    @property
    def ends(self) -> torch.Tensor:
        buf = self._ends_buf
        if buf is None:
            if self._active_prefill_plan is not None:
                buf = torch.tensor(self._active_prefill_plan.req_totals, dtype=torch.long, device=self.device)
            else:
                buf = self.write_starts_t + self.q_len
            self._ends_buf = buf
        return buf
    def validate_tag_once(self, layer_id: int, tag: str, pool: _LayerPool) -> bool:
        'Validate active block-table IDs for ``(tag, n_blocks)`` ONCE per step.'
        if self.graph_mode:
            return False
        key = (tag, int(pool.n_blocks))
        if key in self._validated_tags and self._validated_tags[key]:
            return False
        entry = self.attention_inputs[tag] if tag in self.attention_inputs else None
        cpu_tbl = entry.kv_cache_kernel_block_id if entry is not None else None
        if (torch.is_tensor(cpu_tbl) and cpu_tbl.dim() == 2 and cpu_tbl.numel() > 0 and not cpu_tbl.is_cuda
            and int(cpu_tbl.shape[0]) >= self.batch
            and (self._active_prefill_plan is not None or self._host_start is not None)
            ):
            ends_host = (self._active_prefill_plan.req_totals if self._active_prefill_plan is not None
                else (int(self._host_start) + self.q_len,))
            for b, end_b in enumerate(ends_host):
                if end_b <= 0:
                    continue
                n_cols = min(int(cpu_tbl.shape[1]), (int(end_b) - 1) // pool.seq + 1)
                if n_cols <= 0:
                    continue
                row = cpu_tbl[b, :n_cols]
                if tag == SWA_KV_TAG:
                    req_lo = self._swa_required_col_lo(int(end_b), n_cols, pool.seq)
                    if req_lo > 0:
                        prefix_row = row[:req_lo]
                        bad_prefix = (prefix_row != -1) & ((prefix_row < 0) | (prefix_row >= pool.n_blocks))
                        if bool(bad_prefix.any()):
                            bad = int(prefix_row[bad_prefix][0].item())
                            raise _paged_error("HY4_PAGED_BLOCK_ID",
                                f"tag={tag} layer {layer_id}: block id {bad} outside pool "
                                f"[0, {pool.n_blocks}) — freed/unaligned block table?",)
                    tail_row = row[req_lo:]
                    if tail_row.numel() > 0 and (int(tail_row.min().item()) < 0
                        or int(tail_row.max().item()) >= pool.n_blocks):
                        bad = int(tail_row[(tail_row < 0) | (tail_row >= pool.n_blocks)][0].item())
                        raise _paged_error("HY4_PAGED_BLOCK_ID",
                            f"tag={tag} layer {layer_id}: block id {bad} outside pool "
                            f"[0, {pool.n_blocks}) — freed/unaligned block table?",)
                elif (int(row.min().item()) < 0 or int(row.max().item()) >= pool.n_blocks):
                    bad = int(row[(row < 0) | (row >= pool.n_blocks)][0].item())
                    raise _paged_error("HY4_PAGED_BLOCK_ID",
                        f"tag={tag} layer {layer_id}: block id {bad} outside pool "
                        f"[0, {pool.n_blocks}) — freed/unaligned block table?",)
            self._validated_tags[key] = True
            return False
        return True
    def mark_tag_validated(self, tag: str, n_blocks: int) -> None:
        self._validated_tags[(tag, int(n_blocks))] = True
    def _capture_k_max(self) -> int:
        'Graph-mode read-width bound: capture-safe (host-only, no device'
        width = 0
        for entry in self.attention_inputs.values():
            table = entry.kv_cache_kernel_block_id_device
            if table is None or (torch.is_tensor(table) and table.numel() == 0):
                table = entry.kv_cache_kernel_block_id
            if torch.is_tensor(table) and table.dim() == 2:
                width = max(width, int(table.shape[1]))
        try:
            getter = self.kv_cache.get_layer_cache_groups
        except AttributeError:
            getter = None
        if not callable(getter):
            raise _paged_error("HY4_PAGED_KV_CACHE", f"kv_cache {type(self.kv_cache).__name__} does not implement "
                "get_layer_cache_groups — the paged path requires the engine "
                "LayeredKVCache (warmup-only PyWrappedModel has none)",)
        seq = 0
        for group in getter(0):
            seq = max(seq, int(group.seq_size_per_block or 0))
        if width <= 0 or seq <= 0:
            raise _paged_error("HY4_PAGED_BLOCK_TABLE", "graph mode requires a 2-D block table and a positive "
                f"seq_size_per_block to derive the capture read width; got " f"width={width}, seq={seq}",)
        return width * seq
    def _layer_groups(self, layer_id: int) -> Dict[str, Any]:
        try:
            getter = self.kv_cache.get_layer_cache_groups
        except AttributeError:
            getter = None
        if not callable(getter):
            raise _paged_error("HY4_PAGED_KV_CACHE", f"kv_cache {type(self.kv_cache).__name__} does not implement "
                "get_layer_cache_groups — the paged path requires the engine "
                "LayeredKVCache (warmup-only PyWrappedModel has none)",)
        by_tag: Dict[str, Any] = {}
        for group in getter(layer_id):
            tag = str(group.tag)
            if tag in by_tag:
                raise _paged_error("HY4_PAGED_POOL", f"layer {layer_id} has duplicate cache tag {tag!r}",)
            by_tag[tag] = group
        expected = _layer_tags(self.args, layer_id)
        if set(expected) != set(by_tag):
            raise _paged_error("HY4_PAGED_POOL",
                f"layer {layer_id} requires exactly the cache tags {list(expected)}; "
                f"available tags={sorted(by_tag)}",)
        return by_tag
    def _tag_table(self, tag: str) -> torch.Tensor:
        "The batch's block-table rows [B, width] (device table preferred —"
        cached = self._tag_tables[tag] if tag in self._tag_tables else None
        if cached is not None:
            return cached
        if tag not in self.attention_inputs:
            raise _paged_error("HY4_PAGED_ATTENTION_INPUTS",
                f"attention input tag {tag!r} is missing; available tags="
                f"{sorted(str(t) for t in self.attention_inputs)}",)
        entry = self.attention_inputs[tag]
        table = entry.kv_cache_kernel_block_id_device
        if table is None or (torch.is_tensor(table) and table.numel() == 0):
            table = entry.kv_cache_kernel_block_id
        if not torch.is_tensor(table) or table.dim() != 2:
            raise _paged_error("HY4_PAGED_BLOCK_TABLE", f"tag={tag} kv_cache_kernel_block_id(_device) must be a 2-D "
                f"[batch, blocks] table, got {table!r}",)
        if table.shape[0] < self.batch:
            raise _paged_error("HY4_PAGED_BLOCK_TABLE",
                f"tag={tag} block table batch {table.shape[0]} does not cover the " f"forward batch {self.batch}",)
        sliced = table[: self.batch]
        if sliced.device != self.device:
            sliced = sliced.to(self.device)
        if sliced.dtype != torch.int32 or not sliced.is_contiguous():
            sliced = sliced.to(dtype=torch.int32).contiguous()
        self._tag_tables[tag] = sliced
        return sliced
    def _pool(self, layer_id: int, tag: str) -> _LayerPool:
        key = (layer_id, tag)
        if key not in self._pools:
            group = self._layer_groups(layer_id)[tag]
            pool = _LayerPool(tag, group, self._tag_table(tag), _entry_elems(self.args, tag, group.kv_cache_base),)
            need_block = (self.K_max - 1) // pool.seq
            if need_block >= pool.width:
                raise _paged_error("HY4_PAGED_BLOCK_TABLE",
                    f"tag={tag} layer {layer_id}: slot {self.K_max - 1} needs block "
                    f"{need_block} but the table has only {pool.width} columns",)
            self._pools[key] = pool
        return self._pools[key]
    def swa_needs_cur_kv(self, layer_id: int) -> bool:
        'True during eager prefill when ``swa_kv`` has evicted prefix blocks'
        if self._swa_needs_cur_kv_cache is not None:
            return self._swa_needs_cur_kv_cache
        if self.graph_mode or bool(self.args.is_indexed(layer_id)) or self.q_len <= 1:
            self._swa_needs_cur_kv_cache = False
            return False
        pool = self._pool(layer_id, SWA_KV_TAG)
        entry = self.attention_inputs[SWA_KV_TAG] if SWA_KV_TAG in self.attention_inputs else None
        cpu_tbl = entry.kv_cache_kernel_block_id if entry is not None else None
        win_m1 = max(self._sliding_window - 1, 0)
        needs = False
        if (torch.is_tensor(cpu_tbl) and cpu_tbl.dim() == 2 and cpu_tbl.numel() > 0 and not cpu_tbl.is_cuda
            and int(cpu_tbl.shape[0]) >= self.batch
            and (self._active_prefill_plan is not None or self._host_start is not None)
            ):
            if self._active_prefill_plan is not None:
                for b in range(self._active_prefill_plan.B_req):
                    _, length_b, prefix_b, _ = self._active_prefill_plan.req_ranges[b]
                    end_b = int(self._active_prefill_plan.req_totals[b])
                    if length_b <= 0 or end_b <= 0:
                        continue
                    read_start_b = max(0, int(prefix_b) - win_m1)
                    col_lo = read_start_b // pool.seq
                    n_cols = min(int(cpu_tbl.shape[1]), (end_b - 1) // pool.seq + 1)
                    if n_cols > col_lo and bool((cpu_tbl[b, col_lo:n_cols] < 0).any()):
                        needs = True
                        break
            else:
                end_b = int(self._host_start) + self.q_len
                if end_b > 0:
                    read_start_b = max(0, int(self._host_start) - win_m1)
                    col_lo = read_start_b // pool.seq
                    n_cols = min(int(cpu_tbl.shape[1]), (end_b - 1) // pool.seq + 1)
                    if n_cols > col_lo and bool((cpu_tbl[0, col_lo:n_cols] < 0).any()):
                        needs = True
        elif self._active_prefill_plan is not None:
            for b in range(self._active_prefill_plan.B_req):
                _, length_b, prefix_b, _ = self._active_prefill_plan.req_ranges[b]
                end_b = int(self._active_prefill_plan.req_totals[b])
                if length_b <= 0 or end_b <= 0:
                    continue
                col_lo = max(0, int(prefix_b) - win_m1) // pool.seq
                n_cols = min(pool.width, (end_b - 1) // pool.seq + 1)
                if n_cols > col_lo and bool((pool.table[b, col_lo:n_cols] < 0).any()):
                    needs = True
                    break
        else:
            col_lo = (self.read_starts // pool.seq).clamp(0, pool.width - 1)
            col_hi = ((self.ends - 1).clamp_min(0) // pool.seq).clamp(0, pool.width - 1)
            cols = torch.arange(pool.width, device=self.device).unsqueeze(0)
            in_win = (cols >= col_lo.unsqueeze(1)) & (cols <= col_hi.unsqueeze(1))
            needs = bool(((pool.table < 0) & in_win).any())
        self._swa_needs_cur_kv_cache = needs
        return needs
    def prepare_swa_cur_kv(self, layer_id: int, kv_cur: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        'Build contiguous ``(eff_kv [B, eff_w, entry], eff_ends [B])`` combining'
        has_prefix = (self._host_start > 0 if self._host_start is not None else bool((self.write_starts_t > 0).any()))
        if not has_prefix:
            return kv_cur.contiguous(), self.ends
        pool = self._pool(layer_id, SWA_KV_TAG)
        starts_pre = self.read_starts
        pre_lens = (self.write_starts_t - starts_pre).clamp_min(0)
        w_pre_max = int(pre_lens.max().item())
        cur_len = int(kv_cur.shape[1])
        if w_pre_max == 0:
            return kv_cur.contiguous(), self.ends - self.write_starts_t
        validate = self.validate_tag_once(layer_id, SWA_KV_TAG, pool)
        pre_kv = pool.read(starts_pre, self.write_starts_t, w_pre_max, validate=validate)
        if validate:
            self.mark_tag_validated(SWA_KV_TAG, pool.n_blocks)
        if self.batch == 1 or bool((pre_lens == w_pre_max).all()):
            eff_kv = torch.cat([pre_kv, kv_cur], dim=1)
        else:
            eff_kv = kv_cur.new_zeros((self.batch, w_pre_max + cur_len, kv_cur.shape[-1]))
            for b in range(self.batch):
                p_b = int(pre_lens[b].item())
                if p_b > 0:
                    eff_kv[b, :p_b] = pre_kv[b, :p_b]
                eff_kv[b, p_b : p_b + cur_len] = kv_cur[b]
        return eff_kv, pre_lens + cur_len
    def cur_kv_pool_meta(self, eff_kv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """View ``eff_kv [B, eff_w, entry]`` as a zero-copy 1-block-per-batch FlashMLA pool."""
        B, eff_w, entry = (int(x) for x in eff_kv.shape)
        tbl = self._cur_table_cache[B] if B in self._cur_table_cache else None
        if tbl is None:
            tbl = torch.arange(B, dtype=torch.int32, device=self.device).unsqueeze(1)
            self._cur_table_cache[B] = tbl
        kv_3d = eff_kv.contiguous().view(B * eff_w, 1, entry)
        return kv_3d, tbl, eff_w, B
    def write_only(self, layer_id, k_latent, k_rope, *, allow_null: bool = False) -> None:
        "Write [B, S, latent+rope] rows into the layer's KV pool without"
        if k_latent.dim() != 3 or k_latent.shape[0] != self.batch:
            raise _paged_error("HY4_PAGED_BATCH", f"PagedHy4Cache serves a uniform batch per forward: cache batch is "
                f"{self.batch}, module rows are {tuple(k_latent.shape)}",)
        indexed = bool(self.args.is_indexed(layer_id))
        tag = HY_KV_TAG if indexed else SWA_KV_TAG
        pool = self._pool(layer_id, tag)
        want_dtype = (torch.bfloat16 if (pool.is_fp8 or pool.is_nvfp4) else pool.dtype)
        if k_latent.dtype != want_dtype or k_rope.dtype != want_dtype:
            raise _paged_error("HY4_PAGED_POOL_DTYPE",
                f"tag={tag} layer {layer_id}: module dtype {k_latent.dtype} != expected "
                f"dtype {want_dtype} for pool {pool.dtype}",)
        validate = self.validate_tag_once(layer_id, tag, pool)
        pool.write_pair(self.write_starts_t, k_latent, k_rope, validate=validate, allow_null=allow_null,)
        if validate:
            self.mark_tag_validated(tag, pool.n_blocks)
    def read_full(self, layer_id):
        """Read the layer's full/windowed KV region (right-padded to K_max/W_max)."""
        indexed = bool(self.args.is_indexed(layer_id))
        tag = HY_KV_TAG if indexed else SWA_KV_TAG
        pool = self._pool(layer_id, tag)
        validate = self.validate_tag_once(layer_id, tag, pool)
        if indexed:
            full = pool.read(self._zero_starts, self.ends, self.K_max, validate=validate,)
        else:
            window = int(self.args.sliding_window)
            if window <= 0:
                raise _paged_error("HY4_PAGED_POOL", f"tag={SWA_KV_TAG} layer {layer_id}: sliding_window is "
                    f"{window}; the windowed read requires a positive window",)
            full = pool.read(self.read_starts, self.ends, self.W_max, validate=validate,)
        if validate:
            self.mark_tag_validated(tag, pool.n_blocks)
        latent = full[..., : self.args.kv_lora_rank]
        rope = full[..., self.args.kv_lora_rank :]
        return latent, rope
    def read_indices(self, layer_id, indices: torch.Tensor) -> torch.Tensor:
        'Gather ONLY the recalled KV rows ``[B, M, latent+rope]`` directly'
        pool = self._pool(layer_id, HY_KV_TAG)
        idx_2d = indices.reshape(self.batch, -1)
        validate = self.validate_tag_once(layer_id, HY_KV_TAG, pool)
        out = pool.read_indices(idx_2d, self.ends, validate=validate)
        if validate:
            self.mark_tag_validated(HY_KV_TAG, pool.n_blocks)
        return out
    def kv_pool_meta(self, layer_id):
        'Return ``(pool, kv_3d, stride_slots)`` for zero-copy direct-paged'
        indexed = bool(self.args.is_indexed(layer_id))
        tag = HY_KV_TAG if indexed else SWA_KV_TAG
        pool = self._pool(layer_id, tag)
        stride_slots = pool.row // pool.entry
        kv_3d = pool.flat.view(pool.n_blocks * stride_slots, 1, pool.entry)
        return pool, kv_3d, stride_slots
    def indexer_pool_meta(self, layer_id):
        """Return ``_LayerPool`` for direct-paged ``indexer_kv`` reads/writes."""
        return self._pool(layer_id, INDEXER_KV_TAG)
    def _pool_req(self, layer_id: int, tag: str, req_b: int) -> _LayerPool:
        key = (layer_id, tag, int(req_b))
        pool = self._req_pools[key] if key in self._req_pools else None
        if pool is None:
            group = self._layer_groups(layer_id)[tag]
            table_b = self._tag_table(tag)[req_b : req_b + 1]
            pool = _LayerPool(tag, group, table_b, _entry_elems(self.args, tag, group.kv_cache_base))
            self._req_pools[key] = pool
        return pool
    def indexer_pool_req_meta(self, layer_id: int, req_b: int) -> _LayerPool:
        return self._pool_req(layer_id, INDEXER_KV_TAG, req_b)

    def _get_cp_scatter_meta(
        self, cp_plan: CpPrefillPlan
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._cp_scatter_meta is None:
            from rtp_llm.models_py.modules.hy4flash import paged_kernels

            total_s = sum(int(r[1]) for r in cp_plan.req_ranges)
            self._cp_scatter_meta = paged_kernels.build_cp_scatter_ragged_meta(
                cp_plan.req_ranges, total_s, self.device
            )
        return self._cp_scatter_meta

    def get_cp_ragged_attn_meta(self, total_s: int, ratio: int = 4):
        """Build and cache step-wide ``(tok_req_id, tok_q_pos, tok_q_grp, tok_is_real, all_real)``."""
        key = (int(total_s), int(ratio))
        cached = self._cp_ragged_attn_meta[key] if key in self._cp_ragged_attn_meta else None
        if cached is None:
            from rtp_llm.models_py.modules.hy4flash import paged_kernels

            segs_flat = [
                (int(sg.s0), int(sg.real_q), int(sg.req_idx), int(sg.q_start))
                for segs in self.cp_plan.req_segs
                for sg in segs
                if int(sg.real_q) > 0
            ]
            cached = paged_kernels.build_cp_ragged_attn_meta(
                segs_flat, int(total_s), self.device, ratio=int(ratio)
            )
            self._cp_ragged_attn_meta[key] = cached
        return cached

    def get_cp_swa_fold_meta(
        self, total_s: int, ratio: int = 4, fold_g: int = 4
    ) -> Dict[str, Any]:
        """Step-hoisted Head128 SWA folding plan across all 30 sliding layers."""
        s_tot = int(total_s)
        g = int(fold_g)
        if g not in (2, 4):
            return {"mode": "none"}
        key = (s_tot, g)
        cached = self._cp_swa_fold_meta[key] if key in self._cp_swa_fold_meta else None
        if cached is not None:
            return cached
        min_fold = max(32, 16 * g)
        segs_flat = [
            (int(sg.s0), int(sg.real_q), int(sg.req_idx), int(sg.q_start))
            for segs in self.cp_plan.req_segs
            for sg in segs
            if int(sg.real_q) > 0
        ]
        t_real = sum(rq for _, rq, _, _ in segs_flat)
        all_real = t_real == s_tot
        if (
            all_real
            and s_tot >= min_fold
            and (s_tot % g) == 0
            and all((s0 % g) == 0 and (rq % g) == 0 for s0, rq, _, _ in segs_flat)
        ):
            res: Dict[str, Any] = {"mode": "zero_copy", "fold_g": g}
            self._cp_swa_fold_meta[key] = res
            return res

        fold_segs = []
        tail_segs = []
        n_fold = 0
        for s0, rq, req_b, qs in segs_flat:
            rq_f = (rq // g) * g
            if rq_f > 0:
                fold_segs.append((s0, rq_f, req_b, qs))
                n_fold += rq_f
            rq_t = rq - rq_f
            if rq_t > 0:
                tail_segs.append((s0 + rq_f, rq_t, req_b, qs + rq_f))
        if n_fold < min_fold or n_fold * 2 < max(t_real, 1):
            res = {"mode": "none"}
            self._cp_swa_fold_meta[key] = res
            return res

        tok_req_id, tok_q_pos, _, _, _ = self.get_cp_ragged_attn_meta(
            s_tot, ratio=ratio
        )
        fold_idx = torch.cat(
            [
                torch.arange(s0, s0 + rq_f, dtype=torch.long, device=self.device)
                for s0, rq_f, _, _ in fold_segs
            ]
        )
        fold_req = tok_req_id.index_select(0, fold_idx)
        fold_qpos = tok_q_pos.index_select(0, fold_idx)
        if tail_segs:
            tail_idx = torch.cat(
                [
                    torch.arange(t0, t0 + rq_t, dtype=torch.long, device=self.device)
                    for t0, rq_t, _, _ in tail_segs
                ]
            )
            tail_req = tok_req_id.index_select(0, tail_idx)
            tail_qpos = tok_q_pos.index_select(0, tail_idx)
        else:
            tail_idx = None
            tail_req = None
            tail_qpos = None
        res = {
            "mode": "split",
            "fold_g": g,
            "fold_idx": fold_idx,
            "fold_req": fold_req,
            "fold_qpos": fold_qpos,
            "n_fold": n_fold,
            "tail_idx": tail_idx,
            "tail_req": tail_req,
            "tail_qpos": tail_qpos,
            "n_tail": int(tail_idx.numel()) if tail_idx is not None else 0,
        }
        self._cp_swa_fold_meta[key] = res
        return res

    def indexer_pool_sub_meta(
        self, layer_id: int, req_ids_tuple: Tuple[int, ...], req_ids_t: torch.Tensor
    ) -> _LayerPool:
        """Return a cached ``_LayerPool`` whose block table slices ``req_ids_t``."""
        key = (int(layer_id), INDEXER_KV_TAG, req_ids_tuple)
        pool = self._sub_pools[key] if key in self._sub_pools else None
        if pool is None:
            group = self._layer_groups(layer_id)[INDEXER_KV_TAG]
            sub_tbl = self._tag_table(INDEXER_KV_TAG).index_select(0, req_ids_t)
            pool = _LayerPool(
                INDEXER_KV_TAG,
                group,
                sub_tbl,
                _entry_elems(self.args, INDEXER_KV_TAG, group.kv_cache_base),
            )
            self._sub_pools[key] = pool
        return pool

    def get_cp_indexer_groups(self, total_s: int, ratio: int = 4) -> Dict[str, Any]:
        """Build step-cached ragged group execution metadata for compressed indexer."""
        key = (int(total_s), int(ratio))
        cached = (
            self._cp_idx_groups_meta[key] if key in self._cp_idx_groups_meta else None
        )
        if cached is not None:
            return cached
        from rtp_llm.models_py.modules.hy4flash import paged_kernels

        tok_req_id, tok_q_pos, tok_q_grp, tok_is_real, all_real = (
            self.get_cp_ragged_attn_meta(total_s, ratio=ratio)
        )
        cp_plan = self.cp_plan
        active = []
        req_local_len = {}
        for b, segs in enumerate(cp_plan.req_segs):
            rq_b = sum(int(sg.real_q) for sg in segs)
            if rq_b > 0:
                active.append(b)
                req_local_len[b] = rq_b

        if not active:
            res = {"empty": True, "all_real": all_real, "tok_is_real": tok_is_real}
            self._cp_idx_groups_meta[key] = res
            return res

        if (
            len(active) == cp_plan.B_req
            and all_real
            and len(set(req_local_len.values())) == 1
        ):
            s_u = req_local_len[active[0]]
            is_seq = True
            for b in range(cp_plan.B_req):
                cur = b * s_u
                for sg in cp_plan.req_segs[b]:
                    if int(sg.s0) != cur or int(sg.s1) != cur + int(sg.real_q):
                        is_seq = False
                        break
                    cur = int(sg.s1)
                if not is_seq or cur != (b + 1) * s_u:
                    is_seq = False
                    break
            if is_seq:
                res = {
                    "empty": False,
                    "uniform": True,
                    "b_g": cp_plan.B_req,
                    "s_g": s_u,
                    "q_pos": tok_q_pos.view(cp_plan.B_req, s_u),
                    "q_grp": tok_q_grp.view(cp_plan.B_req, s_u),
                    "k_max": int(self.K_max),
                    "all_real": True,
                    "tok_is_real": None,
                }
                self._cp_idx_groups_meta[key] = res
                return res

        sorted_reqs = sorted(active, key=lambda b: req_local_len[b])
        buckets = []
        cur_grp = []
        cur_sum = 0
        for b in sorted_reqs:
            sb = req_local_len[b]
            if cur_grp and (len(cur_grp) + 1) * sb > 1.5 * (cur_sum + sb):
                buckets.append(cur_grp)
                cur_grp = [b]
                cur_sum = sb
            else:
                cur_grp.append(b)
                cur_sum += sb
        if cur_grp:
            buckets.append(cur_grp)

        groups = []
        all_full = list(range(cp_plan.B_req))
        for grp in buckets:
            b_g = len(grp)
            s_max_g = max(req_local_len[b] for b in grp)
            seg_rows = []
            for g_row, b in enumerate(grp):
                row_off = 0
                for sg in cp_plan.req_segs[b]:
                    rq = int(sg.real_q)
                    if rq > 0:
                        seg_rows.append(
                            (int(sg.s0), rq, g_row, row_off, int(sg.q_start))
                        )
                        row_off += rq
            src_idx_1d, q_pos_g, q_grp_g, scatter_dst_1d = (
                paged_kernels.build_cp_ragged_group_gather_meta(
                    seg_rows, b_g, s_max_g, self.device, ratio=ratio
                )
            )
            is_full_identity = grp == all_full
            if is_full_identity:
                req_ids_t = None
                kv_lens_g = self.ends
                ws_g = self.write_starts_t
            else:
                req_ids_t = torch.tensor(grp, dtype=torch.long, device=self.device)
                kv_lens_g = self.ends.index_select(0, req_ids_t)
                ws_g = self.write_starts_t.index_select(0, req_ids_t)
            k_max_g = max(int(cp_plan.req_totals[b]) for b in grp)
            groups.append(
                {
                    "req_ids_tuple": tuple(grp),
                    "req_ids_t": req_ids_t,
                    "is_full_identity": is_full_identity,
                    "b_g": b_g,
                    "s_max_g": s_max_g,
                    "src_idx_1d": src_idx_1d,
                    "q_pos_g": q_pos_g,
                    "q_grp_g": q_grp_g,
                    "scatter_dst_1d": scatter_dst_1d,
                    "kv_lens_g": kv_lens_g,
                    "ws_g": ws_g,
                    "k_max_g": k_max_g,
                }
            )
        res = {
            "empty": False,
            "uniform": False,
            "groups": groups,
            "all_real": all_real,
            "tok_is_real": tok_is_real,
        }
        self._cp_idx_groups_meta[key] = res
        return res

    def req_indexer_position_ids(self, req_b: int, req_total_kv: int) -> torch.Tensor:
        key = (int(req_b), int(req_total_kv))
        view = self._req_indexer_pos[key] if key in self._req_indexer_pos else None
        if view is None:
            _ = self.indexer_position_ids
            view = self._indexer_arange[:req_total_kv].view(1, req_total_kv)
            self._req_indexer_pos[key] = view
        return view

    def _scatter_cp_packed(
        self,
        layer_id: int,
        full_packed: torch.Tensor,
        has_indexer: bool,
        *,
        src_idx: Optional[torch.Tensor] = None,
        return_swa_req_kv: bool = False,
    ) -> Optional[list]:
        """Scatter CP-gathered rows into KV (+ optional indexer) pools."""
        from rtp_llm.models_py.modules.hy4flash import paged_kernels

        cp_plan = self.cp_plan
        tag = HY_KV_TAG if bool(self.args.is_indexed(layer_id)) else SWA_KV_TAG
        allow_null_kv = tag == SWA_KV_TAG
        kv_l = int(self.args.kv_lora_rank)
        kv_r = int(self.args.qk_rope)
        kv_elems = kv_l + kv_r
        pool_kv_0 = self._pool(layer_id, tag)
        if pool_kv_0.is_nvfp4 and full_packed.dtype == torch.bfloat16:
            full_kv_cols = 216
        elif pool_kv_0.is_nvfp4:
            full_kv_cols = HY_KV_ENTRY_BYTES_NVFP4
        elif pool_kv_0.is_fp8 and full_packed.dtype == torch.bfloat16:
            full_kv_cols = 328
        elif pool_kv_0.is_fp8:
            full_kv_cols = HY_KV_ENTRY_BYTES_FP8
        else:
            full_kv_cols = kv_elems
        pool_idx_0_peek = self._pool(layer_id, INDEXER_KV_TAG) if has_indexer else None
        idx_d = int(pool_idx_0_peek.entry) if pool_idx_0_peek is not None else 0
        want_swa_reqs = bool(return_swa_req_kv and tag == SWA_KV_TAG)
        full_mat = None

        def _unpack_kv_slice(pool, mat: torch.Tensor) -> torch.Tensor:
            if pool.is_nvfp4:
                return paged_kernels.unpack_mla_kv_nvfp4(
                    mat[:, :full_kv_cols].contiguous().view(torch.uint8)
                )
            if pool.is_fp8:
                return paged_kernels.unpack_mla_kv_fp8(mat[:, :full_kv_cols])
            return mat[:, :kv_elems]

        def _build_swa_reqs():
            nonlocal full_mat
            if not want_swa_reqs:
                return None
            if full_mat is None:
                full_mat = (
                    full_packed.index_select(0, src_idx)
                    if src_idx is not None
                    else full_packed
                )
            win_m1 = max(self._sliding_window - 1, 0)
            req_kvs = [None] * cp_plan.B_req
            for req_b, (off, length, prefix_b, _) in enumerate(cp_plan.req_ranges):
                if length <= 0:
                    continue
                seg_cur = _unpack_kv_slice(pool_kv_0, full_mat[off : off + length])
                win_floor = (
                    max(0, int(prefix_b) + int(length) - self._sliding_window)
                    if self._sliding_window > 0
                    else 0
                )
                start_eff = (
                    max(win_floor, max(0, int(prefix_b) - win_m1))
                    if prefix_b > 0
                    else 0
                )
                if prefix_b > 0 and start_eff < int(prefix_b):
                    lat_p, rope_p = self.read_req_kv(
                        layer_id, req_b, start_eff, int(prefix_b)
                    )
                    pre_kv = torch.cat([lat_p[0], rope_p[0]], dim=-1)
                    req_kv_eff = torch.cat([pre_kv, seg_cur], dim=0).contiguous()
                else:
                    start_eff = int(prefix_b)
                    req_kv_eff = seg_cur.contiguous()
                req_kvs[req_b] = (req_kv_eff, start_eff)
            return req_kvs

        def _check_cp_write_flags(
            flag_t: torch.Tensor, flag_tag: str, pool_blocks: int, *, mark: bool
        ) -> None:
            if bool(flag_t.any()):
                raise _paged_error(
                    "HY4_PAGED_BLOCK_ID",
                    f"tag={flag_tag} layer {layer_id}: out-of-range block id in CP write",
                )
            if mark:
                self.mark_tag_validated(flag_tag, pool_blocks)

        if cp_plan.B_req == 1:
            pool_kv = pool_kv_0
            need_kv_val = self.validate_tag_once(layer_id, tag, pool_kv)
            pool_idx = self._pool(layer_id, INDEXER_KV_TAG) if has_indexer else None
            need_idx_val = (
                self.validate_tag_once(layer_id, INDEXER_KV_TAG, pool_idx)
                if pool_idx is not None
                else False
            )
            kv_flags = pool_kv._flags() if need_kv_val else None
            idx_flags = (
                pool_idx._flags() if (need_idx_val and pool_idx is not None) else None
            )
            ok = paged_kernels.paged_write_packed_cp(
                full_packed,
                self.write_starts_t[:1],
                pool_kv.table,
                pool_kv.flat,
                pool_kv.seq,
                pool_kv.row,
                pool_kv.width,
                pool_kv.n_blocks,
                kv_l,
                kv_r,
                idx_table=pool_idx.table if pool_idx is not None else None,
                idx_pool_flat=pool_idx.flat if pool_idx is not None else None,
                idx_seq=pool_idx.seq if pool_idx is not None else 1,
                idx_row=pool_idx.row if pool_idx is not None else 1,
                idx_width=pool_idx.width if pool_idx is not None else 1,
                idx_n_blocks=pool_idx.n_blocks if pool_idx is not None else 0,
                idx_d=idx_d,
                src_idx=src_idx,
                kv_flags=kv_flags,
                idx_flags=idx_flags,
                allow_null_kv=allow_null_kv,
                kv_entry=pool_kv.entry,
            )
            if ok:
                if need_kv_val:
                    _check_cp_write_flags(kv_flags, tag, pool_kv.n_blocks, mark=True)
                if need_idx_val and pool_idx is not None:
                    _check_cp_write_flags(
                        idx_flags, INDEXER_KV_TAG, pool_idx.n_blocks, mark=True
                    )
                return _build_swa_reqs()
            full_mat = (
                full_packed.index_select(0, src_idx)
                if src_idx is not None
                else full_packed
            )
            kv_rows = _unpack_kv_slice(pool_kv, full_mat)
            pool_kv.write_pair(
                self.write_starts_t[:1],
                kv_rows[:, :kv_l].contiguous().unsqueeze(0),
                kv_rows[:, kv_l:kv_elems].contiguous().unsqueeze(0),
                validate=need_kv_val,
                allow_null=allow_null_kv,
            )
            if need_kv_val:
                self.mark_tag_validated(tag, pool_kv.n_blocks)
            if pool_idx is not None:
                pool_idx.write_pair(
                    self.write_starts_t[:1],
                    full_mat[:, full_kv_cols:].contiguous().unsqueeze(0),
                    None,
                    validate=need_idx_val,
                )
                if need_idx_val:
                    self.mark_tag_validated(INDEXER_KV_TAG, pool_idx.n_blocks)
            return _build_swa_reqs()

        need_kv_val = self.validate_tag_once(layer_id, tag, pool_kv_0)
        pool_idx_0 = self._pool(layer_id, INDEXER_KV_TAG) if has_indexer else None
        need_idx_val = (
            self.validate_tag_once(layer_id, INDEXER_KV_TAG, pool_idx_0)
            if pool_idx_0 is not None
            else False
        )
        req_id_t, slot_t = self._get_cp_scatter_meta(cp_plan)
        kv_flags_0 = pool_kv_0._flags() if need_kv_val else None
        idx_flags_0 = (
            pool_idx_0._flags() if (need_idx_val and pool_idx_0 is not None) else None
        )
        if paged_kernels.paged_write_packed_cp_ragged(
            full_packed,
            req_id_t,
            slot_t,
            pool_kv_0.table,
            pool_kv_0.flat,
            pool_kv_0.seq,
            pool_kv_0.row,
            pool_kv_0.width,
            pool_kv_0.n_blocks,
            kv_l,
            kv_r,
            idx_table=pool_idx_0.table if pool_idx_0 is not None else None,
            idx_pool_flat=pool_idx_0.flat if pool_idx_0 is not None else None,
            idx_seq=pool_idx_0.seq if pool_idx_0 is not None else 1,
            idx_row=pool_idx_0.row if pool_idx_0 is not None else 1,
            idx_width=pool_idx_0.width if pool_idx_0 is not None else 1,
            idx_n_blocks=pool_idx_0.n_blocks if pool_idx_0 is not None else 0,
            idx_d=idx_d,
            src_idx=src_idx,
            kv_flags=kv_flags_0,
            idx_flags=idx_flags_0,
            allow_null_kv=allow_null_kv,
            kv_entry=pool_kv_0.entry,
        ):
            if need_kv_val:
                _check_cp_write_flags(kv_flags_0, tag, pool_kv_0.n_blocks, mark=True)
            if need_idx_val and pool_idx_0 is not None:
                _check_cp_write_flags(
                    idx_flags_0, INDEXER_KV_TAG, pool_idx_0.n_blocks, mark=True
                )
            return _build_swa_reqs()
        full_mat = None
        for req_b, (off, length, prefix_b, _) in enumerate(cp_plan.req_ranges):
            if length <= 0:
                continue
            start_t = self.write_starts_t[req_b : req_b + 1]
            pool_kv_b = self._pool_req(layer_id, tag, req_b)
            pool_idx_b = (
                self._pool_req(layer_id, INDEXER_KV_TAG, req_b)
                if has_indexer
                else None
            )
            seg_src = full_packed if src_idx is not None else full_packed[off : off + length]
            seg_src_idx = src_idx[off : off + length] if src_idx is not None else None
            kv_flags_b = pool_kv_b._flags() if need_kv_val else None
            idx_flags_b = (
                pool_idx_b._flags() if (need_idx_val and pool_idx_b is not None) else None
            )
            ok = paged_kernels.paged_write_packed_cp(
                seg_src,
                start_t,
                pool_kv_b.table,
                pool_kv_b.flat,
                pool_kv_b.seq,
                pool_kv_b.row,
                pool_kv_b.width,
                pool_kv_b.n_blocks,
                kv_l,
                kv_r,
                idx_table=pool_idx_b.table if pool_idx_b is not None else None,
                idx_pool_flat=pool_idx_b.flat if pool_idx_b is not None else None,
                idx_seq=pool_idx_b.seq if pool_idx_b is not None else 1,
                idx_row=pool_idx_b.row if pool_idx_b is not None else 1,
                idx_width=pool_idx_b.width if pool_idx_b is not None else 1,
                idx_n_blocks=pool_idx_b.n_blocks if pool_idx_b is not None else 0,
                idx_d=idx_d,
                src_idx=seg_src_idx,
                kv_flags=kv_flags_b,
                idx_flags=idx_flags_b,
                allow_null_kv=allow_null_kv,
                kv_entry=pool_kv_b.entry,
            )
            if ok:
                if need_kv_val:
                    _check_cp_write_flags(kv_flags_b, tag, pool_kv_b.n_blocks, mark=False)
                if need_idx_val and pool_idx_b is not None:
                    _check_cp_write_flags(
                        idx_flags_b, INDEXER_KV_TAG, pool_idx_b.n_blocks, mark=False
                    )
                continue
            if full_mat is None:
                full_mat = (
                    full_packed.index_select(0, src_idx)
                    if src_idx is not None
                    else full_packed
                )
            seg_packed = full_mat[off : off + length]
            kv_rows = _unpack_kv_slice(pool_kv_b, seg_packed)
            pool_kv_b.write_pair(
                start_t,
                kv_rows[:, :kv_l].contiguous().unsqueeze(0),
                kv_rows[:, kv_l:kv_elems].contiguous().unsqueeze(0),
                validate=need_kv_val,
                allow_null=allow_null_kv,
            )
            if pool_idx_b is not None:
                pool_idx_b.write_pair(
                    start_t,
                    seg_packed[:, full_kv_cols:].contiguous().unsqueeze(0),
                    None,
                    validate=need_idx_val,
                )
        if need_kv_val:
            self.mark_tag_validated(tag, pool_kv_0.n_blocks)
        if need_idx_val and pool_idx_0 is not None:
            self.mark_tag_validated(INDEXER_KV_TAG, pool_idx_0.n_blocks)
        return _build_swa_reqs()

    def write_cp_full_kv_packed(
        self,
        layer_id: int,
        packed_local: torch.Tensor,
        *,
        has_indexer: bool = False,
        return_swa_req_kv: bool = False,
    ) -> Optional[list]:
        """AllGather already-packed rows across Group.TP and scatter into pools."""
        cp_plan = self.cp_plan
        if cp_plan is None:
            raise _paged_error(
                "HY4_PAGED_CP", "write_cp_full_kv_packed without cp_plan"
            )
        if cp_plan.cp_ctx is None:
            return self._scatter_cp_packed(
                layer_id,
                packed_local[0],
                has_indexer=has_indexer,
                return_swa_req_kv=return_swa_req_kv,
            )
        gathered, unpad_idx = hy4_cp_all_gather_raw(packed_local[0], cp_plan.cp_ctx)
        return self._scatter_cp_packed(
            layer_id,
            gathered,
            has_indexer=has_indexer,
            src_idx=unpad_idx,
            return_swa_req_kv=return_swa_req_kv,
        )

    def write_cp_full_kv(
        self,
        layer_id: int,
        k_latent_local: torch.Tensor,
        k_rope_local: torch.Tensor,
        token_keys_local: Optional[torch.Tensor] = None,
        *,
        return_swa_req_kv: bool = False,
    ) -> Optional[list]:
        """AllGather + unpad [latent, k_rope (, token_keys)] and write pages."""
        cp_plan = self.cp_plan
        if cp_plan is None:
            raise _paged_error("HY4_PAGED_CP", "write_cp_full_kv without cp_plan")
        tag = HY_KV_TAG if bool(self.args.is_indexed(layer_id)) else SWA_KV_TAG
        pool_kv = self._pool(layer_id, tag)
        pool_idx = (
            self._pool(layer_id, INDEXER_KV_TAG)
            if token_keys_local is not None
            else None
        )
        fp8_idx = bool(pool_idx is not None and pool_idx.is_fp8)
        nvfp4_idx = bool(pool_idx is not None and pool_idx.is_nvfp4)
        from rtp_llm.models_py.modules.hy4flash import paged_kernels

        tok_part = None
        if token_keys_local is not None:
            if nvfp4_idx:
                tok_part = paged_kernels.pack_indexer_kv_nvfp4(token_keys_local[0]).view(torch.bfloat16)
            elif fp8_idx:
                tok_part = paged_kernels.pack_indexer_kv_fp8(token_keys_local[0]).view(torch.bfloat16)
            else:
                tok_part = token_keys_local[0]
        if pool_kv.is_nvfp4:
            lat_part = paged_kernels.pack_mla_kv_nvfp4(k_latent_local[0], k_rope_local[0]).view(torch.bfloat16)
            packed_local = lat_part if tok_part is None else torch.cat([lat_part, tok_part], dim=-1)
        elif pool_kv.is_fp8:
            packed_local = paged_kernels.pack_mla_kv_cp_bf16(
                k_latent_local[0],
                k_rope_local[0],
                token_keys_local[0] if token_keys_local is not None else None,
                fp8_idx=fp8_idx,
            )
        else:
            parts = [k_latent_local[0], k_rope_local[0]]
            if tok_part is not None:
                parts.append(tok_part)
            packed_local = torch.cat(parts, dim=-1)
        full = (
            packed_local
            if cp_plan.cp_ctx is None
            else hy4_cp_all_gather_full(packed_local, cp_plan.cp_ctx)
        )
        return self._scatter_cp_packed(
            layer_id,
            full,
            has_indexer=(token_keys_local is not None),
            return_swa_req_kv=return_swa_req_kv,
        )
    def read_req_kv(self, layer_id: int, req_b: int, start: int, end: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tag = HY_KV_TAG if bool(self.args.is_indexed(layer_id)) else SWA_KV_TAG
        pool_b = self._pool_req(layer_id, tag, req_b)
        start_t = torch.tensor([int(start)], dtype=torch.long, device=self.device)
        end_t = torch.tensor([int(end)], dtype=torch.long, device=self.device)
        full = pool_b.read(start_t, end_t, int(end - start), validate=not self.graph_mode)
        return full[..., : self.args.kv_lora_rank], full[..., self.args.kv_lora_rank :]
    def read_req_indexer(self, layer_id: int, req_b: int, start: int, end: int) -> torch.Tensor:
        pool_b = self._pool_req(layer_id, INDEXER_KV_TAG, req_b)
        start_t = torch.tensor([int(start)], dtype=torch.long, device=self.device)
        end_t = torch.tensor([int(end)], dtype=torch.long, device=self.device)
        return pool_b.read(start_t, end_t, int(end - start), validate=not self.graph_mode)
    def write_indexer_only(self, layer_id, token_keys) -> None:
        """Write ``[B, S, 128]`` indexer keys without full-history read."""
        if token_keys.dim() != 3 or token_keys.shape[0] != self.batch:
            raise _paged_error("HY4_PAGED_BATCH", f"PagedHy4Cache serves a uniform batch per forward: cache batch is "
                f"{self.batch}, module rows are {tuple(token_keys.shape)}",)
        pool = self._pool(layer_id, INDEXER_KV_TAG)
        want_dtype = (torch.bfloat16 if (pool.is_fp8 or pool.is_nvfp4) else pool.dtype)
        if token_keys.dtype not in (want_dtype, pool.dtype):
            raise _paged_error("HY4_PAGED_POOL_DTYPE", f"tag={INDEXER_KV_TAG} layer {layer_id}: module dtype "
                f"{token_keys.dtype} != pool dtype {pool.dtype}",)
        validate = self.validate_tag_once(layer_id, INDEXER_KV_TAG, pool)
        if (pool.is_fp8 or pool.is_nvfp4) and token_keys.dtype == torch.uint8:
            pool.write(self.write_starts_t, token_keys, validate=validate)
        else:
            pool.write_pair(self.write_starts_t, token_keys, None, validate=validate)
        if validate:
            self.mark_tag_validated(INDEXER_KV_TAG, pool.n_blocks)
    def update(self, layer_id, k_latent, k_rope):
        "Write [B, S, latent+rope] rows; return the layer's read region"
        self.write_only(layer_id, k_latent, k_rope)
        return self.read_full(layer_id)
    def update_indexer(self, layer_id, token_keys):
        'Write [B, S, 128] keys; return the FULL history read (right-'
        self.write_indexer_only(layer_id, token_keys)
        pool = self._pool(layer_id, INDEXER_KV_TAG)
        validate = self.validate_tag_once(layer_id, INDEXER_KV_TAG, pool)
        out = pool.read(self._zero_starts, self.ends, self.K_max, validate=validate)
        if validate:
            self.mark_tag_validated(INDEXER_KV_TAG, pool.n_blocks)
        return out
    @property
    def _zero_starts(self) -> torch.Tensor:
        if self._zero_starts_cache is None:
            self._zero_starts_cache = torch.zeros_like(self.write_starts_t)
        return self._zero_starts_cache
    @property
    def read_starts(self) -> torch.Tensor:
        if self._read_starts_cache is None:
            self._read_starts_cache = torch.clamp(self.write_starts_t - max(self._sliding_window - 1, 0), min=0)
        return self._read_starts_cache
    def kv_len(self, layer_id) -> int:
        "B=1/eager compatibility view: the step's max end (host int). The"
        return int(self.K_max)
    def kv_lens(self, layer_id) -> torch.Tensor:
        "Per-request KV lengths (device [B]) in the layer's READ frame:"
        if bool(self.args.is_indexed(layer_id)):
            return self.ends
        if self._sliding_lens is None:
            self._sliding_lens = self.ends - self.read_starts
        return self._sliding_lens
    sequential_indexer_positions: bool = True
    def is_sequential_indexer_pos(self, pos: Optional[torch.Tensor]) -> bool:
        """True iff ``pos`` is this cache's sequential 0..K_max-1 arange view."""
        return pos is None or (self._indexer_pos_view is not None and pos is self._indexer_pos_view)
    @property
    def indexer_position_ids(self) -> torch.Tensor:
        "Position history for the indexer's group phases ([B, K_max])."
        if (self._indexer_arange is None or int(self._indexer_arange.numel()) < self.K_max):
            shared = (
                _SHARED_INDEXER_ARANGE[self.device]
                if self.device in _SHARED_INDEXER_ARANGE
                else None
            )
            if shared is not None and int(shared.numel()) >= self.K_max:
                self._indexer_arange = shared
            else:
                from rtp_llm.models_py.modules.hy4flash import paged_kernels
                ar = paged_kernels.arange_i64_triton(self.K_max, self.device)
                if not (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
                    _SHARED_INDEXER_ARANGE[self.device] = ar
                self._indexer_arange = ar
            self._indexer_pos_view = None
        if self._indexer_pos_view is None or tuple(self._indexer_pos_view.shape) != (self.batch, self.K_max,):
            self._indexer_pos_view = self._indexer_arange[: self.K_max].expand(self.batch, -1)
        return self._indexer_pos_view
def _attention_by_tag(inputs: Any) -> Dict[str, Any]:
    value = inputs.attention_inputs
    try:
        items = value.items()
    except AttributeError:
        items = None
    if items is not None:
        result = {str(tag): entry for tag, entry in items}
        if result:
            return result
    raise _paged_error("HY4_PAGED_ATTENTION_INPUTS", "hy4flash requires the tagged attention-input mapping "
        f"(tags {_ALL_TAGS}); got {type(value).__name__}",)
def _engram_windows(inputs: Any) -> Optional[torch.Tensor]:
    windows = inputs.engram_token_windows
    if windows is None or (torch.is_tensor(windows) and windows.numel() == 0):
        return None
    if not torch.is_tensor(windows) or windows.dim() != 2:
        raise _paged_error("HY4_PAGED_ENGRAM_WINDOW",
            f"engram_token_windows must be 2-D [tokens, 4]; got {windows!r}",)
    return windows
def _windows_ngram(args, windows: torch.Tensor, row_offset: int, count: int):
    'Engine window rows -> (ngram [1, count, max_ngram], mask [1, count]).'
    width = int(windows.shape[-1])
    if width < int(args.engram_max_ngram):
        raise _paged_error("HY4_PAGED_ENGRAM_WINDOW", f"engram_token_windows width {width} < engram_max_ngram "
            f"{args.engram_max_ngram}",)
    rows = windows[row_offset : row_offset + count]
    if rows.shape[0] != count:
        raise _paged_error("HY4_PAGED_ENGRAM_WINDOW",
            f"window rows [{row_offset}:{row_offset + count}] cover {rows.shape[0]} " f"of {count} expected tokens",)
    raw = rows[:, : int(args.engram_max_ngram)]
    ngram = torch.where(raw < 0, torch.full_like(raw, int(args.engram_pad_id)), raw).long()
    current = rows[:, 0]
    live = ((current >= 0) & (current != int(args.image_token_id)) & (current != int(args.video_token_id))
        & (current != int(args.engram_pad_id)))
    return ngram.unsqueeze(0), live.unsqueeze(0)
def _windows_ngram_batched(args, windows: torch.Tensor, batch: int, q_len: int):
    'Engine window rows -> (ngram [B, q_len, max_ngram], live [B, q_len]).'
    width = int(windows.shape[-1])
    if width < int(args.engram_max_ngram):
        raise _paged_error("HY4_PAGED_ENGRAM_WINDOW", f"engram_token_windows width {width} < engram_max_ngram "
            f"{args.engram_max_ngram}",)
    rows = windows[: batch * q_len]
    if rows.shape[0] != batch * q_len:
        raise _paged_error("HY4_PAGED_ENGRAM_WINDOW", f"window rows [0:{batch * q_len}] cover {rows.shape[0]} of "
            f"{batch * q_len} expected tokens (batch {batch} x q_len {q_len})",)
    raw = rows[:, : int(args.engram_max_ngram)].reshape(batch, q_len, -1)
    ngram = torch.where(raw < 0, torch.full_like(raw, int(args.engram_pad_id)), raw).long()
    current = rows[:, 0].reshape(batch, q_len)
    live = ((current >= 0) & (current != int(args.image_token_id)) & (current != int(args.video_token_id))
        & (current != int(args.engram_pad_id)))
    return ngram, live
def _prefill_ngram(args, ids: torch.Tensor):
    """Fresh prefill (no engine windows): build_ngram_tokens from input_ids."""
    ngram = build_ngram_tokens(ids, None, int(args.engram_pad_id), int(args.engram_max_ngram))
    live = ((ids != int(args.image_token_id)) & (ids != int(args.video_token_id)) & (ids != int(args.engram_pad_id)))
    return ngram, live
def _resolve_positions(combo: Optional[torch.Tensor], starts, q_len: int, device: torch.device,
    graph_starts: Optional[torch.Tensor] = None,) -> torch.Tensor:
    '-> int64 positions [3, B, q_len] (planes broadcast for text-only).'
    batch = int(starts.reshape(-1).shape[0]) if torch.is_tensor(starts) else len(starts)
    if combo is not None and torch.is_tensor(combo) and combo.numel() > 0:
        tensor = combo
        if tensor.dim() == 1:
            if tensor.numel() == 3 * batch * q_len:
                planes = (tensor.view(batch * q_len, 3).permute(1, 0).reshape(3, batch, q_len).long())
            elif tensor.numel() == batch * q_len:
                planes = tensor.view(batch, q_len).long().unsqueeze(0).expand(3, -1, -1)
            else:
                raise _paged_error("HY4_PAGED_POSITION_IDS",
                    f"1-D combo_position_ids has {tensor.numel()} entries, expected "
                    f"{batch * q_len} ([B*q]) or {3 * batch * q_len} (MROPE [B*q, 3])",)
        elif tensor.dim() == 2:
            if tuple(tensor.shape) != (batch, q_len):
                raise _paged_error("HY4_PAGED_POSITION_IDS",
                    f"2-D combo_position_ids {tuple(tensor.shape)} != ({batch}, {q_len})",)
            planes = tensor.long().unsqueeze(0).expand(3, -1, -1)
        elif tensor.dim() == 3:
            if tuple(tensor.shape) == (batch, q_len, 3):
                planes = tensor.permute(2, 0, 1).long()
            elif tensor.shape[0] == 3 and tuple(tensor.shape[1:]) == (batch, q_len):
                planes = tensor.long()
            else:
                raise _paged_error("HY4_PAGED_POSITION_IDS",
                    f"3-D combo_position_ids {tuple(tensor.shape)} matches neither " f"[3, B, q] nor [B, q, 3]",)
        else:
            raise _paged_error("HY4_PAGED_POSITION_IDS", f"combo_position_ids rank {tensor.dim()} not supported",)
        return planes.to(device)
    if torch.is_tensor(starts):
        starts_t = (starts.reshape(-1)[:batch].to(device=device, dtype=torch.long).view(batch, 1))
    elif graph_starts is not None:
        starts_t = (graph_starts[:batch].to(device=device, dtype=torch.long).view(batch, 1))
    else:
        starts_t = torch.tensor(starts, dtype=torch.long, device=device).view(batch, 1)
    offsets = torch.arange(q_len, dtype=torch.long, device=device).view(1, q_len)
    sequential = starts_t + offsets
    return sequential.unsqueeze(0).expand(3, -1, -1)
def _flat_input_ids(inputs: Any, expected: int, device: torch.device) -> torch.Tensor:
    ids = inputs.input_ids
    if not torch.is_tensor(ids):
        raise _paged_error("HY4_PAGED_INPUT_IDS", f"input_ids is not a tensor: {ids!r}")
    ids = ids.reshape(-1)
    if ids.numel() != expected:
        raise _paged_error("HY4_PAGED_INPUT_IDS", f"input_ids has {ids.numel()} tokens, expected {expected}",)
    if ids.device != device:
        ids = ids.to(device)
    return ids
def paged_forward(model, inputs) -> torch.Tensor:
    'Dispatch one engine forward onto the paged pools.'
    attention = _attention_by_tag(inputs)
    primary = next(iter(attention.values()))
    is_prefill = bool(primary.is_prefill)
    is_target_verify = bool(primary.is_target_verify)
    with torch.no_grad():
        if is_prefill and not is_target_verify:
            out = _forward_prefill(model, inputs, attention)
            return out.reshape(-1, out.shape[-1])
        return _forward_decode(model, inputs, attention, is_target_verify)
def _needs_stage_ep(args) -> bool:
    ep = int(args.ep_size or 1)
    dp = int(args.dp_size or 1)
    cp = bool(args.cp_enabled)
    return ep > 1 and (dp > 1 or cp)
def _run_idle_stage_ep(model, device: torch.device) -> torch.Tensor:
    """Participate in Group.STAGE MoE collectives with 0 local tokens."""
    args = model.hy4_args
    if _needs_stage_ep(args):
        with stage_ep_step(0, device, enabled=True, dp_capture_pad_tokens=int(model._dp_capture_pad_tokens),):
            empty_h = torch.zeros((0, args.dim), dtype=torch.bfloat16, device=device)
            for block in model.transformer.blocks:
                mlp = block.mlp
                if callable(mlp) and mlp.stage_ep:
                    _ = mlp(empty_h)
    return torch.zeros((0, args.dim), dtype=torch.bfloat16, device=device)
def select_primary_attention_inputs(inputs: Any) -> Optional[Any]:
    attn = inputs.attention_inputs
    try:
        values = attn.values()
    except AttributeError:
        return attn
    return next(iter(values), attn)


def hy4_cp_all_gather_raw(
    local_2d: torch.Tensor, cp_ctx
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """AllGather rank-local ``[chunk_len, H]`` across ``Group.TP`` without premature unpad copy."""
    from rtp_llm.models_py.distributed import collective_torch
    from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
    from rtp_llm.models_py.modules.dsv41.cp import _cp_gather_2d

    try:
        restore_pos = cp_ctx.gather_restore_positions
    except AttributeError:
        restore_pos = None
    if restore_pos is not None:
        return hy4_cp_all_gather_full(local_2d, cp_ctx), None
    if collective_torch._initialized:
        src = _cp_gather_2d(local_2d, cp_ctx)
        gathered = all_gather(src, group=Group.TP)
    else:
        src = local_2d if local_2d.is_contiguous() else local_2d.contiguous()
        gathered = torch.empty(
            (int(cp_ctx.cp_size) * int(src.shape[0]), int(src.shape[1])),
            dtype=src.dtype,
            device=src.device,
        )
        torch.distributed.all_gather_into_tensor(gathered, src)
    if cp_ctx.unpad_restore_is_prefix:
        return gathered[: cp_ctx.seq_len_full], None
    return gathered, cp_ctx.unpad_restore


def hy4_cp_all_gather_full(local_2d: torch.Tensor, cp_ctx) -> torch.Tensor:
    """Gather rank-local ``[chunk_len, H]`` across ``Group.TP`` and unpad."""
    from rtp_llm.models_py.distributed import collective_torch
    from rtp_llm.models_py.modules.dsv41.cp import (
        _cp_restore_gathered_full_2d,
        cp_all_gather_full,
    )

    if collective_torch._initialized:
        return cp_all_gather_full(local_2d, cp_ctx)
    src = local_2d if local_2d.is_contiguous() else local_2d.contiguous()
    gathered = torch.empty(
        (int(cp_ctx.cp_size) * int(src.shape[0]), int(src.shape[1])),
        dtype=src.dtype,
        device=src.device,
    )
    torch.distributed.all_gather_into_tensor(gathered, src)
    return _cp_restore_gathered_full_2d(gathered, cp_ctx)


def _run_transformer(
    model,
    attention,
    write_starts,
    q_len,
    batch,
    ids,
    positions,
    ngram,
    mask,
    *,
    packed_plan: Optional[PackedPrefillPlan] = None,
    cp_plan: Optional[CpPrefillPlan] = None,
    cp_local_is_real: Optional[torch.Tensor] = None,
    precomputed_ends: Optional[torch.Tensor] = None,
    precomputed_lookup_ids: Optional[torch.Tensor] = None,
    write_cache_store_impl: Optional[Any] = None,
):
    """One batched transformer forward over the step's [batch, q_len] rows."""
    graph_mode = bool(next(iter(attention.values())).is_cuda_graph)
    cache = PagedHy4Cache(
        model.hy4_args,
        model.kv_cache,
        attention,
        write_starts,
        q_len,
        positions.device,
        graph_mode=graph_mode,
        packed_plan=packed_plan,
        cp_plan=cp_plan,
        ends=precomputed_ends,
    )
    if precomputed_lookup_ids is not None:
        lookup_ids = precomputed_lookup_ids
    else:
        lookup_ids = ids.view(batch, q_len).long()
        vocab = int(model.transformer.embed.shape[0])
        lookup_ids = torch.where(
            (lookup_ids >= 0) & (lookup_ids < vocab),
            lookup_ids,
            torch.zeros_like(lookup_ids),
        )
    engram_plan = model.transformer.plan_and_launch_engram_pre_loop(
        positions.device,
        model.transformer.embed.dtype,
        int(model.hy4_args.dim),
        ngram,
        mask,
        batch * q_len,
    )
    try:
        hidden = model.transformer.embed_tokens(lookup_ids)
        hidden = _splice_image_rows(model, hidden, ids, write_starts, q_len)
        if cp_local_is_real is not None:
            hidden = hidden * cp_local_is_real.view(batch, q_len, 1).to(hidden.dtype)
        ep_kw = (
            {"fixed_pad_tokens": batch * q_len}
            if (
                cp_plan is not None
                and cp_plan.cp_ctx is not None
                and int(model.hy4_args.dp_size or 1) == 1
            )
            else {}
        )
        with stage_ep_step(
            batch * q_len,
            positions.device,
            enabled=_needs_stage_ep(model.hy4_args),
            dp_capture_pad_tokens=int(model._dp_capture_pad_tokens),
            **ep_kw,
        ):
            out = model.transformer.forward(
                hidden=hidden,
                position_ids=positions,
                cache=cache,
                ngram_tokens=ngram,
                engram_mask=mask,
                indexer_position_ids=cache.indexer_position_ids,
                write_cache_store_impl=write_cache_store_impl,
                preplanned_engram=engram_plan,
            )
    finally:
        model.transformer.cleanup_engram_prefetch(engram_plan)
    return out
def _graph_position_source_raw(primary, is_target_verify: bool) -> Tuple[Optional[torch.Tensor], bool]:
    """Return ``(raw_device_tensor, sub_one)`` without launching cast/sub ops."""
    if is_target_verify or bool(primary.is_prefill):
        source = primary.prefix_lengths_device
        if torch.is_tensor(source) and source.numel() > 0:
            return source, False
        return None, False
    plus_one = primary.sequence_lengths_plus_1_device
    if torch.is_tensor(plus_one) and plus_one.numel() > 0:
        return plus_one, True
    return None, False
def _graph_position_source(primary, is_target_verify: bool) -> Optional[torch.Tensor]:
    'Device-side per-request start slots for CUDA-graph mode.'
    raw, sub_one = _graph_position_source_raw(primary, is_target_verify)
    if raw is None:
        return None
    return (raw.to(torch.long) - 1) if sub_one else raw
def prepare_image_plan(inputs, device):
    "Read the engine's multimodal splice contract (dsv41"
    mm = inputs.multimodal_inputs
    if mm is None:
        return None
    features = mm.multimodal_features
    if not features:
        return None
    locs = mm.mm_features_locs
    if not torch.is_tensor(locs):
        raise _paged_error("HY4_PAGED_MM_LOCS", f"multimodal features present but mm_features_locs is {locs!r}",)
    if not locs.is_cuda:
        locs = locs.to(device=features[0].device, non_blocking=True)
    lengths = [int(feature.shape[0]) for feature in features]
    values = features[0] if len(features) == 1 else torch.cat(features, dim=0)
    if values.dim() != 2:
        raise _paged_error("HY4_PAGED_MM_FEATURES",
            f"multimodal feature rows must be [rows, C]; got {tuple(values.shape)}",)
    return (values, locs, lengths)
def _splice_image_rows(model, hidden, ids, write_start, q_len):
    'Replace placeholder-token embedding rows with the ViT features.'
    plan = model._image_plan
    if plan is None:
        return hidden
    if hidden.shape[0] != 1:
        raise _paged_error("HY4_PAGED_MM_BATCH", f"the image splice serves the B=1 prefill contract; got batch "
            f"{hidden.shape[0]} with a multimodal plan present",)
    values, locs, lengths = plan
    device = hidden.device
    rows = torch.full((q_len,), -1, dtype=torch.int64, device=device)
    offset = 0
    for loc, length in zip(locs.tolist(), lengths):
        if 0 <= loc < q_len and length > 0:
            visible = min(length, q_len - loc)
            rows[loc : loc + visible] = torch.arange(offset, offset + visible, device=device)
        offset += length
    selected = rows >= 0
    if bool(selected.any()):
        import logging as _logging
        _logging.debug("[HY4_MM_SPLICE] q_len=%d hidden=%s dev=%s values=%s dev=%s " "locs=%s lengths=%s selected=%d",
            q_len, tuple(hidden.shape), hidden.device, tuple(values.shape), values.device, locs.tolist(), lengths,
            int(selected.sum().item()),)
        picked = values[rows[selected].to(values.device)].to(hidden.dtype)
        if picked.shape[-1] != hidden.shape[-1]:
            raise _paged_error("HY4_PAGED_MM_DIM", f"multimodal feature dim {picked.shape[-1]} != model dim "
                f"{hidden.shape[-1]}",)
        hidden[0][selected] = picked.to(hidden.device)
    return hidden
def create_hy4_prefill_cache_store_writer(kv_cache: Optional[Any], attention: Mapping[str, Any],):
    """Build a per-layer prefill PD cache-store writer ``write_layer(layer_id)``."""
    if kv_cache is None:
        return None
    try:
        get_layer_cache_groups = kv_cache.get_layer_cache_groups
    except AttributeError:
        return None
    if not callable(get_layer_cache_groups):
        return None
    primary = next(iter(attention.values()), None)
    if (primary is None or not bool(primary.is_prefill) or bool(primary.is_target_verify)
        or bool(primary.is_cuda_graph)):
        return None
    from rtp_llm.models_py.modules.factory.attention.common import (create_write_cache_store_impl,)
    writers: Dict[str, Any] = {}
    for tag, attn_inputs in attention.items():
        if attn_inputs.cache_store_inputs is None:
            continue
        writer = create_write_cache_store_impl(attn_inputs, kv_cache)
        if writer is not None:
            writers[str(tag)] = writer
    if not writers:
        return None
    def write_layer(layer_id: int) -> None:
        for layer_kv in get_layer_cache_groups(layer_id):
            tag_key = str(layer_kv.tag)
            if tag_key in writers:
                writers[tag_key](layer_kv)
    return write_layer
def publish_prefill_cache_store(kv_cache: Optional[Any], attention: Mapping[str, Any], num_layers: int,) -> None:
    """Publish newly populated prefill KV blocks to the engine PD cache store."""
    write_layer = create_hy4_prefill_cache_store_writer(kv_cache, attention)
    if write_layer is None:
        return
    for layer_id in range(int(num_layers)):
        write_layer(layer_id)
def _forward_prefill_cp(
    model,
    inputs,
    attention,
    primary,
    prefix: torch.Tensor,
    lengths: torch.Tensor,
    *,
    write_cache_store_impl: Optional[Any] = None,
) -> torch.Tensor:
    """Context-Parallel prefill forward (``cp_size >= 2``, ``attn_tp == 1``)."""
    from rtp_llm.models_py.modules.dsv41.cp import build_cp_context_for_forward

    args = model.hy4_args
    device = model.transformer.embed.device
    cp_info = primary.context_parallel_info
    chunk_len = int(inputs.input_ids.numel())
    ids = _flat_input_ids(inputs, chunk_len, device)

    prefix_dev = primary.prefix_lengths_device
    if prefix_dev is None or (torch.is_tensor(prefix_dev) and prefix_dev.numel() == 0):
        prefix_dev = prefix
    cp_ctx = build_cp_context_for_forward(
        cp_info,
        int(args.cp_size),
        int(args.cp_rank),
        chunk_len,
        device,
        prefix_lengths=prefix_dev,
        prefix_lengths_host=prefix,
    )
    cp_plan = _build_cp_prefill_plan(cp_ctx, prefix)
    write_starts_req = prefix.reshape(-1)[: cp_plan.B_req].to(
        device=device, dtype=torch.long
    )

    combo = inputs.combo_position_ids
    if combo is not None and torch.is_tensor(combo) and combo.numel() > 0:
        positions = _resolve_positions(combo, [0], chunk_len, device)
    else:
        positions = (
            cp_ctx.global_positions.view(1, 1, chunk_len).long().expand(3, 1, chunk_len)
        )

    windows = _engram_windows(inputs)
    ngram = None
    mask = None
    if args.engram_layer_ids:
        if windows is not None:
            ngram, mask = _windows_ngram(args, windows, 0, chunk_len)
        else:
            for _, _, prefix_b, _ in cp_plan.req_ranges:
                if prefix_b > 0:
                    raise _paged_error(
                        "HY4_PAGED_ENGRAM_HISTORY_MISSING",
                        "chunked CP prefill on an engram model requires engram_token_windows",
                    )
            full_ids = hy4_cp_all_gather_full(
                ids.to(torch.int64).unsqueeze(1), cp_ctx
            ).squeeze(1)
            ng_parts = []
            for off, length, _, _ in cp_plan.req_ranges:
                if length > 0:
                    ng_b, _ = _prefill_ngram(args, full_ids[off : off + length].unsqueeze(0))
                    ng_parts.append(ng_b[0])
            full_ng = (
                torch.cat(ng_parts, dim=0)
                if ng_parts
                else full_ids.new_empty((0, int(args.engram_max_ngram)), dtype=torch.long)
            )
            gathered_ng = torch.full(
                (cp_ctx.cp_size * chunk_len, int(args.engram_max_ngram)),
                int(args.engram_pad_id),
                dtype=torch.long,
                device=device,
            )
            if full_ng.shape[0] > 0:
                gathered_ng.index_copy_(0, cp_ctx.unpad_restore, full_ng)
            local_ng = gathered_ng[
                cp_ctx.cp_rank * chunk_len : (cp_ctx.cp_rank + 1) * chunk_len
            ]
            live = (
                cp_ctx.local_is_real
                & (ids != int(args.image_token_id))
                & (ids != int(args.video_token_id))
                & (ids != int(args.engram_pad_id))
            )
            ngram = local_ng.unsqueeze(0)
            mask = live.unsqueeze(0)

    return _run_transformer(
        model,
        attention,
        write_starts_req,
        chunk_len,
        1,
        ids,
        positions,
        ngram,
        mask,
        cp_plan=cp_plan,
        cp_local_is_real=cp_ctx.local_is_real,
        write_cache_store_impl=write_cache_store_impl,
    )


def _forward_prefill(model, inputs, attention) -> torch.Tensor:
    """Eager prefill (B=1 and packed B>=1) with pool persistence."""
    args = model.hy4_args
    primary = next(iter(attention.values()))
    prefix = primary.prefix_lengths
    lengths = primary.input_lengths
    if not torch.is_tensor(prefix) or not torch.is_tensor(lengths):
        raise _paged_error("HY4_PAGED_ATTENTION_INPUTS",
            "prefill requires prefix_lengths and input_lengths on the attention inputs",)
    cp_info = primary.context_parallel_info
    cp_mask = cp_info.prefill_qkv_padding_mask if cp_info is not None else None
    write_cache_store_impl = create_hy4_prefill_cache_store_writer(model.kv_cache, attention)
    if (
        bool(args.cp_enabled)
        and int(args.cp_size) > 1
        and torch.is_tensor(cp_mask)
        and cp_mask.numel() > 0
    ):
        return _forward_prefill_cp(
            model,
            inputs,
            attention,
            primary,
            prefix,
            lengths,
            write_cache_store_impl=write_cache_store_impl,
        )
    if prefix.shape[0] == 0:
        return _run_idle_stage_ep(model, model.transformer.embed.device)
    if prefix.shape[0] != 1:
        packed_plan = _build_packed_prefill_plan(prefix, lengths)
        total_tokens = sum(length for _, length, _, _ in packed_plan.req_ranges)
        device = model.transformer.embed.device
        if total_tokens == 0:
            return _run_idle_stage_ep(model, device)
        write_starts_req = prefix.reshape(-1)[: packed_plan.B_req].to(device=device, dtype=torch.long)
        ids = _flat_input_ids(inputs, total_tokens, device)
        combo = inputs.combo_position_ids
        if combo is not None and torch.is_tensor(combo) and combo.numel() > 0:
            positions = _resolve_positions(combo, [0], total_tokens, device)
        else:
            pos_parts = [torch.arange(prefix_b, prefix_b + length, dtype=torch.long, device=device)
                for _, length, prefix_b, _ in packed_plan.req_ranges if length > 0]
            positions = (torch.cat(pos_parts, dim=0).view(1, 1, total_tokens).expand(3, 1, total_tokens))
        windows = _engram_windows(inputs)
        ngram = None
        mask = None
        if args.engram_layer_ids:
            if windows is not None:
                ngram, mask = _windows_ngram(args, windows, 0, total_tokens)
            else:
                for _, length, prefix_b, _ in packed_plan.req_ranges:
                    if length > 0 and prefix_b > 0:
                        raise _paged_error("HY4_PAGED_ENGRAM_HISTORY_MISSING",
                            "chunked prefill on an engram model requires engram_token_windows "
                            "(engine token history); refusing to guess n-gram predecessors",)
                ng_parts = []
                mask_parts = []
                for off, length, _, _ in packed_plan.req_ranges:
                    if length > 0:
                        ng_b, mask_b = _prefill_ngram(args, ids[off : off + length].view(1, length))
                        ng_parts.append(ng_b)
                        mask_parts.append(mask_b)
                ngram = torch.cat(ng_parts, dim=1)
                mask = torch.cat(mask_parts, dim=1)
        return _run_transformer(model, attention, write_starts_req, total_tokens, 1, ids, positions, ngram, mask,
            packed_plan=packed_plan, write_cache_store_impl=write_cache_store_impl,)
    write_start = int(prefix[0].item())
    token_count = int(lengths[0].item())
    device = model.transformer.embed.device
    if token_count == 0:
        return _run_idle_stage_ep(model, device)
    ids = _flat_input_ids(inputs, token_count, device)
    graph_source = None
    if bool(primary.is_cuda_graph):
        graph_source = _graph_position_source(primary, False)
    positions = _resolve_positions(inputs.combo_position_ids, [write_start], token_count, device,
        graph_starts=graph_source,)
    windows = _engram_windows(inputs)
    ngram = None
    mask = None
    if args.engram_layer_ids:
        if windows is not None:
            ngram, mask = _windows_ngram(args, windows, 0, token_count)
        elif write_start > 0:
            raise _paged_error("HY4_PAGED_ENGRAM_HISTORY_MISSING",
                "chunked prefill on an engram model requires engram_token_windows "
                "(engine token history); refusing to guess n-gram predecessors",)
        else:
            ngram, mask = _prefill_ngram(args, ids.view(1, token_count))
    return _run_transformer(model, attention, write_start, token_count, 1, ids, positions, ngram, mask,
        write_cache_store_impl=write_cache_store_impl,)
def _forward_decode(model, inputs, attention, is_target_verify: bool) -> torch.Tensor:
    'One batched decode/verify forward over the paged pools (packed'
    args = model.hy4_args
    primary = next(iter(attention.values()))
    if is_target_verify:
        starts_tensor = primary.prefix_lengths
        lengths = primary.input_lengths
        if not torch.is_tensor(starts_tensor) or not torch.is_tensor(lengths):
            raise _paged_error("HY4_PAGED_ATTENTION_INPUTS",
                "target verify requires prefix_lengths and input_lengths",)
        batch = int(starts_tensor.shape[0])
        if batch > 0:
            total_toks = int(inputs.input_ids.numel())
            if total_toks % batch != 0 or total_toks <= 0:
                raise _paged_error("HY4_PAGED_VERIFY_WIDTH",
                    f"target verify input_ids={total_toks} not divisible by batch={batch}",)
            q_len = total_toks // batch
        else:
            q_len = 0
    else:
        starts_tensor = primary.sequence_lengths
        if not torch.is_tensor(starts_tensor):
            raise _paged_error("HY4_PAGED_ATTENTION_INPUTS",
                "decode requires sequence_lengths on the attention inputs",)
        batch = int(starts_tensor.shape[0])
        q_len = 1
    device = model.transformer.embed.device
    if batch == 0:
        return _run_idle_stage_ep(model, device)
    raw_starts, sub_one = _graph_position_source_raw(primary, is_target_verify)
    if raw_starts is None:
        raw_starts = starts_tensor
        sub_one = False
    ids = _flat_input_ids(inputs, batch * q_len, device)
    windows = _engram_windows(inputs)
    if args.engram_layer_ids and windows is None:
        raise _paged_error("HY4_PAGED_ENGRAM_HISTORY_MISSING",
            "decode on an engram model requires engram_token_windows (engine token "
            "history); the engine produces them only for engram-declared models",)
    has_combo = (inputs.combo_position_ids is not None and torch.is_tensor(inputs.combo_position_ids)
        and inputs.combo_position_ids.numel() > 0)
    use_engram = bool(args.engram_layer_ids and windows is not None)
    precomputed_ends = None
    precomputed_lookup_ids = None
    ngram = None
    mask = None
    positions = None
    write_starts_t = None
    from rtp_llm.models_py.modules.hy4flash import paged_kernels
    if raw_starts.is_cuda and ids.is_cuda and (not use_engram or windows.is_cuda):
        if use_engram:
            width = int(windows.shape[-1])
            if width < int(args.engram_max_ngram):
                raise _paged_error("HY4_PAGED_ENGRAM_WINDOW",
                    f"engram_token_windows width {width} < engram_max_ngram " f"{args.engram_max_ngram}",)
            if int(windows.shape[0]) < batch * q_len:
                raise _paged_error("HY4_PAGED_ENGRAM_WINDOW",
                    f"window rows [0:{batch * q_len}] cover {int(windows.shape[0])} of "
                    f"{batch * q_len} expected tokens (batch {batch} x q_len {q_len})",)
        prep = paged_kernels.prepare_decode_step_meta(raw_starts, ids, batch, q_len,
            int(model.transformer.embed.shape[0]), sub_one=sub_one, compute_pos=not has_combo,
            combo_pos=inputs.combo_position_ids if has_combo else None, windows=windows if use_engram else None,
            max_ngram=int(args.engram_max_ngram) if use_engram else 0, engram_pad_id=int(args.engram_pad_id),
            image_token_id=int(args.image_token_id), video_token_id=int(args.video_token_id),)
        if prep is not None:
            (write_starts_t, precomputed_ends, positions, precomputed_lookup_ids, ngram, mask,) = prep
    if write_starts_t is None:
        write_starts_t = raw_starts.reshape(-1)[:batch].to(device=device, dtype=torch.long)
        if sub_one:
            write_starts_t = write_starts_t - 1
    if positions is None:
        positions = _resolve_positions(inputs.combo_position_ids, write_starts_t, q_len, device,)
    if use_engram and ngram is None:
        ngram, mask = _windows_ngram_batched(args, windows, batch, q_len)
    out = _run_transformer(model, attention, write_starts_t, q_len, batch, ids, positions, ngram, mask,
        precomputed_ends=precomputed_ends, precomputed_lookup_ids=precomputed_lookup_ids,)
    return out.reshape(batch * q_len, args.dim)
