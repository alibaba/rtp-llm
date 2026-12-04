"""ERNIE-5.5 eager paged-KV access.

Typed read/write access to the per-layer opaque pools declared by
``rtp_llm/models/ernie55/kv_cache.py`` through the framework ``KVCache`` API
(``get_layer_cache(layer, tag)`` / ``get_seq_size_per_block(tag)`` /
``get_kernel_seq_size_per_block(tag)`` / ``get_entries_per_block(tag)``) and
the per-tag block tables of ``PyModelInputs.attention_inputs``.

Slot math mirrors the dsv4 pool conventions:

  ================  ==========================  ==============================
  tag               block-table column           in-block entry
  ================  ==========================  ==============================
  hca_kv / d_kv /   ``pos // kernel_tpb``        ``(pos % kernel_tpb) // ratio``
  ernie_indexer_kv  (FULL pools)                 (``ratio = kernel_tpb / eb``)
  swa_kv            ``pos // tpb``               ``pos % eb`` (ring)
                    (``translate_local_to_global_slots``)
  hca_state         ``(pos // tpb) % max_blocks`` ``pos % eb`` (ring)
                    (``CompressorFP8._compute_state_slot_mapping``)
  ================  ==========================  ==============================

Block id ``<= 0`` is unallocated (block 0 is reserved by the framework
BlockPool; ring groups keep only their tail blocks) and fails loud; so do duplicate slots inside one write (GPU
index_put order is unspecified for duplicates) and pools whose per-block
stride cannot hold ``entries_per_block`` typed entries (e.g. FP8 pools, whose
kernel-exact containers are a follow-up).
"""

from typing import Any, Dict, List, Optional, Tuple

import torch

from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    build_block_tables_batched,
    primary_attention_inputs,
)

# Consumer-side copies of rtp_llm/models/ernie55/kv_cache.py tags (that module
# imports the compiled ops; keep both in sync — pinned by the paged tests).
HCA_KV_TAG = "hca_kv"
HCA_STATE_TAG = "hca_state"
SWA_KV_TAG = "swa_kv"
D_KV_TAG = "d_kv"
INDEXER_KV_TAG = "ernie_indexer_kv"

FULL_POOL_TAGS = (HCA_KV_TAG, D_KV_TAG, INDEXER_KV_TAG)
RING_POOL_TAGS = (SWA_KV_TAG, HCA_STATE_TAG)

UNALLOCATED_TAG = "ERNIE55_PAGED_SLOT_UNALLOCATED"
LAYOUT_TAG = "ERNIE55_PAGED_POOL_LAYOUT"
DUPLICATE_TAG = "ERNIE55_PAGED_DUPLICATE_SLOT"
INPUTS_TAG = "ERNIE55_PAGED_INPUTS"


_DTYPE_BYTES = {
    torch.bool: 1,
    torch.uint8: 1,
    torch.int8: 1,
    torch.float8_e4m3fn: 1,
    torch.float8_e5m2: 1,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int16: 2,
    torch.float32: 4,
    torch.int32: 4,
    torch.float64: 8,
    torch.int64: 8,
}


def _dtype_element_size(dtype: torch.dtype) -> int:
    if dtype in _DTYPE_BYTES:
        return _DTYPE_BYTES[dtype]
    return int(dtype.itemsize)


class ErniePagedPools:
    """Per-forward typed pool views + slot math for one batch.

    ``block_tables``: ``{tag: [B, max_blocks]}`` (request axis = batch order).
    ``kv_dtype``: element dtype of the KV pools (``hca_kv`` / ``swa_kv`` /
    ``d_kv`` / ``ernie_indexer_kv``) — the activation dtype (BF16 in
    production).  ``hca_state`` is always fp32.
    """

    def __init__(
        self,
        kv_cache: Any,
        block_tables: Dict[str, torch.Tensor],
        args: Any,
        kv_dtype: torch.dtype,
        *,
        is_s_padded: bool = False,
    ):
        if kv_cache is None:
            raise RuntimeError(f"{INPUTS_TAG}: paged forward requires a KVCache")
        self.kv_cache = kv_cache
        self.block_tables = {
            str(tag): bt.to(torch.long) for tag, bt in (block_tables or {}).items()
        }
        self.kv_dtype = kv_dtype
        self.is_s_padded = bool(is_s_padded)
        d_latent = int(args.d_kv_lora_rank) + int(args.d_qk_rope_head_dim)
        # D_KV layout is SELF-DESCRIBING from the cache pool: the fp8_kv spec
        # (and the fp8 test harness) carries the kernel-exact 656 B container
        # (512 e4m3 NoPE + 4 fp32 scales + 64 bf16 RoPE — mirrors
        # models/ernie55/kv_cache.py); kv_dtype keeps driving the H/indexer
        # tags so partial adoption (D-layer-only fp8) stays coherent.
        d_kv_spec = self._probe_kv_spec(
            kv_cache, args, D_KV_TAG, (kv_dtype, d_latent), (656, 416)
        )
        h_kv_spec = self._probe_kv_spec(
            kv_cache, args, SWA_KV_TAG, (kv_dtype, int(args.h_head_dim)), (288,)
        )
        idx_head_dim = int(args.index_head_dim)
        idx_kv_spec = self._probe_kv_spec(
            kv_cache,
            args,
            INDEXER_KV_TAG,
            (kv_dtype, idx_head_dim),
            (idx_head_dim + 4,),
        )
        self._spec: Dict[str, Tuple[torch.dtype, int]] = {
            HCA_KV_TAG: h_kv_spec,
            SWA_KV_TAG: h_kv_spec,
            HCA_STATE_TAG: (torch.float32, 2 * int(args.h_head_dim)),
            D_KV_TAG: d_kv_spec,
            INDEXER_KV_TAG: idx_kv_spec,
        }
        self._index_head_dim = idx_head_dim
        self._views: Dict[Tuple[int, str], torch.Tensor] = {}
        self._geom: Dict[str, Tuple[int, int]] = {}

    @staticmethod
    def _probe_kv_spec(
        kv_cache: Any,
        args: Any,
        tag: str,
        default_spec: Tuple[torch.dtype, int],
        packed_entries: Tuple[int, ...],
    ) -> Tuple[torch.dtype, int]:
        try:
            eb = int(kv_cache.get_entries_per_block(tag))
            for layer_id in range(int(args.n_layers)):
                try:
                    base = kv_cache.get_layer_cache(layer_id, tag).kv_cache_base
                except Exception:
                    continue
                if base is not None and base.dim() == 2 and eb > 0:
                    entry = (int(base.shape[1]) * int(base.element_size())) // eb
                    if entry in packed_entries:
                        return (torch.uint8, entry)
                    break
        except Exception:
            pass
        return default_spec

    # ------------------------------------------------------------------ geometry
    def geometry(self, tag: str) -> Tuple[int, int]:
        """``(tokens_per_block_of_block_table, entries_per_block)``."""
        if tag not in self._geom:
            if tag in FULL_POOL_TAGS:
                tpb = int(self.kv_cache.get_kernel_seq_size_per_block(tag))
            else:
                tpb = int(self.kv_cache.get_seq_size_per_block(tag))
            eb = int(self.kv_cache.get_entries_per_block(tag))
            if tpb <= 0 or eb <= 0:
                raise RuntimeError(
                    f"{LAYOUT_TAG}: tag={tag} tokens_per_block={tpb} entries={eb}"
                )
            if tag in FULL_POOL_TAGS and tpb % eb != 0:
                raise RuntimeError(
                    f"{LAYOUT_TAG}: tag={tag} kernel block {tpb} not a multiple "
                    f"of entries {eb}"
                )
            self._geom[tag] = (tpb, eb)
        return self._geom[tag]

    def view(self, layer_id: int, tag: str) -> torch.Tensor:
        """Typed ``[num_blocks, entries_per_block, width]`` view of the
        layer's pool (honours per-block stride padding)."""
        key = (int(layer_id), tag)
        if key in self._views:
            return self._views[key]
        dtype, width = self._spec[tag]
        _, eb = self.geometry(tag)
        base = self.kv_cache.get_layer_cache(int(layer_id), tag).kv_cache_base
        if base is None or base.dim() != 2 or base.numel() == 0:
            raise RuntimeError(
                f"{LAYOUT_TAG}: layer={layer_id} tag={tag} has no 2-D pool tensor"
            )
        if base.stride(1) != 1:
            raise RuntimeError(f"{LAYOUT_TAG}: tag={tag} pool rows not contiguous")
        elem = base.element_size()
        row_bytes = int(base.shape[1]) * elem
        row_stride_bytes = int(base.stride(0)) * elem
        entry_bytes = width * _dtype_element_size(dtype)
        if eb * entry_bytes > row_bytes:
            raise RuntimeError(
                f"{LAYOUT_TAG}: layer={layer_id} tag={tag} block stride {row_bytes} B "
                f"cannot hold {eb} x {width} {dtype} entries ({entry_bytes} B each); "
                "FP8 pools are not supported by the eager paged path"
            )
        itemsize = entry_bytes // width
        if row_stride_bytes % itemsize or row_bytes % itemsize:
            raise RuntimeError(f"{LAYOUT_TAG}: tag={tag} stride not {dtype}-aligned")
        typed = base.view(torch.uint8).view(dtype)
        out = typed.as_strided(
            (int(base.shape[0]), eb, width),
            (row_stride_bytes // itemsize, width, 1),
            typed.storage_offset(),
        )
        self._views[key] = out
        return out

    # --------------------------------------------------------------- slot math
    def slots(
        self, tag: str, req: int, pos: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(block_id, entry)`` per position (``pos`` long, any device)."""
        if tag not in self.block_tables:
            raise RuntimeError(f"{UNALLOCATED_TAG}: no block table for tag={tag}")
        bt = self.block_tables[tag]
        tpb, eb = self.geometry(tag)
        row = bt[req]
        mb = int(row.numel())
        pos = pos.to(device=row.device, dtype=torch.long)
        if tag in FULL_POOL_TAGS:
            col = pos // tpb
            entry = (pos % tpb) // (tpb // eb)
        elif tag == SWA_KV_TAG:
            col = pos // tpb
            entry = pos % eb
        elif tag == HCA_STATE_TAG:
            col = (pos // tpb) % max(mb, 1)
            entry = pos % eb
        else:
            raise RuntimeError(f"{LAYOUT_TAG}: unknown tag {tag}")
        if pos.numel() and bool((pos < 0).any()):
            raise RuntimeError(
                f"{UNALLOCATED_TAG}: tag={tag} req={req} negative position "
                f"(min pos={int(pos.min())})"
            )
        if pos.numel() and bool((col >= mb).any()):
            if self.is_s_padded and (mb == 0 or bool((row <= 0).all())):
                return torch.zeros_like(pos), entry
            raise RuntimeError(
                f"{UNALLOCATED_TAG}: tag={tag} req={req} position beyond block table "
                f"(max_blocks={mb}, max pos={int(pos.max())})"
            )
        block = row[col] if pos.numel() else torch.zeros_like(pos)
        if pos.numel():
            bad_mask = (block < 0) if self.is_s_padded else (block <= 0)
            if bool(bad_mask.any()):
                bad = pos[bad_mask]
                raise RuntimeError(
                    f"{UNALLOCATED_TAG}: tag={tag} req={req} positions "
                    f"{bad[:8].tolist()} map to unallocated blocks"
                )
        return block, entry

    def allocated(self, tag: str, req: int, pos: torch.Tensor) -> torch.Tensor:
        """Mask of positions whose block-table entry is allocated (> 0)."""
        if tag not in self.block_tables:
            raise RuntimeError(f"{UNALLOCATED_TAG}: no block table for tag={tag}")
        bt = self.block_tables[tag]
        tpb, _ = self.geometry(tag)
        row = bt[req]
        pos = pos.to(device=row.device, dtype=torch.long)
        col = pos // tpb
        if tag == HCA_STATE_TAG:
            col = col % max(int(row.numel()), 1)
        inside = col < row.numel()
        block = row[col.clamp(max=max(int(row.numel()) - 1, 0))]
        return inside & (block > 0)

    def _is_fp8_indexer_pool(self, tag: str, pool: torch.Tensor) -> bool:
        return (
            tag == INDEXER_KV_TAG
            and pool.dtype == torch.uint8
            and int(pool.shape[-1]) == self._index_head_dim + 4
        )

    @staticmethod
    def _indexer_fp8_sp_views(
        pool: torch.Tensor,
        eb: int,
        dim: int,
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        entry_bytes = int(pool.shape[-1])
        is_sp64 = eb >= 64 and (eb % 64) == 0 and entry_bytes == 132
        sp_eb = 64 if is_sp64 else eb
        num_sp = eb // sp_eb
        sp_stride = sp_eb * entry_bytes
        sp_view = pool.as_strided(
            (int(pool.shape[0]), num_sp, sp_stride),
            (int(pool.stride(0)), sp_stride, 1),
            pool.storage_offset(),
        )
        val_bytes = sp_view[:, :, : sp_eb * dim].reshape(
            int(pool.shape[0]), num_sp, sp_eb, dim
        )
        sf_bytes = sp_view[:, :, sp_eb * dim :].reshape(
            int(pool.shape[0]), num_sp, sp_eb, 4
        )
        return sp_eb, val_bytes, sf_bytes

    def read(
        self, layer_id: int, tag: str, req: int, pos: torch.Tensor
    ) -> torch.Tensor:
        block, entry = self.slots(tag, req, pos)
        pool = self.view(layer_id, tag)
        if self._is_fp8_indexer_pool(tag, pool):
            dim = self._index_head_dim
            if pos.numel() == 0:
                return torch.empty((0, dim), dtype=self.kv_dtype, device=pool.device)
            _, eb = self.geometry(tag)
            sp_eb, val_bytes, sf_bytes = self._indexer_fp8_sp_views(pool, eb, dim)
            sp_idx = entry // sp_eb
            sp_ent = entry % sp_eb
            if self.is_s_padded and bool((block == 0).any()):
                out = torch.zeros(
                    (int(pos.numel()), dim), dtype=self.kv_dtype, device=pool.device
                )
                valid = block > 0
                if bool(valid.any()):
                    bv, siv, sev = block[valid], sp_idx[valid], sp_ent[valid]
                    q_fp8 = (
                        val_bytes[bv, siv, sev].contiguous().view(torch.float8_e4m3fn)
                    )
                    sc = sf_bytes[bv, siv, sev].contiguous().view(torch.float32)
                    out[valid] = (q_fp8.float() * sc).to(self.kv_dtype)
                return out
            q_fp8 = (
                val_bytes[block, sp_idx, sp_ent].contiguous().view(torch.float8_e4m3fn)
            )
            sc = sf_bytes[block, sp_idx, sp_ent].contiguous().view(torch.float32)
            return (q_fp8.float() * sc).to(self.kv_dtype)
        if self.is_s_padded and pos.numel() > 0 and bool((block == 0).any()):
            out = torch.zeros(
                (int(pos.numel()), pool.shape[-1]),
                dtype=pool.dtype,
                device=pool.device,
            )
            valid = block > 0
            if bool(valid.any()):
                out[valid] = pool[block[valid], entry[valid]]
        else:
            out = pool[block, entry]
        if (
            tag in (HCA_KV_TAG, SWA_KV_TAG)
            and pool.dtype == torch.uint8
            and int(pool.shape[-1]) == 288
        ):
            from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (
                unpack_nvfp4_512,
            )

            return unpack_nvfp4_512(out)
        return out

    def write(
        self,
        layer_id: int,
        tag: str,
        req: int,
        pos: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        if pos.numel() == 0:
            return
        block, entry = self.slots(tag, req, pos)
        if self.is_s_padded:
            valid = block > 0
            if not bool(valid.any()):
                return
            block = block[valid]
            entry = entry[valid]
            values = values[valid]
        _, eb = self.geometry(tag)
        flat = block * eb + entry
        if int(torch.unique(flat).numel()) != int(flat.numel()):
            raise RuntimeError(
                f"{DUPLICATE_TAG}: tag={tag} req={req} write maps several positions "
                "to one slot (mask ring writes to the surviving positions)"
            )
        pool = self.view(layer_id, tag)
        if self._is_fp8_indexer_pool(tag, pool):
            dim = self._index_head_dim
            sp_eb, val_bytes, sf_bytes = self._indexer_fp8_sp_views(pool, eb, dim)
            sp_idx = entry // sp_eb
            sp_ent = entry % sp_eb
            xf = values.to(device=pool.device, dtype=torch.float32)
            absmax = xf.abs().amax(dim=-1, keepdim=True)
            sc = (absmax / 448.0).clamp_min(1e-12)
            q_fp8 = (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            val_bytes[block, sp_idx, sp_ent] = q_fp8.contiguous().view(torch.uint8)
            sf_bytes[block, sp_idx, sp_ent] = sc.float().contiguous().view(torch.uint8)
            return
        if (
            tag in (HCA_KV_TAG, SWA_KV_TAG)
            and pool.dtype == torch.uint8
            and int(pool.shape[-1]) == 288
            and values.dtype != torch.uint8
        ):
            from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (
                pack_nvfp4_512,
            )

            values = pack_nvfp4_512(values)
        pool[block, entry] = values.to(device=pool.device, dtype=pool.dtype)

    def ring_survivors(self, tag: str, pos: torch.Tensor, seq_end: int) -> torch.Tensor:
        """Positions of one write batch whose ring entry survives it: the last
        ``entries_per_block`` positions before each physical-block boundary
        (or the sequence end) — dsv4 ``_compute_state_slot_mapping`` mask.
        For ``swa_kv`` (prefix-reusable) these include every completed
        block's last ``W - 1`` rows, which a later prefix hit at that block
        boundary reads as its window tail."""
        tpb, eb = self.geometry(tag)
        block_end = (pos // tpb + 1) * tpb
        effective_end = torch.clamp(block_end, max=int(seq_end))
        return (pos + eb) >= effective_end

    @staticmethod
    def retained(tag: str, pos: torch.Tensor, seq_end: int, window: int, block: int):
        """Mask of a write batch's positions the ring pools must persist.

        The real cache manager keeps only tail blocks of the ring groups
        (``SWACacheManager``: ``active_tail_blocks``; ``swa_kv`` = 2 by the SWA
        default, ``hca_state`` = 1 with ``shared_chunk_state`` — "completed
        intervals use this forward's raw KV; only the tail needs persistent
        state", StreamCacheResource.cc).  Earlier blocks are NULL in the block
        table, so only what a later query can read is written:

        * ``swa_kv``: the last ``window - 1`` positions before ``seq_end``
          (the next query's window minus its own row);
        * ``hca_state``: the trailing partial compressor interval
          ``[block * floor(seq_end / block), seq_end)``.
        Both fit the ring (``entries_per_block >= 128``) without collisions.
        """
        if tag == SWA_KV_TAG:
            return pos >= int(seq_end) - (int(window) - 1)
        if tag == HCA_STATE_TAG:
            return pos >= (int(seq_end) // int(block)) * int(block)
        raise RuntimeError(f"{LAYOUT_TAG}: {tag} is not a ring pool")


# ------------------------------------------------------------------- inputs
def _host_long(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if t is None or t.numel() == 0:
        return None
    if t.device.type == "cpu":
        return t.detach().to(dtype=torch.long).reshape(-1)
    return t.detach().to(device="cpu", dtype=torch.long).reshape(-1)


def parse_prefill_inputs(attention_inputs: Any, kv_cache: Any, total_tokens: int):
    """Group-invariant prefill metadata: ``(reqs, positions_cpu)`` where
    ``reqs = [(start, new_len, prefix_len)]`` in batch order and
    ``positions_cpu`` is the flat ``[T]`` absolute position vector."""
    attn = primary_attention_inputs(attention_inputs, kv_cache)
    if attn is None:
        raise RuntimeError(f"{INPUTS_TAG}: PyModelInputs carries no attention inputs")
    if int(total_tokens) == 0:
        return [], torch.zeros(0, dtype=torch.long)
    input_lengths = _host_long(attn.input_lengths)
    if input_lengths is None:
        raise RuntimeError(f"{INPUTS_TAG}: prefill without input_lengths")
    B = int(input_lengths.numel())
    prefix = _host_long(attn.prefix_lengths)
    if prefix is None:
        prefix = torch.zeros(B, dtype=torch.long)
    if int(prefix.numel()) != B:
        raise RuntimeError(
            f"{INPUTS_TAG}: prefix_lengths {prefix.numel()} != batch {B}"
        )
    cu = torch.zeros(B + 1, dtype=torch.long)
    cu[1:] = torch.cumsum(input_lengths, 0)
    given_cu = _host_long(attn.cu_seqlens)
    if given_cu is not None and int(given_cu.numel()) >= B + 1:
        if not torch.equal(given_cu[: B + 1], cu):
            raise RuntimeError(
                f"{INPUTS_TAG}: cu_seqlens {given_cu[: B + 1].tolist()} disagree with "
                f"input_lengths {input_lengths.tolist()}"
            )
    if int(cu[-1]) != int(total_tokens):
        raise RuntimeError(
            f"{INPUTS_TAG}: input_lengths sum {int(cu[-1])} != tokens {total_tokens}"
        )
    reqs: List[Tuple[int, int, int]] = []
    pos_parts = []
    for b in range(B):
        start, L, P = int(cu[b]), int(input_lengths[b]), int(prefix[b])
        reqs.append((start, L, P))
        pos_parts.append(torch.arange(P, P + L, dtype=torch.long))
    positions = torch.cat(pos_parts) if pos_parts else torch.zeros(0, dtype=torch.long)
    combo = _host_long(attn.combo_position_ids)
    if combo is not None and not torch.equal(combo, positions):
        raise RuntimeError(
            f"{INPUTS_TAG}: combo_position_ids disagree with prefix+offset positions "
            "(non-linear position ids are not supported)"
        )
    return reqs, positions


def block_tables_for(kv_cache: Any, attention_inputs: Any) -> Dict[str, torch.Tensor]:
    tables = build_block_tables_batched(kv_cache, attention_inputs)
    return dict(tables or {})


def pool_geometry_for_tag(kv_cache: Any, tag: str) -> Tuple[int, int]:
    """Return ``(tokens_per_block_of_block_table, entries_per_block)`` for ``tag``."""
    if tag in FULL_POOL_TAGS:
        tpb = int(kv_cache.get_kernel_seq_size_per_block(tag))
    elif tag in RING_POOL_TAGS:
        tpb = int(kv_cache.get_seq_size_per_block(tag))
    else:
        raise RuntimeError(f"{LAYOUT_TAG}: unknown tag {tag}")
    eb = int(kv_cache.get_entries_per_block(tag))
    if tpb <= 0 or eb <= 0:
        raise RuntimeError(
            f"{LAYOUT_TAG}: tag={tag} tokens_per_block={tpb} entries={eb}"
        )
    if tag in FULL_POOL_TAGS and tpb % eb != 0:
        raise RuntimeError(
            f"{LAYOUT_TAG}: tag={tag} kernel block {tpb} not a multiple of entries {eb}"
        )
    return tpb, eb


def validate_cpu_block_tables(
    attention_inputs: Any,
    kv_cache: Any,
    req_bounds: List[Tuple[int, int, int]],
    *,
    is_s_padded: bool = False,
) -> None:
    """Host-only unallocated-block check when CPU block tables are present.

    Zero GPU ops and zero D2H syncs: inspects CPU ``kv_cache_kernel_block_id``
    (or ``kv_cache_block_id``) only when defined on host and ``not is_s_padded``.
    """
    if is_s_padded or not req_bounds:
        return
    from rtp_llm.models_py.modules.dsv4.kv_cache_utils import as_attention_inputs_by_tag

    by_tag = as_attention_inputs_by_tag(attention_inputs, kv_cache)
    for tag, tagged in by_tag.items():
        if tag not in FULL_POOL_TAGS and tag not in RING_POOL_TAGS:
            continue
        cpu_bt = tagged.kv_cache_kernel_block_id
        if cpu_bt is None or cpu_bt.is_cuda or cpu_bt.numel() == 0 or cpu_bt.dim() != 2:
            cpu_bt = tagged.kv_cache_block_id
        if cpu_bt is None or cpu_bt.is_cuda or cpu_bt.numel() == 0 or cpu_bt.dim() != 2:
            continue
        tpb, _ = pool_geometry_for_tag(kv_cache, tag)
        mb = int(cpu_bt.size(1))
        n_rows = int(cpu_bt.size(0))
        active_b: List[int] = []
        active_last_col: List[int] = []
        bad_found = False

        if tag in (D_KV_TAG, INDEXER_KV_TAG):
            for b, (_, length, start_pos) in enumerate(req_bounds):
                if length <= 0 or b >= n_rows:
                    continue
                last_col = (start_pos + length - 1) // tpb
                if last_col < 0 or last_col >= mb:
                    bad_found = True
                    break
                active_b.append(b)
                active_last_col.append(last_col)
            if not bad_found and active_b:
                max_col = max(active_last_col)
                min_col = min(active_last_col)
                if active_b == list(range(len(active_b))):
                    sub = cpu_bt[: len(active_b), : max_col + 1]
                else:
                    sub = cpu_bt[
                        torch.tensor(active_b, dtype=torch.long), : max_col + 1
                    ]
                if min_col == max_col:
                    bad_found = bool((sub <= 0).any())
                else:
                    col_ar = torch.arange(max_col + 1, dtype=torch.long).unsqueeze(0)
                    lim = torch.tensor(active_last_col, dtype=torch.long).unsqueeze(1)
                    bad_found = bool(((sub <= 0) & (col_ar <= lim)).any())
        elif tag == HCA_KV_TAG and tpb >= 128 and (tpb % 128) == 0:
            for b, (_, length, start_pos) in enumerate(req_bounds):
                if length <= 0 or b >= n_rows:
                    continue
                n_blk = (start_pos + length) // 128
                if n_blk <= 0:
                    continue
                last_col = ((n_blk - 1) * 128) // tpb
                if last_col < 0 or last_col >= mb:
                    bad_found = True
                    break
                active_b.append(b)
                active_last_col.append(last_col)
            if not bad_found and active_b:
                max_col = max(active_last_col)
                min_col = min(active_last_col)
                if active_b == list(range(len(active_b))):
                    sub = cpu_bt[: len(active_b), : max_col + 1]
                else:
                    sub = cpu_bt[
                        torch.tensor(active_b, dtype=torch.long), : max_col + 1
                    ]
                if min_col == max_col:
                    bad_found = bool((sub <= 0).any())
                else:
                    col_ar = torch.arange(max_col + 1, dtype=torch.long).unsqueeze(0)
                    lim = torch.tensor(active_last_col, dtype=torch.long).unsqueeze(1)
                    bad_found = bool(((sub <= 0) & (col_ar <= lim)).any())
        elif tag in (SWA_KV_TAG, HCA_STATE_TAG):
            chk_b: List[int] = []
            chk_c: List[int] = []
            for b, (_, length, start_pos) in enumerate(req_bounds):
                if length <= 0 or b >= n_rows:
                    continue
                seq_end = start_pos + length
                last_pos = seq_end - 1
                if tag == SWA_KV_TAG:
                    if start_pos > 0:
                        n_tail = min(start_pos, 127)
                        chk_b.append(b)
                        chk_c.append((start_pos - n_tail) // tpb)
                    ret_lo = max(start_pos, seq_end - 127)
                    chk_b.append(b)
                    chk_c.append(ret_lo // tpb)
                    chk_b.append(b)
                    chk_c.append(last_pos // tpb)
                else:
                    if start_pos % 128 != 0:
                        chk_b.append(b)
                        chk_c.append(((start_pos - 1) // tpb) % max(mb, 1))
                    if seq_end % 128 != 0:
                        chk_b.append(b)
                        chk_c.append((last_pos // tpb) % max(mb, 1))
            if chk_c:
                if min(chk_c) < 0 or max(chk_c) >= mb:
                    bad_found = True
                else:
                    vals = cpu_bt[
                        torch.tensor(chk_b, dtype=torch.long),
                        torch.tensor(chk_c, dtype=torch.long),
                    ]
                    bad_found = bool((vals <= 0).any())
        else:
            bad_found = True

        if not bad_found:
            continue

        for b, (_, length, start_pos) in enumerate(req_bounds):
            if length <= 0 or b >= n_rows:
                continue
            seq_end = start_pos + length
            last_pos = seq_end - 1
            if tag in (D_KV_TAG, INDEXER_KV_TAG):
                cols = list(range(0, last_pos // tpb + 1))
            elif tag == HCA_KV_TAG:
                n_blk = seq_end // 128
                cols = [((j * 128) // tpb) for j in range(n_blk)]
            elif tag == SWA_KV_TAG:
                cols = []
                if start_pos > 0:
                    n_tail = min(start_pos, 127)
                    cols.append((start_pos - n_tail) // tpb)
                ret_lo = max(start_pos, seq_end - 127)
                cols.append(ret_lo // tpb)
                cols.append(last_pos // tpb)
            else:  # HCA_STATE_TAG
                cols = []
                if start_pos % 128 != 0:
                    cols.append(((start_pos - 1) // tpb) % max(mb, 1))
                if seq_end % 128 != 0:
                    cols.append((last_pos // tpb) % max(mb, 1))
            row = cpu_bt[b]
            for c in cols:
                if c < 0 or c >= mb or int(row[c]) <= 0:
                    raise RuntimeError(
                        f"{UNALLOCATED_TAG}: tag={tag} req={b} col={c} maps to "
                        f"unallocated block (max_blocks={mb})"
                    )


def fused_typed_pool_2d(
    kv_cache: Any,
    layer_id: int,
    tag: str,
    dtype: torch.dtype,
    width: int,
) -> Tuple[torch.Tensor, int, int, int, int]:
    """Return ``(typed_2d, block_stride_elems, num_blocks, tpb, eb)`` for Triton."""
    tpb, eb = pool_geometry_for_tag(kv_cache, tag)
    base = kv_cache.get_layer_cache(int(layer_id), tag).kv_cache_base
    if base is None or base.dim() != 2 or base.numel() == 0:
        raise RuntimeError(
            f"{LAYOUT_TAG}: layer={layer_id} tag={tag} has no 2-D pool tensor"
        )
    if base.stride(1) != 1:
        raise RuntimeError(f"{LAYOUT_TAG}: tag={tag} pool rows not contiguous")
    elem = base.element_size()
    row_bytes = int(base.shape[1]) * elem
    row_stride_bytes = int(base.stride(0)) * elem
    itemsize = 2 if dtype == torch.bfloat16 else (4 if dtype == torch.float32 else 1)
    entry_bytes = width * itemsize
    if eb * entry_bytes > row_bytes:
        raise RuntimeError(
            f"{LAYOUT_TAG}: layer={layer_id} tag={tag} block stride {row_bytes} B "
            f"cannot hold {eb} x {width} {dtype} entries ({entry_bytes} B each)"
        )
    if row_stride_bytes % itemsize != 0 or row_bytes % itemsize != 0:
        raise RuntimeError(f"{LAYOUT_TAG}: tag={tag} stride not {dtype}-aligned")
    typed_2d = base.view(torch.uint8).view(dtype)
    return typed_2d, int(typed_2d.stride(0)), int(base.shape[0]), tpb, eb


def fused_indexer_pool_views(
    kv_cache: Any,
    layer_id: int,
    tag: str = INDEXER_KV_TAG,
) -> Tuple[torch.Tensor, torch.Tensor, int, int, int, int, int]:
    """Return ``(fp8_2d, f32_2d, block_stride_bytes, entry_bytes, num_blocks, tpb, eb)``.

    Block-split layout (DeepGEMM ``fp8_paged_mqa_logits``-compatible, mirrors
    dsv4): within each physical block of ``eb`` entries, the value bytes come
    first (``eb * 128 B`` token-major, one 128 B ``float8_e4m3fn`` row per
    entry), followed by the scale bytes (``eb * 4 B``, one ``float32`` per
    entry).  ``entry_bytes`` stays 132 (the per-entry byte budget).
    """
    tpb, eb = pool_geometry_for_tag(kv_cache, tag)
    base = kv_cache.get_layer_cache(int(layer_id), tag).kv_cache_base
    if base is None or base.dim() != 2 or base.numel() == 0:
        raise RuntimeError(
            f"{LAYOUT_TAG}: layer={layer_id} tag={tag} has no 2-D pool tensor"
        )
    if base.stride(1) != 1:
        raise RuntimeError(f"{LAYOUT_TAG}: tag={tag} pool rows not contiguous")
    elem = base.element_size()
    row_bytes = int(base.shape[1]) * elem
    block_stride_bytes = int(base.stride(0)) * elem
    entry_bytes = row_bytes // eb
    if entry_bytes < 132:
        raise RuntimeError(
            f"{LAYOUT_TAG}: layer={layer_id} tag={tag} entry_bytes={entry_bytes} < 132 B "
            "required for (128 B fp8 + 4 B scale)"
        )
    if entry_bytes % 4 != 0 or block_stride_bytes % 4 != 0 or row_bytes % 4 != 0:
        raise RuntimeError(
            f"{LAYOUT_TAG}: tag={tag} byte layout ({block_stride_bytes}, {entry_bytes}) "
            "not 4-byte aligned for float32 scale"
        )
    u8 = base.view(torch.uint8)
    fp8_2d = u8.view(torch.float8_e4m3fn)
    f32_2d = u8.view(torch.float32)
    return fp8_2d, f32_2d, block_stride_bytes, entry_bytes, int(base.shape[0]), tpb, eb
