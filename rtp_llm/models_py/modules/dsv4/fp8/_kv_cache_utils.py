"""FP8-only DSV4 pool context and binding helpers."""

from __future__ import annotations

import functools
import logging
from typing import Any, Optional

import torch
import torch.nn as nn

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_byte_sliced import (
    CPByteSlicedSlotCompaction,
    build_cp_byte_sliced_slot_compaction,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
    DSV4_KERNEL_ROW_TAGS,
    DSV4_PHYSICAL_ROW_TAGS,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import group_tags as _group_tags

_PHYSICAL_ROW_TAGS, _KERNEL_ROW_TAGS = frozenset(DSV4_PHYSICAL_ROW_TAGS), frozenset(
    DSV4_KERNEL_ROW_TAGS
)
_DSV4_FP8_KV_ENTRY_BYTES = 584

try:
    from rtp_llm.models_py.triton_kernels.fast_launch import (
        fast_launch,
        is_cuda_stream_capturing,
    )
except ImportError:  # pragma: no cover

    def fast_launch(jit_fn, grid, *args, **kwargs):
        return jit_fn[grid](*args, **kwargs)

    def is_cuda_stream_capturing() -> bool:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class OptionalModuleDefault:
    """Non-data descriptor returning an optional child ``nn.Module`` or ``None``."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __get__(self, obj: Any, owner: Any = None) -> Any:
        if obj is None:
            return None
        try:
            mods = obj._modules
        except AttributeError:
            return None
        return mods[self.name] if (mods is not None and self.name in mods) else None


def build_swa_cp_byte_compaction_for_raw(
    raw: torch.Tensor,
    cp_ctx: Any,
    smap: Any,
    fepb: int,
    site: str,
    neg: str,
    gather_lens: Any = None,
) -> CPByteSlicedSlotCompaction:
    """Build byte-sliced CP SWA slot compaction from an already-resolved raw pool."""
    cp_sz = cp_ctx.cp_size if cp_ctx is not None else None
    cp_rk = cp_ctx.cp_rank if cp_ctx is not None else None
    _log_swa_cp_rr_once(site, cp_sz, cp_rk, int(fepb))
    kw = {"full_entries_per_block": fepb, "num_blocks": int(raw.shape[0])}
    kw.update(validation_site=site, negative_mode=neg, gather_lens=gather_lens)
    return build_cp_byte_sliced_slot_compaction(smap, **kw)


@functools.lru_cache(maxsize=32)
def _log_swa_cp_rr_once(site: str, cp_sz: Any, cp_rk: Any, epb: int) -> None:
    logging.info("[dsv4-cp-rr] %s cp=%s/%s epb=%d", site, cp_rk, cp_sz, int(epb))


def _pos_int(v: Any) -> Optional[int]:
    try:
        iv = int(v) if v is not None else 0
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def _call_bs(kv_cache: Any, tag: str, *, kernel: bool) -> Optional[int]:
    if kv_cache is None:
        return None
    try:
        fn = (
            kv_cache.get_kernel_seq_size_per_block
            if kernel
            else kv_cache.get_seq_size_per_block
        )
        return _pos_int(fn(tag))
    except (AttributeError, TypeError, RuntimeError):
        return None


def require_pool_tokens_per_block(
    kv_cache: Any, group: Optional[int] = None, tag: Optional[str] = None
) -> int:
    """Return block-table row raw-token coverage for a cache group."""
    rtag = str(tag) if tag is not None else None
    if rtag is None and group is not None:
        tags = _group_tags(kv_cache)
        rtag = tags[group] if tags and 0 <= group < len(tags) else None
    for row_set, kern in ((_PHYSICAL_ROW_TAGS, False), (_KERNEL_ROW_TAGS, True)):
        if (
            rtag in row_set
            and (val := _call_bs(kv_cache, rtag, kernel=kern)) is not None
        ):
            return val
    raise RuntimeError(
        "DSV4 KVCache pool tokens-per-block cannot be inferred. "
        f"group={group!r}, tag={tag!r}, group_tags={_group_tags(kv_cache)!r}"
    )


def pool_physical_tokens_per_block(kv_cache: Any, tag: Optional[str]) -> int:
    """Physical ``seq_size_per_block`` of a cache group (0 when unavailable)."""
    return (
        (_call_bs(kv_cache, str(tag), kernel=False) or 0)
        if (kv_cache is not None and tag is not None)
        else 0
    )


class PoolBinding:
    """Stateless-per-call view over an owner's KV cache pools and block tables."""

    __slots__ = (
        "layer_id",
        "compress_ratio",
        "kv_cache",
        "block_tables_by_type",
        "cp_ctx",
        "pool_spec",
        "compressor",
        "indexer",
    )

    def __init__(
        self,
        *,
        layer_id: int,
        compress_ratio: int,
        kv_cache: Any,
        block_tables_by_type: Any,
        cp_ctx: Any,
        pool_spec: Any,
        compressor: Any = None,
        indexer: Any = None,
    ) -> None:
        self.layer_id = layer_id
        self.compress_ratio = compress_ratio
        self.kv_cache = kv_cache
        self.block_tables_by_type = block_tables_by_type
        self.cp_ctx = cp_ctx
        self.pool_spec = pool_spec
        self.compressor = compressor
        self.indexer = indexer

    @classmethod
    def from_owner(cls, owner: Any) -> "PoolBinding":
        """Construct a ``PoolBinding`` from an ``AttentionFP8`` or stub owner."""
        return cls(
            layer_id=int(owner.layer_id),
            compress_ratio=int(owner.compress_ratio),
            kv_cache=owner._kv_cache,
            block_tables_by_type=owner._block_tables_by_type,
            cp_ctx=owner._cp_ctx,
            pool_spec=owner._pool_spec or {},
            compressor=owner.compressor,
            indexer=owner.indexer,
        )

    def pool_meta(self, attn_type: str):
        spec = self.pool_spec[attn_type] if attn_type in self.pool_spec else None
        if spec is None or self.kv_cache is None:
            return None, None, 0, None, 0
        try:
            b = self.kv_cache.get_layer_cache(self.layer_id, attn_type).kv_cache_base
        except RuntimeError:
            return None, None, 0, None, 0
        if b is None or b.numel() == 0 or b.dim() != 2:
            return None, None, 0, None, 0
        dt, vd = spec
        sb = int(b.shape[1]) * int(b.element_size())
        return dt, vd, sb, b.view(torch.uint8), vd * dt.itemsize

    def pool_view(self, attn_type: str) -> Optional[torch.Tensor]:
        dt, vd, sb, raw, bpe = self.pool_meta(attn_type)
        if raw is None or bpe <= 0 or sb < bpe:
            return None
        u = (sb // bpe) * bpe
        return (
            None if (raw.shape[1] < u or sb > u) else raw[:, :u].view(dt).view(-1, vd)
        )

    def pool_view_3d_fp8(self, attn_type: str) -> Optional[torch.Tensor]:
        dt, vd, sb, raw, _ = self.pool_meta(attn_type)
        if raw is None or dt != torch.uint8 or vd <= 0 or sb < vd:
            return None
        return raw.as_strided((int(raw.shape[0]), sb // vd, vd), (sb, vd, 1))

    def pool_raw_u8(self, attn_type: str) -> Optional[torch.Tensor]:
        return self.pool_meta(attn_type)[3]

    def pool_entries_per_block(self, attn_type: str) -> int:
        _, _, sb, raw, bpe = self.pool_meta(attn_type)
        return sb // bpe if (raw is not None and bpe > 0) else 0

    def swa_cp_byte_sliced(self) -> bool:
        c = self.cp_ctx
        return c is not None and int(c.cp_size) > 1 and bool(c.kv_cache_sharded)

    def bind_submod_pool_context(
        self, sub: Any, kv_t: Optional[str], st_t: Optional[str]
    ) -> None:
        bt, kc = self.block_tables_by_type, self.kv_cache
        kv_v = self.pool_view_3d_fp8(kv_t) if kv_t is not None else None
        kv_b = (
            bt[kv_t] if (bt is not None and kv_t is not None and kv_t in bt) else None
        )
        kv_eb = self.pool_entries_per_block(kv_t) if kv_t is not None else 0
        st_v = self.pool_view(st_t) if st_t is not None else None
        st_b = (
            bt[st_t] if (bt is not None and st_t is not None and st_t in bt) else None
        )
        st_eb = self.pool_entries_per_block(st_t) if st_t is not None else 0
        kv_tpb = require_pool_tokens_per_block(kc, tag=kv_t) if kv_t is not None else 0
        st_tpb = require_pool_tokens_per_block(kc, tag=st_t) if st_t is not None else 0
        kv_otpb = pool_physical_tokens_per_block(kc, kv_t)
        sub.set_pool_context(
            kv_v,
            kv_b,
            kv_eb,
            st_v,
            st_b,
            st_eb,
            state_tokens_per_block=st_tpb,
            kv_tokens_per_block=kv_tpb,
            kv_owner_tokens_per_block=kv_otpb,
        )

    def set_compressor_pool_context(self) -> None:
        if self.compressor is not None:
            pool_pairs = {
                4: (_kv.CSA_KV, _kv.CSA_STATE),
                128: (_kv.HCA_KV, _kv.HCA_STATE),
            }
            pair = (
                pool_pairs[self.compress_ratio]
                if self.compress_ratio in pool_pairs
                else (None, None)
            )
            self.bind_submod_pool_context(self.compressor, *pair)
        if self.indexer is not None:
            self.bind_submod_pool_context(
                self.indexer, _kv.INDEXER_KV, _kv.INDEXER_STATE
            )

    def clear_compressor_pool_context(self) -> None:
        for sub in (self.compressor, self.indexer):
            if sub is not None:
                sub.clear_pool_context()


class PoolBackedModule(nn.Module):
    """Base class for modules backed by framework-managed paged pools."""

    def __init__(self) -> None:
        super().__init__()
        self.clear_pool_context()

    def set_pool_context(
        self,
        kv_pool_view,
        kv_block_table,
        kv_eb: int,
        state_pool_view,
        state_block_table,
        state_eb: int,
        state_tokens_per_block: int,
        kv_tokens_per_block: int,
        kv_owner_tokens_per_block: int = 0,
    ) -> None:
        """Install framework pool views."""
        if kv_pool_view is not None:
            assert (
                kv_eb > 0 and kv_tokens_per_block > 0
            ), f"KV pool bound with non-positive kv_eb={kv_eb}/kv_tokens_per_block={kv_tokens_per_block}"
        self._kv_pool_view, self._kv_block_table = kv_pool_view, kv_block_table
        self._kv_eb, self._kv_tokens_per_block = kv_eb, kv_tokens_per_block
        self._kv_owner_tokens_per_block = (
            kv_owner_tokens_per_block
            if kv_owner_tokens_per_block > 0
            else kv_tokens_per_block
        )
        if state_pool_view is not None:
            assert (
                state_eb > 0 and state_tokens_per_block > 0
            ), f"state pool bound with non-positive state_eb={state_eb}/state_tokens_per_block={state_tokens_per_block}"
            if state_pool_view.dim() == 2:
                ts, hid = state_pool_view.shape
                assert (
                    ts % state_eb == 0
                ), f"state pool total_slots={ts} not divisible by state_eb={state_eb}"
                self._state_pool_3d = state_pool_view.view(
                    ts // state_eb, state_eb, hid
                )
            elif state_pool_view.dim() == 3:
                assert (
                    int(state_pool_view.shape[1]) == state_eb
                ), f"state pool entries={state_pool_view.shape[1]} != state_eb={state_eb}"
                self._state_pool_3d = state_pool_view
            else:
                raise AssertionError(
                    f"expected 2D or 3D state pool view, got {state_pool_view.shape}"
                )
        else:
            self._state_pool_3d = None
        self._state_block_table, self._state_eb, self._state_tokens_per_block = (
            state_block_table,
            state_eb,
            state_tokens_per_block,
        )

    def clear_pool_context(self) -> None:
        self._kv_pool_view = self._kv_block_table = self._state_pool_3d = (
            self._state_block_table
        ) = None
        self._kv_eb = self._kv_tokens_per_block = self._kv_owner_tokens_per_block = (
            self._state_eb
        ) = self._state_tokens_per_block = 0
