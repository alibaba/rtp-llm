"""Hy4-flash / Hy4-FP8 DFLY draft model (paged KV + sharded anchor store,
CUDA-Graph & async safe, batched B >= 1 & idle B == 0, CP prefill).

Uses the engine-managed ``LayeredKVCache`` pools allocated for Draft:
  * ``hy_kv`` (576 bf16): draft latent (512) + k_rope (64) across layers 0..4.
  * ``dfly_anchor`` (``anchor_shard_elems`` bf16): target final hidden states
    sharded across layers 0..4 in a draft-only ``CacheGroupType.SWA`` tail
    pool so Target keeps its 128-elem full indexer pool while Draft gets
    bounded tail storage, PD CacheStore transfer, B >= 1 batching, and zero-sync
    CUDA Graph capture/replay.
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from rtp_llm.models_py.model_desc.hy4flash.model import _GRAPH_TAGS, Hy4FlashGraphOwner
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.hy4flash import dfly_kernels
from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs
from rtp_llm.models_py.modules.hy4flash.paged import (
    DFLY_ANCHOR_TAG,
    HY_KV_TAG,
    PagedHy4Cache,
    _attention_by_tag,
    _build_cp_prefill_plan,
    _flat_input_ids,
    _graph_position_source,
    _LayerPool,
    _paged_error,
    _resolve_positions,
    _splice_image_rows,
    create_hy4_prefill_cache_store_writer,
    hy4_cp_all_gather_full,
    normalize_kv_cache_base,
    prepare_image_plan,
    publish_prefill_cache_store,
)
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W

# fp8 kernel -> block-scale companions (per-layer and global).
_DFLY_FP8_SCALE_KEYS = {
    W.hy4_q_a_w: W.hy4_dfly_q_a_s,
    W.hy4_q_b_w: W.hy4_q_b_s,
    W.hy4_kv_a_w: W.hy4_dfly_kv_a_s,
    W.hy4_gate_w: W.hy4_gate_s,
    W.hy4_o_w: W.hy4_o_s,
    W.hy4_dense_w1: W.hy4_dfly_dense_s1,
    W.hy4_dense_w2: W.hy4_dfly_dense_s2,
    W.hy4_dense_w3: W.hy4_dfly_dense_s3,
}

_DFLY_GLOBAL_FP8_SCALE_KEYS = {
    W.hy4_dfly_corr_gate: W.hy4_dfly_corr_gate_s,
    W.hy4_dfly_corr_up: W.hy4_dfly_corr_up_s,
    W.hy4_dfly_corr_down: W.hy4_dfly_corr_down_s,
}


def _dequant_2d(kernel: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """e4m3 [R, C] + block scales [ceil(R/128), ceil(C/128)] BF16 -> bf16."""
    block = 128
    rows, cols = kernel.shape
    s = scale.float()
    s = s.repeat_interleave(block, dim=0)[:rows]
    s = s.repeat_interleave(block, dim=1)[:, :cols]
    return (kernel.float() * s).to(torch.bfloat16)


@dataclass
class _ReqAttn:
    kv_cache_kernel_block_id_device: torch.Tensor
    kv_cache_kernel_block_id: torch.Tensor
    is_cuda_graph: bool = False


def _slice_image_plan(
    plan: Optional[tuple], offset: int, req_len: int, device: torch.device
) -> Optional[tuple]:
    """Slice a batched ``prepare_image_plan`` tuple to one request's ``[offset, offset + req_len)`` span."""
    if plan is None:
        return None
    values, locs, lengths = plan
    req_end = offset + req_len
    req_values: List[torch.Tensor] = []
    req_locs: List[int] = []
    req_lengths: List[int] = []
    feat_off = 0
    for raw_loc, raw_len in zip(locs.tolist(), lengths):
        loc = int(raw_loc)
        feat_len = int(raw_len)
        seg_start = max(loc, offset)
        seg_end = min(loc + feat_len, req_end)
        if seg_end > seg_start:
            req_values.append(
                values[feat_off + (seg_start - loc) : feat_off + (seg_end - loc)]
            )
            req_locs.append(seg_start - offset)
            req_lengths.append(seg_end - seg_start)
        feat_off += feat_len
    if not req_values:
        return None
    joined = req_values[0] if len(req_values) == 1 else torch.cat(req_values, dim=0)
    return (
        joined,
        torch.tensor(req_locs, dtype=locs.dtype, device=device),
        req_lengths,
    )


def _table_from_attn(attn_entry: Any, batch: int, device: torch.device) -> torch.Tensor:
    table = attn_entry.kv_cache_kernel_block_id_device
    if table is None or (torch.is_tensor(table) and table.numel() == 0):
        table = attn_entry.kv_cache_kernel_block_id
    if not torch.is_tensor(table) or table.dim() != 2 or table.shape[0] < batch:
        raise _paged_error(
            "HY4_DFLY_BLOCK_TABLE",
            f"{DFLY_ANCHOR_TAG} block table invalid for batch={batch}: {table!r}",
        )
    sliced = table[:batch]
    if sliced.device != device:
        sliced = sliced.to(device)
    if sliced.dtype != torch.int32 or not sliced.is_contiguous():
        sliced = sliced.to(dtype=torch.int32).contiguous()
    return sliced


_DFLY_GRAPH_TAGS = _GRAPH_TAGS + (DFLY_ANCHOR_TAG,)
_DFLY_REQUIRED_TAGS = (HY_KV_TAG, DFLY_ANCHOR_TAG)


def _indexer_group_for_layer(kv_cache: Any, layer_id: int) -> Any:
    for group in kv_cache.get_layer_cache_groups(layer_id):
        if str(group.tag) == DFLY_ANCHOR_TAG:
            return group
    raise _paged_error(
        "HY4_DFLY_POOL",
        f"draft layer {layer_id} missing required {DFLY_ANCHOR_TAG!r} anchor shard pool",
    )


def _group_for_layer_tag(kv_cache: Any, layer_id: int, tag: str) -> Any:
    for group in kv_cache.get_layer_cache_groups(layer_id):
        if str(group.tag) == tag:
            return group
    raise _paged_error(
        "HY4_DFLY_POOL",
        f"draft layer {layer_id} missing required {tag!r} pool",
    )


def _build_mrope_plane_ids(section, device: torch.device) -> torch.Tensor:
    rope_half = sum(int(x) for x in section)
    plane = torch.zeros(rope_half, dtype=torch.int8, device="cpu")
    covered1 = set(range(1, int(section[1]) * 3, 3))
    covered2 = set(range(2, int(section[2]) * 3, 3))
    for j in range(rope_half):
        if j in covered1:
            plane[j] = 1
        elif j in covered2:
            plane[j] = 2
    return plane.to(device)


class _CachedPoolMeta:
    """Immutable per-layer pool descriptor cached per ``kv_cache`` identity."""

    __slots__ = (
        "tag",
        "layer_id",
        "group",
        "flat",
        "kv_3d",
        "dtype",
        "device",
        "seq",
        "entry",
        "row",
        "stride_slots",
        "n_blocks",
    )

    def __init__(self, tag: str, group: Any, entry_elems: int, *, build_3d: bool):
        base = normalize_kv_cache_base(tag, group.layer_id, group.kv_cache_base)
        seq = int(group.seq_size_per_block or 0)
        row = int(base.shape[1])
        if seq <= 0 or row < seq * entry_elems or row % entry_elems != 0:
            raise _paged_error(
                "HY4_PAGED_POOL_LAYOUT",
                f"tag={tag} layer {group.layer_id} pool row {row} cannot hold "
                f"{seq} tokens x {entry_elems} elements",
            )
        self.tag = tag
        self.layer_id = int(group.layer_id)
        self.group = group
        self.flat = base.reshape(-1)
        self.dtype = base.dtype
        self.device = base.device
        self.seq = seq
        self.entry = entry_elems
        self.row = row
        self.stride_slots = row // entry_elems
        self.n_blocks = int(base.shape[0])
        self.kv_3d = (
            self.flat.view(self.n_blocks * self.stride_slots, 1, entry_elems)
            if build_3d
            else None
        )


class _DflyPoolView:
    """Lightweight per-step pool view (avoids ``torch.arange(entry)`` & pybind)."""

    __slots__ = (
        "tag",
        "layer_id",
        "flat",
        "dtype",
        "device",
        "seq",
        "entry",
        "row",
        "n_blocks",
        "table",
        "width",
        "_flags_buf",
    )

    def __init__(self, meta: _CachedPoolMeta, table: torch.Tensor):
        self.tag = meta.tag
        self.layer_id = meta.layer_id
        self.flat = meta.flat
        self.dtype = meta.dtype
        self.device = meta.device
        self.seq = meta.seq
        self.entry = meta.entry
        self.row = meta.row
        self.n_blocks = meta.n_blocks
        self.table = table
        self.width = int(table.shape[1])
        self._flags_buf: Optional[torch.Tensor] = None

    def _flags(self) -> torch.Tensor:
        B = int(self.table.shape[0])
        f = self._flags_buf
        if f is None or f.shape[0] != B or f.device != self.device:
            f = torch.zeros(B, dtype=torch.int32, device=self.device)
            self._flags_buf = f
        return f


class _DflyDirectPagedCache:
    """Zero-overhead direct-paged ``hy_kv`` cache for DFLY ``forward_propose``.

    Avoids ``PagedHy4Cache.__init__``'s per-step ``zeros_like``, sliding
    ``read_starts``, 5x ``get_layer_cache_groups``, and 5x ``torch.arange(576)``.
    Lazily materializes ``_LayerPool`` only if a non-FlashMLA fallback calls
    ``write_only`` / ``read_full`` (e.g. mini-shape CUDA graph unit tests).
    """

    supports_direct_paged: bool = True
    supports_split_kv: bool = True
    supports_paged_indexer: bool = False
    cp_plan: Optional[Any] = None
    packed_plan: Optional[Any] = None
    __slots__ = (
        "args",
        "hy_metas",
        "hy_table",
        "write_starts_t",
        "ends",
        "q_len",
        "batch",
        "device",
        "graph_mode",
        "K_max",
        "_views",
        "_fallback_pools",
        "_zero_starts",
    )

    def __init__(
        self,
        args: Hy4DflyArgs,
        hy_metas: tuple,
        hy_table: torch.Tensor,
        write_starts_t: torch.Tensor,
        ends: torch.Tensor,
        q_len: int,
        device: torch.device,
        graph_mode: bool,
        k_max: int,
    ):
        self.args = args
        self.hy_metas = hy_metas
        self.hy_table = hy_table
        self.write_starts_t = write_starts_t
        self.ends = ends
        self.q_len = int(q_len)
        self.batch = int(write_starts_t.shape[0])
        self.device = device
        self.graph_mode = bool(graph_mode)
        self.K_max = int(k_max)
        self._views: Dict[int, tuple] = {}
        self._fallback_pools: Dict[int, _LayerPool] = {}
        self._zero_starts: Optional[torch.Tensor] = None

    def kv_pool_meta(self, layer_id: int):
        hit = self._views[layer_id] if layer_id in self._views else None
        if hit is not None:
            return hit
        meta = self.hy_metas[layer_id]
        width = int(self.hy_table.shape[1])
        need_block = (self.K_max - 1) // meta.seq
        if need_block >= width:
            raise _paged_error(
                "HY4_PAGED_BLOCK_TABLE",
                f"tag={HY_KV_TAG} layer {layer_id}: slot {self.K_max - 1} needs block "
                f"{need_block} but the table has only {width} columns",
            )
        view = _DflyPoolView(meta, self.hy_table)
        res = (view, meta.kv_3d, meta.stride_slots)
        self._views[layer_id] = res
        return res

    def _fallback_pool(self, layer_id: int) -> _LayerPool:
        pool = (
            self._fallback_pools[layer_id] if layer_id in self._fallback_pools else None
        )
        if pool is None:
            meta = self.hy_metas[layer_id]
            pool = _LayerPool(HY_KV_TAG, meta.group, self.hy_table, meta.entry)
            need_block = (self.K_max - 1) // pool.seq
            if need_block >= pool.width:
                raise _paged_error(
                    "HY4_PAGED_BLOCK_TABLE",
                    f"tag={HY_KV_TAG} layer {layer_id}: slot {self.K_max - 1} needs block "
                    f"{need_block} but the table has only {pool.width} columns",
                )
            self._fallback_pools[layer_id] = pool
        return pool

    def write_only(
        self, layer_id: int, k_latent: torch.Tensor, k_rope: torch.Tensor
    ) -> None:
        pool = self._fallback_pool(layer_id)
        try:
            is_nvfp4 = bool(pool.is_nvfp4)
        except AttributeError:
            is_nvfp4 = False
        want_dtype = torch.bfloat16 if (pool.is_fp8 or is_nvfp4) else pool.dtype
        if k_latent.dtype != want_dtype or k_rope.dtype != want_dtype:
            raise _paged_error(
                "HY4_PAGED_POOL_DTYPE",
                f"tag={HY_KV_TAG} layer {layer_id}: module dtype {k_latent.dtype} != expected "
                f"dtype {want_dtype} for pool {pool.dtype}",
            )
        pool.write_pair(
            self.write_starts_t, k_latent, k_rope, validate=not self.graph_mode
        )

    def read_full(self, layer_id: int):
        pool = self._fallback_pool(layer_id)
        if self._zero_starts is None:
            self._zero_starts = torch.zeros_like(self.write_starts_t)
        full = pool.read(
            self._zero_starts, self.ends, self.K_max, validate=not self.graph_mode
        )
        return full[..., : self.args.kv_lora_rank], full[..., self.args.kv_lora_rank :]

    def update(self, layer_id: int, k_latent: torch.Tensor, k_rope: torch.Tensor):
        self.write_only(layer_id, k_latent, k_rope)
        return self.read_full(layer_id)

    def kv_lens(self, layer_id: int) -> torch.Tensor:
        del layer_id
        return self.ends

    def kv_len(self, layer_id: int) -> int:
        del layer_id
        return int(self.K_max)

    def swa_needs_cur_kv(self, layer_id: int) -> bool:
        del layer_id
        return False


class Hy4FlashDflyModel(GptModelBase):
    """Framework-facing DFLY draft model (DSpark propose/commit roles)."""

    def __init__(
        self,
        config,
        parallelism_config,
        weight,
        max_generate_batch_size: int = 8,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        super().__init__(
            config,
            parallelism_config,
            weight,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        raw_hy4 = dict(config.hy4_config or {})
        cfg_gamma = int(config.gen_num_per_cycle or 0)
        if cfg_gamma > 0:
            gamma = cfg_gamma
        elif "dfly_block_size" in raw_hy4 and int(raw_hy4["dfly_block_size"] or 0) > 1:
            gamma = int(raw_hy4["dfly_block_size"]) - 1
        else:
            gamma = 5
        self.dfly_args = Hy4DflyArgs.from_model_config(
            config, num_speculative_tokens=gamma
        )
        self._thread_parallelism(parallelism_config)
        self.draft: Optional[Any] = None
        self.lm_head: Optional[torch.Tensor] = None
        self._image_plan: Optional[Any] = None
        self._anchor_pool_owner: Optional[Any] = None
        self._anchor_pool_metas: Optional[tuple] = None
        self._anchor_uniform: Optional[tuple] = None
        self._hy_pool_owner: Optional[Any] = None
        self._hy_pool_metas: Optional[tuple] = None
        self._rope_plane_ids: Optional[torch.Tensor] = None
        self._topk_ring: Optional[Any] = None
        self._dfly_max_batch: int = max(64, int(max_generate_batch_size or 64))
        self._required_graph_tags: tuple = _DFLY_REQUIRED_TAGS
        self._shares_target_hy_kv: bool = False

    def _thread_parallelism(self, parallelism_config) -> None:
        if parallelism_config is None:
            return
        args = self.dfly_args
        args.tp_size = int(parallelism_config.get_attn_tp_size() or 1)
        args.tp_rank = int(parallelism_config.get_attn_tp_rank() or 0)
        raw_tp_size = int(parallelism_config.tp_size or args.tp_size)
        raw_tp_rank = int(parallelism_config.tp_rank or args.tp_rank)
        try:
            cp_cfg = parallelism_config.prefill_cp_config
        except AttributeError:
            cp_cfg = None
        cp_enabled = bool(cp_cfg.is_enabled()) if cp_cfg is not None else False
        try:
            cp_kv_sharded = (
                bool(cp_cfg.kv_cache_sharded) if cp_cfg is not None else False
            )
        except AttributeError:
            cp_kv_sharded = False
        if cp_enabled and cp_kv_sharded:
            raise ValueError(
                "HY4_DFLY_CP_SHARDED_KV_UNSUPPORTED: Hy4-Flash DFly CP prefill requires "
                "prefill_cp_kv_cache_sharded=0 (replicated full KV pools per CP rank)"
            )
        args.cp_enabled = cp_enabled
        args.cp_size = raw_tp_size if cp_enabled else 1
        args.cp_rank = raw_tp_rank if cp_enabled else 0
        args.ep_size = int(parallelism_config.ep_size or 1)
        args.ep_rank = int(parallelism_config.ep_rank or 0)
        args.dp_size = int(parallelism_config.dp_size or 1)
        args.dp_rank = int(parallelism_config.dp_rank or 0)
        if args.tp_size != 1:
            raise ValueError(
                "HY4_DFLY_TP_UNSUPPORTED: DFLY draft layers run with attn_tp=1 "
                f"(got tp_size={args.tp_size})"
            )

    def _layer_weights(self, layer_id: int) -> Dict[str, torch.Tensor]:
        from rtp_llm.models_py.modules.hy4flash.attention import attn_fp8_usable
        from rtp_llm.models_py.modules.hy4flash.dfly import _dfly_qa_kva_fp8_usable

        raw = self.weight.weights[layer_id]
        lw: Dict[str, torch.Tensor] = {}
        native_fp8_keys = {
            self.dfly_args.q_b_key(layer_id),
            self.dfly_args.gate_key(layer_id),
            self.dfly_args.o_key(layer_id),
            W.hy4_dense_w1,
            W.hy4_dense_w2,
            W.hy4_dense_w3,
        }
        qa_kva_native = _dfly_qa_kva_fp8_usable(
            raw[W.hy4_q_a_w] if W.hy4_q_a_w in raw else None,
            raw[W.hy4_dfly_q_a_s] if W.hy4_dfly_q_a_s in raw else None,
            raw[W.hy4_kv_a_w] if W.hy4_kv_a_w in raw else None,
            raw[W.hy4_dfly_kv_a_s] if W.hy4_dfly_kv_a_s in raw else None,
        )
        for name in (
            W.hy4_q_a_w,
            self.dfly_args.q_b_key(layer_id),
            W.hy4_kv_a_w,
            self.dfly_args.gate_key(layer_id),
            self.dfly_args.o_key(layer_id),
            W.hy4_dense_w1,
            W.hy4_dense_w2,
            W.hy4_dense_w3,
        ):
            scale_key = (
                _DFLY_FP8_SCALE_KEYS[name] if name in _DFLY_FP8_SCALE_KEYS else None
            )
            if scale_key is not None and scale_key in raw:
                if (name in (W.hy4_q_a_w, W.hy4_kv_a_w) and qa_kva_native) or (
                    name in native_fp8_keys
                    and attn_fp8_usable(raw[name], raw[scale_key])
                ):
                    lw[name] = raw[name]
                    lw[scale_key] = raw[scale_key]
                else:
                    lw[name] = _dequant_2d(raw[name], raw[scale_key])
            else:
                lw[name] = raw[name]
        for name in (
            W.mla_q_a_ln_gamma,
            W.mla_kv_a_ln_gamma,
            W.hy4_kv_kc,
            W.hy4_kv_vc,
            W.hy4_post_proj_norm,
            W.hy4_attn_sink,
            W.pre_ln_gamma,
            W.post_ln_gamma,
        ):
            if name in raw:
                lw[name] = raw[name]
        return lw

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        try:
            return self._initialize_impl(init_resource)
        except BaseException as e:
            import traceback

            logging.error(
                "[Hy4FlashDflyModel] initialize() raised %s: %s\n%s",
                type(e).__name__,
                e,
                traceback.format_exc(),
            )
            raise

    def _initialize_impl(self, init_resource: PyModelInitResources) -> bool:
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyDraft

        self._lm_head_resolved = False
        self.kv_cache = init_resource.kv_cache
        self._anchor_pool_owner = None
        self._anchor_pool_metas = None
        self._anchor_uniform = None
        self._hy_pool_owner = None
        self._hy_pool_metas = None
        if self.draft is not None:
            self._init_topk_ring()
            return True
        mw = self.weight
        gw = {W.embedding: mw.global_weights[W.embedding]}
        gw[W.final_ln_gamma] = mw.global_weights[W.final_ln_gamma]
        if W.lm_head in mw.global_weights:
            self.lm_head = mw.global_weights[W.lm_head]
        from rtp_llm.models_py.modules.hy4flash.attention import attn_fp8_usable

        corr_gu_fp8 = (
            W.hy4_dfly_corr_gate_s in mw.global_weights
            and W.hy4_dfly_corr_up_s in mw.global_weights
            and attn_fp8_usable(
                mw.global_weights[W.hy4_dfly_corr_gate],
                mw.global_weights[W.hy4_dfly_corr_gate_s],
            )
            and attn_fp8_usable(
                mw.global_weights[W.hy4_dfly_corr_up],
                mw.global_weights[W.hy4_dfly_corr_up_s],
            )
        )
        for name in (
            W.hy4_dfly_fusion_eh_proj,
            W.hy4_dfly_fusion_enorm,
            W.hy4_dfly_fusion_hnorm,
            W.hy4_dfly_fusion_gate,
            W.hy4_dfly_corr_gate,
            W.hy4_dfly_corr_up,
            W.hy4_dfly_corr_down,
            W.hy4_dfly_corr_hidden_norm,
            W.hy4_dfly_corr_embed_norm,
            W.hy4_dfly_conf_w,
            W.hy4_dfly_conf_b,
        ):
            scale_key = (
                _DFLY_GLOBAL_FP8_SCALE_KEYS[name]
                if name in _DFLY_GLOBAL_FP8_SCALE_KEYS
                else None
            )
            if scale_key is not None and scale_key in mw.global_weights:
                keep_fp8 = (
                    corr_gu_fp8
                    if name in (W.hy4_dfly_corr_gate, W.hy4_dfly_corr_up)
                    else attn_fp8_usable(
                        mw.global_weights[name], mw.global_weights[scale_key]
                    )
                )
                if keep_fp8:
                    gw[name] = mw.global_weights[name]
                    gw[scale_key] = mw.global_weights[scale_key]
                else:
                    gw[name] = _dequant_2d(
                        mw.global_weights[name], mw.global_weights[scale_key]
                    )
            else:
                gw[name] = mw.global_weights[name]
        layer_weights: List[Dict[str, torch.Tensor]] = [
            self._layer_weights(i) for i in range(self.dfly_args.n_layers)
        ]
        self.draft = Hy4DflyDraft(
            self.dfly_args, gw, layer_weights, rope=Hy4Rope(self.dfly_args)
        )
        if self.draft.embed.is_cuda:
            dev = self.draft.embed.device
            self.draft.rope._inv_for("indexed_attention", dev)
            self._rope_plane_ids = _build_mrope_plane_ids(self.draft.rope.section, dev)
        self._init_topk_ring()
        del layer_weights
        released = 0
        for layer_id in range(min(self.dfly_args.n_layers, len(self.weight.weights))):
            layer_dict = self.weight.weights[layer_id]
            for kernel_key, scale_key in _DFLY_FP8_SCALE_KEYS.items():
                entry = layer_dict[kernel_key] if kernel_key in layer_dict else None
                if entry is not None and (
                    entry.dtype == torch.float8_e4m3fn or scale_key in layer_dict
                ):
                    del layer_dict[kernel_key]
                    released += 1
                    if scale_key in layer_dict:
                        del layer_dict[scale_key]
                        released += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info(
            "[Hy4FlashDflyModel] materialized (paged): layers=%d dim=%d "
            "anchor_shard=%d gamma=%d query_width=%d mask_token=%d lm_head=%s "
            "raw_fp8_released=%d shares_target_hy_kv=%s",
            self.dfly_args.n_layers,
            self.dfly_args.dim,
            self.dfly_args.anchor_shard_elems,
            int(self.dfly_args.num_speculative_tokens),
            self.dfly_args.query_width,
            self.dfly_args.mask_token_id,
            tuple(self.lm_head.shape) if self.lm_head is not None else None,
            released,
            self._shares_target_hy_kv,
        )
        return True

    def shared_target_kv_layers(self) -> Dict[str, List[int]]:
        """Declare draft KV pools that reuse target layer caches in engine layout."""
        if len(self.dfly_args.target_kv_layers) == int(self.dfly_args.n_layers):
            return {HY_KV_TAG: [int(x) for x in self.dfly_args.target_kv_layers]}
        return {}

    def set_shared_target_kv_enabled(self, enabled: bool) -> None:
        self._shares_target_hy_kv = bool(enabled)
        self._hy_pool_owner = None
        self._hy_pool_metas = None

    # ------------------------------------------------------------------
    # DSpark / CUDA-Graph lifecycle hooks
    # ------------------------------------------------------------------
    def prepare_fmha_impl(
        self, inputs: PyModelInputs, is_cuda_graph: bool = False, **kwargs
    ) -> Optional[Any]:
        del kwargs
        if not is_cuda_graph:
            return None
        required = self._required_graph_tags
        attn_by_tag = inputs.attention_inputs
        try:
            attn_items = attn_by_tag.items()
        except AttributeError:
            attn_items = None
        if attn_items is not None:
            capture_tags = tuple(str(tag) for tag, _ in attn_items)
            if capture_tags:
                missing = tuple(tag for tag in required if tag not in capture_tags)
                unknown = tuple(
                    tag for tag in capture_tags if tag not in _DFLY_GRAPH_TAGS
                )
                if missing or unknown:
                    raise RuntimeError(
                        "HY4_GRAPH_TAG_SET: capture attention tags "
                        f"{tuple(sorted(capture_tags))} invalid for draft "
                        f"(required={required}, allowed={_DFLY_GRAPH_TAGS})"
                    )
                return Hy4FlashGraphOwner(capture_tags)
        return Hy4FlashGraphOwner(required)

    def cuda_graph_input_hidden_size(self) -> int:
        return int(self.dfly_args.dim)

    def cuda_graph_position_id_len_factor(self) -> int:
        try:
            return int(self.config.attn_config.rope_config.index_factor)
        except AttributeError:
            return 1

    def cuda_graph_engram_window_size(self) -> int:
        return 0

    def needs_context_total_kv_length(self) -> bool:
        return False

    def eager_outputs_owned(self) -> bool:
        return True

    def needs_host_attention_mirrors(self) -> bool:
        return False

    @property
    def supports_device_only_attention_metadata(self) -> bool:
        return True

    def needs_prepare_cuda_graph_callback(self) -> bool:
        return False

    def supports_native_bf16_lm_head(self) -> bool:
        return True

    def needs_target_verify_seq_len_plus_1(self) -> bool:
        return False

    def _empty_rows(self, count: int = 0) -> PyModelOutputs:
        device = (
            self.draft.embed.device if self.draft is not None else torch.device("cpu")
        )
        return PyModelOutputs(
            torch.zeros(
                (count, self.dfly_args.dim), dtype=torch.bfloat16, device=device
            )
        )

    def _bus_max_batch(self) -> int:
        return min(max(64, int(self._dfly_max_batch)), 128)

    @staticmethod
    def _normalize_cuda_device(dev: torch.device) -> torch.device:
        if dev.type == "cuda" and dev.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return dev

    def prepare_target_topk_bus(self, max_n_blocks: int = 16384) -> None:
        if torch.version.hip is not None or not torch.cuda.is_available():
            return
        dev = None
        if self.draft is not None and self.draft.embed.is_cuda:
            dev = self.draft.embed.device
        elif self.weight is not None:
            emb = (
                self.weight.global_weights[W.embedding]
                if W.embedding in self.weight.global_weights
                else None
            )
            if torch.is_tensor(emb) and emb.is_cuda:
                dev = emb.device
        if dev is None:
            return
        dev = self._normalize_cuda_device(dev)
        producers = dfly_kernels.dfly_producer_layers(
            self.dfly_args.target_index_layers
        )
        topk = int(self.dfly_args.target_index_topk)
        if not producers or topk <= 0:
            return
        dfly_kernels.register_target_topk_producers(
            dev,
            producers,
            topk,
            active=True,
            max_batch=self._bus_max_batch(),
            max_n_blocks=max(16384, int(max_n_blocks or 0)),
        )

    def _init_topk_ring(self) -> None:
        if (
            self.draft is None
            or not self.draft.embed.is_cuda
            or torch.version.hip is not None
        ):
            return
        dev = self._normalize_cuda_device(self.draft.embed.device)
        producers = dfly_kernels.dfly_producer_layers(
            self.dfly_args.target_index_layers
        )
        topk = int(self.dfly_args.target_index_topk)
        if not producers or topk <= 0:
            self._topk_ring = None
            return
        max_slots = 131072
        max_n_blocks = 16384
        try:
            get_groups = (
                self.kv_cache.get_layer_cache_groups
                if self.kv_cache is not None
                else None
            )
        except AttributeError:
            get_groups = None
        if callable(get_groups):
            anchor_metas, _ = self._get_anchor_pools(self.kv_cache)
            if anchor_metas:
                anchor_blocks = int(anchor_metas[0].n_blocks)
                max_slots = max(1, int(anchor_metas[0].seq) * anchor_blocks)
                max_n_blocks = max(max_n_blocks, anchor_blocks)
            try:
                hy_metas = self._get_hy_pools(self.kv_cache)
                if hy_metas:
                    max_n_blocks = max(max_n_blocks, int(hy_metas[0].n_blocks))
            except (RuntimeError, AttributeError, KeyError):
                pass
        dfly_kernels.register_target_topk_producers(
            dev,
            producers,
            topk,
            active=True,
            max_batch=self._bus_max_batch(),
            max_n_blocks=max_n_blocks,
        )
        existing = self._topk_ring
        prod_t = tuple(int(x) for x in producers)
        if (
            existing is not None
            and existing.device == dev
            and existing.producers == prod_t
            and existing.topk == int(topk)
            and (existing.frozen or existing.max_slots >= max_slots)
        ):
            return
        self._topk_ring = dfly_kernels.create_dfly_topk_ring(
            dev,
            producers,
            topk,
            max_slots=max_slots,
        )

    def _require_paged_kv(self) -> Any:
        kv_cache = self.kv_cache
        try:
            getter = kv_cache.get_layer_cache_groups
        except AttributeError:
            getter = None
        if kv_cache is None or not callable(getter):
            raise _paged_error(
                "HY4_DFLY_KV_CACHE",
                f"draft requires engine LayeredKVCache with get_layer_cache_groups, "
                f"got {type(kv_cache).__name__}",
            )
        return kv_cache

    def _get_anchor_pools(self, kv_cache: Any):
        if self._anchor_pool_owner is kv_cache and self._anchor_pool_metas is not None:
            return self._anchor_pool_metas, self._anchor_uniform
        n_layers = int(self.dfly_args.n_layers)
        shard = int(self.dfly_args.anchor_shard_elems)
        metas = tuple(
            _CachedPoolMeta(
                DFLY_ANCHOR_TAG,
                _indexer_group_for_layer(kv_cache, layer_id),
                shard,
                build_3d=False,
            )
            for layer_id in range(n_layers)
        )
        uniform = None
        if metas:
            m0 = metas[0]
            if all(
                m.dtype == m0.dtype
                and m.device == m0.device
                and m.seq == m0.seq
                and m.row == m0.row
                and m.n_blocks == m0.n_blocks
                for m in metas
            ):
                uniform = (
                    tuple(m.flat for m in metas),
                    m0.seq,
                    m0.row,
                    m0.n_blocks,
                    m0.dtype,
                    m0.device,
                )
        self._anchor_pool_owner = kv_cache
        self._anchor_pool_metas = metas
        self._anchor_uniform = uniform
        return metas, uniform

    def _get_hy_pools(self, kv_cache: Any) -> tuple:
        if self._hy_pool_owner is kv_cache and self._hy_pool_metas is not None:
            return self._hy_pool_metas
        n_layers = int(self.dfly_args.n_layers)
        if bool(self.dfly_args.nvfp4_kv_cache):
            entry_elems = 432
        elif bool(self.dfly_args.fp8_kv_cache):
            entry_elems = 656
        else:
            entry_elems = int(self.dfly_args.kv_lora_rank) + int(self.dfly_args.qk_rope)
        metas = tuple(
            _CachedPoolMeta(
                HY_KV_TAG,
                _group_for_layer_tag(kv_cache, layer_id, HY_KV_TAG),
                entry_elems,
                build_3d=True,
            )
            for layer_id in range(n_layers)
        )
        self._hy_pool_owner = kv_cache
        self._hy_pool_metas = metas
        return metas

    def _get_rope_plane_ids(self, device: torch.device) -> torch.Tensor:
        p = self._rope_plane_ids
        if p is None or p.device != device:
            p = _build_mrope_plane_ids(self.draft.rope.section, device)
            self._rope_plane_ids = p
        return p

    def _resolve_rope_inputs(
        self,
        combo: Optional[torch.Tensor],
        starts_pos: torch.Tensor,
        starts_i64: torch.Tensor,
        batch: int,
        width: int,
        device: torch.device,
    ):
        cos_sin = None
        positions = None
        if device.type == "cuda" and self.draft.layers:
            inv = self.draft.rope._inv_for("indexed_attention", device)
            plane_ids = self._get_rope_plane_ids(device)
            cos_sin = dfly_kernels.dfly_cos_sin_from_inputs(
                combo, starts_pos, batch, width, inv, plane_ids
            )
        if cos_sin is None:
            positions = _resolve_positions(combo, starts_i64, width, device)
        return cos_sin, positions

    def _make_paged_query_cache(
        self,
        attention: Dict[str, Any],
        starts_i64: torch.Tensor,
        ends_i64: Optional[torch.Tensor],
        width: int,
        batch: int,
        device: torch.device,
        graph_mode: bool,
    ) -> Any:
        hy_attn = attention[HY_KV_TAG] if HY_KV_TAG in attention else None
        if hy_attn is not None and ends_i64 is not None and device.type == "cuda":
            hy_metas = self._get_hy_pools(self.kv_cache)
            hy_table = _table_from_attn(hy_attn, batch, device)
            if graph_mode:
                k_max = int(hy_table.shape[1]) * hy_metas[0].seq
                if k_max <= 0:
                    raise _paged_error(
                        "HY4_PAGED_BLOCK_TABLE",
                        f"graph mode requires positive block table width and seq; got k_max={k_max}",
                    )
            else:
                k_max = int(ends_i64.max())
            return _DflyDirectPagedCache(
                self.dfly_args,
                hy_metas,
                hy_table,
                starts_i64,
                ends_i64,
                width,
                device,
                graph_mode,
                k_max,
            )
        return PagedHy4Cache(
            self.dfly_args,
            self.kv_cache,
            attention,
            starts_i64,
            width,
            device,
            graph_mode=graph_mode,
        )

    def _lookup_topk_snapshots(
        self,
        idx_attn: Any,
        lookup_bases: Optional[torch.Tensor],
        batch: int,
        device: torch.device,
        idx_tbl: Optional[torch.Tensor] = None,
        anchor_metas: Optional[tuple] = None,
    ) -> Optional[torch.Tensor]:
        if (
            self._topk_ring is None
            or device.type != "cuda"
            or lookup_bases is None
            or not lookup_bases.is_cuda
            or torch.version.hip is not None
        ):
            return None
        if anchor_metas is None:
            anchor_metas, _ = self._get_anchor_pools(self.kv_cache)
        if not anchor_metas:
            return None
        if idx_tbl is None:
            idx_tbl = _table_from_attn(idx_attn, batch, device)
        return dfly_kernels.lookup_dfly_history_snapshots(
            self._topk_ring,
            device,
            lookup_bases,
            idx_tbl,
            anchor_metas[0].seq,
            anchor_metas[0].n_blocks,
        )

    def _write_anchor_shards(
        self,
        kv_cache: Any,
        idx_attn: Any,
        starts_t: torch.Tensor,
        features_3d: torch.Tensor,
        *,
        graph_mode: bool,
    ) -> None:
        batch, _, dim = features_3d.shape
        n_layers = int(self.dfly_args.n_layers)
        shard = int(self.dfly_args.anchor_shard_elems)
        total_padded = n_layers * shard
        if dim > total_padded:
            raise _paged_error(
                "HY4_DFLY_ANCHOR_SHARD",
                f"anchor_shard_elems={shard} x {n_layers} < dim={dim}",
            )
        table = _table_from_attn(idx_attn, batch, features_3d.device)
        metas, uniform = self._get_anchor_pools(kv_cache)
        if uniform is not None and features_3d.is_cuda:
            flats, seq, row, n_blocks, _, _ = uniform
            feat_c = (
                features_3d if features_3d.is_contiguous() else features_3d.contiguous()
            )
            ran = dfly_kernels.dfly_write_anchor_shards(
                feat_c,
                starts_t,
                table,
                flats,
                seq=seq,
                row_stride=row,
                n_blocks=n_blocks,
                shard_elems=shard,
                validate=not graph_mode,
                allow_null=True,
            )
            if ran is not None:
                return
        if dim < total_padded:
            padded = F.pad(features_3d, (0, total_padded - dim))
        else:
            padded = features_3d
        starts_l = (
            starts_t if starts_t.dtype == torch.long else starts_t.to(dtype=torch.long)
        )
        for layer_id in range(n_layers):
            pool = _LayerPool(DFLY_ANCHOR_TAG, metas[layer_id].group, table, shard)
            chunk = padded[..., layer_id * shard : (layer_id + 1) * shard].contiguous()
            pool.write_pair(
                starts_l, chunk, None, validate=not graph_mode, allow_null=True
            )

    def _read_anchor_shards(
        self,
        kv_cache: Any,
        idx_attn: Any,
        slots_t: torch.Tensor,
        *,
        graph_mode: bool,
    ) -> torch.Tensor:
        batch = int(slots_t.shape[0])
        n_layers = int(self.dfly_args.n_layers)
        shard = int(self.dfly_args.anchor_shard_elems)
        dim = int(self.dfly_args.dim)
        table = _table_from_attn(idx_attn, batch, slots_t.device)
        metas, uniform = self._get_anchor_pools(kv_cache)
        if uniform is not None and slots_t.is_cuda:
            flats, seq, row, n_blocks, _, _ = uniform
            got = dfly_kernels.dfly_read_anchor_shards(
                slots_t,
                table,
                flats,
                dim=dim,
                shard_elems=shard,
                seq=seq,
                row_stride=row,
                n_blocks=n_blocks,
                from_bases=False,
                emit_bounds=False,
                validate=not graph_mode,
            )
            if got is not None:
                return got
        slots_l = (
            slots_t if slots_t.dtype == torch.long else slots_t.to(dtype=torch.long)
        )
        ends_t = slots_l + 1
        parts = []
        for layer_id in range(n_layers):
            pool = _LayerPool(DFLY_ANCHOR_TAG, metas[layer_id].group, table, shard)
            part = pool.read(slots_l, ends_t, 1, validate=not graph_mode)
            parts.append(part.squeeze(1))
        joined = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return joined[:, :dim].contiguous()

    def _clamp_embed(self, ids_2d: torch.Tensor) -> torch.Tensor:
        fused = dfly_kernels.dfly_clamp_embed(ids_2d, self.draft.embed)
        if fused is not None:
            return fused
        ids_l = ids_2d if ids_2d.dtype == torch.long else ids_2d.long()
        vocab = int(self.draft.embed.shape[0])
        clamped = torch.where(
            (ids_l >= 0) & (ids_l < vocab),
            ids_l,
            torch.zeros_like(ids_l),
        )
        return self.draft.embed_input_ids(clamped)

    @torch.inference_mode()
    def _commit_prefill_cp(
        self,
        inputs: PyModelInputs,
        attention: Dict[str, Any],
        primary: Any,
        tokens: torch.Tensor,
        features: torch.Tensor,
        write_cache_store_impl: Optional[Any] = None,
    ) -> None:
        from rtp_llm.models_py.modules.dsv41.cp import build_cp_context_for_forward

        kv_cache = self.kv_cache
        device = features.device
        chunk_len = int(tokens.numel())
        cp_info = primary.context_parallel_info
        prefix_host = primary.prefix_lengths
        prefix_dev = primary.prefix_lengths_device
        if prefix_dev is None or (
            torch.is_tensor(prefix_dev) and prefix_dev.numel() == 0
        ):
            prefix_dev = prefix_host
        cp_ctx = build_cp_context_for_forward(
            cp_info,
            int(self.dfly_args.cp_size),
            int(self.dfly_args.cp_rank),
            chunk_len,
            device,
            prefix_lengths=prefix_dev,
            prefix_lengths_host=prefix_host,
        )
        cp_plan = _build_cp_prefill_plan(cp_ctx, prefix_host)
        write_starts_req = prefix_host.reshape(-1)[: cp_plan.B_req].to(
            device=device, dtype=torch.long
        )
        full_features = hy4_cp_all_gather_full(features, cp_ctx)
        idx_attn = attention[DFLY_ANCHOR_TAG]
        if cp_plan.B_req == 1:
            self._write_anchor_shards(
                kv_cache,
                idx_attn,
                write_starts_req[:1],
                full_features.unsqueeze(0),
                graph_mode=False,
            )
        else:
            full_table = _table_from_attn(idx_attn, cp_plan.B_req, device)
            for req_b, (off, length, _, _) in enumerate(cp_plan.req_ranges):
                if length <= 0:
                    continue
                req_start = write_starts_req[req_b : req_b + 1]
                req_tbl = full_table[req_b : req_b + 1]
                req_idx_attn = _ReqAttn(
                    kv_cache_kernel_block_id_device=req_tbl,
                    kv_cache_kernel_block_id=req_tbl,
                    is_cuda_graph=False,
                )
                self._write_anchor_shards(
                    kv_cache,
                    req_idx_attn,
                    req_start,
                    full_features[off : off + length].unsqueeze(0),
                    graph_mode=False,
                )

        if self._shares_target_hy_kv:
            if write_cache_store_impl is not None:
                for layer_id in range(int(self.dfly_args.n_layers)):
                    write_cache_store_impl(layer_id)
        else:
            combo = inputs.combo_position_ids
            if combo is not None and torch.is_tensor(combo) and combo.numel() > 0:
                positions = _resolve_positions(combo, [0], chunk_len, device)
            else:
                positions = (
                    cp_ctx.global_positions.view(1, 1, chunk_len)
                    .long()
                    .expand(3, 1, chunk_len)
                )
            embeddings = self._clamp_embed(tokens.view(1, chunk_len))
            if inputs.multimodal_inputs is not None:
                self._image_plan = prepare_image_plan(inputs, device)
                try:
                    embeddings = _splice_image_rows(
                        self, embeddings, tokens, write_starts_req, chunk_len
                    )
                finally:
                    self._image_plan = None
            embeddings = embeddings * cp_ctx.local_is_real.view(1, chunk_len, 1).to(
                embeddings.dtype
            )
            cache = PagedHy4Cache(
                self.dfly_args,
                kv_cache,
                attention,
                write_starts_req,
                chunk_len,
                device,
                graph_mode=False,
                cp_plan=cp_plan,
            )
            self.draft.forward_query(
                embeddings,
                positions,
                cache,
                write_cache_store_impl=write_cache_store_impl,
            )
        if device.type == "cuda":
            dfly_kernels.clear_pending_target_topk(device)

    @torch.inference_mode()
    def forward_commit(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        """Commit target feature rows into ``dfly_anchor`` tail shards (+ seed ``hy_kv`` on prefill)."""
        del fmha_impl
        if self.kv_cache is None or self.draft is None:
            return self._empty_rows(0)
        self._require_paged_kv()
        hidden = inputs.input_hiddens
        if hidden is None or not torch.is_tensor(hidden) or hidden.numel() == 0:
            return self._empty_rows(0)
        features = hidden.reshape(-1, self.dfly_args.dim)
        if features.shape[0] == 0:
            return self._empty_rows(0)

        attention = _attention_by_tag(inputs)
        primary = next(iter(attention.values()))
        idx_attn = attention[DFLY_ANCHOR_TAG] if DFLY_ANCHOR_TAG in attention else None
        if idx_attn is None:
            raise _paged_error(
                "HY4_DFLY_ATTENTION_INPUTS",
                f"commit requires {DFLY_ANCHOR_TAG!r} in attention_inputs",
            )
        graph_mode = bool(primary.is_cuda_graph)
        is_decode_tail = bool(primary.is_target_verify)
        device = features.device
        if features.device != self.draft.embed.device:
            features = features.to(self.draft.embed.device)
            device = features.device

        if is_decode_tail:
            starts_host = primary.prefix_lengths
            batch = int(starts_host.shape[0]) if torch.is_tensor(starts_host) else 1
            if batch == 0:
                return self._empty_rows(0)
            total_rows = int(features.shape[0])
            if total_rows % batch != 0:
                raise RuntimeError(
                    f"HY4_DFLY_COMMIT_INPUT: verify rows {total_rows} not divisible by batch {batch}"
                )
            width = total_rows // batch
            starts_src = _graph_position_source(primary, True)
            if starts_src is None:
                starts_src = starts_host
            starts_raw = starts_src.reshape(-1)[:batch]
            if starts_raw.device != device:
                starts_raw = starts_raw.to(device=device)
            if starts_raw.dtype not in (torch.int32, torch.int64):
                starts_raw = starts_raw.to(dtype=torch.long)
            self._write_anchor_shards(
                self.kv_cache,
                idx_attn,
                starts_raw,
                features.view(batch, width, self.dfly_args.dim),
                graph_mode=graph_mode,
            )
            anchor_metas = None
            idx_tbl = None
            if (
                self._topk_ring is not None
                and device.type == "cuda"
                and torch.version.hip is None
            ):
                anchor_metas, _ = self._get_anchor_pools(self.kv_cache)
                if anchor_metas:
                    idx_tbl = _table_from_attn(idx_attn, batch, device)
                    dfly_kernels.commit_target_topk_to_ring(
                        self._topk_ring,
                        device,
                        starts_raw,
                        width,
                        idx_tbl,
                        anchor_metas[0].seq,
                        anchor_metas[0].n_blocks,
                        clear_pending=True,
                    )
            if not self._shares_target_hy_kv:
                ids = inputs.input_ids
                if (
                    torch.is_tensor(ids)
                    and int(ids.numel()) == total_rows
                    and len(self.draft.layers) > 0
                ):
                    flat_ids = ids.reshape(-1)
                    if flat_ids.device != device:
                        flat_ids = flat_ids.to(device=device)
                    if flat_ids.dtype not in (torch.int32, torch.int64):
                        flat_ids = flat_ids.long()
                    ids_2d = flat_ids.view(batch, width).contiguous()
                    # Decode commit seeds draft hy_kv at [anchor, p_1..p_gamma]
                    # using plain token embeddings (no slot0_fused_delta), matching
                    # prefill commit so later rounds see real KVs beyond anchor.
                    embeddings = self._clamp_embed(ids_2d)

                    starts_i64 = (
                        starts_raw
                        if starts_raw.dtype == torch.long and starts_raw.is_contiguous()
                        else starts_raw.to(dtype=torch.long).contiguous()
                    ).clamp_min(0)
                    ends_i64 = starts_i64 + width
                    cos_sin, positions = self._resolve_rope_inputs(
                        inputs.combo_position_ids,
                        starts_i64,
                        starts_i64,
                        batch,
                        width,
                        device,
                    )
                    cache = self._make_paged_query_cache(
                        attention,
                        starts_i64,
                        ends_i64,
                        width,
                        batch,
                        device,
                        graph_mode,
                    )
                    # Lookup pos = starts_i64 (lookup subtracts 1) so commit reuses
                    # Target verify's q=0 top-k snapshot just committed to ring.
                    history_snapshots = self._lookup_topk_snapshots(
                        idx_attn,
                        starts_i64 + 1,
                        batch,
                        device,
                        idx_tbl=idx_tbl,
                        anchor_metas=anchor_metas,
                    )
                    self.draft.forward_query(
                        embeddings,
                        positions,
                        cache,
                        history_snapshots=history_snapshots,
                        cos_sin=cos_sin,
                        inplace_slot0=True,
                    )
            return PyModelOutputs(features)

        ids = inputs.input_ids
        if not torch.is_tensor(ids) or ids.numel() == 0:
            raise RuntimeError(
                "HY4_DFLY_COMMIT_INPUT: prefill commit requires inputs.input_ids"
            )
        tokens = _flat_input_ids(inputs, int(features.shape[0]), device).long()
        try:
            cp_info = primary.context_parallel_info
        except AttributeError:
            cp_info = None
        cp_mask = cp_info.prefill_qkv_padding_mask if cp_info is not None else None
        write_cache_store_impl = create_hy4_prefill_cache_store_writer(
            self.kv_cache, attention
        )
        if (
            bool(self.dfly_args.cp_enabled)
            and int(self.dfly_args.cp_size) > 1
            and torch.is_tensor(cp_mask)
            and cp_mask.numel() > 0
        ):
            self._commit_prefill_cp(
                inputs,
                attention,
                primary,
                tokens,
                features,
                write_cache_store_impl=write_cache_store_impl,
            )
            return PyModelOutputs(features)
        starts_host = primary.prefix_lengths
        lengths_host = primary.input_lengths
        batch = int(starts_host.shape[0]) if torch.is_tensor(starts_host) else 1
        if batch == 0:
            return self._empty_rows(0)
        try:
            starts_src = primary.prefix_lengths_device
        except AttributeError:
            starts_src = None
        if starts_src is None or (
            torch.is_tensor(starts_src) and starts_src.numel() == 0
        ):
            starts_src = starts_host
        starts_all = (
            starts_src.reshape(-1)[:batch].to(device=device, dtype=torch.long)
            if starts_src is not None
            else torch.zeros(batch, dtype=torch.long, device=device)
        )
        combo = inputs.combo_position_ids

        if batch == 1:
            total = int(tokens.numel())
            write_starts = starts_all[:1]
            self._write_anchor_shards(
                self.kv_cache,
                idx_attn,
                write_starts,
                features.view(1, total, self.dfly_args.dim),
                graph_mode=False,
            )
            if self._shares_target_hy_kv:
                if write_cache_store_impl is not None:
                    for layer_id in range(int(self.dfly_args.n_layers)):
                        write_cache_store_impl(layer_id)
            else:
                cos_sin = None
                positions = None
                if device.type == "cuda" and self.draft.layers:
                    inv = self.draft.rope._inv_for("indexed_attention", device)
                    plane_ids = self._get_rope_plane_ids(device)
                    cos_sin = dfly_kernels.dfly_cos_sin_from_inputs(
                        combo, write_starts, 1, total, inv, plane_ids
                    )
                if cos_sin is None:
                    positions = _resolve_positions(combo, write_starts, total, device)
                embeddings = self._clamp_embed(tokens.view(1, total))
                if inputs.multimodal_inputs is not None:
                    self._image_plan = prepare_image_plan(inputs, device)
                    try:
                        embeddings = _splice_image_rows(
                            self, embeddings, tokens, write_starts, total
                        )
                    finally:
                        self._image_plan = None
                cache = PagedHy4Cache(
                    self.dfly_args,
                    self.kv_cache,
                    attention,
                    write_starts,
                    total,
                    device,
                    graph_mode=False,
                )
                self.draft.forward_query(
                    embeddings,
                    positions,
                    cache,
                    cos_sin=cos_sin,
                    inplace_slot0=True,
                    write_cache_store_impl=write_cache_store_impl,
                )
            if (
                self._topk_ring is not None
                and device.type == "cuda"
                and total > 0
                and torch.version.hip is None
            ):
                anchor_metas, _ = self._get_anchor_pools(self.kv_cache)
                if anchor_metas:
                    idx_tbl = _table_from_attn(idx_attn, 1, device)
                    dfly_kernels.commit_target_topk_to_ring(
                        self._topk_ring,
                        device,
                        write_starts[:1] + (total - 1),
                        1,
                        idx_tbl,
                        anchor_metas[0].seq,
                        anchor_metas[0].n_blocks,
                        clear_pending=True,
                    )
            return PyModelOutputs(features)

        req_lens = (
            [int(x) for x in lengths_host.reshape(-1)[:batch].tolist()]
            if torch.is_tensor(lengths_host)
            else []
        )
        if len(req_lens) != batch or sum(req_lens) != int(tokens.numel()):
            raise RuntimeError(
                f"HY4_DFLY_COMMIT_INPUT: batched prefill lengths {req_lens} != tokens {tokens.numel()}"
            )
        full_image_plan = (
            None if self._shares_target_hy_kv else prepare_image_plan(inputs, device)
        )
        anchor_metas = (
            self._get_anchor_pools(self.kv_cache)[0]
            if (
                self._topk_ring is not None
                and device.type == "cuda"
                and torch.version.hip is None
            )
            else ()
        )
        offset = 0
        for req_b, length in enumerate(req_lens):
            if length <= 0:
                continue
            req_start = starts_all[req_b : req_b + 1]
            req_feats = features[offset : offset + length].view(
                1, length, self.dfly_args.dim
            )
            req_toks = tokens[offset : offset + length]
            req_attn = {}
            for tag, entry in attention.items():
                tbl = _table_from_attn(entry, batch, device)[req_b : req_b + 1]
                req_attn[tag] = _ReqAttn(
                    kv_cache_kernel_block_id_device=tbl,
                    kv_cache_kernel_block_id=tbl,
                    is_cuda_graph=False,
                )
            self._write_anchor_shards(
                self.kv_cache,
                req_attn[DFLY_ANCHOR_TAG],
                req_start,
                req_feats,
                graph_mode=False,
            )
            if not self._shares_target_hy_kv:
                req_combo = None
                if combo is not None and torch.is_tensor(combo) and combo.numel() > 0:
                    if combo.dim() == 1 and combo.numel() == 3 * int(tokens.numel()):
                        req_combo = combo.view(-1, 3)[offset : offset + length].reshape(
                            -1
                        )
                    elif combo.dim() == 1 and combo.numel() == int(tokens.numel()):
                        req_combo = combo[offset : offset + length]
                req_pos = _resolve_positions(req_combo, req_start, length, device)
                req_emb = self._clamp_embed(req_toks.view(1, length))
                self._image_plan = _slice_image_plan(
                    full_image_plan, offset, length, device
                )
                try:
                    req_emb = _splice_image_rows(
                        self, req_emb, req_toks, req_start, length
                    )
                finally:
                    self._image_plan = None
                req_cache = PagedHy4Cache(
                    self.dfly_args,
                    self.kv_cache,
                    req_attn,
                    req_start,
                    length,
                    device,
                    graph_mode=False,
                )
                self.draft.forward_query(req_emb, req_pos, req_cache)
            if anchor_metas:
                dfly_kernels.commit_target_topk_to_ring(
                    self._topk_ring,
                    device,
                    req_start + (length - 1),
                    1,
                    req_attn[DFLY_ANCHOR_TAG].kv_cache_kernel_block_id_device,
                    anchor_metas[0].seq,
                    anchor_metas[0].n_blocks,
                    clear_pending=False,
                )
            offset += length
        if device.type == "cuda":
            dfly_kernels.clear_pending_target_topk(device)
        publish_prefill_cache_store(self.kv_cache, attention, self.dfly_args.n_layers)
        return PyModelOutputs(features)

    @torch.inference_mode()
    def forward_propose(
        self, inputs: PyModelInputs, fmha_impl: Any = None
    ) -> PyModelOutputs:
        """One batched DFLY propose step over engine-managed ``hy_kv`` &
        ``dfly_anchor`` tail shards. Zero ``.item()`` host syncs; handles
        ``batch >= 1``, idle ``batch == 0``, and CUDA Graph capture/replay."""
        del fmha_impl
        device = (
            self.draft.embed.device if self.draft is not None else torch.device("cpu")
        )
        width = self.dfly_args.query_width
        if self.kv_cache is None or self.draft is None:
            raw_ids = inputs.input_ids
            num_ids = int(raw_ids.numel()) if raw_ids is not None else 0
            n = max((num_ids + width - 1) // width, 1)
            return PyModelOutputs(
                torch.zeros(
                    (n * width, self.dfly_args.dim), dtype=torch.bfloat16, device=device
                )
            )
        self._require_paged_kv()
        ids = inputs.input_ids
        if not torch.is_tensor(ids) or ids.numel() == 0:
            return self._empty_rows(0)
        flat = ids.reshape(-1)
        if flat.device != device:
            flat = flat.to(device=device)
        if flat.dtype not in (torch.int32, torch.int64):
            flat = flat.long()
        if flat.numel() % width != 0:
            raise RuntimeError(
                f"HY4_DFLY_PROPOSE_INPUT: combo tokens {flat.numel()} not divisible by width {width}"
            )
        batch = int(flat.numel()) // width
        if batch == 0:
            return self._empty_rows(0)

        attention = _attention_by_tag(inputs)
        primary = next(iter(attention.values()))
        idx_attn = attention[DFLY_ANCHOR_TAG] if DFLY_ANCHOR_TAG in attention else None
        if idx_attn is None:
            raise _paged_error(
                "HY4_DFLY_ATTENTION_INPUTS",
                f"propose requires {DFLY_ANCHOR_TAG!r} in attention_inputs",
            )
        graph_mode = bool(primary.is_cuda_graph)

        starts_src = _graph_position_source(primary, True)
        if starts_src is None:
            starts_src = primary.prefix_lengths
        if torch.is_tensor(starts_src) and starts_src.numel() >= batch:
            raw_bases = starts_src.reshape(-1)[:batch]
            if raw_bases.device != device:
                raw_bases = raw_bases.to(device=device)
            if raw_bases.dtype not in (torch.int32, torch.int64):
                raw_bases = raw_bases.to(dtype=torch.long)
        else:
            raw_bases = torch.zeros(batch, dtype=torch.long, device=device)

        ids_2d = flat.view(batch, width)
        embeddings = None
        combined = None
        cos_sin = None
        positions = None
        starts_i64 = None
        ends_i64 = None
        idx_table_cached = None
        if raw_bases.is_cuda and device.type == "cuda" and self.draft.layers:
            _, uniform = self._get_anchor_pools(self.kv_cache)
            if uniform is not None:
                flats, seq, row, n_blocks, _, _ = uniform
                idx_table_cached = _table_from_attn(idx_attn, batch, device)
                inv = self.draft.rope._inv_for("indexed_attention", device)
                plane_ids = self._get_rope_plane_ids(device)
                preamble = dfly_kernels.dfly_propose_preamble(
                    ids_2d=ids_2d,
                    embed=self.draft.embed,
                    bases=raw_bases,
                    table=idx_table_cached,
                    pools=flats,
                    enorm=self.draft.fusion.enorm,
                    hnorm=self.draft.fusion.hnorm,
                    eps=self.draft.fusion.eps,
                    combo=inputs.combo_position_ids,
                    inv=inv,
                    plane_ids=plane_ids,
                    shard_elems=int(self.dfly_args.anchor_shard_elems),
                    seq=seq,
                    row_stride=row,
                    n_blocks=n_blocks,
                    validate=not graph_mode,
                )
                if preamble is not None:
                    embeddings, combined, cos_sin, starts_i64, ends_i64 = preamble

        if combined is not None:
            slot0_delta = self.draft.fusion.project_combined(combined)
        else:
            anchor = None
            if raw_bases.is_cuda:
                _, uniform = self._get_anchor_pools(self.kv_cache)
                if uniform is not None:
                    flats, seq, row, n_blocks, _, _ = uniform
                    if idx_table_cached is None:
                        idx_table_cached = _table_from_attn(idx_attn, batch, device)
                    read_res = dfly_kernels.dfly_read_anchor_shards(
                        raw_bases,
                        idx_table_cached,
                        flats,
                        dim=int(self.dfly_args.dim),
                        shard_elems=int(self.dfly_args.anchor_shard_elems),
                        seq=seq,
                        row_stride=row,
                        n_blocks=n_blocks,
                        from_bases=True,
                        query_width=width,
                        emit_bounds=True,
                        validate=not graph_mode,
                    )
                    if read_res is not None:
                        anchor, starts_i64, ends_i64 = read_res

            if anchor is None:
                bases = (
                    raw_bases
                    if raw_bases.dtype == torch.long
                    else raw_bases.to(dtype=torch.long)
                )
                active = bases > 0
                anchor_slots = (bases - 1).clamp_min(0)
                anchor = self._read_anchor_shards(
                    self.kv_cache, idx_attn, anchor_slots, graph_mode=graph_mode
                )
                anchor = anchor * active.view(batch, 1).to(anchor.dtype)
                starts_i64 = bases

            embeddings = self._clamp_embed(ids_2d)

            cos_sin, positions = self._resolve_rope_inputs(
                inputs.combo_position_ids,
                raw_bases,
                starts_i64,
                batch,
                width,
                device,
            )

            slot0_delta = self.draft.fusion.project(embeddings[:, 0, :], anchor)

        cache = self._make_paged_query_cache(
            attention,
            starts_i64,
            ends_i64,
            width,
            batch,
            device,
            graph_mode,
        )
        history_snapshots = self._lookup_topk_snapshots(
            idx_attn,
            starts_i64,
            batch,
            device,
            idx_tbl=idx_table_cached,
        )

        hidden = self.draft.forward_query(
            embeddings,
            positions,
            cache,
            history_snapshots=history_snapshots,
            cos_sin=cos_sin,
            slot0_fused_delta=slot0_delta,
            inplace_slot0=True,
        )
        return PyModelOutputs(hidden.reshape(-1, self.dfly_args.dim).contiguous())

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        raise RuntimeError(
            "Hy4FlashDflyModel requires the forward_propose or "
            "forward_commit entrypoint (DSpark propose role)"
        )
