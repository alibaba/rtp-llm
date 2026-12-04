# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next TpuSpmdRunner facade with native CacheStore KV wire, reuse_cache, and MTP."""
from __future__ import annotations

from dataclasses import replace
import inspect
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CACHE_DEVICE_HIDDEN, INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_COMPUTE_LM_HEAD, INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE,
    INPUT_POSITIONS, INPUT_Q_LENS, INPUT_SEQ_LENS, INPUT_SKIP_WIRE_HIDDEN, INPUT_TOKEN_IDS, MODE_DECODE,
    MODE_PREFILL, MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS, MTP_INPUT_PAIRED_HIDDENS, MTP_INPUT_SEED_HIDDENS, MTP_INPUT_SEED_TOKENS,
    MTP_INPUT_SKIP_WIRE_HIDDENS, WorkerRequestError,
)
from rtp_llm.tpu.worker.modules.base import multimodal
from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod
from rtp_llm.tpu.worker.runtime import (
    async_chain, batch_meta, distributed, kv_pools, pd_wire, runner_base, spmd_mesh, spmd_runner,
)
from rtp_llm.tpu.worker.weights import peer_clone, safetensors_io as stio, spec_bind

from . import (
    batch_types as qbt, config as qcfg, decode_rs, mtp_bridge, pd_kv_wire, pools_store, prefill_scan_weights,
    prefill_spmd, prefix_ckpt, rs_layout, slot_lifecycle, warmup_plan, weight_patterns as qwp, weights_pools as qwl,
)
from .mtp_exec import (
    DeviceQsaPools, DraftDevSeq, MTP_SEGMENT_JIT_CONFIG_KEY, MtpDeviceError, MtpSegmentJitError, Qwen38MtpFace,
    TAG_DRAFT_KV, _load_mtp_weights, _mtp_step_core, arm_mtp_if_gated, load_mtp_face_for_runner, resolve_mtp_segment_jit,
)

__all__ = [
    "DEFAULT_KV_PAGE_TOKENS", "DeviceQsaPools", "DraftDevSeq", "MTP_SEGMENT_JIT_CONFIG_KEY", "MtpDeviceError",
    "MtpSegmentJitError", "Qwen38MtpFace", "Qwen38Runner", "TAG_DRAFT_KV", "TAG_GDN_STATE", "TAG_INDEXER_K",
    "TAG_PLE_CONV", "TAG_QSA_KV", "_load_mtp_weights", "_mtp_step_core", "arm_mtp_if_gated",
    "load_mtp_face_for_runner", "resolve_mtp_segment_jit", "runner_factory",
]

DEFAULT_KV_PAGE_TOKENS = 128
TAG_GDN_STATE, TAG_QSA_KV, TAG_INDEXER_K, TAG_PLE_CONV = qcfg.TAG_GDN_STATE, qcfg.TAG_QSA_KV, qcfg.TAG_INDEXER_K, qcfg.TAG_PLE_CONV
_POOL_TAGS = (TAG_GDN_STATE, TAG_QSA_KV, TAG_INDEXER_K, TAG_PLE_CONV, TAG_DRAFT_KV)
_STATE_TAGS = pd_kv_wire._STATE_TAGS
_SLOT_STATE_SYNC_TAGS = frozenset((TAG_GDN_STATE, TAG_PLE_CONV, *_STATE_TAGS))
_MROPE_TAG_MAGIC = pd_kv_wire._MROPE_TAG_MAGIC


def _trim_mem(tag: str) -> Any:
    return stio.trim_host_memory(tag, log_prefix="qwen38-mem", include_elapsed=True)


def _mrope_positions_slice(
    raw_positions: Any, num_tokens: int, seq_lens: Sequence[int], q_lens: Sequence[int]
) -> Tuple[List[int], Optional[Tuple[Tuple[int, ...], ...]]]:
    causal = [p for i, pv in enumerate(seq_lens) for p in range(int(pv), int(pv) + int(q_lens[i]))]
    if raw_positions is None:
        return causal, None
    pos = [int(p) for p in raw_positions]
    if len(pos) == num_tokens:
        return pos, None
    if len(pos) == 3 * num_tokens:
        r0, r1, r2 = pos[0::3], pos[1::3], pos[2::3]
        if r0 == r1 == r2:
            return r0, None
        p0, p1, p2 = pos[:num_tokens], pos[num_tokens : 2 * num_tokens], pos[2 * num_tokens :]
        return (p0, None) if p0 == p1 == p2 else (causal, (tuple(r0), tuple(r1), tuple(r2)))
    raise qcfg.SegmentExecError(f"positions length {len(pos)} != num_tokens={num_tokens}")


class Qwen38Runner(spmd_runner.TpuSpmdRunner):
    name, _default_kv_tag = "qwen38_runner", "full"
    supports_kv_wire: bool = True
    supports_concurrent_kv_io: bool = True
    supports_device_lm_head: bool = True
    supports_device_sampling: bool = True
    supports_copy_blocks: bool = True
    accepts_kv_tag: bool = True
    features: Any = None
    _spmd_cfg: Any = None
    _mtp_device_obj: Any = None

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self._staged_lock = threading.RLock()
        self._rs_pool_lock = threading.RLock()
        self._plan_ready = self.weights_ready = self.mtp_enabled = self._device_ready = False
        self.model_path = self.qwen38_config = self.features = self._spmd_cfg = self._kv_override = None
        self._device_weights = self._seg_weights = self._store = self._prefill_spmd = self._decode_rs = None
        self._mtp_device_obj = self._layer_exec = self.layer_exec = self.device = self.pools = self._prefix_ckpt_obj = None
        self._host_future_token_map = self.state_slots = self.state_pool_bytes = None
        self.kv_num_blocks = self.kv_page_tokens = self.indexer_num_blocks = self.ple_conv_slots = self.draft_num_blocks = None
        self.decode_buckets, self.decode_pages_per_seq, self.devices, self.device_index = [1], 1, (), 0
        self._ple_history: Dict[int, List[int]] = {}
        self._slot_book = slot_lifecycle.make_slot_book_state()
        self._slot_cfg = slot_lifecycle.SlotLifecycleConfig(state_slots=1, enable_prefill_lru_evict=True)
        self._rec_rid_to_slot = self._slot_book.rec_rid_to_slot
        self._rec_meta = self._slot_book.rec_meta
        self._blk_to_slot = self._slot_book.blk_to_slot
        self._slot_blks = self._slot_book.slot_blks
        self._slot_bt = self._slot_book.slot_bt
        self._staged: Dict[str, Dict[Any, Any]] = {t: {} for t in _STATE_TAGS}
        self._preserve_unstaged_slots: Set[int] = set()
        self._partial_unstaged_missing: Dict[int, Set[str]] = {}
        self._lm_head_repl: Dict[int, Any] = {}
        self._keep_scan_pack_for_peer: bool = False
        self.prefix_tap_spec = prefix_ckpt.AsyncPrefixTapSpec(enabled=False)

    reuse_cache = property(lambda s: bool(batch_meta.resolve_flag(s.config, "reuse_cache", default=False).value))
    page_size = property(lambda s: int(s.kv_page_tokens) if s.kv_page_tokens is not None else DEFAULT_KV_PAGE_TOKENS)
    tp_size = property(lambda s: max(int(s._spmd_cfg.prefill_tp_size), int(s._spmd_cfg.decode_tp_size)) if s._spmd_cfg is not None else int((s.config["tp_size"] if "tp_size" in s.config else None) or 1))

    @property
    def kv(self) -> Any:
        return self._kv_override if self._kv_override is not None else self.pools

    @kv.setter
    def kv(self, value: Any) -> None:
        self._kv_override = value

    @property
    def prefix_ckpt(self) -> prefix_ckpt.Qwen38PrefixCkptStore:
        if self._prefix_ckpt_obj is None:
            raw_max = self.config["prefix_ckpt_max_entries"] if "prefix_ckpt_max_entries" in self.config else None
            self._prefix_ckpt_obj = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=(int(raw_max) if raw_max is not None else 512))
        return self._prefix_ckpt_obj

    def init_plan(self) -> None:
        if type(mp := (self.config["model_path"] if "model_path" in self.config else None)) is not str or not mp:
            raise ValueError("init config requires model_path (str)")
        self.model_path, cfg = mp, qcfg.Qwen38FlashNextConfig.from_checkpoint(mp)
        if (hack := (self.config["hack_layer_num"] if "hack_layer_num" in self.config else None)) is not None:
            if type(hack) is not int or not (1 <= hack <= cfg.num_hidden_layers):
                raise ValueError(f"hack_layer_num out of [1, {cfg.num_hidden_layers}]: {hack!r}")
            if hack < cfg.num_hidden_layers:
                cfg = replace(cfg, num_hidden_layers=hack, layer_types=cfg.layer_types[:hack], ple_layer_ids=tuple(p for p in cfg.ple_layer_ids if p <= hack) or (1,))
                cfg.validate()
        self.qwen38_config, self.features = cfg, qcfg.parse_init_config(self.config)
        self._spmd_cfg = qcfg.parse_spmd_config(self.config, segment_rs=self.features.segment_rs, segment_rs_ep=bool(self.features.segment_rs_ep))
        self.mtp_enabled = cfg.mtp_num_hidden_layers > 0 and self.features.mtp_num_blocks is not None
        if type(raw := (self.config["pools"] if "pools" in self.config else None)) is not dict or sorted(set(raw) - set(_POOL_TAGS)) or any(t not in raw or raw[t] is None for t in _POOL_TAGS):
            raise ValueError(f"invalid or incomplete pools dict: {raw!r}")
        pm = {t: (raw[t] if type(raw[t]) is dict else {"value": raw[t]}) for t in _POOL_TAGS}
        pf = runner_base.positive_pool_field
        self.state_slots = pf(TAG_GDN_STATE, "slots", pm[TAG_GDN_STATE]["slots"] if "slots" in pm[TAG_GDN_STATE] else None)
        self.kv_num_blocks = pf(TAG_QSA_KV, "num_blocks", pm[TAG_QSA_KV]["num_blocks"] if "num_blocks" in pm[TAG_QSA_KV] else None)
        self.kv_page_tokens = pf(TAG_QSA_KV, "page_size", pm[TAG_QSA_KV]["page_size"] if "page_size" in pm[TAG_QSA_KV] else None, DEFAULT_KV_PAGE_TOKENS)
        self.indexer_num_blocks = pf(TAG_INDEXER_K, "num_blocks", pm[TAG_INDEXER_K]["num_blocks"] if "num_blocks" in pm[TAG_INDEXER_K] else None)
        self.ple_conv_slots = pf(TAG_PLE_CONV, "slots", pm[TAG_PLE_CONV]["slots"] if "slots" in pm[TAG_PLE_CONV] else None)
        self.draft_num_blocks = pf(TAG_DRAFT_KV, "num_blocks", pm[TAG_DRAFT_KV]["num_blocks"] if "num_blocks" in pm[TAG_DRAFT_KV] else None)
        self.state_pool_bytes = cfg.state_pool_bytes(self.state_slots)
        self._slot_cfg = slot_lifecycle.SlotLifecycleConfig(state_slots=int(self.state_slots), enable_prefill_lru_evict=True)
        async_tap = bool(
            self.reuse_cache
            and int(self.kv_page_tokens) >= 64
            and batch_meta.resolve_flag(self.config, "async_prefix_tap", default=bool(self._spmd_cfg.spmd_prefill_active)).value
        )
        self.prefix_tap_spec = prefix_ckpt.AsyncPrefixTapSpec(
            enabled=async_tap, page_size=int(self.kv_page_tokens),
            stride_pages=int((self.config["prefix_ckpt_stride_pages"] if "prefix_ckpt_stride_pages" in self.config else None) or 8), chunk_size_gdn=64,
        )
        self._init_async_runner(self.config, chain_name="qwen38_async_chain", capacity=int(self.state_slots or 64), row_width=max(1, int(cfg.mtp_num_hidden_layers) + 1), reset_fn=self._on_async_reset_cb)
        if any((self.features.decode_jit, self.features.prefill_jit, self.features.segment_jit, self.features.segment_rs)):
            self.decode_buckets, rp, max_pos = list(self.features.decode_buckets), cfg.rope_parameters, int(cfg.max_position_embeddings)
            if str(rp["rope_type"] if "rope_type" in rp else "default") == "yarn":
                max_pos = max(max_pos, int(float(rp["original_max_position_embeddings"]) * float(rp["factor"])))
            cap_toks = min(int(self.kv_num_blocks) * int(self.kv_page_tokens), max_pos)
            self.decode_pages_per_seq = int(self.features.decode_pages_per_seq or max(1, -(-cap_toks // int(self.kv_page_tokens))))
            self._arm_compile_cache(model_dir=mp, buckets=self.decode_buckets, pages_per_seq=self.decode_pages_per_seq, num_layers=cfg.num_hidden_layers, page_size=self.kv_page_tokens, num_pages=self.kv_num_blocks)
        self._plan_ready = True

    def init(self) -> None:
        distributed.ensure_jax_distributed_initialized(self.config if type(self.config) is dict else None)
        if not self._plan_ready:
            self.init_plan()
        assert self.qwen38_config is not None and self.features is not None and self.model_path is not None
        self.devices = pools_store.attach_device_section(self)
        spmd = qcfg.parse_spmd_config(self.config, segment_rs=self.features.segment_rs, segment_rs_ep=bool(self.features.segment_rs_ep), visible_devices=len(self.devices))
        self._spmd_cfg, self._device_ready, self._pd_adapter = spmd, True, None
        spmd_init = bool(spmd.spmd_prefill_active or spmd.dp_decode_rs is not None or spmd.aot_dispatch or spmd.enable_cuda_graph)
        pf_on = bool(spmd.spmd_prefill_active and not spmd.is_pd_decode)
        rs_init = bool(spmd.dp_decode_rs is not None and not spmd.is_pd_prefill and (spmd.aot_dispatch or spmd.enable_cuda_graph))
        defer_ple = bool(self.features.ple_placement == "tpu" and spmd_init and (pf_on or rs_init))
        fp8_w, proj_m, q_mode = bool(self.features.fp8_weights), bool(self.features.projection_merged), self.qwen38_config.quant_mode
        dense_fp8, ple_dt = qcfg.resolve_dense_fp8_weights(self.features, self.qwen38_config), qcfg.resolve_ple_dtype(self.features, self.qwen38_config)
        all_devs = spec_bind.require_worker_jax()[0].devices()
        pub_key = (
            peer_clone.make_peer_key(self.model_path, self.qwen38_config.num_hidden_layers, fp8_w, int(spmd.prefill_ep_size), proj_m, quant_mode=q_mode, dense_fp8_weights=dense_fp8, ple_dtype=ple_dt)
            if (pf_on and qwp.has_checkpoint_shards(self.model_path) and spmd.prefill_ep_size > 1 and spmd.prefill_tp_size == 1 and len(all_devs) >= 2 * len(self.devices))
            else None
        )
        self._keep_scan_pack_for_peer = bool(pub_key is not None)
        pub_ev = peer_clone.begin_peer_publish(pub_key) if pub_key is not None else None
        try:
            if qwp.has_checkpoint_shards(self.model_path):
                verify = bool(self.config["verify_weights"] if "verify_weights" in self.config else False)
                cloned = (
                    qwl.try_clone_qwen38_peer(self.model_path, self.qwen38_config, target_devs=self.devices, fp8_weights=fp8_w, ep_sz=int(spmd.dp_decode_rs), projection_merged=proj_m, ple_placement=self.features.ple_placement, defer_tpu_ple=defer_ple, verify=verify, quant_mode=q_mode, dense_fp8_weights=dense_fp8, ple_dtype=ple_dt)
                    if (spmd.is_pd_decode and rs_init and not verify and spmd.dp_decode_ep and spmd.dp_decode_rs is not None)
                    else None
                )
                self._device_weights = cloned if cloned is not None else qwl.load_qwen38_device_weights(self.model_path, self.qwen38_config, devices=self.devices, init_cfg_map=self.config, verify=verify, defer_tpu_ple=defer_ple)
                self.weights_ready = self._weights_ready = True
            else:
                self._device_weights, self.weights_ready, self._weights_ready = None, False, False
            if self.weights_ready and spmd_init:
                self._ensure_executors()
                pub_ev = warmup_plan.run_runner_spmd_warmup(
                    self, spmd, defer_ple=defer_ple, trim_fn=_trim_mem,
                    pub_key=pub_key, pub_ev=pub_ev, peer_clone_mod=peer_clone,
                )
            elif self.weights_ready and self._device_weights is not None:
                self._device_weights.materialize_tpu_ple()
        finally:
            if pub_key is not None and pub_ev is not None:
                peer_clone.finish_peer_publish(pub_key, pub_ev)
        armed = arm_mtp_if_gated(self)
        if self.mtp_enabled and self.weights_ready and (armed or self._mtp_device_face()):
            (self._mtp_device_obj if armed else self._mtp_face()).release_host_lm_head()
        warmup_plan.prewarm_runner_future_map(self)
        _trim_mem("after_init")
        distributed.sync_global_devices_if_multihost("qwen38_init_device_ready")

    def _ple_prefix(self, slot: int, fresh: bool = False) -> Any:
        if fresh or not (hist := (self._ple_history[int(slot)] if int(slot) in self._ple_history else None)):
            return None
        return qbt._np().asarray(hist[-(self.qwen38_config.ngram_size - 1) :], dtype=qbt._np().int64)

    def _sync_layer_exec(self) -> None:
        self._layer_exec = self.layer_exec = self._decode_rs.layer_exec if self._decode_rs is not None else (self._prefill_spmd.layer_exec if self._prefill_spmd is not None else None)

    def _warmup_long_pps(self) -> Tuple[int, ...]:
        raw = self.config["decode_warmup_long_pps"] if "decode_warmup_long_pps" in self.config else None
        if raw is not None:
            vals = raw if type(raw) in (list, tuple, set) else (raw,)
            return tuple(int(v) for v in vals if int(v) > 64)
        if self.features is not None and self.features.decode_pages_per_seq is not None and int(self.features.decode_pages_per_seq) > 64:
            return (int(self.features.decode_pages_per_seq),)
        return ()

    def _ensure_decode_rs(self) -> Any:
        if self._decode_rs is None:
            spmd, f = self._spmd_cfg, self.features
            n_rs = max(1, int(spmd.dp_decode_rs or f.segment_rs or 1))
            self._decode_rs = decode_rs.Qwen38RegimeSDecode(
                self.qwen38_config, self._store, self._seg_weights, self._ple_prefix, n=n_rs,
                kv_num_blocks=int(self.kv_num_blocks), page_tokens=int(self.kv_page_tokens),
                state_slots=int(self.state_slots), ple_slots=int(self.ple_conv_slots),
                ep=(bool(spmd.dp_decode_ep) if spmd.dp_decode_rs is not None else (bool(f.segment_rs_ep) if n_rs >= 2 else False)),
                native_pool=bool(f.segment_rs_pool), moe_chunk=f.moe_chunk, buckets=f.segment_jit_buckets,
                aot_on=bool(spmd.aot_dispatch), cuda_graph_on=bool(spmd.enable_cuda_graph), devices=self.devices,
                dense_fp8_weights=qcfg.resolve_dense_fp8_weights(f, self.qwen38_config),
                ple_history=self._ple_history,
                warmup_long_pps=self._warmup_long_pps(),
            )
            self._sync_layer_exec()
        return self._decode_rs

    def _ensure_executors(self) -> None:
        if self._store is not None:
            return
        if not self._device_ready or self._device_weights is None:
            raise RuntimeError("Qwen38Runner execution requires init() with device weights")
        jax, _, jnp = spec_bind.require_worker_jax()
        self._seg_weights = qwl.DeviceLeafSegmentWeights(self._device_weights, self.qwen38_config, projection_merged=bool(self.features.projection_merged))
        self._store = pools_store.Qwen38PoolStore(
            self.qwen38_config, jnp, state_slots=int(self.state_slots), ple_slots=int(self.ple_conv_slots),
            kv_num_blocks=int(self.kv_num_blocks), page_tokens=int(self.kv_page_tokens),
            arrays=pools_store.adopt_device_pools(self.pools, self.qwen38_config, jax.device_put, self._seg_weights.device_of, jax_mod=jax),
            put=jax.device_put, device_of=self._seg_weights.device_of, qsa_fp8_kv=bool(self.features.fp8_kv), jax_mod=jax,
            mesh=(self.pools.mesh if self.pools is not None else None),
            pool_axis=(self.pools.pool_axis if self.pools is not None else None),
        )
        if not self._spmd_cfg.is_pd_decode:
            ckpt_obj = self.prefix_ckpt if self.reuse_cache else None

            def _on_prefill_scan_pack(sc: peer_clone.SpmdScanWeightsPack, pf_layers: Sequence[Any]) -> bool:
                if not self._spmd_cfg.is_pd_prefill:
                    self._ensure_decode_rs()
                self._release_unstacked_moe_buffers(early_for_shared_rs=True, scan_pack=sc, prefill_layers=pf_layers)
                return bool(not self._keep_scan_pack_for_peer and (self._spmd_cfg.is_pd_prefill or not self._rs_can_share_scan_pack(sc)))

            drop_default = bool(self._spmd_cfg.is_pd_prefill and not self._keep_scan_pack_for_peer)
            self._prefill_spmd = prefill_spmd.Qwen38SpmdPrefill(
                self.qwen38_config, self._seg_weights, self._store, self._spmd_cfg, devices=self.devices,
                dense_fp8_weights=qcfg.resolve_dense_fp8_weights(self.features, self.qwen38_config),
                history=self._ple_history, prefix_ckpt_store=ckpt_obj, tap_spec=self.prefix_tap_spec,
                on_scan_pack_built=_on_prefill_scan_pack, drop_scan_cache=drop_default, keep_scanned_layer_w=False,
            )
            self._prefill_spmd._runner_pools = self.pools
        if not self._spmd_cfg.is_pd_prefill:
            self._ensure_decode_rs()
        self._sync_layer_exec()

    def _refresh_ple_lookups(self) -> None:
        if self._seg_weights is None or self.qwen38_config is None:
            return
        self._seg_weights._lookups.clear()
        ple_set = set(self.qwen38_config.ple_layers)
        for lw in (*(self._prefill_spmd._layers if self._prefill_spmd is not None else ()), *(self._decode_rs._layers if self._decode_rs is not None else ())):
            if lw.idx in ple_set:
                lw.ple_lookup = self._seg_weights.lookup(lw.idx)
        if self._prefill_spmd is not None:
            self._prefill_spmd.refresh_ple_tables()
        if self._decode_rs is not None:
            self._decode_rs.refresh_ple_tables()

    def _rs_can_share_scan_pack(self, sc: peer_clone.SpmdScanWeightsPack) -> bool:
        rs = self._decode_rs
        if rs is None or rs._disengages or rs._mesh is None:
            return False
        exp_ep = rs._n if rs._ep_active else 1
        return bool(
            int(sc.ep_sz) == exp_ep and int(sc.tp_sz) == 1
            and sc.dev_key == tuple(spmd_mesh.device_id(d, i) for i, d in enumerate(rs._mesh.devices.flat))
        )

    def _release_unstacked_moe_buffers(
        self, *, early_for_shared_rs: bool = False,
        scan_pack: Optional[peer_clone.SpmdScanWeightsPack] = None,
        prefill_layers: Optional[Sequence[Any]] = None,
    ) -> None:
        dw, pf, rs = self._device_weights, self._prefill_spmd, self._decode_rs
        rs_ready = bool(rs is not None and not rs._disengages and rs.weights_ready())
        sc = scan_pack if scan_pack is not None else (None if dw is None else (pf._scan_pack if pf is not None else (rs.scan_pack() if rs_ready and rs is not None else None)))
        if dw is None or type(sc) is not peer_clone.SpmdScanWeightsPack or not sc.pre_stacked or not sc.c_stack:
            return
        pf_layers = prefill_layers if prefill_layers is not None else (pf._layers if pf is not None else ())
        if (pf is not None or prefill_layers is not None) and rs is not None and not rs_ready and not (
            early_for_shared_rs and self._rs_can_share_scan_pack(sc)
        ):
            return
        if pf is None and prefill_layers is None and sc.embed_bf16 is None and rs is not None and rs.embed_bf16() is not None:
            sc.embed_bf16 = rs.embed_bf16()
        dw._prestacked_scan_pack, empty_u8, released = sc, qbt._np().empty((0,), qbt._np().uint8), False
        dead_bufs: List[Any] = []
        for lyr, b in list(dw._experts.items()):
            if int(b.w13.size) > 0 or int(b.w2.size) > 0:
                dead_bufs.extend((b.w13, b.w2, b.w13_scale, b.w2_scale))
                dw._experts[lyr], released = replace(b, w13=empty_u8, w2=empty_u8, w13_scale=None, w2_scale=None), True
        for lw in (*pf_layers, *(rs._layers if rs is not None else ())):
            if lw.bound is not None:
                dead_bufs.extend((lw.bound.w13_q, lw.bound.w2_q, lw.bound.w13_scale, lw.bound.w2_scale))
                lw.bound, released = None, True
        if dead_bufs:
            prefill_scan_weights.delete_jax_arrays(dead_bufs)
        if released:
            _trim_mem("after_release_moe")

    def state(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "runner": self.name, "model_path": (self.config["model_path"] if "model_path" in self.config else None), "plan_ready": bool(self._plan_ready),
            "weights_ready": bool(self.weights_ready), "mtp_enabled": bool(self.mtp_enabled), "reuse_cache": bool(self.reuse_cache),
            "supports_device_lm_head": True, "supports_device_sampling": True,
            "features": self.features.as_dict() if self.features is not None else None, "pending": [],
        }
        if self.mtp_enabled and self.qwen38_config is not None:
            out.update({"mtp_exec_face": "device", "mtp_face_ready": self._mtp_device_obj is not None, "mtp_face_pages": self.draft_num_blocks, "aux_hidden_width": int(self.qwen38_config.hc_dim)})
        if self.qwen38_config is not None:
            out["config"] = self.qwen38_config.summary()
        self._compile_cache_state_panel(out)
        self._async_state_panel(out)
        qcfg.runner_parallel_extras(self, out)
        if self.pools is not None:
            out["device_pools"] = self.pools.summary()
        if self._device_weights is not None:
            out["weights"] = self._device_weights.summary()
        if self.state_slots is not None:
            out["pools"] = {
                TAG_GDN_STATE: {"slots": self.state_slots, "bytes": self.state_pool_bytes},
                TAG_QSA_KV: {"num_blocks": self.kv_num_blocks, "page_tokens": self.kv_page_tokens},
                TAG_INDEXER_K: {"num_blocks": self.indexer_num_blocks}, TAG_PLE_CONV: {"slots": self.ple_conv_slots},
                TAG_DRAFT_KV: {"num_blocks": self.draft_num_blocks},
            }
        if lc := {k: v.layer_exec.stats() for k, v in (("prefill", self._prefill_spmd), ("decode", self._decode_rs), ("mtp", self._mtp_device_obj)) if v is not None and v.layer_exec is not None}:
            out["layer_compile"] = lc
        if self._prefill_spmd is not None:
            out["prefill_spmd"] = self._prefill_spmd.stats()
        return out

    def _apply_host_subst(self, inputs: Dict[str, Any]) -> Tuple[Dict[str, Any], Any]:
        sub, raw = self.token_substitutor, (inputs[INPUT_TOKEN_IDS] if INPUT_TOKEN_IDS in inputs else None)
        if sub is None or not sub.enabled or not raw or not any(int(t) < 0 for t in raw):
            return inputs, None
        hmap = self._host_future_token_map
        if hmap is None and self._future_token_ids_map is not None:
            if self.qwen38_config is not None and self.qwen38_config.ple_layers:
                hmap = spmd_mesh.to_host_np(None, self._future_token_ids_map, dtype=qbt._np().int32)
            else:
                return inputs, self._future_token_ids_map
        if hmap is None:
            return inputs, None
        return {**inputs, INPUT_TOKEN_IDS: [int(hmap[min(-int(t), int(hmap.shape[0]) - 1)]) if int(t) < 0 else int(t) for t in raw]}, None

    def _slice_last_token(self, sample: Any, inputs: Mapping[str, Any], meta: async_chain.ForwardMeta) -> Tuple[Any, async_chain.ForwardMeta]:
        np, n_rows = qbt._np(), int(meta.total_tokens)
        lt_idx = batch_meta.last_token_indices(inputs, n_rows)
        if not lt_idx or len(lt_idx) >= n_rows:
            return sample, meta
        if int(sample.shape[0]) == len(lt_idx):
            return sample, replace(meta, total_tokens=len(lt_idx), bucket_rows=len(lt_idx))
        if type(sample) is np.ndarray:
            sample = sample[np.asarray(lt_idx, np.int64)]
        else:
            sample = batch_meta.maybe_slice_last_token_device(sample, inputs, total_rows=n_rows)
        return sample, replace(meta, total_tokens=len(lt_idx), bucket_rows=len(lt_idx))

    def _build_segment_batch(self, inputs: Mapping[str, Any], mode: str) -> qbt.SegmentBatch:
        toks, slens, cu_q = [int(t) for t in inputs[INPUT_TOKEN_IDS]], [int(s) for s in inputs[INPUT_SEQ_LENS]], [int(c) for c in inputs[INPUT_CU_SEQLENS]]
        qlens = [int(q) for q in inputs[INPUT_Q_LENS]] if (INPUT_Q_LENS in inputs and inputs[INPUT_Q_LENS] is not None) else [cu_q[i + 1] - cu_q[i] for i in range(len(slens))]
        pos_1d, rope_from_pos = _mrope_positions_slice(inputs[INPUT_POSITIONS] if INPUT_POSITIONS in inputs else None, len(toks), slens, qlens)
        mrope_arr = multimodal.parse_mrope_positions(inputs, len(toks))
        rope_pos = tuple(tuple(int(v) for v in row) for row in mrope_arr.tolist()) if mrope_arr is not None else rope_from_pos
        mm_feats, mm_locs = multimodal.decode_mm_features(inputs)
        text_mask, mm_extra, raw_pc = multimodal.parse_text_tokens_mask(inputs, len(toks)), multimodal.decode_mm_extra_input(inputs), (inputs["prefill_chunk"] if "prefill_chunk" in inputs else None)
        pc_ov = None if raw_pc in (None, 0, False, "", "0") else qcfg._pos_int(raw_pc, "prefill_chunk")
        is_part = bool(("is_partial_batch" in inputs and inputs["is_partial_batch"]) or ("partial_batch" in inputs and inputs["partial_batch"]))
        return qbt.SegmentBatch(
            tuple(toks), tuple(pos_1d), tuple(slens), tuple(qlens), tuple(cu_q),
            tuple(tuple(int(b) for b in r) for r in inputs[INPUT_BLOCK_TABLES]), mode,
            prefill_chunk_override=pc_ov, partial_batch=is_part,
            rope_positions=rope_pos, mm_features=(tuple(mm_feats) if mm_feats else None),
            mm_feature_locs=(tuple(mm_locs) if mm_feats else None), text_tokens_mask=(tuple(text_mask) if text_mask is not None else None),
            mm_extra_input=(tuple(tuple(x) for x in mm_extra) if mm_extra else None),
        )

    def _drop_verify_slots(self, slots: Sequence[int]) -> None:
        if self._decode_rs is not None and slots:
            self._decode_rs._verify_rb.drop_slots(slots)

    def _alloc_rec_slot(
        self,
        extra: Sequence[int] | Set[int],
        *,
        allow_lru_evict: bool = True,
        rank_range: Optional[Tuple[int, int]] = None,
    ) -> int:
        sl, evicted = slot_lifecycle.alloc_rec_slot(
            self._slot_book, self._slot_cfg, set(extra),
            allow_lru_evict=allow_lru_evict, ple_history=self._ple_history, rank_range=rank_range,
        )
        if evicted:
            self._drop_verify_slots(evicted)
            if self._store is not None:
                for ev in evicted:
                    self._store.zero_slot(int(ev))
        return sl

    def _bind_slot_blocks(self, sl: int, tails: Mapping[str, int], *, fresh: bool = False) -> None:
        evicted = slot_lifecycle.bind_slot_blocks(self._slot_book, sl, tails, fresh=fresh, ple_history=self._ple_history)
        if evicted:
            self._drop_verify_slots(evicted)

    def _unbind_slot(self, sl: int) -> None:
        slot_lifecycle.unbind_slot(self._slot_book, sl, ple_history=self._ple_history)
        self._drop_verify_slots((int(sl),))

    def _resolve_slots(
        self, inputs: Mapping[str, Any], batch: qbt.SegmentBatch
    ) -> Tuple[List[int], List[Optional[str]], List[Dict[str, int]], Set[int], bool]:
        with self._staged_lock:
            return self._resolve_slots_locked(inputs, batch)

    def _find_l1_slot_for_row(self, cbt: Any, row_idx: int, batch: qbt.SegmentBatch, used: Set[int], *, is_dec: bool, exclude_tags: Set[str], allow_used: bool) -> Optional[int]:
        return slot_lifecycle.find_l1_slot_for_row(self._slot_book, _STATE_TAGS, cbt, row_idx, batch.block_tables[row_idx], int(batch.seq_lens[row_idx]), used, is_dec=is_dec, exclude_tags=exclude_tags, allow_used=allow_used, cbt_candidates_fn=pd_kv_wire._cbt_candidates)

    def _copy_unstaged_from_slot(self, src_sl: int, dst_sl: int, staged_tags: Set[str]) -> bool:
        return slot_lifecycle.copy_unstaged_from_slot(self, src_sl, dst_sl, staged_tags, qbt._np())

    def _resolve_slots_locked(
        self, inputs: Mapping[str, Any], batch: qbt.SegmentBatch
    ) -> Tuple[List[int], List[Optional[str]], List[Dict[str, int]], Set[int], bool]:
        spmd, f = self._spmd_cfg, self.features
        n_rs = max(1, int((spmd.dp_decode_rs if spmd is not None and spmd.dp_decode_rs is not None else None) or (f.segment_rs if f is not None else None) or 1))
        if n_rs >= 2:
            kv_nb, pt = int(self.kv_num_blocks), int(self.kv_page_tokens)
            if kv_nb < n_rs or kv_nb % n_rs != 0:
                raise async_chain.PreEnqueueError(f"qwen38 dp_size={n_rs} requires kv_num_blocks={kv_nb} divisible by n_rs")
            seq_ranks = spmd_mesh.resolve_dp_seq_ranks(
                batch.block_tables,
                [int(x) for x in batch.seq_lens],
                [int(x) for x in batch.q_lens],
                pt,
                n_rs,
                kv_nb // n_rs,
                num_blocks=kv_nb,
                exc_type=async_chain.PreEnqueueError,
            )
            spr = int(self.state_slots) // n_rs
        else:
            seq_ranks = [0] * len(batch.seq_lens)
            spr = 0
        rids: List[Any] = list(batch_meta.explicit_row_request_ids(inputs))
        by_tag, cbt = self.resolve_tail_blocks(inputs, _STATE_TAGS, len(batch.seq_lens)), (inputs[INPUT_CACHE_BLOCK_TABLES] if INPUT_CACHE_BLOCK_TABLES in inputs else None)
        cbt_present = type(cbt) is dict and bool(cbt)
        raw_tails = [{t: int(b) for t in _STATE_TAGS if (b := by_tag[t][s]) is not None} for s in range(len(batch.seq_lens))]
        if (not cbt_present) and (not rids or all(r is None for r in rids)):
            return [i + 1 for i in range(len(batch.seq_lens))], [], raw_tails, set(), False

        is_part = bool(("is_partial_batch" in inputs and inputs["is_partial_batch"]) or ("partial_batch" in inputs and inputs["partial_batch"]))
        is_dec = str(inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE) == MODE_DECODE or bool(INPUT_IS_TARGET_VERIFY in inputs and inputs[INPUT_IS_TARGET_VERIFY])
        if (not is_part) and is_dec and rids and all(r is not None for r in rids):
            delta = slot_lifecycle.gc_inactive_slots(
                self._slot_book, is_partial=False, is_decode_like=True, rids=rids, slots=(),
                cbt_present=False, ple_history=self._ple_history,
            )
            self._drop_verify_slots(delta.unbound_slots)

        used: Set[int] = set()
        slots, rkeys, row_tails, fzero, any_mat = [], [], [], set(), False
        if "_partial_unstaged_missing" in dir(self):
            self._partial_unstaged_missing.clear()
        for s in range(len(batch.seq_lens)):
            rid, fresh = (rids[s] if s < len(rids) else None), (int(batch.seq_lens[s]) == 0)
            rk, sl = (str(rid) if rid is not None else None), None
            r_s = seq_ranks[s]
            rrange = (max(1, r_s * spr), (r_s + 1) * spr) if (n_rs >= 2 and spr >= 2) else None
            tails, has_staged = pd_kv_wire.resolve_row_state_blocks(
                self, inputs, s, raw_tails[s], fresh=fresh, is_decode=is_dec, rid_key=rk,
            )
            row_tails.append(tails)
            rkeys.append(rk)
            if has_staged:
                staged_tags = pd_kv_wire.row_staged_tags(self, inputs, s, tails)
                sl_prev = (self._rec_rid_to_slot[rk] if rk in self._rec_rid_to_slot else None) if rk is not None else None
                if sl_prev is not None and rrange is not None and not (rrange[0] <= int(sl_prev) < rrange[1]):
                    raise async_chain.PreEnqueueError(f"qwen38 seq {s} slot={sl_prev} outside rank {r_s} range [{rrange[0]},{rrange[1]})")
                sl_l1 = sl_prev if (sl_prev is not None and sl_prev not in used) else None
                if sl_l1 is None and not fresh:
                    sl_l1 = self._find_l1_slot_for_row(cbt, s, batch, used, is_dec=is_dec, exclude_tags=staged_tags, allow_used=True)
                    if sl_l1 is not None and rrange is not None and not (rrange[0] <= int(sl_l1) < rrange[1]):
                        raise async_chain.PreEnqueueError(f"qwen38 seq {s} slot={sl_l1} outside rank {r_s} range [{rrange[0]},{rrange[1]})")
                copied_l1 = False
                if sl_l1 is not None and sl_l1 not in used:
                    sl = sl_l1
                else:
                    extra_used = (used | {sl_l1}) if sl_l1 is not None else used
                    sl = self._alloc_rec_slot(extra_used, allow_lru_evict=True, rank_range=rrange)
                    if sl_l1 is not None:
                        copied_l1 = self._copy_unstaged_from_slot(sl_l1, sl, staged_tags)
                inherited_l1 = (sl_l1 is not None) and (sl == sl_l1 or copied_l1)
                if "_preserve_unstaged_slots" in dir(self):
                    self._preserve_unstaged_slots.add(int(sl)) if inherited_l1 else self._preserve_unstaged_slots.discard(int(sl))
                mat = pd_kv_wire.materialize_staged(self, sl, tails, inputs, s)
                if "_preserve_unstaged_slots" in dir(self):
                    self._preserve_unstaged_slots.discard(int(sl))
                if "_partial_unstaged_missing" in dir(self):
                    missing_tags = set(_STATE_TAGS) - staged_tags
                    if (not inherited_l1) and missing_tags:
                        self._partial_unstaged_missing[int(sl)] = missing_tags
                    else:
                        self._partial_unstaged_missing.pop(int(sl), None)
                any_mat, cont = (any_mat | mat or copied_l1), (mat or sl_prev is not None or inherited_l1)
            else:
                sl = (self._rec_rid_to_slot[rk] if rk in self._rec_rid_to_slot else None) if rk is not None else None
                if sl is None and not fresh:
                    sl = self._find_l1_slot_for_row(cbt, s, batch, used, is_dec=is_dec, exclude_tags=set(), allow_used=False)
                if sl is not None and rrange is not None and not (rrange[0] <= int(sl) < rrange[1]):
                    if fresh:
                        sl = None
                    else:
                        raise async_chain.PreEnqueueError(f"qwen38 seq {s} slot={sl} outside rank {r_s} range [{rrange[0]},{rrange[1]})")
                cont = (not fresh) and sl is not None
                if sl is None or (fresh and sl in used):
                    sl = self._alloc_rec_slot(used, allow_lru_evict=True, rank_range=rrange)
                    self._unbind_slot(sl)
                elif fresh:
                    self._ple_history.pop(sl, None)
            if rk is not None:
                self._rec_rid_to_slot[rk] = sl
            if tails:
                self._bind_slot_blocks(sl, tails, fresh=fresh)
            slot_lifecycle.touch_slot(self._slot_book, sl, is_prefill=(not is_dec))
            used.add(sl)
            slots.append(sl)
            if not cont and not fresh:
                fzero.add(sl)
        if (not is_part) and is_dec and cbt_present and (not rids or any(r is None for r in rids)):
            delta = slot_lifecycle.gc_inactive_slots(
                self._slot_book, is_partial=False, is_decode_like=True, rids=(), slots=slots,
                cbt_present=True, ple_history=self._ple_history,
            )
            self._drop_verify_slots(delta.unbound_slots)
        if any_mat and self._store is not None and self.pools is not None:
            with self._rs_pool_lock:
                self._sync_slot_state_pools()
        return slots, rkeys, row_tails, fzero, True

    def forward_dispatch(self, inputs: Dict[str, Any]) -> Tuple[Any, async_chain.ForwardMeta]:
        is_tv = bool(INPUT_IS_TARGET_VERIFY in inputs and inputs[INPUT_IS_TARGET_VERIFY])
        mode = MODE_DECODE if is_tv else str(inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE)
        is_pd_decode = bool(self._spmd_cfg is not None and self._spmd_cfg.is_pd_decode)
        if not is_tv and not is_pd_decode and (
            prefix_ckpt.should_split_at_page_boundary(self, inputs, mode) or (
                self.reuse_cache and mode == MODE_PREFILL and int(self.kv_page_tokens) < 64
                and prefix_ckpt.has_block_boundary_crossing(inputs[INPUT_SEQ_LENS] if INPUT_SEQ_LENS in inputs else (), inputs[INPUT_CU_SEQLENS] if INPUT_CU_SEQLENS in inputs else (), int(self.kv_page_tokens), mode=mode)
            )
        ):
            inputs_sub, _ = self._apply_host_subst(inputs)
            try:
                self._ensure_executors()
                plan = prefix_ckpt.plan_boundary_split_forward(self, inputs_sub, mode)
            except async_chain.PreEnqueueError:
                raise
            except (ValueError, RuntimeError) as exc:
                raise async_chain.PreEnqueueError(f"forward_dispatch host validation failed: {exc}") from exc
            return prefix_ckpt.execute_boundary_split_forward(self, plan)
        return super().forward_dispatch(inputs)

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, async_chain.ForwardMeta]:
        if not self._plan_ready:
            raise RuntimeError("Qwen38Runner.forward before init_plan()")
        inputs, dev_fmap = self._apply_host_subst(inputs)
        try:
            batch_meta.validate_forward_batch(inputs, (batch_meta.PoolGeometry(self.kv_page_tokens, self.kv_num_blocks),), error=ValueError)
            batch_meta.explicit_row_request_ids(inputs)
            is_tv = bool(INPUT_IS_TARGET_VERIFY in inputs and inputs[INPUT_IS_TARGET_VERIFY])
            mode = MODE_DECODE if is_tv else str(inputs[INPUT_MODE] if INPUT_MODE in inputs else MODE_DECODE)
            batch = self._build_segment_batch(inputs, mode)
            self._ensure_executors()
            q_all = qbt.validate_segment_batch(batch, state_slots=int(self.state_slots), ple_slots=int(self.ple_conv_slots), kv_num_blocks=int(self.kv_num_blocks), page_tokens=int(self.kv_page_tokens), ple_layers=self.qwen38_config.ple_layers)
        except async_chain.PreEnqueueError:
            raise
        except (ValueError, RuntimeError) as exc:
            raise async_chain.PreEnqueueError(f"forward_dispatch host validation failed: {exc}") from exc

        slots, rkeys, row_tails, fzero, tagged = self._resolve_slots(inputs, batch)
        partial_missing: Dict[int, Set[str]] = {}
        if "_partial_unstaged_missing" in dir(self) and self._partial_unstaged_missing:
            with self._staged_lock:
                for sl_p in slots:
                    if int(sl_p) in self._partial_unstaged_missing:
                        partial_missing[int(sl_p)] = self._partial_unstaged_missing.pop(int(sl_p))
        raw_batch, capture = batch, bool(INPUT_CAPTURE_AUX_HIDDEN in inputs and inputs[INPUT_CAPTURE_AUX_HIDDEN])
        is_enum = (not batch.partial_batch) and is_tv
        out, used_spmd_prefill = None, False
        with self._profiler_step(inputs), self._rs_pool_lock:
            if fzero:
                rs_f = self._decode_rs
                if rs_f is not None and rs_f._stacked is not None and (rs_f._layout is None or any(int(z) in rs_f._layout.slot_map for z in fzero)):
                    rs_f.disengage()
                pools_store.zero_marked_slot_rows(self._store, batch, slots, fzero)
                for sl_z in fzero:
                    self._ple_history.pop(int(sl_z), None)
                if self.pools is not None:
                    self._sync_slot_state_pools()
            preimp: Set[int] = set()
            if self.reuse_cache and mode == MODE_PREFILL:
                if (not tagged) and self._prefix_ckpt_obj is not None and len(self._prefix_ckpt_obj) > 0:
                    pt_i = int(self.kv_page_tokens)
                    zeroed_untagged = False
                    for s_i, sl_i in enumerate(slots):
                        sl_int, kv_s = int(sl_i), int(batch.seq_lens[s_i])
                        if kv_s > 0 and sl_int not in fzero and pt_i > 0 and (kv_s % pt_i) == 0:
                            if self._prefix_ckpt_obj.lookup_prefix(batch.block_tables[s_i], kv_s, pt_i) is not None:
                                rs_u = self._decode_rs
                                if rs_u is not None and rs_u._stacked is not None and (rs_u._layout is None or sl_int in rs_u._layout.slot_map):
                                    rs_u.disengage()
                                self._store.zero_slot(sl_int)
                                self._ple_history.pop(sl_int, None)
                                zeroed_untagged = True
                    if zeroed_untagged and self.pools is not None:
                        self._sync_slot_state_pools()
                prefix_ckpt.maybe_restore_prefix_checkpoints(self.prefix_ckpt, self, batch, slots, fzero, preimp, int(self.kv_page_tokens), allow_untagged=(not tagged))
                if partial_missing:
                    prefix_ckpt.maybe_restore_partial_prefix_checkpoints(self.prefix_ckpt, self, batch, slots, partial_missing, preimp, int(self.kv_page_tokens))

            if mode == MODE_PREFILL and self._prefill_spmd is not None:
                if self._decode_rs is not None and self._decode_rs is not self._prefill_spmd:
                    if self._decode_rs._stacked is not None:
                        self._decode_rs.disengage()
                want_lm = bool(INPUT_COMPUTE_LM_HEAD in inputs and inputs[INPUT_COMPUTE_LM_HEAD])
                last_only_req = bool(INPUT_LAST_TOKEN_ONLY in inputs and inputs[INPUT_LAST_TOKEN_ONLY]) and not is_tv
                skip_wire = bool(INPUT_SKIP_WIRE_HIDDEN in inputs and inputs[INPUT_SKIP_WIRE_HIDDEN])
                last_only = last_only_req and not capture
                last_only_sample = last_only_req and (
                    (skip_wire and want_lm)
                    or (not want_lm and (not capture or bool(INPUT_CACHE_DEVICE_HIDDEN in inputs and inputs[INPUT_CACHE_DEVICE_HIDDEN])))
                )
                tf_sig = inspect.signature(self._prefill_spmd.try_forward).parameters
                tf_kw: Dict[str, Any] = {"capture_aux": capture, "last_only": last_only}
                if "last_only_sample" in tf_sig:
                    tf_kw["last_only_sample"] = last_only_sample
                if "return_device" in tf_sig and not self._sync_debug:
                    tf_kw["return_device"] = True
                if "crop_device" in tf_sig:
                    tf_kw["crop_device"] = bool(want_lm or (INPUT_CACHE_DEVICE_HIDDEN in inputs and inputs[INPUT_CACHE_DEVICE_HIDDEN]))
                out = self._prefill_spmd.try_forward(batch, q_all, slots, **tf_kw)
                used_spmd_prefill = out is not None
            if out is None:
                if self._decode_rs is None:
                    self._ensure_decode_rs()
                out = self._decode_rs.try_forward(batch, q_all, slots, capture_aux=capture, raw_batch=raw_batch, enumerating=is_enum, future_token_map=dev_fmap)
            if out is None:
                raise RuntimeError(f"no active Qwen3.8 executor handled mode={mode!r}")

        keep, ple_toks = self.qwen38_config.ngram_size - 1, (() if used_spmd_prefill else qbt.ple_batch_token_ids(batch, self.qwen38_config.eos_token_id))
        with self._staged_lock:
            for s in range(len(slots)):
                lo, hi, sl = int(batch.cu_q[s]), int(batch.cu_q[s + 1]), int(slots[s])
                bt_s, kva = tuple(int(b) for b in batch.block_tables[s]), int(batch.seq_lens[s]) + int(batch.q_lens[s])
                if not used_spmd_prefill:
                    if int(batch.seq_lens[s]) == 0:
                        self._ple_history[sl] = []
                    if keep:
                        h = self._ple_history.setdefault(sl, [])
                        h.extend(int(t) for t in ple_toks[max(lo, hi - keep) : hi])
                        del h[:-keep]
                if s < len(row_tails) and row_tails[s]:
                    self._bind_slot_blocks(sl, row_tails[s])
                    self._slot_bt[sl] = (bt_s, kva)
                if s < len(rkeys) and rkeys[s] is not None:
                    self._rec_rid_to_slot[rkeys[s]], self._rec_meta[rkeys[s]] = sl, (bt_s, kva)

        is_pd_decode = bool(self._spmd_cfg is not None and self._spmd_cfg.is_pd_decode)
        if self.reuse_cache and not is_pd_decode:
            if mode == MODE_PREFILL and not is_enum and not is_tv:
                if not (self._prefill_spmd is not None and self._prefill_spmd._last_tap_future is not None):
                    with self._rs_pool_lock:
                        prefix_ckpt.maybe_save_step_checkpoints(self.prefix_ckpt, self, raw_batch, slots, int(self.kv_page_tokens))
            elif self._prefix_ckpt_obj is not None and len(self._prefix_ckpt_obj) > 0:
                prefix_ckpt.invalidate_overwritten_blocks(self._prefix_ckpt_obj, raw_batch.seq_lens, raw_batch.cu_q, raw_batch.block_tables, int(self.kv_page_tokens), q_lens=raw_batch.q_lens)

        out_s = out[0] if capture else out
        b_rows = max(len(batch.token_ids), int(out_s.shape[0])) if "shape" in dir(out_s) else len(batch.token_ids)
        meta = async_chain.make_forward_meta(
            len(batch.token_ids), b_rows, self.qwen38_config.hidden_size,
            mode=mode, num_seqs=len(batch.seq_lens), skip_wire_hidden=bool(INPUT_SKIP_WIRE_HIDDEN in inputs and inputs[INPUT_SKIP_WIRE_HIDDEN]),
        )
        return mtp_bridge.build_qwen38_step_output(self, out, inputs, batch, meta, capture=capture, mode=mode)

    def _on_async_reset_cb(self, dropped: List[int]) -> None:
        del dropped
        if self._prefill_spmd is not None:
            self._prefill_spmd.close()
        self._prefill_spmd = self._decode_rs = self._store = self._seg_weights = None

    def _sync_slot_state_pools(self) -> None:
        if self._store is None or self.pools is None:
            return
        for l, a in self._store.gdn_recurrent.items():
            self.pools.replace_recurrent(int(l), a)
        for l, a in self._store.gdn_conv.items():
            self.pools.replace_conv(int(l), a)
        for l, a in self._store.ple_conv.items():
            self.pools.replace_ple_conv(int(l), a)
        if "replace_ring" in dir(self.pools):
            for l, a in self._store.ring.items():
                self.pools.replace_ring(int(l), a)

    def _place_pool_arr_for_layer(self, arr: Any, li: int) -> Any:
        if spec_bind.arr_single_device(arr) is None and "sharding" in dir(arr) and arr.sharding is not None:
            return arr
        dev = self._seg_weights.device_of(li)
        if dev is not None and self._store.put is not None:
            ldev = spmd_mesh.ensure_local_device(None, dev)
            if spmd_mesh.is_fully_addressable(arr) and pd_wire.arr_device(arr) != ldev:
                return self._store.put(arr, ldev)
        return arr

    def _sync_store_to_pools(
        self, *, disengage_rs: bool = False, sync_stacked: bool = True,
        tag: Optional[str] = None, layers: Optional[Sequence[int]] = None,
    ) -> None:
        with self._rs_pool_lock:
            if self._store is None or self.pools is None:
                return
            if self._decode_rs is not None and self._decode_rs._stacked is not None:
                if disengage_rs:
                    self._decode_rs.disengage()
                elif sync_stacked:
                    self._decode_rs.adopt_to_store()
            if tag in (TAG_QSA_KV, "qsa_kv", "full") and layers is not None:
                for l in layers:
                    li = int(l)
                    self.pools.replace_kv(li, self._store.qsa_k[li], self._store.qsa_v[li])
                return
            if tag in (TAG_INDEXER_K, "indexer_kv") and layers is not None:
                has_fp8_idx = "replace_indexer_fp8" in dir(self.pools) and "replace_indexer_scale" in dir(self.pools)
                for l in layers:
                    li = int(l)
                    self.pools.replace_indexer(li, self._store.indexer[li])
                    if has_fp8_idx:
                        if li in self._store.indexer_fp8:
                            self.pools.replace_indexer_fp8(li, self._store.indexer_fp8[li])
                        if li in self._store.indexer_scale:
                            self.pools.replace_indexer_scale(li, self._store.indexer_scale[li])
                return
            if tag in _SLOT_STATE_SYNC_TAGS:
                self._sync_slot_state_pools()
                return
            pools_store.sync_device_pools(self.pools, self._store)

    def _sync_pools_to_store(self, written_blocks: Optional[Sequence[int]] = None, *, tag: Optional[str] = None, layers: Optional[Sequence[int]] = None) -> None:
        with self._rs_pool_lock:
            if self._prefix_ckpt_obj is not None and written_blocks:
                self._prefix_ckpt_obj.invalidate_blocks(written_blocks)
            if self._store is None or self.pools is None or self._seg_weights is None:
                return
            rs = self._decode_rs
            if rs is not None and rs._stacked is not None:
                if written_blocks is None:
                    overlap = True
                else:
                    wb = {int(b) for b in written_blocks}
                    active_blks = rs._layout.blocks if rs._layout is not None else frozenset()
                    overlap = bool(wb) and any(b in active_blks for b in wb)
                if overlap:
                    rs.disengage()
            if tag in (TAG_QSA_KV, "qsa_kv", "full") and layers is not None:
                for li in (int(l) for l in layers):
                    k_raw, v_raw = self.pools.kv(li)
                    k = self._place_pool_arr_for_layer(k_raw, li)
                    v = self._place_pool_arr_for_layer(v_raw, li)
                    self._store.qsa_k[li], self._store.qsa_v[li] = k, v
                    self.pools.replace_kv(li, k, v)
                return
            if tag in (TAG_INDEXER_K, "indexer_kv") and layers is not None:
                has_fp8_idx = "indexer_fp8" in dir(self.pools) and "indexer_scale" in dir(self.pools)
                for li in (int(l) for l in layers):
                    idx_a = self._place_pool_arr_for_layer(self.pools.indexer(li), li)
                    self._store.indexer[li] = idx_a
                    self.pools.replace_indexer(li, idx_a)
                    if has_fp8_idx:
                        fp8_a = self._place_pool_arr_for_layer(self.pools.indexer_fp8(li), li)
                        scl_a = self._place_pool_arr_for_layer(self.pools.indexer_scale(li), li)
                        self._store.indexer_fp8[li] = fp8_a
                        self._store.indexer_scale[li] = scl_a
                        self.pools.replace_indexer_fp8(li, fp8_a)
                        self.pools.replace_indexer_scale(li, scl_a)
                return
            for (kind, l), a in pools_store.adopt_device_pools(self.pools, self.qwen38_config, self._store.put, self._seg_weights.device_of).items():
                self._store._by_kind[kind][int(l)] = a
            pools_store.sync_device_pools(self.pools, self._store)

    def _pd_kv_wire_adapter(self) -> pd_wire.PdKvWireAdapter:
        if self.pools is None:
            raise NotImplementedError("qwen38 kv wire requires materialized Qwen38DevicePools")
        with self._rs_pool_lock:
            if self._pd_adapter is None:
                p = self.pools
                self.register_kv_wire(
                    (
                        pd_wire.TagWireDesc(TAG_QSA_KV, lambda: p.kv_num_blocks, lambda: tuple(p._kv), lambda l: p.kv(l), lambda l, a: p.replace_kv(l, a[0], a[1]), mha_pair_wire=True, pre_read=lambda ls: self._sync_store_to_pools(tag=TAG_QSA_KV, layers=ls), pre_write_blocks=lambda bs, ls: self._sync_store_to_pools(disengage_rs=pd_kv_wire._blocks_overlap_rs(self, bs), sync_stacked=False, tag=TAG_QSA_KV, layers=ls), post_write=lambda bs, ls: self._sync_pools_to_store(bs, tag=TAG_QSA_KV, layers=ls), write_lock=lambda: self._rs_pool_lock, read_lock=lambda: self._rs_pool_lock),
                        pd_wire.TagWireDesc(TAG_INDEXER_K, lambda: p.kv_num_blocks, lambda: tuple(p._indexer), lambda l: (p.indexer(l),), lambda l, a: p.replace_indexer(l, a[0]), pre_read=lambda ls: self._sync_store_to_pools(tag=TAG_INDEXER_K, layers=ls), pre_write_blocks=lambda bs, ls: self._sync_store_to_pools(disengage_rs=pd_kv_wire._blocks_overlap_rs(self, bs), sync_stacked=False, tag=TAG_INDEXER_K, layers=ls), post_write=lambda bs, ls: self._sync_pools_to_store(bs, tag=TAG_INDEXER_K, layers=ls), write_lock=lambda: self._rs_pool_lock, read_lock=lambda: self._rs_pool_lock),
                    ),
                    aliases={"full": TAG_QSA_KV, "default": TAG_QSA_KV}, default_tag=TAG_QSA_KV, label="qwen38",
                )
        assert self._pd_adapter is not None
        return self._pd_adapter

    def _kv_wire_read(self, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes:
        return pd_kv_wire.kv_wire_read(self, blocks, layers, tag)

    def _kv_wire_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int:
        return pd_kv_wire.kv_wire_write(self, blocks, layers, payload, tag)

    def _kv_wire_layers(self, tag: Optional[str]) -> Dict[int, kv_pools.LayerReadyGroup]:
        return pd_kv_wire.kv_wire_layers(self, tag)

    def kv_wait_ready(self, layers: Optional[List[int]] = None, *, tag: Optional[str] = None) -> None:
        pd_kv_wire.kv_wait_ready(self, layers, tag)

    def copy_blocks(self, source_blocks: List[int], target_blocks: List[int], layers: Optional[List[int]] = None) -> Dict[str, Any]:
        with self._rs_pool_lock:
            if self._prefill_spmd is not None:
                self._prefill_spmd.join_pending_commit()
            res = rs_layout.runner_copy_blocks(self, source_blocks, target_blocks, layers)
            if self._prefix_ckpt_obj is not None and target_blocks:
                self._prefix_ckpt_obj.invalidate_blocks(target_blocks)
            return res

    def release_request(self, request_id: Any) -> bool:
        mtp_rel = self._mtp_device_obj.release_request(request_id) if self._mtp_device_obj is not None else False
        with self._staged_lock:
            rk_rel = str(request_id)
            sl_rel = self._slot_book.rec_rid_to_slot[rk_rel] if rk_rel in self._slot_book.rec_rid_to_slot else None
            released = slot_lifecycle.release_request(self._slot_book, request_id, ple_history=self._ple_history)
            if released and sl_rel is not None:
                self._drop_verify_slots((int(sl_rel),))
            return released or mtp_rel

    def _mtp_device_face(self) -> bool:
        return batch_meta.resolve_flag(self.config, "mtp_device", default=bool(self.mtp_enabled)).value

    def _mtp_face(self) -> Any:
        if not self.mtp_enabled or self.features is None or not self._mtp_device_face():
            raise RuntimeError("qwen38 MTP requires mtp_num_blocks and mtp_device=True")
        resolve_mtp_segment_jit(self.config, device_on=True, mtp_enabled=self.mtp_enabled, segment_jit_on=bool(self.features.segment_jit))
        if self._mtp_device_obj is None:
            self._mtp_device_obj = load_mtp_face_for_runner(self, num_pages=int(self.draft_num_blocks), page_tokens=int(self.kv_page_tokens))
        return self._mtp_device_obj

    def _draft_idx_state_tails(self, inputs: Mapping[str, Any], n_rows: int) -> Optional[List[Optional[int]]]:
        if INPUT_CACHE_BLOCK_TABLES not in inputs or type(inputs[INPUT_CACHE_BLOCK_TABLES]) is not dict:
            return None
        return [v if (v := batch_meta.cache_block_tail(inputs, "indexer_state", i)) is not None else batch_meta.cache_block_tail(inputs, "draft_indexer_state", i) for i in range(n_rows)]

    def _require_mtp_proposer(self, what: str) -> Any:
        if not self.mtp_enabled or self.qwen38_config is None:
            raise RuntimeError(f"{what} requires mtp_num_blocks")
        return self._mtp_face()

    def _mtp_seed_align_ref(self) -> Any:
        return None

    def _mtp_round_future_map_sharding(self) -> Any:
        return self._decode_rs._repl if self._decode_rs is not None else None

    def _wrap_mtp_inputs(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return mtp_mod.MtpRunnerMixin._wrap_mtp_inputs(self, inputs)

    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        face = self._require_mtp_proposer("mtp_propose")
        raw_s = inputs[MTP_INPUT_SEED_HIDDENS] if MTP_INPUT_SEED_HIDDENS in inputs else None
        if not mtp_mod._is_jax_array(raw_s):
            mtp_mod.validate_hidden_wire_width(raw_s, self.qwen38_config.hc_dim, MTP_INPUT_SEED_HIDDENS, "seed_hiddens")
        mtp_mod.validate_mtp_wire_keys(inputs, (MTP_INPUT_SEED_TOKENS, MTP_INPUT_NUM_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS), "mtp_propose")
        bts = inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]
        face._pending_idx_state_tails = self._draft_idx_state_tails(inputs, len(inputs[MTP_INPUT_SEED_TOKENS]))
        rids = mtp_bridge.extract_mtp_request_ids(inputs, len(bts))
        try:
            with face.request_ids_scope(rids):
                return mtp_mod.MtpRunnerMixin.mtp_propose(self, inputs)
        except MtpDeviceError as exc:
            raise WorkerRequestError(str(exc)) from exc

    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        face = self._require_mtp_proposer("mtp_commit")
        raw_p = inputs[MTP_INPUT_PAIRED_HIDDENS] if MTP_INPUT_PAIRED_HIDDENS in inputs else None
        bts = inputs[MTP_INPUT_DRAFT_BLOCK_TABLES] if MTP_INPUT_DRAFT_BLOCK_TABLES in inputs else None
        mtp_mod.validate_mtp_wire_keys(inputs, (MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_PAIRED_HIDDENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS), "mtp_commit")
        if not mtp_mod._is_jax_array(raw_p) and type(raw_p) is not mtp_mod.DevicePairedHiddens:
            mtp_mod.validate_hidden_wire_width(raw_p, self.qwen38_config.hc_dim, MTP_INPUT_PAIRED_HIDDENS, "paired_hiddens")
        face._pending_idx_state_tails = tails = self._draft_idx_state_tails(inputs, len(bts))
        use_fast = "_prep_commit" in dir(face) and (bool("skip_greedy" in inputs and inputs["skip_greedy"]) or bool("last_only_rows" in inputs and inputs["last_only_rows"]) or max(len(r) for r in inputs[MTP_INPUT_ACCEPTED_TOKENS]) > max(face.q_buckets))
        rids = mtp_bridge.extract_mtp_request_ids(inputs, len(bts))
        try:
            with face.request_ids_scope(rids):
                res = mtp_bridge.runner_mtp_commit(self, face, inputs) if use_fast else mtp_mod.MtpRunnerMixin.mtp_commit(self, inputs)
                face.record_idx_state_blocks(bts, tails, request_ids=rids)
                return res
        except MtpDeviceError as exc:
            raise WorkerRequestError(str(exc)) from exc

    def mtp_round_dispatch(self, inputs: Dict[str, Any]) -> async_chain.SpecDispatchResult:
        face, bts = self._require_mtp_proposer("mtp_round_dispatch"), inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]
        face._pending_idx_state_tails = tails = self._draft_idx_state_tails(inputs, len(bts))
        rids = mtp_bridge.extract_mtp_request_ids(inputs, len(bts))
        try:
            with face.request_ids_scope(rids):
                out = mtp_mod.MtpRunnerMixin.mtp_round_dispatch(self, inputs)
                face.record_idx_state_blocks(bts, tails, request_ids=rids)
                return out
        except MtpDeviceError as exc:
            raise async_chain.PreEnqueueError(str(exc)) from exc

    def mtp_commit_and_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        skip_w = bool(inputs[MTP_INPUT_SKIP_WIRE_HIDDENS]) if MTP_INPUT_SKIP_WIRE_HIDDENS in inputs else False
        try:
            return self.mtp_round_dispatch({**inputs, MTP_INPUT_SKIP_WIRE_HIDDENS: skip_w}).round_future.materialize()
        except (MtpDeviceError, async_chain.PreEnqueueError) as exc:
            raise WorkerRequestError(str(exc)) from exc

    def close(self) -> None:
        self._stop_env_profiler()
        if self._prefix_ckpt_obj is not None:
            self._prefix_ckpt_obj.clear()
        self.on_async_reset([])
        if self._device_weights is not None:
            for tbl in self._device_weights.ple_table.values():
                tbl.close()


def runner_factory(config: Dict[str, Any]) -> Qwen38Runner:
    return Qwen38Runner(config)
