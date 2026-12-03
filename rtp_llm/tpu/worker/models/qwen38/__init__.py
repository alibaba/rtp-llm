# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next TPU model package (lazy PEP 562 facade, zero top-level JAX/torch)."""
from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Tuple

from .runner import Qwen38Runner, runner_factory

_SUBMODULES: Tuple[str, ...] = (
    "weight_patterns", "config", "batch_types", "pools_store", "weights_pools", "weights_fp8", "qsa_ops",
    "prefill_spmd", "rs_layout", "rs_rollback", "decode_rs", "prefix_ckpt", "mtp_exec", "pd_kv_wire", "runner",
    "slot_lifecycle", "pool_sharding", "qsa_paged_attn", "tp_dense_sharding",
)


def _mod(name: str) -> Any:
    return importlib.import_module(f"{__name__}.{name}")


def _load_weight_patterns() -> Dict[str, Any]:
    m = _mod("weight_patterns")
    return {
        "INDEX_FILE": m.INDEX_FILE, "Qwen38WeightDeviceError": m.Qwen38WeightDeviceError,
        "Qwen38WeightError": m.Qwen38WeightError, "SHARD_GLOB": m.SHARD_GLOB, "WEIGHT_PATTERNS": m.WEIGHT_PATTERNS,
        "classify_weight_name": m.classify_weight_name, "expert_bound_shapes": m.expert_bound_shapes,
        "has_checkpoint_shards": m.has_checkpoint_shards, "is_truncated_layer_weight": m.is_truncated_layer_weight,
        "layer_i64_keys": m.layer_i64_keys, "layer_main_keys": m.layer_main_keys,
        "load_inventory": m.load_inventory, "load_shard_refs": m.load_shard_refs,
        "main_shape_table": m.main_shape_table, "map_weight_name": m.map_weight_name,
    }


def _load_config() -> Dict[str, Any]:
    m = _mod("config")
    return {
        "LAYER_FULL": m.LAYER_FULL, "LAYER_LINEAR": m.LAYER_LINEAR, "NORM_EPS_DEFAULT": m.NORM_EPS_DEFAULT,
        "PLE_PLACEMENT_AUTO": m.PLE_PLACEMENT_AUTO, "PLE_PLACEMENT_CPU": m.PLE_PLACEMENT_CPU,
        "PLE_PLACEMENT_TPU": m.PLE_PLACEMENT_TPU, "Qwen38ConfigError": m.Qwen38ConfigError,
        "Qwen38FlashNextConfig": m.Qwen38FlashNextConfig, "Qwen38InitConfig": m.Qwen38InitConfig,
        "Qwen38SpmdConfig": m.Qwen38SpmdConfig, "SegmentExecError": m.SegmentExecError,
        "SpmdPrefillError": m.SpmdPrefillError, "TAG_GDN_STATE": m.TAG_GDN_STATE,
        "TAG_INDEXER_K": m.TAG_INDEXER_K, "TAG_PLE_CONV": m.TAG_PLE_CONV, "TAG_QSA_KV": m.TAG_QSA_KV,
        "config_summary": m.config_summary, "parse_init_config": m.parse_init_config,
        "parse_spmd_config": m.parse_spmd_config, "resolve_dense_fp8_weights": m.resolve_dense_fp8_weights,
        "resolve_ple_dtype": m.resolve_ple_dtype, "resolve_ple_placement": m.resolve_ple_placement,
        "resolve_truncated_source_config": m.resolve_truncated_source_config,
        "runner_parallel_extras": m.runner_parallel_extras, "validate_config": m.validate_config,
    }


def _load_batch_types() -> Dict[str, Any]:
    m = _mod("batch_types")
    return {
        "GdnLayerWeights": m.GdnLayerWeights, "HyperConnectionWeights": m.HyperConnectionWeights,
        "MoeLayerWeights": m.MoeLayerWeights, "PleLayerWeights": m.PleLayerWeights,
        "QsaIndexerWeights": m.QsaIndexerWeights, "QsaLayerWeights": m.QsaLayerWeights,
        "SegmentBatch": m.SegmentBatch, "SegmentLayer": m.SegmentLayer,
        "SlicedBatchMmFields": m.SlicedBatchMmFields,
        "hc_final_mix": m.hc_final_mix, "moe_forward_qwen38": m.moe_forward_qwen38,
        "ple_batch_token_ids": m.ple_batch_token_ids, "prefill_chunk_rounds": m.prefill_chunk_rounds,
        "slice_batch_mm_fields": m.slice_batch_mm_fields, "step_jit_for_qwen38": m.step_jit_for_qwen38,
        "validate_segment_batch": m.validate_segment_batch,
    }


def _load_pools_store() -> Dict[str, Any]:
    m = _mod("pools_store")
    return {
        "Qwen38DevicePools": m.Qwen38DevicePools, "Qwen38PoolSpec": m.Qwen38PoolSpec,
        "Qwen38PoolStore": m.Qwen38PoolStore, "SegmentStore": m.SegmentStore,
        "SegmentStoreError": m.SegmentStoreError, "SlotStateSnapshot": m.SlotStateSnapshot,
        "adopt_device_pools": m.adopt_device_pools,
        "attach_device_section": m.attach_device_section, "qwen38_pool_specs": m.qwen38_pool_specs,
        "sync_device_pools": m.sync_device_pools, "zero_marked_slot_rows": m.zero_marked_slot_rows,
    }


def _load_weights_pools() -> Dict[str, Any]:
    m = _mod("weights_pools")
    return {
        "DeviceLeafPlan": m.DeviceLeafPlan, "DeviceLeafSegmentWeights": m.DeviceLeafSegmentWeights,
        "PleLayerWeights": m.PleLayerWeights, "QsaIndexerWeights": m.QsaIndexerWeights,
        "QsaLayerWeights": m.QsaLayerWeights, "Qwen38DeviceWeights": m.Qwen38DeviceWeights,
        "SpmdScanWeightsPack": m.SpmdScanWeightsPack, "build_spmd_scan_weights": m.build_spmd_scan_weights,
        "device_leaf_plan": m.device_leaf_plan, "flatten_segment_layer": m.flatten_segment_layer,
        "load_qwen38_device_weights": m.load_qwen38_device_weights, "make_dense_bound": m.make_dense_bound,
        "quantize_2d_fp8": m.quantize_2d_fp8, "reblock_moe_shard_to_per_channel": m.reblock_moe_shard_to_per_channel,
        "segment_pool_order": m.segment_pool_order, "share_scan_cache_for_prefill": m.share_scan_cache_for_prefill,
        "share_scan_cache_for_rs": m.share_scan_cache_for_rs, "try_clone_qwen38_peer": m.try_clone_qwen38_peer,
    }


def _load_qsa_ops() -> Dict[str, Any]:
    m = _mod("qsa_ops")
    return {"QsaCpMeta": m.QsaCpMeta}


def _load_prefill_spmd() -> Dict[str, Any]:
    m = _mod("prefill_spmd")
    return {"DEFAULT_PREFILL_Q_BUCKETS": m.DEFAULT_PREFILL_Q_BUCKETS, "Qwen38SpmdPrefill": m.Qwen38SpmdPrefill}


def _load_weights_fp8() -> Dict[str, Any]:
    m = _mod("weights_fp8")
    return {"build_tp_dense_scan_pack": m.build_tp_dense_scan_pack, "quantize_2d_fp8": m.quantize_2d_fp8, "reblock_moe_shard_to_per_channel": m.reblock_moe_shard_to_per_channel}


def _load_slot_lifecycle() -> Dict[str, Any]:
    m = _mod("slot_lifecycle")
    return {"SlotBookState": m.SlotBookState, "SlotLifecycleConfig": m.SlotLifecycleConfig, "make_slot_book_state": m.make_slot_book_state}


def _load_pool_sharding() -> Dict[str, Any]:
    m = _mod("pool_sharding")
    return {"ShardedPoolSpec": m.ShardedPoolSpec, "ShardedSlotMeta": m.ShardedSlotMeta, "alias_pool_on_mesh": m.alias_pool_on_mesh}


def _load_qsa_paged_attn() -> Dict[str, Any]:
    m = _mod("qsa_paged_attn")
    return {"QsaPagedAttnConfig": m.QsaPagedAttnConfig, "qsa_paged_attn_forward": m.qsa_paged_attn_forward}


def _load_tp_dense_sharding() -> Dict[str, Any]:
    m = _mod("tp_dense_sharding")
    return {"TpDenseShardedLayer": m.TpDenseShardedLayer, "TpDenseStackPack": m.TpDenseStackPack, "build_tp_fp8_dense_stacks": m.build_tp_fp8_dense_stacks}


def _load_rs_layout() -> Dict[str, Any]:
    m = _mod("rs_layout")
    return {"RsAlloc": m.RsAlloc, "copy_pool_arrays": m.copy_pool_arrays, "runner_copy_blocks": m.runner_copy_blocks}


def _load_rs_rollback() -> Dict[str, Any]:
    m = _mod("rs_rollback")
    return {"RsVerifyRollback": m.RsVerifyRollback}


def _load_decode_rs() -> Dict[str, Any]:
    m = _mod("decode_rs")
    return {"Qwen38RegimeSDecode": m.Qwen38RegimeSDecode}


def _load_prefix_ckpt() -> Dict[str, Any]:
    m = _mod("prefix_ckpt")
    return {
        "AsyncPrefixTapSpec": m.AsyncPrefixTapSpec, "AsyncTapCommitFuture": m.AsyncTapCommitFuture, "AsyncTapPayload": m.AsyncTapPayload,
        "BoundarySplitPlan": m.BoundarySplitPlan, "PrefixCheckpoint": m.PrefixCheckpoint,
        "Qwen38PrefixCkptStore": m.Qwen38PrefixCkptStore, "enqueue_async_tap_save": m.enqueue_async_tap_save,
        "execute_boundary_split_forward": m.execute_boundary_split_forward,
        "has_block_boundary_crossing": m.has_block_boundary_crossing,
        "invalidate_overwritten_blocks": m.invalidate_overwritten_blocks,
        "maybe_restore_prefix_checkpoints": m.maybe_restore_prefix_checkpoints,
        "maybe_save_step_checkpoints": m.maybe_save_step_checkpoints,
        "plan_boundary_split_forward": m.plan_boundary_split_forward,
        "plan_sequence_chunks": m.plan_sequence_chunks, "restore_slot_checkpoint": m.restore_slot_checkpoint,
        "run_boundary_split_forward": m.run_boundary_split_forward,
        "should_split_at_page_boundary": m.should_split_at_page_boundary,
        "snapshot_slot_checkpoint": m.snapshot_slot_checkpoint,
        "sync_before_snapshot_or_restore": m.sync_before_snapshot_or_restore,
    }


def _load_mtp_exec() -> Dict[str, Any]:
    m = _mod("mtp_exec")
    return {
        "DeviceQsaPools": m.DeviceQsaPools, "DraftDevSeq": m.DraftDevSeq,
        "MTP_SEGMENT_JIT_CONFIG_KEY": m.MTP_SEGMENT_JIT_CONFIG_KEY, "MtpDeviceError": m.MtpDeviceError,
        "MtpHcWeights": m.MtpHcWeights, "MtpHeadWeights": m.MtpHeadWeights, "MtpMoeWeights": m.MtpMoeWeights,
        "MtpSegmentJitError": m.MtpSegmentJitError, "Qwen38MtpFace": m.Qwen38MtpFace,
        "Qwen38MtpWeights": m.Qwen38MtpWeights,
        "TAG_DRAFT_KV": m.TAG_DRAFT_KV, "arm_mtp_if_gated": m.arm_mtp_if_gated,
        "load_mtp_face_for_runner": m.load_mtp_face_for_runner, "resolve_mtp_segment_jit": m.resolve_mtp_segment_jit,
    }


def _load_pd_kv_wire() -> Dict[str, Any]:
    m = _mod("pd_kv_wire")
    return {
        "kv_wire_layers": m.kv_wire_layers, "kv_wire_read": m.kv_wire_read, "kv_wire_write": m.kv_wire_write,
        "materialize_staged": m.materialize_staged, "opaque_spec": m.opaque_spec, "parse_native_tag": m.parse_native_tag,
    }


def _load_runner() -> Dict[str, Any]:
    m = _mod("runner")
    return {
        "DEFAULT_KV_PAGE_TOKENS": m.DEFAULT_KV_PAGE_TOKENS,
        "Qwen38Runner": m.Qwen38Runner,
        "runner_factory": m.runner_factory,
    }


_LOADERS: Dict[str, Callable[[], Dict[str, Any]]] = {
    "weight_patterns": _load_weight_patterns, "config": _load_config, "batch_types": _load_batch_types,
    "pools_store": _load_pools_store, "weights_pools": _load_weights_pools, "weights_fp8": _load_weights_fp8, "qsa_ops": _load_qsa_ops,
    "prefill_spmd": _load_prefill_spmd,
    "rs_layout": _load_rs_layout, "rs_rollback": _load_rs_rollback, "decode_rs": _load_decode_rs,
    "prefix_ckpt": _load_prefix_ckpt, "mtp_exec": _load_mtp_exec, "pd_kv_wire": _load_pd_kv_wire, "runner": _load_runner,
    "slot_lifecycle": _load_slot_lifecycle, "pool_sharding": _load_pool_sharding,
    "qsa_paged_attn": _load_qsa_paged_attn, "tp_dense_sharding": _load_tp_dense_sharding,
}
_BY_MOD: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("weight_patterns", (
        "INDEX_FILE", "Qwen38WeightDeviceError", "Qwen38WeightError", "SHARD_GLOB", "WEIGHT_PATTERNS",
        "classify_weight_name", "expert_bound_shapes", "has_checkpoint_shards", "is_truncated_layer_weight",
        "layer_i64_keys", "layer_main_keys", "load_inventory", "load_shard_refs", "main_shape_table", "map_weight_name",
    )),
    ("config", (
        "LAYER_FULL", "LAYER_LINEAR", "NORM_EPS_DEFAULT", "PLE_PLACEMENT_AUTO", "PLE_PLACEMENT_CPU",
        "PLE_PLACEMENT_TPU", "Qwen38ConfigError", "Qwen38FlashNextConfig", "Qwen38InitConfig", "Qwen38SpmdConfig",
        "SegmentExecError", "SpmdPrefillError", "TAG_GDN_STATE", "TAG_INDEXER_K", "TAG_PLE_CONV", "TAG_QSA_KV",
        "config_summary", "parse_init_config", "parse_spmd_config", "resolve_dense_fp8_weights", "resolve_ple_dtype",
        "resolve_ple_placement", "resolve_truncated_source_config", "runner_parallel_extras", "validate_config",
    )),
    ("batch_types", (
        "GdnLayerWeights", "HyperConnectionWeights", "MoeLayerWeights", "PleLayerWeights",
        "QsaIndexerWeights", "QsaLayerWeights", "SegmentBatch", "SegmentLayer", "SlicedBatchMmFields",
        "hc_final_mix", "moe_forward_qwen38", "ple_batch_token_ids", "prefill_chunk_rounds",
        "slice_batch_mm_fields", "step_jit_for_qwen38", "validate_segment_batch",
    )),
    ("pools_store", (
        "Qwen38DevicePools", "Qwen38PoolSpec", "Qwen38PoolStore", "SegmentStore", "SegmentStoreError",
        "SlotStateSnapshot", "adopt_device_pools", "attach_device_section", "qwen38_pool_specs",
        "sync_device_pools", "zero_marked_slot_rows",
    )),
    ("weights_pools", (
        "DeviceLeafPlan", "DeviceLeafSegmentWeights", "PleLayerWeights", "QsaIndexerWeights",
        "QsaLayerWeights", "Qwen38DeviceWeights", "SpmdScanWeightsPack", "build_spmd_scan_weights",
        "device_leaf_plan", "flatten_segment_layer", "load_qwen38_device_weights", "make_dense_bound",
        "quantize_2d_fp8", "reblock_moe_shard_to_per_channel", "segment_pool_order", "share_scan_cache_for_prefill",
        "share_scan_cache_for_rs", "try_clone_qwen38_peer",
    )),
    ("weights_fp8", ("build_tp_dense_scan_pack", "quantize_2d_fp8", "reblock_moe_shard_to_per_channel")),
    ("qsa_ops", ("QsaCpMeta",)),
    ("prefill_spmd", ("DEFAULT_PREFILL_Q_BUCKETS", "Qwen38SpmdPrefill")),
    ("rs_layout", ("RsAlloc", "copy_pool_arrays", "runner_copy_blocks")),
    ("rs_rollback", ("RsVerifyRollback",)),
    ("decode_rs", ("Qwen38RegimeSDecode",)),
    ("prefix_ckpt", (
        "AsyncPrefixTapSpec", "AsyncTapCommitFuture", "AsyncTapPayload",
        "BoundarySplitPlan", "PrefixCheckpoint", "Qwen38PrefixCkptStore", "enqueue_async_tap_save",
        "execute_boundary_split_forward", "has_block_boundary_crossing", "invalidate_overwritten_blocks",
        "maybe_restore_prefix_checkpoints", "maybe_save_step_checkpoints", "plan_boundary_split_forward",
        "plan_sequence_chunks", "restore_slot_checkpoint", "run_boundary_split_forward",
        "should_split_at_page_boundary", "snapshot_slot_checkpoint", "sync_before_snapshot_or_restore",
    )),
    ("mtp_exec", (
        "DeviceQsaPools", "DraftDevSeq", "MTP_SEGMENT_JIT_CONFIG_KEY", "MtpDeviceError",
        "MtpHcWeights", "MtpHeadWeights", "MtpMoeWeights", "MtpSegmentJitError",
        "Qwen38MtpFace", "Qwen38MtpWeights", "TAG_DRAFT_KV", "arm_mtp_if_gated",
        "load_mtp_face_for_runner", "resolve_mtp_segment_jit",
    )),
    ("pd_kv_wire", (
        "kv_wire_layers", "kv_wire_read", "kv_wire_write", "materialize_staged", "opaque_spec", "parse_native_tag",
    )),
    ("runner", ("DEFAULT_KV_PAGE_TOKENS", "Qwen38Runner", "runner_factory")),
    ("slot_lifecycle", ("SlotBookState", "SlotLifecycleConfig", "make_slot_book_state")),
    ("pool_sharding", ("ShardedPoolSpec", "ShardedSlotMeta", "alias_pool_on_mesh")),
    ("qsa_paged_attn", ("QsaPagedAttnConfig", "qsa_paged_attn_forward")),
    ("tp_dense_sharding", ("TpDenseShardedLayer", "TpDenseStackPack", "build_tp_fp8_dense_stacks")),
)
_EXPORTS: Dict[str, str] = {sym: mod for mod, syms in _BY_MOD for sym in syms}
_CACHE: Dict[str, Dict[str, Any]] = {}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return _mod(name)
    if (mod := (_EXPORTS[name] if name in _EXPORTS else None)) is not None:
        if (table := (_CACHE[mod] if mod in _CACHE else None)) is None:
            table = _CACHE[mod] = _LOADERS[mod]()
        return table[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
