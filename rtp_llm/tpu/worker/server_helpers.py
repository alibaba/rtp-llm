# -*- coding: utf-8 -*-
"""Stateless L1 validation, KV wire preflight, error formatting, and static runner loading helpers."""

from __future__ import annotations

import errno
import logging
import pkgutil
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import protocol

LOGGER = logging.getLogger("rtp_llm.tpu.worker.server")

KV_COPY_SKIP_LOG_TAG = "kv copy mirror skipped"
_KV_READ_FRAME_OVERHEAD_SLACK = 64 * 1024
_TRANSIENT_ACCEPT_ERRNOS = frozenset({errno.ECONNABORTED, errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EINTR})
_NON_CALLABLE_BUILTINS = (type(None), bool, int, float, str, bytes, bytearray, list, tuple, dict, set, frozenset)

_RUNNER_ALIAS_MAP: Dict[str, str] = {
    "pipeline": "rtp_llm.tpu.worker.multi_node_pipeline:PipelineCoordinatorRunner",
    "spmd": "rtp_llm.tpu.worker.multi_node_spmd:SpmdCoordinatorRunner",
    "qwen3": "rtp_llm.tpu.worker.models.qwen3:Qwen3Runner",
    "qwen35": "rtp_llm.tpu.worker.models.qwen35:Qwen35Runner",
    "qwen38": "rtp_llm.tpu.worker.models.qwen38:Qwen38Runner",
    "qwen4_vit": "rtp_llm.tpu.worker.vit.qwen4_vit_runner:Qwen4VitRunner",
    "kimi": "rtp_llm.tpu.worker.models.kimi:KimiRunner",
    "dsv41": "rtp_llm.tpu.worker.models.dsv41:Dsv41Runner",
    "dsv32": "rtp_llm.tpu.worker.models.dsv32:Dsv32Runner",
    "glm5": "rtp_llm.tpu.worker.models.glm5:Glm5Runner",
    "glm53": "rtp_llm.tpu.worker.models.glm53:Glm53Runner",
}


def resolve_runner_alias(spec: str) -> str:
    norm = spec.strip().lower()
    return spec if ":" in spec else (_RUNNER_ALIAS_MAP[norm] if norm in _RUNNER_ALIAS_MAP else spec)


def load_runner_class(spec: str) -> Any:
    resolved = resolve_runner_alias(spec)
    mod_name, _, cls_name = resolved.partition(":")
    if not mod_name or not cls_name:
        raise ValueError(f"--runner expects 'module:Class' or runner alias, got {spec!r}")
    return pkgutil.resolve_name(resolved)


def _resolve_runner_factory(spec: str) -> Callable[[Dict[str, Any]], Any]:
    runner_cls = load_runner_class(spec)
    return lambda config: runner_cls(config)


def _validate_int_list(value: Any, name: str) -> List[int]:
    if type(value) not in (list, tuple) or not value:
        raise TypeError(f"{name} must be a non-empty list[int], got {value!r}")
    out: List[int] = []
    for item in value:
        if type(item) is not int:
            raise TypeError(f"{name} item must be int, got {item!r}")
        out.append(item)
    return out


def _require_bytes(value: Any, label: str) -> bytes:
    if type(value) not in (bytes, bytearray, memoryview):
        raise TypeError(f"{label} must be bytes, got {type(value).__name__}")
    return bytes(value)


def _omit_result_keys(result: Dict[str, Any], *keys: str) -> Dict[str, Any]:
    omitted = {k: v for k, v in result.items() if k not in keys}
    omitted["omitted"] = True
    return omitted


def kv_copy_skipped_ack(runner_name: str, reason: str, source_blocks: Any) -> Dict[str, Any]:
    try:
        count = len(source_blocks) if source_blocks is not None else 0
    except TypeError:
        count = 0
    LOGGER.warning(
        "%s: %s: %s; pages=%d — COW/share copies NOT mirrored (grep '%s' to audit)",
        runner_name, KV_COPY_SKIP_LOG_TAG, reason, count, KV_COPY_SKIP_LOG_TAG,
    )
    return {"copied_blocks": count, "completed": True}


def _has_decode_rows(inputs: Dict[str, Any]) -> bool:
    seq_lens = inputs[protocol.INPUT_SEQ_LENS] if protocol.INPUT_SEQ_LENS in inputs else None
    if type(seq_lens) not in (list, tuple):
        return True
    raw_q = inputs[protocol.INPUT_Q_LENS] if protocol.INPUT_Q_LENS in inputs else None
    raw_cu = inputs[protocol.INPUT_CU_SEQLENS] if protocol.INPUT_CU_SEQLENS in inputs else None
    if raw_q is not None:
        if type(raw_q) not in (list, tuple) or len(raw_q) != len(seq_lens):
            return True
        q_lens = [int(q) for q in raw_q]
    elif type(raw_cu) in (list, tuple) and len(raw_cu) == len(seq_lens) + 1:
        q_lens = [int(raw_cu[i + 1]) - int(raw_cu[i]) for i in range(len(seq_lens))]
    else:
        return True
    return any(q <= 0 for q in q_lens) or any(q == 1 and int(s) > 0 for q, s in zip(q_lens, seq_lens))


def _apply_sync_debug_init(config: Dict[str, Any]) -> bool:
    raw = config[protocol.CFG_SYNC_DEBUG] if protocol.CFG_SYNC_DEBUG in config else False
    sync_debug = raw.strip().lower() in ("1", "true", "yes", "on") if type(raw) is str else bool(raw)
    if sync_debug:
        config[protocol.CFG_SYNC_DEBUG] = True
        config["async_max_in_flight"] = 1
        config["async_token_subst"] = False
        LOGGER.warning(
            "%s sync_debug=True active on WorkerServer: forcing async_max_in_flight=1, async_token_subst=False, allowing sync forward RPC",
            protocol.SYNC_DEBUG_LOG_PREFIX,
        )
        return True
    config.setdefault("async_max_in_flight", 2)
    config.setdefault("async_token_subst", True)
    return False


def _is_sync_disallowed(inputs: Dict[str, Any], *, runner_has_async: bool = False, sync_debug: bool = False) -> bool:
    if sync_debug:
        return False
    if "dspark_phase" in inputs and inputs["dspark_phase"] is not None:
        return bool(runner_has_async)
    mode = inputs[protocol.INPUT_MODE] if protocol.INPUT_MODE in inputs else None
    if runner_has_async and mode in (protocol.MODE_DECODE, protocol.MODE_MIXED, protocol.MODE_PREFILL):
        return True
    return (
        mode == protocol.MODE_DECODE
        or (mode is None and protocol.INPUT_TOKEN_IDS in inputs)
        or (mode == protocol.MODE_MIXED and _has_decode_rows(inputs))
    )


def _require_inputs_dict(params: Dict[str, Any], method: str) -> Dict[str, Any]:
    inputs = params["inputs"] if "inputs" in params else None
    if type(inputs) is not dict:
        raise protocol.WorkerRequestError(f"{method} requires a dict param 'inputs', got {type(inputs).__name__}")
    return inputs


def _call_runner_checked(fn: Callable[[Dict[str, Any]], Any], inputs: Dict[str, Any]) -> Any:
    try:
        return fn(inputs)
    except protocol.WorkerRequestError as exc:
        raise protocol.WorkerRemoteError(str(exc)) from exc


def _validate_hidden_result(result: Any, method: str) -> Dict[str, Any]:
    if type(result) is not dict:
        raise TypeError(f"runner.{method} must return dict result")
    skipped = bool(protocol.WIRE_HIDDEN_SKIPPED_KEY in result and result[protocol.WIRE_HIDDEN_SKIPPED_KEY])
    if "hidden_states" in result and result["hidden_states"] is not None:
        protocol.TensorPayload.from_wire(result["hidden_states"]).validate()
    elif not skipped:
        raise TypeError(f"runner.{method} must return {{'hidden_states': (bytes, dtype, shape)}}")
    for key in (protocol.OUTPUT_LOGITS, protocol.OUTPUT_SAMPLED_TOKENS, protocol.OUTPUT_SAMPLED_PROBS):
        if key in result and result[key] is not None:
            protocol.TensorPayload.from_wire(result[key]).validate()
    return result


def _parse_blocks_layers(params: Dict[str, Any]) -> Tuple[List[int], Optional[List[int]], Any]:
    blocks = _validate_int_list(params["blocks"] if "blocks" in params else None, "blocks")
    raw_layers = params["layers"] if "layers" in params else None
    layers = _validate_int_list(raw_layers, "layers") if raw_layers is not None else None
    return blocks, layers, (params["tag"] if "tag" in params else None)


def _parse_fetch_args(
    params: Dict[str, Any], method: str, *, min_handle: Optional[int] = None
) -> Tuple[int, bool, int, bool]:
    handle = params[protocol.FETCH_PARAM_HANDLE] if protocol.FETCH_PARAM_HANDLE in params else None
    block = params[protocol.FETCH_PARAM_BLOCK] if protocol.FETCH_PARAM_BLOCK in params else True
    timeout_ms = params[protocol.FETCH_PARAM_TIMEOUT_MS] if protocol.FETCH_PARAM_TIMEOUT_MS in params else protocol.FETCH_TIMEOUT_MS_DEFAULT
    probe_only = params["probe_only"] if "probe_only" in params else False
    if type(handle) is not int or (min_handle is not None and handle < min_handle):
        bound = f" >= {min_handle}" if min_handle is not None else ""
        raise protocol.WorkerRequestError(f"{method} requires int 'handle'{bound}, got {handle!r}")
    if type(block) is not bool:
        raise protocol.WorkerRequestError(f"{method} 'block' must be bool, got {block!r}")
    if type(timeout_ms) is not int or timeout_ms < 0:
        raise protocol.WorkerRequestError(f"{method} 'timeout_ms' must be int >= 0, got {timeout_ms!r}")
    if type(probe_only) is not bool:
        raise protocol.WorkerRequestError(f"{method} 'probe_only' must be bool, got {probe_only!r}")
    return handle, block, timeout_ms, probe_only


def _format_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:2048]


def _validate_names_and_shapes(names_and_shapes: Any) -> None:
    if type(names_and_shapes) is not list or not names_and_shapes:
        raise TypeError(f"names_and_shapes must be a non-empty list, got {type(names_and_shapes).__name__}")
    for item in names_and_shapes:
        if type(item) not in (tuple, list) or len(item) != 2:
            raise TypeError(f"names_and_shapes item must be (name, shape), got {item!r}")
        name, shape = item
        if type(name) is not str or not name:
            raise TypeError(f"weight name must be non-empty str, got {name!r}")
        if type(shape) is not list or not all(type(d) is int and d >= 0 for d in shape):
            raise TypeError(f"weight shape must be list[int], got {shape!r} for {name!r}")


def _is_transient_accept_error(exc: OSError) -> bool:
    return exc.errno is not None and exc.errno in _TRANSIENT_ACCEPT_ERRNOS


def _sync_kv_write_completion(runner: Any, layers: Optional[List[int]], tag: Any) -> None:
    from .server import RunnerBase

    if type(runner).kv_wait_ready is not RunnerBase.kv_wait_ready:
        if tag is not None and runner.accepts_kv_tag:
            runner.kv_wait_ready(layers, tag=tag)
        else:
            runner.kv_wait_ready(layers)
        return
    cache_layers = runner.kv_layers(tag=tag) if (tag is not None and runner.accepts_kv_tag) else None
    if cache_layers is None and runner.kv is not None:
        cache_layers = runner.kv.layers
    if cache_layers is None:
        cache_layers = runner.kv_layers()
    if cache_layers is None:
        runner.kv_wait_ready(layers, tag=tag)
        return
    selected = layers if layers is not None else (cache_layers.keys() if type(cache_layers) is dict else range(len(cache_layers)))
    for layer in selected:
        cache_layers[layer].block_until_ready()


def _preflight_kv_read_frame_size(
    runner: Any, blocks: List[int], layers: Optional[List[int]], tag: Optional[str] = None
) -> None:
    if not blocks or runner.kv is None:
        return
    norm_tag = tag.strip() if type(tag) is str else ""
    parts = norm_tag.split("@") if norm_tag else [""]
    tp_div = 1
    for seg in parts[1:]:
        if seg.startswith("tp="):
            _, _, denom = seg[3:].partition("/")
            if denom.isdigit() and int(denom) > 0:
                tp_div = int(denom)
    try:
        total_layers, raw_block_nbytes = runner.kv_preflight_geometry(norm_tag or None)
    except Exception:  # noqa: BLE001
        return
    layer_count = len(layers) if layers is not None else total_layers
    if type(layer_count) is not int or layer_count <= 0 or type(raw_block_nbytes) is not int or raw_block_nbytes <= 0:
        return
    per_rank = max(1, raw_block_nbytes // tp_div) if tp_div > 1 else raw_block_nbytes
    expected = len(blocks) * layer_count * per_rank
    limit = protocol.MAX_FRAME_BYTES - _KV_READ_FRAME_OVERHEAD_SLACK
    if expected > limit:
        raise protocol.WorkerRequestError(
            f"kv_read response would exceed the frame limit: {expected}B ({len(blocks)}x{layer_count}x{per_rank}) > {limit}; split the call"
        )


def _publish_kernel_gate_config(config: Dict[str, Any]) -> None:
    combine = config["gmm_combine"] if "gmm_combine" in config else None
    single_sort = config["gmm_single_sort"] if "gmm_single_sort" in config else None
    counting_sort = config["gmm_counting_sort"] if "gmm_counting_sort" in config else None
    if combine is not None or single_sort is not None or counting_sort is not None:
        from rtp_llm.tpu.worker.kernels.gmm import combine_dispatch
        combine_dispatch.configure(combine=combine, single_sort=single_sort, counting_sort=counting_sort)
    if "gmm_disable_multi_core" in config and config["gmm_disable_multi_core"] is not None:
        from rtp_llm.tpu.worker.kernels.gmm import tokamax_adapter
        tokamax_adapter.configure(disable_multi_core=config["gmm_disable_multi_core"])
    if "router_topk_weights_f32" in config and config["router_topk_weights_f32"] is not None:
        from rtp_llm.tpu.worker.kernels import router as router_pkg
        router_pkg.configure(topk_weights_f32=config["router_topk_weights_f32"])
    shard_cfg: Dict[str, Any] = {}
    for cfg_key, arg_name in (
        ("shard_cache_dir", "cache_dir"), ("shard_cache_bytes", "max_bytes"),
        ("shard_cache_min_free_bytes", "min_free_bytes"), ("peer_shard_base_urls", "peer_base_urls"),
        ("allow_shm_shard_cache", "allow_shm"), ("shard_lru_port", "serve_port"),
        ("ple_allow_lru", "ple_allow_lru"), ("ple_pin_lru", "ple_pin"),
        ("trunk_allow_lru", "trunk_allow_lru"), ("trunk_allow_lru_write", "trunk_allow_lru_write"),
    ):
        if cfg_key in config and config[cfg_key] is not None:
            shard_cfg[arg_name] = config[cfg_key]
    if shard_cfg:
        from rtp_llm.tpu.worker.weights import remote_cache as _rc
        _rc.configure_shard_cache(**shard_cfg)
        if "serve_port" in shard_cfg:
            _rc.maybe_start_shard_lru_server()
