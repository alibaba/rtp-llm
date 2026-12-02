"""Cross-machine 2-stage Pipeline Parallel coordinator runner (L3)."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

from .. import protocol
from .multi_node_rendezvous import MultiNodeRendezvous, _redact_url  # noqa: F401
from .runtime.async_chain import TwoStageAsyncPipeline
from .runtime.runner_base import GenericAsyncRunnerMixin
from .server import RunnerBase
from .server_helpers import (
    _RUNNER_ALIAS_MAP,
    kv_copy_skipped_ack,
    load_runner_class,
    resolve_runner_alias,
)

LOGGER = logging.getLogger("rtp_llm.tpu.worker.multi_node_pipeline")

_load_runner_class = load_runner_class

_CARRY_KEYS = ("residual", "stage_carry", "aux_hidden_states", "rotary_cos_sin", "carry")
_STAGE_KEYS = (
    "model_path",
    "kv_pool",
    "dtype",
    "pp_size",
    "tp_size",
    "cp_size",
    "prefill_cp_size",
    "cp_rotate_method",
    "dp_size",
    "ep_size",
    "prefill_parallel_mode",
    "decode_parallel_mode",
    "kv_pool_layout",
    "enable_cuda_graph",
    "cuda_graph_debug_mode",
    "decode_buckets",
    "prefill_token_buckets",
    "pd_spec_draft",
    "stage_device_rotate",
    "stage_device_count",
    "glm53_mesh4",
    "spmd_tp",
    "segment_rs",
    "segment_rs_ep",
    "segment_ws",
    "attn_moe_overlap",
    "decode_jit",
    "prefill_jit",
    "layer_jit",
    "jax_trunk",
    "aot_dispatch",
    "precompile_workers",
    "compile_cache_dir",
    "jit_cache_dir",
    "async_max_in_flight",
    "async_token_subst",
    "mtp_enabled",
    "mtp_num_blocks",
    "mtp_num_layers",
    "dspark_enabled",
    "dspark_num_blocks",
    "dspark_num_layers",
    "dspark_target_layer_ids",
    "dspark_draft_dir",
    "dspark_jax",
    "shard_manifest_path",
    "worker_layout_path",
    "range_fetch",
    "release_host_weights",
    "num_blocks_by_tag",
    "device_indices",
    "config",
    "weights_loader",
)

__all__ = [
    "MultiNodeRendezvous",
    "PipelineCoordinatorRunner",
    "_RUNNER_ALIAS_MAP",
    "_load_runner_class",
    "_redact_url",
    "load_runner_class",
    "resolve_runner_alias",
]


def _merge_pools(s0: Any, s1: Any) -> Any:
    if type(s0) is int and type(s1) is int:
        return min(s0, s1)
    if not (type(s0) is dict and type(s1) is dict):
        return s0 if s0 is not None else s1
    out = dict(s0)
    for tag, v1 in s1.items():
        v0 = out.get(tag)
        if v0 is None:
            out[tag] = v1
        elif type(v0) is dict and type(v1) is dict and "num_blocks" in v0 and "num_blocks" in v1:
            out[tag] = {**v0, "num_blocks": min(int(v0["num_blocks"]), int(v1["num_blocks"]))}
        elif type(v0) is int and type(v1) is int:
            out[tag] = min(v0, v1)
    return out


def _split_layers(
    layers: Optional[List[int]], split_layer: int, op: str
) -> Tuple[Optional[List[int]], Optional[List[int]]]:
    if layers is None:
        return None, None
    s0 = [int(x) for x in layers if int(x) < split_layer]
    s1 = [int(x) for x in layers if int(x) >= split_layer]
    if op and layers != s0 + s1:
        raise ValueError(f"Interleaved Stage-0/Stage-1 layer order unsupported in {op}")
    return s0, s1


def _best_effort_gang_shutdown(client: protocol.WorkerClient, timeout: float = 5.0) -> None:
    try:
        client.gang_shutdown(timeout=timeout)
    except Exception:  # noqa: BLE001
        pass


class PipelineCoordinatorRunner(GenericAsyncRunnerMixin, RunnerBase):
    """Pod-0 coordinator running Stage 0 locally and Stage 1 over WorkerClient RPC."""

    name = "pipeline_coordinator"
    supports_kv_wire: bool = True
    accepts_kv_tag: bool = True

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        mc = config.get("config") if type(config.get("config")) is dict else {}
        raw_layers = config.get("num_layers") or mc.get("num_hidden_layers") or 0
        self._num_layers = int(raw_layers) if raw_layers else 0
        self._hidden_size = int(config.get("hidden_size") or mc.get("hidden_size") or 0)
        if config.get("split_layer") is not None:
            self._split_layer = int(config["split_layer"])
        else:
            self._split_layer = self._num_layers // 2 if self._num_layers > 1 else 0
        self.stage0_runner: Optional[RunnerBase] = None
        self.stage1_client: Optional[protocol.WorkerClient] = None
        self._s1_layer_offset: Optional[int] = None
        self._pp_async: Optional[TwoStageAsyncPipeline] = None
        self._host_future_map: Any = None

    def _build_stage_config(self, stage_idx: int) -> Dict[str, Any]:
        base = dict(self.config.get(f"stage{stage_idx}_config") or {})
        for key in _STAGE_KEYS:
            if key not in base and key in self.config:
                base[key] = self.config[key]
        end = max(self._num_layers, self._split_layer)
        base.setdefault("layer_range", [0, self._split_layer] if stage_idx == 0 else [self._split_layer, end])
        base.setdefault("is_first_stage", stage_idx == 0)
        base.setdefault("is_last_stage", stage_idx == 1)
        base.setdefault("pp_rank", stage_idx)
        base.setdefault("pp_size", 2)
        return base

    def init(self) -> Dict[str, Any]:
        inner_spec = self.config.get("inner_runner") or self.config.get("stage0_runner")
        if not inner_spec:
            raise ValueError("PipelineCoordinatorRunner requires config['inner_runner']")
        self.stage0_runner = load_runner_class(str(inner_spec))(self._build_stage_config(0))
        holder: Dict[str, Any] = {}

        def _run_s0() -> None:
            try:
                assert self.stage0_runner is not None
                holder["ack"] = self.stage0_runner.init()
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Stage-0 init failed")
                holder["exc"] = exc

        s0_thread = threading.Thread(target=_run_s0, name="pp-stage0-init", daemon=True)
        s0_thread.start()
        s1_info: Dict[str, Any] = {}
        if self.config.get("stage1_host") and self.config.get("stage1_port"):
            endpoint = (str(self.config["stage1_host"]), int(self.config["stage1_port"]))
        else:
            s1_info = MultiNodeRendezvous.from_config(self.config).wait(
                timeout_s=float(self.config.get("rendezvous_timeout_s", 600.0))
            )
            endpoint = (str(s1_info["host"]), int(s1_info["port"]))
        client = protocol.WorkerClient(
            endpoint[0], endpoint[1], timeout=float(self.config.get("rpc_timeout_s", 600.0))
        )
        try:
            client.connect()
            client.health()
            need_init = self.config.get("init_stage1", True) and not s1_info.get("initialized")
            s1_cfg = self._build_stage_config(1)
            if (s1_dir := s1_info.get("model_dir") or s1_info.get("model_path")):
                s1_cfg["model_path"] = str(s1_dir)
            if s1_info.get("manifest_path"):
                s1_cfg["shard_manifest_path"] = str(s1_info["manifest_path"])
            s1_ack = (
                client.init(s1_cfg, timeout=float(self.config.get("init_timeout_s", 1200.0)))
                if need_init
                else {"status": "ready_via_rendezvous"}
            )
        except Exception:
            _best_effort_gang_shutdown(client)
            client.close()
            s0_thread.join()
            raise
        s0_thread.join()
        if "exc" in holder:
            _best_effort_gang_shutdown(client)
            client.close()
            raise holder["exc"]
        self.stage1_client = client
        self._init_async_runner(
            self.config,
            chain_name="pp_async_chain",
            capacity=int(self.config.get("state_slots", 64) or 64),
            row_width=int(self.config.get("spec_row_width", 1) or 1),
            reset_fn=self._pp_async_reset,
        )
        if self.async_enabled:
            self._pp_async = TwoStageAsyncPipeline()
        return {"status": "ok", "pp_size": 2, "stage0": holder.get("ack"), "stage1": s1_ack}

    def _require_stages(self) -> Tuple[RunnerBase, protocol.WorkerClient]:
        if self.stage0_runner is None or self.stage1_client is None:
            raise RuntimeError("PipelineCoordinatorRunner is not initialized")
        return self.stage0_runner, self.stage1_client

    def state(self) -> Dict[str, Any]:
        s0_runner, s1_client = self._require_stages()
        s0 = s0_runner.state()
        raw1 = s1_client.state()
        r1 = raw1.get("state")
        s1 = r1 if type(r1) is dict else ({} if "state" in raw1 else raw1)
        merged = {**s0, **{k: v for k, v in s1.items() if s0.get(k) is None}}
        merged["runner"] = s1.get("runner") or s0.get("runner") or "pipeline_coordinator"
        merged["coordinator"] = "pipeline_coordinator"
        for key in ("layers", "loaded_layers"):
            if type(s0.get(key)) is list or type(s1.get(key)) is list:
                merged[key] = sorted(
                    {int(x) for x in (s0.get(key) or [])} | {int(x) for x in (s1.get(key) or [])}
                )
        if self._num_layers > 0:
            merged["num_layers"] = self._num_layers
        elif merged.get("layers"):
            merged["num_layers"] = len(merged["layers"])
        elif "num_layers" in s0 and "num_layers" in s1:
            merged["num_layers"] = int(s0["num_layers"]) + int(s1["num_layers"])
        for key in ("pools", "pools_summary", "num_blocks"):
            if key in s0 or key in s1:
                merged[key] = _merge_pools(s0.get(key), s1.get(key))
        if "weights_ready" in s0 or "weights_ready" in s1:
            merged["weights_ready"] = bool(s0.get("weights_ready") and s1.get("weights_ready"))
        if "mtp_enabled" in s0 or "mtp_enabled" in s1:
            merged["mtp_enabled"] = bool(s0.get("mtp_enabled") or s1.get("mtp_enabled"))
        l1 = s1.get("layers") if type(s1.get("layers")) is list else []
        self._s1_layer_offset = (
            self._split_layer if (l1 and min(int(x) for x in l1) == 0 and self._split_layer > 0) else 0
        )
        merged["pp_size"] = 2
        merged["split_layer"] = self._split_layer
        merged["pp_stages"] = [s0, s1]
        self._async_state_panel(merged)
        return merged

    def set_host_future_tokens(self, slot_to_token: Dict[int, int]) -> None:
        import numpy as np

        assert self.token_substitutor is not None
        if self._host_future_map is None:
            self._host_future_map = np.zeros((self.token_substitutor.layout.map_size,), dtype=np.int32)
        for slot, tok in slot_to_token.items():
            idx = -self.token_substitutor.layout.placeholder(int(slot), 0)
            if 0 < idx < self._host_future_map.shape[0]:
                self._host_future_map[idx] = int(tok)

    def _dspark_target(self) -> Any:
        s0_runner, s1_client = self._require_stages()
        flag = self.config.get("dspark_on_stage0")
        use_s0 = bool(self.config.get("mtp_on_stage0")) if flag is None else bool(flag)
        return s0_runner if use_s0 else s1_client

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if inputs.get("dspark_phase") is not None:
            return self._dspark_target().forward(inputs)
        return self._forward_via_chain(inputs) if self.async_enabled else self.forward_stage(inputs)

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
        s0_runner, s1_client = self._require_stages()
        if self._pp_async is None:
            self._pp_async = TwoStageAsyncPipeline()
        hsize = self._hidden_size or int(s0_runner.hidden_size or 0) or 1
        fmap = (
            self._host_future_map
            if (self.token_substitutor is not None and self.token_substitutor.enabled)
            else None
        )
        fut, meta = self._pp_async.submit(
            s0_runner, s1_client, dict(inputs), _CARRY_KEYS, hidden_size=hsize, host_future_map=fmap
        )
        return fut, None, meta

    def _pp_async_reset(self, dropped: List[int]) -> None:
        s0_runner, s1_client = self._require_stages()
        if s0_runner.has_async_reset_hook:
            s0_runner.on_async_reset(dropped)
        try:
            s1_client.send_request(protocol.METHOD_FORWARD_RESET)
        except protocol.WorkerRemoteError:
            pass

    def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        s0_runner, s1_client = self._require_stages()
        s0_out = s0_runner.forward_stage(inputs)
        carry = {k: s0_out[k] for k in _CARRY_KEYS if s0_out.get(k) is not None}
        s1_in = {**inputs, "hidden_states": s0_out["hidden_states"], **carry}
        return s1_client.forward_stage(s1_in)

    def _mtp_target(self) -> Any:
        s0_runner, s1_client = self._require_stages()
        return s0_runner if self.config.get("mtp_on_stage0") else s1_client

    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self._mtp_target().mtp_propose(inputs)

    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self._mtp_target().mtp_commit(inputs)

    def _map_s1(self, layers: Optional[List[int]]) -> Optional[List[int]]:
        if layers is None:
            return None
        if self._s1_layer_offset is None:
            self.state()
        return [int(layer) - (self._s1_layer_offset or 0) for layer in layers]

    def kv_read(
        self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None
    ) -> bytes:
        s0_runner, s1_client = self._require_stages()
        s0_l, s1_l = _split_layers(layers, self._split_layer, "kv_read")
        if s0_l is None or s0_l:
            raw0 = (
                s0_runner.kv_read(blocks, s0_l, tag=tag)
                if (tag is not None and s0_runner.accepts_kv_tag)
                else s0_runner.kv_read(blocks, s0_l)
            )
            b0 = bytes(raw0)
        else:
            b0 = b""
        if not (s1_l is None or s1_l):
            return b0
        mapped = self._map_s1(s1_l)
        b1 = bytes(
            s1_client.send_request(
                protocol.METHOD_KV_READ, {"blocks": list(blocks), "layers": mapped, "tag": tag}
            )
            if tag is not None
            else s1_client.kv_read(blocks, mapped)
        )
        return b0 + b1

    def kv_write(
        self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None
    ) -> int:
        s0_runner, s1_client = self._require_stages()
        raw = bytes(payload)
        s0_l, s1_l = _split_layers(layers, self._split_layer, "kv_write")
        if s0_l is None or s1_l is None:
            n0 = self._split_layer
            n1 = self._num_layers - self._split_layer
            if n0 <= 0 or n1 <= 0:
                raise ValueError(
                    f"kv_write with layers=None requires valid split "
                    f"(split={self._split_layer}, num_layers={self._num_layers})"
                )
            total_l = n0 + n1
            take0 = n0
        elif s0_l and s1_l:
            assert layers is not None
            total_l = len(layers)
            take0 = len(s0_l)
        else:
            total_l = 0
            take0 = 0
        if total_l:
            if len(raw) % total_l != 0:
                raise ValueError(
                    f"kv_write payload size {len(raw)} not divisible by {total_l} layers; "
                    f"pass explicit per-stage layers"
                )
            cut = (len(raw) // total_l) * take0
        else:
            cut = len(raw) if s0_l else 0
        if s0_l is None or s0_l:
            w0 = int(
                s0_runner.kv_write(blocks, s0_l, raw[:cut], tag=tag)
                if (tag is not None and s0_runner.accepts_kv_tag)
                else s0_runner.kv_write(blocks, s0_l, raw[:cut])
            )
        else:
            w0 = 0
        if not (s1_l is None or s1_l):
            return w0
        mapped = self._map_s1(s1_l)
        ack = (
            s1_client.send_request(
                protocol.METHOD_KV_WRITE,
                {"blocks": list(blocks), "layers": mapped, "payload": raw[cut:], "tag": tag},
            )
            if tag is not None
            else s1_client.kv_write(blocks, mapped, raw[cut:])
        )
        return w0 + int(ack["written"])

    def copy_blocks(
        self,
        source_blocks: List[int],
        target_blocks: List[int],
        layers: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        s0_runner, s1_client = self._require_stages()
        s0_l, s1_l = _split_layers(layers, self._split_layer, "")
        if s0_l is None or s0_l:
            s0_runner.copy_blocks(source_blocks, target_blocks, s0_l)
        if s1_l is None or s1_l:
            try:
                s1_client.kv_copy(source_blocks, target_blocks, self._map_s1(s1_l))
            except protocol.WorkerRemoteError as exc:
                LOGGER.warning("Stage-1 kv_copy skipped: %s", exc)
                return kv_copy_skipped_ack("pipeline_coordinator", "stage1_unsupported", source_blocks)
        return {"copied_blocks": len(source_blocks), "completed": True}

    def close_for_reinit(self) -> None:
        self.close(shutdown_stage1=False)

    def close(self, shutdown_stage1: Optional[bool] = None) -> None:
        do_sd = self.config.get("shutdown_stage1_on_close", True) if shutdown_stage1 is None else shutdown_stage1
        client = self.stage1_client
        self.stage1_client = None
        if client is not None:
            try:
                if do_sd:
                    try:
                        client.gang_shutdown(timeout=10.0)
                    except (protocol.WorkerError, protocol.ProtocolError, OSError) as exc:
                        LOGGER.warning("Stage-1 gang_shutdown failed during close: %s", exc)
            finally:
                client.close()
        if self.stage0_runner is not None:
            self.stage0_runner.close()
        if self._pp_async is not None:
            self._pp_async.close()
            self._pp_async = None
