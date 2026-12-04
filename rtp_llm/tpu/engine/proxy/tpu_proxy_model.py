"""TpuProxyModel: TPU proxy implementing the C++ PyWrappedModel forward contract."""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from rtp_llm.models_py.model_desc.block_map import get_attention_inputs_value
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs

from ...protocol import (
    AUX_HIDDEN_STATES_KEY, DEVICE_HIDDEN_HANDLE_KEY, INPUT_CACHE_DEVICE_HIDDEN, INPUT_COMPUTE_LM_HEAD,
    INPUT_LAST_TOKEN_ONLY, INPUT_SKIP_WIRE_HIDDEN, METHOD_KV_FREE, METHOD_RELEASE_REQUEST,
    MODE_DECODE, MODE_PREFILL, SYNC_DEBUG_LOG_PREFIX, SubmitAck, TensorPayload, WIRE_HIDDEN_SKIPPED_KEY,
    WorkerClient, WorkerRemoteError, WorkerRequestError,
)
from ..config.engine_config import resolve_sync_debug
from .async_forward import AsyncForwardConsumer, resolve_enabled
from .kv_sync import NativePdBridge, proxy_forward_store_hook


class _TpuFmhaPlaceholder:
    def __init__(self, kv_cache, page_size: int):
        self.kv_cache, self.page_size = kv_cache, page_size


class TpuProxyModel(GptModelBase):
    """Proxy model bridging the C++ inference engine and remote TPU worker."""

    recoverable_forward_error_type = WorkerRequestError
    supports_mixed_prefill_decode = True
    supports_mixed_pd_step = is_draft_model = False
    TRANSPORT_V1_BRIDGE, TRANSPORT_ASYNC_CONSUMER, TRANSPORT_V1_DIRECT = "v1_bridge", "async_consumer", "v1_direct"

    config: Any = None
    kv_cache: Any = None
    _worker_addr: Tuple[str, int] = ("127.0.0.1", 9790)
    _kv_cache_tag: Optional[str] = None
    _kv_cache_head_dim: Optional[int] = None
    _capture_aux_hidden: bool = False
    _native_pd_layout: Optional[str] = None
    _native_pd_tags: Optional[Tuple[str, ...]] = None
    _native_pd_tag_map: Optional[Dict[str, str]] = None
    _native_pd_expected_block_bytes: Optional[Dict[str, int]] = None
    _client: Optional["WorkerClient"] = None
    _async_forward: Optional["AsyncForwardConsumer"] = None
    _last_device_hidden_handle: Optional[int] = None
    _page_size: int = 128
    _native_pd_bridge: Optional["NativePdBridge"] = None
    _forward_transport: Optional[str] = None
    _kv_copy_mirror_skip_reason: Optional[str] = None
    _logged_mixed_pd_mode: bool = False
    _parallel_cfg: Any = None
    _tp_size = _ep_size = _dp_size = _pp_size = _cp_size = _world_size = 1
    _world_rank = _tp_rank = _tp_root_rank = 0
    _tp_group: Any = None
    supports_pd_prefix_cache: bool = False
    supports_layer_scoped_kv_copy: bool = False
    supports_draft_kv_sync: bool = False
    supports_device_lm_head: bool = False
    supports_device_sampling: bool = False
    _max_prefill_tokens: Optional[int] = None
    _suppress_tp_store_hook: bool = False
    sync_debug: bool = False

    def __init__(
        self, config, parallelism_config, weight, max_generate_batch_size: int,
        fmha_config=None, py_hw_kernel_config=None, device_resource_config=None,
        worker_addr: Optional[Tuple[str, int]] = None, kv_cache_tag: Optional[str] = None,
        kv_cache_head_dim: Optional[int] = None, capture_aux_hidden: bool = False,
        native_pd_layout: Optional[str] = None, native_pd_tags: Optional[Tuple[str, ...]] = None,
        native_pd_tag_map: Optional[Dict[str, str]] = None, native_pd_expected_block_bytes: Optional[Dict[str, int]] = None,
        supports_pd_prefix_cache: bool = False, max_prefill_tokens: Optional[int] = None,
        supports_device_lm_head: bool = False, supports_device_sampling: bool = False,
    ):
        del device_resource_config
        super().__init__(config, parallelism_config, weight, max_generate_batch_size=max_generate_batch_size, fmha_config=fmha_config, py_hw_kernel_config=py_hw_kernel_config)
        self._disable_capture_context()
        if worker_addr is None:
            from rtp_llm.tpu.engine.config.engine_config import cfg_int
            from rtp_llm.tpu.engine.runtime.spawn import resolved_worker_addr
            addr = resolved_worker_addr() or ("127.0.0.1", cfg_int(None, "worker_port", 9790))
        else:
            addr = worker_addr
        self._worker_addr, self._kv_cache_tag = addr, kv_cache_tag
        self._kv_cache_head_dim = None if kv_cache_head_dim is None else int(kv_cache_head_dim)
        self._capture_aux_hidden, self._native_pd_layout = bool(capture_aux_hidden), native_pd_layout
        self._native_pd_tags = tuple(native_pd_tags) if native_pd_tags else None
        self._native_pd_tag_map = dict(native_pd_tag_map) if native_pd_tag_map else None
        self._native_pd_expected_block_bytes = dict(native_pd_expected_block_bytes) if native_pd_expected_block_bytes else None
        self.supports_pd_prefix_cache = bool(supports_pd_prefix_cache)
        if max_prefill_tokens is not None and int(max_prefill_tokens) <= 0:
            raise ValueError(f"max_prefill_tokens must be positive, got {max_prefill_tokens!r}")
        self._max_prefill_tokens = None if max_prefill_tokens is None else int(max_prefill_tokens)
        self._client = self._fetch_client = self._async_forward = self._forward_transport = None
        self._owns_client = True
        self.sync_debug = resolve_sync_debug()
        if self.sync_debug:
            logging.getLogger(__name__).warning(
                "%s sync_debug=True enabled on TpuProxyModel: forcing in_flight=1 and allowing sync forward",
                SYNC_DEBUG_LOG_PREFIX,
            )
        self._suppress_tp_store_hook = False
        self._draft_kv_models: List["TpuProxyModel"] = []
        self._dev_handles_by_rpc: Dict[int, int] = {}
        self._pending_target_dev_handles: List[int] = []
        self._pending_target_dev_handle: Optional[int] = None
        self._page_size = self._resolve_init_page_size(config)
        from rtp_llm.tpu.engine.proxy.parallel import configure_proxy_parallelism

        configure_proxy_parallelism(self, parallelism_config)
        tp_distributed = int(self._tp_size or 1) > 1 and int(self._world_size or 1) > 1
        self.supports_device_lm_head = bool(supports_device_lm_head) and not tp_distributed
        self.supports_device_sampling = bool(supports_device_sampling) and not tp_distributed
        self._native_pd_bridge = NativePdBridge(addr)

    def register_draft_kv_model(self, draft_model: Optional["TpuProxyModel"]) -> None:
        if draft_model is None or draft_model is self or "supports_draft_kv_sync" not in dir(draft_model):
            return
        if not bool(draft_model.supports_draft_kv_sync):
            return
        if "_draft_kv_models" not in dir(self):
            self._draft_kv_models = []
        if draft_model not in self._draft_kv_models:
            self._draft_kv_models.append(draft_model)
        draft_model._target_kv_model = self

    @staticmethod
    def _resolve_init_page_size(config: Any) -> int:
        if "TPU_PAGE_SIZE" in os.environ and str(os.environ["TPU_PAGE_SIZE"]).strip():
            return int(str(os.environ["TPU_PAGE_SIZE"]).strip())
        if config is not None and config.attn_config is not None:
            tpb = config.attn_config.tokens_per_block
            if type(tpb) is int and tpb > 0:
                return tpb
        return 128

    @property
    def exports_pd_prefill_kv_in_forward(self) -> bool:
        return self._native_pd_bridge is not None and bool(self._native_pd_bridge.enabled) and self._native_pd_bridge.role == "PREFILL"

    @property
    def supports_async_forward(self) -> bool:
        return self._resolve_forward_transport() == self.TRANSPORT_ASYNC_CONSUMER

    def _resolve_forward_transport(self) -> str:
        if self._forward_transport is not None:
            return self._forward_transport
        bridge, async_gate = self._native_pd_bridge, resolve_enabled()
        eff_sync_debug = bool(self.sync_debug) if "sync_debug" in dir(self) else resolve_sync_debug()
        from rtp_llm.tpu.engine.proxy.parallel import resolve_proxy_transport

        transport, warning = resolve_proxy_transport(self, async_gate=async_gate, transport_v1_direct=self.TRANSPORT_V1_DIRECT, transport_v1_bridge=self.TRANSPORT_V1_BRIDGE, transport_async_consumer=self.TRANSPORT_ASYNC_CONSUMER, sync_debug=eff_sync_debug)
        if warning:
            print(warning, flush=True)
        self._forward_transport = transport
        print(f"[tpu-proxy] forward transport resolved: {transport} (bridge={'absent' if bridge is None else ('enabled' if bool(bridge.enabled) else 'present')}, async_gate={int(async_gate)}, sync_debug={int(eff_sync_debug)})", flush=True)
        return transport

    def _ensure_async_consumer(self) -> "AsyncForwardConsumer":
        bridge = self._native_pd_bridge
        eff_sync_debug = bool(self.sync_debug) if "sync_debug" in dir(self) else resolve_sync_debug()
        if bridge is not None and bool(bridge.enabled):
            if self._async_forward is None:
                if "_ensure_fetch_conn" in dir(bridge):
                    self._async_forward = AsyncForwardConsumer(lambda: self._native_pd_bridge, fetch_client_getter=lambda: self._native_pd_bridge._ensure_fetch_conn(), sync_debug=eff_sync_debug)
                else:
                    self._async_forward = AsyncForwardConsumer(lambda: self._native_pd_bridge, sync_debug=eff_sync_debug)
        else:
            self._client = self._client or WorkerClient(*self._worker_addr)
            if self._async_forward is None:
                if "_owns_client" in dir(self) and bool(self._owns_client) and type(self._client) is WorkerClient:
                    fc = self._fetch_client if ("_fetch_client" in dir(self) and self._fetch_client is not None) else WorkerClient(*self._worker_addr)
                    self._fetch_client = fc
                    self._async_forward = AsyncForwardConsumer(lambda: self._client, fetch_client_getter=lambda: self._fetch_client, sync_debug=eff_sync_debug)
                else:
                    self._async_forward = AsyncForwardConsumer(lambda: self._client, sync_debug=eff_sync_debug)
        return self._async_forward

    def _record_dev_handle(self, res: Any) -> None:
        if type(res) is dict and DEVICE_HIDDEN_HANDLE_KEY in res and res[DEVICE_HIDDEN_HANDLE_KEY] is not None:
            self._last_device_hidden_handle = int(res[DEVICE_HIDDEN_HANDLE_KEY])

    def _save_dev_handle_by_rpc(self, rpc_handle: int, dev_hdl: int) -> None:
        by_rpc = self._dev_handles_by_rpc if "_dev_handles_by_rpc" in dir(self) else {}
        key = int(rpc_handle)
        by_rpc.pop(key, None)
        by_rpc[key] = int(dev_hdl)
        while len(by_rpc) > 256:
            by_rpc.pop(next(iter(by_rpc)), None)
        self._dev_handles_by_rpc = by_rpc

    @staticmethod
    def _input_sampling_flags(inputs: PyModelInputs) -> Tuple[bool, bool]:
        in_dirs = dir(inputs)
        return (
            bool(inputs.compute_lm_head) if "compute_lm_head" in in_dirs else False,
            bool(inputs.return_sampled_tokens) if "return_sampled_tokens" in in_dirs else False,
        )

    @staticmethod
    def _input_need_all_logits(inputs: PyModelInputs) -> bool:
        return bool(inputs.need_all_logits) if "need_all_logits" in dir(inputs) else False

    def _should_skip_wire_hidden(self, inputs: PyModelInputs, want_lm: bool, drafts: Any) -> bool:
        return (
            want_lm
            and not bool(self._capture_aux_hidden)
            and self._no_full_hidden_requested(inputs)
            and self._can_skip_wire_hidden(drafts)
        )

    @staticmethod
    def _no_full_hidden_requested(inputs: PyModelInputs) -> bool:
        return (
            not bool(inputs.capture_hidden_states)
            and not bool(inputs.need_all_hidden_states)
            and not bool(inputs.need_all_logits)
        )

    def _can_skip_wire_hidden(self, drafts: List[Any]) -> bool:
        if bool(self.is_draft_model) or not bool(self._capture_aux_hidden):
            return True
        if not drafts:
            return False
        return all(
            "_dspark_phase" not in dir(d)
            and (
                not ("mtp_commit_and_propose_batch" in dir(d) and d.mtp_commit_and_propose_batch is None)
                or ("supports_draft_kv_sync" in dir(d) and bool(d.supports_draft_kv_sync))
            )
            for d in drafts
        )

    def _enqueue_target_dev_handle(self, dev_hdl: int, *, clear_existing: bool = False) -> None:
        q = list(self._pending_target_dev_handles) if ("_pending_target_dev_handles" in dir(self) and not clear_existing) else []
        q.append(int(dev_hdl))
        self._pending_target_dev_handles = q
        self._pending_target_dev_handle = q[0]

    def _pop_target_dev_handle(self) -> Optional[int]:
        q = self._pending_target_dev_handles if "_pending_target_dev_handles" in dir(self) else None
        direct = self._pending_target_dev_handle if "_pending_target_dev_handle" in dir(self) else None
        if q:
            head = int(q.pop(0))
            self._pending_target_dev_handle = q[0] if q else None
            return head
        if direct is not None:
            self._pending_target_dev_handle = None
            return int(direct)
        return None

    @staticmethod
    def _clear_draft_target_dev_handles(drafts: List[Any]) -> None:
        for d in drafts:
            if "_pending_target_dev_handles" in dir(d):
                d._pending_target_dev_handles = []
            d._pending_target_dev_handle = None

    def _push_draft_target_dev_handle(self, dev_hdl: int, *, clear_existing: bool = False) -> None:
        drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
        for d in drafts:
            if "_enqueue_target_dev_handle" in dir(d):
                d._enqueue_target_dev_handle(int(dev_hdl), clear_existing=clear_existing)
            else:
                d._pending_target_dev_handle = int(dev_hdl)

    def _record_fetched_dev_handle(self, rpc_handle: int, dev_hdl: int) -> None:
        self._save_dev_handle_by_rpc(rpc_handle, dev_hdl)
        self._last_device_hidden_handle = int(dev_hdl)
        self._push_draft_target_dev_handle(int(dev_hdl), clear_existing=False)

    def device_hidden_handle_for(self, rpc_handle: int) -> Optional[int]:
        by_rpc = self._dev_handles_by_rpc if "_dev_handles_by_rpc" in dir(self) else {}
        if int(rpc_handle) in by_rpc:
            return int(by_rpc[int(rpc_handle)])
        af = self._async_forward if "_async_forward" in dir(self) else None
        if af is not None and "device_hidden_handle_for" in dir(af):
            return af.device_hidden_handle_for(int(rpc_handle))
        return None

    def _client_forward(self, payload: dict) -> dict:
        transport, bridge = self._resolve_forward_transport(), self._native_pd_bridge
        eff_sync_debug = bool(self.sync_debug) if "sync_debug" in dir(self) else resolve_sync_debug()
        from rtp_llm.tpu.engine.proxy.async_forward import is_decode_payload

        if transport != self.TRANSPORT_ASYNC_CONSUMER and is_decode_payload(payload) and not eff_sync_debug:
            raise WorkerRequestError(f"TPU decode is async-only; synchronous transport {transport!r} is forbidden for decode")
        if transport == self.TRANSPORT_V1_BRIDGE:
            assert bridge is not None
            return bridge.forward(payload)
        if transport == self.TRANSPORT_ASYNC_CONSUMER:
            res = self._ensure_async_consumer().forward(payload)
            self._record_dev_handle(res)
            return res
        self._client = self._client or WorkerClient(*self._worker_addr)
        return self._client.forward(payload)

    def _client_forward_submit(self, payload: dict, *, client_window: int = 2) -> "SubmitAck":
        transport = self._resolve_forward_transport()
        if transport != self.TRANSPORT_ASYNC_CONSUMER:
            raise WorkerRequestError(f"forward_submit requires async consumer transport, got {transport!r}")
        ack = self._ensure_async_consumer().submit_async(payload, client_window=client_window)
        if ack.device_hidden_handle is not None:
            self._save_dev_handle_by_rpc(ack.handle, ack.device_hidden_handle)
            self._last_device_hidden_handle = ack.device_hidden_handle
        return ack

    def _client_forward_fetch(self, handle: Optional[int] = None, *, block: bool = True, timeout_ms: Optional[int] = None) -> dict:
        res = self._ensure_async_consumer().fetch_async(handle, block=block, timeout_ms=timeout_ms)
        self._record_dev_handle(res)
        if handle is not None and type(res) is dict and ("ready" not in res or res["ready"] is not False) and (DEVICE_HIDDEN_HANDLE_KEY in res and res[DEVICE_HIDDEN_HANDLE_KEY] is not None):
            self._save_dev_handle_by_rpc(handle, res[DEVICE_HIDDEN_HANDLE_KEY])
        return res

    def _rpc_client(self) -> Any:
        bridge = self._native_pd_bridge
        if bridge is not None and bool(bridge.enabled):
            return bridge
        self._client = self._client or WorkerClient(*self._worker_addr)
        return self._client

    def release_request(self, request_id: Any) -> bool:
        res = self._rpc_client().send_request(METHOD_RELEASE_REQUEST, {"request_id": request_id})
        return bool(type(res) is dict and "released" in res and res["released"])

    def kv_free(self, blocks: List[int], *, tag: Optional[str] = None) -> int:
        if not blocks:
            return 0
        params: Dict[str, Any] = {"blocks": [int(b) for b in blocks]}
        if tag is not None:
            params["tag"] = tag
        res = self._rpc_client().send_request(METHOD_KV_FREE, params)
        return int(res["freed_blocks"]) if (type(res) is dict and "freed_blocks" in res) else len(blocks)

    def _forward_draft_kv_sync(
        self, is_export: bool, request_id: int, blocks_by_tag: Dict[str, List[int]],
        remaining_timeout_ms: int, deadline: Optional[float],
    ) -> None:
        drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
        if not drafts or not blocks_by_tag:
            return
        import time

        t_raw = int(remaining_timeout_ms)
        for draft in drafts:
            ntags = draft._native_pd_tags if "_native_pd_tags" in dir(draft) else None
            ktag = draft._kv_cache_tag if "_kv_cache_tag" in dir(draft) else None
            allowed = tuple(ntags) if ntags else ((ktag,) if ktag else ())
            if not allowed:
                continue
            draft_blocks = {tag: ids for tag, ids in blocks_by_tag.items() if tag in allowed and ids}
            if not draft_blocks:
                continue
            rem_ms = max(1, int((deadline - time.monotonic()) * 1000.0)) if deadline is not None else t_raw
            if is_export:
                draft.on_kv_cache_export(request_id, draft_blocks, rem_ms)
            else:
                draft.on_kv_cache_loaded(request_id, draft_blocks, rem_ms)

    def on_kv_cache_export(self, request_id: int, blocks_by_tag: Dict[str, List[int]], remaining_timeout_ms: int) -> None:
        """Export completed TPU HBM KV blocks into host staging buffers before Memory/Disk admission."""
        if not blocks_by_tag or not any(blocks_by_tag.values()):
            return
        import time

        t_raw = int(remaining_timeout_ms)
        deadline = (time.monotonic() + t_raw / 1000.0) if t_raw > 0 else None
        bridge = self._native_pd_bridge
        if bridge is not None:
            from rtp_llm.tpu.engine.proxy.kv_sync import resolve_native_pd_layers

            pd_spec = resolve_native_pd_layers(self)
            bridge.export_local_cache(
                self.kv_cache,
                request_id,
                blocks_by_tag,
                remaining_timeout_ms,
                tag=pd_spec.tag,
                head_dim=pd_spec.head_dim,
                tags=pd_spec.tags,
                layout=pd_spec.layout,
                tag_map=pd_spec.tag_map,
                **({"expected_by_tag": pd_spec.expected_block_bytes} if pd_spec.expected_block_bytes else {}),
            )
        self._forward_draft_kv_sync(True, request_id, blocks_by_tag, t_raw, deadline)

    def on_kv_cache_loaded(self, request_id: int, blocks_by_tag: Dict[str, List[int]], remaining_timeout_ms: int):
        if not blocks_by_tag or not any(blocks_by_tag.values()):
            return
        import time

        t_raw = int(remaining_timeout_ms)
        deadline = (time.monotonic() + t_raw / 1000.0) if t_raw > 0 else None
        bridge = self._native_pd_bridge
        if bridge is not None:
            from rtp_llm.tpu.engine.proxy.kv_sync import resolve_native_pd_layers

            pd_spec = resolve_native_pd_layers(self)
            bridge.import_loaded(
                self.kv_cache,
                request_id,
                blocks_by_tag,
                remaining_timeout_ms,
                tag=pd_spec.tag,
                head_dim=pd_spec.head_dim,
                tags=pd_spec.tags,
                layout=pd_spec.layout,
                tag_map=pd_spec.tag_map,
            )
        self._forward_draft_kv_sync(False, request_id, blocks_by_tag, t_raw, deadline)

    def on_kv_cache_copy(self, mapping: "torch.Tensor", group_tags):
        """Mirror allocator page copies in worker KV before forward (single- or multi-group)."""
        def skip_mirror(reason: str):
            if self._kv_copy_mirror_skip_reason is None:
                self._kv_copy_mirror_skip_reason = reason[:512]
                print(f"[tpu-proxy] kv copy mirror skipped: {reason} (group_tags={list(group_tags)})", flush=True)

        def _dispatch_copy(src: List[int], dst: List[int], *, layers: Optional[List[int]] = None) -> None:
            if self._native_pd_bridge is not None:
                if layers is None:
                    self._native_pd_bridge.copy_blocks(src, dst)
                else:
                    self._native_pd_bridge.copy_blocks(src, dst, layers=layers)
            else:
                self._client = self._client or WorkerClient(*self._worker_addr)
                res = self._client.kv_copy(src, dst) if layers is None else self._client.kv_copy(src, dst, layers=layers)
                if type(res) is not dict or ("copied_blocks" not in res or res["copied_blocks"] != len(src)) or ("completed" not in res or res["completed"] is not True):
                    raise RuntimeError("worker did not acknowledge completed KV copy")

        def apply_copy():
            if mapping.device.type != "cpu" or mapping.dtype != torch.int32 or mapping.ndim != 2 or mapping.shape[1] != 3:
                raise ValueError("KV copy mapping must be CPU int32 [N,3]")
            if not mapping.numel():
                return
            if self.kv_cache is None:
                raise RuntimeError("TPU KV copy requires the engine KV cache host views")
            tag_list = [str(t) for t in group_tags]
            if not tag_list:
                skip_mirror("TPU KV copy received empty group_tags")
                return
            kv_tag = self._kv_cache_tag if "_kv_cache_tag" in dir(self) else None
            kv_hd = self._kv_cache_head_dim if "_kv_cache_head_dim" in dir(self) else None
            pd_layout = self._native_pd_layout if "_native_pd_layout" in dir(self) else None
            ntags = self._native_pd_tags if "_native_pd_tags" in dir(self) else None
            rows = mapping.tolist()
            if len(tag_list) == 1 and not ntags:
                try:
                    tag, layers = NativePdBridge._layers(self.kv_cache, tag=kv_tag, head_dim=kv_hd, layout=pd_layout)
                except (RuntimeError, ValueError) as exc:
                    skip_mirror(str(exc))
                    return
                if tag_list != [tag]:
                    skip_mirror(f"TPU KV copy requires one matching MHA cache tag; engine={tag!r} vs allocator={tag_list}")
                    return
                if any(row[0] != 0 for row in rows):
                    raise ValueError("KV copy mapping has an invalid cache group index")
                cap, src, dst = layers[0][1].shape[0], [r[1] for r in rows], [r[2] for r in rows]
                if any(b <= 0 or b >= cap for b in src + dst):
                    raise ValueError("KV copy mapping has a page outside the allocated pool")
                if len(set(dst)) != len(dst):
                    raise ValueError("KV copy target pages must be unique")
                _dispatch_copy(src, dst)
                return
            from rtp_llm.tpu.engine.proxy.kv_sync import resolve_transfer_plans
            try:
                plans = resolve_transfer_plans(self.kv_cache, tags=tag_list, head_dim=kv_hd, layout=pd_layout)
            except (RuntimeError, ValueError) as exc:
                skip_mirror(str(exc))
                return
            if [p.tag for p in plans] != tag_list or (ntags and not set(tag_list).issubset(set(ntags))):
                skip_mirror(f"TPU KV copy cache tags mismatch; engine={ntags or [p.tag for p in plans]!r} vs allocator={tag_list}")
                return
            if any(not (0 <= row[0] < len(tag_list)) for row in rows):
                raise ValueError("KV copy mapping has an invalid cache group index")
            by_grp: Dict[int, List[Tuple[int, int]]] = {}
            for gidx, s_blk, d_blk in rows:
                by_grp.setdefault(int(gidx), []).append((int(s_blk), int(d_blk)))
            seen_ops: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
            for gidx, pairs in by_grp.items():
                cap = plans[gidx].capacity
                g_src, g_dst = [p[0] for p in pairs], [p[1] for p in pairs]
                if any(b <= 0 or b >= cap for b in g_src + g_dst):
                    raise ValueError("KV copy mapping has a page outside the allocated pool")
                if len(set(g_dst)) != len(g_dst):
                    raise ValueError("KV copy target pages must be unique")
                key = (tuple(g_src), tuple(g_dst))
                if key not in seen_ops:
                    seen_ops.append(key)
            if len(seen_ops) > 1 or (len(tag_list) > 1 and by_grp and len(by_grp) != len(tag_list)) or (ntags and len(tag_list) < len(ntags)):
                layer_scoped = bool(self.supports_layer_scoped_kv_copy) if "supports_layer_scoped_kv_copy" in dir(self) else False
                if layer_scoped and by_grp:
                    per_grp_layers = {gi: [int(e.layer_id) for e in plans[gi].entries] for gi in range(len(plans))}
                    chk_plans = resolve_transfer_plans(self.kv_cache, tags=list(ntags), head_dim=kv_hd, layout=pd_layout) if (ntags and len(tag_list) < len(ntags)) else plans
                    all_layers = [int(e.layer_id) for p in chk_plans for e in p.entries]
                    if all(bool(per_grp_layers[gidx]) for gidx in by_grp) and len(set(all_layers)) == len(all_layers):
                        for gidx, pairs in sorted(by_grp.items()):
                            _dispatch_copy([p[0] for p in pairs], [p[1] for p in pairs], layers=per_grp_layers[gidx])
                        return
                if len(seen_ops) > 1 or (len(tag_list) > 1 and by_grp and len(by_grp) != len(tag_list)) or (ntags and len(tag_list) < len(ntags)):
                    raise ValueError("KV copy mapping has distinct or partial-group (src, dst) block pairs across cache groups; tagless kv_copy cannot scope per group")
            if seen_ops:
                _dispatch_copy(list(seen_ops[0][0]), list(seen_ops[0][1]))

        if self._tp_size == 1:
            apply_copy()
            return
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError("TPU KV copy requires initialized TP communication")
        status, error = torch.zeros(1, dtype=torch.int32), None
        if int(self._tp_rank) == 0:
            try:
                apply_copy()
            except Exception as exc:
                status[0], error = 1, exc
        group = self._tp_group
        if group is None and int(self._world_size or 1) > int(self._tp_size or 1):
            from rtp_llm.tpu.engine.proxy.parallel import resolve_tp_group
            group = self._tp_group = resolve_tp_group(int(self._world_size), int(self._tp_size))
        dist.broadcast(status, src=int(self._tp_root_rank), **({"group": group} if group is not None else {}))
        if status.item():
            raise WorkerRemoteError("TPU allocator KV copy failed on rank zero") from error

    @staticmethod
    def _input_hiddens_wire(inputs: PyModelInputs) -> Optional[tuple]:
        from rtp_llm.tpu.engine.proxy.parallel import encode_hiddens_wire
        return encode_hiddens_wire(inputs.input_hiddens, WorkerRequestError)

    @staticmethod
    def _decode_hidden(result: dict) -> "torch.Tensor":
        if type(result) is dict and (
            (WIRE_HIDDEN_SKIPPED_KEY in result and result[WIRE_HIDDEN_SKIPPED_KEY] is True)
            or ("hidden_states" not in result or result["hidden_states"] is None)
        ):
            return torch.empty((0, 0), dtype=torch.bfloat16)
        from rtp_llm.tpu.engine.proxy.parallel import decode_wire_bfloat16
        return decode_wire_bfloat16(result["hidden_states"], "forward", TensorPayload)

    def _forward_tp_outputs_pair(self, payload: dict, raw_attn: Any, mode: str, store_hook: Any = None) -> Tuple["torch.Tensor", Optional["torch.Tensor"]]:
        import torch.distributed as dist
        if not dist.is_initialized():
            raise RuntimeError("TP>1 requires initialized torch.distributed (gloo) for TPU proxy broadcast")
        from rtp_llm.tpu.engine.proxy.parallel import forward_tp_broadcast
        effective_hook = (lambda *_a, **_kw: False) if self._suppress_tp_store_hook else (store_hook if store_hook is not None else proxy_forward_store_hook)
        return forward_tp_broadcast(self, payload, raw_attn, mode, aux_key=AUX_HIDDEN_STATES_KEY, tensor_payload_cls=TensorPayload, store_hook=effective_hook, req_err_cls=WorkerRequestError, remote_err_cls=WorkerRemoteError)

    def _forward_tp_outputs(self, payload: dict, raw_attn: Any, mode: str, store_hook: Any = None) -> "PyModelOutputs":
        hidden, aux = self._forward_tp_outputs_pair(payload, raw_attn, mode, store_hook=store_hook)
        return PyModelOutputs(hidden.contiguous(), mtp_target_hidden_states=aux.contiguous()) if aux is not None else PyModelOutputs(hidden.contiguous())

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        self.kv_cache = init_resource.kv_cache
        is_spec = bool(init_resource.is_speculative)
        if is_spec:
            self._capture_aux_hidden = True
        if self._native_pd_bridge is not None and (
            self._native_pd_bridge.enabled
            or (self._native_pd_bridge.role == "PDFUSION" and bool(self._native_pd_tags))
        ):
            if is_spec and self.is_draft_model and self.kv_cache is None:
                raise RuntimeError("native TPU PD speculative cache import is not implemented")
            if self.kv_cache is not None and (not self.is_draft_model or bool(self._native_pd_tags)):
                from rtp_llm.tpu.engine.proxy.kv_sync import resolve_native_pd_layers, resolve_transfer_plans
                pd_spec = resolve_native_pd_layers(self)
                if self._native_pd_tags:
                    plans = resolve_transfer_plans(self.kv_cache, tags=pd_spec.tags, head_dim=pd_spec.head_dim, layout=pd_spec.layout)
                    NativePdBridge.validate_expected_block_bytes(plans, self._native_pd_expected_block_bytes, tag_map=pd_spec.tag_map)
                else:
                    self._native_pd_bridge._layers(self.kv_cache, tag=pd_spec.tag, head_dim=pd_spec.head_dim, layout=pd_spec.layout)
        return True

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False, cuda_graph_selection_mode: Any = None):
        del inputs, is_cuda_graph, cuda_graph_selection_mode
        return _TpuFmhaPlaceholder(self.kv_cache, self._page_size)

    def _extra_payload_inputs(self, block_tables, mode: str, num_seqs: int, seq_lens) -> Optional[Dict[str, Any]]:
        del block_tables, mode, num_seqs, seq_lens
        return None

    @staticmethod
    def _has_multimodal_features(mm: Any) -> bool:
        if mm is None:
            return False
        attrs = dir(mm)
        if "multimodal_features" in attrs:
            if mm.multimodal_features:
                return True
            if "mm_features_locs" in attrs:
                locs = mm.mm_features_locs
                if locs is not None:
                    return int(locs.numel()) > 0 if "numel" in dir(locs) else len(locs) > 0
            return False
        return True

    def _build_chunked_prefill_specs(
        self, inputs: PyModelInputs, attn: Any, raw_attn: Any, token_ids: List[int],
        seq_lens: List[int], q_lens: List[int], blocks: List[List[int]], *,
        positions_override: Optional[List[int]] = None, rids_override: Optional[List[Optional[int]]] = None,
        cbt_override: Optional[Dict[str, List[List[int]]]] = None, hiddens_override: Any = None,
    ) -> List[Tuple[Any, bool]]:
        assert self._max_prefill_tokens is not None
        cap, total = int(self._max_prefill_tokens), len(token_ids)
        if self._has_multimodal_features(inputs.multimodal_inputs) and (total > cap or any(int(q) > cap for q in q_lens)):
            raise WorkerRequestError(f"TPU chunked prefill does not support multimodal inputs exceeding max_prefill_tokens={cap}")
        ps = int(self._page_size or 0)
        if ps > 0 and cap < ps and any(int(q) > cap for q in q_lens):
            raise WorkerRequestError(f"max_prefill_tokens={cap} < page_size={ps}; cannot page-align chunked prefill")
        stride = (cap // ps) * ps if ps > 0 and cap >= ps else cap
        from rtp_llm.tpu.engine.proxy.mixed_pd import (
            ChunkedPayloadSpec, build_forward_payload, extract_cache_block_tables,
            extract_explicit_request_ids, log_prefix_reuse_if_hit,
        )
        from rtp_llm.tpu.engine.proxy.multimodal import normalize_1d_positions
        from rtp_llm.tpu.engine.proxy.parallel import encode_hiddens_wire
        positions = positions_override if positions_override is not None else normalize_1d_positions(inputs.combo_position_ids, total, seq_lens, q_lens)
        rids = rids_override if rids_override is not None else extract_explicit_request_ids(inputs, attn, len(q_lens))
        cbt = cbt_override if cbt_override is not None else extract_cache_block_tables(raw_attn, self._kv_cache_tag)
        hiddens = hiddens_override if hiddens_override is not None else inputs.input_hiddens
        has_h = hiddens is not None and hiddens.numel() > 0
        if has_h and hiddens.dim() == 2 and hiddens.size(0) != total:
            raise WorkerRequestError(f"input_hiddens row count {hiddens.size(0)} != total_tokens {total}")
        log_prefix_reuse_if_hit(MODE_PREFILL, q_lens, seq_lens)
        no_store, is_tv = (lambda *_a, **_kw: False), bool(attn.is_target_verify)
        want_lm, want_sm = self._input_sampling_flags(inputs)
        need_all_lg = self._input_need_all_logits(inputs)
        drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
        skip_wire = self._should_skip_wire_hidden(inputs, want_lm, drafts)
        spec_pairs: List[Tuple[ChunkedPayloadSpec, bool]] = []
        bat_seqs: List[Tuple[int, int, int]] = []
        bat_tokens, tok_off = 0, 0

        def _emit(sub_toks: List[int], sub_pos: List[int], sub_blks: List[List[int]], sub_seqs: List[int], sub_qs: List[int], sub_r: Optional[List[Optional[int]]], sub_c: Optional[Dict[str, List[List[int]]]], sub_h: Any, *, sub_lm: bool, sub_sm: bool) -> None:
            hw = encode_hiddens_wire(sub_h, WorkerRequestError) if sub_h is not None else None
            pl = build_forward_payload(
                self, sub_toks, sub_pos, sub_blks, sub_seqs, sub_qs, MODE_PREFILL, rids=sub_r,
                cache_block_tables=sub_c, is_target_verify=is_tv, hiddens_wire=hw,
                compute_lm_head=sub_lm, return_sampled_tokens=sub_sm, need_all_logits=need_all_lg,
            )
            if skip_wire:
                pl[INPUT_SKIP_WIRE_HIDDEN] = True
            spec_pairs.append((ChunkedPayloadSpec(payload=pl, raw_attn=raw_attn, mode=MODE_PREFILL, q_lens=list(sub_qs), store_hook=no_store), sub_lm))

        def _flush() -> None:
            nonlocal bat_seqs, bat_tokens
            if not bat_seqs:
                return
            s0, e0 = bat_seqs[0][1], bat_seqs[-1][1] + bat_seqs[-1][2]
            idxs = [x[0] for x in bat_seqs]
            sub_r = [rids[i] for i in idxs] if rids is not None else None
            sub_c = {t: [rows[i] for i in idxs] for t, rows in cbt.items()} if cbt else None
            _emit(token_ids[s0:e0], positions[s0:e0], [blocks[i] for i in idxs], [int(seq_lens[i]) for i in idxs], [int(q_lens[i]) for i in idxs], sub_r, sub_c, hiddens[s0:e0] if has_h else None, sub_lm=want_lm, sub_sm=want_sm)
            bat_seqs, bat_tokens = [], 0

        for i, q in enumerate(q_lens):
            q_i, s_i = int(q), int(seq_lens[i])
            if q_i <= cap:
                if bat_seqs and bat_tokens + q_i > cap:
                    _flush()
                bat_seqs.append((i, tok_off, q_i))
                bat_tokens += q_i
            else:
                _flush()
                sub_r = [rids[i]] if rids is not None else None
                sub_c = {t: [rows[i]] for t, rows in cbt.items()} if cbt else None
                off = 0
                while off < q_i:
                    c_len = min(stride, q_i - off)
                    is_final = (off + c_len) >= q_i
                    _emit(token_ids[tok_off + off : tok_off + off + c_len], positions[tok_off + off : tok_off + off + c_len], [blocks[i]], [s_i + off], [c_len], sub_r, sub_c, hiddens[tok_off + off : tok_off + off + c_len] if has_h else None, sub_lm=(want_lm and (is_final or (need_all_lg and not want_sm))), sub_sm=(want_sm and is_final))
                    off += c_len
            tok_off += q_i
        _flush()
        return spec_pairs

    @staticmethod
    def _assemble_chunked_outputs(outs: List[PyModelOutputs], spec_pairs: List[Tuple[Any, bool]]) -> PyModelOutputs:
        h_parts: List[torch.Tensor] = []
        aux_parts: List[Optional[torch.Tensor]] = []
        logits_parts: List[Optional[torch.Tensor]] = []
        sampled_parts: List[Optional[torch.Tensor]] = []
        probs_parts: List[Optional[torch.Tensor]] = []
        for out, (_, sub_lm) in zip(outs, spec_pairs):
            h_parts.append(out.hidden_states)
            aux_parts.append(out.mtp_target_hidden_states)
            if sub_lm:
                logits_parts.append(out.logits)
                sampled_parts.append(out.sampled_tokens)
                probs_parts.append(out.sampled_probs)
        has_aux = [a is not None for a in aux_parts]
        if any(has_aux) and not all(has_aux):
            raise RuntimeError("inconsistent mtp_target_hidden_states across chunked prefill substeps")
        hidden = torch.cat(h_parts, dim=0).contiguous()
        out = PyModelOutputs(hidden, mtp_target_hidden_states=torch.cat(aux_parts, dim=0).contiguous()) if (all(has_aux) and aux_parts) else PyModelOutputs(hidden)
        if logits_parts and all(x is not None for x in logits_parts):
            out.logits = torch.cat([x for x in logits_parts if x is not None], dim=0).contiguous()
        if sampled_parts and all(x is not None for x in sampled_parts):
            out.sampled_tokens = torch.cat([x for x in sampled_parts if x is not None], dim=0).contiguous()
        if probs_parts and all(x is not None for x in probs_parts):
            out.sampled_probs = torch.cat([x for x in probs_parts if x is not None], dim=0).contiguous()
        return out

    def _forward_chunked_prefill(
        self, inputs: PyModelInputs, attn: Any, raw_attn: Any, token_ids: List[int],
        seq_lens: List[int], q_lens: List[int], blocks: List[List[int]], *,
        positions_override: Optional[List[int]] = None, rids_override: Optional[List[Optional[int]]] = None,
        cbt_override: Optional[Dict[str, List[List[int]]]] = None, hiddens_override: Any = None,
        call_store_hook: bool = True,
    ) -> PyModelOutputs:
        from rtp_llm.tpu.engine.proxy.mixed_pd import pipeline_chunked_payloads
        spec_pairs = self._build_chunked_prefill_specs(
            inputs, attn, raw_attn, token_ids, seq_lens, q_lens, blocks,
            positions_override=positions_override, rids_override=rids_override,
            cbt_override=cbt_override, hiddens_override=hiddens_override,
        )
        prev_suppress = self._suppress_tp_store_hook
        self._suppress_tp_store_hook = True
        try:
            outs = pipeline_chunked_payloads(self, [sp for sp, _ in spec_pairs], inputs, attn, PyModelOutputs)
        finally:
            self._suppress_tp_store_hook = prev_suppress
        if call_store_hook and (int(self._tp_size or 1) <= 1 or int(self._world_size or 1) <= 1 or int(self._tp_rank) == 0):
            proxy_forward_store_hook(self, raw_attn, mode=MODE_PREFILL)
        return self._assemble_chunked_outputs(outs, spec_pairs)

    def _forward_mixed_budget_split(self, inputs: PyModelInputs, attn: Any, raw_attn: Any, token_ids: List[int], prefs: List[int], seqs: List[int], inps: List[int]) -> PyModelOutputs:
        from rtp_llm.tpu.engine.proxy.mixed_pd import ChunkedPayloadSpec, _merge_outputs, build_forward_payload, extract_cache_block_tables, extract_explicit_request_ids, log_prefix_reuse_if_hit, pipeline_chunked_payloads
        from rtp_llm.tpu.engine.proxy.multimodal import extract_multimodal_payload, normalize_1d_positions, normalize_mrope_positions
        from rtp_llm.tpu.engine.proxy.parallel import encode_hiddens_wire
        num_dec, num_ctx = len(seqs), len(inps) - len(seqs)
        if num_dec <= 0 or num_ctx <= 0:
            raise ValueError(f"mixed P+D requires both decode and context rows, got D={num_dec}, C={num_ctx}")
        dec_q, ctx_q = [1] * num_dec, [int(q) for q in inps[num_dec:]]
        dec_s, ctx_s = [int(s) for s in seqs], [int(s) for s in prefs[:num_ctx]] + [0] * max(0, num_ctx - len(prefs))
        total, all_q, all_s = len(token_ids), dec_q + ctx_q, dec_s + ctx_s
        assert sum(all_q) == total, f"q_lens sum {sum(all_q)} != token count {total} (mode=mixed)"
        if self._max_prefill_tokens is not None and self._has_multimodal_features(inputs.multimodal_inputs):
            cap = int(self._max_prefill_tokens)
            if total > cap or any(int(q) > cap for q in ctx_q):
                raise WorkerRequestError(f"TPU mixed budget split does not support multimodal inputs exceeding max_prefill_tokens={cap}")
        btable = attn.kv_cache_kernel_block_id.tolist() if attn.kv_cache_kernel_block_id is not None else [[] for _ in range(num_dec + num_ctx)]
        dec_b, ctx_b = btable[:num_dec], btable[num_dec : num_dec + num_ctx]
        try:
            all_pos = normalize_1d_positions(inputs.combo_position_ids, total, all_s, all_q)
            full_mrope = normalize_mrope_positions(inputs.combo_position_ids, total)
        except ValueError as exc:
            raise WorkerRequestError(str(exc)) from exc
        if (all_r := extract_explicit_request_ids(inputs, attn, num_dec + num_ctx)) is not None:
            dec_r, ctx_r = all_r[:num_dec], all_r[num_dec:]
        else:
            dec_r, ctx_r = None, extract_explicit_request_ids(inputs, attn, num_ctx)
        log_prefix_reuse_if_hit(MODE_PREFILL, all_q, all_s, is_prefill_rows=[False] * num_dec + [True] * num_ctx)
        hiddens = inputs.input_hiddens
        has_h = hiddens is not None and hiddens.numel() > 0
        if has_h and hiddens.dim() == 2 and hiddens.size(0) != total:
            raise WorkerRequestError(f"input_hiddens row count {hiddens.size(0)} != total_tokens {total}")
        dec_cbt = extract_cache_block_tables(raw_attn, self._kv_cache_tag, start=0, stop=num_dec)
        ctx_cbt = extract_cache_block_tables(raw_attn, self._kv_cache_tag, start=num_dec, stop=num_dec + num_ctx)
        pre_pairs = self._build_chunked_prefill_specs(
            inputs, attn, raw_attn, token_ids[num_dec:], ctx_s, ctx_q, ctx_b,
            positions_override=all_pos[num_dec:], rids_override=ctx_r, cbt_override=ctx_cbt,
            hiddens_override=(hiddens[num_dec:] if has_h else None),
        )
        dec_hw = encode_hiddens_wire(hiddens[:num_dec], WorkerRequestError) if has_h else None
        dec_mm = extract_multimodal_payload(inputs, total, token_offset=0, token_limit=num_dec, precomputed_mrope=full_mrope)
        want_lm, want_sm = self._input_sampling_flags(inputs)
        dec_pl = build_forward_payload(
            self, token_ids[:num_dec], all_pos[:num_dec], dec_b, dec_s, dec_q, MODE_DECODE, rids=dec_r,
            cache_block_tables=dec_cbt, hiddens_wire=dec_hw, mm_extra=dec_mm,
            compute_lm_head=want_lm, return_sampled_tokens=want_sm,
            need_all_logits=self._input_need_all_logits(inputs),
        )
        drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
        if self._should_skip_wire_hidden(inputs, want_lm, drafts):
            dec_pl[INPUT_SKIP_WIRE_HIDDEN] = True
        dec_spec = ChunkedPayloadSpec(payload=dec_pl, raw_attn=raw_attn, mode=MODE_DECODE, q_lens=dec_q)
        prev_suppress = self._suppress_tp_store_hook
        self._suppress_tp_store_hook = True
        try:
            all_outs = pipeline_chunked_payloads(self, [sp for sp, _ in pre_pairs] + [dec_spec], inputs, attn, PyModelOutputs)
        finally:
            self._suppress_tp_store_hook = prev_suppress
        out_pre = self._assemble_chunked_outputs(all_outs[:-1], pre_pairs)
        out_dec = all_outs[-1]
        if int(self._tp_size or 1) <= 1 or int(self._world_size or 1) <= 1 or int(self._tp_rank) == 0:
            proxy_forward_store_hook(self, raw_attn, mode=MODE_PREFILL)
        return _merge_outputs(out_dec, out_pre, PyModelOutputs)

    def _prepare_step_payload(
        self, inputs: PyModelInputs, *, allow_mixed: bool = False, skip_wire_hidden: bool = False
    ) -> Tuple[Any, Any, Any, str, list, list]:
        raw_attn = attn = get_attention_inputs_value(inputs)
        if type(attn) is dict:
            if not self._kv_cache_tag or self._kv_cache_tag not in attn:
                raise RuntimeError(f"hybrid attention_inputs (tags={sorted(attn)}) requires a kv_cache_tag binding")
            attn = attn[self._kv_cache_tag]
        token_ids = inputs.input_ids.tolist()
        total, mode = len(token_ids), MODE_DECODE if bool(attn.is_target_verify) else (MODE_PREFILL if attn.is_prefill else MODE_DECODE)
        prefs = attn.prefix_lengths.tolist() if attn.prefix_lengths is not None else []
        seqs = attn.sequence_lengths.tolist() if attn.sequence_lengths is not None else []
        inps = attn.input_lengths.tolist() if attn.input_lengths is not None else []
        if allow_mixed and len(seqs) > 0 and len(inps) > len(seqs):
            if self._max_prefill_tokens is not None and (total > self._max_prefill_tokens or any(int(q) > self._max_prefill_tokens for q in inps[len(seqs):])):
                return self._forward_mixed_budget_split(inputs, attn, raw_attn, token_ids, prefs, seqs, inps), None, None, "", [], []
            from rtp_llm.tpu.engine.proxy.mixed_pd import forward_mixed_pd
            return forward_mixed_pd(self, inputs, attn, raw_attn, token_ids, prefs, seqs, inps, PyModelOutputs), None, None, "", [], []
        if mode == MODE_DECODE and not bool(attn.is_target_verify):
            n, seq_lens, q_lens = len(seqs) or len(prefs), seqs, [1] * (len(seqs) or len(prefs))
        else:
            n = len(inps) or len(seqs) or len(prefs)
            q_lens = inps if len(inps) == n else [1] * n
            seq_lens = seqs[:n] if (bool(attn.is_target_verify) and len(prefs) < n and len(seqs) >= n) else ((prefs if (prefs or mode == MODE_PREFILL) else seqs)[:n] + [0] * max(0, n - len(prefs if (prefs or mode == MODE_PREFILL) else seqs)))
        assert sum(q_lens) == total, f"q_lens sum {sum(q_lens)} != token count {total} (mode={mode})"
        blocks = attn.kv_cache_kernel_block_id.tolist() if attn.kv_cache_kernel_block_id is not None else [[] for _ in range(n)]
        if mode == MODE_PREFILL and not bool(attn.is_target_verify) and self._max_prefill_tokens is not None and (total > self._max_prefill_tokens or any(int(q) > self._max_prefill_tokens for q in q_lens)):
            if not allow_mixed:
                raise WorkerRequestError(f"TPU forward_submit prefill tokens {total} (q_lens={q_lens}) exceeds max_prefill_tokens={self._max_prefill_tokens}")
            return self._forward_chunked_prefill(inputs, attn, raw_attn, token_ids, seq_lens, q_lens, blocks), None, None, "", [], []
        from rtp_llm.tpu.engine.proxy.mixed_pd import build_forward_payload, extract_cache_block_tables, extract_explicit_request_ids
        from rtp_llm.tpu.engine.proxy.multimodal import extract_multimodal_payload, normalize_1d_positions
        want_lm, want_sm = self._input_sampling_flags(inputs)
        pl = build_forward_payload(
            self, token_ids, normalize_1d_positions(inputs.combo_position_ids, total, seq_lens, q_lens),
            blocks, seq_lens, q_lens, mode, rids=extract_explicit_request_ids(inputs, attn, n),
            cache_block_tables=extract_cache_block_tables(raw_attn, self._kv_cache_tag),
            is_target_verify=bool(attn.is_target_verify), mm_extra=extract_multimodal_payload(inputs, total),
            hiddens_wire=None if skip_wire_hidden else self._input_hiddens_wire(inputs),
            compute_lm_head=want_lm, return_sampled_tokens=want_sm,
            need_all_logits=self._input_need_all_logits(inputs),
        )
        return pl, raw_attn, attn, mode, q_lens, seq_lens

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        pl, raw_attn, attn, mode, q_lens, seq_lens = self._prepare_step_payload(inputs, allow_mixed=True)
        if attn is None:
            return pl
        drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
        self._clear_draft_target_dev_handles(drafts)
        self._last_device_hidden_handle = None
        want_lm_head = bool(pl[INPUT_COMPUTE_LM_HEAD] if INPUT_COMPUTE_LM_HEAD in pl else False)
        no_full_hidden = self._no_full_hidden_requested(inputs)
        is_async = self._resolve_forward_transport() == self.TRANSPORT_ASYNC_CONSUMER
        can_skip_wire = self._can_skip_wire_hidden(drafts)
        skip_hidden_d2h = want_lm_head and no_full_hidden and can_skip_wire
        zero_d2h_aux = (
            bool(self._capture_aux_hidden) and bool(drafts) and can_skip_wire and mode == MODE_PREFILL
            and not bool(attn.is_target_verify) and no_full_hidden and is_async and not want_lm_head
        )
        cache_dev_hidden = bool(self._capture_aux_hidden) and bool(drafts) and can_skip_wire and no_full_hidden and is_async and (zero_d2h_aux or skip_hidden_d2h)
        if zero_d2h_aux:
            pl[INPUT_CACHE_DEVICE_HIDDEN] = True
            pl[INPUT_LAST_TOKEN_ONLY] = True
        else:
            if skip_hidden_d2h:
                pl[INPUT_SKIP_WIRE_HIDDEN] = True
                if mode == MODE_PREFILL and not bool(attn.is_target_verify):
                    pl[INPUT_LAST_TOKEN_ONLY] = True
            if cache_dev_hidden:
                pl[INPUT_CACHE_DEVICE_HIDDEN] = True
        from rtp_llm.tpu.engine.proxy.mixed_pd import dispatch_forward_payload, log_prefix_reuse_if_hit
        log_prefix_reuse_if_hit(mode, q_lens, seq_lens)
        out = dispatch_forward_payload(self, pl, raw_attn, inputs, attn, mode, q_lens, PyModelOutputs, store_hook=proxy_forward_store_hook)
        if cache_dev_hidden and self._last_device_hidden_handle is not None:
            self._push_draft_target_dev_handle(self._last_device_hidden_handle, clear_existing=True)
        return out

    def forward_submit(self, inputs: PyModelInputs, *, client_window: int = 2, skip_wire_hidden: bool = False, cache_device_hidden: bool = True) -> Tuple["SubmitAck", "ForwardFetchContext"]:
        """Non-blocking phase-1 forward enqueue returning ``(SubmitAck, fetch_context)``."""
        from rtp_llm.tpu.engine.proxy.mixed_pd import submit_forward_payload
        pl, raw_attn, attn, mode, q_lens, _seq_lens = self._prepare_step_payload(inputs, skip_wire_hidden=skip_wire_hidden)
        drafts = self._draft_kv_models if "_draft_kv_models" in dir(self) else ()
        can_skip_wire = self._can_skip_wire_hidden(drafts)
        if cache_device_hidden and can_skip_wire:
            pl[INPUT_CACHE_DEVICE_HIDDEN] = True
        if skip_wire_hidden and can_skip_wire and self._no_full_hidden_requested(inputs):
            pl[INPUT_SKIP_WIRE_HIDDEN] = True
        return submit_forward_payload(self, pl, raw_attn, inputs, attn, mode, q_lens, client_window=client_window, cache_device_hidden=bool(cache_device_hidden and can_skip_wire))

    def forward_fetch(self, handle: int, ctx: "ForwardFetchContext", *, block: bool = True, timeout_ms: Optional[int] = None) -> Optional[PyModelOutputs]:
        """Phase-2 forward collection matching a prior ``forward_submit`` call."""
        from rtp_llm.tpu.engine.proxy.mixed_pd import fetch_forward_payload
        return fetch_forward_payload(self, handle, ctx, PyModelOutputs, block=block, timeout_ms=timeout_ms, store_hook=proxy_forward_store_hook)

    def load_weights(self, weights_loader):
        del weights_loader

    def _page_size_config(self) -> int:
        return self._page_size
