"""TpuProxyModel: TPU proxy implementing the C++ PyWrappedModel forward contract."""

import os
from typing import Any, Dict, Optional, Tuple

import torch

from rtp_llm.models_py.model_desc.block_map import get_attention_inputs_value
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs

from ...protocol import (
    AUX_HIDDEN_STATES_KEY, DEVICE_HIDDEN_HANDLE_KEY, INPUT_CACHE_DEVICE_HIDDEN, INPUT_SKIP_WIRE_HIDDEN,
    MODE_DECODE, MODE_PREFILL, SubmitAck, TensorPayload, WorkerClient, WorkerRemoteError, WorkerRequestError,
)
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

    def __init__(
        self, config, parallelism_config, weight, max_generate_batch_size: int,
        fmha_config=None, py_hw_kernel_config=None, device_resource_config=None,
        worker_addr: Optional[Tuple[str, int]] = None, kv_cache_tag: Optional[str] = None,
        kv_cache_head_dim: Optional[int] = None, capture_aux_hidden: bool = False,
        native_pd_layout: Optional[str] = None, native_pd_tags: Optional[Tuple[str, ...]] = None,
        native_pd_tag_map: Optional[Dict[str, str]] = None, native_pd_expected_block_bytes: Optional[Dict[str, int]] = None,
        supports_pd_prefix_cache: bool = False,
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
        self._client = self._async_forward = self._forward_transport = None
        self._page_size = self._resolve_init_page_size(config)
        from rtp_llm.tpu.engine.proxy.parallel import configure_proxy_parallelism

        configure_proxy_parallelism(self, parallelism_config)
        self._native_pd_bridge = NativePdBridge(addr)

    @staticmethod
    def _resolve_init_page_size(config: Any) -> int:
        if (raw_env := os.environ.get("TPU_PAGE_SIZE")) is not None and str(raw_env).strip():
            return int(str(raw_env).strip())
        if config is not None and config.attn_config is not None:
            tpb = config.attn_config.tokens_per_block
            if type(tpb) is int and tpb > 0:
                return tpb
        return 128

    def _resolve_forward_transport(self) -> str:
        if self._forward_transport is not None:
            return self._forward_transport
        bridge, async_gate = self._native_pd_bridge, resolve_enabled()
        from rtp_llm.tpu.engine.proxy.parallel import resolve_proxy_transport

        transport, warning = resolve_proxy_transport(self, async_gate=async_gate, transport_v1_direct=self.TRANSPORT_V1_DIRECT, transport_v1_bridge=self.TRANSPORT_V1_BRIDGE, transport_async_consumer=self.TRANSPORT_ASYNC_CONSUMER)
        if warning:
            print(warning, flush=True)
        self._forward_transport = transport
        print(f"[tpu-proxy] forward transport resolved: {transport} (bridge={'absent' if bridge is None else ('enabled' if bool(bridge.enabled) else 'present')}, async_gate={int(async_gate)})", flush=True)
        return transport

    def _ensure_async_consumer(self) -> "AsyncForwardConsumer":
        bridge = self._native_pd_bridge
        if bridge is not None and bool(bridge.enabled):
            self._async_forward = self._async_forward or AsyncForwardConsumer(lambda: self._native_pd_bridge)
        else:
            self._client = self._client or WorkerClient(*self._worker_addr)
            self._async_forward = self._async_forward or AsyncForwardConsumer(lambda: self._client)
        return self._async_forward

    def _record_dev_handle(self, res: Any) -> None:
        from rtp_llm.tpu.protocol import DEVICE_HIDDEN_HANDLE_KEY

        if type(res) is dict and res.get(DEVICE_HIDDEN_HANDLE_KEY) is not None:
            self._last_device_hidden_handle = int(res[DEVICE_HIDDEN_HANDLE_KEY])

    def _client_forward(self, payload: dict) -> dict:
        transport, bridge = self._resolve_forward_transport(), self._native_pd_bridge
        from rtp_llm.tpu.engine.proxy.async_forward import is_decode_payload

        if transport != self.TRANSPORT_ASYNC_CONSUMER and is_decode_payload(payload):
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
            self._last_device_hidden_handle = ack.device_hidden_handle
        return ack

    def _client_forward_fetch(self, handle: Optional[int] = None, *, block: bool = True, timeout_ms: Optional[int] = None) -> dict:
        res = self._ensure_async_consumer().fetch_async(handle, block=block, timeout_ms=timeout_ms)
        self._record_dev_handle(res)
        return res

    def on_kv_cache_export(self, request_id: int, blocks_by_tag: dict, remaining_timeout_ms: int) -> None:
        """Export completed TPU HBM KV blocks into host staging buffers before Memory/Disk admission."""
        bridge = self._native_pd_bridge
        if bridge is None or not blocks_by_tag or not any(blocks_by_tag.values()):
            return
        from rtp_llm.tpu.engine.proxy.kv_sync import native_pd_layers_kwargs

        bridge.export_local_cache(
            self.kv_cache,
            request_id,
            blocks_by_tag,
            remaining_timeout_ms,
            **native_pd_layers_kwargs(self),
        )

    def on_kv_cache_loaded(self, request_id: int, blocks_by_tag: dict, remaining_timeout_ms: int):
        bridge = self._native_pd_bridge
        if bridge is None or not blocks_by_tag or not any(blocks_by_tag.values()):
            return
        from rtp_llm.tpu.engine.proxy.kv_sync import native_pd_layers_kwargs

        bridge.import_loaded(self.kv_cache, request_id, blocks_by_tag, remaining_timeout_ms, **native_pd_layers_kwargs(self))

    def on_kv_cache_copy(self, mapping: "torch.Tensor", group_tags):
        """Mirror allocator page copies in worker KV before forward (single-group MHA only)."""
        def skip_mirror(reason: str):
            if self._kv_copy_mirror_skip_reason is None:
                self._kv_copy_mirror_skip_reason = reason[:512]
                print(f"[tpu-proxy] kv copy mirror skipped: {reason} (group_tags={list(group_tags)})", flush=True)

        def apply_copy():
            if mapping.device.type != "cpu" or mapping.dtype != torch.int32 or mapping.ndim != 2 or mapping.shape[1] != 3:
                raise ValueError("KV copy mapping must be CPU int32 [N,3]")
            if not mapping.numel():
                return
            if self.kv_cache is None:
                raise RuntimeError("TPU KV copy requires the engine KV cache host views")
            try:
                tag, layers = NativePdBridge._layers(self.kv_cache)
            except (RuntimeError, ValueError) as exc:
                skip_mirror(str(exc))
                return
            if list(group_tags) != [tag]:
                skip_mirror(f"TPU KV copy requires one matching MHA cache tag; engine={tag!r} vs allocator={list(group_tags)}")
                return
            rows = mapping.tolist()
            if any(row[0] != 0 for row in rows):
                raise ValueError("KV copy mapping has an invalid cache group index")
            cap, src, dst = layers[0][1].shape[0], [r[1] for r in rows], [r[2] for r in rows]
            if any(b <= 0 or b >= cap for b in src + dst):
                raise ValueError("KV copy mapping has a page outside the allocated pool")
            if len(set(dst)) != len(dst):
                raise ValueError("KV copy target pages must be unique")
            if self._native_pd_bridge is not None:
                self._native_pd_bridge.copy_blocks(src, dst)
            else:
                self._client = self._client or WorkerClient(*self._worker_addr)
                res = self._client.kv_copy(src, dst)
                if type(res) is not dict or res.get("copied_blocks") != len(src) or res.get("completed") is not True:
                    raise RuntimeError("worker did not acknowledge completed KV copy")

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
        from rtp_llm.tpu.engine.proxy.parallel import decode_wire_bfloat16
        return decode_wire_bfloat16(result["hidden_states"], "forward", TensorPayload)

    def _forward_tp_outputs_pair(self, payload: dict, raw_attn: Any, mode: str) -> Tuple["torch.Tensor", Optional["torch.Tensor"]]:
        import torch.distributed as dist
        if not dist.is_initialized():
            raise RuntimeError("TP>1 requires initialized torch.distributed (gloo) for TPU proxy broadcast")
        from rtp_llm.tpu.engine.proxy.parallel import forward_tp_broadcast
        return forward_tp_broadcast(self, payload, raw_attn, mode, aux_key=AUX_HIDDEN_STATES_KEY, tensor_payload_cls=TensorPayload, store_hook=proxy_forward_store_hook, req_err_cls=WorkerRequestError, remote_err_cls=WorkerRemoteError)

    def _forward_tp_outputs(self, payload: dict, raw_attn: Any, mode: str) -> "PyModelOutputs":
        hidden, aux = self._forward_tp_outputs_pair(payload, raw_attn, mode)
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
                from rtp_llm.tpu.engine.proxy.kv_sync import native_pd_layers_kwargs, resolve_transfer_plans
                pd_kw = native_pd_layers_kwargs(self)
                if self._native_pd_tags:
                    plans = resolve_transfer_plans(self.kv_cache, tags=pd_kw.get("tags"), head_dim=pd_kw.get("head_dim"), layout=pd_kw.get("layout"))
                    NativePdBridge.validate_expected_block_bytes(plans, self._native_pd_expected_block_bytes, tag_map=pd_kw.get("tag_map"))
                else:
                    pd_kw.pop("tag_map", None)
                    self._native_pd_bridge._layers(self.kv_cache, **pd_kw)
        return True

    def prepare_fmha_impl(self, inputs: PyModelInputs, is_cuda_graph: bool = False, cuda_graph_selection_mode: Any = None):
        del inputs, is_cuda_graph, cuda_graph_selection_mode
        return _TpuFmhaPlaceholder(self.kv_cache, self._page_size)

    def _extra_payload_inputs(self, block_tables, mode: str, num_seqs: int, seq_lens) -> Optional[Dict[str, Any]]:
        del block_tables, mode, num_seqs, seq_lens
        return None

    def _prepare_step_payload(
        self, inputs: PyModelInputs, *, allow_mixed: bool = False, skip_wire_hidden: bool = False
    ) -> Tuple[Any, Any, Any, str, list, list]:
        raw_attn = attn = get_attention_inputs_value(inputs)
        if type(attn) is dict:
            if not self._kv_cache_tag or self._kv_cache_tag not in attn:
                raise RuntimeError(f"hybrid attention_inputs (tags={sorted(attn)}) requires a kv_cache_tag binding")
            attn = attn[self._kv_cache_tag]
        token_ids = inputs.input_ids.tolist()
        total, mode = len(token_ids), MODE_PREFILL if attn.is_prefill else MODE_DECODE
        prefs = attn.prefix_lengths.tolist() if attn.prefix_lengths is not None else []
        seqs = attn.sequence_lengths.tolist() if attn.sequence_lengths is not None else []
        inps = attn.input_lengths.tolist() if attn.input_lengths is not None else []
        if allow_mixed and len(seqs) > 0 and len(inps) > len(seqs):
            from rtp_llm.tpu.engine.proxy.mixed_pd import forward_mixed_pd
            return forward_mixed_pd(self, inputs, attn, raw_attn, token_ids, prefs, seqs, inps, PyModelOutputs), None, None, "", [], []
        if mode == MODE_DECODE:
            n, seq_lens, q_lens = len(seqs) or len(prefs), seqs, [1] * (len(seqs) or len(prefs))
        else:
            n, q_lens = len(inps), inps
            seq_lens = prefs[:n] + [0] * max(0, n - len(prefs))
        assert sum(q_lens) == total, f"q_lens sum {sum(q_lens)} != token count {total} (mode={mode})"
        blocks = attn.kv_cache_kernel_block_id.tolist() if attn.kv_cache_kernel_block_id is not None else [[] for _ in range(n)]
        from rtp_llm.tpu.engine.proxy.mixed_pd import build_forward_payload, extract_cache_block_tables, extract_explicit_request_ids
        from rtp_llm.tpu.engine.proxy.multimodal import extract_multimodal_payload, normalize_1d_positions
        pl = build_forward_payload(
            self, token_ids, normalize_1d_positions(inputs.combo_position_ids, total, seq_lens, q_lens),
            blocks, seq_lens, q_lens, mode, rids=extract_explicit_request_ids(inputs, attn, n),
            cache_block_tables=extract_cache_block_tables(raw_attn, self._kv_cache_tag),
            is_target_verify=bool(attn.is_target_verify), mm_extra=extract_multimodal_payload(inputs, total),
            hiddens_wire=None if skip_wire_hidden else self._input_hiddens_wire(inputs),
        )
        return pl, raw_attn, attn, mode, q_lens, seq_lens

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        del fmha_impl
        pl, raw_attn, attn, mode, q_lens, seq_lens = self._prepare_step_payload(inputs, allow_mixed=True)
        if attn is None:
            return pl
        from rtp_llm.tpu.engine.proxy.mixed_pd import dispatch_forward_payload, log_prefix_reuse_if_hit
        log_prefix_reuse_if_hit(mode, q_lens, seq_lens)
        return dispatch_forward_payload(self, pl, raw_attn, inputs, attn, mode, q_lens, PyModelOutputs, store_hook=proxy_forward_store_hook)

    def forward_submit(self, inputs: PyModelInputs, *, client_window: int = 2, skip_wire_hidden: bool = False, cache_device_hidden: bool = True) -> Tuple["SubmitAck", Dict[str, Any]]:
        """Non-blocking phase-1 forward enqueue returning ``(SubmitAck, fetch_context)``."""
        from rtp_llm.tpu.engine.proxy.mixed_pd import submit_forward_payload
        from rtp_llm.tpu.protocol import INPUT_CACHE_DEVICE_HIDDEN, INPUT_SKIP_WIRE_HIDDEN
        pl, raw_attn, attn, mode, q_lens, _seq_lens = self._prepare_step_payload(inputs, skip_wire_hidden=skip_wire_hidden)
        if cache_device_hidden:
            pl[INPUT_CACHE_DEVICE_HIDDEN] = True
        if skip_wire_hidden:
            pl[INPUT_SKIP_WIRE_HIDDEN] = True
        return submit_forward_payload(self, pl, raw_attn, inputs, attn, mode, q_lens, client_window=client_window)

    def forward_fetch(self, handle: int, ctx: Dict[str, Any], *, block: bool = True, timeout_ms: Optional[int] = None) -> Optional[PyModelOutputs]:
        """Phase-2 forward collection matching a prior ``forward_submit`` call."""
        from rtp_llm.tpu.engine.proxy.mixed_pd import fetch_forward_payload
        return fetch_forward_payload(self, handle, ctx, PyModelOutputs, block=block, timeout_ms=timeout_ms, store_hook=proxy_forward_store_hook)

    def load_weights(self, weights_loader):
        del weights_loader

    def _page_size_config(self) -> int:
        return self._page_size
