"""TPU Worker RPC protocol: length-prefixed pickle framing and client (py3.10/py3.12 stdlib-only).

Wire frame: ``[4B big-endian len][pickle(dict)]`` over localhost/intranet IPC.
Request: ``{"id": int, "method": str, "params": dict}``
Response: ``{"id": int, "ok": bool, "result": Any, "error": str | None, "error_code"?: str}``

方法表::

    health()                                             -> 探活 + jax 环境信息
    init(config)                                         -> 初始化 runner + KV 池
    load_weight_meta(names_and_shapes)                   -> 接受权重清单
    load_weight_chunk(name, tensor_bytes, dtype, shape)  -> 流式收一块权重
    load_weight_finish()                                 -> 权重收尾通知
    forward(inputs)                                      -> {"hidden_states": (bytes, dtype, shape)}
    forward_stage(inputs)                                -> {"hidden_states": (bytes, dtype, shape)}（跨机 PP stage 前向）
    forward_submit(inputs)                               -> 异步提交，返回 handle/shape
    forward_fetch(handle, block=True, timeout_ms=30000)  -> 取回 hidden（免 dispatch 锁）
    forward_reset()                                      -> 清 pending 簿记 + 解除 poison，返回 dropped
    async_stats()                                        -> stats + pending snapshot（免 dispatch 锁）
    mtp_propose(inputs)                                  -> 投机 draft 提案
    mtp_commit(inputs)                                   -> verify 后的 draft prefill 提交
    mtp_commit_and_propose(inputs)                       -> 融合 draft commit+propose 轮次（支持设备端 hidden 复用）
    mtp_round_submit(inputs)                             -> 异步提交融合 MTP commit+propose 轮次，返回 handle
    mtp_round_fetch(handle, block=True, timeout_ms=30000) -> 异步取回 MTP 轮次结果（免 dispatch 锁）
    kv_read(blocks, layers=None)                         -> bytes（PD 数据面）
    kv_write(blocks, layers, payload)                    -> {"written": int}（PD 数据面）
    kv_copy(source_blocks, target_blocks, layers=None)   -> {"copied_blocks": int, "completed": True}（PD 数据面）
    state()                                              -> runner 几何/加载状态（引擎侧握手校验）
    gang_shutdown()                                      -> {"shutting_down": True}（跨机 PP 从节点受控退出）
"""

import faulthandler
import os
import pickle
import signal
import socket
import struct
import sys
import threading
from dataclasses import dataclass, field
from itertools import count
from typing import Any, Dict, List, Optional, Tuple

PROTOCOL_VERSION = 2
PROTOCOL_VERSION_V2 = 2
HEADER_SIZE = 4
MAX_FRAME_BYTES = 256 * 1024 * 1024
MAX_WEIGHT_CHUNK_BYTES = 64 * 1024 * 1024
PICKLE_PROTOCOL = 4
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9790
DEFAULT_TIMEOUT_S = 600.0
CONNECT_TIMEOUT_S = 10.0

METHOD_HEALTH = "health"
METHOD_INIT = "init"
METHOD_LOAD_WEIGHT_META = "load_weight_meta"
METHOD_LOAD_WEIGHT_CHUNK = "load_weight_chunk"
METHOD_LOAD_WEIGHT_FINISH = "load_weight_finish"
METHOD_FORWARD = "forward"
METHOD_FORWARD_STAGE = "forward_stage"
METHOD_FORWARD_SUBMIT = "forward_submit"
METHOD_FORWARD_FETCH = "forward_fetch"
METHOD_FORWARD_RESET = "forward_reset"
METHOD_ASYNC_STATS = "async_stats"
METHOD_KV_READ = "kv_read"
METHOD_KV_WRITE = "kv_write"
METHOD_KV_COPY = "kv_copy"
METHOD_KV_FREE = "kv_free"
METHOD_RELEASE_REQUEST = "release_request"
METHOD_STATE = "state"
METHOD_MTP_PROPOSE = "mtp_propose"
METHOD_MTP_COMMIT = "mtp_commit"
METHOD_MTP_COMMIT_AND_PROPOSE = "mtp_commit_and_propose"
METHOD_MTP_ROUND_SUBMIT = "mtp_round_submit"
METHOD_MTP_ROUND_FETCH = "mtp_round_fetch"
METHOD_GANG_SHUTDOWN = "gang_shutdown"
METHOD_PROFILE = "profile"


@dataclass(frozen=True)
class MethodSpec:
    """Single-source RPC method registry entry (verified by test_protocol_registry)."""

    name: str
    timeout_s: float
    doc_line: str
    optional: bool = False


METHODS = (
    MethodSpec(METHOD_HEALTH, 10.0, "探活 + jax 环境信息"),
    MethodSpec(METHOD_INIT, 300.0, "初始化 runner + KV 池"),
    MethodSpec(METHOD_LOAD_WEIGHT_META, 30.0, "接受权重清单"),
    MethodSpec(METHOD_LOAD_WEIGHT_CHUNK, 60.0, "流式收一块权重"),
    MethodSpec(METHOD_LOAD_WEIGHT_FINISH, 300.0, "权重收尾通知"),
    MethodSpec(METHOD_FORWARD, 600.0, '{"hidden_states": (bytes, dtype, shape)}'),
    MethodSpec(METHOD_FORWARD_STAGE, 600.0, '{"hidden_states": (bytes, dtype, shape)}（跨机 PP stage 前向）'),
    MethodSpec(METHOD_FORWARD_SUBMIT, 600.0, "异步提交，返回 handle/shape"),
    MethodSpec(METHOD_FORWARD_FETCH, 120.0, "取回 hidden（免 dispatch 锁）"),
    MethodSpec(METHOD_FORWARD_RESET, 30.0, "清 pending 簿记 + 解除 poison，返回 dropped"),
    MethodSpec(METHOD_ASYNC_STATS, 10.0, "stats + pending snapshot（免 dispatch 锁）"),
    MethodSpec(METHOD_KV_READ, 120.0, "bytes（PD 数据面）"),
    MethodSpec(METHOD_KV_WRITE, 120.0, '{"written": int}（PD 数据面）'),
    MethodSpec(METHOD_KV_COPY, 120.0, '{"copied_blocks": int, "completed": True}（PD 数据面）'),
    MethodSpec(METHOD_KV_FREE, 30.0, '{"freed_blocks": int, "completed": True}（释放 KV 页）'),
    MethodSpec(METHOD_RELEASE_REQUEST, 30.0, '{"released": bool}（释放请求级状态）'),
    MethodSpec(METHOD_STATE, 10.0, "runner 几何/加载状态（引擎侧握手校验）"),
    MethodSpec(METHOD_MTP_PROPOSE, 120.0, "投机 draft 提案"),
    MethodSpec(METHOD_MTP_COMMIT, 300.0, "verify 后的 draft prefill 提交"),
    MethodSpec(METHOD_MTP_COMMIT_AND_PROPOSE, 120.0, "融合 draft commit+propose 轮次（支持设备端 hidden 复用）"),
    MethodSpec(METHOD_MTP_ROUND_SUBMIT, 120.0, "异步提交融合 MTP commit+propose 轮次，返回 handle"),
    MethodSpec(METHOD_MTP_ROUND_FETCH, 120.0, "异步取回 MTP 轮次结果（免 dispatch 锁）"),
    MethodSpec(METHOD_GANG_SHUTDOWN, 30.0, '{"shutting_down": True}（跨机 PP 从节点受控退出）'),
    MethodSpec(METHOD_PROFILE, 30.0, "控制 jax.profiler trace（可选）", optional=True),
)

METHOD_TIMEOUT_S = {spec.name: spec.timeout_s for spec in METHODS}
ALL_METHODS = tuple(spec.name for spec in METHODS)
BUILTIN_METHODS = tuple(spec.name for spec in METHODS if not spec.optional)
OPTIONAL_METHODS = tuple(spec.name for spec in METHODS if spec.optional)

INPUT_TOKEN_IDS = "token_ids"
INPUT_POSITIONS = "positions"
INPUT_BLOCK_TABLES = "block_tables"
INPUT_CACHE_BLOCK_TABLES = "cache_block_tables"
INPUT_SEQ_LENS = "seq_lens"
INPUT_CU_SEQLENS = "cu_seqlens"
INPUT_Q_LENS = "q_lens"
INPUT_MODE = "mode"
INPUT_LAST_TOKEN_ONLY = "last_token_only"
INPUT_MM_FEATURES = "mm_features"
INPUT_MM_FEATURE_LOCS = "mm_feature_locs"
INPUT_MROPE_POSITIONS = "mrope_positions"
INPUT_TEXT_TOKENS_MASK = "text_tokens_mask"
INPUT_MM_EXTRA_INPUT = "mm_extra_input"
INPUT_VIT_PIXELS = "vit_pixels"
INPUT_VIT_GRID_THW = "vit_grid_thw"
OUTPUT_VIT_FEATURES = "vit_features"
OUTPUT_VIT_POSITIONS = "vit_positions"
INPUT_CAPTURE_AUX_HIDDEN = "capture_aux_hidden"
INPUT_IS_TARGET_VERIFY = "is_target_verify"
INPUT_SKIP_WIRE_HIDDEN = "skip_wire_hidden"
INPUT_CACHE_DEVICE_HIDDEN = "cache_device_hidden"
INPUT_COMPUTE_LM_HEAD = "compute_lm_head"
INPUT_RETURN_SAMPLED_TOKENS = "return_sampled_tokens"
INPUT_NEED_ALL_LOGITS = "need_all_logits"
AUX_HIDDEN_STATES_KEY = "aux_hidden_states"
DEVICE_HIDDEN_HANDLE_KEY = "device_hidden_handle"
WIRE_HIDDEN_SKIPPED_KEY = "wire_hidden_skipped"
OUTPUT_LOGITS = "logits"
OUTPUT_SAMPLED_TOKENS = "sampled_tokens"
OUTPUT_SAMPLED_PROBS = "sampled_probs"

MODE_PREFILL = "prefill"
MODE_DECODE = "decode"
MODE_MIXED = "mixed"

MTP_INPUT_SEED_TOKENS = "seed_tokens"
MTP_INPUT_SEED_HIDDENS = "seed_hiddens"
MTP_INPUT_SEED_HIDDENS_HANDLE = "seed_hiddens_handle"
MTP_INPUT_DRAFT_BLOCK_TABLES = "draft_block_tables"
MTP_INPUT_DRAFT_KV_LENS = "draft_kv_lens"
MTP_INPUT_NUM_TOKENS = "num_tokens"
MTP_INPUT_ACCEPTED_TOKENS = "accepted_tokens"
MTP_INPUT_PAIRED_HIDDENS = "paired_hiddens"
MTP_INPUT_PAIRED_HIDDENS_HANDLE = "paired_hiddens_handle"
MTP_INPUT_PAIRED_HIDDEN_ROWS = "paired_hidden_rows"
MTP_INPUT_PAIRED_HIDDEN_LENS = "paired_hidden_lens"
MTP_INPUT_USE_AUX_HIDDEN = "use_aux_hidden"
MTP_INPUT_SKIP_WIRE_HIDDENS = "skip_wire_hiddens"
MTP_INPUT_DEFER_ROUND_IDS = "defer_round_ids"
MTP_INPUT_SEED_FROM_FUTURE_MAP = "seed_tokens_from_future_map"
MTP_INPUT_REQUEST_SLOTS = "request_slots"

INPUT_CLIENT_WINDOW = "client_window"
FETCH_PARAM_HANDLE = "handle"
FETCH_PARAM_BLOCK = "block"
FETCH_PARAM_TIMEOUT_MS = "timeout_ms"
DEFAULT_CLIENT_WINDOW = 1
DEFAULT_ASYNC_CLIENT_WINDOW = 2
MAX_CLIENT_WINDOW = 4
FETCH_TIMEOUT_MS_DEFAULT = 30000
CFG_SYNC_DEBUG = "sync_debug"
SYNC_DEBUG_LOG_PREFIX = "[TPU-SYNC-DEBUG]"


def default_client_window(*, sync_debug: bool = False) -> int:
    """Return default async client_window (2 under full-async, 1 when sync_debug=True)."""
    return DEFAULT_CLIENT_WINDOW if sync_debug else DEFAULT_ASYNC_CLIENT_WINDOW

DTYPE_ITEMSIZE = {
    "bool": 1, "uint8": 1, "int8": 1,
    "bfloat16": 2, "float16": 2, "int16": 2, "uint16": 2,
    "int32": 4, "uint32": 4, "float32": 4,
    "int64": 8, "uint64": 8, "float64": 8,
}


class WorkerError(Exception):
    """Base error for TPU worker RPC transport and protocol failures."""


class WorkerRemoteError(WorkerError):
    """Worker returned an error response (Response.ok is False)."""


class WorkerRequestError(WorkerRemoteError):
    """Forward input rejected before runner execution or KV mutation."""


class ProtocolError(WorkerError):
    """Frame format or codec error."""


class FrameTooLargeError(ProtocolError):
    """Frame length exceeded MAX_FRAME_BYTES."""


class ConnectionClosedError(WorkerError):
    """Peer closed the connection mid-frame."""


def encode_frame(payload: bytes) -> bytes:
    if len(payload) > MAX_FRAME_BYTES:
        raise FrameTooLargeError(f"payload {len(payload)} bytes exceeds MAX_FRAME_BYTES {MAX_FRAME_BYTES}")
    return struct.pack("!I", len(payload)) + payload


def send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(encode_frame(payload))


def recv_exact(sock: socket.socket, num_bytes: int) -> bytes:
    if num_bytes < 0:
        raise ValueError(f"num_bytes must be >= 0, got {num_bytes}")
    if type(sock) is socket.socket and num_bytes > 0:
        buf = bytearray(num_bytes)
        mv, pos = memoryview(buf), 0
        while pos < num_bytes:
            n = sock.recv_into(mv[pos:])
            if n == 0:
                raise ConnectionClosedError(f"peer closed after {pos}/{num_bytes} bytes")
            pos += n
        return bytes(buf)
    buf = bytearray()
    while len(buf) < num_bytes:
        chunk = sock.recv(num_bytes - len(buf))
        if not chunk:
            raise ConnectionClosedError(f"peer closed after {len(buf)}/{num_bytes} bytes")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket, max_frame_bytes: int = MAX_FRAME_BYTES) -> bytes:
    (length,) = struct.unpack("!I", recv_exact(sock, HEADER_SIZE))
    if length == 0:
        raise ProtocolError("empty frame (length == 0)")
    if length > max_frame_bytes:
        raise FrameTooLargeError(f"frame length {length} exceeds limit {max_frame_bytes}")
    return recv_exact(sock, length)


@dataclass
class Request:
    id: int
    method: str
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "method": self.method, "params": self.params}

    @classmethod
    def from_dict(cls, obj: Any) -> "Request":
        d = _require_ack_dict(obj, "Request", ("id", "method", "params"))
        request_id, method, params = d["id"], d["method"], {} if d["params"] is None else d["params"]
        if type(request_id) is not int:
            raise ProtocolError(f"Request.id must be int, got {type(request_id).__name__}")
        if type(method) is not str or not method:
            raise ProtocolError(f"Request.method must be non-empty str, got {method!r}")
        if type(params) is not dict:
            raise ProtocolError(f"Request.params must be dict, got {type(params).__name__}")
        return cls(id=request_id, method=method, params=params)


@dataclass
class Response:
    id: int
    ok: bool
    result: Any = None
    error: Optional[str] = None
    error_code: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out = {"id": self.id, "ok": self.ok, "result": self.result, "error": self.error}
        if self.error_code is not None:
            out["error_code"] = self.error_code
        return out

    @classmethod
    def from_dict(cls, obj: Any) -> "Response":
        d = _require_ack_dict(obj, "Response", ("id", "ok", "result", "error"))
        response_id, ok, result, error = d["id"], d["ok"], d["result"], d["error"]
        error_code = d["error_code"] if "error_code" in d else None
        if type(response_id) is not int:
            raise ProtocolError(f"Response.id must be int, got {type(response_id).__name__}")
        if type(ok) is not bool:
            raise ProtocolError(f"Response.ok must be bool, got {type(ok).__name__}")
        if error is not None and type(error) is not str:
            raise ProtocolError(f"Response.error must be str or None, got {type(error).__name__}")
        if error_code is not None and (type(error_code) is not str or ok):
            raise ProtocolError("Response.error_code must be a string on an error response")
        return cls(id=response_id, ok=ok, result=result, error=error, error_code=error_code)


def make_error_response(request_id: int, message: str, *, error_code: Optional[str] = None) -> Response:
    return Response(id=request_id, ok=False, result=None, error=message, error_code=error_code)


def _unpickle(payload: bytes) -> Any:
    try:
        return pickle.loads(payload)
    except Exception as exc:  # noqa: BLE001
        raise ProtocolError(f"unpickle failed: {exc}") from exc


def encode_request(request: Request) -> bytes:
    return pickle.dumps(request.to_dict(), protocol=PICKLE_PROTOCOL)


def decode_request(payload: bytes) -> Request:
    return Request.from_dict(_unpickle(payload))


def encode_response(response: Response) -> bytes:
    return pickle.dumps(response.to_dict(), protocol=PICKLE_PROTOCOL)


def decode_response(payload: bytes) -> Response:
    return Response.from_dict(_unpickle(payload))


@dataclass
class TensorPayload:
    """Wire tensor wrapper for ``(bytes, dtype, shape)``."""

    data: bytes
    dtype: str
    shape: List[int]

    def to_wire(self) -> Tuple[bytes, str, List[int]]:
        return (self.data, self.dtype, list(self.shape))

    @classmethod
    def from_wire(cls, wire: Any) -> "TensorPayload":
        if type(wire) not in (tuple, list) or len(wire) != 3:
            raise ProtocolError(f"tensor payload must be a 3-tuple (bytes, dtype, shape), got {type(wire).__name__}")
        data, dtype, shape = wire
        if type(data) not in (bytes, bytearray, memoryview):
            raise ProtocolError(f"tensor payload data must be bytes, got {type(data).__name__}")
        if type(dtype) is not str or not dtype:
            raise ProtocolError(f"tensor payload dtype must be non-empty str, got {dtype!r}")
        if type(shape) is not list or not all(type(d) is int and d >= 0 for d in shape):
            raise ProtocolError(f"tensor payload shape must be list[int], got {shape!r}")
        return cls(data=bytes(data), dtype=dtype, shape=list(shape))

    @property
    def nbytes(self) -> int:
        if self.dtype not in DTYPE_ITEMSIZE:
            raise ProtocolError(f"unknown dtype {self.dtype!r}; cannot compute size")
        itemsize = DTYPE_ITEMSIZE[self.dtype]
        n = 1
        for dim in self.shape:
            n *= dim
        return n * itemsize

    def validate(self) -> None:
        if self.dtype in DTYPE_ITEMSIZE and len(self.data) != self.nbytes:
            raise ProtocolError(f"tensor payload size mismatch: {len(self.data)} bytes vs shape {self.shape} dtype {self.dtype}")


def attach_aux_hidden_states(result: Dict[str, Any], aux_wire: Any) -> Dict[str, Any]:
    """Return a shallow copy of ``result`` with validated ``aux_hidden_states`` attached."""
    payload = TensorPayload.from_wire(aux_wire)
    payload.validate()
    return {**result, AUX_HIDDEN_STATES_KEY: payload.to_wire()}


@dataclass
class SubmitAck:
    handle: int
    in_flight: int
    queue_ahead: int
    shape: List[int]
    dtype: str
    bucket: Optional[str] = None
    mode: Optional[str] = None
    device_hidden_handle: Optional[int] = None


@dataclass
class FetchAck:
    ready: bool
    handle: int
    hidden: Optional[Tuple[bytes, str, List[int]]] = None
    in_flight: int = 0
    unconfirmed: int = 0
    timings_us: Optional[Dict[str, int]] = None
    device_hidden_handle: Optional[int] = None
    wire_hidden_skipped: bool = False
    logits: Optional[Tuple[bytes, str, List[int]]] = None
    sampled_tokens: Optional[Tuple[bytes, str, List[int]]] = None
    sampled_probs: Optional[Tuple[bytes, str, List[int]]] = None


@dataclass
class MtpRoundSubmitAck:
    handle: int
    in_flight: int
    queue_ahead: int
    batch: int
    num_tokens: int
    device_hidden_handle: Optional[int] = None


@dataclass
class MtpRoundFetchAck:
    ready: bool
    handle: int
    result: Optional[Dict[str, Any]] = None
    in_flight: int = 0
    unconfirmed: int = 0
    timings_us: Optional[Dict[str, int]] = None


SUBMIT_ACK_KEYS = ("handle", "in_flight", "queue_ahead", "shape", "dtype", "bucket", "mode")
FETCH_ACK_KEYS = ("ready", "handle", "hidden_states", "in_flight", "unconfirmed", "timings_us")
MTP_ROUND_SUBMIT_ACK_KEYS = ("handle", "in_flight", "queue_ahead", "batch", "num_tokens")


def make_forward_submit_params(inputs: Dict[str, Any], client_window: int = DEFAULT_CLIENT_WINDOW) -> Dict[str, Any]:
    if type(client_window) is not int or client_window < 1:
        raise ValueError(f"client_window must be int >= 1, got {client_window!r}")
    return {"inputs": {**inputs, INPUT_CLIENT_WINDOW: client_window}}


def make_forward_fetch_params(handle: int, block: bool = True, timeout_ms: int = FETCH_TIMEOUT_MS_DEFAULT) -> Dict[str, Any]:
    if type(handle) is not int:
        raise ValueError(f"handle must be int, got {handle!r}")
    return {FETCH_PARAM_HANDLE: handle, FETCH_PARAM_BLOCK: bool(block), FETCH_PARAM_TIMEOUT_MS: int(timeout_ms)}


def make_mtp_round_submit_params(inputs: Dict[str, Any]) -> Dict[str, Any]:
    if type(inputs) is not dict:
        raise ValueError(f"inputs must be dict, got {type(inputs).__name__}")
    return {"inputs": dict(inputs)}


def make_mtp_round_fetch_params(handle: int, block: bool = True, timeout_ms: int = FETCH_TIMEOUT_MS_DEFAULT) -> Dict[str, Any]:
    return make_forward_fetch_params(handle, block=block, timeout_ms=timeout_ms)


def _require_ack_dict(obj: Any, label: str, required: Tuple[str, ...]) -> Dict[str, Any]:
    if type(obj) is not dict:
        raise ProtocolError(f"{label} must be dict, got {type(obj).__name__}")
    if (missing := [k for k in required if k not in obj]):
        raise ProtocolError(f"{label} missing keys: {missing}")
    return obj

def _check_ack_int(val: Any, label: str, key: str, min_val: Optional[int] = None) -> int:
    if type(val) is not int or (min_val is not None and val < min_val):
        raise ProtocolError(f"{label} {key} must be int{'' if min_val is None else f' >= {min_val}'}, got {val!r}")
    return val

def _check_opt_dev_handle(d: Dict[str, Any], label: str) -> Optional[int]:
    h = d[DEVICE_HIDDEN_HANDLE_KEY] if DEVICE_HIDDEN_HANDLE_KEY in d else None
    return None if h is None else _check_ack_int(h, label, DEVICE_HIDDEN_HANDLE_KEY, 1)

def _validate_submit_common(obj: Any, label: str, required: Tuple[str, ...], min_handle: Optional[int] = None) -> Tuple[Dict[str, Any], int, int, int, Optional[int]]:
    d = _require_ack_dict(obj, label, required)
    return d, _check_ack_int(d["handle"], label, "handle", min_handle), _check_ack_int(d["in_flight"], label, "in_flight", 0), _check_ack_int(d["queue_ahead"], label, "queue_ahead", 0), _check_opt_dev_handle(d, label)

def _validate_fetch_common(obj: Any, label: str, min_handle: Optional[int] = None) -> Tuple[Dict[str, Any], bool, int, int, int, Optional[Dict[str, int]]]:
    d = _require_ack_dict(obj, label, ("ready", "handle"))
    if type(ready := d["ready"]) is not bool:
        raise ProtocolError(f"{label} ready must be bool, got {ready!r}")
    handle = _check_ack_int(d["handle"], label, "handle", min_handle)
    timings = d["timings_us"] if "timings_us" in d else None
    if timings is not None and (type(timings) is not dict or not all(type(v) is int and v >= 0 for v in timings.values())):
        raise ProtocolError(f"{label} timings_us must be dict[int >= 0], got {timings!r}")
    in_flight = d["in_flight"] if "in_flight" in d else 0
    unconfirmed = d["unconfirmed"] if "unconfirmed" in d else 0
    return d, ready, handle, _check_ack_int(in_flight, label, "in_flight", 0), _check_ack_int(unconfirmed, label, "unconfirmed", 0), timings

def validate_submit_ack(obj: Any) -> SubmitAck:
    d, handle, in_flight, queue_ahead, dev_hdl = _validate_submit_common(obj, "submit ack", ("handle", "in_flight", "queue_ahead", "shape", "dtype"))
    shape, dtype = d["shape"], d["dtype"]
    bucket, mode = (d["bucket"] if "bucket" in d else None), (d["mode"] if "mode" in d else None)
    if type(shape) is not list or len(shape) != 2 or not all(type(x) is int and x >= 0 for x in shape):
        raise ProtocolError(f"submit ack shape must be [rows, hidden] list[int], got {shape!r}")
    if dtype != "bfloat16":
        raise ProtocolError(f"submit ack dtype must be 'bfloat16', got {dtype!r}")
    if bucket is not None and type(bucket) is not str:
        raise ProtocolError(f"submit ack bucket must be str or None, got {bucket!r}")
    if mode is not None and mode not in ("prefill", "decode", "mixed"):
        raise ProtocolError(f"submit ack mode must be prefill/decode/mixed or None, got {mode!r}")
    return SubmitAck(handle=handle, in_flight=in_flight, queue_ahead=queue_ahead, shape=list(shape), dtype=str(dtype), bucket=bucket, mode=mode, device_hidden_handle=dev_hdl)

def validate_fetch_ack(obj: Any) -> FetchAck:
    d, ready, handle, in_flight, unconfirmed, timings = _validate_fetch_common(obj, "fetch ack")
    skipped = bool(d[WIRE_HIDDEN_SKIPPED_KEY] if WIRE_HIDDEN_SKIPPED_KEY in d else False)
    hidden, logits, sampled_tokens, sampled_probs = None, None, None, None
    if ready:
        if "hidden_states" in d and d["hidden_states"] is not None:
            payload = TensorPayload.from_wire(d["hidden_states"])
            payload.validate()
            hidden = payload.to_wire()
        elif not skipped:
            raise ProtocolError("fetch ack ready=True requires hidden_states")
        if OUTPUT_LOGITS in d and d[OUTPUT_LOGITS] is not None:
            p = TensorPayload.from_wire(d[OUTPUT_LOGITS])
            p.validate()
            logits = p.to_wire()
        if OUTPUT_SAMPLED_TOKENS in d and d[OUTPUT_SAMPLED_TOKENS] is not None:
            p = TensorPayload.from_wire(d[OUTPUT_SAMPLED_TOKENS])
            p.validate()
            sampled_tokens = p.to_wire()
        if OUTPUT_SAMPLED_PROBS in d and d[OUTPUT_SAMPLED_PROBS] is not None:
            p = TensorPayload.from_wire(d[OUTPUT_SAMPLED_PROBS])
            p.validate()
            sampled_probs = p.to_wire()
    return FetchAck(
        ready=ready,
        handle=handle,
        hidden=hidden,
        in_flight=in_flight,
        unconfirmed=unconfirmed,
        timings_us=timings,
        device_hidden_handle=_check_opt_dev_handle(d, "fetch ack"),
        wire_hidden_skipped=skipped,
        logits=logits,
        sampled_tokens=sampled_tokens,
        sampled_probs=sampled_probs,
    )

def validate_mtp_round_submit_ack(obj: Any) -> MtpRoundSubmitAck:
    d, handle, in_flight, queue_ahead, dev_hdl = _validate_submit_common(obj, "mtp round submit ack", MTP_ROUND_SUBMIT_ACK_KEYS, 1)
    return MtpRoundSubmitAck(handle=handle, in_flight=in_flight, queue_ahead=queue_ahead, batch=_check_ack_int(d["batch"], "mtp round submit ack", "batch", 1), num_tokens=_check_ack_int(d["num_tokens"], "mtp round submit ack", "num_tokens", 1), device_hidden_handle=dev_hdl)

def validate_mtp_round_fetch_ack(obj: Any) -> MtpRoundFetchAck:
    d, ready, handle, in_flight, unconfirmed, timings = _validate_fetch_common(obj, "mtp round fetch ack", 1)
    res = d["result"] if "result" in d else None
    if ready and type(res) is not dict:
        raise ProtocolError(f"mtp round fetch ack ready=True requires dict 'result', got {type(res).__name__}")
    return MtpRoundFetchAck(ready=ready, handle=handle, result=res if ready else None, in_flight=in_flight, unconfirmed=unconfirmed, timings_us=timings)


def _shutdown_and_close_sock(sock: Any) -> None:
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


class WorkerClient:
    """Thread-safe RPC client for the TPU worker server."""

    def __init__(
        self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
        timeout: Optional[float] = None, connect_timeout: float = CONNECT_TIMEOUT_S,
        max_frame_bytes: int = MAX_FRAME_BYTES,
    ) -> None:
        self._host = host
        self._port = port
        self._timeout = timeout
        self._connect_timeout = connect_timeout
        self._max_frame_bytes = max_frame_bytes
        self._sock: Optional[socket.socket] = None
        self._lock = threading.RLock()
        self._sock_lock = threading.Lock()
        self._closed = False
        self._ids = count(1)

    @property
    def address(self) -> Tuple[str, int]:
        return (self._host, self._port)

    @property
    def is_connected(self) -> bool:
        with self._sock_lock:
            return self._sock is not None

    def connect(self) -> None:
        with self._lock:
            with self._sock_lock:
                if self._closed:
                    raise WorkerError(f"client is closed ({self._host}:{self._port})")
                if self._sock is not None:
                    return
            sock = socket.create_connection((self._host, self._port), timeout=self._connect_timeout)
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            aborted = False
            with self._sock_lock:
                if self._closed:
                    aborted = True
                else:
                    self._sock = sock
            if aborted:
                _shutdown_and_close_sock(sock)
                raise WorkerError(f"client is closed ({self._host}:{self._port})")

    def _drop_sock(self, expected_sock: Optional[socket.socket] = None) -> None:
        with self._sock_lock:
            if expected_sock is not None and self._sock is not expected_sock:
                return
            sock, self._sock = self._sock, None
        _shutdown_and_close_sock(sock)

    def close(self) -> None:
        with self._sock_lock:
            self._closed = True
            sock, self._sock = self._sock, None
        _shutdown_and_close_sock(sock)

    def abort(self) -> None:
        """Non-blocking socket shutdown and close to unblock an in-flight RPC."""
        self.close()

    def set_timeout(self, timeout: float) -> None:
        with self._lock:
            self._timeout = timeout
            with self._sock_lock:
                sock = self._sock
            if sock is not None:
                try:
                    sock.settimeout(timeout)
                except OSError:
                    pass

    def __enter__(self) -> "WorkerClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        self.close()
        return False

    def send_request(
        self, method: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None
    ) -> Any:
        request = Request(id=next(self._ids), method=method, params=dict(params or {}))
        # Timeout precedence: per-call > instance budget > METHOD_TIMEOUT_S > DEFAULT_TIMEOUT_S.
        default_to = METHOD_TIMEOUT_S[method] if method in METHOD_TIMEOUT_S else DEFAULT_TIMEOUT_S
        eff_timeout = timeout if timeout is not None else (self._timeout if self._timeout is not None else default_to)
        with self._lock:
            with self._sock_lock:
                closed = self._closed
                sock = self._sock
            if closed:
                raise WorkerError(f"client is closed on {method!r} ({self._host}:{self._port})")
            if sock is None:
                self.connect()
                with self._sock_lock:
                    closed = self._closed
                    sock = self._sock
                if closed or sock is None:
                    raise WorkerError(f"client is closed on {method!r} ({self._host}:{self._port})")
            try:
                sock.settimeout(eff_timeout)
                send_frame(sock, encode_request(request))
                response = decode_response(recv_frame(sock, self._max_frame_bytes))
            except OSError as exc:
                self._drop_sock(sock)
                raise WorkerError(f"transport failure on {method!r} ({self._host}:{self._port}): {exc}") from exc
            except (FrameTooLargeError, ConnectionClosedError, ProtocolError) as exc:
                self._drop_sock(sock)
                raise WorkerError(f"protocol failure on {method!r} ({self._host}:{self._port}): {exc}") from exc
            if response.id != request.id:
                self._drop_sock(sock)
                raise ProtocolError(f"response id mismatch: sent {request.id}, got {response.id}")
        if not response.ok:
            if (
                method in (
                    METHOD_FORWARD, METHOD_FORWARD_STAGE, METHOD_FORWARD_SUBMIT,
                    METHOD_MTP_PROPOSE, METHOD_MTP_COMMIT, METHOD_MTP_COMMIT_AND_PROPOSE,
                    METHOD_MTP_ROUND_SUBMIT, METHOD_MTP_ROUND_FETCH, METHOD_PROFILE,
                    METHOD_RELEASE_REQUEST, METHOD_KV_FREE,
                )
                and response.error_code == "REQUEST_REJECTED"
            ):
                raise WorkerRequestError(f"{method} rejected by worker: {response.error}")
            raise WorkerRemoteError(f"{method} failed on worker: {response.error}")
        return response.result

    def health(self) -> Dict[str, Any]:
        return self.send_request(METHOD_HEALTH)

    def init(self, config: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        return self.send_request(METHOD_INIT, {"config": config}, timeout=timeout)

    def load_weight_meta(self, names_and_shapes: List[Tuple[str, List[int]]]) -> Dict[str, Any]:
        return self.send_request(METHOD_LOAD_WEIGHT_META, {"names_and_shapes": names_and_shapes})

    def load_weight_chunk(self, name: str, tensor_bytes: bytes, dtype: str, shape: List[int]) -> Dict[str, Any]:
        if type(tensor_bytes) not in (bytes, bytearray, memoryview):
            raise TypeError(f"tensor_bytes must be bytes, got {type(tensor_bytes).__name__}")
        if len(tensor_bytes) > MAX_WEIGHT_CHUNK_BYTES:
            raise ValueError(f"weight chunk {name!r} is {len(tensor_bytes)} bytes, exceeds {MAX_WEIGHT_CHUNK_BYTES}; split it")
        return self.send_request(
            METHOD_LOAD_WEIGHT_CHUNK,
            {"name": name, "tensor_bytes": bytes(tensor_bytes), "dtype": dtype, "shape": shape},
        )

    def load_weight_finish(self) -> Dict[str, Any]:
        return self.send_request(METHOD_LOAD_WEIGHT_FINISH)

    def forward(self, inputs: Dict[str, Any], *, omit_outputs: bool = False) -> Dict[str, Any]:
        params: Dict[str, Any] = {"inputs": inputs}
        if omit_outputs:
            params["omit_outputs"] = True
        return self.send_request(METHOD_FORWARD, params)

    def forward_stage(self, inputs: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        return self.send_request(METHOD_FORWARD_STAGE, {"inputs": inputs}, timeout=timeout)

    def forward_submit(self, inputs: Dict[str, Any], client_window: int = DEFAULT_CLIENT_WINDOW, timeout: Optional[float] = None) -> Dict[str, Any]:
        return self.send_request(METHOD_FORWARD_SUBMIT, make_forward_submit_params(inputs, client_window=client_window), timeout=timeout)

    def forward_fetch(
        self,
        handle: int,
        block: bool = True,
        timeout_ms: int = FETCH_TIMEOUT_MS_DEFAULT,
        timeout: Optional[float] = None,
        *,
        omit_outputs: bool = False,
    ) -> Dict[str, Any]:
        params = make_forward_fetch_params(handle, block=block, timeout_ms=timeout_ms)
        if omit_outputs:
            params["omit_outputs"] = True
        return self.send_request(METHOD_FORWARD_FETCH, params, timeout=timeout)

    def forward_reset(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        return self.send_request(METHOD_FORWARD_RESET, timeout=timeout)

    def async_stats(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        return self.send_request(METHOD_ASYNC_STATS, timeout=timeout)

    def mtp_propose(self, inputs: Dict[str, Any], *, omit_outputs: bool = False) -> Dict[str, Any]:
        params: Dict[str, Any] = {"inputs": inputs}
        if omit_outputs:
            params["omit_outputs"] = True
        return self.send_request(METHOD_MTP_PROPOSE, params)

    def mtp_commit(
        self, inputs: Dict[str, Any], timeout: Optional[float] = None, *, omit_outputs: bool = False
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"inputs": inputs}
        if omit_outputs:
            params["omit_outputs"] = True
        return self.send_request(METHOD_MTP_COMMIT, params, timeout=timeout)

    def mtp_commit_and_propose(
        self, inputs: Dict[str, Any], timeout: Optional[float] = None, *, omit_outputs: bool = False
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"inputs": inputs}
        if omit_outputs:
            params["omit_outputs"] = True
        return self.send_request(METHOD_MTP_COMMIT_AND_PROPOSE, params, timeout=timeout)

    def mtp_round_submit(self, inputs: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        return self.send_request(METHOD_MTP_ROUND_SUBMIT, make_mtp_round_submit_params(inputs), timeout=timeout)

    def mtp_round_fetch(
        self,
        handle: int,
        block: bool = True,
        timeout_ms: int = FETCH_TIMEOUT_MS_DEFAULT,
        timeout: Optional[float] = None,
        *,
        omit_outputs: bool = False,
    ) -> Dict[str, Any]:
        params = make_mtp_round_fetch_params(handle, block=block, timeout_ms=timeout_ms)
        if omit_outputs:
            params["omit_outputs"] = True
        return self.send_request(METHOD_MTP_ROUND_FETCH, params, timeout=timeout)

    def kv_read(
        self,
        blocks: List[int],
        layers: Optional[List[int]] = None,
        tag: Optional[str] = None,
        *,
        timeout: Optional[float] = None,
    ) -> bytes:
        params: Dict[str, Any] = {"blocks": list(blocks), "layers": layers}
        if tag is not None:
            params["tag"] = tag
        result = self.send_request(METHOD_KV_READ, params, timeout=timeout)
        if type(result) is not bytes:
            raise ProtocolError(f"kv_read must return bytes, got {type(result).__name__}")
        return result

    def kv_write(
        self,
        blocks: List[int],
        layers: Optional[List[int]],
        payload: bytes,
        tag: Optional[str] = None,
        *,
        wait_for_completion: bool = False,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"blocks": list(blocks), "layers": layers, "payload": bytes(payload)}
        if tag is not None:
            params["tag"] = tag
        if wait_for_completion:
            params["wait_for_completion"] = True
        return self.send_request(METHOD_KV_WRITE, params, timeout=timeout)

    def kv_copy(self, source_blocks: List[int], target_blocks: List[int], layers: Optional[List[int]] = None) -> Dict[str, Any]:
        return self.send_request(
            METHOD_KV_COPY,
            {"source_blocks": list(source_blocks), "target_blocks": list(target_blocks), "layers": layers},
        )

    def kv_free(self, blocks: List[int], *, tag: Optional[str] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {"blocks": [int(b) for b in blocks]}
        if tag is not None:
            params["tag"] = tag
        return self.send_request(METHOD_KV_FREE, params, timeout=timeout)

    def release_request(self, request_id: Any, *, timeout: Optional[float] = None) -> Dict[str, Any]:
        if type(request_id) is bool or (type(request_id) is not int and not (type(request_id) is str and request_id.strip())):
            raise ValueError(f"release_request requires int or non-empty str request_id, got {request_id!r}")
        return self.send_request(METHOD_RELEASE_REQUEST, {"request_id": request_id}, timeout=timeout)

    def _expect_dict(self, method: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        result = self.send_request(method, timeout=timeout)
        if type(result) is not dict:
            raise WorkerRemoteError(f"{method}: unexpected result type {type(result).__name__}")
        return result

    def state(self) -> Dict[str, Any]:
        return self._expect_dict(METHOD_STATE)

    def gang_shutdown(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        return self._expect_dict(METHOD_GANG_SHUTDOWN, timeout=timeout)

    def profile(
        self, action: str, logdir: Optional[str] = None, *, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"action": action}
        if logdir is not None:
            params["logdir"] = logdir
        result = self.send_request(METHOD_PROFILE, params, timeout=timeout)
        if type(result) is not dict:
            raise WorkerRemoteError(f"{METHOD_PROFILE}: unexpected result type {type(result).__name__}")
        return result


def install_soft_watchdog(interval_s: int = 600) -> None:
    """Install a non-killing periodic faulthandler watchdog and SIGUSR1 stack dumper."""
    stream = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
    try:
        stream.fileno()
    except (OSError, ValueError):
        return
    faulthandler.enable(file=stream, all_threads=True)
    sigusr1 = signal.SIGUSR1 if os.name == "posix" else None
    if sigusr1 is not None and threading.current_thread() is threading.main_thread():
        try:
            faulthandler.register(sigusr1, file=stream, all_threads=True, chain=False)
        except (OSError, RuntimeError, ValueError):
            pass
    # CPython 3.12 lock-free frame walk in dump_traceback_later races active JAX tracing.
    if interval_s > 0 and sys.version_info < (3, 12):
        faulthandler.dump_traceback_later(interval_s, repeat=True, file=stream, exit=False)
