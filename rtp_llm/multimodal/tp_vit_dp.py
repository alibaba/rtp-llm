from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import io
import logging
import os
import pickle
import socket
import struct
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.models_py.utils.arch import is_sm90
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    MultiModalEmbeddingInterface,
)
from rtp_llm.multimodal.multimodal_util import url_data_cache_
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

if TYPE_CHECKING:
    from rtp_llm.config.engine_config import EngineConfig
    from rtp_llm.config.model_config import ModelConfig

_UDS_SUN_PATH_LIMIT = 108
_FRAME_HDR = struct.Struct("!I")
_MAX_META_BYTES = 64 * 1024 * 1024
_CHUNK_BYTES = 4 * 1024 * 1024
_ALIGN_BYTES = 16
_IDLE_POLL_S = 0.5
_BODY_RECV_TIMEOUT_S = 30.0
_CONNECT_RETRY_S = 5.0
_DEFAULT_TP_VIT_DP_MODEL_TYPES = frozenset({"qwen35_moe", "qwen35_dense"})


def tp_vit_dp_enabled(
    model_type: Optional[str] = None,
    vit_config: Optional[VitConfig] = None,
) -> bool:
    """Return True when intra-node TP-level ViT data parallelism is enabled."""
    if vit_config is not None:
        cfg_val = getattr(vit_config, "enable_vit_tp_dp", None)
        if cfg_val is not None:
            return bool(cfg_val)
    if model_type in _DEFAULT_TP_VIT_DP_MODEL_TYPES:
        return is_sm90()
    return False


@dataclass(frozen=True)
class TpVitDpConfig:
    """Configuration for TP-rank-parallel ViT preprocessing and forward."""

    enabled: bool = False
    staging_mb: int = 128
    warmup: bool = True
    preprocess_workers: int = 4

    @classmethod
    def from_env(
        cls,
        vit_config: Optional[VitConfig] = None,
        model_type: Optional[str] = None,
    ) -> "TpVitDpConfig":
        enabled = tp_vit_dp_enabled(model_type, vit_config=vit_config)
        preprocess_workers = (
            max(1, int(getattr(vit_config, "mm_preprocess_max_workers", 4) or 4))
            if vit_config is not None
            else 4
        )
        return cls(
            enabled=enabled,
            staging_mb=128,
            warmup=True,
            preprocess_workers=preprocess_workers,
        )


def tp_vit_dp_sock_path(
    base_sock_path: Optional[str],
    tp_rank: int,
    dp_rank: int = 0,
    pp_rank: int = 0,
) -> str:
    """Build a unique AF_UNIX socket path respecting Linux's 107-byte sun_path limit."""
    if base_sock_path:
        if os.path.isdir(base_sock_path):
            candidate = os.path.join(
                base_sock_path, f"vit_dp_pp{pp_rank}_dp{dp_rank}_r{tp_rank}.sock"
            )
        else:
            candidate = (
                f"{base_sock_path}_vit_dp_pp{pp_rank}_dp{dp_rank}_r{tp_rank}.sock"
            )
        if len(os.fsencode(candidate)) < _UDS_SUN_PATH_LIMIT:
            os.makedirs(os.path.dirname(candidate) or ".", mode=0o700, exist_ok=True)
            return candidate

    seed = f"{base_sock_path or f'ppid{os.getppid()}'}:pp{pp_rank}:dp{dp_rank}"
    digest = hashlib.sha256(os.fsencode(seed)).hexdigest()[:20]
    sock_dir = os.path.join("/tmp", f"rtp_llm_{os.getuid()}")
    os.makedirs(sock_dir, mode=0o700, exist_ok=True)
    return os.path.join(sock_dir, f"vitdp_{digest}_r{tp_rank}.sock")


def is_single_node_tp(parallelism_config: Any) -> bool:
    """Return True when every rank in this rank's TP group lives on the same host."""
    tp_size = int(getattr(parallelism_config, "tp_size", 1) or 1)
    if tp_size <= 1:
        return True
    local_ws = int(getattr(parallelism_config, "local_world_size", 0) or 0)
    if local_ws <= 0:
        return False
    world_size = int(getattr(parallelism_config, "world_size", 1) or 1)
    if world_size <= 1:
        return True
    from rtp_llm.models_py.distributed.rank_layout import Group, RankLayout

    tp_ranks = RankLayout.from_parallelism_config(parallelism_config).group_of(
        Group.TP, parallelism_config.world_rank
    )
    return min(tp_ranks) // local_ws == max(tp_ranks) // local_ws


def _align_up(value: int, alignment: int = _ALIGN_BYTES) -> int:
    return (value + alignment - 1) // alignment * alignment


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    pos = 0
    while pos < nbytes:
        n = sock.recv_into(mv[pos:])
        if n == 0:
            raise EOFError("Peer closed UDS connection mid-frame")
        pos += n
    return bytes(buf)


def _recv_header_interruptible(
    sock: socket.socket,
    poll_timeout_s: float,
    stop_event: threading.Event,
) -> bytes:
    buf = bytearray()
    while len(buf) < _FRAME_HDR.size:
        if stop_event.is_set():
            raise EOFError("Worker stopped")
        sock.settimeout(poll_timeout_s)
        try:
            chunk = sock.recv(_FRAME_HDR.size - len(buf))
        except socket.timeout:
            if len(buf) == 0:
                continue
            raise
        if not chunk:
            raise EOFError("Peer closed UDS connection")
        buf.extend(chunk)
    return bytes(buf)


def _recv_into_exact(sock: socket.socket, mv: memoryview, nbytes: int) -> None:
    pos = 0
    while pos < nbytes:
        end = min(nbytes, pos + _CHUNK_BYTES)
        n = sock.recv_into(mv[pos:end])
        if n == 0:
            raise EOFError("Peer closed UDS connection mid-blob")
        pos += n


def _send_frame(
    sock: socket.socket,
    meta: Dict[str, Any],
    blobs: Sequence[torch.Tensor] = (),
) -> None:
    blob_sizes = [int(blob.numel()) for blob in blobs]
    header_bytes = pickle.dumps(
        {"meta": meta, "blob_sizes": blob_sizes},
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    sock.sendall(_FRAME_HDR.pack(len(header_bytes)) + header_bytes)
    for blob in blobs:
        if blob.numel() == 0:
            continue
        mv = memoryview(blob.numpy())
        pos = 0
        total = int(blob.numel())
        while pos < total:
            end = min(total, pos + _CHUNK_BYTES)
            sock.sendall(mv[pos:end])
            pos = end


def _recv_frame(
    sock: socket.socket,
    *,
    poll_timeout_s: Optional[float] = None,
    stop_event: Optional[threading.Event] = None,
) -> Tuple[Dict[str, Any], List[torch.Tensor]]:
    if poll_timeout_s is not None and stop_event is not None:
        hdr = _recv_header_interruptible(sock, poll_timeout_s, stop_event)
        sock.settimeout(_BODY_RECV_TIMEOUT_S)
    else:
        hdr = _recv_exact(sock, _FRAME_HDR.size)
    (meta_len,) = _FRAME_HDR.unpack(hdr)
    if meta_len == 0 or meta_len > _MAX_META_BYTES:
        raise ValueError(f"Invalid TP-ViT-DP frame length: {meta_len}")
    payload = pickle.loads(_recv_exact(sock, meta_len))
    blobs: List[torch.Tensor] = []
    for blob_size in payload.get("blob_sizes", ()):
        buf = torch.empty((blob_size,), dtype=torch.uint8)
        if blob_size > 0:
            _recv_into_exact(sock, memoryview(buf.numpy()), blob_size)
        blobs.append(buf)
    return payload["meta"], blobs


def _pack_result_tree(
    value: Any,
    staging_buf: Optional[torch.Tensor],
    staging_offset: int,
    blobs: List[torch.Tensor],
    use_ipc: bool,
) -> Tuple[Any, int]:
    """Serialize arbitrary nested tensor outputs into IPC slices or CPU byte blobs."""
    if isinstance(value, torch.Tensor):
        nbytes = int(value.numel()) * int(value.element_size())
        shape = tuple(int(d) for d in value.shape)
        dtype = value.dtype
        device_type = value.device.type
        if nbytes == 0:
            return (
                {
                    "__tp_vit_tensor__": True,
                    "mode": "empty",
                    "shape": shape,
                    "dtype": dtype,
                    "device": device_type,
                },
                staging_offset,
            )
        if device_type == "cuda" and use_ipc and staging_buf is not None:
            aligned = _align_up(staging_offset)
            if aligned + nbytes <= int(staging_buf.numel()):
                flat_u8 = value.detach().contiguous().reshape(-1).view(torch.uint8)
                staging_buf[aligned : aligned + nbytes].copy_(flat_u8)
                return (
                    {
                        "__tp_vit_tensor__": True,
                        "mode": "ipc",
                        "offset": aligned,
                        "nbytes": nbytes,
                        "shape": shape,
                        "dtype": dtype,
                        "device": "cuda",
                    },
                    aligned + nbytes,
                )
        t_cpu = value.detach() if device_type == "cpu" else value.detach().cpu()
        flat_cpu_u8 = t_cpu.contiguous().reshape(-1).view(torch.uint8)
        blob_idx = len(blobs)
        blobs.append(flat_cpu_u8)
        return (
            {
                "__tp_vit_tensor__": True,
                "mode": "blob",
                "blob_idx": blob_idx,
                "nbytes": nbytes,
                "shape": shape,
                "dtype": dtype,
                "device": device_type,
            },
            staging_offset,
        )
    if isinstance(value, tuple):
        packed_items = []
        for item in value:
            packed_item, staging_offset = _pack_result_tree(
                item, staging_buf, staging_offset, blobs, use_ipc
            )
            packed_items.append(packed_item)
        return tuple(packed_items), staging_offset
    if isinstance(value, list):
        packed_items = []
        for item in value:
            packed_item, staging_offset = _pack_result_tree(
                item, staging_buf, staging_offset, blobs, use_ipc
            )
            packed_items.append(packed_item)
        return packed_items, staging_offset
    if isinstance(value, dict):
        packed_dict = {}
        for k, v in value.items():
            packed_v, staging_offset = _pack_result_tree(
                v, staging_buf, staging_offset, blobs, use_ipc
            )
            packed_dict[k] = packed_v
        return packed_dict, staging_offset
    return value, staging_offset


def _unpack_result_tree(
    value: Any,
    peer_ipc_buf: Optional[torch.Tensor],
    blobs: Sequence[torch.Tensor],
    local_device: torch.device,
    non_blocking: bool = False,
) -> Tuple[Any, bool]:
    """Reconstruct packed tensors onto local_device (CUDA via P2P copy or CPU)."""
    if isinstance(value, dict) and value.get("__tp_vit_tensor__"):
        mode = value["mode"]
        shape = value["shape"]
        dtype = value["dtype"]
        orig_device = value["device"]
        target_device = (
            local_device
            if (orig_device == "cuda" and local_device.type == "cuda")
            else torch.device("cpu")
        )
        if mode == "empty":
            return torch.empty(shape, dtype=dtype, device=target_device), False
        if mode == "ipc":
            if peer_ipc_buf is None:
                raise RuntimeError(
                    "Received IPC tensor without an open peer IPC buffer"
                )
            offset = int(value["offset"])
            nbytes = int(value["nbytes"])
            # peer_ipc_buf lives on cuda:k; .to(local_device) performs a P2P D2D
            # copy onto cuda:0 (never .clone(), which would keep it on cuda:k).
            src_view = peer_ipc_buf[offset : offset + nbytes].view(dtype).reshape(shape)
            with cuda_graph_gate.operation():
                dst = src_view.to(device=target_device, non_blocking=non_blocking)
            return dst, True
        if mode == "blob":
            raw = blobs[int(value["blob_idx"])]
            cpu_tensor = raw.view(dtype).reshape(shape)
            if target_device.type == "cuda":
                with cuda_graph_gate.operation():
                    return (
                        cpu_tensor.to(device=target_device, non_blocking=non_blocking),
                        bool(non_blocking),
                    )
            return cpu_tensor, False
        raise ValueError(f"Unknown TP-ViT-DP tensor mode: {mode!r}")

    if isinstance(value, tuple):
        used_ipc = False
        items = []
        for item in value:
            unpacked, item_ipc = _unpack_result_tree(
                item,
                peer_ipc_buf,
                blobs,
                local_device,
                non_blocking=non_blocking,
            )
            used_ipc = used_ipc or item_ipc
            items.append(unpacked)
        return tuple(items), used_ipc
    if isinstance(value, list):
        used_ipc = False
        items = []
        for item in value:
            unpacked, item_ipc = _unpack_result_tree(
                item,
                peer_ipc_buf,
                blobs,
                local_device,
                non_blocking=non_blocking,
            )
            used_ipc = used_ipc or item_ipc
            items.append(unpacked)
        return items, used_ipc
    if isinstance(value, dict):
        used_ipc = False
        out = {}
        for k, v in value.items():
            unpacked, item_ipc = _unpack_result_tree(
                v,
                peer_ipc_buf,
                blobs,
                local_device,
                non_blocking=non_blocking,
            )
            used_ipc = used_ipc or item_ipc
            out[k] = unpacked
        return out, used_ipc
    return value, False


def _serialize_mm_input(mm_input: MultimodalInput, timeout_s: float) -> Dict[str, Any]:
    cfg = getattr(mm_input, "mm_preprocess_config", None)
    cfg_tuple = (
        int(getattr(cfg, "width", -1)),
        int(getattr(cfg, "height", -1)),
        int(getattr(cfg, "min_pixels", -1)),
        int(getattr(cfg, "max_pixels", -1)),
        int(getattr(cfg, "fps", -1)),
        int(getattr(cfg, "min_frames", -1)),
        int(getattr(cfg, "max_frames", -1)),
        list(getattr(cfg, "crop_positions", []) or []),
        int(getattr(cfg, "mm_timeout_ms", -1)),
        int(getattr(cfg, "max_long_side_pixel", -1)),
    )
    return {
        "url": mm_input.url,
        "mm_type": int(mm_input.mm_type),
        "mm_preprocess_config": cfg_tuple,
        "timeout_s": float(timeout_s),
    }


def _make_dummy_warmup_url(width: int = 256, height: int = 256) -> str:
    from PIL import Image

    image = Image.new("RGB", (width, height), color=(128, 128, 128))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class TpVitWorker:
    """Rank>0 worker serving ViT preprocess + forward requests over UDS + CUDA IPC."""

    def __init__(
        self,
        model_config: Optional["ModelConfig"],
        engine_config: Optional["EngineConfig"],
        vit_config: VitConfig,
        tp_rank: int,
        local_rank: Optional[int] = None,
        sock_path: Optional[str] = None,
        base_sock_path: Optional[str] = None,
        dp_rank: int = 0,
        pp_rank: int = 0,
        mm_part: Optional[MultiModalEmbeddingInterface] = None,
        dp_config: Optional[TpVitDpConfig] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if tp_rank <= 0:
            raise ValueError(f"TpVitWorker requires tp_rank > 0, got {tp_rank}")
        self.tp_rank = int(tp_rank)
        self.dp_rank = int(dp_rank)
        self.pp_rank = int(pp_rank)
        self.vit_config = vit_config
        self.dp_config = dp_config or TpVitDpConfig.from_env(
            vit_config,
            model_type=model_config.model_type if model_config is not None else None,
        )
        self.sock_path = sock_path or tp_vit_dp_sock_path(
            base_sock_path, self.tp_rank, dp_rank=self.dp_rank, pp_rank=self.pp_rank
        )

        if device is not None:
            self.device = torch.device(device)
        elif (
            local_rank is not None
            and int(local_rank) >= 0
            and torch.cuda.is_available()
        ):
            self.device = torch.device(f"cuda:{int(local_rank)}")
        else:
            self.device = torch.device("cpu")

        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)

        self._mm_mixin = None
        if mm_part is not None:
            self.mm_part = mm_part
        else:
            if model_config is None or engine_config is None:
                raise ValueError(
                    "model_config and engine_config are required when mm_part is None"
                )
            from rtp_llm.multimodal.multimodal_mixin_factory import (
                MultimodalMixinFactory,
            )

            self._mm_mixin = MultimodalMixinFactory._create_multimodal_mixin(
                model_config=model_config,
                engine_config=engine_config,
                vit_config=vit_config,
                device=str(self.device),
            )
            self.mm_part = self._mm_mixin.mm_part

        url_data_cache_.resize_cache(vit_config.url_cache_item_num)

        from rtp_llm.multimodal.mm_process_engine import ThreadedPreprocessExecutor

        preprocess_params = self.mm_part.get_preprocess_params()
        preprocess_func = self.mm_part.preprocess_input
        self._preprocess_executor = ThreadedPreprocessExecutor(
            vit_config, preprocess_params, preprocess_func
        )
        if self.dp_config.preprocess_workers != max(
            1, int(vit_config.mm_preprocess_max_workers)
        ):
            self._preprocess_executor.pool.shutdown(wait=False)
            self._preprocess_executor.pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.dp_config.preprocess_workers,
                thread_name_prefix=f"mm-tp{self.tp_rank}-preprocess",
            )

        self._staging_buf: Optional[torch.Tensor] = None
        self._vit_stream: Optional[torch.cuda.Stream] = None
        staging_bytes = int(self.dp_config.staging_mb) * 1024 * 1024
        if self.device.type == "cuda":
            with cuda_graph_gate.operation():
                self._vit_stream = torch.cuda.Stream(device=self.device)
                if staging_bytes > 0:
                    self._staging_buf = torch.empty(
                        (staging_bytes,), dtype=torch.uint8, device=self.device
                    )
                    torch.cuda.current_stream(self.device).synchronize()

        self._gpu_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._listen_sock: Optional[socket.socket] = None
        self._server_thread: Optional[threading.Thread] = None
        self._clients_lock = threading.Lock()
        self._active_conns: Set[socket.socket] = set()
        self._client_threads: Set[threading.Thread] = set()
        self._started = False

    def start(self) -> str:
        """Bind the UDS socket synchronously and start the background accept loop."""
        if self._started:
            return self.sock_path
        os.makedirs(os.path.dirname(self.sock_path) or ".", mode=0o700, exist_ok=True)
        try:
            os.unlink(self.sock_path)
        except FileNotFoundError:
            pass

        listen_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listen_sock.bind(self.sock_path)
            listen_sock.listen(16)
            listen_sock.settimeout(_IDLE_POLL_S)
        except Exception:
            listen_sock.close()
            raise

        self._stop_event.clear()
        self._listen_sock = listen_sock
        self._started = True
        self._server_thread = threading.Thread(
            target=self._accept_loop,
            daemon=True,
            name=f"tp-vit-worker-r{self.tp_rank}",
        )
        self._server_thread.start()
        logging.info(
            "TpVitWorker(tp_rank=%d, device=%s, staging_mb=%d) listening on %s",
            self.tp_rank,
            self.device,
            self.dp_config.staging_mb,
            self.sock_path,
        )
        return self.sock_path

    def warmup(self, force: bool = False) -> None:
        """Run a lightweight dummy image forward to trigger torch.compile/JIT before serving."""
        if self.device.type != "cuda" and not force:
            return
        try:
            if self.device.type == "cuda" and self.device.index is not None:
                torch.cuda.set_device(self.device.index)
            mm_input = MultimodalInput(
                _make_dummy_warmup_url(256, 256),
                MMUrlType.IMAGE,
                torch.empty(0),
                MMPreprocessConfig(),
            )
            preprocess_params = self.mm_part.get_preprocess_params()
            preprocessed = self.mm_part.preprocess_input(
                [mm_input], self.vit_config, **preprocess_params
            )
            stream_ctx = (
                torch.cuda.stream(self._vit_stream)
                if self._vit_stream is not None
                else nullcontext()
            )
            with self._gpu_lock, cuda_graph_gate.operation():
                with torch.inference_mode(), stream_ctx:
                    outputs = self.mm_part.batched_embedding(
                        [preprocessed], [MMUrlType.IMAGE]
                    )
                    if self._vit_stream is not None:
                        self._vit_stream.synchronize()
            del outputs, preprocessed
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            logging.info("TpVitWorker(tp_rank=%d) warmup completed", self.tp_rank)
        except Exception as e:
            logging.warning(
                "TpVitWorker(tp_rank=%d) warmup failed (non-fatal): %s",
                self.tp_rank,
                e,
                exc_info=True,
            )

    def _accept_loop(self) -> None:
        listen_sock = self._listen_sock
        if listen_sock is None:
            return
        while not self._stop_event.is_set():
            try:
                conn, _ = listen_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stop_event.is_set():
                    break
                logging.warning(
                    "TpVitWorker(tp_rank=%d) accept error", self.tp_rank, exc_info=True
                )
                break
            with self._clients_lock:
                if self._stop_event.is_set():
                    conn.close()
                    break
                self._active_conns.add(conn)
                thread = threading.Thread(
                    target=self._serve_client,
                    args=(conn,),
                    daemon=True,
                    name=f"tp-vit-client-r{self.tp_rank}",
                )
                self._client_threads.add(thread)
                thread.start()

    def _serve_client(self, conn: socket.socket) -> None:
        try:
            if self.device.type == "cuda" and self.device.index is not None:
                torch.cuda.set_device(self.device.index)
            while not self._stop_event.is_set():
                try:
                    req, _ = _recv_frame(
                        conn, poll_timeout_s=_IDLE_POLL_S, stop_event=self._stop_event
                    )
                except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
                    break
                op = req.get("op")
                if op == "handshake":
                    meta, blobs = self._handle_handshake()
                elif op == "embed":
                    meta, blobs = self._handle_embed_request(req)
                else:
                    meta, blobs = (
                        {
                            "ok": False,
                            "error_type": "ValueError",
                            "error_msg": f"Unknown TP-ViT-DP op: {op!r}",
                        },
                        [],
                    )
                _send_frame(conn, meta, blobs)
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
            pass
        except Exception:
            if not self._stop_event.is_set():
                logging.exception(
                    "TpVitWorker(tp_rank=%d) unexpected client loop error", self.tp_rank
                )
        finally:
            with self._clients_lock:
                self._active_conns.discard(conn)
                self._client_threads.discard(threading.current_thread())
            try:
                conn.close()
            except Exception:
                pass

    def _handle_handshake(self) -> Tuple[Dict[str, Any], List[torch.Tensor]]:
        ipc_reduced = None
        if self._staging_buf is not None:
            try:
                from torch.multiprocessing.reductions import reduce_tensor

                with cuda_graph_gate.operation():
                    if self.device.type == "cuda":
                        torch.cuda.current_stream(self.device).synchronize()
                    ipc_reduced = reduce_tensor(self._staging_buf)
            except Exception as e:
                logging.warning(
                    "TpVitWorker(tp_rank=%d) reduce_tensor failed (%s); using socket fallback",
                    self.tp_rank,
                    e,
                )
                ipc_reduced = None
        return (
            {
                "ok": True,
                "tp_rank": self.tp_rank,
                "pid": os.getpid(),
                "cuda_device_index": (
                    self.device.index if self.device.type == "cuda" else None
                ),
                "staging_bytes": (
                    int(self._staging_buf.numel())
                    if self._staging_buf is not None
                    else 0
                ),
                "ipc_reduced": ipc_reduced,
            },
            [],
        )

    def _handle_embed_request(
        self, req: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], List[torch.Tensor]]:
        from rtp_llm.multimodal.mm_process_engine import (
            MMWorkItem,
            _feature_hashes_from_result,
            _validate_embedding_result,
        )

        items_spec = req.get("items") or []
        if not items_spec:
            return {"ok": True, "items": []}, []

        compute_hashes = bool(req.get("compute_hashes", True))
        use_ipc = bool(req.get("use_ipc", False)) and self._staging_buf is not None
        work_items: List[MMWorkItem] = []

        try:
            now = time.monotonic()
            for spec in items_spec:
                cfg = MMPreprocessConfig(*spec["mm_preprocess_config"])
                mm_input = MultimodalInput(
                    spec["url"],
                    MMUrlType(int(spec["mm_type"])),
                    torch.empty(0),
                    cfg,
                )
                timeout_s = max(0.0, float(spec["timeout_s"]))
                item_deadline = now + timeout_s
                timeout_ms = max(1, int(timeout_s * 1000))
                wi = MMWorkItem(
                    [mm_input],
                    mm_timeout_ms=timeout_ms,
                    embedding_cache=None,
                    deadline=item_deadline,
                )
                work_items.append(wi)

            for wi in work_items:
                wi.remaining_timeout_s()
                self._preprocess_executor.submit(wi)

            for wi in work_items:
                wi.remaining_timeout_s()
                self._preprocess_executor.get_result(wi)

            data_list = [wi.preprocess_result for wi in work_items]
            type_list = [wi.mm_type for wi in work_items]
            blobs: List[torch.Tensor] = []
            packed_items: List[Dict[str, Any]] = []

            stream_ctx = (
                torch.cuda.stream(self._vit_stream)
                if self._vit_stream is not None
                else nullcontext()
            )
            with self._gpu_lock:
                if self.device.type == "cuda" and self.device.index is not None:
                    torch.cuda.set_device(self.device.index)
                with cuda_graph_gate.operation(), torch.inference_mode(), stream_ctx:
                    batch_outputs = self.mm_part.batched_embedding(data_list, type_list)
                    if len(batch_outputs) != len(work_items):
                        raise RuntimeError(
                            f"batched_embedding returned {len(batch_outputs)} outputs "
                            f"for {len(work_items)} items"
                        )
                    staging_offset = 0
                    # Pipeline all D2D IPC copies onto _vit_stream before any
                    # per-item feature-hash cudaStreamSynchronize stalls CPU.
                    staged_entries = []
                    for out in batch_outputs:
                        _validate_embedding_result(out)
                        packed_result, staging_offset = _pack_result_tree(
                            out,
                            self._staging_buf,
                            staging_offset,
                            blobs,
                            use_ipc,
                        )
                        staged_entries.append((out, packed_result))
                    for out, packed_result in staged_entries:
                        hashes = (
                            _feature_hashes_from_result(out) if compute_hashes else None
                        )
                        packed_hashes, staging_offset = _pack_result_tree(
                            hashes,
                            self._staging_buf,
                            staging_offset,
                            blobs,
                            use_ipc=False,
                        )
                        packed_items.append(
                            {
                                "result": packed_result,
                                "feature_hashes": packed_hashes,
                            }
                        )
                    if self._vit_stream is not None:
                        self._vit_stream.synchronize()

            return {"ok": True, "items": packed_items}, blobs
        except Exception as e:
            for wi in work_items:
                fut = getattr(wi, "future", None)
                if fut is not None and hasattr(fut, "cancel"):
                    try:
                        fut.cancel()
                    except Exception:
                        pass
            logging.exception(
                "TpVitWorker(tp_rank=%d) embed failed: %s", self.tp_rank, e
            )
            return (
                {
                    "ok": False,
                    "error_type": type(e).__name__,
                    "error_msg": str(e),
                    "exception_type_name": (
                        e.exception_type.name
                        if isinstance(e, FtRuntimeException)
                        else None
                    ),
                },
                [],
            )

    def stop(self) -> None:
        """Stop the accept loop, close open sockets, and release staging memory."""
        if not self._started and self._listen_sock is None:
            return
        self._stop_event.set()
        listen_sock = self._listen_sock
        self._listen_sock = None
        if listen_sock is not None:
            try:
                listen_sock.close()
            except Exception:
                pass
        with self._clients_lock:
            conns = list(self._active_conns)
            threads = list(self._client_threads)
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        if self._server_thread is not None:
            self._server_thread.join(timeout=5.0)
            self._server_thread = None
        for thread in threads:
            thread.join(timeout=2.0)
        self._preprocess_executor.shutdown()
        try:
            os.unlink(self.sock_path)
        except OSError:
            pass
        self._staging_buf = None
        self._started = False


class TpVitCoordinator:
    """Rank-0 coordinator dispatching image shards to TP ranks 1..TP-1 over UDS."""

    def __init__(
        self,
        tp_size: int,
        base_sock_path: Optional[str] = None,
        dp_rank: int = 0,
        pp_rank: int = 0,
        local_device: Optional[Union[str, torch.device]] = None,
        sock_paths: Optional[Dict[int, str]] = None,
    ) -> None:
        self.tp_size = int(tp_size)
        self.dp_rank = int(dp_rank)
        self.pp_rank = int(pp_rank)
        if local_device is not None:
            self.local_device = torch.device(local_device)
        elif torch.cuda.is_available():
            self.local_device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.local_device = torch.device("cpu")

        self.sock_paths: Dict[int, str] = (
            dict(sock_paths)
            if sock_paths is not None
            else {
                r: tp_vit_dp_sock_path(
                    base_sock_path, r, dp_rank=self.dp_rank, pp_rank=self.pp_rank
                )
                for r in range(1, self.tp_size)
            }
        )
        self._rank_locks: Dict[int, threading.Lock] = {
            r: threading.Lock() for r in range(1, self.tp_size)
        }
        self._inflight_lock = threading.Lock()
        self._inflight_counts: Dict[int, int] = {r: 0 for r in range(1, self.tp_size)}
        self._rr_cursor = 0
        self._socks: Dict[int, Optional[socket.socket]] = {
            r: None for r in range(1, self.tp_size)
        }
        self._peer_ipc_bufs: Dict[int, Optional[torch.Tensor]] = {
            r: None for r in range(1, self.tp_size)
        }
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, self.tp_size - 1),
            thread_name_prefix="tp-vit-dp-coord",
        )
        self._close_lock = threading.Lock()
        self._closed = False

    def assign_shards(
        self,
        items: Sequence[Any],
        *,
        balance_busy: bool = False,
    ) -> Dict[int, List[Tuple[int, Any]]]:
        """Partition items across TP ranks.

        When len(items) < tp_size and workers are idle, assign starting at rank 1
        ((idx + 1) % tp_size) so Rank 0 performs zero ViT forwards and remains
        free for prompt orchestration. When balance_busy=True and any worker
        rank is already occupied, prefer idle workers then Rank 0 before queuing
        behind busy workers.
        """
        if not items:
            return {}
        if self.tp_size <= 1:
            return {0: list(enumerate(items))}
        shards: Dict[int, List[Tuple[int, Any]]] = {}
        if balance_busy:
            with self._inflight_lock:
                worker_load = {
                    r: max(
                        self._inflight_counts.get(r, 0),
                        1 if self._rank_locks[r].locked() else 0,
                    )
                    for r in range(1, self.tp_size)
                }
                busy_workers = any(v > 0 for v in worker_load.values())
                cursor = self._rr_cursor
                if busy_workers and self.tp_size > 1:
                    self._rr_cursor = (cursor + 1) % max(1, self.tp_size - 1)
            if busy_workers:
                worker_ranks = list(range(1, self.tp_size))
                rotated = worker_ranks[cursor:] + worker_ranks[:cursor]
                idle_workers = [r for r in rotated if worker_load[r] == 0]
                sorted_busy = sorted(
                    [r for r in rotated if worker_load[r] > 0],
                    key=lambda r: worker_load[r],
                )
                rank_order = idle_workers + [0] + sorted_busy
                for idx, item in enumerate(items):
                    rank = rank_order[idx % len(rank_order)]
                    shards.setdefault(rank, []).append((idx, item))
                return shards

        use_offset = len(items) < self.tp_size
        for idx, item in enumerate(items):
            rank = (idx + 1) % self.tp_size if use_offset else (idx % self.tp_size)
            shards.setdefault(rank, []).append((idx, item))
        return shards

    def _make_inflight_releaser(self, rank: int) -> Callable[[], None]:
        released = False
        release_lock = threading.Lock()

        def _release() -> None:
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            with self._inflight_lock:
                self._inflight_counts[rank] = max(0, self._inflight_counts[rank] - 1)

        return _release

    def submit_remote(
        self,
        remote_shards: Dict[int, List[Tuple[int, Any]]],
        deadline: Optional[float] = None,
    ) -> Dict[int, concurrent.futures.Future]:
        """Dispatch worker RPCs asynchronously; Rank 0 keeps its own shard local."""
        with self._close_lock:
            if self._closed:
                raise RuntimeError("TpVitCoordinator is closed")
        futures: Dict[int, concurrent.futures.Future] = {}
        for rank, shard in remote_shards.items():
            if rank == 0 or not shard:
                continue
            if rank not in self._rank_locks:
                raise ValueError(
                    f"Invalid worker tp_rank={rank} for tp_size={self.tp_size}"
                )
            specs: List[Tuple[int, Dict[str, Any]]] = []
            item_deadlines: List[float] = []
            now = time.monotonic()
            for orig_idx, wi in shard:
                timeout_s = float(wi.remaining_timeout_s())
                item_deadlines.append(now + timeout_s)
                specs.append(
                    (
                        orig_idx,
                        _serialize_mm_input(wi.mm_inputs[0], timeout_s=timeout_s),
                    )
                )
            compute_hashes = any(
                not getattr(wi, "defer_feature_hashes", False) for _, wi in shard
            )
            max_item_deadline = max(item_deadlines)
            eff_deadline = (
                min(deadline, max_item_deadline)
                if deadline is not None
                else max_item_deadline
            )
            with self._inflight_lock:
                self._inflight_counts[rank] += 1
            release_inflight = self._make_inflight_releaser(rank)
            try:
                fut = self._executor.submit(
                    self._run_rank_rpc,
                    rank,
                    specs,
                    compute_hashes,
                    eff_deadline,
                    release_inflight,
                )
            except Exception:
                release_inflight()
                raise

            fut.add_done_callback(lambda _fut, rel=release_inflight: rel())
            futures[rank] = fut
        return futures

    def _close_rank_sock_locked(self, rank: int) -> None:
        sock = self._socks.get(rank)
        self._socks[rank] = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def _connect_and_handshake_locked(
        self, rank: int, timeout_s: float
    ) -> socket.socket:
        sock_path = self.sock_paths[rank]
        deadline = time.monotonic() + min(timeout_s, _CONNECT_RETRY_S)
        last_err: Optional[Exception] = None
        sock: Optional[socket.socket] = None
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                if isinstance(last_err, TimeoutError):
                    raise last_err
                raise TimeoutError(
                    f"Timed out connecting to TpVitWorker(tp_rank={rank}) at {sock_path}: {last_err}"
                )
            candidate = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                candidate.settimeout(rem)
                candidate.connect(sock_path)
                sock = candidate
                break
            except (FileNotFoundError, ConnectionRefusedError) as e:
                candidate.close()
                last_err = e
                time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
            except Exception:
                candidate.close()
                raise

        try:
            _send_frame(sock, {"op": "handshake", "tp_rank": 0})
            resp, _ = _recv_frame(sock)
            if not resp.get("ok", False):
                raise RuntimeError(
                    f"Handshake failed on TpVitWorker(tp_rank={rank}): {resp}"
                )
            self._peer_ipc_bufs[rank] = self._try_open_peer_ipc(rank, resp)
            self._socks[rank] = sock
            logging.info(
                "TpVitCoordinator: connected to tp_rank=%d (ipc=%s)",
                rank,
                self._peer_ipc_bufs[rank] is not None,
            )
            return sock
        except Exception:
            sock.close()
            raise

    def _try_open_peer_ipc(
        self, rank: int, handshake_resp: Dict[str, Any]
    ) -> Optional[torch.Tensor]:
        ipc_reduced = handshake_resp.get("ipc_reduced")
        if ipc_reduced is None or self.local_device.type != "cuda":
            return None
        if int(handshake_resp.get("pid", -1)) == os.getpid():
            return None
        peer_cuda_idx = handshake_resp.get("cuda_device_index")
        local_cuda_idx = self.local_device.index
        if (
            peer_cuda_idx is None
            or local_cuda_idx is None
            or not torch.cuda.is_available()
        ):
            return None
        try:
            can_p2p = (
                local_cuda_idx == peer_cuda_idx
                or torch.cuda.can_device_access_peer(local_cuda_idx, peer_cuda_idx)
            )
            if not can_p2p:
                logging.info(
                    "TpVitCoordinator: CUDA P2P unavailable (%d -> %d); using socket fallback",
                    peer_cuda_idx,
                    local_cuda_idx,
                )
                return None
            rebuild_fn, rebuild_args = ipc_reduced
            with cuda_graph_gate.operation():
                peer_buf = rebuild_fn(*rebuild_args)
            if (
                not isinstance(peer_buf, torch.Tensor)
                or peer_buf.device.type != "cuda"
                or int(peer_buf.numel()) != int(handshake_resp.get("staging_bytes", -1))
            ):
                raise RuntimeError("Rebuilt peer CUDA IPC buffer failed validation")
            return peer_buf
        except Exception as e:
            logging.warning(
                "TpVitCoordinator: CUDA IPC open failed for tp_rank=%d (%s); using socket fallback",
                rank,
                e,
            )
            return None

    def _run_rank_rpc(
        self,
        rank: int,
        specs: List[Tuple[int, Dict[str, Any]]],
        compute_hashes: bool,
        deadline: float,
        release_inflight: Optional[Callable[[], None]] = None,
    ) -> List[Tuple[int, Any, Optional[List[torch.Tensor]]]]:
        if self.local_device.type == "cuda" and self.local_device.index is not None:
            torch.cuda.set_device(self.local_device.index)

        lock = self._rank_locks[rank]
        rem_lock = deadline - time.monotonic()
        if rem_lock <= 0:
            if release_inflight is not None:
                release_inflight()
            raise TimeoutError(f"TP-ViT-DP deadline exceeded before rank={rank} RPC")
        if not lock.acquire(timeout=rem_lock):
            if release_inflight is not None:
                release_inflight()
            raise TimeoutError(
                f"Timed out waiting for TP-ViT-DP worker rank={rank} lock"
            )
        submitted_async_ipc = False
        body_failed = False
        try:
            if self._closed:
                raise RuntimeError("TpVitCoordinator is closed")
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"TP-ViT-DP deadline exceeded for rank={rank}")
            sock = self._socks.get(rank)
            if sock is None:
                sock = self._connect_and_handshake_locked(rank, rem)

            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"TP-ViT-DP deadline exceeded for rank={rank}")

            peer_buf = self._peer_ipc_bufs.get(rank)
            req = {
                "op": "embed",
                "items": [
                    {
                        **spec,
                        "timeout_s": max(0.001, min(float(spec["timeout_s"]), rem)),
                    }
                    for _, spec in specs
                ],
                "compute_hashes": compute_hashes,
                "use_ipc": peer_buf is not None,
            }
            try:
                sock.settimeout(rem)
                _send_frame(sock, req)
                resp, blobs = _recv_frame(sock)
            except Exception:
                # Stream framing may be desynchronized after timeout or peer reset.
                self._close_rank_sock_locked(rank)
                raise

            if not resp.get("ok", False):
                err_type = resp.get("error_type", "RuntimeError")
                err_msg = resp.get("error_msg", "remote ViT failure")
                if err_type == "TimeoutError":
                    raise TimeoutError(f"[tp_rank={rank}] {err_msg}")
                if err_type == "FtRuntimeException":
                    exc_type_name = resp.get("exception_type_name")
                    exc_type = (
                        getattr(
                            ExceptionType, exc_type_name, ExceptionType.MM_PROCESS_ERROR
                        )
                        if exc_type_name
                        else ExceptionType.MM_PROCESS_ERROR
                    )
                    raise FtRuntimeException(exc_type, f"[tp_rank={rank}] {err_msg}")
                raise RuntimeError(f"[tp_rank={rank}] {err_type}: {err_msg}")

            packed_items = resp.get("items") or []
            if len(packed_items) != len(specs):
                raise RuntimeError(
                    f"TpVitWorker(tp_rank={rank}) output count mismatch: "
                    f"expected {len(specs)}, got {len(packed_items)}"
                )

            outputs: List[Tuple[int, Any, Optional[List[torch.Tensor]]]] = []
            for (orig_idx, _), packed in zip(specs, packed_items):
                item_res, used_ipc_res = _unpack_result_tree(
                    packed["result"],
                    peer_buf,
                    blobs,
                    self.local_device,
                    non_blocking=True,
                )
                if used_ipc_res:
                    submitted_async_ipc = True
                item_hashes, used_ipc_hashes = _unpack_result_tree(
                    packed.get("feature_hashes"),
                    peer_buf,
                    blobs,
                    torch.device("cpu"),
                    non_blocking=True,
                )
                if used_ipc_hashes:
                    submitted_async_ipc = True
                outputs.append((orig_idx, item_res, item_hashes))

            return outputs
        except BaseException:
            body_failed = True
            raise
        finally:
            sync_exc: Optional[BaseException] = None
            # Synchronize Rank 0's P2P D2D copy stream BEFORE releasing _rank_locks[rank]
            # (even on exception unwind) so no subsequent request overwrites Rank r's
            # staging_buf while an async P2P copy is still in flight.
            if submitted_async_ipc and self.local_device.type == "cuda":
                try:
                    with cuda_graph_gate.operation():
                        torch.cuda.current_stream(self.local_device).synchronize()
                except BaseException as exc:
                    sync_exc = exc
                    if body_failed:
                        logging.warning(
                            "TP-ViT-DP stream synchronize failed during exception unwind (rank=%d): %s",
                            rank,
                            exc,
                        )
            if release_inflight is not None:
                release_inflight()
            lock.release()
            if not body_failed and sync_exc is not None:
                raise sync_exc

    def collect_remote(
        self,
        futures: Dict[int, concurrent.futures.Future],
        deadline: Optional[float] = None,
    ) -> Dict[int, Tuple[Any, Optional[List[torch.Tensor]]]]:
        """Await all worker futures respecting deadline and fail fast on error."""
        if not futures:
            return {}
        pending: Set[concurrent.futures.Future] = set(futures.values())
        results: Dict[int, Tuple[Any, Optional[List[torch.Tensor]]]] = {}
        try:
            while pending:
                timeout_s: Optional[float] = None
                if deadline is not None:
                    timeout_s = deadline - time.monotonic()
                    if timeout_s <= 0:
                        raise TimeoutError("TP-ViT-DP collect_remote deadline exceeded")
                done, pending = concurrent.futures.wait(
                    pending,
                    timeout=timeout_s,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                if not done:
                    raise TimeoutError("TP-ViT-DP collect_remote timed out")
                for fut in done:
                    for orig_idx, item_res, item_hashes in fut.result():
                        results[orig_idx] = (item_res, item_hashes)
            return results
        except Exception:
            self.cancel_futures(futures)
            raise

    @staticmethod
    def cancel_futures(futures: Dict[int, concurrent.futures.Future]) -> None:
        for fut in futures.values():
            try:
                fut.cancel()
            except Exception:
                pass

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)
        for rank in list(self._socks):
            self._close_rank_sock_locked(rank)
        self._peer_ipc_bufs.clear()
