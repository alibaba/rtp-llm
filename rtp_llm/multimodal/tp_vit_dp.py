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
import tempfile
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.models_py.utils.arch import is_sm90
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import MultiModalEmbeddingInterface
from rtp_llm.multimodal.multimodal_util import url_data_cache_
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

if TYPE_CHECKING:
    from rtp_llm.config.engine_config import EngineConfig
    from rtp_llm.config.model_config import ModelConfig

_UDS_SUN_PATH_LIMIT, _FRAME_HDR, _MAX_META_BYTES = 108, struct.Struct("!I"), 64 * 1024 * 1024
_CHUNK_BYTES, _ALIGN_BYTES, _IDLE_POLL_S, _BODY_RECV_TIMEOUT_S, _CONNECT_RETRY_S = 4 * 1024 * 1024, 16, 0.5, 30.0, 5.0
_DEFAULT_TP_VIT_DP_MODEL_TYPES = frozenset({"qwen35_moe", "qwen35_dense"})


def tp_vit_dp_enabled(model_type: Optional[str] = None, vit_config: Optional[VitConfig] = None) -> bool:
    if vit_config is not None and vit_config.enable_vit_tp_dp is not None:
        return bool(vit_config.enable_vit_tp_dp)
    return is_sm90() if model_type in _DEFAULT_TP_VIT_DP_MODEL_TYPES else False


@dataclass(frozen=True)
class TpVitDpConfig:
    enabled: bool = False
    staging_mb: int = 128
    warmup: bool = True
    preprocess_workers: int = 4

    @classmethod
    def from_env(cls, vit_config: Optional[VitConfig] = None, model_type: Optional[str] = None) -> "TpVitDpConfig":
        pw = max(1, int(vit_config.mm_preprocess_max_workers or 4)) if vit_config is not None else 4
        return cls(enabled=tp_vit_dp_enabled(model_type, vit_config=vit_config), staging_mb=128, warmup=True, preprocess_workers=pw)


def tp_vit_dp_sock_path(base_sock_path: Optional[str], tp_rank: int, dp_rank: int = 0, pp_rank: int = 0) -> str:
    if base_sock_path:
        cand = os.path.join(base_sock_path, f"vit_dp_pp{pp_rank}_dp{dp_rank}_r{tp_rank}.sock") if os.path.isdir(base_sock_path) else f"{base_sock_path.rstrip('/')}_vit_dp_pp{pp_rank}_dp{dp_rank}_r{tp_rank}.sock"
        if len(os.fsencode(cand)) < _UDS_SUN_PATH_LIMIT:
            os.makedirs(os.path.dirname(cand) or ".", mode=0o700, exist_ok=True)
            return cand
    digest = hashlib.sha256(os.fsencode(f"{base_sock_path or f'ppid{os.getppid()}'}:pp{pp_rank}:dp{dp_rank}")).hexdigest()[:20]
    sock_dir = os.path.join(tempfile.gettempdir(), f"rtp_llm_{os.getuid()}")
    os.makedirs(sock_dir, mode=0o700, exist_ok=True)
    return os.path.join(sock_dir, f"vitdp_{digest}_r{tp_rank}.sock")


def is_single_node_tp(parallelism_config: Any) -> bool:
    tp_size, local_ws = int(parallelism_config.tp_size or 1), int(parallelism_config.local_world_size or 0)
    if tp_size <= 1 or (local_ws > 0 and int(parallelism_config.world_size or 1) <= 1):
        return True
    if local_ws <= 0:
        return False
    from rtp_llm.models_py.distributed.rank_layout import Group, RankLayout
    tp_ranks = RankLayout.from_parallelism_config(parallelism_config).group_of(Group.TP, parallelism_config.world_rank)
    return min(tp_ranks) // local_ws == max(tp_ranks) // local_ws


def _recv_into_exact(sock: socket.socket, mv: memoryview, nbytes: int) -> None:
    pos = 0
    while pos < nbytes:
        n = sock.recv_into(mv[pos : min(nbytes, pos + _CHUNK_BYTES)])
        if n == 0:
            raise EOFError("Peer closed UDS connection mid-frame")
        pos += n


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray(nbytes)
    _recv_into_exact(sock, memoryview(buf), nbytes)
    return bytes(buf)


def _recv_header_interruptible(sock: socket.socket, poll_timeout_s: float, stop_event: threading.Event) -> bytes:
    buf = bytearray()
    while len(buf) < _FRAME_HDR.size:
        if stop_event.is_set():
            raise EOFError("Worker stopped")
        sock.settimeout(poll_timeout_s)
        try:
            chunk = sock.recv(_FRAME_HDR.size - len(buf))
        except socket.timeout:
            if not buf:
                continue
            raise
        if not chunk:
            raise EOFError("Peer closed UDS connection")
        buf.extend(chunk)
    return bytes(buf)


def _send_frame(sock: socket.socket, meta: Dict[str, Any], blobs: Sequence[torch.Tensor] = ()) -> None:
    hdr = pickle.dumps({"meta": meta, "blob_sizes": [int(b.numel()) for b in blobs]}, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(_FRAME_HDR.pack(len(hdr)) + hdr)
    for blob in blobs:
        total, mv, pos = int(blob.numel()), memoryview(blob.numpy()), 0
        while pos < total:
            end = min(total, pos + _CHUNK_BYTES)
            sock.sendall(mv[pos:end])
            pos = end


def _dget(mapping: Any, key: Any, default: Any = None) -> Any:
    return mapping[key] if key in mapping else default


def _recv_frame(sock: socket.socket, *, poll_timeout_s: Optional[float] = None, stop_event: Optional[threading.Event] = None) -> Tuple[Dict[str, Any], List[torch.Tensor]]:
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
    for sz in _dget(payload, "blob_sizes", ()):
        buf = torch.empty((sz,), dtype=torch.uint8)
        if sz > 0:
            _recv_into_exact(sock, memoryview(buf.numpy()), sz)
        blobs.append(buf)
    return payload["meta"], blobs


def _pack_result_tree(value: Any, staging_buf: Optional[torch.Tensor], offset: int, blobs: List[torch.Tensor], use_ipc: bool) -> Tuple[Any, int]:
    if torch.Tensor in type(value).__mro__:
        nbytes, shape, dtype, dev_type = int(value.numel()) * int(value.element_size()), tuple(int(d) for d in value.shape), value.dtype, value.device.type
        if nbytes == 0:
            return {"__tp_vit_tensor__": True, "mode": "empty", "shape": shape, "dtype": dtype, "device": dev_type}, offset
        if dev_type == "cuda" and use_ipc and staging_buf is not None:
            aligned = (offset + _ALIGN_BYTES - 1) // _ALIGN_BYTES * _ALIGN_BYTES
            if aligned + nbytes <= int(staging_buf.numel()):
                staging_buf[aligned : aligned + nbytes].copy_(value.detach().contiguous().reshape(-1).view(torch.uint8))
                return {"__tp_vit_tensor__": True, "mode": "ipc", "offset": aligned, "nbytes": nbytes, "shape": shape, "dtype": dtype, "device": "cuda"}, aligned + nbytes
        t_cpu = value.detach() if dev_type == "cpu" else value.detach().cpu()
        blobs.append(t_cpu.contiguous().reshape(-1).view(torch.uint8))
        return {"__tp_vit_tensor__": True, "mode": "blob", "blob_idx": len(blobs) - 1, "nbytes": nbytes, "shape": shape, "dtype": dtype, "device": dev_type}, offset
    if type(value) in (tuple, list):
        out = []
        for item in value:
            p, offset = _pack_result_tree(item, staging_buf, offset, blobs, use_ipc)
            out.append(p)
        return (tuple(out) if type(value) is tuple else out), offset
    if type(value) is dict:
        out_d = {}
        for k, v in value.items():
            out_d[k], offset = _pack_result_tree(v, staging_buf, offset, blobs, use_ipc)
        return out_d, offset
    return value, offset


def _unpack_result_tree(value: Any, peer_ipc_buf: Optional[torch.Tensor], blobs: Sequence[torch.Tensor], local_device: torch.device, non_blocking: bool = False) -> Tuple[Any, bool]:
    if type(value) is dict and _dget(value, "__tp_vit_tensor__"):
        mode, shape, dtype = value["mode"], value["shape"], value["dtype"]
        dst_dev = local_device if (value["device"] == "cuda" and local_device.type == "cuda") else torch.device("cpu")
        if mode == "empty":
            return torch.empty(shape, dtype=dtype, device=dst_dev), False
        if mode == "ipc":
            if peer_ipc_buf is None:
                raise RuntimeError("Received IPC tensor without an open peer IPC buffer")
            src = peer_ipc_buf[int(value["offset"]) : int(value["offset"]) + int(value["nbytes"])].view(dtype).reshape(shape)
            with cuda_graph_gate.operation():
                return src.to(device=dst_dev, non_blocking=non_blocking), True
        if mode == "blob":
            cpu_t = blobs[int(value["blob_idx"])].view(dtype).reshape(shape)
            if dst_dev.type == "cuda":
                with cuda_graph_gate.operation():
                    return cpu_t.to(device=dst_dev, non_blocking=non_blocking), bool(non_blocking)
            return cpu_t, False
        raise ValueError(f"Unknown TP-ViT-DP tensor mode: {mode!r}")
    if type(value) in (tuple, list):
        used_ipc, items = False, []
        for item in value:
            u, ui = _unpack_result_tree(item, peer_ipc_buf, blobs, local_device, non_blocking=non_blocking)
            used_ipc |= ui
            items.append(u)
        return (tuple(items) if type(value) is tuple else items), used_ipc
    if type(value) is dict:
        used_ipc, out = False, {}
        for k, v in value.items():
            out[k], ui = _unpack_result_tree(v, peer_ipc_buf, blobs, local_device, non_blocking=non_blocking)
            used_ipc |= ui
        return out, used_ipc
    return value, False


def _serialize_mm_input(mm_input: MultimodalInput, timeout_s: float) -> Dict[str, Any]:
    c = mm_input.mm_preprocess_config
    cfg_t = (int(c.width), int(c.height), int(c.min_pixels), int(c.max_pixels), int(c.fps), int(c.min_frames), int(c.max_frames), list(c.crop_positions or []), int(c.mm_timeout_ms), int(c.max_long_side_pixel))
    return {"url": mm_input.url, "mm_type": int(mm_input.mm_type), "mm_preprocess_config": cfg_t, "timeout_s": float(timeout_s)}


def _make_dummy_warmup_url(width: int = 256, height: int = 256) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(128, 128, 128)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _safe_close(obj: Any) -> None:
    try:
        obj.close()
    except Exception:
        pass


class TpVitWorker:
    def __init__(
        self, model_config: Optional["ModelConfig"], engine_config: Optional["EngineConfig"], vit_config: VitConfig,
        tp_rank: int, local_rank: Optional[int] = None, sock_path: Optional[str] = None, base_sock_path: Optional[str] = None,
        dp_rank: int = 0, pp_rank: int = 0, mm_part: Optional[MultiModalEmbeddingInterface] = None,
        dp_config: Optional[TpVitDpConfig] = None, device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if tp_rank <= 0:
            raise ValueError(f"TpVitWorker requires tp_rank > 0, got {tp_rank}")
        self.tp_rank, self.dp_rank, self.pp_rank, self.vit_config = int(tp_rank), int(dp_rank), int(pp_rank), vit_config
        self.dp_config = dp_config or TpVitDpConfig.from_env(vit_config, model_type=model_config.model_type if model_config is not None else None)
        self.sock_path = sock_path or tp_vit_dp_sock_path(base_sock_path, self.tp_rank, dp_rank=self.dp_rank, pp_rank=self.pp_rank)
        self.device = torch.device(device) if device is not None else (torch.device(f"cuda:{int(local_rank)}") if (local_rank is not None and int(local_rank) >= 0 and torch.cuda.is_available()) else torch.device("cpu"))
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)
        self._mm_mixin = None
        if mm_part is not None:
            self.mm_part = mm_part
        else:
            if model_config is None or engine_config is None:
                raise ValueError("model_config and engine_config are required when mm_part is None")
            from rtp_llm.multimodal.multimodal_mixin_factory import MultimodalMixinFactory
            self._mm_mixin = MultimodalMixinFactory._create_multimodal_mixin(model_config=model_config, engine_config=engine_config, vit_config=vit_config, device=str(self.device))
            self.mm_part = self._mm_mixin.mm_part
        url_data_cache_.resize_cache(vit_config.url_cache_item_num)
        from rtp_llm.multimodal.mm_process_engine import ThreadedPreprocessExecutor
        self._preprocess_executor = ThreadedPreprocessExecutor(vit_config, self.mm_part.get_preprocess_params(), self.mm_part.preprocess_input)
        if self.dp_config.preprocess_workers != max(1, int(vit_config.mm_preprocess_max_workers)):
            self._preprocess_executor.pool.shutdown(wait=False)
            self._preprocess_executor.pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.dp_config.preprocess_workers, thread_name_prefix=f"mm-tp{self.tp_rank}-preprocess")
        self._staging_buf, self._vit_stream = None, None
        staging_bytes = int(self.dp_config.staging_mb) * 1024 * 1024
        if self.device.type == "cuda":
            with cuda_graph_gate.operation():
                self._vit_stream = torch.cuda.Stream(device=self.device)
                if staging_bytes > 0:
                    self._staging_buf = torch.empty((staging_bytes,), dtype=torch.uint8, device=self.device)
                    torch.cuda.current_stream(self.device).synchronize()
        self._gpu_lock, self._stop_event, self._clients_lock = threading.Lock(), threading.Event(), threading.Lock()
        self._listen_sock, self._server_thread, self._active_conns, self._client_threads, self._started = None, None, set(), set(), False

    def start(self) -> str:
        if self._started:
            return self.sock_path
        os.makedirs(os.path.dirname(self.sock_path) or ".", mode=0o700, exist_ok=True)
        try:
            os.unlink(self.sock_path)
        except FileNotFoundError:
            pass
        ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            ls.bind(self.sock_path)
            ls.listen(16)
            ls.settimeout(_IDLE_POLL_S)
        except Exception:
            ls.close()
            raise
        self._stop_event.clear()
        self._listen_sock, self._started = ls, True
        self._server_thread = threading.Thread(target=self._accept_loop, daemon=True, name=f"tp-vit-worker-r{self.tp_rank}")
        self._server_thread.start()
        return self.sock_path

    def warmup(self, force: bool = False) -> None:
        if self.device.type != "cuda" and not force:
            return
        try:
            if self.device.type == "cuda" and self.device.index is not None:
                torch.cuda.set_device(self.device.index)
            pre = self.mm_part.preprocess_input([MultimodalInput(_make_dummy_warmup_url(), MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig())], self.vit_config, **self.mm_part.get_preprocess_params())
            sctx = torch.cuda.stream(self._vit_stream) if self._vit_stream is not None else nullcontext()
            with self._gpu_lock, cuda_graph_gate.operation(), torch.inference_mode(), sctx:
                outs = self.mm_part.batched_embedding([pre], [MMUrlType.IMAGE])
                if self._vit_stream is not None:
                    self._vit_stream.synchronize()
            del outs, pre
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            logging.warning("TpVitWorker(tp_rank=%d) warmup failed (non-fatal): %s", self.tp_rank, e, exc_info=True)

    def _accept_loop(self) -> None:
        ls = self._listen_sock
        while ls is not None and not self._stop_event.is_set():
            try:
                conn, _ = ls.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._clients_lock:
                if self._stop_event.is_set():
                    conn.close()
                    break
                self._active_conns.add(conn)
                t = threading.Thread(target=self._serve_client, args=(conn,), daemon=True, name=f"tp-vit-client-r{self.tp_rank}")
                self._client_threads.add(t)
                t.start()

    def _serve_client(self, conn: socket.socket) -> None:
        try:
            if self.device.type == "cuda" and self.device.index is not None:
                torch.cuda.set_device(self.device.index)
            while not self._stop_event.is_set():
                try:
                    req, _ = _recv_frame(conn, poll_timeout_s=_IDLE_POLL_S, stop_event=self._stop_event)
                except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
                    break
                op = _dget(req, "op")
                meta, blobs = self._handle_handshake() if op == "handshake" else (self._handle_embed_request(req) if op == "embed" else ({"ok": False, "error_type": "ValueError", "error_msg": f"Unknown TP-ViT-DP op: {op!r}"}, []))
                _send_frame(conn, meta, blobs)
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
            pass
        except Exception:
            if not self._stop_event.is_set():
                logging.exception("TpVitWorker(tp_rank=%d) client error", self.tp_rank)
        finally:
            with self._clients_lock:
                self._active_conns.discard(conn)
                self._client_threads.discard(threading.current_thread())
            _safe_close(conn)

    def _handle_handshake(self) -> Tuple[Dict[str, Any], List[torch.Tensor]]:
        ipc_red = None
        if self._staging_buf is not None:
            try:
                from torch.multiprocessing.reductions import reduce_tensor
                with cuda_graph_gate.operation():
                    if self.device.type == "cuda":
                        torch.cuda.current_stream(self.device).synchronize()
                    ipc_red = reduce_tensor(self._staging_buf)
            except Exception as e:
                logging.warning("TpVitWorker(tp_rank=%d) reduce_tensor failed (%s); using socket fallback", self.tp_rank, e)
        return {"ok": True, "tp_rank": self.tp_rank, "pid": os.getpid(), "cuda_device_index": self.device.index if self.device.type == "cuda" else None, "staging_bytes": int(self._staging_buf.numel()) if self._staging_buf is not None else 0, "ipc_reduced": ipc_red}, []

    def _handle_embed_request(self, req: Dict[str, Any]) -> Tuple[Dict[str, Any], List[torch.Tensor]]:
        from rtp_llm.multimodal.mm_process_engine import MMWorkItem, _feature_hashes_from_result, _validate_embedding_result
        items_spec = _dget(req, "items") or []
        if not items_spec:
            return {"ok": True, "items": []}, []
        compute_hashes, use_ipc = bool(_dget(req, "compute_hashes", True)), bool(_dget(req, "use_ipc", False)) and self._staging_buf is not None
        work_items: List[MMWorkItem] = []
        try:
            now = time.monotonic()
            for spec in items_spec:
                ts = max(0.0, float(spec["timeout_s"]))
                mm_in = MultimodalInput(spec["url"], MMUrlType(int(spec["mm_type"])), torch.empty(0), MMPreprocessConfig(*spec["mm_preprocess_config"]))
                work_items.append(MMWorkItem([mm_in], mm_timeout_ms=max(1, int(ts * 1000)), embedding_cache=None, deadline=now + ts))
            for fn in (self._preprocess_executor.submit, self._preprocess_executor.get_result):
                for wi in work_items:
                    wi.remaining_timeout_s()
                    fn(wi)
            blobs, packed_items = [], []
            sctx = torch.cuda.stream(self._vit_stream) if self._vit_stream is not None else nullcontext()
            with self._gpu_lock:
                if self.device.type == "cuda" and self.device.index is not None:
                    torch.cuda.set_device(self.device.index)
                with cuda_graph_gate.operation(), torch.inference_mode(), sctx:
                    batch_outs = self.mm_part.batched_embedding([wi.preprocess_result for wi in work_items], [wi.mm_type for wi in work_items])
                    if len(batch_outs) != len(work_items):
                        raise RuntimeError(f"batched_embedding returned {len(batch_outs)} outputs for {len(work_items)} items")
                    off, staged = 0, []
                    for out in batch_outs:
                        _validate_embedding_result(out)
                        pr, off = _pack_result_tree(out, self._staging_buf, off, blobs, use_ipc)
                        staged.append((out, pr))
                    for out, pr in staged:
                        ph, off = _pack_result_tree(_feature_hashes_from_result(out) if compute_hashes else None, self._staging_buf, off, blobs, use_ipc=False)
                        packed_items.append({"result": pr, "feature_hashes": ph})
                    if self._vit_stream is not None:
                        self._vit_stream.synchronize()
            return {"ok": True, "items": packed_items}, blobs
        except Exception as e:
            for wi in work_items:
                if wi.future is not None:
                    try:
                        wi.future.cancel()
                    except Exception:
                        pass
            logging.exception("TpVitWorker(tp_rank=%d) embed failed: %s", self.tp_rank, e)
            return {"ok": False, "error_type": type(e).__name__, "error_msg": str(e), "exception_type_name": e.exception_type.name if type(e) is FtRuntimeException else None}, []

    def stop(self) -> None:
        if not self._started and self._listen_sock is None:
            return
        self._stop_event.set()
        ls, self._listen_sock = self._listen_sock, None
        if ls is not None:
            _safe_close(ls)
        with self._clients_lock:
            conns, threads = list(self._active_conns), list(self._client_threads)
        for c in conns:
            _safe_close(c)
        if self._server_thread is not None:
            self._server_thread.join(timeout=5.0)
            self._server_thread = None
        for t in threads:
            t.join(timeout=2.0)
        self._preprocess_executor.shutdown()
        try:
            os.unlink(self.sock_path)
        except OSError:
            pass
        self._staging_buf, self._started = None, False


class TpVitCoordinator:
    def __init__(self, tp_size: int, base_sock_path: Optional[str] = None, dp_rank: int = 0, pp_rank: int = 0, local_device: Optional[Union[str, torch.device]] = None, sock_paths: Optional[Dict[int, str]] = None) -> None:
        self.tp_size, self.dp_rank, self.pp_rank = int(tp_size), int(dp_rank), int(pp_rank)
        self.local_device = torch.device(local_device) if local_device is not None else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
        self.sock_paths = dict(sock_paths) if sock_paths is not None else {r: tp_vit_dp_sock_path(base_sock_path, r, dp_rank=self.dp_rank, pp_rank=self.pp_rank) for r in range(1, self.tp_size)}
        self._rank_locks = {r: threading.Lock() for r in range(1, self.tp_size)}
        self._inflight_lock, self._rr_cursor, self._inflight_counts = threading.Lock(), 0, {r: 0 for r in range(1, self.tp_size)}
        self._socks: Dict[int, Optional[socket.socket]] = {r: None for r in range(1, self.tp_size)}
        self._peer_ipc_bufs: Dict[int, Optional[torch.Tensor]] = {r: None for r in range(1, self.tp_size)}
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, self.tp_size - 1), thread_name_prefix="tp-vit-dp-coord")
        self._close_lock, self._closed = threading.Lock(), False

    def assign_shards(self, items: Sequence[Any], *, balance_busy: bool = False) -> Dict[int, List[Tuple[int, Any]]]:
        if not items:
            return {}
        if self.tp_size <= 1:
            return {0: list(enumerate(items))}
        shards: Dict[int, List[Tuple[int, Any]]] = {}
        if balance_busy:
            with self._inflight_lock:
                load = {r: max(_dget(self._inflight_counts, r, 0), 1 if self._rank_locks[r].locked() else 0) for r in range(1, self.tp_size)}
                busy, cur = any(v > 0 for v in load.values()), self._rr_cursor
                if busy and self.tp_size > 1:
                    self._rr_cursor = (cur + 1) % max(1, self.tp_size - 1)
            if busy:
                rot = list(range(1, self.tp_size))[cur:] + list(range(1, self.tp_size))[:cur]
                order = [r for r in rot if load[r] == 0] + [0] + sorted([r for r in rot if load[r] > 0], key=lambda r: load[r])
                for i, item in enumerate(items):
                    shards.setdefault(order[i % len(order)], []).append((i, item))
                return shards
        use_off = len(items) < self.tp_size
        for i, item in enumerate(items):
            shards.setdefault((i + 1) % self.tp_size if use_off else (i % self.tp_size), []).append((i, item))
        return shards

    def _make_inflight_releaser(self, rank: int) -> Callable[[], None]:
        released, rlock = False, threading.Lock()

        def _release() -> None:
            nonlocal released
            with rlock:
                if released:
                    return
                released = True
            with self._inflight_lock:
                self._inflight_counts[rank] = max(0, self._inflight_counts[rank] - 1)

        return _release

    def submit_remote(self, remote_shards: Dict[int, List[Tuple[int, Any]]], deadline: Optional[float] = None) -> Dict[int, concurrent.futures.Future]:
        with self._close_lock:
            if self._closed:
                raise RuntimeError("TpVitCoordinator is closed")
        futs: Dict[int, concurrent.futures.Future] = {}
        for rank, shard in remote_shards.items():
            if rank == 0 or not shard:
                continue
            if rank not in self._rank_locks:
                raise ValueError(f"Invalid worker tp_rank={rank} for tp_size={self.tp_size}")
            now, specs, dls = time.monotonic(), [], []
            for oidx, wi in shard:
                ts = float(wi.remaining_timeout_s())
                dls.append(now + ts)
                specs.append((oidx, _serialize_mm_input(wi.mm_inputs[0], timeout_s=ts)))
            comp_h, eff_dl = any(not wi.defer_feature_hashes for _, wi in shard), (min(deadline, max(dls)) if deadline is not None else max(dls))
            with self._inflight_lock:
                self._inflight_counts[rank] += 1
            rel = self._make_inflight_releaser(rank)
            try:
                fut = self._executor.submit(self._run_rank_rpc, rank, specs, comp_h, eff_dl, rel)
            except Exception:
                rel()
                raise
            fut.add_done_callback(lambda _f, r=rel: r())
            futs[rank] = fut
        return futs

    def _close_rank_sock_locked(self, rank: int) -> None:
        s, self._socks[rank] = _dget(self._socks, rank), None
        if s is not None:
            _safe_close(s)

    def _connect_and_handshake_locked(self, rank: int, timeout_s: float) -> socket.socket:
        sp, dl, last_err = self.sock_paths[rank], time.monotonic() + min(timeout_s, _CONNECT_RETRY_S), None
        while True:
            rem = dl - time.monotonic()
            if rem <= 0:
                if type(last_err) is TimeoutError:
                    raise last_err
                raise TimeoutError(f"Timed out connecting to TpVitWorker(tp_rank={rank}) at {sp}: {last_err}")
            cand = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                cand.settimeout(rem)
                cand.connect(sp)
                sock = cand
                break
            except (FileNotFoundError, ConnectionRefusedError) as e:
                cand.close()
                last_err = e
                time.sleep(min(0.01, max(0.0, dl - time.monotonic())))
            except Exception:
                cand.close()
                raise
        try:
            _send_frame(sock, {"op": "handshake", "tp_rank": 0})
            resp, _ = _recv_frame(sock)
            if not _dget(resp, "ok", False):
                raise RuntimeError(f"Handshake failed on TpVitWorker(tp_rank={rank}): {resp}")
            self._peer_ipc_bufs[rank] = self._try_open_peer_ipc(rank, resp)
            self._socks[rank] = sock
            return sock
        except Exception:
            sock.close()
            raise

    def _try_open_peer_ipc(self, rank: int, resp: Dict[str, Any]) -> Optional[torch.Tensor]:
        ipc_red, p_idx, l_idx = _dget(resp, "ipc_reduced"), _dget(resp, "cuda_device_index"), self.local_device.index
        if ipc_red is None or self.local_device.type != "cuda" or int(_dget(resp, "pid", -1)) == os.getpid() or p_idx is None or l_idx is None or not torch.cuda.is_available():
            return None
        try:
            if not (l_idx == p_idx or torch.cuda.can_device_access_peer(l_idx, p_idx)):
                return None
            with cuda_graph_gate.operation():
                peer_buf = ipc_red[0](*ipc_red[1])
            if torch.Tensor not in type(peer_buf).__mro__ or peer_buf.device.type != "cuda" or int(peer_buf.numel()) != int(_dget(resp, "staging_bytes", -1)):
                raise RuntimeError("Rebuilt peer CUDA IPC buffer failed validation")
            return peer_buf
        except Exception as e:
            logging.warning("TpVitCoordinator: CUDA IPC open failed for tp_rank=%d (%s); using socket fallback", rank, e)
            return None

    def _run_rank_rpc(self, rank: int, specs: List[Tuple[int, Dict[str, Any]]], compute_hashes: bool, deadline: float, release_inflight: Optional[Callable[[], None]] = None) -> List[Tuple[int, Any, Optional[List[torch.Tensor]]]]:
        if self.local_device.type == "cuda" and self.local_device.index is not None:
            torch.cuda.set_device(self.local_device.index)
        lock, rem_lock = self._rank_locks[rank], deadline - time.monotonic()
        if rem_lock <= 0 or not lock.acquire(timeout=rem_lock):
            if release_inflight is not None:
                release_inflight()
            raise TimeoutError(f"TP-ViT-DP {'deadline exceeded before' if rem_lock <= 0 else 'timed out waiting for'} rank={rank}")
        sub_ipc, body_failed = False, False
        try:
            if self._closed:
                raise RuntimeError("TpVitCoordinator is closed")
            if (rem := deadline - time.monotonic()) <= 0:
                raise TimeoutError(f"TP-ViT-DP deadline exceeded for rank={rank}")
            sock = _dget(self._socks, rank) or self._connect_and_handshake_locked(rank, rem)
            if (rem := deadline - time.monotonic()) <= 0:
                raise TimeoutError(f"TP-ViT-DP deadline exceeded for rank={rank}")
            peer_buf = _dget(self._peer_ipc_bufs, rank)
            req = {"op": "embed", "items": [{**s, "timeout_s": max(0.001, min(float(s["timeout_s"]), rem))} for _, s in specs], "compute_hashes": compute_hashes, "use_ipc": peer_buf is not None}
            try:
                sock.settimeout(rem)
                _send_frame(sock, req)
                resp, blobs = _recv_frame(sock)
            except Exception:
                self._close_rank_sock_locked(rank)
                raise
            if not _dget(resp, "ok", False):
                et, em = _dget(resp, "error_type", "RuntimeError"), _dget(resp, "error_msg", "remote ViT failure")
                if et == "TimeoutError":
                    raise TimeoutError(f"[tp_rank={rank}] {em}")
                if et == "FtRuntimeException":
                    exn = _dget(resp, "exception_type_name")
                    raise FtRuntimeException(_dget(ExceptionType.__members__, exn, ExceptionType.MM_PROCESS_ERROR) if exn else ExceptionType.MM_PROCESS_ERROR, f"[tp_rank={rank}] {em}")
                raise RuntimeError(f"[tp_rank={rank}] {et}: {em}")
            packed_items = _dget(resp, "items") or []
            if len(packed_items) != len(specs):
                raise RuntimeError(f"TpVitWorker(tp_rank={rank}) output count mismatch: expected {len(specs)}, got {len(packed_items)}")
            outs = []
            for (oidx, _), packed in zip(specs, packed_items):
                ir, ui_r = _unpack_result_tree(packed["result"], peer_buf, blobs, self.local_device, non_blocking=True)
                sub_ipc |= ui_r
                ih, ui_h = _unpack_result_tree(_dget(packed, "feature_hashes"), peer_buf, blobs, torch.device("cpu"), non_blocking=True)
                sub_ipc |= ui_h
                outs.append((oidx, ir, ih))
            return outs
        except BaseException:
            body_failed = True
            raise
        finally:
            sync_exc: Optional[BaseException] = None
            if sub_ipc and self.local_device.type == "cuda":
                try:
                    with cuda_graph_gate.operation():
                        torch.cuda.current_stream(self.local_device).synchronize()
                except BaseException as exc:
                    sync_exc = exc
            if release_inflight is not None:
                release_inflight()
            lock.release()
            if not body_failed and sync_exc is not None:
                raise sync_exc

    def collect_remote(self, futures: Dict[int, concurrent.futures.Future], deadline: Optional[float] = None) -> Dict[int, Tuple[Any, Optional[List[torch.Tensor]]]]:
        if not futures:
            return {}
        pending, results = set(futures.values()), {}
        try:
            while pending:
                ts = (deadline - time.monotonic()) if deadline is not None else None
                if ts is not None and ts <= 0:
                    raise TimeoutError("TP-ViT-DP collect_remote deadline exceeded")
                done, pending = concurrent.futures.wait(pending, timeout=ts, return_when=concurrent.futures.FIRST_COMPLETED)
                if not done:
                    raise TimeoutError("TP-ViT-DP collect_remote timed out")
                for fut in done:
                    for oidx, ir, ih in fut.result():
                        results[oidx] = (ir, ih)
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
