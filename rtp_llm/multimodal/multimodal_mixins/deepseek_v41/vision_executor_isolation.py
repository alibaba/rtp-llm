"""Bounded ViT executor process with separate prepare/execute IPC channels.

The scheduler's one-batch lookahead stages CPU RGB in the child before GPU
execution. Parent-owned shared memory survives until the prepared batch closes;
child crashes and cancellations cannot leave child-owned segments behind.
"""

from __future__ import annotations

import atexit
import logging
import math
import os
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import shared_memory
from typing import Any

import numpy as np


def _pin_child_threads():
    cpuset = os.environ.get("V41_VISION_EXECUTOR_CPUSET", "").strip()
    if not cpuset:
        return
    try:
        cores = set()
        for item in cpuset.split(","):
            bounds = item.strip().split("-")
            start, end = int(bounds[0]), int(bounds[-1])
            if len(bounds) > 2 or start < 0 or end < start:
                raise ValueError(f"invalid CPU range {item}")
            cores.update(range(start, end + 1))
        for tid in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(tid), cores)
            except ProcessLookupError:
                pass
    except (OSError, ValueError) as exc:
        logging.warning("Could not set ViT child affinity to %s: %s", cpuset, exc)


class _RegisteredRGBInputs:
    """Child-side mappings of the two parent-owned slots, used on the prepare thread."""

    def __init__(self, torch, device):
        self.torch = torch
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.maps = OrderedDict()
        try:
            self.flat = int(os.environ.get("V41_VISION_ZC_FLAT", "0") or 0) > 0
        except ValueError:
            self.flat = False

    def _close_map(self, mapping):
        shm, addr, registered = mapping
        if registered:
            rc = self.torch.cuda.cudart().cudaHostUnregister(addr)
            if int(rc) != 0:
                raise RuntimeError(f"could not unregister ViT input mapping: {rc}")
        shm.close()

    def close(self):
        while self.maps:
            self._close_map(self.maps.popitem()[1])

    def _lookup(self, name):
        if name in self.maps:
            self.maps.move_to_end(name)
            return self.maps[name]
        if len(self.maps) == 2:
            self._close_map(self.maps.popitem(last=False)[1])
        shm = shared_memory.SharedMemory(name=name)
        addr = np.frombuffer(shm.buf, dtype=np.uint8).ctypes.data
        try:
            rc = self.torch.cuda.cudart().cudaHostRegister(addr, shm.size, 0)
            registered = int(rc) == 0
            if not registered:
                logging.warning("ViT input pinning unavailable: %s", rc)
        except (AttributeError, OSError, RuntimeError) as exc:
            logging.warning("ViT input pinning unavailable: %s", exc)
            registered = False
        self.maps[name] = (shm, addr, registered)
        return self.maps[name]

    def upload(self, name, layout):
        torch = self.torch
        shm, _, registered = self._lookup(name)
        # _pack_inputs writes an RGB-only batch contiguously without padding.
        nbytes = sum(math.prod(shape) for _, _, shape, _ in layout)
        host = torch.frombuffer(shm.buf, dtype=torch.uint8, count=nbytes)
        with torch.cuda.stream(self.stream):
            try:
                source = (
                    host.to(self.device, non_blocking=registered) if self.flat else host
                )
                images = []
                for _, offset, shape, _ in layout:
                    rgb = source.narrow(0, offset, math.prod(shape)).view(shape)
                    if not self.flat:
                        rgb = rgb.to(self.device, non_blocking=registered)
                    images.append(rgb)
            finally:
                # Other model streams can consume the result immediately. Even
                # on cancellation or error no DMA can outlive this mapping.
                self.stream.synchronize()
        return images


def _pack_inputs(groups):
    """Build views into the CPU inputs and a compact per-image layout."""
    import torch

    chunks, layout = [], []
    offset = 0
    for group in groups:
        for tensor, target in group:
            if tensor.device.type != "cpu":
                raise ValueError("executor inputs must be on CPU")
            if tensor.dtype == torch.bfloat16 and tensor.ndim == 2:
                kind = "patch"
                if offset % 2:
                    chunks.append(memoryview(b"\0"))
                    offset += 1
            elif (
                tensor.dtype == torch.uint8
                and tensor.ndim == 3
                and tensor.shape[2] == 3
            ):
                kind = "rgb"
            else:
                raise ValueError("executor requires CPU uint8 RGB or bf16 patch rows")
            data = tensor.contiguous().view(torch.uint8).numpy()
            chunk = memoryview(data).cast("B")
            layout.append((kind, offset, tuple(tensor.shape), tuple(target)))
            chunks.append(chunk)
            offset += len(chunk)
    return chunks, layout, offset


def _write_inputs(shm, chunks, mode):
    """Write resident shm outside the GIL, including short and oversized iovecs."""
    from collections import deque

    fd = getattr(shm, "_fd", -1)
    pending = deque(chunk for chunk in chunks if len(chunk))
    offset = 0
    if fd < 0 or not hasattr(os, "pwrite"):
        for chunk in pending:
            shm.buf[offset : offset + len(chunk)] = chunk
            offset += len(chunk)
        return
    vectored = mode == "pwritev" and hasattr(os, "pwritev")
    if vectored:
        from itertools import islice

        limit = max(1, os.sysconf("SC_IOV_MAX"))
    while pending:
        if vectored:
            written = os.pwritev(fd, list(islice(pending, limit)), offset)
        else:
            written = os.pwrite(fd, pending[0], offset)
        if written <= 0:
            raise OSError("shm write made no progress")
        offset += written
        while pending and written >= len(pending[0]):
            written -= len(pending.popleft())
        if written:
            pending[0] = pending[0][written:]


def _copy_cuda_spans(tensors, flat, micro):
    import torch

    if micro and len(tensors) > 1:
        try:
            parts = flat.split([t.numel() for t in tensors])
            torch._foreach_copy_(parts, tensors)
            return
        except (AttributeError, NotImplementedError, RuntimeError, TypeError):
            pass
    torch.cat(tensors, out=flat)


def _export_cuda_buffer(nbytes, device):
    import torch
    from torch.multiprocessing.reductions import reduce_tensor

    from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

    # Legacy CUDA IPC handles can cross the container boundary without
    # pidfd_getfd permissions. Only the exported allocation needs this policy.
    config = os.environ.get(
        "PYTORCH_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    )
    legacy = (
        os.environ.get("V41_VISION_IPC_ALLOC", "legacy").strip().lower() == "legacy"
    )
    toggle = legacy and "expandable_segments:true" in config.replace(" ", "").lower()
    with torch.inference_mode(False), cuda_graph_gate.capture():
        set_allocator = getattr(
            torch._C,
            "_accelerator_setAllocatorSettings",
            torch.cuda.memory._set_allocator_settings,
        )
        if toggle:
            set_allocator(config + ",expandable_segments:False")
        try:
            buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
        finally:
            if toggle:
                set_allocator(config)
        _, share = reduce_tensor(buffer)
    return buffer, share


class _ChildModelConfig:
    def __init__(self, spec):
        self._params = spec["vision_params"]
        self.vision = dict(spec["processor"])
        self.text = {"hidden_size": spec["hidden_size"]}

    def vision_parameters(self):
        return dict(self._params)


def _child_main(control, execution, spec):
    os.environ["V41_VISION_EXECUTOR_ISOLATION"] = "0"
    _pin_child_threads()
    import torch

    from rtp_llm.models_py.modules.dsv41.vision_preprocess_tables import (
        prepare_resize_tables,
    )
    from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

    from . import deepseek_v41_vision as vision

    device = torch.device(spec["device"])
    pending = {}
    state_lock = threading.Lock()
    stopped = threading.Event()
    pinned = None
    ipc_buffer = None
    generation = 0
    mode = os.environ.get("V41_VISION_IPC_MODE", "auto").strip().lower()
    use_cuda = mode not in ("shm_map", "shm_copy")
    host_mode = "shm_copy" if mode == "shm_copy" else "shm_map"
    micro = os.environ.get("V41_VISION_ZC_MICRO", "0") == "1"
    build_idle_graph = os.environ.get("V41_VISION_CHILD_GRAPH_BUILD", "0") == "1"
    try:
        torch.cuda.set_device(device)
        torch.set_num_threads(spec["num_threads"])
        with torch.inference_mode():
            model = (
                vision.DeepSeekV41VisionEmbedding(
                    _ChildModelConfig(spec), device=device, **spec["ctor_kwargs"]
                )
                .eval()
                .requires_grad_(False)
            )
            model.load_checkpoint(spec["checkpoint"])
        uploader = (
            _RegisteredRGBInputs(torch, device)
            if os.environ.get("V41_VISION_IPC_ZC", "0") == "1"
            else None
        )
        resize_tables = lru_cache(maxsize=128)(prepare_resize_tables)
        execution.send({"ok": True, "pid": os.getpid()})
    except Exception as error:
        execution.send({"ok": False, "error": repr(error)})
        return

    def dispose(entry):
        prepared = entry.pop("prepared", None)
        if prepared is not None:
            # Dropped/subset batches can leave the speculative first chunk
            # running on the staging stream even after execution finishes.
            lead = getattr(prepared, "lead", None)
            with cuda_graph_gate.operation():
                if entry.get("uploaded") and lead is not None:
                    lead["lead_done"].synchronize()
                prepared.close()
        entry.pop("groups", None)
        for key in ("input", "output"):
            shm = entry.pop(key, None)
            if shm is not None:
                shm.close()

    def prepare(msg):
        with state_lock:
            if len(pending) >= 2:
                raise RuntimeError("isolated executor lookahead is full")
        entry = {}
        try:
            entry["output"] = shared_memory.SharedMemory(name=msg["output"])
            layout = msg["layout"]
            entry["uploaded"] = (
                uploader is not None
                and bool(layout)
                and all(kind == "rgb" for kind, _, _, _ in layout)
            )
            images = []
            if entry["uploaded"]:
                with torch.inference_mode(), cuda_graph_gate.operation():
                    tensors = uploader.upload(msg["input"], layout)
                for tensor, (_, _, shape, target) in zip(tensors, layout):
                    tables = resize_tables(
                        shape[:2], target, patch_size=spec["processor"]["patch_size"]
                    )
                    images.append(vision.UploadedImage(tensor, tables))
            else:
                entry["input"] = shared_memory.SharedMemory(name=msg["input"])
                for kind, offset, shape, target in layout:
                    dtype = np.uint16 if kind == "patch" else np.uint8
                    array = np.ndarray(
                        shape, dtype=dtype, buffer=entry["input"].buf, offset=offset
                    )
                    tensor = torch.from_numpy(array)
                    if kind == "patch":
                        images.append(
                            vision._RuntimeImage(tensor.view(torch.bfloat16), *target)
                        )
                    else:
                        tables = prepare_resize_tables(
                            shape[:2],
                            target,
                            patch_size=spec["processor"]["patch_size"],
                        )
                        images.append(vision._DecodedImage(tensor, tables))
            groups, offset = [], 0
            for size in msg["sizes"]:
                groups.append(images[offset : offset + size])
                offset += size
            entry["groups"] = groups
            with torch.inference_mode(), cuda_graph_gate.operation():
                entry["prepared"] = model.prepare_embedding_batch(
                    groups, [vision.MMUrlType.IMAGE] * len(groups)
                )
            with state_lock:
                pending[msg["id"]] = entry
            return {"ok": True}
        except BaseException:
            if entry.get("uploaded"):
                with cuda_graph_gate.operation():
                    torch.cuda.synchronize(device)
            array = tensor = tensors = images = groups = tables = None
            dispose(entry)
            raise

    def control_loop():
        torch.cuda.set_device(device)
        try:
            serve_control()
        finally:
            if uploader is not None:
                with cuda_graph_gate.operation():
                    uploader.close()

    def serve_control():
        while not stopped.is_set():
            try:
                msg = control.recv()
            except (EOFError, OSError):
                stopped.set()
                return
            try:
                if msg["op"] == "prepare":
                    reply = prepare(msg)
                elif msg["op"] == "drop":
                    with state_lock:
                        entry = pending.pop(msg["id"], None)
                    if entry is not None:
                        dispose(entry)
                    reply = {"ok": True}
                else:
                    raise ValueError("unknown control command")
            except Exception as error:
                logging.exception("ViT child preparation failed")
                reply = {"ok": False, "error": repr(error)}
            try:
                control.send(reply)
            except (EOFError, OSError):
                stopped.set()
                return

    worker = threading.Thread(
        target=control_loop, name="vit-child-prefetch", daemon=True
    )
    worker.start()
    while not stopped.is_set():
        try:
            msg = execution.recv()
        except (EOFError, OSError):
            break
        entry = None
        try:
            with state_lock:
                entry = pending.pop(msg["id"])
            indices = msg["indices"]
            if len(set(indices)) != len(indices) or any(
                i < 0 or i >= len(entry["groups"]) for i in indices
            ):
                raise ValueError("invalid prepared batch selection")
            prepared = entry["prepared"]
            inputs = prepared.data_list if prepared is not None else entry["groups"]
            if prepared is not None:
                prepared.wait()
            started = time.perf_counter()
            with torch.inference_mode():
                outputs = model.batched_embedding(
                    [inputs[i] for i in indices],
                    [vision.MMUrlType.IMAGE] * len(indices),
                )
                spans = [
                    span
                    for result, _, _ in outputs
                    for span in (result if isinstance(result, list) else [result])
                ]
                ready = torch.cuda.Event()
                ready.record()
                ready.synchronize()
                compute_ms = (time.perf_counter() - started) * 1000
                started = time.perf_counter()
                dtype = spans[0].dtype
                nbytes = sum(s.numel() * s.element_size() for s in spans)
                if nbytes > entry["output"].size:
                    raise RuntimeError("embedding exceeded reserved shared memory")
                if use_cuda and (ipc_buffer is None or ipc_buffer.numel() < nbytes):
                    try:
                        candidate, share = _export_cuda_buffer(
                            entry["output"].size, device
                        )
                    except (OSError, RuntimeError) as error:
                        logging.warning(
                            "ViT CUDA IPC export unavailable; using host shared memory: %s",
                            error,
                        )
                        use_cuda = False
                    else:
                        execution.send(
                            dict(ok=True, output_offer=share, generation=generation + 1)
                        )
                        ack = execution.recv()
                        if ack.get("generation") != generation + 1:
                            raise RuntimeError("ViT CUDA IPC generation mismatch")
                        use_cuda = ack["accepted"]
                        generation += 1
                        ipc_buffer = candidate if use_cuda else None
                        del candidate
                    if not use_cuda:
                        ipc_buffer = None
                with cuda_graph_gate.operation():
                    tensors = [span.reshape(-1) for span in spans]
                    if use_cuda:
                        flat = ipc_buffer[:nbytes].view(dtype)
                        _copy_cuda_spans(tensors, flat, micro and entry["uploaded"])
                    else:
                        flat = torch.cat(tensors)
                        if pinned is None or pinned.numel() < nbytes:
                            pinned = torch.empty(
                                nbytes, dtype=torch.uint8, pin_memory=True
                            )
                        pinned[:nbytes].view(dtype).copy_(flat, non_blocking=True)
                    copied = torch.cuda.Event()
                    copied.record()
                    copied.synchronize()
                del tensors
                if not use_cuda:
                    np.frombuffer(entry["output"].buf, dtype=np.uint8)[:nbytes] = (
                        pinned[:nbytes].numpy()
                    )
                transfer_ms = (time.perf_counter() - started) * 1000
                reply = dict(
                    ok=True,
                    shapes=[tuple(s.shape) for s in spans],
                    dtype=str(flat.dtype).split(".")[-1],
                    nbytes=nbytes,
                    compute_ms=compute_ms,
                    dtoh_ms=0.0 if use_cuda else transfer_ms,
                    d2d_ms=transfer_ms if use_cuda else 0.0,
                    mode="cuda" if use_cuda else host_mode,
                    generation=generation,
                    stats=model.executor_stats(),
                    pid=os.getpid(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
        except Exception as error:
            if entry is not None and entry.get("uploaded"):
                with cuda_graph_gate.operation():
                    torch.cuda.synchronize(device)
            logging.exception("ViT child execution failed")
            reply = {"ok": False, "error": repr(error)}
        finally:
            inputs = prepared = outputs = spans = flat = None
            if entry is not None:
                dispose(entry)
        try:
            execution.send(reply)
        except (EOFError, OSError):
            break
        if build_idle_graph and reply["ok"]:
            try:
                # build_one() uses try_capture; queued execution or concurrent
                # staging takes priority over starting a speculative capture.
                if not execution.poll():
                    with torch.inference_mode():
                        model.run_embedding_idle_work()
            except Exception:
                logging.warning("ViT child idle graph build failed", exc_info=True)
    stopped.set()


@dataclass
class PreparedRemoteBatch:
    client: Any
    batch_id: str
    sizes: list[int]
    prepare_ms: float

    def close(self):
        client = self.client()
        if client is not None:
            client.release(self.batch_id)


class IsolatedVisionExecutor:
    """One child and at most two prepared batches; serialized executor channel."""

    def __init__(self, spec):
        import multiprocessing as mp

        self._state_lock = threading.Lock()
        self._control_lock = threading.Lock()
        self._execute_lock = threading.Lock()
        self._buffers = {}
        self._free_buffers = []
        self._releasing = set()
        self._executing_batch = None
        self._release_after_execution = False
        self._preparing = 0
        self._shm_allocations = 0
        self._closed = False
        self._failed = False
        self._pinned = None
        self._ipc_buffer = None
        self._ipc_generation = 0
        self._timeout = float(os.environ.get("V41_VISION_EXECUTOR_TIMEOUT_S", "60"))
        startup = float(os.environ.get("V41_VISION_EXECUTOR_STARTUP_S", "180"))
        ctx = mp.get_context("spawn")
        self._control, child_control = ctx.Pipe()
        self._execution, child_execution = ctx.Pipe()
        self._proc = ctx.Process(
            target=_child_main, args=(child_control, child_execution, spec), daemon=True
        )
        try:
            self._proc.start()
            child_control.close()
            child_execution.close()
            ready = self._receive(self._execution, startup)
            self.pid = ready["pid"]
        except BaseException:
            child_control.close()
            child_execution.close()
            self.close()
            raise
        atexit.register(self.close)

    def _receive(self, conn, timeout):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("ViT executor reply timed out")
            if conn.poll(min(0.1, remaining)):
                reply = conn.recv()
                if not reply.get("ok"):
                    raise RuntimeError(reply.get("error", "ViT child failed"))
                return reply
            if self._closed or not self._proc.is_alive():
                raise RuntimeError("ViT executor exited")

    def _control_request(self, msg):
        with self._control_lock:
            with self._state_lock:
                if self._closed or self._failed:
                    raise RuntimeError("ViT executor control channel is closed")
            try:
                self._control.send(msg)
                self._receive(self._control, self._timeout)
            except BaseException:
                # The child can still deliver its reply after a timeout. Poison
                # the channel before the next waiter acquires the control lock.
                with self._state_lock:
                    self._failed = True
                raise

    def prepare(self, groups, output_bytes):
        started = time.perf_counter()
        sizes = [len(group) for group in groups]
        chunks, layout, input_bytes = _pack_inputs(groups)
        batch_id = uuid.uuid4().hex
        required = [max(1, input_bytes), max(1, output_bytes)]
        with self._state_lock:
            if (
                self._closed
                or self._failed
                or len(self._buffers) + self._preparing >= 2
            ):
                raise RuntimeError("executor closed or lookahead full")
            self._preparing += 1
            owned = self._free_buffers.pop() if self._free_buffers else [None, None]
        reserved = True
        try:
            for i, size in enumerate(required):
                if owned[i] is None or owned[i].size < size:
                    self._dispose_shm(owned[i])
                    owned[i] = None
                    owned[i] = shared_memory.SharedMemory(create=True, size=size)
                    self._shm_allocations += 1
            pack_mode = os.environ.get("V41_VISION_IPC_PACK", "pwritev").strip().lower()
            _write_inputs(owned[0], chunks, pack_mode)
            with self._state_lock:
                if self._closed or self._failed:
                    raise RuntimeError("executor closed")
                self._preparing -= 1
                reserved = False
                self._buffers[batch_id] = owned
            self._control_request(
                dict(
                    op="prepare",
                    id=batch_id,
                    input=owned[0].name,
                    output=owned[1].name,
                    layout=layout,
                    sizes=sizes,
                )
            )
            return PreparedRemoteBatch(
                weakref.ref(self),
                batch_id,
                sizes,
                (time.perf_counter() - started) * 1000,
            )
        except BaseException:
            with self._state_lock:
                if reserved:
                    self._preparing -= 1
                else:
                    # close() can already have claimed this pair.
                    owned = self._buffers.pop(batch_id, [])
            try:
                for shm in owned:
                    self._dispose_shm(shm)
            finally:
                if self._failed:
                    self.close()
            raise

    @staticmethod
    def _dispose_shm(shm):
        if shm is not None:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def buffer_stats(self):
        with self._state_lock:
            pairs = [*self._buffers.values(), *self._free_buffers]
            return dict(
                active=len(self._buffers),
                cached=len(self._free_buffers),
                bytes=sum(shm.size for pair in pairs for shm in pair),
                allocations=self._shm_allocations,
            )

    def _accept_output_offer(self, reply):
        from torch.multiprocessing.reductions import rebuild_cuda_tensor

        from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

        try:
            with cuda_graph_gate.operation():
                buffer = rebuild_cuda_tensor(*reply["output_offer"])
        except (OSError, RuntimeError) as error:
            logging.warning(
                "ViT CUDA IPC import unavailable; using host shared memory: %s", error
            )
            buffer = None
        self._ipc_buffer = buffer
        self._ipc_generation = reply["generation"]
        self._execution.send(
            dict(generation=self._ipc_generation, accepted=buffer is not None)
        )

    def embed_prepared(self, batch, indices, device):
        started = time.perf_counter()
        release = False
        try:
            with self._execute_lock:
                with self._state_lock:
                    if (
                        self._closed
                        or self._failed
                        or batch.batch_id not in self._buffers
                        or batch.batch_id in self._releasing
                    ):
                        raise RuntimeError("prepared ViT batch is no longer available")
                    self._executing_batch = batch.batch_id
                try:
                    return self._embed_owned(batch, indices, device, started)
                except BaseException:
                    # A timed-out reply or failed copy may leave unread messages or
                    # an IPC view in use. Never send another execution on this pipe.
                    with self._state_lock:
                        self._failed = True
                    raise
                finally:
                    with self._state_lock:
                        self._executing_batch = None
                        release = self._release_after_execution
                        self._release_after_execution = False
        finally:
            # close() also takes _execute_lock. Never clean up the child while
            # owning this lock, including after a deferred drop fails.
            if self._failed:
                self.close()
            elif release:
                self.release(batch.batch_id)

    def _embed_owned(self, batch, indices, device, started):
        import torch

        from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

        self._execution.send(dict(id=batch.batch_id, indices=indices))
        reply = self._receive(self._execution, self._timeout)
        if "output_offer" in reply:
            self._accept_output_offer(reply)
            reply = self._receive(self._execution, self._timeout)
        ipc = dict(
            mode=reply["mode"],
            child_d2d_ms=reply["d2d_ms"],
            prepare_ms=batch.prepare_ms,
            roundtrip_ms=(time.perf_counter() - started) * 1000,
            child_compute_ms=reply["compute_ms"],
            child_dtoh_ms=reply["dtoh_ms"],
            child_pid=reply["pid"],
            child_stats=reply["stats"],
            child_peak_allocated_bytes=reply["peak_allocated_bytes"],
            child_peak_reserved_bytes=reply["peak_reserved_bytes"],
        )
        started = time.perf_counter()
        nbytes = reply["nbytes"]
        dtype = getattr(torch, reply["dtype"])
        with torch.cuda.device(device), cuda_graph_gate.operation():
            if reply["mode"] == "cuda":
                if (
                    self._ipc_buffer is None
                    or self._ipc_generation != reply["generation"]
                ):
                    raise RuntimeError("ViT CUDA IPC output is not mapped")
                # The child reuses this allocation on its next execution.
                # Keep only independently owned storage in the request/cache.
                flat = self._ipc_buffer[:nbytes].view(dtype).clone()
            else:
                with self._state_lock:
                    out = self._buffers[batch.batch_id][1]
                self._ipc_buffer = None
                if reply["mode"] == "shm_map":
                    # The batch owns the mapping until the copy stream completes.
                    host = torch.frombuffer(out.buf, dtype=torch.uint8, count=nbytes)
                else:
                    if self._pinned is None or self._pinned.numel() < nbytes:
                        self._pinned = torch.empty(
                            nbytes, dtype=torch.uint8, pin_memory=True
                        )
                    host = self._pinned[:nbytes]
                    host.numpy()[:] = np.frombuffer(
                        out.buf, dtype=np.uint8, count=nbytes
                    )
                flat = host.view(dtype).to(device, non_blocking=True)
            # Wait on the copy stream before letting the child overwrite
            # the IPC buffer (or the next request reuse the pinned buffer).
            torch.cuda.current_stream(device).synchronize()
        shapes = reply["shapes"]
        if all(len(shape) == 2 and shape[1] == shapes[0][1] for shape in shapes):
            spans = flat.view(-1, shapes[0][1]).split([shape[0] for shape in shapes])
        else:
            counts = [math.prod(shape) for shape in shapes]
            spans = [
                part.view(shape) for part, shape in zip(flat.split(counts), shapes)
            ]
        groups = []
        offset = 0
        for index in indices:
            count = batch.sizes[index]
            groups.append(spans[offset : offset + count])
            offset += count
        ipc["shared_memory"] = self.buffer_stats()
        ipc["unpack_out_ms"] = (time.perf_counter() - started) * 1000
        ipc["total_ms"] = ipc["prepare_ms"] + ipc["roundtrip_ms"] + ipc["unpack_out_ms"]
        return groups, ipc

    def release(self, batch_id):
        with self._state_lock:
            if batch_id == self._executing_batch:
                self._release_after_execution = True
                return
            if batch_id in self._releasing:
                return
            buffers = self._buffers.get(batch_id)
            if buffers is not None:
                self._releasing.add(batch_id)
        if buffers is None:
            return
        reusable = False
        try:
            if not self._closed and not self._failed:
                self._control_request(dict(op="drop", id=batch_id))
                reusable = True
        finally:
            with self._state_lock:
                buffers = self._buffers.pop(batch_id, [])
                self._releasing.discard(batch_id)
                if reusable and not self._closed and not self._failed:
                    self._free_buffers.append(buffers)
                    buffers = []
            try:
                for shm in buffers:
                    self._dispose_shm(shm)
            finally:
                if self._failed:
                    self.close()

    def close(self):
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        atexit.unregister(self.close)
        with self._execute_lock:
            self._ipc_buffer = None
        proc = self._proc
        if proc.pid is not None:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
        self._control.close()
        self._execution.close()
        with self._state_lock:
            buffers = [*self._buffers.values(), *self._free_buffers]
            self._buffers.clear()
            self._free_buffers.clear()
        for pair in buffers:
            for shm in pair:
                self._dispose_shm(shm)
