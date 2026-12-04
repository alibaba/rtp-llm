"""Bounded ViT executor process with separate prepare/execute IPC channels.

The scheduler's one-batch lookahead stages CPU RGB in the child before GPU
execution. Parent-owned shared memory survives until the prepared batch closes;
child crashes and cancellations cannot leave child-owned segments behind.
"""

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any

import numpy as np


class _ChildModelConfig:
    def __init__(self, spec):
        self._params = spec["vision_params"]
        self.vision = dict(spec["processor"])
        self.text = {"hidden_size": spec["hidden_size"]}

    def vision_parameters(self):
        return dict(self._params)


def _child_main(control, execution, spec):
    os.environ["V41_VISION_EXECUTOR_ISOLATION"] = "0"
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
        execution.send({"ok": True, "pid": os.getpid()})
    except Exception as error:
        execution.send({"ok": False, "error": repr(error)})
        return

    def dispose(entry):
        prepared = entry.pop("prepared", None)
        if prepared is not None:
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
            entry["input"] = shared_memory.SharedMemory(name=msg["input"])
            entry["output"] = shared_memory.SharedMemory(name=msg["output"])
            flat = np.frombuffer(entry["input"].buf, dtype=np.uint8)
            images, offset = [], 0
            for shape, target in zip(msg["shapes"], msg["targets"]):
                count = int(np.prod(shape))
                rgb = torch.from_numpy(flat[offset : offset + count].reshape(shape))
                tables = prepare_resize_tables(
                    shape[:2], target, patch_size=spec["processor"]["patch_size"]
                )
                images.append(vision._DecodedImage(rgb, tables))
                offset += count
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
            flat = rgb = images = groups = tables = None
            dispose(entry)
            raise

    def control_loop():
        torch.cuda.set_device(device)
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
                flat = torch.cat([span.reshape(-1) for span in spans])
                ready = torch.cuda.Event()
                ready.record()
                ready.synchronize()
                compute_ms = (time.perf_counter() - started) * 1000
                started = time.perf_counter()
                nbytes = flat.numel() * flat.element_size()
                if nbytes > entry["output"].size:
                    raise RuntimeError("embedding exceeded reserved shared memory")
                with cuda_graph_gate.operation():
                    if pinned is None or pinned.numel() < nbytes:
                        pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
                    pinned[:nbytes].view(flat.dtype).copy_(flat, non_blocking=True)
                    copied = torch.cuda.Event()
                    copied.record()
                    copied.synchronize()
                np.frombuffer(entry["output"].buf, dtype=np.uint8)[:nbytes] = pinned[
                    :nbytes
                ].numpy()
                reply = dict(
                    ok=True,
                    shapes=[tuple(s.shape) for s in spans],
                    dtype=str(flat.dtype).split(".")[-1],
                    nbytes=nbytes,
                    compute_ms=compute_ms,
                    dtoh_ms=(time.perf_counter() - started) * 1000,
                    stats=model.executor_stats(),
                    pid=os.getpid(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
        except Exception as error:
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
        self._preparing = 0
        self._shm_allocations = 0
        self._closed = False
        self._pinned = None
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

    def prepare(self, groups, output_bytes):
        started = time.perf_counter()
        shapes = []
        targets = []
        sizes = []
        rgb_tensors = []
        for group in groups:
            sizes.append(len(group))
            for rgb, target in group:
                if (
                    rgb.device.type != "cpu"
                    or str(rgb.dtype) != "torch.uint8"
                    or rgb.ndim != 3
                    or rgb.shape[2] != 3
                ):
                    raise ValueError("executor requires CPU uint8 RGB")
                shapes.append(tuple(rgb.shape))
                targets.append(tuple(target))
                rgb_tensors.append(rgb)
        batch_id = uuid.uuid4().hex
        required = [max(1, sum(t.numel() for t in rgb_tensors)), max(1, output_bytes)]
        with self._state_lock:
            if self._closed or len(self._buffers) + self._preparing >= 2:
                raise RuntimeError("executor closed or lookahead full")
            self._preparing += 1
            owned = self._free_buffers.pop() if self._free_buffers else [None, None]
        reserved = True
        target = None
        try:
            for i, size in enumerate(required):
                if owned[i] is None or owned[i].size < size:
                    self._dispose_shm(owned[i])
                    owned[i] = None
                    owned[i] = shared_memory.SharedMemory(create=True, size=size)
                    self._shm_allocations += 1
            target = np.frombuffer(owned[0].buf, dtype=np.uint8)
            offset = 0
            for rgb in rgb_tensors:
                count = rgb.numel()
                target[offset : offset + count] = rgb.numpy().reshape(-1)
                offset += count
            target = None
            with self._state_lock:
                if self._closed:
                    raise RuntimeError("executor closed")
                self._preparing -= 1
                reserved = False
                self._buffers[batch_id] = owned
            with self._control_lock:
                self._control.send(
                    dict(
                        op="prepare",
                        id=batch_id,
                        input=owned[0].name,
                        output=owned[1].name,
                        shapes=shapes,
                        targets=targets,
                        sizes=sizes,
                    )
                )
                self._receive(self._control, self._timeout)
            return PreparedRemoteBatch(
                weakref.ref(self),
                batch_id,
                sizes,
                (time.perf_counter() - started) * 1000,
            )
        except BaseException:
            target = None
            with self._state_lock:
                if reserved:
                    self._preparing -= 1
                self._buffers.pop(batch_id, None)
            for shm in owned:
                self._dispose_shm(shm)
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

    def embed_prepared(self, batch, indices, device):
        import torch

        started = time.perf_counter()
        with self._execute_lock:
            self._execution.send(dict(id=batch.batch_id, indices=indices))
            reply = self._receive(self._execution, self._timeout)
            ipc = dict(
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
            with self._state_lock:
                out = self._buffers[batch.batch_id][1]
            nbytes = reply["nbytes"]
            dtype = getattr(torch, reply["dtype"])
            if self._pinned is None or self._pinned.numel() < nbytes:
                self._pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            self._pinned[:nbytes].numpy()[:] = np.frombuffer(out.buf, dtype=np.uint8)[
                :nbytes
            ]
            with torch.cuda.device(device):
                flat = self._pinned[:nbytes].view(dtype).to(device, non_blocking=True)
                ready = torch.cuda.Event()
                ready.record()
                ready.synchronize()
            shapes = reply["shapes"]
            counts = [int(np.prod(shape)) for shape in shapes]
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
            ipc["total_ms"] = (
                ipc["prepare_ms"] + ipc["roundtrip_ms"] + ipc["unpack_out_ms"]
            )
            return groups, ipc

    def release(self, batch_id):
        with self._state_lock:
            if batch_id in self._releasing:
                return
            buffers = self._buffers.get(batch_id)
            if buffers is not None:
                self._releasing.add(batch_id)
        if buffers is None:
            return
        reusable = False
        try:
            if not self._closed:
                with self._control_lock:
                    self._control.send(dict(op="drop", id=batch_id))
                    self._receive(self._control, self._timeout)
                reusable = True
        finally:
            with self._state_lock:
                self._buffers.pop(batch_id, None)
                self._releasing.discard(batch_id)
                if reusable and not self._closed:
                    self._free_buffers.append(buffers)
                    buffers = []
            for shm in buffers:
                self._dispose_shm(shm)

    def close(self):
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        atexit.unregister(self.close)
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
