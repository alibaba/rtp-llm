"""A dedicated, persistent TP2 IPC workspace for one target CUDA graph."""

import ctypes
import logging
import os
from pathlib import Path

import torch

from rtp_llm.models_py.distributed.all_reduce import get_all_reduce
from rtp_llm.models_py.distributed.collective_utils import exchange_group_state
from rtp_llm.models_py.distributed.flashinfer_ipc_all_reduce import (
    FlashInferIpcAllReduce,
    IpcInitializationError,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.sm120_nvfp4_verify import (
    _load_sm120_module,
)


def prepare(model, inputs):
    comm = get_all_reduce()
    if comm is None or getattr(model, "_warming_fused_ar", None) is not None:
        return
    rows = inputs.input_ids.numel()
    if rows not in (32, 64):
        return
    path = os.getenv("RTP_QWEN4_FUSED_SHARED_AR")
    from flashinfer.autotuner import AutoTuner

    tuner = AutoTuner.get()
    layers = [layer.mlp for layer in model.layers]
    local = bool(
        path
        and not comm.disabled
        and comm.cpp_small_enabled
        and os.getenv("RTP_QWEN4_SM120_NVFP4_LIBRARY")
        and not (tuner.is_tuning_mode or tuner.profiling_cache or tuner._file_configs)
        and os.getenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE") != "1"
        and layers
        and all(
            getattr(mlp, "_bf16_verify_overlap", False)
            and mlp._verify_expert_args
            and mlp.fused_moe.router.supports_skip_tp_allreduce
            for mlp in layers
        )
    )
    votes = exchange_group_state(
        comm.group, [local, rows], "qwen4_fused_verify_admission"
    )
    if votes != [[True, rows]] * 2:
        return
    try:
        ws = Workspace(comm, rows, path)
    except IpcInitializationError as exc:
        logging.warning("Fused Qwen4 verify IPC unavailable: %s", exc)
        return
    model._warming_fused_ar = ws
    model.__dict__.setdefault("_fused_graph_workspaces", []).append(ws)
    for layer in layers:
        layer._fused_ar = ws


def finish(model):
    ws = getattr(model, "_warming_fused_ar", None)
    if ws is not None:
        for layer in model.layers:
            layer.mlp._fused_ar = None
        model._warming_fused_ar = None


class Workspace:
    def __init__(self, comm, rows, library):
        self.rows = rows
        self.blocks = 24 if rows == 32 else 16
        # Every fallible local setup must finish on both ranks before IPC
        # allocation enters its first collective.
        error = None
        try:
            self.lib = ctypes.CDLL(str(Path(library).resolve(strict=True)))
            self.kernel = self.lib.fused_ar
            self.kernel.argtypes = (
                [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            )
            self.kernel.restype = ctypes.c_int
            self.module = _load_sm120_module(
                os.environ["RTP_QWEN4_SM120_NVFP4_LIBRARY"]
            )
            with torch.cuda.device(comm.device):
                self.runner = self.module.init(
                    torch.bfloat16,
                    torch.int64,
                    torch.bfloat16,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                )
        except Exception as exc:
            error = str(exc)
        errors = exchange_group_state(comm.group, error, "qwen4_fused_verify_module")
        if any(e is not None for e in errors):
            raise IpcInitializationError(
                f"failed to prepare Qwen4 fused verify module on TP ranks {errors}"
            )
        self.ipc = FlashInferIpcAllReduce(
            comm.group, comm.device, max_bytes=rows * 2560 * 2
        )
        try:
            self.storage = torch._C._construct_storage_from_data_pointer(
                self.ipc.buffer[self.ipc.rank], comm.device, self.ipc.max_bytes
            )
            self.buffer = torch.empty(0, device=comm.device, dtype=torch.bfloat16).set_(
                self.storage, 0, (rows, 2560), (2560, 1)
            )
        except Exception as exc:
            error = str(exc)
        errors = exchange_group_state(comm.group, error, "qwen4_fused_verify_buffer")
        if any(e is not None for e in errors):
            self.ipc.destroy()
            raise IpcInitializationError(
                f"failed to bind Qwen4 fused verify IPC on TP ranks {errors}"
            )

    @property
    def args(self):
        return {"sm120_verify_runner": self.produce}

    def close(self):
        # PyWrappedModel destroys all graph executables before Qwen4ExpModel.close.
        # destroy() drains this device, closes peer mappings on every rank, then
        # frees the corresponding exports behind its rank barrier.
        if self.ipc is not None:
            self.ipc.destroy()
            self.buffer = self.storage = self.runner = self.ipc = None

    def produce(self, executor, payload):
        self.runner.run_moe(
            self.buffer,
            payload.expert_x,
            payload.expert_topk_ids,
            payload.expert_topk_weights,
            executor.w1,
            None,
            executor.w2,
            None,
            executor.quant_scales,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            True,
            1,
            0,
            2,
            executor.ep_rank,
            1,
            0,
            False,
            False,
            [13, 29],
            True,
            3,
            None,
            0,
        )
        return self.buffer

    def merge(self, experts, shared, gate, stream):
        if experts.data_ptr() != self.buffer.data_ptr():
            raise RuntimeError(
                "Qwen4 routed expert did not write into the IPC workspace"
            )
        result = torch.empty_like(experts)
        status = self.kernel(
            result.data_ptr(),
            *self.ipc.buffer,
            shared.data_ptr(),
            gate.data_ptr(),
            *self.ipc.meta,
            self.ipc.rank,
            self.rows,
            self.blocks,
            256,
            stream.cuda_stream,
        )
        if status:
            raise RuntimeError(
                f"SM120 fused shared IPC kernel launch failed ({status})"
            )
        return result
