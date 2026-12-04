# SPDX-License-Identifier: Apache-2.0
"""Optional FlashInfer TRT-LLM and direct-P2P BF16 all-reduce for CUDA TP groups."""

import ctypes
import logging
from typing import Optional, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from rtp_llm.models_py.distributed.collective_utils import exchange_group_state
from rtp_llm.models_py.distributed.nvlink_fused_ar import _is_cuda_cc

_MIB = 1024 * 1024
_MAX_WORKSPACE_BYTES = {2: 12 * _MIB, 4: 4 * _MIB, 8: 2 * _MIB}
_P2P_MAX_BYTES: dict[int, Optional[int]] = {2: None, 4: 32 * _MIB, 8: 2 * _MIB}
_P2P_MAX_BARRIER_CTAS, _P2P_SLOT_BYTES, _P2P_MIN_FREE_BYTES = 1024, 48 * _MIB, 2 * 48 * _MIB + 64 * _MIB


def _is_sm90_device(device: Optional[torch.device]) -> bool:
    return _is_cuda_cc(device, (9, 0))


def _is_sm103_device(device: Optional[torch.device]) -> bool:
    return _is_cuda_cc(device, (10, 3))


def _resolve_max_workspace_bytes(world_size: int, device: Optional[torch.device]) -> int:
    return (8 if world_size == 2 else 2) * _MIB if (_is_sm90_device(device) and world_size in (2, 4)) else _MAX_WORKSPACE_BYTES[world_size]


def enabled_by_config(device: Optional[torch.device] = None) -> bool:
    return _is_sm103_device(device)


class _P2pAllReduceWorkspace:
    def __init__(self, *, group: ProcessGroup, device: torch.device, ops, handle: int, allocated: list[int], opened: list[int]) -> None:
        self._group, self._device, self._ops, self._handle, self._allocated, self._opened, self._destroyed = group, device, ops, handle, allocated, opened, False

    @staticmethod
    def _cleanup_allocated(ops, allocated: list[int], dev_idx: int) -> None:
        if allocated:
            with torch.cuda.device(dev_idx):
                for ptr in reversed(allocated):
                    try: ops.free_buffer(ptr)
                    except Exception: pass
            allocated.clear()

    @staticmethod
    def _alloc_local_ipc(ops, world_size: int, dev_idx: int) -> tuple[list[int], Optional[list[int]], Optional[list[int]], int, Optional[Exception]]:
        allocated: list[int] = []
        with torch.cuda.device(dev_idx):
            try:
                s_ptr, s_hdl = ops.alloc_ipc_buffer(_P2P_SLOT_BYTES * 2)
                allocated.append(int(s_ptr))
                b_ptr, b_hdl = ops.alloc_ipc_buffer(int(ops.barrier_buffer_bytes(world_size, _P2P_MAX_BARRIER_CTAS)))
                allocated.append(int(b_ptr))
                return allocated, s_hdl.tolist(), b_hdl.tolist(), int(ops.query_max_resident_ctas()), None
            except Exception as exc:
                _P2pAllReduceWorkspace._cleanup_allocated(ops, allocated, dev_idx)
                return allocated, None, None, 0, exc

    @staticmethod
    def _open_peer_ipc_and_handle(ops, world_size: int, rank: int, peers: list, allocated: list[int], dev_idx: int, device: torch.device) -> tuple[int, list[int], bool, Optional[Exception]]:
        opened, handle, common_ctas = [], 0, min(int(p[3]) for p in peers)
        with torch.cuda.device(dev_idx):
            try:
                s_ptrs, b_ptrs = [], []
                for r, (_, ps, pb, _) in enumerate(peers):
                    if r == rank:
                        s_ptrs.append(allocated[0])
                        b_ptrs.append(allocated[1])
                    else:
                        sp, bp = int(ops.open_ipc_handle(torch.tensor(ps, dtype=torch.uint8))), int(ops.open_ipc_handle(torch.tensor(pb, dtype=torch.uint8)))
                        opened.extend((sp, bp))
                        s_ptrs.append(sp)
                        b_ptrs.append(bp)
                handle = int(ops.create_workspace(world_size, rank, torch.tensor(s_ptrs, dtype=torch.int64), torch.tensor(b_ptrs, dtype=torch.int64), _P2P_SLOT_BYTES, _P2P_MAX_BARRIER_CTAS, common_ctas))
                torch.cuda.synchronize(device)
                return handle, opened, True, None
            except Exception as exc:
                return handle, opened, False, exc

    @classmethod
    def create(cls, *, group: ProcessGroup, device: torch.device, world_size: int, rank: int) -> "_P2pAllReduceWorkspace":
        from rtp_llm.ops import ensure_compute_ops_loaded
        ensure_compute_ops_loaded()
        ops = torch.ops.rtp_p2p_ar
        if (free_b := torch.cuda.mem_get_info(device)[0]) < _P2P_MIN_FREE_BYTES:
            raise RuntimeError(f"insufficient free CUDA memory ({free_b} < {_P2P_MIN_FREE_BYTES})")
        dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
        allocated, s_hdl, b_hdl, res_ctas, local_err = cls._alloc_local_ipc(ops, world_size, dev_idx)
        peers = exchange_group_state(group, [local_err is None, s_hdl, b_hdl, res_ctas], "p2p_ar_ipc_alloc")
        if not all(p[0] for p in peers):
            cls._cleanup_allocated(ops, allocated, dev_idx)
            raise RuntimeError(f"P2P all-reduce allocation failed on a TP rank: {local_err}")
        handle, opened, open_ok, open_err = cls._open_peer_ipc_and_handle(ops, world_size, rank, peers, allocated, dev_idx, device)
        ws = cls(group=group, device=device, ops=ops, handle=handle, allocated=allocated, opened=opened)
        if not all(exchange_group_state(group, open_ok, "p2p_ar_ipc_open")):
            ws.destroy()
            raise RuntimeError(f"P2P all-reduce IPC registration failed on a TP rank: {open_err}")
        return ws

    def all_reduce_into(self, tensor: torch.Tensor, output: torch.Tensor, *, algo: int = 0, twoshot_half_bytes: int = 0, max_ctas: int = 0) -> torch.Tensor:
        self._ops.all_reduce_bf16(self._handle, tensor, output, algo, twoshot_half_bytes, max_ctas)
        return output

    def _destroy_handle(self) -> None:
        try:
            if self._handle:
                self._ops.destroy_workspace(self._handle)
                self._handle = 0
        except Exception as exc: logging.warning("Failed to destroy P2P AR workspace handle: %s", exc)
        try:
            if torch.cuda.is_available(): torch.cuda.synchronize(self._device)
        except Exception: pass

    def _close_opened_mappings(self) -> bool:
        closed, pending = True, []
        for ptr in self._opened:
            try: self._ops.close_ipc_handle(ptr)
            except Exception as exc:
                closed = False
                pending.append(ptr)
                logging.warning("Failed to close P2P AR IPC mapping: %s", exc)
        self._opened = pending
        return closed

    def _sync_peer_close(self, closed: bool) -> bool:
        try: return all(exchange_group_state(self._group, closed, "p2p_ar_ipc_close")) if dist.is_initialized() else closed
        except Exception as exc:
            logging.warning("Failed to synchronize P2P AR IPC teardown: %s", exc)
            return False

    def _free_allocated_buffers(self) -> None:
        pending = []
        for ptr in self._allocated:
            try: self._ops.free_buffer(ptr)
            except Exception as exc:
                pending.append(ptr)
                logging.warning("Failed to free P2P AR IPC buffer: %s", exc)
        self._allocated = pending

    def destroy(self) -> None:
        if self._destroyed: return
        self._destroyed = True
        self._destroy_handle()
        if self._sync_peer_close(self._close_opened_mappings()): self._free_allocated_buffers()
        elif self._allocated: logging.error("Retaining P2P AR IPC allocations: a TP rank failed to close mappings")


class _CudaIpcTRTLLMWorkspace:
    @staticmethod
    def create(*, world_size: int, rank: int, max_num_tokens: int, hidden_dim: int, dtype: torch.dtype, group: ProcessGroup):
        from flashinfer.comm.allreduce import TRTLLMAllReduceFusionWorkspace
        from flashinfer.comm.trtllm_ar import trtllm_create_ipc_workspace_for_all_reduce_fusion, trtllm_destroy_ipc_workspace_for_all_reduce_fusion
        from flashinfer.comm.workspace_base import AllReduceFusionWorkspace
        ipc_handles, ws_tensor, metadata = trtllm_create_ipc_workspace_for_all_reduce_fusion(
            tp_rank=rank, tp_size=world_size, max_token_num=max_num_tokens, hidden_dim=hidden_dim,
            use_fp32_lamport=(dtype == torch.float32), group=group, create_metadata=True, use_symm_dev_mem=False,
        )
        class _Workspace(TRTLLMAllReduceFusionWorkspace):
            def __init__(self) -> None:
                AllReduceFusionWorkspace.__init__(self, world_size, rank)
                self._group, self._internal_workspace = group, (ipc_handles, ws_tensor, metadata)
                self.ipc_handles, self.workspace_tensor, self.mem_handles, self.metadata, self._destroyed = ipc_handles, ws_tensor, [], metadata, False
            def destroy(self) -> None:
                if self._destroyed: return
                self._destroyed = True
                try:
                    if dist.is_initialized() and self.ipc_handles is not None: trtllm_destroy_ipc_workspace_for_all_reduce_fusion(self.ipc_handles, self._group)
                    if (fp := int(self.workspace_tensor[-1].item()) if (self.workspace_tensor is not None and self.workspace_tensor.numel() > 0) else 0):
                        from flashinfer.comm.cuda_ipc import cudart
                        cudart.cudaFree(ctypes.c_void_p(fp))
                except Exception as exc: logging.warning("Failed to destroy FlashInfer CUDA-IPC workspace: %s", exc)
                finally:
                    self._internal_workspace = self.ipc_handles = self.workspace_tensor = self.metadata = None
                    self.mem_handles = []
        return _Workspace()


class FlashInferAllReduce:
    supports_residual_rmsnorm: bool = True
    # qwen4_exp/tp_reduce.py probes the IPC-communicator interface on whichever backend
    # get_all_reduce() returns; FlashInfer never owns the C++ small-IPC or registered graph input.
    cpp_small_enabled: bool = False
    _p2p_workspace: Optional[_P2pAllReduceWorkspace] = None
    _p2p_init_attempted: bool = False

    def should_use_registered_graph_input(self, tensor: torch.Tensor) -> bool:
        return False

    def __init__(self, group: ProcessGroup, device: torch.device, *, single_node: bool, force_enable: bool = False) -> None:
        self.group, self.device, self.world_size, self.rank = group, device, dist.get_world_size(group), dist.get_rank(group)
        self.disabled, self.allow_ipc_capture = True, False
        self._workspace = self._p2p_workspace = self._dtype = self._flashinfer_comm = None
        self._p2p_init_attempted, self._hidden_dim, self._max_num_tokens = False, 0, 0
        if not (force_enable or enabled_by_config(device) or enabled_by_config()) or not single_node or self.world_size not in _MAX_WORKSPACE_BYTES: return
        try:
            import flashinfer.comm as flashinfer_comm
            _ = (flashinfer_comm.allreduce_fusion, flashinfer_comm.create_allreduce_fusion_workspace)
            self._flashinfer_comm, self.disabled = flashinfer_comm, False
        except (ImportError, AttributeError): logging.info("FlashInfer all-reduce unavailable; using NCCL")

    def _peers_support_p2p(self) -> bool:
        try:
            ld = int(self.device.index) if self.device.index is not None else int(torch.cuda.current_device())
            return all(pd == ld or torch.cuda.can_device_access_peer(ld, int(pd)) for pd in exchange_group_state(self.group, ld, "flashinfer_devs"))
        except Exception: return True

    def _create_p2p_workspace(self) -> None:
        if not _is_sm103_device(self.device) or self._p2p_workspace is not None or self._p2p_init_attempted or not torch.cuda.is_available() or torch.version.hip is not None: return
        self._p2p_init_attempted = True
        try: self._p2p_workspace = _P2pAllReduceWorkspace.create(group=self.group, device=self.device, world_size=self.world_size, rank=self.rank)
        except Exception as exc:
            self._p2p_workspace = None
            logging.warning("P2P BF16 all-reduce unavailable (%s); keeping FlashInfer/NCCL", exc)

    def _build_trtllm_workspace(self, max_num_tokens: int, hidden_dim: int, dtype: torch.dtype):
        from flashinfer.comm.mnnvl import TorchDistBackend
        try: return self._flashinfer_comm.create_allreduce_fusion_workspace(backend="trtllm", world_size=self.world_size, rank=self.rank, max_token_num=max_num_tokens, hidden_dim=hidden_dim, dtype=dtype, comm_backend=TorchDistBackend(group=self.group))
        except Exception as exc:
            logging.info("FlashInfer SymmDeviceMemory unavailable (%s); retrying CUDA-IPC", exc)
            return _CudaIpcTRTLLMWorkspace.create(world_size=self.world_size, rank=self.rank, max_num_tokens=max_num_tokens, hidden_dim=hidden_dim, dtype=dtype, group=self.group)

    def _handle_trtllm_init_failure(self, workspace, p2p_capable: bool, local_error: Optional[Exception], hidden_dim: int, dtype: torch.dtype) -> bool:
        if workspace is not None: workspace.destroy()
        if p2p_capable and torch.cuda.is_available(): self._create_p2p_workspace()
        if self._p2p_workspace is None:
            self.disabled = True
            logging.warning("FlashInfer TRT-LLM AR init failed; using NCCL%s", f": {local_error}" if local_error is not None else "")
            return False
        self._hidden_dim, self._dtype, self._max_num_tokens = hidden_dim, dtype, 0
        return True

    def _create_workspace_for_shape(self, hidden_dim: int, dtype: torch.dtype) -> bool:
        if self.disabled or self._flashinfer_comm is None or torch.cuda.is_current_stream_capturing() or hidden_dim <= 0 or hidden_dim % 8 != 0 or dtype != torch.bfloat16: return False
        if (max_tok := _resolve_max_workspace_bytes(self.world_size, self.device) // (hidden_dim * torch.empty((), dtype=dtype).element_size())) <= 0: return False
        workspace, local_ok, local_err, p2p_cap = None, False, None, True
        try:
            if not self._peers_support_p2p():
                p2p_cap = False
                raise RuntimeError("direct P2P access unavailable across TP peers")
            workspace, local_ok = self._build_trtllm_workspace(max_tok, hidden_dim, dtype), True
        except Exception as exc: local_err = exc
        ok_t = torch.tensor(int(local_ok), dtype=torch.int32, device=self.device)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=self.group)
        if not bool(ok_t.item()): return self._handle_trtllm_init_failure(workspace, p2p_cap, local_err, hidden_dim, dtype)
        assert workspace is not None
        self._workspace, self._hidden_dim, self._dtype, self._max_num_tokens = workspace, hidden_dim, dtype, max_tok
        self._create_p2p_workspace()
        return True

    def _create_workspace(self, tensor: torch.Tensor) -> bool: return self._create_workspace_for_shape(int(tensor.shape[1]), tensor.dtype)

    def prepare(self, hidden_dim: int, dtype: torch.dtype = torch.bfloat16) -> bool:
        if self.disabled: return False
        if self._workspace is not None or self._p2p_workspace is not None: return self._hidden_dim == hidden_dim and self._dtype == dtype
        return self._create_workspace_for_shape(hidden_dim, dtype)

    def prepare_large_prefill(self, model_configs, engine_config) -> None:
        del engine_config
        if self.disabled or (self._workspace is not None and (not _is_sm103_device(self.device) or self._p2p_workspace is not None)): return
        for cfg in model_configs or ():
            if (hd := int(cfg.hidden_size or 0)) > 0 and cfg.compute_dtype == torch.bfloat16:
                self.prepare(hd, cfg.compute_dtype)
                return

    def finish_graph_capture(self) -> None: return

    @staticmethod
    def _is_valid_tensor_shape_dtype(t: torch.Tensor) -> bool: return t.is_cuda and t.dtype == torch.bfloat16 and t.dim() == 2 and t.is_contiguous() and t.shape[0] > 0 and t.shape[1] > 0 and t.shape[1] % 8 == 0

    @staticmethod
    def _is_aligned_ptr(t: torch.Tensor) -> bool: return (int(t.data_ptr()) & 15) == 0

    def _should_use_flashinfer(self, t: torch.Tensor) -> bool:
        if self._workspace is None or t.shape[1] != self._hidden_dim or t.dtype != self._dtype or t.shape[0] > self._max_num_tokens: return False
        try: return bool(self._workspace.is_buffer_size_sufficient(self.world_size, t.shape[0], t.shape[1], t.dtype))
        except AttributeError: return True

    @staticmethod
    def _tensor_nbytes(t: torch.Tensor) -> int: return t.numel() * t.element_size()

    def _within_p2p_max_bytes(self, t: torch.Tensor) -> bool:
        mb = _P2P_MAX_BYTES[self.world_size] if self.world_size in _P2P_MAX_BYTES else 0
        return mb is None or self._tensor_nbytes(t) <= mb
    def _should_use_p2p(self, t: torch.Tensor) -> bool: return self._p2p_workspace is not None and self._is_aligned_ptr(t) and self._within_p2p_max_bytes(t)

    def should_use(self, t: torch.Tensor) -> bool:
        if self.disabled or not self._is_valid_tensor_shape_dtype(t): return False
        if self._workspace is None and self._p2p_workspace is None:
            if torch.cuda.is_current_stream_capturing(): raise RuntimeError("FlashInfer all-reduce workspace was not initialized before CUDA graph capture")
            if not self._create_workspace(t): return False
        return self._should_use_flashinfer(t) or self._should_use_p2p(t)

    def should_use_cpp_small(self, t: torch.Tensor) -> bool:
        return False if (self._workspace is None and self._p2p_workspace is None and torch.cuda.is_current_stream_capturing()) else self.should_use(t)

    def should_use_residual_rmsnorm(self, t: torch.Tensor) -> bool:
        if self.disabled or not self._is_valid_tensor_shape_dtype(t): return False
        if self._workspace is None and (torch.cuda.is_current_stream_capturing() or not self._create_workspace(t)): return False
        return self._should_use_flashinfer(t)

    def _can_run_p2p_direct(self, t: torch.Tensor, out: Optional[torch.Tensor] = None) -> bool:
        return bool(self._p2p_workspace is not None and self._is_valid_tensor_shape_dtype(t) and self._is_aligned_ptr(t) and self._within_p2p_max_bytes(t) and (out is None or (out.is_cuda and out.dtype == torch.bfloat16 and out.shape == t.shape and out.is_contiguous() and self._is_aligned_ptr(out))))

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._p2p_workspace is not None and self._can_run_p2p_direct(tensor) and not self._should_use_flashinfer(tensor):
            out = torch.empty_like(tensor)
            self._p2p_workspace.all_reduce_into(tensor, out)
            return out
        assert self._workspace is not None and self._flashinfer_comm is not None
        return self._flashinfer_comm.allreduce_fusion(input=tensor, workspace=self._workspace, pattern=self._flashinfer_comm.AllReduceFusionPattern.kAllReduce, launch_with_pdl=True, trigger_completion_at_end=True)

    def all_reduce_into(self, tensor: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        if self._p2p_workspace is not None and self._can_run_p2p_direct(tensor) and not self._should_use_flashinfer(tensor):
            if self._can_run_p2p_direct(tensor, output): return self._p2p_workspace.all_reduce_into(tensor, output)
            staged = torch.empty_like(tensor)
            self._p2p_workspace.all_reduce_into(tensor, staged)
            output.copy_(staged)
            return output
        assert self._workspace is not None and self._flashinfer_comm is not None
        return self._flashinfer_comm.allreduce_fusion(input=tensor, output=output, workspace=self._workspace, pattern=self._flashinfer_comm.AllReduceFusionPattern.kAllReduce, launch_with_pdl=True, trigger_completion_at_end=True)

    def all_reduce_residual_rmsnorm(self, tensor: torch.Tensor, residual: torch.Tensor, rms_gamma: torch.Tensor, rms_eps: float = 1e-6, *, norm_out: Optional[torch.Tensor] = None, residual_out: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self._workspace is not None and self._flashinfer_comm is not None
        no = norm_out if norm_out is not None else torch.empty_like(tensor)
        ro = residual_out if residual_out is not None else torch.empty_like(tensor)
        return self._flashinfer_comm.allreduce_fusion(input=tensor, workspace=self._workspace, pattern=self._flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm, launch_with_pdl=True, trigger_completion_at_end=True, output=no, residual_in=residual, residual_out=ro, norm_out=no, rms_gamma=rms_gamma, rms_eps=rms_eps), ro

    def destroy(self) -> None:
        if self._workspace is not None: self._workspace.destroy()
        self._workspace = None
        if self._p2p_workspace is not None: self._p2p_workspace.destroy()
        self._p2p_workspace = None


_communicator: Optional[FlashInferAllReduce] = None

def init_flashinfer_allreduce(group: ProcessGroup, device: torch.device, *, single_node: bool) -> Optional[FlashInferAllReduce]:
    global _communicator
    comm = FlashInferAllReduce(group, device, single_node=single_node)
    _communicator = None if comm.disabled else comm
    return _communicator

def get_flashinfer_allreduce() -> Optional[FlashInferAllReduce]: return _communicator

def destroy_flashinfer_allreduce() -> None:
    global _communicator
    if _communicator is not None: _communicator.destroy()
    _communicator = None
