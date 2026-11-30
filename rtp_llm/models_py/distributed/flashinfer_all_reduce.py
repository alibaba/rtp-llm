# SPDX-License-Identifier: Apache-2.0

"""Optional FlashInfer TRT-LLM all-reduce for single-node CUDA TP groups.

The adapter stays behind the generic ``collective_torch.all_reduce`` API.
Unsupported devices, topologies, shapes, or initialization failures fall back
to NCCL before CUDA graph capture starts.
"""

import ctypes
import logging
from typing import Optional, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from rtp_llm.models_py.distributed.collective_utils import exchange_group_state

_MIB = 1024 * 1024
_MAX_WORKSPACE_BYTES = {
    2: 8 * _MIB,
    4: 8 * _MIB,
    8: 2 * _MIB,
}


def _is_sm90_device(device: Optional[torch.device]) -> bool:
    if device is None:
        return False
    try:
        return (
            torch.cuda.is_available()
            and torch.version.hip is None
            and getattr(device, "type", None) == "cuda"
            and torch.cuda.get_device_capability(device) == (9, 0)
        )
    except Exception:
        return False


def _is_sm103_device(device: Optional[torch.device]) -> bool:
    if device is None:
        return False
    try:
        return (
            torch.cuda.is_available()
            and torch.version.hip is None
            and getattr(device, "type", None) == "cuda"
            and torch.cuda.get_device_capability(device) == (10, 3)
        )
    except Exception:
        return False


def _resolve_max_workspace_bytes(
    world_size: int, device: Optional[torch.device]
) -> int:
    if world_size == 4 and _is_sm90_device(device):
        return 2 * _MIB
    return _MAX_WORKSPACE_BYTES[world_size]


def enabled_by_config(device: Optional[torch.device] = None) -> bool:
    """Return True when FlashInfer AllReduce should auto-enable on ``device``.

    With no device specified, keeps the historical pinned-off default so generic
    unit checks remain deterministic without probing CUDA hardware. On SM103
    (B300 / CC 10.3) single-node GPUs, FlashInfer TRT-LLM one-shot/two-shot
    NVLink all-reduce is enabled automatically.
    """
    return _is_sm103_device(device)


class _CudaIpcTRTLLMWorkspace:
    """Fallback TRT-LLM workspace using CUDA IPC instead of SymmDeviceMemory.

    FlashInfer's default ``create_allreduce_fusion_workspace(backend="trtllm")``
    sets ``use_symm_dev_mem=True`` which relies on MNNVL/fabric or POSIX FD
    exchange via ``pidfd_getfd`` (requiring ``CAP_SYS_PTRACE`` in containers).
    Standard ``cudaIpcGetMemHandle`` works across NVLink/PCIe P2P GPUs without
    ``CAP_SYS_PTRACE``.
    """

    @staticmethod
    def create(
        *,
        world_size: int,
        rank: int,
        max_num_tokens: int,
        hidden_dim: int,
        dtype: torch.dtype,
        group: ProcessGroup,
    ):
        from flashinfer.comm.allreduce import TRTLLMAllReduceFusionWorkspace
        from flashinfer.comm.trtllm_ar import (
            trtllm_create_ipc_workspace_for_all_reduce_fusion,
            trtllm_destroy_ipc_workspace_for_all_reduce_fusion,
        )
        from flashinfer.comm.workspace_base import AllReduceFusionWorkspace

        ipc_handles, workspace_tensor, metadata = (
            trtllm_create_ipc_workspace_for_all_reduce_fusion(
                tp_rank=rank,
                tp_size=world_size,
                max_token_num=max_num_tokens,
                hidden_dim=hidden_dim,
                use_fp32_lamport=(dtype == torch.float32),
                group=group,
                create_metadata=True,
                use_symm_dev_mem=False,
            )
        )

        class _Workspace(TRTLLMAllReduceFusionWorkspace):
            def __init__(self) -> None:
                AllReduceFusionWorkspace.__init__(self, world_size, rank)
                self._group = group
                self._internal_workspace = (ipc_handles, workspace_tensor, metadata)
                self.ipc_handles = ipc_handles
                self.workspace_tensor = workspace_tensor
                self.mem_handles = []
                self.metadata = metadata

            def destroy(self) -> None:
                if getattr(self, "_destroyed", False):
                    return
                self._destroyed = True
                try:
                    if dist.is_initialized():
                        trtllm_destroy_ipc_workspace_for_all_reduce_fusion(
                            self.ipc_handles, self._group
                        )
                    flag_ptr = (
                        int(self.workspace_tensor[-1].item())
                        if hasattr(self, "workspace_tensor")
                        and self.workspace_tensor.numel() > 0
                        else 0
                    )
                    if flag_ptr:
                        from flashinfer.comm.cuda_ipc import cudart

                        cudart.cudaFree(ctypes.c_void_p(flag_ptr))
                except Exception as exc:
                    logging.warning(
                        "Failed to destroy FlashInfer CUDA-IPC workspace: %s", exc
                    )
                finally:
                    self._internal_workspace = None
                    if hasattr(self, "ipc_handles"):
                        del self.ipc_handles
                    if hasattr(self, "workspace_tensor"):
                        del self.workspace_tensor
                    if hasattr(self, "mem_handles"):
                        del self.mem_handles
                    if hasattr(self, "metadata"):
                        del self.metadata

        return _Workspace()


class FlashInferAllReduce:
    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        *,
        single_node: bool,
        force_enable: bool = False,
    ) -> None:
        self.group = group
        self.device = device
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.disabled = True
        self.allow_ipc_capture = False
        self._workspace = None
        self._hidden_dim = 0
        self._dtype: Optional[torch.dtype] = None
        self._max_num_tokens = 0
        self._flashinfer_comm = None

        if not (force_enable or enabled_by_config(device) or enabled_by_config()):
            return
        if not single_node:
            return
        if self.world_size not in _MAX_WORKSPACE_BYTES:
            logging.info(
                "FlashInfer all-reduce disabled for unsupported TP size %s",
                self.world_size,
            )
            return
        try:
            import flashinfer.comm as flashinfer_comm

            if not hasattr(flashinfer_comm, "allreduce_fusion") or not hasattr(
                flashinfer_comm, "create_allreduce_fusion_workspace"
            ):
                return
            self._flashinfer_comm = flashinfer_comm
            self.disabled = False
        except ImportError:
            logging.info("FlashInfer all-reduce unavailable; using NCCL")

    def _peers_support_p2p(self) -> bool:
        try:
            local_dev = (
                int(self.device.index)
                if self.device.index is not None
                else int(torch.cuda.current_device())
            )
            peer_devs = exchange_group_state(self.group, local_dev, "flashinfer_devs")
            return all(
                peer_dev == local_dev
                or torch.cuda.can_device_access_peer(local_dev, int(peer_dev))
                for peer_dev in peer_devs
            )
        except Exception:
            return True

    def _create_workspace_for_shape(self, hidden_dim: int, dtype: torch.dtype) -> bool:
        if self.disabled or self._flashinfer_comm is None:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        if hidden_dim <= 0 or hidden_dim % 8 != 0 or dtype != torch.bfloat16:
            return False

        element_size = torch.empty((), dtype=dtype).element_size()
        max_workspace_bytes = _resolve_max_workspace_bytes(
            self.world_size, self.device
        )
        max_num_tokens = max_workspace_bytes // (hidden_dim * element_size)
        if max_num_tokens <= 0:
            return False

        workspace = None
        local_success = False
        local_error: Optional[Exception] = None
        try:
            if not self._peers_support_p2p():
                raise RuntimeError("direct P2P access unavailable across TP peers")

            from flashinfer.comm.mnnvl import TorchDistBackend

            try:
                workspace = self._flashinfer_comm.create_allreduce_fusion_workspace(
                    backend="trtllm",
                    world_size=self.world_size,
                    rank=self.rank,
                    max_token_num=max_num_tokens,
                    hidden_dim=hidden_dim,
                    dtype=dtype,
                    comm_backend=TorchDistBackend(group=self.group),
                )
            except Exception as symm_exc:
                logging.info(
                    "FlashInfer SymmDeviceMemory workspace unavailable (%s); "
                    "retrying CUDA-IPC workspace",
                    symm_exc,
                )
                workspace = _CudaIpcTRTLLMWorkspace.create(
                    world_size=self.world_size,
                    rank=self.rank,
                    max_num_tokens=max_num_tokens,
                    hidden_dim=hidden_dim,
                    dtype=dtype,
                    group=self.group,
                )
            local_success = True
        except Exception as exc:
            local_error = exc

        # Every rank must choose the same collective implementation.  A local
        # fallback on only one peer would mismatch FlashInfer and NCCL launches.
        success = torch.tensor(
            int(local_success), dtype=torch.int32, device=self.device
        )
        dist.all_reduce(success, op=dist.ReduceOp.MIN, group=self.group)
        global_success = bool(success.item())
        if not global_success:
            if workspace is not None:
                workspace.destroy()
            self.disabled = True
            logging.warning(
                "FlashInfer TRT-LLM all-reduce initialization failed on at "
                "least one TP rank; using NCCL%s",
                f": {local_error}" if local_error is not None else "",
            )
            return False

        assert workspace is not None
        self._workspace = workspace
        self._hidden_dim = hidden_dim
        self._dtype = dtype
        self._max_num_tokens = max_num_tokens
        logging.info(
            "Initialized FlashInfer TRT-LLM all-reduce: rank=%s, tp=%s, "
            "hidden=%s, max_tokens=%s",
            self.rank,
            self.world_size,
            self._hidden_dim,
            self._max_num_tokens,
        )
        return True

    def _create_workspace(self, tensor: torch.Tensor) -> bool:
        return self._create_workspace_for_shape(int(tensor.shape[1]), tensor.dtype)

    def prepare(self, hidden_dim: int, dtype: torch.dtype = torch.bfloat16) -> bool:
        if self.disabled:
            return False
        if self._workspace is not None:
            return self._hidden_dim == hidden_dim and self._dtype == dtype
        return self._create_workspace_for_shape(hidden_dim, dtype)

    def prepare_large_prefill(self, model_configs, engine_config) -> None:
        del engine_config
        if self.disabled or self._workspace is not None:
            return
        for config in model_configs or ():
            hidden_dim = int(getattr(config, "hidden_size", 0) or 0)
            dtype = getattr(config, "compute_dtype", None)
            if hidden_dim > 0 and dtype == torch.bfloat16:
                self.prepare(hidden_dim, dtype)
                return

    def finish_graph_capture(self) -> None:
        return

    def should_use(self, tensor: torch.Tensor) -> bool:
        if self.disabled:
            return False
        if (
            not tensor.is_cuda
            or tensor.dtype != torch.bfloat16
            or tensor.dim() != 2
            or not tensor.is_contiguous()
        ):
            return False
        if tensor.shape[0] <= 0 or tensor.shape[1] <= 0 or tensor.shape[1] % 8 != 0:
            return False
        if self._workspace is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "FlashInfer all-reduce workspace was not initialized before "
                    "CUDA graph capture"
                )
            if not self._create_workspace(tensor):
                return False

        # The workspace has a fixed dtype, hidden width, and token capacity.
        # Reject incompatible calls before entering FlashInfer's validator: in
        # addition to logging on every layer, older FlashInfer releases warn
        # that an oversized launch can access memory beyond the workspace.
        # NCCL remains the generic fallback for large prefill tensors, while
        # decode tensors retain the graph-safe fast path.
        if (
            tensor.shape[1] != self._hidden_dim
            or tensor.dtype != self._dtype
            or tensor.shape[0] > self._max_num_tokens
        ):
            return False

        if hasattr(self._workspace, "is_buffer_size_sufficient"):
            return self._workspace.is_buffer_size_sufficient(
                self.world_size,
                tensor.shape[0],
                tensor.shape[1],
                tensor.dtype,
            )
        return True

    def should_use_cpp_small(self, tensor: torch.Tensor) -> bool:
        if self._workspace is None and torch.cuda.is_current_stream_capturing():
            return False
        return self.should_use(tensor)

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        assert self._workspace is not None
        assert self._flashinfer_comm is not None
        return self._flashinfer_comm.allreduce_fusion(
            input=tensor,
            workspace=self._workspace,
            pattern=self._flashinfer_comm.AllReduceFusionPattern.kAllReduce,
            launch_with_pdl=True,
            # FlashInfer 0.6.9 can expose one-shot output too early when PDL is
            # chained. Completion-at-end is the graph replay safety contract.
            trigger_completion_at_end=True,
        )

    def all_reduce_into(
        self, tensor: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        assert self._workspace is not None
        assert self._flashinfer_comm is not None
        return self._flashinfer_comm.allreduce_fusion(
            input=tensor,
            output=output,
            workspace=self._workspace,
            pattern=self._flashinfer_comm.AllReduceFusionPattern.kAllReduce,
            launch_with_pdl=True,
            trigger_completion_at_end=True,
        )

    def all_reduce_residual_rmsnorm(
        self,
        tensor: torch.Tensor,
        residual: torch.Tensor,
        rms_gamma: torch.Tensor,
        rms_eps: float = 1e-6,
        *,
        norm_out: Optional[torch.Tensor] = None,
        residual_out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self._workspace is not None
        assert self._flashinfer_comm is not None
        if norm_out is None:
            norm_out = torch.empty_like(tensor)
        if residual_out is None:
            residual_out = torch.empty_like(tensor)
        result = self._flashinfer_comm.allreduce_fusion(
            input=tensor,
            workspace=self._workspace,
            pattern=self._flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm,
            launch_with_pdl=True,
            trigger_completion_at_end=True,
            output=norm_out,
            residual_in=residual,
            residual_out=residual_out,
            norm_out=norm_out,
            rms_gamma=rms_gamma,
            rms_eps=rms_eps,
        )
        return result, residual_out

    def destroy(self) -> None:
        if self._workspace is not None:
            self._workspace.destroy()
        self._workspace = None


_communicator: Optional[FlashInferAllReduce] = None


def init_flashinfer_allreduce(
    group: ProcessGroup,
    device: torch.device,
    *,
    single_node: bool,
) -> Optional[FlashInferAllReduce]:
    global _communicator
    communicator = FlashInferAllReduce(
        group,
        device,
        single_node=single_node,
    )
    _communicator = None if communicator.disabled else communicator
    return _communicator


def get_flashinfer_allreduce() -> Optional[FlashInferAllReduce]:
    return _communicator


def destroy_flashinfer_allreduce() -> None:
    global _communicator
    if _communicator is not None:
        _communicator.destroy()
    _communicator = None
