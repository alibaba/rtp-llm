# SPDX-License-Identifier: Apache-2.0
"""SM120 NVFP4 W4A4 DP4A MoE adapter backed by rtp_kernel.nvfp4_moe (1 <= M <= 64, EP2).

Consumes RTP-LLM's existing CutlassNvfp4Executor weights and swizzled scales
zero-copy via ``rtp_kernel.nvfp4_moe`` (AOT-compiled in ``cuda_extension``; no
runtime nvcc JIT or SGLang dependency). Supports every integer token count in
``[1, 64]`` (powers of two and all intermediate/odd widths) from one shared
scratch workspace across serial layers of a model (7,071,824 bytes).
Set QWEN_SM120_NVFP4_MOE=0 to disable the optimized path.
"""

from __future__ import annotations

import logging
import os
from contextvars import ContextVar

import torch

_H = 2560
_I = 640
_TOPK = 10
_LOCAL_E = 256
_MAX_ROWS = 64
_logged_unavailable = False
# Set by the model for the duration of a forward, including CUDA Graph capture.
SM120_MOE_DECODE_FORWARD: ContextVar[bool] = ContextVar("sm120_moe_decode_forward")


def _load_kernel():
    global _logged_unavailable
    try:
        import rtp_kernel.nvfp4_moe as nvfp4_moe

        # Verify the AOT extension module is actually present (not just pure Python).
        nvfp4_moe.geometry()
        return nvfp4_moe
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        if not _logged_unavailable:
            _logged_unavailable = True
            logging.info(
                "SM120 NVFP4 MoE unavailable (%s); retaining CUTLASS NVFP4 fallback",
                exc,
            )
        return None


def _iter_adapters(model):
    seen: set[int] = set()
    for module in model.modules():
        candidates = (module, getattr(module, "fused_experts", None))
        for obj in candidates:
            adapter = getattr(obj, "sm120_nvfp4_moe", None)
            if adapter is not None and id(adapter) not in seen:
                seen.add(id(adapter))
                yield adapter


def share_model_nvfp4_moe_workspaces(model) -> None:
    """Bind serial MoE layers of one model to one shared workspace pool per device.

    Independent models keep isolated pools. Must be called before warmup and
    CUDA Graph capture.
    """
    pools: dict[torch.device, dict[torch.device, object]] = {}
    for adapter in _iter_adapters(model):
        if adapter._workspace_pool:
            raise RuntimeError(
                "SM120 NVFP4 MoE workspaces must be shared before warmup/capture"
            )
        adapter._workspace_pool = pools.setdefault(adapter.device, {})


def prepare_model_nvfp4_moe_workspaces(model) -> None:
    """Allocate each shared device workspace once, after target and draft weights are loaded."""
    for adapter in _iter_adapters(model):
        if adapter.device not in adapter._workspace_pool:
            adapter.prepare_workspace()


def close_model_nvfp4_moe_workspaces(model) -> None:
    """Release shared NVFP4 MoE workspaces owned by ``model``."""
    for adapter in _iter_adapters(model):
        adapter._workspace_pool.clear()


class Sm120Nvfp4MoE:
    """Zero-copy RTP-LLM adapter for ``rtp_kernel.nvfp4_moe`` (EP2, 1 <= M <= 64)."""

    @classmethod
    def create(
        cls,
        w1: torch.Tensor,
        w2: torch.Tensor,
        quant_scales: list[torch.Tensor],
        *,
        ep_size: int,
        ep_rank: int,
        tp_size: int = 1,
        role: str = "PDFUSION",
        g1_alphas_up: torch.Tensor | None = None,
    ) -> Sm120Nvfp4MoE | None:
        switch = os.environ.get("QWEN_SM120_NVFP4_MOE", "1")
        if switch not in ("0", "1"):
            raise ValueError(f"QWEN_SM120_NVFP4_MOE must be 0 or 1, got {switch!r}")
        if switch == "0" or role not in ("DECODE", "PDFUSION"):
            return None
        if (
            not w1.is_cuda
            or not w2.is_cuda
            or w1.device != w2.device
            or torch.version.hip is not None
            or torch.cuda.get_device_capability(w1.device) != (12, 0)
        ):
            return None
        if ep_size != 2 or ep_rank not in (0, 1) or tp_size != 1:
            return None
        if len(quant_scales) != 6:
            return None

        w1_u8 = w1.view(torch.uint8) if w1.dtype == torch.int64 else w1
        w2_u8 = w2.view(torch.uint8) if w2.dtype == torch.int64 else w2
        a1_gs, s1, alpha1, a2_gs, s2, alpha2 = quant_scales
        if (
            w1_u8.dtype != torch.uint8
            or w2_u8.dtype != torch.uint8
            or tuple(w1_u8.shape) != (_LOCAL_E, 2 * _I, _H // 2)
            or tuple(w2_u8.shape) != (_LOCAL_E, _H, _I // 2)
            or s1.nbytes != _LOCAL_E * 2 * _I * (_H // 16)
            or s2.nbytes != _LOCAL_E * _H * (_I // 16)
            or tuple(alpha1.shape) != (_LOCAL_E,)
            or tuple(alpha2.shape) != (_LOCAL_E,)
            or a1_gs.numel() != 1
            or a2_gs.numel() != 1
            or any(t.dtype != torch.float32 for t in (a1_gs, alpha1, a2_gs, alpha2))
            or any(
                not t.is_cuda or t.device != w1.device or not t.is_contiguous()
                for t in (w1_u8, w2_u8, a1_gs, s1, alpha1, a2_gs, s2, alpha2)
            )
            or any(
                s.dtype not in (torch.int32, torch.uint8, torch.float8_e4m3fn)
                or s.data_ptr() % 4 != 0
                or (torch.is_grad_enabled() and s.requires_grad)
                for s in (s1, s2)
            )
            or w1_u8.data_ptr() % 16 != 0
            or w2_u8.data_ptr() % 16 != 0
        ):
            return None

        if g1_alphas_up is not None and not torch.equal(alpha1, g1_alphas_up):
            return None

        kernel = _load_kernel()
        if kernel is None:
            return None
        return cls(
            kernel=kernel,
            device=w1.device,
            expert_offset=ep_rank * _LOCAL_E,
            decode_role=role == "DECODE",
        )

    def __init__(
        self,
        *,
        kernel,
        device: torch.device,
        expert_offset: int,
        decode_role: bool,
    ):
        self.kernel = kernel
        self.device = device
        self.expert_offset = expert_offset
        self.decode_role = decode_role
        self._workspace_pool: dict[torch.device, object] = {}

    def prepare_workspace(self):
        """Eagerly allocate the shared workspace before CUDA Graph capture."""
        return self._get_or_create_workspace()

    def _get_or_create_workspace(self):
        workspace = self._workspace_pool.get(self.device)
        if workspace is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "SM120 NVFP4 MoE workspace must be warmed before CUDA Graph capture"
                )
            workspace = self.kernel.Nvfp4MoeWorkspace(
                max_tokens=_MAX_ROWS, device=self.device
            )
            self._workspace_pool[self.device] = workspace
            logging.info(
                "SM120 NVFP4 MoE workspace prepared: device=%s max_tokens=%d bytes=%d",
                self.device,
                _MAX_ROWS,
                workspace.total_bytes,
            )
        return workspace

    def workspace_bytes(self) -> int:
        ws = self._workspace_pool.get(self.device)
        return 0 if ws is None else int(ws.total_bytes)

    def supports(
        self,
        expert_x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> bool:
        if (
            not SM120_MOE_DECODE_FORWARD.get(self.decode_role)
            or torch.are_deterministic_algorithms_enabled()
        ):
            return False
        if torch.is_grad_enabled() and (
            expert_x.requires_grad
            or topk_ids.requires_grad
            or topk_weights.requires_grad
        ):
            return False
        if (
            expert_x.ndim != 2
            or not (1 <= expert_x.shape[0] <= _MAX_ROWS)
            or expert_x.shape[1] != _H
            or expert_x.dtype != torch.bfloat16
            or output_dtype != torch.bfloat16
            or not expert_x.is_contiguous()
            or not expert_x.is_cuda
            or expert_x.device != self.device
            or expert_x.data_ptr() % 16 != 0
            or topk_ids.ndim != 2
            or tuple(topk_ids.shape) != (expert_x.shape[0], _TOPK)
            or topk_ids.device != self.device
            or topk_weights.ndim != 2
            or tuple(topk_weights.shape) != (expert_x.shape[0], _TOPK)
            or topk_weights.device != self.device
        ):
            return False
        return True

    def __call__(
        self,
        expert_x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        quant_scales: list[torch.Tensor],
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        workspace = self._get_or_create_workspace()
        ids_i32 = (
            topk_ids
            if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(torch.int32).contiguous()
        )
        tw_f32 = (
            topk_weights
            if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )
        a1_gs, s1, alpha1, a2_gs, s2, alpha2 = quant_scales
        return self.kernel.nvfp4_moe_forward(
            expert_x,
            ids_i32,
            tw_f32,
            w1,
            s1,
            alpha1,
            a1_gs,
            w2,
            s2,
            alpha2,
            a2_gs,
            workspace=workspace,
            expert_offset=self.expert_offset,
            out=out,
        )
