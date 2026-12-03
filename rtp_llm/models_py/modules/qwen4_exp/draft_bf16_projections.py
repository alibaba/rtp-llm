"""Draft-only BF16 NK projection packing and merged QKV/gate/indexer GEMM.

Construction is outside CUDA Graph capture and marks every copied source
tensor as restart-only (matching weight_views.py and shared_tp2.py).
Unsupported layouts fall back without mutating any module.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear

_TINYGEMM_AVAILABLE: bool | None = None
_TINYGEMM_PRIMED_DEVICES: set[int] = set()


def _try_prime_tinygemm(device: torch.device) -> bool:
    """Load/warm FlashInfer tinygemm_bf16 once outside CUDA Graph capture."""
    global _TINYGEMM_AVAILABLE
    if _TINYGEMM_AVAILABLE is False:
        return False
    if device.index in _TINYGEMM_PRIMED_DEVICES:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        from flashinfer.gemm import tinygemm_bf16

        x = torch.empty((8, 64), device=device, dtype=torch.bfloat16)
        w = torch.empty((64, 64), device=device, dtype=torch.bfloat16)
        o = torch.empty((8, 64), device=device, dtype=torch.bfloat16)
        tinygemm_bf16(x, w, o, bias=None, use_pdl=False)
        _TINYGEMM_AVAILABLE = True
        _TINYGEMM_PRIMED_DEVICES.add(device.index)
        return True
    except Exception:
        _TINYGEMM_AVAILABLE = False
        return False


def _is_qualified_bf16_linear(module, expected_shape: tuple[int, int]) -> bool:
    if type(module) is not CudaF16Linear or module.bias is not None:
        return False
    if "forward" in module.__dict__:
        return False
    weight = module.weight
    return (
        weight.is_cuda
        and torch.version.hip is None
        and weight.dtype == torch.bfloat16
        and not weight.requires_grad
        and tuple(weight.shape) == expected_shape
        and torch.cuda.get_device_capability(weight.device) == (12, 0)
        and not torch.cuda.is_current_stream_capturing()
    )


class DraftPackedBf16Linear(CudaF16Linear):
    """Row-major NK BF16 linear using TinyGEMM for small M and TN cuBLAS else."""

    def __init__(
        self,
        weight_nk: torch.Tensor,
        *,
        tinygemm_max_m: int = 8,
    ) -> None:
        if not (
            weight_nk.is_cuda
            and torch.version.hip is None
            and weight_nk.dtype == torch.bfloat16
            and not weight_nk.requires_grad
            and weight_nk.ndim == 2
            and weight_nk.is_contiguous()
            and weight_nk.data_ptr() % 16 == 0
            and torch.cuda.get_device_capability(weight_nk.device) == (12, 0)
            and not torch.cuda.is_current_stream_capturing()
        ):
            raise ValueError(
                "DraftPackedBf16Linear requires contiguous CUDA SM120 BF16 NK weight"
            )
        super().__init__(weight_nk.t())
        self.weight = weight_nk
        self._packed_weight = weight_nk
        self._device = weight_nk.device
        self._out_features = int(weight_nk.shape[0])
        self._in_features = int(weight_nk.shape[1])
        self._tinygemm_max_m = int(tinygemm_max_m)
        self._use_tinygemm = self._tinygemm_max_m > 0 and _try_prime_tinygemm(
            weight_nk.device
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if (
            self._use_tinygemm
            and weight is self._packed_weight
            and self.bias is None
            and input.is_cuda
            and input.device == self._device
            and input.dtype == torch.bfloat16
            and not input.requires_grad
            and input.ndim == 2
            and 1 <= input.shape[0] <= self._tinygemm_max_m
            and input.shape[1] == self._in_features
            and input.is_contiguous()
            and input.data_ptr() % 16 == 0
        ):
            from flashinfer.gemm import tinygemm_bf16

            output = torch.empty(
                (input.shape[0], self._out_features),
                dtype=input.dtype,
                device=input.device,
            )
            tinygemm_bf16(input, weight, output, bias=None, use_pdl=False)
            return output
        return F.linear(input, weight, self.bias)


def _pack_linear(module, expected_shape: tuple[int, int], *, tinygemm_max_m: int):
    if not _is_qualified_bf16_linear(module, expected_shape):
        return None
    source = module.weight
    with torch.no_grad():
        weight_nk = source.contiguous()
    source._rtp_requires_restart_for_update = True
    weight_nk._rtp_requires_restart_for_update = True
    return DraftPackedBf16Linear(weight_nk, tinygemm_max_m=tinygemm_max_m)


def prepare_draft_bf16_projections(model) -> None:
    """Pack qualified Qwen4 MTP draft BF16 projections outside capture."""
    if (
        not getattr(model.config, "is_mtp", False)
        or torch.version.hip is not None
        or torch.cuda.is_current_stream_capturing()
    ):
        return

    # 1. fc_embedding: [2560, 2560] -> TinyGEMM (M<=8) / TN (M>8).
    #    Keep fc_hidden as NN because 4*M >= 32 favors cuBLAS NN on SM120.
    mtp_proj = getattr(model, "mtp_input_projection", None)
    if mtp_proj is not None:
        packed_fc_emb = _pack_linear(
            mtp_proj.fc_embedding, (2560, 2560), tinygemm_max_m=8
        )
        if packed_fc_emb is not None:
            mtp_proj.fc_embedding = packed_fc_emb

    if len(getattr(model, "layers", ())) != 1:
        return
    layer = model.layers[0]

    # 2. Attention o_proj: [2560, q_width] -> TinyGEMM (M<=8) / TN (M>8).
    attn = getattr(layer, "self_attn", None)
    if attn is not None:
        o_proj = getattr(attn, "o_proj", None)
        if o_proj is not None and isinstance(o_proj, CudaF16Linear):
            q_width = int(o_proj.weight.shape[1])
            if q_width in (768, 1536, 3072, 6144):
                packed_o = _pack_linear(o_proj, (2560, q_width), tinygemm_max_m=8)
                if packed_o is not None:
                    attn.o_proj = packed_o

        # 3. Merged QKV + gate + QSA indexer QK projection (TN [N_total, 2560]).
        qkv_proj = getattr(attn, "qkv_proj", None)
        gate_proj = getattr(attn, "gate", None)
        indexer = getattr(attn, "qsa_indexer", None)
        if (
            qkv_proj is not None
            and gate_proj is not None
            and indexer is not None
            and getattr(indexer, "qk_projection", None) is None
            and isinstance(getattr(indexer, "qk_proj", None), torch.Tensor)
            and _is_qualified_bf16_linear(
                qkv_proj, (int(qkv_proj.weight.shape[0]), 2560)
            )
            and _is_qualified_bf16_linear(
                gate_proj, (int(gate_proj.weight.shape[0]), 2560)
            )
        ):
            idx_w = indexer.qk_proj
            qkv_w = qkv_proj.weight
            gate_w = gate_proj.weight
            if (
                idx_w.is_cuda
                and idx_w.device == qkv_w.device == gate_w.device
                and idx_w.dtype == torch.bfloat16
                and not idx_w.requires_grad
                and tuple(idx_w.shape) == (640, 2560)
                and int(qkv_w.shape[0]) in (1280, 2048, 3584, 6656)
                and int(gate_w.shape[0]) in (768, 1536, 3072, 6144)
            ):
                with torch.no_grad():
                    merged = torch.cat(
                        (
                            qkv_w.contiguous(),
                            gate_w.contiguous(),
                            idx_w.contiguous(),
                        ),
                        dim=0,
                    ).contiguous()
                for t in (qkv_w, gate_w, idx_w, merged):
                    t._rtp_requires_restart_for_update = True
                attn._draft_merged_qkv_gate_idx = merged
                attn._draft_merged_widths = (
                    int(qkv_w.shape[0]),
                    int(gate_w.shape[0]),
                    int(idx_w.shape[0]),
                )
                attn._draft_merged_sources = (qkv_proj, gate_proj, indexer)

    # 4. MoE router gate: [expert_num, 2560] -> TinyGEMM (M<=16) / TN (M>16).
    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        router = getattr(mlp, "gate", None)
        if router is not None and isinstance(router, CudaF16Linear):
            expert_num = int(router.weight.shape[0])
            if expert_num > 0 and expert_num % 16 == 0:
                packed_router = _pack_linear(
                    router, (expert_num, 2560), tinygemm_max_m=16
                )
                if packed_router is not None:
                    mlp.gate = packed_router
