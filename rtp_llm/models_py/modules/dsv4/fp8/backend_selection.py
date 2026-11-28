"""Device-stable selection for DSv4 attention and projection implementations."""

from functools import cache
from typing import Optional

import torch

from rtp_llm.device.device_type import is_cuda
from rtp_llm.models_py.utils.arch import is_sm120


@cache
def _is_cuda_runtime() -> bool:
    return is_cuda()


def cuda_device_index(device: torch.device) -> Optional[int]:
    if device.type != "cuda" or not _is_cuda_runtime():
        return None
    # Never cache the alias: current_device can change between model warmups.
    return device.index if device.index is not None else torch.cuda.current_device()


def validate_execution_providers(
    device: torch.device, *, model_name: str = "DeepSeek-V4"
) -> None:
    """Validate required execution providers on the selected device."""
    index = cuda_device_index(device)
    if index is not None and is_sm120(torch.device("cuda", index)):
        _validate_execution_providers(index, model_name)


@cache
def _validate_execution_providers(index: int, model_name: str = "DeepSeek-V4") -> None:
    # Imported here: provider modules load only on SM120 workers.
    from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
        sparse_mla_available,
    )
    from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.flashinfer_grouped_fp4 import (
        flashinfer_eager_fp4_available,
        flashinfer_graph_fp4_available,
    )
    from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
        has_deepgemm_grouped_fp8_fp4_kernel,
    )

    device = torch.device("cuda", index)
    try:
        import deep_gemm
    except (ImportError, AttributeError, OSError, RuntimeError):
        deep_gemm = None

    missing = [
        name
        for name, available in (
            (
                "the SM120 DeepGEMM operations",
                deep_gemm is not None
                and all(
                    callable(getattr(deep_gemm, sym, None))
                    for sym in (
                        "fp8_gemm_nt",
                        "fp8_einsum",
                        "tf32_hc_prenorm_gemm",
                        "fp8_fp4_mqa_logits",
                        "fp8_fp4_paged_mqa_logits",
                        "get_paged_mqa_logits_metadata",
                    )
                ),
            ),
            ("the SM120 sparse MLA operation", sparse_mla_available()),
            (
                "the FlashInfer eager grouped FP4 operations",
                flashinfer_eager_fp4_available(device),
            ),
            (
                "the SM120 graph MoE operation and workspace API",
                flashinfer_graph_fp4_available(device),
            ),
            (
                "the SM120 grouped FP8×FP4 decode operation",
                has_deepgemm_grouped_fp8_fp4_kernel(device),
            ),
        )
        if not available
    ]
    if missing:
        raise RuntimeError(
            f"{model_name} on SM120 requires the x86 CUDA 13 RTP-LLM build; "
            "this environment lacks " + ", ".join(missing)
        )
