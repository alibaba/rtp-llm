"""Isolated paged V3.2 reader for GLM5.4's arbitrary-FP32-scale KV cache."""

import platform
from pathlib import Path
from threading import Lock

import torch


# GPU images present in the pinned legacy wheel. SM90's dispatcher retains
# the existing local-head constraint (64 or 128). SM10x accepts 1 through 128.
_SUPPORTED_CAPABILITIES = {(9, 0), (10, 0), (10, 3), (10, 7)}
_library_lock = Lock()


def load_v32_sparse_decode(num_heads: int):
    # The legacy extension only registers torch.ops.flash_mla_legacy. Keep
    # the platform's existing flash_mla Python module and kernels intact.
    if platform.machine() != "x86_64" or not (torch.version.cuda or "").startswith("13."):
        raise RuntimeError("GLM54_MLA_V32_CACHE=1 requires a CUDA13 x86 language worker")
    capability = torch.cuda.get_device_capability()
    if capability not in _SUPPORTED_CAPABILITIES:
        raise RuntimeError(
            "GLM54_MLA_V32_CACHE=1 requires SM90, SM100, SM103 or SM107"
        )
    if capability == (9, 0) and num_heads not in (64, 128):
        raise RuntimeError("GLM5.4 V32 sparse MLA on SM90 requires 64 or 128 local heads")
    if not 1 <= num_heads <= 128:
        raise RuntimeError("GLM5.4 V32 sparse MLA requires at most 128 local heads")
    library = Path(__file__).with_name("_glm54_flashmla_v32.so").resolve()
    if not library.is_file():
        raise RuntimeError("GLM5.4 FP32-scale MLA requires the CUDA13 x86 V3.2 runtime")
    with _library_lock:
        if str(library) not in torch.ops.loaded_libraries:
            if hasattr(torch.ops.flash_mla_legacy, "sparse_decode_fwd"):
                raise RuntimeError("Another FlashMLA legacy runtime is already loaded")
            torch.ops.load_library(str(library))
    return torch.ops.flash_mla_legacy.sparse_decode_fwd


def run_v32_sparse_decode(
    op, q, kv, indices, metadata, head_dim_v, scale, extra_kv=None, extra_indices=None
):
    output, _, metadata.tile_scheduler_metadata, metadata.num_splits = op(
        q,
        kv,
        indices,
        None,  # topk_length: fixed-width, -1-masked indices
        None,  # attn_sink
        metadata.tile_scheduler_metadata,
        metadata.num_splits,
        extra_kv,
        extra_indices,
        None,  # extra_topk_length
        head_dim_v,
        scale,
        "V32",
        0,  # heads_per_group
    )
    return output
