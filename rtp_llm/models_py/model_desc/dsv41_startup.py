"""V4.1 startup inventory for resources outside the module tree."""

import sys

import torch

from rtp_llm.utils.model_startup import iter_tensor_values


def iter_v41_extra_tensors(model):
    store = getattr(model, "_shared_runtime_buffers", None)
    if store is not None:
        yield from iter_tensor_values("shared_runtime", vars(store))
    hashes = getattr(model, "_engram_hash_state", None)
    if hashes is not None:
        yield from iter_tensor_values("engram.hash", hashes._device_buffers)
    if model.v4 is not None:
        for index, layer in enumerate(model.v4.layers):
            engram = getattr(layer, "engram", None)
            host = getattr(engram, "embed_tokens", None)
            # These Torch CUDA views map registered host RAM. The allocator
            # reports them as external; they must never be moved onto the GPU.
            yield from iter_tensor_values(
                f"engram.{index}.host_uva", getattr(host, "_uva", None)
            )
            moe = getattr(getattr(layer, "ffn", None), "_moe", None)
            runner = getattr(moe, "_shared_executor", None)
            fast = getattr(runner, "_fast_path", None)
            workspace = getattr(fast, "_workspace", None)
            if workspace is not None:
                yield from iter_tensor_values(f"shared_expert.{index}", vars(workspace))
    chunked = sys.modules.get(
        "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer"
    )
    if chunked is not None:
        device = getattr(model, "_startup_device_str", None)
        for key, tensor in chunked._FINAL_OUT_CACHE.items():
            if device is not None and tensor.device == torch.device(device):
                yield f"moe.final_output.{key}", tensor
