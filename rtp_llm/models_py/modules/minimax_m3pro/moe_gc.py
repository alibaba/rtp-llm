"""MiniMax M3 Pro decode on the NVFP4 GC MoE backend."""

import os
import weakref
from functools import lru_cache

import torch
import torch.distributed as dist

from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe import (
    _get_validated_world_ep_group,
)
from rtp_llm.models_py.modules.minimax_m3pro.moe import _M3ProNVFP4Executor
from rtp_llm.models_py.modules.minimax_m3pro.moe_pack import pack_m3pro_nvfp4_inputs
from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path


@lru_cache(maxsize=1)
def _gc_api():
    # Select RTP's primary context before the wheel caches its first role graph.
    os.environ["GC_MOE_PRIMARY_CTX"] = "1"
    setup_cutlass_import_path()
    import gc_moe

    return gc_moe


class _GCWorkspace:
    """One model's shared staging area for sequential layers of the same geometry."""

    def __init__(
        self,
        group,
        device,
        experts,
        capacity,
        topk,
        hidden,
        intermediate,
        shared,
        parts,
    ):
        self.buffer = _gc_api().get_symm_buffer_for_gc_moe_nvfp4(
            group,
            experts,
            capacity,
            topk,
            hidden,
            intermediate,
            num_shared_experts=shared,
            activation="swiglu_oai",
        )
        # RTP retires the outer graphs before dropping their model. At process
        # exit the wheel owns CUDA shutdown ordering.
        weakref.finalize(self, self.buffer.destroy).atexit = False
        self.outputs = tuple(
            torch.empty((capacity, hidden), dtype=torch.bfloat16, device=device)
            for _ in range(parts)
        )


class M3ProGCExecutor(_M3ProNVFP4Executor):
    def __init__(self, config, quant_config, weights, *, workspaces):
        self._workspaces = workspaces
        super().__init__(config, quant_config, weights)

    def setup_weights(self, weights):
        self.gc = _gc_api()
        super().setup_weights(weights)

    def _transform_routed(self, l1, l2):
        def pack(triple):
            payload, scale, gsf = triple
            return payload, scale.contiguous().view(torch.int32), gsf

        return self.gc.transform_weights_for_gc_moe_nvfp4(
            pack(l1), pack(l2), activation="swiglu_oai"
        )

    def _setup_runtime(self, intermediate, device, parts):
        cfg = self.cfg
        group = _get_validated_world_ep_group(cfg, dist)
        key = (
            group,
            device,
            cfg.n_routed_experts,
            cfg.max_tokens_per_rank,
            cfg.n_activated_experts,
            cfg.dim,
            intermediate,
            int(self.includes_shared_expert),
            parts,
        )
        if key not in self._workspaces:
            self._workspaces[key] = _GCWorkspace(*key)
        workspace = self._workspaces[key]
        self.buffer, self.outputs = workspace.buffer, workspace.outputs
        # RTP warms each graph bucket eagerly, binding these persistent outputs
        # and this layer's weight addresses before capture.
        self.output = self.outputs[0]

    def _launch(self, output, l1, l2, alpha, limit):
        self.gc.nvfp4_nvfp4_gc_moe(
            output,
            l1,
            l2,
            self.buffer,
            **self._shared_weights,
            recipe=(1, 1, 16),
            shared_recipe=(1, 1, 32),
            activation="swiglu_oai",
            activation_alpha=alpha,
            activation_clamp=limit,
            fast_math=True,
        )

    def _stage_inputs(self, x, topk_weights, topk_ids):
        if x.shape[0] > self.cfg.max_tokens_per_rank:
            raise ValueError("M3Pro decode rows exceed the configured GC MoE capacity")
        shared_m = (
            self._shared_block_m(x.shape[0])
            if self.includes_shared_expert and x.shape[0]
            else 0
        )
        pack_m3pro_nvfp4_inputs(
            x,
            topk_weights,
            topk_ids,
            self.buffer,
            gc_decode=True,
            shared_block_m=shared_m,
        )


class M3ProGCSEExecutor(M3ProGCExecutor):
    includes_shared_expert = True

    def _transform_shared(self, l1, l2):
        def pack(pair):
            payload, ue8m0 = pair
            return payload.contiguous(), ue8m0.clamp_min(1).contiguous().view(
                torch.int32
            )

        return self.gc.transform_weights_for_gc_moe_nvfp4(
            pack(l1), pack(l2), activation="swiglu_oai"
        )

    def _shared_block_m(self, rows):
        buf = self.buffer
        _, shared_m = self.gc.get_block_m_for_gc_moe_nvfp4(
            self.cfg.ep_size,
            buf.num_experts,
            buf.num_max_tokens_per_rank,
            rows,
            buf.num_topk,
        )
        return shared_m
