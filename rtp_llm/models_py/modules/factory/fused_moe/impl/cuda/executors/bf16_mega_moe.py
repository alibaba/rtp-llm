"""DeepGEMM ``bf16_mega_moe`` fused expert executor.

The BF16 twin of :class:`MegaMoeExecutor`. Everything that is not about
quantization -- the symmetric-memory buffer, its single-layer sharing, the
capacity checks, JIT warmup, and the "every rank must enter the kernel" rule --
is inherited; only four things differ:

* the dispatch carries BF16 activations, so the symmetric buffer is sized for
  ``mma_type="bf16xbf16"`` and the input pack is a plain copy with no
  per-token scale;
* ``transform_weights_for_mega_moe`` takes and returns bare weight tensors
  rather than ``(weight, scale)`` pairs: for BF16 it interleaves L1 (W13) and
  returns L2 (W2) unchanged;
* the intermediate width needs no FP4-block padding -- the kernel's L2 K
  dimension is the intermediate itself and its ``block_k`` for BF16 is 64, so
  the checkpoint's 640 is already legal;
* ``deep_gemm.bf16_mega_moe`` replaces ``fp8_fp4_mega_moe``.

Memory & RL Refit contract:
* Raw ``W.moe_w1`` (W13) is popped and retired during initialization through
  :func:`resident_init_tensors`, so only the transformed ``_mega_l1_w`` stays
  resident in HBM (zero duplicate W13 copy during rollout or serving).
* ``W.moe_w2`` (W2) is kept untouched in ``layer_weights`` because DeepGEMM's
  BF16 transform returns W2 with identical storage; normal in-place dict Refit
  updates it directly.
* For RL Refit (both ``sleep_level=0`` and ``sleep_level=2``), this executor
  registers a streaming :class:`RefitTarget` writer for ``W.moe_w1`` using a
  weak owner reference, transforming each incoming W13 on the fly and copying
  it into ``_mega_l1_w`` in place so captured CUDA Graphs keep their addresses.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import torch

from rtp_llm.model_loader.model_weight_info import register_refit_target
from rtp_llm.model_loader.rl_vmm import register_compute_reader
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.input_packer import (
    MegaMoEInputPacker,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.warmup_sync import (
    sync_cuda_graph_warmup_ranks,
)
from rtp_llm.resident_weights import resident_init_tensors
from rtp_llm.utils.model_weight import W

from .fp8_fp4_base import split_moe_w13_gate_up
from .mega_moe import MegaMoeExecutor


class Bf16MegaMoEInputPacker(MegaMoEInputPacker):
    """Copy BF16 tokens and routing straight into the symmetric buffer."""

    name = "bf16"

    def pack(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        buf,
        tokens: int,
    ) -> None:
        if x.dtype != torch.bfloat16:
            raise ValueError(
                f"BF16 MegaMoE dispatch requires bfloat16 activations, got {x.dtype}"
            )
        buf.x[:tokens].copy_(x)
        buf.topk_idx[:tokens].copy_(indices)
        buf.topk_weights[:tokens].copy_(weights)


class Bf16MegaMoeExecutor(MegaMoeExecutor):
    mma_type = "bf16xbf16"
    use_fp8_dispatch = False

    @staticmethod
    def _intermediate_size(cfg) -> int:
        # No FP4 block alignment to satisfy: the BF16 kernel's block_k is 64 and
        # the checkpoint intermediate (640 for Qwen3.8-Flash-Next) divides it.
        return int(cfg.moe_inter_dim)

    @property
    def supports_gate_pack(self) -> bool:
        # The fused gate packer writes the FP8 per-token scale plane, which the
        # BF16 buffer does not have.
        return False

    @classmethod
    def check_conditions(cls, checker: Any, config) -> None:
        from rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver import (
            MoeConfigResolver,
        )

        from .mega_moe import _mega_moe_available

        checker.check(MoeConfigResolver().get_quant_method(config) is None)
        checker.check(config.ep_size > 1)
        checker.check(config.world_size == config.ep_size)
        checker.check(config.world_rank == config.ep_rank)
        checker.check(_mega_moe_available("bf16_mega_moe"))

    def _transform_routed_weights(
        self, layer_weights: Dict, deep_gemm, inter: int
    ) -> torch.device:
        """Retire raw W13 into the interleaved MegaMoE layout; keep W2 in place."""
        cfg = self.cfg
        group = (
            f"bf16.mega_moe.routed:e{cfg.n_local_experts}:d{cfg.dim}"
            f":i{inter}:w1_{cfg.moe_w1_layout}"
        )
        w2 = layer_weights[W.moe_w2]
        if w2.dtype != torch.bfloat16:
            raise ValueError(f"BF16 MegaMoE requires bfloat16 W.moe_w2, got {w2.dtype}")
        (l1_w,) = resident_init_tensors(
            layer_weights,
            transform_key=group,
            output_names=(f"{group}.l1_w",),
            consumed_names=(W.moe_w1,),
            builder=lambda: self._build_routed_l1(layer_weights, deep_gemm, inter),
        )
        self._mega_l1_w = l1_w
        self._mega_l1_sf = None
        self._mega_l2_w = w2
        self._mega_l2_sf = None
        register_compute_reader(
            layer_weights,
            f"{group}.l1_w",
            owner=self,
            reader=lambda owner: owner._mega_l1_w,
        )
        register_refit_target(
            layer_weights,
            W.moe_w1,
            owner=self,
            reader=lambda owner: owner._mega_l1_w,
            writer=Bf16MegaMoeExecutor._refit_l1,
        )
        return self._mega_l1_w.device

    def get_eplb_weights(self) -> tuple[torch.Tensor, ...]:
        return (self._mega_l1_w, self._mega_l2_w)

    def _build_routed_l1(self, layer_weights: Dict, deep_gemm, inter: int):
        w13 = layer_weights.pop(W.moe_w1)
        w2 = layer_weights[W.moe_w2]
        if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            raise ValueError(
                "BF16 MegaMoE requires bfloat16 routed weights, got "
                f"{w13.dtype} and {w2.dtype}"
            )
        l1_w = self._derive_l1(deep_gemm, w13, w2, inter)
        del w13
        return (l1_w,)

    def _derive_l1(
        self, deep_gemm, w13: torch.Tensor, w2: torch.Tensor, inter: int
    ) -> torch.Tensor:
        """Transform raw EP-sliced W13 into the MegaMoE interleaved layout.

        Shared by cold initialization and streaming RL Refit (handles both
        ``gate_up`` and ``up_gate`` layouts) and verifies DeepGEMM leaves W2
        with identical storage/layout so ``W.moe_w2`` stays on the standard
        in-place dictionary update path.
        """
        if self.cfg.moe_w1_layout != "gate_up":
            gate_w, up_w = split_moe_w13_gate_up(w13, inter, self.cfg.moe_w1_layout)
            w13 = torch.cat((gate_w, up_w), dim=-2)
            del gate_w, up_w
        l1_w, l2_out = deep_gemm.transform_weights_for_mega_moe(w13, w2)
        if (
            l2_out.untyped_storage().data_ptr() != w2.untyped_storage().data_ptr()
            or l2_out.storage_offset() != w2.storage_offset()
            or tuple(l2_out.shape) != tuple(w2.shape)
            or tuple(l2_out.stride()) != tuple(w2.stride())
        ):
            raise RuntimeError(
                "DeepGEMM BF16 transform_weights_for_mega_moe unexpectedly modified W2 layout; "
                "cannot keep W.moe_w2 on the direct in-place update path"
            )
        return l1_w

    def _make_input_packer(self):
        return Bf16MegaMoEInputPacker()

    @staticmethod
    @torch.inference_mode()
    def _refit_l1(executor: "Bf16MegaMoeExecutor", new_w13: torch.Tensor) -> None:
        """Transform incoming W13 on the fly and copy into ``_mega_l1_w`` in place.

        Runs on the active receiver CUDA stream before the producer ACK fence so
        borrowed IPC inputs are fully consumed before release, and preserves the
        virtual address captured by decode CUDA Graphs.
        """
        import deep_gemm

        target = executor._mega_l1_w
        if new_w13.dtype != target.dtype:
            raise ValueError(
                f"BF16 MegaMoE W.moe_w1 refit dtype mismatch: {new_w13.dtype} != {target.dtype}"
            )
        if new_w13.device != target.device:
            new_w13 = new_w13.to(target.device)
        pointer_before = target.data_ptr()
        fresh_l1 = executor._derive_l1(
            deep_gemm,
            new_w13,
            executor._mega_l2_w,
            executor._intermediate_size(executor.cfg),
        )
        if (
            tuple(fresh_l1.shape) != tuple(target.shape)
            or fresh_l1.dtype != target.dtype
        ):
            raise RuntimeError(
                "BF16 MegaMoE refit changed the routed L1 weight layout "
                f"({tuple(target.shape)} {target.dtype} -> {tuple(fresh_l1.shape)} "
                f"{fresh_l1.dtype}); the captured decode graph cannot follow it"
            )
        target.copy_(fresh_l1)
        del fresh_l1
        if target.data_ptr() != pointer_before:
            raise RuntimeError("BF16 MegaMoE refit moved resident _mega_l1_w buffer")
        logging.debug(
            "bf16_mega_moe refit refreshed W13 in place (layer=%s, shape=%s)",
            executor.cfg.layer_id,
            tuple(target.shape),
        )

    def _launch(self, y: torch.Tensor, tokens: int, device: torch.device) -> None:
        import deep_gemm

        sync_cuda_graph_warmup_ranks(
            f"moe.bf16_mega_moe.layer{self.cfg.layer_id}.before_deepgemm",
            device,
        )
        deep_gemm.bf16_mega_moe(
            y,
            self._mega_l1_w,
            self._mega_l2_w,
            self._mega_buf,
            activation="swiglu",
            activation_clamp=(
                self.cfg.swiglu_limit if self.cfg.swiglu_limit > 0 else None
            ),
            # Fixed at build time, so it does not affect batch invariance; it
            # moves the result by ~1e-7 relative and under 2% of the runtime.
            fast_math=True,
        )
