"""V4 Flash MXFP4 MegaMoE with model-owned symmetric workspace."""

import importlib
import os

import torch

from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_deepep_fp4 import (
    PpuDeepEPFP4Strategy,
    take_raw_routed_mxfp4_weights,
)


class PpuMegaMoEResources:
    """One serial workspace shared by this model's routed expert layers."""

    def __init__(self):
        self._key = self.buffer = self.hierarchy = None

    def bind(self, cfg, wrapper, module):
        import torch.distributed as dist

        group = dist.group.WORLD
        if (
            group is None
            or dist.get_world_size(group) != cfg.ep_size
            or dist.get_rank(group) != cfg.ep_rank
        ):
            raise RuntimeError("MegaMoE must use the engine's EP WORLD group")
        cap = wrapper.ll_num_max_token_per_rank
        if cfg.ep_size > 8:
            logical = wrapper.config.ll_num_max_token
            if logical <= 0:
                raise ValueError("MegaMoE requires a positive decode token capacity")
            logical = (logical + cfg.tp_size - 1) // cfg.tp_size
            transport = os.environ.get("DSV4_PPU_MEGAMOE_TRANSPORT", "collective")
            exact = (
                cfg.ep_size == 16
                and cfg.tp_size == 1
                and transport == "collective"
                and os.environ.get("DSV4_PPU_EP16_EXACT_CAPACITY", "0") == "1"
            )
            cap = min(
                cap,
                (
                    logical
                    if (transport == "sparse" or exact)
                    else ((logical + 15) // 16) * 16
                ),
            )
        key = (id(group), cfg.n_routed_experts, cap, 8, cfg.dim, cfg.moe_inter_dim)
        if self.buffer is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "MegaMoE requires an eager warmup before graph capture"
                )
            experts = cfg.n_routed_experts
            if cfg.ep_size > 8:
                from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_mega_hierarchy import (
                    PpuMegaMoEHierarchy,
                )

                self.hierarchy = PpuMegaMoEHierarchy(cfg, cap)
                group, experts = self.hierarchy.local_group, self.hierarchy.experts
                cap *= self.hierarchy.nodes
            self.buffer = module.get_symm_buffer_for_mega_moe(
                group, experts, cap, 8, cfg.dim, cfg.moe_inter_dim
            )
            self._key = key
        elif self._key != key:
            raise RuntimeError(
                "MegaMoE layers cannot share different workspace layouts"
            )
        return self.buffer


class PpuMegaMoEFP4Strategy(PpuDeepEPFP4Strategy):
    """EP8 MegaMoE, with hierarchical RDMA transport for EP16/EP32."""

    name = "ppu_mega_moe_fp4"

    @classmethod
    def can_handle(cls, cfg):
        return (
            super().can_handle(cfg)
            and cfg.ep_size in (8, 16, 32)
            and cfg.tp_size == 1
            and (
                cfg.dim,
                cfg.moe_inter_dim,
                cfg.n_routed_experts,
                cfg.n_activated_experts,
            )
            == (4096, 2048, 256, 6)
        )

    def __init__(self, cfg, *, resources, module_name="deep_gemm_mega", **kwargs):
        kwargs.setdefault("output_dtype", torch.bfloat16)
        if kwargs["output_dtype"] != torch.bfloat16:
            raise ValueError("PPU MegaMoE currently requires BF16 routed output")
        super().__init__(cfg, **kwargs)
        if module_name != "deep_gemm_mega":
            raise ValueError("MegaMoE package must be deep_gemm_mega")
        m = importlib.import_module(module_name)
        fns = (
            m.get_symm_buffer_for_mega_moe,
            m.transform_weights_for_mega_moe,
            m.mega_moe_pre_dispatch,
            m.fp4_fp4_mega_moe,
        )
        if not all(callable(f) for f in fns):
            raise RuntimeError(
                "PPU MegaMoE requires a DeepGEMM build with the MegaMoE API"
            )
        self._mega, self._resources, self._sym = m, resources, None

    def setup_weights(self, layer_weights):
        w13, s13, w2, s2 = take_raw_routed_mxfp4_weights(self.cfg, layer_weights)
        p13, p2 = self._mega.transform_weights_for_mega_moe(
            (w13, s13.view(torch.uint8)), (w2, s2.view(torch.uint8))
        )
        for name, value in zip(("_w13", "_s13", "_w2", "_s2"), (*p13, *p2)):
            self.register_buffer(name, value, persistent=False)

    def forward(self, x, weights, indices, *, active_token_mask=None):
        from rtp_llm.models_py.kernels.ppu.attention.ppu_topk_padding import (
            pad_inactive_routes,
        )

        if self._sym is None:
            self._sym = self._resources.bind(self.cfg, self._bind_wrapper(), self._mega)
        route_ids, route_w = (
            (indices.contiguous(), weights.contiguous())
            if indices.shape[1] == 8
            else pad_inactive_routes(indices, weights, 8)
        )
        n = x.shape[0]
        h = self._resources.hierarchy if self.cfg.ep_size > 8 else None
        if h is not None:
            x, route_w, route_ids = h.dispatch(x, route_w, route_ids, active_token_mask)
            active_token_mask = None
        self._mega.mega_moe_pre_dispatch(
            x.contiguous(),
            route_ids,
            route_w,
            sym_buffer=self._sym,
            active_token_mask=active_token_mask,
        )
        y = torch.empty_like(x, dtype=torch.bfloat16)
        sched = (
            {
                "expected_m": max(
                    1, n * self.cfg.n_activated_experts // self.cfg.n_local_experts + 1
                )
            }
            if h is not None
            else {}
        )
        self._mega.fp4_fp4_mega_moe(
            y,
            (self._w13, self._s13),
            (self._w2, self._s2),
            self._sym,
            activation_clamp=(
                self.cfg.swiglu_limit if self.cfg.swiglu_limit > 0 else None
            ),
            preserve_bf16=True,
            fuse_reduce=False,
            **sched,
        )
        return h.combine(y, n) if h is not None else y
