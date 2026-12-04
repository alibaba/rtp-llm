"""RDMA collectives around node-local MegaMoE symmetric memory."""

import os
import socket

import torch
import torch.distributed as dist
import triton

from rtp_llm.models_py.kernels.ppu.moe.ppu_mega_transport import (
    pack_tokens,
    sum_contributions,
    unpack_tokens,
)


class PpuMegaMoEHierarchy:
    LOCAL_SIZE = 8

    def __init__(self, cfg, capacity):
        ls = self.LOCAL_SIZE
        n = self.nodes = cfg.ep_size // ls
        self.node, self.capacity = cfg.ep_rank // ls, capacity
        self.experts = cfg.n_routed_experts // n
        hosts = [None] * cfg.ep_size
        dist.all_gather_object(hosts, socket.gethostname())
        groups = [hosts[i : i + ls] for i in range(0, cfg.ep_size, ls)]
        if any(len(set(g)) != 1 for g in groups) or len({g[0] for g in groups}) != n:
            raise RuntimeError(
                "MegaMoE requires contiguous groups of eight ranks on distinct hosts"
            )
        for i in range(n):
            g = dist.new_group(list(range(i * ls, (i + 1) * ls)))
            if i == self.node:
                self.local_group = g
        for lr in range(ls):
            g = dist.new_group(list(range(lr, cfg.ep_size, ls)))
            if cfg.ep_rank % ls == lr:
                self.cross_group = g
        dev, rows = torch.device("cuda", torch.cuda.current_device()), capacity * n
        d, w = cfg.dim, cfg.dim // 2 + 12
        self.dim, self.words = d, w
        alloc = lambda shape, dt=torch.bfloat16: torch.empty(
            shape, dtype=dt, device=dev
        )
        self.packet, self.packets = alloc((capacity, w), torch.int32), alloc(
            (rows, w), torch.int32
        )
        self.recv_x, self.parts, self.reduced = (
            alloc((rows, d)),
            alloc((rows, d)),
            alloc((capacity, d)),
        )
        self.recv_ids, self.recv_weights = alloc((rows, 8), torch.int64), alloc(
            (rows, 8), torch.float32
        )
        self.local_ids = torch.empty_like(self.recv_ids)
        self.local_weights = torch.empty_like(self.recv_weights)
        transport = os.environ.get("DSV4_PPU_MEGAMOE_TRANSPORT", "collective")
        if transport not in ("collective", "sparse"):
            raise ValueError("MegaMoE transport must be collective or sparse")
        self.sparse = None
        if transport == "sparse":
            if cfg.ep_size != 32 or cfg.tp_size != 1:
                raise ValueError("Sparse MegaMoE transport supports TP1 EP32 only")
            from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_mega_sparse import (
                SparseHierarchy,
            )

            self.sparse = SparseHierarchy(self, capacity)

    def dispatch(self, x, weights, indices, active_token_mask):
        count = x.shape[0]
        if (
            count > self.capacity
            or indices.shape != (count, 8)
            or weights.shape != indices.shape
        ):
            raise ValueError(
                "MegaMoE hierarchical input exceeds its fixed dispatch layout"
            )
        if self.sparse is not None:
            self.sparse.start(x, weights, indices, active_token_mask)
            self.sparse.dispatch_exchange.finish()
            received, ids, scores = self.sparse.unpack()
            return received, scores, ids
        c, d, w, p2 = (
            self.capacity,
            self.dim,
            self.words,
            triton.next_power_of_2(self.dim),
        )
        pack_tokens[(c,)](
            x,
            indices,
            weights,
            active_token_mask,
            self.packet,
            count,
            d,
            w,
            active_token_mask is not None,
            p2,
            num_warps=4,
        )
        dist.all_gather_into_tensor(self.packets, self.packet, group=self.cross_group)
        unpack_tokens[(c * self.nodes,)](
            self.packets,
            self.recv_x,
            self.recv_ids,
            self.recv_weights,
            self.local_ids,
            self.local_weights,
            d,
            w,
            self.node * self.experts,
            self.experts,
            p2,
            num_warps=4,
        )
        return self.recv_x, self.local_weights, self.local_ids

    def combine(self, y, count):
        if self.sparse is not None:
            return self.sparse.finish(y, count)
        dist.all_to_all_single(self.parts, y, group=self.cross_group)
        size = self.capacity * self.dim
        sum_contributions[(triton.cdiv(size, 256),)](
            self.parts, self.reduced, size, self.nodes, 256, num_warps=4
        )
        return self.reduced[:count]
