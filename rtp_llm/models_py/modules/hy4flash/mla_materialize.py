"""Fused MLA K/V materialization (P2 of the glue-elimination plan).

The eager ``_expand_kv`` tail costs three separate materializing ops per
layer-forward — the head-broadcast ``torch.cat([k_nope, k_rope_h])``
(CatArrayBatchedCopy, the largest glue kernel at the pre-Flip trace),
the consumer's ``key.float()`` widen (an unrolled direct_copy), and the
value tensor's implicit ``.contiguous()`` inside matmul — 24 glue
launches/step at the hack8 baseline. This module replaces the whole
chain with ONE Triton launch producing, directly:
  * key32  [B, H, K, nope + rope] fp32 contiguous — the consumer's
    ``key.float()`` becomes an identity (no copy);
  * value_c [B, H, K, v] bf16 contiguous — matmul's internal
    materialization disappears.

BIT-EXACT by construction: the kernel does ZERO arithmetic — pure
load / bf16→fp32 widen (exact) / store. The downstream operands are
bit-identical and identically laid out vs the eager chain (validated by
probe at both layer geometries, K = 544/512/4096; see the plan's P2
card). Strides are runtime parameters: the einsum outputs are logical
[B,H,K,D] views over [B,K,H,D] memory (measured strides
(K*H*D, D, H*D, 1)) and the kernel addresses that layout generically.

Graph-capture safety: shapes freeze at the capture bucket (K from the
host read width), grid from Python ints, JIT on the engine's
pre-capture warmup (the fused-kv-write lifecycle precedent).
"""

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _hy4_kv_materialize_kernel(
        kn_ptr,  # bf16, logical [B, H, K, NOPE] (any [B,K,H,*] strides)
        rope_ptr,  # bf16, [B, K, ROPE]
        v_ptr,  # bf16, logical [B, H, K, V]
        key32_ptr,  # fp32 out, contiguous [B, H, K, NOPE + ROPE]
        vout_ptr,  # bf16 out, contiguous [B, H, K, V]
        K,
        kn_sB,
        kn_sK,
        kn_sH,
        rope_sB,
        rope_sK,
        v_sB,
        v_sK,
        v_sH,
        H: tl.constexpr,
        NOPE: tl.constexpr,
        ROPE: tl.constexpr,
        V: tl.constexpr,
        QK: tl.constexpr,  # NOPE + ROPE
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # grid: (cdiv(K, BLOCK_K), B*H) — keeps 1M K on grid.x (limit 2^31-1)
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        kmask = offs_k < K
        offs_d = tl.arange(0, BLOCK_D)

        # -- k_nope tile [BLOCK_K, NOPE] --
        nmask = offs_d < NOPE
        kn_base = b * kn_sB + h * kn_sH
        kn_ptrs = kn_ptr + kn_base + offs_k[:, None] * kn_sK + offs_d[None, :]
        n = tl.load(kn_ptrs, mask=kmask[:, None] & nmask[None, :], other=0.0)

        # -- k_rope tile [BLOCK_K, ROPE] (head-independent) --
        rmask = offs_d < ROPE
        r_ptrs = rope_ptr + b * rope_sB + offs_k[:, None] * rope_sK + offs_d[None, :]
        r = tl.load(r_ptrs, mask=kmask[:, None] & rmask[None, :], other=0.0)

        # -- value tile [BLOCK_K, V] --
        vmask = offs_d < V
        v_base = b * v_sB + h * v_sH
        v_ptrs = v_ptr + v_base + offs_k[:, None] * v_sK + offs_d[None, :]
        vv = tl.load(v_ptrs, mask=kmask[:, None] & vmask[None, :], other=0.0)

        # -- stores: contiguous [B, H, K, *] outputs; pure widen, zero
        # arithmetic — bit-exact vs the eager cat + .float() chain.
        out_base = (b * H + h) * K + offs_k[:, None]
        key_ptrs = key32_ptr + out_base * QK + offs_d[None, :]
        tl.store(key_ptrs, n.to(tl.float32), mask=kmask[:, None] & nmask[None, :])
        rope_ptrs = key32_ptr + out_base * QK + NOPE + offs_d[None, :]
        tl.store(rope_ptrs, r.to(tl.float32), mask=kmask[:, None] & rmask[None, :])
        vo_ptrs = vout_ptr + out_base * V + offs_d[None, :]
        tl.store(vo_ptrs, vv, mask=kmask[:, None] & vmask[None, :])


def _can_materialize(
    k_nope: torch.Tensor, value: torch.Tensor, k_rope: torch.Tensor
) -> bool:
    """Gate: CUDA + no-grad + all-bf16 + unit inner strides + consistent
    geometry. Every gate-miss (oracle caches with grad, CPU tensors,
    future fp32-rope pools) keeps the eager body verbatim."""
    if not _HAS_TRITON or torch.is_grad_enabled():
        return False
    for t in (k_nope, value, k_rope):
        if not t.is_cuda or t.dtype != torch.bfloat16:
            return False
    if k_nope.dim() != 4 or value.dim() != 4 or k_rope.dim() != 3:
        return False
    if k_nope.stride(3) != 1 or value.stride(3) != 1 or k_rope.stride(2) != 1:
        return False
    B, H, K, _ = k_nope.shape
    if value.shape != (B, H, K, value.shape[3]):
        return False
    if k_rope.shape[:2] != (B, K):
        return False
    return K > 0


def materialize_kv(
    k_nope: torch.Tensor, value: torch.Tensor, k_rope: torch.Tensor
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """(key32 [B,H,K,qk] fp32 contiguous, value_c [B,H,K,v] bf16
    contiguous) in ONE launch, or (None, None) on any gate-miss — the
    caller keeps its eager tail then."""
    if not _can_materialize(k_nope, value, k_rope):
        return None, None
    B, H, K, nope = k_nope.shape
    rope = k_rope.shape[2]
    v = value.shape[3]
    key32 = torch.empty(
        (B, H, K, nope + rope), dtype=torch.float32, device=k_nope.device
    )
    vout = torch.empty((B, H, K, v), dtype=torch.bfloat16, device=k_nope.device)
    BLOCK_K = 64
    grid = (triton.cdiv(K, BLOCK_K), B * H)
    _hy4_kv_materialize_kernel[grid](
        k_nope,
        k_rope,
        value,
        key32,
        vout,
        K,
        k_nope.stride(0),
        k_nope.stride(2),
        k_nope.stride(1),
        k_rope.stride(0),
        k_rope.stride(1),
        value.stride(0),
        value.stride(2),
        value.stride(1),
        H=H,
        NOPE=nope,
        ROPE=rope,
        V=v,
        QK=nope + rope,
        BLOCK_K=BLOCK_K,
        BLOCK_D=triton.next_power_of_2(max(nope, rope, v)),
        num_warps=4,
    )
    return key32, vout
