"""Hy4-flash 3D M-RoPE with one frequency table per layer type.

Reference (modeling_hy_v4_flash.py, transformers PR #50903):
  * position ids arrive as [3, B, S] (t/h/w planes); text-only steps use the
    same positions on all three planes.
  * inv_freq: 1 / base^(2i/d) over the rope slice d (=qk_rope_head_dim, 64).
  * recomposition: the t plane's h/w slots are overwritten with the h/w
    planes' values at the interleaved slot positions
    (idx = 1..(section*3) step 3 and 2..(section*3) step 3), then the
    frequency tensor is duplicated via cat (duplicated-halves layout).
  * the rotation is INTERLEAVED (``rotate_half`` on even/odd lanes, "glm
    rope style"): pairs (2i, 2i+1) share frequency i; the duplicated-halves
    cos/sin are folded to the interleaved layout in ``apply_hy4_rope``
    (first half + repeat_interleave(2)), the rotation runs in fp32 and
    casts back — exactly the reference ``apply_rotary_pos_emb`` numerics.
    The checkpoint config carries ``mrope_interleaved=True`` for both
    layer types; the original half-split transcription was a misreading of
    the qwen3_vl inheritance chain (review 2026-11-19, P0).
  * sliding layers use base 1e4, indexed layers 1e7.
"""

from typing import Dict

import torch


class Hy4Rope:
    def __init__(self, args):
        self.section = list(args.mrope_section)
        if sum(self.section) * 2 != args.qk_rope:
            raise ValueError(
                f"hy4 mrope section {self.section} must sum to rope dim/2 "
                f"({args.qk_rope // 2})"
            )
        self.tables: Dict[str, torch.Tensor] = {}
        for layer_type, base in (
            ("indexed_attention", args.rope_theta_indexed),
            ("sliding_attention", args.rope_theta_sliding),
        ):
            dim = args.qk_rope
            inv = 1.0 / (
                base
                ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim)
            )
            self.tables[layer_type] = inv
        # Per-(layer_type, device) cached copies — see ``_inv_for``.
        self._device_tables: Dict[tuple, torch.Tensor] = {}
        # P6: the per-lane mrope plane ids for the fused cos_sin kernel
        # (the _recompose layout, materialized once per device).
        self._plane_ids: torch.Tensor | None = None

    def _recompose(self, freq: torch.Tensor) -> torch.Tensor:
        """freq: [3, B, S, dim/2] -> [B, S, dim] interleaved pairs layout."""
        freqs_thw = freq[0]
        for plane, offset in enumerate((1, 2), start=1):
            length = self.section[plane] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[plane][..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

    def cos_sin(
        self,
        position_ids: torch.Tensor,
        layer_type: str,
        *,
        allow_broadcast: bool = False,
    ) -> tuple:
        """position_ids [3, B, S] (or [B, S] broadcast to 3 planes) ->
        (cos, sin) each [B, S, qk_rope].

        P6: the kernel-eligible geometry takes ONE Triton launch
        (``_rope_cos_sin_fused`` — element-wise libdevice cos/sin on the
        identical fp32 products, bit-exact); gate misses keep the eager
        table-rebuild chain below."""
        fused = _rope_cos_sin_fused(
            self, position_ids, layer_type, allow_broadcast=allow_broadcast
        )
        if fused is not None:
            return fused
        if position_ids.dim() == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        inv = self._inv_for(layer_type, position_ids.device)
        freqs = position_ids[..., None].float() * inv
        freq = self._recompose(freqs)
        return freq.cos(), freq.sin()

    def _inv_for(self, layer_type: str, device: torch.device) -> torch.Tensor:
        """Device-resident inv-freq, moved ONCE per (layer_type, device).

        The tables are immutable after init; a per-call ``.to(device)`` is a
        pageable H2D copy on EVERY layer of EVERY step (42 pageable H2D
        events in the fused perf timeline) and is illegal inside CUDA graph
        capture. The one-time move happens during the engine's eager
        datatype-probe forward, which always precedes capture
        (CudaGraphRunner::initCapture runs the probe before the first
        capture); the cached copy makes every later call a no-op lookup.
        CPU tensors (the module oracle path) keep using the host table.
        """
        key = (layer_type, device)
        if key not in self._device_tables:
            self._device_tables[key] = self.tables[layer_type].to(device)
        return self._device_tables[key]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Interleaved half rotation (reference ``rotate_half``: "glm rope style").

    Pairs (2i, 2i+1) — NOT the half-split (i, i+d/2) NeoX pairing.
    """
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _interleave_dup_halves(t: torch.Tensor) -> torch.Tensor:
    """duplicated-halves [.., D] -> interleaved [.., D] (freq i at 2i and 2i+1).

    The reference does this inside ``apply_rotary_pos_emb``:
    ``cos[..., : D // 2].repeat_interleave(2, dim=-1)``.
    """
    return t[..., : t.shape[-1] // 2].repeat_interleave(2, dim=-1)


def apply_hy4_rope(
    q_rot: torch.Tensor, k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
):
    """Interleaved rotation, reference ``apply_rotary_pos_emb`` numerics.

    Contract: q_rot/k_rot [B, S, H, D_rope]; cos/sin [B, S, D_rope] or
    [B, S, 1, D_rope] in the duplicated-halves layout ``cos_sin`` produces.
    The duplicated halves are folded to the interleaved layout here, the
    cos/sin values are quantized to the model dtype (the reference's rotary
    embedding returns them in the hidden dtype), and the rotation itself
    runs in fp32 and casts back to the query dtype.

    P4 (glue-elimination plan): the kernel-eligible geometry dispatches to
    ONE Triton launch per tensor (``fused_kv_write.fused_q_rope`` — the
    R3 K-tail core's rotation, bit-identical); gate-misses keep this eager
    body verbatim."""
    from rtp_llm.models_py.modules.hy4flash import fused_kv_write

    # The indexer's _partial_rope passes the SAME tensor as q and k —
    # rope it ONCE on the fused path (the eager body below keeps its
    # historical double-rotation as the fallback; both outputs carry
    # identical values either way).
    if k_rot is q_rot and fused_kv_write._can_use_q_rope(q_rot, None, cos, sin):
        qo, _ = fused_kv_write.fused_q_rope(q_rot, None, cos, sin)
        return qo, qo

    k_arg = k_rot if (k_rot is not None and k_rot.dim() == 4) else None
    if k_arg is not None and fused_kv_write._can_use_q_rope(q_rot, k_arg, cos, sin):
        return fused_kv_write.fused_q_rope(q_rot, k_arg, cos, sin)
    if cos.dim() == 3:  # [B, S, D] -> [B, S, 1, D] (broadcast over heads)
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
    cos = _interleave_dup_halves(cos)
    sin = _interleave_dup_halves(sin)
    original_dtype = q_rot.dtype
    cos = cos.to(original_dtype)
    sin = sin.to(original_dtype)
    q_out = (q_rot.float() * cos) + (_rotate_half(q_rot).float() * sin)
    k_out = (k_rot.float() * cos) + (_rotate_half(k_rot).float() * sin)
    return q_out.to(original_dtype), k_out.to(original_dtype)


# ---------------------------------------------------------------------------
# P6: fused cos_sin (the per-layer table rebuild was ~6 launches x 66/step)
# ---------------------------------------------------------------------------

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _hy4_cos_sin_kernel(
        pos_ptr,  # i64 [3, B, S] (strided views OK — stride params)
        inv_ptr,  # fp32 [R // 2] the layer-type inv table
        plane_ptr,  # int8 [R // 2] the per-lane mrope plane ids
        cos_ptr,  # fp32 out [B, S, R]
        sin_ptr,
        S,
        p_s0,
        p_s1,
        p_s2,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        # grid: (B * S,)
        pid = tl.program_id(0).to(tl.int64)
        b = pid // S
        s = pid % S
        pos0 = tl.load(pos_ptr + b * p_s0 + s * p_s1).to(tl.float32)
        pos1 = tl.load(pos_ptr + p_s2 + b * p_s0 + s * p_s1).to(tl.float32)
        pos2 = tl.load(pos_ptr + 2 * p_s2 + b * p_s0 + s * p_s1).to(tl.float32)
        offs = tl.arange(0, BLOCK_R)
        rmask = offs < R // 2
        inv = tl.load(inv_ptr + offs, mask=rmask, other=0.0)
        plane = tl.load(plane_ptr + offs, mask=rmask, other=0)
        # freq[j] = pos[plane[j]] * inv[j] — the recompose's plane layout
        pos_sel = tl.where(plane == 1, pos1, tl.where(plane == 2, pos2, pos0))
        freq = pos_sel * inv
        c = tl.cos(freq)
        sn = tl.sin(freq)
        # duplicated-halves store: [j] and [j + R//2]
        tl.store(cos_ptr + pid * R + offs, c, mask=rmask)
        tl.store(cos_ptr + pid * R + R // 2 + offs, c, mask=rmask)
        tl.store(sin_ptr + pid * R + offs, sn, mask=rmask)
        tl.store(sin_ptr + pid * R + R // 2 + offs, sn, mask=rmask)

    @triton.jit
    def _hy4_cos_sin_tiled_kernel(
        pos_ptr,  # i64 [3, B_comp, S]
        inv_ptr,  # fp32 [R // 2]
        plane_ptr,  # int8 [R // 2]
        cos_ptr,  # fp32 out [B_comp, S, R]
        sin_ptr,
        T,
        S,
        p_s0,
        p_s1,
        p_s2,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BT: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        tok = pid_t * BT + tl.arange(0, BT)
        tmask = tok < T
        b = tok // S
        s = tok % S
        p_off = b * p_s0 + s * p_s1
        pos0 = tl.load(pos_ptr + p_off, mask=tmask, other=0).to(tl.float32)
        pos1 = tl.load(pos_ptr + p_s2 + p_off, mask=tmask, other=0).to(tl.float32)
        pos2 = tl.load(pos_ptr + 2 * p_s2 + p_off, mask=tmask, other=0).to(tl.float32)
        offs = tl.arange(0, BLOCK_R)
        rmask = offs < R // 2
        inv = tl.load(inv_ptr + offs, mask=rmask, other=0.0)
        plane = tl.load(plane_ptr + offs, mask=rmask, other=0)
        pos_sel = tl.where(
            plane[None, :] == 1,
            pos1[:, None],
            tl.where(plane[None, :] == 2, pos2[:, None], pos0[:, None]),
        )
        freq = pos_sel * inv[None, :]
        c = tl.cos(freq)
        sn = tl.sin(freq)
        out_m = tmask[:, None] & rmask[None, :]
        base = tok[:, None] * R + offs[None, :]
        tl.store(cos_ptr + base, c, mask=out_m)
        tl.store(cos_ptr + base + R // 2, c, mask=out_m)
        tl.store(sin_ptr + base, sn, mask=out_m)
        tl.store(sin_ptr + base + R // 2, sn, mask=out_m)


def _rope_cos_sin_fused(
    self,
    position_ids: torch.Tensor,
    layer_type: str,
    *,
    allow_broadcast: bool = False,
):
    """The Triton arm of cos_sin: pos x inv -> the recomposed plane layout
    -> cos/sin duplicated halves, ONE launch. Bit-exact vs the eager body
    (element-wise libdevice cos/sin on identical fp32 products)."""
    if not _HAS_TRITON or torch.is_grad_enabled() or not position_ids.is_cuda:
        return None
    if position_ids.dtype != torch.long or position_ids.dim() not in (2, 3):
        return None
    R = self.section and sum(self.section) * 2 or 0
    if R == 0 or R > 512:
        return None
    p = position_ids
    if p.dim() == 2:
        p = p.unsqueeze(0).expand(3, -1, -1)
    # accept the [3, B, S] form incl. the broadcast stride-0 planes
    if p.shape[0] != 3:
        return None
    inv = self._inv_for(layer_type, p.device)
    if inv.dtype != torch.float32 or inv.numel() != R // 2:
        return None
    B, S = p.shape[1], p.shape[2]
    if B * S == 0 or S < 1:
        return None
    if self._plane_ids is None or self._plane_ids.device != p.device:
        plane = torch.zeros(R // 2, dtype=torch.int8, device="cpu")
        # the recompose rule: j % 3 selects the plane within the
        # stride-3 slots; the tail lanes (>= sum-of-strided coverage)
        # stay plane 0 (see _recompose's untouched positions).
        covered1 = set(range(1, self.section[1] * 3, 3))
        covered2 = set(range(2, self.section[2] * 3, 3))
        for j in range(R // 2):
            if j in covered1:
                plane[j] = 1
            elif j in covered2:
                plane[j] = 2
        self._plane_ids = plane.to(p.device)
    broadcast_b = allow_broadcast and p.stride(1) == 0 and B > 1
    b_comp = 1 if broadcast_b else B
    cos = torch.empty((b_comp, S, R), dtype=torch.float32, device=p.device)
    sin = torch.empty((b_comp, S, R), dtype=torch.float32, device=p.device)
    BLOCK_R = triton.next_power_of_2(max(R // 2, 16))
    t_comp = b_comp * S
    if t_comp >= 64:
        bt = 16
        _hy4_cos_sin_tiled_kernel[(triton.cdiv(t_comp, bt),)](
            p,
            inv,
            self._plane_ids,
            cos,
            sin,
            t_comp,
            S,
            p.stride(1),
            p.stride(2),
            p.stride(0),
            R=R,
            BLOCK_R=BLOCK_R,
            BT=bt,
            num_warps=4,
        )
    else:
        _hy4_cos_sin_kernel[(t_comp,)](
            p,
            inv,
            self._plane_ids,
            cos,
            sin,
            S,
            p.stride(1),
            p.stride(2),
            p.stride(0),
            R=R,
            BLOCK_R=BLOCK_R,
            num_warps=2,
        )
    if broadcast_b:
        return cos.expand(B, S, R), sin.expand(B, S, R)
    return cos, sin
