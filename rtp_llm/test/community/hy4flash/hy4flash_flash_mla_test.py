"""Hy4-flash FlashMLA decode borrow tests (R1 sliding + R2 indexed).

Layers:

* Mock-seam contract pins (the dsv41 ``test_flash_mla_heads`` pattern: a
  fake ``sys.modules["flash_mla"]`` module intercepts the lazily imported
  native): the EXACT kernel-call contract of both public entries —
  ``sliding_window_flash_mla`` (windowed indices) and
  ``dense_causal_flash_mla`` (indexed dense-causal indices; the 32-head
  geometry pins the dsv41 wrapper's head pad as THE indexed contract
  surface) — absorbed q (``bmm(q_nope, kc) | rope-applied q_pe``), kv
  rows (the windowed / full-history gather, pad rows never selected),
  per-query left-aligned indices with a -1 tail padded to the kernel's
  64-multiple, per-query ``topk_length``, the module's fp32 sink and
  ``(nope+rope)**-0.5`` scale — plus end-to-end parity of the mocked
  flash path vs the eager module (plain decode AND a target-verify
  block), a BIT-EXACT case on exactly-representable operands per arm
  (any difference there would be adapter plumbing drift, not kernel
  arithmetic), and every dispatch gate (prefill-scale S, oracle caches,
  flag off, grad mode, wheel missing, CPU tensors, the indexed
  dense-regime threshold incl. the boundary and the kv_limit-None
  conservative decline).
  The mock also validates the kernel's own index contract on every call
  (indices in ``{-1} ∪ [0, s_kv)`` — the gather-buffer analog of the
  block-table-width OOB pitfall — in-width positive topk_length, and the
  -1 tail discipline past ``topk_length``: a valid index in the tail
  pointing at a NaN k row NaNs the output, the wheel's caveat).
* Real-kernel parity (SM100-family pools, skips when the wheel or the
  device class is absent): the module's DECODE step over the REAL
  ``PagedHy4Cache`` bridge for BOTH layer types — sliding (the
  B=2/K~600 equivalence shape, mixed window lengths incl. the 512
  boundary and sub-tile shorts, deliberately misaligned
  tokens_per_block, plus a target-verify width) and indexed (mixed
  lengths incl. the 2048 dense-regime boundary pair and sub-tile shorts,
  plus a verify width and a full-stack case with the real indexer and
  its indexer_kv pool) — flash vs eager at ``_REAL_TOL`` (measured
  two-path bf16 rounding divergence; see its comment), with the kernel
  call counted through the dsv41 wrapper seam (a silent eager fallback
  would fail the count).
* Graph-capture discipline (real wheel): capture one adapter call per
  arm on fixed-shape inputs and replay after overwriting the input
  CONTENTS (including ``kv_lens``) — bit-equality vs a fresh run proves
  the adapter is sync-free and content-driven under CUDA graphs (the
  indexed arm also pins the multi-tile topk width past 64).

All dispatched runs execute under ``torch.no_grad()`` — the adapter's
gate (and the engine's paged driver, which wraps its forwards the same
way) require it; the grad-mode gate itself is pinned by a test.
"""

import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import rtp_llm.models_py.modules.hy4flash.flash_mla_decode as flash_mla_decode
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla, OracleKVCache
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    _hidden as _make_hidden,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import make_attn_weights
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_indexer_weights as _indexer_weights,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_kernel_args as _kernel_args,
)
from rtp_llm.utils.model_weight import W

_CUDA = torch.cuda.is_available()

# Family bf16 tolerance (hy4flash paged/oracle convention).
TOL = dict(rtol=1e-2, atol=1e-2)

# Real-wheel module-parity tolerance (2x family). Measured on SM103 with
# the vendored wheel: the flash and eager paths are two DIFFERENT bf16
# roundings of the same math — an fp64 attribution puts each ~5-7e-3 off
# truth at the attention output (the eager side slightly farther) while
# the kernel's lse matches fp64 to 3e-7, so their difference is pure
# rounding-point divergence: mean |diff| ~3e-3 at the post-norm module
# output, the max-magnitude elements differ by exactly one bf16 ulp
# (0.015625 at |out| ~ 2), and the noise tail on small elements lands
# 1.1-1.25x the family atol (seed-dependent draw). Family TOL is
# therefore provably marginal here; 2e-2 covers the measured tail with
# headroom while still catching gross semantic errors (a dropped sink
# halves the output). The tight correctness pins are elsewhere: the
# bit-exact exactly-representable case (zero plumbing drift) and the
# mock-seam index/scale/sink pins.
_REAL_TOL = dict(rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# fixtures — kernel-shaped geometry: production MLA dims (kv_lora 512 +
# rope 64 = FlashMLA's 576 head dim, window 512, sliding heads 64), the
# rest shrunk. The mock-seam tests run on cuda tensors (the adapter's
# device gate is part of the contract under test).
# ---------------------------------------------------------------------------


def _attn_weights(args, layer_id=0, device="cpu", sink_scale=1.0, seed=0):
    return make_attn_weights(
        args, layer_id=layer_id, device=device, seed=seed, sink_scale=sink_scale
    )


def _sliding_module(args=None, device="cpu", use_flash=True, sink_scale=1.0, seed=0):
    args = args or _kernel_args()
    lw = _attn_weights(args, sink_scale=sink_scale, seed=seed, device=device)
    module = Hy4GatedMla(args, lw, 0, Hy4Rope(args))
    module.use_flash_mla_decode = use_flash
    return module


def _indexed_module(
    args=None, device="cpu", use_flash=True, sink_scale=1.0, seed=0, indexer=False
):
    """``Hy4GatedMla`` at layer 1 (indexed: ``heads_for(1) == 32`` — the
    dsv41 wrapper's head-pad lane, the first FULL-scale pad case at
    tp=1), optionally carrying a REAL ``Hy4CompressedIndexer`` (the
    production wiring — ``Hy4Transformer`` builds one for every indexed
    layer; shrink ``args.indexer_group_topk`` for boundary tests)."""
    args = args or _kernel_args()
    lw = _attn_weights(
        args, layer_id=1, sink_scale=sink_scale, seed=seed, device=device
    )
    module_indexer = None
    if indexer:
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer

        lw.update(_indexer_weights(args, device=device, seed=seed))
        module_indexer = Hy4CompressedIndexer(args, lw, Hy4Rope(args))
    module = Hy4GatedMla(args, lw, 1, Hy4Rope(args), indexer=module_indexer)
    module.use_flash_mla_decode = use_flash
    return module


def _hidden(args, lengths, device, seed=7, q_len=1):
    return _make_hidden(args, len(lengths), q_len, device, seed=seed)


def _history(args, lengths, device, seed=3):
    """[B, T, 576] bf16 latent|rope rows. Pad rows (at/beyond lengths[b])
    carry FINITE random data — like the real bridge's block-0 pad
    diversion, which serves real rows both paths must reject: the eager
    masks zero those probabilities and the flash indices never select
    them. NaN pads are NOT usable here: the eager PV multiplies a masked
    column's zero probability by the NaN value row (0 * NaN = NaN) and
    the eager reference NaNs out; a pad leak is caught instead by the
    exact indices pins (live prefix == [0, W_b), -1 tail) and the parity
    diffs (a selected pad row changes the flash output)."""
    torch.manual_seed(seed)
    t_max = max(int(n) for n in lengths)
    return (
        torch.randn(
            len(lengths), t_max, args.kv_lora_rank + args.qk_rope, device=device
        )
        * 0.5
    ).to(torch.bfloat16)


def _exact_attn_weights(args, layer_id=0, device="cuda"):
    """Exactly-representable operands for the bit-exact case.

    ``kc`` is a single one-hot per head (score = ``q_nope[..., 0] *
    latent[..., 0]`` — one bf16 x bf16 product, exact in fp32), ``vc``
    rows are one-hot (value = one latent channel), the ``q_b``/``kv_a``
    ROPE rows are zeroed (the rope halves contribute exact zeros on both
    paths), and the sink is ``-inf`` (the softmax degenerates to
    ``p == 1``: eager's append-column softmax and the kernel's
    ``logaddexp`` formula both land on the exact constants 1 and 0).
    Every dot product in either path is then a single nonzero term plus
    exact zeros — order-independent and rounding-free — so the two paths
    must agree bit-for-bit; any difference would be adapter plumbing
    drift (a wrong slice, a stray copy, an epilogue reorder), not kernel
    arithmetic."""
    base = _attn_weights(args, layer_id=layer_id, device=device)
    heads = args.heads_for(layer_id)
    qk = args.qk_nope + args.qk_rope
    q_b = base[args.q_b_key(layer_id)].clone()
    q_b.view(heads, qk, -1)[:, args.qk_nope :, :] = 0
    base[args.q_b_key(layer_id)] = q_b
    kv_a = base[W.hy4_kv_a_w].clone()
    kv_a[args.kv_lora_rank :, :] = 0
    base[W.hy4_kv_a_w] = kv_a
    kc = torch.zeros(
        heads, args.qk_nope, args.kv_lora_rank, dtype=torch.bfloat16, device=device
    )
    kc[:, 0, 0] = 1
    base[W.hy4_kv_kc] = kc
    vc = torch.zeros(
        heads, args.v_head, args.kv_lora_rank, dtype=torch.bfloat16, device=device
    )
    for v_idx in range(args.v_head):
        vc[:, v_idx, v_idx] = 1
    base[W.hy4_kv_vc] = vc
    base[W.hy4_attn_sink] = torch.full(
        (heads,), float("-inf"), dtype=torch.float32, device=device
    )
    return base


class FakeWindowCache:
    """Duck-typed ``PagedHy4Cache`` sliding surface for the mock-seam tests.

    ``update`` appends the step's rows into the per-request history buffer,
    then returns the WINDOWED right-padded read as two views of ONE
    contiguous ``[B, W_max, 576]`` gather (pad rows carry finite random
    data — the real bridge's block-0 diversion contract, NOT NaN: the
    eager PV would turn a masked NaN column into 0 * NaN = NaN); ``kv_lens``
    returns the windowed widths in the read frame. ``split_views`` returns
    contiguous separate latent/rope tensors instead (the adapter cats in
    that case; the adjacent-slice zero-copy path otherwise).
    """

    cp_plan = None
    K_max = None
    supports_direct_paged = False
    supports_split_kv = False
    supports_paged_indexer = False

    def __init__(self, args, history, write_starts, q_len=1, split_views=False):
        self.args = args
        self.window = int(args.sliding_window)
        self.q_len = int(q_len)
        self.write_starts = torch.tensor(
            write_starts, dtype=torch.long, device=history.device
        )
        # history rows + room for this step's rows (finite garbage tail:
        # the step's update() writes [write_start, write_start + q_len),
        # which sits one row PAST the longest history for the longest
        # request; every pad row the gather serves must stay finite — the
        # eager PV would turn a masked NaN column into 0 * NaN = NaN).
        total = torch.cat(
            [
                history,
                (
                    torch.randn(
                        (history.shape[0], self.q_len, history.shape[2]),
                        device=history.device,
                    )
                    * 0.5
                ).to(history.dtype),
            ],
            dim=1,
        )
        self.total = total
        self.split_views = split_views
        self.widths = None
        self.read = None

    def update(self, layer_id, k_latent, k_rope):
        rows = torch.cat([k_latent, k_rope], dim=-1)
        for request_idx in range(self.write_starts.shape[0]):
            start = int(self.write_starts[request_idx])
            self.total[request_idx, start : start + rows.shape[1]] = rows[request_idx]
        ends = self.write_starts + rows.shape[1]
        read_starts = torch.clamp(self.write_starts - max(self.window - 1, 0), min=0)
        self.widths = ends - read_starts
        width = int(self.widths.max())
        slots = (
            read_starts[:, None]
            + torch.arange(width, device=self.total.device)[None, :]
        )
        read = self.total.gather(
            1, slots.unsqueeze(-1).expand(-1, -1, self.total.shape[-1])
        )
        self.read = read
        latent = read[..., : self.args.kv_lora_rank]
        rope = read[..., self.args.kv_lora_rank :]
        if self.split_views:
            return latent.contiguous(), rope.contiguous()
        return latent, rope

    def kv_lens(self, layer_id):
        return self.widths


class FakeIndexedCache:
    """Duck-typed ``PagedHy4Cache`` INDEXED surface for the mock-seam tests.

    ``update`` writes the step's rows into ``[write_start, write_start +
    q_len)`` of the per-request history buffer, then returns the
    FULL-HISTORY right-padded read ``total[:, :K_max]`` as the adjacent
    latent/rope slices of one contiguous ``[B, T_total, 576]`` gather
    (pad rows carry finite garbage — the real bridge's block-0 diversion
    contract, NOT NaN: the eager PV would turn a masked NaN column into
    0 * NaN = NaN); ``kv_lens`` returns the ABSOLUTE ends (the read
    frame IS the absolute slot frame — the indexed bridge reads from
    slot 0). ``K_max`` is a HOST int (the dispatch gate's kv_limit — the
    same host-int form the real cache serves; ``hide_k_max`` suppresses
    the attribute to pin the kv_limit-None conservative decline).
    ``update_indexer`` mirrors the write-then-full-read contract for the
    token-key pool; ``indexer_position_ids`` is the sequential arange
    history (the real bridge's text-only form)."""

    cp_plan = None
    supports_direct_paged = False
    supports_split_kv = False
    supports_paged_indexer = False

    def __init__(self, args, history, write_starts, q_len=1, hide_k_max=False):
        self.args = args
        self.q_len = int(q_len)
        self.write_starts = torch.tensor(
            write_starts, dtype=torch.long, device=history.device
        )
        # history rows + room for this step's rows (finite garbage tail —
        # same contract as FakeWindowCache: every pad row the gather
        # serves must stay finite).
        total = torch.cat(
            [
                history,
                (
                    torch.randn(
                        (history.shape[0], self.q_len, history.shape[2]),
                        device=history.device,
                    )
                    * 0.5
                ).to(history.dtype),
            ],
            dim=1,
        )
        self.total = total
        # Token-key history room: finite garbage pads, but DETERMINISTIC
        # ones (a fixed-seed CPU generator, independent of the global
        # RNG state) — unlike the latent pads (masked to zero
        # probability, never read), the token-key rows feed the recall
        # machine directly in the sparse regime, so two cache instances
        # built from the same history MUST see identical token keys for
        # the flag-off / flag-on eager outputs to match bit-exactly.
        token_noise = torch.randn(
            (history.shape[0], total.shape[1], args.indexer_head_dim),
            generator=torch.Generator().manual_seed(2026),
        )
        self.token_total = (token_noise * 0.5).to(
            device=history.device, dtype=history.dtype
        )
        self.hide_k_max = bool(hide_k_max)
        self.ends = self.write_starts + self.q_len  # absolute ends [B]
        self.k_max = int(self.ends.max())
        self.K_max = (
            None if self.hide_k_max else self.k_max
        )  # host int: the dispatch gate's kv_limit
        self.read = None

    def update(self, layer_id, k_latent, k_rope):
        rows = torch.cat([k_latent, k_rope], dim=-1)
        for request_idx in range(self.write_starts.shape[0]):
            start = int(self.write_starts[request_idx])
            self.total[request_idx, start : start + rows.shape[1]] = rows[request_idx]
        read = self.total[:, : self.k_max]
        self.read = read
        return read[..., : self.args.kv_lora_rank], read[..., self.args.kv_lora_rank :]

    def update_indexer(self, layer_id, token_keys):
        for request_idx in range(self.write_starts.shape[0]):
            start = int(self.write_starts[request_idx])
            self.token_total[request_idx, start : start + token_keys.shape[1]] = (
                token_keys[request_idx]
            )
        return self.token_total[:, : self.k_max]

    def kv_lens(self, layer_id):
        return self.ends

    @property
    def indexer_position_ids(self):
        return (
            torch.arange(self.k_max, device=self.total.device)
            .unsqueeze(0)
            .expand(self.total.shape[0], -1)
        )


def _project_ref(module, hidden):
    """Replicate ``Hy4GatedMla._project`` (same ops, same order — bit
    identical) so the contract pins can rebuild the expected kernel q."""
    B, S, _ = hidden.shape
    q_resid = hy4_rmsnorm(F.linear(hidden, module.q_a), module.q_a_ln, module.eps)
    q = F.linear(q_resid, module.q_b).view(B, S, module.heads, -1)
    gate = F.linear(hidden, module.gate_w).view(B, S, module.heads, module.v)
    compressed = F.linear(hidden, module.kv_a)
    latent, rope = compressed.split([module.kv_lora, module.rope_dim], dim=-1)
    latent = hy4_rmsnorm(latent, module.kv_a_ln, module.eps)
    return q, gate, latent, rope, q_resid


def _reference_native(calls):
    """Mock ``flash_mla_sparse_fwd``: fp32 reference over the kernel's own
    argument contract (the dsv41 v41 cache-format test's logaddexp sink
    formula) + records every call for the contract pins.

    The mock also VALIDATES the index contract it emulates, so every
    mock-seam test pins it: each index is ``-1`` or a valid row of the
    passed kv (the gather-buffer bound — the analog of the framework's
    block-table-width OOB pitfall; a row formula leaking past ``B*W``
    would fault or read a foreign request's rows), the topk width is a
    64-multiple, every query's ``topk_length`` is a positive bound
    within it (each decode query sees at least its own freshly written
    key), and the tail past ``topk_length`` is ALL ``-1`` — the wheel's
    NaN caveat (a VALID tail index pointing at a NaN k row NaNs the
    output) makes the -1 tail load-bearing, never stale row ids."""

    def native(q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None):
        assert indices.dtype == torch.int32, "mock: indices dtype contract"
        assert indices.shape[-1] % 64 == 0, "mock: topk must be a 64-multiple"
        assert (
            (indices == -1) | ((indices >= 0) & (indices < kv.shape[0]))
        ).all(), "mock: index out of the gather-buffer bounds (the OOB pitfall)"
        if topk_length is not None:
            assert (
                (topk_length >= 1) & (topk_length <= indices.shape[-1])
            ).all(), "mock: topk_length must be a positive in-width bound"
            flat = indices[:, 0, :]
            tail = (
                torch.arange(flat.shape[-1], device=flat.device)[None, :]
                >= topk_length[:, None]
            )
            assert (flat[tail] == -1).all(), (
                "mock: the tail past topk_length must be -1 (a valid tail "
                "index pointing at a NaN k row NaNs the output — the "
                "wheel's NaN caveat)"
            )
        calls.append(
            SimpleNamespace(
                q=q,
                kv=kv,
                indices=indices,
                sm_scale=sm_scale,
                d_v=d_v,
                attn_sink=attn_sink,
                topk_length=topk_length,
            )
        )
        s_q, h_q, d_qk = q.shape
        assert d_qk == 576 and d_v == 512, "mock: MLA head-dim contract"
        out = torch.zeros(s_q, h_q, d_v, dtype=torch.bfloat16, device=q.device)
        for i in range(s_q):
            live = indices.shape[-1] if topk_length is None else int(topk_length[i])
            rows = indices[i, 0, :live].long()
            keys = kv[rows, 0].float()  # [n, 576]
            for h in range(h_q):
                scores = (q[i, h].float() @ keys.T) * sm_scale
                denom = torch.logaddexp(torch.logsumexp(scores, -1), attn_sink[h])
                out[i, h] = (torch.exp(scores - denom) @ keys[:, :d_v]).to(
                    torch.bfloat16
                )
        return out, torch.zeros(s_q, h_q), torch.zeros(s_q, h_q)

    return native


@contextlib.contextmanager
def _patch_sys_modules(mapping):
    """Override explicit sys.modules keys without evicting unrelated lazy imports."""
    sentinel = object()
    saved = {
        key: (sys.modules[key] if key in sys.modules else sentinel)
        for key in mapping
    }
    sys.modules.update(mapping)
    try:
        yield
    finally:
        for key, orig in saved.items():
            if orig is sentinel:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = orig


@contextlib.contextmanager
def _with_mock_native(calls):
    mock_mod = SimpleNamespace(flash_mla_sparse_fwd=_reference_native(calls))
    with _patch_sys_modules(
        {"flash_mla_legacy": mock_mod, "flash_mla": mock_mod}
    ), patch.dict(flash_mla_decode._NATIVE_CACHE, clear=True):
        yield


def _unsplit_flash_mla_ref(
    native_sparse,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: float,
    *,
    sigmoid_gate_mul_fp8_fn=None,
):
    B, S, H, _ = q_nope.shape
    T = B * S
    q_heads = ((H + 63) // 64) * 64
    q_ref = torch.zeros((T, q_heads, 576), dtype=torch.bfloat16, device=q_nope.device)
    q_ref[:, :H, :512] = torch.bmm(
        q_nope.view(T, H, 192).transpose(0, 1), kc
    ).transpose(0, 1)
    q_pe_r, _ = apply_hy4_rope(q_pe, q_pe, cos, sin)
    q_ref[:, :H, 512:] = q_pe_r.view(T, H, 64)
    sink_ref = (
        F.pad(sink, (0, q_heads - H), value=float("inf")) if q_heads != H else sink
    )
    o_ref_pad, _, _ = native_sparse(
        q_ref, kv, indices, scale, d_v=512, attn_sink=sink_ref, topk_length=topk_length
    )
    attn_hv = torch.bmm(o_ref_pad[:, :H, :].transpose(0, 1), vc.transpose(1, 2))
    v_dim = int(vc.shape[1])
    bf16_out = (
        attn_hv.transpose(0, 1).reshape(T, H, v_dim)
        * torch.sigmoid(gate.float()).to(torch.bfloat16).reshape(T, H, v_dim)
    ).reshape(B, S, H * v_dim)
    if sigmoid_gate_mul_fp8_fn is None:
        return bf16_out
    fp8_out = sigmoid_gate_mul_fp8_fn(
        attn_hv, gate.reshape(B, S, H * v_dim), B, S, allow_large_t=True
    )
    return bf16_out, fp8_out


# ---------------------------------------------------------------------------
# mock-seam contract + parity (cuda tensors: the device gate is part of
# the surface under test)
# ---------------------------------------------------------------------------


@unittest.skipUnless(_CUDA, "device gate requires cuda tensors")
class FlashContractTest(unittest.TestCase):
    """The exact kernel-call contract: one decode step, B=3 mixed window
    lengths (long/full-window 700, block-edge 64, sub-tile 5)."""

    LENGTHS = (700, 64, 5)

    def _run(self, q_len=1, split_views=False, swa_heads=64, sink_scale=1.0):
        device = "cuda"
        args = _kernel_args(swa_heads=swa_heads)
        module = _sliding_module(args, device, use_flash=True, sink_scale=sink_scale)
        starts = [n - (q_len - 1) for n in self.LENGTHS]
        hidden = _hidden(args, self.LENGTHS, device, q_len=q_len)
        positions = torch.tensor(starts, device=device).view(-1, 1) + torch.arange(
            q_len, device=device
        )
        history = _history(args, starts, device)
        cache = FakeWindowCache(
            args, history, starts, q_len=q_len, split_views=split_views
        )
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            got = module(hidden, positions, cache)
        self.assertEqual(len(calls), 1)
        return module, args, hidden, positions, cache, calls[0], got

    def _run_indexed(self, q_len=1, lengths=(2000, 130, 7), sink_scale=1.0):
        """The indexed arm's mock-seam harness: layer 1 (32 heads),
        lengths all <= 2048 (the dense regime), indexer absent (the
        module-level form — the kernel is exact for ANY kv_len there)."""
        device = "cuda"
        args = _kernel_args()
        module = _indexed_module(args, device, use_flash=True, sink_scale=sink_scale)
        starts = [n - (q_len - 1) for n in lengths]
        hidden = _hidden(args, lengths, device, q_len=q_len)
        positions = torch.tensor(starts, device=device).view(-1, 1) + torch.arange(
            q_len, device=device
        )
        history = _history(args, starts, device)
        cache = FakeIndexedCache(args, history, starts, q_len=q_len)
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            got = module(
                hidden,
                positions,
                cache,
                indexer_position_ids=cache.indexer_position_ids,
            )
        self.assertEqual(len(calls), 1)
        return module, args, hidden, positions, cache, calls[0], got

    def _assert_call_kv_and_indices(
        self, call, width: int, cache_read: torch.Tensor, row_lens, device: str
    ) -> int:
        B = len(row_lens)
        self.assertEqual(tuple(call.kv.shape), (B * width, 1, 576))
        self.assertEqual(call.kv.dtype, torch.bfloat16)
        torch.testing.assert_close(
            call.kv.view(B, width, 576), cache_read, rtol=0, atol=0
        )
        topk = call.indices.shape[-1]
        self.assertEqual(topk % 64, 0)
        self.assertGreaterEqual(topk, width)
        self.assertEqual(call.indices.dtype, torch.int32)
        expected = torch.full((B, topk), -1, dtype=torch.int32, device=device)
        for request_idx, live in enumerate(row_lens):
            expected[request_idx, :live] = (
                torch.arange(live, device=device, dtype=torch.int32)
                + request_idx * width
            )
        torch.testing.assert_close(
            call.indices, expected.view(B, 1, topk), rtol=0, atol=0
        )
        return topk

    def test_kernel_call_contract(self):
        module, args, hidden, positions, cache, call, _ = self._run()
        device = "cuda"
        B = len(self.LENGTHS)
        heads = module.heads
        width = cache.read.shape[1]
        lens = cache.widths.tolist()

        # q: [B, H, 576] bf16 — absorbed nope | rope-applied q_rot.
        self.assertEqual(tuple(call.q.shape), (B, heads, 576))
        self.assertEqual(call.q.dtype, torch.bfloat16)
        q, _, _, _, _ = _project_ref(module, hidden)
        cos, sin = module.rope.cos_sin(positions, "sliding_attention")
        q_pass, q_rot = q.split([module.nope, module.rope_dim], dim=-1)
        # the k half of apply_hy4_rope does not affect the q output
        k_rot = q.new_zeros(B, 1, 1, module.rope_dim)
        q_rot_r, _ = apply_hy4_rope(
            q_rot, k_rot.expand(B, 1, 1, module.rope_dim), cos, sin
        )
        expected_abs = torch.einsum("bhn,hnl->bhl", q_pass.squeeze(1), module.kc)
        # the absorbed half is a bmm in the adapter vs einsum here — same
        # math, possibly different cublas kernel: family bf16 TOL. The rope
        # half is copied verbatim: bit-exact.
        torch.testing.assert_close(call.q[..., :512], expected_abs, **TOL)
        torch.testing.assert_close(
            call.q[..., 512:], q_rot_r.squeeze(1), rtol=0, atol=0
        )

        # kv: [B*W, 1, 576] + left-aligned indices [B, 1, W_pad]
        self._assert_call_kv_and_indices(call, width, cache.read, lens, device)

        # topk_length == the per-query windowed widths; sink == the
        # module's; scale == (nope + rope) ** -0.5 (NOT the 576 default);
        # d_v == 512.
        torch.testing.assert_close(
            call.topk_length, cache.widths.to(torch.int32), rtol=0, atol=0
        )
        torch.testing.assert_close(call.attn_sink, module.sink, rtol=0, atol=0)
        self.assertEqual(call.sm_scale, module.scale)
        self.assertEqual(call.sm_scale, (module.nope + module.rope_dim) ** -0.5)
        self.assertNotEqual(call.sm_scale, 576**-0.5)
        self.assertEqual(call.d_v, 512)

    def test_verify_block_contract_and_parity(self):
        # q_len=2 (target-verify arm): per-QUERY indices — query s at
        # read-frame pos W_b - 2 + s sees rows [max(0, pos-511), pos],
        # left-aligned; the mocked flash path matches the eager module.
        module, args, hidden, positions, cache, call, got = self._run(q_len=2)
        device = "cuda"
        B = len(self.LENGTHS)
        width = cache.read.shape[1]
        topk = call.indices.shape[-1]
        self.assertEqual(tuple(call.q.shape), (B * 2, module.heads, 576))
        self.assertEqual(tuple(call.indices.shape), (B * 2, 1, topk))
        expected = torch.full((B * 2, topk), -1, dtype=torch.int32, device=device)
        expected_len = []
        for request_idx, w_b in enumerate(cache.widths.tolist()):
            for s in range(2):
                pos = w_b - 2 + s
                lo = max(0, pos - (module.window - 1))
                count = pos - lo + 1
                flat = request_idx * 2 + s
                expected[flat, :count] = (
                    torch.arange(count, device=device, dtype=torch.int32)
                    + request_idx * width
                    + lo
                )
                expected_len.append(count)
        torch.testing.assert_close(
            call.indices, expected.view(B * 2, 1, topk), rtol=0, atol=0
        )
        torch.testing.assert_close(
            call.topk_length,
            torch.tensor(expected_len, device=device, dtype=torch.int32),
            rtol=0,
            atol=0,
        )
        # eager parity on the identical state. The verify arm accumulates
        # the association difference over a full 512-key window (eager:
        # per-key vc expansion rounded to bf16, then PV; kernel path: PV
        # over latents in fp32, then one vc projection) — a couple of bf16
        # ulps past the plain-decode tolerance, hence the slightly wider
        # bound here.
        module.use_flash_mla_decode = False
        starts = [n - 1 for n in self.LENGTHS]
        history = _history(args, starts, device)
        with torch.no_grad():
            ref = module(
                hidden, positions, FakeWindowCache(args, history, starts, q_len=2)
            )
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    def test_split_views_kv_values_match(self):
        # The adapter cats latent|rope whatever the cache returns — the
        # split-views (separate contiguous tensors) variant produces the
        # same kv rows and the same output.
        module, args, hidden, positions, cache, call, _ = self._run(split_views=True)
        B = len(self.LENGTHS)
        width = cache.read.shape[1]
        torch.testing.assert_close(
            call.kv.view(B, width, 576), cache.read, rtol=0, atol=0
        )

    def test_padded_heads_keep_sink_inf_and_zero_rows(self):
        # swa_heads=32 (the tp=2-style local head count): the dsv41 wrapper
        # pads to the kernel's 64-multiple — pad sink +inf, pad q rows zero,
        # output sliced back to 32 real heads.
        module, args, hidden, positions, cache, call, got = self._run(swa_heads=32)
        self.assertEqual(tuple(call.q.shape), (3, 64, 576))
        self.assertTrue(torch.isposinf(call.attn_sink[32:]).all())
        self.assertEqual(call.q[:, 32:].abs().max().item(), 0.0)
        # module output = post-normed [B, S, dim] (o_proj already applied)
        self.assertEqual(tuple(got.shape), (3, 1, args.dim))

    def test_mock_flash_matches_eager_module(self):
        self._parity()

    def test_sink_heavy_case_matches_eager(self):
        # Dominant sinks (|sink| ~ 8): the kernel's exp(lse)/(exp(lse)+e^sink)
        # formula must track the eager append-column softmax closely.
        self._parity(sink_scale=8.0)

    def test_bit_exact_exactly_representable_case(self):
        # The bit-exact construction (see _exact_attn_weights): B=2, one
        # visible key per request (the query's own — the request's first
        # token), so the flash path (through the mocked kernel-contract
        # formula) and the eager oracle must land on IDENTICAL bits. This
        # isolates the adapter's restructuring — absorption bmm, kv
        # re-fusion, epilogue order/dtypes — from kernel arithmetic: the
        # tolerance-level diffs of the real-kernel parity cases are then
        # attributable to the kernel's own rounding, not the plumbing.
        device = "cuda"
        args = _kernel_args()
        module = Hy4GatedMla(
            args, _exact_attn_weights(args, device=device), 0, Hy4Rope(args)
        )
        starts = [0, 0]
        hidden = _hidden(args, [0, 0], device, q_len=1)
        positions = torch.zeros(2, 1, dtype=torch.long, device=device)
        history = _history(args, [0, 0], device)
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(hidden, positions, FakeWindowCache(args, history, starts))
        module.use_flash_mla_decode = True
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            got = module(hidden, positions, FakeWindowCache(args, history, starts))
        self.assertEqual(len(calls), 1)
        # the mocked kernel saw exactly one live row per query
        self.assertEqual(int(calls[0].topk_length.max()), 1)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def _parity(self, q_len=1, sink_scale=1.0):
        device = "cuda"
        args = _kernel_args()
        module = _sliding_module(args, device, use_flash=True, sink_scale=sink_scale)
        starts = [n - (q_len - 1) for n in self.LENGTHS]
        hidden = _hidden(args, self.LENGTHS, device, q_len=q_len)
        positions = torch.tensor(starts, device=device).view(-1, 1) + torch.arange(
            q_len, device=device
        )
        history = _history(args, starts, device)
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(
                hidden, positions, FakeWindowCache(args, history, starts, q_len=q_len)
            )
        calls = []
        module.use_flash_mla_decode = True
        with _with_mock_native(calls), torch.no_grad():
            got = module(
                hidden,
                positions,
                FakeWindowCache(args, history, starts, q_len=q_len),
            )
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(got, ref, **TOL)

    # -- indexed (dense-causal) arm ---------------------------------------

    def test_indexed_kernel_call_contract(self):
        # B=3 mixed lengths (2000, 130, 7) — all <= 2048, q_len=1,
        # indexer-None module: the indexed arm's exact kernel-call
        # contract. The 32 real heads pin THE indexed-specific surface:
        # the dsv41 wrapper's head pad (q [T, 64, 576] with ZERO pad
        # rows, sink [64] with the module's fp32 sink on [:32] and +inf
        # on the pad heads).
        module, args, hidden, positions, cache, call, _ = self._run_indexed()
        device = "cuda"
        B = len((2000, 130, 7))
        heads = module.heads  # 32
        width = cache.read.shape[1]  # K_max = 2000
        ends = cache.ends.tolist()

        # q: [B, 64, 576] bf16 — absorbed nope | rope-applied q_rot on the
        # first 32 heads, zeros on the pad heads.
        self.assertEqual(tuple(call.q.shape), (B, 64, 576))
        self.assertEqual(call.q.dtype, torch.bfloat16)
        self.assertEqual(call.q[:, heads:].abs().max().item(), 0.0)
        q, _, _, _, _ = _project_ref(module, hidden)
        cos, sin = module.rope.cos_sin(positions, "indexed_attention")
        q_pass, q_rot = q.split([module.nope, module.rope_dim], dim=-1)
        # the k half of apply_hy4_rope does not affect the q output
        k_rot = q.new_zeros(B, 1, 1, module.rope_dim)
        q_rot_r, _ = apply_hy4_rope(
            q_rot, k_rot.expand(B, 1, 1, module.rope_dim), cos, sin
        )
        expected_abs = torch.einsum("bhn,hnl->bhl", q_pass.squeeze(1), module.kc)
        # the absorbed half is a bmm in the adapter vs einsum here — same
        # math, possibly different cublas kernel: family bf16 TOL. The
        # rope half is copied verbatim: bit-exact.
        torch.testing.assert_close(call.q[:, :heads, :512], expected_abs, **TOL)
        torch.testing.assert_close(
            call.q[:, :heads, 512:], q_rot_r.squeeze(1), rtol=0, atol=0
        )

        # sink: [64] fp32 — the module's [32] sink bit-exact + +inf pad.
        self.assertEqual(call.attn_sink.dtype, torch.float32)
        torch.testing.assert_close(call.attn_sink[:heads], module.sink, rtol=0, atol=0)
        self.assertTrue(torch.isposinf(call.attn_sink[heads:]).all())

        # kv: [B*K_max, 1, 576] + full-history indices [B, 1, topk]
        topk = self._assert_call_kv_and_indices(call, width, cache.read, ends, device)
        self.assertEqual(topk, ((width + 63) // 64) * 64)

        # topk_length == the per-query counts (== the absolute ends on
        # plain decode); scale == (nope + rope) ** -0.5 (NOT the 576
        # default); d_v == 512.
        torch.testing.assert_close(
            call.topk_length, cache.ends.to(torch.int32), rtol=0, atol=0
        )
        self.assertEqual(call.sm_scale, module.scale)
        self.assertEqual(call.sm_scale, (module.nope + module.rope_dim) ** -0.5)
        self.assertNotEqual(call.sm_scale, 576**-0.5)
        self.assertEqual(call.d_v, 512)

    def test_indexed_verify_block_contract_and_parity(self):
        # q_len=2 (target-verify arm): per-QUERY dense-causal bounds —
        # query 0 sees [0, kv_len-2], query 1 [0, kv_len-1], left-aligned;
        # the mocked flash path matches the eager module.
        lengths = (2000, 130, 7)
        module, args, hidden, positions, cache, call, got = self._run_indexed(
            q_len=2, lengths=lengths
        )
        device = "cuda"
        B = len(lengths)
        width = cache.read.shape[1]
        topk = call.indices.shape[-1]
        self.assertEqual(tuple(call.q.shape), (B * 2, 64, 576))
        self.assertEqual(tuple(call.indices.shape), (B * 2, 1, topk))
        expected = torch.full((B * 2, topk), -1, dtype=torch.int32, device=device)
        expected_len = []
        for request_idx, end in enumerate(cache.ends.tolist()):
            for s in range(2):
                pos = end - 2 + s
                count = pos + 1
                flat = request_idx * 2 + s
                expected[flat, :count] = (
                    torch.arange(count, device=device, dtype=torch.int32)
                    + request_idx * width
                )
                expected_len.append(count)
        torch.testing.assert_close(
            call.indices, expected.view(B * 2, 1, topk), rtol=0, atol=0
        )
        torch.testing.assert_close(
            call.topk_length,
            torch.tensor(expected_len, device=device, dtype=torch.int32),
            rtol=0,
            atol=0,
        )
        # eager parity on the identical state. The verify arm accumulates
        # the association difference over the whole live history (eager:
        # per-key vc expansion rounded to bf16, then PV; kernel path: PV
        # over latents in fp32, then one vc projection) — the R1
        # verify-arm tolerance class, hence 2e-2.
        module.use_flash_mla_decode = False
        starts = [n - 1 for n in lengths]
        history = _history(args, starts, device)
        with torch.no_grad():
            ref = module(
                hidden,
                positions,
                FakeIndexedCache(args, history, starts, q_len=2),
            )
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    def test_indexed_mock_flash_matches_eager_module(self):
        self._parity_indexed()

    def test_indexed_sink_heavy_case_matches_eager(self):
        # Dominant sinks (|sink| ~ 8): the kernel's exp(lse)/(exp(lse)+e^sink)
        # formula must track the eager append-column softmax closely —
        # count-independent (identically holds at count ~ 2001 vs 512).
        self._parity_indexed(sink_scale=8.0)

    def test_indexed_bit_exact_exactly_representable_case(self):
        # The bit-exact construction (see _exact_attn_weights) at the
        # indexed layer (32 heads): B=2, one visible key per request (the
        # query's own — the request's first token), so the flash path
        # (through the mocked kernel-contract formula) and the eager
        # oracle must land on IDENTICAL bits. Zero adapter plumbing drift
        # on the indexed arm; the tolerance-level diffs of the real-kernel
        # parity cases are then attributable to the kernel's own rounding.
        device = "cuda"
        args = _kernel_args()
        module = Hy4GatedMla(
            args, _exact_attn_weights(args, layer_id=1, device=device), 1, Hy4Rope(args)
        )
        starts = [0, 0]
        hidden = _hidden(args, [0, 0], device, q_len=1)
        positions = torch.zeros(2, 1, dtype=torch.long, device=device)
        history = _history(args, [0, 0], device)
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(hidden, positions, FakeIndexedCache(args, history, starts))
        module.use_flash_mla_decode = True
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            got = module(hidden, positions, FakeIndexedCache(args, history, starts))
        self.assertEqual(len(calls), 1)
        # the mocked kernel saw exactly one live row per query
        self.assertEqual(int(calls[0].topk_length.max()), 1)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def _parity_indexed(self, q_len=1, sink_scale=1.0):
        device = "cuda"
        args = _kernel_args()
        module = _indexed_module(args, device, use_flash=True, sink_scale=sink_scale)
        lengths = (2000, 130, 7)
        starts = [n - (q_len - 1) for n in lengths]
        hidden = _hidden(args, lengths, device, q_len=q_len)
        positions = torch.tensor(starts, device=device).view(-1, 1) + torch.arange(
            q_len, device=device
        )
        history = _history(args, starts, device)
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref_cache = FakeIndexedCache(args, history, starts, q_len=q_len)
            ref = module(
                hidden,
                positions,
                ref_cache,
                indexer_position_ids=ref_cache.indexer_position_ids,
            )
        calls = []
        module.use_flash_mla_decode = True
        with _with_mock_native(calls), torch.no_grad():
            flash_cache = FakeIndexedCache(args, history.clone(), starts, q_len=q_len)
            got = module(
                hidden,
                positions,
                flash_cache,
                indexer_position_ids=flash_cache.indexer_position_ids,
            )
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(got, ref, **TOL)


@unittest.skipUnless(_CUDA, "device gate requires cuda tensors")
class DispatchGateTest(unittest.TestCase):
    """Every non-decode-arm shape takes the eager branch — the mock is
    never called and the output matches the flag-off run. The indexed
    variants pin the dense-regime gate: the arm rides only when the
    indexer contribution is a no-op (indexer absent, or the whole batch
    at/below the indexer's dense-shortcut threshold — the SAME
    ``cache.K_max`` limit ``token_mask`` consumes)."""

    LENGTHS = (700, 64, 5)
    # Shrunk indexer budget for the boundary tests: group_topk 16 ->
    # candidate_topk 64 (the released pin's 512 -> 2048 is too long to
    # build per test); the gate compares against args.candidate_topk, so
    # the boundary semantics are identical at either scale.
    IDX_GROUP_TOPK = 16

    def _setup(self, device="cuda", layer_types=None):
        args = _kernel_args(**({"layer_types": layer_types} if layer_types else {}))
        module = _sliding_module(args, device, use_flash=True)
        return args, module

    def _setup_indexed(self, device="cuda", group_topk=None, indexer=False):
        kw = {}
        if group_topk is not None:
            kw["indexer_group_topk"] = group_topk
        args = _kernel_args(**kw)
        module = _indexed_module(args, device, use_flash=True, indexer=indexer)
        return args, module

    def _tensors(self, args, device, q_len=1, lengths=None):
        lengths = lengths or self.LENGTHS
        starts = [max(0, n - (q_len - 1)) for n in lengths]
        hidden = _hidden(args, lengths, device, q_len=q_len)
        positions = torch.tensor(starts, device=device).view(-1, 1) + torch.arange(
            q_len, device=device
        )
        history = _history(args, starts, device)
        return hidden, positions, starts, history

    def _assert_eager(self, module, args, hidden, positions, history, starts, q_len=1):
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(
                hidden, positions, FakeWindowCache(args, history, starts, q_len=q_len)
            )
        calls = []
        module.use_flash_mla_decode = True
        with _with_mock_native(calls), torch.no_grad():
            got = module(
                hidden,
                positions,
                FakeWindowCache(args, history.clone(), starts, q_len=q_len),
            )
        self.assertEqual(calls, [])
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def _run_indexed(self, module, args, lengths, q_len=1, hide_k_max=False):
        """Flag-off reference then flag-on run over IDENTICAL fresh
        indexed caches; returns (ref, got, calls)."""
        device = "cuda"
        hidden, positions, starts, history = self._tensors(
            args, device, q_len=q_len, lengths=lengths
        )
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref_cache = FakeIndexedCache(
                args, history, starts, q_len=q_len, hide_k_max=hide_k_max
            )
            ref = module(
                hidden,
                positions,
                ref_cache,
                indexer_position_ids=ref_cache.indexer_position_ids,
            )
        calls = []
        module.use_flash_mla_decode = True
        with _with_mock_native(calls), torch.no_grad():
            flash_cache = FakeIndexedCache(
                args, history.clone(), starts, q_len=q_len, hide_k_max=hide_k_max
            )
            got = module(
                hidden,
                positions,
                flash_cache,
                indexer_position_ids=flash_cache.indexer_position_ids,
            )
        return ref, got, calls

    def test_prefill_scale_q_len_takes_kernel(self):
        # P7: q_len past the old DECODE_MAX_Q_LEN (within
        # PREFILL_MAX_Q_LEN) takes the kernel lane now — dispatch pin
        # (real-kernel parity lives in PrefillContractTest).
        device = "cuda"
        args, module = self._setup()
        q_len = flash_mla_decode.DECODE_MAX_Q_LEN + 1
        hidden, positions, starts, history = self._tensors(args, device, q_len=q_len)
        calls = []
        module.use_flash_mla_decode = True
        with _with_mock_native(calls), torch.no_grad():
            module(
                hidden,
                positions,
                FakeWindowCache(args, history, starts, q_len=q_len),
            )
        self.assertEqual(len(calls), 1)

    def test_beyond_prefill_bound_stays_eager(self):
        # q_len past PREFILL_MAX_Q_LEN: the eager body (workspace bound)
        device = "cuda"
        args, module = self._setup()
        q_len = flash_mla_decode.PREFILL_MAX_Q_LEN + 1
        hidden, positions, starts, history = self._tensors(args, device, q_len=q_len)
        self._assert_eager(
            module, args, hidden, positions, history, starts, q_len=q_len
        )

    def test_indexed_prefill_scale_q_len_takes_kernel(self):
        # P7: the indexed arm's S bound tracks PREFILL_MAX_Q_LEN too
        # (dense-shortcut regime) — dispatch pin via the mock seam.
        device = "cuda"
        args, module = self._setup_indexed(device)
        q_len = flash_mla_decode.DECODE_MAX_Q_LEN + 1
        hidden, positions, starts, history = self._tensors(
            args, device, q_len=q_len, lengths=(50,)
        )
        calls = []
        module.use_flash_mla_decode = True
        with _with_mock_native(calls), torch.no_grad():
            module(
                hidden,
                positions,
                FakeIndexedCache(args, history, starts, q_len=q_len),
            )
        self.assertEqual(len(calls), 1)

    def test_indexed_beyond_prefill_bound_stays_eager(self):
        device = "cuda"
        args, module = self._setup_indexed(device)
        q_len = flash_mla_decode.PREFILL_MAX_Q_LEN + 1
        hidden, positions, starts, history = self._tensors(
            args, device, q_len=q_len, lengths=(50,)
        )
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(
                hidden, positions, FakeIndexedCache(args, history, starts, q_len=q_len)
            )
        calls = []
        module.use_flash_mla_decode = True
        with _with_mock_native(calls), torch.no_grad():
            got = module(
                hidden,
                positions,
                FakeIndexedCache(args, history.clone(), starts, q_len=q_len),
            )
        self.assertEqual(calls, [])
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_indexed_rides_with_real_indexer_at_boundary(self):
        # The production wiring rides: a REAL indexer (every indexed
        # layer has one) with the whole batch in its dense-shortcut
        # regime. Boundary pin: K_max == candidate_topk (group_topk 16 x
        # ratio 4 = 64) RIDES — the <= mirror of indexer.token_mask's own
        # dense decision (a > here is the decline case below), so the two
        # decisions cannot diverge.
        device = "cuda"
        args, module = self._setup_indexed(
            device, group_topk=self.IDX_GROUP_TOPK, indexer=True
        )
        # starts 63 + q_len 1 -> ends 64 == candidate_topk: the boundary.
        ref, got, calls = self._run_indexed(module, args, (63,))
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(got, ref, **TOL)

    def test_indexed_past_topk_takes_r4_recall_lane(self):
        # Past the threshold the DENSE arm declines (it would over-attend)
        # — and the R4 RECALL lane takes over instead: the [B,1,K] mask
        # compacts to row ids and the flash core runs over exactly the
        # causal-AND-recalled set. The mock seam captures ONE kernel
        # call; the output matches the flag-off eager run at the flash
        # arm's bf16 tolerance (the same visible set, different kernel).
        device = "cuda"
        args, module = self._setup_indexed(
            device, group_topk=self.IDX_GROUP_TOPK, indexer=True
        )
        # starts 64 + q_len 1 -> ends 65 = candidate_topk + 1: the sparse
        # machine runs (65 > 64) and its mask is load-bearing.
        ref, got, calls = self._run_indexed(module, args, (64,))
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    def test_indexed_kv_limit_none_r4_rides_on_mask(self):
        # kv_limit (cache.K_max) hidden: the DENSE arm declines
        # conservatively (its bound is unknown) — but the R4 recall lane
        # needs no bound (the mask IS the set definition): it rides with
        # the exact causal-AND-recalled selection, the mock seam fires
        # once, and the output matches flag-off at the flash tolerance.
        device = "cuda"
        args, module = self._setup_indexed(
            device, group_topk=self.IDX_GROUP_TOPK, indexer=True
        )
        ref, got, calls = self._run_indexed(module, args, (50,), hide_k_max=True)
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    def test_flag_off_stays_eager(self):
        device = "cuda"
        args, module = self._setup()
        module.use_flash_mla_decode = False
        hidden, positions, starts, history = self._tensors(args, device)
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            got = module(hidden, positions, FakeWindowCache(args, history, starts))
        self.assertEqual(calls, [])
        self.assertEqual(tuple(got.shape), (len(self.LENGTHS), 1, args.dim))

    def test_oracle_cache_without_kv_lens_stays_eager(self):
        device = "cuda"
        args, module = self._setup()
        module.use_flash_mla_decode = True
        hidden = _hidden(args, [4], device)
        positions = torch.zeros(1, 1, dtype=torch.long, device=device)
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            got = module(hidden, positions, OracleKVCache())
        self.assertEqual(calls, [])
        self.assertEqual(tuple(got.shape), (1, 1, args.dim))

    def test_grad_mode_stays_eager(self):
        # The adapter gates on grad mode (no kernel backward): a
        # grad-enabled forward takes the eager branch.
        device = "cuda"
        args, module = self._setup()
        hidden, positions, starts, history = self._tensors(args, device)
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(hidden, positions, FakeWindowCache(args, history, starts))
        calls = []
        module.use_flash_mla_decode = True
        with _with_mock_native(calls):
            # NOT under no_grad — grad mode is the gate under test
            got = module(
                hidden, positions, FakeWindowCache(args, history.clone(), starts)
            )
        self.assertEqual(calls, [])
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_wheel_missing_falls_back_to_eager(self):
        # sys.modules["flash_mla"] = None makes `import flash_mla` raise
        # ImportError; the availability cache must be reset so the probe
        # re-runs (it is cached for the process).
        device = "cuda"
        args, module = self._setup()
        hidden, positions, starts, history = self._tensors(args, device)
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(hidden, positions, FakeWindowCache(args, history, starts))
        module.use_flash_mla_decode = True
        with _patch_sys_modules(
            {"flash_mla_legacy": None, "flash_mla": None}
        ), patch.dict(flash_mla_decode._NATIVE_CACHE, clear=True):
            with torch.no_grad():
                got = module(
                    hidden,
                    positions,
                    FakeWindowCache(args, history.clone(), starts),
                )
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_cpu_tensors_gate_miss(self):
        # CPU tensors: the adapter returns None BEFORE any kernel call
        # (the device gate) — pinned directly.
        args, module = self._setup(device="cpu")
        hidden = _hidden(args, [5], "cpu")
        q, gate, latent, rope, _ = _project_ref(module, hidden)
        q_pass, q_rot = q.split([module.nope, module.rope_dim], dim=-1)
        full = (torch.randn(1, 5, 576) * 0.5).to(torch.bfloat16)
        lens = torch.tensor([5], dtype=torch.long)
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            out = flash_mla_decode.sliding_window_flash_mla(
                q_nope=q_pass,
                q_pe=q_rot,
                kc=module.kc,
                vc=module.vc,
                gate=gate,
                sink=module.sink,
                latent_full=full[..., :512],
                rope_full=full[..., 512:],
                kv_lens=lens,
                q_len=1,
                window=module.window,
                scale=module.scale,
            )
        self.assertIsNone(out)
        self.assertEqual(calls, [])

    def test_indexed_flag_off_stays_eager(self):
        device = "cuda"
        args, module = self._setup_indexed(device)
        module.use_flash_mla_decode = False
        hidden, positions, starts, history = self._tensors(
            args, device, lengths=(2000, 130, 7)
        )
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            got = module(
                hidden,
                positions,
                FakeIndexedCache(args, history, starts),
            )
        self.assertEqual(calls, [])
        self.assertEqual(tuple(got.shape), (3, 1, args.dim))

    def test_indexed_oracle_cache_without_kv_lens_stays_eager(self):
        # Oracle caches serve exact reads with no kv_lens: the indexed
        # dispatch requires lens (the read frame), so it declines — the
        # module/oracle test surface stays eager.
        device = "cuda"
        args, module = self._setup_indexed(device)
        module.use_flash_mla_decode = True
        hidden = _hidden(args, [4], device)
        positions = torch.zeros(1, 1, dtype=torch.long, device=device)
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            got = module(hidden, positions, OracleKVCache())
        self.assertEqual(calls, [])
        self.assertEqual(tuple(got.shape), (1, 1, args.dim))

    def test_indexed_grad_mode_stays_eager(self):
        # The adapter gates on grad mode (no kernel backward): a
        # grad-enabled indexed forward takes the eager branch.
        device = "cuda"
        args, module = self._setup_indexed(device)
        hidden, positions, starts, history = self._tensors(
            args, device, lengths=(2000, 130, 7)
        )
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(hidden, positions, FakeIndexedCache(args, history, starts))
        calls = []
        module.use_flash_mla_decode = True
        with _with_mock_native(calls):
            # NOT under no_grad — grad mode is the gate under test
            got = module(
                hidden, positions, FakeIndexedCache(args, history.clone(), starts)
            )
        self.assertEqual(calls, [])
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_indexed_wheel_missing_falls_back_to_eager(self):
        # sys.modules["flash_mla"] = None makes `import flash_mla` raise
        # ImportError; the availability cache must be reset so the probe
        # re-runs (it is cached for the process).
        device = "cuda"
        args, module = self._setup_indexed(device)
        hidden, positions, starts, history = self._tensors(
            args, device, lengths=(2000, 130, 7)
        )
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(hidden, positions, FakeIndexedCache(args, history, starts))
        module.use_flash_mla_decode = True
        with _patch_sys_modules(
            {"flash_mla_legacy": None, "flash_mla": None}
        ), patch.dict(flash_mla_decode._NATIVE_CACHE, clear=True):
            with torch.no_grad():
                got = module(
                    hidden,
                    positions,
                    FakeIndexedCache(args, history.clone(), starts),
                )
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_indexed_cpu_tensors_gate_miss(self):
        # CPU tensors: the indexed entry returns None BEFORE any kernel
        # call (the device gate) — pinned directly.
        args, module = self._setup_indexed(device="cpu")
        hidden = _hidden(args, [5], "cpu")
        q, gate, latent, rope, _ = _project_ref(module, hidden)
        q_pass, q_rot = q.split([module.nope, module.rope_dim], dim=-1)
        full = (torch.randn(1, 5, 576) * 0.5).to(torch.bfloat16)
        lens = torch.tensor([5], dtype=torch.long)
        calls = []
        with _with_mock_native(calls), torch.no_grad():
            out = flash_mla_decode.dense_causal_flash_mla(
                q_nope=q_pass,
                q_pe=q_rot,
                kc=module.kc,
                vc=module.vc,
                gate=gate,
                sink=module.sink,
                latent_full=full[..., :512],
                rope_full=full[..., 512:],
                kv_lens=lens,
                q_len=1,
                scale=module.scale,
            )
        self.assertIsNone(out)
        self.assertEqual(calls, [])


# ---------------------------------------------------------------------------
# real-kernel parity over the paged bridge (SM90a/SM100f pools)
# ---------------------------------------------------------------------------


def _skip_unless_real_kernel(testcase):
    # The bf16 sparse-fwd kernel's in-repo CI evidence lane is the SM100
    # family (dsv41 test_v41_flash_mla_cache_format gates the same way);
    # the sm100 test target rides SM100_ARM/SM103 pools.
    if torch.cuda.get_device_capability()[0] != 10:
        testcase.skipTest("FlashMLA sparse fwd: SM100-family CI lane")
    try:
        from rtp_llm.models_py.utils.flash_mla_legacy import get_legacy_flash_mla

        get_legacy_flash_mla()
    except ImportError:
        testcase.skipTest("flash-mla wheel not importable")


@unittest.skipUnless(_CUDA, "requires CUDA")
class RealKernelPagedParityTest(unittest.TestCase):
    """The module's DECODE step over the real PagedHy4Cache bridge for
    BOTH layer types (real pools, real block tables, tokens_per_block=3
    deliberately misaligned with the window/group boundaries): flash vs
    eager on the SAME pool state — the decode writes are idempotent, so
    the flag-off and flag-on runs see identical caches. The kernel call
    is counted through the dsv41 wrapper seam: a silent eager fallback
    fails the count. The indexed variants run the hy_kv full-history
    read (the indexer-None module rides any K_max; the full-stack case
    wires the real indexer + its indexer_kv pool and rides inside the
    shrunk dense regime)."""

    def _run_case(
        self,
        lengths,
        q_len=1,
        sink_scale=1.0,
        tol=None,
        indexed=False,
        group_topk=None,
        use_indexer=False,
    ):
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        _skip_unless_real_kernel(self)
        device = torch.device("cuda")
        args = _kernel_args(
            **({"indexer_group_topk": group_topk} if group_topk is not None else {})
        )
        if indexed:
            module = _indexed_module(
                args,
                device,
                use_flash=False,
                sink_scale=sink_scale,
                indexer=use_indexer,
            )
        else:
            module = _sliding_module(
                args, device, use_flash=False, sink_scale=sink_scale
            )
        totals = [int(n) + q_len for n in lengths]  # + this step's tokens
        pool = build_paged_test_cache(
            args, tokens_per_block=3, num_blocks=max(64, sum(totals)), device="cuda"
        )
        # Standalone B=1 prefills (engine-style: each forward its own
        # tables, first_block keeps the requests' blocks disjoint).
        next_block = 0
        for n in lengths:
            pre_map = build_paged_test_attention_inputs(
                [int(n) + q_len],
                tokens_per_block=3,
                device="cuda",
                first_block=next_block,
            )
            next_block += -(-(int(n) + q_len) // 3)
            pre = PagedHy4Cache(args, pool, pre_map, 0, int(n), device)
            hidden = (torch.randn(1, int(n), args.dim, device=device) * 0.5).to(
                torch.bfloat16
            )
            positions = torch.arange(int(n), device=device).view(1, int(n))
            with torch.no_grad():
                module(
                    hidden,
                    positions,
                    pre,
                    indexer_position_ids=pre.indexer_position_ids if indexed else None,
                )
        # The decode step: one shared cache, eager first then flash — the
        # update writes are idempotent, so both runs see the same state.
        decode_map = build_paged_test_attention_inputs(
            totals, tokens_per_block=3, device="cuda"
        )
        starts = torch.tensor(lengths, dtype=torch.long, device=device)
        decode = PagedHy4Cache(args, pool, decode_map, starts, q_len, device)
        hidden = _hidden(args, lengths, device, q_len=q_len)
        positions = starts.view(-1, 1).clone() + torch.arange(q_len, device=device)
        indexer_positions = decode.indexer_position_ids if indexed else None
        with torch.no_grad():
            ref = module(
                hidden, positions, decode, indexer_position_ids=indexer_positions
            )

        from rtp_llm.models_py.utils.flash_mla_legacy import get_legacy_flash_mla

        fm_mod = get_legacy_flash_mla()
        calls = []
        real = fm_mod.flash_mla_sparse_fwd

        def counting(*kernel_args, **kernel_kwargs):
            calls.append(1)
            return real(*kernel_args, **kernel_kwargs)

        counting.__module__ = fm_mod.__name__
        module.use_flash_mla_decode = True
        with patch.object(fm_mod, "flash_mla_sparse_fwd", counting):
            with torch.no_grad():
                got = module(
                    hidden,
                    positions,
                    decode,
                    indexer_position_ids=indexer_positions,
                )
        module.use_flash_mla_decode = False
        self.assertEqual(len(calls), 1, "the flash path must dispatch, not fall back")
        torch.testing.assert_close(got, ref, **(tol or _REAL_TOL))

    def test_mixed_window_lengths(self):
        # Long (window truncated at 512) / block-edge 64 / sub-tile 5.
        self._run_case([700, 64, 5])

    def test_real_shape_b2_k600(self):
        # The spec equivalence shape: B=2, S=1, ~600 keys per request —
        # both requests past the 512 window boundary (full truncation).
        # Tolerance: _REAL_TOL (see its measured rationale — the family
        # atol is marginal for two-path bf16 module parity).
        self._run_case([600, 600])

    def test_window_boundary_512_and_511(self):
        self._run_case([512, 511])

    def test_tiny_history_single_request(self):
        # W=3 -> indices padded to 64 with a -1 tail: the B_TOPK contract.
        # Short-window tolerance (root-caused on SM103 + the real wheel):
        # the kernel is exact here — its lse matches an fp64 recomputation
        # to 3e-7 — but at K=3 the attention output is single-key-dominated
        # (|attn| ~ 1 vs ~0.05 at K=512), so the two paths' bf16
        # rounding-point divergence (see _REAL_TOL) is sqrt(512/3) ~ 13x
        # the K=512 scale in the worst case; measured module diff 0.0112.
        # The case pins the topk-padding discipline (W < 64 -> -1 tail +
        # topk_length = W, which the numerics-tight K=512 cases cannot
        # exercise) — hence 1.5x _REAL_TOL.
        self._run_case([3], tol=dict(rtol=3e-2, atol=3e-2))

    def test_sink_heavy_parity(self):
        self._run_case([700, 64, 5], sink_scale=8.0)

    def test_verify_width_q_len_2(self):
        # Target-verify arm: per-query window indices over the real bridge.
        self._run_case([700, 64, 5], q_len=2)

    # -- indexed (dense-causal) arm over the real bridge ------------------

    def test_indexed_mixed_lengths(self):
        # Mixed lengths over the FULL-history read: long 2000 (inside the
        # released dense regime 2048) / block-edge 130 / sub-tile 7. The
        # indexer-None module rides any K_max; the counts (up to 2001)
        # are 4x the sliding window's — the two-path bf16 rounding class
        # measured in _REAL_TOL applies unchanged (larger softmax
        # denominators, same ulp-scale behavior).
        self._run_case([2000, 130, 7], indexed=True)

    def test_indexed_2048_boundary_pair(self):
        # The dense-regime boundary pair: K_max 2049 (2048 + the decode
        # token — past the released candidate_topk) and 513. The
        # indexer-None module rides past the threshold too (its eager
        # reference is pure causal for ANY kv_len); the REAL-indexer
        # decline past the boundary is pinned in DispatchGateTest.
        self._run_case([2048, 512], indexed=True)

    def test_indexed_tiny_history_single_request(self):
        # K=4 -> indices padded to 64 with a -1 tail: the B_TOPK contract
        # on the indexed arm; 1.5x _REAL_TOL per the sliding short-K
        # rationale (few-key-dominated attention output).
        self._run_case([3], indexed=True, tol=dict(rtol=3e-2, atol=3e-2))

    def test_indexed_sink_heavy_parity(self):
        self._run_case([2000, 130, 7], indexed=True, sink_scale=8.0)

    def test_indexed_verify_width_q_len_2(self):
        # Target-verify arm: per-query dense-causal bounds over the real
        # full-history bridge.
        self._run_case([2000, 130, 7], indexed=True, q_len=2)

    def test_indexed_full_stack_real_indexer_rides(self):
        # The production wiring: a REAL indexer (token-key writes into the
        # real indexer_kv pool, its ones-shortcut mask consumed by the
        # eager reference) with the whole batch inside the shrunk dense
        # regime (group_topk 16 -> candidate_topk 64; K_max 61 <= 64) —
        # the dispatch rides and matches the eager reference.
        self._run_case([60, 40], indexed=True, group_topk=16, use_indexer=True)


@unittest.skipUnless(_CUDA, "requires CUDA")
class GraphCaptureTest(unittest.TestCase):
    """The adapter's graph-capture discipline, made executable: capture ONE
    adapter call per arm (``sliding_window_flash_mla`` /
    ``dense_causal_flash_mla``) on fixed-shape inputs (real wheel,
    warmup-primed), then replay after overwriting the input CONTENTS —
    the replayed graph must recompute the query indices from the new
    ``kv_lens`` and match a fresh non-captured run bit-for-bit. A host
    sync anywhere in the adapter (an ``.item()``/``int(tensor)`` shortcut,
    a data-dependent host branch) aborts the capture; indices captured as
    baked values instead of computed would fail the refreshed replay.
    (``flash_mla_sparse_fwd`` needs no persistent sched_meta — see the
    module's graph-capture notes; this entry's only capture obligation is
    the sync-free, content-driven op stream. The indexed arm adds no new
    obligations — width/K_max come from host shape metadata, the index
    math is elementwise on device kv_lens, the dense-regime gate is a
    host branch evaluated at capture time — and pins both the sub-64
    topk tail and the multi-tile topk width past 64.)"""

    def test_capture_replay_refreshes_inputs(self):
        _skip_unless_real_kernel(self)
        device = torch.device("cuda")
        args = _kernel_args()
        module = _sliding_module(args, device, use_flash=False)
        B, S, H = 2, 1, module.heads
        W = 40  # < the 64-wide topk pad: the -1-tail path under capture
        torch.manual_seed(5)

        def randn_bf16(*shape):
            return (torch.randn(*shape, device=device) * 0.5).to(torch.bfloat16)

        # Stable-address input buffers (the engine's static-input shape):
        q_nope = randn_bf16(B, S, H, module.nope)
        q_pe = randn_bf16(B, S, H, module.rope_dim)
        gate = randn_bf16(B, S, H, module.v)
        latent_full = randn_bf16(B, W, module.kv_lora)
        rope_full = randn_bf16(B, W, module.rope_dim)
        kv_lens = torch.tensor([W, 17], dtype=torch.int32, device=device)

        def call():
            return flash_mla_decode.sliding_window_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=module.kc,
                vc=module.vc,
                gate=gate,
                sink=module.sink,
                latent_full=latent_full,
                rope_full=rope_full,
                kv_lens=kv_lens,
                q_len=S,
                window=module.window,
                scale=module.scale,
            )

        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup), torch.no_grad():
            for _ in range(3):
                call()  # primes the wheel-probe cache and any lazy init
        torch.cuda.current_stream().wait_stream(warmup)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            out = call()

        def assert_replay_matches_fresh():
            with torch.no_grad():
                expected = call()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

        assert_replay_matches_fresh()
        # Refresh the CONTENTS at the same addresses — swapped per-request
        # window widths (the indices must be recomputed, not baked), new
        # q/kv/gate values — and replay again.
        q_nope.copy_(randn_bf16(B, S, H, module.nope))
        q_pe.copy_(randn_bf16(B, S, H, module.rope_dim))
        gate.copy_(randn_bf16(B, S, H, module.v))
        latent_full.copy_(randn_bf16(B, W, module.kv_lora))
        rope_full.copy_(randn_bf16(B, W, module.rope_dim))
        kv_lens.copy_(torch.tensor([17, W], dtype=torch.int32, device=device))
        assert_replay_matches_fresh()

    def test_indexed_capture_replay_refreshes_inputs(self):
        _skip_unless_real_kernel(self)
        device = torch.device("cuda")
        args = _kernel_args()
        module = _indexed_module(args, device, use_flash=False)
        B, S, H = 2, 1, module.heads  # 32 — the wrapper pads to 64
        torch.manual_seed(5)

        def randn_bf16(*shape):
            return (torch.randn(*shape, device=device) * 0.5).to(torch.bfloat16)

        def run_width(W):
            # One capture/replay cycle at read width W: W=40 exercises
            # the -1 tail inside the 64-wide topk pad; W=130 (topk 192)
            # the multi-tile topk path — both under capture.
            q_nope = randn_bf16(B, S, H, module.nope)
            q_pe = randn_bf16(B, S, H, module.rope_dim)
            gate = randn_bf16(B, S, H, module.v)
            latent_full = randn_bf16(B, W, module.kv_lora)
            rope_full = randn_bf16(B, W, module.rope_dim)
            kv_lens = torch.tensor([W, 17], dtype=torch.int32, device=device)

            def call():
                return flash_mla_decode.dense_causal_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=module.kc,
                    vc=module.vc,
                    gate=gate,
                    sink=module.sink,
                    latent_full=latent_full,
                    rope_full=rope_full,
                    kv_lens=kv_lens,
                    q_len=S,
                    scale=module.scale,
                )

            warmup = torch.cuda.Stream()
            warmup.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup), torch.no_grad():
                for _ in range(3):
                    call()  # primes the wheel-probe cache and any lazy init
            torch.cuda.current_stream().wait_stream(warmup)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.no_grad():
                out = call()

            def assert_replay_matches_fresh():
                with torch.no_grad():
                    expected = call()
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

            assert_replay_matches_fresh()
            # Refresh the CONTENTS at the same addresses — swapped
            # per-request live histories (the dense-causal bounds must be
            # recomputed, not baked), new q/kv/gate values — and replay.
            q_nope.copy_(randn_bf16(B, S, H, module.nope))
            q_pe.copy_(randn_bf16(B, S, H, module.rope_dim))
            gate.copy_(randn_bf16(B, S, H, module.v))
            latent_full.copy_(randn_bf16(B, W, module.kv_lora))
            rope_full.copy_(randn_bf16(B, W, module.rope_dim))
            kv_lens.copy_(torch.tensor([17, W], dtype=torch.int32, device=device))
            assert_replay_matches_fresh()

        run_width(40)  # < the 64-wide topk pad: the -1-tail path
        run_width(130)  # topk 192: the multi-tile topk path


class PrefillContractTest(unittest.TestCase):
    """P7: the dispatch gate admits prefill chunk widths (up to
    PREFILL_MAX_Q_LEN) — past the old DECODE_MAX_Q_LEN=8 boundary, the
    same per-token index machinery, kernel call, and eager parity hold."""

    LENGTHS = (900, 620, 130)

    def _prefill_parity(self, q_len):
        _skip_unless_real_kernel(self)
        device = "cuda"
        args = _kernel_args(swa_heads=64)
        module = _sliding_module(args, device, use_flash=True)
        starts = [n - (q_len - 1) for n in self.LENGTHS]
        hidden = _hidden(args, self.LENGTHS, device, q_len=q_len)
        positions = torch.tensor(starts, device=device).view(-1, 1) + torch.arange(
            q_len, device=device
        )
        history = _history(args, starts, device)
        cache = FakeWindowCache(args, history, starts, q_len=q_len)
        with torch.no_grad():
            got = module(hidden, positions, cache)
        module.use_flash_mla_decode = False
        with torch.no_grad():
            ref = module(hidden, positions, cache)
        # the verify-arm tolerance class (association-order bf16 ulps
        # accumulated over a long row; see test_verify_block_contract)
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_prefill_s9_across_old_boundary(self):
        # one past the old DECODE_MAX_Q_LEN: still the kernel lane
        self._prefill_parity(q_len=9)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_prefill_s64(self):
        self._prefill_parity(q_len=64)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_prefill_s512_chunk(self):
        # the engine's chunk granularity at real geometry: q_len=512 over
        # full histories (starts >= 0 for every request)
        saved = PrefillContractTest.LENGTHS
        PrefillContractTest.LENGTHS = (900, 620, 700)
        try:
            self._prefill_parity(q_len=512)
        finally:
            PrefillContractTest.LENGTHS = saved

    def test_prefill_dispatch_gate_value(self):
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode

        self.assertEqual(flash_mla_decode.DECODE_MAX_Q_LEN, 8)
        self.assertEqual(flash_mla_decode.PREFILL_MAX_Q_LEN, 512)
        self.assertGreater(
            flash_mla_decode.PREFILL_MAX_Q_LEN, flash_mla_decode.DECODE_MAX_Q_LEN
        )


class R4RecallLaneTest(unittest.TestCase):
    """The indexed layer's recall-index flash lane: the [B,1,K] mask
    compacts to row ids and the flash core runs over ONLY the recalled
    rows — same visible set (causal AND recalled) as the eager masked
    attention; the flash arm's bf16 tolerance class."""

    def _run(self, B, K, density, seed=0):
        torch.manual_seed(seed)
        H, LORA, NOPE, ROPE, V = 4, 512, 192, 64, 256
        device = "cuda"
        # production-geometry operands
        q_nope = (torch.randn(B, 1, H, NOPE, device=device) * 0.3).to(torch.bfloat16)
        q_pe = (torch.randn(B, 1, H, ROPE, device=device) * 0.3).to(torch.bfloat16)
        kc = (torch.randn(H, NOPE, LORA, device=device) * 0.05).to(torch.bfloat16)
        vc = (torch.randn(H, V, LORA, device=device) * 0.05).to(torch.bfloat16)
        gate = (torch.randn(B, 1, H, V, device=device) * 0.3).to(torch.bfloat16)
        sink = torch.randn(H, device=device) * 0.5
        latent = (torch.randn(B, K, LORA, device=device) * 0.4).to(torch.bfloat16)
        rope = (torch.randn(B, K, ROPE, device=device) * 0.3).to(torch.bfloat16)
        kv = torch.randint(K // 2 + 1, K + 1, (B,), dtype=torch.long, device=device)
        mask = torch.rand(B, 1, K, device=device) < density
        scale = (NOPE + ROPE) ** -0.5

        from rtp_llm.models_py.modules.hy4flash.flash_mla_decode import (
            indexed_recall_flash_mla,
        )

        with torch.no_grad():
            got = indexed_recall_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                latent_full=latent,
                rope_full=rope,
                kv_lens=kv,
                indexer_mask=mask,
                width=K,
                scale=scale,
            )
        # eager reference: the masked softmax attention over the SAME set
        k_nope = torch.einsum("bkl,hol->bhko", latent.float(), kc.float())
        value = torch.einsum("bkl,hvl->bhkv", latent.float(), vc.float())
        key = torch.cat(
            [k_nope, rope.unsqueeze(1).expand(B, H, K, ROPE).float()], dim=-1
        )
        q = torch.cat([q_nope, q_pe], dim=-1).transpose(1, 2).float()  # [B,H,1,qk]
        scores = torch.matmul(q, key.transpose(-1, -2)) * scale
        neg = torch.zeros_like(scores, dtype=torch.bool)
        for b in range(B):
            neg[b, :, 0, kv[b].item() :] = True
            neg[b, :, 0, ~mask[b, 0]] = True
        scores = scores.masked_fill(neg, float("-inf"))
        sink_col = sink.view(1, H, 1, 1).expand(B, H, 1, 1)
        comb = torch.cat([scores, sink_col], dim=-1)
        comb = comb - comb.max(-1, keepdim=True).values
        probs = torch.softmax(comb, -1)[..., :-1]
        attn = torch.matmul(probs, value).to(torch.bfloat16)  # [B,H,1,V]
        attn = attn * torch.sigmoid(gate.float()).view(B, 1, H, V).transpose(1, 2)
        ref = attn.transpose(1, 2).reshape(B, 1, H * V).to(torch.bfloat16)
        return got, ref

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_recall_lane_matches_eager(self):
        _skip_unless_real_kernel(self)
        for i, (B, K, density) in enumerate(
            ((1, 2048, 0.5), (1, 4096, 0.25), (2, 2048, 0.4))
        ):
            got, ref = self._run(B, K, density, seed=i)
            self.assertIsNotNone(got, f"R4 lane declined at B{B}K{K}")
            torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


class TopkIndicesFlashMlaTest(unittest.TestCase):
    """Hy4-FP8 direct token-level DSA lane (topk_indices_flash_mla) for BOTH
    prefill (S > 1) and decode (S == 1) without dense bool mask allocation."""

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_topk_indices_flash_mla_prefill_and_decode_match_eager(self):
        from rtp_llm.models_py.modules.hy4flash.flash_mla_decode import (
            topk_indices_flash_mla,
        )

        _skip_unless_real_kernel(self)
        H, LORA, NOPE, ROPE, V = 4, 512, 192, 64, 256
        scale = (NOPE + ROPE) ** -0.5
        device = "cuda"

        for seed, (B, S, K, topk, kv_list) in enumerate(
            (
                (1, 1, 256, 128, [256]),
                (1, 4, 256, 128, [256]),
                (2, 1, 256, 128, [40, 220]),
            )
        ):
            torch.manual_seed(100 + seed)
            q_nope = (torch.randn(B, S, H, NOPE, device=device) * 0.3).to(
                torch.bfloat16
            )
            q_pe = (torch.randn(B, S, H, ROPE, device=device) * 0.3).to(torch.bfloat16)
            kc = (torch.randn(H, NOPE, LORA, device=device) * 0.05).to(torch.bfloat16)
            vc = (torch.randn(H, V, LORA, device=device) * 0.05).to(torch.bfloat16)
            gate = (torch.randn(B, S, H, V, device=device) * 0.3).to(torch.bfloat16)
            sink = torch.randn(H, device=device) * 0.5
            latent = (torch.randn(B, K, LORA, device=device) * 0.4).to(torch.bfloat16)
            rope = (torch.randn(B, K, ROPE, device=device) * 0.3).to(torch.bfloat16)
            kv_lens = torch.tensor(kv_list, dtype=torch.long, device=device)

            # Build distinct valid causal topk_indices with -1 tail for short rows.
            topk_idx = torch.full((B, S, topk), -1, dtype=torch.int32, device=device)
            topk_len = torch.empty((B, S), dtype=torch.int32, device=device)
            for b in range(B):
                for s in range(S):
                    rlen = int(kv_list[b]) - S + s + 1
                    cnt = min(rlen, topk)
                    topk_len[b, s] = cnt
                    if rlen <= topk:
                        topk_idx[b, s, :cnt] = torch.arange(
                            cnt, dtype=torch.int32, device=device
                        )
                    else:
                        perm = torch.randperm(rlen, device=device)[:topk].to(
                            torch.int32
                        )
                        topk_idx[b, s] = perm

            with torch.inference_mode():
                got = topk_indices_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    latent_full=latent,
                    rope_full=rope,
                    kv_lens=kv_lens,
                    topk_indices=topk_idx,
                    scale=scale,
                    topk_length=topk_len,
                )
            self.assertIsNotNone(
                got, f"topk_indices_flash_mla declined at B{B}S{S}K{K}"
            )

            # Eager reference over the exact same selected indices.
            k_nope = torch.einsum("bkl,hol->bhko", latent.float(), kc.float())
            value = torch.einsum("bkl,hvl->bhkv", latent.float(), vc.float())
            key = torch.cat(
                [k_nope, rope.unsqueeze(1).expand(B, H, K, ROPE).float()], dim=-1
            )
            q = torch.cat([q_nope, q_pe], dim=-1).transpose(1, 2).float()
            scores = torch.matmul(q, key.transpose(-1, -2)) * scale
            keep = torch.zeros(B, S, K, dtype=torch.bool, device=device)
            for b in range(B):
                for s in range(S):
                    sel = topk_idx[b, s]
                    sel = sel[sel >= 0].long()
                    keep[b, s, sel] = True
            scores = scores.masked_fill(~keep.unsqueeze(1), float("-inf"))
            sink_col = sink.view(1, H, 1, 1).expand(B, H, S, 1)
            comb = torch.cat([scores, sink_col], dim=-1)
            comb = comb - comb.max(-1, keepdim=True).values
            probs = torch.softmax(comb, -1)[..., :-1]
            attn = torch.matmul(probs, value).to(torch.bfloat16)
            attn = attn * torch.sigmoid(gate.float()).transpose(1, 2)
            ref = attn.transpose(1, 2).reshape(B, S, H * V).to(torch.bfloat16)
            torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@unittest.skipUnless(_CUDA, "requires CUDA")
class SparseGatherDsaAndStepIndexCacheTest(unittest.TestCase):
    """End-to-end verification of Wave B2 sparse paged KV gather (zero full-history
    KV reads), Hy4CompressedIndexer.topk_indices (S==1 & S>1, capture-safe
    fast_topk_v2_variable), and step_index_cache hoisting inside CUDA Graphs."""

    def test_compressed_and_token_dsa_sparse_paged_zero_full_read_and_graph_replay(
        self,
    ):
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.indexer import (
            Hy4CompressedIndexer,
            Hy4TokenIndexer,
        )
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )
        from rtp_llm.utils.model_weight import W

        torch.manual_seed(23)
        device = torch.device("cuda")
        B, K_hist = 2, 2300  # > candidate_topk (2048) -> sparse recall active!

        # --- 1) Hy4-Flash compressed DSA (S=1 decode & S=4 verify) ---
        args_fl = Hy4Args(
            n_layers=1,
            dim=256,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=4,
            swa_heads=4,
            layer_types=["indexed_attention"],
            indexer_types=["full"],
            mlp_layer_types=["dense"],
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
            indexer_group_topk=512,
            use_compressed_indexer=True,
            sliding_window=512,
            engram_layer_ids=[],
        )
        rope_fl = Hy4Rope(args_fl)
        lw_fl = {
            W.hy4_q_a_w: (torch.randn(128, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.mla_q_a_ln_gamma: torch.ones(128, device=device, dtype=torch.bfloat16),
            args_fl.q_b_key(0): (torch.randn(4 * 256, 128, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_kv_a_w: (torch.randn(576, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.mla_kv_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_kv_kc: (torch.randn(4, 192, 512, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_kv_vc: (torch.randn(4, 256, 512, device=device) * 0.04).to(
                torch.bfloat16
            ),
            args_fl.gate_key(0): (torch.randn(4 * 256, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            args_fl.o_key(0): (torch.randn(256, 4 * 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_post_proj_norm: torch.ones(256, device=device, dtype=torch.bfloat16),
            W.hy4_attn_sink: torch.randn(4, device=device) * 0.3,
            W.hy4_indexer_wq: (torch.randn(16 * 128, 128, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_indexer_head_w: (torch.randn(16, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_indexer_token_norm: torch.ones(
                128, device=device, dtype=torch.bfloat16
            ),
            W.hy4_indexer_kv_proj: torch.randn(128, 128, device=device) * 0.04,
            W.hy4_indexer_kgate: torch.randn(128, 128, device=device) * 0.04,
            W.hy4_indexer_key_norm: torch.ones(128, device=device),
            W.hy4_indexer_ape: torch.randn(4, 128, device=device) * 0.04,
        }
        idx_fl = Hy4CompressedIndexer(args_fl, lw_fl, rope_fl)
        attn_fl = Hy4GatedMla(args_fl, lw_fl, 0, rope_fl, indexer=idx_fl)

        for S in (1, 4):
            starts_list = [1200, K_hist]  # ragged mixed batch: 1 short + 1 long
            kv_cache = build_paged_test_cache(
                args_fl, tokens_per_block=64, num_blocks=120, device=device
            )
            # Fill pools with non-trivial finite values
            for g in kv_cache.get_layer_cache_groups(0):
                g.kv_cache_base.copy_(
                    (torch.randn_like(g.kv_cache_base.float()) * 0.2).to(torch.bfloat16)
                )
            attn_in = build_paged_test_attention_inputs(
                [s + S for s in starts_list], tokens_per_block=64, device=device
            )
            hidden = (torch.randn(B, S, 256, device=device) * 0.3).to(torch.bfloat16)
            starts_t = torch.tensor(starts_list, dtype=torch.long, device=device)
            pos = (
                (starts_t[:, None] + torch.arange(S, device=device))
                .unsqueeze(0)
                .expand(3, -1, -1)
            )
            cache_sparse = PagedHy4Cache(
                args_fl, kv_cache, attn_in, starts_t, S, device
            )
            full_reads = []
            orig_read_full = cache_sparse.read_full

            def spy_read_full(*a, **k):
                full_reads.append(1)
                return orig_read_full(*a, **k)

            cache_sparse.read_full = spy_read_full
            with torch.inference_mode():
                attn_fl.use_flash_mla_decode = True
                got, _ = attn_fl._forward_impl(
                    hidden,
                    pos,
                    cache=cache_sparse,
                    indexer_position_ids=cache_sparse.indexer_position_ids,
                )
            # For S=1, S*2048 = 2048 < K_max (2301) -> MUST skip full read completely!
            if S == 1:
                self.assertEqual(
                    len(full_reads), 0, "sparse decode must NEVER call read_full!"
                )
            # Compare against eager oracle over the same pool state
            cache_eager = PagedHy4Cache(args_fl, kv_cache, attn_in, starts_t, S, device)
            with torch.inference_mode():
                attn_fl.use_flash_mla_decode = False
                ref, _ = attn_fl._forward_impl(
                    hidden,
                    pos,
                    cache=cache_eager,
                    indexer_position_ids=cache_eager.indexer_position_ids,
                )
            attn_fl.use_flash_mla_decode = True
            torch.testing.assert_close(got, ref, rtol=3e-2, atol=3e-2)

        # --- 2) Hy4-FP8 token DSA (full + shared) zero full reads + CUDA Graph replay ---
        args_fp8 = Hy4Args(
            n_layers=2,
            dim=256,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=4,
            swa_heads=4,
            layer_types=["indexed_attention", "indexed_attention"],
            indexer_types=["full", "shared"],
            mlp_layer_types=["dense", "dense"],
            indexer_heads=32,
            indexer_head_dim=128,
            index_topk=2048,
            use_compressed_indexer=False,
            sandwich_norm=False,
            sliding_window=0,
            engram_layer_ids=[],
        )
        rope_fp8 = Hy4Rope(args_fp8)
        lw0 = {
            W.hy4_q_a_w: (torch.randn(128, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.mla_q_a_ln_gamma: torch.ones(128, device=device, dtype=torch.bfloat16),
            args_fp8.q_b_key(0): (torch.randn(4 * 256, 128, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_kv_a_w: (torch.randn(576, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.mla_kv_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_kv_kc: (torch.randn(4, 192, 512, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_kv_vc: (torch.randn(4, 256, 512, device=device) * 0.04).to(
                torch.bfloat16
            ),
            args_fp8.gate_key(0): (torch.randn(4 * 256, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            args_fp8.o_key(0): (torch.randn(256, 4 * 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_attn_sink: torch.randn(4, device=device) * 0.3,
            W.hy4_indexer_wq: (torch.randn(32 * 128, 128, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_indexer_key_norm: torch.ones(
                128, device=device, dtype=torch.bfloat16
            ),
            W.hy4_indexer_key_norm_b: torch.zeros(
                128, device=device, dtype=torch.bfloat16
            ),
            W.hy4_indexer_head_w: (torch.randn(32, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
        }
        lw1 = dict(lw0)
        lw1[args_fp8.q_b_key(1)] = lw0[args_fp8.q_b_key(0)]
        lw1[args_fp8.gate_key(1)] = lw0[args_fp8.gate_key(0)]
        lw1[args_fp8.o_key(1)] = lw0[args_fp8.o_key(0)]
        idx_tok = Hy4TokenIndexer(args_fp8, lw0, rope_fp8)
        attn0 = Hy4GatedMla(args_fp8, lw0, 0, rope_fp8, indexer=idx_tok)
        attn1 = Hy4GatedMla(args_fp8, lw1, 1, rope_fp8, indexer=None)

        starts_list = [1200, 2300]
        kv_cache2 = build_paged_test_cache(
            args_fp8, tokens_per_block=64, num_blocks=120, device=device
        )
        for lid in (0, 1):
            for g in kv_cache2.get_layer_cache_groups(lid):
                g.kv_cache_base.copy_(
                    (torch.randn_like(g.kv_cache_base.float()) * 0.2).to(torch.bfloat16)
                )
        attn_in2 = build_paged_test_attention_inputs(
            [s + 1 for s in starts_list], tokens_per_block=64, device=device
        )
        starts_t = torch.tensor(starts_list, dtype=torch.long, device=device)
        hidden = (torch.randn(B, 1, 256, device=device) * 0.3).to(torch.bfloat16)
        pos = starts_t.view(1, B, 1).expand(3, B, 1).contiguous()

        cache_g = PagedHy4Cache(
            args_fp8, kv_cache2, attn_in2, starts_t, 1, device, graph_mode=True
        )
        full_reads2 = []
        orig_rf2 = cache_g.read_full
        cache_g.read_full = lambda *a, **k: (full_reads2.append(1), orig_rf2(*a, **k))[
            1
        ]

        with torch.inference_mode():
            # Warmup (JIT + verify 0 full reads on BOTH full & shared layers!)
            o0, shared = attn0._forward_impl(hidden, pos, cache=cache_g)
            o1, _ = attn1._forward_impl(
                o0, pos, cache=cache_g, shared_topk_indices=shared
            )
            self.assertEqual(len(full_reads2), 0)

            # Capture full + shared sparse-gather decode into CUDA Graph!
            out_buf = torch.empty_like(o1)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                t0, sh = attn0._forward_impl(hidden, pos, cache=cache_g)
                t1, _ = attn1._forward_impl(
                    t0, pos, cache=cache_g, shared_topk_indices=sh
                )
                out_buf.copy_(t1)

            # Replay with mutated live hidden + refreshed ends!
            hidden.copy_((torch.randn_like(hidden.float()) * 0.4).to(torch.bfloat16))
            cache_g.write_starts_t.copy_(
                torch.tensor([1100, 2250], dtype=torch.long, device=device)
            )
            cache_g.ends.copy_(cache_g.write_starts_t + 1)
            pos.copy_(cache_g.write_starts_t.view(1, B, 1).expand(3, B, 1))
            g.replay()
            torch.cuda.synchronize()
            ref0, sh_ref = attn0._forward_impl(hidden, pos, cache=cache_g)
            ref1, _ = attn1._forward_impl(
                ref0, pos, cache=cache_g, shared_topk_indices=sh_ref
            )
            torch.testing.assert_close(out_buf, ref1, rtol=1e-2, atol=1e-2)

    def test_step_index_cache_hoists_under_inference_and_cuda_graph(self):
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode

        device = torch.device("cuda")
        kv_lens = torch.tensor([128, 512, 300, 512], dtype=torch.long, device=device)
        calls = []
        orig = flash_mla_decode._query_indices

        def spy(*a, **k):
            calls.append(1)
            return orig(*a, **k)

        flash_mla_decode._query_indices = spy
        try:
            with torch.inference_mode():
                # Warmup + capture 4 sliding-layer builds sharing one step_index_cache
                sc_warm = {}
                for _ in range(4):
                    i_w, l_w = flash_mla_decode._query_indices_memo(
                        kv_lens, 1, 512, 512, device, step_index_cache=sc_warm
                    )
                self.assertEqual(len(calls), 1)
                calls.clear()

                idx_buf = torch.empty_like(i_w)
                len_buf = torch.empty_like(l_w)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    sc_cap = {}
                    for _ in range(4):
                        gi, gl = flash_mla_decode._query_indices_memo(
                            kv_lens, 1, 512, 512, device, step_index_cache=sc_cap
                        )
                    idx_buf.copy_(gi)
                    len_buf.copy_(gl)
                self.assertEqual(len(calls), 1)

                # Mutate live kv_lens and replay -> must reflect new kv_lens!
                kv_lens.copy_(
                    torch.tensor([64, 250, 512, 17], dtype=torch.long, device=device)
                )
                g.replay()
                torch.cuda.synchronize()
                ref_i, ref_l = orig(kv_lens, 1, 512, 512, device)
                self.assertTrue(torch.equal(idx_buf, ref_i))
                self.assertTrue(torch.equal(len_buf, ref_l))
        finally:
            flash_mla_decode._query_indices = orig

    def test_wave_c_q_rope_into_and_gate_fp8_ue8m0_and_direct_paged_graph(self):
        """Wave C parity & CUDA-graph replay:
        1. 2D-grid vectorized fused_q_rope_into bit-exact vs apply_hy4_rope;
        2. sigmoid_gate_mul_flash_fp8_ue8m0 bit-exact vs unfused + decline at T>64;
        3. direct_paged_window_flash_mla (SWA) CUDA Graph capture + live replay."""
        from rtp_llm.models_py.modules.hy4flash import (
            fused_kv_write,
            ihc_epilogue_kernels,
        )
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )
        from rtp_llm.utils.model_weight import W

        device = torch.device("cuda")
        torch.manual_seed(11)

        # 1. fused_q_rope_into bit-exact across decode & prefill shapes
        for B, S, H in ((1, 1, 64), (4, 1, 32), (1, 128, 64), (2, 3, 4)):
            q_full = (torch.randn(B, S, H, 256, device=device) * 0.3).to(torch.bfloat16)
            q_rot = q_full[..., 192:]
            cos = torch.randn(B, S, 64, device=device, dtype=torch.float32)
            sin = torch.randn(B, S, 64, device=device, dtype=torch.float32)
            q_abs = torch.empty(B * S, H, 576, device=device, dtype=torch.bfloat16)
            with torch.inference_mode():
                hit = fused_kv_write.fused_q_rope_into(
                    q_rot, cos, sin, q_abs[..., 512:]
                )
                self.assertTrue(hit)
                ref, _ = apply_hy4_rope(q_rot, q_rot.new_empty(B, S, 0, 64), cos, sin)
            self.assertTrue(
                torch.equal(q_abs[..., 512:], ref.reshape(B * S, H, 64)),
                f"fused_q_rope_into mismatch at B={B} S={S} H={H}",
            )

        # 2. sigmoid_gate_mul_flash_fp8_ue8m0 parity + T>64 decline gate
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
            sgl_per_token_group_quant_fp8,
        )

        for B, S, H in ((1, 1, 32), (16, 1, 64)):
            T = B * S
            attn_hv = (torch.randn(H, T, 256, device=device) * 0.4).to(torch.bfloat16)
            gate = (torch.randn(B, S, H * 256, device=device) * 0.4).to(torch.bfloat16)
            with torch.inference_mode():
                res = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                    attn_hv, gate, B, S
                )
                self.assertIsNotNone(res)
                got_q, got_s = res
                bf16_g = ihc_epilogue_kernels.sigmoid_gate_mul_flash(
                    attn_hv, gate, B, S
                )
                ref_q, ref_s = sgl_per_token_group_quant_fp8(
                    bf16_g.reshape(T, H * 256),
                    group_size=128,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )
            self.assertTrue(torch.equal(got_s, ref_s))
            self.assertEqual((got_q.float() - ref_q.float()).abs().max().item(), 0.0)
        # Gate declines at T > 64 (prefill where separate path wins on B300)
        with torch.inference_mode():
            big_hv = torch.randn(4, 128, 256, device=device, dtype=torch.bfloat16)
            big_g = torch.randn(1, 128, 4 * 256, device=device, dtype=torch.bfloat16)
            self.assertIsNone(
                ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                    big_hv, big_g, 1, 128
                )
            )

        # 3. Direct-paged SWA FlashMLA + fused qkv_norm_rope_paged_write CUDA Graph replay
        args = Hy4Args(
            n_layers=1,
            dim=256,
            q_lora_rank=512,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=4,
            swa_heads=4,
            layer_types=["sliding_attention"],
            mlp_layer_types=["dense"],
            sliding_window=64,
            engram_layer_ids=[],
        )
        rope = Hy4Rope(args)
        lw = {
            W.hy4_q_a_w: (torch.randn(512, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.mla_q_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_q_b_w: (torch.randn(4 * 256, 512, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_kv_a_w: (torch.randn(576, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.mla_kv_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_kv_kc: (torch.randn(4 * 192 * 512, device=device) * 0.03).to(
                torch.bfloat16
            ),
            W.hy4_kv_vc: (torch.randn(4 * 256 * 512, device=device) * 0.03).to(
                torch.bfloat16
            ),
            W.hy4_gate_w: (torch.randn(4 * 256, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_o_w: (torch.randn(256, 4 * 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_post_proj_norm: torch.ones(256, device=device, dtype=torch.bfloat16),
            W.hy4_attn_sink: torch.zeros(4, device=device, dtype=torch.float32),
        }
        mod = Hy4GatedMla(args, lw, 0, rope)
        B = 2
        kv_cache = build_paged_test_cache(
            args, tokens_per_block=64, num_blocks=16, device=device
        )
        for grp in kv_cache.get_layer_cache_groups(0):
            grp.kv_cache_base.normal_(0, 0.05)
        attn_in = build_paged_test_attention_inputs(
            [128, 128], tokens_per_block=64, device=device
        )
        starts_t = torch.tensor([40, 80], dtype=torch.long, device=device)
        pos = starts_t.view(1, B, 1).expand(3, B, 1).clone()
        hidden = (torch.randn(B, 1, 256, device=device) * 0.3).to(torch.bfloat16)
        out_buf = torch.empty_like(hidden)

        with torch.inference_mode():
            cache_g = PagedHy4Cache(
                args, kv_cache, attn_in, starts_t, 1, device, graph_mode=True
            )
            mod._forward_impl(hidden, pos, cache=cache_g, step_index_cache={})
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cache_cap = PagedHy4Cache(
                    args, kv_cache, attn_in, starts_t, 1, device, graph_mode=True
                )
                res, _ = mod._forward_impl(
                    hidden, pos, cache=cache_cap, step_index_cache={}
                )
                out_buf.copy_(res)
            # Mutate live inputs + write positions and replay!
            hidden.normal_(0, 0.3)
            starts_t.copy_(torch.tensor([55, 95], dtype=torch.long, device=device))
            pos.copy_(starts_t.view(1, B, 1).expand(3, B, 1))
            g.replay()
            torch.cuda.synchronize()

            # Compare against eager (use_flash_mla_decode=False) on identical live inputs
            cache_ref = PagedHy4Cache(args, kv_cache, attn_in, starts_t, 1, device)
            mod.use_flash_mla_decode = False
            ref, _ = mod._forward_impl(hidden, pos, cache=cache_ref)
            mod.use_flash_mla_decode = True
        torch.testing.assert_close(out_buf, ref, rtol=3e-2, atol=3e-2)

    def test_build_window_phys_slots_no_ptr_aliasing_under_step_index_cache(self):
        """Regression test: temporary ``ends`` freed between CP segments must
        never collide on ``data_ptr()`` inside ``step_index_cache``."""
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode

        device = torch.device("cuda")
        table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
        sc = {}
        # Build segment 0 with ends=[10], discard temporary tensor so allocator
        # would otherwise recycle its address on segment 1 with ends=[15].
        ends0 = torch.tensor([10], dtype=torch.long, device=device)
        idx0, len0 = flash_mla_decode._build_window_phys_slots(
            ends0,
            table,
            q_len=5,
            window=None,
            max_width=10,
            seq=128,
            stride_slots=128,
            n_blocks=4,
            step_index_cache=sc,
        )
        del ends0
        ends1 = torch.tensor([15], dtype=torch.long, device=device)
        idx1, len1 = flash_mla_decode._build_window_phys_slots(
            ends1,
            table,
            q_len=5,
            window=None,
            max_width=15,
            seq=128,
            stride_slots=128,
            n_blocks=4,
            step_index_cache=sc,
        )
        torch.testing.assert_close(
            len0.cpu(), torch.tensor([6, 7, 8, 9, 10], dtype=torch.int32)
        )
        torch.testing.assert_close(
            len1.cpu(), torch.tensor([11, 12, 13, 14, 15], dtype=torch.int32)
        )
        self.assertEqual(int(idx0[4, 0, 9].item()), 9)
        self.assertEqual(int(idx0[4, 0, 10].item()), -1)
        self.assertEqual(int(idx1[4, 0, 14].item()), 14)
        self.assertEqual(int(idx1[4, 0, 15].item()), -1)

    def test_chunked_direct_paged_window_does_not_leak_step_index_cache(self):
        """Regression: chunked dense-causal direct_paged_window_flash_mla (DFLY
        long-context CP prefill) must match unchunked output bit-for-bit and
        never accumulate per-chunk temporary c_ends entries in step_index_cache."""
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode

        device = torch.device("cuda")
        torch.manual_seed(109)
        B, S, H, nope, rope_d, kv_lora, v = 1, 32, 32, 192, 64, 512, 256
        seq, n_blocks = 128, 4
        q_nope = torch.randn(B, S, H, nope, device=device, dtype=torch.bfloat16) * 0.1
        q_pe = torch.randn(B, S, H, rope_d, device=device, dtype=torch.bfloat16) * 0.1
        kc = torch.randn(H, nope, kv_lora, device=device, dtype=torch.bfloat16) * 0.05
        vc = torch.randn(H, v, kv_lora, device=device, dtype=torch.bfloat16) * 0.05
        gate = torch.randn(B, S, H, v, device=device, dtype=torch.bfloat16) * 0.1
        sink = torch.randn(H, device=device, dtype=torch.float32) * 0.1
        kv_3d = (
            torch.randn(
                n_blocks * seq, 1, kv_lora + rope_d, device=device, dtype=torch.bfloat16
            )
            * 0.1
        )
        table = torch.arange(n_blocks, device=device, dtype=torch.int32).unsqueeze(0)
        ends = torch.tensor([160], device=device, dtype=torch.long)
        scale = (nope + rope_d) ** -0.5

        with torch.inference_mode():
            ref = flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_3d,
                table=table,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends,
                q_len=S,
                window=None,
                max_width=160,
                scale=scale,
                step_index_cache=None,
            )
            self.assertIsNotNone(ref)
            orig_max = flash_mla_decode._DIRECT_PAGED_WINDOW_MAX_ELEMS
            sc = {}
            try:
                # Force 4 chunks per layer (padded_topk=192 -> chunk_s=8).
                flash_mla_decode._DIRECT_PAGED_WINDOW_MAX_ELEMS = 8 * 192
                for _ in range(5):
                    got = flash_mla_decode.direct_paged_window_flash_mla(
                        q_nope=q_nope,
                        q_pe=q_pe,
                        kc=kc,
                        vc=vc,
                        gate=gate,
                        sink=sink,
                        kv_3d=kv_3d,
                        table=table,
                        seq=seq,
                        stride_slots=seq,
                        n_blocks=n_blocks,
                        ends=ends,
                        q_len=S,
                        window=None,
                        max_width=160,
                        scale=scale,
                        step_index_cache=sc,
                    )
            finally:
                flash_mla_decode._DIRECT_PAGED_WINDOW_MAX_ELEMS = orig_max
        self.assertIsNotNone(got)
        self.assertEqual(sc, {})
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_translate_topk_phys_cache_isolated_and_evictable(self):
        """Regression: _translate_topk_to_phys_slots must store entries under
        step_index_cache['_phys_topk'] so evicting it on a new full-indexer
        layer releases old topk tables without dropping sliding-window entries."""
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode

        device = torch.device("cuda")
        table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
        ends = torch.tensor([16], dtype=torch.long, device=device)
        sc = {}
        win_res = flash_mla_decode._build_window_phys_slots(
            ends,
            table,
            q_len=4,
            window=8,
            max_width=8,
            seq=128,
            stride_slots=128,
            n_blocks=4,
            step_index_cache=sc,
        )
        topk0 = (
            torch.arange(8, device=device, dtype=torch.int32)
            .view(1, 1, 8)
            .expand(1, 4, 8)
            .contiguous()
        )
        res0 = flash_mla_decode._translate_topk_to_phys_slots(
            topk0,
            ends,
            table,
            seq=128,
            stride_slots=128,
            n_blocks=4,
            width_limit=16,
            step_index_cache=sc,
        )
        res0_hit = flash_mla_decode._translate_topk_to_phys_slots(
            topk0,
            ends,
            table,
            seq=128,
            stride_slots=128,
            n_blocks=4,
            width_limit=16,
            step_index_cache=sc,
        )
        self.assertIs(res0, res0_hit)
        self.assertIn("_phys_topk", sc)
        sc.pop("_phys_topk", None)
        self.assertNotIn("_phys_topk", sc)
        win_hit = flash_mla_decode._build_window_phys_slots(
            ends,
            table,
            q_len=4,
            window=8,
            max_width=8,
            seq=128,
            stride_slots=128,
            n_blocks=4,
            step_index_cache=sc,
        )
        self.assertIs(win_res, win_hit)

    def test_direct_paged_topk_16k_prepad(self):
        """Regression: unified 16384-token CP4 indexed pass (H=32 pre-padded to 64,
        topk=2048, deferred q_pe_cos_sin, return_fp8_ue8m0=True)."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode

        device = torch.device("cuda")
        B, S, H, nope, rope_d, kv_lora, v = 1, 16384, 32, 192, 64, 512, 256
        seq = 64
        n_blocks = 1040  # >= 65536 / 64 = 1024
        stride_slots = 64
        kv_3d = torch.randn(
            (n_blocks * stride_slots, 1, kv_lora + rope_d),
            dtype=torch.bfloat16,
            device=device,
        )
        table = torch.arange(1024, dtype=torch.int32, device=device).view(1, 1024)
        kv_lens = torch.tensor([65536], dtype=torch.long, device=device)
        topk_indices = (
            torch.arange(2048, dtype=torch.int32, device=device)
            .view(1, 1, 2048)
            .expand(1, S, 2048)
            .contiguous()
        )
        topk_len = torch.full((1, S), 2048, dtype=torch.int32, device=device)
        q_nope = torch.randn((B, S, H, nope), dtype=torch.bfloat16, device=device)
        q_pe = torch.randn((B, S, H, rope_d), dtype=torch.bfloat16, device=device)
        kc = torch.randn((H, nope, kv_lora), dtype=torch.bfloat16, device=device)
        vc = torch.randn((H, v, kv_lora), dtype=torch.bfloat16, device=device)
        gate = torch.randn((B, S, H, v), dtype=torch.bfloat16, device=device)
        sink = torch.zeros((H,), dtype=torch.float32, device=device)
        cos = torch.ones((B, S, rope_d), dtype=torch.float32, device=device)
        sin = torch.zeros((B, S, rope_d), dtype=torch.float32, device=device)
        with torch.inference_mode():
            out = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_3d,
                table=table,
                seq=seq,
                stride_slots=stride_slots,
                n_blocks=n_blocks,
                kv_lens=kv_lens,
                topk_indices=topk_indices,
                scale=(nope + rope_d) ** -0.5,
                width_limit=65536,
                topk_length=topk_len,
                q_pe_cos_sin=(cos, sin),
                return_fp8_ue8m0=True,
            )
            torch.cuda.synchronize()
        self.assertIsNotNone(out)

    def test_direct_paged_window_q_positions_and_pre_phys_chunking(self):
        """Parity for explicit CP ZigZag q_positions in direct_paged_window_flash_mla
        (both sliding and dense-causal, unified and chunked) plus pre_phys_indices
        chunking in direct_paged_topk_flash_mla."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode

        device = torch.device("cuda")
        torch.manual_seed(77)
        B, S0, S1, H, nope, rope_d, kv_lora, v = 1, 16, 16, 64, 192, 64, 512, 256
        S = S0 + S1
        seq = 64
        n_blocks = 16
        stride_slots = 64
        kv_3d = (
            torch.randn((n_blocks * stride_slots, 1, kv_lora + rope_d), device=device)
            * 0.1
        ).to(torch.bfloat16)
        table = torch.tensor(
            [[3, 1, 5, 0, 7, 2, 6, 4]], dtype=torch.int32, device=device
        )
        q_pos_0 = torch.arange(0, S0, dtype=torch.long, device=device)
        q_pos_1 = torch.arange(200, 200 + S1, dtype=torch.long, device=device)
        q_pos = torch.cat([q_pos_0, q_pos_1], dim=0).view(1, S)
        ends_full = torch.tensor([256], dtype=torch.long, device=device)
        q_nope = (torch.randn((B, S, H, nope), device=device) * 0.1).to(torch.bfloat16)
        q_pe = (torch.randn((B, S, H, rope_d), device=device) * 0.1).to(torch.bfloat16)
        kc = (torch.randn((H, nope, kv_lora), device=device) * 0.05).to(torch.bfloat16)
        vc = (torch.randn((H, v, kv_lora), device=device) * 0.05).to(torch.bfloat16)
        gate = (torch.randn((B, S, H, v), device=device) * 0.2).to(torch.bfloat16)
        sink = torch.randn((H,), dtype=torch.float32, device=device) * 0.1
        scale = (nope + rope_d) ** -0.5

        for win, max_w in ((64, 64), (None, 256)):
            with torch.inference_mode():
                ref0 = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=q_nope[:, :S0],
                    q_pe=q_pe[:, :S0],
                    kc=kc,
                    vc=vc,
                    gate=gate[:, :S0],
                    sink=sink,
                    kv_3d=kv_3d,
                    table=table,
                    seq=seq,
                    stride_slots=stride_slots,
                    n_blocks=n_blocks,
                    ends=torch.tensor([S0], dtype=torch.long, device=device),
                    q_len=S0,
                    window=win,
                    max_width=min(S0, max_w),
                    scale=scale,
                )
                ref1 = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=q_nope[:, S0:],
                    q_pe=q_pe[:, S0:],
                    kc=kc,
                    vc=vc,
                    gate=gate[:, S0:],
                    sink=sink,
                    kv_3d=kv_3d,
                    table=table,
                    seq=seq,
                    stride_slots=stride_slots,
                    n_blocks=n_blocks,
                    ends=torch.tensor([200 + S1], dtype=torch.long, device=device),
                    q_len=S1,
                    window=win,
                    max_width=min(200 + S1, max_w),
                    scale=scale,
                )
                ref = torch.cat([ref0, ref1], dim=1)
                sc = {}
                got = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_3d,
                    table=table,
                    seq=seq,
                    stride_slots=stride_slots,
                    n_blocks=n_blocks,
                    ends=ends_full,
                    q_len=S,
                    window=win,
                    max_width=max_w,
                    scale=scale,
                    step_index_cache=sc,
                    q_positions=q_pos,
                )
                # Also verify forced Q-chunking preserves exact q_positions parity
                orig_max = flash_mla_decode._DIRECT_PAGED_WINDOW_MAX_ELEMS
                flash_mla_decode._DIRECT_PAGED_WINDOW_MAX_ELEMS = 8 * 256
                try:
                    got_chunk = flash_mla_decode.direct_paged_window_flash_mla(
                        q_nope=q_nope,
                        q_pe=q_pe,
                        kc=kc,
                        vc=vc,
                        gate=gate,
                        sink=sink,
                        kv_3d=kv_3d,
                        table=table,
                        seq=seq,
                        stride_slots=stride_slots,
                        n_blocks=n_blocks,
                        ends=ends_full,
                        q_len=S,
                        window=win,
                        max_width=max_w,
                        scale=scale,
                        q_positions=q_pos,
                    )
                finally:
                    flash_mla_decode._DIRECT_PAGED_WINDOW_MAX_ELEMS = orig_max
            self.assertIsNotNone(got)
            self.assertIsNotNone(got_chunk)
            torch.testing.assert_close(got, ref, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(got_chunk, got, rtol=1e-2, atol=2e-2)

        # Verify pre_phys_indices chunking parity in direct_paged_topk_flash_mla
        with torch.inference_mode():
            built_phys = flash_mla_decode._build_window_phys_slots(
                ends_full,
                table,
                S,
                None,
                256,
                seq,
                stride_slots,
                n_blocks,
                q_positions=q_pos,
            )
            out_full = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_3d,
                table=table,
                seq=seq,
                stride_slots=stride_slots,
                n_blocks=n_blocks,
                kv_lens=ends_full,
                topk_indices=None,
                scale=scale,
                width_limit=256,
                pre_phys_indices=built_phys,
            )
            orig_max = flash_mla_decode._DIRECT_PAGED_WINDOW_MAX_ELEMS
            flash_mla_decode._DIRECT_PAGED_WINDOW_MAX_ELEMS = 8 * 256
            try:
                out_chunk = flash_mla_decode.direct_paged_topk_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_3d,
                    table=table,
                    seq=seq,
                    stride_slots=stride_slots,
                    n_blocks=n_blocks,
                    kv_lens=ends_full,
                    topk_indices=None,
                    scale=scale,
                    width_limit=256,
                    pre_phys_indices=built_phys,
                )
            finally:
                flash_mla_decode._DIRECT_PAGED_WINDOW_MAX_ELEMS = orig_max
        self.assertIsNotNone(out_full)
        self.assertIsNotNone(out_chunk)
        torch.testing.assert_close(out_chunk, out_full, rtol=1e-2, atol=2e-2)


@unittest.skipUnless(_CUDA, "requires CUDA")
class SplitKvAndFusedAttentionCoreTest(unittest.TestCase):
    """Round-2 Split-KV flash_mla_sparse_fwd + fused Q-absorb-RoPE-split +
    fused Split-KV-combine-VC-gate-FP8 parity, edge cases, CUDA Graph replay,
    and SM103 latency verification."""

    def test_choose_split_kv_schedule(self):
        choose = flash_mla_decode._choose_split_kv
        # 64K DFLY (allow_pad=True inside _build_window_phys_slots)
        self.assertEqual(choose(6, 65600, allow_pad=True), 24)
        self.assertEqual(choose(24, 65600, allow_pad=True), 6)
        self.assertEqual(choose(48, 65600, allow_pad=True), 3)
        self.assertEqual(choose(96, 65600, allow_pad=True), 3)
        # 2K indexed
        self.assertEqual(choose(1, 2048), 8)
        self.assertEqual(choose(6, 2048), 8)
        self.assertEqual(choose(12, 2048), 8)
        self.assertEqual(choose(24, 2048), 4)
        self.assertEqual(choose(48, 2048), 2)
        self.assertEqual(choose(96, 2048), 1)
        self.assertEqual(choose(192, 2048), 2)
        # 512 sliding
        self.assertEqual(choose(1, 512), 4)
        self.assertEqual(choose(6, 512), 4)
        self.assertEqual(choose(12, 512), 4)
        self.assertEqual(choose(24, 512), 1)
        self.assertEqual(choose(48, 512), 1)
        self.assertEqual(choose(6, 128), 1)
        self.assertEqual(choose(6, 192), 1)
        # Generalized allow_pad=True across arbitrary T at topk=2048
        self.assertEqual(choose(24, 2048, allow_pad=True), 6)
        self.assertEqual(choose(48, 2048, allow_pad=True), 3)
        self.assertEqual(choose(96, 2048, allow_pad=True), 1)
        self.assertEqual(choose(192, 2048, allow_pad=True), 2)
        self.assertEqual(choose(192, 65600, allow_pad=True), 3)

    def test_choose_folded_split_kv_generalizes_arbitrary_batches(self):
        folded = flash_mla_decode._choose_folded_split_kv
        with patch.object(flash_mla_decode, "_get_sm_count", return_value=148):
            # wave_cap = 148 // 2 = 74: non-pow2 B/t_eff pack smoothly without 2-wave thrashing
            self.assertEqual(folded(2, 65530), 32)
            self.assertEqual(folded(6, 65530), 12)  # B=3 -> 72 CTAs <= 74
            self.assertEqual(folded(10, 65530), 7)  # B=5 -> 70 CTAs <= 74
            self.assertEqual(folded(16, 65530), 4)  # B=8 -> 64 CTAs <= 74
            self.assertEqual(folded(20, 65530), 3)  # B=10 -> 60 CTAs <= 74
            self.assertEqual(folded(32, 65530), 2)  # B=16 -> 64 CTAs (not 128)
            self.assertEqual(folded(48, 65530), 1)  # B=24 -> 1 split
            self.assertEqual(
                folded(2, 1024), 4
            )  # short seq constrained by max_prefix//256
            self.assertEqual(folded(2, 250), 1)

        _skip_unless_real_kernel(self)
        device = torch.device("cuda")
        torch.manual_seed(71)
        seq = 128
        H, nope, v_dim = 32, 192, 256
        kc = (torch.randn(H, nope, 512, device=device) * 0.05).to(torch.bfloat16)
        vc = (torch.randn(H, v_dim, 512, device=device) * 0.05).to(torch.bfloat16)
        sink = torch.randn(H, device=device, dtype=torch.float32) * 0.3
        scale = 256.0**-0.5
        rope = Hy4Rope(_kernel_args())

        def _deq(q8, s32):
            s_f = (
                s32.contiguous()
                .view(torch.uint8)[:, : (q8.shape[-1] // 128)]
                .to(torch.int32)
                << 23
            ).view(torch.float32)
            return (q8.float().view(q8.shape[0], -1, 128) * s_f.unsqueeze(-1)).view_as(
                q8
            )

        # Odd batch (B=3,5,7) & ragged context lengths (including near-page boundary & 128+1) + CUDA Graph replay
        with torch.inference_mode():
            for B, S, ends_list in (
                (3, 6, [4096, 2055, 650]),
                (5, 6, [8192, 5131, 3001, 1025, 257]),
                (7, 5, [4096, 3333, 2111, 1500, 900, 513, 129]),
            ):
                K_ctx = max(ends_list)
                n_pages = (K_ctx + seq - 1) // seq
                n_blocks = B * n_pages
                kv_3d = (torch.randn(n_blocks * seq, 1, 576, device=device) * 0.1).to(
                    torch.bfloat16
                )
                tbl = torch.arange(n_blocks, dtype=torch.int32, device=device).view(
                    B, n_pages
                )
                ends = torch.tensor(ends_list, dtype=torch.long, device=device)
                qn = (torch.randn(B, S, H, nope, device=device) * 0.2).to(
                    torch.bfloat16
                )
                qp = (torch.randn(B, S, H, 64, device=device) * 0.2).to(torch.bfloat16)
                gt = (torch.randn(B, S, H, v_dim, device=device) * 0.4).to(
                    torch.bfloat16
                )
                pos = (ends[:, None] - S + torch.arange(S, device=device)).contiguous()
                cs, sn = rope.cos_sin(pos, "indexed_attention")

                with patch.object(
                    flash_mla_decode, "_choose_folded_split_kv", return_value=1
                ):
                    ref_q, ref_s = flash_mla_decode.direct_paged_window_flash_mla(
                        q_nope=qn,
                        q_pe=qp,
                        kc=kc,
                        vc=vc,
                        gate=gt,
                        sink=sink,
                        kv_3d=kv_3d,
                        table=tbl,
                        seq=seq,
                        stride_slots=seq,
                        n_blocks=n_blocks,
                        ends=ends,
                        q_len=S,
                        window=None,
                        max_width=K_ctx,
                        scale=scale,
                        step_index_cache={},
                        q_pe_cos_sin=(cs, sn),
                        return_fp8_ue8m0=True,
                    )
                got_q, got_s = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=qn,
                    q_pe=qp,
                    kc=kc,
                    vc=vc,
                    gate=gt,
                    sink=sink,
                    kv_3d=kv_3d,
                    table=tbl,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=S,
                    window=None,
                    max_width=K_ctx,
                    scale=scale,
                    step_index_cache={},
                    q_pe_cos_sin=(cs, sn),
                    return_fp8_ue8m0=True,
                )
                diff = (_deq(got_q, got_s) - _deq(ref_q, ref_s)).abs().max().item()
                self.assertLessEqual(
                    diff,
                    0.05,
                    msg=f"odd/ragged folded splitkv parity diff={diff} for B={B} S={S}",
                )

                # Verify CUDA Graph capture & replay on arbitrary odd batch B
                g = torch.cuda.CUDAGraph()
                holders = []
                with torch.cuda.graph(g):
                    holders.append(
                        flash_mla_decode.direct_paged_window_flash_mla(
                            q_nope=qn,
                            q_pe=qp,
                            kc=kc,
                            vc=vc,
                            gate=gt,
                            sink=sink,
                            kv_3d=kv_3d,
                            table=tbl,
                            seq=seq,
                            stride_slots=seq,
                            n_blocks=n_blocks,
                            ends=ends,
                            q_len=S,
                            window=None,
                            max_width=K_ctx,
                            scale=scale,
                            step_index_cache={},
                            q_pe_cos_sin=(cs, sn),
                            return_fp8_ue8m0=True,
                        )
                    )
                g.replay()
                torch.cuda.synchronize()
                g_diff = (
                    (_deq(holders[0][0], holders[0][1]) - _deq(got_q, got_s))
                    .abs()
                    .max()
                    .item()
                )
                self.assertEqual(g_diff, 0.0)
                g.reset()

    def test_splitkv_and_fused_core_parity_fp8_edge_sinks_and_graph(self):
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash.ihc_epilogue_kernels import (
            sigmoid_gate_mul_flash_fp8_ue8m0,
        )
        from rtp_llm.models_py.utils.flash_mla_legacy import (
            flash_mla_sparse_fwd as native_sparse,
        )

        device = torch.device("cuda")
        torch.manual_seed(42)

        def dequant_ue8m0(q_fp8: torch.Tensor, s_i32: torch.Tensor) -> torch.Tensor:
            T_in, D_in = q_fp8.shape
            s_u8 = s_i32.contiguous().view(torch.uint8)[:, : (D_in // 128)]
            s_f32 = (s_u8.to(torch.int32) << 23).view(torch.float32)
            return (
                q_fp8.to(torch.float32).view(T_in, D_in // 128, 128)
                * s_f32.unsqueeze(-1)
            ).view(T_in, D_in)

        # 1) Parity across indexed (H=32->64, topk=2048, NS=8), sliding
        #    (H=64, topk=512, NS=4), and non-power-of-2 Split-KV (NS=3,6,24
        #    via dense 4K+ width), mixed lengths with empty splits (slen=0),
        #    and normal/heavy/-inf/+inf sinks.
        for H, topk, kv_list, force_ns in (
            (5, 2048, [2048, 300, 17, 1], 4),
            (32, 2048, [2048, 512, 17, 1], 2),
            (32, 2112, [2112, 512, 17, 1], 3),
            (32, 2048, [2048, 300, 17, 1], 8),
            (64, 512, [512, 130, 5, 1], 4),
            (32, 4608, [4500, 700, 17, 1], 24),
            (32, 4608, [4500, 700, 17, 1], 3),
        ):
            B, S = len(kv_list), 1
            T = B * S
            q_heads = ((H + 63) // 64) * 64
            ns = force_ns
            chunk = topk // ns
            q_nope = (torch.randn(B, S, H, 192, device=device) * 0.25).to(
                torch.bfloat16
            )
            q_pe = (torch.randn(B, S, H, 64, device=device) * 0.25).to(torch.bfloat16)
            kc = (torch.randn(H, 192, 512, device=device) * 0.05).to(torch.bfloat16)
            vc = (torch.randn(H, 256, 512, device=device) * 0.05).to(torch.bfloat16)
            gate = (torch.randn(B, S, H, 256, device=device) * 0.5).to(torch.bfloat16)
            pos = torch.tensor(kv_list, device=device, dtype=torch.long).view(B, 1)
            rope = Hy4Rope(_kernel_args())
            cos, sin = rope.cos_sin(pos, "indexed_attention")
            s_kv = topk * B
            kv = (torch.randn(s_kv, 1, 576, device=device) * 0.3).to(torch.bfloat16)
            indices = torch.full((T, 1, topk), -1, dtype=torch.int32, device=device)
            topk_len = torch.tensor(kv_list, dtype=torch.int32, device=device)
            for bi, ln in enumerate(kv_list):
                indices[bi, 0, :ln] = (
                    torch.arange(ln, dtype=torch.int32, device=device) + bi * topk
                )
            scale = 256.0**-0.5

            for sink_mode in ("normal", "heavy", "neg_inf", "pos_inf"):
                if sink_mode == "normal":
                    sink = torch.randn(H, device=device, dtype=torch.float32) * 0.8
                elif sink_mode == "heavy":
                    sink = torch.randn(H, device=device, dtype=torch.float32) * 8.0
                elif sink_mode == "neg_inf":
                    sink = torch.full(
                        (H,), float("-inf"), device=device, dtype=torch.float32
                    )
                else:
                    sink = torch.full(
                        (H,), float("inf"), device=device, dtype=torch.float32
                    )

                with torch.inference_mode():
                    bf16_ref, fp8_ref = _unsplit_flash_mla_ref(
                        native_sparse,
                        q_nope,
                        q_pe,
                        kc,
                        vc,
                        gate,
                        sink,
                        kv,
                        indices,
                        topk_len,
                        cos,
                        sin,
                        scale,
                        sigmoid_gate_mul_fp8_fn=sigmoid_gate_mul_flash_fp8_ue8m0,
                    )
                    fp8_ref_deq = (
                        dequant_ue8m0(fp8_ref[0], fp8_ref[1])
                        if fp8_ref is not None
                        else None
                    )

                    # Split-KV path (cuBLAS bmm + _q_rope_split_pack + native_sparse + _splitkv_lse_sink_combine + cuBLAS vc)
                    q_nope_abs = torch.empty(
                        (T, H, 512), dtype=torch.bfloat16, device=device
                    )
                    torch.bmm(
                        q_nope.view(T, H, 192).transpose(0, 1),
                        kc,
                        out=q_nope_abs.transpose(0, 1),
                    )
                    q_sp, slen_sp = flash_mla_decode._q_rope_split_pack(
                        q_nope_abs,
                        q_pe,
                        q_pe_cos_sin=(cos, sin),
                        q_heads=q_heads,
                        ns=ns,
                        chunk=chunk,
                        topk_length=topk_len,
                    )
                    o_sp, _, lse_sp = native_sparse(
                        q_sp,
                        kv,
                        indices.view(T * ns, 1, chunk),
                        scale,
                        d_v=512,
                        attn_sink=None,
                        topk_length=slen_sp,
                    )
                    attn_ht = flash_mla_decode._splitkv_lse_sink_combine(
                        o_sp, lse_sp, sink, topk_len, T, H, ns, chunk
                    )
                    attn_hv_got = torch.bmm(attn_ht, vc.transpose(1, 2))
                    bf16_got = (
                        attn_hv_got.transpose(0, 1).reshape(T, H, 256)
                        * torch.sigmoid(gate.float())
                        .to(torch.bfloat16)
                        .reshape(T, H, 256)
                    ).reshape(B, S, H * 256)
                    fp8_got = sigmoid_gate_mul_flash_fp8_ue8m0(
                        attn_hv_got,
                        gate.reshape(B, S, H * 256),
                        B,
                        S,
                        allow_large_t=True,
                    )
                    fp8_got_deq = (
                        dequant_ue8m0(fp8_got[0], fp8_got[1])
                        if fp8_got is not None
                        else None
                    )

                self.assertFalse(
                    torch.isnan(bf16_got).any(),
                    f"NaN in bf16 H={H} ns={ns} sink={sink_mode}",
                )
                if fp8_got_deq is not None:
                    self.assertFalse(
                        torch.isnan(fp8_got_deq).any(),
                        f"NaN in fp8 H={H} ns={ns} sink={sink_mode}",
                    )
                if sink_mode == "pos_inf":
                    self.assertEqual(bf16_got.abs().max().item(), 0.0)
                    if fp8_got_deq is not None:
                        self.assertEqual(fp8_got_deq.abs().max().item(), 0.0)
                else:
                    torch.testing.assert_close(
                        bf16_got, bf16_ref, rtol=1.5e-2, atol=1.5e-2
                    )
                    if fp8_got_deq is not None and fp8_ref_deq is not None:
                        torch.testing.assert_close(
                            fp8_got_deq, fp8_ref_deq, rtol=8e-2, atol=2e-2
                        )

        # 2) CUDA Graph capture + content-refresh replay with Split-KV active
        #    (both K=2048 indexed AND arbitrary-width 65,566 DFLY via _build_window_phys_slots!)
        B_g, S_g, H_g, topk_g = 2, 6, 32, 2048
        T_g = B_g * S_g
        q_nope_g = (torch.randn(B_g, S_g, H_g, 192, device=device) * 0.25).to(
            torch.bfloat16
        )
        q_pe_g = (torch.randn(B_g, S_g, H_g, 64, device=device) * 0.25).to(
            torch.bfloat16
        )
        kc_g = (torch.randn(H_g, 192, 512, device=device) * 0.05).to(torch.bfloat16)
        vc_g = (torch.randn(H_g, 256, 512, device=device) * 0.05).to(torch.bfloat16)
        gate_g = (torch.randn(B_g, S_g, H_g, 256, device=device) * 0.5).to(
            torch.bfloat16
        )
        sink_g = torch.randn(H_g, device=device, dtype=torch.float32) * 0.5
        kv_g = (torch.randn(B_g * topk_g, 1, 576, device=device) * 0.3).to(
            torch.bfloat16
        )
        dummy_lat = kv_g[:1, 0, :512].expand(B_g, 1, 512)
        dummy_rope = kv_g[:1, 0, 512:].expand(B_g, 1, 64)
        idx_g = torch.full((T_g, 1, topk_g), -1, dtype=torch.int32, device=device)
        tlen_g = torch.tensor(
            [2048] * S_g + [200] * S_g, dtype=torch.int32, device=device
        )
        for ti in range(T_g):
            ln = int(tlen_g[ti].item())
            idx_g[ti, 0, :ln] = (
                torch.arange(ln, dtype=torch.int32, device=device)
                + (ti // S_g) * topk_g
            )
        lens_g = torch.tensor([2048, 200], dtype=torch.long, device=device)
        pos_g = (lens_g[:, None] - S_g + torch.arange(S_g, device=device)).contiguous()
        cos_g, sin_g = rope.cos_sin(pos_g, "indexed_attention")

        def run_graph_step():
            return flash_mla_decode._flash_mla_decode(
                q_nope=q_nope_g,
                q_pe=q_pe_g,
                kc=kc_g,
                vc=vc_g,
                gate=gate_g,
                sink=sink_g,
                latent_full=dummy_lat,
                rope_full=dummy_rope,
                kv_lens=lens_g,
                q_len=S_g,
                window=None,
                scale=256.0**-0.5,
                indices_override=(idx_g, tlen_g),
                kv_override=kv_g,
                q_pe_cos_sin=(cos_g, sin_g),
                return_fp8_ue8m0=True,
            )

        with torch.inference_mode():
            for _ in range(3):
                run_graph_step()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cap_q, cap_s = run_graph_step()
            q_nope_g.normal_(0, 0.25)
            q_pe_g.normal_(0, 0.25)
            gate_g.normal_(0, 0.5)
            tlen_g.copy_(
                torch.tensor(
                    [15] * S_g + [1900] * S_g, dtype=torch.int32, device=device
                )
            )
            idx_g.fill_(-1)
            for ti in range(T_g):
                ln = int(tlen_g[ti].item())
                idx_g[ti, 0, :ln] = (
                    torch.arange(ln, dtype=torch.int32, device=device)
                    + (ti // S_g) * topk_g
                )
            g.replay()
            torch.cuda.synchronize()
            ref_q, ref_s = run_graph_step()
        self.assertTrue(torch.equal(cap_q, ref_q))
        self.assertTrue(torch.equal(cap_s, ref_s))

        # 3) Direct-paged arbitrary non-multiple-of-NS width (DFLY dense 64K-style)
        #    _build_window_phys_slots zero-copy NS alignment + Split-KV parity.
        B_w, S_w, H_w, seq_w, raw_w = 1, 6, 32, 128, 4126
        n_pages_w = (raw_w + seq_w - 1) // seq_w
        n_blocks_w = n_pages_w + 2
        kv_w = (torch.randn(n_blocks_w * seq_w, 1, 576, device=device) * 0.25).to(
            torch.bfloat16
        )
        tbl_w = torch.arange(n_pages_w, dtype=torch.int32, device=device).view(
            1, n_pages_w
        )
        ends_w = torch.tensor([raw_w], dtype=torch.long, device=device)
        qn_w = (torch.randn(B_w, S_w, H_w, 192, device=device) * 0.2).to(torch.bfloat16)
        qp_w = (torch.randn(B_w, S_w, H_w, 64, device=device) * 0.2).to(torch.bfloat16)
        kc_w = (torch.randn(H_w, 192, 512, device=device) * 0.05).to(torch.bfloat16)
        vc_w = (torch.randn(H_w, 256, 512, device=device) * 0.05).to(torch.bfloat16)
        gt_w = (torch.randn(B_w, S_w, H_w, 256, device=device) * 0.4).to(torch.bfloat16)
        sk_w = torch.randn(H_w, device=device, dtype=torch.float32) * 0.5
        pos_w = (ends_w[:, None] - S_w + torch.arange(S_w, device=device)).contiguous()
        cs_w, sn_w = rope.cos_sin(pos_w, "indexed_attention")
        with torch.inference_mode():
            idx_w, len_w = flash_mla_decode._build_window_phys_slots(
                ends_w, tbl_w, S_w, None, raw_w, seq_w, seq_w, n_blocks_w
            )
            ns_w = flash_mla_decode._choose_split_kv(B_w * S_w, int(idx_w.shape[-1]))
            self.assertGreater(ns_w, 1)
            out_sp_w = flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=qn_w,
                q_pe=qp_w,
                kc=kc_w,
                vc=vc_w,
                gate=gt_w,
                sink=sk_w,
                kv_3d=kv_w,
                table=tbl_w,
                seq=seq_w,
                stride_slots=seq_w,
                n_blocks=n_blocks_w,
                ends=ends_w,
                q_len=S_w,
                window=None,
                max_width=raw_w,
                scale=256.0**-0.5,
                q_pe_cos_sin=(cs_w, sn_w),
            )
            # Compare against unsplit dense flash reference using exact same padded indices
            ref_w = _unsplit_flash_mla_ref(
                native_sparse,
                qn_w,
                qp_w,
                kc_w,
                vc_w,
                gt_w,
                sk_w,
                kv_w,
                idx_w,
                len_w,
                cs_w,
                sn_w,
                256.0**-0.5,
            )
        torch.testing.assert_close(out_sp_w, ref_w, rtol=1.5e-2, atol=1.5e-2)

    def test_head128_folded_dense_dfly_and_swa_prefill(self):
        """Verify SM100/SM103 Head128 token folding (DFLY dense causal decode
        with Split-KV + deferred M-RoPE + CUDA Graph replay + extreme sinks,
        and SWA prefill with consecutive & CP ZigZag q_positions + partial
        groups + boundary p0=0/p0<W/p0>=W) against unsplit Head64 reference."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import flash_mla_decode
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
        from rtp_llm.models_py.utils.flash_mla_legacy import (
            flash_mla_sparse_fwd as native_sparse,
        )

        device = torch.device("cuda")
        torch.manual_seed(7)
        rope = Hy4Rope(_kernel_args())
        seq = 128

        def _ref_head64(
            qn,
            qp,
            kc,
            vc,
            gate,
            sink,
            kv_3d,
            tbl,
            n_blocks,
            ends,
            S,
            window,
            max_w,
            cos_sin=None,
            q_pos=None,
        ):
            B, _, H, _ = qn.shape
            T = B * S
            idx, tlen = flash_mla_decode._build_window_phys_slots(
                ends, tbl, S, window, max_w, seq, seq, n_blocks, q_positions=q_pos
            )
            q_ref = torch.zeros((T, 64, 576), dtype=torch.bfloat16, device=device)
            q_ref[:, :H, :512] = torch.bmm(
                qn.view(T, H, 192).transpose(0, 1), kc
            ).transpose(0, 1)
            if cos_sin is not None:
                qp_r, _ = apply_hy4_rope(qp, qp, cos_sin[0], cos_sin[1])
                q_ref[:, :H, 512:] = qp_r.view(T, H, 64)
            else:
                q_ref[:, :H, 512:] = qp.view(T, H, 64)
            sk_pad = F.pad(sink, (0, 64 - H), value=float("inf"))
            o_r, _, _ = native_sparse(
                q_ref,
                kv_3d,
                idx,
                256.0**-0.5,
                d_v=512,
                attn_sink=sk_pad,
                topk_length=tlen,
            )
            ahv = torch.bmm(o_r[:, :H, :].transpose(0, 1), vc.transpose(1, 2))
            return (
                ahv.transpose(0, 1).reshape(T, H, 256)
                * torch.sigmoid(gate.float()).to(torch.bfloat16).reshape(T, H, 256)
            ).reshape(B, S, H * 256)

        # 1) Dense causal DFLY Head128 folding: mixed lengths (incl. prefix_len=0
        #    at end=S), deferred M-RoPE, normal / -inf / +inf sinks, FP8 UE8M0,
        #    step_index_cache hoisting, and both H=32 (G=4) and H=64 (G=2).
        for H, ends_list, max_w, sink_mode in [
            (32, [6, 7, 130, 4126], 4126, "normal"),
            (32, [6, 1024], 1024, "neg_inf"),
            (32, [1200, 6], 1200, "pos_inf"),
            (64, [6, 1500], 1500, "normal"),
        ]:
            B, S = len(ends_list), 6
            n_pages = (max_w + seq - 1) // seq
            n_blocks = B * n_pages + 4
            kv = (torch.randn(n_blocks * seq, 1, 576, device=device) * 0.2).to(
                torch.bfloat16
            )
            tbl = torch.arange(B * n_pages, dtype=torch.int32, device=device).view(
                B, n_pages
            )
            ends = torch.tensor(ends_list, dtype=torch.long, device=device)
            qn = (torch.randn(B, S, H, 192, device=device) * 0.2).to(torch.bfloat16)
            qp = (torch.randn(B, S, H, 64, device=device) * 0.2).to(torch.bfloat16)
            kc = (torch.randn(H, 192, 512, device=device) * 0.05).to(torch.bfloat16)
            vc = (torch.randn(H, 256, 512, device=device) * 0.05).to(torch.bfloat16)
            gt = (torch.randn(B, S, H, 256, device=device) * 0.4).to(torch.bfloat16)
            if sink_mode == "normal":
                sk = torch.randn(H, device=device, dtype=torch.float32) * 0.8
            elif sink_mode == "neg_inf":
                sk = torch.full((H,), float("-inf"), device=device, dtype=torch.float32)
            else:
                sk = torch.full((H,), float("inf"), device=device, dtype=torch.float32)
            pos = (
                (ends[:, None] - S + torch.arange(S, device=device))
                .clamp(min=0)
                .contiguous()
            )
            cs, sn = rope.cos_sin(pos, "indexed_attention")
            scache = {}
            with torch.inference_mode():
                got = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=qn,
                    q_pe=qp,
                    kc=kc,
                    vc=vc,
                    gate=gt,
                    sink=sk,
                    kv_3d=kv,
                    table=tbl,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=S,
                    window=None,
                    max_width=max_w,
                    scale=256.0**-0.5,
                    step_index_cache=scache,
                    q_pe_cos_sin=(cs, sn),
                )
                got2 = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=qn,
                    q_pe=qp,
                    kc=kc,
                    vc=vc,
                    gate=gt,
                    sink=sk,
                    kv_3d=kv,
                    table=tbl,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=S,
                    window=None,
                    max_width=max_w,
                    scale=256.0**-0.5,
                    step_index_cache=scache,
                    q_pe_cos_sin=(cs, sn),
                )
                ref = _ref_head64(
                    qn,
                    qp,
                    kc,
                    vc,
                    gt,
                    sk,
                    kv,
                    tbl,
                    n_blocks,
                    ends,
                    S,
                    None,
                    max_w,
                    cos_sin=(cs, sn),
                )
            self.assertFalse(torch.isnan(got).any())
            self.assertTrue(torch.equal(got, got2))
            self.assertTrue(
                any(k[0] == "phys_dense_fold" for k in scache if k != "_keepalive")
            )
            if sink_mode == "pos_inf":
                self.assertEqual(got.abs().max().item(), 0.0)
            else:
                torch.testing.assert_close(got, ref, rtol=1.5e-2, atol=1.5e-2)

        # 2) CUDA Graph capture + content-refresh replay on dense folded Head128
        B_g, S_g, H_g, max_w_g = 2, 6, 32, 2048
        n_pages_g = (max_w_g + seq - 1) // seq
        n_blocks_g = B_g * n_pages_g + 2
        kv_g = (torch.randn(n_blocks_g * seq, 1, 576, device=device) * 0.2).to(
            torch.bfloat16
        )
        tbl_g = torch.arange(B_g * n_pages_g, dtype=torch.int32, device=device).view(
            B_g, n_pages_g
        )
        ends_g = torch.tensor([2048, 300], dtype=torch.long, device=device)
        qn_g = (torch.randn(B_g, S_g, H_g, 192, device=device) * 0.2).to(torch.bfloat16)
        qp_g = (torch.randn(B_g, S_g, H_g, 64, device=device) * 0.2).to(torch.bfloat16)
        kc_g = (torch.randn(H_g, 192, 512, device=device) * 0.05).to(torch.bfloat16)
        vc_g = (torch.randn(H_g, 256, 512, device=device) * 0.05).to(torch.bfloat16)
        gt_g = (torch.randn(B_g, S_g, H_g, 256, device=device) * 0.4).to(torch.bfloat16)
        sk_g = torch.randn(H_g, device=device, dtype=torch.float32) * 0.5
        pos_g = (ends_g[:, None] - S_g + torch.arange(S_g, device=device)).contiguous()
        cs_g, sn_g = rope.cos_sin(pos_g, "indexed_attention")

        def _run_dfly_graph():
            sc = {}
            return flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=qn_g,
                q_pe=qp_g,
                kc=kc_g,
                vc=vc_g,
                gate=gt_g,
                sink=sk_g,
                kv_3d=kv_g,
                table=tbl_g,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks_g,
                ends=ends_g,
                q_len=S_g,
                window=None,
                max_width=max_w_g,
                scale=256.0**-0.5,
                step_index_cache=sc,
                q_pe_cos_sin=(cs_g, sn_g),
                return_fp8_ue8m0=True,
            )

        with torch.inference_mode():
            for _ in range(3):
                _run_dfly_graph()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cap_q, cap_s = _run_dfly_graph()
            qn_g.normal_(0, 0.2)
            qp_g.normal_(0, 0.2)
            gt_g.normal_(0, 0.4)
            ends_g.copy_(torch.tensor([6, 1800], dtype=torch.long, device=device))
            g.replay()
            torch.cuda.synchronize()
            ref_q, ref_s = _run_dfly_graph()
        self.assertTrue(torch.equal(cap_q, ref_q))
        self.assertTrue(torch.equal(cap_s, ref_s))

        # 3) SWA Prefill Head128 folding: consecutive prefill (p0=0, <W, >=W,
        #    S=652 divisible by 4) + CP ZigZag 2-half q_positions
        H_s, W_s = 32, 512
        for S_s, total_kv, use_cp_zigzag in [(652, 652, False), (1024, 4096, True)]:
            n_pages_s = (total_kv + seq - 1) // seq
            n_blocks_s = n_pages_s + 2
            kv_s = (torch.randn(n_blocks_s * seq, 1, 576, device=device) * 0.2).to(
                torch.bfloat16
            )
            tbl_s = torch.arange(n_pages_s, dtype=torch.int32, device=device).view(
                1, n_pages_s
            )
            ends_s = torch.tensor([total_kv], dtype=torch.long, device=device)
            qn_s = (torch.randn(1, S_s, H_s, 192, device=device) * 0.2).to(
                torch.bfloat16
            )
            qp_s = (torch.randn(1, S_s, H_s, 64, device=device) * 0.2).to(
                torch.bfloat16
            )
            kc_s = (torch.randn(H_s, 192, 512, device=device) * 0.05).to(torch.bfloat16)
            vc_s = (torch.randn(H_s, 256, 512, device=device) * 0.05).to(torch.bfloat16)
            gt_s = (torch.randn(1, S_s, H_s, 256, device=device) * 0.4).to(
                torch.bfloat16
            )
            sk_s = torch.randn(H_s, device=device, dtype=torch.float32) * 0.6
            if use_cp_zigzag:
                half = S_s // 2
                q_pos_s = torch.cat(
                    [
                        torch.arange(0, half, dtype=torch.long, device=device),
                        torch.arange(
                            total_kv - half, total_kv, dtype=torch.long, device=device
                        ),
                    ]
                ).view(1, S_s)
                align_s = 4
            else:
                q_pos_s = None
                align_s = 0
            pos_s = (
                q_pos_s
                if q_pos_s is not None
                else torch.arange(S_s, dtype=torch.long, device=device).view(1, S_s)
            )
            cs_s, sn_s = rope.cos_sin(pos_s, "sliding_attention")
            sc_swa = {}
            with torch.inference_mode():
                got_s = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=qn_s,
                    q_pe=qp_s,
                    kc=kc_s,
                    vc=vc_s,
                    gate=gt_s,
                    sink=sk_s,
                    kv_3d=kv_s,
                    table=tbl_s,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks_s,
                    ends=ends_s,
                    q_len=S_s,
                    window=W_s,
                    max_width=W_s,
                    scale=256.0**-0.5,
                    step_index_cache=sc_swa,
                    q_pe_cos_sin=(cs_s, sn_s),
                    q_positions=q_pos_s,
                    consecutive_group_align=align_s,
                )
                ref_s = _ref_head64(
                    qn_s,
                    qp_s,
                    kc_s,
                    vc_s,
                    gt_s,
                    sk_s,
                    kv_s,
                    tbl_s,
                    n_blocks_s,
                    ends_s,
                    S_s,
                    W_s,
                    W_s,
                    cos_sin=(cs_s, sn_s),
                    q_pos=q_pos_s,
                )
            self.assertFalse(torch.isnan(got_s).any())
            self.assertTrue(
                any(k[0] == "phys_swa_fold" for k in sc_swa if k != "_keepalive")
            )
            torch.testing.assert_close(got_s, ref_s, rtol=1.5e-2, atol=1.5e-2)

    def test_get_sink_pad_inference_tensor_and_mutation(self):
        """Regression pin (#107 / hy4flash_1m_chunked_prefill_test_x86):
        _get_sink_pad must not crash on inference_mode() tensors (which lack
        _version counters) and must reflect in-place mutations cleanly."""
        device = torch.device("cuda")
        with torch.inference_mode():
            inf_sink = torch.zeros(32, dtype=torch.float32, device=device)
            self.assertTrue(inf_sink.is_inference())
            p1 = flash_mla_decode._get_sink_pad(inf_sink, 32, 64)
            self.assertEqual(tuple(p1.shape), (64,))
            self.assertTrue(torch.equal(p1[:32], inf_sink))
            self.assertTrue(torch.isposinf(p1[32:]).all())
            # In-place mutation on inference tensor must not hit stale cache.
            inf_sink.fill_(1.5)
            p2 = flash_mla_decode._get_sink_pad(inf_sink, 32, 64)
            self.assertTrue(torch.equal(p2[:32], inf_sink))
            self.assertTrue(torch.isposinf(p2[32:]).all())

        # Normal tensor still caches and invalidates on _version increment.
        norm_sink = torch.zeros(32, dtype=torch.float32, device=device)
        pn1 = flash_mla_decode._get_sink_pad(norm_sink, 32, 64)
        pn2 = flash_mla_decode._get_sink_pad(norm_sink, 32, 64)
        self.assertIs(pn1, pn2)
        norm_sink.fill_(2.5)
        pn3 = flash_mla_decode._get_sink_pad(norm_sink, 32, 64)
        self.assertIsNot(pn1, pn3)
        self.assertTrue(torch.equal(pn3[:32], norm_sink))

    def test_choose_sparse_padded_topk_and_padded_phys_replay(self):
        """Verify choose_sparse_padded_topk generalizes across odd/prime T and
        end-to-end topk_phys_indices(..., allow_pad_split_kv=True) +
        direct_paged_topk_flash_mla captures/replays cleanly in CUDA Graphs."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )
        from rtp_llm.utils.model_weight import W

        device = torch.device("cuda")
        # 1) General formula invariants for choose_sparse_padded_topk across T=1..199.
        for T_val in range(1, 200):
            w = flash_mla_decode.choose_sparse_padded_topk(T_val, 2048)
            self.assertGreaterEqual(w, 2048)
            self.assertEqual(w % 64, 0)
            self.assertLessEqual(w, 2048 + 512)
            ns_pad = flash_mla_decode._choose_split_kv(T_val, 2048, allow_pad=True)
            self.assertEqual(flash_mla_decode._choose_split_kv(T_val, w), ns_pad)
            if ns_pad == 1:
                self.assertEqual(w, 2048)

        # 2) E2E Hy4CompressedIndexer(allow_pad_split_kv=True) + direct_paged_topk_flash_mla
        #    parity and CUDA Graph capture/replay on odd & multi-CTA shapes.
        torch.manual_seed(404)
        H, nope, rope_d, v_dim = 32, 192, 64, 256
        args = Hy4Args(
            n_layers=1,
            dim=256,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=nope,
            qk_rope=rope_d,
            v_head=v_dim,
            heads=H,
            swa_heads=H,
            layer_types=["indexed_attention"],
            indexer_types=["full"],
            mlp_layer_types=["dense"],
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
            indexer_group_topk=512,
            use_compressed_indexer=True,
            sliding_window=512,
            engram_layer_ids=[],
        )
        rope = Hy4Rope(args)
        lw = {
            W.hy4_indexer_wq: (torch.randn(16 * 128, 128, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_indexer_head_w: (torch.randn(16, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_indexer_wk: (torch.randn(128, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_indexer_token_norm: torch.ones(
                128, device=device, dtype=torch.bfloat16
            ),
            W.hy4_indexer_kv_proj: torch.randn(128, 128, device=device) * 0.04,
            W.hy4_indexer_kgate: torch.randn(128, 128, device=device) * 0.04,
            W.hy4_indexer_key_norm: torch.ones(128, device=device),
            W.hy4_indexer_ape: torch.randn(4, 128, device=device) * 0.04,
        }
        indexer = Hy4CompressedIndexer(args, lw, rope)
        kc = (torch.randn(H, nope, 512, device=device) * 0.04).to(torch.bfloat16)
        vc = (torch.randn(H, v_dim, 512, device=device) * 0.04).to(torch.bfloat16)
        sink = torch.randn(H, device=device, dtype=torch.float32) * 0.3
        scale = (nope + rope_d) ** -0.5

        with torch.inference_mode():
            for B, S, starts_list in (
                (3, 1, [2500, 1200, 2300]),  # odd B ragged decode
                (4, 6, [2400, 2600, 1800, 2550]),  # T=24 -> pads on SM103
                (
                    8,
                    6,
                    [2500, 2300, 2400, 2200, 2600, 2100, 2700, 2350],
                ),  # T=48 -> 2112 on SM103
            ):
                seq = 64
                kv_cache = build_paged_test_cache(
                    args, tokens_per_block=seq, num_blocks=B * 52, device=device
                )
                for g in kv_cache.get_layer_cache_groups(0):
                    g.kv_cache_base.copy_(
                        (torch.randn_like(g.kv_cache_base.float()) * 0.2).to(
                            torch.bfloat16
                        )
                    )
                attn_in = build_paged_test_attention_inputs(
                    [s + S for s in starts_list], tokens_per_block=seq, device=device
                )
                starts_t = torch.tensor(starts_list, dtype=torch.long, device=device)
                cache = PagedHy4Cache(args, kv_cache, attn_in, starts_t, S, device)
                kv_pool, kv_3d, kv_stride_slots = cache.kv_pool_meta(0)
                idx_pool = cache.indexer_pool_meta(0)
                K_max = int((starts_t + S).max().item())

                hidden = (torch.randn(B, S, 256, device=device) * 0.2).to(
                    torch.bfloat16
                )
                q_resid = (torch.randn(B, S, 128, device=device) * 0.2).to(
                    torch.bfloat16
                )
                q_nope = (torch.randn(B, S, H, nope, device=device) * 0.2).to(
                    torch.bfloat16
                )
                q_pe = (torch.randn(B, S, H, rope_d, device=device) * 0.2).to(
                    torch.bfloat16
                )
                gate = (torch.randn(B, S, H, v_dim, device=device) * 0.3).to(
                    torch.bfloat16
                )
                pos = (
                    (starts_t[:, None] + torch.arange(S, device=device))
                    .unsqueeze(0)
                    .expand(3, -1, -1)
                )
                idx_pos = cache.indexer_position_ids
                lens = starts_t + S
                cos, sin = rope.cos_sin(pos, "indexed_attention")
                kv_meta = (
                    kv_pool.table,
                    kv_pool.seq,
                    kv_stride_slots,
                    kv_pool.n_blocks,
                )

                def _run(pad_flag: bool):
                    p_idx, p_len, is_phys = indexer.topk_phys_indices(
                        hidden,
                        q_resid,
                        None,
                        pos,
                        idx_pos,
                        lens,
                        kv_phys_meta=kv_meta,
                        cos_sin=(cos, sin),
                        indexer_pool=idx_pool,
                        k_max=K_max,
                        write_starts=cache.write_starts_t,
                        allow_pad_split_kv=pad_flag,
                    )
                    self.assertTrue(is_phys)
                    exp_w = (
                        flash_mla_decode.choose_sparse_padded_topk(B * S, 2048)
                        if pad_flag
                        else 2048
                    )
                    self.assertEqual(tuple(p_idx.shape), (B * S, 1, exp_w))
                    return (
                        p_idx,
                        p_len,
                        flash_mla_decode.direct_paged_topk_flash_mla(
                            q_nope=q_nope,
                            q_pe=q_pe,
                            kc=kc,
                            vc=vc,
                            gate=gate,
                            sink=sink,
                            kv_3d=kv_3d,
                            table=kv_pool.table,
                            seq=kv_pool.seq,
                            stride_slots=kv_stride_slots,
                            n_blocks=kv_pool.n_blocks,
                            kv_lens=lens,
                            topk_indices=None,
                            scale=scale,
                            width_limit=K_max,
                            pre_phys_indices=(p_idx, p_len),
                        ),
                    )

                idx_ref, len_ref, out_ref = _run(False)
                idx_pad, len_pad, out_pad = _run(True)
                self.assertTrue(torch.equal(len_pad, len_ref))
                self.assertTrue(torch.equal(idx_pad[..., :2048], idx_ref))
                self.assertTrue((idx_pad[..., 2048:] == -1).all())
                torch.testing.assert_close(out_pad, out_ref, rtol=1e-2, atol=1e-2)

                if (B, S) == (8, 6):
                    cg_s = torch.cuda.Stream(device=device)
                    cg_s.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(cg_s):
                        for _ in range(2):
                            _, _, cg_out = _run(True)
                    torch.cuda.current_stream(device).wait_stream(cg_s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=cg_s):
                        _, _, cg_out = _run(True)
                    hidden.copy_(
                        (torch.randn_like(hidden.float()) * 0.2).to(torch.bfloat16)
                    )
                    q_nope.copy_(
                        (torch.randn_like(q_nope.float()) * 0.2).to(torch.bfloat16)
                    )
                    q_pe.copy_(
                        (torch.randn_like(q_pe.float()) * 0.2).to(torch.bfloat16)
                    )
                    gate.copy_(
                        (torch.randn_like(gate.float()) * 0.3).to(torch.bfloat16)
                    )
                    g.replay()
                    _, _, eager_mut = _run(True)
                    torch.testing.assert_close(cg_out, eager_mut, rtol=1e-2, atol=1e-2)


class UnifiedRaggedCpAttentionParityTest(unittest.TestCase):
    """Parity pins for unified ragged CP prefill (_try_forward_cp_unified +
    paged_write_packed_cp_ragged) vs per-request eager CP oracle across
    arbitrary B_req >= 1, heterogeneous q_lens/prefixes, sparse+dense mixed
    regimes, length-skewed buckets, zero-token ranks, padding, and shared idx."""

    @staticmethod
    def _run_cp_pair(
        args,
        mla,
        prefix_lens,
        segs_spec,
        S_local,
        device,
        *,
        tokens_per_block=64,
        shared_in_fast=None,
        shared_in_ref=None,
        step_cache_fast=None,
        step_cache_ref=None,
    ):
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        B_req = len(prefix_lens)
        new_lens = [sum(int(rq) for _, _, _, rq, _ in segs_b) for segs_b in segs_spec]
        req_totals = [p + l for p, l in zip(prefix_lens, new_lens)]
        req_ranges = []
        off = 0
        for p, l in zip(prefix_lens, new_lens):
            req_ranges.append((off, l, p, p + l))
            off += l
        req_segs = tuple(
            tuple(
                _CpSeg(
                    req_idx=b,
                    s0=s0,
                    s1=s1,
                    q_start=qs,
                    real_q=rq,
                    kv_end=ke,
                )
                for (s0, s1, qs, rq, ke) in segs_b
            )
            for b, segs_b in enumerate(segs_spec)
        )
        plan = CpPrefillPlan(
            cp_ctx=None,
            B_req=B_req,
            req_ranges=tuple(req_ranges),
            req_totals=tuple(req_totals),
            req_segs=req_segs,
        )

        max_tot = max(max(req_totals, default=1), 1)
        blocks_per_req = (max_tot + tokens_per_block - 1) // tokens_per_block
        n_blocks = max(B_req * blocks_per_req + 8, 16)
        kv_fast = build_paged_test_cache(
            args, tokens_per_block=tokens_per_block, num_blocks=n_blocks, device="cuda"
        )
        attn_fast = build_paged_test_attention_inputs(
            [max(t, 1) for t in req_totals],
            tokens_per_block=tokens_per_block,
            device="cuda",
        )
        # Seed pre-existing prefix pages deterministically for all tags.
        torch.manual_seed(4242)
        for tag in ("hy_kv", "swa_kv", "indexer_kv"):
            entry = 576 if tag != "indexer_kv" else 128
            for layer_id in range(args.n_layers):
                g_list = [
                    g for g in kv_fast.get_layer_cache_groups(layer_id) if g.tag == tag
                ]
                if not g_list:
                    continue
                pool_b = g_list[0].kv_cache_base
                tbl = attn_fast[tag].kv_cache_kernel_block_id
                for b, pref in enumerate(prefix_lens):
                    if pref <= 0:
                        continue
                    nb = (pref + tokens_per_block - 1) // tokens_per_block
                    for p in range(nb):
                        bid = int(tbl[b, p].item())
                        pool_b[bid].copy_(
                            (
                                torch.randn(tokens_per_block * entry, device=device)
                                * 0.15
                            ).to(torch.bfloat16)
                        )

        # Clone exact KV pools for eager reference path.
        kv_ref = build_paged_test_cache(
            args, tokens_per_block=tokens_per_block, num_blocks=n_blocks, device="cuda"
        )
        for layer_id in range(args.n_layers):
            gf = {g.tag: g for g in kv_fast.get_layer_cache_groups(layer_id)}
            gr = {g.tag: g for g in kv_ref.get_layer_cache_groups(layer_id)}
            for tag, grp in gr.items():
                grp.kv_cache_base.copy_(gf[tag].kv_cache_base)

        starts = torch.tensor(prefix_lens, dtype=torch.long, device=device)
        cache_fast = PagedHy4Cache(
            args, kv_fast, attn_fast, starts, 1, device, cp_plan=plan
        )
        cache_ref = PagedHy4Cache(
            args, kv_ref, attn_fast, starts, 1, device, cp_plan=plan
        )

        hidden = (torch.randn(1, S_local, args.dim, device=device) * 0.25).to(
            torch.bfloat16
        )
        pos_1d = torch.zeros(S_local, dtype=torch.long, device=device)
        for segs_b in req_segs:
            for sg in segs_b:
                pos_1d[sg.s0 : sg.s1] = torch.arange(
                    sg.q_start, sg.q_start + sg.real_q, device=device, dtype=torch.long
                )
        pos = pos_1d.view(1, 1, S_local).expand(3, 1, S_local).contiguous()
        rope = Hy4Rope(args)
        lt = (
            "indexed_attention"
            if mla.layer_type == "indexed_attention"
            else "sliding_attention"
        )
        cos, sin = rope.cos_sin(pos, lt)

        with torch.inference_mode():
            mla.use_flash_mla_decode = True
            out_fast, sh_fast = mla._forward_cp_impl(
                hidden,
                pos,
                cache_fast,
                cos=cos,
                sin=sin,
                shared_topk_indices=shared_in_fast,
                step_index_cache=step_cache_fast,
            )
            mla.use_flash_mla_decode = False
            out_ref, sh_ref = mla._forward_cp_impl(
                hidden,
                pos,
                cache_ref,
                cos=cos,
                sin=sin,
                shared_topk_indices=shared_in_ref,
                step_index_cache=step_cache_ref,
            )
        return out_fast, out_ref, sh_fast, sh_ref, kv_fast, kv_ref

    def test_unified_ragged_cp_parity_all_regimes(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        device = torch.device("cuda")
        torch.manual_seed(2027)
        args = _kernel_args(
            dim=128,
            n_layers=3,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=32,
            swa_heads=64,
            sliding_window=256,
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
            indexer_group_topk=512,
            index_topk=2048,
            use_compressed_indexer=True,
            layer_types=[
                "sliding_attention",
                "indexed_attention",
                "indexed_attention",
            ],
            indexer_types=["full", "full", "shared"],
            mlp_layer_types=["dense", "dense", "dense"],
        )
        mla_swa = _sliding_module(args=args, device=device, use_flash=True, seed=1)
        lw_idx = _attn_weights(args, layer_id=1, seed=2, device=device)
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer

        lw_idx.update(_indexer_weights(args, device=device, seed=3))
        idx_mod = Hy4CompressedIndexer(args, lw_idx, Hy4Rope(args))
        mla_idx = Hy4GatedMla(args, lw_idx, 1, Hy4Rope(args), indexer=idx_mod)
        lw_shared = _attn_weights(args, layer_id=2, seed=4, device=device)
        mla_shared = Hy4GatedMla(args, lw_shared, 2, Hy4Rope(args))

        # Regime A: B=1, 2 ZigZag segments (> candidate_topk)
        out_f, out_r, _, _, _, _ = self._run_cp_pair(
            args,
            mla_idx,
            [2176],
            [[(0, 64, 2176, 64, 2240), (64, 128, 2240, 64, 2304)]],
            128,
            device,
        )
        torch.testing.assert_close(out_f, out_r, rtol=3e-2, atol=3e-2)

        # Regime B: B=3 uniform contiguous > candidate_topk (SWA + Indexed + Shared)
        segs_uni = [
            [(0, 96, 2048, 96, 2144)],
            [(96, 192, 2200, 96, 2296)],
            [(192, 288, 2500, 96, 2596)],
        ]
        sc_f, sc_r = {}, {}
        sf, sr, _, _, _, _ = self._run_cp_pair(
            args,
            mla_swa,
            [2048, 2200, 2500],
            segs_uni,
            288,
            device,
            step_cache_fast=sc_f,
            step_cache_ref=sc_r,
        )
        self.assertTrue(
            any(
                k[0] in ("phys_win_ragged", "swa_fold_g2")
                for k in sc_f
                if k != "_keepalive"
            )
        )
        torch.testing.assert_close(sf, sr, **_REAL_TOL)

        if_out, ir_out, sh_f, sh_r, kv_f, kv_r = self._run_cp_pair(
            args,
            mla_idx,
            [2048, 2200, 2500],
            segs_uni,
            288,
            device,
            step_cache_fast=sc_f,
            step_cache_ref=sc_r,
        )
        self.assertIn("__ragged__", sh_f)
        torch.testing.assert_close(if_out, ir_out, rtol=3e-2, atol=3e-2)
        # Verify KV + indexer pools match bit-for-bit vs per-req write
        for tag in ("hy_kv", "indexer_kv"):
            gf = [g for g in kv_f.get_layer_cache_groups(1) if g.tag == tag][0]
            gr = [g for g in kv_r.get_layer_cache_groups(1) if g.tag == tag][0]
            self.assertTrue(torch.equal(gf.kv_cache_base, gr.kv_cache_base))

        # Shared-indexer consumer (layer 2 sharing layer 1's recalled indices on same cache)
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        plan_sh = CpPrefillPlan(
            cp_ctx=None,
            B_req=3,
            req_ranges=(
                (0, 96, 2048, 2144),
                (96, 96, 2200, 2296),
                (192, 96, 2500, 2596),
            ),
            req_totals=(2144, 2296, 2596),
            req_segs=tuple(
                (_CpSeg(b, s0, s1, qs, rq, ke),)
                for b, seg in enumerate(segs_uni)
                for s0, s1, qs, rq, ke in seg
            ),
        )
        attn_sh = build_paged_test_attention_inputs(
            [2144, 2296, 2596], tokens_per_block=64, device="cuda"
        )
        kv_sh_f = build_paged_test_cache(
            args, tokens_per_block=64, num_blocks=160, device="cuda"
        )
        kv_sh_r = build_paged_test_cache(
            args, tokens_per_block=64, num_blocks=160, device="cuda"
        )
        torch.manual_seed(777)
        for lid in (1, 2):
            for tag in ("hy_kv", "indexer_kv"):
                gf_l = [g for g in kv_sh_f.get_layer_cache_groups(lid) if g.tag == tag]
                gr_l = [g for g in kv_sh_r.get_layer_cache_groups(lid) if g.tag == tag]
                if gf_l and gr_l:
                    gf_l[0].kv_cache_base.copy_(
                        (torch.randn_like(gf_l[0].kv_cache_base.float()) * 0.1).to(
                            torch.bfloat16
                        )
                    )
                    gr_l[0].kv_cache_base.copy_(gf_l[0].kv_cache_base)
        starts_sh = torch.tensor([2048, 2200, 2500], dtype=torch.long, device=device)
        cf_sh = PagedHy4Cache(
            args, kv_sh_f, attn_sh, starts_sh, 1, device, cp_plan=plan_sh
        )
        cr_sh = PagedHy4Cache(
            args, kv_sh_r, attn_sh, starts_sh, 1, device, cp_plan=plan_sh
        )
        hid_sh = (torch.randn(1, 288, args.dim, device=device) * 0.25).to(
            torch.bfloat16
        )
        pos_sh = (
            torch.cat(
                [
                    torch.arange(qs, qs + 96, device=device)
                    for _, _, qs, _, _ in (s[0] for s in segs_uni)
                ]
            )
            .view(1, 1, 288)
            .expand(3, 1, 288)
            .contiguous()
        )
        cos_sh, sin_sh = Hy4Rope(args).cos_sin(pos_sh, "indexed_attention")
        with torch.inference_mode():
            mla_idx.use_flash_mla_decode = True
            _, sh_fast_1 = mla_idx._forward_cp_impl(
                hid_sh, pos_sh, cf_sh, cos=cos_sh, sin=sin_sh, step_index_cache={}
            )
            mla_shared.use_flash_mla_decode = True
            out_sh_f, _ = mla_shared._forward_cp_impl(
                hid_sh,
                pos_sh,
                cf_sh,
                cos=cos_sh,
                sin=sin_sh,
                shared_topk_indices=sh_fast_1,
                step_index_cache={},
            )

            mla_idx.use_flash_mla_decode = False
            _, sh_ref_1 = mla_idx._forward_cp_impl(
                hid_sh, pos_sh, cr_sh, cos=cos_sh, sin=sin_sh
            )
            mla_shared.use_flash_mla_decode = False
            out_sh_r, _ = mla_shared._forward_cp_impl(
                hid_sh,
                pos_sh,
                cr_sh,
                cos=cos_sh,
                sin=sin_sh,
                shared_topk_indices=sh_ref_1,
            )
        torch.testing.assert_close(out_sh_f, out_sh_r, rtol=3e-2, atol=3e-2)

        # Regime C: Heterogeneous ragged B=4 (2-seg + short cold dense < cand + 0-local-req + padding slots)
        segs_het = [
            [(0, 48, 2100, 48, 2148), (64, 96, 2148, 32, 2180)],
            [(96, 160, 0, 64, 64)],
            [],
            [(170, 266, 2400, 96, 2496)],
        ]
        # Total padded S_local = 280; slots [48:64], [160:170], [266:280] are padding
        sf_h, sr_h, _, _, _, _ = self._run_cp_pair(
            args, mla_swa, [2100, 0, 128, 2400], segs_het, 280, device
        )
        torch.testing.assert_close(sf_h, sr_h, **_REAL_TOL)
        self.assertTrue(torch.equal(sf_h[:, 48:64], torch.zeros_like(sf_h[:, 48:64])))
        self.assertTrue(
            torch.equal(sf_h[:, 160:170], torch.zeros_like(sf_h[:, 160:170]))
        )

        if_h, ir_h, _, _, _, _ = self._run_cp_pair(
            args, mla_idx, [2100, 0, 128, 2400], segs_het, 280, device
        )
        torch.testing.assert_close(if_h, ir_h, rtol=3e-2, atol=3e-2)
        self.assertTrue(
            torch.equal(if_h[:, 266:280], torch.zeros_like(if_h[:, 266:280]))
        )

        # Regime D: Skewed lengths (triggers multi-bucket ragged indexer)
        segs_skew = [
            [(0, 256, 2100, 256, 2356)],
            [(256, 264, 2200, 8, 2208)],
            [(264, 272, 16, 8, 24)],
            [(272, 280, 2300, 8, 2308)],
        ]
        if_sk, ir_sk, _, _, _, _ = self._run_cp_pair(
            args, mla_idx, [2100, 2200, 16, 2300], segs_skew, 280, device
        )
        torch.testing.assert_close(if_sk, ir_sk, rtol=3e-2, atol=3e-2)

        # Regime E (Opt 2): SWA Head128 folded (H=32, G=4) on BOTH zero_copy AND unaligned split
        args_h32 = _kernel_args(
            dim=128,
            n_layers=3,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=32,
            swa_heads=32,
            sliding_window=256,
            indexer_heads=16,
            indexer_head_dim=128,
            indexer_compress_ratio=4,
            indexer_group_topk=512,
            index_topk=2048,
            use_compressed_indexer=True,
            layer_types=[
                "sliding_attention",
                "indexed_attention",
                "indexed_attention",
            ],
            indexer_types=["full", "full", "shared"],
            mlp_layer_types=["dense", "dense", "dense"],
        )
        mla_swa_h32 = _sliding_module(
            args=args_h32, device=device, use_flash=True, seed=5
        )
        segs_unaligned_swa = [
            [(0, 65, 0, 65, 65), (65, 95, 2100, 30, 2130)],
            [(95, 225, 128, 130, 258)],
            [(225, 242, 0, 17, 17)],
            [(242, 245, 512, 3, 515)],
        ]
        sc_f_u, sc_r_u = {}, {}
        sf_u, sr_u, _, _, _, _ = self._run_cp_pair(
            args_h32,
            mla_swa_h32,
            [2100, 128, 0, 512],
            segs_unaligned_swa,
            248,
            device,
            step_cache_fast=sc_f_u,
            step_cache_ref=sc_r_u,
        )
        self.assertTrue(
            any(k[0] == "phys_swa_fold" for k in sc_f_u if k != "_keepalive")
        )
        self.assertTrue(
            any(k[0] == "phys_win_ragged" for k in sc_f_u if k != "_keepalive")
        )
        torch.testing.assert_close(sf_u, sr_u, **_REAL_TOL)
        self.assertTrue(
            torch.equal(sf_u[:, 245:248], torch.zeros_like(sf_u[:, 245:248]))
        )

        # Zero-copy multi-req SWA Head128 (cold start p0=0 + warm high-reuse)
        segs_zc_swa = [
            [(0, 68, 0, 68, 68)],
            [(68, 132, 2048, 64, 2112)],
            [(132, 260, 2300, 128, 2428)],
        ]
        sc_f_zc, sc_r_zc = {}, {}
        sf_zc, sr_zc, _, _, _, _ = self._run_cp_pair(
            args_h32,
            mla_swa_h32,
            [0, 2048, 2300],
            segs_zc_swa,
            260,
            device,
            step_cache_fast=sc_f_zc,
            step_cache_ref=sc_r_zc,
        )
        self.assertTrue(
            any(k[0] == "phys_swa_fold" for k in sc_f_zc if k != "_keepalive")
        )
        self.assertFalse(
            any(k[0] == "phys_win_ragged" for k in sc_f_zc if k != "_keepalive")
        )
        torch.testing.assert_close(sf_zc, sr_zc, **_REAL_TOL)

        # Verify H=64 SWA cleanly skips Head128 folding without extra work
        sc_f_h64, _ = {}, {}
        sf_h64, sr_h64, _, _, _, _ = self._run_cp_pair(
            args,
            mla_swa,
            [0, 2048, 2300],
            segs_zc_swa,
            260,
            device,
            step_cache_fast=sc_f_h64,
        )
        self.assertFalse(
            any(k[0] == "phys_swa_fold" for k in sc_f_h64 if k != "_keepalive")
        )
        torch.testing.assert_close(sf_h64, sr_h64, **_REAL_TOL)

        # Regime F (Opt 2): Batch-first chunked Hy4CompressedIndexer (zero-copy B-chunks + S-chunks)
        import rtp_llm.models_py.modules.hy4flash.indexer as _hy4_idx_mod

        segs_b5 = [
            [(0, 40, 2100, 40, 2140)],
            [(40, 80, 2150, 40, 2190)],
            [(80, 120, 2200, 40, 2240)],
            [(120, 160, 2250, 40, 2290)],
            [(160, 200, 2300, 40, 2340)],
        ]
        orig_idx_max = _hy4_idx_mod._INDEXER_LOGITS_MAX_ELEMS
        try:
            # Force B-chunking (chunk_b = 2 out of B=5): 40 * (2500//4) ~ 25K elems/req
            _hy4_idx_mod._INDEXER_LOGITS_MAX_ELEMS = 55_000
            if_bc, ir_bc, _, _, _, _ = self._run_cp_pair(
                args, mla_idx, [2100, 2150, 2200, 2250, 2300], segs_b5, 200, device
            )
            torch.testing.assert_close(if_bc, ir_bc, rtol=3e-2, atol=3e-2)
            # Force S-chunking (S * n_groups > max_elems -> chunk_b=1, chunk_s=16)
            _hy4_idx_mod._INDEXER_LOGITS_MAX_ELEMS = 10_000
            if_sc, ir_sc, _, _, _, _ = self._run_cp_pair(
                args, mla_idx, [2100, 2150, 2200, 2250, 2300], segs_b5, 200, device
            )
            torch.testing.assert_close(if_sc, ir_sc, rtol=3e-2, atol=3e-2)
        finally:
            _hy4_idx_mod._INDEXER_LOGITS_MAX_ELEMS = orig_idx_max

    def test_direct_paged_swa_cuda_graph_evicted_prefix_blocks(self):
        """SWA CUDA Graph capture + replay with -1 evicted prefix blocks (including
        table[:, 0] == -1) across seq_len > 640, 2048, 65536 without HY4_PAGED_BLOCK_ID.
        """
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            _FakeAttn,
            build_paged_test_cache,
        )
        from rtp_llm.utils.model_weight import W

        device = torch.device("cuda")
        torch.manual_seed(29)
        seq = 128
        args = Hy4Args(
            n_layers=1,
            dim=256,
            q_lora_rank=512,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=4,
            swa_heads=4,
            layer_types=["sliding_attention"],
            mlp_layer_types=["dense"],
            sliding_window=512,
            engram_layer_ids=[],
        )
        rope = Hy4Rope(args)
        lw = {
            W.hy4_q_a_w: (torch.randn(512, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.mla_q_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_q_b_w: (torch.randn(4 * 256, 512, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_kv_a_w: (torch.randn(576, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.mla_kv_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_kv_kc: (torch.randn(4 * 192 * 512, device=device) * 0.03).to(
                torch.bfloat16
            ),
            W.hy4_kv_vc: (torch.randn(4 * 256 * 512, device=device) * 0.03).to(
                torch.bfloat16
            ),
            W.hy4_gate_w: (torch.randn(4 * 256, 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_o_w: (torch.randn(256, 4 * 256, device=device) * 0.04).to(
                torch.bfloat16
            ),
            W.hy4_post_proj_norm: torch.ones(256, device=device, dtype=torch.bfloat16),
            W.hy4_attn_sink: torch.zeros(4, device=device, dtype=torch.float32),
        }
        mod = Hy4GatedMla(args, lw, 0, rope)
        B = 2
        # Pool has only 12 blocks total (<< 512 blocks needed for 65536 un-evicted!)
        kv_cache = build_paged_test_cache(
            args, tokens_per_block=seq, num_blocks=12, device=device
        )
        for grp in kv_cache.get_layer_cache_groups(0):
            grp.kv_cache_base.normal_(0, 0.05)

        width = 512  # 65536 / 128
        table = torch.full((B, width), -1, dtype=torch.int32, device=device)
        # Initial capture starts=[760, 2040]: active blocks [1..6) and [11..16)
        table[0, 1:6] = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32, device=device)
        table[1, 11:16] = torch.tensor(
            [6, 7, 8, 9, 10], dtype=torch.int32, device=device
        )
        attn_in = {
            "swa_kv": _FakeAttn(
                kv_cache_kernel_block_id_device=table,
                kv_cache_kernel_block_id=table.cpu(),
            )
        }
        starts_t = torch.tensor([760, 2040], dtype=torch.long, device=device)
        pos = starts_t.view(1, B, 1).expand(3, B, 1).clone()
        hidden = (torch.randn(B, 1, 256, device=device) * 0.3).to(torch.bfloat16)
        out_buf = torch.empty_like(hidden)

        with torch.inference_mode():
            cache_g = PagedHy4Cache(
                args, kv_cache, attn_in, starts_t, 1, device, graph_mode=True
            )
            mod._forward_impl(hidden, pos, cache=cache_g, step_index_cache={})
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cache_cap = PagedHy4Cache(
                    args, kv_cache, attn_in, starts_t, 1, device, graph_mode=True
                )
                res, _ = mod._forward_impl(
                    hidden, pos, cache=cache_cap, step_index_cache={}
                )
                out_buf.copy_(res)

            # Replay 1 (768, 2048) & Replay 2 (2048, 65535) updating table with -1 prefix evictions
            for next_starts, active_cols in (
                ([768, 2048], ((2, 7), (12, 17))),
                ([2048, 65535], ((12, 17), (507, 512))),
            ):
                hidden.normal_(0, 0.3)
                table.fill_(-1)
                c0_s, c0_e = active_cols[0]
                c1_s, c1_e = active_cols[1]
                table[0, c0_s:c0_e] = torch.tensor(
                    [1, 2, 3, 4, 5], dtype=torch.int32, device=device
                )
                table[1, c1_s:c1_e] = torch.tensor(
                    [6, 7, 8, 9, 10], dtype=torch.int32, device=device
                )
                starts_t.copy_(
                    torch.tensor(next_starts, dtype=torch.long, device=device)
                )
                pos.copy_(starts_t.view(1, B, 1).expand(3, B, 1))
                g.replay()
                torch.cuda.synchronize()

                # Exact parity vs un-evicted FlashMLA cache (with block 0 dummy + identical tail blocks)
                unevicted_tbl = torch.zeros_like(table)
                unevicted_tbl[0, c0_s:c0_e] = table[0, c0_s:c0_e]
                unevicted_tbl[1, c1_s:c1_e] = table[1, c1_s:c1_e]
                attn_ref = {
                    "swa_kv": _FakeAttn(
                        kv_cache_kernel_block_id_device=unevicted_tbl,
                        kv_cache_kernel_block_id=unevicted_tbl.cpu(),
                    )
                }
                cache_flash_ref = PagedHy4Cache(
                    args, kv_cache, attn_ref, starts_t, 1, device
                )
                flash_ref, _ = mod._forward_impl(
                    hidden, pos, cache=cache_flash_ref, step_index_cache={}
                )
                torch.testing.assert_close(out_buf, flash_ref, rtol=0, atol=0)

                cache_eager_ref = PagedHy4Cache(
                    args, kv_cache, attn_ref, starts_t, 1, device
                )
                mod.use_flash_mla_decode = False
                eager_ref, _ = mod._forward_impl(hidden, pos, cache=cache_eager_ref)
                mod.use_flash_mla_decode = True
                torch.testing.assert_close(out_buf, eager_ref, rtol=3e-2, atol=3e-2)

    def test_fp8_kvcache_direct_paged_decode_prefill_and_graph(self):
        """Native 656 B FP8 direct-paged FlashMLA (SWA H=64/32 + Indexed H=32):
        - Zero-conversion flash_mla_with_kvcache(is_fp8_kvcache=True) for decode &
          target-verify (verified by _upconvert_fp8_kv_to_bf16 call_count == 0);
        - Tight parity vs BF16 eager reference & quantized-BF16 pool reference;
        - Clean fallback to dequant+BF16 FlashMLA on prefill (q_len > 16) and
          non-64-aligned pool slot counts (P % 64 != 0);
        - CUDA Graph capture + live replay overwriting hidden & sequence lengths."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import paged_kernels
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
            make_mla_layer_setup,
        )

        device = torch.device("cuda")
        torch.manual_seed(73)
        seq = 64  # P = n_blocks * seq divisible by 64 for direct 656B FlashMLA view

        def _make_pair_caches(
            layer_type: str, heads: int, num_blocks: int = 24, tpb: int = 64
        ):
            args_f8, lw, rope, indexer, mod_f8, kv_f8 = make_mla_layer_setup(
                device,
                heads=heads,
                layer_type=layer_type,
                fp8_kv_cache=True,
                with_indexer=(layer_type == "indexed_attention"),
                num_blocks=num_blocks,
                tpb=tpb,
            )
            args_bf, _, _, _, mod_bf, kv_bf = make_mla_layer_setup(
                device,
                heads=heads,
                layer_type=layer_type,
                fp8_kv_cache=False,
                with_indexer=(layer_type == "indexed_attention"),
                num_blocks=num_blocks,
                tpb=tpb,
                lw=lw,
            )
            return args_f8, args_bf, mod_f8, mod_bf, kv_f8, kv_bf

        def _assert_deq_and_cos(
            out_f8,
            mod_bf,
            args_bf,
            kv_f8,
            kv_deq,
            kv_bf,
            attn_in,
            starts,
            q_len,
            tag,
            n_blk,
            t_pb,
            h_in,
            p_in,
            label,
            *,
            pass_idx_pos=False,
        ):
            def _ro_deq_cache():
                c_ro = PagedHy4Cache(args_bf, kv_deq, attn_in, starts, q_len, device)
                c_ro.write_only = lambda *a, **k: None
                c_ro.write_indexer_only = lambda *a, **k: None
                return c_ro

            _copy_deq_u8_to_bf(kv_f8, kv_deq, tag, n_blk, t_pb)
            c_ro = _ro_deq_cache()
            c_bf_step = PagedHy4Cache(args_bf, kv_bf, attn_in, starts, q_len, device)
            kw_ro = (
                {"indexer_position_ids": c_ro.indexer_position_ids}
                if pass_idx_pos
                else {}
            )
            kw_bf = (
                {"indexer_position_ids": c_bf_step.indexer_position_ids}
                if pass_idx_pos
                else {}
            )
            mod_bf.use_flash_mla_decode = False
            mod_bf.use_fused_kv_write = False
            out_deq, _ = mod_bf._forward_impl(h_in, p_in, cache=c_ro, **kw_ro)
            mod_bf.use_fused_kv_write = True
            out_bf_eager, _ = mod_bf._forward_impl(h_in, p_in, cache=c_bf_step, **kw_bf)
            mod_bf.use_flash_mla_decode = True
            torch.testing.assert_close(out_f8, out_deq, rtol=2e-2, atol=2e-2)
            cos = float(
                torch.nn.functional.cosine_similarity(
                    out_f8.float().reshape(-1), out_bf_eager.float().reshape(-1), dim=0
                ).item()
            )
            self.assertGreater(cos, 0.998, f"{label} cos={cos}")

        def _copy_deq_u8_to_bf(
            kv_u8_cache, kv_bf_deq_cache, layer_tag: str, n_blk: int, t_pb: int
        ):
            src_pool = [
                g for g in kv_u8_cache.get_layer_cache_groups(0) if g.tag == layer_tag
            ][0].kv_cache_base
            dst_pool = [
                g
                for g in kv_bf_deq_cache.get_layer_cache_groups(0)
                if g.tag == layer_tag
            ][0].kv_cache_base
            deq = paged_kernels.unpack_mla_kv_fp8(src_pool.view(n_blk * t_pb, 656))
            dst_pool.copy_(deq.view(n_blk, t_pb * 576))
            if layer_tag == "hy_kv":
                s_idx = [
                    g
                    for g in kv_u8_cache.get_layer_cache_groups(0)
                    if g.tag == "indexer_kv"
                ][0].kv_cache_base
                d_idx = [
                    g
                    for g in kv_bf_deq_cache.get_layer_cache_groups(0)
                    if g.tag == "indexer_kv"
                ][0].kv_cache_base
                d_idx.copy_(s_idx)

        # 1) SWA H=64, H=32 & H=4 (padded heads) decode (S=1) + verify (S=4, S=10) + prefill fallback (S=64)
        for heads in (64, 32, 4):
            args_f8, args_bf, mod_f8, mod_bf, kv_f8, kv_bf = _make_pair_caches(
                "sliding_attention", heads, num_blocks=24
            )
            kv_deq = build_paged_test_cache(
                args_bf, tokens_per_block=seq, num_blocks=24, device=str(device)
            )
            B, init_len = 2, 600  # crosses window=512!
            attn_in = build_paged_test_attention_inputs(
                [init_len + 160, init_len + 160],
                tokens_per_block=seq,
                device=str(device),
            )
            # Seed BF16 and FP8 pools with identical prefix tokens.
            prefix_h = (torch.randn(B, init_len, 128, device=device) * 0.25).to(
                torch.bfloat16
            )
            prefix_p = (
                torch.arange(init_len, device=device)
                .view(1, 1, init_len)
                .expand(3, B, init_len)
                .clone()
            )
            with torch.inference_mode():
                c_f8_seed = PagedHy4Cache(
                    args_f8,
                    kv_f8,
                    attn_in,
                    torch.zeros(B, dtype=torch.long, device=device),
                    init_len,
                    device,
                )
                c_bf_seed = PagedHy4Cache(
                    args_bf,
                    kv_bf,
                    attn_in,
                    torch.zeros(B, dtype=torch.long, device=device),
                    init_len,
                    device,
                )
                mod_f8.forward(prefix_h, prefix_p, cache=c_f8_seed)
                mod_bf.forward(prefix_h, prefix_p, cache=c_bf_seed)

                # Decode S=1 & verify S=4 / S=10 with zero BF16 upconversion!
                for S_step, start_off in (
                    (1, init_len),
                    (4, init_len + 1),
                    (10, init_len + 5),
                ):
                    h_s = (torch.randn(B, S_step, 128, device=device) * 0.25).to(
                        torch.bfloat16
                    )
                    p_s = (
                        (
                            torch.arange(
                                start_off, start_off + S_step, device=device
                            ).view(1, 1, S_step)
                        )
                        .expand(3, B, S_step)
                        .clone()
                    )
                    st = torch.full((B,), start_off, dtype=torch.long, device=device)
                    c_f8 = PagedHy4Cache(args_f8, kv_f8, attn_in, st, S_step, device)
                    kv_3d_u8 = c_f8.kv_pool_meta(0)[1]
                    self.assertTrue(
                        flash_mla_decode.can_use_fp8_kvcache_direct_paged(
                            kv_3d_u8, B, S_step
                        )
                    )
                    with patch.object(
                        flash_mla_decode,
                        "_upconvert_fp8_kv_to_bf16",
                        wraps=flash_mla_decode._upconvert_fp8_kv_to_bf16,
                    ) as up_spy:
                        out_f8, _ = mod_f8._forward_impl(
                            h_s, p_s, cache=c_f8, step_index_cache={}
                        )
                        self.assertEqual(up_spy.call_count, 0)
                    _assert_deq_and_cos(
                        out_f8,
                        mod_bf,
                        args_bf,
                        kv_f8,
                        kv_deq,
                        kv_bf,
                        attn_in,
                        st,
                        S_step,
                        "swa_kv",
                        24,
                        seq,
                        h_s,
                        p_s,
                        f"SWA FP8 H={heads} S={S_step}",
                    )

                # Prefill S=64 -> dequant fallback + SWA folded Head128
                start_pf = init_len + 15
                S_pf = 64
                h_pf = (torch.randn(B, S_pf, 128, device=device) * 0.25).to(
                    torch.bfloat16
                )
                p_pf = (
                    torch.arange(start_pf, start_pf + S_pf, device=device)
                    .view(1, 1, S_pf)
                    .expand(3, B, S_pf)
                    .clone()
                )
                st_pf = torch.full((B,), start_pf, dtype=torch.long, device=device)
                c_f8_pf = PagedHy4Cache(args_f8, kv_f8, attn_in, st_pf, S_pf, device)
                c_bf_pf = PagedHy4Cache(args_bf, kv_bf, attn_in, st_pf, S_pf, device)
                with patch.object(
                    flash_mla_decode,
                    "_upconvert_fp8_kv_to_bf16",
                    wraps=flash_mla_decode._upconvert_fp8_kv_to_bf16,
                ) as up_spy_pf:
                    out_f8_pf, _ = mod_f8._forward_impl(
                        h_pf, p_pf, cache=c_f8_pf, step_index_cache={}
                    )
                    if heads in (32, 64):
                        self.assertEqual(up_spy_pf.call_count, 0)
                    else:
                        self.assertGreater(up_spy_pf.call_count, 0)

                def _ro_deq_pf_cache():
                    c_ro = PagedHy4Cache(args_bf, kv_deq, attn_in, st_pf, S_pf, device)
                    c_ro.write_only = lambda *a, **k: None
                    c_ro.write_indexer_only = lambda *a, **k: None
                    return c_ro

                _copy_deq_u8_to_bf(kv_f8, kv_deq, "swa_kv", 24, seq)
                mod_bf.use_fused_kv_write = False
                mod_bf.use_flash_mla_decode = True
                out_deq_flash_pf, _ = mod_bf._forward_impl(
                    h_pf, p_pf, cache=_ro_deq_pf_cache()
                )
                mod_bf.use_flash_mla_decode = False
                out_deq_pf, _ = mod_bf._forward_impl(
                    h_pf, p_pf, cache=_ro_deq_pf_cache()
                )
                mod_bf.use_fused_kv_write = True
                out_eager_pf, _ = mod_bf._forward_impl(h_pf, p_pf, cache=c_bf_pf)
                mod_bf.use_flash_mla_decode = True
                pf_tol = 2e-2 if heads in (32, 64) else 1e-3
                torch.testing.assert_close(
                    out_f8_pf, out_deq_flash_pf, rtol=pf_tol, atol=pf_tol
                )
                cos_deq_pf = float(
                    torch.nn.functional.cosine_similarity(
                        out_f8_pf.float().reshape(-1),
                        out_deq_pf.float().reshape(-1),
                        dim=0,
                    ).item()
                )
                cos_pf = float(
                    torch.nn.functional.cosine_similarity(
                        out_f8_pf.float().reshape(-1),
                        out_eager_pf.float().reshape(-1),
                        dim=0,
                    ).item()
                )
                self.assertGreater(
                    cos_deq_pf,
                    0.999,
                    f"SWA prefill FP8 vs deq eager H={heads} cos={cos_deq_pf}",
                )
                self.assertGreater(
                    cos_pf,
                    0.998,
                    f"SWA prefill FP8 vs bf16 eager H={heads} cos={cos_pf}",
                )

        # 2) Indexed H=32 (decode + verify + real compressed indexer pre_phys_indices + P%64!=0 fallback)
        args_i8, args_ib, mod_i8, mod_ib, kv_i8, kv_ib = _make_pair_caches(
            "indexed_attention", 32, num_blocks=24
        )
        kv_ideq = build_paged_test_cache(
            args_ib, tokens_per_block=seq, num_blocks=24, device=str(device)
        )
        B_i, L_i = 2, 300  # crosses group_topk*4=256!
        attn_i = build_paged_test_attention_inputs(
            [L_i + 16, L_i + 16], tokens_per_block=seq, device=str(device)
        )
        h_pref = (torch.randn(B_i, L_i, 128, device=device) * 0.25).to(torch.bfloat16)
        p_pref = (
            torch.arange(L_i, device=device).view(1, 1, L_i).expand(3, B_i, L_i).clone()
        )
        with torch.inference_mode():
            c_i8_p = PagedHy4Cache(
                args_i8,
                kv_i8,
                attn_i,
                torch.zeros(B_i, dtype=torch.long, device=device),
                L_i,
                device,
            )
            c_ib_p = PagedHy4Cache(
                args_ib,
                kv_ib,
                attn_i,
                torch.zeros(B_i, dtype=torch.long, device=device),
                L_i,
                device,
            )
            mod_i8.forward(
                h_pref,
                p_pref,
                cache=c_i8_p,
                indexer_position_ids=c_i8_p.indexer_position_ids,
            )
            mod_ib.forward(
                h_pref,
                p_pref,
                cache=c_ib_p,
                indexer_position_ids=c_ib_p.indexer_position_ids,
            )
            h_dec = (torch.randn(B_i, 4, 128, device=device) * 0.25).to(torch.bfloat16)
            p_dec = (
                torch.arange(L_i, L_i + 4, device=device)
                .view(1, 1, 4)
                .expand(3, B_i, 4)
                .clone()
            )
            st_dec = torch.full((B_i,), L_i, dtype=torch.long, device=device)
            c_i8 = PagedHy4Cache(args_i8, kv_i8, attn_i, st_dec, 4, device)
            with patch.object(
                flash_mla_decode,
                "_upconvert_fp8_kv_to_bf16",
                wraps=flash_mla_decode._upconvert_fp8_kv_to_bf16,
            ) as up_spy_i:
                out_i8, _ = mod_i8._forward_impl(
                    h_dec,
                    p_dec,
                    cache=c_i8,
                    indexer_position_ids=c_i8.indexer_position_ids,
                    step_index_cache={},
                )
                self.assertEqual(up_spy_i.call_count, 0)
            _assert_deq_and_cos(
                out_i8,
                mod_ib,
                args_ib,
                kv_i8,
                kv_ideq,
                kv_ib,
                attn_i,
                st_dec,
                4,
                "hy_kv",
                24,
                seq,
                h_dec,
                p_dec,
                "Indexed FP8 verify",
                pass_idx_pos=True,
            )

        # P % 64 != 0 fallback (tpb=5, num_blocks=14 -> P=70): cleanly dequantizes without error
        args_m8, args_mb, mod_m8, mod_mb, kv_m8, kv_mb = _make_pair_caches(
            "sliding_attention", 64, num_blocks=14, tpb=5
        )
        kv_mdeq = build_paged_test_cache(
            args_mb, tokens_per_block=5, num_blocks=14, device=str(device)
        )
        attn_m = build_paged_test_attention_inputs(
            [25, 25], tokens_per_block=5, device=str(device)
        )
        h_mp = (torch.randn(B_i, 20, 128, device=device) * 0.25).to(torch.bfloat16)
        p_mp = torch.arange(20, device=device).view(1, 1, 20).expand(3, B_i, 20).clone()
        with torch.inference_mode():
            mod_m8.forward(
                h_mp,
                p_mp,
                cache=PagedHy4Cache(
                    args_m8,
                    kv_m8,
                    attn_m,
                    torch.zeros(B_i, dtype=torch.long, device=device),
                    20,
                    device,
                ),
            )
            mod_mb.forward(
                h_mp,
                p_mp,
                cache=PagedHy4Cache(
                    args_mb,
                    kv_mb,
                    attn_m,
                    torch.zeros(B_i, dtype=torch.long, device=device),
                    20,
                    device,
                ),
            )
            st_m = torch.full((B_i,), 20, dtype=torch.long, device=device)
            hm_1 = (torch.randn(B_i, 1, 128, device=device) * 0.25).to(torch.bfloat16)
            pm_1 = torch.full((3, B_i, 1), 20, dtype=torch.long, device=device)
            out_m8, _ = mod_m8._forward_impl(
                hm_1, pm_1, cache=PagedHy4Cache(args_m8, kv_m8, attn_m, st_m, 1, device)
            )
            _assert_deq_and_cos(
                out_m8,
                mod_mb,
                args_mb,
                kv_m8,
                kv_mdeq,
                kv_mb,
                attn_m,
                st_m,
                1,
                "swa_kv",
                14,
                5,
                hm_1,
                pm_1,
                "SWA fallback FP8",
            )

        # 3) CUDA Graph capture + live replay changing starts/kv_lens & hidden on FP8 pool
        args_g, _, mod_g, _, kv_g, _ = _make_pair_caches(
            "sliding_attention", 64, num_blocks=16
        )
        for grp in kv_g.get_layer_cache_groups(0):
            # Fill with valid random BF16 quantized to FP8 656B slots
            raw_lat = (torch.randn(16 * seq, 512, device=device) * 0.2).to(
                torch.bfloat16
            )
            raw_rp = (torch.randn(16 * seq, 64, device=device) * 0.2).to(torch.bfloat16)
            grp.kv_cache_base.copy_(
                paged_kernels.pack_mla_kv_fp8(raw_lat, raw_rp).view(16, seq * 656)
            )
        attn_g = build_paged_test_attention_inputs(
            [128, 128], tokens_per_block=seq, device=str(device)
        )
        starts_g = torch.tensor([40, 80], dtype=torch.long, device=device)
        pos_g = starts_g.view(1, B_i, 1).expand(3, B_i, 1).clone()
        hid_g = (torch.randn(B_i, 1, 128, device=device) * 0.25).to(torch.bfloat16)
        out_buf = torch.empty_like(hid_g)
        with torch.inference_mode():
            mod_g._forward_impl(
                hid_g,
                pos_g,
                cache=PagedHy4Cache(
                    args_g, kv_g, attn_g, starts_g, 1, device, graph_mode=True
                ),
                step_index_cache={},
            )
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                res_g, _ = mod_g._forward_impl(
                    hid_g,
                    pos_g,
                    cache=PagedHy4Cache(
                        args_g, kv_g, attn_g, starts_g, 1, device, graph_mode=True
                    ),
                    step_index_cache={},
                )
                out_buf.copy_(res_g)
            for new_starts in ([25, 95], [105, 52]):
                starts_g.copy_(
                    torch.tensor(new_starts, dtype=torch.long, device=device)
                )
                pos_g.copy_(starts_g.view(1, B_i, 1).expand(3, B_i, 1))
                hid_g.normal_(0, 0.25)
                cg.replay()
                torch.cuda.synchronize()
                ref_g, _ = mod_g._forward_impl(
                    hid_g,
                    pos_g,
                    cache=PagedHy4Cache(
                        args_g, kv_g, attn_g, starts_g, 1, device, graph_mode=True
                    ),
                    step_index_cache={},
                )
                torch.testing.assert_close(out_buf, ref_g, rtol=0, atol=0)

    def test_swa_h64_g2_folded_mla_and_fp8_prefill_unified_cp(self):
        """Verify SWA G=2 (H=64 -> Head128) folding for BF16/FP8 (zero_copy + split)
        AND indexed H=32 656 B FP8 native chunked prefill / ragged CP without
        width_limit BF16 upconversion."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import swa_folded_mla
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
            make_mla_layer_setup,
        )

        device = torch.device("cuda")
        torch.manual_seed(109)
        seq = 64

        def _make_swa_h64(fp8: bool, num_blocks: int = 32):
            args, _, _, _, mod, kv = make_mla_layer_setup(
                device,
                heads=32,
                swa_heads=64,
                layer_type="sliding_attention",
                fp8_kv_cache=fp8,
                num_blocks=num_blocks,
                tpb=seq,
            )
            return args, mod, kv

        # 1) SWA H=64 CP unified G=2 (zero_copy S=[32,32] and split S=[35,19,25])
        for fp8 in (False, True):
            args_f, mod_f, kv_f = _make_swa_h64(fp8, num_blocks=32)
            # Zero-copy G=2 case (2 requests, both even-length, prefix=520 > sliding_window)
            pref = [520, 400]
            lens_zc = [32, 32]
            tot_zc = sum(lens_zc)
            attn_zc = build_paged_test_attention_inputs(
                [p + l for p, l in zip(pref, lens_zc)],
                tokens_per_block=seq,
                device=str(device),
            )
            # Populate prefix caches deterministically
            with torch.inference_mode():
                for b_idx, p_len in enumerate(pref):
                    hp = (torch.randn(1, p_len, 128, device=device) * 0.2).to(
                        torch.bfloat16
                    )
                    pp = (
                        torch.arange(p_len, device=device)
                        .view(1, 1, p_len)
                        .expand(3, 1, p_len)
                        .clone()
                    )
                    a_b = build_paged_test_attention_inputs(
                        [p_len], tokens_per_block=seq, device=str(device)
                    )
                    a_b["swa_kv"].kv_cache_kernel_block_id_device.copy_(
                        attn_zc["swa_kv"].kv_cache_kernel_block_id_device[
                            b_idx : b_idx + 1,
                            : a_b["swa_kv"].kv_cache_kernel_block_id_device.shape[1],
                        ]
                    )
                    mod_f.forward(
                        hp,
                        pp,
                        cache=PagedHy4Cache(
                            args_f,
                            kv_f,
                            a_b,
                            torch.zeros(1, dtype=torch.long, device=device),
                            p_len,
                            device,
                        ),
                    )
                # Clone kv for eager oracle comparison (using use_flash_mla_decode=False)
                kv_ref = build_paged_test_cache(
                    args_f, tokens_per_block=seq, num_blocks=32, device=str(device)
                )
                kv_ref.get_layer_cache_groups(0)[0].kv_cache_base.copy_(
                    kv_f.get_layer_cache_groups(0)[0].kv_cache_base
                )
                h_zc = (torch.randn(1, tot_zc, 128, device=device) * 0.25).to(
                    torch.bfloat16
                )
                p_zc = (
                    torch.cat(
                        [
                            torch.arange(pref[0], pref[0] + lens_zc[0], device=device),
                            torch.arange(pref[1], pref[1] + lens_zc[1], device=device),
                        ]
                    )
                    .view(1, 1, tot_zc)
                    .expand(3, 1, tot_zc)
                    .clone()
                )
                cp_zc = CpPrefillPlan(
                    cp_ctx=None,
                    B_req=2,
                    req_ranges=(
                        (0, 32, pref[0], pref[0] + 32),
                        (32, 32, pref[1], pref[1] + 32),
                    ),
                    req_totals=(pref[0] + 32, pref[1] + 32),
                    req_segs=(
                        (_CpSeg(0, 0, 32, pref[0], 32, pref[0] + 32),),
                        (_CpSeg(1, 32, 64, pref[1], 32, pref[1] + 32),),
                    ),
                )
                ws_zc = torch.tensor(pref, dtype=torch.long, device=device)
                c_fast = PagedHy4Cache(
                    args_f, kv_f, attn_zc, ws_zc, tot_zc, device, cp_plan=cp_zc
                )
                meta_zc = c_fast.get_cp_swa_fold_meta(tot_zc, ratio=4, fold_g=2)
                self.assertEqual(meta_zc["mode"], "zero_copy")
                self.assertEqual(meta_zc["fold_g"], 2)
                cos_zc, sin_zc = mod_f.rope.cos_sin(p_zc, "sliding_attention")
                with patch.object(
                    swa_folded_mla,
                    "direct_paged_swa_folded_g2_flash_mla",
                    wraps=swa_folded_mla.direct_paged_swa_folded_g2_flash_mla,
                ) as g2_spy:
                    out_fast, _ = mod_f._forward_cp_impl(
                        h_zc, p_zc, c_fast, cos=cos_zc, sin=sin_zc, step_index_cache={}
                    )
                    if fp8:
                        self.assertGreater(g2_spy.call_count, 0)
                    else:
                        self.assertEqual(g2_spy.call_count, 0)
                c_ref = PagedHy4Cache(
                    args_f, kv_ref, attn_zc, ws_zc, tot_zc, device, cp_plan=cp_zc
                )
                mod_f.use_flash_mla_decode = False
                out_ref, _ = mod_f._forward_cp_impl(
                    h_zc, p_zc, c_ref, cos=cos_zc, sin=sin_zc, step_index_cache={}
                )
                mod_f.use_flash_mla_decode = True
                torch.testing.assert_close(out_fast, out_ref, rtol=3e-2, atol=3e-2)

                # Split G=2 case (3 requests, odd lengths [35, 19, 25])
                lens_sp = [35, 19, 25]
                pref_sp = [60, 10, 520]
                tot_sp = sum(lens_sp)
                attn_sp = build_paged_test_attention_inputs(
                    [p + l for p, l in zip(pref_sp, lens_sp)],
                    tokens_per_block=seq,
                    device=str(device),
                )
                kv_sp = build_paged_test_cache(
                    args_f, tokens_per_block=seq, num_blocks=40, device=str(device)
                )
                kv_sp_r = build_paged_test_cache(
                    args_f, tokens_per_block=seq, num_blocks=40, device=str(device)
                )
                for b_idx, p_len in enumerate(pref_sp):
                    hp = (torch.randn(1, p_len, 128, device=device) * 0.2).to(
                        torch.bfloat16
                    )
                    pp = (
                        torch.arange(p_len, device=device)
                        .view(1, 1, p_len)
                        .expand(3, 1, p_len)
                        .clone()
                    )
                    a_b = build_paged_test_attention_inputs(
                        [p_len], tokens_per_block=seq, device=str(device)
                    )
                    a_b["swa_kv"].kv_cache_kernel_block_id_device.copy_(
                        attn_sp["swa_kv"].kv_cache_kernel_block_id_device[
                            b_idx : b_idx + 1,
                            : a_b["swa_kv"].kv_cache_kernel_block_id_device.shape[1],
                        ]
                    )
                    mod_f.forward(
                        hp,
                        pp,
                        cache=PagedHy4Cache(
                            args_f,
                            kv_sp,
                            a_b,
                            torch.zeros(1, dtype=torch.long, device=device),
                            p_len,
                            device,
                        ),
                    )
                kv_sp_r.get_layer_cache_groups(0)[0].kv_cache_base.copy_(
                    kv_sp.get_layer_cache_groups(0)[0].kv_cache_base
                )
                h_sp = (torch.randn(1, tot_sp, 128, device=device) * 0.25).to(
                    torch.bfloat16
                )
                p_sp = (
                    torch.cat(
                        [
                            torch.arange(p0, p0 + l0, device=device)
                            for p0, l0 in zip(pref_sp, lens_sp)
                        ]
                    )
                    .view(1, 1, tot_sp)
                    .expand(3, 1, tot_sp)
                    .clone()
                )
                cp_sp = CpPrefillPlan(
                    cp_ctx=None,
                    B_req=3,
                    req_ranges=(
                        (0, 35, pref_sp[0], pref_sp[0] + 35),
                        (35, 19, pref_sp[1], pref_sp[1] + 19),
                        (54, 25, pref_sp[2], pref_sp[2] + 25),
                    ),
                    req_totals=tuple(p0 + l0 for p0, l0 in zip(pref_sp, lens_sp)),
                    req_segs=(
                        (_CpSeg(0, 0, 35, pref_sp[0], 35, pref_sp[0] + 35),),
                        (_CpSeg(1, 35, 54, pref_sp[1], 19, pref_sp[1] + 19),),
                        (_CpSeg(2, 54, 79, pref_sp[2], 25, pref_sp[2] + 25),),
                    ),
                )
                ws_sp = torch.tensor(pref_sp, dtype=torch.long, device=device)
                c_sp_f = PagedHy4Cache(
                    args_f, kv_sp, attn_sp, ws_sp, tot_sp, device, cp_plan=cp_sp
                )
                self.assertEqual(
                    c_sp_f.get_cp_swa_fold_meta(tot_sp, ratio=4, fold_g=2)["mode"],
                    "split",
                )
                cos_sp, sin_sp = mod_f.rope.cos_sin(p_sp, "sliding_attention")
                out_sp_f, _ = mod_f._forward_cp_impl(
                    h_sp, p_sp, c_sp_f, cos=cos_sp, sin=sin_sp, step_index_cache={}
                )
                c_sp_r = PagedHy4Cache(
                    args_f, kv_sp_r, attn_sp, ws_sp, tot_sp, device, cp_plan=cp_sp
                )
                mod_f.use_flash_mla_decode = False
                out_sp_r, _ = mod_f._forward_cp_impl(
                    h_sp, p_sp, c_sp_r, cos=cos_sp, sin=sin_sp, step_index_cache={}
                )
                mod_f.use_flash_mla_decode = True
                torch.testing.assert_close(out_sp_f, out_sp_r, rtol=3e-2, atol=3e-2)

        # 2) Indexed H=32 656B FP8 native sparse prefill (S=64, zero full width_limit upconvert!)
        args_i8, lw_i, rope_i, idx_m, mod_i8, kv_i8 = make_mla_layer_setup(
            device,
            heads=32,
            swa_heads=64,
            layer_type="indexed_attention",
            fp8_kv_cache=True,
            with_indexer=True,
            indexer_heads=16,
            indexer_group_topk=64,
            indexer_compress_ratio=4,
            index_topk=256,
            num_blocks=24,
            tpb=seq,
        )
        args_ib, _, _, _, mod_ib, kv_ib = make_mla_layer_setup(
            device,
            heads=32,
            swa_heads=64,
            layer_type="indexed_attention",
            fp8_kv_cache=False,
            with_indexer=True,
            indexer_heads=16,
            indexer_group_topk=64,
            indexer_compress_ratio=4,
            index_topk=256,
            num_blocks=24,
            tpb=seq,
            lw=lw_i,
        )
        attn_i = build_paged_test_attention_inputs(
            [400, 350], tokens_per_block=seq, device=str(device)
        )
        h_p0 = (torch.randn(2, 300, 128, device=device) * 0.2).to(torch.bfloat16)
        p_p0 = (
            torch.arange(300, device=device).view(1, 1, 300).expand(3, 2, 300).clone()
        )
        with torch.inference_mode():
            mod_i8.forward(
                h_p0,
                p_p0,
                cache=PagedHy4Cache(
                    args_i8,
                    kv_i8,
                    attn_i,
                    torch.zeros(2, dtype=torch.long, device=device),
                    300,
                    device,
                ),
            )
            mod_ib.forward(
                h_p0,
                p_p0,
                cache=PagedHy4Cache(
                    args_ib,
                    kv_ib,
                    attn_i,
                    torch.zeros(2, dtype=torch.long, device=device),
                    300,
                    device,
                ),
            )
            h_q64 = (torch.randn(2, 40, 128, device=device) * 0.2).to(torch.bfloat16)
            p_q64 = (
                torch.arange(300, 340, device=device)
                .view(1, 1, 40)
                .expand(3, 2, 40)
                .clone()
            )
            ws_64 = torch.full((2,), 300, dtype=torch.long, device=device)
            c_i8 = PagedHy4Cache(args_i8, kv_i8, attn_i, ws_64, 40, device)
            c_ib = PagedHy4Cache(args_ib, kv_ib, attn_i, ws_64, 40, device)
            with patch.object(
                flash_mla_decode,
                "_upconvert_fp8_kv_to_bf16",
                wraps=flash_mla_decode._upconvert_fp8_kv_to_bf16,
            ) as up_spy:
                out_i8, _ = mod_i8._forward_impl(
                    h_q64,
                    p_q64,
                    cache=c_i8,
                    indexer_position_ids=c_i8.indexer_position_ids,
                    step_index_cache={},
                )
                self.assertEqual(up_spy.call_count, 0)
            out_ib, _ = mod_ib._forward_impl(
                h_q64,
                p_q64,
                cache=c_ib,
                indexer_position_ids=c_ib.indexer_position_ids,
                step_index_cache={},
            )
            cos_i8 = float(
                torch.nn.functional.cosine_similarity(
                    out_i8.float().reshape(-1), out_ib.float().reshape(-1), dim=0
                ).item()
            )
            self.assertGreater(cos_i8, 0.997, f"FP8 prefill indexed cos={cos_i8}")

    def test_swa_fp8_compact_step_cache_and_copy_th_to_ht(self):
        """Verify SWA G=2 compact active-block FP8->BF16 plan caching + _copy_th_to_ht + sched_meta reuse."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import swa_folded_mla
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        device = torch.device("cuda")
        torch.manual_seed(111)

        # 1) _copy_th_to_ht bitwise parity on odd & chunked shapes
        src = torch.randn((4100, 64, 512), dtype=torch.bfloat16, device=device)
        out_ht = torch.empty((32, 4100, 512), dtype=torch.bfloat16, device=device)
        swa_folded_mla._copy_th_to_ht(src[:2048], out_ht, 0, 32)
        swa_folded_mla._copy_th_to_ht(src[2048:], out_ht, 2048, 32)
        self.assertTrue(torch.equal(out_ht, src[:, :32, :].transpose(0, 1)))

        # 2) _fp8_prefill_sched_meta step-cache reuse
        tl = torch.full((4100,), 128, dtype=torch.int32, device=device)
        step_cache = {}
        meta_fn = swa_folded_mla._get_flash_mla_meta_factory()
        if meta_fn is not None:
            m1 = swa_folded_mla._fp8_prefill_sched_meta(
                meta_fn, step_cache, 0, 4096, 4096, 64, 256, 64, tl
            )
            m2 = swa_folded_mla._fp8_prefill_sched_meta(
                meta_fn, step_cache, 0, 4096, 4096, 64, 256, 64, tl
            )
            self.assertIs(m1, m2)

        # 3) SWA G=2 FP8 compact step cache reuse across 2 layers (exact bitwise reuse)
        seq = 64
        kwargs = dict(
            dim=128,
            n_layers=1,
            vocab_size=64,
            heads=32,
            swa_heads=64,
            q_lora_rank=256,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            sliding_window=512,
            mrope_section=(12, 10, 10),
            layer_types=["sliding_attention"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
            fp8_kv_cache=True,
        )
        args = Hy4Args(**kwargs)
        rope = Hy4Rope(args)
        lw = {
            W.hy4_q_a_w: (torch.randn(256, 128, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.mla_q_a_ln_gamma: torch.ones(256, device=device, dtype=torch.bfloat16),
            W.hy4_q_b_w: (torch.randn(64 * 256, 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_kv_a_w: (torch.randn(576, 128, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.mla_kv_a_ln_gamma: torch.ones(512, device=device, dtype=torch.bfloat16),
            W.hy4_kv_kc: (torch.randn(64 * 192 * 512, device=device) * 0.03).to(
                torch.bfloat16
            ),
            W.hy4_kv_vc: (torch.randn(64 * 256 * 512, device=device) * 0.03).to(
                torch.bfloat16
            ),
            W.hy4_gate_w: (torch.randn(64 * 256, 128, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_o_w: (torch.randn(128, 64 * 256, device=device) * 0.05).to(
                torch.bfloat16
            ),
            W.hy4_post_proj_norm: torch.ones(128, device=device, dtype=torch.bfloat16),
            W.hy4_attn_sink: torch.randn(64, device=device, dtype=torch.float32) * 0.4,
        }
        mod = Hy4GatedMla(args, lw, 0, rope)
        kv = build_paged_test_cache(
            args, tokens_per_block=seq, num_blocks=32, device=str(device)
        )
        pref = 520
        attn = build_paged_test_attention_inputs(
            [pref + 32], tokens_per_block=seq, device=str(device)
        )
        with torch.inference_mode():
            hp = (torch.randn(1, pref, 128, device=device) * 0.2).to(torch.bfloat16)
            pp = (
                torch.arange(pref, device=device)
                .view(1, 1, pref)
                .expand(3, 1, pref)
                .clone()
            )
            mod.forward(
                hp,
                pp,
                cache=PagedHy4Cache(
                    args,
                    kv,
                    attn,
                    torch.zeros(1, dtype=torch.long, device=device),
                    pref,
                    device,
                ),
            )
            hq = (torch.randn(1, 32, 128, device=device) * 0.25).to(torch.bfloat16)
            pq = (
                torch.arange(pref, pref + 32, device=device)
                .view(1, 1, 32)
                .expand(3, 1, 32)
                .clone()
            )
            cp = CpPrefillPlan(
                cp_ctx=None,
                B_req=1,
                req_ranges=((0, 32, pref, pref + 32),),
                req_totals=(pref + 32,),
                req_segs=((_CpSeg(0, 0, 32, pref, 32, pref + 32),),),
            )
            ws = torch.tensor([pref], dtype=torch.long, device=device)
            c1 = PagedHy4Cache(args, kv, attn, ws, 32, device, cp_plan=cp)
            cos, sin = mod.rope.cos_sin(pq, "sliding_attention")
            sc = {}
            out1, _ = mod._forward_cp_impl(
                hq, pq, c1, cos=cos, sin=sin, step_index_cache=sc
            )
            compact_keys = [
                k for k in sc if type(k) is tuple and k[0] == "swa_fold_g2_compact"
            ]
            self.assertEqual(len(compact_keys), 1)
            self.assertEqual(sc[compact_keys[0]][0], "ok")
            with patch.object(
                swa_folded_mla,
                "_hy4_swa_mark_active_blocks_g2_kernel",
                side_effect=AssertionError("expected compact_plan step-cache hit"),
            ):
                out2, _ = mod._forward_cp_impl(
                    hq, pq, c1, cos=cos, sin=sin, step_index_cache=sc
                )
            self.assertTrue(torch.equal(out1, out2))

    def test_direct_paged_folded_fp8_dense_and_dfly_reuse(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        native_fp8 = flash_mla_decode._probe_unpatched_native_fp8_with_kvcache()
        native_sp = flash_mla_decode._probe_unpatched_native_sparse()
        if native_fp8 is None or native_sp is None:
            self.skipTest("native flash_mla kernels not available")
        device = torch.device("cuda")
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            capture_cuda_graph,
            make_fp8_kv_pool_and_deq,
        )

        torch.manual_seed(2026)
        B, S, H, nope, rope_d, v, kv_lora = 2, 6, 32, 128, 64, 128, 512
        seq = 64
        n_blocks = 140  # 140 * 64 = 8960 slots (P divisible by 64!)
        total_slots = n_blocks * seq
        kv_fp8_u8, kv_bf_deq, _ = make_fp8_kv_pool_and_deq(
            device, total_slots, kv_lora, rope_d
        )

        # Permuted block tables across B=2 requests
        tbl_w = 64
        perm = torch.randperm(n_blocks, device=device, dtype=torch.int32)
        table = torch.stack([perm[:tbl_w], perm[tbl_w : 2 * tbl_w]], dim=0).contiguous()
        ends = torch.tensor([3100, 1450], dtype=torch.long, device=device)

        q_nope = (torch.randn(B, S, H, nope, device=device) * 0.15).to(torch.bfloat16)
        q_pe = (torch.randn(B, S, H, rope_d, device=device) * 0.15).to(torch.bfloat16)
        kc = (torch.randn(H, nope, kv_lora, device=device) * 0.08).to(torch.bfloat16)
        vc = (torch.randn(H, v, kv_lora, device=device) * 0.08).to(torch.bfloat16)
        gate = (torch.randn(B, S, H, v, device=device) * 0.25).to(torch.bfloat16)
        sink = (torch.randn(H, device=device) * 0.1).to(torch.float32)
        cos = torch.ones(1, S, rope_d, dtype=torch.float32, device=device)
        sin = torch.zeros(1, S, rope_d, dtype=torch.float32, device=device)
        scale = float((nope + rope_d) ** -0.5)

        with torch.inference_mode():
            # 1) Dense Head128 Folded FP8 656B vs BF16 dequantized reference
            out_df8 = flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_fp8_u8,
                table=table,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends,
                q_len=S,
                window=None,
                max_width=tbl_w * seq,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            out_dbf = flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_bf_deq,
                table=table,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends,
                q_len=S,
                window=None,
                max_width=tbl_w * seq,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            self.assertIsNotNone(out_df8)
            self.assertIsNotNone(out_dbf)
            cos_dense = float(
                F.cosine_similarity(
                    out_df8.float().reshape(-1), out_dbf.float().reshape(-1), dim=0
                ).item()
            )
            self.assertGreater(
                cos_dense, 0.9999, f"dense folded FP8 vs deq BF16 cos={cos_dense}"
            )

            # 2) Sparse DFLY Reuse FlashMLA (S=6 folded & S=1 unfolded) in BF16 & FP8
            topk = 512
            hist = torch.full((B, topk), -1, dtype=torch.int32, device=device)
            hist[0, :384] = torch.randperm(3000, device=device, dtype=torch.int32)[:384]
            hist[1, :300] = torch.randperm(1400, device=device, dtype=torch.int32)[:300]

            for kv_cur, label in ((kv_bf_deq, "bf16"), (kv_fp8_u8, "fp8")):
                out_reuse = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_cur,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=S,
                    history_indices=hist,
                    dfly_window=0,
                    max_visible=tbl_w * seq,
                    scale=scale,
                    step_index_cache={},
                    q_pe_cos_sin=(cos, sin),
                )
                self.assertIsNotNone(out_reuse, label)
                # Verify sentinel -2 (dense) matches direct_paged_window_flash_mla(window=None)
                hist_dense = torch.full((B, topk), -1, dtype=torch.int32, device=device)
                hist_dense[:, 0] = -2
                ends_small = torch.tensor([500, 400], dtype=torch.long, device=device)
                out_sent_dense = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_cur,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends_small,
                    q_len=S,
                    history_indices=hist_dense,
                    dfly_window=0,
                    max_visible=tbl_w * seq,
                    scale=scale,
                    step_index_cache={},
                    q_pe_cos_sin=(cos, sin),
                )
                out_ref_dense = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_cur,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends_small,
                    q_len=S,
                    window=None,
                    max_width=512,
                    scale=scale,
                    step_index_cache={},
                    q_pe_cos_sin=(cos, sin),
                )
                self.assertIsNotNone(out_sent_dense)
                torch.testing.assert_close(
                    out_sent_dense, out_ref_dense, rtol=1e-3, atol=1e-3
                )

                # Verify unfolded S=1 path + CUDA Graph replay on reuse
                out_s1 = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                    q_nope=q_nope[:, :1],
                    q_pe=q_pe[:, :1],
                    kc=kc,
                    vc=vc,
                    gate=gate[:, :1],
                    sink=sink,
                    kv_3d=kv_cur,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=1,
                    history_indices=hist,
                    dfly_window=0,
                    max_visible=tbl_w * seq,
                    scale=scale,
                    step_index_cache={},
                    q_pe_cos_sin=(cos[:, :1], sin[:, :1]),
                )
                self.assertIsNotNone(out_s1, f"unfolded S=1 {label}")
                self.assertTrue(torch.isfinite(out_s1.float()).all())

            # Compare FP8 sparse reuse against exact dequantized BF16 reference (dense-checked + finite)
            out_r_fp8 = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_fp8_u8,
                table=table,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends,
                q_len=S,
                history_indices=hist,
                dfly_window=0,
                max_visible=tbl_w * seq,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            out_r_bf = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_bf_deq,
                table=table,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends,
                q_len=S,
                history_indices=hist,
                dfly_window=0,
                max_visible=tbl_w * seq,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            cos_reuse = float(
                F.cosine_similarity(
                    out_r_fp8.float().reshape(-1), out_r_bf.float().reshape(-1), dim=0
                ).item()
            )
            self.assertGreater(
                cos_reuse, 0.999, f"reuse folded FP8 vs deq BF16 cos={cos_reuse}"
            )

            # 3) CUDA Graph capture + replay on FP8 DFLY reuse
            def _run_dfly_reuse_fp8():
                return flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_fp8_u8,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=S,
                    history_indices=hist,
                    dfly_window=0,
                    max_visible=tbl_w * seq,
                    scale=scale,
                    step_index_cache={},
                    q_pe_cos_sin=(cos, sin),
                )

            cg_buf = torch.empty_like(out_r_fp8)
            cg, _ = capture_cuda_graph(
                lambda: cg_buf.copy_(_run_dfly_reuse_fp8()),
                warmup_fn=_run_dfly_reuse_fp8,
            )
            ends.copy_(torch.tensor([2600, 1200], dtype=torch.long, device=device))
            hist[0, :256] = torch.randperm(2500, device=device, dtype=torch.int32)[:256]
            hist[1, :200] = torch.randperm(1100, device=device, dtype=torch.int32)[:200]
            cg.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(cg_buf, _run_dfly_reuse_fp8(), rtol=0, atol=0)

    def test_fp8_split_kv_and_padded_topk_contract(self):
        """Pin SM103 FP8 Split-KV heuristics, Q-row cap, and round-trip stability."""
        for T, topk, exp_ns, exp_pad in (
            # SWA (512..1023)
            (6, 512, 4, 512),
            (24, 512, 3, 576),
            (48, 512, 1, 512),
            # Indexed 2K (1024..2048)
            (6, 2048, 8, 2048),
            (24, 2048, 6, 2304),
            (48, 2048, 3, 2112),
            (96, 2048, 1, 2048),
            (192, 2048, 2, 2048),
            # DFLY reuse (2049..4095)
            (6, 2054, 12, 2304),
            (24, 2054, 6, 2304),
            (48, 2054, 3, 2112),
            (96, 2054, 1, 2112),
            (192, 2054, 3, 2112),
        ):
            pad_w = flash_mla_decode.choose_sparse_padded_topk(T, topk, is_fp8_kv=True)
            self.assertEqual(pad_w, exp_pad, f"T={T} topk={topk}")
            ns_got = flash_mla_decode._choose_fp8_split_kv(T, pad_w)
            self.assertEqual(ns_got, exp_ns, f"T={T} topk={topk} pad={pad_w}")
            self.assertLessEqual(T * ns_got, flash_mla_decode._FP8_DECODE_MAX_Q_TOKENS)
            self.assertEqual((pad_w // ns_got) % 64, 0)
            self.assertGreaterEqual(pad_w // ns_got, 128)
        # Large dense >= 4096 stays capped by _FP8_DECODE_MAX_Q_TOKENS
        for T in (6, 24, 48):
            ns_dense = flash_mla_decode._choose_fp8_split_kv(T, 65536, allow_pad=True)
            self.assertLessEqual(
                T * ns_dense, flash_mla_decode._FP8_DECODE_MAX_Q_TOKENS
            )
        # Huge T stays ns=1 safely under _FP8_DECODE_MAX_Q_TOKENS
        self.assertEqual(
            flash_mla_decode._choose_fp8_split_kv(5000, 4096, allow_pad=True), 1
        )
        self.assertEqual(
            flash_mla_decode.choose_sparse_padded_topk(5000, 2048, is_fp8_kv=True), 2048
        )

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_bf16_window_phys_slots_preserves_head_padding(self):
        """BF16 _build_window_phys_slots / _build_ragged_window_phys_slots keep HEAD padding (e.g. 419 -> 512)."""
        if not flash_mla_decode._HAS_TRITON:
            self.skipTest("Triton not available")
        device = torch.device("cuda")
        seq = 128
        n_blocks = 8
        table = torch.arange(n_blocks, dtype=torch.int32, device=device).view(
            1, n_blocks
        )
        for q_len in (1, 6):
            ends = torch.tensor([419], dtype=torch.long, device=device)
            idx_w, len_w = flash_mla_decode._build_window_phys_slots(
                ends=ends,
                table=table,
                q_len=q_len,
                window=512,
                max_width=419,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                step_index_cache=None,
                is_fp8_kv=False,
            )
            self.assertEqual(tuple(idx_w.shape), (q_len, 1, 512))
            self.assertEqual(tuple(len_w.shape), (q_len,))
            tok_req_id = torch.zeros(q_len, dtype=torch.int32, device=device)
            tok_q_pos = torch.arange(419 - q_len, 419, dtype=torch.long, device=device)
            idx_r, len_r = flash_mla_decode._build_ragged_window_phys_slots(
                ends=ends,
                tok_req_id=tok_req_id,
                tok_q_pos=tok_q_pos,
                table=table,
                q_len=q_len,
                window=512,
                max_width=419,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                step_index_cache=None,
                is_fp8_kv=False,
            )
            self.assertEqual(tuple(idx_r.shape), (q_len, 1, 512))
            self.assertEqual(tuple(len_r.shape), (q_len,))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_translate_topk_strict_neg1_padding_past_topk_len(self):
        """Slots >= topk_length must be strictly -1 across all CTAs (COMPUTE_LEN=True/False)."""
        device = torch.device("cuda")
        B, S, raw_topk, seq = 4, 6, 512, 128
        T = B * S
        n_blocks = 128
        table = torch.arange(B * 16, dtype=torch.int32, device=device).view(B, 16)
        # Put valid indices across the ENTIRE width [0..raw_topk), crossing BLOCK_J=256!
        topk_indices = (
            torch.arange(raw_topk, dtype=torch.int32, device=device)
            .view(1, 1, raw_topk)
            .expand(B, S, raw_topk)
            .contiguous()
        )
        kv_lens = torch.tensor(
            [2000, 1500, 1000, 1200], dtype=torch.long, device=device
        )

        # 1) COMPUTE_LEN=False with explicit skewed lengths < 256 and > 256
        explicit_len = torch.tensor(
            [[1, 17, 64, 255, 256, 300]] * B, dtype=torch.int32, device=device
        )
        idx_f, len_f = flash_mla_decode._translate_topk_to_phys_slots(
            topk_indices,
            kv_lens,
            table,
            seq,
            seq,
            n_blocks,
            width_limit=2048,
            topk_length_in=explicit_len,
            is_fp8_kv=True,
        )
        self.assertEqual(tuple(idx_f.shape[:2]), (T, 1))
        padded_w = int(idx_f.shape[2])
        self.assertGreaterEqual(padded_w, raw_topk)
        for t in range(T):
            tl_t = int(len_f[t].item())
            self.assertTrue(
                (idx_f[t, 0, :tl_t] >= 0).all(), f"t={t} valid prefix missing"
            )
            self.assertTrue((idx_f[t, 0, tl_t:] == -1).all(), f"t={t} tail not -1")

        # 2) COMPUTE_LEN=True with short causal kv_lens (crossing pid_j=0 & pid_j=1!)
        short_lens = torch.tensor([10, 260, 400, 600], dtype=torch.long, device=device)
        idx_t, len_t = flash_mla_decode._translate_topk_to_phys_slots(
            topk_indices,
            short_lens,
            table,
            seq,
            seq,
            n_blocks,
            width_limit=2048,
            topk_length_in=None,
            is_fp8_kv=True,
        )
        for t in range(T):
            tl_t = int(len_t[t].item())
            self.assertTrue((idx_t[t, 0, :tl_t] >= 0).all())
            self.assertTrue((idx_t[t, 0, tl_t:] == -1).all())

        # 3) BF16 (is_fp8_kv=False) preserves exact _pad_topk(2048)==2048 width and HEAD semantics
        raw_2k = 2048
        topk_2k = (
            torch.arange(raw_2k, dtype=torch.int32, device=device)
            .view(1, 1, raw_2k)
            .expand(B, S, raw_2k)
            .contiguous()
        )
        lens_2k = torch.full((B,), 4096, dtype=torch.long, device=device)
        table_2k = torch.arange(B * 32, dtype=torch.int32, device=device).view(B, 32)
        idx_bf, len_bf = flash_mla_decode._translate_topk_to_phys_slots(
            topk_2k,
            lens_2k,
            table_2k,
            seq,
            seq,
            n_blocks=B * 32,
            width_limit=4096,
            topk_length_in=explicit_len,
            is_fp8_kv=False,
        )
        self.assertEqual(tuple(idx_bf.shape), (T, 1, 2048))
        self.assertEqual(tuple(len_bf.shape), (T,))
        # Valid entries past topk_length_in are NOT masked when is_fp8_kv=False
        self.assertTrue((idx_bf[0, 0, :raw_2k] >= 0).all())

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_fp8_sched_meta_cg_m3_vs_m1_isolation(self):
        """M3 (topk_len=None, have_initialized=True) caches across eager/CG; M1 never leaks."""
        device = torch.device("cuda")
        calls = []

        def fake_get_meta(**kwargs):
            obj = SimpleNamespace(have_initialized=True, cfg=len(calls))
            calls.append(kwargs)
            return obj, None

        saved = dict(flash_mla_decode._FP8_SCHED_META_CACHE)
        try:
            flash_mla_decode._FP8_SCHED_META_CACHE.clear()
            with (
                patch.object(flash_mla_decode, "_is_sm90", return_value=False),
                patch("torch.cuda.is_current_stream_capturing", return_value=False),
            ):
                m_eager = flash_mla_decode._fp8_sched_meta(
                    fake_get_meta, 24, 64, 512, device, None, None
                )
                self.assertEqual(len(calls), 1)
                m_hit = flash_mla_decode._fp8_sched_meta(
                    fake_get_meta, 24, 64, 512, device, None, None
                )
                self.assertIs(m_eager, m_hit)
                self.assertEqual(len(calls), 1)

            # During CUDA Graph capture: M3 reuses initialized meta cleanly without calling get_meta
            with (
                patch.object(flash_mla_decode, "_is_sm90", return_value=False),
                patch("torch.cuda.is_current_stream_capturing", return_value=True),
            ):
                m_cg = flash_mla_decode._fp8_sched_meta(
                    fake_get_meta, 24, 64, 512, device, None, None
                )
                self.assertIs(m_cg, m_eager)
                self.assertEqual(len(calls), 1)
                # Uncached shape during capture is NOT saved into global cache
                _ = flash_mla_decode._fp8_sched_meta(
                    fake_get_meta, 30, 64, 512, device, None, None
                )
                self.assertEqual(len(calls), 2)
                self.assertNotIn(
                    (id(fake_get_meta), 30, 64, 512, device.index),
                    flash_mla_decode._FP8_SCHED_META_CACHE,
                )

            # M1 (topk_len is not None) must NEVER write to _FP8_SCHED_META_CACHE, and skips step cache in CG
            tl = torch.ones((24,), dtype=torch.int32, device=device)
            sc = {}
            before_keys = set(flash_mla_decode._FP8_SCHED_META_CACHE.keys())
            with (
                patch.object(flash_mla_decode, "_is_sm90", return_value=False),
                patch("torch.cuda.is_current_stream_capturing", return_value=False),
            ):
                m_m1_0 = flash_mla_decode._fp8_sched_meta(
                    fake_get_meta, 24, 64, 512, device, tl, sc
                )
                m_m1_1 = flash_mla_decode._fp8_sched_meta(
                    fake_get_meta, 24, 64, 512, device, tl, sc
                )
                self.assertIs(m_m1_0, m_m1_1)
                self.assertEqual(len(calls), 3)
                self.assertEqual(
                    set(flash_mla_decode._FP8_SCHED_META_CACHE.keys()), before_keys
                )
            with (
                patch.object(flash_mla_decode, "_is_sm90", return_value=False),
                patch("torch.cuda.is_current_stream_capturing", return_value=True),
            ):
                m_m1_cg = flash_mla_decode._fp8_sched_meta(
                    fake_get_meta, 24, 64, 512, device, tl, sc
                )
                self.assertIsNot(m_m1_cg, m_m1_0)
                self.assertEqual(len(calls), 4)
        finally:
            flash_mla_decode._FP8_SCHED_META_CACHE.clear()
            flash_mla_decode._FP8_SCHED_META_CACHE.update(saved)

    def test_fp8_direct_paged_splitkv_and_cg_varlen(self):
        """Real SM100+ FP8 Split-KV across SWA/Indexed/DFLY-reuse + CG varlen parity."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        native_fp8 = flash_mla_decode._probe_unpatched_native_fp8_with_kvcache()
        native_sp = flash_mla_decode._probe_unpatched_native_sparse()
        if native_fp8 is None or native_sp is None:
            self.skipTest("native flash_mla kernels not available")
        device = torch.device("cuda")
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            make_fp8_kv_pool_and_deq,
        )

        torch.manual_seed(2027)
        B_max, seq = 4, 128
        n_blocks = 160
        total_slots = n_blocks * seq
        kv_fp8_u8, kv_bf_deq, _ = make_fp8_kv_pool_and_deq(device, total_slots)

        tbl_w = 32  # 4096 tokens/req
        perm = torch.randperm(n_blocks, device=device, dtype=torch.int32)
        table_all = perm[: B_max * tbl_w].view(B_max, tbl_w).contiguous()

        with torch.inference_mode():
            # 1) SWA Split-KV FP8 vs dequantized BF16 reference (B=4, S=6 -> T=24 -> ns=3)
            H_swa, S = 64, 6
            kc_s = (torch.randn(H_swa, 192, 512, device=device) * 0.08).to(
                torch.bfloat16
            )
            vc_s = (torch.randn(H_swa, 128, 512, device=device) * 0.08).to(
                torch.bfloat16
            )
            sink_s = (torch.randn(H_swa, device=device) * 0.1).to(torch.float32)
            qn_s = (torch.randn(B_max, S, H_swa, 192, device=device) * 0.15).to(
                torch.bfloat16
            )
            qp_s = (torch.randn(B_max, S, H_swa, 64, device=device) * 0.15).to(
                torch.bfloat16
            )
            gt_s = (torch.randn(B_max, S, H_swa, 128, device=device) * 0.25).to(
                torch.bfloat16
            )
            cos = torch.ones(1, S, 64, dtype=torch.float32, device=device)
            sin = torch.zeros(1, S, 64, dtype=torch.float32, device=device)
            ends_s = torch.tensor(
                [3500, 100, 515, 2200], dtype=torch.long, device=device
            )
            scale = 256.0**-0.5

            o_swa_f8 = flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=qn_s,
                q_pe=qp_s,
                kc=kc_s,
                vc=vc_s,
                gate=gt_s,
                sink=sink_s,
                kv_3d=kv_fp8_u8,
                table=table_all,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends_s,
                q_len=S,
                window=512,
                max_width=512,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            o_swa_bf = flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=qn_s,
                q_pe=qp_s,
                kc=kc_s,
                vc=vc_s,
                gate=gt_s,
                sink=sink_s,
                kv_3d=kv_bf_deq,
                table=table_all,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends_s,
                q_len=S,
                window=512,
                max_width=512,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            self.assertGreater(
                float(
                    F.cosine_similarity(
                        o_swa_f8.float().flatten(), o_swa_bf.float().flatten(), dim=0
                    )
                ),
                0.999,
            )

            # 2) Indexed H32 Split-KV FP8 (ns=6 at B=4,S=6 & ns=8 at B=1,S=1) + CG varlen replay
            H_i = 32
            kc_i = (torch.randn(H_i, 192, 512, device=device) * 0.08).to(torch.bfloat16)
            vc_i = (torch.randn(H_i, 128, 512, device=device) * 0.08).to(torch.bfloat16)
            sink_i = (torch.randn(H_i, device=device) * 0.1).to(torch.float32)
            qn_i = (torch.randn(B_max, S, H_i, 192, device=device) * 0.15).to(
                torch.bfloat16
            )
            qp_i = (torch.randn(B_max, S, H_i, 64, device=device) * 0.15).to(
                torch.bfloat16
            )
            gt_i = (torch.randn(B_max, S, H_i, 128, device=device) * 0.25).to(
                torch.bfloat16
            )
            ends_i = torch.tensor(
                [3900, 120, 2100, 3100], dtype=torch.long, device=device
            )
            topk_l = torch.randint(
                0, 4096, (B_max, S, 2048), dtype=torch.int32, device=device
            )
            topk_len = torch.tensor(
                [
                    [1, 32, 128, 384, 512, 2048],
                    [10, 20, 30, 40, 50, 60],
                    [200, 400, 800, 1200, 1600, 2000],
                    [2048, 2048, 2048, 2048, 2048, 2048],
                ],
                dtype=torch.int32,
                device=device,
            )
            o_idx_f8 = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=qn_i,
                q_pe=qp_i,
                kc=kc_i,
                vc=vc_i,
                gate=gt_i,
                sink=sink_i,
                kv_3d=kv_fp8_u8,
                table=table_all,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                kv_lens=ends_i,
                topk_indices=topk_l,
                scale=scale,
                width_limit=4096,
                topk_length=topk_len,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            o_idx_bf = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=qn_i,
                q_pe=qp_i,
                kc=kc_i,
                vc=vc_i,
                gate=gt_i,
                sink=sink_i,
                kv_3d=kv_bf_deq,
                table=table_all,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                kv_lens=ends_i,
                topk_indices=topk_l,
                scale=scale,
                width_limit=4096,
                topk_length=topk_len,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            self.assertGreater(
                float(
                    F.cosine_similarity(
                        o_idx_f8.float().flatten(), o_idx_bf.float().flatten(), dim=0
                    )
                ),
                0.999,
            )

            # CUDA Graph capture & replay with both shrinking and growing varlen topk_len / ends_i
            cg_buf = torch.empty_like(o_idx_f8)
            _ = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=qn_i,
                q_pe=qp_i,
                kc=kc_i,
                vc=vc_i,
                gate=gt_i,
                sink=sink_i,
                kv_3d=kv_fp8_u8,
                table=table_all,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                kv_lens=ends_i,
                topk_indices=topk_l,
                scale=scale,
                width_limit=4096,
                topk_length=topk_len,
                step_index_cache=None,
                q_pe_cos_sin=(cos, sin),
            )
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                res = flash_mla_decode.direct_paged_topk_flash_mla(
                    q_nope=qn_i,
                    q_pe=qp_i,
                    kc=kc_i,
                    vc=vc_i,
                    gate=gt_i,
                    sink=sink_i,
                    kv_3d=kv_fp8_u8,
                    table=table_all,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    kv_lens=ends_i,
                    topk_indices=topk_l,
                    scale=scale,
                    width_limit=4096,
                    topk_length=topk_len,
                    step_index_cache=None,
                    q_pe_cos_sin=(cos, sin),
                )
                cg_buf.copy_(res)
            for new_ends, new_tl in (
                (
                    torch.tensor([120, 3900, 64, 512], dtype=torch.long, device=device),
                    torch.full((B_max, S), 16, dtype=torch.int32, device=device),
                ),
                (
                    torch.tensor(
                        [3800, 3800, 3800, 3800], dtype=torch.long, device=device
                    ),
                    torch.full((B_max, S), 2048, dtype=torch.int32, device=device),
                ),
            ):
                ends_i.copy_(new_ends)
                topk_len.copy_(new_tl)
                cg.replay()
                torch.cuda.synchronize()
                ref = flash_mla_decode.direct_paged_topk_flash_mla(
                    q_nope=qn_i,
                    q_pe=qp_i,
                    kc=kc_i,
                    vc=vc_i,
                    gate=gt_i,
                    sink=sink_i,
                    kv_3d=kv_fp8_u8,
                    table=table_all,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    kv_lens=ends_i,
                    topk_indices=topk_l,
                    scale=scale,
                    width_limit=4096,
                    topk_length=topk_len,
                    step_index_cache=None,
                    q_pe_cos_sin=(cos, sin),
                )
                torch.testing.assert_close(cg_buf, ref, rtol=0, atol=0)

            # 3) DFLY reuse FP8 unfolded (>=1 req empty hist) & folded >4096 (NEG1_WHEN_EMPTY=True)
            hist_u = torch.full((B_max, 2048), -1, dtype=torch.int32, device=device)
            hist_u[0, :1500] = torch.sort(
                torch.randperm(3500, device=device, dtype=torch.int32)[:1500]
            ).values
            hist_u[2, :1900] = torch.sort(
                torch.randperm(2000, device=device, dtype=torch.int32)[:1900]
            ).values
            # B=2..4 has request 1 empty history -> exercises empty splits under Split-KV M3
            o_df_u_f8 = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                q_nope=qn_i,
                q_pe=qp_i,
                kc=kc_i,
                vc=vc_i,
                gate=gt_i,
                sink=sink_i,
                kv_3d=kv_fp8_u8,
                table=table_all,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends_i,
                q_len=S,
                history_indices=hist_u,
                dfly_window=0,
                max_visible=4096,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            o_df_u_bf = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                q_nope=qn_i,
                q_pe=qp_i,
                kc=kc_i,
                vc=vc_i,
                gate=gt_i,
                sink=sink_i,
                kv_3d=kv_bf_deq,
                table=table_all,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends_i,
                q_len=S,
                history_indices=hist_u,
                dfly_window=0,
                max_visible=4096,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            self.assertTrue(torch.isfinite(o_df_u_f8).all())
            self.assertGreater(
                float(
                    F.cosine_similarity(
                        o_df_u_f8.float().flatten(), o_df_u_bf.float().flatten(), dim=0
                    )
                ),
                0.999,
            )
            # Also exercise folded FP8 path (hist_max + S > 4096 with NEG1_WHEN_EMPTY=True)
            hist_fold = torch.full((2, 4160), -1, dtype=torch.int32, device=device)
            hist_fold[0, :3600] = torch.sort(
                torch.randperm(3700, device=device, dtype=torch.int32)[:3600]
            ).values
            hist_fold[1, :50] = torch.arange(50, device=device, dtype=torch.int32)
            ends_fold = torch.tensor([3750, 200], dtype=torch.long, device=device)
            o_df_f_f8 = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                q_nope=qn_i[:2],
                q_pe=qp_i[:2],
                kc=kc_i,
                vc=vc_i,
                gate=gt_i[:2],
                sink=sink_i,
                kv_3d=kv_fp8_u8,
                table=table_all[:2],
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends_fold,
                q_len=S,
                history_indices=hist_fold,
                dfly_window=0,
                max_visible=4160,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            o_df_f_bf = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                q_nope=qn_i[:2],
                q_pe=qp_i[:2],
                kc=kc_i,
                vc=vc_i,
                gate=gt_i[:2],
                sink=sink_i,
                kv_3d=kv_bf_deq,
                table=table_all[:2],
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends_fold,
                q_len=S,
                history_indices=hist_fold,
                dfly_window=0,
                max_visible=4160,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos, sin),
            )
            self.assertTrue(torch.isfinite(o_df_f_f8).all())
            self.assertGreater(
                float(
                    F.cosine_similarity(
                        o_df_f_f8.float().flatten(), o_df_f_bf.float().flatten(), dim=0
                    )
                ),
                0.999,
            )

    def test_h64_swa_g2_inplace_parity(self):
        """Parity for H=64 SWA G=2 inplace combine (1-CTA & 2-CTA) vs ref combine and unfolded FlashMLA."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import paged_kernels, swa_folded_mla

        device = torch.device("cuda")
        torch.manual_seed(777)
        H, nope, rope_d, v, kv_lora, seq, window = 64, 192, 64, 256, 512, 64, 512
        scale = float((nope + rope_d) ** -0.5)

        kc = (torch.randn(H, nope, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        vc = (torch.randn(H, v, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        sink = (torch.randn(H, device=device) * 0.25).to(torch.float32)

        with torch.inference_mode():
            max_pos_need = 1024 + 512
            n_blocks = (max_pos_need + seq - 1) // seq
            total_slots = n_blocks * seq
            lat = (torch.randn(total_slots, kv_lora, device=device) * 0.15).to(
                torch.bfloat16
            )
            rp = (torch.randn(total_slots, rope_d, device=device) * 0.15).to(
                torch.bfloat16
            )
            kv_bf = torch.cat([lat, rp], dim=-1).view(total_slots, 1, 576).contiguous()
            table = (
                torch.arange(n_blocks, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .contiguous()
            )

            for T, p0 in ((128, 0), (512, 512)):
                end_v = p0 + T
                ends = torch.tensor([end_v], dtype=torch.long, device=device)
                q_nope = (torch.randn(1, T, H, nope, device=device) * 0.15).to(
                    torch.bfloat16
                )
                q_pe = (torch.randn(1, T, H, rope_d, device=device) * 0.15).to(
                    torch.bfloat16
                )
                gate = (torch.randn(1, T, H, v, device=device) * 0.25).to(
                    torch.bfloat16
                )
                q_pos = torch.arange(
                    p0, end_v, dtype=torch.long, device=device
                ).unsqueeze(0)
                cos = torch.ones(1, T, rope_d, dtype=torch.float32, device=device)
                sin = torch.zeros(1, T, rope_d, dtype=torch.float32, device=device)
                sc, sc_u = {}, {}

                out_g2 = swa_folded_mla.dispatch_direct_paged_window(
                    force_fp8_prefill=True,
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_bf,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=T,
                    window=window,
                    max_width=min(end_v, window),
                    scale=scale,
                    step_index_cache=sc,
                    q_pe_cos_sin=(cos, sin),
                    q_positions=q_pos,
                    consecutive_group_align=2,
                )
                out_unfold = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_bf,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=T,
                    window=window,
                    max_width=min(end_v, window),
                    scale=scale,
                    step_index_cache=sc_u,
                    q_pe_cos_sin=(cos, sin),
                    q_positions=q_pos,
                    consecutive_group_align=0,
                )
                torch.testing.assert_close(out_g2, out_unfold, rtol=2e-2, atol=2e-2)

                G_cnt = T // 2
                q_abs = swa_folded_mla._prepare_q_abs(
                    q_nope, q_pe, kc, (cos, sin), H, H
                )
                q_folded = q_abs.view(G_cnt, 128, 576)
                native_sp = flash_mla_decode._probe_unpatched_native_sparse()
                fold_key = next(
                    (k for k in sc if type(k) is tuple and k[0] == "swa_fold_g2"),
                    None,
                )
                self.assertIsNotNone(fold_key)
                slots, tl_g2, e_slots = sc[fold_key]
                o_core, _, lse_core = native_sp(
                    q_folded, kv_bf, slots.unsqueeze(1), scale, 512, None, tl_g2
                )
                lse_test = lse_core.contiguous()
                kv_flat = kv_bf.reshape(-1, 576)

                lse_th = lse_test.reshape(T, H).float()
                es_flat = e_slots.reshape(T).to(torch.long)
                has_edge = es_flat >= 0
                k_edge = kv_flat[es_flat.clamp(min=0)].float()
                s_edge = torch.where(
                    has_edge[:, None],
                    (q_abs.float() * k_edge[:, None, :]).sum(dim=-1) * scale,
                    float("-inf"),
                )
                cur_valid = (lse_th == lse_th) & (lse_th > -1e30) & (lse_th < 1e20)
                lse_safe = torch.where(cur_valid, lse_th, float("-inf"))
                sink_h = sink.float().view(1, H).expand(T, H)
                m = torch.maximum(torch.maximum(lse_safe, sink_h), s_edge)
                m_ok = (m > -1e30) & (m < 1e30)
                m_safe = torch.where(m_ok, m, 0.0)
                ex_c = torch.where(cur_valid & m_ok, torch.exp(lse_safe - m_safe), 0.0)
                ex_e = torch.where(
                    has_edge[:, None] & m_ok, torch.exp(s_edge - m_safe), 0.0
                )
                ex_s = torch.where(m_ok, torch.exp(sink_h - m_safe), 0.0)
                denom = ex_c + ex_e + ex_s
                inv_d = torch.where(denom > 0.0, 1.0 / denom, 0.0)
                wc = ex_c * inv_d
                we = torch.where(has_edge[:, None], ex_e * inv_d, 0.0)
                o_f32 = (
                    torch.where(
                        cur_valid[:, :, None],
                        o_core.view(T, H, 512).float(),
                        0.0,
                    )
                    * wc[:, :, None]
                    + we[:, :, None] * k_edge[:, None, :512]
                )
                ref_comb = o_f32.to(torch.bfloat16).transpose(0, 1).contiguous()

                for h_sub, h_iters, g2d in (
                    (32, 2, False),
                    (64, 1, False),
                    (32, 1, True),
                ):
                    buf = o_core.clone().view(T, H, 512)
                    grid = (T, H // h_sub) if g2d else (T,)
                    swa_folded_mla._hy4_swa_folded_inplace_combine_g2_kernel[grid](
                        q_abs,
                        buf,
                        lse_test,
                        kv_flat,
                        kv_flat,
                        kv_flat,
                        e_slots,
                        sink,
                        scale,
                        G_cnt,
                        int(lse_test.stride(0)),
                        int(lse_test.stride(1)),
                        H_TOK=H,
                        KV_ROW_BF16=576,
                        IS_FP8_KV=False,
                        H_SUB=h_sub,
                        H_ITERS=h_iters,
                        GRID_2D=g2d,
                        num_warps=4,
                    )
                    torch.testing.assert_close(
                        buf.transpose(0, 1), ref_comb, rtol=1e-2, atol=1e-2
                    )

            # 656B FP8 KV parity at T=512
            T_fp8, n_fp8_blk = 512, 12
            fp8_slots = n_fp8_blk * seq
            kv_fp8_u8 = paged_kernels.pack_mla_kv_fp8(
                lat[:fp8_slots], rp[:fp8_slots]
            ).view(fp8_slots, 1, 656)
            tbl_fp8 = (
                torch.arange(n_fp8_blk, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .contiguous()
            )
            q_nope8 = (torch.randn(1, T_fp8, H, nope, device=device) * 0.15).to(
                torch.bfloat16
            )
            q_pe8 = (torch.randn(1, T_fp8, H, rope_d, device=device) * 0.15).to(
                torch.bfloat16
            )
            gate8 = (torch.randn(1, T_fp8, H, v, device=device) * 0.25).to(
                torch.bfloat16
            )
            q_pos8 = torch.arange(0, T_fp8, dtype=torch.long, device=device).unsqueeze(
                0
            )
            ends8 = torch.tensor([T_fp8], dtype=torch.long, device=device)
            cos8 = torch.ones(1, T_fp8, rope_d, dtype=torch.float32, device=device)
            sin8 = torch.zeros(1, T_fp8, rope_d, dtype=torch.float32, device=device)
            out_fp8_g2 = swa_folded_mla.dispatch_direct_paged_window(
                force_fp8_prefill=True,
                q_nope=q_nope8,
                q_pe=q_pe8,
                kc=kc,
                vc=vc,
                gate=gate8,
                sink=sink,
                kv_3d=kv_fp8_u8,
                table=tbl_fp8,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_fp8_blk,
                ends=ends8,
                q_len=T_fp8,
                window=window,
                max_width=window,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos8, sin8),
                q_positions=q_pos8,
                consecutive_group_align=2,
            )
            out_fp8_u = swa_folded_mla.dispatch_direct_paged_window(
                force_fp8_prefill=True,
                q_nope=q_nope8,
                q_pe=q_pe8,
                kc=kc,
                vc=vc,
                gate=gate8,
                sink=sink,
                kv_3d=kv_fp8_u8,
                table=tbl_fp8,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_fp8_blk,
                ends=ends8,
                q_len=T_fp8,
                window=window,
                max_width=window,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cos8, sin8),
                q_positions=q_pos8,
                consecutive_group_align=0,
            )
            torch.testing.assert_close(out_fp8_g2, out_fp8_u, rtol=2e-2, atol=2e-2)

            # Multi-chunk FP8 SWA G=2 (T=8200 -> G_cnt=4100 > _FP8_PREFILL_CHUNK_Q=4096)
            # bypassing compact_plan and covering both 3D and 2D lse return shapes.
            real_fp8_fn = swa_folded_mla._get_native_fp8_with_kvcache()
            if real_fp8_fn is not None:
                T_long = 8200
                n_blk_long = (T_long + seq - 1) // seq
                long_slots = n_blk_long * seq
                lat_long = (torch.randn(long_slots, kv_lora, device=device) * 0.15).to(
                    torch.bfloat16
                )
                rp_long = (torch.randn(long_slots, rope_d, device=device) * 0.15).to(
                    torch.bfloat16
                )
                kv_fp8_long = paged_kernels.pack_mla_kv_fp8(lat_long, rp_long).view(
                    long_slots, 1, 656
                )
                tbl_long = (
                    torch.arange(n_blk_long, dtype=torch.int32, device=device)
                    .unsqueeze(0)
                    .contiguous()
                )
                qn_long = (torch.randn(1, T_long, H, nope, device=device) * 0.15).to(
                    torch.bfloat16
                )
                qp_long = (torch.randn(1, T_long, H, rope_d, device=device) * 0.15).to(
                    torch.bfloat16
                )
                gate_long = (torch.randn(1, T_long, H, v, device=device) * 0.25).to(
                    torch.bfloat16
                )
                qpos_long = torch.arange(
                    0, T_long, dtype=torch.long, device=device
                ).unsqueeze(0)
                ends_long = torch.tensor([T_long], dtype=torch.long, device=device)
                cos_long = torch.ones(
                    1, T_long, rope_d, dtype=torch.float32, device=device
                )
                sin_long = torch.zeros(
                    1, T_long, rope_d, dtype=torch.float32, device=device
                )

                with patch.object(
                    flash_mla_decode,
                    "_probe_unpatched_native_sparse",
                    return_value=None,
                ):
                    out_long_u = swa_folded_mla.dispatch_direct_paged_window(
                        force_fp8_prefill=True,
                        q_nope=qn_long,
                        q_pe=qp_long,
                        kc=kc,
                        vc=vc,
                        gate=gate_long,
                        sink=sink,
                        kv_3d=kv_fp8_long,
                        table=tbl_long,
                        seq=seq,
                        stride_slots=seq,
                        n_blocks=n_blk_long,
                        ends=ends_long,
                        q_len=T_long,
                        window=window,
                        max_width=window,
                        scale=scale,
                        step_index_cache={},
                        q_pe_cos_sin=(cos_long, sin_long),
                        q_positions=qpos_long,
                        consecutive_group_align=0,
                    )
                    for lse_2d in (False, True):
                        chunk_gs = []

                        def _wrapped_fp8(*a, _lse_2d=lse_2d, **kw):
                            chunk_gs.append(int(a[0].shape[0]))
                            oc, lc = real_fp8_fn(*a, **kw)
                            if _lse_2d:
                                lc = lc[:, :, 0] if lc.dim() == 3 else lc
                            else:
                                lc = lc.unsqueeze(-1) if lc.dim() == 2 else lc
                            return oc, lc

                        with patch.object(
                            swa_folded_mla,
                            "_get_native_fp8_with_kvcache",
                            return_value=_wrapped_fp8,
                        ):
                            out_long_g2 = swa_folded_mla.dispatch_direct_paged_window(
                                force_fp8_prefill=True,
                                q_nope=qn_long,
                                q_pe=qp_long,
                                kc=kc,
                                vc=vc,
                                gate=gate_long,
                                sink=sink,
                                kv_3d=kv_fp8_long,
                                table=tbl_long,
                                seq=seq,
                                stride_slots=seq,
                                n_blocks=n_blk_long,
                                ends=ends_long,
                                q_len=T_long,
                                window=window,
                                max_width=window,
                                scale=scale,
                                step_index_cache={},
                                q_pe_cos_sin=(cos_long, sin_long),
                                q_positions=qpos_long,
                                consecutive_group_align=2,
                            )
                        self.assertEqual(chunk_gs, [4096, 4])
                        torch.testing.assert_close(
                            out_long_g2, out_long_u, rtol=2e-2, atol=2e-2
                        )

    def test_h64_swa_g2_selective_gating(self):
        """H=64 SWA skips G=2 combine on BF16 KV and enables it on 656B FP8 KV."""
        _skip_unless_real_kernel(self)
        from unittest.mock import patch

        from rtp_llm.models_py.modules.hy4flash import paged, swa_folded_mla

        device = torch.device("cuda")
        args = _kernel_args(
            dim=64,
            swa_heads=64,
            q_lora_rank=96,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            sliding_window=512,
            layer_types=["sliding_attention", "indexed_attention"],
            engram_layer_ids=[],
        )
        lw = _attn_weights(args, layer_id=0, device=device)
        rope = Hy4Rope(args)
        mod = Hy4GatedMla(args, lw, layer_id=0, rope=rope)
        seen_align = []

        orig_disp = swa_folded_mla.dispatch_direct_paged_window

        def _spy_disp(*a, **kw):
            seen_align.append(
                int(
                    kw["consecutive_group_align"]
                    if "consecutive_group_align" in kw
                    else 0
                )
            )
            return orig_disp(*a, **kw)

        class _FakePool:
            def __init__(self, kv_3d, seq):
                self.dtype = kv_3d.dtype
                self.seq = seq
                self.row = int(kv_3d.reshape(kv_3d.shape[0], -1).shape[1])
                self.n_blocks = int(kv_3d.shape[0])

        class _FakeCache:
            def __init__(self, kv_3d, table, ends, S):
                self._kv = kv_3d
                self._tbl = table
                self.ends = ends
                self.K_max = int(ends.max().item())
                self._S = S

            def get_cp_ragged_attn_meta(self, S, ratio=4):
                dev = self._kv.device
                return (
                    torch.zeros(S, dtype=torch.int32, device=dev),
                    torch.arange(S, dtype=torch.long, device=dev),
                    torch.arange(S, dtype=torch.long, device=dev) // ratio,
                    torch.ones(S, dtype=torch.bool, device=dev),
                    True,
                )

            def get_cp_swa_fold_meta(self, S, ratio=4, fold_g=2):
                return {"mode": "zero_copy"}

        seq = 64
        with torch.inference_mode(), patch.object(
            swa_folded_mla, "dispatch_direct_paged_window", side_effect=_spy_disp
        ):
            for kv_dtype, S_len, prefix, expected_align in (
                (torch.bfloat16, 512, 0, 0),
                (torch.bfloat16, 512, 512, 0),
                (torch.bfloat16, 16384, 0, 0),
                (torch.uint8, 512, 0, 2),
                (torch.uint8, 512, 512, 2),
            ):
                tot = prefix + S_len
                n_blk = (tot + seq - 1) // seq
                elem_dim = 576 if kv_dtype == torch.bfloat16 else 656
                kv_buf = torch.zeros(
                    (n_blk * seq, 1, elem_dim), dtype=kv_dtype, device=device
                )
                kv_4d = kv_buf.view(n_blk, seq, 1, elem_dim)
                kv_3d = kv_4d.view(n_blk * seq, 1, elem_dim)
                tbl = torch.arange(n_blk, dtype=torch.int32, device=device).unsqueeze(0)
                ends = torch.tensor([tot], dtype=torch.long, device=device)
                plan = paged.CpPrefillPlan(
                    cp_ctx=None,
                    B_req=1,
                    req_ranges=((0, S_len, prefix, tot),),
                    req_totals=(tot,),
                    req_segs=(
                        (
                            paged._CpSeg(
                                0,
                                0,
                                S_len // 2,
                                prefix,
                                S_len // 2,
                                prefix + S_len // 2,
                            ),
                            paged._CpSeg(
                                0,
                                S_len // 2,
                                S_len,
                                prefix + S_len // 2,
                                S_len // 2,
                                tot,
                            ),
                        ),
                    ),
                )
                seen_align.clear()
                hidden = torch.zeros(
                    (1, S_len, args.dim), dtype=torch.bfloat16, device=device
                )
                pos = (
                    torch.arange(prefix, tot, dtype=torch.long, device=device)
                    .view(1, 1, S_len)
                    .expand(3, 1, S_len)
                )
                q_pass = torch.zeros(
                    (1, S_len, 64, 192), dtype=torch.bfloat16, device=device
                )
                q_rot = torch.zeros(
                    (1, S_len, 64, 64), dtype=torch.bfloat16, device=device
                )
                gate = torch.zeros(
                    (1, S_len, 64, 256), dtype=torch.bfloat16, device=device
                )
                cos = torch.ones((1, S_len, 64), dtype=torch.float32, device=device)
                sin = torch.zeros((1, S_len, 64), dtype=torch.float32, device=device)
                out, _, handled = mod._try_forward_cp_unified(
                    hidden=hidden,
                    position_ids=pos,
                    q_pass=q_pass,
                    q_rot=q_rot,
                    gate=gate,
                    q_resid=None,
                    cos=cos,
                    sin=sin,
                    pre_idx_q=None,
                    pre_idx_hw=None,
                    q_pe_deferred=False,
                    cache=_FakeCache(kv_3d, tbl, ends, S_len),
                    cp_plan=plan,
                    direct_paged=True,
                    is_tok_idx=False,
                    can_flash_indexed=False,
                    kv_pool=_FakePool(kv_4d, seq),
                    kv_3d=kv_3d,
                    kv_stride_slots=seq,
                    hy_table=tbl,
                    sink_pad=None,
                    use_o_fp8_ue8m0=False,
                    idx_ratio=4,
                    shared_topk_indices=None,
                    next_shared=None,
                    rope_cache={},
                    step_index_cache={},
                )
                self.assertTrue(handled)
                self.assertEqual(seen_align, [expected_align])

    def test_h64_swa_cp_unified_evicted_prefix_swa_req_kvs(self):
        """Cold/evicted-prefix SWA (swa_needs_cur_kv=True) stays on _try_forward_cp_unified for BF16 & FP8."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash.paged import (
            CpPrefillPlan,
            PagedHy4Cache,
            _CpSeg,
        )
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        device = torch.device("cuda")
        torch.manual_seed(808)
        seq = 64
        for fp8 in (False, True):
            args = _kernel_args(
                dim=64,
                swa_heads=64,
                q_lora_rank=96,
                kv_lora_rank=512,
                qk_nope=192,
                qk_rope=64,
                v_head=256,
                sliding_window=128,
                n_layers=1,
                mlp_layer_types=["dense"],
                layer_types=["sliding_attention"],
                engram_layer_ids=[],
                fp8_kv_cache=fp8,
            )
            lw = _attn_weights(args, layer_id=0, device=device)
            rope = Hy4Rope(args)
            mod = Hy4GatedMla(args, lw, layer_id=0, rope=rope)
            kv = build_paged_test_cache(
                args, tokens_per_block=seq, num_blocks=16, device=str(device)
            )
            kv_ref = build_paged_test_cache(
                args, tokens_per_block=seq, num_blocks=16, device=str(device)
            )

            # Evicted-prefix cold prefill S=256 with -1 SWA prefix col 0 and valid window tail blocks
            S = 256
            attn = build_paged_test_attention_inputs(
                [S], tokens_per_block=seq, device=str(device)
            )
            attn["swa_kv"].kv_cache_kernel_block_id_device[:, :1] = -1
            attn["swa_kv"].kv_cache_kernel_block_id = attn[
                "swa_kv"
            ].kv_cache_kernel_block_id_device.cpu()
            cp = CpPrefillPlan(
                cp_ctx=None,
                B_req=1,
                req_ranges=((0, S, 0, S),),
                req_totals=(S,),
                req_segs=(
                    (
                        _CpSeg(0, 0, S // 2, 0, S // 2, S // 2),
                        _CpSeg(0, S // 2, S, S // 2, S // 2, S),
                    ),
                ),
            )
            ws = torch.zeros(1, dtype=torch.long, device=device)
            h = (torch.randn(1, S, args.dim, device=device) * 0.25).to(torch.bfloat16)
            p = torch.arange(S, device=device).view(1, 1, S).expand(3, 1, S).clone()
            with torch.inference_mode():
                c_fast = PagedHy4Cache(args, kv, attn, ws, S, device, cp_plan=cp)
                self.assertTrue(c_fast.swa_needs_cur_kv(0))
                cos, sin = mod.rope.cos_sin(p, "sliding_attention")
                with patch.object(
                    mod, "_try_forward_cp_unified", wraps=mod._try_forward_cp_unified
                ) as uni_spy:
                    out_fast, _ = mod._forward_cp_impl(
                        h, p, c_fast, cos=cos, sin=sin, step_index_cache={}
                    )
                    self.assertEqual(uni_spy.call_count, 1)
                c_ref = PagedHy4Cache(args, kv_ref, attn, ws, S, device, cp_plan=cp)
                mod.use_flash_mla_decode = False
                out_ref, _ = mod._forward_cp_impl(
                    h, p, c_ref, cos=cos, sin=sin, step_index_cache={}
                )
                mod.use_flash_mla_decode = True
                torch.testing.assert_close(out_fast, out_ref, rtol=3e-2, atol=3e-2)

    def test_h64_swa_g2_decode_multibatch_and_cg(self):
        """Multi-batch decode (q_positions=None) SWA G=2 parity (BF16 & 656B FP8) and CG capture/replay."""
        _skip_unless_real_kernel(self)
        from unittest.mock import patch

        from rtp_llm.models_py.modules.hy4flash import swa_folded_mla
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            make_fp8_kv_pool_and_deq,
        )

        device = torch.device("cuda")
        torch.manual_seed(919)
        B, S, H, nope, rope_d, v, kv_lora, seq, window = (
            4,
            6,
            64,
            192,
            64,
            256,
            512,
            64,
            512,
        )
        scale = float((nope + rope_d) ** -0.5)

        tbl_w = 32
        n_blocks = B * tbl_w + 16
        total_slots = n_blocks * seq
        perm = torch.randperm(n_blocks, dtype=torch.int32, device=device)
        table = perm[: B * tbl_w].view(B, tbl_w).contiguous()

        kc = (torch.randn(H, nope, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        vc = (torch.randn(H, v, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        sink = (torch.randn(H, device=device) * 0.25).to(torch.float32)
        q_nope = (torch.randn(B, S, H, nope, device=device) * 0.15).to(torch.bfloat16)
        q_pe = (torch.randn(B, S, H, rope_d, device=device) * 0.15).to(torch.bfloat16)
        gate = (torch.randn(B, S, H, v, device=device) * 0.25).to(torch.bfloat16)
        cos = torch.ones(1, S, rope_d, dtype=torch.float32, device=device)
        sin = torch.zeros(1, S, rope_d, dtype=torch.float32, device=device)
        ends = torch.tensor([128, 512, 1024, 2048], dtype=torch.long, device=device)

        kv_fp8, _, kv_bf = make_fp8_kv_pool_and_deq(
            device, total_slots, kv_lora, rope_d
        )

        with torch.inference_mode():
            for kv_buf in (kv_bf, kv_fp8):
                with patch.object(
                    swa_folded_mla,
                    "direct_paged_swa_folded_g2_flash_mla",
                    wraps=swa_folded_mla.direct_paged_swa_folded_g2_flash_mla,
                ) as g2_spy:
                    out_g2 = swa_folded_mla.dispatch_direct_paged_window(
                        q_nope=q_nope,
                        q_pe=q_pe,
                        kc=kc,
                        vc=vc,
                        gate=gate,
                        sink=sink,
                        kv_3d=kv_buf,
                        table=table,
                        seq=seq,
                        stride_slots=seq,
                        n_blocks=n_blocks,
                        ends=ends,
                        q_len=S,
                        window=window,
                        max_width=window,
                        scale=scale,
                        step_index_cache={},
                        q_pe_cos_sin=(cos, sin),
                        q_positions=None,
                        consecutive_group_align=2,
                    )
                    self.assertEqual(g2_spy.call_count, 1)
                out_unfold = flash_mla_decode.direct_paged_window_flash_mla(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_buf,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=S,
                    window=window,
                    max_width=window,
                    scale=scale,
                    step_index_cache={},
                    q_pe_cos_sin=(cos, sin),
                    q_positions=None,
                    consecutive_group_align=0,
                )
                self.assertIsNotNone(out_g2)
                self.assertIsNotNone(out_unfold)
                torch.testing.assert_close(out_g2, out_unfold, rtol=2e-2, atol=2e-2)

            # CUDA Graph capture & replay with mutated ends and permuted table rows on 656B FP8 KV
            _ = swa_folded_mla.dispatch_direct_paged_window(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_fp8,
                table=table,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends,
                q_len=S,
                window=window,
                max_width=window,
                scale=scale,
                step_index_cache=None,
                q_pe_cos_sin=(cos, sin),
                q_positions=None,
                consecutive_group_align=2,
            )
            cg_buf = torch.empty((B, S, H * v), dtype=torch.bfloat16, device=device)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                res_cg = swa_folded_mla.dispatch_direct_paged_window(
                    q_nope=q_nope,
                    q_pe=q_pe,
                    kc=kc,
                    vc=vc,
                    gate=gate,
                    sink=sink,
                    kv_3d=kv_fp8,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    ends=ends,
                    q_len=S,
                    window=window,
                    max_width=window,
                    scale=scale,
                    step_index_cache=None,
                    q_pe_cos_sin=(cos, sin),
                    q_positions=None,
                    consecutive_group_align=2,
                )
                cg_buf.copy_(res_cg)

            ends.copy_(
                torch.tensor([2000, 64, 514, 1500], dtype=torch.long, device=device)
            )
            table.copy_(
                table.index_select(0, torch.tensor([3, 1, 0, 2], device=device))
            )
            cg.replay()
            torch.cuda.synchronize()

            ref_g2 = swa_folded_mla.dispatch_direct_paged_window(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_fp8,
                table=table,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends,
                q_len=S,
                window=window,
                max_width=window,
                scale=scale,
                step_index_cache=None,
                q_pe_cos_sin=(cos, sin),
                q_positions=None,
                consecutive_group_align=2,
            )
            ref_unfold = flash_mla_decode.direct_paged_window_flash_mla(
                q_nope=q_nope,
                q_pe=q_pe,
                kc=kc,
                vc=vc,
                gate=gate,
                sink=sink,
                kv_3d=kv_fp8,
                table=table,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                ends=ends,
                q_len=S,
                window=window,
                max_width=window,
                scale=scale,
                step_index_cache=None,
                q_pe_cos_sin=(cos, sin),
                q_positions=None,
                consecutive_group_align=0,
            )
            torch.testing.assert_close(cg_buf, ref_g2, rtol=0, atol=0)
            torch.testing.assert_close(cg_buf, ref_unfold, rtol=2e-2, atol=2e-2)

    def test_direct_paged_topk_nvfp4_upconvert_and_chunked_s_b_parity(self):
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash import nvfp4_kv_kernels

        device = torch.device("cuda")
        torch.manual_seed(977)
        B, H, nope, rope_d, v, kv_lora, seq = 4, 64, 192, 64, 256, 512, 64
        scale = float((nope + rope_d) ** -0.5)
        tbl_w = 8
        n_blocks = B * tbl_w + 4
        perm = torch.randperm(n_blocks, dtype=torch.int32, device=device)
        table = perm[: B * tbl_w].view(B, tbl_w).contiguous()
        lat_raw = (torch.randn(n_blocks * seq, kv_lora, device=device) * 0.2).to(
            torch.bfloat16
        )
        rp_raw = (torch.randn(n_blocks * seq, rope_d, device=device) * 0.2).to(
            torch.bfloat16
        )
        kv_nv4 = (
            nvfp4_kv_kernels.pack_mla_kv_nvfp4(lat_raw, rp_raw)
            .view(n_blocks * seq, 1, 432)
            .contiguous()
        )
        kv_bf_deq = (
            nvfp4_kv_kernels.unpack_mla_kv_nvfp4(kv_nv4.view(n_blocks * seq, 432))
            .view(n_blocks * seq, 1, 576)
            .contiguous()
        )
        kc = (torch.randn(H, nope, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        vc = (torch.randn(H, v, kv_lora, device=device) * 0.04).to(torch.bfloat16)
        sink = (torch.randn(H, device=device) * 0.2).to(torch.float32)

        with torch.inference_mode():
            # 1) Upconvert shortcut (1 <= width_limit < S * padded_topk)
            S_up, topk_raw = 4, 64
            kv_lens_up = torch.tensor(
                [120, 90, 110, 80], dtype=torch.long, device=device
            )
            topk_up = (
                torch.arange(topk_raw, device=device, dtype=torch.int32)
                .view(1, 1, topk_raw)
                .expand(B, S_up, topk_raw)
                .contiguous()
            )
            q_nope_u = (torch.randn(B, S_up, H, nope, device=device) * 0.15).to(
                torch.bfloat16
            )
            q_pe_u = (torch.randn(B, S_up, H, rope_d, device=device) * 0.15).to(
                torch.bfloat16
            )
            gate_u = (torch.randn(B, S_up, H, v, device=device) * 0.2).to(
                torch.bfloat16
            )
            with patch.object(
                flash_mla_decode,
                "_upconvert_nvfp4_kv_to_bf16",
                wraps=flash_mla_decode._upconvert_nvfp4_kv_to_bf16,
            ) as up_spy:
                out_nv4_u = flash_mla_decode.direct_paged_topk_flash_mla(
                    q_nope=q_nope_u,
                    q_pe=q_pe_u,
                    kc=kc,
                    vc=vc,
                    gate=gate_u,
                    sink=sink,
                    kv_3d=kv_nv4,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    kv_lens=kv_lens_up,
                    topk_indices=topk_up,
                    scale=scale,
                    width_limit=120,
                )
                self.assertEqual(up_spy.call_count, 1)
            out_bf_u = flash_mla_decode.direct_paged_topk_flash_mla(
                q_nope=q_nope_u,
                q_pe=q_pe_u,
                kc=kc,
                vc=vc,
                gate=gate_u,
                sink=sink,
                kv_3d=kv_bf_deq,
                table=table,
                seq=seq,
                stride_slots=seq,
                n_blocks=n_blocks,
                kv_lens=kv_lens_up,
                topk_indices=topk_up,
                scale=scale,
                width_limit=120,
            )
            self.assertIsNotNone(out_nv4_u)
            torch.testing.assert_close(out_nv4_u, out_bf_u, rtol=2e-2, atol=2e-2)

            # 2) Memory-bounded chunking along S (S > 1) and along B (S == 1, B > 1)
            kv_lens_c = torch.tensor(
                [480, 420, 460, 400], dtype=torch.long, device=device
            )
            for S_c in (4, 1):
                topk_c = (
                    torch.arange(topk_raw, device=device, dtype=torch.int32)
                    .view(1, 1, topk_raw)
                    .expand(B, S_c, topk_raw)
                    .contiguous()
                )
                q_nope_c = (torch.randn(B, S_c, H, nope, device=device) * 0.15).to(
                    torch.bfloat16
                )
                q_pe_c = (torch.randn(B, S_c, H, rope_d, device=device) * 0.15).to(
                    torch.bfloat16
                )
                gate_c = (torch.randn(B, S_c, H, v, device=device) * 0.2).to(
                    torch.bfloat16
                )
                cos_c = torch.ones(1, S_c, rope_d, dtype=torch.float32, device=device)
                sin_c = torch.zeros(1, S_c, rope_d, dtype=torch.float32, device=device)
                tok_real = torch.ones(B * S_c, dtype=torch.bool, device=device)
                tok_real[0] = False
                with patch.object(
                    flash_mla_decode, "_DIRECT_PAGED_WINDOW_MAX_ELEMS", 288 * 128
                ):
                    out_chunk = flash_mla_decode.direct_paged_topk_flash_mla(
                        q_nope=q_nope_c,
                        q_pe=q_pe_c,
                        kc=kc,
                        vc=vc,
                        gate=gate_c,
                        sink=sink,
                        kv_3d=kv_nv4,
                        table=table,
                        seq=seq,
                        stride_slots=seq,
                        n_blocks=n_blocks,
                        kv_lens=kv_lens_c,
                        topk_indices=topk_c,
                        scale=scale,
                        width_limit=480,
                        q_pe_cos_sin=(cos_c, sin_c),
                        tok_is_real=tok_real,
                    )
                out_ref = flash_mla_decode.direct_paged_topk_flash_mla(
                    q_nope=q_nope_c,
                    q_pe=q_pe_c,
                    kc=kc,
                    vc=vc,
                    gate=gate_c,
                    sink=sink,
                    kv_3d=kv_bf_deq,
                    table=table,
                    seq=seq,
                    stride_slots=seq,
                    n_blocks=n_blocks,
                    kv_lens=kv_lens_c,
                    topk_indices=topk_c,
                    scale=scale,
                    width_limit=480,
                    q_pe_cos_sin=(cos_c, sin_c),
                    tok_is_real=tok_real,
                )
                self.assertIsNotNone(out_chunk)
                self.assertEqual(float(out_chunk.view(B * S_c, -1)[0].abs().max()), 0.0)
                torch.testing.assert_close(out_chunk, out_ref, rtol=2e-2, atol=2e-2)

    def test_p2a_t96_t192_dfly_b32_and_swa_s6_decode(self):
        """Regression for P2a:
        1. T=96 (NS=1) and T=192 (NS=2) topk=2048 BH=4 tail parity & CUDA Graph.
        2. B=32, S=6, H=32, topk=2048 DFLY direct_dfly_reuse_paged_flash_mla
           (2-pass compact + NS=1 fused split + BH=4 fold_pack + BH=16 combine,
           normal + -2/-3/empty sentinels) parity vs unfolded head64 + CUDA Graph.
        3. S=6 BF16 SWA decode dispatches with consecutive_group_align=0."""
        _skip_unless_real_kernel(self)
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        device = torch.device("cuda")
        torch.manual_seed(2028)
        rope = Hy4Rope(_kernel_args())
        H, nope, rope_d, v_dim = 32, 192, 64, 256
        scale = (nope + rope_d) ** -0.5

        # 1) Indexed T=96 (NS=1) and T=192 (NS=2) at topk=2048
        kc = (torch.randn(H, nope, 512, device=device) * 0.04).to(torch.bfloat16)
        vc = (torch.randn(H, v_dim, 512, device=device) * 0.04).to(torch.bfloat16)
        sink = torch.randn(H, device=device, dtype=torch.float32) * 0.3
        kv_pool_idx = (torch.randn(4096, 1, 576, device=device) * 0.15).to(
            torch.bfloat16
        )
        for B_i, S_i, exp_ns in ((16, 6, 1), (32, 6, 2)):
            T_i = B_i * S_i
            self.assertEqual(flash_mla_decode._choose_split_kv(T_i, 2048), exp_ns)
            qn_i = (torch.randn(B_i, S_i, H, nope, device=device) * 0.15).to(
                torch.bfloat16
            )
            qp_i = (torch.randn(B_i, S_i, H, rope_d, device=device) * 0.15).to(
                torch.bfloat16
            )
            gt_i = (torch.randn(B_i, S_i, H, v_dim, device=device) * 0.3).to(
                torch.bfloat16
            )
            pos_i = (
                torch.arange(100, 100 + S_i, device=device)
                .view(1, S_i)
                .expand(B_i, S_i)
                .contiguous()
            )
            cs_i, sn_i = rope.cos_sin(pos_i, "indexed_attention")
            idx_i = torch.randint(
                0, 4096, (T_i, 1, 2048), dtype=torch.int32, device=device
            )
            tlen_i = torch.full((T_i,), 2048, dtype=torch.int32, device=device)
            tlen_i[:S_i] = 1200
            idx_i[:S_i, 0, 1200:] = -1
            dummy_lat = kv_pool_idx[:1, 0, :512].expand(B_i, 1, 512)
            dummy_rp = kv_pool_idx[:1, 0, 512:].expand(B_i, 1, 64)
            from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
                capture_cuda_graph,
            )

            with torch.inference_mode():
                kv_lens_i = torch.full((B_i,), 2048, dtype=torch.long, device=device)

                def _run_fmla():
                    return flash_mla_decode._flash_mla_decode(
                        q_nope=qn_i,
                        q_pe=qp_i,
                        kc=kc,
                        vc=vc,
                        gate=gt_i,
                        sink=sink,
                        latent_full=dummy_lat,
                        rope_full=dummy_rp,
                        kv_lens=kv_lens_i,
                        q_len=S_i,
                        window=None,
                        scale=scale,
                        indices_override=(idx_i, tlen_i),
                        kv_override=kv_pool_idx,
                        q_pe_cos_sin=(cs_i, sn_i),
                    )

                out_got = _run_fmla()
                with patch.object(flash_mla_decode, "_choose_split_kv", return_value=1):
                    out_ref = _run_fmla()
                torch.testing.assert_close(out_got, out_ref, rtol=1.5e-2, atol=1.5e-2)
                g_idx, cg_out = capture_cuda_graph(_run_fmla)
                qn_i.normal_(0, 0.15)
                g_idx.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(cg_out, _run_fmla(), rtol=0, atol=0)
                g_idx.reset()

        # 2) B=32, S=6, H=32, topk=2048 DFLY parity + CUDA Graph
        B_d, S_d, seq_d, topk_d = 32, 6, 128, 2048
        tbl_w = 32  # 4096 tokens max
        n_blocks_d = B_d * tbl_w
        kv_d = (torch.randn(n_blocks_d * seq_d, 1, 576, device=device) * 0.15).to(
            torch.bfloat16
        )
        table_d = torch.arange(n_blocks_d, dtype=torch.int32, device=device).view(
            B_d, tbl_w
        )
        ends_d = torch.full((B_d,), 3600, dtype=torch.long, device=device)
        ends_d[0] = 500
        ends_d[1] = 6
        ends_d[2] = 1200
        hist_d = torch.full((B_d, topk_d), -1, dtype=torch.int32, device=device)
        hist_d[0, 0] = -2  # dense < topk sentinel
        hist_d[1, :10] = torch.arange(
            10, dtype=torch.int32, device=device
        )  # filtered out (>= win_start=0)
        hist_d[2, 0] = -3  # recent fallback sentinel
        for bi in range(3, B_d):
            hist_d[bi, :1800] = torch.sort(
                torch.randperm(3500, device=device, dtype=torch.int32)[:1800]
            ).values
        qn_d = (torch.randn(B_d, S_d, H, nope, device=device) * 0.15).to(torch.bfloat16)
        qp_d = (torch.randn(B_d, S_d, H, rope_d, device=device) * 0.15).to(
            torch.bfloat16
        )
        gt_d = (torch.randn(B_d, S_d, H, v_dim, device=device) * 0.3).to(torch.bfloat16)
        pos_d = (
            (ends_d[:, None] - S_d + torch.arange(S_d, device=device))
            .clamp(min=0)
            .contiguous()
        )
        cs_d, sn_d = rope.cos_sin(pos_d, "indexed_attention")

        with torch.inference_mode():
            out_dfly = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                q_nope=qn_d,
                q_pe=qp_d,
                kc=kc,
                vc=vc,
                gate=gt_d,
                sink=sink,
                kv_3d=kv_d,
                table=table_d,
                seq=seq_d,
                stride_slots=seq_d,
                n_blocks=n_blocks_d,
                ends=ends_d,
                q_len=S_d,
                history_indices=hist_d,
                dfly_window=0,
                max_visible=topk_d,
                scale=scale,
                step_index_cache={},
                q_pe_cos_sin=(cs_d, sn_d),
            )
            # Unfolded head64 reference via _hy4_dfly_reuse_paged_compact_kernel + unfolded path
            with patch.object(
                flash_mla_decode, "_probe_unpatched_native_sparse", return_value=None
            ):
                out_dfly_ref = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                    q_nope=qn_d,
                    q_pe=qp_d,
                    kc=kc,
                    vc=vc,
                    gate=gt_d,
                    sink=sink,
                    kv_3d=kv_d,
                    table=table_d,
                    seq=seq_d,
                    stride_slots=seq_d,
                    n_blocks=n_blocks_d,
                    ends=ends_d,
                    q_len=S_d,
                    history_indices=hist_d,
                    dfly_window=0,
                    max_visible=topk_d,
                    scale=scale,
                    step_index_cache={},
                    q_pe_cos_sin=(cs_d, sn_d),
                )
            self.assertIsNotNone(out_dfly)
            self.assertIsNotNone(out_dfly_ref)
            torch.testing.assert_close(out_dfly, out_dfly_ref, rtol=1.5e-2, atol=1.5e-2)

            # CUDA Graph capture + replay on B=32, S=6 DFLY
            g_dfly = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dfly):
                cg_dfly = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                    q_nope=qn_d,
                    q_pe=qp_d,
                    kc=kc,
                    vc=vc,
                    gate=gt_d,
                    sink=sink,
                    kv_3d=kv_d,
                    table=table_d,
                    seq=seq_d,
                    stride_slots=seq_d,
                    n_blocks=n_blocks_d,
                    ends=ends_d,
                    q_len=S_d,
                    history_indices=hist_d,
                    dfly_window=0,
                    max_visible=topk_d,
                    scale=scale,
                    step_index_cache=None,
                    q_pe_cos_sin=(cs_d, sn_d),
                )
            qn_d.normal_(0, 0.15)
            g_dfly.replay()
            torch.cuda.synchronize()
            ref_dfly_after = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                q_nope=qn_d,
                q_pe=qp_d,
                kc=kc,
                vc=vc,
                gate=gt_d,
                sink=sink,
                kv_3d=kv_d,
                table=table_d,
                seq=seq_d,
                stride_slots=seq_d,
                n_blocks=n_blocks_d,
                ends=ends_d,
                q_len=S_d,
                history_indices=hist_d,
                dfly_window=0,
                max_visible=topk_d,
                scale=scale,
                step_index_cache=None,
                q_pe_cos_sin=(cs_d, sn_d),
            )
            torch.testing.assert_close(cg_dfly, ref_dfly_after, rtol=0, atol=0)
            g_dfly.reset()

        # 3) S=6 BF16 SWA decode must keep consecutive_group_align=0
        swa_args = _kernel_args(
            n_layers=1,
            dim=64,
            swa_heads=64,
            q_lora_rank=96,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            sliding_window=512,
            layer_types=["sliding_attention"],
            engram_layer_ids=[],
        )
        swa_lw = _attn_weights(swa_args, layer_id=0, device=device)
        swa_mod = Hy4GatedMla(swa_args, swa_lw, layer_id=0, rope=Hy4Rope(swa_args))
        kv_cache = build_paged_test_cache(
            swa_args, tokens_per_block=64, num_blocks=20, device=device
        )
        starts_s6 = torch.tensor([200, 300], dtype=torch.long, device=device)
        attn_in_s6 = build_paged_test_attention_inputs(
            [206, 306], tokens_per_block=64, device=device
        )
        cache_s6 = PagedHy4Cache(swa_args, kv_cache, attn_in_s6, starts_s6, 6, device)
        hid_s6 = torch.randn(2, 6, 64, dtype=torch.bfloat16, device=device) * 0.1
        pos_s6 = (
            (starts_s6[:, None] + torch.arange(6, device=device))
            .unsqueeze(0)
            .expand(3, -1, -1)
        )
        seen_s6_align = []
        orig_dw = swa_mod._dispatch_window

        def _spy_dw(*a, **kw):
            seen_s6_align.append(
                int(
                    kw["consecutive_group_align"]
                    if "consecutive_group_align" in kw
                    else -1
                )
            )
            return orig_dw(*a, **kw)

        with torch.inference_mode(), patch.object(
            swa_mod, "_dispatch_window", side_effect=_spy_dw
        ):
            _ = swa_mod(hid_s6, pos_s6, cache_s6)
        self.assertEqual(seen_s6_align, [0])


if __name__ == "__main__":
    unittest.main()
