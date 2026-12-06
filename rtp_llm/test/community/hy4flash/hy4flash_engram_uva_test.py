"""Hy4-flash engram UVA host-table lookup tests (graph-safety port).

Covers the ``_engram_uva`` port of the dsv41 production UVA engram
pattern to Hy4's per-row-fp32-scale table format:

  * kernel-vs-eager BIT equality at the production head_dim=96 and the
    odd geometries 4 and 64 — the dequant is a single deterministic fp32
    multiply + RNE bf16 cast on both paths, so atol=0 is the contract
    (unlike the iHC kernels, there is no accumulation to reorder);
  * CUDA-graph capture + replay with REFRESHED indices: the lookup is
    captured against a fixed indices buffer, the buffer is overwritten
    between replays, and the replayed output must match the eager gather
    of the NEW ids — the immutability/fixed-address replay contract that
    makes the engram graph-safe with zero per-replay host work;
  * invalid ids (-1 / >= table_rows) produce zero rows (defensive
    masking; production ids are pre-clamped by hash_ngrams);
  * ``register_host_tensor`` guards: CUDA-resident and non-contiguous
    inputs are refused with the HY4_ENGRAM_UVA_* tags;
  * the late-init guard: ``_cuda_lookup_state`` refuses to register
    under an active capture (mocked ``is_current_stream_capturing``) —
    the eager datatype-probe forward must precede capture;
  * layer integration: the mini-args fp8 layer forwarded on CUDA (UVA
    path end-to-end through hash -> lookup -> norms -> gates) matches
    the CPU oracle forward within the family bf16 tolerance;
  * CPU dispatch seam: host ids keep the eager gather body (no UVA call
    — pinned with a mock on ``_engram_uva.lookup_host_rows``).

R9 ROW SHARD (the SGLang srt/layers/engram.py "all_reduce" lookup
design, mapped onto this surface):

  * ``shard_range`` partition pins: whole per-head subtables when the
    head count divides tp_size, the equal-row split otherwise, the tp1
    identity, and EXACTLY ONE OWNER for every global hash id across
    every geometry (the property the zero-fill + all-reduce lookup is
    bitwise independent of);
  * the memory math: the full model's 4 engram layers (~165M rows x
    100 B/row ~ 61.5 GiB) drop to the table exactly once across the TP8
    node (~7.7 GiB per rank) instead of 8 replicated copies (~492 GiB);
  * the TP2/TP3-equivalent parity: virtual sharded ranks (sliced tables
    + the module-TP bank/replay all-reduce stubs) reproduce the
    full-table tp1 oracle BIT-EXACTLY — both the fp8 pre-quant path and
    the raw-table (non-pre-quant) path, at the ``_lookup`` level and
    through the whole nonlinear forward (norms -> gates -> main);
  * the miss pins: a rank's pre-reduce partial carries the owner's row
    bytes bit for bit for in-window ids and EXACT zero rows for the
    rest (misses never read another rank's rows);
  * the -0 normalization pin: an element whose RAW dequant is -0.0 (the
    one bit an exactly-one-owner zero-fill + sum cannot preserve) is
    canonicalized to +0.0 by the lookup op itself on EVERY path — the
    direct read and each rank's partial alike — so the reassembly
    equals the direct read bit for bit through the zero sign (SGLang's
    CUDA-side contract; its HIP path uses the int32 view instead);
  * the empty-shard windows (tp > rows) contribute zeros through the
    same reassembly;
  * the GPU row-window seam: ``lookup_host_rows`` with row_lo/row_hi is
    bit-equal to the windowed eager gather (in-window ids read the
    owner's rows, boundary and out-of-window ids read exact zeros),
    capture/replay keeps the fixed-address contract under a window, the
    HY4_ENGRAM_UVA_WINDOW guard fires on malformed windows, and TWO CUDA
    shard instances + the bank/replay reassembly match the full-table
    tp1 CUDA forward bit for bit — with only the local slice
    cudaHostRegister-ed;
  * fail-loud guards: HY4_ENGRAM_SHARD_DP (dp>1 splits the n-gram
    windows the identical-hash-id precondition needs) and
    HY4_ENGRAM_SHARD_RANK.
"""

import unittest
from dataclasses import replace
from unittest import mock

import torch

from rtp_llm.models_py.modules.hy4flash import _engram_uva
from rtp_llm.models_py.modules.hy4flash.engram import Hy4EngramLayer, shard_range
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    banked_reducer as _banked_reducer,
    make_engram_args as _mini_args,
    make_engram_weights as _engram_weights,
    replay_reducer as _replay_reducer,
    sum_banked_reducer as _sum_banked_reducer,
)

_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRITON = False
try:
    import triton  # noqa: F401

    _TRITON = True
except ImportError:
    pass

# Family bf16 tolerance (hy4flash paged/oracle convention).
TOL = dict(rtol=1e-2, atol=1e-2)


def _lookup_table():
    return torch.arange(10, dtype=torch.int32)


def _random_table(rows, head_dim, seed=0):
    torch.manual_seed(seed)
    table = torch.randn(rows, head_dim, dtype=torch.float32) * 0.5
    info = torch.finfo(torch.float8_e4m3fn)
    scale = table.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    q = (table / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn)
    return q, scale.squeeze(-1)


def _register(rows, head_dim, device, seed=0):
    q, s = _random_table(rows, head_dim, seed=seed)
    weight_view, weight_finalizer = _engram_uva.register_host_tensor(
        q.view(torch.uint8), device, "|u1"
    )
    scales_view, scales_finalizer = _engram_uva.register_host_tensor(s, device, "<f4")
    return (
        q,
        s,
        weight_view,
        scales_view,
        (weight_finalizer, scales_finalizer),
    )


def _register_window(rows, head_dim, row_lo, row_hi, device, seed=0):
    """Register ONLY the [row_lo, row_hi) slice of a full table — the true
    row-shard form (the layer registers exactly its local rows)."""
    q, s = _random_table(rows, head_dim, seed=seed)
    weight_view, weight_finalizer = _engram_uva.register_host_tensor(
        q[row_lo:row_hi].contiguous().view(torch.uint8), device, "|u1"
    )
    scales_view, scales_finalizer = _engram_uva.register_host_tensor(
        s[row_lo:row_hi].contiguous(), device, "<f4"
    )
    return (
        q,
        s,
        weight_view,
        scales_view,
        (weight_finalizer, scales_finalizer),
    )


def _eager_rows(q, s, ids, head_dim):
    gathered = q[ids.reshape(-1)].float() * s[ids.reshape(-1)].unsqueeze(-1)
    out = gathered.to(torch.bfloat16).view(*ids.shape, head_dim)
    # the lookup-op oracle includes the -0 normalization (the kernel does
    # the same where) — bit-for-bit, zero signs included
    return torch.where(out == 0.0, 0.0, out)


def _eager_window_rows(q, s, ids, head_dim, row_lo, row_hi):
    """Full-table eager gather under the shard window: in-window ids read
    the owner's rows, out-of-window ids read exact zero — the sharded
    oracle the kernel + all-reduce must reproduce (with the -0
    normalization the kernel applies)."""
    flat = ids.reshape(-1)
    owned = (flat >= row_lo) & (flat < row_hi)
    safe = torch.where(owned, flat, torch.zeros_like(flat))
    rows = q[safe].float() * s[safe].unsqueeze(-1)
    rows = rows.to(torch.bfloat16).view(*ids.shape, head_dim)
    rows = rows.masked_fill(~owned.view(*ids.shape, 1), 0.0)
    return torch.where(rows == 0.0, 0.0, rows)


@unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
class LookupHostRowsTest(unittest.TestCase):
    def _device(self):
        return torch.device("cuda:0")

    def test_bit_equal_eager_production_head_dim(self):
        rows, head_dim, tokens, heads = 4096, 96, 33, 16
        dev = self._device()
        q, s, weight_view, scales_view, _ = _register(rows, head_dim, dev)
        torch.manual_seed(1)
        ids = torch.randint(0, rows, (tokens, heads), dtype=torch.int64, device=dev)
        out = _engram_uva.lookup_host_rows(weight_view, scales_view, ids, 4, head_dim)
        self.assertEqual(out.shape, (tokens, heads, head_dim))
        self.assertEqual(out.dtype, torch.bfloat16)
        expected = _eager_rows(q, s, ids.cpu(), head_dim)
        torch.testing.assert_close(
            out.cpu(), expected, rtol=0, atol=0
        )  # single fp32 multiply + RNE cast on both sides

    def test_bit_equal_eager_odd_head_dims(self):
        rows, tokens, heads = 999, 17, 7
        dev = self._device()
        for head_dim in (4, 64):
            q, s, weight_view, scales_view, _ = _register(
                rows, head_dim, dev, seed=head_dim
            )
            torch.manual_seed(head_dim)
            ids = torch.randint(0, rows, (tokens, heads), dtype=torch.int64, device=dev)
            out = _engram_uva.lookup_host_rows(
                weight_view, scales_view, ids, 4, head_dim
            )
            expected = _eager_rows(q, s, ids.cpu(), head_dim)
            torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

    def test_default_window_is_the_explicit_full_window(self):
        """TP1 byte-identity at the kernel seam: the row-window params
        default to the full table, and the DEFAULT call is bit-identical
        to the explicit [0, rows) window call — the int16 views pin it at
        the BIT level (torch.equal alone cannot see the sign of zero) —
        and the kernel's -0 NORMALIZATION canonicalizes a crafted -0.0
        dequant on both calls alike."""
        rows, head_dim, tokens, heads = 512, 96, 9, 16
        dev = self._device()
        q, s, weight_view, scales_view, _ = _register(rows, head_dim, dev)
        # craft a RAW -0.0 dequant: e4m3 -0 x a positive scale (the
        # registered view aliases the same HOST bytes, so the kernel
        # reads the edit)
        q[0, 0] = -0.0
        torch.manual_seed(3)
        ids = torch.randint(0, rows, (tokens, heads), dtype=torch.int64, device=dev)
        ids[0, 0] = 0  # read the crafted row
        raw = (q[0].float() * s[0]).to(torch.bfloat16)
        self.assertEqual(
            raw.view(torch.int16)[0].item(), -32768, "the crafted element is -0.0"
        )
        default = _engram_uva.lookup_host_rows(
            weight_view, scales_view, ids, 4, head_dim
        )
        explicit = _engram_uva.lookup_host_rows(
            weight_view, scales_view, ids, 4, head_dim, row_lo=0, row_hi=rows
        )
        self.assertTrue(torch.equal(default, explicit))
        self.assertTrue(
            torch.equal(default.view(torch.int16), explicit.view(torch.int16))
        )
        # the -0 normalization: the output's crafted element is +0.0
        # (bits 0x0000), never the raw read's -0.0 (0x8000)
        self.assertEqual(default.view(torch.int16)[0, 0, 0].item(), 0)

    def test_invalid_ids_zero_rows(self):
        rows, head_dim, tokens, heads = 64, 96, 6, 4
        dev = self._device()
        _, _, weight_view, scales_view, _ = _register(rows, head_dim, dev)
        ids = torch.full((tokens, heads), -1, dtype=torch.int64, device=dev)
        ids[0, 0] = rows + 12345  # both invalid classes in one batch
        out = _engram_uva.lookup_host_rows(weight_view, scales_view, ids, 4, head_dim)
        self.assertTrue(torch.all(out == 0), "invalid ids must read as zero rows")
        self.assertEqual(out.shape, (tokens, heads, head_dim))

    def test_empty_indices(self):
        rows, head_dim = 64, 96
        dev = self._device()
        _, _, weight_view, scales_view, _ = _register(rows, head_dim, dev)
        ids = torch.zeros((0, 4), dtype=torch.int64, device=dev)
        out = _engram_uva.lookup_host_rows(weight_view, scales_view, ids, 4, head_dim)
        self.assertEqual(tuple(out.shape), (0, 4, head_dim))

    def test_capture_replay_with_refreshed_indices(self):
        """The graph-safety contract: capture against a FIXED indices
        buffer, refresh the buffer, replay — the output must track the
        NEW ids (immutable host table + fixed device addresses)."""
        rows, head_dim, tokens, heads = 2048, 96, 5, 16
        dev = self._device()
        q, s, weight_view, scales_view, _ = _register(rows, head_dim, dev)
        ids_buf = torch.zeros((tokens, heads), dtype=torch.int64, device=dev)
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _engram_uva.lookup_host_rows(
                weight_view, scales_view, ids_buf, num_sms, head_dim
            )
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _engram_uva.lookup_host_rows(
                weight_view, scales_view, ids_buf, num_sms, head_dim
            )

        torch.manual_seed(7)
        for _round in range(3):
            ids_buf.copy_(
                torch.randint(0, rows, (tokens, heads), dtype=torch.int64, device=dev)
            )
            graph.replay()
            torch.cuda.synchronize()
            expected = _eager_rows(q, s, ids_buf.cpu(), head_dim)
            torch.testing.assert_close(
                captured.cpu(),
                expected,
                rtol=0,
                atol=0,
                msg=f"replay round {_round} must track the refreshed ids",
            )

    def test_register_guards(self):
        dev = self._device()
        cuda_tensor = torch.zeros(4, 96, dtype=torch.float32, device=dev)
        with self.assertRaisesRegex(RuntimeError, "HY4_ENGRAM_UVA_HOST_ONLY"):
            _engram_uva.register_host_tensor(cuda_tensor, dev, "|u1")
        non_contiguous = torch.zeros(4, 96, dtype=torch.float32)[:, ::2]
        with self.assertRaisesRegex(RuntimeError, "HY4_ENGRAM_UVA_CONTIGUOUS"):
            _engram_uva.register_host_tensor(non_contiguous, dev, "<f4")


@unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
class LookupHostRowsWindowTest(unittest.TestCase):
    """The R9 row-window seam: GLOBAL ids gathered against a registered
    SLICE — in-window ids read the owner's rows bit-exactly, ids outside
    [row_lo, row_hi) are not read and come out as exact zero rows."""

    def _device(self):
        return torch.device("cuda:0")

    def test_window_parity_bit_equal_eager(self):
        rows, head_dim, tokens, heads = 4096, 96, 33, 16
        row_lo, row_hi = 1000, 3000
        dev = self._device()
        q, s, weight_view, scales_view, _ = _register_window(
            rows, head_dim, row_lo, row_hi, dev
        )
        torch.manual_seed(2)
        ids = torch.randint(0, rows, (tokens, heads), dtype=torch.int64, device=dev)
        # the four boundary classes in one batch: miss below, first owned,
        # last owned, miss above
        ids[0, 0] = row_lo - 1
        ids[0, 1] = row_lo
        ids[0, 2] = row_hi - 1
        ids[0, 3] = row_hi
        out = _engram_uva.lookup_host_rows(
            weight_view, scales_view, ids, 4, head_dim, row_lo=row_lo, row_hi=row_hi
        )
        self.assertEqual(out.shape, (tokens, heads, head_dim))
        expected = _eager_window_rows(q, s, ids.cpu(), head_dim, row_lo, row_hi)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        # the boundary misses read as exact zeros (row_lo-1 and row_hi)
        self.assertTrue(torch.all(out[0, 0].cpu() == 0), "row_lo - 1 is a miss")
        self.assertTrue(torch.all(out[0, 3].cpu() == 0), "row_hi is a miss")

    def test_out_of_window_ids_zero_rows(self):
        """Extends test_invalid_ids_zero_rows: EVERY id outside the window
        (below, above, and far outside the table) is a miss on this rank."""
        rows, head_dim, tokens, heads = 64, 96, 6, 4
        row_lo, row_hi = 16, 40
        dev = self._device()
        _, _, weight_view, scales_view, _ = _register_window(
            rows, head_dim, row_lo, row_hi, dev
        )
        ids = torch.full((tokens, heads), -1, dtype=torch.int64, device=dev)
        ids[1, 0] = row_lo - 1
        ids[2, 0] = row_hi
        ids[3, 0] = rows + 12345
        out = _engram_uva.lookup_host_rows(
            weight_view, scales_view, ids, 4, head_dim, row_lo=row_lo, row_hi=row_hi
        )
        self.assertTrue(torch.all(out == 0), "out-of-window ids read as zeros")
        self.assertEqual(out.shape, (tokens, heads, head_dim))

    def test_capture_replay_with_refreshed_indices_under_window(self):
        """The fixed-address graph contract UNDER the row window: the
        captured lookup must track refreshed ids that CROSS the window
        (owned rows come back, misses stay zero — the shard's host bytes
        are immutable and its device addresses fixed)."""
        rows, head_dim, tokens, heads = 2048, 96, 5, 16
        row_lo, row_hi = 512, 1536
        dev = self._device()
        q, s, weight_view, scales_view, _ = _register_window(
            rows, head_dim, row_lo, row_hi, dev
        )
        ids_buf = torch.zeros((tokens, heads), dtype=torch.int64, device=dev)
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _engram_uva.lookup_host_rows(
                weight_view,
                scales_view,
                ids_buf,
                num_sms,
                head_dim,
                row_lo=row_lo,
                row_hi=row_hi,
            )
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _engram_uva.lookup_host_rows(
                weight_view,
                scales_view,
                ids_buf,
                num_sms,
                head_dim,
                row_lo=row_lo,
                row_hi=row_hi,
            )

        torch.manual_seed(9)
        for _round in range(3):
            ids_buf.copy_(
                torch.randint(0, rows, (tokens, heads), dtype=torch.int64, device=dev)
            )
            ids_buf[0, 0] = row_lo - 1  # a guaranteed miss below the window
            ids_buf[0, 1] = row_hi  # a guaranteed miss above the window
            graph.replay()
            torch.cuda.synchronize()
            expected = _eager_window_rows(q, s, ids_buf.cpu(), head_dim, row_lo, row_hi)
            torch.testing.assert_close(
                captured.cpu(),
                expected,
                rtol=0,
                atol=0,
                msg=f"replay round {_round} must track the refreshed ids",
            )

    def test_window_guard(self):
        dev = self._device()
        _, _, weight_view, scales_view, _ = _register(64, 96, dev)
        ids = torch.zeros((2, 2), dtype=torch.int64, device=dev)
        # a window wider than the registered table
        with self.assertRaisesRegex(RuntimeError, "HY4_ENGRAM_UVA_WINDOW"):
            _engram_uva.lookup_host_rows(
                weight_view, scales_view, ids, 4, 96, row_lo=0, row_hi=65
            )
        # an inverted window
        with self.assertRaisesRegex(RuntimeError, "HY4_ENGRAM_UVA_WINDOW"):
            _engram_uva.lookup_host_rows(
                weight_view, scales_view, ids, 4, 96, row_lo=40, row_hi=10
            )


class RegisterHostTensorCpuTest(unittest.TestCase):
    """CPU-only guard checks (no CUDA context needed)."""

    def test_view_interface_shape_and_typestr(self):
        view = _engram_uva._UvaArrayInterface(
            torch.zeros(4, 96, dtype=torch.float32), 0x1000, "<f4", 4
        )
        interface = view.__cuda_array_interface__
        self.assertEqual(interface["shape"], (4, 96))
        self.assertEqual(interface["typestr"], "<f4")
        # protocol: strides in BYTES (384 = 96 * 4), not elements
        self.assertEqual(interface["strides"], (384, 4))
        self.assertEqual(interface["data"], (0x1000, False))
        self.assertEqual(interface["version"], 3)


# ---------------------------------------------------------------------------
# R9 row shard: the partition, the memory math, the equivalence
# ---------------------------------------------------------------------------


class ShardRangeTest(unittest.TestCase):
    """The SGLang ``shard_range`` port: the partition of the GLOBAL
    hash-id space by id (never by rehashing)."""

    BOUNDS = [0, 3, 8, 15, 26]  # primes [3, 5, 7, 11], sum 26

    def test_tp1_identity(self):
        self.assertEqual(shard_range(26, self.BOUNDS, 0, 1), (0, 26))

    def test_whole_subtables_when_heads_divide_tp(self):
        # tp2: each rank owns 2 WHOLE per-head subtables (heads 0,1 / 2,3)
        self.assertEqual(shard_range(26, self.BOUNDS, 0, 2), (0, 8))
        self.assertEqual(shard_range(26, self.BOUNDS, 1, 2), (8, 26))
        # tp4: one whole subtable per rank
        self.assertEqual(shard_range(26, self.BOUNDS, 0, 4), (0, 3))
        self.assertEqual(shard_range(26, self.BOUNDS, 3, 4), (15, 26))

    def test_equal_row_split_when_heads_do_not_divide_tp(self):
        # tp3: 26*r//3 windows; head 3 (ids [15, 26)) splits mid-head
        # across ranks 1 and 2 — legal, ownership is by ID
        self.assertEqual(shard_range(26, self.BOUNDS, 0, 3), (0, 8))
        self.assertEqual(shard_range(26, self.BOUNDS, 1, 3), (8, 17))
        self.assertEqual(shard_range(26, self.BOUNDS, 2, 3), (17, 26))

    def test_exactly_one_owner_for_every_id(self):
        """The core partition property: windows chain from 0 to the row
        count (cover [0, R) disjointly) for every geometry — including
        mid-head splits (unequal primes) and EMPTY windows (tp > rows)."""
        for primes in ([3, 5, 7, 11], [2, 3], [1, 1], [5], [7, 7, 7, 7, 7]):
            bounds = [0]
            for prime in primes:
                bounds.append(bounds[-1] + prime)
            total = bounds[-1]
            for tp in (1, 2, 3, 4, 5, 7, 8, 27):
                windows = [shard_range(total, bounds, rank, tp) for rank in range(tp)]
                self.assertEqual(windows[0][0], 0)
                self.assertEqual(windows[-1][1], total)
                for rank in range(tp - 1):
                    self.assertEqual(
                        windows[rank][1],
                        windows[rank + 1][0],
                        f"primes {primes} tp {tp}: rank {rank} window gap",
                    )
                for rank in range(tp):
                    self.assertLessEqual(windows[rank][0], windows[rank][1])

    def test_bounds_mismatch_fails_loud(self):
        with self.assertRaisesRegex(ValueError, "HY4_ENGRAM_SHARD_BOUNDS"):
            shard_range(26, [0, 3, 8, 15, 25], 0, 2)


class ShardMemoryMathTest(unittest.TestCase):
    """The R9 memory math, pinned as arithmetic (row count / head_dim /
    layer count are the staged checkpoint's documented figures: ~165M
    rows over the 16 hash heads, head_dim 96, 4 engram layers)."""

    ROWS = 165_000_000  # sum of the 16 per-head primes
    HEAD_DIM = 96
    LAYERS = 4
    BYTES_PER_ROW = HEAD_DIM + 4  # e4m3 payload + fp32 per-row scale

    def _bounds(self):
        # 16 equal columns standing in for the 16 primes (the exact primes
        # do not matter for the byte math; 16 % 8 == 0 keeps the
        # subtable-aligned branch the production TP8 takes)
        column = self.ROWS // 16
        return [rank * column for rank in range(16)] + [self.ROWS]

    def test_full_model_footprint(self):
        per_layer = self.ROWS * self.BYTES_PER_ROW
        # ~15.4 GiB per layer; ~61.5 GiB for the 4 engram layers — the
        # per-rank host load BEFORE the shard at every TP (each rank
        # registered its OWN full copy: ~492 GiB node host RAM at TP8)
        self.assertAlmostEqual(per_layer / 2**30, 15.4, delta=0.1)
        total = per_layer * self.LAYERS
        self.assertAlmostEqual(total / 2**30, 61.5, delta=0.4)
        self.assertAlmostEqual(8 * total / 2**30, 492.0, delta=2.0)

    def test_tp8_shard_is_the_table_exactly_once(self):
        windows = [shard_range(self.ROWS, self._bounds(), rank, 8) for rank in range(8)]
        local_rows = [hi - lo for lo, hi in windows]
        # the partition keeps every row exactly once across the node
        self.assertEqual(sum(local_rows), self.ROWS)
        # each rank pins ~1/8 of the bytes for ALL 4 engram layers:
        # ~7.7 GiB per rank (the cudaHostRegister pin drops the per-rank
        # 61.5 -> 7.7 GiB; the node total is the table exactly once, not
        # 8 replicated copies ~ 492 GiB)
        for rows in local_rows:
            self.assertAlmostEqual(
                rows * self.BYTES_PER_ROW * self.LAYERS / 2**30, 7.7, delta=0.1
            )
        self.assertAlmostEqual(
            sum(local_rows) * self.BYTES_PER_ROW * self.LAYERS / 2**30,
            self.ROWS * self.BYTES_PER_ROW * self.LAYERS / 2**30,
        )
        # and the host-read volume per forward drops ~8x: misses are
        # masked BEFORE the load, so a rank reads only its own rows
        self.assertEqual(sum(local_rows), self.ROWS)


class EngramShardConstructionTest(unittest.TestCase):
    """The constructor seam: full table in (loader contract), local slice
    + window out; the fail-loud guards."""

    PRIMES = [3, 5, 7, 11]

    def _table(self, seed=4):
        torch.manual_seed(seed)
        # positive-only values: nothing rounds to -0 through the e4m3
        # quantization, so the shard equivalence tests below stay clear
        # of the zero-sign path (the -0 normalization has its own
        # dedicated test below)
        return (torch.rand(sum(self.PRIMES), 4) + 0.5).to(torch.bfloat16)

    def _layer(self, args, table=None):
        return Hy4EngramLayer(
            args,
            1,
            _engram_weights(args),
            self._table() if table is None else table,
            _lookup_table(),
        )

    def test_tp2_slices_table_and_drops_full_storage(self):
        args = _mini_args()
        layer1 = self._layer(replace(args, tp_size=2, tp_rank=1))
        self.assertEqual((layer1.row_start, layer1.row_end), (8, 26))
        self.assertEqual(layer1.rows_local, 18)
        self.assertEqual(tuple(layer1.table_q.shape), (18, 4))
        self.assertEqual(tuple(layer1.table_s.shape), (18,))
        # the full-table storage is GONE (the .clone() slice — a plain
        # .contiguous() would return the view and pin it) — the memory
        # point of the shard
        self.assertEqual(layer1.table_q.untyped_storage().nbytes(), 18 * 4)
        layer0 = self._layer(replace(args, tp_size=2, tp_rank=0))
        self.assertEqual((layer0.row_start, layer0.row_end), (0, 8))
        self.assertEqual(layer0.table_q.untyped_storage().nbytes(), 8 * 4)
        # the non-fp8 (per-read round-trip) path keeps a LOCAL slice too
        layer_bf16 = self._layer(
            replace(args, tp_size=2, tp_rank=1, engram_fp8_embedding=False)
        )
        self.assertEqual(tuple(layer_bf16.table.shape), (18, 4))
        self.assertEqual(layer_bf16.table.untyped_storage().nbytes(), 18 * 4 * 2)

    def test_tp1_identity_keeps_the_callers_tensor(self):
        args = _mini_args(engram_fp8_embedding=False)
        table = self._table()
        layer = self._layer(args, table)
        self.assertEqual((layer.row_start, layer.row_end), (0, 26))
        self.assertEqual(layer.rows_local, 26)
        # no copy at tp1: the non-fp8 path keeps the caller's table itself
        # (the identity slice is a view of the same storage)
        self.assertIs(layer.table, table)
        self.assertEqual(layer.table.data_ptr(), table.data_ptr())

    def test_tp1_forward_never_touches_the_collective(self):
        """TP1 has ZERO new ops: the all-reduce is gated on tp_size > 1,
        so the ``tp_all_reduce`` duck-hook is dead code at tp1 — a RAISING
        hook must never be consulted, and the output is bit-identical to
        a hook-free twin."""
        args = _mini_args()
        torch.manual_seed(5)
        streams = torch.randn(1, 3, args.hc_mult, args.dim) * 0.5
        ngram = torch.tensor([[[1, 3, 4], [2, 5, 6], [9, 9, 0]]], dtype=torch.int64)
        mask = torch.tensor([[True, True, False]])
        plain = self._layer(args)
        hooked = self._layer(args)

        def _boom(tensor):
            raise AssertionError(
                "HY4_ENGRAM_TP1_REDUCE: tp1 must not call the collective"
            )

        hooked.tp_all_reduce = _boom
        out_plain = plain(streams, ngram, mask)
        out_hooked = hooked(streams, ngram, mask)
        self.assertTrue(torch.equal(out_plain, out_hooked))
        self.assertTrue(
            torch.equal(out_plain.view(torch.int16), out_hooked.view(torch.int16))
        )

    def test_sharded_prequant_rows_bit_identical(self):
        """The slice's e4m3+fp32-scale bytes equal the full-table
        pre-quant's rows [row_start, row_end) bit for bit — per-row
        quantization makes slicing invisible to the read."""
        args = _mini_args()
        table = self._table()
        full = self._layer(args, table.clone())
        rank1 = self._layer(replace(args, tp_size=2, tp_rank=1), table.clone())
        rank0 = self._layer(replace(args, tp_size=2, tp_rank=0), table.clone())
        self.assertTrue(torch.equal(rank1.table_q, full.table_q[8:26]))
        self.assertTrue(torch.equal(rank1.table_s, full.table_s[8:26]))
        self.assertTrue(torch.equal(rank0.table_q, full.table_q[:8]))
        self.assertTrue(torch.equal(rank0.table_s, full.table_s[:8]))

    def test_hash_inputs_identical_across_ranks(self):
        """The identical-hash-id precondition: the multipliers depend only
        on the seed / layer / FULL lookup table, so every rank draws the
        same ones (the lookup map is replicated, only the table rows
        shard)."""
        args = _mini_args()
        table = self._table()
        full = self._layer(args, table.clone())
        rank1 = self._layer(replace(args, tp_size=2, tp_rank=1), table.clone())
        self.assertTrue(torch.equal(full.multipliers, rank1.multipliers))
        self.assertTrue(torch.equal(full.offsets, rank1.offsets))
        self.assertTrue(torch.equal(full.head_vocab_sizes, rank1.head_vocab_sizes))

    def test_dp_gt1_refused(self):
        args = _mini_args()
        with self.assertRaisesRegex(ValueError, "HY4_ENGRAM_SHARD_DP"):
            self._layer(replace(args, tp_size=2, dp_size=2))

    def test_rank_out_of_range_refused(self):
        args = _mini_args()
        with self.assertRaisesRegex(ValueError, "HY4_ENGRAM_SHARD_RANK"):
            self._layer(replace(args, tp_size=2, tp_rank=2))


class EngramRowShardEquivalenceTest(unittest.TestCase):
    """R9: the sharded lookup + all-reduce reassembly == the full-table
    lookup, BIT-EXACT. Single process, pure torch (CPU worker pool): each
    "rank" is a layer instance built from the SAME full table (the
    constructor slices), the SUM semantics of the NCCL all-reduce is
    replayed through the ``tp_all_reduce`` hooks (the
    hy4flash_module_tp_test convention: high ranks bank their partials,
    rank 0 replay-sums), and rank 0's forward/output must equal the
    full-table tp1 oracle."""

    PRIMES = [3, 5, 7, 11]

    def _table(self, seed=4):
        torch.manual_seed(seed)
        return (torch.rand(sum(self.PRIMES), 4) + 0.5).to(torch.bfloat16)

    def _oracle(self, args, table, streams, ngram, mask):
        layer = Hy4EngramLayer(
            args, 1, _engram_weights(args), table.clone(), _lookup_table()
        )
        return layer(streams, ngram, mask)

    def _sharded_forward(self, args, table, streams, ngram, mask, tp):
        """Run the virtual ranks high-to-low; rank 0's reducer sums every
        banked peer partial, so rank 0's forward sees the true reduced
        embeddings BEFORE its norms/gates — exactly what a real TP run
        computes on every rank."""
        outputs = {}
        bank = []
        for rank in range(tp - 1, -1, -1):
            layer = Hy4EngramLayer(
                replace(args, tp_size=tp, tp_rank=rank),
                1,
                _engram_weights(args),
                table.clone(),
                _lookup_table(),
            )
            layer.tp_all_reduce = (
                _banked_reducer(bank)
                if rank > 0
                else (_replay_reducer(bank) if tp == 2 else _sum_banked_reducer(bank))
            )
            outputs[rank] = layer(streams, ngram, mask)
        self.assertEqual(len(bank), 0)  # every banked partial was consumed
        return outputs

    @staticmethod
    def _case_inputs(args):
        torch.manual_seed(5)
        streams = torch.randn(1, 3, args.hc_mult, args.dim) * 0.5
        ngram = torch.tensor([[[1, 3, 4], [2, 5, 6], [9, 9, 0]]], dtype=torch.int64)
        mask = torch.tensor([[True, True, False]])
        return streams, ngram, mask

    def test_tp2_sharded_forward_equals_tp1_bitexact(self):
        """Whole-subtable split (heads 0,1 on rank 0; heads 2,3 on rank 1)
        on the fp8 pre-quant path: rank 0's output == the tp1 oracle, bit
        for bit, and the engram-mask gate (masked positions zero) holds
        on the sharded path too."""
        args = _mini_args()
        table = self._table()
        streams, ngram, mask = self._case_inputs(args)
        ref = self._oracle(args, table, streams, ngram, mask)
        outputs = self._sharded_forward(args, table, streams, ngram, mask, tp=2)
        torch.testing.assert_close(outputs[0], ref, rtol=0, atol=0)
        self.assertTrue(torch.equal(outputs[0], ref))
        # gate pin: the masked position contributes zero on every stream
        self.assertTrue(torch.all(outputs[0][:, 2, :, :] == 0))
        self.assertTrue(torch.all(ref[:, 2, :, :] == 0))

    def test_tp3_equal_row_split_equals_tp1_bitexact(self):
        """The equal-row split (26*r//3): head 3's ids land on ranks 1 AND
        2 — a MID-HEAD split — and the reassembly is still bit-exact."""
        args = _mini_args()
        table = self._table()
        streams, ngram, mask = self._case_inputs(args)
        ref = self._oracle(args, table, streams, ngram, mask)
        outputs = self._sharded_forward(args, table, streams, ngram, mask, tp=3)
        torch.testing.assert_close(outputs[0], ref, rtol=0, atol=0)
        self.assertTrue(torch.equal(outputs[0], ref))

    def test_tp2_per_read_round_trip_path_equals_tp1_bitexact(self):
        """The non-pre-quant path (engram_fp8_embedding=False — the layer
        keeps the raw bf16 table and reads it directly): the local slice
        gather + miss fill + -0 normalization + reduce is bit-exact
        against the full-table read oracle."""
        args = _mini_args(engram_fp8_embedding=False)
        table = self._table()
        streams, ngram, mask = self._case_inputs(args)
        ref = self._oracle(args, table, streams, ngram, mask)
        outputs = self._sharded_forward(args, table, streams, ngram, mask, tp=2)
        torch.testing.assert_close(outputs[0], ref, rtol=0, atol=0)
        self.assertTrue(torch.equal(outputs[0], ref))

    def test_tp2_lookup_partial_and_reassembly_bitexact(self):
        """The lookup-level pin, over EVERY global id: a rank's pre-reduce
        partial carries the full-table row bytes bit for bit for its
        owned ids (the miss pin: every other id reads EXACT zero rows on
        that rank — misses never touch another rank's rows), and the
        two-partial sum equals the full-table gather bit for bit."""
        args = _mini_args()
        table = self._table()
        full = Hy4EngramLayer(
            args, 1, _engram_weights(args), table.clone(), _lookup_table()
        )
        # hash ids in the production layout [B, S, heads] covering every
        # local id of every head (padded to a rectangle with repeats of
        # id 0 — harmless duplicates)
        width = max(self.PRIMES)
        grid = torch.arange(width, dtype=torch.int64).view(1, width, 1)
        limits = torch.tensor(self.PRIMES, dtype=torch.int64).view(1, 1, 4)
        hash_ids = torch.where(
            grid < limits, grid, torch.zeros_like(grid)
        )  # [1, 11, 4]
        offsets = torch.tensor([0, 3, 8, 15], dtype=torch.int64).view(1, 1, 4)
        globals_flat = (hash_ids + offsets).reshape(-1)

        ref_rows = full._lookup(hash_ids).reshape(-1, 4)
        partials = {}
        for rank, (lo, hi) in enumerate([(0, 8), (8, 26)]):
            layer = Hy4EngramLayer(
                replace(args, tp_size=2, tp_rank=rank),
                1,
                _engram_weights(args),
                table.clone(),
                _lookup_table(),
            )
            bank = []
            layer.tp_all_reduce = _banked_reducer(bank)
            partials[rank] = layer._lookup(hash_ids).reshape(-1, 4)
            owned = (globals_flat >= lo) & (globals_flat < hi)
            # owned ids: the owner's row bytes, bit for bit
            self.assertTrue(
                torch.equal(partials[rank][owned], ref_rows[owned]),
                f"rank {rank} owned rows must equal the full-table rows",
            )
            # miss pin: every other id contributes an EXACT zero row
            self.assertTrue(
                torch.all(partials[rank][~owned] == 0),
                f"rank {rank} miss rows must read as exact zeros",
            )
        # the reassembly (the NCCL SUM replay): exactly one owner per id,
        # so every element is row + 0.0 — bit-identical to the full read
        # (the int16 view pins it at the BIT level: zero signs included,
        # courtesy of the lookup's -0 normalization)
        reassembled = partials[0] + partials[1]
        self.assertTrue(torch.equal(reassembled, ref_rows))
        self.assertTrue(
            torch.equal(reassembled.view(torch.int16), ref_rows.view(torch.int16))
        )

    def test_negative_zero_normalized_on_every_path(self):
        """The -0 normalization pin (design point 3): an element whose RAW
        dequant is -0.0 — the one bit an exactly-one-owner sum cannot
        preserve ((-0.0) + (+0.0) = +0.0 in round-to-nearest) — is
        canonicalized to +0.0 by the lookup op ITSELF (where(out == 0.0,
        0.0, out); SGLang's CUDA-side contract), on the direct read AND
        on every rank's partial. Zero-fill + sum then equals the direct
        read BIT for bit — no bitwise exception is left to document."""
        args = _mini_args()
        table = self._table()
        # row 10 lives in rank 1's window at tp2 ([8, 26)); give it an
        # element far below the e4m3 subnormal threshold (scaled by the
        # row amax) so the pre-quant stores -0 and the raw dequant reads
        # -0.0
        table[10, 3] = -1e-30
        full = Hy4EngramLayer(
            args, 1, _engram_weights(args), table.clone(), _lookup_table()
        )
        # pin the HAZARD first: the STORED bytes dequantize to bf16 -0.0
        # (without the normalization this is what the direct read, and
        # the owner's partial, would carry)
        raw = (full.table_q[10].float() * full.table_s[10]).to(torch.bfloat16)
        self.assertEqual(
            raw.view(torch.int16)[3].item(),
            -32768,
            "the crafted element must RAW-dequantize to bf16 -0.0",
        )
        # head 2 (offset 8, prime 7): local id 2 -> GLOBAL row 10
        hash_ids = torch.tensor([[[2, 2, 2, 2]]], dtype=torch.int64)
        ref = full._lookup(hash_ids)
        # the lookup canonicalized the sign of zero on the DIRECT read
        self.assertEqual(
            ref.view(torch.int16)[0, 0, 2, 3].item(),
            0,
            "the lookup must normalize -0.0 to +0.0",
        )
        partials = {}
        bank = []
        for rank in (1, 0):
            layer = Hy4EngramLayer(
                replace(args, tp_size=2, tp_rank=rank),
                1,
                _engram_weights(args),
                table.clone(),
                _lookup_table(),
            )
            layer.tp_all_reduce = (
                _banked_reducer(bank) if rank == 1 else _replay_reducer(bank)
            )
            partials[rank] = layer._lookup(hash_ids)
        got = partials[0]
        # the value comparison surfaces pass (zero compares equal
        # regardless of sign)...
        self.assertTrue(torch.equal(got, ref))
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        # ...and so does the BIT-level pin: pre-normalization the sum
        # would read +0.0 where the direct read carried -0.0 (bits
        # 0x0000 vs 0x8000) — the normalization closed exactly that gap
        self.assertTrue(torch.equal(got.view(torch.int16), ref.view(torch.int16)))
        # the full forward stays bit-equal as well (and squaring /
        # sigmoid(+-0) / the residual add would erase the sign anyway)
        streams, ngram, mask = self._case_inputs(args)
        ref_out = self._oracle(args, table, streams, ngram, mask)
        outputs = self._sharded_forward(args, table, streams, ngram, mask, tp=2)
        self.assertTrue(torch.equal(outputs[0], ref_out))
        self.assertTrue(
            torch.equal(outputs[0].view(torch.int16), ref_out.view(torch.int16))
        )

    def test_empty_shard_windows_contribute_zero(self):
        """tp > rows: some ranks own NOTHING (2*r//4 windows on a 2-row
        table leave ranks 0 and 2 empty) — the zero fill IS their
        contribution and the all-reduce reassembles the full rows."""
        args = _mini_args(
            engram_n_head_per_ngram=1,
            engram_n_embed_per_ngram=4,
            engram_head_vocab_sizes={2: [[1, 1]]},
        )
        torch.manual_seed(4)
        table = (torch.rand(2, 4) + 0.5).to(torch.bfloat16)
        streams, ngram, mask = self._case_inputs(args)
        ref = self._oracle(args, table, streams, ngram, mask)
        outputs = {}
        bank = []
        for rank in (3, 2, 1, 0):
            layer = Hy4EngramLayer(
                replace(args, tp_size=4, tp_rank=rank),
                1,
                _engram_weights(args),
                table.clone(),
                _lookup_table(),
            )
            if rank in (0, 2):
                self.assertEqual(layer.rows_local, 0)  # the empty windows
            layer.tp_all_reduce = (
                _banked_reducer(bank) if rank > 0 else _sum_banked_reducer(bank)
            )
            outputs[rank] = layer(streams, ngram, mask)
        self.assertEqual(len(bank), 0)
        torch.testing.assert_close(outputs[0], ref, rtol=0, atol=0)
        self.assertTrue(torch.equal(outputs[0], ref))


@unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
class EngramLayerUvaIntegrationTest(unittest.TestCase):
    """Mini-args fp8 layer: the CUDA forward runs the UVA path end-to-end
    (hash -> lookup -> norms -> gates) and matches the CPU oracle."""

    def test_cuda_forward_matches_cpu_oracle(self):
        from rtp_llm.models_py.modules.hy4flash.engram import hash_ngrams

        args = _mini_args()
        primes = [3, 5, 7, 11]
        head_dim = 4
        torch.manual_seed(4)
        table = (torch.randn(sum(primes), head_dim) * 0.5).to(torch.bfloat16)
        lookup = torch.arange(10, dtype=torch.int32)

        cpu_layer = Hy4EngramLayer(
            args, 1, _engram_weights(args, "cpu"), table.clone(), lookup
        )
        gpu_layer = Hy4EngramLayer(
            args, 1, _engram_weights(args, "cuda:0"), table.clone(), lookup
        )
        dev = torch.device("cuda:0")
        B, S, N, C = 1, 3, args.hc_mult, args.dim
        streams_cpu = torch.randn(B, S, N, C) * 0.5
        ngram = torch.tensor([[[1, 3, 4], [2, 5, 6], [9, 9, 0]]], dtype=torch.int64)
        mask = torch.tensor([[True, True, False]])
        out_cpu = cpu_layer(streams_cpu, ngram, mask)

        streams_gpu = streams_cpu.to(dev)
        mask_gpu = mask.to(dev)
        ngram_gpu = ngram.to(dev)
        out_gpu = gpu_layer(streams_gpu, ngram_gpu, mask_gpu)
        torch.testing.assert_close(out_gpu.cpu(), out_cpu, **TOL)
        # the UVA path actually engaged (state built, host table intact)
        self.assertIsNotNone(gpu_layer._cuda_state)
        self.assertIsNone(gpu_layer.table, "pre-quant frees the bf16 table")
        self.assertIsNotNone(gpu_layer.table_q)
        # hash ids are identical device/host (int64 math)
        ht = gpu_layer._hash_tensors(dev)
        ids_gpu = hash_ngrams(
            ngram_gpu,
            ht.lookup,
            ht.multipliers,
            ht.head_vocab_sizes,
            args.engram_max_ngram,
            args.engram_n_head_per_ngram,
            ht.pad_compressed,
        )
        ids_cpu = hash_ngrams(
            ngram,
            lookup,
            cpu_layer.multipliers,
            cpu_layer.head_vocab_sizes,
            args.engram_max_ngram,
            args.engram_n_head_per_ngram,
            cpu_layer.pad_compressed,
        )
        torch.testing.assert_close(ids_gpu.cpu(), ids_cpu, rtol=0, atol=0)

    def test_late_init_guard_under_capture(self):
        args = _mini_args()
        primes = [3, 5, 7, 11]
        table = (torch.randn(sum(primes), 4) * 0.5).to(torch.bfloat16)
        lookup = torch.arange(10, dtype=torch.int32)
        layer = Hy4EngramLayer(args, 1, _engram_weights(args, "cpu"), table, lookup)
        # heads = (max_ngram - 1) * n_head_per_ngram = 4 on the mini args
        ids = torch.zeros(1, 2, 4, dtype=torch.int64, device="cuda:0")
        with mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            with self.assertRaisesRegex(RuntimeError, "HY4_ENGRAM_UVA_LATE_INIT"):
                layer._lookup(ids, out_device=torch.device("cuda:0"))

    def test_cpu_ids_keep_eager_body(self):
        """Host ids must NOT engage the UVA path (the CPU oracle
        contract): the mock would fail the test if called."""
        args = _mini_args()
        primes = [3, 5, 7, 11]
        # production-like bf16 source table: the eager dequant casts back
        # to the table's dtype, and the UVA kernel's output is bf16 — the
        # two paths must agree on dtype
        table = (torch.randn(sum(primes), 4) * 0.5).to(torch.bfloat16)
        lookup = torch.arange(10, dtype=torch.int32)
        layer = Hy4EngramLayer(args, 1, _engram_weights(args, "cpu"), table, lookup)
        # heads = (max_ngram - 1) * n_head_per_ngram = 4 on the mini args
        ids = torch.zeros(1, 2, 4, dtype=torch.int64)
        # _lookup imports the module lazily, so patch its attribute
        with mock.patch(
            "rtp_llm.models_py.modules.hy4flash._engram_uva.lookup_host_rows",
            side_effect=AssertionError("must not run"),
        ):
            out = layer._lookup(ids)
        self.assertEqual(out.shape, (1, 2, 4, 4))
        self.assertEqual(out.dtype, torch.bfloat16)


@unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
class EngramLayerShardedUvaTest(unittest.TestCase):
    """R9 end-to-end on the UVA path: two CUDA shard instances (each
    cudaHostRegister-s ONLY its slice) + the bank/replay all-reduce
    reproduce the full-table tp1 CUDA forward bit for bit."""

    def test_tp2_uva_forward_matches_tp1(self):
        from rtp_llm.models_py.modules.hy4flash.engram import hash_ngrams

        args = _mini_args()
        primes = [3, 5, 7, 11]
        head_dim = 4
        torch.manual_seed(4)
        table = (torch.rand(sum(primes), head_dim) + 0.5).to(torch.bfloat16)
        lookup = torch.arange(10, dtype=torch.int32)
        dev = torch.device("cuda:0")

        ref_layer = Hy4EngramLayer(
            args, 1, _engram_weights(args, dev), table.clone(), lookup
        )
        B, S, N, C = 1, 3, args.hc_mult, args.dim
        torch.manual_seed(5)
        streams = torch.randn(B, S, N, C, device=dev) * 0.5
        ngram = torch.tensor(
            [[[1, 3, 4], [2, 5, 6], [9, 9, 0]]], dtype=torch.int64, device=dev
        )
        mask = torch.tensor([[True, True, False]], device=dev)
        ref = ref_layer(streams, ngram, mask)

        bank = []
        layers = {}
        outputs = {}
        for rank in (1, 0):
            layer = Hy4EngramLayer(
                replace(args, tp_size=2, tp_rank=rank),
                1,
                _engram_weights(args, dev),
                table.clone(),
                lookup,
            )
            layer.tp_all_reduce = (
                _banked_reducer(bank) if rank == 1 else _replay_reducer(bank)
            )
            layers[rank] = layer
            outputs[rank] = layer(streams, ngram, mask)
        self.assertEqual(len(bank), 0)
        torch.testing.assert_close(outputs[0].cpu(), ref.cpu(), rtol=0, atol=0)
        self.assertTrue(torch.equal(outputs[0].cpu(), ref.cpu()))

        # the shard actually engaged: each rank pinned ONLY its slice
        for rank, (lo, hi) in enumerate([(0, 8), (8, 26)]):
            self.assertEqual((layers[rank].row_start, layers[rank].row_end), (lo, hi))
            state = layers[rank]._cuda_state
            self.assertIsNotNone(state)
            self.assertEqual(int(state.weight.shape[0]), hi - lo)
            self.assertEqual(tuple(layers[rank].table_q.shape), (hi - lo, head_dim))

        # the identical-hash-id precondition on the device path: both
        # ranks computed the same ids from the same replicated inputs
        ids = {}
        for rank in (1, 0):
            ht = layers[rank]._hash_tensors(dev)
            ids[rank] = hash_ngrams(
                ngram,
                ht.lookup,
                ht.multipliers,
                ht.head_vocab_sizes,
                args.engram_max_ngram,
                args.engram_n_head_per_ngram,
                ht.pad_compressed,
            )
        torch.testing.assert_close(ids[0], ids[1], rtol=0, atol=0)
        # gate pin: the masked position contributes zero on every stream
        self.assertTrue(torch.all(outputs[0][:, 2, :, :].cpu() == 0))

    def test_empty_shard_uva_state_needs_no_registration(self):
        """An EMPTY window (tp > rows) on the CUDA path: the state builds
        without any cudaHostRegister (0 bytes is not registrable), and the
        forward runs on the zero-fill contribution the all-reduce
        reassembles — the GPU-side twin of the CPU empty-shard test."""
        args = _mini_args(
            engram_n_head_per_ngram=1,
            engram_n_embed_per_ngram=4,
            engram_head_vocab_sizes={2: [[1, 1]]},
        )
        torch.manual_seed(4)
        table = (torch.rand(2, 4) + 0.5).to(torch.bfloat16)
        dev = torch.device("cuda:0")
        layer = Hy4EngramLayer(
            replace(args, tp_size=4, tp_rank=0),  # 2*0//4: the empty window
            1,
            _engram_weights(args, dev),
            table.clone(),
            _lookup_table(),
        )
        self.assertEqual(layer.rows_local, 0)
        layer.tp_all_reduce = lambda t: t  # this rank's zero contribution
        streams = torch.randn(1, 2, args.hc_mult, args.dim, device=dev) * 0.5
        ngram = torch.tensor([[[1, 3, 4], [2, 5, 6]]], dtype=torch.int64, device=dev)
        mask = torch.ones(1, 2, dtype=torch.bool, device=dev)
        out = layer(streams, ngram, mask)
        self.assertTrue(torch.isfinite(out.float().cpu()).all())
        state = layer._cuda_state
        self.assertIsNotNone(state)
        self.assertIsNone(state.weight, "nothing to register for an empty shard")
        self.assertIsNone(state.scales)

    def test_fused_tp1_production_geometry_graph_replay(self):
        """Verify fused hash+UVA+headnorm + fused gate+out on production
        geometry (n_head=16, head_dim=96, N=4, C=3072, bf16): parity vs CPU
        oracle, zero at::native kernels, and CUDA Graph capture/replay with
        refreshed tokens & masks."""
        primes = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179]
        args = _mini_args(
            dim=3072,
            hc_mult=4,
            engram_max_ngram=3,
            engram_n_head_per_ngram=8,
            engram_n_embed_per_ngram=768,
            engram_head_vocab_sizes={2: [primes[:8], primes[8:]]},
            engram_pad_id=2,
            engram_lookup_table_size=256,
        )
        head_dim = 96
        torch.manual_seed(11)
        table = (torch.randn(sum(primes), head_dim) * 0.5).to(torch.bfloat16)
        lookup = torch.arange(256, dtype=torch.int32)
        dev = torch.device("cuda:0")

        w_cpu = {
            k: ([t.to(torch.bfloat16) for t in v] if type(v) is list else v.to(torch.bfloat16))
            for k, v in _engram_weights(args, "cpu").items()
        }
        w_gpu = {
            k: ([t.to(dev) for t in v] if type(v) is list else v.to(dev))
            for k, v in w_cpu.items()
        }
        cpu_layer = Hy4EngramLayer(args, 1, w_cpu, table.clone(), lookup)
        gpu_layer = Hy4EngramLayer(args, 1, w_gpu, table.clone(), lookup)

        B, S, N, C = 1, 6, 4, 3072
        streams_cpu = (torch.randn(B, S, N, C) * 0.5).to(torch.bfloat16)
        ngram_cpu = torch.randint(0, 260, (B, S, 3), dtype=torch.int64)
        mask_cpu = torch.tensor([[True, False, True, True, False, True]])

        with torch.inference_mode():
            ref = cpu_layer(streams_cpu, ngram_cpu, mask_cpu)
            streams_g = streams_cpu.to(dev)
            ngram_g = ngram_cpu.to(dev)
            mask_g = mask_cpu.to(dev)
            got = gpu_layer(streams_g, ngram_g, mask_g)
            torch.testing.assert_close(got.cpu(), ref, **TOL)
            self.assertTrue(torch.all(got[:, 1] == 0))
            self.assertTrue(torch.all(got[:, 4] == 0))

            # Verify zero at::native CUDA kernels in fused TP1 Engram forward
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                _ = gpu_layer(streams_g, ngram_g, mask_g)
            torch.cuda.synchronize()
            native_events = [
                ev.key for ev in prof.key_averages() if "at::native" in ev.key
            ]
            print(f"[hy4_engram_native] prod T={S} at::native={native_events}")
            self.assertEqual(
                len(native_events),
                0,
                f"unexpected at::native kernels in Engram forward: {native_events}",
            )

            # CUDA Graph capture + replay with refreshed tokens, streams, and masks
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                out_g = gpu_layer(streams_g, ngram_g, mask_g)

            for r in range(2):
                s2 = (torch.randn(B, S, N, C) * 0.5).to(torch.bfloat16)
                n2 = torch.randint(0, 260, (B, S, 3), dtype=torch.int64)
                m2 = torch.tensor([[r == 0, True, False, True, True, False]])
                streams_g.copy_(s2.to(dev))
                ngram_g.copy_(n2.to(dev))
                mask_g.copy_(m2.to(dev))
                gr.replay()
                torch.cuda.synchronize()
                ref2 = cpu_layer(s2, n2, m2)
                torch.testing.assert_close(out_g.cpu(), ref2, **TOL)

    def test_round3_gate_out_3072_parity(self):
        """Verify Round-3 unmasked 3x1024 _engram_gate_out_3072_kernel parity
        and zero masking behavior."""
        from rtp_llm.models_py.modules.hy4flash.engram import (
            _engram_gate_out_3072_kernel,
            _engram_gate_out_kernel,
            _launch_engram_gate_out,
        )

        dev = torch.device("cuda:0")
        N, C = 4, 3072
        eps = 1e-6
        rsqrt_c = C**-0.5
        torch.manual_seed(307)

        with torch.inference_mode():
            kv_b = (torch.randn((N + 1) * C, device=dev) * 0.1).to(torch.bfloat16)
            nk = (torch.randn(N, C, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
            nq = (torch.randn(N, C, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
            pg = (torch.randn(C, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
            sc = (torch.randn(N, C, device=dev) * 0.1).to(torch.bfloat16)

            for T in (6, 48, 96, 512):
                kv_all = (torch.randn(T, (N + 1) * C, device=dev) * 0.5).to(torch.bfloat16)
                streams = (torch.randn(T, N, C, device=dev) * 0.5).to(torch.bfloat16)
                mask = torch.arange(T, device=dev) % 5 != 0
                out_ref = torch.empty((T, N, C), device=dev, dtype=torch.bfloat16)
                out_new = torch.empty_like(out_ref)
                out_3072 = torch.empty_like(out_ref)
                _engram_gate_out_kernel[(T, N)](
                    kv_all, kv_b, streams, nk, nq, pg, sc, mask, out_ref,
                    eps, rsqrt_c, N=N, C=C, BLOCK_C=4096, num_warps=8,
                )
                _launch_engram_gate_out(
                    kv_all, kv_b, streams, nk, nq, pg, sc, mask, out_new,
                    eps, T, N, C,
                )
                _engram_gate_out_3072_kernel[(T * N,)](
                    kv_all, kv_b, streams, nk, nq, pg, sc, mask, out_3072,
                    eps, rsqrt_c, N=N, num_warps=4,
                )
                for lbl, got in (("dispatch", out_new), ("3072", out_3072)):
                    max_diff = (got.float() - out_ref.float()).abs().max().item()
                    self.assertLessEqual(
                        max_diff, 0.02, f"T={T} {lbl} max_diff={max_diff}"
                    )
                    self.assertTrue(torch.all(got[~mask] == 0))


@unittest.skipUnless(
    _CUDA and _TRITON, "Hy4 engram async prefetch requires CUDA + Triton"
)
class TestHy4EngramAsyncPrefetch(unittest.TestCase):
    """Async host-UVA Engram prefetch tests across eager, CUDA Graph, TP, and CP."""

    def _build_transformer_fixture(
        self,
        *,
        n_layers: int = 6,
        engram_layer_ids=(0, 1, 4, 5),
        tp_size: int = 1,
        tp_rank: int = 0,
        cp_enabled: bool = False,
        cp_size: int = 1,
        dim: int = 64,
        n_head_per_ngram: int = 2,
        n_embed_per_ngram: int = 16,
        engram_head_vocab_sizes=None,
        engram_fp8_embedding: bool = True,
        engram_prefetch_lookahead: int = 1,
        engram_prefetch_max_ctas=None,
        seed: int = 123,
    ):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.transformer import Hy4Transformer
        from rtp_llm.utils.model_weight import W

        torch.manual_seed(seed)
        dev = torch.device("cuda:0")
        vocab_size = 64
        heads = 4
        q_lora = 16
        kv_lora = 16
        qk_nope = 8
        qk_rope = 8
        v_head = 8
        hc_mult = 4
        dense_inter = 32
        max_ngram = 3
        if engram_head_vocab_sizes is None:
            # Keep sum(primes) >= 33000 so per-row fp32 scales (>=132 KiB) sit
            # on dedicated OS pages and never collide with neighboring heap
            # allocations in cudaHostRegister.
            primes = [8291, 8293, 8297, 8311, 8317, 8329, 8353, 8363][
                : (max_ngram - 1) * n_head_per_ngram
            ]
            per_order = [
                primes[i * n_head_per_ngram : (i + 1) * n_head_per_ngram]
                for i in range(max_ngram - 1)
            ]
            engram_head_vocab_sizes = {lid + 1: per_order for lid in engram_layer_ids}
        args = Hy4Args(
            dim=dim,
            n_layers=n_layers,
            vocab_size=vocab_size,
            norm_eps=1e-5,
            heads=heads,
            swa_heads=heads,
            q_lora_rank=q_lora,
            kv_lora_rank=kv_lora,
            qk_nope=qk_nope,
            qk_rope=qk_rope,
            v_head=v_head,
            sliding_window=64,
            mrope_section=[2, 1, 1],
            rope_theta_indexed=1e7,
            rope_theta_sliding=1e4,
            dense_inter_dim=dense_inter,
            hc_mult=hc_mult,
            hc_eps=1e-6,
            hc_magnitude=2.0,
            layer_types=["sliding_attention"] * n_layers,
            mlp_layer_types=["dense"] * n_layers,
            engram_layer_ids=list(engram_layer_ids),
            engram_max_ngram=max_ngram,
            engram_n_head_per_ngram=n_head_per_ngram,
            engram_n_embed_per_ngram=n_embed_per_ngram,
            engram_head_vocab_sizes=engram_head_vocab_sizes,
            engram_pad_id=2,
            engram_lookup_table_size=vocab_size,
            engram_fp8_embedding=engram_fp8_embedding,
            engram_seed=7,
            engram_prefetch_lookahead=engram_prefetch_lookahead,
            engram_prefetch_max_ctas=engram_prefetch_max_ctas,
            tp_size=1,
            tp_rank=0,
            cp_enabled=cp_enabled,
            cp_size=cp_size,
        )

        def r(*shape, scale=0.05):
            return (torch.randn(*shape, device=dev) * scale).to(torch.bfloat16)

        gw = {
            W.embedding: r(vocab_size, dim, scale=0.2),
            W.final_ln_gamma: (torch.randn(dim, device=dev) * 0.1 + 1.0).to(
                torch.bfloat16
            ),
            W.hy4_hc_head_fn: torch.randn(
                hc_mult, hc_mult * dim, device=dev, dtype=torch.float32
            )
            * 0.01,
            W.hy4_hc_head_base: torch.randn(
                hc_mult, device=dev, dtype=torch.float32
            )
            * 0.1,
            W.hy4_hc_head_scale: torch.tensor([0.5], device=dev, dtype=torch.float32),
        }
        lws = []
        qk = qk_nope + qk_rope
        for lid in range(n_layers):
            torch.manual_seed(seed + 100 + lid)
            lws.append(
                {
                    W.hy4_q_a_w: r(q_lora, dim),
                    W.mla_q_a_ln_gamma: torch.ones(q_lora, device=dev),
                    args.q_b_key(lid): r(heads * qk, q_lora),
                    W.hy4_kv_a_w: r(kv_lora + qk_rope, dim),
                    W.mla_kv_a_ln_gamma: torch.ones(kv_lora, device=dev),
                    W.hy4_kv_kc: r(heads * qk_nope * kv_lora),
                    W.hy4_kv_vc: r(heads * v_head * kv_lora),
                    args.gate_key(lid): r(heads * v_head, dim),
                    args.o_key(lid): r(dim, heads * v_head),
                    W.hy4_post_proj_norm: torch.ones(dim, device=dev),
                    W.hy4_attn_sink: torch.randn(heads, device=dev) * 0.5,
                    W.pre_ln_gamma: (torch.randn(dim, device=dev) * 0.1 + 1.0).to(
                        torch.bfloat16
                    ),
                    W.post_ln_gamma: (torch.randn(dim, device=dev) * 0.1 + 1.0).to(
                        torch.bfloat16
                    ),
                    W.hy4_hc_attn_fn: torch.randn(
                        2 * hc_mult, hc_mult * dim, device=dev, dtype=torch.float32
                    )
                    * 0.01,
                    W.hy4_hc_attn_base: torch.randn(
                        2 * hc_mult, device=dev, dtype=torch.float32
                    )
                    * 0.1,
                    W.hy4_hc_attn_scale: torch.tensor(
                        [0.5, 0.5], device=dev, dtype=torch.float32
                    ),
                    W.hy4_hc_ffn_fn: torch.randn(
                        2 * hc_mult, hc_mult * dim, device=dev, dtype=torch.float32
                    )
                    * 0.01,
                    W.hy4_hc_ffn_base: torch.randn(
                        2 * hc_mult, device=dev, dtype=torch.float32
                    )
                    * 0.1,
                    W.hy4_hc_ffn_scale: torch.tensor(
                        [0.5, 0.5], device=dev, dtype=torch.float32
                    ),
                    W.hy4_dense_w1: r(dense_inter, dim),
                    W.hy4_dense_w2: r(dim, dense_inter),
                    W.hy4_dense_w3: r(dense_inter, dim),
                    W.hy4_post_fc2_norm: (
                        torch.randn(dim, device=dev) * 0.1 + 1.0
                    ).to(torch.bfloat16),
                }
            )

        lookup = torch.arange(vocab_size, dtype=torch.int32)
        eng_args = replace(args, tp_size=tp_size, tp_rank=tp_rank)
        engram_layers = {}
        for lid in engram_layer_ids:
            torch.manual_seed(seed + 500 + lid)
            w_bf16 = {
                k: (
                    [t.to(torch.bfloat16) for t in v]
                    if type(v) is list
                    else v.to(torch.bfloat16)
                )
                for k, v in _engram_weights(eng_args, dev).items()
            }
            primes_lid = list(eng_args.engram_head_vocab_flat(lid))
            head_dim = n_embed_per_ngram // n_head_per_ngram
            table = (torch.randn(sum(primes_lid), head_dim) * 0.5).to(torch.bfloat16)
            engram_layers[lid] = Hy4EngramLayer(
                eng_args, lid, w_bf16, table, lookup.clone()
            )
        tr = Hy4Transformer(args, gw, lws, engram_layers=engram_layers)
        return args, tr, dev

    def test_grid_kernel_bit_exact_and_bounds(self):
        """SM-capped grid-stride kernel matches full-grid kernel (bit-exact for
        apply_norm=False and non-TOKEN_DEDUP shapes; <=1 BF16 ULP under TOKEN_DEDUP
        with apply_norm=True due to cross-warp reduction)."""
        dev = torch.device("cuda:0")
        torch.manual_seed(404)
        for head_dim in (4, 64, 96):
            for apply_norm in (True, False):
                max_ngram = 3
                n_head_per = 8 if head_dim == 96 else 2
                n_heads = (max_ngram - 1) * n_head_per
                min_p = (33000 // n_heads) | 1
                primes = [min_p + 2 * i for i in range(n_heads)]
                offsets = [0]
                for p in primes[:-1]:
                    offsets.append(offsets[-1] + p)
                total_rows = sum(primes)
                table = (torch.randn(total_rows, head_dim) * 0.5).to(torch.bfloat16)
                info = torch.finfo(torch.float8_e4m3fn)
                t_f = table.float()
                scales = (
                    t_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
                )
                q = (t_f / scales).clamp(-info.max, info.max).to(torch.float8_e4m3fn)
                s = scales.squeeze(-1).contiguous()
                w_uva, w_fin = _engram_uva.register_host_tensor(
                    q.view(torch.uint8), dev, "|u1"
                )
                s_uva, s_fin = _engram_uva.register_host_tensor(s, dev, "<f4")
                try:
                    lookup = torch.arange(128, dtype=torch.int32, device=dev)
                    mults = torch.arange(
                        1, max_ngram * 2, 2, dtype=torch.int64, device=dev
                    )
                    mods = torch.tensor(primes, dtype=torch.int64, device=dev)
                    offs = torch.tensor(offsets, dtype=torch.int64, device=dev)
                    pad_c = torch.tensor([2], dtype=torch.int32, device=dev)
                    hn = torch.randn(
                        n_heads, head_dim, dtype=torch.bfloat16, device=dev
                    )
                    for T in (0, 1, 17, 513):
                        toks = torch.randint(
                            -5, 140, (T, max_ngram), dtype=torch.int64, device=dev
                        )
                        for row_lo, row_hi in (
                            (0, total_rows),
                            (total_rows // 3, (2 * total_rows) // 3),
                        ):
                            ref = _engram_uva.lookup_hash_and_norm(
                                toks,
                                lookup,
                                mults,
                                mods,
                                offs,
                                pad_c,
                                w_uva,
                                s_uva,
                                hn,
                                max_ngram=max_ngram,
                                n_head_per_ngram=n_head_per,
                                head_dim=head_dim,
                                eps=1e-5,
                                out_dtype=torch.bfloat16,
                                row_lo=row_lo,
                                row_hi=row_hi,
                                apply_norm=apply_norm,
                                max_ctas=None,
                            )
                            for cap in (1, 7, 32, 128):
                                got = _engram_uva.lookup_hash_and_norm(
                                    toks,
                                    lookup,
                                    mults,
                                    mods,
                                    offs,
                                    pad_c,
                                    w_uva,
                                    s_uva,
                                    hn,
                                    max_ngram=max_ngram,
                                    n_head_per_ngram=n_head_per,
                                    head_dim=head_dim,
                                    eps=1e-5,
                                    out_dtype=torch.bfloat16,
                                    row_lo=row_lo,
                                    row_hi=row_hi,
                                    apply_norm=apply_norm,
                                    max_ctas=cap,
                                )
                                uses_token_dedup_norm = (
                                    head_dim == 96
                                    and apply_norm
                                    and T > 0
                                    and cap < T * n_heads
                                )
                                if uses_token_dedup_norm:
                                    torch.testing.assert_close(got, ref, **TOL)
                                else:
                                    self.assertTrue(
                                        torch.equal(got, ref),
                                        f"mismatch head_dim={head_dim} T={T} cap={cap} "
                                        f"norm={apply_norm} window=({row_lo},{row_hi})",
                                    )
                finally:
                    w_fin()
                    s_fin()

    def test_token_dedup_mixed_scale_bf16_parity(self):
        """Mixed-scale BF16 rows under TOKEN_DEDUP (max_ctas=8 vs None) stay
        within bounded BF16 tolerance when apply_norm=True and bit-exact when
        apply_norm=False."""
        dev = torch.device("cuda:0")
        torch.manual_seed(2026)
        head_dim, max_ngram, n_head_per = 96, 3, 8
        n_heads = (max_ngram - 1) * n_head_per
        min_p = (33000 // n_heads) | 1
        primes = [min_p + 2 * i for i in range(n_heads)]
        offsets = [0]
        for p in primes[:-1]:
            offsets.append(offsets[-1] + p)
        total_rows = sum(primes)

        # Mix large, unit, and small magnitudes across columns within each row
        # so cross-warp (warpsPerCTA=[2, 4]) and 1D reductions exercise different
        # FP32 rounding paths.
        col_scales = torch.cat(
            [
                torch.full((32,), 24.0),
                torch.full((32,), 1.0),
                torch.full((32,), 0.05),
            ]
        )
        table = (
            torch.randn(total_rows, head_dim) * col_scales.unsqueeze(0)
        ).to(torch.bfloat16)
        info = torch.finfo(torch.float8_e4m3fn)
        t_f = table.float()
        scales = t_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
        q = (t_f / scales).clamp(-info.max, info.max).to(torch.float8_e4m3fn)
        s = scales.squeeze(-1).contiguous()
        w_uva, w_fin = _engram_uva.register_host_tensor(
            q.view(torch.uint8), dev, "|u1"
        )
        s_uva, s_fin = _engram_uva.register_host_tensor(s, dev, "<f4")
        try:
            lookup = torch.arange(128, dtype=torch.int32, device=dev)
            mults = torch.arange(1, max_ngram * 2, 2, dtype=torch.int64, device=dev)
            mods = torch.tensor(primes, dtype=torch.int64, device=dev)
            offs = torch.tensor(offsets, dtype=torch.int64, device=dev)
            pad_c = torch.tensor([2], dtype=torch.int32, device=dev)
            hn = (
                torch.randn(n_heads, head_dim, device=dev) * col_scales.to(dev)
            ).to(torch.bfloat16)
            toks = torch.randint(-3, 132, (192, max_ngram), dtype=torch.int64, device=dev)

            for apply_norm in (True, False):
                ref = _engram_uva.lookup_hash_and_norm(
                    toks, lookup, mults, mods, offs, pad_c, w_uva, s_uva, hn,
                    max_ngram=max_ngram, n_head_per_ngram=n_head_per,
                    head_dim=head_dim, eps=1e-5, out_dtype=torch.bfloat16,
                    row_lo=0, row_hi=total_rows, apply_norm=apply_norm, max_ctas=None,
                )
                got = _engram_uva.lookup_hash_and_norm(
                    toks, lookup, mults, mods, offs, pad_c, w_uva, s_uva, hn,
                    max_ngram=max_ngram, n_head_per_ngram=n_head_per,
                    head_dim=head_dim, eps=1e-5, out_dtype=torch.bfloat16,
                    row_lo=0, row_hi=total_rows, apply_norm=apply_norm, max_ctas=8,
                )
                if apply_norm:
                    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
                else:
                    self.assertTrue(torch.equal(got, ref))
        finally:
            w_fin()
            s_fin()

    def test_transformer_async_prefetch_eager_parity_and_stream_overlap(self):
        """Async prefetch across layer-0, lookahead, adjacent Engram layers,
        CPU/non-contiguous tokens, fallback tail, empty batch, and exception join."""
        args, tr, dev = self._build_transformer_fixture(
            n_layers=6,
            engram_layer_ids=(0, 1, 4, 5),
            engram_prefetch_lookahead=0,
        )
        B, S = 3, 9
        ids = torch.randint(0, args.vocab_size, (B, S), device=dev)
        pos = torch.arange(S, device=dev).view(1, 1, S).expand(3, B, S).contiguous()
        ngram = torch.randint(0, args.vocab_size, (B, S, 3), device=dev)
        mask = (torch.arange(B * S, device=dev).view(B, S) % 4) != 0

        with torch.inference_mode():
            ref = tr(
                input_ids=ids,
                position_ids=pos,
                ngram_tokens=ngram,
                engram_mask=mask,
            )
            torch.cuda.synchronize()

            for lookahead in (1, 2, 10):
                for cap in (None, 3, 32):
                    tr.engram_prefetch_lookahead = lookahead
                    tr.engram_prefetch_max_ctas = cap
                    got = tr(
                        input_ids=ids,
                        position_ids=pos,
                        ngram_tokens=ngram,
                        engram_mask=mask,
                    )
                    self.assertTrue(
                        torch.equal(got, ref),
                        f"async vs sync mismatch lookahead={lookahead} cap={cap}",
                    )

            # Verify prefetch_lookup actually runs on the dedicated side stream
            tr.engram_prefetch_lookahead = 1
            tr.engram_prefetch_max_ctas = None
            async_state = tr._ensure_engram_async_state(dev)
            main_stream = torch.cuda.current_stream(dev)
            observed = []
            orig_prefetches = {
                lid: tr.blocks[lid].engram.prefetch_lookup
                for lid in tr._engram_indices
            }
            orig_forwards = {
                lid: tr.blocks[lid].engram.forward for lid in tr._engram_indices
            }
            try:
                for lid in tr._engram_indices:
                    orig_p = orig_prefetches[lid]
                    orig_f = orig_forwards[lid]

                    def make_p(layer_idx, fn):
                        def wrapped(*a, **kw):
                            observed.append(
                                (
                                    "prefetch",
                                    layer_idx,
                                    torch.cuda.current_stream(dev).cuda_stream,
                                )
                            )
                            return fn(*a, **kw)

                        return wrapped

                    def make_f(layer_idx, fn):
                        def wrapped(*a, **kw):
                            observed.append(
                                (
                                    "consume",
                                    layer_idx,
                                    torch.cuda.current_stream(dev).cuda_stream,
                                    ("prefetched" in kw and kw["prefetched"] is not None),
                                )
                            )
                            return fn(*a, **kw)

                        return wrapped

                    tr.blocks[lid].engram.prefetch_lookup = make_p(lid, orig_p)
                    tr.blocks[lid].engram.forward = make_f(lid, orig_f)

                got_spy = tr(
                    input_ids=ids,
                    position_ids=pos,
                    ngram_tokens=ngram,
                    engram_mask=mask,
                )
            finally:
                for lid in tr._engram_indices:
                    tr.blocks[lid].engram.prefetch_lookup = orig_prefetches[lid]
                    tr.blocks[lid].engram.forward = orig_forwards[lid]

            self.assertTrue(torch.equal(got_spy, ref))
            prefetch_events = [e for e in observed if e[0] == "prefetch"]
            consume_events = [e for e in observed if e[0] == "consume"]
            self.assertEqual([e[1] for e in prefetch_events], [0, 1, 4, 5])
            self.assertTrue(
                all(e[2] == async_state.stream.cuda_stream for e in prefetch_events)
            )
            self.assertTrue(
                all(
                    e[2] == main_stream.cuda_stream and e[3] is True
                    for e in consume_events
                )
            )
            pos_of = {e[1]: idx for idx, e in enumerate(observed) if e[0] == "prefetch"}
            con_of = {e[1]: idx for idx, e in enumerate(observed) if e[0] == "consume"}
            for lid in (0, 1, 4, 5):
                self.assertLess(pos_of[lid], con_of[lid])

            # CPU and non-contiguous ngram_tokens match sync bit-for-bit
            ngram_noncontig = ngram.transpose(0, 1).contiguous().transpose(0, 1)
            self.assertFalse(ngram_noncontig.is_contiguous())
            got_cpu_ng = tr(
                input_ids=ids,
                position_ids=pos,
                ngram_tokens=ngram.cpu(),
                engram_mask=mask,
            )
            got_nc = tr(
                input_ids=ids,
                position_ids=pos,
                ngram_tokens=ngram_noncontig,
                engram_mask=mask,
            )
            self.assertTrue(torch.equal(got_cpu_ng, ref))
            self.assertTrue(torch.equal(got_nc, ref))

            # Fallback non-fused path (n_head_per_ngram=3 forces local_rows path)
            args_nf, tr_nf, _ = self._build_transformer_fixture(
                n_layers=4,
                engram_layer_ids=(1, 3),
                n_head_per_ngram=3,
                n_embed_per_ngram=24,
                engram_prefetch_lookahead=0,
                seed=199,
            )
            nf_ids = torch.randint(0, args_nf.vocab_size, (2, 5), device=dev)
            nf_pos = torch.arange(5, device=dev).view(1, 1, 5).expand(3, 2, 5).contiguous()
            nf_ng = torch.randint(0, args_nf.vocab_size, (2, 5, 3), device=dev)
            nf_mask = torch.ones(2, 5, dtype=torch.bool, device=dev)
            nf_mask[1, 2] = False
            ref_nf = tr_nf(
                input_ids=nf_ids,
                position_ids=nf_pos,
                ngram_tokens=nf_ng,
                engram_mask=nf_mask,
            )
            tr_nf.engram_prefetch_lookahead = 1
            got_nf = tr_nf(
                input_ids=nf_ids,
                position_ids=nf_pos,
                ngram_tokens=nf_ng,
                engram_mask=nf_mask,
            )
            self.assertTrue(torch.equal(got_nf, ref_nf))

            # Empty batch (T=0) on Engram layer and prefetch helper + ngram_tokens=None
            eng_l0 = tr.blocks[0].engram
            for empty_shape in ((1, 0), (0, 3)):
                eb, es = empty_shape
                empty_st = torch.empty(
                    (eb, es, args.hc_mult, args.dim),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                empty_ng = torch.empty((eb, es, 3), dtype=ngram.dtype, device=dev)
                empty_m = torch.empty((eb, es), dtype=torch.bool, device=dev)
                self.assertEqual(
                    tuple(eng_l0(empty_st, empty_ng, empty_m).shape),
                    (eb, es, args.hc_mult, args.dim),
                )
                pf_mode, pf_t = eng_l0.prefetch_lookup(
                    dev, empty_ng, torch.bfloat16, use_fused_norm=True
                )
                self.assertEqual(pf_mode, "fused_flat")
                self.assertEqual(int(pf_t.shape[0]), 0)
            out_none_ng = tr(
                input_ids=ids,
                position_ids=pos,
                ngram_tokens=None,
                engram_mask=None,
            )
            self.assertEqual(tuple(out_none_ng.shape), (B, S, args.dim))

            # Exception cleanup: failure in layer 4 trigger / layer 3 still joins cleanly
            tr.engram_prefetch_lookahead = 2
            orig_b3 = tr.blocks[3]._forward_step

            def boom(*a, **kw):
                raise RuntimeError("injected block failure")

            tr.blocks[3]._forward_step = boom
            try:
                with self.assertRaisesRegex(RuntimeError, "injected block failure"):
                    tr(
                        input_ids=ids,
                        position_ids=pos,
                        ngram_tokens=ngram,
                        engram_mask=mask,
                    )
            finally:
                tr.blocks[3]._forward_step = orig_b3
            got_after = tr(
                input_ids=ids,
                position_ids=pos,
                ngram_tokens=ngram,
                engram_mask=mask,
            )
            self.assertTrue(torch.equal(got_after, ref))

    def test_transformer_async_prefetch_cuda_graph_capture_and_replay(self):
        """Multi-bucket CUDA Graph capture + multi-round replay matches eager sync."""
        args, tr, dev = self._build_transformer_fixture(
            n_layers=6,
            engram_layer_ids=(1, 4),
            engram_prefetch_lookahead=1,
            seed=207,
        )

        async_state = tr._ensure_engram_async_state(dev)
        self.assertIsNotNone(async_state)
        stream_seen_during_capture = []
        orig_p1 = tr.blocks[1].engram.prefetch_lookup
        orig_p4 = tr.blocks[4].engram.prefetch_lookup

        class _GraphStaticCache:
            cp_plan = None
            K_max = None
            supports_direct_paged = False
            supports_split_kv = False
            supports_paged_indexer = False
            sequential_indexer_positions = False

            def __init__(self, lens_dev: torch.Tensor):
                self._lens = lens_dev

            def is_sequential_indexer_pos(self, _pos) -> bool:
                return False

            def kv_lens(self, _layer_id):
                return self._lens

            def update(self, _layer_id, k_latent, k_rope):
                return k_latent, k_rope

            def update_indexer(self, _layer_id, token_keys):
                return token_keys

        with torch.inference_mode():
            for bucket_idx, (B, S) in enumerate(((1, 1), (2, 6))):
                ids = torch.randint(0, args.vocab_size, (B, S), device=dev)
                pos = (
                    torch.arange(S, device=dev)
                    .view(1, 1, S)
                    .expand(3, B, S)
                    .contiguous()
                )
                ngram = torch.randint(0, args.vocab_size, (B, S, 3), device=dev)
                mask = torch.ones((B, S), dtype=torch.bool, device=dev)
                cache = _GraphStaticCache(
                    torch.full((B,), S, dtype=torch.long, device=dev)
                )

                tr.engram_prefetch_lookahead = 1
                # Two warmups before capture (mirrors CudaGraphRunner)
                _ = tr(
                    input_ids=ids,
                    position_ids=pos,
                    cache=cache,
                    ngram_tokens=ngram,
                    engram_mask=mask,
                )
                _ = tr(
                    input_ids=ids,
                    position_ids=pos,
                    cache=cache,
                    ngram_tokens=ngram,
                    engram_mask=mask,
                )
                torch.cuda.synchronize()

                def spy_capture(fn):
                    def wrapped(*a, **kw):
                        stream_seen_during_capture.append(
                            torch.cuda.current_stream(dev).cuda_stream
                        )
                        return fn(*a, **kw)

                    return wrapped

                tr.blocks[1].engram.prefetch_lookup = spy_capture(orig_p1)
                tr.blocks[4].engram.prefetch_lookup = spy_capture(orig_p4)
                try:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        out_g = tr(
                            input_ids=ids,
                            position_ids=pos,
                            cache=cache,
                            ngram_tokens=ngram,
                            engram_mask=mask,
                        )
                finally:
                    tr.blocks[1].engram.prefetch_lookup = orig_p1
                    tr.blocks[4].engram.prefetch_lookup = orig_p4

                # Mutate buffers on every replay and check exact match vs eager sync
                tr.engram_prefetch_lookahead = 0
                for r in range(3):
                    torch.manual_seed(1000 + bucket_idx * 10 + r)
                    ids.copy_(torch.randint(0, args.vocab_size, (B, S), device=dev))
                    pos.copy_(
                        (
                            torch.arange(S, device=dev) + r + 1
                        ).view(1, 1, S).expand(3, B, S)
                    )
                    ngram.copy_(
                        torch.randint(0, args.vocab_size, (B, S, 3), device=dev)
                    )
                    mask.copy_(
                        (
                            torch.arange(B * S, device=dev).view(B, S) + r
                        )
                        % 3
                        != 0
                    )
                    gr.replay()
                    torch.cuda.synchronize()
                    ref = tr(
                        input_ids=ids,
                        position_ids=pos,
                        cache=cache,
                        ngram_tokens=ngram,
                        engram_mask=mask,
                    )
                    torch.cuda.synchronize()
                    self.assertTrue(
                        torch.equal(out_g, ref),
                        f"CG replay mismatch B={B} S={S} round={r}",
                    )

        self.assertEqual(len(stream_seen_during_capture), 4)
        self.assertTrue(
            all(s == async_state.stream.cuda_stream for s in stream_seen_during_capture)
        )

    def test_transformer_async_prefetch_tp_shard_and_cp_parity(self):
        """TP>1 runs lookup on side stream and keeps _tp_shard_all_reduce on main
        stream bit-exact to TP=1; CP>=2 style uneven inputs match sync."""
        args_ref, tr_ref, dev = self._build_transformer_fixture(
            n_layers=4,
            engram_layer_ids=(1, 3),
            tp_size=1,
            tp_rank=0,
            engram_prefetch_lookahead=0,
            seed=309,
        )
        _, tr_tp0, _ = self._build_transformer_fixture(
            n_layers=4,
            engram_layer_ids=(1, 3),
            tp_size=2,
            tp_rank=0,
            engram_prefetch_lookahead=1,
            seed=309,
        )
        _, tr_tp1, _ = self._build_transformer_fixture(
            n_layers=4,
            engram_layer_ids=(1, 3),
            tp_size=2,
            tp_rank=1,
            engram_prefetch_lookahead=1,
            seed=309,
        )
        B, S = 2, 7
        ids = torch.randint(0, args_ref.vocab_size, (B, S), device=dev)
        pos = torch.arange(S, device=dev).view(1, 1, S).expand(3, B, S).contiguous()
        ngram = torch.randint(0, args_ref.vocab_size, (B, S, 3), device=dev)
        mask = torch.ones((B, S), dtype=torch.bool, device=dev)
        mask[0, 3] = False

        tp1_state = tr_tp1._ensure_engram_async_state(dev)
        tp0_state = tr_tp0._ensure_engram_async_state(dev)
        main_stream = torch.cuda.current_stream(dev)
        collective_streams = []
        bank = {1: [], 3: []}
        for lid in (1, 3):
            tr_tp1.blocks[lid].engram.tp_all_reduce = _banked_reducer(bank[lid])
            orig_r0 = _replay_reducer(bank[lid])

            def make_r0(fn):
                def wrapped(t):
                    collective_streams.append(
                        torch.cuda.current_stream(dev).cuda_stream
                    )
                    return fn(t)

                return wrapped

            tr_tp0.blocks[lid].engram.tp_all_reduce = make_r0(orig_r0)

        with torch.inference_mode():
            ref = tr_ref(
                input_ids=ids,
                position_ids=pos,
                ngram_tokens=ngram,
                engram_mask=mask,
            )
            _ = tr_tp1(
                input_ids=ids,
                position_ids=pos,
                ngram_tokens=ngram,
                engram_mask=mask,
            )
            got = tr_tp0(
                input_ids=ids,
                position_ids=pos,
                ngram_tokens=ngram,
                engram_mask=mask,
            )
            torch.cuda.synchronize()

        self.assertTrue(torch.equal(got, ref))
        self.assertEqual(bank, {1: [], 3: []})
        self.assertEqual(len(collective_streams), 2)
        self.assertTrue(all(s == main_stream.cuda_stream for s in collective_streams))
        self.assertNotEqual(tp0_state.stream.cuda_stream, main_stream.cuda_stream)
        self.assertNotEqual(tp1_state.stream.cuda_stream, main_stream.cuda_stream)

        # CP>=2 style odd length + mixed active/padding mask
        args_cp, tr_cp, _ = self._build_transformer_fixture(
            n_layers=4,
            engram_layer_ids=(1, 3),
            cp_enabled=True,
            cp_size=2,
            engram_prefetch_lookahead=0,
            seed=411,
        )
        cp_ids = torch.randint(0, args_cp.vocab_size, (1, 11), device=dev)
        cp_pos = torch.arange(11, device=dev).view(1, 1, 11).expand(3, 1, 11).contiguous()
        cp_ng = torch.randint(0, args_cp.vocab_size, (1, 11, 3), device=dev)
        cp_mask = torch.tensor(
            [[True, False, True, True, False, True, False, True, True, True, False]],
            device=dev,
        )
        with torch.inference_mode():
            ref_cp = tr_cp(
                input_ids=cp_ids,
                position_ids=cp_pos,
                ngram_tokens=cp_ng,
                engram_mask=cp_mask,
            )
            tr_cp.engram_prefetch_lookahead = 1
            got_cp = tr_cp(
                input_ids=cp_ids,
                position_ids=cp_pos,
                ngram_tokens=cp_ng,
                engram_mask=cp_mask,
            )
            torch.cuda.synchronize()
        self.assertTrue(torch.equal(got_cp, ref_cp))

    def test_async_prefetch_sm_cap_and_overlap(self):
        """Verify SM-capped Engram UVA prefetch overlapped with compute vs sync (eager & CUDA Graph)."""
        dev = torch.device("cuda:0")
        primes = [
            101, 103, 107, 109, 113, 127, 131, 137,
            139, 149, 151, 157, 163, 167, 173, 179,
        ]
        args = _mini_args(
            dim=3072,
            hc_mult=4,
            engram_max_ngram=3,
            engram_n_head_per_ngram=8,
            engram_n_embed_per_ngram=768,
            engram_head_vocab_sizes={2: [primes[:8], primes[8:]]},
            engram_pad_id=2,
            engram_lookup_table_size=256,
        )
        torch.manual_seed(55)
        table = (torch.randn(sum(primes), 96) * 0.5).to(torch.bfloat16)
        lookup = torch.arange(256, dtype=torch.int32)
        w_gpu = {
            k: (
                [t.to(dev).to(torch.bfloat16) for t in v]
                if type(v) is list
                else v.to(dev).to(torch.bfloat16)
            )
            for k, v in _engram_weights(args, "cpu").items()
        }
        layer = Hy4EngramLayer(args, 1, w_gpu, table, lookup)
        layer._prepare_cuda_state(dev)
        prefetch_stream = torch.cuda.Stream(device=dev)
        fork_ev = torch.cuda.Event()
        done_ev = torch.cuda.Event()
        a_gemm = (torch.randn(1024, 3072, device=dev) * 0.1).to(torch.bfloat16)
        b_gemm = (torch.randn(3072, 3072, device=dev) * 0.1).to(torch.bfloat16)

        with torch.inference_mode():
            # CUDA-Graph capture/replay overlapped parity across SM caps
            toks_cg = torch.randint(0, 256, (1, 48, 3), dtype=torch.int64, device=dev)
            layer.prefetch_lookup(
                dev, toks_cg, torch.bfloat16, use_fused_norm=True, max_ctas=None
            )
            a_sub = a_gemm[:64]
            for cap in (None, 64, 512):
                def run_async_cg():
                    main_s = torch.cuda.current_stream(dev)
                    fork_ev.record(main_s)
                    with torch.cuda.stream(prefetch_stream):
                        prefetch_stream.wait_event(fork_ev)
                        flat = layer.prefetch_lookup(
                            dev,
                            toks_cg,
                            torch.bfloat16,
                            use_fused_norm=True,
                            max_ctas=cap,
                        )[1]
                        done_ev.record(prefetch_stream)
                    _ = torch.matmul(a_sub, b_gemm)
                    done_ev.wait(main_s)
                    return flat

                run_async_cg()  # warmup
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    cap_flat = run_async_cg()
                toks_cg.copy_(torch.randint(0, 256, (1, 48, 3), dtype=torch.int64, device=dev))
                gr.replay()
                torch.cuda.synchronize()
                ref_replay = layer.prefetch_lookup(
                    dev, toks_cg, torch.bfloat16, use_fused_norm=True, max_ctas=None
                )[1]
                if cap is not None and 0 < cap < 48 * 16:
                    torch.testing.assert_close(cap_flat, ref_replay, rtol=1e-2, atol=1e-2)
                else:
                    self.assertTrue(
                        torch.equal(cap_flat, ref_replay), f"CG mismatch cap={cap}"
                    )

            # Large prefill T=8192 overlapped eager parity across SM caps
            toks_pf = torch.randint(0, 256, (1, 8192, 3), dtype=torch.int64, device=dev)
            ref_pf = layer.prefetch_lookup(
                dev, toks_pf, torch.bfloat16, use_fused_norm=True, max_ctas=None
            )[1]
            for cap in (None, 256, 2048):
                main_s = torch.cuda.current_stream(dev)
                fork_ev.record(main_s)
                with torch.cuda.stream(prefetch_stream):
                    prefetch_stream.wait_event(fork_ev)
                    got_pf = layer.prefetch_lookup(
                        dev,
                        toks_pf,
                        torch.bfloat16,
                        use_fused_norm=True,
                        max_ctas=cap,
                    )[1]
                    done_ev.record(prefetch_stream)
                _ = torch.matmul(a_gemm, b_gemm)
                done_ev.wait(main_s)
                got_pf.record_stream(main_s)
                torch.cuda.synchronize()
                if cap is not None and 0 < cap < 8192 * 16:
                    torch.testing.assert_close(got_pf, ref_pf, rtol=1e-2, atol=1e-2)
                else:
                    self.assertTrue(torch.equal(got_pf, ref_pf), f"PF mismatch cap={cap}")

    def test_idx_aligned_prefetch_and_pre_embed_launch(self):
        """IDX-aligned trigger snapping avoids SWA layers and pre-loop launches before embed_tokens."""
        args42, tr42, dev = self._build_transformer_fixture(
            n_layers=42,
            engram_layer_ids=(1, 11, 21, 31),
            engram_prefetch_lookahead=6,
            engram_prefetch_max_ctas=8,
            seed=909,
        )
        idx_lids = {0} | set(range(1, 42, 4))
        for lid, blk in enumerate(tr42.blocks):
            blk.attn.layer_type = (
                "indexed_attention" if lid in idx_lids else "sliding_attention"
            )
        ng = torch.randint(0, args42.vocab_size, (2, 4, 3), device=dev)
        mk = torch.ones((2, 4), dtype=torch.bool, device=dev)
        with torch.inference_mode():
            pre_loop, trig_map, pf_ng = tr42._plan_engram_prefetch(
                dev, torch.bfloat16, args42.dim, ng, mk, lookahead=6
            )
        self.assertIsNotNone(pf_ng)
        self.assertEqual([lid for lid, _ in pre_loop], [1])
        self.assertEqual(
            sorted((trig, vals[0][0]) for trig, vals in trig_map.items()),
            [(5, 11), (13, 21), (25, 31)],
        )
        # lookahead <= 0 always returns -1 (never lid) even when called directly
        for non_pos in (0, -1, -4):
            for lid in (0, 1, 11, 21, 31):
                self.assertEqual(tr42._resolve_engram_trigger(lid, non_pos), -1)
        # lookahead=10 on L11 lands raw_trigger=1 (indexed_attention WITH Engram);
        # prefer non-Engram indexed_attention L0 in the same segment [0, 2].
        self.assertEqual(tr42._resolve_engram_trigger(11, 10), 0)
        # When no non-Engram indexed_attention exists in [0, 2], fall back to raw_trigger=1.
        orig_l0_type = tr42.blocks[0].attn.layer_type
        tr42.blocks[0].attn.layer_type = "sliding_attention"
        try:
            self.assertEqual(tr42._resolve_engram_trigger(11, 10), 1)
        finally:
            tr42.blocks[0].attn.layer_type = orig_l0_type

        # Verify pre-loop launches BEFORE embed_tokens in Hy4Transformer.forward()
        args4, tr4, _ = self._build_transformer_fixture(
            n_layers=4,
            engram_layer_ids=(0, 3),
            engram_prefetch_lookahead=1,
            engram_prefetch_max_ctas=8,
            seed=910,
        )
        B, S = 2, 5
        ids = torch.randint(0, args4.vocab_size, (B, S), device=dev)
        pos = torch.arange(S, device=dev).view(1, 1, S).expand(3, B, S).contiguous()
        ng4 = torch.randint(0, args4.vocab_size, (B, S, 3), device=dev)
        mk4 = torch.ones((B, S), dtype=torch.bool, device=dev)
        call_order = []
        orig_embed = tr4.embed_tokens
        orig_pf0 = tr4.blocks[0].engram.prefetch_lookup

        def spy_embed(toks):
            call_order.append("embed_tokens")
            return orig_embed(toks)

        def spy_pf0(*a, **kw):
            call_order.append("prefetch_0")
            return orig_pf0(*a, **kw)

        with torch.inference_mode():
            tr4.engram_prefetch_lookahead = 0
            ref = tr4(input_ids=ids, position_ids=pos, ngram_tokens=ng4, engram_mask=mk4)
            tr4.engram_prefetch_lookahead = 1
            tr4.embed_tokens = spy_embed
            tr4.blocks[0].engram.prefetch_lookup = spy_pf0
            try:
                got = tr4(
                    input_ids=ids, position_ids=pos, ngram_tokens=ng4, engram_mask=mk4
                )
            finally:
                tr4.embed_tokens = orig_embed
                tr4.blocks[0].engram.prefetch_lookup = orig_pf0
            torch.cuda.synchronize()
        self.assertTrue(torch.equal(got, ref))
        self.assertEqual(call_order, ["prefetch_0", "embed_tokens"])

        # Verify cleanup_engram_prefetch joins & clears if embed_tokens fails after pre-loop launch
        with torch.inference_mode():
            def boom_embed(_toks):
                raise RuntimeError("injected embed failure")

            tr4.embed_tokens = boom_embed
            try:
                with self.assertRaisesRegex(RuntimeError, "injected embed failure"):
                    tr4(input_ids=ids, position_ids=pos, ngram_tokens=ng4, engram_mask=mk4)
            finally:
                tr4.embed_tokens = orig_embed
            got_ok = tr4(input_ids=ids, position_ids=pos, ngram_tokens=ng4, engram_mask=mk4)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(got_ok, ref))


if __name__ == "__main__":
    unittest.main()
