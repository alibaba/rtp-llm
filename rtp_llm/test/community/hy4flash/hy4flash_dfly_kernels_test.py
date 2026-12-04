"""Hy4-flash DFLY draft-side kernel tests.

Covers active ``dfly_kernels.py`` surfaces behind ``use_dfly_kernels``:

  * K3 ``build_dfly_reuse_mask`` — dense [B, 1, S, K] bool reuse mask.
  * Active runtime fused DFLY decode/commit kernels (anchor shard I/O, clamp
    embed, dual-RMSNorm, slot0+input_ln, post_norm+add+post_ln, RoPE cos/sin,
    propose preamble, target-to-draft topk snapshot ring, paged DFly parity).
  * CPU gate-miss, fail-loud contract pins, and ``Hy4DflyDraft`` /
    ``Hy4DflyAttention`` dispatch & ``history_snapshots`` wiring parity.
"""

import unittest

import torch

import rtp_llm.models_py.modules.hy4flash.dfly_kernels as dk
from rtp_llm.models_py.modules.hy4flash.attention import OracleKVCache
from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyAttention, Hy4DflyDraft
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_dfly_args as _mini_dfly_args,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_dfly_global_weights as _gw,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_dfly_layer_weights as _layer_lw,
)

_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRITON = dk._HAS_TRITON
_GPU = _CUDA and _TRITON

torch.manual_seed(3)


def _make_draft(flag, device="cpu", args=None):
    args = args or _mini_dfly_args(use_dfly_kernels=flag)
    gw = _gw(args, device=device)
    lw = [_layer_lw(args, i, device=device) for i in range(args.n_layers)]
    return args, Hy4DflyDraft(args, gw, lw)


class KernelGateMissTest(unittest.TestCase):
    """Every wrapper returns None on each availability axis; the eager
    references stay importable and correct on CPU (the oracle contract)."""

    def test_k3_cpu_gate_miss(self):
        hist = torch.randint(0, 40, (3, 5))
        hist[:, 1] = -1
        self.assertIsNone(
            dk.build_dfly_reuse_mask(
                history_indices=hist,
                batch_size=3,
                width=4,
                cache_len=48,
                window=2,
                device="cpu",
            )
        )

    def test_plane_helpers(self):
        self.assertEqual(
            dk.dfly_producer_layers([25, 29, 33, 37, 41]), (25, 29, 33, 37, 41)
        )
        self.assertEqual(
            dk.dfly_draft_topk_planes([25, 29, 33, 37, 41]), (0, 1, 2, 3, 4)
        )
        # dedup: shared index layers share the plane
        self.assertEqual(dk.dfly_producer_layers([25, 29, 25]), (25, 29))
        self.assertEqual(dk.dfly_draft_topk_planes([25, 29, 25]), (0, 1, 0))


class KernelContractFailLoudTest(unittest.TestCase):
    """Mock-seam (patch the gate True): shape/dtype/device/stride contract
    violations raise RuntimeError with HY4_DFLY_KERNEL_* tags — a
    producer bug, never an availability miss."""

    def setUp(self):
        self._gate = dk._can_use_dfly_kernels
        dk._can_use_dfly_kernels = lambda *a, **k: True

    def tearDown(self):
        dk._can_use_dfly_kernels = self._gate

    def test_k3_out_and_hist_fail_loud(self):
        with self.assertRaisesRegex(RuntimeError, "HY4_DFLY_KERNEL_REUSE_MASK_OUT"):
            dk.build_dfly_reuse_mask(
                history_indices=None,
                batch_size=3,
                width=4,
                cache_len=48,
                window=0,
                device=torch.zeros(1).device,
                out=torch.zeros(3, 4, 40, dtype=torch.bool),  # K mismatch
            )
        with self.assertRaisesRegex(RuntimeError, "HY4_DFLY_KERNEL_REUSE_MASK_HIST"):
            dk.build_dfly_reuse_mask(
                history_indices=torch.zeros(2, 5),  # B mismatch
                batch_size=3,
                width=4,
                cache_len=48,
                window=0,
                device=torch.zeros(1).device,
            )


class DispatchWiringTest(unittest.TestCase):
    """CPU dfly.py dispatch pins: kernel lane default on, the eager pin,
    the snapshot plane-map wiring and its guards (semantics UNCHANGED)."""

    def test_flag_default_on(self):
        args = _mini_dfly_args()
        self.assertTrue(args.use_dfly_kernels)
        args = _mini_dfly_args(use_dfly_kernels=False)
        self.assertFalse(args.use_dfly_kernels)

    def test_attention_flag_promotion(self):
        args_off = _mini_dfly_args(use_dfly_kernels=False)
        args_on = _mini_dfly_args(use_dfly_kernels=True)
        lw = _layer_lw(args_off, 0)
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        att_off = Hy4DflyAttention(args_off, lw, 0, Hy4Rope(args_off))
        att_on = Hy4DflyAttention(args_on, lw, 0, Hy4Rope(args_on))
        self.assertFalse(att_off.use_dfly_kernels)
        self.assertTrue(att_on.use_dfly_kernels)

    def test_history_rows_from_snapshots(self):
        args, draft = _make_draft(True)
        snap = torch.randint(0, 8, (2, 3, 4), dtype=torch.int32)
        rows = draft.history_rows_from_snapshots(snap, 3)
        self.assertEqual(len(rows), 2)
        # plane views of the SAME storage (zero-copy)
        self.assertEqual(rows[0].data_ptr(), snap[0].data_ptr())
        self.assertEqual(rows[1].data_ptr(), snap[1].data_ptr())
        # dedup: [5, 5] shares one plane for both layers
        args_dup = _mini_dfly_args(use_dfly_kernels=True, target_index_layers=[5, 5])
        snap_dup = torch.randint(0, 8, (1, 3, 4), dtype=torch.int32)
        _, draft_dup = _make_draft(True, args=args_dup)
        rows_dup = draft_dup.history_rows_from_snapshots(snap_dup, 3)
        self.assertEqual(rows_dup[0].data_ptr(), rows_dup[1].data_ptr())
        # shape guards
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_HISTORY"):
            draft.history_rows_from_snapshots(snap[0], 3)
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_HISTORY"):
            draft.history_rows_from_snapshots(
                torch.randint(0, 8, (3, 3, 4), dtype=torch.int32), 3
            )

    def test_forward_query_both_history_forms_rejected(self):
        args, draft = _make_draft(True)
        emb = torch.randn(2, 4, args.dim)
        pos = torch.arange(4).repeat(2).reshape(2, 4)
        snap = torch.randint(0, 8, (2, 2, 4), dtype=torch.int32)
        rows = [snap[0], snap[1]]
        with self.assertRaisesRegex(ValueError, "HY4_DFLY_HISTORY"):
            draft.forward_query(emb, pos, None, rows, snap)


# ---------------------------------------------------------------------------
# GPU: kernel-vs-eager parity (rtol=0/atol=0 — integers, bit-exact)
# ---------------------------------------------------------------------------

_UNPARSED = unittest.skipUnless(_GPU, "NVIDIA CUDA + triton required")


@_UNPARSED
class ReuseMaskParityTest(unittest.TestCase):
    """K3 vs the module's OWN ``_reuse_mask_eager`` body (bit-exact), the
    real Hy4DflyAttention construction both ways."""

    def _attention(self, window=0, flag=True):
        args = _mini_dfly_args(use_dfly_kernels=flag, context_local_window=window)
        lw = _layer_lw(args, 0, device="cuda")
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        return Hy4DflyAttention(args, lw, 0, Hy4Rope(args))

    def _check(self, B, S, K, window, hist, flag):
        att = self._attention(window=window, flag=flag)
        with torch.inference_mode():
            got = att._reuse_mask(B, S, K, hist, torch.device("cuda"))
            ref = att._reuse_mask_eager(B, S, K, hist, torch.device("cuda"))
        self.assertEqual(tuple(got.shape), (B, 1, S, K))
        if hist is None:
            # the eager None-branch returns a broadcastable [1, 1, S, K];
            # the kernel materializes every B row identically.
            ref = ref.expand(B, 1, S, K)
        self.assertTrue(torch.equal(got, ref), "K3 mask != eager mask")

    def test_mask_matrix(self):
        for window in (0, 4):
            for B, S in ((1, 1), (2, 6), (3, 4)):
                K = 64
                hist = torch.randint(0, K - S - 1, (B, 5), device="cuda")
                hist[:, 1] = -1
                hist[:, 2] = K - S - 1 - window  # the boundary row
                with self.subTest(window=window, B=B, S=S):
                    self._check(B, S, K, window, hist, True)
        # the oracle (None) form: the eager returns a broadcastable
        # [1, 1, S, K]; every kernel row is its materialization.
        for window in (0, 4):
            with self.subTest(window=window, oracle=True):
                self._check(3, 4, 64, window, None, True)

    def test_cache_len_equals_block(self):
        """K == S: the whole cache is the query block (anchor at row 0)."""
        self._check(2, 4, 4, 0, None, True)
        hist = torch.tensor([[0, -1], [-1, 0]], device="cuda")
        self._check(2, 4, 4, 0, hist, True)

    def test_large_history_wide_mask(self):
        """The production shape class: T=2048 history entries over a
        K~4100 cache, B=1, S=6 (the pin's block)."""
        K, S, T = 4100, 6, 2048
        hist = torch.randint(0, K - S, (1, T), device="cuda")
        hist[0, ::7] = -1
        self._check(1, S, K, 0, hist, True)

    def test_mask_capture_replay(self):
        """K3 capture/replay at fixed launch geometry (B/S/K/window are
        launch parameters): refreshed history contents observed, every
        output position rewritten (poison -> exact)."""
        B, S, K, W = 3, 4, 64, 2
        hist = torch.randint(0, K - S, (B, 5), device="cuda")
        hist[:, 1] = -1
        args = _mini_dfly_args(use_dfly_kernels=True, context_local_window=W)
        lw = _layer_lw(args, 0, device="cuda")
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        att = Hy4DflyAttention(args, lw, 0, Hy4Rope(args))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.inference_mode():
                att._reuse_mask(B, S, K, hist, torch.device("cuda"))  # warmup
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    got = att._reuse_mask(B, S, K, hist, torch.device("cuda"))
        torch.cuda.current_stream().wait_stream(stream)
        for step in range(3):
            hist.copy_(torch.randint(0, K - S, (B, 5), device="cuda"))
            hist[:, 1] = -1
            hist[0, 2] = (K - S - 1 - W) if step else 5
            with torch.inference_mode():
                ref = att._reuse_mask_eager(B, S, K, hist, torch.device("cuda"))
                got.fill_(True)  # poison: the replay must rewrite every position
                graph.replay()
                self.assertTrue(torch.equal(got, ref), f"step {step} mask replay")


@_UNPARSED
class DispatchParityTest(unittest.TestCase):
    """The dfly.py seams: attention forward flag-on == flag-off BITWISE and
    propose history_snapshots == plain rows."""

    def _draft_pair(self):
        args = _mini_dfly_args(use_dfly_kernels=False)
        gw = _gw(args, device="cuda")
        lw = [_layer_lw(args, i, device="cuda") for i in range(args.n_layers)]
        on = Hy4DflyDraft(_mini_dfly_args(use_dfly_kernels=True), gw, lw)
        off = Hy4DflyDraft(_mini_dfly_args(use_dfly_kernels=False), gw, lw)
        return args, on, off

    def _seeded_cache(self, args, B, K, S, latent=None, rope=None):
        """A seeded oracle cache, or a CLONE of a given one (the two
        compared forwards must see identical cache CONTENTS)."""
        cache = OracleKVCache()
        if latent is None:
            latent = torch.randn(B, K - S, args.kv_lora_rank, device="cuda")
            rope = torch.randn(B, K - S, args.qk_rope, device="cuda")
        for layer in range(args.n_layers):
            cache.update(layer, latent.clone(), rope.clone())
        return cache

    def _clone_cache(self, cache):
        copy = OracleKVCache()
        copy.latent = {k: v.clone() for k, v in cache.latent.items()}
        copy.rope = {k: v.clone() for k, v in cache.rope.items()}
        return copy

    def test_attention_forward_bitwise(self):
        args, on, off = self._draft_pair()
        B, S, K = 2, 4, 48
        hist = torch.randint(0, K - S, (B, 6), device="cuda")
        hist[:, 1] = -1
        hidden = torch.randn(B, S, args.dim, device="cuda", dtype=torch.float32)
        pos = torch.arange(K - S, K, device="cuda").repeat(B).reshape(B, S)
        cache = self._seeded_cache(args, B, K, S)
        with torch.inference_mode():
            got = on.layers[0].attn(hidden, pos, self._clone_cache(cache), hist)
            ref = off.layers[0].attn(hidden, pos, self._clone_cache(cache), hist)
        self.assertTrue(torch.equal(got, ref))
        # oracle (None) history form
        with torch.inference_mode():
            got = on.layers[0].attn(hidden, pos, self._clone_cache(cache), None)
            ref = off.layers[0].attn(hidden, pos, self._clone_cache(cache), None)
        self.assertTrue(torch.equal(got, ref))
        # bf16 end-to-end through the whole layer (attn + mlp + norms) —
        # bf16 weights/cache pair so every GEMM stays single-dtype
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyLayer
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        args16 = _mini_dfly_args(use_dfly_kernels=False)
        lw16 = {
            k: v.to(torch.bfloat16)
            for k, v in _layer_lw(args16, 0, device="cuda").items()
        }
        layer_on = Hy4DflyLayer(
            _mini_dfly_args(use_dfly_kernels=True), lw16, 0, Hy4Rope(args16)
        )
        layer_off = Hy4DflyLayer(args16, lw16, 0, Hy4Rope(args16))
        cache16 = OracleKVCache()
        cache16.update(
            0,
            torch.randn(B, K - S, args16.kv_lora_rank, device="cuda").to(
                torch.bfloat16
            ),
            torch.randn(B, K - S, args16.qk_rope, device="cuda").to(torch.bfloat16),
        )
        hidden16 = hidden.to(torch.bfloat16)
        with torch.inference_mode():
            got = layer_on(hidden16, pos, self._clone_cache(cache16), hist)
            ref = layer_off(hidden16, pos, self._clone_cache(cache16), hist)
        self.assertTrue(torch.equal(got, ref))

    def test_attention_grad_mode_gate_miss(self):
        """Flag on but grad enabled: gate miss -> eager (identical)."""
        args, on, off = self._draft_pair()
        B, S, K = 2, 4, 48
        hist = torch.randint(0, K - S, (B, 6), device="cuda")
        hidden = torch.randn(B, S, args.dim, device="cuda", dtype=torch.float32)
        pos = torch.arange(K - S, K, device="cuda").repeat(B).reshape(B, S)
        cache = self._seeded_cache(args, B, K, S)
        got = on.layers[0].attn(hidden, pos, self._clone_cache(cache), hist)
        ref = off.layers[0].attn(hidden, pos, self._clone_cache(cache), hist)
        self.assertTrue(torch.equal(got, ref))

    def test_propose_snapshots_eq_rows(self):
        args, on, _ = self._draft_pair()
        B, Q = 2, args.query_width
        ids = torch.full((B, Q), args.mask_token_id, dtype=torch.long, device="cuda")
        ids[:, 0] = torch.tensor([3, 9], device="cuda")
        positions = torch.tensor([10, 40], device="cuda")[:, None] + torch.arange(
            Q, device="cuda"
        )
        target_hidden = torch.randn(B, args.dim, device="cuda")
        lm_head = torch.randn(32, args.dim, device="cuda")
        # raw snapshots: window members + -1s included (the mask filters)
        snap = torch.randint(0, 8, (2, B, 4), device="cuda", dtype=torch.int32)
        snap[0, 0, 2] = -1
        rows = [snap[0], snap[1]]
        with torch.inference_mode():
            got = on.propose(
                ids,
                positions,
                target_hidden,
                lm_head,
                None,
                None,
                history_snapshots=snap,
            )
            ref = on.propose(ids, positions, target_hidden, lm_head, None, rows)
        self.assertTrue(torch.equal(got.draft_tokens, ref.draft_tokens))
        self.assertTrue(torch.equal(got.query_hiddens, ref.query_hiddens))
        self.assertTrue(torch.equal(got.step_confidence, ref.step_confidence))
        self.assertTrue(torch.equal(got.step_logits, ref.step_logits))

    def test_module_imports_stay_cpu_safe(self):
        """The kernels module imports without CUDA initialization; pin active
        dfly_kernels surfaces."""
        self.assertTrue(callable(dk.build_dfly_reuse_mask))
        self.assertTrue(callable(dk.dfly_write_anchor_shards))
        self.assertTrue(callable(dk.dfly_read_anchor_shards))
        self.assertTrue(callable(dk.dfly_propose_preamble))
        self.assertTrue(callable(dk.dfly_dual_rmsnorm_cat))
        self.assertTrue(callable(dk.dfly_slot0_add_rmsnorm_ue8m0))
        self.assertTrue(callable(dk.dfly_norm_add_rmsnorm_ue8m0))


@_UNPARSED
class RuntimeFusedDflyKernelsTest(unittest.TestCase):
    """Parity and CUDA-Graph tests for the fused DFLY decode/commit runtime
    kernels (multi-layer anchor shard I/O, clamp embed, strided dual-RMSNorm,
    slot0+input_ln, post_norm+add+post_ln, direct RoPE cos/sin)."""

    def test_anchor_write_read_multi_layer_bitwise(self):
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels

        dev = torch.device("cuda")
        B, S, D = 4, 6, 3072
        n_layers, shard, seq, n_blocks, width = 5, 640, 16, 32, 8
        row_stride = seq * shard
        pools = [
            torch.zeros(n_blocks * row_stride, dtype=torch.bfloat16, device=dev)
            for _ in range(n_layers)
        ]
        table = torch.arange(B * width, dtype=torch.int32, device=dev).view(B, width)
        starts_i32 = torch.tensor([0, 14, 33, 60], dtype=torch.int32, device=dev)
        feats = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev)
        with torch.inference_mode():
            ok = dfly_kernels.dfly_write_anchor_shards(
                feats,
                starts_i32,
                table,
                pools,
                seq=seq,
                row_stride=row_stride,
                n_blocks=n_blocks,
                shard_elems=shard,
                validate=True,
            )
            self.assertTrue(ok)
            # Read each written offset directly (from_bases=False)
            for off in (0, 2, S - 1):
                got = dfly_kernels.dfly_read_anchor_shards(
                    starts_i32 + off,
                    table,
                    pools,
                    dim=D,
                    shard_elems=shard,
                    seq=seq,
                    row_stride=row_stride,
                    n_blocks=n_blocks,
                    from_bases=False,
                    validate=True,
                )
                self.assertTrue(torch.equal(got, feats[:, off, :]))

            # Read from bases with base == 0 masked to zeros + emitted i64 bounds
            bases = torch.tensor([0, 15, 36, 66], dtype=torch.int32, device=dev)
            got_a, s_i64, e_i64 = dfly_kernels.dfly_read_anchor_shards(
                bases,
                table,
                pools,
                dim=D,
                shard_elems=shard,
                seq=seq,
                row_stride=row_stride,
                n_blocks=n_blocks,
                from_bases=True,
                query_width=S,
                emit_bounds=True,
                validate=True,
            )
            self.assertEqual(s_i64.dtype, torch.int64)
            self.assertEqual(e_i64.dtype, torch.int64)
            self.assertTrue(torch.equal(s_i64, bases.long()))
            self.assertTrue(torch.equal(e_i64, bases.long() + S))
            self.assertTrue(
                torch.equal(got_a[0], torch.zeros(D, dtype=torch.bfloat16, device=dev))
            )
            self.assertTrue(torch.equal(got_a[1], feats[1, 0, :]))
            self.assertTrue(torch.equal(got_a[2], feats[2, 2, :]))
            self.assertTrue(torch.equal(got_a[3], feats[3, 5, :]))

            # Bad block id fails loud when validate=True
            bad_table = table.clone()
            bad_table[1, 0] = -1
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
                dfly_kernels.dfly_write_anchor_shards(
                    feats,
                    torch.zeros(B, dtype=torch.int32, device=dev),
                    bad_table,
                    pools,
                    seq=seq,
                    row_stride=row_stride,
                    n_blocks=n_blocks,
                    shard_elems=shard,
                    validate=True,
                )

    def test_clamp_embed_dual_norm_slot0_and_post_norm_bitwise(self):
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels
        from rtp_llm.models_py.modules.hy4flash.norm_kernels import (
            add_rmsnorm_with_sum,
            dual_rmsnorm_cat,
            rmsnorm_fused,
            rmsnorm_ue8m0,
        )

        dev = torch.device("cuda")
        B, Q, D, V = 4, 6, 3072, 128
        eps = 1e-5
        embed = torch.randn(V, D, dtype=torch.bfloat16, device=dev)
        ids_i32 = torch.tensor(
            [
                [-5, 0, 12, V, V + 9, 3],
                [1, 2, -1, 10, 127, 128],
                [5, 6, 7, 8, 9, 10],
                [0, 127, -99, 50, 51, 52],
            ],
            dtype=torch.int32,
            device=dev,
        )
        with torch.inference_mode():
            got_emb = dfly_kernels.dfly_clamp_embed(ids_i32, embed)
            clamped = torch.where(
                (ids_i32.long() >= 0) & (ids_i32.long() < V),
                ids_i32.long(),
                torch.zeros_like(ids_i32.long()),
            )
            ref_emb = embed[clamped]
            self.assertTrue(torch.equal(got_emb, ref_emb))

            # Strided dual_rmsnorm_cat on embeddings[:, 0, :] at B > 1
            wa = torch.randn(D, dtype=torch.bfloat16, device=dev)
            wb = torch.randn(D, dtype=torch.bfloat16, device=dev)
            anchor = torch.randn(B, D, dtype=torch.bfloat16, device=dev)
            slot0_strided = got_emb[:, 0, :]
            self.assertFalse(slot0_strided.is_contiguous())
            got_cat = dfly_kernels.dfly_dual_rmsnorm_cat(
                slot0_strided, wa, anchor, wb, eps
            )
            ref_cat = dual_rmsnorm_cat(slot0_strided.contiguous(), wa, anchor, wb, eps)
            self.assertTrue(torch.equal(got_cat, ref_cat))

            # Fused gated residual add (bf16)
            gate_bf16 = torch.randn(D, dtype=torch.bfloat16, device=dev)
            fused_delta = torch.randn(B, D, dtype=torch.bfloat16, device=dev)
            got_add = dfly_kernels.dfly_gated_residual_add(
                slot0_strided, gate_bf16, fused_delta
            )
            ref_add = slot0_strided + gate_bf16 * fused_delta
            self.assertTrue(torch.equal(got_add, ref_add))

            # Fused slot0 update + layer-0 input_ln + UE8M0 FP8 (bf16 and fp32 gate)
            ln0 = torch.randn(D, dtype=torch.bfloat16, device=dev)
            for gate_t in (gate_bf16, gate_bf16.float()):
                for inplace in (False, True):
                    emb_in = got_emb.clone()
                    h_got, n_got, q_got, s_got = (
                        dfly_kernels.dfly_slot0_add_rmsnorm_ue8m0(
                            emb_in,
                            fused_delta,
                            gate_t,
                            ln0,
                            eps,
                            return_fp8_ue8m0=True,
                            inplace=inplace,
                        )
                    )
                    ref_h = got_emb.clone()
                    ref_h[:, 0, :] = ref_h[:, 0, :] + gate_t * fused_delta
                    ref_n, ref_q, ref_s = rmsnorm_ue8m0(
                        ref_h, ln0, eps, return_bf16=True
                    )
                    self.assertTrue(torch.equal(h_got, ref_h))
                    self.assertTrue(torch.equal(n_got, ref_n))
                    self.assertTrue(
                        torch.equal(q_got.view(torch.uint8), ref_q.view(torch.uint8))
                    )
                    self.assertTrue(torch.equal(s_got, ref_s))

            # Fused post_proj_norm + residual add + post_ln + UE8M0 FP8
            hidden = torch.randn(B, Q, D, dtype=torch.bfloat16, device=dev)
            o_out = torch.randn(B, Q, D, dtype=torch.bfloat16, device=dev)
            post_norm = torch.randn(D, dtype=torch.bfloat16, device=dev)
            post_ln = torch.randn(D, dtype=torch.bfloat16, device=dev)
            sum_g, _, q_g, s_g = dfly_kernels.dfly_norm_add_rmsnorm_ue8m0(
                hidden,
                o_out,
                post_norm,
                post_ln,
                eps,
                return_fp8_ue8m0=True,
                return_bf16=False,
            )
            attn_ref = rmsnorm_fused(o_out, post_norm, eps)
            sum_r, _, q_r, s_r = add_rmsnorm_with_sum(
                hidden,
                attn_ref,
                post_ln,
                eps,
                return_fp8_ue8m0=True,
                return_bf16=False,
            )
            self.assertTrue(torch.equal(sum_g, sum_r))
            self.assertTrue(torch.equal(q_g.view(torch.uint8), q_r.view(torch.uint8)))
            self.assertTrue(torch.equal(s_g, s_r))

    def test_cos_sin_from_inputs_all_modes_bitwise(self):
        from rtp_llm.models_py.model_desc.hy4flash.dfly_model import (
            _build_mrope_plane_ids,
        )
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels
        from rtp_llm.models_py.modules.hy4flash.paged import _resolve_positions
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        dev = torch.device("cuda")
        args = _mini_dfly_args(qk_rope=64, mrope_section=[12, 10, 10])
        rope = Hy4Rope(args)
        inv = rope._inv_for("indexed_attention", dev)
        plane_ids = _build_mrope_plane_ids(rope.section, dev)
        B, Q = 4, 6
        bases = torch.tensor([0, 17, 1024, 65530], dtype=torch.int32, device=dev)
        with torch.inference_mode():
            # Mode 0: bases only (combo=None)
            c0, s0 = dfly_kernels.dfly_cos_sin_from_inputs(
                None, bases, B, Q, inv, plane_ids
            )
            pos0 = _resolve_positions(None, bases.long(), Q, dev)
            rc0, rs0 = rope.cos_sin(pos0, "indexed_attention")
            self.assertTrue(torch.equal(c0, rc0))
            self.assertTrue(torch.equal(s0, rs0))

            # Mode 1: flat [B * Q] int32
            combo_flat = torch.randint(
                0, 65536, (B * Q,), dtype=torch.int32, device=dev
            )
            c1, s1 = dfly_kernels.dfly_cos_sin_from_inputs(
                combo_flat, bases, B, Q, inv, plane_ids
            )
            pos1 = _resolve_positions(combo_flat, bases.long(), Q, dev)
            rc1, rs1 = rope.cos_sin(pos1, "indexed_attention")
            self.assertTrue(torch.equal(c1, rc1))
            self.assertTrue(torch.equal(s1, rs1))

            # Mode 2: interleaved M-RoPE [3 * B * Q] int32 with distinct planes
            combo_mrope = torch.randint(
                0, 65536, (3 * B * Q,), dtype=torch.int32, device=dev
            )
            c2, s2 = dfly_kernels.dfly_cos_sin_from_inputs(
                combo_mrope, bases, B, Q, inv, plane_ids
            )
            pos2 = _resolve_positions(combo_mrope, bases.long(), Q, dev)
            rc2, rs2 = rope.cos_sin(pos2, "indexed_attention")
            self.assertTrue(torch.equal(c2, rc2))
            self.assertTrue(torch.equal(s2, rs2))

    def test_production_geometry_direct_paged_dfly_cuda_graph(self):
        """Exercise the full production fused DFLY lane end-to-end:
        kv_lora=512, q_lora=512, qk_rope=64, dim=512, n_layers=5, shard=128,
        FP8 UE8M0 projections, fused_qkv_norm_rope_paged_write,
        direct_paged_window_flash_mla, dfly_slot0_add_rmsnorm_ue8m0,
        dfly_norm_add_rmsnorm_ue8m0, _DflyDirectPagedCache, and real CUDA Graph
        capture + live-changing replay (B=2, query_width=6)."""
        dev = torch.device("cuda:0")
        for heads in (4, 32):
            self._run_production_geometry_direct_paged_dfly_cuda_graph(dev, heads)

    def _run_production_geometry_direct_paged_dfly_cuda_graph(self, dev, heads: int):
        from types import SimpleNamespace

        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash.dfly_model import Hy4FlashDflyModel
        from rtp_llm.models_py.modules.hy4flash.dfly import DflyW
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )
        from rtp_llm.utils.model_weight import W

        dargs = _mini_dfly_args(
            n_layers=5,
            num_speculative_tokens=5,
            dim=512,
            heads=heads,
            swa_heads=heads,
            q_lora_rank=512,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            dense_inter_dim=512,
            mrope_section=[12, 10, 10],
            vocab_size=64,
            anchor_shard_elems=128,
            target_kv_layers=[0, 1, 2, 3, 4],
            target_index_layers=[0, 1, 2, 3, 4],
        )

        def _fp8_pair(out_dim, in_dim):
            w = (torch.randn(out_dim, in_dim, device=dev) * 0.04).to(
                torch.float8_e4m3fn
            )
            s = torch.full(
                (out_dim // 128, in_dim // 128), 0.1, dtype=torch.bfloat16, device=dev
            )
            return w, s

        mw = ModelWeights(dargs.n_layers, str(dev), torch.bfloat16)
        mw.global_weights = {
            W.embedding: (torch.randn(64, 512, device=dev) * 0.05).to(torch.bfloat16),
            W.final_ln_gamma: torch.ones(512, dtype=torch.bfloat16, device=dev),
            DflyW.FUSION_EH_PROJ: (torch.randn(512, 1024, device=dev) * 0.03).to(
                torch.bfloat16
            ),
            DflyW.FUSION_ENORM: torch.ones(512, dtype=torch.bfloat16, device=dev),
            DflyW.FUSION_HNORM: torch.ones(512, dtype=torch.bfloat16, device=dev),
            DflyW.FUSION_GATE: (torch.randn(512, device=dev) * 0.2).to(torch.bfloat16),
            DflyW.CORR_GATE_PROJ: (torch.randn(512, 1024, device=dev) * 0.03).to(
                torch.bfloat16
            ),
            DflyW.CORR_UP_PROJ: (torch.randn(512, 1024, device=dev) * 0.03).to(
                torch.bfloat16
            ),
            DflyW.CORR_DOWN_PROJ: (torch.randn(512, 512, device=dev) * 0.03).to(
                torch.bfloat16
            ),
            DflyW.CORR_HIDDEN_NORM: torch.ones(512, dtype=torch.bfloat16, device=dev),
            DflyW.CORR_EMBED_NORM: torch.ones(512, dtype=torch.bfloat16, device=dev),
            DflyW.CONF_WEIGHT: (torch.randn(1, 512, device=dev) * 0.05).to(
                torch.bfloat16
            ),
            DflyW.CONF_BIAS: torch.zeros(1, dtype=torch.bfloat16, device=dev),
        }
        mw.weights = []
        for _ in range(dargs.n_layers):
            qb_w, qb_s = _fp8_pair(heads * 256, 512)
            gt_w, gt_s = _fp8_pair(heads * 256, 512)
            o_w, o_s = _fp8_pair(512, heads * 256)
            w1_w, w1_s = _fp8_pair(512, 512)
            w2_w, w2_s = _fp8_pair(512, 512)
            w3_w, w3_s = _fp8_pair(512, 512)
            mw.weights.append(
                {
                    W.pre_ln_gamma: torch.ones(512, dtype=torch.bfloat16, device=dev),
                    W.post_ln_gamma: torch.ones(512, dtype=torch.bfloat16, device=dev),
                    W.hy4_q_a_w: (torch.randn(512, 512, device=dev) * 0.03).to(
                        torch.bfloat16
                    ),
                    W.mla_q_a_ln_gamma: torch.ones(
                        512, dtype=torch.bfloat16, device=dev
                    ),
                    W.hy4_q_b_w: qb_w,
                    W.hy4_q_b_s: qb_s,
                    W.hy4_kv_a_w: (torch.randn(576, 512, device=dev) * 0.03).to(
                        torch.bfloat16
                    ),
                    W.mla_kv_a_ln_gamma: torch.ones(
                        512, dtype=torch.bfloat16, device=dev
                    ),
                    W.hy4_kv_kc: (torch.randn(heads * 192 * 512, device=dev) * 0.03).to(
                        torch.bfloat16
                    ),
                    W.hy4_kv_vc: (torch.randn(heads * 256 * 512, device=dev) * 0.03).to(
                        torch.bfloat16
                    ),
                    W.hy4_gate_w: gt_w,
                    W.hy4_gate_s: gt_s,
                    W.hy4_o_w: o_w,
                    W.hy4_o_s: o_s,
                    W.hy4_post_proj_norm: torch.ones(
                        512, dtype=torch.bfloat16, device=dev
                    ),
                    W.hy4_attn_sink: torch.zeros(
                        heads, dtype=torch.float32, device=dev
                    ),
                    W.hy4_dense_w1: w1_w,
                    W.hy4_dfly_dense_s1: w1_s,
                    W.hy4_dense_w2: w2_w,
                    W.hy4_dfly_dense_s2: w2_s,
                    W.hy4_dense_w3: w3_w,
                    W.hy4_dfly_dense_s3: w3_s,
                }
            )

        cfg = SimpleNamespace(
            hy4_config={
                "num_hidden_layers": 5,
                "hidden_size": 512,
                "vocab_size": 64,
                "num_attention_heads": heads,
                "num_attention_heads_swa": heads,
                "q_lora_rank": 512,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "v_head_dim": 256,
                "sliding_window": 512,
                "mrope_section": [12, 10, 10],
                "routed_expert_hidden_size": 512,
                "moe_intermediate_size": 512,
                "dfly_num_hidden_layers": 5,
                "dfly_target_kv_layers": [0, 1, 2, 3, 4],
                "dfly_target_index_layer": [0, 1, 2, 3, 4],
                "dfly_target_index_topk": 2048,
                "dfly_mask_token_id": 7,
                "dfly_enable_hidden_correction": True,
                "dfly_mtp_fusion": "slot0",
                "dfly_context_local_window": None,
            },
            attn_config=SimpleNamespace(
                head_num=heads,
                q_lora_rank=512,
                kv_lora_rank=512,
                nope_head_dim=192,
                rope_head_dim=64,
                v_head_dim=256,
                rope_config=SimpleNamespace(index_factor=3),
            ),
            num_layers=5,
            hidden_size=512,
            vocab_size=64,
            layernorm_eps=1e-5,
            expert_num=4,
            moe_k=2,
            n_shared_experts=1,
            moe_inter_size=512,
            routed_scaling_factor=1.0,
            hc_mult=4,
            hc_eps=1e-6,
            gen_num_per_cycle=5,
            is_mtp=True,
            mm_model_config=SimpleNamespace(mm_sep_tokens=[]),
            capture_aux_hidden_layer_ids=(),
            ckpt_path="",
        )

        model = Hy4FlashDflyModel(cfg, None, mw, max_generate_batch_size=4)
        kv_cache = build_paged_test_cache(
            model.dfly_args, tokens_per_block=16, num_blocks=64, device=str(dev)
        )
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=kv_cache)))

        B, W_q = 2, 6
        raw_attn = build_paged_test_attention_inputs(
            [64, 64],
            tokens_per_block=16,
            device=str(dev),
            tags=("hy_kv", "dfly_anchor"),
        )
        pref_dev = torch.tensor([16, 20], dtype=torch.int32, device=dev)
        len_host = torch.full((B,), W_q, dtype=torch.int32)
        attn_map = {
            tag: SimpleNamespace(
                kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                is_prefill=False,
                is_target_verify=True,
                is_cuda_graph=True,
                prefix_lengths=pref_dev,
                prefix_lengths_device=pref_dev,
                input_lengths=len_host,
                sequence_lengths=None,
                sequence_lengths_plus_1_device=None,
                context_parallel_info=None,
                cache_store_inputs=None,
            )
            for tag, e in raw_attn.items()
        }
        in_ids = torch.randint(0, 64, (B * W_q,), dtype=torch.int32, device=dev)
        in_hid = (torch.randn(B * W_q, 512, device=dev) * 0.2).to(torch.bfloat16)
        combo_pos = torch.randint(0, 128, (3 * B * W_q,), dtype=torch.int32, device=dev)
        commit_inp = SimpleNamespace(
            input_ids=in_ids,
            input_hiddens=in_hid,
            combo_position_ids=combo_pos,
            attention_inputs=attn_map,
            multimodal_inputs=None,
        )
        propose_inp = SimpleNamespace(
            input_ids=in_ids,
            input_hiddens=None,
            combo_position_ids=combo_pos,
            attention_inputs=attn_map,
            multimodal_inputs=None,
        )
        # Warmup + capture
        _ = model.forward_commit(commit_inp)
        _ = model.forward_propose(propose_inp)
        torch.cuda.synchronize(dev)

        g_commit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_commit):
            c_out = model.forward_commit(commit_inp).hidden_states
        g_propose = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_propose):
            p_out = model.forward_propose(propose_inp).hidden_states

        for new_pref in ([12, 24], [0, 30]):
            pref_dev.copy_(torch.tensor(new_pref, dtype=torch.int32, device=dev))
            in_ids.copy_(
                torch.randint(0, 64, (B * W_q,), dtype=torch.int32, device=dev)
            )
            in_hid.copy_(
                (torch.randn(B * W_q, 512, device=dev) * 0.2).to(torch.bfloat16)
            )
            combo_pos.copy_(
                torch.randint(0, 128, (3 * B * W_q,), dtype=torch.int32, device=dev)
            )
            g_commit.replay()
            g_propose.replay()
            torch.cuda.synchronize(dev)
            ref_c = model.forward_commit(commit_inp).hidden_states
            ref_p = model.forward_propose(propose_inp).hidden_states
            self.assertTrue(torch.isfinite(p_out.float()).all())
            torch.testing.assert_close(c_out, ref_c, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(p_out, ref_p, rtol=2e-2, atol=2e-2)

            # Also verify parity against PagedHy4Cache + eager reference
            bases_l = pref_dev.long()
            active = bases_l > 0
            anchor = model._read_anchor_shards(
                kv_cache,
                attn_map["dfly_anchor"],
                (bases_l - 1).clamp_min(0),
                graph_mode=True,
            ) * active.view(B, 1).to(torch.bfloat16)
            raw_emb = model._clamp_embed(in_ids.view(B, W_q))
            emb_ref = model.draft.fuse_slot0(raw_emb, anchor)
            from rtp_llm.models_py.modules.hy4flash.paged import _resolve_positions

            pos_ref = _resolve_positions(combo_pos, bases_l, W_q, dev)
            cache_ref = PagedHy4Cache(
                model.dfly_args,
                kv_cache,
                attn_map,
                bases_l,
                W_q,
                dev,
                graph_mode=True,
            )
            with torch.inference_mode():
                if heads == 4:
                    hid_ref = model.draft.forward_query(
                        emb_ref, pos_ref, cache_ref
                    ).reshape(-1, 512)
                    torch.testing.assert_close(p_out, hid_ref, rtol=2e-2, atol=2e-2)
                else:
                    slot0_delta_ref = model.draft.fusion.project(
                        raw_emb[:, 0, :], anchor
                    )
                    snap_ref = model._lookup_topk_snapshots(
                        attn_map["dfly_anchor"], bases_l, B, dev
                    )
                    hid_slot0_ref = model.draft.forward_query(
                        raw_emb,
                        pos_ref,
                        cache_ref,
                        history_snapshots=snap_ref,
                        slot0_fused_delta=slot0_delta_ref,
                    ).reshape(-1, 512)
                    cos_sim = torch.nn.functional.cosine_similarity(
                        p_out.float().reshape(-1),
                        hid_slot0_ref.float().reshape(-1),
                        dim=0,
                    ).item()
                    self.assertGreater(cos_sim, 0.999, f"heads=32 cos_sim={cos_sim}")
                    torch.testing.assert_close(
                        p_out, hid_slot0_ref, rtol=5e-2, atol=0.15
                    )
        g_commit.reset()
        g_propose.reset()

    def test_propose_preamble_and_inplace_norm_bitwise(self):
        """Verify mega-fused dfly_propose_preamble (4 kernels -> 1) is bit-exact
        against the 4 separate kernels across bases / flat / M-RoPE modes, B>1,
        base==0 masking, out-of-range token clamping, validate error, and
        inplace dfly_norm_add_rmsnorm_ue8m0 parity."""
        from rtp_llm.models_py.model_desc.hy4flash.dfly_model import (
            _build_mrope_plane_ids,
        )
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        dev = torch.device("cuda")
        torch.manual_seed(2026)
        B, Q, D, SHARD, L, SEQ, N_BLK = 4, 6, 3072, 640, 5, 64, 16
        V = 128
        embed = torch.randn(V, D, dtype=torch.bfloat16, device=dev)
        pools = tuple(
            torch.randn(N_BLK * SEQ * SHARD, dtype=torch.bfloat16, device=dev)
            for _ in range(L)
        )
        table = torch.tensor(
            [[2, 5, 9], [1, 4, 8], [0, 3, 7], [6, 10, 11]],
            dtype=torch.int32,
            device=dev,
        )
        bases = torch.tensor([0, 1, 64, 130], dtype=torch.int32, device=dev)
        ids = torch.tensor(
            [
                [-5, 3, 128, 7, 999, 0],
                [12, 4, 5, 6, 7, 8],
                [0, 127, -1, 10, 20, 30],
                [50, 60, 70, 80, 90, 100],
            ],
            dtype=torch.int32,
            device=dev,
        )
        enorm = (torch.randn(D, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
        hnorm = (torch.randn(D, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
        eps = 1e-5
        args = _mini_dfly_args()
        rope = Hy4Rope(args)
        inv = rope._inv_for("indexed_attention", dev)
        plane_ids = _build_mrope_plane_ids(rope.section, dev)

        with torch.inference_mode():
            ref_anchor, ref_starts, ref_ends = dfly_kernels.dfly_read_anchor_shards(
                bases,
                table,
                pools,
                dim=D,
                shard_elems=SHARD,
                seq=SEQ,
                row_stride=SEQ * SHARD,
                n_blocks=N_BLK,
                from_bases=True,
                query_width=Q,
                emit_bounds=True,
                validate=False,
            )
            ref_emb = dfly_kernels.dfly_clamp_embed(ids, embed)
            ref_comb = dfly_kernels.dfly_dual_rmsnorm_cat(
                ref_emb[:, 0, :], enorm, ref_anchor, hnorm, eps
            )

            combos = [
                None,
                torch.randint(0, 500, (B * Q,), dtype=torch.int32, device=dev),
                torch.randint(0, 500, (3 * B * Q,), dtype=torch.int32, device=dev),
            ]
            for combo in combos:
                ref_cos, ref_sin = dfly_kernels.dfly_cos_sin_from_inputs(
                    combo, bases, B, Q, inv, plane_ids
                )
                got = dfly_kernels.dfly_propose_preamble(
                    ids_2d=ids,
                    embed=embed,
                    bases=bases,
                    table=table,
                    pools=pools,
                    enorm=enorm,
                    hnorm=hnorm,
                    eps=eps,
                    combo=combo,
                    inv=inv,
                    plane_ids=plane_ids,
                    shard_elems=SHARD,
                    seq=SEQ,
                    row_stride=SEQ * SHARD,
                    n_blocks=N_BLK,
                    validate=True,
                )
                self.assertIsNotNone(got)
                g_emb, g_comb, (g_cos, g_sin), g_starts, g_ends = got
                torch.testing.assert_close(g_emb, ref_emb, rtol=0, atol=0)
                torch.testing.assert_close(g_comb, ref_comb, rtol=0, atol=0)
                torch.testing.assert_close(g_cos, ref_cos, rtol=0, atol=0)
                torch.testing.assert_close(g_sin, ref_sin, rtol=0, atol=0)
                torch.testing.assert_close(g_starts, ref_starts, rtol=0, atol=0)
                torch.testing.assert_close(g_ends, ref_ends, rtol=0, atol=0)

            # Invalid block id triggers RuntimeError when validate=True
            bad_table = table.clone()
            bad_table[2, 0] = N_BLK + 5
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
                dfly_kernels.dfly_propose_preamble(
                    ids_2d=ids,
                    embed=embed,
                    bases=bases,
                    table=bad_table,
                    pools=pools,
                    enorm=enorm,
                    hnorm=hnorm,
                    eps=eps,
                    combo=None,
                    inv=inv,
                    plane_ids=plane_ids,
                    shard_elems=SHARD,
                    seq=SEQ,
                    row_stride=SEQ * SHARD,
                    n_blocks=N_BLK,
                    validate=True,
                )

            # In-place dfly_norm_add_rmsnorm_ue8m0 matches out-of-place bit-for-bit
            h_ref = torch.randn(B, Q, D, dtype=torch.bfloat16, device=dev)
            o_in = torch.randn(B, Q, D, dtype=torch.bfloat16, device=dev)
            pn = (torch.randn(D, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
            pln = (torch.randn(D, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
            s_oop, n_oop, q_oop, sc_oop = dfly_kernels.dfly_norm_add_rmsnorm_ue8m0(
                h_ref,
                o_in,
                pn,
                pln,
                eps,
                return_fp8_ue8m0=True,
                return_bf16=False,
                inplace=False,
            )
            h_inp = h_ref.clone()
            s_inp, n_inp, q_inp, sc_inp = dfly_kernels.dfly_norm_add_rmsnorm_ue8m0(
                h_inp,
                o_in,
                pn,
                pln,
                eps,
                return_fp8_ue8m0=True,
                return_bf16=False,
                inplace=True,
            )
            self.assertIsNone(n_oop)
            self.assertIsNone(n_inp)
            self.assertEqual(s_inp.data_ptr(), h_inp.data_ptr())
            torch.testing.assert_close(s_inp, s_oop, rtol=0, atol=0)
            torch.testing.assert_close(
                q_inp.view(torch.uint8), q_oop.view(torch.uint8), rtol=0, atol=0
            )
            torch.testing.assert_close(sc_inp, sc_oop, rtol=0, atol=0)

    def test_dfly_anchor_kernels_evicted_swa_null_prefix_and_64k_parity(self):
        """SWA-evicted dfly_anchor (-1 prefix blocks up to seq_len=65536) must skip
        null writes/inactive bases cleanly while matching un-evicted kernels bit-exact.
        """
        from rtp_llm.models_py.model_desc.hy4flash.dfly_model import (
            _build_mrope_plane_ids,
        )
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        dev = torch.device("cuda")
        torch.manual_seed(2027)
        B, Q, D, SHARD, L, SEQ = 2, 6, 3072, 640, 5, 128
        seq_64k = 65536
        width_64k = seq_64k // SEQ  # 512 blocks
        n_blocks_ev = 8
        n_blocks_ref = B * width_64k + 2

        pools_ev = tuple(
            torch.zeros(n_blocks_ev * SEQ * SHARD, dtype=torch.bfloat16, device=dev)
            for _ in range(L)
        )
        pools_ref = tuple(
            torch.zeros(n_blocks_ref * SEQ * SHARD, dtype=torch.bfloat16, device=dev)
            for _ in range(L)
        )
        # Row 0: base=0 inactive row with all -1 blocks.
        # Row 1: 65536 tokens, prefix blocks [0..509] evicted (-1), tail [510..511] in pools 1..2.
        tbl_ev = torch.full((B, width_64k), -1, dtype=torch.int32, device=dev)
        tbl_ev[1, -2:] = torch.tensor([1, 2], dtype=torch.int32, device=dev)
        tbl_ref = (
            torch.arange(B * width_64k, dtype=torch.int32, device=dev)
            .view(B, width_64k)
            .contiguous()
        )

        chunk = 512
        start_ev = (
            seq_64k - chunk
        )  # spans both evicted cols [508..509] and active tail [510..511]
        feats = (torch.randn(B, chunk, D, device=dev) * 0.25).to(torch.bfloat16)
        starts = torch.tensor([start_ev, start_ev], dtype=torch.long, device=dev)

        with torch.inference_mode():
            self.assertTrue(
                dfly_kernels.dfly_write_anchor_shards(
                    feats,
                    starts,
                    tbl_ev,
                    pools_ev,
                    seq=SEQ,
                    row_stride=SEQ * SHARD,
                    n_blocks=n_blocks_ev,
                    shard_elems=SHARD,
                    validate=True,
                    allow_null=True,
                )
            )
            self.assertTrue(
                dfly_kernels.dfly_write_anchor_shards(
                    feats,
                    starts,
                    tbl_ref,
                    pools_ref,
                    seq=SEQ,
                    row_stride=SEQ * SHARD,
                    n_blocks=n_blocks_ref,
                    shard_elems=SHARD,
                    validate=True,
                    allow_null=False,
                )
            )

            # Corrupt non-null negative id (-2) and OOB block id still fail loud under allow_null=True.
            bad_ev = tbl_ev.clone()
            bad_ev[1, 0] = -2
            with self.assertRaisesRegex(RuntimeError, "HY4_PAGED_BLOCK_ID"):
                dfly_kernels.dfly_write_anchor_shards(
                    feats[:, :1].contiguous(),
                    torch.zeros(B, dtype=torch.long, device=dev),
                    bad_ev,
                    pools_ev,
                    seq=SEQ,
                    row_stride=SEQ * SHARD,
                    n_blocks=n_blocks_ev,
                    shard_elems=SHARD,
                    validate=True,
                    allow_null=True,
                )

            # Read / propose preamble at bases=[0, 65536] matches un-evicted pool bit-exact.
            V = 128
            embed = (torch.randn(V, D, device=dev) * 0.1).to(torch.bfloat16)
            enorm = torch.ones(D, dtype=torch.bfloat16, device=dev)
            hnorm = torch.ones(D, dtype=torch.bfloat16, device=dev)
            rope = Hy4Rope(_mini_dfly_args())
            inv = rope._inv_for("indexed_attention", dev)
            plane_ids = _build_mrope_plane_ids(rope.section, dev)
            ids = torch.randint(0, V, (B, Q), dtype=torch.int32, device=dev)
            bases = torch.tensor([0, seq_64k], dtype=torch.long, device=dev)

            got_ev = dfly_kernels.dfly_propose_preamble(
                ids_2d=ids,
                embed=embed,
                bases=bases,
                table=tbl_ev,
                pools=pools_ev,
                enorm=enorm,
                hnorm=hnorm,
                eps=1e-5,
                combo=None,
                inv=inv,
                plane_ids=plane_ids,
                shard_elems=SHARD,
                seq=SEQ,
                row_stride=SEQ * SHARD,
                n_blocks=n_blocks_ev,
                validate=True,
            )
            got_ref = dfly_kernels.dfly_propose_preamble(
                ids_2d=ids,
                embed=embed,
                bases=bases,
                table=tbl_ref,
                pools=pools_ref,
                enorm=enorm,
                hnorm=hnorm,
                eps=1e-5,
                combo=None,
                inv=inv,
                plane_ids=plane_ids,
                shard_elems=SHARD,
                seq=SEQ,
                row_stride=SEQ * SHARD,
                n_blocks=n_blocks_ref,
                validate=True,
            )
            self.assertIsNotNone(got_ev)
            self.assertIsNotNone(got_ref)
            for ev_t, ref_t in zip(got_ev[:2], got_ref[:2]):
                torch.testing.assert_close(ev_t, ref_t, rtol=0, atol=0)

    def test_target_to_draft_topk_snapshot_bus_and_ring_cuda_graph(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP required")
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels

        dev = torch.device("cuda", torch.cuda.current_device())
        producers = (25, 29, 33, 37, 41)
        topk = 16
        B, S = 2, 6
        hy_seq, anc_seq = 8, 8
        hy_n_blocks, anc_n_blocks = 32, 32
        hy_stride = 10  # verify stride_slots != seq physical stride translation

        bus = dfly_kernels.register_target_topk_producers(
            dev, producers, topk, active=True, max_batch=8, max_q_len=8, max_n_blocks=32
        )
        ring = dfly_kernels.create_dfly_topk_ring(
            dev, producers, topk, max_slots=anc_n_blocks * anc_seq
        )
        self.assertIsNotNone(bus)
        self.assertIsNotNone(ring)

        # Shared prefix cache across B=2: block 7 holds pages [0, 1] logically? Specifically page 0 -> shared bid 7!
        hy_tbl = torch.tensor(
            [
                [7, 3, 5, 9, 11, 13],
                [7, 4, 6, 8, 12, 14],
            ],
            dtype=torch.int32,
            device=dev,
        )
        anc_tbl = torch.tensor(
            [
                [10, 11, 12, 13, 14, 15],
                [20, 21, 22, 23, 24, 25],
            ],
            dtype=torch.int32,
            device=dev,
        )
        starts = torch.tensor([16, 20], dtype=torch.int64, device=dev)
        ends = starts + S  # [22, 26]

        # Expected logical indices for each (plane, b, q) -> physical hy_kv slots
        exp_logical = torch.full(
            (len(producers), B, S, topk), -1, dtype=torch.int32, device=dev
        )
        exp_logical[:, 0, :, :4] = torch.tensor(
            [0, 9, 15, 16], dtype=torch.int32, device=dev
        )
        exp_logical[:, 1, :, :4] = torch.tensor(
            [3, 10, 17, 19], dtype=torch.int32, device=dev
        )
        # Distinguish query positions w=0..5 + producer planes so rejected-token anchor rollback is tested!
        for p_idx in range(len(producers)):
            for w in range(S):
                exp_logical[p_idx, 0, w, 4] = (p_idx + w) % 16
                exp_logical[p_idx, 1, w, 4] = 8 + ((p_idx + w) % 12)

        def _to_phys(log_row, b_idx):
            pages = log_row // hy_seq
            in_p = log_row % hy_seq
            bids = hy_tbl[b_idx][pages.clamp_min(0)]
            return torch.where(log_row >= 0, bids * hy_stride + in_p, -1).to(
                torch.int32
            )

        step = dfly_kernels.begin_target_topk_step(bus, B, S, ends, starts)
        self.assertEqual(step, (B, S, -1))
        for p_idx, lid in enumerate(producers):
            if p_idx == 2:
                # Test dense shortcut sentinel propagation on plane 2
                dfly_kernels.record_target_topk_layer(
                    bus, lid, ("dense", None), B, S, S, -1
                )
            elif p_idx == 4:
                # Test logical capture path on plane 4
                dfly_kernels.record_target_topk_layer(
                    bus, lid, ("logical", exp_logical[p_idx], None), B, S, S, -1
                )
            else:
                phys_mat = torch.stack(
                    [
                        _to_phys(exp_logical[p_idx, 0], 0),
                        _to_phys(exp_logical[p_idx, 1], 1),
                    ],
                    dim=0,
                )
                tlen = torch.full((B, S), 5, dtype=torch.int32, device=dev)
                # Poison cols >= 5 to verify HAS_LEN clamps properly
                phys_mat[:, :, 5:] = 99
                dfly_kernels.record_target_topk_layer(
                    bus,
                    lid,
                    ("phys", phys_mat, tlen),
                    B,
                    S,
                    S,
                    -1,
                    table=hy_tbl,
                    seq=hy_seq,
                    stride_slots=hy_stride,
                    n_blocks=hy_n_blocks,
                )
        dfly_kernels.finish_target_topk_step(bus)
        dfly_kernels.commit_target_topk_to_ring(
            ring, dev, starts, S, anc_tbl, anc_seq, anc_n_blocks, clear_pending=True
        )

        # Lookup after rejected draft tokens (req0 accepts 2 -> base=starts[0]+2, anchor=starts[0]+1;
        # req1 accepts 6 -> base=starts[1]+6, anchor=starts[1]+5) AND permuted batch [req1, req0]!
        bases_perm = torch.tensor(
            [starts[1] + 6, starts[0] + 2], dtype=torch.int64, device=dev
        )
        anc_tbl_perm = anc_tbl[[1, 0]].contiguous()
        snaps = dfly_kernels.lookup_dfly_history_snapshots(
            ring, dev, bases_perm, anc_tbl_perm, anc_seq, anc_n_blocks
        )
        self.assertEqual(tuple(snaps.shape), (len(producers), B, topk))
        # Row 0 (orig req1, accept=6 => q=5), Row 1 (orig req0, accept=2 => q=1)
        for p_idx in range(len(producers)):
            if p_idx == 2:
                self.assertEqual(int(snaps[p_idx, 0, 0].item()), -2)
                self.assertEqual(int(snaps[p_idx, 1, 0].item()), -2)
            else:
                torch.testing.assert_close(
                    snaps[p_idx, 0], exp_logical[p_idx, 1, 5], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    snaps[p_idx, 1], exp_logical[p_idx, 0, 1], rtol=0, atol=0
                )

        # Verify build_dfly_reuse_mask handles -2 (dense) and -3 (recent) sentinels cleanly
        K_mask = 32
        hist_sent = torch.full((2, topk), -1, dtype=torch.int32, device=dev)
        hist_sent[0, 0] = -2
        hist_sent[1, 0] = -3
        with torch.inference_mode():
            got_sent = dfly_kernels.build_dfly_reuse_mask(
                history_indices=hist_sent,
                batch_size=2,
                width=4,
                cache_len=K_mask,
                window=0,
                device=dev,
            )
            self.assertIsNotNone(got_sent)
            self.assertTrue(
                torch.equal(
                    ~got_sent[0, 0, :28], torch.ones(28, dtype=torch.bool, device=dev)
                )
            )
            self.assertTrue(
                torch.equal(
                    ~got_sent[1, 0, : 28 - topk],
                    torch.zeros(28 - topk, dtype=torch.bool, device=dev),
                )
            )
            self.assertTrue(
                torch.equal(
                    ~got_sent[1, 0, 28 - topk : 28],
                    torch.ones(topk, dtype=torch.bool, device=dev),
                )
            )

        # Verify non-Target commit invalidates reused dfly_anchor slots (-> sentinel -3 miss)
        dfly_kernels.commit_target_topk_to_ring(
            ring, dev, starts, S, anc_tbl, anc_seq, anc_n_blocks, clear_pending=True
        )
        snaps_miss = dfly_kernels.lookup_dfly_history_snapshots(
            ring, dev, bases_perm, anc_tbl_perm, anc_seq, anc_n_blocks
        )
        self.assertTrue((snaps_miss[:, :, 0] == -3).all())

        # CUDA Graph capture + replay of full cycle (publish -> commit -> permuted lookup)
        phys_planes = [
            torch.stack(
                [
                    _to_phys(exp_logical[p_idx, 0], 0),
                    _to_phys(exp_logical[p_idx, 1], 1),
                ],
                dim=0,
            )
            for p_idx in range(len(producers))
        ]
        cg_out = torch.empty((len(producers), B, topk), dtype=torch.int32, device=dev)

        def _run_cg_cycle():
            dfly_kernels.begin_target_topk_step(bus, B, S, ends, starts)
            for p_idx, lid in enumerate(producers):
                dfly_kernels.record_target_topk_layer(
                    bus,
                    lid,
                    ("phys", phys_planes[p_idx], None),
                    B,
                    S,
                    S,
                    -1,
                    table=hy_tbl,
                    seq=hy_seq,
                    stride_slots=hy_stride,
                    n_blocks=hy_n_blocks,
                )
            dfly_kernels.finish_target_topk_step(bus)
            dfly_kernels.commit_target_topk_to_ring(
                ring, dev, starts, S, anc_tbl, anc_seq, anc_n_blocks, clear_pending=True
            )
            cg_out.copy_(
                dfly_kernels.lookup_dfly_history_snapshots(
                    ring, dev, bases_perm, anc_tbl_perm, anc_seq, anc_n_blocks
                )
            )

        _run_cg_cycle()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            _run_cg_cycle()
        # Mutate live device inputs (starts, ends, bases_perm, phys_planes) before replay!
        starts.copy_(torch.tensor([24, 28], dtype=torch.int64, device=dev))
        ends.copy_(starts + S)
        exp_logical[:, 0, 1, 0] = 21
        exp_logical[:, 1, 5, 0] = 27
        for p_idx in range(len(producers)):
            phys_planes[p_idx][0].copy_(_to_phys(exp_logical[p_idx, 0], 0))
            phys_planes[p_idx][1].copy_(_to_phys(exp_logical[p_idx, 1], 1))
        bases_perm.copy_(torch.tensor([28 + 6, 24 + 2], dtype=torch.int64, device=dev))
        cg.replay()
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(cg_out[:, 0], exp_logical[:, 1, 5], rtol=0, atol=0)
        torch.testing.assert_close(cg_out[:, 1], exp_logical[:, 0, 1], rtol=0, atol=0)
        self.assertTrue(bus.frozen)
        self.assertTrue(ring.frozen)

        # Frozen bus & ring must NEVER reallocate or replace underlying CUDA pointers.
        bus_topk_ptr = bus.pending_topk.data_ptr()
        bus_inv_ptr = bus.inv_page_base.data_ptr()
        ring_slot_ptr = ring.slot_to_entry.data_ptr()
        try:
            bus_after = dfly_kernels.register_target_topk_producers(
                dev,
                producers,
                topk,
                active=True,
                max_batch=64,
                max_q_len=16,
                max_n_blocks=70423,
            )
            self.assertIs(bus_after, bus)
            self.assertFalse(dfly_kernels._ensure_bus_capacity(bus, 64, 16, 70423))
            self.assertFalse(dfly_kernels._ensure_ring_slots(ring, anc_seq, 70423))
            self.assertEqual(bus.pending_topk.data_ptr(), bus_topk_ptr)
            self.assertEqual(bus.inv_page_base.data_ptr(), bus_inv_ptr)
            self.assertEqual(ring.slot_to_entry.data_ptr(), ring_slot_ptr)
        finally:
            dfly_kernels._TARGET_TOPK_BUSES.pop(int(dev.index or 0), None)


if __name__ == "__main__":
    unittest.main()
