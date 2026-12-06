"""Hy4-flash iHC kernel tests: fused Triton post-merge / attention-gate
epilogues and Stage-3 PDL/stream-split iHC fusion kernels.
"""

import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash import hc_pre_kernel, ihc_epilogue_kernels
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
from rtp_llm.models_py.modules.hy4flash.hc import Hy4HyperConnection, Hy4HyperHead
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import _hidden, _pos_ids
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    assert_bf16_ulp_bounded as _assert_bf16_ulp_bounded,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_attn_weights as _attn_weights,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_kernel_args as _kernel_args,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    max_abs_diff as _max_abs_diff,
)
from rtp_llm.utils.model_weight import W

_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRITON = False
try:
    import triton  # noqa: F401

    _TRITON = True
except ImportError:
    pass

TOL = dict(rtol=1e-2, atol=1e-2)


def _hc_args(dim=64, hc_mult=4, **kw) -> Hy4Args:
    return Hy4Args(dim=dim, hc_mult=hc_mult, **kw)


def _lw(args, scale=None, device="cpu"):
    n, c = args.hc_mult, args.dim
    torch.manual_seed(0)
    return {
        W.hy4_hc_attn_fn: torch.randn(2 * n, n * c, device=device) * 0.02,
        W.hy4_hc_attn_base: torch.randn(2 * n, device=device) * 0.5,
        W.hy4_hc_attn_scale: (
            torch.randn(2, device=device) * 0.5 if scale is None else scale
        ),
    }


def _gw(args, scale=None, device="cpu"):
    n, c = args.hc_mult, args.dim
    torch.manual_seed(0)
    return {
        W.hy4_hc_head_fn: torch.randn(n, n * c, device=device) * 0.02,
        W.hy4_hc_head_base: torch.randn(n, device=device) * 0.5,
        W.hy4_hc_head_scale: (
            torch.randn(1, device=device) * 0.5 if scale is None else scale
        ),
    }


def _eager_pre_post(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
    magnitude: float,
    n: int = 4,
):
    """Independent transcription of the eager sublayer mixes chain
    (hc.py __call__ + _inv_rms — the HcOracleTest formula, the normative
    statement of the stage-2 contract)."""
    scale = scale.reshape(2)
    flat = (
        streams.flatten(2).float() if streams.dim() == 4 else streams.flatten(1).float()
    )
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    mixes = F.linear(flat, fn) * inv
    pre_b, post_b = base.split(n, dim=-1)
    pre_scale, post_scale = scale.unbind(0)
    pre_logits, post_logits = mixes.split(n, dim=-1)
    pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + hc_eps
    post = magnitude * torch.sigmoid(post_logits * post_scale + post_b) + hc_eps
    return pre, post


def _eager_combine(post, sublayer_out, residual):
    """Independent transcription of the combine oracle (hc.py's eager
    body): fp32 interior, one cast back to the residual dtype."""
    return (
        post.float().unsqueeze(-1) * sublayer_out.float().unsqueeze(-2)
        + residual.float()
    ).to(residual.dtype)


def _eager_head(streams, fn, scale, base, *, norm_eps, hc_eps):
    """Independent transcription of the head eager body (hc.py)."""
    dtype = streams.dtype
    stream_dim = 2 if streams.dim() == 4 else 1
    flat = (streams.flatten(2) if streams.dim() == 4 else streams.flatten(1)).float()
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    mixes = F.linear(flat, fn) * inv
    pre = torch.sigmoid(mixes * scale.float() + base) + hc_eps
    return (pre.unsqueeze(-1) * streams.float()).sum(dim=stream_dim).to(dtype)


def _eager_gate_tail(attn, gate):
    """Independent transcription of the attention eager tail
    (attention.py: sigmoid, mul, transpose+reshape)."""
    b, h, s, v = attn.shape
    gate_sig = torch.sigmoid(gate).transpose(1, 2)
    a = attn * gate_sig
    return a.transpose(1, 2).reshape(b, s, h * v)


# ---------------------------------------------------------------------------
# scale-squeeze acceptance (loader-promoted shapes)
# ---------------------------------------------------------------------------


class HcScaleSqueezeTest(unittest.TestCase):
    def test_connection_accepts_loader_promoted_scale(self):
        args = _hc_args(dim=64)
        lw = _lw(args, scale=torch.randn(2, 1) * 0.5)  # loader delivers [2, 1]
        hc = Hy4HyperConnection(args, lw, "attn")
        self.assertEqual(tuple(hc.scale.shape), (2,))
        torch.manual_seed(0)
        streams = (torch.randn(5, 4, 64) * 0.5).to(torch.bfloat16)
        post, out = hc(streams)
        flat = streams.flatten(1).float()
        mixes = F.linear(flat, hc.fn) * torch.rsqrt(
            flat.square().mean(dim=-1, keepdim=True) + args.norm_eps
        )
        pre_b, post_b = hc.base.split(4, dim=-1)
        pre_scale, post_scale = hc.scale.unbind(0)
        pre_logits, post_logits = mixes.split(4, dim=-1)
        pre_ref = torch.sigmoid(pre_logits * pre_scale + pre_b) + args.hc_eps
        post_ref = (
            args.hc_magnitude * torch.sigmoid(post_logits * post_scale + post_b)
            + args.hc_eps
        )
        out_ref = (
            (pre_ref.unsqueeze(-1) * streams.float()).sum(dim=1).to(torch.bfloat16)
        )
        torch.testing.assert_close(post, post_ref, rtol=0, atol=0)
        torch.testing.assert_close(out, out_ref, rtol=0, atol=0)

    def test_head_accepts_loader_promoted_scale(self):
        args = _hc_args(dim=64)
        gw = _gw(args, scale=torch.randn(1, 1) * 0.5)  # loader delivers [1, 1]
        head = Hy4HyperHead(args, gw)
        self.assertEqual(tuple(head.scale.shape), (1,))
        torch.manual_seed(0)
        streams = (torch.randn(6, 4, 64) * 0.5).to(torch.bfloat16)
        out = head(streams)
        flat = streams.flatten(1).float()
        mixes = F.linear(flat, head.fn) * torch.rsqrt(
            flat.square().mean(dim=-1, keepdim=True) + args.norm_eps
        )
        pre = torch.sigmoid(mixes * head.scale + head.base) + args.hc_eps
        out_ref = (pre.unsqueeze(-1) * streams.float()).sum(dim=1).to(torch.bfloat16)
        torch.testing.assert_close(out, out_ref, rtol=0, atol=0)


class IhcEpilogueGateMissTest(unittest.TestCase):
    """Every gate-miss axis returns None — the eager fallback path the CPU
    oracle tests (and the mini-args hc_mult=2 configs) depend on."""

    def _combine_operands(self, shape=(5, 4, 64), device="cpu"):
        torch.manual_seed(0)
        lead = shape[:-2]
        post = torch.rand(*lead, shape[-2], device=device)
        sub = (torch.randn(*lead, shape[-1], device=device) * 0.5).to(torch.bfloat16)
        residual = (torch.randn(*shape, device=device) * 0.5).to(torch.bfloat16)
        return post, sub, residual

    def test_post_merge_cpu_and_dtype_gate_miss(self):
        post, sub, residual = self._combine_operands()
        self.assertIsNone(ihc_epilogue_kernels.ihc_post_merge(post, sub, residual))
        # fp32 residual fails the bf16 gate; fp32 sub is a contract bug ONLY
        # after the gate passes (CPU here -> plain gate miss)
        self.assertIsNone(
            ihc_epilogue_kernels.ihc_post_merge(post, sub, residual.float())
        )

    def test_post_merge_mult_and_geometry_gate_miss(self):
        # hc_mult=2 (shape[-2] mismatch + hc_mult != 4)
        post, sub, residual = self._combine_operands(shape=(5, 2, 64))
        self.assertIsNone(ihc_epilogue_kernels.ihc_post_merge(post, sub, residual))
        # mini-args geometry: 4*16 = 64 % 256 != 0 (by design, the shared gate)
        post, sub, residual = self._combine_operands(shape=(5, 4, 16))
        self.assertIsNone(ihc_epilogue_kernels.ihc_post_merge(post, sub, residual))

    def test_post_merge_empty_and_grad_gate_miss(self):
        post, sub, residual = self._combine_operands(shape=(0, 4, 64))
        self.assertIsNone(ihc_epilogue_kernels.ihc_post_merge(post, sub, residual))
        post, sub, residual = self._combine_operands()
        with torch.enable_grad():
            self.assertIsNone(ihc_epilogue_kernels.ihc_post_merge(post, sub, residual))

    def _gate_operands(self, shape=(2, 4, 3, 16)):
        torch.manual_seed(0)
        b, h, s, v = shape
        attn = (torch.randn(b, h, s, v) * 0.5).to(torch.bfloat16)
        gate = (torch.randn(b, s, h, v) * 3).to(torch.bfloat16)
        return attn, gate

    def test_gate_mul_cpu_rank_dtype_gate_miss(self):
        attn, gate = self._gate_operands()
        self.assertIsNone(ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate))
        # fp32/fp16 dtypes
        self.assertIsNone(
            ihc_epilogue_kernels.sigmoid_gate_mul(attn.float(), gate.float())
        )
        self.assertIsNone(
            ihc_epilogue_kernels.sigmoid_gate_mul(
                attn.to(torch.float16), gate.to(torch.float16)
            )
        )
        # rank 3
        self.assertIsNone(ihc_epilogue_kernels.sigmoid_gate_mul(attn[0], gate[0]))

    def test_gate_mul_shape_mismatch_gate_miss(self):
        attn, gate = self._gate_operands()
        # gate transposed to [B, H, S, v] — the layout contract is the miss
        self.assertIsNone(
            ihc_epilogue_kernels.sigmoid_gate_mul(
                attn, gate.transpose(1, 2).contiguous()
            )
        )
        # hidden mismatch
        self.assertIsNone(ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate[..., :8]))

    def test_gate_mul_empty_and_grad_gate_miss(self):
        attn, gate = self._gate_operands(shape=(0, 4, 3, 16))
        self.assertIsNone(ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate))
        attn, gate = self._gate_operands()
        with torch.enable_grad():
            self.assertIsNone(ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_cuda_gate_miss_axes(self):
        post, sub, residual = self._combine_operands(shape=(2, 3, 4, 64), device="cuda")
        with torch.enable_grad():
            self.assertIsNone(ihc_epilogue_kernels.ihc_post_merge(post, sub, residual))
        # non-contiguous residual (sliced lead keeps the trailing (4, dim))
        batched = (torch.randn(2, 6, 4, 64, device="cuda") * 0.5).to(torch.bfloat16)
        noncontig = batched[:, ::2]
        self.assertFalse(noncontig.is_contiguous())
        with torch.inference_mode():
            self.assertIsNone(ihc_epilogue_kernels.ihc_post_merge(post, sub, noncontig))
        # gate-mul axes on CUDA: grad, non-contiguous, mismatched layout
        attn, gate = self._gate_operands(shape=(2, 4, 3, 16))
        attn, gate = attn.to("cuda"), gate.to("cuda")
        with torch.enable_grad():
            self.assertIsNone(ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate))
        noncontig_attn = attn.transpose(1, 2)  # [B, S, H, v] view — not the contract
        self.assertFalse(noncontig_attn.is_contiguous())
        with torch.inference_mode():
            self.assertIsNone(
                ihc_epilogue_kernels.sigmoid_gate_mul(noncontig_attn, gate)
            )


# ---------------------------------------------------------------------------
# CPU mock-seam dispatch/wiring tests (gates + Triton launch seams patched)
# ---------------------------------------------------------------------------


class IhcEpilogueSeamTest(unittest.TestCase):
    """Seam tests with the availability gates and the Triton launches
    patched — CPU-safe, no CUDA, no triton (the stage-1/stage-2 mock
    patterns)."""

    def setUp(self):
        import rtp_llm.models_py.modules.hy4flash._utils as hy4_utils

        self._utils_gate = hy4_utils._can_use_ihc
        hy4_utils._can_use_ihc = lambda t, hc_mult: True
        try:
            self._epi_gate = ihc_epilogue_kernels._can_use_ihc
            self._has_epi_gate = True
        except AttributeError:
            self._epi_gate = None
            self._has_epi_gate = False
        if self._has_epi_gate:
            ihc_epilogue_kernels._can_use_ihc = lambda t, hc_mult: True
        self._gate_mul = ihc_epilogue_kernels._can_use_gate_mul
        self._launch_post = ihc_epilogue_kernels._launch_ihc_post
        self._launch_gate = ihc_epilogue_kernels._launch_sigmoid_gate_mul

    def tearDown(self):
        import rtp_llm.models_py.modules.hy4flash._utils as hy4_utils

        hy4_utils._can_use_ihc = self._utils_gate
        if self._has_epi_gate:
            ihc_epilogue_kernels._can_use_ihc = self._epi_gate
        ihc_epilogue_kernels._can_use_gate_mul = self._gate_mul
        ihc_epilogue_kernels._launch_ihc_post = self._launch_post
        ihc_epilogue_kernels._launch_sigmoid_gate_mul = self._launch_gate

    def _post_operands(self, shape=(2, 3, 4, 64)):
        torch.manual_seed(0)
        lead = shape[:-2]
        post = torch.rand(*lead, shape[-2])
        sub = (torch.randn(*lead, shape[-1]) * 0.5).to(torch.bfloat16)
        residual = (torch.randn(*shape) * 0.5).to(torch.bfloat16)
        return post, sub, residual

    def test_post_merge_in_place_and_view_wiring(self):
        """THE in-place pin: the kernel's y target IS the residual storage
        (same data_ptr — a metadata-only view, never a copy), the flat
        [tokens, ...] shapes are right, and the launch carries
        enable_fp_fusion=False (load-bearing for bit-exactness: an FMA
        contraction skips the fp32 product's rounding before the add)."""

        def fake_launch(
            out2d,
            res3d,
            post2d,
            y3d,
            *,
            tokens,
            hidden,
            hc_mult,
            block,
            enable_fp_fusion,
        ):
            captured.update(
                y_is_res=y3d is res3d,
                y_ptr=y3d.data_ptr(),
                res_ptr=res3d.data_ptr(),
                out_shape=tuple(out2d.shape),
                out_ptr=out2d.data_ptr(),
                res_shape=tuple(res3d.shape),
                post_shape=tuple(post2d.shape),
                post_ptr=post2d.data_ptr(),
                tokens=tokens,
                hidden=hidden,
                hc_mult=hc_mult,
                block=block,
                fp_fusion=enable_fp_fusion,
            )
            # uphold the seam contract: fill y with the eager oracle
            y3d.copy_(_eager_combine(post2d, out2d, res3d))

        captured = {}
        post, sub, residual = self._post_operands(shape=(2, 3, 4, 64))
        # reference BEFORE the call: the seam fill overwrites residual
        expected = _eager_combine(post, sub, residual.clone())
        ihc_epilogue_kernels._launch_ihc_post = fake_launch
        got = ihc_epilogue_kernels.ihc_post_merge(post, sub, residual)
        self.assertIs(got, residual, "the wrapper must return the residual buffer")
        self.assertTrue(captured["y_is_res"], "y must be the residual view itself")
        self.assertEqual(captured["y_ptr"], residual.data_ptr())  # zero-copy view
        self.assertEqual(captured["res_ptr"], residual.data_ptr())
        self.assertEqual(captured["out_ptr"], sub.data_ptr())  # zero-copy view
        self.assertEqual(captured["post_ptr"], post.data_ptr())  # zero-copy view
        self.assertEqual(captured["out_shape"], (6, 64))  # 4-D lead flattened
        self.assertEqual(captured["res_shape"], (6, 4, 64))
        self.assertEqual(captured["post_shape"], (6, 4))
        self.assertEqual(captured["tokens"], 6)
        self.assertEqual(captured["hidden"], 64)
        self.assertEqual(captured["hc_mult"], 4)
        self.assertEqual(captured["block"], 1024)  # the reference BLOCK_D
        self.assertIs(captured["fp_fusion"], False)  # THE FMA pin
        # the seam-contract fill made the in-place result equal the oracle
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_post_merge_triton_unavailable_fail_loud(self):
        """A CUDA machine without triton is a contract failure once the
        gate passed (the caller opted in), never a silent eager fallback."""
        post, sub, residual = self._post_operands(shape=(5, 4, 64))
        real_flag = ihc_epilogue_kernels._HAS_TRITON
        ihc_epilogue_kernels._HAS_TRITON = False
        try:
            with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_POST_TRITON"):
                ihc_epilogue_kernels.ihc_post_merge(post, sub, residual)
        finally:
            ihc_epilogue_kernels._HAS_TRITON = real_flag

    def test_post_merge_failure_chained_runtime_error(self):
        def boom(*args, **kwargs):
            raise ValueError("jit boom")

        ihc_epilogue_kernels._launch_ihc_post = boom
        post, sub, residual = self._post_operands(shape=(5, 4, 64))
        with self.assertRaises(RuntimeError) as ctx:
            ihc_epilogue_kernels.ihc_post_merge(post, sub, residual)
        # chained, not swallowed; tag + cause inlined + shape context
        self.assertIsInstance(ctx.exception.__cause__, ValueError)
        self.assertIn("HY4_IHC_EPI_POST_LAUNCH", str(ctx.exception))
        self.assertIn("cause=ValueError: jit boom", str(ctx.exception))
        self.assertIn("shape=(5, 4, 64)", str(ctx.exception))

    def test_post_merge_contract_fail_loud(self):
        """Producer bugs raise loud HY4_IHC_EPI_POST_* RuntimeErrors —
        never silent gate-miss fallbacks, never silent mis-reads (the
        kernel indexes raw flat offsets)."""
        post, sub, residual = self._post_operands(shape=(5, 4, 64))
        with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_POST_DTYPE"):
            ihc_epilogue_kernels.ihc_post_merge(post, sub.float(), residual)
        with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_POST_CONTIG"):
            wide = (torch.randn(5, 128) * 0.5).to(torch.bfloat16)
            ihc_epilogue_kernels.ihc_post_merge(post, wide[:, :64], residual)
        with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_POST_MIX_DTYPE"):
            ihc_epilogue_kernels.ihc_post_merge(post.to(torch.bfloat16), sub, residual)
        with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_POST_MIX_CONTIG"):
            wide_post = torch.rand(5, 8)
            ihc_epilogue_kernels.ihc_post_merge(wide_post[:, :4], sub, residual)
        with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_POST_LEAD"):
            # sublayer lead (6,) vs residual lead (5,)
            sub6 = (torch.randn(6, 64) * 0.5).to(torch.bfloat16)
            ihc_epilogue_kernels.ihc_post_merge(post, sub6, residual)
        with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_POST_MIX_SHAPE"):
            ihc_epilogue_kernels.ihc_post_merge(torch.rand(5, 3), sub, residual)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_post_merge_device_fail_loud(self):
        post, sub, residual = self._post_operands(shape=(5, 4, 64))
        residual = residual.to("cuda")
        with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_POST_DEVICE"):
            with torch.inference_mode():
                ihc_epilogue_kernels.ihc_post_merge(post, sub, residual)

    def _gate_operands(self, shape=(2, 4, 3, 16)):
        torch.manual_seed(0)
        b, h, s, v = shape
        attn = (torch.randn(b, h, s, v) * 0.5).to(torch.bfloat16)
        gate = (torch.randn(b, s, h, v) * 3).to(torch.bfloat16)
        return attn, gate

    def test_gate_mul_wiring_and_rounding_pin(self):
        """THE rounding pin: the launch must carry round_sigmoid=True (the
        double-rounding chain of the eager pair — SGLang's optional flag
        hard-set our way; a flip is silent at family tolerance). Also pins
        the fresh token-major [B, S, H*v] output allocation, the S/heads/
        head_dim/hidden mapping and the BLOCK_H heuristic."""

        def fake_launch(
            out,
            attn,
            gate,
            *,
            S,
            tokens,
            heads,
            head_dim,
            hidden,
            block,
            round_sigmoid,
            attn_sB,
            attn_sH,
            attn_sS,
        ):
            captured.update(
                out_shape=tuple(out.shape),
                out_dtype=out.dtype,
                out_ptr=out.data_ptr(),
                attn_ptr=attn.data_ptr(),
                gate_ptr=gate.data_ptr(),
                S=S,
                tokens=tokens,
                heads=heads,
                head_dim=head_dim,
                hidden=hidden,
                block=block,
                round_sigmoid=round_sigmoid,
            )
            # uphold the seam contract: fill out with the eager tail
            out.copy_(_eager_gate_tail(attn, gate))

        captured = {}
        ihc_epilogue_kernels._can_use_gate_mul = lambda a, g: True
        ihc_epilogue_kernels._launch_sigmoid_gate_mul = fake_launch
        attn, gate = self._gate_operands(shape=(2, 4, 3, 16))
        got = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
        self.assertIsNotNone(got)
        self.assertIs(captured["round_sigmoid"], True)  # THE rounding pin
        self.assertEqual(captured["out_shape"], (2, 3, 4 * 16))  # token-major
        self.assertEqual(captured["out_dtype"], torch.bfloat16)
        self.assertNotEqual(captured["out_ptr"], captured["attn_ptr"])  # fresh
        self.assertNotEqual(captured["out_ptr"], captured["gate_ptr"])
        self.assertEqual(captured["S"], 3)
        self.assertEqual(captured["tokens"], 6)
        self.assertEqual(captured["heads"], 4)
        self.assertEqual(captured["head_dim"], 16)
        self.assertEqual(captured["hidden"], 64)
        self.assertEqual(captured["block"], 1024)  # tokens < 1024 heuristic
        torch.testing.assert_close(got, _eager_gate_tail(attn, gate), rtol=0, atol=0)

        # the wide-block branch of the heuristic (tokens >= 1024)
        attn_b, gate_b = self._gate_operands(shape=(2, 4, 600, 16))
        ihc_epilogue_kernels.sigmoid_gate_mul(attn_b, gate_b)
        self.assertEqual(captured["block"], 2048)
        self.assertEqual(captured["tokens"], 1200)

    def test_gate_mul_triton_unavailable_and_chained_error(self):
        attn, gate = self._gate_operands()
        real_flag = ihc_epilogue_kernels._HAS_TRITON
        ihc_epilogue_kernels._can_use_gate_mul = lambda a, g: True
        ihc_epilogue_kernels._HAS_TRITON = False
        try:
            with self.assertRaisesRegex(RuntimeError, "HY4_IHC_EPI_GATE_TRITON"):
                ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
        finally:
            ihc_epilogue_kernels._HAS_TRITON = real_flag

        def boom(*args, **kwargs):
            raise ValueError("jit boom")

        ihc_epilogue_kernels._launch_sigmoid_gate_mul = boom
        with self.assertRaises(RuntimeError) as ctx:
            ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
        self.assertIsInstance(ctx.exception.__cause__, ValueError)
        self.assertIn("HY4_IHC_EPI_GATE_LAUNCH", str(ctx.exception))
        self.assertIn("cause=ValueError: jit boom", str(ctx.exception))
        self.assertIn("shape=(2, 4, 3, 16)", str(ctx.exception))


# ---------------------------------------------------------------------------
# hc.py dispatch: flag promotion, gate miss -> eager (bit-identical),
# kernel hit -> adapter result verbatim, flag-off keeps the stage-1 route
# ---------------------------------------------------------------------------


class HcEpilogueDispatchTest(unittest.TestCase):
    def test_combine_gate_miss_eager_bit_identical(self):
        """CPU gate miss keeps the eager fp32 body byte-identical."""
        torch.manual_seed(0)
        post = torch.rand(2, 3, 4)
        sub = (torch.randn(2, 3, 64) * 0.5).to(torch.bfloat16)
        residual = (torch.randn(2, 3, 4, 64) * 0.5).to(torch.bfloat16)
        ref = _eager_combine(post, sub, residual)
        torch.testing.assert_close(
            Hy4HyperConnection.combine(post, sub, residual.clone()), ref, rtol=0, atol=0
        )

    def test_combine_uses_triton_or_eager_fallback(self):
        """Triton hit uses the adapter's return value verbatim; Triton miss
        (None) falls through to the eager fp32 body bit-identically."""
        torch.manual_seed(0)
        post = torch.rand(2, 3, 4)
        sub = (torch.randn(2, 3, 64) * 0.5).to(torch.bfloat16)
        residual = (torch.randn(2, 3, 4, 64) * 0.5).to(torch.bfloat16)
        sentinel = residual.clone()
        old_merge = ihc_epilogue_kernels.ihc_post_merge
        try:
            ihc_epilogue_kernels.ihc_post_merge = lambda p, s, r, hc_mult=4: sentinel
            got = Hy4HyperConnection.combine(post, sub, residual)
            self.assertIs(got, sentinel)
            ihc_epilogue_kernels.ihc_post_merge = lambda p, s, r, hc_mult=4: None
            ref = _eager_combine(post, sub, residual.clone())
            torch.testing.assert_close(
                Hy4HyperConnection.combine(post, sub, residual), ref, rtol=0, atol=0
            )
        finally:
            ihc_epilogue_kernels.ihc_post_merge = old_merge

    def test_head_gate_miss_eager_bit_identical(self):
        """CPU gate miss: the reordered eager body is byte-identical to
        the independent transcription (rtol=0/atol=0)."""
        args = _hc_args(dim=64, norm_eps=1e-5, hc_eps=1e-6)
        head = Hy4HyperHead(args, _gw(args, scale=torch.randn(1, 1) * 0.5))
        torch.manual_seed(0)
        streams = (torch.randn(2, 3, 4, 64) * 0.5).to(torch.bfloat16)
        ref = _eager_head(
            streams,
            head.fn,
            head.scale,
            head.base,
            norm_eps=args.norm_eps,
            hc_eps=args.hc_eps,
        )
        torch.testing.assert_close(head(streams), ref, rtol=0, atol=0)

    def test_hyper_head_4d_and_loader_promoted_scale(self):
        """[B, S, N, C] form with the loader-promoted [1, 1] scale — the
        reorder keeps the 4-D eager body bit-identical too."""
        args = _hc_args(dim=64)
        head = Hy4HyperHead(args, _gw(args, scale=torch.randn(1, 1) * 0.5))
        self.assertEqual(tuple(head.scale.shape), (1,))
        torch.manual_seed(0)
        streams = (torch.randn(2, 3, 4, 64) * 0.5).to(torch.bfloat16)
        ref = _eager_head(
            streams,
            head.fn,
            head.scale,
            head.base,
            norm_eps=args.norm_eps,
            hc_eps=args.hc_eps,
        )
        torch.testing.assert_close(head(streams), ref, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# attention.py dispatch: the sigmoid-mul arm in the EAGER tail only
# ---------------------------------------------------------------------------


class AttentionEpilogueDispatchTest(unittest.TestCase):
    def _module(self, device="cpu"):
        args = _kernel_args()
        lw = _attn_weights(args, device=device)
        return args, Hy4GatedMla(args, lw, 0, Hy4Rope(args))

    def test_seam_engages_and_wires(self):
        """CPU gate miss falls back to eager; when sigmoid_gate_mul hits, the
        seam receives contiguous head-major attn and token-major gate and
        reproduces the eager output bitwise."""
        args, mod = self._module()
        hidden = _hidden(args, 2, 5, "cpu")
        pos = _pos_ids(2, 5, "cpu")
        with torch.inference_mode():
            out_off = mod(hidden, pos)
        captured = {}

        def fake_mul(attn, gate):
            captured["attn_shape"] = tuple(attn.shape)
            captured["attn_dtype"] = attn.dtype
            captured["attn_contig"] = attn.is_contiguous()
            captured["gate_shape"] = tuple(gate.shape)
            captured["gate_dtype"] = gate.dtype
            return _eager_gate_tail(attn, gate)

        old = ihc_epilogue_kernels.sigmoid_gate_mul
        ihc_epilogue_kernels.sigmoid_gate_mul = fake_mul
        try:
            with torch.inference_mode():
                out_on = mod(hidden, pos)
        finally:
            ihc_epilogue_kernels.sigmoid_gate_mul = old
        self.assertEqual(captured["attn_shape"], (2, 64, 5, 96))
        self.assertEqual(captured["attn_dtype"], torch.bfloat16)
        self.assertTrue(captured["attn_contig"])
        self.assertEqual(captured["gate_shape"], (2, 5, 64, 96))
        self.assertEqual(captured["gate_dtype"], torch.bfloat16)
        self.assertTrue(torch.equal(out_on, out_off))


# ---------------------------------------------------------------------------
# GPU kernel-vs-eager parity
# ---------------------------------------------------------------------------


@unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
class IhcEpilogueKernelParityTest(unittest.TestCase):
    def _post_operands(self, shape, seed=0):
        torch.manual_seed(seed)
        lead = shape[:-2]
        post = torch.rand(*lead, shape[-2], device="cuda")
        sub = (torch.randn(*lead, shape[-1], device="cuda") * 0.5).to(torch.bfloat16)
        residual = (torch.randn(*shape, device="cuda") * 0.5).to(torch.bfloat16)
        return post, sub, residual

    def _check_post_parity(self, shape, seed=0, atol=0):
        post, sub, residual = self._post_operands(shape, seed=seed)
        # reference BEFORE the call: the kernel overwrites residual in place
        ref = _eager_combine(post, sub, residual.clone())
        with torch.inference_mode():
            got = ihc_epilogue_kernels.ihc_post_merge(post, sub, residual)
        self.assertIsNotNone(got, f"gate unexpectedly missed for {shape}")
        self.assertIs(got, residual)  # in-place: the returned buffer IS residual
        self.assertEqual(tuple(got.shape), shape)
        torch.testing.assert_close(got, ref, rtol=0, atol=atol)
        return got

    def test_post_merge_kernel_vs_eager_bit_exact(self):
        # dim=64 and the production dim=3072; 3-D and 4-D leads
        for shape in ((7, 4, 64), (2, 3, 4, 64), (4, 1, 4, 64)):
            self._check_post_parity(shape, seed=hash(shape) % 1000)
        # BIT-EXACT at the production dim too: reduction-free fp32, FMA
        # disabled, one output cast — deterministic on a FIXED compilation.
        self._check_post_parity((4, 1, 4, 3072), seed=11)

    def test_post_merge_production_dim(self):
        # The big-span 4-D production shape (B1 x S33) can differ from the
        # eager oracle by ONE fp32 ulp on a handful of elements across
        # ARCHITECTURES (measured: 3/405504 at 3.8e-6 on the SM89 CI pool
        # vs bit-exact on the local compile) — the kernel is pure
        # elementwise fp32 with FMA disabled, so this is the last-ulp
        # product-rounding difference of a different ptxas, not a semantic
        # gap. Pinned with a one-fp32-ulp bound (~4e-6 at these
        # magnitudes); every constructible-exact case stays atol=0 above.
        got = self._check_post_parity((1, 33, 4, 3072), seed=12, atol=4e-6)
        self.assertGreater(got.float().abs().mean().item(), 0.1)

    def test_post_merge_in_place_vs_fresh_buffer(self):
        """Read-before-write proof (the dsv4 in-place-vs-fresh precedent):
        the same kernel writing into a fresh clone vs aliasing the
        residual must be bit-identical."""
        post, sub, residual = self._post_operands((6, 4, 128), seed=5)
        fresh = residual.clone()
        alias = residual.clone()
        with torch.inference_mode():
            ihc_epilogue_kernels._launch_ihc_post(
                sub.view(6, 128),
                fresh.view(6, 4, 128),
                post.view(6, 4),
                fresh.view(6, 4, 128),
                tokens=6,
                hidden=128,
                hc_mult=4,
                block=1024,
                enable_fp_fusion=False,
            )
            ihc_epilogue_kernels._launch_ihc_post(
                sub.view(6, 128),
                alias.view(6, 4, 128),
                post.view(6, 4),
                alias.view(6, 4, 128),
                tokens=6,
                hidden=128,
                hc_mult=4,
                block=1024,
                enable_fp_fusion=False,
            )
        torch.testing.assert_close(alias, fresh, rtol=0, atol=0)

    def test_post_merge_deterministic(self):
        post, sub, residual = self._post_operands((2, 3, 4, 64), seed=7)
        with torch.inference_mode():
            got1 = ihc_epilogue_kernels.ihc_post_merge(post, sub, residual.clone())
            got2 = ihc_epilogue_kernels.ihc_post_merge(post, sub, residual.clone())
        self.assertTrue(torch.equal(got1, got2))

    def test_capture_replay_post_merge(self):
        """Graph-safety: warm up (first-call JIT precedes capture), capture
        on FIXED buffers, refresh the contents, replay — the in-place
        output must track the refreshed inputs. The reference takes a
        PRE-REPLAY clone (replay overwrites the residual in place)."""
        shape = (2, 13, 4, 64)
        post, sub, residual = self._post_operands(shape)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.inference_mode():
                ihc_epilogue_kernels.ihc_post_merge(post, sub, residual, hc_mult=4)
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode():
                merged = ihc_epilogue_kernels.ihc_post_merge(
                    post, sub, residual, hc_mult=4
                )
        self.assertIs(merged, residual)

        for round_idx in range(3):
            post.copy_(torch.rand(*post.shape, device="cuda"))
            sub.copy_((torch.randn(*sub.shape, device="cuda") * 0.5).to(torch.bfloat16))
            residual.copy_(
                (torch.randn(*shape, device="cuda") * 0.5).to(torch.bfloat16)
            )
            res_in = residual.clone()  # BEFORE replay
            graph.replay()
            torch.cuda.synchronize()
            ref = _eager_combine(post, sub, res_in)
            torch.testing.assert_close(
                merged,
                ref,
                rtol=0,
                atol=0,
                msg=f"replay round {round_idx} must track the refreshed inputs",
            )

    def _gate_operands(self, shape, seed=0, gate_scale=3.0):
        torch.manual_seed(seed)
        b, h, s, v = shape
        attn = (torch.randn(b, h, s, v, device="cuda") * 0.5).to(torch.bfloat16)
        gate = (torch.randn(b, s, h, v, device="cuda") * gate_scale).to(torch.bfloat16)
        return attn, gate

    def _check_gate_parity(self, shape, seed=0):
        attn, gate = self._gate_operands(shape, seed=seed)
        ref = _eager_gate_tail(attn, gate)
        with torch.inference_mode():
            got = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
        self.assertIsNotNone(got, f"gate unexpectedly missed for {shape}")
        self.assertEqual(tuple(got.shape), (shape[0], shape[2], shape[1] * shape[3]))
        self.assertEqual(got.dtype, torch.bfloat16)
        # family TOL (hard) ...
        torch.testing.assert_close(got, ref, **TOL)
        # ... then the bit-equality TARGET with the documented relaxation:
        # zero measured mismatches on SM89 (2M+16.7M elements); if a
        # pool's libdevice sigmoid differs in the last ulp, every flipped
        # element is bounded to ~one bf16 output ulp (see the module
        # docstring) — anything beyond that is a wiring error.
        if not torch.equal(got, ref):
            mism = got != ref
            self.assertLess(
                mism.float().mean().item(),
                1e-4,
                "sigmoid-mul mismatch fraction beyond the last-ulp relaxation",
            )
            _assert_bf16_ulp_bounded(self, got, ref)
        self.assertLess(_max_abs_diff(got, ref), 1e-2)
        return got

    def test_gate_mul_kernel_vs_eager(self):
        # small geometry (H=4, v=16 -> hidden 64: the masked BLOCK_H),
        # decode and prefill scales, production head geometry
        for shape in ((2, 4, 3, 16), (2, 4, 5, 16), (4, 32, 1, 256), (2, 64, 7, 96)):
            self._check_gate_parity(shape, seed=hash(shape) % 1000)

    def test_gate_mul_prefill_production_width(self):
        # B4 x S512, indexed 8192 and sliding 16384 widths (the A/B shapes)
        self._check_gate_parity((4, 32, 512, 256), seed=21)
        self._check_gate_parity((4, 64, 512, 256), seed=22)

    def test_gate_mul_exact_case_bit_exact(self):
        """atol=0 pin on exactly-representable operands: gate = 0 makes
        sigmoid(0) = 0.5 on ANY implementation and 0.5 is bf16-exact, so
        both sides compute attn * 0.5 exactly (bf16 halving is exponent
        arithmetic) and round once — bit-identical by construction. Pins
        the layout mapping (head-major attn read, token-major gate read
        and write) at the bit level: any offset/stride error lands here."""
        for shape in ((2, 4, 3, 16), (4, 32, 1, 256), (2, 8, 13, 64)):
            torch.manual_seed(0)
            b, h, s, v = shape
            attn = (torch.randn(b, h, s, v, device="cuda") * 0.5).to(torch.bfloat16)
            gate = torch.zeros(b, s, h, v, device="cuda", dtype=torch.bfloat16)
            ref = _eager_gate_tail(attn, gate)
            with torch.inference_mode():
                got = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
            self.assertIsNotNone(got, f"gate unexpectedly missed for {shape}")
            torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_gate_mul_deterministic(self):
        attn, gate = self._gate_operands((2, 3, 4, 16), seed=7)
        with torch.inference_mode():
            got1 = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
            got2 = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
        self.assertTrue(torch.equal(got1, got2))

    def test_capture_replay_gate_mul(self):
        """Graph-safety: capture on FIXED buffers, refresh attn AND gate
        contents, replay — the output must track the refreshed inputs."""
        b, h, s, v = 2, 8, 13, 64
        attn, gate = self._gate_operands((b, h, s, v))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.inference_mode():
                ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode():
                out = ihc_epilogue_kernels.sigmoid_gate_mul(attn, gate)

        for round_idx in range(3):
            attn.copy_(
                (torch.randn(b, h, s, v, device="cuda") * 0.5).to(torch.bfloat16)
            )
            gate.copy_((torch.randn(b, s, h, v, device="cuda") * 3).to(torch.bfloat16))
            graph.replay()
            torch.cuda.synchronize()
            ref = _eager_gate_tail(attn, gate)
            torch.testing.assert_close(
                out,
                ref,
                **TOL,
                msg=f"replay round {round_idx} must track the refreshed inputs",
            )
            if not torch.equal(out, ref):
                _assert_bf16_ulp_bounded(self, out, ref)

    def test_combine_dispatch_real_triton_kernel(self):
        """End-to-end combine with the REAL Triton kernel: the seam engages
        (spy), the result is the residual buffer itself and bit-exact vs the
        eager oracle."""
        real_launch = ihc_epilogue_kernels._launch_ihc_post
        calls = []

        def spy(*args, **kwargs):
            calls.append(1)
            return real_launch(*args, **kwargs)

        try:
            ihc_epilogue_kernels._launch_ihc_post = spy
            for shape in ((2, 3, 4, 64), (6, 4, 64), (4, 1, 4, 3072)):
                post, sub, residual = self._post_operands(shape, seed=hash(shape) % 997)
                ref = _eager_combine(post, sub, residual.clone())
                with torch.inference_mode():
                    got = Hy4HyperConnection.combine(post, sub, residual)
                self.assertIs(got, residual)
                torch.testing.assert_close(got, ref, rtol=0, atol=0)
            self.assertEqual(len(calls), 3, "the Triton seam must engage per call")
        finally:
            ihc_epilogue_kernels._launch_ihc_post = real_launch

    def test_attention_end_to_end_triton_gate_vs_eager(self):
        """Full ``Hy4GatedMla`` forward parity: REAL Triton gate epilogue vs
        eager tail fallback at family TOL, with the seam engagement spied."""
        args = _kernel_args()
        lw = _attn_weights(args, device="cuda")
        mod = Hy4GatedMla(args, lw, 0, Hy4Rope(args))
        hidden = _hidden(args, 2, 5, "cuda")
        pos = _pos_ids(2, 5, "cuda")
        old_gate = ihc_epilogue_kernels.sigmoid_gate_mul
        ihc_epilogue_kernels.sigmoid_gate_mul = lambda a, g: None
        try:
            with torch.inference_mode():
                out_off = mod(hidden, pos)
        finally:
            ihc_epilogue_kernels.sigmoid_gate_mul = old_gate
        calls = []
        real_launch = ihc_epilogue_kernels._launch_sigmoid_gate_mul

        def spy(*a, **k):
            calls.append(1)
            return real_launch(*a, **k)

        ihc_epilogue_kernels._launch_sigmoid_gate_mul = spy
        try:
            with torch.inference_mode():
                out_on = mod(hidden, pos)
        finally:
            ihc_epilogue_kernels._launch_sigmoid_gate_mul = real_launch
        self.assertEqual(len(calls), 1, "the Triton gate seam must engage")
        self.assertEqual(tuple(out_on.shape), tuple(out_off.shape))
        torch.testing.assert_close(out_on, out_off, **TOL)
        if not torch.equal(out_on, out_off):
            self.assertLess(_max_abs_diff(out_on, out_off), 2e-2)


class IhcPdlStreamSplitGateMissTest(unittest.TestCase):
    """Gate-miss axes for all Round-1 PDL/GDC stream-split fused iHC APIs
    return None cleanly so CPU/non-bf16/grad/mini-dim paths keep eager."""

    def test_cpu_dtype_grad_and_geometry_gate_miss(self):
        c = 128
        streams = (torch.randn(4, 4, c) * 0.5).to(torch.bfloat16)
        sub = (torch.randn(4, c) * 0.5).to(torch.bfloat16)
        post = torch.rand(4, 4, dtype=torch.float32)
        delta = (torch.randn(4, 4, c) * 0.25).to(torch.bfloat16)
        x = (torch.randn(4, c) * 0.5).to(torch.bfloat16)
        fn = torch.randn(8, 4 * c, dtype=torch.float32) * 0.02
        scale = torch.randn(2, dtype=torch.float32) * 0.5
        base = torch.randn(8, dtype=torch.float32) * 0.5
        fn_h = torch.randn(4, 4 * c, dtype=torch.float32) * 0.02
        scale_h = torch.randn(1, dtype=torch.float32) * 0.5
        base_h = torch.randn(4, dtype=torch.float32) * 0.5
        gamma = torch.ones(c, dtype=torch.bfloat16)
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)

        self.assertIsNone(
            hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                post, sub, streams, fn, scale, base, gamma, **kw
            )
        )
        self.assertIsNone(
            hc_pre_kernel.ihc_pre_mix_rmsnorm(streams, fn, scale, base, gamma, **kw)
        )
        self.assertIsNone(
            hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                streams, delta, fn, scale, base, gamma, **kw
            )
        )
        self.assertIsNone(hc_pre_kernel.ihc_expand_streams(x, hc_mult=4))
        self.assertIsNone(
            hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(x, fn, scale, base, gamma, **kw)
        )
        self.assertIsNone(
            hc_pre_kernel.ihc_head_rmsnorm(
                streams,
                fn_h,
                scale_h,
                base_h,
                gamma,
                norm_eps=1e-5,
                hc_eps=1e-6,
                rms_eps=1e-5,
            )
        )

    @unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
    def test_cuda_grad_and_invalid_dim_gate_miss(self):
        c = 128
        streams = (torch.randn(4, 4, c, device="cuda") * 0.5).to(torch.bfloat16)
        sub = (torch.randn(4, c, device="cuda") * 0.5).to(torch.bfloat16)
        post = torch.rand(4, 4, device="cuda", dtype=torch.float32)
        delta = (torch.randn(4, 4, c, device="cuda") * 0.25).to(torch.bfloat16)
        x = (torch.randn(4, c, device="cuda") * 0.5).to(torch.bfloat16)
        fn = torch.randn(8, 4 * c, device="cuda", dtype=torch.float32) * 0.02
        scale = torch.randn(2, device="cuda", dtype=torch.float32) * 0.5
        base = torch.randn(8, device="cuda", dtype=torch.float32) * 0.5
        fn_h = torch.randn(4, 4 * c, device="cuda", dtype=torch.float32) * 0.02
        scale_h = torch.randn(1, device="cuda", dtype=torch.float32) * 0.5
        base_h = torch.randn(4, device="cuda", dtype=torch.float32) * 0.5
        gamma = torch.ones(c, device="cuda", dtype=torch.bfloat16)
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)

        with torch.enable_grad():
            self.assertIsNone(
                hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post, sub, streams, fn, scale, base, gamma, **kw
                )
            )
            self.assertIsNone(
                hc_pre_kernel.ihc_pre_mix_rmsnorm(streams, fn, scale, base, gamma, **kw)
            )
            self.assertIsNone(
                hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                    streams, delta, fn, scale, base, gamma, **kw
                )
            )
            self.assertIsNone(hc_pre_kernel.ihc_expand_streams(x, hc_mult=4))
            self.assertIsNone(
                hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(
                    x, fn, scale, base, gamma, **kw
                )
            )
            self.assertIsNone(
                hc_pre_kernel.ihc_head_rmsnorm(
                    streams,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                )
            )

        # C=64 (< 128) cleanly declines so mini-dim paths use fallback
        c_small = 64
        s_small = (torch.randn(4, 4, c_small, device="cuda") * 0.5).to(torch.bfloat16)
        fn_small = torch.randn(8, 4 * c_small, device="cuda", dtype=torch.float32)
        g_small = torch.ones(c_small, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            self.assertIsNone(
                hc_pre_kernel.ihc_pre_mix_rmsnorm(
                    s_small, fn_small, scale, base, g_small, **kw
                )
            )


@unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
class IhcPdlStreamSplitFusionTest(unittest.TestCase):
    """Parity, bitwise determinism, and CUDA Graph capture/replay for all
    PDL/GDC stream-split iHC transitions, vectorized gate+UE8M0 FP8, and
    multi-layer Hy4Transformer with Engram."""

    @staticmethod
    def _make_ihc_weights(C, *, device="cuda", fn_scale=0.01, with_post_w=False):
        fn = torch.randn(8, 4 * C, device=device, dtype=torch.float32) * fn_scale
        scale = torch.tensor([0.5, 0.5], device=device, dtype=torch.float32)
        base = torch.randn(8, device=device, dtype=torch.float32) * 0.1
        fn_h = torch.randn(4, 4 * C, device=device, dtype=torch.float32) * fn_scale
        scale_h = torch.tensor([0.5], device=device, dtype=torch.float32)
        base_h = torch.randn(4, device=device, dtype=torch.float32) * 0.1
        gamma = (torch.randn(C, device=device) * 0.1 + 1.0).to(torch.bfloat16)
        if with_post_w:
            post_w = (torch.randn(C, device=device) * 0.1 + 1.0).to(torch.bfloat16)
            return fn, scale, base, fn_h, scale_h, base_h, gamma, post_w
        return fn, scale, base, fn_h, scale_h, base_h, gamma

    def _assert_ue8m0_equal(self, q_got, qs_got, h_ref, C):
        T = h_ref.shape[0]
        rf = h_ref.float().view(T, C // 128, 128)
        am = rf.abs().amax(dim=-1).clamp(min=1e-4)
        bits = (am / 448.0).view(torch.int32)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        sf = (exp << 23).view(torch.float32)
        q_ref = (
            torch.clamp(rf / sf.unsqueeze(-1), -448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .view(T, C)
        )
        e4 = (exp & 0xFF).view(T, C // 512, 4)
        qs_ref = (
            e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24)
        )
        self.assertTrue(torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8)))
        self.assertTrue(torch.equal(qs_got, qs_ref))

    @staticmethod
    def _eager_mix_rmsnorm(streams, pre, gamma, rms_eps):
        mixed = (pre.unsqueeze(-1) * streams.float()).sum(dim=-2).to(torch.bfloat16)
        mf = mixed.float()
        return (
            mf
            * torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
            * gamma.float()
        ).to(torch.bfloat16)

    def test_all_six_pdl_stream_split_ops_parity_and_determinism(self):
        torch.manual_seed(42)
        norm_eps, hc_eps, rms_eps, mag = 1e-5, 1e-6, 1e-5, 2.0
        for C in (3072, 6144):
            fn, scale, base, fn_h, scale_h, base_h, gamma = self._make_ihc_weights(C)
            for T in (1, 6, 16, 48, 96, 128, 256, 1024):
                streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                sub = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                post_prev = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
                delta = (torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16)
                x = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)

                # 1) ihc_combine_pre_mix_rmsnorm
                merged_ref = _eager_combine(post_prev, sub, streams)
                pre_ref, post_ref = _eager_pre_post(
                    merged_ref,
                    fn,
                    scale,
                    base,
                    norm_eps=norm_eps,
                    hc_eps=hc_eps,
                    magnitude=mag,
                )
                h_ref = self._eager_mix_rmsnorm(merged_ref, pre_ref, gamma, rms_eps)
                s1 = streams.clone()
                s1b = streams.clone()
                with torch.inference_mode():
                    got = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_prev,
                        sub,
                        s1,
                        fn,
                        scale,
                        base,
                        gamma,
                        norm_eps=norm_eps,
                        hc_eps=hc_eps,
                        rms_eps=rms_eps,
                        magnitude=mag,
                    )
                    got_b = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_prev,
                        sub,
                        s1b,
                        fn,
                        scale,
                        base,
                        gamma,
                        norm_eps=norm_eps,
                        hc_eps=hc_eps,
                        rms_eps=rms_eps,
                        magnitude=mag,
                    )
                self.assertIsNotNone(got)
                s_got, p_got, h_got = got
                self.assertIs(s_got, s1)
                self.assertTrue(torch.equal(s_got, merged_ref))
                torch.testing.assert_close(p_got, post_ref, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(h_got, h_ref, rtol=2e-2, atol=2e-2)
                self.assertTrue(torch.equal(s_got, got_b[0]))
                self.assertTrue(torch.equal(p_got, got_b[1]))
                self.assertTrue(torch.equal(h_got, got_b[2]))

                # 2) ihc_pre_mix_rmsnorm
                pre2, post2 = _eager_pre_post(
                    streams,
                    fn,
                    scale,
                    base,
                    norm_eps=norm_eps,
                    hc_eps=hc_eps,
                    magnitude=mag,
                )
                h2_ref = self._eager_mix_rmsnorm(streams, pre2, gamma, rms_eps)
                with torch.inference_mode():
                    got2 = hc_pre_kernel.ihc_pre_mix_rmsnorm(
                        streams,
                        fn,
                        scale,
                        base,
                        gamma,
                        norm_eps=norm_eps,
                        hc_eps=hc_eps,
                        rms_eps=rms_eps,
                        magnitude=mag,
                    )
                self.assertIsNotNone(got2)
                torch.testing.assert_close(got2[0], post2, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(got2[1], h2_ref, rtol=2e-2, atol=2e-2)

                # 3) ihc_add_pre_mix_rmsnorm (Engram path)
                add_ref = (streams.float() + delta.float()).to(torch.bfloat16)
                pre3, post3 = _eager_pre_post(
                    add_ref,
                    fn,
                    scale,
                    base,
                    norm_eps=norm_eps,
                    hc_eps=hc_eps,
                    magnitude=mag,
                )
                h3_ref = self._eager_mix_rmsnorm(add_ref, pre3, gamma, rms_eps)
                s3 = streams.clone()
                with torch.inference_mode():
                    got3 = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                        s3,
                        delta,
                        fn,
                        scale,
                        base,
                        gamma,
                        norm_eps=norm_eps,
                        hc_eps=hc_eps,
                        rms_eps=rms_eps,
                        magnitude=mag,
                    )
                self.assertIsNotNone(got3)
                self.assertTrue(torch.equal(got3[0], add_ref))
                torch.testing.assert_close(got3[1], post3, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(got3[2], h3_ref, rtol=2e-2, atol=2e-2)

                # 4) ihc_expand_streams & ihc_expand_pre_mix_rmsnorm
                exp_ref = x.unsqueeze(1).expand(T, 4, C).contiguous()
                pre4, post4 = _eager_pre_post(
                    exp_ref,
                    fn,
                    scale,
                    base,
                    norm_eps=norm_eps,
                    hc_eps=hc_eps,
                    magnitude=mag,
                )
                h4_ref = self._eager_mix_rmsnorm(exp_ref, pre4, gamma, rms_eps)
                with torch.inference_mode():
                    exp_only = hc_pre_kernel.ihc_expand_streams(x, hc_mult=4)
                    got4 = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(
                        x,
                        fn,
                        scale,
                        base,
                        gamma,
                        norm_eps=norm_eps,
                        hc_eps=hc_eps,
                        rms_eps=rms_eps,
                        magnitude=mag,
                    )
                self.assertIsNotNone(exp_only)
                self.assertTrue(torch.equal(exp_only, exp_ref))
                self.assertIsNotNone(got4)
                self.assertTrue(torch.equal(got4[0], exp_ref))
                torch.testing.assert_close(got4[1], post4, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(got4[2], h4_ref, rtol=2e-2, atol=2e-2)

                # 5) ihc_head_rmsnorm
                head_raw = _eager_head(
                    streams,
                    fn_h,
                    scale_h,
                    base_h,
                    norm_eps=norm_eps,
                    hc_eps=hc_eps,
                )
                hf = head_raw.float()
                head_ref = (
                    hf
                    * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
                    * gamma.float()
                ).to(torch.bfloat16)
                with torch.inference_mode():
                    got5 = hc_pre_kernel.ihc_head_rmsnorm(
                        streams,
                        fn_h,
                        scale_h,
                        base_h,
                        gamma,
                        norm_eps=norm_eps,
                        hc_eps=hc_eps,
                        rms_eps=rms_eps,
                    )
                self.assertIsNotNone(got5)
                torch.testing.assert_close(got5, head_ref, rtol=2e-2, atol=2e-2)

    def test_vectorized_sigmoid_gate_fp8_ue8m0_and_graph_replay(self):
        torch.manual_seed(77)
        for H in (32, 64):
            for B, S, allow_large in (
                (1, 1, False),
                (1, 6, False),
                (8, 6, False),
                (16, 6, True),
                (32, 8, True),
                (50, 6, True),
            ):
                T = B * S
                attn = (torch.randn(H, T, 256, device="cuda") * 1.5).to(torch.bfloat16)
                gate = (torch.randn(B, S, H, 256, device="cuda") * 1.5).to(
                    torch.bfloat16
                )
                with torch.inference_mode():
                    res = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                        attn, gate, B, S, allow_large_t=allow_large
                    )
                    res2 = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                        attn, gate, B, S, allow_large_t=allow_large
                    )
                self.assertIsNotNone(res)
                q, s = res
                self.assertTrue(
                    torch.equal(q.view(torch.uint8), res2[0].view(torch.uint8))
                )
                self.assertTrue(torch.equal(s, res2[1]))
                self.assertEqual(tuple(q.shape), (T, H * 256))
                self.assertEqual(tuple(s.shape), (T, H // 2))
                # Bit-exact parity against eager sigmoid_gate_mul + UE8M0 quant
                ref_bf16 = (
                    (
                        attn.permute(1, 0, 2).float()
                        * torch.sigmoid(gate.reshape(T, H, 256).float())
                        .to(torch.bfloat16)
                        .float()
                    )
                    .to(torch.bfloat16)
                    .reshape(T, H * 256)
                )
                self._assert_ue8m0_equal(q, s, ref_bf16, H * 256)
                # Default T>64 decline gate stays intact
                if T > 64:
                    with torch.inference_mode():
                        self.assertIsNone(
                            ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                                attn, gate, B, S
                            )
                        )

        # CUDA Graph capture + 3 replay rounds for all 6 new ops + gate fp8
        C, B, S = 3072, 8, 6
        T = B * S
        fn, scale, base, fn_h, scale_h, base_h, gamma = self._make_ihc_weights(C)
        s_src = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
        s_w1 = torch.empty_like(s_src)
        s_w2 = torch.empty_like(s_src)
        sub = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
        post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
        delta = (torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16)
        x = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
        attn = (torch.randn(64, T, 256, device="cuda") * 1.5).to(torch.bfloat16)
        gate = (torch.randn(B, S, 64, 256, device="cuda") * 1.5).to(torch.bfloat16)
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)

        with torch.inference_mode():
            s_w1.copy_(s_src)
            s_w2.copy_(s_src)
            hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                post_p, sub, s_w1, fn, scale, base, gamma, **kw
            )
            hc_pre_kernel.ihc_pre_mix_rmsnorm(s_src, fn, scale, base, gamma, **kw)
            hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                s_w2, delta, fn, scale, base, gamma, **kw
            )
            hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(x, fn, scale, base, gamma, **kw)
            hc_pre_kernel.ihc_head_rmsnorm(
                s_src,
                fn_h,
                scale_h,
                base_h,
                gamma,
                norm_eps=1e-5,
                hc_eps=1e-6,
                rms_eps=1e-5,
            )
            ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(attn, gate, B, S)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                s_w1.copy_(s_src)
                s_w2.copy_(s_src)
                c_s, c_p, c_h = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s_w1, fn, scale, base, gamma, **kw
                )
                p_p, p_h = hc_pre_kernel.ihc_pre_mix_rmsnorm(
                    s_src, fn, scale, base, gamma, **kw
                )
                a_s, a_p, a_h = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                    s_w2, delta, fn, scale, base, gamma, **kw
                )
                e_s, e_p, e_h = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(
                    x, fn, scale, base, gamma, **kw
                )
                hd = hc_pre_kernel.ihc_head_rmsnorm(
                    s_src,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                )
                gq, gs = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                    attn, gate, B, S
                )

            for r in range(3):
                s_src.copy_(
                    (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                )
                sub.copy_((torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16))
                post_p.copy_(torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1)
                delta.copy_(
                    (torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16)
                )
                x.copy_((torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16))
                attn.copy_(
                    (torch.randn(64, T, 256, device="cuda") * 1.5).to(torch.bfloat16)
                )
                gate.copy_(
                    (torch.randn(B, S, 64, 256, device="cuda") * 1.5).to(torch.bfloat16)
                )
                g.replay()
                torch.cuda.synchronize()
                rc_s, rc_p, rc_h = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s_src.clone(), fn, scale, base, gamma, **kw
                )
                rp_p, rp_h = hc_pre_kernel.ihc_pre_mix_rmsnorm(
                    s_src, fn, scale, base, gamma, **kw
                )
                ra_s, ra_p, ra_h = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                    s_src.clone(), delta, fn, scale, base, gamma, **kw
                )
                re_s, re_p, re_h = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(
                    x, fn, scale, base, gamma, **kw
                )
                rhd = hc_pre_kernel.ihc_head_rmsnorm(
                    s_src,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                )
                rgq, rgs = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                    attn, gate, B, S
                )
                self.assertTrue(
                    torch.equal(c_s, rc_s)
                    and torch.equal(c_p, rc_p)
                    and torch.equal(c_h, rc_h)
                )
                self.assertTrue(torch.equal(p_p, rp_p) and torch.equal(p_h, rp_h))
                self.assertTrue(
                    torch.equal(a_s, ra_s)
                    and torch.equal(a_p, ra_p)
                    and torch.equal(a_h, ra_h)
                )
                self.assertTrue(
                    torch.equal(e_s, re_s)
                    and torch.equal(e_p, re_p)
                    and torch.equal(e_h, re_h)
                )
                self.assertTrue(torch.equal(hd, rhd))
                self.assertTrue(
                    torch.equal(gq.view(torch.uint8), rgq.view(torch.uint8))
                )
                self.assertTrue(torch.equal(gs, rgs))

    def test_transformer_end_to_end_pdl_fusion_with_engram(self):
        """Multi-layer Hy4Transformer (dim=128, dense + dense, Engram on layer 1):
        verifies ihc_expand_pre_mix_rmsnorm, ihc_combine_pre_mix_rmsnorm,
        ihc_add_pre_mix_rmsnorm, and ihc_head_rmsnorm all engage on CUDA and
        match the CPU eager oracle."""
        from rtp_llm.models_py.modules.hy4flash.engram import Hy4EngramLayer
        from rtp_llm.models_py.modules.hy4flash.transformer import Hy4Transformer

        torch.manual_seed(91)
        args = _kernel_args(
            dim=128,
            n_layers=3,
            hc_mult=4,
            heads=4,
            swa_heads=4,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_nope=16,
            qk_rope=16,
            v_head=16,
            dense_inter_dim=64,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
            ],
            mlp_layer_types=["dense", "dense", "dense"],
            engram_layer_ids=[1],
            engram_pad_id=2,
            engram_max_ngram=3,
            engram_n_head_per_ngram=2,
            engram_n_embed_per_ngram=8,
            engram_head_vocab_sizes={2: [[3, 5], [7, 11]]},
            engram_fp8_embedding=False,
            mrope_section=[4, 2, 2],
        )
        c = args.dim
        gw_cpu = {
            W.embedding: (torch.randn(args.vocab_size, c) * 0.2).to(torch.bfloat16),
            W.final_ln_gamma: (torch.randn(c) * 0.1 + 1.0).to(torch.bfloat16),
            W.hy4_hc_head_fn: torch.randn(4, 4 * c, dtype=torch.float32) * 0.01,
            W.hy4_hc_head_base: torch.randn(4, dtype=torch.float32) * 0.1,
            W.hy4_hc_head_scale: torch.tensor([0.5], dtype=torch.float32),
        }
        lws_cpu = []
        for lid in range(args.n_layers):
            lw = _attn_weights(args, layer_id=lid, device="cpu", seed=100 + lid)
            lw.update(
                {
                    W.pre_ln_gamma: (torch.randn(c) * 0.1 + 1.0).to(torch.bfloat16),
                    W.post_ln_gamma: (torch.randn(c) * 0.1 + 1.0).to(torch.bfloat16),
                    W.hy4_hc_attn_fn: torch.randn(8, 4 * c, dtype=torch.float32) * 0.01,
                    W.hy4_hc_attn_base: torch.randn(8, dtype=torch.float32) * 0.1,
                    W.hy4_hc_attn_scale: torch.tensor([0.5, 0.5], dtype=torch.float32),
                    W.hy4_hc_ffn_fn: torch.randn(8, 4 * c, dtype=torch.float32) * 0.01,
                    W.hy4_hc_ffn_base: torch.randn(8, dtype=torch.float32) * 0.1,
                    W.hy4_hc_ffn_scale: torch.tensor([0.5, 0.5], dtype=torch.float32),
                    W.hy4_dense_w1: (torch.randn(args.dense_inter_dim, c) * 0.05).to(
                        torch.bfloat16
                    ),
                    W.hy4_dense_w2: (torch.randn(c, args.dense_inter_dim) * 0.05).to(
                        torch.bfloat16
                    ),
                    W.hy4_dense_w3: (torch.randn(args.dense_inter_dim, c) * 0.05).to(
                        torch.bfloat16
                    ),
                    W.hy4_post_fc2_norm: (torch.randn(c) * 0.1 + 1.0).to(
                        torch.bfloat16
                    ),
                }
            )
            lws_cpu.append(lw)

        primes = [3, 5, 7, 11]
        head_dim = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
        flat_dim = (args.engram_max_ngram - 1) * args.engram_n_embed_per_ngram
        eng_w_cpu = {
            "value_proj_w": (torch.randn(c, flat_dim) * 0.05).to(torch.bfloat16),
            "value_proj_b": (torch.randn(c) * 0.01).to(torch.bfloat16),
            "key_projs": [
                (torch.randn(c, flat_dim) * 0.05).to(torch.bfloat16) for _ in range(4)
            ],
            "key_biases": [
                (torch.randn(c) * 0.01).to(torch.bfloat16) for _ in range(4)
            ],
            "norm_key": [torch.ones(c, dtype=torch.bfloat16) for _ in range(4)],
            "norm_query": [torch.ones(c, dtype=torch.bfloat16) for _ in range(4)],
            "head_norms": [
                torch.ones(head_dim, dtype=torch.bfloat16) for _ in range(4)
            ],
            "pre_gamma": torch.ones(c, dtype=torch.bfloat16),
            "per_hc_scales": [
                (torch.randn(c) * 0.05).to(torch.bfloat16) for _ in range(4)
            ],
        }
        table_cpu = (torch.randn(sum(primes), head_dim) * 0.2).to(torch.bfloat16)
        lookup_cpu = torch.arange(args.vocab_size, dtype=torch.int32)
        eng_cpu = Hy4EngramLayer(args, 1, eng_w_cpu, table_cpu.clone(), lookup_cpu)

        def _to_cuda(obj):
            if torch.is_tensor(obj):
                return obj.cuda()
            if type(obj) is list:
                return [_to_cuda(v) for v in obj]
            if type(obj) is dict:
                return {k: _to_cuda(v) for k, v in obj.items()}
            return obj

        eng_cuda = Hy4EngramLayer(
            args, 1, _to_cuda(eng_w_cpu), table_cpu.cuda(), lookup_cpu.cuda()
        )
        tr_cpu = Hy4Transformer(args, gw_cpu, lws_cpu, engram_layers={1: eng_cpu})
        tr_cuda = Hy4Transformer(
            args, _to_cuda(gw_cpu), _to_cuda(lws_cpu), engram_layers={1: eng_cuda}
        )

        ids_cpu = torch.randint(0, args.vocab_size, (2, 6))
        pos_cpu = torch.arange(6).view(1, 1, 6).expand(3, 2, 6)
        ngram_cpu = torch.randint(0, args.vocab_size, (2, 6, 3))
        mask_cpu = torch.ones(2, 6, dtype=torch.bool)

        with torch.inference_mode():
            ref = tr_cpu(
                input_ids=ids_cpu,
                position_ids=pos_cpu,
                ngram_tokens=ngram_cpu,
                engram_mask=mask_cpu,
            )

        counts = {"expand": 0, "add": 0, "combine": 0, "combine_head": 0, "embed": 0}
        orig_exp = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm
        orig_add = hc_pre_kernel.ihc_add_pre_mix_rmsnorm
        orig_comb = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm
        orig_comb_head = hc_pre_kernel.ihc_combine_head_rmsnorm
        orig_emb = hc_pre_kernel.ihc_embed_lookup

        def spy_exp(*a, **kw):
            counts["expand"] += 1
            return orig_exp(*a, **kw)

        def spy_add(*a, **kw):
            counts["add"] += 1
            return orig_add(*a, **kw)

        def spy_comb(*a, **kw):
            counts["combine"] += 1
            return orig_comb(*a, **kw)

        def spy_comb_head(*a, **kw):
            counts["combine_head"] += 1
            return orig_comb_head(*a, **kw)

        def spy_emb(*a, **kw):
            counts["embed"] += 1
            return orig_emb(*a, **kw)

        hc_pre_kernel.ihc_expand_pre_mix_rmsnorm = spy_exp
        hc_pre_kernel.ihc_add_pre_mix_rmsnorm = spy_add
        hc_pre_kernel.ihc_combine_pre_mix_rmsnorm = spy_comb
        hc_pre_kernel.ihc_combine_head_rmsnorm = spy_comb_head
        hc_pre_kernel.ihc_embed_lookup = spy_emb
        try:
            with torch.inference_mode():
                got = tr_cuda(
                    input_ids=ids_cpu.cuda(),
                    position_ids=pos_cpu.cuda(),
                    ngram_tokens=ngram_cpu.cuda(),
                    engram_mask=mask_cpu.cuda(),
                )
        finally:
            hc_pre_kernel.ihc_expand_pre_mix_rmsnorm = orig_exp
            hc_pre_kernel.ihc_add_pre_mix_rmsnorm = orig_add
            hc_pre_kernel.ihc_combine_pre_mix_rmsnorm = orig_comb
            hc_pre_kernel.ihc_combine_head_rmsnorm = orig_comb_head
            hc_pre_kernel.ihc_embed_lookup = orig_emb

        # 3 layers, Engram on layer 1:
        #  - embed_lookup: 1
        #  - expand_pre on layer 0 entry: 1
        #  - add_pre on layer 1 engram: 1
        #  - combine_pre on L0 attn->ffn, L1 attn->ffn, L1 ffn->L2 attn, L2 attn->ffn: 4
        #    (L0 ffn->L1 does NOT fuse because L1 has engram!)
        #  - combine_head_rmsnorm on last layer L2 ffn -> head + final_ln: 1
        self.assertEqual(
            counts,
            {"expand": 1, "add": 1, "combine": 4, "combine_head": 1, "embed": 1},
        )
        torch.testing.assert_close(got.cpu(), ref, rtol=3e-2, atol=3e-2)

    def test_round2_combine_head_inline_fp8_pdl3_and_zero_aten_embed(self):
        """Round-2 parity, determinism & CUDA Graph replay for:
        1) ihc_combine_head_rmsnorm (last-layer combine + head + final_ln);
        2) inline Stage-2 UE8M0 FP8 quant (return_fp8_ue8m0=True) bit-exact vs
           norm_kernels.rmsnorm_ue8m0;
        3) 3-stage PDL chain (rmsnorm/add_rmsnorm -> ihc_combine_pre_mix_rmsnorm);
        4) zero-ATen ihc_embed_lookup (int32/int64) & ihc_tp_gather_transpose."""
        from rtp_llm.models_py.modules.hy4flash import norm_kernels

        torch.manual_seed(123)
        C = 3072
        fn, scale, base, fn_h, scale_h, base_h, gamma, post_w = self._make_ihc_weights(
            C, with_post_w=True
        )
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)

        for T in (1, 6, 24, 48, 96, 128):
            streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
            sub_a = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
            sub_b = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
            post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
            delta = (torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16)
            x = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)

            with torch.inference_mode():
                # 1) 3-stage PDL chain: add_rmsnorm -> combine_pre_mix_rmsnorm + inline UE8M0
                normed_sub = norm_kernels.add_rmsnorm(sub_a, sub_b, post_w, 1e-5)
                s_work = streams.clone()
                s_out, p_out, h_out, fp8_pair = (
                    hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_p,
                        normed_sub,
                        s_work,
                        fn,
                        scale,
                        base,
                        gamma,
                        return_fp8_ue8m0=True,
                        **kw,
                    )
                )
                self.assertIsNotNone(fp8_pair)
                q_got, qs_got = fp8_pair
                # Verify FP8 matches standalone quantization of h_out (gamma=ones -> identity norm -> quant)
                # Using direct UE8M0 reference on h_out
                self._assert_ue8m0_equal(q_got, qs_got, h_out, C)

                # Verify pre/add/expand return_fp8_ue8m0=True too
                _, h_pre, fp8_pre = hc_pre_kernel.ihc_pre_mix_rmsnorm(
                    streams, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertIsNotNone(fp8_pre)
                _, _, h_add, fp8_add = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                    streams.clone(),
                    delta,
                    fn,
                    scale,
                    base,
                    gamma,
                    return_fp8_ue8m0=True,
                    **kw,
                )
                self.assertIsNotNone(fp8_add)
                _, _, h_exp, fp8_exp = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(
                    x, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertIsNotNone(fp8_exp)

                # 2) ihc_combine_head_rmsnorm parity vs eager combine + head + rmsnorm
                merged_ref = _eager_combine(post_p, normed_sub, streams)
                head_raw = _eager_head(
                    merged_ref, fn_h, scale_h, base_h, norm_eps=1e-5, hc_eps=1e-6
                )
                h_ref = (
                    head_raw.float()
                    * torch.rsqrt(
                        head_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5
                    )
                    * gamma.float()
                ).to(torch.bfloat16)
                s_hd = streams.clone()
                hd_got = hc_pre_kernel.ihc_combine_head_rmsnorm(
                    post_p,
                    normed_sub,
                    s_hd,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                )
                self.assertIsNotNone(hd_got)
                self.assertTrue(torch.equal(s_hd, merged_ref))
                torch.testing.assert_close(hd_got, h_ref, rtol=2e-2, atol=2e-2)

        # 3) Zero-ATen embed_lookup (int32 & int64) + tp_gather_transpose
        emb = (torch.randn(1024, C, device="cuda") * 0.1).to(torch.bfloat16)
        for dt in (torch.int32, torch.int64):
            ids = torch.randint(0, 1024, (4, 6), device="cuda", dtype=dt)
            with torch.inference_mode():
                got_e = hc_pre_kernel.ihc_embed_lookup(emb, ids)
            self.assertIsNotNone(got_e)
            self.assertTrue(torch.equal(got_e, emb[ids]))
        for tp in (2, 4, 8):
            rows, width = 24, C // tp
            gathered = (torch.randn(tp * rows, width, device="cuda") * 0.2).to(
                torch.bfloat16
            )
            with torch.inference_mode():
                got_tp = hc_pre_kernel.ihc_tp_gather_transpose(
                    gathered, tp, rows, width
                )
            ref_tp = (
                gathered.reshape(tp, rows, width)
                .transpose(0, 1)
                .reshape(rows, tp * width)
            )
            self.assertIsNotNone(got_tp)
            self.assertTrue(torch.equal(got_tp, ref_tp))

        # 4) CUDA Graph capture + replay for Round-2 ops
        T = 48
        s_src = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
        s_w1 = torch.empty_like(s_src)
        s_w2 = torch.empty_like(s_src)
        sub_a = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
        sub_b = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
        post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
        ids = torch.randint(0, 1024, (T,), device="cuda", dtype=torch.int32)
        with torch.inference_mode():
            s_w1.copy_(s_src)
            s_w2.copy_(s_src)
            ns0 = norm_kernels.add_rmsnorm(sub_a, sub_b, post_w, 1e-5)
            hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                post_p, ns0, s_w1, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
            )
            hc_pre_kernel.ihc_combine_head_rmsnorm(
                post_p,
                ns0,
                s_w2,
                fn_h,
                scale_h,
                base_h,
                gamma,
                norm_eps=1e-5,
                hc_eps=1e-6,
                rms_eps=1e-5,
            )
            hc_pre_kernel.ihc_embed_lookup(emb, ids)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                s_w1.copy_(s_src)
                s_w2.copy_(s_src)
                ns = norm_kernels.add_rmsnorm(sub_a, sub_b, post_w, 1e-5)
                cs, cp, ch, (cq, cqs) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p,
                    ns,
                    s_w1,
                    fn,
                    scale,
                    base,
                    gamma,
                    return_fp8_ue8m0=True,
                    **kw,
                )
                chd = hc_pre_kernel.ihc_combine_head_rmsnorm(
                    post_p,
                    ns,
                    s_w2,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                )
                ce = hc_pre_kernel.ihc_embed_lookup(emb, ids)

            for _ in range(3):
                s_src.copy_(
                    (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                )
                sub_a.copy_((torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16))
                sub_b.copy_((torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16))
                post_p.copy_(torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1)
                ids.copy_(
                    torch.randint(0, 1024, (T,), device="cuda", dtype=torch.int32)
                )
                g.replay()
                torch.cuda.synchronize()
                rns = norm_kernels.add_rmsnorm(sub_a, sub_b, post_w, 1e-5)
                rcs, rcp, rch, (rcq, rcqs) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p,
                    rns,
                    s_src.clone(),
                    fn,
                    scale,
                    base,
                    gamma,
                    return_fp8_ue8m0=True,
                    **kw,
                )
                rchd = hc_pre_kernel.ihc_combine_head_rmsnorm(
                    post_p,
                    rns,
                    s_src.clone(),
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                )
                rce = hc_pre_kernel.ihc_embed_lookup(emb, ids)
                self.assertTrue(
                    torch.equal(cs, rcs)
                    and torch.equal(cp, rcp)
                    and torch.equal(ch, rch)
                )
                self.assertTrue(
                    torch.equal(cq.view(torch.uint8), rcq.view(torch.uint8))
                    and torch.equal(cqs, rcqs)
                )
                self.assertTrue(torch.equal(chd, rchd) and torch.equal(ce, rce))

    def test_round4_prefill_hilo_gemm_and_sigmoid_int64(self):
        """Round-4 parity and dispatch proof for:
        1) T >= 2048/2560 C=3072 N=4 HBM-roofline Hi/Lo BF16->FP32 GEMM prefill
           fast path across all 6 iHC ops (combine/pre/add/expand + head/combine_head)
           including inline UE8M0 FP8 quantization (bit-exact vs reference,
           bit-exact residual merge, post max err < 5e-5 proving hi/lo split);
        2) sigmoid_gate_mul_flash int64 head/d stride arithmetic parity."""
        torch.manual_seed(404)
        C = 3072
        fn = torch.randn(8, 4 * C, device="cuda", dtype=torch.float32) * 0.02
        scale = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.float32)
        base = torch.randn(8, device="cuda", dtype=torch.float32) * 0.1
        fn_h = torch.randn(4, 4 * C, device="cuda", dtype=torch.float32) * 0.02
        scale_h = torch.tensor([0.5], device="cuda", dtype=torch.float32)
        base_h = torch.randn(4, device="cuda", dtype=torch.float32) * 0.1
        gamma = (torch.randn(C, device="cuda") * 0.1 + 1.0).to(torch.bfloat16)
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)

        def _ref_ue8m0(h_bf16):
            t_n = h_bf16.shape[0]
            hf = h_bf16.float().view(t_n, C // 128, 128)
            am = hf.abs().amax(dim=-1).clamp(min=1e-4)
            bits = (am / 448.0).view(torch.int32)
            exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
            sf = (exp << 23).view(torch.float32)
            qf = (
                torch.clamp(hf / sf.unsqueeze(-1), -448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .view(t_n, C)
            )
            e4 = (exp & 0xFF).view(t_n, C // 512, 4)
            qs = (
                e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24)
            )
            return qf, qs

        def _ref_mix_norm(streams_bf16, pre_f32):
            mixed = (
                (pre_f32.unsqueeze(-1) * streams_bf16.float())
                .sum(dim=-2)
                .to(torch.bfloat16)
            )
            mf = mixed.float()
            inv = torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            return (mf * inv * gamma.float()).to(torch.bfloat16)

        calls = {"mix": 0, "head": 0}
        orig_mix = hc_pre_kernel._launch_prefill_gemm_mix_rmsnorm
        orig_head = hc_pre_kernel._launch_prefill_gemm_head_rmsnorm

        def spy_mix(**kwargs):
            calls["mix"] += 1
            return orig_mix(**kwargs)

        def spy_head(**kwargs):
            calls["head"] += 1
            return orig_head(**kwargs)

        hc_pre_kernel._launch_prefill_gemm_mix_rmsnorm = spy_mix
        hc_pre_kernel._launch_prefill_gemm_head_rmsnorm = spy_head
        try:
            T = 2560
            streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
            sub = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
            delta = (torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16)
            post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
            hidden_in = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)

            with torch.inference_mode():
                # 1) ihc_combine_pre_mix_rmsnorm (bf16 + fp8)
                merged_ref = _eager_combine(post_p, sub, streams)
                pre_c, post_c = _eager_pre_post(
                    merged_ref,
                    fn,
                    scale,
                    base,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    magnitude=2.0,
                )
                h_c_ref = _ref_mix_norm(merged_ref, pre_c)

                s1 = streams.clone()
                s1_out, p1, h1 = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s1, fn, scale, base, gamma, **kw
                )
                self.assertTrue(torch.equal(s1_out, merged_ref))
                self.assertLess(_max_abs_diff(p1, post_c), 5e-5)
                torch.testing.assert_close(h1, h_c_ref, rtol=2e-2, atol=2e-2)

                s2 = streams.clone()
                s2_out, p2, h2, (q2, qs2) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s2, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertTrue(torch.equal(s2_out, merged_ref))
                self.assertTrue(torch.equal(p2, p1))
                self.assertTrue(torch.equal(h2, h1))
                q2_ref, qs2_ref = _ref_ue8m0(h2)
                self.assertTrue(
                    torch.equal(q2.view(torch.uint8), q2_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(qs2, qs2_ref))

                # 2) ihc_pre_mix_rmsnorm (bf16 + fp8)
                pre_p, post_p_ref = _eager_pre_post(
                    streams, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                h_p_ref = _ref_mix_norm(streams, pre_p)
                p_pre, h_pre, (q_pre, qs_pre) = hc_pre_kernel.ihc_pre_mix_rmsnorm(
                    streams, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertLess(_max_abs_diff(p_pre, post_p_ref), 5e-5)
                torch.testing.assert_close(h_pre, h_p_ref, rtol=2e-2, atol=2e-2)
                qp_ref, qsp_ref = _ref_ue8m0(h_pre)
                self.assertTrue(
                    torch.equal(q_pre.view(torch.uint8), qp_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(qs_pre, qsp_ref))

                # 3) ihc_add_pre_mix_rmsnorm (Engram, fp8)
                added_ref = (streams.float() + delta.float()).to(torch.bfloat16)
                pre_a, post_a_ref = _eager_pre_post(
                    added_ref,
                    fn,
                    scale,
                    base,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    magnitude=2.0,
                )
                h_a_ref = _ref_mix_norm(added_ref, pre_a)
                s_a = streams.clone()
                s_a_out, p_a, h_a, (q_a, qs_a) = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                    s_a, delta, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertTrue(torch.equal(s_a_out, added_ref))
                self.assertLess(_max_abs_diff(p_a, post_a_ref), 5e-5)
                torch.testing.assert_close(h_a, h_a_ref, rtol=2e-2, atol=2e-2)
                qa_ref, qsa_ref = _ref_ue8m0(h_a)
                self.assertTrue(
                    torch.equal(q_a.view(torch.uint8), qa_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(qs_a, qsa_ref))

                # 4) ihc_expand_pre_mix_rmsnorm (Layer 0, fp8)
                exp_ref = hidden_in.unsqueeze(1).expand(T, 4, C).contiguous()
                pre_e, post_e_ref = _eager_pre_post(
                    exp_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                h_e_ref = _ref_mix_norm(exp_ref, pre_e)
                s_e, p_e, h_e, (q_e, qs_e) = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(
                    hidden_in, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertTrue(torch.equal(s_e, exp_ref))
                self.assertLess(_max_abs_diff(p_e, post_e_ref), 5e-5)
                torch.testing.assert_close(h_e, h_e_ref, rtol=2e-2, atol=2e-2)
                qe_ref, qse_ref = _ref_ue8m0(h_e)
                self.assertTrue(
                    torch.equal(q_e.view(torch.uint8), qe_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(qs_e, qse_ref))

                # 5) ihc_head_rmsnorm & ihc_combine_head_rmsnorm (Layer 41)
                head_raw0 = _eager_head(
                    streams, fn_h, scale_h, base_h, norm_eps=1e-5, hc_eps=1e-6
                )
                h_hd0_ref = (
                    head_raw0.float()
                    * torch.rsqrt(
                        head_raw0.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5
                    )
                    * gamma.float()
                ).to(torch.bfloat16)
                hd0_got = hc_pre_kernel.ihc_head_rmsnorm(
                    streams,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                )
                torch.testing.assert_close(hd0_got, h_hd0_ref, rtol=2e-2, atol=2e-2)

                head_raw1 = _eager_head(
                    merged_ref, fn_h, scale_h, base_h, norm_eps=1e-5, hc_eps=1e-6
                )
                h_hd1_ref = (
                    head_raw1.float()
                    * torch.rsqrt(
                        head_raw1.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5
                    )
                    * gamma.float()
                ).to(torch.bfloat16)
                s_hd1 = streams.clone()
                hd1_got = hc_pre_kernel.ihc_combine_head_rmsnorm(
                    post_p,
                    sub,
                    s_hd1,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                )
                self.assertTrue(torch.equal(s_hd1, merged_ref))
                torch.testing.assert_close(hd1_got, h_hd1_ref, rtol=2e-2, atol=2e-2)
        finally:
            hc_pre_kernel._launch_prefill_gemm_mix_rmsnorm = orig_mix
            hc_pre_kernel._launch_prefill_gemm_head_rmsnorm = orig_head

        self.assertEqual(calls, {"mix": 5, "head": 2})

        # 6) sigmoid_gate_mul_flash int64 head/d offset parity on prefill-scale T
        H, V, T_sg = 64, 256, 2048
        attn_sg = (torch.randn(H, T_sg, V, device="cuda") * 0.5).to(torch.bfloat16)
        gate_sg = (torch.randn(1, T_sg, H, V, device="cuda") * 2.0).to(torch.bfloat16)
        with torch.inference_mode():
            got_sg = ihc_epilogue_kernels.sigmoid_gate_mul_flash(
                attn_sg, gate_sg, 1, T_sg
            )
        ref_sg = (
            attn_sg.permute(1, 0, 2).unsqueeze(0) * torch.sigmoid(gate_sg)
        ).reshape(1, T_sg, H * V)
        self.assertTrue(torch.equal(got_sg, ref_sg))

    def test_round3b_pre_gate_fp8_wiring_bit_exact(self):
        """Round-3b end-to-end pre_gate_fp8 wiring in Hy4Transformer +
        Hy4DecoderBlock across all 4 entry paths (L0 expand, L1 Engram add,
        L2 inter-layer combine, standalone block.forward) and legacy 2-tuple
        backwards compatibility. Must be 100% bit-exact vs unfused gate FP8."""
        from rtp_llm.models_py.modules.hy4flash.engram import Hy4EngramLayer
        from rtp_llm.models_py.modules.hy4flash.transformer import Hy4Transformer

        torch.manual_seed(308)
        args = _kernel_args(
            dim=512,
            n_layers=3,
            hc_mult=4,
            heads=4,
            swa_heads=4,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_nope=16,
            qk_rope=16,
            v_head=64,
            dense_inter_dim=256,
            layer_types=["sliding_attention", "sliding_attention", "sliding_attention"],
            mlp_layer_types=["dense", "dense", "dense"],
            engram_layer_ids=[1],
            engram_pad_id=2,
            engram_max_ngram=3,
            engram_n_head_per_ngram=2,
            engram_n_embed_per_ngram=8,
            engram_head_vocab_sizes={2: [[3, 5], [7, 11]]},
            engram_fp8_embedding=False,
            mrope_section=[4, 2, 2],
        )
        c = args.dim
        gw = {
            W.embedding: (torch.randn(args.vocab_size, c, device="cuda") * 0.2).to(
                torch.bfloat16
            ),
            W.final_ln_gamma: (torch.randn(c, device="cuda") * 0.1 + 1.0).to(
                torch.bfloat16
            ),
            W.hy4_hc_head_fn: torch.randn(4, 4 * c, device="cuda", dtype=torch.float32)
            * 0.01,
            W.hy4_hc_head_base: torch.randn(4, device="cuda", dtype=torch.float32)
            * 0.1,
            W.hy4_hc_head_scale: torch.tensor(
                [0.5], device="cuda", dtype=torch.float32
            ),
        }
        lws = []
        for lid in range(args.n_layers):
            lw = _attn_weights(args, layer_id=lid, device="cuda", seed=300 + lid)
            gate_key = args.gate_key(lid)
            out_n = args.heads_for(lid) * args.v_head  # 4 * 64 = 256 (multiple of 128)
            lw[gate_key] = (torch.randn(out_n, c, device="cuda") * 0.05).to(
                torch.float8_e4m3fn
            )
            lw[W.hy4_gate_s] = torch.full(
                (out_n // 128, c // 128), 0.02, device="cuda", dtype=torch.float32
            )
            lw.update(
                {
                    W.pre_ln_gamma: (torch.randn(c, device="cuda") * 0.1 + 1.0).to(
                        torch.bfloat16
                    ),
                    W.post_ln_gamma: (torch.randn(c, device="cuda") * 0.1 + 1.0).to(
                        torch.bfloat16
                    ),
                    W.hy4_hc_attn_fn: torch.randn(
                        8, 4 * c, device="cuda", dtype=torch.float32
                    )
                    * 0.01,
                    W.hy4_hc_attn_base: torch.randn(
                        8, device="cuda", dtype=torch.float32
                    )
                    * 0.1,
                    W.hy4_hc_attn_scale: torch.tensor(
                        [0.5, 0.5], device="cuda", dtype=torch.float32
                    ),
                    W.hy4_hc_ffn_fn: torch.randn(
                        8, 4 * c, device="cuda", dtype=torch.float32
                    )
                    * 0.01,
                    W.hy4_hc_ffn_base: torch.randn(
                        8, device="cuda", dtype=torch.float32
                    )
                    * 0.1,
                    W.hy4_hc_ffn_scale: torch.tensor(
                        [0.5, 0.5], device="cuda", dtype=torch.float32
                    ),
                    W.hy4_dense_w1: (
                        torch.randn(args.dense_inter_dim, c, device="cuda") * 0.05
                    ).to(torch.bfloat16),
                    W.hy4_dense_w2: (
                        torch.randn(c, args.dense_inter_dim, device="cuda") * 0.05
                    ).to(torch.bfloat16),
                    W.hy4_dense_w3: (
                        torch.randn(args.dense_inter_dim, c, device="cuda") * 0.05
                    ).to(torch.bfloat16),
                    W.hy4_post_fc2_norm: (torch.randn(c, device="cuda") * 0.1 + 1.0).to(
                        torch.bfloat16
                    ),
                }
            )
            lws.append(lw)

        primes = [3, 5, 7, 11]
        head_dim = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
        flat_dim = (args.engram_max_ngram - 1) * args.engram_n_embed_per_ngram
        eng_w = {
            "value_proj_w": (torch.randn(c, flat_dim, device="cuda") * 0.05).to(
                torch.bfloat16
            ),
            "value_proj_b": (torch.randn(c, device="cuda") * 0.01).to(torch.bfloat16),
            "key_projs": [
                (torch.randn(c, flat_dim, device="cuda") * 0.05).to(torch.bfloat16)
                for _ in range(4)
            ],
            "key_biases": [
                (torch.randn(c, device="cuda") * 0.01).to(torch.bfloat16)
                for _ in range(4)
            ],
            "norm_key": [
                torch.ones(c, device="cuda", dtype=torch.bfloat16) for _ in range(4)
            ],
            "norm_query": [
                torch.ones(c, device="cuda", dtype=torch.bfloat16) for _ in range(4)
            ],
            "head_norms": [
                torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
                for _ in range(4)
            ],
            "pre_gamma": torch.ones(c, device="cuda", dtype=torch.bfloat16),
            "per_hc_scales": [
                (torch.randn(c, device="cuda") * 0.05).to(torch.bfloat16)
                for _ in range(4)
            ],
        }
        table = (torch.randn(sum(primes), head_dim, device="cuda") * 0.2).to(
            torch.bfloat16
        )
        lookup = torch.arange(args.vocab_size, device="cuda", dtype=torch.int32)
        eng = Hy4EngramLayer(args, 1, eng_w, table, lookup)
        tr = Hy4Transformer(args, gw, lws, engram_layers={1: eng})

        if not tr.blocks[0]._wants_gate_fp8:
            self.skipTest("FP8 UE8M0 DeepGEMM runtime unavailable on this GPU")
        for b in tr.blocks:
            self.assertTrue(b._wants_gate_fp8)

        ids = torch.randint(
            0, args.vocab_size, (2, 12), device="cuda", dtype=torch.int32
        )
        pos = torch.arange(12, device="cuda").view(1, 1, 12).expand(3, 2, 12)
        ngram = torch.randint(0, args.vocab_size, (2, 12, 3), device="cuda")
        mask = torch.ones(2, 12, device="cuda", dtype=torch.bool)

        received_fp8 = []
        orig_impls = [b.attn._forward_impl for b in tr.blocks]

        def _make_spy(orig):
            def _spy(*a, **kw):
                received_fp8.append(
                    ("pre_gate_fp8" in kw) and (kw["pre_gate_fp8"] is not None)
                )
                return orig(*a, **kw)

            return _spy

        for b, orig in zip(tr.blocks, orig_impls):
            b.attn._forward_impl = _make_spy(orig)
        try:
            with torch.inference_mode():
                # 1) Fused inline UE8M0 FP8 across L0 expand, L1 engram add, L2 combine
                out_fused = tr(
                    input_ids=ids,
                    position_ids=pos,
                    ngram_tokens=ngram,
                    engram_mask=mask,
                )
                # 2) Standalone block.forward() (non-prefused ihc_pre_mix_rmsnorm path)
                streams_s = (torch.randn(2, 12, 4, c, device="cuda") * 0.3).to(
                    torch.bfloat16
                )
                out_blk_fused = tr.blocks[2](streams_s.clone(), pos)

                # Compare against unfused standalone sgl_per_token_group_quant_fp8
                for b in tr.blocks:
                    b._wants_gate_fp8 = False
                out_sep = tr(
                    input_ids=ids,
                    position_ids=pos,
                    ngram_tokens=ngram,
                    engram_mask=mask,
                )
                out_blk_sep = tr.blocks[2](streams_s.clone(), pos)

                # Legacy 2-tuple prefused_attn_post_hidden backwards compatibility
                post2, hid2 = tr.blocks[2].attn_hc.forward_norm(
                    streams_s, tr.blocks[2].input_ln, tr.blocks[2].eps
                )
                out_compat, _, _ = tr.blocks[2]._forward_step(
                    streams_s.clone(), pos, prefused_attn_post_hidden=(post2, hid2)
                )
        finally:
            for b, orig in zip(tr.blocks, orig_impls):
                b._wants_gate_fp8 = b.attn._gate_fp8 is not None and bool(
                    b.attn._gate_fp8[2]
                )
                b.attn._forward_impl = orig

        # First 4 calls (L0, L1, L2 + standalone block) received pre_gate_fp8;
        # next 5 calls (3 unfused transformer + 1 unfused block + 1 2-tuple compat) did not.
        self.assertEqual(
            received_fp8, [True, True, True, True, False, False, False, False, False]
        )
        self.assertTrue(torch.equal(out_fused, out_sep))
        self.assertTrue(torch.equal(out_blk_fused, out_blk_sep))
        self.assertTrue(torch.equal(out_compat, out_blk_sep))

    def test_round5_tc_hilo_stage1_unmasked_stage2_and_rmsnorm_3072(self):
        """Round-5 parity, determinism, and CUDA Graph capture/replay for:
        1) In-register Hi/Lo Tensor-Core Stage-1 (192 <= T < 2048, BT=16/32)
           across all 4 OP_MODEs (pre/combine/add/expand) including unaligned
           T=200 (tail mask) and T=1024 (BT=32) with inline UE8M0 FP8;
        2) Unified unmasked 3x[8, 128] Stage-2 + SM103 3-stage PDL buckets
           across T in {6, 24, 48, 64, 96, 128};
        3) Unmasked 3x1024 norm_kernels.rmsnorm_fused (D=3072) across decode
           and prefill token counts."""
        from rtp_llm.models_py.modules.hy4flash import norm_kernels

        torch.manual_seed(505)
        C = 3072
        fn = torch.randn(8, 4 * C, device="cuda", dtype=torch.float32) * 0.02
        scale = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.float32)
        base = torch.randn(8, device="cuda", dtype=torch.float32) * 0.1
        gamma = (torch.randn(C, device="cuda") * 0.1 + 1.0).to(torch.bfloat16)
        post_w = (torch.randn(C, device="cuda") * 0.1 + 1.0).to(torch.bfloat16)
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)

        def _ref_mix_norm(streams_bf16, pre_f32):
            mixed = (
                (pre_f32.unsqueeze(-1) * streams_bf16.float())
                .sum(dim=-2)
                .to(torch.bfloat16)
            )
            mf = mixed.float()
            inv = torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            return (mf * inv * gamma.float()).to(torch.bfloat16)

        def _ref_ue8m0(h_bf16):
            t_n = h_bf16.shape[0]
            hf = h_bf16.float().view(t_n, C // 128, 128)
            am = hf.abs().amax(dim=-1).clamp(min=1e-4)
            bits = (am / 448.0).view(torch.int32)
            exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
            sf = (exp << 23).view(torch.float32)
            qf = (
                torch.clamp(hf / sf.unsqueeze(-1), -448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .view(t_n, C)
            )
            e4 = (exp & 0xFF).view(t_n, C // 512, 4)
            qs = (
                e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24)
            )
            return qf, qs

        with torch.inference_mode():
            # 1) TC Hi/Lo Stage-1 across unaligned BT=16 (T=200) and BT=32 (T=1024)
            for T in (200, 1024):
                streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                sub = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                delta = (torch.randn(T, 4, C, device="cuda") * 0.25).to(torch.bfloat16)
                post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
                hidden_in = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)

                # OP_MODE=1 (combine + inline FP8)
                merged_ref = _eager_combine(post_p, sub, streams)
                pre_c, post_c = _eager_pre_post(
                    merged_ref,
                    fn,
                    scale,
                    base,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    magnitude=2.0,
                )
                h_c_ref = _ref_mix_norm(merged_ref, pre_c)
                s1 = streams.clone()
                s1_out, p1, h1, (q1, qs1) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, sub, s1, fn, scale, base, gamma, return_fp8_ue8m0=True, **kw
                )
                self.assertTrue(torch.equal(s1_out, merged_ref))
                self.assertLess(_max_abs_diff(p1, post_c), 5e-5)
                torch.testing.assert_close(h1, h_c_ref, rtol=2e-2, atol=2e-2)
                q1_ref, qs1_ref = _ref_ue8m0(h1)
                self.assertTrue(
                    torch.equal(q1.view(torch.uint8), q1_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(qs1, qs1_ref))

                # OP_MODE=0 (pre-only)
                pre_0, post_0 = _eager_pre_post(
                    streams, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                p0, h0 = hc_pre_kernel.ihc_pre_mix_rmsnorm(
                    streams, fn, scale, base, gamma, **kw
                )
                self.assertLess(_max_abs_diff(p0, post_0), 5e-5)
                torch.testing.assert_close(
                    h0, _ref_mix_norm(streams, pre_0), rtol=2e-2, atol=2e-2
                )

                # OP_MODE=2 (add / Engram)
                add_ref = (streams.float() + delta.float()).to(torch.bfloat16)
                pre_a, post_a = _eager_pre_post(
                    add_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                sa, pa, ha = hc_pre_kernel.ihc_add_pre_mix_rmsnorm(
                    streams.clone(), delta, fn, scale, base, gamma, **kw
                )
                self.assertTrue(torch.equal(sa, add_ref))
                self.assertLess(_max_abs_diff(pa, post_a), 5e-5)
                torch.testing.assert_close(
                    ha, _ref_mix_norm(add_ref, pre_a), rtol=2e-2, atol=2e-2
                )

                # OP_MODE=3 (expand)
                exp_ref = hidden_in.unsqueeze(1).expand(T, 4, C).contiguous()
                pre_e, post_e = _eager_pre_post(
                    exp_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
                )
                se, pe, he = hc_pre_kernel.ihc_expand_pre_mix_rmsnorm(
                    hidden_in, fn, scale, base, gamma, **kw
                )
                self.assertTrue(torch.equal(se, exp_ref))
                self.assertLess(_max_abs_diff(pe, post_e), 5e-5)
                torch.testing.assert_close(
                    he, _ref_mix_norm(exp_ref, pre_e), rtol=2e-2, atol=2e-2
                )

            # 2) Decode SM103 3-stage PDL buckets + unmasked Stage-2 (bf16 & fp8)
            for T in (6, 24, 48, 64, 96, 128):
                streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                sub_in = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
                normed = norm_kernels.rmsnorm_fused(sub_in, post_w, 1e-5)
                merged_ref = _eager_combine(post_p, normed, streams)
                pre_r, post_r = _eager_pre_post(
                    merged_ref,
                    fn,
                    scale,
                    base,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    magnitude=2.0,
                )
                sb, pb, hb = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p, normed, streams.clone(), fn, scale, base, gamma, **kw
                )
                sf, pf, hf, (qf, qsf) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p,
                    normed,
                    streams.clone(),
                    fn,
                    scale,
                    base,
                    gamma,
                    return_fp8_ue8m0=True,
                    **kw,
                )
                self.assertTrue(torch.equal(sb, merged_ref))
                self.assertTrue(torch.equal(sf, merged_ref))
                self.assertLess(_max_abs_diff(pb, post_r), 5e-5)
                self.assertTrue(torch.equal(pb, pf))
                self.assertTrue(torch.equal(hb, hf))
                qf_ref, qsf_ref = _ref_ue8m0(hf)
                self.assertTrue(
                    torch.equal(qf.view(torch.uint8), qf_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(qsf, qsf_ref))

            # 3) Unmasked 3x1024 norm_kernels.rmsnorm_fused (D=3072) across decode & prefill
            for T in (6, 96, 2048):
                x = (torch.randn(T, C, device="cuda") * 0.5).to(torch.bfloat16)
                got = norm_kernels.rmsnorm_fused(x, gamma, 1e-5)
                xf = x.float()
                ref = (
                    xf
                    * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                    * gamma.float()
                ).to(torch.bfloat16)
                torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
                self.assertLess(_max_abs_diff(got.float(), ref.float()), 0.05)

    def test_round6_fused_post_norm_combine_all_regimes(self):
        """Round-6 parity, bit-exact residual merge, inline UE8M0 FP8, and
        CUDA Graph replay for fused post_norm_w inside ihc_combine_pre_mix_rmsnorm
        and ihc_combine_head_rmsnorm across all 4 regimes:
          - T=6 (R5 3-stage PDL fallback)
          - T=48, 96 (fused 2-kernel _hy4_ihc_norm_combine_stage1_3072_kernel)
          - T=300 (TC Hi/Lo Stage-1 regime)
          - T=1536 (fused prefill _hy4_ihc_prefill_norm_combine_sq_3072_kernel)."""
        from rtp_llm.models_py.modules.hy4flash import norm_kernels

        torch.manual_seed(606)
        C = 3072
        fn, scale, base, fn_h, scale_h, base_h, gamma, post_w = self._make_ihc_weights(
            C, fn_scale=0.02, with_post_w=True
        )
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)

        with torch.inference_mode():
            for T in (6, 24, 48, 96, 128, 300, 1536):
                streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                raw = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1

                normed = norm_kernels.rmsnorm_fused(raw, post_w, 1e-5)
                s_ref, p_ref, h_ref, (q_ref, qs_ref) = (
                    hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_p,
                        normed,
                        streams.clone(),
                        fn,
                        scale,
                        base,
                        gamma,
                        return_fp8_ue8m0=True,
                        **kw,
                    )
                )
                s_got, p_got, h_got, (q_got, qs_got) = (
                    hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_p,
                        raw,
                        streams.clone(),
                        fn,
                        scale,
                        base,
                        gamma,
                        return_fp8_ue8m0=True,
                        post_norm_w=post_w,
                        post_norm_eps=1e-5,
                        **kw,
                    )
                )
                s_got_b, p_got_b, h_got_b = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p,
                    raw,
                    streams.clone(),
                    fn,
                    scale,
                    base,
                    gamma,
                    return_fp8_ue8m0=False,
                    post_norm_w=post_w,
                    post_norm_eps=1e-5,
                    **kw,
                )
                # R7 parity tiers:
                # - 256 <= T < 1536: delegates to unfused path -> bit-exact on
                #   every output (s, p, h, q).
                # - 120 <= T < 256: 4-split nw=8 matches rmsnorm_3072 (nw=8)
                #   bit-for-bit on residual s; dots differ only by FP32 4-vs-8
                #   split reduction associativity (< 5e-5).
                # - 1 <= T < 120 (8-split nw=4) and T >= 1536 (tile-outer nw=8):
                #   warp reduction order vs rmsnorm_3072 (nw=8 / nw=4) moves
                #   inv by <=1 FP32 ULP (~0.0002% elements flip by 1 BF16 ULP),
                #   so residual & output stay tightly within BF16 ULP tolerance.
                # - BF16 and inline FP8 outputs are always bit-exact to each other.
                if 120 <= T < 1536:
                    self.assertTrue(torch.equal(s_got, s_ref))
                else:
                    torch.testing.assert_close(s_got, s_ref, rtol=2e-2, atol=2e-2)
                if 256 <= T < 1536:
                    self.assertTrue(torch.equal(p_got, p_ref))
                    self.assertTrue(torch.equal(h_got, h_ref))
                else:
                    self.assertLess(_max_abs_diff(p_got, p_ref), 5e-4)
                    torch.testing.assert_close(h_got, h_ref, rtol=2e-2, atol=2e-2)
                self.assertTrue(torch.equal(s_got_b, s_got))
                self.assertTrue(torch.equal(p_got_b, p_got))
                self.assertTrue(torch.equal(h_got_b, h_got))
                # Direct UE8M0 verification on h_got
                self._assert_ue8m0_equal(q_got, qs_got, h_got, C)

                # Also verify ihc_combine_head_rmsnorm with post_norm_w
                sh_ref = streams.clone()
                hd_ref = hc_pre_kernel.ihc_combine_head_rmsnorm(
                    post_p,
                    normed,
                    sh_ref,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                )
                sh_got = streams.clone()
                hd_got = hc_pre_kernel.ihc_combine_head_rmsnorm(
                    post_p,
                    raw,
                    sh_got,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                    post_norm_w=post_w,
                    post_norm_eps=1e-5,
                )
                if 120 <= T < 1536:
                    self.assertTrue(torch.equal(sh_got, sh_ref))
                else:
                    torch.testing.assert_close(sh_got, sh_ref, rtol=2e-2, atol=2e-2)
                if 256 <= T < 1536:
                    self.assertTrue(torch.equal(hd_got, hd_ref))
                else:
                    torch.testing.assert_close(hd_got, hd_ref, rtol=2e-2, atol=2e-2)

            # CUDA Graph capture + replay for fused 2-kernel T=6, 24, 48, 96
            for T in (6, 24, 48, 96):
                s_src = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                s_w = torch.empty_like(s_src)
                raw = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
                s_w.copy_(s_src)
                hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p,
                    raw,
                    s_w,
                    fn,
                    scale,
                    base,
                    gamma,
                    return_fp8_ue8m0=True,
                    post_norm_w=post_w,
                    post_norm_eps=1e-5,
                    **kw,
                )
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    s_w.copy_(s_src)
                    cs, cp, ch, (cq, cqs) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_p,
                        raw,
                        s_w,
                        fn,
                        scale,
                        base,
                        gamma,
                        return_fp8_ue8m0=True,
                        post_norm_w=post_w,
                        post_norm_eps=1e-5,
                        **kw,
                    )
                for _ in range(2):
                    s_src.copy_(
                        (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                    )
                    raw.copy_(
                        (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                    )
                    post_p.copy_(
                        torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
                    )
                    g.replay()
                    torch.cuda.synchronize()
                    rs, rp, rh, (rq, rqs) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_p,
                        raw,
                        s_src.clone(),
                        fn,
                        scale,
                        base,
                        gamma,
                        return_fp8_ue8m0=True,
                        post_norm_w=post_w,
                        post_norm_eps=1e-5,
                        **kw,
                    )
                    self.assertTrue(
                        torch.equal(cs, rs)
                        and torch.equal(cp, rp)
                        and torch.equal(ch, rh)
                    )
                    self.assertTrue(
                        torch.equal(cq.view(torch.uint8), rq.view(torch.uint8))
                        and torch.equal(cqs, rqs)
                    )

            # Verify fp32 (post_norm_w, gamma) weight dtypes on decode regime (migrated from test_ihc_decode_parity.py)
            gamma_f32, post_w_f32 = gamma.float(), post_w.float()
            for T in (6, 48):
                streams = (torch.randn(T, 4, C, device="cuda") * 0.4).to(torch.bfloat16)
                raw = (torch.randn(T, C, device="cuda") * 0.4).to(torch.bfloat16)
                post_p = torch.rand(T, 4, device="cuda", dtype=torch.float32) + 0.1
                sub_f32 = (
                    raw.float()
                    * torch.rsqrt(raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                    * post_w_f32
                ).to(torch.bfloat16)
                merged_ref = _eager_combine(post_p, sub_f32, streams)
                pre_ref, post_ref = _eager_pre_post(
                    merged_ref,
                    fn,
                    scale,
                    base,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    magnitude=2.0,
                )
                hidden_ref = self._eager_mix_rmsnorm(
                    merged_ref, pre_ref, gamma_f32, 1e-5
                )
                s_g, p_g, h_g, (q_g, qs_g) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p,
                    raw,
                    streams.clone(),
                    fn,
                    scale,
                    base,
                    gamma_f32,
                    return_fp8_ue8m0=True,
                    post_norm_w=post_w_f32,
                    post_norm_eps=1e-5,
                    **kw,
                )
                torch.testing.assert_close(s_g, merged_ref, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(p_g, post_ref, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(h_g, hidden_ref, rtol=2e-2, atol=2e-2)
                self.assertEqual(tuple(q_g.shape), (T, C))
                self.assertEqual(tuple(qs_g.shape), (T, C // 512))

                sh_g = streams.clone()
                hd_g = hc_pre_kernel.ihc_combine_head_rmsnorm(
                    post_p,
                    raw,
                    sh_g,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma_f32,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                    post_norm_w=post_w_f32,
                    post_norm_eps=1e-5,
                )
                self.assertIsNotNone(hd_g)
                torch.testing.assert_close(sh_g, merged_ref, rtol=2e-2, atol=2e-2)
                hd_ref = _eager_head(
                    merged_ref, fn_h, scale_h, base_h, norm_eps=1e-5, hc_eps=1e-6
                )
                hd_ref_f = hd_ref.float()
                hd_ref_norm = (
                    hd_ref_f
                    * torch.rsqrt(hd_ref_f.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                    * gamma_f32
                ).to(torch.bfloat16)
                torch.testing.assert_close(hd_g, hd_ref_norm, rtol=2e-2, atol=2e-2)

    def test_round6b_block_post_norm_fusion_attn_dense_moe(self):
        """Round-6b block wiring: attention post_norm, dense post_fc2_norm and
        MoE combine_norm (mega_moe_fp8 path, via a stub honouring the
        Hy4LatentMoe skip_post_norm contract) are all handed to the next iHC
        transition kernel instead of running as standalone rmsnorm launches.

        Reference = the same forward with every post_norm_w unfused (standalone
        rmsnorm_fused + R5 transition), i.e. the pre-R6 numerics. Bit-exact for
        T=6 (fallback), 300 (TC Hi/Lo) and 1536 (prefill GEMM); T=48 runs the
        fused norm+combine Stage-1 whose NUM_SPLITS=4 dot reduction moves
        pre/post by FP32 ULPs, so it is checked at the iHC family tolerance."""
        from rtp_llm.models_py.modules.hy4flash import norm_kernels
        from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
        from rtp_llm.models_py.modules.hy4flash.transformer import Hy4Transformer

        torch.manual_seed(616)
        args = _kernel_args(
            dim=3072,
            n_layers=3,
            heads=4,
            swa_heads=4,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_nope=16,
            qk_rope=16,
            v_head=64,
            dense_inter_dim=256,
            sliding_window=16,
            layer_types=["sliding_attention"] * 3,
            mlp_layer_types=["dense"] * 3,
            engram_layer_ids=[],
            mrope_section=[4, 2, 2],
        )
        c = args.dim

        def _gamma():
            return (torch.randn(c, device="cuda") * 0.1 + 1.0).to(torch.bfloat16)

        gw = {
            W.embedding: (torch.randn(args.vocab_size, c, device="cuda") * 0.2).to(
                torch.bfloat16
            ),
            W.final_ln_gamma: _gamma(),
            W.hy4_hc_head_fn: torch.randn(4, 4 * c, device="cuda") * 0.01,
            W.hy4_hc_head_base: torch.randn(4, device="cuda") * 0.1,
            W.hy4_hc_head_scale: torch.tensor([0.5], device="cuda"),
        }
        lws = []
        for lid in range(args.n_layers):
            lw = _attn_weights(args, layer_id=lid, device="cuda", seed=620 + lid)
            lw.update(
                {
                    W.hy4_post_proj_norm: _gamma(),
                    W.pre_ln_gamma: _gamma(),
                    W.post_ln_gamma: _gamma(),
                    W.hy4_hc_attn_fn: torch.randn(8, 4 * c, device="cuda") * 0.01,
                    W.hy4_hc_attn_base: torch.randn(8, device="cuda") * 0.1,
                    W.hy4_hc_attn_scale: torch.tensor([0.5, 0.5], device="cuda"),
                    W.hy4_hc_ffn_fn: torch.randn(8, 4 * c, device="cuda") * 0.01,
                    W.hy4_hc_ffn_base: torch.randn(8, device="cuda") * 0.1,
                    W.hy4_hc_ffn_scale: torch.tensor([0.5, 0.5], device="cuda"),
                    W.hy4_dense_w1: (
                        torch.randn(args.dense_inter_dim, c, device="cuda") * 0.05
                    ).to(torch.bfloat16),
                    W.hy4_dense_w2: (
                        torch.randn(c, args.dense_inter_dim, device="cuda") * 0.05
                    ).to(torch.bfloat16),
                    W.hy4_dense_w3: (
                        torch.randn(args.dense_inter_dim, c, device="cuda") * 0.05
                    ).to(torch.bfloat16),
                    W.hy4_post_fc2_norm: _gamma(),
                }
            )
            lws.append(lw)
        tr = Hy4Transformer(args, gw, lws)
        dense1 = tr.blocks[1].mlp

        class _MegaMoeStub:
            """The Hy4LatentMoe surface block.py reads, over a dense MLP."""

            def __init__(self, dense, mega):
                self.dense = dense
                self.combine_norm = dense.post_fc2_norm
                self.eps = dense.eps
                self._mega_executor = mega
                self.stage_all_gather = None
                self.stage_reduce_scatter = None
                self.skips = []

            def __call__(self, hidden, *, skip_post_norm=False):
                self.skips.append(skip_post_norm)
                out = self.dense.forward(hidden, skip_post_norm=True)
                if skip_post_norm:
                    return out
                return hy4_rmsnorm(out, self.combine_norm, self.eps)

        orig_comb = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm
        orig_head = hc_pre_kernel.ihc_combine_head_rmsnorm
        counts = {"comb": 0, "head": 0, "attn_skip": 0}

        def spy_comb(*a, **kw):
            if "post_norm_w" in kw and kw["post_norm_w"] is not None:
                counts["comb"] += 1
            return orig_comb(*a, **kw)

        def spy_head(*a, **kw):
            if "post_norm_w" in kw and kw["post_norm_w"] is not None:
                counts["head"] += 1
            return orig_head(*a, **kw)

        def unfused_comb(
            post_prev, sub, res, *a, post_norm_w=None, post_norm_eps=0.0, **kw
        ):
            if post_norm_w is not None:
                sub = norm_kernels.rmsnorm_fused(sub, post_norm_w, post_norm_eps)
            return orig_comb(post_prev, sub, res, *a, **kw)

        def unfused_head(
            post_prev, sub, res, *a, post_norm_w=None, post_norm_eps=0.0, **kw
        ):
            if post_norm_w is not None:
                sub = norm_kernels.rmsnorm_fused(sub, post_norm_w, post_norm_eps)
            return orig_head(post_prev, sub, res, *a, **kw)

        orig_attn = [b.attn._forward_impl for b in tr.blocks]

        def _attn_spy(orig):
            def _spy(*a, **kw):
                if "skip_post_norm" in kw and kw["skip_post_norm"]:
                    counts["attn_skip"] += 1
                return orig(*a, **kw)

            return _spy

        def _run(hidden, pos, comb, head):
            hc_pre_kernel.ihc_combine_pre_mix_rmsnorm = comb
            hc_pre_kernel.ihc_combine_head_rmsnorm = head
            try:
                return tr(hidden=hidden, position_ids=pos)
            finally:
                hc_pre_kernel.ihc_combine_pre_mix_rmsnorm = orig_comb
                hc_pre_kernel.ihc_combine_head_rmsnorm = orig_head

        for b, orig in zip(tr.blocks, orig_attn):
            b.attn._forward_impl = _attn_spy(orig)
        try:
            with torch.inference_mode():
                for T in (6, 24, 48, 300, 1536):
                    hidden = (torch.randn(1, T, c, device="cuda") * 0.5).to(
                        torch.bfloat16
                    )
                    pos = _pos_ids(1, T, "cuda")

                    ref = _run(hidden, pos, unfused_comb, unfused_head)

                    # Dense layers: 3 attn->ffn + 2 ffn->attn + 1 head fusions.
                    counts.update(comb=0, head=0, attn_skip=0)
                    out_dense = _run(hidden, pos, spy_comb, spy_head)
                    self.assertEqual(counts, {"comb": 5, "head": 1, "attn_skip": 3})

                    # Layer 1 as a MoE on its mega_moe_fp8 path: still fused.
                    stub = _MegaMoeStub(dense1, mega=object())
                    tr.blocks[1].mlp = stub
                    tr.blocks[1]._mlp_is_dense = False
                    counts.update(comb=0, head=0, attn_skip=0)
                    out_moe = _run(hidden, pos, spy_comb, spy_head)
                    self.assertEqual(stub.skips, [True])
                    self.assertEqual(counts, {"comb": 5, "head": 1, "attn_skip": 3})

                    # MoE without the mega executor keeps its own combine_norm.
                    stub_nomega = _MegaMoeStub(dense1, mega=None)
                    tr.blocks[1].mlp = stub_nomega
                    counts.update(comb=0, head=0, attn_skip=0)
                    out_nomega = _run(hidden, pos, spy_comb, spy_head)
                    self.assertEqual(stub_nomega.skips, [False])
                    self.assertEqual(counts, {"comb": 4, "head": 1, "attn_skip": 3})

                    tr.blocks[1].mlp = dense1
                    tr.blocks[1]._mlp_is_dense = True

                    self.assertTrue(torch.equal(out_dense, out_moe))
                    if T == 300:
                        self.assertTrue(torch.equal(out_dense, ref))
                        self.assertTrue(torch.equal(out_nomega, ref))
                    else:
                        for got in (out_dense, out_nomega):
                            torch.testing.assert_close(got, ref, rtol=3e-2, atol=3e-2)
        finally:
            tr.blocks[1].mlp = dense1
            tr.blocks[1]._mlp_is_dense = True
            for b, orig in zip(tr.blocks, orig_attn):
                b.attn._forward_impl = orig

    def test_round7_sigmoid_gate_mul_fp8_splithead_prefill(self):
        """R7: split-head prefill (T > 256) sigmoid_gate_mul_flash_fp8_ue8m0 is
        bit-exact to sigmoid_gate_mul_flash followed by reference UE8M0 FP8 quant."""
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP GPU required")

        torch.manual_seed(707)
        H, V = 32, 256
        with torch.inference_mode():
            for T in (257, 512, 1024):
                attn = (torch.randn(H, T, V, device="cuda") * 0.5).to(torch.bfloat16)
                gate = (torch.randn(1, T, H, V, device="cuda") * 0.5).to(torch.bfloat16)

                bf16_ref = ihc_epilogue_kernels.sigmoid_gate_mul_flash(attn, gate, 1, T)
                self.assertIsNotNone(bf16_ref)
                vf = bf16_ref.view(T, H * V // 128, 128).float()
                am = vf.abs().amax(dim=-1).clamp(min=1e-4)
                bits = (am / 448.0).view(torch.int32)
                exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
                sf = (exp << 23).view(torch.float32)
                q_ref = (
                    torch.clamp(vf / sf.unsqueeze(-1), -448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .view(T, H * V)
                )
                e4 = (exp & 0xFF).view(T, H // 2, 4)
                qs_ref = (
                    e4[..., 0]
                    | (e4[..., 1] << 8)
                    | (e4[..., 2] << 16)
                    | (e4[..., 3] << 24)
                )

                pair = ihc_epilogue_kernels.sigmoid_gate_mul_flash_fp8_ue8m0(
                    attn, gate, 1, T, allow_large_t=True
                )
                self.assertIsNotNone(pair)
                q_got, qs_got = pair
                self.assertEqual(tuple(q_got.shape), (T, H * V))
                self.assertEqual(tuple(qs_got.shape), (T, H // 2))
                self.assertTrue(
                    torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(qs_got, qs_ref))

    def test_cuda_single_cta_ktok1_ktok2_parity_and_cuda_graph(self):
        """Single-CTA iHC CUDA kernel (K_TOK=1 [64..127] and K_TOK=2 [128] in default
        dispatch, T=192 falling back to Triton split2+epilogue, plus scoped T=193
        odd-tail K_TOK=2 parity), UE8M0 scales, and CUDA Graph replay."""
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP GPU required")
        major, _ = torch.cuda.get_device_capability(0)
        if major < 10:
            self.skipTest("SM100+ CUDA single-CTA iHC kernel requires SM10x+")

        from unittest.mock import patch

        from rtp_llm.models_py.modules.hy4flash import norm_kernels

        device = torch.device("cuda")
        self.assertTrue(hc_pre_kernel._supports_hy4_ihc_cuda(device))

        torch.manual_seed(2601)
        C = 3072
        fn, scale, base, fn_h, scale_h, base_h, gamma_bf16, post_w_bf16 = (
            self._make_ihc_weights(C, device=device, fn_scale=0.02, with_post_w=True)
        )
        gamma_f32 = gamma_bf16.float()
        post_w_f32 = post_w_bf16.float()
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)

        def _verify_parity(T: int, use_f32_w: bool) -> None:
            gamma = gamma_f32 if use_f32_w else gamma_bf16
            post_w = post_w_f32 if use_f32_w else post_w_bf16
            streams = (torch.randn(T, 4, C, device=device) * 0.4).to(torch.bfloat16)
            raw = (torch.randn(T, C, device=device) * 0.4).to(torch.bfloat16)
            post_p = torch.rand(T, 4, device=device, dtype=torch.float32) + 0.1

            # 1) mix with post_norm_w vs unfused fallback reference (Triton/rmsnorm)
            with patch.object(
                hc_pre_kernel, "_supports_hy4_ihc_cuda", return_value=False
            ):
                normed_ref = norm_kernels.rmsnorm_fused(raw, post_w, 1e-5)
                s_ref, p_ref, h_ref, (q_ref, qs_ref) = (
                    hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_p,
                        normed_ref,
                        streams.clone(),
                        fn,
                        scale,
                        base,
                        gamma,
                        return_fp8_ue8m0=True,
                        **kw,
                    )
                )
                sh_ref = streams.clone()
                hd_ref = hc_pre_kernel.ihc_combine_head_rmsnorm(
                    post_p,
                    raw,
                    sh_ref,
                    fn_h,
                    scale_h,
                    base_h,
                    gamma,
                    norm_eps=1e-5,
                    hc_eps=1e-6,
                    rms_eps=1e-5,
                    post_norm_w=post_w,
                    post_norm_eps=1e-5,
                )

            # With post_norm_w (FP8 + BF16)
            s_got, p_got, h_got, (q_got, qs_got) = (
                hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p,
                    raw,
                    streams.clone(),
                    fn,
                    scale,
                    base,
                    gamma,
                    return_fp8_ue8m0=True,
                    post_norm_w=post_w,
                    post_norm_eps=1e-5,
                    **kw,
                )
            )
            s_got_b, p_got_b, h_got_b = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                post_p,
                raw,
                streams.clone(),
                fn,
                scale,
                base,
                gamma,
                return_fp8_ue8m0=False,
                post_norm_w=post_w,
                post_norm_eps=1e-5,
                **kw,
            )
            torch.testing.assert_close(s_got, s_ref, rtol=2e-2, atol=2e-2)
            self.assertLess(_max_abs_diff(p_got, p_ref), 5e-4)
            torch.testing.assert_close(h_got, h_ref, rtol=2e-2, atol=2e-2)
            self.assertTrue(torch.equal(s_got_b, s_got))
            self.assertTrue(torch.equal(p_got_b, p_got))
            self.assertTrue(torch.equal(h_got_b, h_got))

            # Verify UE8M0 directly from h_got
            hf = h_got.float().view(T, C // 128, 128)
            am = hf.abs().amax(dim=-1).clamp(min=1e-4)
            bits = (am / 448.0).view(torch.int32)
            exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
            sf = (exp << 23).view(torch.float32)
            q_chk = (
                torch.clamp(hf / sf.unsqueeze(-1), -448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .view(T, C)
            )
            e4 = (exp & 0xFF).view(T, C // 512, 4)
            qs_chk = (
                e4[..., 0] | (e4[..., 1] << 8) | (e4[..., 2] << 16) | (e4[..., 3] << 24)
            )
            self.assertTrue(
                torch.equal(q_got.view(torch.uint8), q_chk.view(torch.uint8))
            )
            self.assertTrue(torch.equal(qs_got, qs_chk))

            # Without post_norm_w (FP8 + BF16)
            s_nw, p_nw, h_nw, (q_nw, qs_nw) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                post_p,
                normed_ref,
                streams.clone(),
                fn,
                scale,
                base,
                gamma,
                return_fp8_ue8m0=True,
                **kw,
            )
            s_nw_b, p_nw_b, h_nw_b = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                post_p,
                normed_ref,
                streams.clone(),
                fn,
                scale,
                base,
                gamma,
                return_fp8_ue8m0=False,
                **kw,
            )
            torch.testing.assert_close(s_nw, s_ref, rtol=2e-2, atol=2e-2)
            self.assertLess(_max_abs_diff(p_nw, p_ref), 5e-4)
            torch.testing.assert_close(h_nw, h_ref, rtol=2e-2, atol=2e-2)
            self.assertTrue(torch.equal(s_nw_b, s_nw))
            self.assertTrue(torch.equal(p_nw_b, p_nw))
            self.assertTrue(torch.equal(h_nw_b, h_nw))
            self.assertTrue(q_nw.shape == (T, C) and qs_nw.shape == (T, C // 512))

            # Head combine+rmsnorm parity
            sh_got = streams.clone()
            hd_got = hc_pre_kernel.ihc_combine_head_rmsnorm(
                post_p,
                raw,
                sh_got,
                fn_h,
                scale_h,
                base_h,
                gamma,
                norm_eps=1e-5,
                hc_eps=1e-6,
                rms_eps=1e-5,
                post_norm_w=post_w,
                post_norm_eps=1e-5,
            )
            torch.testing.assert_close(sh_got, sh_ref, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(hd_got, hd_ref, rtol=2e-2, atol=2e-2)

        with torch.inference_mode():
            for T in (64, 96, 128):
                for use_f32_w in (False,) if T not in (96, 128) else (False, True):
                    _verify_parity(T, use_f32_w)

            # Dispatch gate: T=96 and T=128 route to CUDA single-CTA; T=192 routes to Triton split2+epilogue
            real_ops = hc_pre_kernel._get_ihc_cuda_ops()
            real_split2 = hc_pre_kernel._hy4_ihc_norm_combine_stage1_split2_3072_kernel

            class _OpsSpy:
                def __init__(self, target):
                    self._target = target
                    self.calls = 0

                def hy4_ihc_combine_pre_mix_rmsnorm(self, *args, **kwargs):
                    self.calls += 1
                    return self._target.hy4_ihc_combine_pre_mix_rmsnorm(*args, **kwargs)

                def __getattr__(self, name):
                    try:
                        return object.__getattribute__(self._target, name)
                    except AttributeError:
                        return type(self._target).__getattr__(self._target, name)

            class _KernelSpy:
                def __init__(self, target):
                    self._target = target
                    self.calls = 0

                def __getitem__(self, grid):
                    self.calls += 1
                    return self._target[grid]

                def __getattr__(self, name):
                    try:
                        return object.__getattribute__(self._target, name)
                    except AttributeError:
                        return type(self._target).__getattr__(self._target, name)

            for T, expect_cuda, expect_split2 in (
                (96, 2, 0),
                (128, 2, 0),
                (192, 0, 2),
            ):
                ops_spy = _OpsSpy(real_ops)
                split2_spy = _KernelSpy(real_split2)
                streams = (torch.randn(T, 4, C, device=device) * 0.4).to(torch.bfloat16)
                raw = (torch.randn(T, C, device=device) * 0.4).to(torch.bfloat16)
                post_p = torch.rand(T, 4, device=device, dtype=torch.float32) + 0.1
                with (
                    patch.object(
                        hc_pre_kernel, "_get_ihc_cuda_ops", return_value=ops_spy
                    ),
                    patch.object(
                        hc_pre_kernel,
                        "_hy4_ihc_norm_combine_stage1_split2_3072_kernel",
                        split2_spy,
                    ),
                ):
                    hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_p,
                        raw,
                        streams.clone(),
                        fn,
                        scale,
                        base,
                        gamma_bf16,
                        return_fp8_ue8m0=True,
                        post_norm_w=post_w_bf16,
                        post_norm_eps=1e-5,
                        **kw,
                    )
                    hc_pre_kernel.ihc_combine_head_rmsnorm(
                        post_p,
                        raw,
                        streams.clone(),
                        fn_h,
                        scale_h,
                        base_h,
                        gamma_bf16,
                        norm_eps=1e-5,
                        hc_eps=1e-6,
                        rms_eps=1e-5,
                        post_norm_w=post_w_bf16,
                        post_norm_eps=1e-5,
                    )
                self.assertEqual(
                    ops_spy.calls,
                    expect_cuda,
                    msg=f"CUDA ops call count mismatch at T={T}",
                )
                self.assertEqual(
                    split2_spy.calls,
                    expect_split2,
                    msg=f"Triton split2 call count mismatch at T={T}",
                )

            # Scoped odd-tail K_TOK=2 C++ kernel parity check (T=193)
            with (
                patch.object(hc_pre_kernel, "_IHC_CUDA_MAX_TOKENS", 256),
                patch.object(hc_pre_kernel, "_IHC_CUDA_MIX_MAX_TOKENS", 256),
            ):
                for use_f32_w in (False, True):
                    _verify_parity(193, use_f32_w)

            # CUDA Graph capture + live replay for K_TOK=1 (T=96) and K_TOK=2 (T=128)
            for T in (96, 128):
                s_src = (torch.randn(T, 4, C, device=device) * 0.4).to(torch.bfloat16)
                s_w = torch.empty_like(s_src)
                raw = (torch.randn(T, C, device=device) * 0.4).to(torch.bfloat16)
                post_p = torch.rand(T, 4, device=device, dtype=torch.float32) + 0.1
                s_w.copy_(s_src)
                hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                    post_p,
                    raw,
                    s_w,
                    fn,
                    scale,
                    base,
                    gamma_bf16,
                    return_fp8_ue8m0=True,
                    post_norm_w=post_w_bf16,
                    post_norm_eps=1e-5,
                    **kw,
                )
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    s_w.copy_(s_src)
                    cs, cp, ch, (cq, cqs) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_p,
                        raw,
                        s_w,
                        fn,
                        scale,
                        base,
                        gamma_bf16,
                        return_fp8_ue8m0=True,
                        post_norm_w=post_w_bf16,
                        post_norm_eps=1e-5,
                        **kw,
                    )
                for _ in range(2):
                    s_src.copy_(
                        (torch.randn(T, 4, C, device=device) * 0.4).to(torch.bfloat16)
                    )
                    raw.copy_(
                        (torch.randn(T, C, device=device) * 0.4).to(torch.bfloat16)
                    )
                    post_p.copy_(
                        torch.rand(T, 4, device=device, dtype=torch.float32) + 0.1
                    )
                    g.replay()
                    torch.cuda.synchronize()
                    rs, rp, rh, (rq, rqs) = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                        post_p,
                        raw,
                        s_src.clone(),
                        fn,
                        scale,
                        base,
                        gamma_bf16,
                        return_fp8_ue8m0=True,
                        post_norm_w=post_w_bf16,
                        post_norm_eps=1e-5,
                        **kw,
                    )
                    self.assertTrue(
                        torch.equal(cs, rs)
                        and torch.equal(cp, rp)
                        and torch.equal(ch, rh)
                    )
                    self.assertTrue(
                        torch.equal(cq.view(torch.uint8), rq.view(torch.uint8))
                        and torch.equal(cqs, rqs)
                    )

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_fn_hilo_weakref_cache_and_unaligned_prefill(self):
        """Verify weakref-cached hi/lo iHC weights cache per weight tensor,
        handle inference_mode tensors, evict freed weights cleanly, and preserve
        tight prefill parity at unaligned token counts (T=1537)."""
        import gc

        device = torch.device("cuda")
        torch.manual_seed(919)
        C = 3072
        T = 1537  # > _PREFILL_GEMM_MIN_TOKENS (1536), unaligned
        fn = torch.randn(8, 4 * C, device=device, dtype=torch.float32) * 0.02
        scale = torch.tensor([0.5, 0.5], device=device, dtype=torch.float32)
        base = torch.randn(8, device=device, dtype=torch.float32) * 0.1
        fn_h = torch.randn(4, 4 * C, device=device, dtype=torch.float32) * 0.02
        scale_h = torch.tensor([0.5], device=device, dtype=torch.float32)
        base_h = torch.randn(4, device=device, dtype=torch.float32) * 0.1
        gamma = (torch.randn(C, device=device) * 0.1 + 1.0).to(torch.bfloat16)
        post_w = (torch.randn(C, device=device) * 0.1 + 1.0).to(torch.bfloat16)
        kw = dict(norm_eps=1e-5, hc_eps=1e-6, rms_eps=1e-5, magnitude=2.0)

        streams = (torch.randn(T, 4, C, device=device) * 0.4).to(torch.bfloat16)
        sub = (torch.randn(T, C, device=device) * 0.4).to(torch.bfloat16)
        post_p = torch.rand(T, 4, device=device, dtype=torch.float32) + 0.1

        from rtp_llm.models_py.modules.hy4flash import norm_kernels

        with torch.inference_mode():
            unfused_ref = _eager_combine(post_p, sub, streams)
            pre_u, post_u = _eager_pre_post(
                unfused_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
            )
            mf_u = (
                (pre_u.unsqueeze(-1) * unfused_ref.float())
                .sum(dim=-2)
                .to(torch.bfloat16)
                .float()
            )
            h_u_ref = (
                mf_u
                * torch.rsqrt(mf_u.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                * gamma.float()
            ).to(torch.bfloat16)
            su_bf, pu_bf, hu_bf = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                post_p, sub, streams.clone(), fn, scale, base, gamma, **kw
            )
            self.assertTrue(torch.equal(su_bf, unfused_ref))
            self.assertLess(_max_abs_diff(pu_bf, post_u), 5e-5)
            torch.testing.assert_close(hu_bf, h_u_ref, rtol=2e-2, atol=2e-2)

            normed = norm_kernels.rmsnorm_fused(sub, post_w, 1e-5)
            merged_ref = _eager_combine(post_p, normed, streams)
            pre_r, post_r = _eager_pre_post(
                merged_ref, fn, scale, base, norm_eps=1e-5, hc_eps=1e-6, magnitude=2.0
            )
            mf = (
                (pre_r.unsqueeze(-1) * merged_ref.float())
                .sum(dim=-2)
                .to(torch.bfloat16)
                .float()
            )
            inv = torch.rsqrt(mf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            h_ref = (mf * inv * gamma.float()).to(torch.bfloat16)

            s_bf, p_bf, h_bf = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                post_p,
                sub,
                streams.clone(),
                fn,
                scale,
                base,
                gamma,
                post_norm_w=post_w,
                post_norm_eps=1e-5,
                **kw,
            )
            s_fp8, p_fp8, h_fp8, _ = hc_pre_kernel.ihc_combine_pre_mix_rmsnorm(
                post_p,
                sub,
                streams.clone(),
                fn,
                scale,
                base,
                gamma,
                return_fp8_ue8m0=True,
                post_norm_w=post_w,
                post_norm_eps=1e-5,
                **kw,
            )
            self.assertTrue(torch.equal(s_bf, s_fp8))
            torch.testing.assert_close(s_bf, merged_ref, rtol=2e-2, atol=2e-2)
            self.assertLess(_max_abs_diff(p_bf, post_r), 5e-4)
            self.assertTrue(torch.equal(p_bf, p_fp8))
            self.assertTrue(torch.equal(h_bf, h_fp8))
            torch.testing.assert_close(h_bf, h_ref, rtol=2e-2, atol=2e-2)

            flat_m = merged_ref.view(T, 4 * C).float()
            hmix = torch.nn.functional.linear(flat_m, fn_h) * torch.rsqrt(
                flat_m.pow(2).mean(dim=-1, keepdim=True) + 1e-5
            )
            h_pre = torch.sigmoid(hmix * scale_h + base_h) + 1e-6
            h_col = (
                (h_pre.unsqueeze(-1) * merged_ref.float())
                .sum(dim=-2)
                .to(torch.bfloat16)
                .float()
            )
            h_head_ref = (
                h_col
                * torch.rsqrt(h_col.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                * gamma.float()
            ).to(torch.bfloat16)
            head_out = hc_pre_kernel.ihc_combine_head_rmsnorm(
                post_p,
                sub,
                streams.clone(),
                fn_h,
                scale_h,
                base_h,
                gamma,
                norm_eps=1e-5,
                hc_eps=1e-6,
                rms_eps=1e-5,
                post_norm_w=post_w,
                post_norm_eps=1e-5,
            )
            torch.testing.assert_close(head_out, h_head_ref, rtol=2e-2, atol=2e-2)

            # Weakref cache hit + eviction check when original weight is freed
            t1 = hc_pre_kernel._get_fn_hilo(fn)
            t2 = hc_pre_kernel._get_fn_hilo(fn)
            self.assertIs(t1, t2)
            fn_tmp = torch.randn(8, 4 * C, device=device, dtype=torch.float32) * 0.02
            ver_tmp = -1 if fn_tmp.is_inference() else int(fn_tmp._version)
            key_tmp = (
                int(fn_tmp.data_ptr()),
                ver_tmp,
                int(fn_tmp.shape[0]),
                int(
                    device.index
                    if device.index is not None
                    else torch.cuda.current_device()
                ),
            )
            _ = hc_pre_kernel._get_fn_hilo(fn_tmp)
            self.assertIn(key_tmp, hc_pre_kernel._FN_HILO_CACHE)
            del fn_tmp
            gc.collect()
            ref_entry = (
                hc_pre_kernel._FN_HILO_CACHE[key_tmp]
                if key_tmp in hc_pre_kernel._FN_HILO_CACHE
                else None
            )
            self.assertTrue(ref_entry is None or ref_entry[0]() is None)


if __name__ == "__main__":
    unittest.main()
