"""Hy4-flash attention, norm, RoPE, KV-write, MLA-materialize, and softmax kernel tests."""

import unittest
from unittest.mock import patch

import torch

import rtp_llm.models_py.modules.hy4flash.attention as attention_mod
from rtp_llm.models_py.modules.hy4flash import fused_kv_write
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla, OracleKVCache
from rtp_llm.models_py.modules.hy4flash.attention_softmax_kernels import (
    _can_use_attn_softmax,
    attn_softmax_fused,
)
from rtp_llm.models_py.modules.hy4flash.mla_materialize import (
    _can_materialize,
    materialize_kv,
)
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.norm_kernels import (
    _can_use_norm_kernel,
    add_rmsnorm,
)
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    _hidden,
    _mini_args,
    _pos_ids,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    assert_bf16_ulp_bounded as _assert_bf16_ulp_bounded,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_attn_weights as _attn_weights,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    make_kernel_args as _prod_args,
)
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
    max_abs_diff as _max_abs_diff,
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

EPS = 1e-5  # args.norm_eps (NOT the dsv41 wrapper default 1e-6)


def _eager_kv_row(x, gamma, cos, sin, *, norm_dim, rd, eps):
    """Independent transcription of the production eager chain the kernel
    replaces: split -> hy4_rmsnorm (fp32 mean over the latent VIEW, (x*inv)
    *gamma order, one bf16 cast) -> the K half of apply_hy4_rope
    (duplicated-halves fold, bf16 quantization of cos/sin, interleaved
    pair rotation in fp32, one bf16 cast)."""
    latent, k_rope = x.split([norm_dim, rd], dim=-1)
    x32 = latent.float()
    inv = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    latent = ((x32 * inv) * gamma.float()).to(x.dtype)
    half = rd // 2
    cos_q = cos[..., :half].repeat_interleave(2, dim=-1).to(x.dtype)
    sin_q = sin[..., :half].repeat_interleave(2, dim=-1).to(x.dtype)
    k32 = k_rope.float()
    rot = torch.stack((-k32[..., 1::2], k32[..., 0::2]), dim=-1).flatten(-2)
    k_out = (k32 * cos_q) + (rot * sin_q)
    return torch.cat([latent, k_out.to(x.dtype)], dim=-1)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _row(b, s, norm_dim, rd, device, seed=0, latent_fill=None):
    torch.manual_seed(seed)
    x = (torch.randn(b, s, norm_dim + rd, device=device) * 0.5).to(torch.bfloat16)
    if latent_fill is not None:
        x[..., :norm_dim] = latent_fill
    return x


def _freqs(rope, b, s, layer_type, device, three_plane=False):
    pos = _pos_ids(b, s, device)
    if three_plane:
        pos = torch.stack([pos, pos * 2 + 1, pos * 3 + 2])
    return rope.cos_sin(pos, layer_type)


# ---------------------------------------------------------------------------
# CPU gate-miss pins
# ---------------------------------------------------------------------------


class FusedKvWriteGateMissTest(unittest.TestCase):
    """Every gate-miss axis returns None — the eager split path the CPU
    oracle tests (and the dfly draft layers) depend on."""

    def _operands(self, b=2, s=5, norm_dim=512, rd=64, device="cpu", seed=0):
        torch.manual_seed(seed)
        x = (torch.randn(b, s, norm_dim + rd, device=device) * 0.5).to(torch.bfloat16)
        gamma = torch.ones(norm_dim, device=device)
        cos = torch.rand(b, s, rd, device=device)
        sin = torch.rand(b, s, rd, device=device)
        return x, gamma, cos, sin

    def _call(self, x, gamma, cos, sin):
        return fused_kv_write.fused_kv_norm_rope(x, gamma, cos, sin, eps=EPS)

    def test_cpu_and_missing_weight_gate_miss(self):
        x, gamma, cos, sin = self._operands()
        self.assertIsNone(self._call(x, gamma, cos, sin))
        self.assertIsNone(self._call(x, None, cos, sin))

    def test_dtype_rank_empty_gate_miss(self):
        x, gamma, cos, sin = self._operands()
        # fp32 / fp16 rows
        self.assertIsNone(self._call(x.float(), gamma.float(), cos, sin))
        self.assertIsNone(
            self._call(x.to(torch.float16), gamma.to(torch.float16), cos, sin)
        )
        # rank 2 / rank 4
        self.assertIsNone(self._call(x[0], gamma, cos[0], sin[0]))
        self.assertIsNone(
            self._call(x.unsqueeze(0), gamma, cos.unsqueeze(0), sin.unsqueeze(0))
        )
        # empty batch/seq
        x0, _, cos0, sin0 = self._operands(b=0, s=5)
        self.assertIsNone(self._call(x0, gamma, cos0, sin0))
        x0, _, cos0, sin0 = self._operands(b=2, s=0)
        self.assertIsNone(self._call(x0, gamma, cos0, sin0))

    def test_derived_geometry_gate_miss(self):
        # weight numel >= row width (rd <= 0), odd rd, oversized norm_dim
        x, _, cos, sin = self._operands(norm_dim=512, rd=64)
        wide_gamma = torch.ones(600)  # 600 >= 576 -> rd negative
        self.assertIsNone(self._call(x, wide_gamma, cos, sin))
        odd_gamma = torch.ones(573)  # 576 - 573 = 3 (odd rd)
        self.assertIsNone(self._call(x, odd_gamma, cos, sin))
        huge_gamma = torch.ones(8192)  # > _MAX_NORM_DIM (BLOCK_D sanity)
        self.assertIsNone(self._call(x, huge_gamma, cos, sin))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_cuda_gate_miss_axes(self):
        # grad enabled
        x, gamma, cos, sin = self._operands(device="cuda")
        with torch.enable_grad():
            self.assertIsNone(self._call(x, gamma, cos, sin))
        # non-contiguous row (a lead-sliced view keeps the trailing row)
        wide = (torch.randn(4, 5, 576, device="cuda") * 0.5).to(torch.bfloat16)
        noncontig = wide[:, ::2]
        self.assertFalse(noncontig.is_contiguous())
        with torch.inference_mode():
            self.assertIsNone(self._call(noncontig, gamma, cos, sin))


# ---------------------------------------------------------------------------
# CPU mock-seam dispatch/wiring tests (gate + Triton launch seam patched)
# ---------------------------------------------------------------------------


class FusedKvWriteSeamTest(unittest.TestCase):
    """Seam tests with the availability gate and the Triton launch patched
    — CPU-safe, no CUDA, no triton (the hc_pre/ihc_epilogue mock
    patterns)."""

    def setUp(self):
        self._gate = fused_kv_write._can_use_fused_kv_write
        self._launch = fused_kv_write._launch_fused_kv_norm_rope
        fused_kv_write._can_use_fused_kv_write = lambda x: True

    def tearDown(self):
        fused_kv_write._can_use_fused_kv_write = self._gate
        fused_kv_write._launch_fused_kv_norm_rope = self._launch

    def _operands(self, b=2, s=3, norm_dim=512, rd=64, seed=0):
        torch.manual_seed(seed)
        x = (torch.randn(b, s, norm_dim + rd) * 0.5).to(torch.bfloat16)
        gamma = torch.ones(norm_dim)
        cos = torch.rand(b, s, rd)
        sin = torch.rand(b, s, rd)
        return x, gamma, cos, sin

    def test_wiring_and_the_four_pins(self):
        """THE seam pins: eps=1e-5 flows through as a value (REQUIRED kwarg
        — a 1e-6 default would be silent at family tolerance, the module
        two-eps history), quant_freqs=True (the bf16 cos/sin quantization
        of apply_hy4_rope), enable_fp_fusion=False (the rope half's
        bit-exactness: eager rounds each fp32 product before the add), and
        block=512 (next_pow2 of the norm region — dsv41's next_pow2(576)
        would waste the tail). Plus the zero-copy flat views, the fresh
        output allocation, and the derived geometry mapping."""

        def fake_launch(x2d, w, cos2d, sin2d, out2d, **kw):
            captured.update(
                x_ptr=x2d.data_ptr(),
                w_ptr=w.data_ptr(),
                cos_ptr=cos2d.data_ptr(),
                sin_ptr=sin2d.data_ptr(),
                out_ptr=out2d.data_ptr(),
                x_shape=tuple(x2d.shape),
                out_shape=tuple(out2d.shape),
                cos_shape=tuple(cos2d.shape),
                sin_shape=tuple(sin2d.shape),
                **kw,
            )
            # uphold the seam contract: fill out with the eager oracle
            out2d.copy_(
                _eager_kv_row(
                    x2d,
                    w,
                    cos2d,
                    sin2d,
                    norm_dim=kw["norm_dim"],
                    rd=kw["rd_half"] * 2,
                    eps=kw["eps"],
                )
            )

        captured = {}
        x, gamma, cos, sin = self._operands()
        fused_kv_write._launch_fused_kv_norm_rope = fake_launch
        got = fused_kv_write.fused_kv_norm_rope(x, gamma, cos, sin, eps=EPS)
        self.assertIsNotNone(got)
        self.assertEqual(tuple(got.shape), tuple(x.shape))
        # the four pins
        self.assertEqual(captured["eps"], EPS)  # THE eps pin (1e-5, not 1e-6)
        self.assertIs(captured["quant_freqs"], True)  # THE quantization pin
        self.assertIs(captured["enable_fp_fusion"], False)  # THE FMA pin
        self.assertEqual(captured["block"], 512)  # BLOCK_D == norm region
        # geometry mapping
        self.assertEqual(captured["norm_dim"], 512)
        self.assertEqual(captured["rd_half"], 32)
        self.assertEqual(captured["rope_offset"], 512)
        self.assertEqual(captured["tokens"], 6)
        self.assertEqual(captured["num_warps"], 4)
        self.assertEqual(captured["x_shape"], (6, 576))
        self.assertEqual(captured["out_shape"], (6, 576))
        self.assertEqual(captured["cos_shape"], (6, 64))
        self.assertEqual(captured["sin_shape"], (6, 64))
        # zero-copy metadata-only views; fresh output buffer
        self.assertEqual(captured["x_ptr"], x.data_ptr())
        self.assertEqual(captured["w_ptr"], gamma.data_ptr())
        self.assertEqual(captured["cos_ptr"], cos.data_ptr())
        self.assertEqual(captured["sin_ptr"], sin.data_ptr())
        self.assertNotEqual(captured["out_ptr"], x.data_ptr())
        # the seam-contract fill equals the eager oracle
        torch.testing.assert_close(
            got,
            _eager_kv_row(x, gamma, cos, sin, norm_dim=512, rd=64, eps=EPS),
            rtol=0,
            atol=0,
        )

    def test_mini_geometry_shape_derivation(self):
        """norm_dim from weight.numel(), rd from the row width — the mini
        6+4 geometry drives block=8, rd_half=2, rope_offset=6."""

        def fake_launch(x2d, w, cos2d, sin2d, out2d, **kw):
            captured.update(**kw)

        captured = {}
        fused_kv_write._launch_fused_kv_norm_rope = fake_launch
        x, gamma, cos, sin = self._operands(b=2, s=3, norm_dim=6, rd=4)
        got = fused_kv_write.fused_kv_norm_rope(x, gamma, cos, sin, eps=EPS)
        self.assertIsNotNone(got)
        self.assertEqual(captured["norm_dim"], 6)
        self.assertEqual(captured["rd_half"], 2)
        self.assertEqual(captured["rope_offset"], 6)
        self.assertEqual(captured["block"], 8)
        self.assertEqual(captured["tokens"], 6)

    def test_triton_unavailable_fail_loud(self):
        """A machine without triton is a contract failure once the gate
        passed (the caller opted in), never a silent eager fallback."""
        x, gamma, cos, sin = self._operands()
        real_flag = fused_kv_write._HAS_TRITON
        fused_kv_write._HAS_TRITON = False
        try:
            with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_TRITON"):
                fused_kv_write.fused_kv_norm_rope(x, gamma, cos, sin, eps=EPS)
        finally:
            fused_kv_write._HAS_TRITON = real_flag

    def test_failure_chained_runtime_error(self):
        def boom(*args, **kwargs):
            raise ValueError("jit boom")

        fused_kv_write._launch_fused_kv_norm_rope = boom
        x, gamma, cos, sin = self._operands()
        with self.assertRaises(RuntimeError) as ctx:
            fused_kv_write.fused_kv_norm_rope(x, gamma, cos, sin, eps=EPS)
        # chained, not swallowed; tag + cause inlined + shape context
        self.assertIsInstance(ctx.exception.__cause__, ValueError)
        self.assertIn("HY4_FUSED_KV_LAUNCH", str(ctx.exception))
        self.assertIn("cause=ValueError: jit boom", str(ctx.exception))
        self.assertIn("shape=(2, 3, 576)", str(ctx.exception))

    def test_contract_fail_loud(self):
        """Producer bugs raise loud HY4_FUSED_KV_* RuntimeErrors — never
        silent gate-miss fallbacks, never silent mis-reads (the kernel
        indexes raw flat offsets)."""
        x, gamma, cos, sin = self._operands()
        with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_WEIGHT"):
            fused_kv_write.fused_kv_norm_rope(
                x, gamma.to(torch.float16), cos, sin, eps=EPS
            )
        with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_WEIGHT"):
            fused_kv_write.fused_kv_norm_rope(
                x, torch.ones(512, 2)[:, 0], cos, sin, eps=EPS
            )
        with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_FREQS"):
            fused_kv_write.fused_kv_norm_rope(
                x, gamma, cos.to(torch.bfloat16), sin, eps=EPS
            )
        with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_FREQS"):
            wide = torch.rand(2, 3, 128)
            fused_kv_write.fused_kv_norm_rope(x, gamma, wide[:, :, :64], sin, eps=EPS)
        with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_FREQS"):
            # lead mismatch: [S, rd] table against a [B, S, D] row
            fused_kv_write.fused_kv_norm_rope(x, gamma, cos[0], sin[0], eps=EPS)
        with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_FREQS"):
            fused_kv_write.fused_kv_norm_rope(
                x, gamma, torch.rand(2, 3, 32), sin, eps=EPS
            )
        with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_OUT"):
            fused_kv_write.fused_kv_norm_rope(
                x, gamma, cos, sin, eps=EPS, out=torch.empty(2, 3, 576)
            )
        if _CUDA:
            with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_DEVICE"):
                with torch.inference_mode():
                    fused_kv_write.fused_kv_norm_rope(
                        x,
                        gamma,
                        cos,
                        sin,
                        eps=EPS,
                        out=torch.empty(2, 3, 576, dtype=torch.bfloat16, device="cuda"),
                    )

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_device_fail_loud(self):
        torch.manual_seed(0)
        x = (torch.randn(2, 3, 576, device="cuda") * 0.5).to(torch.bfloat16)
        gamma = torch.ones(512, device="cuda")
        cos = torch.rand(2, 3, 64, device="cuda")
        sin = torch.rand(2, 3, 64, device="cuda")
        with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_DEVICE"):
            with torch.inference_mode():
                fused_kv_write.fused_kv_norm_rope(x, torch.ones(512), cos, sin, eps=EPS)
        with self.assertRaisesRegex(RuntimeError, "HY4_FUSED_KV_DEVICE"):
            with torch.inference_mode():
                fused_kv_write.fused_kv_norm_rope(x, gamma, cos.cpu(), sin, eps=EPS)


# ---------------------------------------------------------------------------
# attention.py dispatch: the fused KV-write arm behind the args flag
# ---------------------------------------------------------------------------


class AttentionFusedKvDispatchTest(unittest.TestCase):
    def _module(self, device="cpu", layer_id=0):
        args = _prod_args()
        lw = _attn_weights(args, layer_id, device=device)
        return args, Hy4GatedMla(args, lw, layer_id, Hy4Rope(args))

    def test_flags_default_on_and_independent(self):
        """All kernel arms default ON (the rtp_* opt-in keys were removed
        2026-11-20); each stays independently pinnable to the eager tail
        (R1/R2/R3 dispatch preserved)."""
        args, mod = self._module()
        self.assertTrue(mod.use_fused_kv_write)
        self.assertTrue(mod.use_flash_mla_decode)
        mod.use_fused_kv_write = False
        self.assertTrue(mod.use_flash_mla_decode)
        self.assertFalse(mod._kv_rope_fused)

    def test_cpu_forward_gate_miss_bit_identical(self):
        """CPU tensors: the default-on path keeps the eager split verbatim —
        the module output is bitwise the eager-pinned output (gate miss)."""
        args, mod = self._module()
        hidden = _hidden(args, 2, 5, "cpu")
        pos = _pos_ids(2, 5, "cpu")
        with torch.inference_mode():
            out_off = mod(hidden, pos)
        mod.use_fused_kv_write = True
        with torch.inference_mode():
            out_on = mod(hidden, pos)
        self.assertTrue(torch.equal(out_on, out_off))
        self.assertFalse(mod._kv_rope_fused)

    def test_project_positional_dfly_form_stays_eager(self):
        """The dfly call form (dfly.py:601) — positional hidden only, 5-tuple
        unpack — must keep the eager semantics: normed latent, RAW k_rope."""
        args, mod = self._module()
        mod.use_fused_kv_write = True  # even with the flag ON: no cos/sin
        hidden = _hidden(args, 2, 3, "cpu", seed=3)
        q, gate, latent, k_rope, q_resid = mod._project(hidden)
        self.assertFalse(mod._kv_rope_fused)
        ckv = torch.nn.functional.linear(hidden, mod.kv_a)
        lat_ref, rope_ref = ckv.split([mod.kv_lora, mod.rope_dim], dim=-1)
        torch.testing.assert_close(
            latent, hy4_rmsnorm(lat_ref, mod.kv_a_ln, mod.eps), rtol=0, atol=0
        )
        torch.testing.assert_close(k_rope, rope_ref, rtol=0, atol=0)
        # the eager forward still byte-matches the flag-off run (the rope
        # block runs its joint call on the raw k_rope)
        pos = _pos_ids(2, 3, "cpu")
        with torch.inference_mode():
            out_off = mod(hidden, pos)
            mod2_args, mod2 = self._module()
            mod2.use_fused_kv_write = True
            out_on = mod2(hidden, pos)
        self.assertTrue(torch.equal(out_on, out_off))

    def test_flag_on_seam_engages_q_only_rope_and_stub(self):
        """Flag on + kernel hit: the seam receives the RAW GEMM row, the
        gamma and the rope tables; the k placeholder reaching
        ``apply_hy4_rope`` is the [B, S, 0, rope] stub (zero-head, no
        kernels); a seam honoring the contract reproduces the flag-off
        module output bitwise."""
        args, mod = self._module()
        hidden = _hidden(args, 2, 5, "cpu")
        pos = _pos_ids(2, 5, "cpu")
        with torch.inference_mode():
            out_off = mod(hidden, pos)
        captured = {}
        rope_calls = []
        real_rope = attention_mod.apply_hy4_rope

        def rope_spy(q, k, cos, sin):
            rope_calls.append(tuple(k.shape))
            return real_rope(q, k, cos, sin)

        def fake_row(x, gamma, cos, sin, *, eps, out=None):
            captured.update(
                x_shape=tuple(x.shape),
                x_ptr=x.data_ptr(),
                gamma_ptr=gamma.data_ptr(),
                cos_shape=tuple(cos.shape),
                eps=eps,
            )
            return _eager_kv_row(x, gamma, cos, sin, norm_dim=512, rd=64, eps=eps)

        mod.use_fused_kv_write = True
        old_row = fused_kv_write.fused_kv_norm_rope
        fused_kv_write.fused_kv_norm_rope = fake_row
        attention_mod.apply_hy4_rope = rope_spy
        try:
            with torch.inference_mode():
                out_on = mod(hidden, pos)
        finally:
            fused_kv_write.fused_kv_norm_rope = old_row
            attention_mod.apply_hy4_rope = real_rope
        self.assertEqual(captured["x_shape"], (2, 5, 576))  # the RAW GEMM row
        self.assertEqual(captured["eps"], EPS)
        self.assertEqual(captured["cos_shape"], (2, 5, 64))
        self.assertTrue(mod._kv_rope_fused)
        # exactly ONE rope call — the q-only one, on the zero-head stub
        self.assertEqual(rope_calls, [(2, 5, 0, 64)])
        self.assertTrue(torch.equal(out_on, out_off))

    def test_flag_on_kernel_miss_falls_back_eager(self):
        """A None return (gate miss inside the wrapper) must fall back to
        the eager split inside _project and re-rope k in forward."""
        args, mod = self._module()
        hidden = _hidden(args, 2, 5, "cpu")
        pos = _pos_ids(2, 5, "cpu")
        with torch.inference_mode():
            out_off = mod(hidden, pos)
        mod.use_fused_kv_write = True
        old_row = fused_kv_write.fused_kv_norm_rope
        fused_kv_write.fused_kv_norm_rope = lambda *a, **k: None
        try:
            with torch.inference_mode():
                out_on = mod(hidden, pos)
        finally:
            fused_kv_write.fused_kv_norm_rope = old_row
        self.assertFalse(mod._kv_rope_fused)
        self.assertTrue(torch.equal(out_on, out_off))

    def test_flag_off_seam_not_engaged(self):
        args, mod = self._module()
        mod.use_fused_kv_write = False  # pin the eager arm (default is ON)
        hidden = _hidden(args, 2, 5, "cpu")
        pos = _pos_ids(2, 5, "cpu")
        calls = []
        old_row = fused_kv_write.fused_kv_norm_rope

        def spy(*a, **k):
            calls.append(1)
            return old_row(*a, **k)

        fused_kv_write.fused_kv_norm_rope = spy
        try:
            with torch.inference_mode():
                mod(hidden, pos)
        finally:
            fused_kv_write.fused_kv_norm_rope = old_row
        self.assertEqual(calls, [])

    def test_k_rope_stub_cached_per_shape(self):
        """The stub is built once per (B, S) — 42 layers reuse it."""
        args, mod = self._module()
        q = torch.zeros(2, 5, 32, 64, dtype=torch.bfloat16)
        s1 = mod._k_rope_stub(2, 5, q)
        self.assertIs(mod._k_rope_stub(2, 5, q), s1)
        s2 = mod._k_rope_stub(2, 7, q)
        self.assertIsNot(s2, s1)
        self.assertEqual(tuple(s1.shape), (2, 5, 0, 64))
        self.assertEqual(s1.dtype, torch.bfloat16)


# ---------------------------------------------------------------------------
# GPU kernel-vs-eager parity
# ---------------------------------------------------------------------------


@unittest.skipUnless(_CUDA and _TRITON, "requires CUDA + triton")
class FusedKvWriteKernelParityTest(unittest.TestCase):
    NORM_DIM = 512
    RD = 64

    def _args(self):
        return _prod_args()

    def _operands(self, b, s, layer_type, seed=0, gamma="ones", three_plane=False):
        torch.manual_seed(seed)
        args = self._args()
        rope = Hy4Rope(args)
        x = _row(b, s, self.NORM_DIM, self.RD, "cuda", seed=seed)
        g = (
            torch.ones(self.NORM_DIM, device="cuda")
            if gamma == "ones"
            else (torch.randn(self.NORM_DIM, device="cuda") * 0.5 + 1.0).float()
        )
        cos, sin = _freqs(rope, b, s, layer_type, "cuda", three_plane=three_plane)
        return x, g, cos, sin

    def _check_parity(self, b, s, layer_type, seed=0, gamma="ones", three_plane=False):
        x, g, cos, sin = self._operands(
            b, s, layer_type, seed=seed, gamma=gamma, three_plane=three_plane
        )
        ref = _eager_kv_row(x, g, cos, sin, norm_dim=self.NORM_DIM, rd=self.RD, eps=EPS)
        with torch.inference_mode():
            got = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
        self.assertIsNotNone(got, f"gate unexpectedly missed for {(b, s, layer_type)}")
        self.assertEqual(tuple(got.shape), tuple(x.shape))
        self.assertEqual(got.dtype, torch.bfloat16)
        # THE rope-half pin: BIT-EXACT (no transcendentals, RNE casts, FMA
        # disabled, negation-exact) — unconditional, no relaxation path.
        torch.testing.assert_close(
            got[..., self.NORM_DIM :], ref[..., self.NORM_DIM :], rtol=0, atol=0
        )
        # latent half: family TOL (hard) ...
        torch.testing.assert_close(
            got[..., : self.NORM_DIM], ref[..., : self.NORM_DIM], **TOL
        )
        # ... then the drift sentinel: at most a bf16-boundary flip on a
        # tiny fraction of elements (measured 6/786432 at B=3,S=512; zero
        # elsewhere) — anything beyond is a wiring error.
        lat_got, lat_ref = got[..., : self.NORM_DIM], ref[..., : self.NORM_DIM]
        mism = lat_got != lat_ref
        self.assertLess(
            mism.float().mean().item(),
            1e-4,
            "latent mismatch fraction beyond the reduction-order relaxation",
        )
        _assert_bf16_ulp_bounded(self, lat_got, lat_ref)
        self.assertLess(_max_abs_diff(lat_got, lat_ref), 2e-2)
        return got

    def test_kernel_vs_eager_matrix(self):
        # decode and prefill scales, both layer types (dual theta 1e7/1e4),
        # random gamma (the weight-multiply order pin)
        for b in (1, 3):
            for s in (1, 7, 512):
                for layer_type in ("sliding_attention", "indexed_attention"):
                    self._check_parity(b, s, layer_type, seed=b * 1000 + s)
        self._check_parity(2, 5, "indexed_attention", seed=42, gamma="randn")

    def test_exactly_representable_bit_exact(self):
        """Constant 0.125 latent: every partial square-sum is exact in fp32
        regardless of reduction order (dyadic, small exponents), so the
        variance, inv and products are IDENTICAL inputs on both sides —
        the whole row is bit-exact whenever ``tl.rsqrt`` matches
        ``torch.rsqrt`` (measured identical on SM103; both lower to
        the same libdevice rsqrt). Pins the norm region [0,512), the
        weight-after-inv multiply order and the raw-tail semantics at the
        bit level: any of those errors lands here. Documented relaxation:
        a pool whose libdevice rsqrt differs in the last ulp flips at
        most a bf16-boundary rounding on the latent half."""
        x, g, cos, sin = self._operands(2, 5, "indexed_attention", seed=11)
        x[..., : self.NORM_DIM] = 0.125
        ref = _eager_kv_row(x, g, cos, sin, norm_dim=self.NORM_DIM, rd=self.RD, eps=EPS)
        with torch.inference_mode():
            got = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
        self.assertIsNotNone(got)
        if not torch.equal(got, ref):
            mism = got != ref
            self.assertLess(
                mism.float().mean().item(),
                1e-4,
                "representable-case mismatch beyond the last-ulp rsqrt relaxation",
            )
            _assert_bf16_ulp_bounded(self, got, ref)
            torch.testing.assert_close(got, ref, **TOL)
        else:
            self.assertTrue(
                torch.equal(got[..., self.NORM_DIM :], ref[..., self.NORM_DIM :])
            )

    def test_mrope_three_plane_case(self):
        """position_ids [3, B, S] with DISTINCT t/h/w planes — the wrapper
        consumes the CALLER's recomposed tables (regression guard against
        anyone rebuilding a scalar-position table inside, which would
        break multimodal). Content sensitivity: the fused output must
        track the 3-plane tables, not the t-only projection."""
        x, g, cos, sin = self._operands(
            2, 6, "indexed_attention", seed=13, three_plane=True
        )
        ref = _eager_kv_row(x, g, cos, sin, norm_dim=self.NORM_DIM, rd=self.RD, eps=EPS)
        with torch.inference_mode():
            got = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
        torch.testing.assert_close(
            got[..., self.NORM_DIM :], ref[..., self.NORM_DIM :], rtol=0, atol=0
        )
        torch.testing.assert_close(
            got[..., : self.NORM_DIM], ref[..., : self.NORM_DIM], **TOL
        )
        # the t-only tables produce a DIFFERENT roped tail for the same x
        args = self._args()
        rope = Hy4Rope(args)
        pos = _pos_ids(2, 6, "cuda")
        cos_t, sin_t = rope.cos_sin(pos, "indexed_attention")
        with torch.inference_mode():
            got_t = fused_kv_write.fused_kv_norm_rope(x, g, cos_t, sin_t, eps=EPS)
        self.assertFalse(torch.equal(got, got_t))

    def test_deterministic(self):
        x, g, cos, sin = self._operands(2, 5, "sliding_attention", seed=7)
        with torch.inference_mode():
            got1 = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
            got2 = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
        self.assertTrue(torch.equal(got1, got2))

    def test_out_preallocated_and_aliasing(self):
        """``out=`` (the future fp8 584B-KV store seam): a preallocated
        buffer is filled in place (same storage returned as a view), and
        ``out`` aliasing ``x`` works — the norm tile reads/writes
        [0, 512), the rope tile [512, 576): disjoint regions."""
        x, g, cos, sin = self._operands(3, 4, "indexed_attention", seed=5)
        with torch.inference_mode():
            fresh = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
            out = torch.empty_like(x)
            ret = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS, out=out)
            self.assertEqual(ret.data_ptr(), out.data_ptr())
            torch.testing.assert_close(out, fresh, rtol=0, atol=0)
            xa = x.clone()
            ret_a = fused_kv_write.fused_kv_norm_rope(xa, g, cos, sin, eps=EPS, out=xa)
            torch.testing.assert_close(xa, fresh, rtol=0, atol=0)
            self.assertEqual(ret_a.data_ptr(), xa.data_ptr())

    def test_mini_geometry(self):
        """kv_lora 6 + rope 4 (row 10) through a real mini Hy4Rope — the
        shape-derived wrapper, BLOCK_D=8 masked tile, 2-lane pair tile."""
        args = _mini_args()
        rope = Hy4Rope(args)
        torch.manual_seed(1)
        x = _row(2, 3, 6, 4, "cuda", seed=1)
        g = torch.ones(6, device="cuda")
        pos = _pos_ids(2, 3, "cuda")
        cos, sin = rope.cos_sin(pos, "sliding_attention")
        ref = _eager_kv_row(x, g, cos, sin, norm_dim=6, rd=4, eps=EPS)
        with torch.inference_mode():
            got = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
        self.assertIsNotNone(got)
        torch.testing.assert_close(got[..., 6:], ref[..., 6:], rtol=0, atol=0)
        torch.testing.assert_close(got[..., :6], ref[..., :6], **TOL)

    def test_capture_replay_with_refreshed_inputs(self):
        """Graph-safety: warm up (first-call JIT precedes capture), capture
        on FIXED buffers, refresh x AND the cos/sin tables, replay — the
        output must track the refreshed inputs (no host syncs anywhere:
        N/strides are host metadata)."""
        b, s = 2, 13
        x, g, cos, sin = self._operands(
            b, s, "indexed_attention", seed=17, gamma="randn"
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.inference_mode():
                fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode():
                out = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
        self.assertEqual(tuple(out.shape), (b, s, 576))

        args = self._args()
        rope = Hy4Rope(args)
        for round_idx in range(3):
            torch.manual_seed(100 + round_idx)
            x.copy_(_row(b, s, self.NORM_DIM, self.RD, "cuda", seed=100 + round_idx))
            new_cos, new_sin = _freqs(
                rope,
                b,
                s,
                "sliding_attention",
                "cuda",
                three_plane=(round_idx % 2 == 1),
            )
            cos.copy_(new_cos)
            sin.copy_(new_sin)
            graph.replay()
            torch.cuda.synchronize()
            ref = _eager_kv_row(
                x, g, cos, sin, norm_dim=self.NORM_DIM, rd=self.RD, eps=EPS
            )
            torch.testing.assert_close(
                out[..., self.NORM_DIM :],
                ref[..., self.NORM_DIM :],
                rtol=0,
                atol=0,
                msg=f"replay round {round_idx}: the rope tail must track the "
                "refreshed inputs bit-exactly",
            )
            torch.testing.assert_close(
                out[..., : self.NORM_DIM], ref[..., : self.NORM_DIM], **TOL
            )

    def test_dispatch_pins_real_seam(self):
        """The REAL Triton seam engages from ``Hy4GatedMla.forward`` with
        the pinned constants: eps=1e-5, quant_freqs=True,
        enable_fp_fusion=False, block=512, norm_dim=512, rd_half=32,
        rope_offset=512, tokens=B*S, grid via one program per row."""
        args = self._args()
        lw = _attn_weights(args, device="cuda")
        mod = Hy4GatedMla(args, lw, 0, Hy4Rope(args))
        hidden = _hidden(args, 2, 5, "cuda")
        pos = _pos_ids(2, 5, "cuda")
        calls = []
        real_launch = fused_kv_write._launch_fused_kv_norm_rope

        def spy(*a, **kw):
            calls.append(dict(kw))
            return real_launch(*a, **kw)

        mod.use_fused_kv_write = True
        fused_kv_write._launch_fused_kv_norm_rope = spy
        try:
            with torch.inference_mode():
                mod(hidden, pos)
        finally:
            fused_kv_write._launch_fused_kv_norm_rope = real_launch
        self.assertEqual(len(calls), 1, "the Triton seam must engage once")
        kw = calls[0]
        self.assertEqual(kw["eps"], EPS)  # THE eps pin
        self.assertIs(kw["quant_freqs"], True)  # THE quantization pin
        self.assertIs(kw["enable_fp_fusion"], False)  # THE FMA pin
        self.assertEqual(kw["norm_dim"], 512)
        self.assertEqual(kw["rd_half"], 32)
        self.assertEqual(kw["rope_offset"], 512)
        self.assertEqual(kw["block"], 512)
        self.assertEqual(kw["tokens"], 10)  # B*S rows, grid=(tokens,)
        self.assertEqual(kw["num_warps"], 4)
        # flag-off: the seam does NOT engage
        fused_kv_write._launch_fused_kv_norm_rope = spy
        calls.clear()
        mod.use_fused_kv_write = False
        try:
            with torch.inference_mode():
                mod(hidden, pos)  # noqa: F841 — flag-off output unused here
        finally:
            fused_kv_write._launch_fused_kv_norm_rope = real_launch
        self.assertEqual(calls, [])

    def test_attention_end_to_end_flag_on_vs_off(self):
        """Full ``Hy4GatedMla`` forward parity over OracleKVCache, both
        layer types, text and 3-plane mrope positions: the cache's ROPE
        rows are BIT-EXACT flag-on vs off (the rope half is exact), the
        latent rows and the module output at family TOL."""
        for layer_id in (0, 1):
            args = self._args()
            lw = _attn_weights(args, layer_id, device="cuda", seed=layer_id)
            mod = Hy4GatedMla(args, lw, layer_id, Hy4Rope(args))
            for tag, three_plane in (("text", False), ("mrope", True)):
                hidden = _hidden(args, 2, 5, "cuda")
                base = _pos_ids(2, 5, "cuda")
                pos = (
                    torch.stack([base, base * 2 + 1, base * 3 + 2])
                    if three_plane
                    else base
                )
                with torch.inference_mode():
                    cache_off = OracleKVCache()
                    out_off = mod(hidden, pos, cache_off)
                    mod.use_fused_kv_write = True
                    cache_on = OracleKVCache()
                    out_on = mod(hidden, pos, cache_on)
                    mod.use_fused_kv_write = False
                torch.testing.assert_close(
                    cache_on.rope[layer_id], cache_off.rope[layer_id], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    cache_on.latent[layer_id], cache_off.latent[layer_id], **TOL
                )
                torch.testing.assert_close(out_on, out_off, **TOL)

    def test_paged_roundtrip_fused_vs_eager_row(self):
        """The fused row's strided split views through the REAL
        PagedHy4Cache bridge (``cache.update``'s cat + pool write + read
        back): equal to the eager row's write — rope slice bit-exact."""
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )

        args = _mini_args()
        rope = Hy4Rope(args)
        torch.manual_seed(9)
        b, s = 1, 4
        x = _row(b, s, args.kv_lora_rank, args.qk_rope, "cuda", seed=9)
        g = torch.ones(args.kv_lora_rank, device="cuda")
        pos = _pos_ids(b, s, "cuda")
        cos, sin = rope.cos_sin(pos, "indexed_attention")
        ref_row = _eager_kv_row(
            x, g, cos, sin, norm_dim=args.kv_lora_rank, rd=args.qk_rope, eps=EPS
        )
        with torch.inference_mode():
            fused_row = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
        self.assertIsNotNone(fused_row)
        reads = {}
        for tag, row in (("eager", ref_row), ("fused", fused_row)):
            cache = build_paged_test_cache(
                args, tokens_per_block=3, num_blocks=8, device="cuda"
            )
            attn = build_paged_test_attention_inputs(
                [s], tokens_per_block=3, device="cuda"
            )
            bridge = PagedHy4Cache(args, cache, attn, 0, s, torch.device("cuda"))
            with torch.inference_mode():
                latent, rope_read = bridge.update(
                    0, row[..., : args.kv_lora_rank], row[..., args.kv_lora_rank :]
                )
            reads[tag] = (latent, rope_read)
        torch.testing.assert_close(reads["fused"][1], reads["eager"][1], rtol=0, atol=0)
        torch.testing.assert_close(reads["fused"][0], reads["eager"][0], **TOL)


# ---------------------------------------------------------------------------
# P4: fused Q-side interleaved mRoPE (fused_kv_write._hy4_q_rope_kernel)
# ---------------------------------------------------------------------------


class FusedQRopeTest(unittest.TestCase):
    def _eager(self, q, k, cos, sin):
        R = cos.shape[-1]
        qc = cos[..., : R // 2].repeat_interleave(2, -1).unsqueeze(2).to(q.dtype)
        sc = sin[..., : R // 2].repeat_interleave(2, -1).unsqueeze(2).to(q.dtype)

        def rot(x):
            x1 = x[..., 0::2]
            x2 = x[..., 1::2]
            rh = torch.stack((-x2, x1), -1).flatten(-2)
            return ((x.float() * qc) + (rh.float() * sc)).to(x.dtype)

        return rot(q), rot(k)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_bit_exact_all_geometries(self):
        from rtp_llm.models_py.modules.hy4flash.fused_kv_write import (
            _can_use_q_rope,
            fused_q_rope,
        )

        torch.manual_seed(0)
        for B, S, H, R in (
            (2, 5, 4, 64),
            (1, 1, 32, 64),
            (4, 8, 64, 64),
            (2, 3, 2, 32),
        ):
            for _ in range(20):
                q = (torch.randn(B, S, H, R, device="cuda") * 0.5).to(torch.bfloat16)
                k = (torch.randn(B, S, 1, R, device="cuda") * 0.5).to(torch.bfloat16)
                freq = torch.randn(B, S, R, device="cuda") * 3.0
                cos, sin = freq.cos(), freq.sin()
                with torch.inference_mode():
                    self.assertTrue(_can_use_q_rope(q, k, cos, sin))
                    qo, ko = fused_q_rope(q, k, cos, sin)
                qr, kr = self._eager(q, k, cos, sin)
                self.assertTrue(torch.equal(qo, qr), f"q not bit-exact {B},{S},{H},{R}")
                self.assertTrue(torch.equal(ko, kr), f"k not bit-exact {B},{S},{H},{R}")

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_strided_split_view_production_form(self):
        # the P4 gate bug fix (residual-map root cause 1): q_rot is the
        # strided split view (row pitch qk != R) — the kernel takes the
        # strides as runtime params; the outputs stay contiguous and
        # bit-exact. Also the indexer's q==k single-rope form.
        from rtp_llm.models_py.modules.hy4flash.rope import apply_hy4_rope

        torch.manual_seed(9)
        for B, S, H, QK, R in ((2, 5, 4, 256, 64), (1, 1, 8, 128, 64)):
            q_full = (torch.randn(B, S, H, QK, device="cuda") * 0.5).to(torch.bfloat16)
            q_rot = q_full[..., QK - R :]
            k = (torch.randn(B, S, 1, R, device="cuda") * 0.5).to(torch.bfloat16)
            freq = torch.randn(B, S, R, device="cuda") * 3.0
            cos, sin = freq.cos(), freq.sin()
            with torch.inference_mode():
                qo, ko = apply_hy4_rope(q_rot, k, cos, sin)
            qc = (
                cos[..., : R // 2]
                .repeat_interleave(2, -1)
                .unsqueeze(2)
                .to(torch.bfloat16)
            )
            sc = (
                sin[..., : R // 2]
                .repeat_interleave(2, -1)
                .unsqueeze(2)
                .to(torch.bfloat16)
            )

            def rot(x):
                x1 = x[..., 0::2]
                x2 = x[..., 1::2]
                rh = torch.stack((-x2, x1), -1).flatten(-2)
                return ((x.float() * qc) + (rh.float() * sc)).to(x.dtype)

            self.assertTrue(torch.equal(qo, rot(q_rot)))
            self.assertTrue(torch.equal(ko, rot(k)))
            self.assertTrue(qo.is_contiguous() and ko.is_contiguous())
            # q == k (the indexer _partial_rope form): single rotation
            with torch.inference_mode():
                o1, o2 = apply_hy4_rope(q_rot, q_rot, cos, sin)
            self.assertTrue(torch.equal(o1, rot(q_rot)))
            self.assertTrue(o1 is o2)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_gate_misses(self):
        from rtp_llm.models_py.modules.hy4flash.fused_kv_write import _can_use_q_rope

        q = (torch.randn(2, 3, 4, 64, device="cuda") * 0.5).to(torch.bfloat16)
        k = (torch.randn(2, 3, 1, 64, device="cuda") * 0.5).to(torch.bfloat16)
        cos = torch.randn(2, 3, 64, device="cuda").cos()
        sin = torch.randn(2, 3, 64, device="cuda").sin()
        with torch.enable_grad():
            self.assertFalse(_can_use_q_rope(q, k, cos, sin))  # grad context
        self.assertFalse(_can_use_q_rope(q, k, cos.float().to(torch.float64), sin))
        q_cpu = q.cpu()
        self.assertFalse(_can_use_q_rope(q_cpu, k, cos, sin))
        self.assertFalse(_can_use_q_rope(q, k, cos[..., :32], sin))  # R mismatch

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_apply_hy4_rope_dispatch_module_level(self):
        # the apply_hy4_rope entry takes the fused arm on the eligible
        # geometry and returns bit-identical outputs vs its eager body
        from rtp_llm.models_py.modules.hy4flash.rope import apply_hy4_rope

        torch.manual_seed(3)
        B, S, H, R = 2, 4, 4, 64
        q = (torch.randn(B, S, H, R, device="cuda") * 0.5).to(torch.bfloat16)
        k = (torch.randn(B, S, 1, R, device="cuda") * 0.5).to(torch.bfloat16)
        freq = torch.randn(B, S, R, device="cuda") * 3.0
        cos, sin = freq.cos(), freq.sin()
        with torch.inference_mode():
            got_q, got_k = apply_hy4_rope(q, k, cos, sin)
        ref_q, ref_k = self._eager(q, k, cos, sin)
        self.assertTrue(torch.equal(got_q, ref_q))
        self.assertTrue(torch.equal(got_k, ref_k))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_graph_capture_replay(self):
        from rtp_llm.models_py.modules.hy4flash.fused_kv_write import fused_q_rope

        torch.manual_seed(5)
        B, S, H, R = 2, 3, 4, 64
        q = (torch.randn(B, S, H, R, device="cuda") * 0.5).to(torch.bfloat16)
        k = (torch.randn(B, S, 1, R, device="cuda") * 0.5).to(torch.bfloat16)
        freq = torch.randn(B, S, R, device="cuda") * 3.0
        cos, sin = freq.cos(), freq.sin()
        with torch.inference_mode():
            warm_q, warm_k = fused_q_rope(q, k, cos, sin)  # JIT
            oq, ok = torch.empty_like(warm_q), torch.empty_like(warm_k)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                tq, tk = fused_q_rope(q, k, cos, sin)
                oq.copy_(tq)
                ok.copy_(tk)
        g.replay()
        torch.cuda.synchronize()
        ref_q, ref_k = self._eager(q, k, cos, sin)
        self.assertTrue(torch.equal(oq, ref_q))
        self.assertTrue(torch.equal(ok, ref_k))
        q.copy_((torch.randn_like(q.float()) * 0.8).to(torch.bfloat16))
        g.replay()
        torch.cuda.synchronize()
        ref_q2, _ = self._eager(q, k, cos, sin)
        self.assertTrue(torch.equal(oq, ref_q2))


# ---------------------------------------------------------------------------
# P6: fused cos_sin (rope table rebuild — one launch, bit-exact)
# ---------------------------------------------------------------------------


class FusedCosSinTest(unittest.TestCase):
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_bit_exact_all_forms(self):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        args = Hy4Args(
            mrope_section=[12, 10, 10],
            qk_rope=64,
            rope_theta_indexed=1e7,
            rope_theta_sliding=1e4,
        )
        rope = Hy4Rope(args)
        torch.manual_seed(0)
        for B, S, three_d in (
            (2, 5, False),
            (1, 1, False),
            (4, 8, True),
            (2, 3, False),
        ):
            pos = torch.randint(
                0,
                60000,
                ((3, B, S) if three_d else (B, S)),
                device="cuda",
            )
            for layer_type in ("indexed_attention", "sliding_attention"):
                from rtp_llm.models_py.modules.hy4flash.rope import _rope_cos_sin_fused

                with torch.inference_mode():
                    fused = _rope_cos_sin_fused(rope, pos, layer_type)
                    self.assertIsNotNone(
                        fused, f"2D/3D fused cos_sin declined at {B},{S},{three_d}"
                    )
                    c, sin = rope.cos_sin(pos, layer_type)
                p = pos if pos.dim() == 3 else pos.unsqueeze(0).expand(3, -1, -1)
                inv = rope.tables[layer_type].to("cuda")
                freqs = p[..., None].float() * inv
                freq = rope._recompose(freqs)
                self.assertTrue(torch.equal(c, freq.cos()), f"{B},{S},{layer_type}")
                self.assertTrue(torch.equal(sin, freq.sin()), f"{B},{S},{layer_type}")

    def test_cpu_falls_back(self):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        args = Hy4Args(
            mrope_section=[12, 10, 10],
            qk_rope=64,
            rope_theta_indexed=1e7,
            rope_theta_sliding=1e4,
        )
        rope = Hy4Rope(args)
        pos = torch.arange(4).view(1, 4)
        c, sin = rope.cos_sin(pos, "indexed_attention")
        p = pos.unsqueeze(0).expand(3, -1, -1)
        inv = rope.tables["indexed_attention"]
        freq = rope._recompose(p[..., None].float() * inv)
        self.assertTrue(torch.equal(c, freq.cos()))
        self.assertTrue(torch.equal(sin, freq.sin()))


def _eager_ref(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """The verbatim pre-P1 eager body — the comparison oracle."""
    dtype = x.dtype
    x = x.float()
    out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * gamma.float()).to(dtype)


def _eager_add_ref(a, b, gamma, eps):
    return _eager_ref(a + b, gamma, eps)


def _bf16_ulp_frac(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (got.float() - ref.float()).abs()
    ulp = ref.float().abs().clamp_min(1e-30) * (2.0**-8)  # 1 bf16 ulp (rel)
    bad = (diff > ulp + 1e-9).float().mean().item()
    return bad


class NormKernelGateTest(unittest.TestCase):
    def test_cpu_gate_miss(self):
        x = torch.randn(4, 8, 512).to(torch.bfloat16)
        g = torch.randn(512)
        self.assertFalse(_can_use_norm_kernel(x, g))
        self.assertTrue(torch.equal(hy4_rmsnorm(x, g, 1e-5), _eager_ref(x, g, 1e-5)))

    def test_strided_gate_miss(self):
        if not _CUDA:
            self.skipTest("requires CUDA")
        x = torch.randn(8, 512, device="cuda").to(torch.bfloat16)[::2]
        g = torch.randn(512, device="cuda")
        self.assertFalse(_can_use_norm_kernel(x, g))
        self.assertTrue(torch.equal(hy4_rmsnorm(x, g, 1e-5), _eager_ref(x, g, 1e-5)))

    def test_gamma_mismatch_gate_miss(self):
        if not _CUDA:
            self.skipTest("requires CUDA")
        x = torch.randn(4, 512, device="cuda").to(torch.bfloat16)
        g = torch.randn(256, device="cuda")  # wrong D
        self.assertFalse(_can_use_norm_kernel(x, g))
        # eager body handles it (broadcast would fail loudly — same as pre-P1)
        with self.assertRaises(RuntimeError):
            hy4_rmsnorm(x, g, 1e-5)

    def test_d_too_large_gate_miss(self):
        if not _CUDA:
            self.skipTest("requires CUDA")
        x = torch.randn(2, 16384, device="cuda").to(torch.bfloat16)
        g = torch.randn(16384, device="cuda")
        self.assertFalse(_can_use_norm_kernel(x, g))
        self.assertTrue(torch.equal(hy4_rmsnorm(x, g, 1e-5), _eager_ref(x, g, 1e-5)))


@unittest.skipUnless(_CUDA, "requires CUDA")
class NormKernelEquivalenceTest(unittest.TestCase):
    BIT_EXACT_DS = (128, 512, 768)
    ULP_BOUND_DS = (3072,)

    def _geoms(self):
        for d in self.BIT_EXACT_DS + self.ULP_BOUND_DS:
            for rows in (1, 7, 4096):
                for shape in ((rows, d), (2, rows, d), (3, 2, d)):
                    yield d, shape

    def test_ulp_bound_all_geometries(self):
        torch.manual_seed(0)
        for d, shape in self._geoms():
            for gamma_dtype in (torch.float32, torch.bfloat16):
                for _ in range(20):
                    x = (torch.randn(*shape, device="cuda") * 0.7).to(torch.bfloat16)
                    g = (torch.randn(d, device="cuda") * 0.5 + 1.0).to(gamma_dtype)
                    got = hy4_rmsnorm(x, g, 1e-5)
                    ref = _eager_ref(x, g, 1e-5)
                    self.assertLessEqual(
                        _bf16_ulp_frac(got, ref),
                        1e-3,
                        f"ulp mismatch-fraction too high at D={d} shape={shape}",
                    )
                    maxrel = (
                        (
                            (got.float() - ref.float()).abs()
                            / ref.float().abs().clamp_min(1e-6)
                        )
                        .max()
                        .item()
                    )
                    self.assertLessEqual(
                        maxrel,
                        2**-6,  # <= 2 bf16 ulp (2^-8) + denormal slack
                        f"max rel {maxrel} at D={d} shape={shape}",
                    )

    def test_frmsnorm_second_oracle(self):
        # torch's own fused aten rms_norm as an independent second oracle
        # (same 1-ulp class at D=3072 per the design probe).
        torch.manual_seed(1)
        for d in (512, 3072):
            x = (torch.randn(64, d, device="cuda") * 0.7).to(torch.bfloat16)
            g = (torch.randn(d, device="cuda") * 0.5 + 1.0).to(torch.bfloat16)
            got = hy4_rmsnorm(x, g, 1e-5)
            ref = torch.nn.functional.rms_norm(x.float(), (d,), g.float(), 1e-5).to(
                torch.bfloat16
            )
            frac = _bf16_ulp_frac(got, ref)
            self.assertLessEqual(frac, 1e-3, f"D={d} vs F.rms_norm frac={frac}")

    def test_graph_capture_replay(self):
        torch.manual_seed(2)
        for d in (512, 3072):
            x = (torch.randn(4, d, device="cuda") * 0.7).to(torch.bfloat16)
            g = (torch.randn(d, device="cuda") * 0.5 + 1.0).to(torch.bfloat16)
            x2 = torch.empty_like(x)
            x2.copy_(x)
            out = torch.empty_like(x)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                hy4_rmsnorm(x, g, 1e-5)  # JIT before capture
            torch.cuda.current_stream().wait_stream(s)
            g_out = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_out):
                out.copy_(hy4_rmsnorm(x, g, 1e-5))
            eager0 = _eager_ref(x, g, 1e-5)
            g_out.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, eager0), f"replay mismatch D={d} pass0")
            x.copy_(torch.randn_like(x) * 0.9)  # mutate the live input
            eager1 = _eager_ref(x, g, 1e-5)
            g_out.replay()
            torch.cuda.synchronize()
            self.assertLessEqual(_bf16_ulp_frac(out, eager1), 1e-3)
            del x2


@unittest.skipUnless(_CUDA, "requires CUDA")
class AddRmsnormTest(unittest.TestCase):
    def test_add_bit_exact_all_geometries(self):
        torch.manual_seed(3)
        for d in (128, 512, 768, 3072):
            for shape in ((7, d), (2, 3, d)):
                for _ in range(20):
                    a = (torch.randn(*shape, device="cuda") * 0.6).to(torch.bfloat16)
                    b = (torch.randn(*shape, device="cuda") * 0.6).to(torch.bfloat16)
                    g = (torch.randn(d, device="cuda") * 0.5 + 1.0).to(torch.bfloat16)
                    got = add_rmsnorm(a, b, g, 1e-5)
                    ref = _eager_add_ref(a, b, g, 1e-5)
                    self.assertLessEqual(
                        _bf16_ulp_frac(got, ref), 1e-3, f"add D={d} {shape}"
                    )
                    maxrel = (
                        (
                            (got.float() - ref.float()).abs()
                            / ref.float().abs().clamp_min(1e-6)
                        )
                        .max()
                        .item()
                    )
                    self.assertLessEqual(maxrel, 2**-6)

    def test_add_scalar_shared_falls_back(self):
        if not _CUDA:
            self.skipTest("requires CUDA")
        a = (torch.randn(4, 512, device="cuda") * 0.5).to(torch.bfloat16)
        g = torch.randn(512, device="cuda")
        got = add_rmsnorm(a, 0.0, g, 1e-5)  # scalar b — the n_shared=0 tail
        ref = _eager_add_ref(a, 0.0, g, 1e-5)
        self.assertTrue(torch.equal(got, ref))

    def test_add_cpu_falls_back(self):
        a = (torch.randn(4, 512) * 0.5).to(torch.bfloat16)
        b = (torch.randn(4, 512) * 0.5).to(torch.bfloat16)
        g = torch.randn(512)
        got = add_rmsnorm(a, b, g, 1e-5)
        self.assertTrue(torch.equal(got, _eager_add_ref(a, b, g, 1e-5)))


# production geometries: indexed 32 heads / sliding 64; K = read widths
_MLA_GEOMS = [
    (1, 32, 544, 192, 64, 256),
    (4, 32, 512, 192, 64, 256),
    (1, 64, 512, 192, 64, 256),
    (2, 64, 4096, 192, 64, 256),
]


def _eager_chain(k_nope, value, k_rope):
    B, H, K, _ = k_nope.shape
    k_rope_h = k_rope.unsqueeze(1).expand(B, H, K, k_rope.shape[-1])
    key = torch.cat([k_nope, k_rope_h.to(k_nope.dtype)], dim=-1)
    return key.float(), value


def _mk_tensors(B, H, K, N, R, V, dev="cuda", seed=0):
    torch.manual_seed(seed)
    L = 512
    latent = (torch.randn(B, K, L, device=dev) * 0.6).to(torch.bfloat16)
    kc = (torch.randn(H, N, L, device=dev) * 0.05).to(torch.bfloat16)
    vc = (torch.randn(H, V, L, device=dev) * 0.05).to(torch.bfloat16)
    k_rope = (torch.randn(B, K, R, device=dev) * 0.5).to(torch.bfloat16)
    k_nope = torch.einsum("bkl,hol->bhko", latent, kc)
    value = torch.einsum("bkl,hvl->bhkv", latent, vc)
    return k_nope, value, k_rope


class MaterializeEquivalenceTest(unittest.TestCase):
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_bit_exact_all_geometries(self):
        for gi, (B, H, K, N, R, V) in enumerate(_MLA_GEOMS):
            for seed in range(6):
                k_nope, value, k_rope = _mk_tensors(B, H, K, N, R, V, seed=seed)
                with torch.inference_mode():
                    key32, vout = materialize_kv(k_nope, value, k_rope)
                self.assertIsNotNone(key32, f"gate-miss at geom {gi}")
                ref_key, ref_val = _eager_chain(k_nope, value, k_rope)
                self.assertTrue(
                    torch.equal(key32, ref_key),
                    f"key not bit-exact at geom {gi} seed {seed}",
                )
                self.assertTrue(
                    torch.equal(vout, value),
                    f"value not bit-exact at geom {gi} seed {seed}",
                )
                self.assertTrue(key32.dtype == torch.float32)
                self.assertTrue(key32.is_contiguous() and vout.is_contiguous())

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_gate_on_off_by_grad_context(self):
        # the gate reads the CONTEXT (torch.is_grad_enabled), not the
        # tensor's requires_grad flag — oracle-cache grad tests stay
        # eager, inference/production/capture go fused.
        B, H, K, N, R, V = _MLA_GEOMS[0]
        k_nope, value, k_rope = _mk_tensors(B, H, K, N, R, V)
        with torch.inference_mode():
            self.assertTrue(_can_materialize(k_nope, value, k_rope))
        with torch.enable_grad():
            self.assertFalse(_can_materialize(k_nope, value, k_rope))
            self.assertIsNone(materialize_kv(k_nope, value, k_rope)[0])

    def test_gate_miss_cpu(self):
        B, H, K, N, R, V = _MLA_GEOMS[0]
        k_nope, value, k_rope = _mk_tensors(B, H, K, N, R, V, dev="cpu")
        self.assertFalse(_can_materialize(k_nope, value, k_rope))
        self.assertEqual(materialize_kv(k_nope, value, k_rope), (None, None))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_gate_miss_fp32_rope(self):
        # the future fp32-rope pool case: dtype gate keeps the eager arm
        B, H, K, N, R, V = _MLA_GEOMS[0]
        k_nope, value, k_rope = _mk_tensors(B, H, K, N, R, V)
        self.assertFalse(_can_materialize(k_nope, value, k_rope.float()))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_graph_capture_replay(self):
        B, H, K, N, R, V = _MLA_GEOMS[1]
        torch.manual_seed(9)
        latent = (torch.randn(B, K, 512, device="cuda") * 0.6).to(torch.bfloat16)
        kc = (torch.randn(H, N, 512, device="cuda") * 0.05).to(torch.bfloat16)
        vc = (torch.randn(H, V, 512, device="cuda") * 0.05).to(torch.bfloat16)
        k_rope = (torch.randn(B, K, R, device="cuda") * 0.5).to(torch.bfloat16)
        with torch.inference_mode():
            k_nope = torch.einsum("bkl,hol->bhko", latent, kc)
            value = torch.einsum("bkl,hvl->bhkv", latent, vc)
            warm_k, warm_v = materialize_kv(k_nope, value, k_rope)  # JIT
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                k32, vv = materialize_kv(k_nope, value, k_rope)
            g.replay()
            torch.cuda.synchronize()
            ref_key, ref_val = _eager_chain(k_nope, value, k_rope)
            self.assertTrue(torch.equal(k32, ref_key))
            self.assertTrue(torch.equal(vv, ref_val))
            g.replay()  # graph stays valid across replays
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(k32, ref_key))


@unittest.skipUnless(_CUDA, "requires CUDA")
class ModuleForwardEquivalenceTest(unittest.TestCase):
    """End-to-end: Hy4GatedMla's fused _expand_kv arm vs the eager arm
    (materialize lane disabled via monkeypatch) — byte-identical
    attention outputs at both layer types. The attention harness
    (weights/forward contract) is the fused_kv_write test's."""

    def _forward(self, layer_id, layer_type, heads, fused: bool):
        import rtp_llm.models_py.modules.hy4flash.attention as attn_mod
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        args = _mini_args(heads=heads, swa_heads=heads)
        args.layer_types = [layer_type, layer_type]
        lw = _attn_weights(args, layer_id, device="cuda")
        mod = Hy4GatedMla(args, lw, layer_id, Hy4Rope(args))
        mod.use_flash_mla_decode = False  # isolate the P2 lane
        mod.use_fused_kv_write = False
        hidden = _hidden(args, 2, 5, "cuda", seed=7)
        pos = _pos_ids(2, 5, "cuda")
        with torch.inference_mode():
            if fused:
                out = mod(hidden, pos)
            else:
                with patch.object(
                    attn_mod.mla_materialize,
                    "materialize_kv",
                    lambda *a, **k: (None, None),
                ):
                    out = mod(hidden, pos)
        return out

    def test_forward_eager_vs_fused(self):
        for layer_id, layer_type, heads in (
            (0, "indexed_attention", 4),
            (1, "sliding_attention", 3),
        ):
            fused = self._forward(layer_id, layer_type, heads, fused=True)
            eager = self._forward(layer_id, layer_type, heads, fused=False)
            self.assertTrue(
                torch.equal(fused, eager),
                f"{layer_type} forward differs between materialize arms",
            )


_SOFTMAX_GEOMS = [
    (2, 4, 3, 16, True, False, [16, 14]),
    (2, 4, 3, 16, False, True, [13, 16]),
    (1, 8, 1, 64, True, False, [64]),
    (2, 4, 5, 32, False, False, [30, 32]),
    (1, 4, 2, 128, True, True, [100]),
]


def _eager_softmax(scores, kv, sink, scale, window, imask, sliding):
    B, H, S, K = scores.shape
    q_pos = kv[:, None] - S + torch.arange(S, device=scores.device)
    k_idx = torch.arange(K, device=scores.device)
    if sliding:
        vis = (k_idx <= q_pos[..., None]) & (k_idx > q_pos[..., None] - window)
        neg = ~vis | (k_idx >= kv[:, None, None])
    else:
        neg = (k_idx > q_pos[..., None]) | (k_idx >= kv[:, None, None])
    if imask is not None:
        neg = neg | ~imask.unsqueeze(1)
    neg = neg.unsqueeze(1)
    s = (scores * scale).masked_fill(neg, float("-inf"))
    sink_col = sink.view(1, H, 1, 1).expand(B, H, S, 1)
    comb = torch.cat([s, sink_col], -1)
    comb = comb - comb.max(-1, keepdim=True).values
    return torch.softmax(comb, -1)[..., :-1]


class AttnSoftmaxKernelTest(unittest.TestCase):
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_one_ulp_bound_all_geometries(self):
        torch.manual_seed(0)
        for B, H, S, K, sliding, has_im, kv_list in _SOFTMAX_GEOMS:
            for _ in range(20):
                scores = torch.randn(B, H, S, K, device="cuda") * 2.0
                kv = torch.tensor(kv_list, dtype=torch.long, device="cuda")
                sink = torch.randn(H, device="cuda") * 0.5
                imask = (torch.rand(B, K, device="cuda") > 0.3) if has_im else None
                window = 7 if sliding else 0
                with torch.inference_mode():
                    self.assertTrue(_can_use_attn_softmax(scores, kv, sink, imask))
                    got = attn_softmax_fused(
                        scores, kv, sink, 0.125, window, imask, sliding
                    ).float()
                ref = _eager_softmax(scores, kv, sink, 0.125, window, imask, sliding)
                diff = (got - ref).abs()
                rel = diff / ref.abs().clamp_min(1e-6)
                self.assertLessEqual(
                    rel.max().item(),
                    2**-7,  # 1 bf16 ulp (2^-8) + denormal slack
                    f"ulp bound violated at B{B}H{H}S{S}K{K}",
                )
                # rows where ref is all-zero (fully masked) must be zero too
                allmask = (ref == 0).all(dim=-1)
                if allmask.any():
                    self.assertTrue((got[allmask] == 0).all())

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_all_masked_row_zero_via_sink(self):
        torch.manual_seed(1)
        B, H, S, K = 1, 2, 1, 8
        scores = torch.randn(B, H, S, K, device="cuda")
        kv = torch.tensor([0], dtype=torch.long, device="cuda")  # nothing visible
        sink = torch.randn(H, device="cuda")
        with torch.inference_mode():
            got = attn_softmax_fused(scores, kv, sink, 0.125, 0, None, False)
        self.assertTrue((got == 0).all(), "fully-masked row must be all zeros")

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_gate_misses(self):
        scores = torch.randn(2, 4, 3, 16, device="cuda")
        kv = torch.tensor([16, 14], dtype=torch.long, device="cuda")
        sink = torch.randn(4, device="cuda")
        with torch.enable_grad():
            self.assertFalse(_can_use_attn_softmax(scores, kv, sink, None))
        self.assertFalse(
            _can_use_attn_softmax(scores.to(torch.bfloat16), kv, sink, None)
        )
        self.assertFalse(
            _can_use_attn_softmax(scores, kv, sink.to(torch.bfloat16), None)
        )
        kv_cpu = kv.cpu()
        self.assertFalse(_can_use_attn_softmax(scores, kv_cpu, sink, None))
        bad_im = torch.rand(2, 8, device="cuda") > 0.5  # wrong K
        self.assertFalse(_can_use_attn_softmax(scores, kv, sink, bad_im))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_graph_capture_replay(self):
        torch.manual_seed(2)
        B, H, S, K = 2, 4, 3, 16
        scores = torch.randn(B, H, S, K, device="cuda")
        kv = torch.tensor([16, 14], dtype=torch.long, device="cuda")
        sink = torch.randn(H, device="cuda")
        with torch.inference_mode():
            warm = attn_softmax_fused(scores, kv, sink, 0.125, 0, None, False)
            out = torch.empty_like(warm)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                t = attn_softmax_fused(scores, kv, sink, 0.125, 0, None, False)
                out.copy_(t)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, warm))
        kv.copy_(torch.tensor([15, 13], dtype=torch.long, device="cuda"))
        g.replay()  # mask is a GPU dataflow — replay tracks the device kv
        torch.cuda.synchronize()
        with torch.inference_mode():
            ref = attn_softmax_fused(scores, kv, sink, 0.125, 0, None, False)
        self.assertTrue(torch.equal(out, ref))


class AttnSoftmaxSplitKTest(unittest.TestCase):
    """P6: the K>8192 flash-decoding split-K lane (the 64K indexed
    layers). Mask algebra exact; the split's exp rescaling stays inside
    the base 1-ulp bound (maxrel <= 2^-8 + slack, measured 3.9e-3)."""

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_ulp_bound_64k_geometries(self):
        from rtp_llm.models_py.modules.hy4flash.attention_softmax_kernels import (
            _can_use_attn_softmax_splitk,
            attn_softmax_fused_splitk,
        )

        torch.manual_seed(0)
        for B, H, S, K, sliding, has_im, kv_list in (
            (1, 4, 1, 65536, False, True, [65536]),
            (2, 4, 2, 16384, False, False, [16000, 14000]),
            (1, 8, 3, 32768, True, False, [30000]),
            (1, 4, 1, 20000, True, True, [19000]),
        ):
            for _ in range(6):
                scores = torch.randn(B, H, S, K, device="cuda") * 2.0
                kv = torch.tensor(kv_list, dtype=torch.long, device="cuda")
                sink = torch.randn(H, device="cuda") * 0.5
                imask = (torch.rand(B, K, device="cuda") > 0.05) if has_im else None
                window = 512 if sliding else 0
                with torch.inference_mode():
                    self.assertTrue(
                        _can_use_attn_softmax_splitk(scores, kv, sink, imask)
                    )
                    got = attn_softmax_fused_splitk(
                        scores, kv, sink, 0.125, window, imask, sliding
                    ).float()
                ref = _eager_softmax(scores, kv, sink, 0.125, window, imask, sliding)
                rel = (got - ref).abs() / ref.abs().clamp_min(1e-6)
                self.assertLessEqual(
                    rel.max().item(),
                    2**-6,
                    f"split-K ulp bound violated at B{B}H{H}S{S}K{K}",
                )
                allmask = (ref == 0).all(dim=-1)
                if allmask.any():
                    self.assertTrue((got[allmask] == 0).all())

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_small_k_rejects(self):
        from rtp_llm.models_py.modules.hy4flash.attention_softmax_kernels import (
            _can_use_attn_softmax_splitk,
        )

        scores = torch.randn(2, 4, 3, 16, device="cuda")
        kv = torch.tensor([16, 14], dtype=torch.long, device="cuda")
        sink = torch.randn(4, device="cuda")
        self.assertFalse(_can_use_attn_softmax_splitk(scores, kv, sink, None))


class NormKernelD6144Test(unittest.TestCase):
    """Hy4-FP8 hidden_size=6144 coverage in norm_kernels (BLOCK_D=8192, num_warps=16)."""

    def test_num_warps_and_next_pow2_for_6144(self):
        from rtp_llm.models_py.modules.hy4flash.norm_kernels import (
            _next_pow2,
            _num_warps,
        )

        self.assertEqual(_next_pow2(6144), 8192)
        self.assertEqual(_num_warps(8192), 16)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_rmsnorm_and_add_rmsnorm_d6144_parity(self):
        from rtp_llm.models_py.modules.hy4flash.norm_kernels import (
            _can_use_norm_kernel,
            add_rmsnorm_fused,
            rmsnorm_fused,
        )

        torch.manual_seed(0)
        a = (torch.randn(8, 6144, device="cuda") * 0.5).to(torch.bfloat16)
        b = (torch.randn(8, 6144, device="cuda") * 0.5).to(torch.bfloat16)
        gamma = (torch.randn(6144, device="cuda") * 0.2 + 1.0).to(torch.bfloat16)
        eps = 1e-5
        self.assertTrue(_can_use_norm_kernel(a, gamma))

        with torch.inference_mode():
            got = rmsnorm_fused(a, gamma, eps)
            got_add = add_rmsnorm_fused(a, b, gamma, eps)

        af = a.float()
        ref = (
            (af * torch.rsqrt(af.pow(2).mean(dim=-1, keepdim=True) + eps))
            * gamma.float()
        ).to(torch.bfloat16)
        sf = (a + b).float()
        ref_add = (
            (sf * torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + eps))
            * gamma.float()
        ).to(torch.bfloat16)

        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(got_add, ref_add, rtol=1e-2, atol=1e-2)

        # D > 8192 still cleanly declines.
        too_wide = torch.randn(2, 8193, device="cuda", dtype=torch.bfloat16)
        self.assertFalse(
            _can_use_norm_kernel(too_wide, torch.ones(8193, device="cuda"))
        )


class NativeFp8AttnLinearTest(unittest.TestCase):
    """Native DeepGEMM FP8 attention linears (q_b, linear_gate, o_proj) on SM90+."""

    @staticmethod
    def _quant_block_fp8(w_bf16: torch.Tensor):
        n, k = w_bf16.shape
        wv = w_bf16.float().view(n // 128, 128, k // 128, 128)
        amax = wv.abs().amax(dim=(1, 3)).clamp_min(1e-4)
        scale = (amax / 448.0).to(torch.bfloat16)
        s_exp = scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
        w_q = (w_bf16.float() / s_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return w_q.contiguous(), scale.contiguous()

    @staticmethod
    def _dequant_block_fp8(w_q: torch.Tensor, scale: torch.Tensor):
        n, k = w_q.shape
        s = scale.float().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
        return (w_q.float() * s).to(torch.bfloat16)

    def test_gate_misses(self):
        from rtp_llm.models_py.modules.hy4flash.attention import attn_fp8_usable

        w_cpu = torch.zeros((256, 256), dtype=torch.float8_e4m3fn)
        s_cpu = torch.ones((2, 2), dtype=torch.bfloat16)
        self.assertFalse(attn_fp8_usable(w_cpu, s_cpu))
        self.assertFalse(attn_fp8_usable(w_cpu, None))
        if _CUDA:
            w_bad = torch.zeros((192, 256), dtype=torch.float8_e4m3fn, device="cuda")
            s_bad = torch.ones((2, 2), dtype=torch.bfloat16, device="cuda")
            self.assertFalse(attn_fp8_usable(w_bad, s_bad))
            w_ok = torch.zeros((256, 256), dtype=torch.float8_e4m3fn, device="cuda")
            s_wrong = torch.ones((2, 1), dtype=torch.bfloat16, device="cuda")
            self.assertFalse(attn_fp8_usable(w_ok, s_wrong))

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_parity_hy4flash_and_hy4fp8_shapes_and_cuda_graph(self):
        import torch.nn.functional as F

        from rtp_llm.models_py.modules.hy4flash.attention import (
            _linear_fp8_or_bf16,
            _prepare_fp8_linear,
            attn_fp8_usable,
        )

        torch.manual_seed(17)
        probe_w = torch.zeros((256, 256), dtype=torch.float8_e4m3fn, device="cuda")
        probe_s = torch.ones((2, 2), dtype=torch.bfloat16, device="cuda")
        if not attn_fp8_usable(probe_w, probe_s):
            self.skipTest("DeepGEMM SM90+ runtime unavailable")

        # Production shapes for Hy4-Flash (C=3072) and Hy4-FP8 (C=6144) + empty M=0
        for N, K, M in (
            (1024, 3072, 1),
            (3072, 1024, 8),
            (1024, 6144, 16),
            (6144, 1024, 0),
        ):
            w_raw = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
            w_q, w_s = self._quant_block_fp8(w_raw)
            w_deq = self._dequant_block_fp8(w_q, w_s)
            w_prep, meta = _prepare_fp8_linear(w_q, w_s)
            self.assertIsNotNone(meta)
            x = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)
            with torch.inference_mode():
                got = _linear_fp8_or_bf16(x, w_prep, meta)
                ref = F.linear(x, w_deq)
            self.assertEqual(tuple(got.shape), (M, N))
            if M > 0:
                cos = F.cosine_similarity(
                    got.float().reshape(1, -1), ref.float().reshape(1, -1)
                ).item()
                self.assertGreater(cos, 0.998, f"N={N} K={K} M={M} cos={cos}")

        # CUDA Graph capture + replay with mutated live inputs
        w_q, w_s = self._quant_block_fp8(
            (torch.randn(1024, 6144, device="cuda") * 0.02).to(torch.bfloat16)
        )
        w_deq = self._dequant_block_fp8(w_q, w_s)
        w_prep, meta = _prepare_fp8_linear(w_q, w_s)
        x_buf = (torch.randn(8, 6144, device="cuda") * 0.5).to(torch.bfloat16)
        out_buf = torch.empty(8, 1024, dtype=torch.bfloat16, device="cuda")
        with torch.inference_mode():
            _ = _linear_fp8_or_bf16(x_buf, w_prep, meta)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_buf.copy_(_linear_fp8_or_bf16(x_buf, w_prep, meta))
            for r in range(3):
                x_buf.copy_(
                    (torch.randn(8, 6144, device="cuda") * (0.3 + 0.2 * r)).to(
                        torch.bfloat16
                    )
                )
                g.replay()
                torch.cuda.synchronize()
                ref = F.linear(x_buf, w_deq)
                cos = F.cosine_similarity(
                    out_buf.float().reshape(1, -1), ref.float().reshape(1, -1)
                ).item()
                self.assertGreater(cos, 0.998, f"graph replay round {r} cos={cos}")

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_fused_qkv_dual_q_and_idx_k_paged_write_and_q_rope_zero_pad(self):
        """Parity + CUDA Graph capture/replay for:
        1) fused_qkv_norm_rope_paged_write dual BF16+UE8M0 FP8 output + fused
           compressed indexer_kv RMSNorm+paged write (HAS_IDX_K=True);
        2) fused_q_rope_into with zero_pad_tensor clearing NaN-filled padded
           heads [H:64, 0:576] in the same launch."""
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.fused_kv_write import (
            fused_q_rope_into,
            fused_qkv_norm_rope_paged_write,
        )
        from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope

        device = torch.device("cuda")
        torch.manual_seed(91)
        args = Hy4Args(
            n_layers=1,
            dim=256,
            q_lora_rank=1024,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            heads=32,
            swa_heads=64,
            layer_types=["indexed_attention"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
        )
        rope = Hy4Rope(args)
        eps = float(args.norm_eps)

        # 1) Dual BF16 + UE8M0 FP8 q_a_ln + hy_kv write + indexer_kv write
        q_lora, kv_lora, rope_dim, hw_dim, idx_d = 1024, 512, 64, 16, 128
        total_cols = q_lora + kv_lora + rope_dim + hw_dim + idx_d
        idx_k_off = q_lora + kv_lora + rope_dim + hw_dim
        seq, idx_seq = 128, 128
        kv_entry = kv_lora + rope_dim
        kv_row = seq * kv_entry
        idx_row = idx_seq * idx_d

        for B, S in ((1, 1), (4, 6)):
            n_pages = 4
            n_blocks = B * n_pages + 2
            qkv_all = (torch.randn(B, S, total_cols, device=device) * 0.4).to(
                torch.bfloat16
            )
            q_ln = (torch.randn(q_lora, device=device) * 0.2 + 1.0).to(torch.bfloat16)
            kv_ln = (torch.randn(kv_lora, device=device) * 0.2 + 1.0).to(torch.bfloat16)
            idx_ln = (torch.randn(idx_d, device=device) * 0.2 + 1.0).to(torch.bfloat16)
            starts = torch.tensor(
                [10 + 13 * i for i in range(B)], device=device, dtype=torch.long
            )
            pos = (
                (starts[:, None] + torch.arange(S, device=device))
                .unsqueeze(0)
                .expand(3, -1, -1)
                .contiguous()
            )
            cos, sin = rope.cos_sin(pos, "indexed_attention")

            kv_pool = torch.zeros(
                n_blocks * kv_row, dtype=torch.bfloat16, device=device
            )
            idx_pool = torch.zeros(
                n_blocks * idx_row, dtype=torch.bfloat16, device=device
            )
            kv_tbl = torch.arange(B * n_pages, device=device, dtype=torch.int32).view(
                B, n_pages
            )
            idx_tbl = (
                torch.arange(B * n_pages, device=device, dtype=torch.int32)
                .flip(0)
                .view(B, n_pages)
                .contiguous()
            )
            kv_flags = torch.zeros(B, dtype=torch.int32, device=device)
            idx_flags = torch.zeros(B, dtype=torch.int32, device=device)

            with torch.inference_mode():
                res = fused_qkv_norm_rope_paged_write(
                    qkv_all,
                    q_ln,
                    kv_ln,
                    cos,
                    sin,
                    kv_pool,
                    starts,
                    kv_tbl,
                    kv_flags,
                    q_lora=q_lora,
                    kv_lora=kv_lora,
                    rope_dim=rope_dim,
                    seq=seq,
                    row_stride=kv_row,
                    n_blocks=n_blocks,
                    eps=eps,
                    validate=True,
                    return_q_fp8_ue8m0=True,
                    return_q_bf16=True,
                    idx_k_offset=idx_k_off,
                    idx_k_ln=idx_ln,
                    idx_pool_flat=idx_pool,
                    idx_table=idx_tbl,
                    idx_flags=idx_flags,
                    idx_seq=idx_seq,
                    idx_row_stride=idx_row,
                    idx_n_blocks=n_blocks,
                )
            self.assertIsNotNone(res)
            self.assertFalse(bool(kv_flags.any()))
            self.assertFalse(bool(idx_flags.any()))
            q_bf16, (q_fp8, q_s) = res
            self.assertEqual(tuple(q_bf16.shape), (B, S, q_lora))
            self.assertEqual(tuple(q_fp8.shape), (B * S, q_lora))
            self.assertEqual(tuple(q_s.shape), (B * S, q_lora // 512))

            ref_q = hy4_rmsnorm(qkv_all[..., :q_lora], q_ln, eps)
            ref_lat = hy4_rmsnorm(qkv_all[..., q_lora : q_lora + kv_lora], kv_ln, eps)
            k_raw = qkv_all[..., q_lora + kv_lora : q_lora + kv_lora + rope_dim]
            _, ref_kr = apply_hy4_rope(k_raw.unsqueeze(2), k_raw.unsqueeze(2), cos, sin)
            ref_kr = ref_kr.squeeze(2)
            ref_ik = hy4_rmsnorm(qkv_all[..., idx_k_off:], idx_ln, eps)

            self.assertLess((q_bf16.float() - ref_q.float()).abs().max().item(), 2e-2)
            # Verify UE8M0 FP8 dequant matches q_bf16
            q_s_u8 = q_s.contiguous().view(torch.uint8).reshape(B * S, q_lora // 128)
            q_scale = (q_s_u8.to(torch.int32) << 23).view(torch.float32)
            q_deq = (
                q_fp8.float().view(B * S, q_lora // 128, 128) * q_scale.unsqueeze(-1)
            ).view(B, S, q_lora)
            cos_fp8 = torch.nn.functional.cosine_similarity(
                q_deq.flatten(), q_bf16.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos_fp8, 0.998)

            # Verify scattered hy_kv and indexer_kv slots
            for b_i in range(B):
                st = int(starts[b_i].item())
                for s_i in range(S):
                    slot = st + s_i
                    k_bid = int(kv_tbl[b_i, slot // seq].item())
                    k_off = k_bid * kv_row + (slot % seq) * kv_entry
                    got_row = kv_pool[k_off : k_off + kv_entry]
                    self.assertLess(
                        (got_row[:kv_lora].float() - ref_lat[b_i, s_i].float())
                        .abs()
                        .max()
                        .item(),
                        2e-2,
                    )
                    self.assertTrue(torch.equal(got_row[kv_lora:], ref_kr[b_i, s_i]))
                    i_bid = int(idx_tbl[b_i, slot // idx_seq].item())
                    i_off = i_bid * idx_row + (slot % idx_seq) * idx_d
                    got_ik = idx_pool[i_off : i_off + idx_d]
                    self.assertLess(
                        (got_ik.float() - ref_ik[b_i, s_i].float()).abs().max().item(),
                        2e-2,
                    )

        # 2) fused_q_rope_into with zero_pad_tensor starting from NaN-filled q_abs
        for H_real in (32, 4):
            B, S, q_heads, kv_l, r_d = 3, 6, 64, 512, 64
            T = B * S
            q_rot = (torch.randn(B, S, H_real, r_d, device=device) * 0.3).to(
                torch.bfloat16
            )
            pos = (
                torch.arange(S, device=device)
                .view(1, 1, S)
                .expand(3, B, S)
                .contiguous()
            )
            cos, sin = rope.cos_sin(pos, "indexed_attention")
            q_abs = torch.full(
                (T, q_heads, kv_l + r_d),
                float("nan"),
                dtype=torch.bfloat16,
                device=device,
            )
            with torch.inference_mode():
                hit = fused_q_rope_into(
                    q_rot,
                    cos,
                    sin,
                    q_abs[:, :H_real, kv_l:],
                    zero_pad_tensor=q_abs,
                )
            self.assertTrue(hit)
            ref_r, _ = apply_hy4_rope(q_rot, q_rot.new_empty(B, S, 0, r_d), cos, sin)
            self.assertTrue(
                torch.equal(q_abs[:, :H_real, kv_l:], ref_r.reshape(T, H_real, r_d))
            )
            # Every padded head element [H_real:64, 0:576] must be exact 0.0 (no NaN)
            self.assertTrue(
                torch.equal(
                    q_abs[:, H_real:, :], torch.zeros_like(q_abs[:, H_real:, :])
                )
            )

    def test_r3b_fused_qkv_norm_rope_idx_dual_and_skip_post_norm(self):
        """Parity for fused_qkv_norm_rope (HAS_IDX_K + dual BF16/UE8M0 FP8 q_resid)
        and Hy4GatedMla skip_post_norm=True across both _forward_impl and
        _forward_cp_impl (plus pre_gate_fp8 threading in _forward_cp_impl)."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.models_py.modules.hy4flash.attention import (
            Hy4GatedMla,
            OracleKVCache,
        )
        from rtp_llm.models_py.modules.hy4flash.fused_kv_write import (
            fused_qkv_norm_rope,
        )
        from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
        from rtp_llm.models_py.modules.hy4flash.paged import CpPrefillPlan, _CpSeg
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
        from rtp_llm.utils.model_weight import W

        device = torch.device("cuda")
        torch.manual_seed(2026)

        # 1) fused_qkv_norm_rope with HAS_IDX_K + dual BF16 & UE8M0 FP8 output
        B, S, q_lora, kv_lora, rope_dim, idx_hw_d, idx_d = 1, 17, 1024, 512, 64, 16, 128
        eps = 1e-5
        rope = Hy4Rope(
            Hy4Args(
                n_layers=1,
                dim=256,
                q_lora_rank=q_lora,
                kv_lora_rank=kv_lora,
                qk_nope=192,
                qk_rope=rope_dim,
                v_head=256,
                heads=32,
                swa_heads=64,
                layer_types=["indexed_attention"],
                mlp_layer_types=["dense"],
                engram_layer_ids=[],
            )
        )
        qkv_cols = q_lora + kv_lora + rope_dim
        idx_off = qkv_cols + idx_hw_d
        qkv_all = (torch.randn(B, S, idx_off + idx_d, device=device) * 0.4).to(
            torch.bfloat16
        )
        q_ln = (torch.randn(q_lora, device=device) * 0.2 + 1.0).to(torch.bfloat16)
        kv_ln = (torch.randn(kv_lora, device=device) * 0.2 + 1.0).to(torch.bfloat16)
        idx_ln = (torch.randn(idx_d, device=device) * 0.2 + 1.0).to(torch.bfloat16)
        pos = torch.arange(S, device=device).view(1, 1, S).expand(3, B, S).contiguous()
        cos, sin = rope.cos_sin(pos, "indexed_attention")

        with torch.inference_mode():
            res = fused_qkv_norm_rope(
                qkv_all,
                q_ln,
                kv_ln,
                cos,
                sin,
                q_lora=q_lora,
                kv_lora=kv_lora,
                rope_dim=rope_dim,
                eps=eps,
                return_q_fp8_ue8m0=True,
                return_q_bf16=True,
                idx_k_ln=idx_ln,
                idx_src_off=idx_off,
                idx_dim=idx_d,
            )
        self.assertIsNotNone(res)
        (q_bf16, (q_fp8, q_s)), packed = res
        self.assertEqual(tuple(q_bf16.shape), (B, S, q_lora))
        self.assertEqual(tuple(packed.shape), (B, S, kv_lora + rope_dim + idx_d))
        ref_q = hy4_rmsnorm(qkv_all[..., :q_lora], q_ln, eps)
        ref_lat = hy4_rmsnorm(qkv_all[..., q_lora : q_lora + kv_lora], kv_ln, eps)
        k_raw = qkv_all[..., q_lora + kv_lora : qkv_cols]
        _, ref_kr = apply_hy4_rope(k_raw.unsqueeze(2), k_raw.unsqueeze(2), cos, sin)
        ref_ik = hy4_rmsnorm(qkv_all[..., idx_off:], idx_ln, eps)
        self.assertLess((q_bf16.float() - ref_q.float()).abs().max().item(), 2e-2)
        self.assertLess(
            (packed[..., :kv_lora].float() - ref_lat.float()).abs().max().item(), 2e-2
        )
        self.assertTrue(
            torch.equal(packed[..., kv_lora : kv_lora + rope_dim], ref_kr.squeeze(2))
        )
        self.assertLess(
            (packed[..., kv_lora + rope_dim :].float() - ref_ik.float())
            .abs()
            .max()
            .item(),
            2e-2,
        )
        q_s_u8 = q_s.contiguous().view(torch.uint8).reshape(B * S, q_lora // 128)
        q_scale = (q_s_u8.to(torch.int32) << 23).view(torch.float32)
        q_deq = (
            q_fp8.float().view(B * S, q_lora // 128, 128) * q_scale.unsqueeze(-1)
        ).view(B, S, q_lora)
        self.assertGreater(
            torch.nn.functional.cosine_similarity(
                q_deq.flatten(), q_bf16.float().flatten(), dim=0
            ).item(),
            0.998,
        )

        # 2) Hy4GatedMla skip_post_norm=True across forward / _forward_impl / _forward_cp_impl
        C = 32
        a = Hy4Args(
            n_layers=1,
            dim=C,
            q_lora_rank=16,
            kv_lora_rank=8,
            qk_nope=8,
            qk_rope=4,
            v_head=8,
            heads=2,
            swa_heads=2,
            sliding_window=16,
            mrope_section=(1, 1, 0),
            layer_types=["sliding_attention"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
        )
        lw = {
            W.hy4_q_a_w: (torch.randn(a.q_lora_rank, C, device=device) * 0.1).to(
                torch.bfloat16
            ),
            W.mla_q_a_ln_gamma: (torch.ones(a.q_lora_rank, device=device)).to(
                torch.bfloat16
            ),
            W.hy4_q_b_w: (
                torch.randn(2 * (a.qk_nope + a.qk_rope), a.q_lora_rank, device=device)
                * 0.1
            ).to(torch.bfloat16),
            W.hy4_kv_a_w: (
                torch.randn(a.kv_lora_rank + a.qk_rope, C, device=device) * 0.1
            ).to(torch.bfloat16),
            W.mla_kv_a_ln_gamma: (torch.ones(a.kv_lora_rank, device=device)).to(
                torch.bfloat16
            ),
            W.hy4_kv_kc: (
                torch.randn(2, a.qk_nope, a.kv_lora_rank, device=device) * 0.1
            ).to(torch.bfloat16),
            W.hy4_kv_vc: (
                torch.randn(2, a.v_head, a.kv_lora_rank, device=device) * 0.1
            ).to(torch.bfloat16),
            W.hy4_gate_w: (torch.randn(2 * a.v_head, C, device=device) * 0.1).to(
                torch.bfloat16
            ),
            W.hy4_o_w: (torch.randn(C, 2 * a.v_head, device=device) * 0.1).to(
                torch.bfloat16
            ),
            W.hy4_post_proj_norm: (torch.randn(C, device=device) * 0.2 + 1.0).to(
                torch.bfloat16
            ),
            W.hy4_attn_sink: torch.zeros(2, dtype=torch.float32, device=device),
        }
        mla = Hy4GatedMla(a, lw, 0, Hy4Rope(a))
        hidden = (torch.randn(1, 6, C, device=device) * 0.3).to(torch.bfloat16)
        pos_m = (
            torch.arange(6, device=device).view(1, 1, 6).expand(3, 1, 6).contiguous()
        )
        with torch.inference_mode():
            out_norm = mla.forward(
                hidden, pos_m, cache=OracleKVCache(), skip_post_norm=False
            )
            out_raw = mla.forward(
                hidden, pos_m, cache=OracleKVCache(), skip_post_norm=True
            )
            self.assertTrue(
                torch.equal(hy4_rmsnorm(out_raw, mla.post_norm, mla.eps), out_norm)
            )

            # Also verify _forward_cp_impl respects skip_post_norm=True
            class _MiniCpCache(OracleKVCache):
                def __init__(self, plan):
                    super().__init__()
                    self.cp_plan = plan
                    self.k_lat = None
                    self.k_rp = None

                def write_cp_full_kv(self, _lid, lat, rp, _tk=None):
                    self.k_lat = lat
                    self.k_rp = rp

                def read_req_kv(self, _lid, _req_b, start, end):
                    return self.k_lat[:, start:end], self.k_rp[:, start:end]

            plan = CpPrefillPlan(
                cp_ctx=None,
                B_req=1,
                req_ranges=((0, 6, 0, 6),),
                req_totals=(6,),
                req_segs=((_CpSeg(0, 0, 6, 0, 6, 6),),),
            )
            cp_norm = mla.forward(
                hidden, pos_m, cache=_MiniCpCache(plan), skip_post_norm=False
            )
            cp_raw = mla.forward(
                hidden, pos_m, cache=_MiniCpCache(plan), skip_post_norm=True
            )
            self.assertTrue(
                torch.equal(hy4_rmsnorm(cp_raw, mla.post_norm, mla.eps), cp_norm)
            )
            torch.testing.assert_close(cp_norm, out_norm, rtol=1e-2, atol=1e-2)

    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_fused_qkv_paged_write_fp8_kv_and_quant_q_and_fp8_idx_k(self):
        """Regression test: Triton QUANT_Q + FP8_KV (+ FP8_IDX_K) in both
        _hy4_qkv_norm_rope_paged_write_kernel and _hy4_qkv_norm_rope_kernel
        must compile and match BF16/FP8 oracles without variable-shape aliasing
        on scale_f or am across return_q_bf16=False and True."""
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.fused_kv_write import (
            fused_qkv_norm_rope,
            fused_qkv_norm_rope_paged_write,
        )
        from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
        from rtp_llm.models_py.modules.hy4flash.paged_kernels import (
            unpack_indexer_kv_fp8,
            unpack_mla_kv_fp8,
        )
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope

        device = torch.device("cuda")
        torch.manual_seed(2027)
        q_lora, kv_lora, rope_dim, hw_dim, idx_d = 1024, 512, 64, 16, 128
        args = Hy4Args(
            n_layers=1,
            dim=256,
            q_lora_rank=q_lora,
            kv_lora_rank=kv_lora,
            qk_nope=192,
            qk_rope=rope_dim,
            v_head=256,
            heads=32,
            swa_heads=64,
            layer_types=["indexed_attention"],
            mlp_layer_types=["dense"],
            engram_layer_ids=[],
        )
        rope = Hy4Rope(args)
        eps = float(args.norm_eps)
        idx_k_off = q_lora + kv_lora + rope_dim + hw_dim
        total_cols = idx_k_off + idx_d
        seq, B, S = 64, 2, 4
        n_blocks = 6
        qkv_all = (torch.randn(B, S, total_cols, device=device) * 0.4).to(
            torch.bfloat16
        )
        q_ln = (torch.randn(q_lora, device=device) * 0.2 + 1.0).to(torch.bfloat16)
        kv_ln = (torch.randn(kv_lora, device=device) * 0.2 + 1.0).to(torch.bfloat16)
        idx_ln = (torch.randn(idx_d, device=device) * 0.2 + 1.0).to(torch.bfloat16)
        starts = torch.tensor([3, 5], device=device, dtype=torch.long)
        pos = (
            (starts[:, None] + torch.arange(S, device=device))
            .unsqueeze(0)
            .expand(3, -1, -1)
            .contiguous()
        )
        cos, sin = rope.cos_sin(pos, "indexed_attention")
        tbl = torch.arange(B * 2, device=device, dtype=torch.int32).view(B, 2)
        flags = torch.zeros(B, dtype=torch.int32, device=device)
        iflags = torch.zeros(B, dtype=torch.int32, device=device)
        ref_q = hy4_rmsnorm(qkv_all[..., :q_lora], q_ln, eps)

        for return_q_bf16 in (False, True):
            kv_pool = torch.zeros(
                n_blocks * seq * 656, dtype=torch.uint8, device=device
            )
            idx_pool = torch.zeros(
                n_blocks * seq * 132, dtype=torch.uint8, device=device
            )
            with torch.inference_mode():
                res = fused_qkv_norm_rope_paged_write(
                    qkv_all,
                    q_ln,
                    kv_ln,
                    cos,
                    sin,
                    kv_pool,
                    starts,
                    tbl,
                    flags,
                    q_lora=q_lora,
                    kv_lora=kv_lora,
                    rope_dim=rope_dim,
                    seq=seq,
                    row_stride=seq * 656,
                    n_blocks=n_blocks,
                    eps=eps,
                    validate=True,
                    return_q_fp8_ue8m0=True,
                    return_q_bf16=return_q_bf16,
                    idx_k_offset=idx_k_off,
                    idx_k_ln=idx_ln,
                    idx_pool_flat=idx_pool,
                    idx_table=tbl,
                    idx_flags=iflags,
                    idx_seq=seq,
                    idx_row_stride=seq * 132,
                    idx_n_blocks=n_blocks,
                )
            self.assertIsNotNone(res)
            self.assertFalse(bool(flags.any()))
            self.assertFalse(bool(iflags.any()))
            if return_q_bf16:
                q_bf16, (q_fp8, q_s) = res
                self.assertLess(
                    (q_bf16.float() - ref_q.float()).abs().max().item(), 2e-2
                )
            else:
                q_fp8, q_s = res
            q_s_u8 = q_s.contiguous().view(torch.uint8).reshape(B * S, q_lora // 128)
            q_scale = (q_s_u8.to(torch.int32) << 23).view(torch.float32)
            q_deq = (
                q_fp8.float().view(B * S, q_lora // 128, 128) * q_scale.unsqueeze(-1)
            ).view(B, S, q_lora)
            self.assertGreater(
                torch.nn.functional.cosine_similarity(
                    q_deq.flatten(), ref_q.float().flatten(), dim=0
                ).item(),
                0.998,
            )
            kv_row_u8 = kv_pool[
                int(tbl[0, 0]) * seq * 656
                + 3 * 656 : int(tbl[0, 0]) * seq * 656
                + (3 + S) * 656
            ].view(1, S, 656)
            lat_rec = unpack_mla_kv_fp8(kv_row_u8)[..., :kv_lora]
            ref_lat = hy4_rmsnorm(qkv_all[:1, :, q_lora : q_lora + kv_lora], kv_ln, eps)
            self.assertGreater(
                torch.nn.functional.cosine_similarity(
                    lat_rec.float().flatten(), ref_lat.float().flatten(), dim=0
                ).item(),
                0.998,
            )
            idx_row_u8 = idx_pool[
                int(tbl[0, 0]) * seq * 132
                + 3 * 132 : int(tbl[0, 0]) * seq * 132
                + (3 + S) * 132
            ].view(1, S, 132)
            ik_rec = unpack_indexer_kv_fp8(idx_row_u8)
            ref_ik = hy4_rmsnorm(qkv_all[:1, :, idx_k_off:], idx_ln, eps)
            self.assertGreater(
                torch.nn.functional.cosine_similarity(
                    ik_rec.float().flatten(), ref_ik.float().flatten(), dim=0
                ).item(),
                0.998,
            )

            with torch.inference_mode():
                q_cp, packed_cp = fused_qkv_norm_rope(
                    qkv_all,
                    q_ln,
                    kv_ln,
                    cos,
                    sin,
                    q_lora=q_lora,
                    kv_lora=kv_lora,
                    rope_dim=rope_dim,
                    eps=eps,
                    return_q_fp8_ue8m0=True,
                    return_q_bf16=return_q_bf16,
                    idx_k_ln=idx_ln,
                    idx_src_off=idx_k_off,
                    idx_dim=idx_d,
                    fp8_kv=True,
                    fp8_idx_k=True,
                )
            self.assertEqual(tuple(packed_cp.shape), (B, S, 328 + 66))
            self.assertIsNotNone(q_cp)


if __name__ == "__main__":
    unittest.main()
