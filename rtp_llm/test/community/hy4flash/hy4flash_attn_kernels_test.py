import unittest
from unittest.mock import patch
import torch
import rtp_llm.models_py.modules.hy4flash.attention as attention_mod
from rtp_llm.models_py.modules.hy4flash import fused_kv_write
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
from rtp_llm.models_py.modules.hy4flash.attention_softmax_kernels import (_can_use_attn_softmax, attn_softmax_fused,)
from rtp_llm.models_py.modules.hy4flash.mla_materialize import (_can_materialize, materialize_kv,)
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.norm_kernels import (_can_use_norm_kernel, add_rmsnorm,)
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (_pos_ids, assert_bf16_ulp_bounded as _assert_bf16_ulp_bounded, make_kernel_args as _prod_args, max_abs_diff as _max_abs_diff)
_CUDA = torch.cuda.is_available() and torch.version.hip is None
_TRITON = False
try:
    import triton  # noqa: F401
    _TRITON = True
except ImportError:
    pass
TOL = dict(rtol=1e-2, atol=1e-2)
EPS = 1e-5  # args.norm_eps (NOT the dsv41 wrapper default 1e-6)
def _eager_kv_row(x, gamma, cos, sin, *, norm_dim, rd, eps):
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
        x, g, cos, sin = self._operands(b, s, layer_type, seed=seed, gamma=gamma, three_plane=three_plane)
        ref = _eager_kv_row(x, g, cos, sin, norm_dim=self.NORM_DIM, rd=self.RD, eps=EPS)
        with torch.inference_mode():
            got = fused_kv_write.fused_kv_norm_rope(x, g, cos, sin, eps=EPS)
        self.assertIsNotNone(got, f"gate unexpectedly missed for {(b, s, layer_type)}")
        self.assertEqual(tuple(got.shape), tuple(x.shape))
        self.assertEqual(got.dtype, torch.bfloat16)
        torch.testing.assert_close(got[..., self.NORM_DIM :], ref[..., self.NORM_DIM :], rtol=0, atol=0)
        torch.testing.assert_close(got[..., : self.NORM_DIM], ref[..., : self.NORM_DIM], **TOL)
        lat_got, lat_ref = got[..., : self.NORM_DIM], ref[..., : self.NORM_DIM]
        mism = lat_got != lat_ref
        self.assertLess(mism.float().mean().item(), 1e-4,
            "latent mismatch fraction beyond the reduction-order relaxation")
        _assert_bf16_ulp_bounded(self, lat_got, lat_ref)
        self.assertLess(_max_abs_diff(lat_got, lat_ref), 2e-2)
        return got
    def test_kernel_vs_eager_matrix(self):
        for b in (1, 3):
            for s in (1, 7, 512):
                for layer_type in ("sliding_attention", "indexed_attention"):
                    self._check_parity(b, s, layer_type, seed=b * 1000 + s)
        self._check_parity(2, 5, "indexed_attention", seed=42, gamma="randn")
    def test_capture_replay_with_refreshed_inputs(self):
        b, s = 2, 13
        x, g, cos, sin = self._operands(b, s, "indexed_attention", seed=17, gamma="randn")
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
            new_cos, new_sin = _freqs(rope, b, s, "sliding_attention", "cuda", three_plane=(round_idx % 2 == 1),)
            cos.copy_(new_cos)
            sin.copy_(new_sin)
            graph.replay()
            torch.cuda.synchronize()
            ref = _eager_kv_row(x, g, cos, sin, norm_dim=self.NORM_DIM, rd=self.RD, eps=EPS)
            torch.testing.assert_close(
                out[..., self.NORM_DIM :],
                ref[..., self.NORM_DIM :],
                rtol=0,
                atol=0,
                msg=f"replay round {round_idx}: the rope tail must track the "
                "refreshed inputs bit-exactly",
            )
            torch.testing.assert_close(out[..., : self.NORM_DIM], ref[..., : self.NORM_DIM], **TOL)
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
        from rtp_llm.models_py.modules.hy4flash.fused_kv_write import (_can_use_q_rope, fused_q_rope,)
        torch.manual_seed(0)
        for B, S, H, R in ((2, 5, 4, 64), (1, 1, 32, 64), (4, 8, 64, 64), (2, 3, 2, 32),):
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
def _eager_ref(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * gamma.float()).to(dtype)
def _bf16_ulp_frac(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (got.float() - ref.float()).abs()
    ulp = ref.float().abs().clamp_min(1e-30) * (2.0**-8)  # 1 bf16 ulp (rel)
    bad = (diff > ulp + 1e-9).float().mean().item()
    return bad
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
                    self.assertLessEqual(_bf16_ulp_frac(got, ref), 1e-3,
                        f"ulp mismatch-fraction too high at D={d} shape={shape}")
                    maxrel = (((got.float() - ref.float()).abs() / ref.float().abs().clamp_min(1e-6)) .max() .item())
                    self.assertLessEqual(
                        maxrel,
                        2**-6,  # <= 2 bf16 ulp (2^-8) + denormal slack
                        f"max rel {maxrel} at D={d} shape={shape}",
                    )
_MLA_GEOMS = [(1, 32, 544, 192, 64, 256), (4, 32, 512, 192, 64, 256), (1, 64, 512, 192, 64, 256),
    (2, 64, 4096, 192, 64, 256)]
_SOFTMAX_GEOMS = [(2, 4, 3, 16, True, False, [16, 14]), (2, 4, 3, 16, False, True, [13, 16]),
    (1, 8, 1, 64, True, False, [64]), (2, 4, 5, 32, False, False, [30, 32]), (1, 4, 2, 128, True, True, [100])]
class NativeFp8AttnLinearTest(unittest.TestCase):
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
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_parity_hy4flash_and_hy4fp8_shapes_and_cuda_graph(self):
        import torch.nn.functional as F
        from rtp_llm.models_py.modules.hy4flash.attention import (_linear_fp8_or_bf16, _prepare_fp8_linear,
            attn_fp8_usable)
        torch.manual_seed(17)
        probe_w = torch.zeros((256, 256), dtype=torch.float8_e4m3fn, device="cuda")
        probe_s = torch.ones((2, 2), dtype=torch.bfloat16, device="cuda")
        if not attn_fp8_usable(probe_w, probe_s):
            self.skipTest("DeepGEMM SM90+ runtime unavailable")
        for N, K, M in ((1024, 3072, 1), (3072, 1024, 8), (1024, 6144, 16), (6144, 1024, 0),):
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
                cos = F.cosine_similarity(got.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
                self.assertGreater(cos, 0.998, f"N={N} K={K} M={M} cos={cos}")
        w_q, w_s = self._quant_block_fp8((torch.randn(1024, 6144, device="cuda") * 0.02).to(torch.bfloat16))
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
                x_buf.copy_((torch.randn(8, 6144, device="cuda") * (0.3 + 0.2 * r)).to(torch.bfloat16))
                g.replay()
                torch.cuda.synchronize()
                ref = F.linear(x_buf, w_deq)
                cos = F.cosine_similarity(out_buf.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
                self.assertGreater(cos, 0.998, f"graph replay round {r} cos={cos}")
    @unittest.skipUnless(_CUDA, "requires CUDA")
    def test_fused_qkv_paged_write_fp8_kv_and_quant_q_and_fp8_idx_k(self):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.fused_kv_write import (
            fused_qkv_norm_rope,
            fused_qkv_norm_rope_paged_write,
        )
        from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
        from rtp_llm.models_py.modules.hy4flash.paged_kernels import (unpack_indexer_kv_fp8, unpack_mla_kv_fp8,)
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        device = torch.device("cuda")
        torch.manual_seed(2027)
        q_lora, kv_lora, rope_dim, hw_dim, idx_d = 1024, 512, 64, 16, 128
        args = Hy4Args(n_layers=1, dim=256, q_lora_rank=q_lora, kv_lora_rank=kv_lora, qk_nope=192, qk_rope=rope_dim,
            v_head=256, heads=32, swa_heads=64, layer_types=["indexed_attention"], mlp_layer_types=["dense"],
            engram_layer_ids=[])
        rope = Hy4Rope(args)
        eps = float(args.norm_eps)
        idx_k_off = q_lora + kv_lora + rope_dim + hw_dim
        total_cols = idx_k_off + idx_d
        seq, B, S = 64, 2, 4
        n_blocks = 6
        qkv_all = (torch.randn(B, S, total_cols, device=device) * 0.4).to(torch.bfloat16)
        q_ln = (torch.randn(q_lora, device=device) * 0.2 + 1.0).to(torch.bfloat16)
        kv_ln = (torch.randn(kv_lora, device=device) * 0.2 + 1.0).to(torch.bfloat16)
        idx_ln = (torch.randn(idx_d, device=device) * 0.2 + 1.0).to(torch.bfloat16)
        starts = torch.tensor([3, 5], device=device, dtype=torch.long)
        pos = ((starts[:, None] + torch.arange(S, device=device)) .unsqueeze(0) .expand(3, -1, -1) .contiguous())
        cos, sin = rope.cos_sin(pos, "indexed_attention")
        tbl = torch.arange(B * 2, device=device, dtype=torch.int32).view(B, 2)
        flags = torch.zeros(B, dtype=torch.int32, device=device)
        iflags = torch.zeros(B, dtype=torch.int32, device=device)
        ref_q = hy4_rmsnorm(qkv_all[..., :q_lora], q_ln, eps)
        for return_q_bf16 in (False, True):
            kv_pool = torch.zeros(n_blocks * seq * 656, dtype=torch.uint8, device=device)
            idx_pool = torch.zeros(n_blocks * seq * 132, dtype=torch.uint8, device=device)
            with torch.inference_mode():
                res = fused_qkv_norm_rope_paged_write(qkv_all, q_ln, kv_ln, cos, sin, kv_pool, starts, tbl, flags,
                    q_lora=q_lora, kv_lora=kv_lora, rope_dim=rope_dim, seq=seq, row_stride=seq * 656,
                    n_blocks=n_blocks, eps=eps, validate=True, return_q_fp8_ue8m0=True, return_q_bf16=return_q_bf16,
                    idx_k_offset=idx_k_off, idx_k_ln=idx_ln, idx_pool_flat=idx_pool, idx_table=tbl, idx_flags=iflags,
                    idx_seq=seq, idx_row_stride=seq * 132, idx_n_blocks=n_blocks)
            self.assertIsNotNone(res)
            self.assertFalse(bool(flags.any()))
            self.assertFalse(bool(iflags.any()))
            if return_q_bf16:
                q_bf16, (q_fp8, q_s) = res
                self.assertLess((q_bf16.float() - ref_q.float()).abs().max().item(), 2e-2)
            else:
                q_fp8, q_s = res
            q_s_u8 = q_s.contiguous().view(torch.uint8).reshape(B * S, q_lora // 128)
            q_scale = (q_s_u8.to(torch.int32) << 23).view(torch.float32)
            q_deq = (q_fp8.float().view(B * S, q_lora // 128, 128) * q_scale.unsqueeze(-1)).view(B, S, q_lora)
            self.assertGreater(
                torch.nn.functional.cosine_similarity(q_deq.flatten(), ref_q.float().flatten(), dim=0).item(),
                0.998,
            )
            kv_row_u8 = kv_pool[
                int(tbl[0, 0]) * seq * 656 + 3 * 656 : int(tbl[0, 0]) * seq * 656 + (3 + S) * 656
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
                int(tbl[0, 0]) * seq * 132 + 3 * 132 : int(tbl[0, 0]) * seq * 132 + (3 + S) * 132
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
                q_cp, packed_cp = fused_qkv_norm_rope(qkv_all, q_ln, kv_ln, cos, sin, q_lora=q_lora, kv_lora=kv_lora,
                    rope_dim=rope_dim, eps=eps, return_q_fp8_ue8m0=True, return_q_bf16=return_q_bf16, idx_k_ln=idx_ln,
                    idx_src_off=idx_k_off, idx_dim=idx_d, fp8_kv=True, fp8_idx_k=True)
            self.assertEqual(tuple(packed_cp.shape), (B, S, 328 + 66))
            self.assertIsNotNone(q_cp)
if __name__ == "__main__":
    unittest.main()
