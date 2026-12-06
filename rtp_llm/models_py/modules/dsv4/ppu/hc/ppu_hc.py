"""PPU HC uses the bound prenorm kernel and an explicit PDL policy."""

import importlib

import torch

from rtp_llm.models_py.modules.dsv4.ppu.hc.tilelang_impl import TileLangHCUnit


class PpuHCUnit(TileLangHCUnit):
    def __init__(
        self,
        *args,
        options,
        tp_size=1,
        tp_rank=0,
        allow_graph=False,
        fuse_prenorm=False,
        fuse_norm=False,
        fuse_moe_sum=False,
        fuse_pre_quant=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tp_size, self.tp_rank = tp_size, tp_rank
        self._allow_graph, self._fuse_norm = allow_graph, fuse_norm
        self._fuse_moe_sum, self._fuse_pre_quant = fuse_moe_sum, fuse_pre_quant
        o, det = options, "deepgemm_deterministic"
        q_on = (
            o["DSV4_PPU_PREFILL_HC_QUANT"] if "DSV4_PPU_PREFILL_HC_QUANT" in o else "1"
        ) == "1"
        p_on = (
            o["DSV4_PPU_PREFILL_HC_POST"] if "DSV4_PPU_PREFILL_HC_POST" in o else "1"
        ) == "1"
        self._prefill_quant = not allow_graph and q_on
        self._prefill_post = not allow_graph and tp_size == 4 and p_on
        self._prenorm_partials = None
        be = self._backend = (
            o["DSV4_MHC_PRE_GEMM_BACKEND"] if "DSV4_MHC_PRE_GEMM_BACKEND" in o else det
        )
        if be not in ("deepgemm", det):
            raise ValueError(
                "PPU module HC requires an explicitly supported prenorm backend"
            )
        if allow_graph and be != det:
            raise ValueError("PPU HC Graph requires deterministic prenorm")
        if fuse_prenorm:
            if not allow_graph or be != det:
                raise ValueError("Fused HC reduction requires deterministic Decode")
            from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc_prenorm import (
                tf32_hc_prenorm_partials,
            )

            self._prenorm_partials = tf32_hc_prenorm_partials
        post_be = (
            o["DSV4_MHC_POST_BACKEND"] if "DSV4_MHC_POST_BACKEND" in o else "tilelang"
        )
        if post_be != "tilelang":
            raise ValueError("PPU module HC requires TileLang POST")
        from rtp_llm.models_py.modules.dsv4 import tilelang_kernels  # noqa: F401

        pfx = "rtp_llm.models_py.kernels.ppu.hc"
        pre_mod = importlib.import_module(pfx + ".pre_big_fuse")
        self._pre_kernel = pre_mod.mhc_pre_big_fuse
        self._post_kernel = importlib.import_module(pfx + ".post_kernel").mhc_post_fwd
        if be == det:
            from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc_prenorm import (
                tf32_hc_prenorm_gemm,
            )

            self._prenorm_gemm = tf32_hc_prenorm_gemm
        else:
            self._prenorm_gemm = pre_mod._run_deepgemm_splitk_gemm

    @staticmethod
    def _valid_bf16_norm(x, norm, width: int, *, cuda=True, eps=True):
        w, bf = norm.weight.data, torch.bfloat16
        ok = (not cuda or x.is_cuda) and x.dtype == bf and x.is_contiguous()
        w_ok = w.shape == (width,) and w.dtype == bf and w.device == x.device
        return (
            ok and w_ok and w.is_contiguous() and (not eps or norm.variance_epsilon > 0)
        )

    def _empty_pre(self, x, lead, hm):
        f32 = torch.float32
        d, m1, mm = (*lead, self.dim), (*lead, hm, 1), (*lead, hm, hm)
        return x.new_empty(d), x.new_empty(m1, dtype=f32), x.new_empty(mm, dtype=f32)

    def _run_pre_kernel(self, res, fn, sc, b, neps, peps, seps, siters, **extra):
        kw = dict(rms_eps=neps, mhc_pre_eps=peps, mhc_sinkhorn_eps=seps)
        kw.update(
            mhc_post_mult_value=2.0, sinkhorn_repeat=siters, backend=self._backend
        )
        kw.update(prenorm_gemm=self._prenorm_gemm, prenorm_output="reduced")
        kw.update(prenorm_partials=self._prenorm_partials)
        kw.update(stabilize_atomic=self._backend == "deepgemm", **extra)
        post, comb, y = self._pre_kernel(res, fn, sc, b, **kw)
        return y, post, comb

    def _run_pre_quant(self, partials, squares, x, norm, **kw):
        from rtp_llm.models_py.kernels.ppu.hc.ppu_hc_pre_quant import (
            hc_pre_norm_quantized,
        )

        a = (partials, squares, self.scale, self.base, x, norm.weight.data)
        b = (self.norm_eps, self.hc_eps, self.hc_sinkhorn_iters, norm.variance_epsilon)
        return hc_pre_norm_quantized(*a, *b, **kw)

    def pre_norm(self, x, norm, *, tp_size, tp_rank, dbg_tag=None):
        if not self._fuse_norm:
            from rtp_llm.models_py.modules.dsv4.ppu.tp_norm import tp_rms_norm

            y, post, comb = self.pre(x, dbg_tag=dbg_tag)
            s = y.shape
            kw = dict(tp_size=tp_size, tp_rank=tp_rank, global_dim=self.dim)
            return tp_rms_norm(norm, y.reshape(-1, s[-1]), **kw).view(s), post, comb
        from rtp_llm.models_py.modules.dsv4._profiler import record_function_range

        lead = self._check_residual_shape(x, "pre_norm input")
        ok = self._valid_bf16_norm(x, norm, self.dim, cuda=False, eps=False)
        if tp_size <= 0 or not 0 <= tp_rank < tp_size or not ok:
            raise ValueError("Fused HC norm requires replicated contiguous BF16 inputs")
        if x.numel() == 0:
            return self._empty_pre(x, lead, self.hc_mult)
        tag = f"dsv4.hc.L{self.layer_id:02d}.{self.name}.pre_norm"
        with torch.inference_mode(), record_function_range(tag):
            nkw = dict(norm_weight=norm.weight.data, norm_eps=norm.variance_epsilon)
            args = (x, self.fn, self.scale, self.base, self.norm_eps, self.hc_eps)
            y, post, comb = self._run_pre_kernel(
                *args, self.hc_eps, self.hc_sinkhorn_iters, **nkw
            )
        hm = self.hc_mult
        exps = (
            ("y", y, (*lead, self.dim)),
            ("post", post, (*lead, hm, 1)),
            ("comb", comb, (*lead, hm, hm)),
        )
        msg = f"{type(self).__name__}.pre returned {{}} shape={{}}, expected {{}}"
        for nm, t, exp in exps:
            if tuple(t.shape) != exp:
                raise ValueError(msg.format(nm, tuple(t.shape), exp))
        return y, post, comb

    def prefill_fast_pre_norm(self, x, norm, *, tp_size, tp_rank):
        """Use the fused HC/RMSNorm boundary from Block's prefill fast path."""
        if not self._fuse_norm:
            return None
        return self.pre_norm(x, norm, tp_size=tp_size, tp_rank=tp_rank)

    def prefill_fast_pre_norm_quantized(self, x, norm, *, tp_size, tp_rank):
        ok = self._prefill_quant and self._fuse_norm
        ok = ok and self._backend == "deepgemm_deterministic"
        ok = ok and tp_size == self.tp_size == 4 and tp_rank == self.tp_rank
        ok = ok and 0 <= tp_rank < 4 and x.ndim == 3 and x.shape[1:] == (4, 4096)
        ok = ok and 1024 <= x.shape[0] <= 65536 and self._valid_bf16_norm(x, norm, 4096)
        if not ok or torch.cuda.is_current_stream_capturing():
            return None
        rows, dev, f32 = x.shape[0], x.device, torch.float32
        red = torch.empty((1, rows, 24), dtype=f32, device=dev)
        sq = torch.empty((1, rows), dtype=f32, device=dev)
        self._prenorm_gemm(x.view(rows, 16384), self.fn, red, sq)
        return self._run_pre_quant(red, sq, x, norm, column_scales=False)

    def _pre_operator(self, res, fn, scale, base, *, hc_mult, **kw):
        if torch.cuda.is_current_stream_capturing() and not self._allow_graph:
            raise RuntimeError("This PPU HC instance does not allow Graph capture")
        if res.numel() == 0:
            return self._empty_pre(res, res.shape[:-2], hc_mult)
        a = (kw["norm_eps"], kw["pre_eps"], kw["sinkhorn_eps"], kw["sinkhorn_iters"])
        return self._run_pre_kernel(res, fn, scale, base, *a)

    def can_fuse_moe_sum(self, x, residual, post, comb):
        from rtp_llm.models_py.kernels.ppu.hc.ppu_hc_sum import supports_hc_sum

        return self._fuse_moe_sum and supports_hc_sum(x, residual, post, comb)

    def post_moe_sum(self, routed, shared, residual, post, comb):
        from rtp_llm.models_py.kernels.ppu.hc.ppu_hc_sum import hc_post_sum
        from rtp_llm.models_py.modules.dsv4._profiler import record_function_range

        tag = f"dsv4.hc.L{self.layer_id:02d}.{self.name}.post_sum"
        with record_function_range(tag):
            return hc_post_sum(routed, shared, residual, post, comb)

    def _post_operator(self, x, residual, post, comb, *, hc_mult, out=None):
        del hc_mult
        if residual.numel() == 0:
            return residual if out is None else out
        kw = dict(out=out, enable_pdl=False, prefill_tuned=self._prefill_post)
        return self._post_kernel(x, residual, post, comb, **kw)

    def can_fuse_pre_quant(self, x, norm):
        ok = self._fuse_pre_quant and self._fuse_norm and self._prenorm_partials
        ok = bool(ok) and self.tp_size == 1 and x.ndim in (3, 4)
        ok = ok and x.shape[-2:] == (4, 4096) and 0 < x.numel() // 16384 <= 512
        return ok and self._valid_bf16_norm(x, norm, 4096)

    def pre_norm_quantized(self, x, norm):
        if not self.can_fuse_pre_quant(x, norm):
            return None
        from rtp_llm.models_py.modules.dsv4._profiler import record_function_range

        tag = f"dsv4.hc.L{self.layer_id:02d}.{self.name}.pre_norm_quant"
        with torch.inference_mode(), record_function_range(tag):
            partials, squares = self._prenorm_partials(x.view(-1, 16384), self.fn)
            return self._run_pre_quant(partials, squares, x, norm)
