"""Contract and SM103 parity tests for DSV4 deep_gemm.mega_mhc integration."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import dsv4_test_utils as _u
import torch

_u.install_cpu_native_stubs()

from rtp_llm.models_py.modules.dsv4.hc import decode_transition as _dt  # noqa: E402
from rtp_llm.models_py.modules.dsv4.hc import mega_mhc as _mega_mhc  # noqa: E402


def _make_inputs(prefix, dim, dev, *, seed=None, zero=False):
    sp = (
        ((*prefix, dim), torch.bfloat16, 0.5),
        ((*prefix, 4, dim), torch.bfloat16, 0.5),
        ((*prefix, 4, 1), torch.float32, 0.2),
        ((*prefix, 4, 4), torch.float32, 0.2),
    )
    if zero:
        return tuple(torch.zeros(sh, dtype=dt, device=dev) for sh, dt, _ in sp)
    g = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    gen = (
        (lambda sh, dt: torch.randn(sh, generator=g, dtype=dt))
        if g
        else (lambda sh, dt: torch.randn(sh, dtype=dt))
    )
    return tuple((gen(sh, dt) * s).to(dev) for sh, dt, s in sp)


def _assert_fused_parity(prev, nxt, norm, x_sub, res, post, comb, got):
    prefix, dim = x_sub.shape[:-1], x_sub.shape[-1]
    rr = prev.post(x_sub, res.clone(), post, comb)
    rp, rpost, rcomb = nxt.pre(rr)
    rn = norm(rp.reshape(-1, dim)).reshape(*prefix, dim)
    for g_t, r_t, tol in zip(got, (rr, rn, rpost, rcomb), (3e-2, 3e-2, 5e-3, 5e-3)):
        _u.close(g_t, r_t, atol=tol, rtol=2e-2 if tol > 1e-2 else 5e-3)


class TestDSV4MegaMHCContract(unittest.TestCase):
    def setUp(self) -> None:
        st = _mega_mhc._STATE
        sw, ss = set(st.warmed_streams), dict(st.last_spec_by_device)
        self.addCleanup(
            lambda: (
                st.warmed_streams.clear(),
                st.warmed_streams.update(sw),
                st.last_spec_by_device.clear(),
                st.last_spec_by_device.update(ss),
            )
        )

    def test_try_fused_post_pre_and_decode_transition_contracts(self) -> None:
        m = _mega_mhc
        prev, nxt, norm = _u.make_tilelang_hc_pair(4096, layer_id=2)
        inputs, kw, calls = (
            _make_inputs((3, 1), 4096, "cpu"),
            dict(previous=prev, next_hc=nxt, norm=norm),
            [],
        )

        def fake_mega(*args, **kwargs):
            calls.append((args, kwargs))
            kwargs["y_bf16"].fill_(1.5)
            args[17].fill_(2.5)
            args[19].fill_(0.25)
            args[20].fill_(0.125)

        with _u.patch_returns(m, _get_mega_mhc=None):
            self.assertIsNone(m.try_fused_post_pre(*inputs, **kw))
        cmn = dict(
            _normalize_cuda_device=torch.device("cuda:0"),
            _is_sm10x_device=True,
            _check_all=True,
            is_cuda_stream_capturing=False,
            _stream_key=(0, 777),
        )
        with _u.patch_returns(m, _get_mega_mhc=fake_mega, **cmn):
            m._STATE.warmed_streams.clear()
            out = m.try_fused_post_pre(*inputs, **kw)
            self.assertEqual(
                tuple(tuple(t.shape) for t in out),
                ((3, 1, 4, 4096), (3, 1, 4096), (3, 1, 4, 1), (3, 1, 4, 4)),
            )
            self.assertTrue(
                out[0].data_ptr() != inputs[1].data_ptr()
                and (0, 777) in m._STATE.warmed_streams
            )
            args, kwargs = calls[0]
            self.assertTrue(
                args[5] is nxt.fn
                and args[6] is nxt.scale
                and args[7] is nxt.base
                and args[14] is norm.weight
                and args[2] is None
                and args[18] is None
                and "y_bf16" in kwargs
            )
            self.assertEqual(
                (args[8], args[11], args[13], args[16]),
                (4, 2.0, nxt.hc_sinkhorn_iters, 1.0),
            )
            self.assertIsNone(
                m.try_fused_post_pre(*_make_inputs((0,), 4096, "cpu", zero=True), **kw)
            )
        with _u.patch_returns(
            m,
            _get_mega_mhc=MagicMock(
                side_effect=RuntimeError("deep_gemm mega_mhc launch failure")
            ),
            **cmn,
        ), self.assertRaisesRegex(RuntimeError, "launch failure"):
            m.try_fused_post_pre(*inputs, **kw)

        mk_l = lambda **ex: SimpleNamespace(
            ffn_hc=MagicMock(),
            attn_hc=MagicMock(),
            attn_norm=_u.make_rmsnorm(64),
            _mega_csa_adapter=None,
            _mega_hca_adapter=None,
            **ex,
        )
        l0, l1 = mk_l(), mk_l(forward_decode=MagicMock(return_value="OUT"))
        with patch.object(_dt, "_is_blk", return_value=True), _u.patch_returns(
            m, is_supported=True
        ):
            self.assertTrue(_dt.can_defer_decode_post(l0, l1))
            self.assertFalse(
                _dt.can_defer_decode_post(l0, l1, preserve_output=True)
                or _dt.can_defer_decode_post(l0, None)
            )
            l1._mega_csa_adapter = object()
            self.assertFalse(_dt.can_defer_decode_post(l0, l1))
            l1._mega_csa_adapter = None
        hc_u, z = MagicMock(post=MagicMock(return_value="MAT")), torch.zeros(1)
        pending = _dt.PendingDecodePost(z, z, z, z, hc_u)
        with patch.object(_dt, "_is_blk", return_value=True):
            with _u.patch_returns(m, try_fused_post_pre=("R", "X", "P", "C")):
                self.assertEqual(
                    _dt.forward_decode_layer(l1, pending, "M", z, defer_post=True),
                    "OUT",
                )
                l1.forward_decode.assert_called_with(
                    "R",
                    "M",
                    ANY,
                    kv_cache=None,
                    _prepared_attn=("X", "P", "C"),
                    _defer_ffn_post=True,
                    expert_load=None,
                )
            with _u.patch_returns(m, try_fused_post_pre=None):
                _dt.forward_decode_layer(l1, pending, "M", z)
                hc_u.post.assert_called_once()
                l1.forward_decode.assert_called_with(
                    "MAT", "M", ANY, kv_cache=None, expert_load=None
                )


@unittest.skipUnless(_u.gpu_test_enabled(), "GPU tests skipped when GPU_COUNT=0")
class TestDSV4MegaMHCSm103Gpu(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(
            torch.cuda.is_available()
            and torch.cuda.get_device_capability(0)[0] == 10
            and _mega_mhc._get_mega_mhc() is not None
        )
        self.device = torch.device("cuda:0")

    def _replay(self, g, pair, buf, cap, scales):
        for sc in scales:
            vals = (
                torch.randn_like(buf[0]) * sc,
                torch.randn_like(buf[1]) * sc,
                torch.randn_like(buf[2]) * 0.1,
                torch.randn_like(buf[3]) * 0.1,
            )
            for d, s in zip(buf, vals):
                d.copy_(s)
            g.replay()
            torch.cuda.synchronize(self.device)
            _assert_fused_parity(*pair, *vals, cap)

    def test_gpu_parity_and_cuda_graph(self) -> None:
        for prefix, dim, seed, zero in (
            ((1,), 4096, 1, False),
            ((129,), 4096, 129, False),
            ((8, 1), 4096, 99, False),
            ((4,), 4096, 11, True),
            ((129,), 7168, 329, False),
        ):
            pair = _u.make_tilelang_hc_pair(dim, self.device, seed)
            inp = _make_inputs(prefix, dim, self.device, seed=seed + 3, zero=zero)
            rb = inp[1].clone()
            out = _mega_mhc.try_fused_post_pre(
                *inp, previous=pair[0], next_hc=pair[1], norm=pair[2]
            )
            self.assertTrue(out is not None and out[0].data_ptr() != inp[1].data_ptr())
            _u.close(inp[1], rb, atol=0.0, rtol=0.0)
            _assert_fused_parity(*pair, *inp, out)

        pair = _u.make_tilelang_hc_pair(4096, self.device, 31)
        buf, kw = _make_inputs((4, 1), 4096, self.device), dict(
            previous=pair[0], next_hc=pair[1], norm=pair[2]
        )
        uw = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(uw):
            uw.synchronize()
            with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=uw):
                self.assertIsNone(_mega_mhc.try_fused_post_pre(*buf, **kw))
        ws = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(ws):
            self.assertIsNotNone(_mega_mhc.try_fused_post_pre(*buf, **kw))
        ws.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=ws):
            cap = _mega_mhc.try_fused_post_pre(*buf, **kw)
        self._replay(g, pair, buf, cap, (0.5, -1.25))
        cs = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(cs):
            self.assertTrue(
                _mega_mhc.prepare_capture_stream(self.device)
                and not _mega_mhc.prepare_capture_stream(self.device)
            )
            g2, cap2, nodes = _u.capture_cuda_graph(
                lambda: _mega_mhc.try_fused_post_pre(*buf, **kw), warmup=0, stream=cs
            )
        self.assertTrue(
            cap2 is not None and nodes["kernel"] > 0 and nodes["memset"] == 0
        )
        self._replay(g2, pair, buf, cap2, (0.75,))


if __name__ == "__main__":
    unittest.main()
