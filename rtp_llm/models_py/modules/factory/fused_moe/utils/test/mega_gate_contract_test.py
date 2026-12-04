"""CPU contract tests for ``deep_gemm.bf16_mega_gate`` integration."""

from __future__ import annotations

import sys
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import FusedMoe
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.fp8_fp4_router import (
    MegaMoeRouter,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import layer as layer_mod
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4 import mega_gate as mg
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import Gate
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.layer import (
    Fp8Fp4MoeLayer,
)
from rtp_llm.utils.model_weight import W


def _gate(
    h=512,
    e=16,
    k=4,
    sf="sqrtsoftplus",
    is_hash=False,
    vl=False,
    has_vis=False,
    vs=100,
    scale=2.5,
) -> Gate:
    t2e = torch.stack([torch.randperm(e)[:k] for _ in range(vs)])
    w = {
        W.moe_gate: torch.randn((e, h), dtype=torch.bfloat16),
        W.moe_gate_bias: torch.randn((e,), dtype=torch.float32) * 0.1,
        W.moe_gate_tid2eid: t2e,
    }
    if vl:
        w[W.moe_gate_bias_vl] = torch.randn((e,), dtype=torch.float32)
    g = Gate(0, h, e, k, sf, scale, int(is_hash), vs, layer_weights=w)
    g._has_visual_tokens = has_vis
    return g


class MegaGateContractTest(unittest.TestCase):
    def setUp(self):
        caches = (
            mg._WARMED_STREAMS,
            mg._LAST_SPEC_BY_DEVICE,
            mg._WARMED_JIT_KEYS,
            mg._ALL_TRUE_MASK_CACHE,
        )
        for c in caches:
            c.clear()
            self.addCleanup(c.clear)

    @contextmanager
    def _mock_sm100(self, *, cfg_fn=None, cap: bool = False, sid: int = 101):
        calls = []

        def _fn(x, weight, topk, use_se, num_se, scale, ep_rank, **kw):
            calls.append({"t": int(x.shape[0]), "se": (use_se, num_se), **kw})
            T, K = int(x.shape[0]), int(topk)
            u = kw["unmapped_topk_idx"] if "unmapped_topk_idx" in kw else None
            idx = u.clone() if u is not None else torch.arange(K).expand(T, K).clone()
            w = torch.full((T, K), float(scale) / K, dtype=torch.float32)
            out = kw["out"] if "out" in kw else None
            if out is not None:
                out[0].copy_(idx)
                out[1].copy_(w)
                return out
            return idx, w

        dg = SimpleNamespace(bf16_mega_gate=_fn)
        if cfg_fn is not None:
            dg.get_bf16_mega_gate_config = cfg_fn
        st = SimpleNamespace(cuda_stream=sid, synchronize=lambda: None)
        with (
            mock.patch.dict(sys.modules, {"deep_gemm": dg}),
            mock.patch.object(mg, "_is_sm100_device", return_value=True),
            mock.patch.object(mg, "_stream_key", side_effect=lambda d: (0, sid)),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=cap),
            mock.patch("torch.cuda.current_stream", return_value=st),
            mock.patch("torch.cuda.device", side_effect=lambda *a: nullcontext()),
        ):
            yield calls

    def test_can_use_eligibility_and_bypasses(self):
        gate = _gate()
        x = torch.randn((8, 512), dtype=torch.bfloat16)
        with self._mock_sm100():
            self.assertTrue(mg.can_use_bf16_mega_gate(gate, x))
            for attr, val in (("_fp32_gemm", True), ("_fused_gate", False)):
                with mock.patch.object(gate, attr, val):
                    self.assertFalse(mg.can_use_bf16_mega_gate(gate, x))
            ced = _gate()
            ced._ced_row_projection = lambda a, b: a
            x384 = torch.randn((4, 384), dtype=torch.bfloat16)
            cases = (
                ("empty", gate, x[:0]),
                ("fp32", gate, x.float()),
                ("noncontig", gate, x.t()),
                ("softmax", _gate(sf="softmax"), x),
                ("sigmoid", _gate(sf="sigmoid"), x),
                ("identity", _gate(sf="identity"), x),
                ("hidden", _gate(h=384), x384),
                ("experts", _gate(e=14), x),
                ("topk", _gate(e=64, k=33), x),
                ("ced", ced, x),
            )
            for name, g, inp in cases:
                with self.subTest(case=name):
                    self.assertFalse(mg.can_use_bf16_mega_gate(g, inp))

        self.assertFalse(mg._is_sm100_device(torch.device("cpu")))
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        ):
            self.assertFalse(mg._is_sm100_device(torch.device("cuda", 0)))
            self.assertFalse(mg.can_use_bf16_mega_gate(gate, x))

        with self._mock_sm100(cap=True, sid=777):
            self.assertFalse(mg.can_use_bf16_mega_gate(gate, x))
            mg._WARMED_STREAMS.add((0, 777))
            self.assertTrue(mg.can_use_bf16_mega_gate(gate, x))

    def test_run_and_try_chunking_order_and_hash_vl(self):
        gate = _gate(scale=3.0)
        x = torch.randn((5, 512), dtype=torch.bfloat16)
        with self._mock_sm100() as calls:
            oi = torch.empty((5, 4), dtype=torch.int64)
            ow = torch.empty((5, 4), dtype=torch.float32)
            idx, w = mg.run_bf16_mega_gate(gate, x, out=(oi, ow), chunk_rows=2)
            self.assertIs(idx, oi)
            self.assertIs(w, ow)
            self.assertEqual([c["t"] for c in calls], [2, 2, 1])
            self.assertEqual(calls[0]["se"], (False, 0))
            self.assertEqual(calls[0]["scoring_func"], "sqrtsoftplus")
            fw, fi = gate(x)
            self.assertEqual((fw.dtype, fi.dtype), (torch.float32, torch.int64))
            torch.testing.assert_close(fw, torch.full((5, 4), 0.75))

        hg = _gate(is_hash=True, vl=True, has_vis=True, vs=50, scale=2.0)
        orig = hg.tid2eid.clone()
        ids = torch.tensor([1, 55, 2, 60], dtype=torch.long)
        with self._mock_sm100() as calls:
            w, _ = mg.try_bf16_mega_gate(hg, x[:4], ids)
            self.assertIsNotNone(w)
            c = calls[0]
            self.assertIsNone(c["bias"])
            self.assertIsNotNone(c["image_bias"])
            self.assertEqual(c["image_token_mask"].tolist(), [False, True, False, True])
            self.assertEqual(c["fix_routing_mask"].tolist(), [True, False, True, False])
            self.assertTrue(torch.equal(hg.tid2eid, orig))

    def test_fused_moe_and_layer_contracts(self):
        class _NoPack(FusedMoe):
            @property
            def supports_gate_pack(self) -> bool:
                return False

        gate = _gate()
        x = torch.randn((3, 512), dtype=torch.bfloat16)
        router, ran = MegaMoeRouter.__new__(MegaMoeRouter), []

        def _fmg(h, g, input_ids=None, out=None):
            ran.append(h.size(0))
            return torch.zeros_like(h), None, None

        ex = SimpleNamespace(
            supports_gate_pack=True,
            supports_mega_gate=True,
            execute_empty_inputs=False,
            includes_shared_expert=False,
            topk_ids_dtype=torch.int64,
            forward_mega_gate=_fmg,
        )
        fm = FusedMoe(router, ex, 16, strategy_name="mega_moe")
        self.assertTrue(fm.supports_mega_gate)
        self.assertFalse(_NoPack(router, ex, 16, "mega_moe").supports_mega_gate)
        y0 = fm.forward_mega_gate(x[:0], gate)
        self.assertEqual((y0.shape, y0.dtype, ran), ((0, 512), x.dtype, []))
        ex.execute_empty_inputs = True
        self.assertEqual(fm.forward_mega_gate(x[:0], gate).shape, (0, 512))
        self.assertEqual(ran, [0])

        ev = []
        layer = Fp8Fp4MoeLayer.__new__(Fp8Fp4MoeLayer)
        torch.nn.Module.__init__(layer)
        layer.dim, layer.gate, layer.shared_experts = 512, gate, object()
        layer._shared_executor = SimpleNamespace(
            start=lambda se, inp: ev.append("shared.start"),
            finish=lambda: ev.append("shared.finish") or torch.zeros_like(x),
        )
        layer.fused_moe = SimpleNamespace(
            supports_mega_gate=True,
            supports_gate_pack=True,
            forward_mega_gate=lambda **kw: ev.append("mega_gate")
            or torch.zeros_like(kw["hidden_states"]),
        )
        with (
            self._mock_sm100(),
            mock.patch.object(
                layer_mod,
                "combine_routed_and_shared",
                side_effect=lambda r, s, d, out=None: (r + s).to(d),
            ),
        ):
            self.assertEqual(layer(x, None, expert_load=None).shape, x.shape)
        self.assertEqual(ev, ["shared.start", "mega_gate", "shared.finish"])

    def test_warmup_dedup_and_capture_stream_barrier(self):
        def cfg(t, h, e, k):
            return {"block_tokens": 32 if t <= 4 else 64, "num_split_k": 1}

        cpu = torch.device("cpu")
        dedup = mg._deduplicate_mega_gate_token_counts(
            hidden=512, num_experts=16, topk=4, max_tokens=16, config_fn=cfg
        )
        self.assertEqual(dedup, [1, 5])
        seq = torch.nn.Sequential(
            torch.nn.Linear(16, 16), _gate(), _gate(), torch.nn.ReLU()
        )
        specs = mg.collect_mega_gate_specs_from_model(seq)
        self.assertEqual(len(specs), 1)
        self.assertEqual(mg.collect_mega_gate_specs_from_model(object()), [])
        w0 = mg.warmup_bf16_mega_gate_specs(
            specs, max_tokens=16, device=cpu, fused_gate=False
        )
        self.assertEqual(w0, 0)
        with self._mock_sm100(cfg_fn=cfg, sid=501) as calls:
            self.assertFalse(mg.prepare_capture_stream_barrier(cpu))
            n = mg.warmup_bf16_mega_gate_specs(specs * 2, max_tokens=16, device=cpu)
            self.assertEqual((n, len(calls)), (2, 2))
            self.assertIn((0, 501), mg._WARMED_STREAMS)
        with self._mock_sm100(cfg_fn=cfg, sid=999) as calls:
            self.assertTrue(mg.prepare_capture_stream_barrier(cpu))
            self.assertEqual([c["t"] for c in calls], [1])
            self.assertIn((0, 999), mg._WARMED_STREAMS)
            self.assertFalse(mg.prepare_capture_stream_barrier(cpu))
            self.assertEqual(len(calls), 1)

    def test_all_true_mask_skips_cache_during_capture(self):
        cpu = torch.device("cpu")
        with mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
            m0 = mg._get_all_true_mask(cpu, 8)
            self.assertEqual((m0.shape, m0.dtype), ((8,), torch.bool))
            self.assertTrue(bool(m0.all()))
            self.assertEqual(mg._ALL_TRUE_MASK_CACHE, {})

        with mock.patch("torch.cuda.is_current_stream_capturing", return_value=False):
            eager = mg._get_all_true_mask(cpu, 8)
            orig_cached = mg._ALL_TRUE_MASK_CACHE[0]
            self.assertEqual(eager.data_ptr(), orig_cached.data_ptr())

        with mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
            cap_mask = mg._get_all_true_mask(cpu, 8)
            self.assertEqual((cap_mask.shape, cap_mask.dtype), ((8,), torch.bool))
            self.assertTrue(bool(cap_mask.all()))
            self.assertNotEqual(cap_mask.data_ptr(), orig_cached.data_ptr())
            self.assertIs(mg._ALL_TRUE_MASK_CACHE[0], orig_cached)

        hg = _gate(is_hash=True, vl=False, has_vis=False)
        x = torch.randn((4, 512), dtype=torch.bfloat16)
        ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        with self._mock_sm100(cap=True) as calls:
            mg.run_bf16_mega_gate(hg, x, ids)
            self.assertNotEqual(
                calls[0]["fix_routing_mask"].data_ptr(), orig_cached.data_ptr()
            )
            self.assertTrue(bool(calls[0]["fix_routing_mask"].all()))

        with mock.patch("torch.cuda.is_current_stream_capturing", return_value=False):
            grown = mg._get_all_true_mask(cpu, mg._ALL_TRUE_MASK_MIN_CAP + 16)
            self.assertIsNot(mg._ALL_TRUE_MASK_CACHE[0], orig_cached)
            self.assertEqual(grown.shape, (mg._ALL_TRUE_MASK_MIN_CAP + 16,))
            self.assertTrue(bool(cap_mask.all()))

    def test_collect_mega_gate_specs_supports_dsv41_gate(self):
        from rtp_llm.models_py.modules.dsv41.moe.gate import Gate as Dsv41Gate

        w = {
            W.v4_router_w: torch.randn((16, 512), dtype=torch.bfloat16),
            W.v4_router_bias: torch.randn((16,), dtype=torch.float32),
        }
        g_bf16 = Dsv41Gate(0, 512, 16, 4, "sqrtsoftplus", 2.0, 0, 100, layer_weights=w)
        w_fp32 = {
            W.v4_router_w: torch.randn((32, 512), dtype=torch.float32),
            W.v4_router_bias: torch.randn((32,), dtype=torch.float32),
        }
        g_fp32 = Dsv41Gate(
            1, 512, 32, 6, "sqrtsoftplus", 1.5, 0, 100, layer_weights=w_fp32
        )
        g_ced = Dsv41Gate(0, 512, 64, 4, "sqrtsoftplus", 2.0, 0, 100, layer_weights=w)
        g_ced._ced_row_projection = lambda a, b: a

        specs = mg.collect_mega_gate_specs_from_model(
            torch.nn.Sequential(g_bf16, g_fp32, g_ced)
        )
        self.assertEqual(
            specs,
            [
                mg.MegaGateSpec(512, 16, 4, "sqrtsoftplus", True, False, False),
                mg.MegaGateSpec(512, 32, 6, "sqrtsoftplus", True, False, False),
            ],
        )


if __name__ == "__main__":
    unittest.main()
