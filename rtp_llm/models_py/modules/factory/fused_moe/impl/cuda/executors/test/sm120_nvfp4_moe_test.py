# SPDX-License-Identifier: Apache-2.0
"""Host admission and SM120 integration tests for rtp_kernel.nvfp4_moe in CutlassNvfp4Executor."""

from __future__ import annotations

import os
import sys
import unittest
from importlib import metadata as importlib_metadata
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    ExpertForwardPayload,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
    FusedMoEQuantConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.cutlass_nvfp4_executor import (
    CutlassNvfp4Executor,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.sm120_nvfp4_moe import (
    SM120_MOE_DECODE_FORWARD,
    Sm120Nvfp4MoE,
    share_model_nvfp4_moe_workspaces,
)
from rtp_llm.utils.model_weight import W

_H = 2560
_I = 640
_TOPK = 10
_LOCAL_E = 256
_TOTAL_E = 512


def _make_config(ep_size=2, ep_rank=0, role="DECODE"):
    pc = SimpleNamespace(
        get_ffn_tp_size=lambda: 1,
        get_ffn_tp_rank=lambda: 0,
        role_type=role,
    )
    return SimpleNamespace(
        ep_size=ep_size,
        ep_rank=ep_rank,
        tp_size=ep_size,
        tp_rank=ep_rank,
        parallelism_config=pc,
        model_config=SimpleNamespace(quant_config=None),
    )


def _make_nvfp4_weights(device: torch.device, seed: int = 20261130):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    w1 = torch.randint(
        0,
        256,
        (_LOCAL_E, 2 * _I, _H // 2),
        dtype=torch.uint8,
        device=device,
        generator=g,
    )
    w2 = torch.randint(
        0, 256, (_LOCAL_E, _H, _I // 2), dtype=torch.uint8, device=device, generator=g
    )
    s1 = (
        torch.empty((_LOCAL_E, 2 * _I, _H // 16), dtype=torch.float32, device=device)
        .uniform_(0.25, 1.5, generator=g)
        .to(torch.float8_e4m3fn)
    )
    s2 = (
        torch.empty((_LOCAL_E, _H, _I // 16), dtype=torch.float32, device=device)
        .uniform_(0.25, 1.5, generator=g)
        .to(torch.float8_e4m3fn)
    )
    # Uniform activation global scales (1/16 = 0.0625 -> a1_gs = 16.0)
    w1_i_s = torch.full((_LOCAL_E,), 1.0 / 16.0, dtype=torch.float32, device=device)
    w2_i_s = torch.full((_LOCAL_E,), 1.0 / 16.0, dtype=torch.float32, device=device)
    # Weight global scales so alpha = w_i_s * w_s2 in [3e-4, 7e-4]
    w1_s2 = torch.empty((_LOCAL_E,), dtype=torch.float32, device=device).uniform_(
        5e-3, 1.1e-2, generator=g
    )
    w2_s2 = torch.empty((_LOCAL_E,), dtype=torch.float32, device=device).uniform_(
        5e-3, 1.1e-2, generator=g
    )
    return {
        W.moe_w1: w1,
        W.moe_w2: w2,
        W.moe_s1: s1,
        W.moe_s2: s2,
        W.moe_w1_i_s: w1_i_s,
        W.moe_w2_i_s: w2_i_s,
        W.moe_w1_s2: w1_s2,
        W.moe_w2_s2: w2_s2,
    }


def _model_with_executors(*executors):
    from rtp_llm.models_py.model_desc.qwen4_exp import Qwen4ExpModel

    model = Qwen4ExpModel.__new__(Qwen4ExpModel)
    nn.Module.__init__(model)
    model.kv_cache = None
    model.ple_layers = nn.ModuleDict()
    model.layers = nn.ModuleList()
    for executor in executors:
        layer = nn.Module()
        layer.fused_experts = executor
        model.layers.append(layer)
    share_model_nvfp4_moe_workspaces(model)
    return model


def _make_payload(m: int, device: torch.device, seed: int = 0) -> ExpertForwardPayload:
    g = torch.Generator(device=device)
    g.manual_seed(seed + m * 37)
    x = torch.randn((m, _H), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    ids = (
        torch.randn((m, _TOTAL_E), device=device, generator=g)
        .topk(_TOPK, dim=-1)
        .indices.to(torch.int32)
        .contiguous()
    )
    raw = torch.empty((m, _TOPK), dtype=torch.float32, device=device).uniform_(
        0.1, 1.0, generator=g
    )
    tw = (raw / raw.sum(dim=-1, keepdim=True)).contiguous()
    return ExpertForwardPayload(
        expert_x=x,
        expert_x_origin_dtype=torch.bfloat16,
        expert_topk_ids=ids,
        expert_topk_weights=tw,
    )


class Sm120Nvfp4MoeHostTest(unittest.TestCase):
    def test_invalid_switch_value_is_rejected(self):
        with patch.dict(os.environ, {"QWEN_SM120_NVFP4_MOE": "auto"}):
            with self.assertRaisesRegex(ValueError, "QWEN_SM120_NVFP4_MOE"):
                Sm120Nvfp4MoE.create(
                    torch.empty(0), torch.empty(0), [], ep_size=2, ep_rank=0
                )

    def test_enabled_cpu_weights_keep_cutlass(self):
        w1 = torch.zeros((2, 16, 16), dtype=torch.int64)
        w2 = torch.zeros_like(w1)
        with patch.dict(os.environ, {"QWEN_SM120_NVFP4_MOE": "1"}):
            self.assertIsNone(Sm120Nvfp4MoE.create(w1, w2, [], ep_size=2, ep_rank=0))


class Sm120Nvfp4MoeIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            raise unittest.SkipTest("requires NVIDIA CUDA")
        if torch.cuda.get_device_capability() != (12, 0):
            raise unittest.SkipTest("requires NVIDIA SM120")
        # On a dedicated SM120 GPU, a missing rtp_kernel.nvfp4_moe module or
        # missing _nvfp4_moe_sm120 binary is a packaging/dependency failure,
        # never a skip.
        try:
            import rtp_kernel.nvfp4_moe as nvfp4_moe

            nvfp4_moe.geometry()
        except (ImportError, RuntimeError) as exc:
            try:
                installed = importlib_metadata.version("rtp-kernel")
            except importlib_metadata.PackageNotFoundError:
                installed = "<not installed>"
            raise AssertionError(
                f"Dedicated SM120 test requires rtp_kernel.nvfp4_moe "
                f"(rtp_kernel._nvfp4_moe_sm120), but import/load failed with "
                f"rtp-kernel=={installed}: {exc}"
            ) from exc
        cls.device = torch.device("cuda", torch.cuda.current_device())
        cls.kernel = nvfp4_moe
        cls.weights = _make_nvfp4_weights(cls.device, seed=20261130)

    def _build_executor(self, ep_rank=0, role="DECODE", weights=None, switch="1"):
        weights = self.weights if weights is None else weights
        cfg = _make_config(ep_rank=ep_rank, role=role)
        with patch.dict(os.environ):
            if switch is None:
                os.environ.pop("QWEN_SM120_NVFP4_MOE", None)
            else:
                os.environ["QWEN_SM120_NVFP4_MOE"] = switch
            return CutlassNvfp4Executor(cfg, FusedMoEQuantConfig(), weights)

    def test_default_allows_full_range_and_zero_disables(self):
        self.assertIsNone(self._build_executor(switch="0").sm120_nvfp4_moe)
        payload = _make_payload(64, self.device)
        ex = self._build_executor(switch=None)
        with patch.object(
            self.kernel, "nvfp4_moe_forward", wraps=self.kernel.nvfp4_moe_forward
        ) as spy:
            ex.execute(payload, "SiGLU", None, None, False, None)
            spy.assert_called_once()

    def test_qwen4_dispatches_on_forward_phase_at_the_same_row_count(self):
        from rtp_llm.ops.compute_ops import PyAttentionInputs

        model = _model_with_executors()
        payload = _make_payload(4, self.device)

        def attention(prefill, *, verify=False, extend=False, graph=False):
            meta = PyAttentionInputs()
            meta.is_prefill = prefill
            meta.is_target_verify = verify
            meta.is_draft_extend = extend
            meta.is_cuda_graph = graph
            return meta

        for role in ("PDFUSION", "DECODE"):
            ex = self._build_executor(role=role)
            self.assertIsNone(SM120_MOE_DECODE_FORWARD.get(None))
            self.assertEqual(
                ex.sm120_nvfp4_moe.supports(
                    payload.expert_x,
                    payload.expert_topk_ids,
                    payload.expert_topk_weights,
                    torch.bfloat16,
                ),
                role == "DECODE",
            )
            model._forward_with_ple_prefetch = lambda *_: ex.execute(
                payload, "SiGLU", None, None, False, None
            ).fused_expert_output
            for name, meta, native in (
                ("short prefill", attention(True), False),
                ("decode / draft proposal", attention(False), True),
                ("MTP target verify", attention(True, verify=True), True),
                ("MTP draft extend after verify", attention(True, extend=True), True),
                (
                    "mixed tags",
                    {"main": attention(False), "side": attention(True)},
                    False,
                ),
            ):
                with self.subTest(role=role, phase=name), patch.object(
                    self.kernel,
                    "nvfp4_moe_forward",
                    wraps=self.kernel.nvfp4_moe_forward,
                ) as spy:
                    model.forward(SimpleNamespace(attention_inputs=meta))
                    self.assertEqual(spy.call_count, int(native))

            for name, meta, native in (
                ("prefill graph", attention(True, graph=True), False),
                ("verify graph", attention(True, verify=True, graph=True), True),
            ):
                with self.subTest(role=role, phase=name):
                    inputs = SimpleNamespace(attention_inputs=meta)
                    expected = model.forward(inputs)
                    graph = torch.cuda.CUDAGraph()
                    with patch.object(
                        self.kernel,
                        "nvfp4_moe_forward",
                        wraps=self.kernel.nvfp4_moe_forward,
                    ) as spy, torch.cuda.graph(graph):
                        output = model.forward(inputs)
                    self.assertEqual(spy.call_count, int(native))
                    graph.replay()
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)

        with patch.object(
            model, "_forward_with_ple_prefetch", side_effect=RuntimeError("injected")
        ):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                model.forward(SimpleNamespace(attention_inputs=attention(True)))
        self.assertIsNone(SM120_MOE_DECODE_FORWARD.get(None))

    def test_strided_block_scales_are_prepared_once_for_both_backends(self):
        weights = dict(self.weights)
        scales = ((1, W.moe_s1), (4, W.moe_s2))
        for _, name in scales:
            src = self.weights[name]
            # Keep the nonuniform scale values, but change their physical order.
            weights[name] = src.transpose(0, 1).contiguous().transpose(0, 1)
            self.assertFalse(weights[name].is_contiguous())

        payload = _make_payload(8, self.device, seed=137)
        for switch in ("0", "1"):
            with self.subTest(switch=switch):
                dense = self._build_executor(switch=switch)
                ex = self._build_executor(weights=weights, switch=switch)
                self.assertEqual(ex.sm120_nvfp4_moe is not None, switch == "1")
                for pos, name in scales:
                    self.assertEqual(
                        dense.quant_scales[pos].data_ptr(),
                        self.weights[name].data_ptr(),
                    )
                    self.assertTrue(ex.quant_scales[pos].is_contiguous())
                    self.assertTrue(
                        torch.equal(ex.quant_scales[pos], dense.quant_scales[pos])
                    )
                expected = dense.execute(
                    payload, "SiGLU", None, None, False, None
                ).fused_expert_output
                actual = ex.execute(
                    payload, "SiGLU", None, None, False, None
                ).fused_expert_output
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # Direct callers bypassing weight preparation must be rejected at admission.
        with patch.dict(os.environ, {"QWEN_SM120_NVFP4_MOE": "1"}):
            for pos, name in scales:
                raw = list(dense.quant_scales)
                raw[pos] = weights[name].view(torch.int32)
                self.assertIsNone(
                    Sm120Nvfp4MoE.create(dense.w1, dense.w2, raw, ep_size=2, ep_rank=0)
                )

    def test_pow2_and_intermediate_shapes_dispatch_and_match_cutlass(self):
        fast_exec = self._build_executor(ep_rank=0, switch="1")
        ref_exec = self._build_executor(ep_rank=0, switch="0")
        self.assertIsNotNone(fast_exec.sm120_nvfp4_moe)
        self.assertIsNone(ref_exec.sm120_nvfp4_moe)

        shapes = (1, 3, 4, 7, 8, 9, 12, 16, 20, 24, 28, 32, 33, 48, 60, 63, 64)
        with patch.object(
            self.kernel, "nvfp4_moe_forward", wraps=self.kernel.nvfp4_moe_forward
        ) as spy:
            for m in shapes:
                with self.subTest(m=m):
                    payload = _make_payload(m, self.device, seed=500 + m)
                    got = fast_exec.execute(
                        payload, "SiGLU", None, None, False, None
                    ).fused_expert_output
                    ref = ref_exec.execute(
                        payload, "SiGLU", None, None, False, None
                    ).fused_expert_output
                    self.assertTrue(torch.isfinite(got).all().item())
                    diff = (got.float() - ref.float()).norm().item()
                    rel_l2 = diff / max(ref.float().norm().item(), 1e-8)
                    self.assertLess(rel_l2, 0.02, f"m={m} rel_l2={rel_l2:.4f}")
            self.assertEqual(spy.call_count, len(shapes))

    def test_out_of_range_uses_cutlass(self):
        ex = self._build_executor(ep_rank=1)
        payload = _make_payload(65, self.device)
        with patch.object(
            self.kernel, "nvfp4_moe_forward", wraps=self.kernel.nvfp4_moe_forward
        ) as spy:
            out = ex.execute(
                payload, "SiGLU", None, None, False, None
            ).fused_expert_output
            self.assertEqual(tuple(out.shape), (65, _H))
            spy.assert_not_called()

    def test_prefill_role_and_missing_module_keep_cutlass(self):
        self.assertIsNone(self._build_executor(role="PREFILL").sm120_nvfp4_moe)
        with patch.dict(sys.modules, {"rtp_kernel.nvfp4_moe": None}):
            self.assertIsNone(self._build_executor().sm120_nvfp4_moe)

    def test_unequal_gate_up_scales_keep_cutlass(self):
        ex = self._build_executor()
        with patch.dict(os.environ, {"QWEN_SM120_NVFP4_MOE": "1"}):
            adapter = Sm120Nvfp4MoE.create(
                ex.w1,
                ex.w2,
                ex.quant_scales,
                ep_size=2,
                ep_rank=0,
                g1_alphas_up=ex.quant_scales[2] + 1e-3,
            )
        self.assertIsNone(adapter)

    def test_shared_model_workspaces_and_multi_layer_cuda_graph(self):
        ex_a = [
            self._build_executor(ep_rank=0, weights=self.weights, switch="1"),
            self._build_executor(
                ep_rank=0,
                weights=_make_nvfp4_weights(self.device, seed=901),
                switch="1",
            ),
            self._build_executor(
                ep_rank=0,
                weights=_make_nvfp4_weights(self.device, seed=902),
                switch="1",
            ),
        ]
        ex_b = [self._build_executor(ep_rank=0, weights=self.weights, switch="1")]
        model_a = _model_with_executors(*ex_a)
        model_b = _model_with_executors(*ex_b)

        with patch.object(
            self.kernel, "Nvfp4MoeWorkspace", wraps=self.kernel.Nvfp4MoeWorkspace
        ) as alloc:
            self.assertEqual(ex_a[0].sm120_nvfp4_moe.workspace_bytes(), 0)
            model_a.prepare_inference_workspaces()
            model_a.prepare_inference_workspaces()
            self.assertEqual(alloc.call_count, 1)
            self.assertEqual(
                [ex.sm120_nvfp4_moe.workspace_bytes() for ex in ex_a], [7071824] * 3
            )
            self.assertEqual(ex_b[0].sm120_nvfp4_moe.workspace_bytes(), 0)
            model_b.prepare_inference_workspaces()
            self.assertEqual(alloc.call_count, 2)

        # Warmup and capture all 3 layers in ONE CUDA Graph at intermediate shape M=24
        m = 24
        p_buf = _make_payload(m, self.device, seed=1001)

        def run_model_a(payload):
            x = payload.expert_x
            for layer in model_a.layers:
                cur = ExpertForwardPayload(
                    expert_x=x,
                    expert_x_origin_dtype=torch.bfloat16,
                    expert_topk_ids=payload.expert_topk_ids,
                    expert_topk_weights=payload.expert_topk_weights,
                )
                x = layer.fused_experts.execute(
                    cur, "SiGLU", None, None, False, None
                ).fused_expert_output
            return x

        _ = run_model_a(p_buf)
        _ = ex_b[0].execute(p_buf, "SiGLU", None, None, False, None)
        torch.cuda.synchronize()

        # Verify all 3 layers of model_a share the exact same workspace object (6.744 MiB total),
        # while independent model_b owns a distinct workspace instance.
        ws_a0 = ex_a[0].sm120_nvfp4_moe._get_or_create_workspace()
        ws_a1 = ex_a[1].sm120_nvfp4_moe._get_or_create_workspace()
        ws_a2 = ex_a[2].sm120_nvfp4_moe._get_or_create_workspace()
        ws_b0 = ex_b[0].sm120_nvfp4_moe._get_or_create_workspace()
        self.assertIs(ws_a0, ws_a1)
        self.assertIs(ws_a0, ws_a2)
        self.assertIsNot(ws_a0, ws_b0)
        self.assertEqual(ws_a0.total_bytes, 7071824)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_graph = run_model_a(p_buf)

        for step in range(8):
            p_new = _make_payload(m, self.device, seed=1100 + step * 19)
            p_buf.expert_x.copy_(p_new.expert_x)
            p_buf.expert_topk_ids.copy_(p_new.expert_topk_ids)
            p_buf.expert_topk_weights.copy_(p_new.expert_topk_weights)
            graph.replay()
            y_eager = run_model_a(p_new)
            torch.testing.assert_close(y_graph, y_eager, atol=0, rtol=0)

    def test_qwen4_close_drains_workspace_stream_before_release(self):
        from cuda.bindings import driver as cu

        def prepared(executor):
            model = _model_with_executors(executor)
            self.addCleanup(model.close)
            model.prepare_inference_workspaces()
            return model, executor.sm120_nvfp4_moe._workspace_pool

        executor = self._build_executor()
        model, pool = prepared(executor)
        _, other_pool = prepared(self._build_executor())
        workspace, other_workspace = pool[self.device], other_pool[self.device]
        self.assertIsNot(workspace, other_workspace)
        stream = torch.cuda.Stream(device=self.device)
        gate = torch.zeros(1, device=self.device, dtype=torch.int32)
        counter = torch.empty_like(workspace.done)
        finished = torch.cuda.Event()
        payload = _make_payload(16, self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        real_sync = torch.cuda.synchronize

        def open_gate():
            (status,) = cu.cuStreamWriteValue32(
                cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
                cu.CUdeviceptr(gate.data_ptr()),
                1,
                0,
            )
            self.assertEqual(status, cu.CUresult.CUDA_SUCCESS)

        def drain(device):
            self.assertIs(pool.get(device), workspace)
            self.assertFalse(finished.query())
            open_gate()
            real_sync(device)
            self.assertTrue(finished.query())

        # Place a read of the real MoE completion counters behind a gate. The
        # side stream cannot finish this workspace access until close drains it.
        try:
            with torch.cuda.stream(stream):
                executor.execute(payload, "SiGLU", None, None, False, None)
                (status,) = cu.cuStreamWaitValue32(
                    cu.CUstream(stream.cuda_stream),
                    cu.CUdeviceptr(gate.data_ptr()),
                    1,
                    cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ,
                )
                self.assertEqual(status, cu.CUresult.CUDA_SUCCESS)
                counter.copy_(workspace.done, non_blocking=True)
                finished.record()
            with patch.object(torch.cuda, "synchronize", side_effect=drain) as sync:
                model.close()
                model.close()
                sync.assert_called_once_with(self.device)
            self.assertFalse(pool)
            self.assertIs(other_pool.get(self.device), other_workspace)
        finally:
            # A failing ordering assertion must never leave a blocked CUDA stream.
            open_gate()
            stream.synchronize()


if __name__ == "__main__":
    unittest.main()
