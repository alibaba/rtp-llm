"""Audit and contract tests for CudaGraphRunner decode prepare, capture, and replay."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from collections import Counter

import torch

from rtp_llm.config import cuda_graph as cg_cfg
from rtp_llm.cpp.cuda_graph.tests.cuda_graph_tagged_cache_test import (
    GROUP_TAGS,
    HIDDEN_SIZE,
    KERNEL_BLOCK_TABLE_WIDTH,
    TOKENS_PER_BLOCK,
    _build_decode_inputs,
)
from rtp_llm.cpp.cuda_graph.tests.libtest_cuda_graph_runner import CudaGraphRunner
from rtp_llm.ops.compute_ops import PyModelOutputs

_AUDIT = (
    "memset",
    "memcpy",
    "eventsynchronize",
    "cuda_graph.",
    "graphlaunch",
    "zero_",
    "fill_",
)
_FORBIDDEN = (
    "cudaEventSynchronize",
    "cuda_graph.prepareAttentionInputs(wait_forward_event)",
    "aten::zero_",
    "aten::fill_",
)


class _FmhaStub:
    def __init__(self, in_graph: bool = True, requires_host: bool = False) -> None:
        self._in_graph = in_graph
        self._requires_host = requires_host
        self.prepare_calls = 0

    def support_cuda_graph(self) -> bool:
        return True

    def requires_host_attention_inputs(self) -> bool:
        return self._requires_host

    def uses_in_graph_prepare(self) -> bool:
        return self._in_graph

    def prepare_cuda_graph(self, attn_inputs) -> None:
        if self._in_graph:
            raise RuntimeError(
                "prepare_cuda_graph forbidden with uses_in_graph_prepare"
            )
        self.prepare_calls += 1


class _DecodeModel:
    def __init__(self, fmha=None, fwd=None) -> None:
        self._fmha = _FmhaStub() if fmha is None else fmha
        self._fwd = fwd

    def prepare_fmha_impl(self, inputs, is_cuda_graph: bool = False, **_kw):
        return self._fmha

    def forward(self, inputs, fmha_impl=None) -> PyModelOutputs:
        if self._fwd is not None:
            return self._fwd(inputs)
        a = inputs.attention_inputs
        row = (
            a["full"].kv_cache_kernel_block_id_device[:, 0]
            + 16 * a["aux"].kv_cache_kernel_block_id_device[:, 0]
            + 64 * a["full"].sequence_lengths_plus_1_device.to(torch.int32)
        ).to(inputs.input_hiddens.dtype)
        return PyModelOutputs(inputs.input_hiddens + row[:, None])


def _runner(model, buckets: list[int], **kw) -> CudaGraphRunner:
    r = CudaGraphRunner()
    w = KERNEL_BLOCK_TABLE_WIDTH
    r.init_decode(model, HIDDEN_SIZE, TOKENS_PER_BLOCK, w, buckets, GROUP_TAGS, **kw)
    return r


def _inp(vals: dict[str, int], bs: int, cols: int = KERNEL_BLOCK_TABLE_WIDTH):
    return _build_decode_inputs(GROUP_TAGS, vals, batch_size=bs, block_count=cols)


def _run(r: CudaGraphRunner, inp, *, use_can_run: bool = False) -> PyModelOutputs:
    assert r.canRun(inp) if use_can_run else r.prepare(inp)
    res = r.forward(inp)
    torch.cuda.synchronize()
    return res


def _expected(inp, fv: int, av: int, sp: int, bs: int) -> torch.Tensor:
    h = inp.input_hiddens
    return h + torch.full_like(h, fv + 16 * av + 64 * sp)[:bs]


def _oversized(val: torch.Tensor, mult: int) -> torch.Tensor:
    bs, cols = val.shape
    slab = torch.zeros((bs * mult, cols), dtype=val.dtype, device=val.device)[:bs]
    return slab.copy_(val)


def _run_probe(stream_async: str) -> None:
    os.environ["RTP_LLM_STREAM_ASYNC"] = stream_async
    buckets = [1, 8, 32]
    r = _runner(_DecodeModel(), buckets)
    torch.cuda.synchronize()
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    for bs in buckets:
        inp = _inp({"full": bs + 1, "aux": bs + 2}, bs)
        inp.attention_inputs["full"].sequence_lengths_plus_1_device.fill_(bs % 7 + 2)
        for _ in range(2):
            _run(r, inp)
        with torch.profiler.profile(activities=acts) as prof:
            _run(r, inp)
        evts = Counter(
            e.name for e in prof.events() if any(t in e.name.lower() for t in _AUDIT)
        )
        for name in _FORBIDDEN:
            assert (evts[name] if name in evts else 0) == 0, evts

    for step, bs in enumerate((32, 1, 5, 8, 32)):
        fv, av, sp = 2 + (step % 5), 3 + (step % 4), 4 + (step % 6)
        inp = _inp({"full": fv, "aux": av}, bs)
        inp.attention_inputs["full"].sequence_lengths_plus_1_device.fill_(sp)
        vals = torch.arange(bs * HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda") * 0.5
        inp.input_hiddens.copy_(vals.view(bs, HIDDEN_SIZE))
        out = _run(r, inp).hidden_states
        assert torch.equal(out, _expected(inp, fv, av, sp, bs)), f"step={step} bs={bs}"


class CudaGraphDecodeReplayAuditTest(unittest.TestCase):
    def test_audit_modes(self) -> None:
        if os.environ.get("_CG_AUDIT_CHILD") == "1":
            _run_probe(os.environ["_CG_ASYNC"])
            return
        cmd = [
            sys.executable,
            __file__,
            "CudaGraphDecodeReplayAuditTest.test_audit_modes",
        ]
        for mode in ("0", "1"):
            env = {**os.environ, "_CG_AUDIT_CHILD": "1", "_CG_ASYNC": mode}
            res = subprocess.run(cmd, env=env, text=True, capture_output=True)
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def test_register_pre_capture_hook_dedup_order_and_stream(self) -> None:
        ev: list[tuple[str, int, bool]] = []

        def _mk(tag: str):
            def _h() -> None:
                sid = torch.cuda.current_stream().cuda_stream
                ev.append((tag, sid, torch.cuda.is_current_stream_capturing()))

            return _h

        ha, hb = _mk("a"), _mk("b")
        with cg_cfg._PRE_CAPTURE_HOOKS_LOCK:
            saved = list(cg_cfg._PRE_CAPTURE_HOOKS)
            cg_cfg._PRE_CAPTURE_HOOKS.clear()
        try:
            for h in (ha, hb, ha):
                cg_cfg.register_pre_capture_hook(h)
            cg_cfg.run_pre_capture_hooks()
            self.assertEqual([n for n, _, _ in ev], ["a", "b"])
            ev.clear()
            caller = torch.cuda.current_stream().cuda_stream
            _ = _runner(_DecodeModel(), [1, 4])
            torch.cuda.synchronize()
            self.assertEqual([n for n, _, _ in ev], ["a", "b", "a", "b"])
            self.assertTrue(all(not cap for _, _, cap in ev))
            sids = {sid for _, sid, _ in ev}
            self.assertEqual(len(sids), 1)
            self.assertNotIn(next(iter(sids)), (0, caller))
        finally:
            with cg_cfg._PRE_CAPTURE_HOOKS_LOCK:
                cg_cfg._PRE_CAPTURE_HOOKS[:] = saved

    def test_can_alias_captured_output_and_mtp_target_hidden(self) -> None:
        bs = 4
        x = torch.arange(bs * HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda") * 0.25
        x = x.view(bs, HIDDEN_SIZE)
        cat_mtp = torch.cat((x + 2.0, x + 3.0), dim=1)
        fns = {
            "compact": lambda t: (t + 1.0, None),
            "non_contig": lambda t: ((t + 2.0).t().contiguous().t(), None),
            "oversized": lambda t: (_oversized(t + 3.0, 4), None),
            "input_alias": lambda t: (t.add_(4.0), None),
            "mtp_compact": lambda t: (t + 1.0, torch.cat((t + 2.0, t + 3.0), dim=1)),
            "mtp_oversized": lambda t: (
                t + 1.0,
                _oversized(torch.cat((t + 2.0, t + 3.0), dim=1), 2),
            ),
            "mtp_alias_hidden": lambda t: ((o := t + 1.0), o),
        }
        cases = (
            ("compact", True, None, x + 1.0, None),
            ("non_contig", False, None, x + 2.0, None),
            ("oversized", False, None, x + 3.0, None),
            ("input_alias", False, None, x + 4.0, None),
            ("mtp_compact", True, True, x + 1.0, cat_mtp),
            ("mtp_oversized", True, False, x + 1.0, cat_mtp),
            ("mtp_alias_hidden", True, False, x + 1.0, x + 1.0),
        )
        for mode, h_al, m_al, exp_h, exp_m in cases:
            with self.subTest(mode=mode):
                ptrs: dict[str, int] = {}

                def _fwd(inp, fn=fns[mode], rec=ptrs):
                    o, m = fn(inp.input_hiddens)
                    if torch.cuda.is_current_stream_capturing():
                        rec["in"] = inp.input_hiddens.data_ptr()
                        rec["h"] = o.data_ptr()
                        if m is not None:
                            rec["m"] = m.data_ptr()
                    return PyModelOutputs(o) if m is None else PyModelOutputs(o, m)

                r = _runner(_DecodeModel(fwd=_fwd), [bs], max_context_batch_size=bs)
                inp = _inp({"full": 1, "aux": 1}, bs)
                inp.input_hiddens.copy_(x)
                res = _run(r, inp)
                self.assertTrue(torch.equal(res.hidden_states, exp_h))
                self.assertEqual(res.hidden_states.data_ptr() == ptrs["h"], h_al)
                if mode == "input_alias":
                    self.assertNotEqual(res.hidden_states.data_ptr(), ptrs["in"])
                if exp_m is not None:
                    self.assertTrue(torch.equal(res.mtp_target_hidden_states, exp_m))
                    got_m = res.mtp_target_hidden_states.data_ptr() == ptrs["m"]
                    self.assertEqual(got_m, m_al)

    def test_add_block_table_tail_fill_zeros_right_hand_columns(self) -> None:
        def _bt(inp):
            f = inp.attention_inputs["full"].kv_cache_kernel_block_id_device
            a = inp.attention_inputs["aux"].kv_cache_kernel_block_id_device
            cols = (f[:, :2].sum(1), f[:, 2:].sum(1), a[:, :2].sum(1), a[:, 2:].sum(1))
            return PyModelOutputs(torch.stack(cols, dim=1).to(inp.input_hiddens.dtype))

        r = _runner(_DecodeModel(fwd=_bt), [4])
        w = KERNEL_BLOCK_TABLE_WIDTH
        for vals, bs, cols, row in (
            ({"full": 7, "aux": 5}, 4, w, [14, 42, 10, 30]),
            ({"full": 3, "aux": 11}, 4, 2, [6, 0, 22, 0]),
            ({"full": 7, "aux": 5}, 4, w, [14, 42, 10, 30]),
            ({"full": 4, "aux": 9}, 2, 2, [8, 0, 18, 0]),
        ):
            out = _run(r, _inp(vals, bs, cols)).hidden_states
            exp = torch.tensor([row] * bs, dtype=torch.bfloat16, device="cuda")
            self.assertTrue(torch.equal(out, exp))

    def test_dict_mixed_uses_in_graph_prepare(self) -> None:
        inp = _inp({"full": 2, "aux": 3}, 2)
        inp.attention_inputs["full"].sequence_lengths_plus_1_device.fill_(5)
        exp = _expected(inp, 2, 3, 5, 2)
        for name, f_ig, a_ig, ef, ea in (
            ("all_in_graph", True, True, 0, 0),
            ("mixed", True, False, 0, 2),
            ("all_host_prepare", False, False, 2, 2),
        ):
            with self.subTest(case=name):
                fi, ai = _FmhaStub(f_ig), _FmhaStub(a_ig)
                r = _runner(_DecodeModel({"full": fi, "aux": ai}), [2])
                for _ in range(2):
                    self.assertTrue(torch.equal(_run(r, inp).hidden_states, exp))
                self.assertEqual((fi.prepare_calls, ai.prepare_calls), (ef, ea))
        with self.subTest(case="empty_dict"):
            self.assertTrue(
                torch.equal(
                    _run(_runner(_DecodeModel({}), [2]), inp).hidden_states, exp
                )
            )

    def test_decode_requires_host_attention_inputs_gates_host_mirrors(self) -> None:
        S = _FmhaStub
        cases = (
            ("device_only", S(False, False), False),
            ("host_required", S(False, True), True),
            (
                "dict_all_device",
                {"full": S(False, False), "aux": S(False, False)},
                False,
            ),
            ("dict_mixed", {"full": S(False, False), "aux": S(False, True)}, True),
        )
        for mode, impl, expect_host in cases:
            with self.subTest(mode=mode):
                cap: list[torch.Tensor] = []

                def _fwd(inp, rec=cap):
                    full = inp.attention_inputs["full"]
                    rec.append(full.sequence_lengths)
                    s1 = full.sequence_lengths_plus_1_device[0].to(
                        inp.input_hiddens.dtype
                    )
                    return PyModelOutputs(inp.input_hiddens + s1)

                r = _runner(_DecodeModel(impl, _fwd), [2])
                inp = _inp({"full": 3, "aux": 5}, 2)
                full = inp.attention_inputs["full"]
                full.sequence_lengths.copy_(torch.tensor([77, 88], dtype=torch.int32))
                full.sequence_lengths_plus_1_device.copy_(
                    torch.tensor([11, 22], dtype=torch.int32, device="cuda")
                )
                out = _run(r, inp, use_can_run=True)
                torch.testing.assert_close(out.hidden_states, inp.input_hiddens + 11)
                self.assertEqual(cap[-1].tolist() == [77, 88], expect_host)


if __name__ == "__main__":
    unittest.main()
