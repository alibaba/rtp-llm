"""1xSM103 CUDA Graph stream count, parity, and host-launch test for StreamDag & PageRR prepare."""

import json
import os
import statistics
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.utils.stream_dag import StreamDag, shared_side_streams


def _build_24_layer_workload(device, *, legacy: bool, num_dsa_layers: int = 24):
    """Build a 24-DSA-layer graph matching K3.1 decode topology (with 3 KDA-like ops between)."""
    x = torch.randn(128, 256, device=device, dtype=torch.bfloat16)
    w_in = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.02
    w_k = torch.randn(256, 128, device=device, dtype=torch.bfloat16) * 0.02
    w_q = torch.randn(256, 128, device=device, dtype=torch.bfloat16) * 0.02
    w_sfa = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.02
    w_out = torch.randn(256, 256, device=device, dtype=torch.bfloat16) * 0.02

    side_pool = None if legacy else shared_side_streams(device, ("index_k", "sfa_query"))
    dags = []

    def gather(s):
        s.h = s.x + 0.01

    def input_proj(s):
        s.qkv = torch.mm(s.h, w_in)

    def index_k(s):
        k = torch.mm(s.h, w_k)
        s.ik = k * 0.5 + 0.1

    def noop_head_gate(s):
        # Exact packed-NVFP4 decode behavior: head_gate is precomputed in gather.
        return None

    def norm(s):
        s.q = s.qkv * 0.5

    def index_q(s):
        iq = torch.mm(s.q, w_q)
        s.iq = iq * 0.5

    def sfa_query(s):
        sq = torch.mm(s.q, w_sfa)
        s.sq = sq + 0.05

    def topk(s):
        s.tk = s.iq + s.ik

    def sfa(s):
        # Combine topk (128 cols) and sfa_query (256 cols) deterministically.
        s.out = s.sq + torch.cat((s.tk, s.tk), dim=-1) * 0.01

    for _ in range(num_dsa_layers):
        if legacy:
            dag = StreamDag(device, side_streams=("index_k", "head_gate", "sfa_query"))
            dag.add("gather", gather)
            dag.add("input", input_proj, after=("gather",))
            dag.add("index_k", index_k, stream="index_k", after=("gather",))
            dag.add("head_gate", noop_head_gate, stream="head_gate", after=("gather",))
            dag.add("norm", norm, after=("input",))
            dag.add("sfa_query", sfa_query, stream="sfa_query", after=("norm",))
            dag.add("index_q", index_q, after=("norm", "head_gate"))
            dag.add("topk", topk, after=("index_q", "index_k"))
            dag.add("sfa", sfa, after=("topk", "sfa_query"))
            dag.finalize()
        else:
            dag = StreamDag(
                device, side_streams=("index_k", "sfa_query"), streams=side_pool
            )
            dag.add("gather", gather)
            dag.add("input", input_proj, after=("gather",))
            dag.add("index_k", index_k, stream="index_k", after=("gather",))
            dag.add("norm", norm, after=("input",))
            dag.add("sfa_query", sfa_query, stream="sfa_query", after=("norm",))
            dag.add("index_q", index_q, after=("norm",))
            dag.add("topk", topk, after=("index_q", "index_k"))
            dag.add("sfa", sfa, after=("topk", "sfa_query"))
            dag.finalize()
        dags.append(dag)

    def run_all(inp, *, multi_stream=True):
        cur = inp
        for dag in dags:
            # 3 lightweight KDA-like ops before each DSA layer to mirror 93-layer depth.
            for _ in range(3):
                cur = torch.mm(cur, w_out) * 0.25 + cur * 0.75
            state = SimpleNamespace(x=cur)
            dag.run(state, multi_stream=multi_stream)
            cur = torch.mm(state.out, w_out) * 0.25 + cur * 0.75
        return cur

    return x, run_all


def _profile_graph_streams_and_launch(graph):
    """Profile replays of a captured CUDA graph and return (unique_gpu_streams, launch_us_list)."""
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        trace_path = tf.name
    try:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=False,
        ) as prof:
            for _ in range(5):
                graph.replay()
                torch.cuda.synchronize()
        prof.export_chrome_trace(trace_path)
        with open(trace_path, "r", encoding="utf-8") as f:
            events = json.load(f).get("traceEvents", [])
    finally:
        if os.path.exists(trace_path):
            os.remove(trace_path)

    launch_corrs = set()
    launch_durs_us = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        args = ev.get("args") or {}
        if cat == "cuda_runtime" and "GraphLaunch" in name:
            if args.get("correlation") is not None:
                launch_corrs.add(int(args["correlation"]))
            launch_durs_us.append(float(ev.get("dur", 0.0)))

    gpu_streams = set()
    kernel_count = 0
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        args = ev.get("args") or {}
        corr = args.get("correlation")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset") and corr is not None:
            if int(corr) in launch_corrs:
                kernel_count += 1
                if args.get("stream") is not None:
                    gpu_streams.add(int(args["stream"]))

    # Also measure raw host wall time of graph.replay() without profiler overhead.
    host_durs_us = []
    for _ in range(30):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        graph.replay()
        t1 = time.perf_counter_ns()
        host_durs_us.append((t1 - t0) / 1000.0)
    torch.cuda.synchronize()
    return sorted(gpu_streams), kernel_count // max(len(launch_corrs), 1), launch_durs_us, host_durs_us


class StreamDagCudaGraphTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_24_layer_dsa_graph_streams_parity_and_launch_latency(self):
        dev = torch.device("cuda", 0)
        cap = torch.cuda.get_device_capability(dev)
        name = torch.cuda.get_device_name(dev)
        print(f"GPU_INFO: name={name} cc={cap}", flush=True)

        torch.manual_seed(42)
        x_leg, run_leg = _build_24_layer_workload(dev, legacy=True)
        torch.manual_seed(42)
        x_opt, run_opt = _build_24_layer_workload(dev, legacy=False)
        self.assertTrue(torch.equal(x_leg, x_opt))

        # Eager reference (single-stream)
        ref_out = run_opt(x_opt, multi_stream=False).clone()
        torch.cuda.synchronize()

        # Warmup before capture
        _ = run_leg(x_leg, multi_stream=True)
        _ = run_opt(x_opt, multi_stream=True)
        torch.cuda.synchronize()

        g_leg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_leg):
            out_leg = run_leg(x_leg, multi_stream=True)

        g_opt = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_opt):
            out_opt = run_opt(x_opt, multi_stream=True)

        g_leg.replay()
        g_opt.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(out_opt, ref_out, rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_opt, out_leg, rtol=0.0, atol=0.0)

        leg_streams, leg_nodes, leg_prof_us, leg_host_us = _profile_graph_streams_and_launch(g_leg)
        opt_streams, opt_nodes, opt_prof_us, opt_host_us = _profile_graph_streams_and_launch(g_opt)

        print(
            f"LEGACY_24L: streams={len(leg_streams)} ({leg_streams[:8]}...) "
            f"nodes/replay={leg_nodes} "
            f"prof_launch_med={statistics.median(leg_prof_us):.1f}us "
            f"host_replay_med={statistics.median(leg_host_us):.1f}us",
            flush=True,
        )
        print(
            f"OPT_24L:    streams={len(opt_streams)} ({opt_streams}) "
            f"nodes/replay={opt_nodes} "
            f"prof_launch_med={statistics.median(opt_prof_us):.1f}us "
            f"host_replay_med={statistics.median(opt_host_us):.1f}us",
            flush=True,
        )

        self.assertLessEqual(
            len(opt_streams),
            3,
            f"Expected <= 3 replay streams for 24-layer shared StreamDag, got {len(opt_streams)}: {opt_streams}",
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_stream_dag_entry_fork_and_tails_edge_cases(self):
        dev = torch.device("cuda", 0)
        pool = shared_side_streams(dev, ("a", "b"))
        dag = StreamDag(dev, side_streams=("a", "b"), streams=pool)
        # Side stream 'a' has no dependencies -> genuinely needs entry fork.
        # Side stream 'b' is a tail not joined by the last main node -> needs _tails join.
        dag.add("side_a", lambda s: setattr(s, "a", s.x * 2.0), stream="a")
        dag.add("main_1", lambda s: setattr(s, "m", s.x + 1.0))
        dag.add("side_b", lambda s: setattr(s, "b", s.m * 3.0), stream="b", after=("main_1",))
        dag.add("main_2", lambda s: setattr(s, "y", s.a + s.m), after=("main_1", "side_a"))
        dag.finalize()
        self.assertEqual(dag._needs_fork, {"a"})
        self.assertEqual(dag._tails, {"b": "side_b"})

        x = torch.arange(16, device=dev, dtype=torch.float32)
        s_ref = SimpleNamespace(x=x)
        dag.run(s_ref, multi_stream=False)

        g = torch.cuda.CUDAGraph()
        s_cg = SimpleNamespace(x=x)
        dag.run(s_cg, multi_stream=True)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            dag.run(s_cg, multi_stream=True)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(s_cg.y, s_ref.y)
        torch.testing.assert_close(s_cg.b, s_ref.b)

    def test_sparse_page_rr_prepare_in_graph_skips_unused_phase(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_page_rr_impl import (
            SparseMlaPageRRImpl,
        )

        for exec_phase, forbid_realloc, expected in [
            ("sfa", False, ["sfa", "indexer"]),
            ("sfa", True, ["sfa"]),
            ("indexer", False, ["sfa", "indexer"]),
            ("indexer", True, ["indexer"]),
            (None, True, ["sfa", "indexer"]),
        ]:
            impl = SparseMlaPageRRImpl.__new__(SparseMlaPageRRImpl)
            impl.execution_phase = exec_phase
            impl.page_rr_params = SimpleNamespace(
                is_cuda_graph=True,
                is_prefill=False,
                block_table=None,
                prepare=lambda inputs, forbid_realloc=False: None,
                prepare_execution=lambda p: called.append(p),
            )
            impl.fmha_impl = SimpleNamespace(plan=lambda *args: None)
            called = []
            impl.prepare(SimpleNamespace(), forbid_realloc=forbid_realloc)
            self.assertEqual(
                called,
                expected,
                f"phase={exec_phase} forbid_realloc={forbid_realloc}: got {called}, expected {expected}",
            )


if __name__ == "__main__":
    unittest.main()
