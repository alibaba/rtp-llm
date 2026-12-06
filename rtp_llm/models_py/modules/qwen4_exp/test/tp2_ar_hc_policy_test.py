import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.modules.qwen4_exp import tp2_ar_hc_fused
from rtp_llm.models_py.modules.qwen4_exp.tp2_ar_hc_fused import (
    DeferredTp2Sublayer,
    prepare_tp2_ar_hc_workspace,
)


class Tp2ArHcPolicyTest(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(hc_mult=4, hidden_size=2560)
        self.parallelism = SimpleNamespace(tp_size=2, dp_size=1, local_world_size=2)
        tp2_ar_hc_fused._WORKSPACES.clear()

    def tearDown(self):
        tp2_ar_hc_fused._WORKSPACES.clear()

    def test_default_enabled_reaches_device_validation(self):
        for env in ({}, {"FT_DISABLE_CUSTOM_AR": "0"}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                with patch("torch.cuda.is_available", return_value=False) as available:
                    self.assertIsNone(
                        prepare_tp2_ar_hc_workspace(self.config, self.parallelism)
                    )
                    available.assert_called_once_with()

    def test_custom_allreduce_disable_skips_fused_ar_hc(self):
        env = {"FT_DISABLE_CUSTOM_AR": "1"}
        with patch.dict(os.environ, env, clear=True):
            with patch("torch.cuda.is_available") as available:
                self.assertIsNone(
                    prepare_tp2_ar_hc_workspace(self.config, self.parallelism)
                )
                available.assert_not_called()

    def test_materialize_presums_packed_dual_and_avoids_redundant_copy(self):
        routed = torch.full((4, 8), 1.0, dtype=torch.bfloat16)
        shared = torch.full((4, 8), 2.0, dtype=torch.bfloat16)
        packed = torch.cat((routed, shared), dim=0)
        captured = []

        def fake_ar(tensor, group, *, inplace=True):
            captured.append((tuple(tensor.shape), group, inplace))
            return tensor * 2

        with patch.object(collective_torch, "all_reduce", side_effect=fake_ar):
            out_packed = DeferredTp2Sublayer(packed, True, None).materialize()
            out_single = DeferredTp2Sublayer(routed, False, None).materialize()

        self.assertEqual(
            captured,
            [
                ((4, 8), collective_torch.Group.TP, None),
                ((4, 8), collective_torch.Group.TP, False),
            ],
        )
        torch.testing.assert_close(
            out_packed, torch.full((4, 8), 6.0, dtype=torch.bfloat16)
        )
        torch.testing.assert_close(
            out_single, torch.full((4, 8), 2.0, dtype=torch.bfloat16)
        )

    def test_tp2_tp4_tp8_select_cute_workspace(self):
        for tp_size in (2, 4, 8):
            with self.subTest(tp_size=tp_size):
                tp2_ar_hc_fused._WORKSPACES.clear()
                fake_group = object()
                fake_dev = torch.device("cuda", 0)
                fake_ws = SimpleNamespace(
                    backend_name="cute",
                    world_size=tp_size,
                    max_rows=4096,
                    max_lamport_rows=512,
                    multicast_ptr=0x1000 if tp_size > 2 else 0,
                )
                parallelism = SimpleNamespace(
                    tp_size=tp_size, dp_size=1, local_world_size=tp_size
                )
                with (
                    patch.dict(os.environ, {"FT_DISABLE_CUSTOM_AR": "0"}, clear=True),
                    patch("torch.cuda.is_available", return_value=True),
                    patch("torch.cuda.device_count", return_value=tp_size),
                    patch("torch.distributed.is_initialized", return_value=True),
                    patch.object(collective_torch, "_initialized", True),
                    patch.object(collective_torch, "_get_group", return_value=fake_group),
                    patch.object(
                        tp2_ar_hc_fused, "cached_device_capability", return_value=(9, 0)
                    ),
                    patch.object(
                        tp2_ar_hc_fused, "_cute_ar_hc_available", return_value=True
                    ),
                    patch.object(
                        tp2_ar_hc_fused, "_tp_peers_can_access", return_value=True
                    ),
                    patch(
                        "rtp_llm.models_py.distributed.symm_mem._agree_across_group",
                        side_effect=lambda g, ok, tag: bool(ok),
                    ),
                    patch.object(
                        tp2_ar_hc_fused,
                        "_create_cute_workspace",
                        return_value=fake_ws,
                    ) as create_cute,
                ):
                    ws = prepare_tp2_ar_hc_workspace(
                        self.config, parallelism, device=fake_dev
                    )
                self.assertIs(ws, fake_ws)
                create_cute.assert_called_once_with(
                    fake_group, fake_dev, hidden_size=2560, hc_mult=4
                )

    def test_cute_unavailable_skips_cleanly(self):
        fake_group = object()
        fake_dev = torch.device("cuda", 0)
        votes = []

        def fake_agree(group, local_ok, tag):
            votes.append((tag, local_ok))
            return bool(local_ok)

        with (
            patch.dict(os.environ, {"FT_DISABLE_CUSTOM_AR": "0"}, clear=True),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=4),
            patch("torch.distributed.is_initialized", return_value=True),
            patch.object(collective_torch, "_initialized", True),
            patch.object(collective_torch, "_get_group", return_value=fake_group),
            patch.object(tp2_ar_hc_fused, "cached_device_capability", return_value=(9, 0)),
            patch.object(tp2_ar_hc_fused, "_cute_ar_hc_available", return_value=False),
            patch(
                "rtp_llm.models_py.distributed.symm_mem._agree_across_group",
                side_effect=fake_agree,
            ),
        ):
            ws = prepare_tp2_ar_hc_workspace(
                self.config, self.parallelism, device=fake_dev
            )
        self.assertIsNone(ws)
        self.assertEqual(votes, [("tp2_ar_hc_prereq", False)])

    def test_workspace_init_failure_falls_back_cleanly_to_flashinfer(self):
        for tp_size in (2, 4):
            with self.subTest(tp_size=tp_size):
                tp2_ar_hc_fused._WORKSPACES.clear()
                fake_group = object()
                fake_dev = torch.device("cuda", 0)
                votes = []

                def fake_agree(group, local_ok, tag):
                    votes.append((tag, local_ok))
                    return bool(local_ok)

                parallelism = SimpleNamespace(
                    tp_size=tp_size, dp_size=1, local_world_size=tp_size
                )
                with (
                    patch.dict(os.environ, {"FT_DISABLE_CUSTOM_AR": "0"}, clear=True),
                    patch("torch.cuda.is_available", return_value=True),
                    patch("torch.cuda.device_count", return_value=tp_size),
                    patch("torch.distributed.is_initialized", return_value=True),
                    patch.object(collective_torch, "_initialized", True),
                    patch.object(collective_torch, "_get_group", return_value=fake_group),
                    patch.object(
                        tp2_ar_hc_fused, "cached_device_capability", return_value=(9, 0)
                    ),
                    patch.object(
                        tp2_ar_hc_fused, "_cute_ar_hc_available", return_value=True
                    ),
                    patch.object(
                        tp2_ar_hc_fused, "_tp_peers_can_access", return_value=True
                    ),
                    patch(
                        "rtp_llm.models_py.distributed.symm_mem._agree_across_group",
                        side_effect=fake_agree,
                    ),
                    patch.object(
                        tp2_ar_hc_fused,
                        "_create_cute_workspace",
                        side_effect=RuntimeError("ipc error"),
                    ),
                ):
                    ws = prepare_tp2_ar_hc_workspace(
                        self.config, parallelism, device=fake_dev
                    )
                self.assertIsNone(ws)
                self.assertEqual(
                    votes, [("tp2_ar_hc_prereq", True), ("tp2_ar_hc_init", False)]
                )

    def test_cute_workspace_single_rank_failures_converge_without_unbounded_collectives(self):
        """Single-rank failure at any init/probe phase must converge via store voting."""
        import contextlib
        import ctypes
        import types

        from rtp_llm.models_py.distributed import collective_utils
        from rtp_llm.models_py.modules.qwen4_exp import tp_ar_hc_cute

        class _FakeHandle(ctypes.Structure):
            _fields_ = [("internal", ctypes.c_byte * 128)]

        def _make_fake_cuda_ipc(fail_open=False):
            freed = []
            closed = []
            next_ptr = [0x10000]

            class _FakeCudart:
                def cudaMalloc(self, nbytes):
                    p = ctypes.c_void_p(next_ptr[0])
                    next_ptr[0] += 0x1000
                    return p

                def cudaMemset(self, ptr, val, nbytes):
                    return 0

                def cudaIpcGetMemHandle(self, ptr):
                    h = _FakeHandle()
                    h.internal[0] = (ptr.value >> 12) & 0x7F
                    return h

                def cudaIpcOpenMemHandle(self, handle):
                    if fail_open:
                        raise RuntimeError("peer ipc open failed")
                    return ctypes.c_void_p(0x90000 + int(handle.internal[0]))

                def cudaIpcCloseMemHandle(self, ptr):
                    closed.append(ptr.value)
                    return 0

                def cudaFree(self, ptr):
                    freed.append(ptr.value)
                    return 0

            mod = types.SimpleNamespace(
                cudart=_FakeCudart(), cudaIpcMemHandle_t=_FakeHandle
            )
            return mod, freed, closed

        # Case 1: peer rank fails Phase 0 (low free memory / JIT fail).
        # Healthy rank must raise CuteWorkspaceInitError without calling dist.all_reduce or dist.barrier.
        with (
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_reduce", side_effect=AssertionError("unbounded all_reduce")),
            patch("torch.distributed.barrier", side_effect=AssertionError("unbounded barrier")),
            patch("torch.cuda.device", side_effect=lambda *a, **kw: contextlib.nullcontext()),
            patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(multi_processor_count=78, total_memory=96 * 1024**3),
            ),
            patch("torch.cuda.mem_get_info", return_value=(64 * 1024**3, 96 * 1024**3)),
            patch.object(tp_ar_hc_cute, "_compile_lamport_init", return_value=lambda *a: None),
            patch.object(
                collective_utils,
                "exchange_group_state",
                return_value=[[None, 4096], ["insufficient free GPU memory", 0]],
            ) as vote,
        ):
            with self.assertRaises(tp_ar_hc_cute.CuteWorkspaceInitError):
                tp_ar_hc_cute.TpArHcCuteWorkspace(
                    object(), torch.device("cpu"), prefer_multicast=False, enable_pdl=False
                )
            self.assertEqual(vote.call_args.args[2], "tp_ar_hc_rows")

        # Case 2: peer rank fails Phase 3 (probe precompile).
        # Healthy rank must NEVER launch cross-GPU inject_only (prevents timeout_trap),
        # must close imported mappings before freeing local exports, and must not call dist.barrier.
        fake_ipc, freed, closed = _make_fake_cuda_ipc(fail_open=False)
        ws = tp_ar_hc_cute.TpArHcCuteWorkspace.__new__(tp_ar_hc_cute.TpArHcCuteWorkspace)
        ws.group = object()
        ws.device = torch.device("cpu")
        ws.rank = 0
        ws.world_size = 2
        ws.hidden_size = 2560
        ws.hc_mult = 4
        ws.hc_hidden_size = 10240
        ws.sm_count = 78
        ws.enable_pdl = False
        ws.closed = False
        ws.max_lamport_rows = 512
        ws.multicast_ptr = 0
        ws.lamp_peers = torch.zeros(2, dtype=torch.int64)
        ws.buf_peers = torch.zeros(2, dtype=torch.int64)
        ws.ctrl_peers = torch.zeros(2, dtype=torch.int64)
        ws._cuda_ipc = fake_ipc
        ws._allocated_ipc = [ctypes.c_void_p(0x10000), ctypes.c_void_p(0x20000)]
        ws._opened_ipc = [ctypes.c_void_p(0x90001), ctypes.c_void_p(0x90002)]
        ws._ipc_lamps = ws._ipc_bufs = ws._ipc_ctrls = None
        ws._symm_handles = []
        ws._symm_buf = ws._symm_ctrl = None

        tags = []

        def _fake_exchange(group, state, tag):
            tags.append(tag)
            if tag == "tp_ar_hc_probe_prep":
                return [None, "peer JIT compile failed"]
            if tag == "tp_ar_hc_ipc_close":
                return [True, True]
            raise AssertionError(f"unexpected tag {tag}")

        with (
            patch("torch.distributed.barrier", side_effect=AssertionError("unbounded barrier")),
            patch("torch.cuda.device", side_effect=lambda *a, **kw: contextlib.nullcontext()),
            patch("torch.cuda.synchronize"),
            patch.object(ws, "_precompile_probe_kernels"),
            patch.object(ws, "precompile_serving_kernels"),
            patch.object(
                ws, "inject_only", side_effect=AssertionError("must not launch cross-GPU probe")
            ),
            patch.object(collective_utils, "exchange_group_state", side_effect=_fake_exchange),
        ):
            with self.assertRaises(tp_ar_hc_cute.CuteWorkspaceInitError):
                ws.probe()
        self.assertEqual(tags, ["tp_ar_hc_probe_prep", "tp_ar_hc_ipc_close"])
        self.assertTrue(ws.closed)
        self.assertEqual(closed, [0x90001, 0x90002])
        self.assertEqual(freed, [0x10000, 0x20000])

        # Case 3: if a peer fails to confirm IPC close, local exports are retained (never cudaFree'd).
        fake_ipc2, freed2, closed2 = _make_fake_cuda_ipc(fail_open=False)
        ws2 = tp_ar_hc_cute.TpArHcCuteWorkspace.__new__(tp_ar_hc_cute.TpArHcCuteWorkspace)
        ws2.group = object()
        ws2.device = torch.device("cpu")
        ws2._cuda_ipc = fake_ipc2
        ws2._allocated_ipc = [ctypes.c_void_p(0x30000)]
        ws2._opened_ipc = [ctypes.c_void_p(0x90003)]
        ws2._ipc_lamps = ws2._ipc_bufs = ws2._ipc_ctrls = None
        ws2._symm_handles = []
        ws2._symm_buf = ws2._symm_ctrl = None
        before_retained = len(tp_ar_hc_cute._PROCESS_LIFETIME_CUTE_IPC)
        with (
            patch("torch.cuda.synchronize"),
            patch.object(collective_utils, "exchange_group_state", return_value=[True, False]),
        ):
            ws2._release_shared()
        self.assertEqual(closed2, [0x90003])
        self.assertEqual(freed2, [])
        self.assertEqual(len(tp_ar_hc_cute._PROCESS_LIFETIME_CUTE_IPC), before_retained + 1)
        tp_ar_hc_cute._PROCESS_LIFETIME_CUTE_IPC.pop()


if __name__ == "__main__":
    unittest.main()
