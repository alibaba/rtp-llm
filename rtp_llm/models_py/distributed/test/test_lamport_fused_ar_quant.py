# SPDX-License-Identifier: Apache-2.0

import fcntl
import gc
import multiprocessing as mp
import os
import tempfile
import time
import unittest
from unittest import mock

import torch
import torch.distributed as dist

from rtp_llm.models_py.distributed import lamport_fused_ar_quant as lamport_mod
from rtp_llm.test.utils.port_util import PortManager


def _ref_rms_norm_f32(
    x_sum_f32: torch.Tensor,
    residual_f32: torch.Tensor | None,
    weight_bf16: torch.Tensor,
    eps: float,
    plus_one: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_f32 = (
        x_sum_f32 + residual_f32 if residual_f32 is not None else x_sum_f32.clone()
    )
    inv_rms = torch.rsqrt(res_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    w_f32 = weight_bf16.float() + (1.0 if plus_one else 0.0)
    norm_bf16 = (res_f32 * inv_rms * w_f32).to(torch.bfloat16)
    return norm_bf16, res_f32.to(torch.bfloat16)


def _dequantize_fp8_1x128(
    y_fp8: torch.Tensor,
    scales: torch.Tensor,
    scale_ue8m0: bool,
) -> torch.Tensor:
    m, k = y_fp8.shape
    ngroups = k // 128
    y_blocks = y_fp8.float().view(m, ngroups, 128)
    if scale_ue8m0:
        cols_contig = scales.contiguous().to(torch.int64)
        g_idx = torch.arange(ngroups, device=scales.device, dtype=torch.int64)
        word_idx = g_idx // 4
        shift = (g_idx % 4) * 8
        exps = (cols_contig[:, word_idx] >> shift.unsqueeze(0)) & 0xFF
        s_inv = torch.pow(2.0, exps.float() - 127.0)
    else:
        s_inv = scales.float()
    return (y_blocks * s_inv.unsqueeze(-1)).reshape(m, k)


def _assert_tma_col_major_scale_layout(
    scales: torch.Tensor, m: int, k: int, scale_ue8m0: bool
) -> None:
    ngroups = k // 128
    aligned_m = ((m + 3) // 4) * 4 if m > 0 else 1
    expected_cols = ((ngroups + 3) // 4) if scale_ue8m0 else ngroups
    expected_dtype = torch.int32 if scale_ue8m0 else torch.float32
    assert (
        scales.dtype == expected_dtype
    ), f"got {scales.dtype}, expected {expected_dtype}"
    assert scales.shape == (
        m,
        expected_cols,
    ), f"got {scales.shape}, expected {(m, expected_cols)}"
    assert scales.stride() == (
        1,
        aligned_m,
    ), f"got stride {scales.stride()}, expected {(1, aligned_m)}"


class _DummyFp8Consumer(torch.nn.Module):
    def __init__(self, supports_fp32: bool, supports_ue8m0: bool, needs_bf16: bool):
        super().__init__()
        self._supports_fp32 = supports_fp32
        self._supports_ue8m0 = supports_ue8m0
        self.needs_quantized_bf16_input = needs_bf16

    def supports_forward_quantized_fp32(self, m: int, k: int) -> bool:
        return self._supports_fp32

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return self._supports_ue8m0

    def forward_quantized_input(self, *args, **kwargs):
        return None


def _run_common_matrix(
    rank: int, world_size: int, device: torch.device, cluster_modes: tuple[int, ...]
) -> None:
    eps = 1e-6
    hidden_size = 5120

    # Vary M in mixed order (shrink/grow) across cluster modes and triple-buffer wraparound.
    for cm in cluster_modes:
        for m in (1, 4, 8, 10, 12, 13, 15, 16, 17, 128, 5, 20, 40, 80, 64, 0):
            for has_residual in (True, False):
                for plus_one in (False, True):
                    for return_bf16 in (False, True):
                        for scale_ue8m0 in (False, True):
                            torch.manual_seed(1100 + m * 17 + rank)
                            x_local = (
                                torch.randn(
                                    (m, hidden_size),
                                    device=device,
                                    dtype=torch.bfloat16,
                                )
                                * 0.25
                            )
                            torch.manual_seed(9100 + m)
                            weight = (
                                torch.randn(
                                    (hidden_size,),
                                    device=device,
                                    dtype=torch.bfloat16,
                                )
                                * 0.3
                                + 1.0
                            )
                            res_init = (
                                torch.randn(
                                    (m, hidden_size),
                                    device=device,
                                    dtype=torch.bfloat16,
                                )
                                * 0.4
                                if has_residual
                                else None
                            )
                            res_work = (
                                res_init.clone() if res_init is not None else None
                            )

                            y_q, scales, y_bf16, r_out = (
                                lamport_mod.lamport_fused_ar_res_norm_quant(
                                    x_local,
                                    res_work,
                                    weight,
                                    eps,
                                    return_bf16,
                                    scale_ue8m0,
                                    plus_one,
                                    cluster_mode=cm,
                                    use_pdl=False,
                                )
                            )
                            torch.cuda.synchronize()
                            _assert_tma_col_major_scale_layout(
                                scales, m, hidden_size, scale_ue8m0
                            )
                            if has_residual:
                                assert r_out.data_ptr() == res_work.data_ptr()
                            if m == 0:
                                assert y_q.shape == (0, hidden_size)
                                assert r_out.shape == (0, hidden_size)
                                if return_bf16:
                                    assert y_bf16 is not None and y_bf16.shape == (
                                        0,
                                        hidden_size,
                                    )
                                else:
                                    assert y_bf16 is None
                                continue

                            if world_size > 1:
                                ref_sum = x_local.float().clone()
                                dist.all_reduce(ref_sum, op=dist.ReduceOp.SUM)
                            else:
                                ref_sum = x_local.float().clone()

                            ref_norm_bf16, ref_res_bf16 = _ref_rms_norm_f32(
                                ref_sum,
                                res_init.float() if res_init is not None else None,
                                weight,
                                eps,
                                plus_one,
                            )
                            torch.testing.assert_close(
                                r_out, ref_res_bf16, rtol=2e-2, atol=2e-2
                            )
                            if return_bf16:
                                assert y_bf16 is not None
                                torch.testing.assert_close(
                                    y_bf16, ref_norm_bf16, rtol=3e-2, atol=3e-2
                                )
                            else:
                                assert y_bf16 is None
                            deq = _dequantize_fp8_1x128(y_q, scales, scale_ue8m0)
                            cos = torch.nn.functional.cosine_similarity(
                                deq.reshape(1, -1), ref_norm_bf16.float().reshape(1, -1)
                            ).item()
                            assert (
                                cos > 0.999
                            ), f"cm={cm} M={m} ue8m0={scale_ue8m0} cos={cos}"

    # Generic hidden sizes (including ngroups % 4 != 0 at H=256 for UE8M0 tail check)
    for h_gen in (256, 1024, 4096):
        for m in (1, 16, 65):
            for scale_ue8m0 in (False, True):
                torch.manual_seed(2200 + h_gen + m * 7 + rank)
                x = torch.randn((m, h_gen), device=device, dtype=torch.bfloat16) * 0.2
                w = (
                    torch.randn((h_gen,), device=device, dtype=torch.bfloat16) * 0.2
                    + 1.0
                )
                res = torch.randn((m, h_gen), device=device, dtype=torch.bfloat16) * 0.3
                res_in = res.clone()
                y_q, scales, y_bf16, r_out = (
                    lamport_mod.lamport_fused_ar_res_norm_quant(
                        x, res, w, eps, True, scale_ue8m0, False
                    )
                )
                torch.cuda.synchronize()
                _assert_tma_col_major_scale_layout(scales, m, h_gen, scale_ue8m0)
                if world_size > 1:
                    ref_sum = x.float().clone()
                    dist.all_reduce(ref_sum, op=dist.ReduceOp.SUM)
                else:
                    ref_sum = x.float().clone()
                ref_y, ref_r = _ref_rms_norm_f32(ref_sum, res_in.float(), w, eps, False)
                torch.testing.assert_close(r_out, ref_r, rtol=2e-2, atol=2e-2)
                assert y_bf16 is not None
                torch.testing.assert_close(y_bf16, ref_y, rtol=3e-2, atol=3e-2)
                deq = _dequantize_fp8_1x128(y_q, scales, scale_ue8m0)
                cos = torch.nn.functional.cosine_similarity(
                    deq.reshape(1, -1), ref_y.float().reshape(1, -1)
                ).item()
                assert cos > 0.999, f"H={h_gen} M={m} cos={cos}"
                if scale_ue8m0 and (h_gen // 128) % 4 != 0:
                    last_col = scales.contiguous()[:, -1].to(torch.int64)
                    ng = h_gen // 128
                    rem_b = ng % 4
                    assert torch.all((last_col >> (rem_b * 8)) == 0)

    # Adversarial -0.0 input check: rank sends raw 0x8000 BF16 (-0.0) and mixed data
    x_nz = torch.zeros((4, hidden_size), device=device, dtype=torch.bfloat16)
    x_nz_u16 = x_nz.view(torch.uint16)
    x_nz_u16.fill_(0x8000)  # all -0.0!
    x_nz[1, :16] = float(rank + 1)
    w_ones = torch.ones((hidden_size,), device=device, dtype=torch.bfloat16)
    y_q, scales, y_bf16, r_out = lamport_mod.lamport_fused_ar_res_norm_quant(
        x_nz, None, w_ones, eps, True, False, False
    )
    torch.cuda.synchronize()
    assert r_out[0].abs().max().item() == 0.0
    assert torch.all(r_out[1, :16].float() == float(world_size * (world_size + 1) // 2))

    # CUDAGraph 200x replay + variable capture/PDL check
    for use_pdl in (False, True):
        m_g = 16
        g_x = torch.empty((m_g, hidden_size), device=device, dtype=torch.bfloat16)
        g_res_in = torch.empty((m_g, hidden_size), device=device, dtype=torch.bfloat16)
        g_res_work = torch.empty(
            (m_g, hidden_size), device=device, dtype=torch.bfloat16
        )
        g_w = torch.full((hidden_size,), 1.0, device=device, dtype=torch.bfloat16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                g_res_work.copy_(g_res_in)
                for s_i in range(6):
                    lamport_mod.lamport_fused_ar_res_norm_quant(
                        g_x,
                        g_res_work,
                        g_w,
                        eps,
                        (s_i % 2 == 0),
                        (s_i % 3 == 0),
                        False,
                        cluster_mode=0,
                        use_pdl=use_pdl,
                    )
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        if world_size > 1:
            dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_res_work.copy_(g_res_in)
            for s_i in range(6):
                g_q, g_s, g_bf16, _ = lamport_mod.lamport_fused_ar_res_norm_quant(
                    g_x,
                    g_res_work,
                    g_w,
                    eps,
                    (s_i % 2 == 0),
                    (s_i % 3 == 0),
                    False,
                    cluster_mode=0,
                    use_pdl=use_pdl,
                )
        rank_sum = world_size * (world_size + 1) // 2
        for it in range(150):
            v = float((it % 7) - 3)
            g_x.fill_(v * (rank + 1))
            g_res_in.fill_(0.5)
            graph.replay()
            if it in (0, 2, 3, 4, 5, 75, 149):
                torch.cuda.synchronize()
                exp_r = torch.full_like(g_res_work, 0.5 + 6.0 * v * rank_sum)
                torch.testing.assert_close(g_res_work, exp_r, rtol=2e-2, atol=2e-2)
        del graph
        gc.collect()
        torch.cuda.synchronize()
        if world_size > 1:
            dist.barrier()


def _single_gpu_worker() -> None:
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    try:
        # 1) Non-SM90 gate check: must not init or compile JIT ext off SM90
        with mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            assert lamport_mod.lamport_fused_ar_norm_quant_enabled(device) is False
            assert (
                lamport_mod.init_lamport_fused_ar(None, device, 0, 1, force=False)
                is False
            )
            assert lamport_mod.lamport_fused_ar_is_ready() is False

        # 2) Forced single-GPU kernel + Qwen3NextDecoderLayer routing test
        ok = lamport_mod.init_lamport_fused_ar(
            None, device, 0, 1, max_tokens=128, hidden_dim=8192, force=True
        )
        assert ok and lamport_mod.lamport_fused_ar_is_ready()
        _run_common_matrix(0, 1, device, cluster_modes=(0, 1, 2, 3, 4, 5, 6, 7))

        from rtp_llm.models_py.model_desc.qwen3_next import Qwen3NextDecoderLayer
        from rtp_llm.models_py.modules.base.cuda.norm import RMSResNorm

        x = torch.randn((8, 5120), device=device, dtype=torch.bfloat16) * 0.2
        res = torch.randn((8, 5120), device=device, dtype=torch.bfloat16) * 0.2
        norm = RMSResNorm(
            torch.ones((5120,), device=device, dtype=torch.bfloat16), eps=1e-6
        )
        cons_fp32 = _DummyFp8Consumer(True, False, True)
        cons_ue8m0 = _DummyFp8Consumer(False, True, False)

        # With TP=4 simulated active TP size: disabled fusion or non-SM90 returns None,
        # active SM90 returns lamport plan up to _MAX_DECODE_ROWS.
        with mock.patch.object(lamport_mod, "_ACTIVE_TP_SIZE", 4):
            assert (
                Qwen3NextDecoderLayer._nvlink_quant_plan(
                    x, res, norm, cons_fp32, 4, False
                )
                is None
            )
            with mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)):
                assert (
                    Qwen3NextDecoderLayer._nvlink_quant_plan(
                        x, res, norm, cons_fp32, 4, True
                    )
                    is None
                )
            if torch.cuda.get_device_capability(device) == (9, 0):
                p_fp32 = Qwen3NextDecoderLayer._nvlink_quant_plan(
                    x, res, norm, cons_fp32, 4, True
                )
                assert p_fp32 == {
                    "mode": "lamport",
                    "scale_ue8m0": False,
                    "needs_bf16": True,
                    "residual_is_sharded": False,
                }
                p_ue8 = Qwen3NextDecoderLayer._nvlink_quant_plan(
                    x, res, norm, cons_ue8m0, 4, True
                )
                assert p_ue8 == {
                    "mode": "lamport",
                    "scale_ue8m0": True,
                    "needs_bf16": False,
                    "residual_is_sharded": False,
                }
                assert Qwen3NextDecoderLayer.can_defer_norm_allreduce(
                    x, res, norm, cons_fp32, 4, True
                )
                x_big = torch.empty(
                    (lamport_mod._MAX_DECODE_ROWS + 1, 5120),
                    device=device,
                    dtype=torch.bfloat16,
                )
                assert (
                    Qwen3NextDecoderLayer._nvlink_quant_plan(
                        x_big, None, norm, cons_fp32, 4, True
                    )
                    is None
                )
    finally:
        lamport_mod.destroy_lamport_fused_ar()
        assert not lamport_mod.lamport_fused_ar_is_ready()


def _tp_worker(rank: int, port: int, world_size: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=device)
    try:
        ok = lamport_mod.init_lamport_fused_ar(
            dist.group.WORLD, device, rank, world_size
        )
        assert ok, f"init_lamport_fused_ar failed rank={rank}"
        assert lamport_mod.lamport_fused_ar_is_ready()
        _run_common_matrix(
            rank, world_size, device, cluster_modes=(0, 1, 2, 3, 4, 5, 6, 7)
        )
    finally:
        torch.cuda.synchronize()
        lamport_mod.destroy_lamport_fused_ar()
        assert not lamport_mod.lamport_fused_ar_is_ready()
        dist.barrier()
        dist.destroy_process_group()


class LamportFusedArQuantTest(unittest.TestCase):
    def _run_mp(self, world_size: int) -> None:
        port_manager = PortManager()
        ports, locks = port_manager.get_consecutive_ports(1)
        procs: list[mp.Process] = []
        try:
            ctx = mp.get_context("spawn")
            procs = [
                ctx.Process(target=_tp_worker, args=(r, ports[0], world_size))
                for r in range(world_size)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=300)
            exitcodes = [p.exitcode for p in procs]
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)
            for lock in locks:
                lock.__exit__(None, None, None)
        self.assertEqual(exitcodes, [0] * world_size)

    def test_get_ext_uses_content_hashed_name(self):
        with (
            mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            mock.patch.object(
                lamport_mod, "_resolve_cuda13_compat_include_dir", return_value=None
            ),
        ):
            base_name, _, _ = lamport_mod._get_ext_name_and_flags()
            self.assertRegex(
                base_name, r"^rtp_lamport_fused_ar_quant_sm90_[0-9a-f]{12}$"
            )

            with mock.patch.object(
                lamport_mod, "_CUDA_SOURCE", lamport_mod._CUDA_SOURCE + "\n// tweak\n"
            ):
                cuda_changed_name, _, _ = lamport_mod._get_ext_name_and_flags()
            self.assertNotEqual(cuda_changed_name, base_name)

            with mock.patch.object(
                lamport_mod, "_CPP_SOURCE", lamport_mod._CPP_SOURCE + "\n// tweak\n"
            ):
                cpp_changed_name, _, _ = lamport_mod._get_ext_name_and_flags()
            self.assertNotEqual(cpp_changed_name, base_name)

            with mock.patch("torch.cuda.get_device_capability", return_value=(10, 0)):
                sm100_name, _, _ = lamport_mod._get_ext_name_and_flags()
            self.assertRegex(
                sm100_name, r"^rtp_lamport_fused_ar_quant_sm100_[0-9a-f]{12}$"
            )
            self.assertNotEqual(sm100_name, base_name)

        with tempfile.TemporaryDirectory() as compat_dir:
            with (
                mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)),
                mock.patch.object(
                    lamport_mod,
                    "_resolve_cuda13_compat_include_dir",
                    return_value=compat_dir,
                ),
            ):
                compat_name, _, _ = lamport_mod._get_ext_name_and_flags()
            self.assertNotEqual(compat_name, base_name)

    def test_get_ext_clears_stale_file_baton_lock_under_flock(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sentinel = object()
            observed: dict[str, object] = {}

            with (
                mock.patch.dict(os.environ, {"TORCH_EXTENSIONS_DIR": tmpdir}),
                mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)),
                mock.patch.object(
                    lamport_mod,
                    "_resolve_cuda13_compat_include_dir",
                    return_value=None,
                ),
                mock.patch.object(lamport_mod, "_EXT", None),
            ):
                expected_name, _, _ = lamport_mod._get_ext_name_and_flags()
                expected_build_dir = os.path.join(tmpdir, expected_name)
                os.makedirs(expected_build_dir, exist_ok=True)
                stale_lock = os.path.join(expected_build_dir, "lock")
                with open(stale_lock, "w", encoding="utf-8") as fh:
                    fh.write("stale")

                flock_path = os.path.join(tmpdir, f"{expected_name}.flock")

                def _fake_load_inline(*args, **kwargs):
                    observed["name"] = kwargs.get("name")
                    observed["build_directory"] = kwargs.get("build_directory")
                    observed["stale_lock_exists"] = os.path.exists(stale_lock)
                    observed["flock_exists"] = os.path.exists(flock_path)
                    with open(flock_path, "a+") as probe_fh:
                        try:
                            fcntl.flock(
                                probe_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                            )
                            observed["flock_held"] = False
                            fcntl.flock(probe_fh.fileno(), fcntl.LOCK_UN)
                        except BlockingIOError:
                            observed["flock_held"] = True
                    return sentinel

                with mock.patch(
                    "torch.utils.cpp_extension.load_inline",
                    side_effect=_fake_load_inline,
                ) as mock_load:
                    ext = lamport_mod._get_ext()
                    self.assertIs(ext, sentinel)
                    self.assertIs(lamport_mod._EXT, sentinel)
                    mock_load.assert_called_once()

                self.assertEqual(observed["name"], expected_name)
                self.assertEqual(observed["build_directory"], expected_build_dir)
                self.assertFalse(observed["stale_lock_exists"])
                self.assertTrue(observed["flock_exists"])
                self.assertTrue(observed["flock_held"])
                with open(flock_path, "a+") as probe_fh:
                    fcntl.flock(probe_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(probe_fh.fileno(), fcntl.LOCK_UN)

    def test_single_gpu_logic_and_routing(self):
        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA GPU")
        ctx = mp.get_context("spawn")
        proc = ctx.Process(target=_single_gpu_worker)
        proc.start()
        proc.join(timeout=300)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        self.assertEqual(proc.exitcode, 0)

    def test_tp4_lamport_fused_ar_quant(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
            self.skipTest("requires four CUDA GPUs")
        self._run_mp(world_size=4)


if __name__ == "__main__":
    unittest.main()
