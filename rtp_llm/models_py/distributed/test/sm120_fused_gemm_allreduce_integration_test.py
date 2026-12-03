"""Exercise RTP's SM120 FP8 projection and collective lifecycle on TP2/4/8."""

import os
import socket
import time
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _unit_scales(rows, k, device):
    # Four UE8M0 exponents per int32, column-major with four-row alignment.
    aligned_rows = (rows + 3) // 4 * 4
    return torch.full(
        ((k + 511) // 512, aligned_rows), 0x7F7F7F7F, device=device, dtype=torch.int32
    ).T[:rows]


class _UnitWeightLinear(torch.nn.Module):
    """Quantized projection fixture for hosts without DeepGEMM."""

    scale_ue8m0 = True
    bias = None

    def __init__(self, n, k, device):
        super().__init__()
        self.weight = torch.ones((n, k), device=device, dtype=torch.float8_e4m3fn)
        self.weight_scales = _unit_scales(n, k, device)

    def forward(self, input_fp8, *, input_scales, out=None):
        m, k = input_fp8.shape
        exponents = input_scales.contiguous().view(torch.uint8)[:, : k // 128]
        blocks = torch.ldexp(
            input_fp8.float().view(m, -1, 128), exponents.int().unsqueeze(-1) - 127
        )
        values = blocks.sum((1, 2))[:, None].expand(m, self.weight.shape[0])
        return values.to(torch.bfloat16) if out is None else out.copy_(values)


def _assert_constant(output, value):
    torch.testing.assert_close(output, torch.full_like(output, value), rtol=0, atol=0)


def _out_of_place_sum(tensor, group):
    from rtp_llm.models_py.distributed.collective_torch import _get_group

    result = tensor.clone()
    dist.all_reduce(result, group=_get_group(group))
    return result


def _spy(obj, method):
    return patch.object(obj, method, wraps=getattr(obj, method))


def _check_quantized_dispatch(comm, group):
    from rtp_llm.models_py.distributed.sm120_fused_gemm_allreduce import (
        fused_fp8_linear_all_reduce,
    )

    rank, tp, device = comm.rank, comm.world_size, comm.device
    k, n = 6144 // tp, 2560
    linear = _UnitWeightLinear(n, k, device)
    rank_sum = tp * (tp + 1) // 2
    for m in (16, 2048):
        a = torch.full((m, k), rank + 1, device=device, dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        scales = _unit_scales(m, k, device)
        out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
        assert (
            fused_fp8_linear_all_reduce(linear, a, scales, group=group, out=out) is out
        )
        _assert_constant(out, k * rank_sum)
        torch.cuda.synchronize(device)
        dist.barrier(group=comm.group)

        graph = torch.cuda.CUDAGraph()
        with _spy(comm, "fused_gemm_allreduce") as fused:
            with torch.cuda.graph(graph):
                captured_out = fused_fp8_linear_all_reduce(
                    linear, a, scales, group=group, out=out
                )
        fused.assert_called_once()
        assert captured_out is out
        torch.cuda.synchronize(device)
        dist.barrier(group=comm.group)

        # Replay must read the new input AND scales and write the original caller buffer.
        a.copy_(torch.full_like(a, 4 * (rank + 1), dtype=torch.bfloat16))
        scales.fill_(0x7E7E7E7E)  # 0.5
        out.fill_(-1)
        graph.replay()
        _assert_constant(out, 2 * k * rank_sum)

    # A rank-0-only hook changes rank 0's contribution. Every rank must enter
    # the fallback collective and copy its out-of-place reduction into caller out.
    a = torch.full((16, k), rank + 1, device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    out = torch.full((16, n), -1.0, device=device, dtype=torch.bfloat16)
    zero = Mock(side_effect=lambda module, args, local: torch.zeros_like(local))
    reduce = Mock(wraps=_out_of_place_sum)
    with linear.register_forward_hook(zero) if rank == 0 else nullcontext():
        result = fused_fp8_linear_all_reduce(
            linear,
            a,
            _unit_scales(16, k, device),
            group=group,
            out=out,
            fallback_all_reduce=reduce,
        )
    reduce.assert_called_once()
    assert zero.call_count == int(rank == 0) and result is out
    _assert_constant(out, k * (rank_sum - 1))


def _assert_reduced(actual, local_reference):
    dist.all_reduce(local_reference)
    reference = local_reference.float()
    nrmse = (actual.float() - reference).norm() / reference.norm().clamp_min(1e-6)
    assert nrmse.item() <= 5e-3, f"relative RMS error {nrmse.item():.4e}"
    rank_zero = actual.clone()
    dist.broadcast(rank_zero, src=0)
    assert torch.equal(actual, rank_zero), "TP ranks returned different outputs"


def _check_wrapped_fallback(linear, x, group, rank, size):
    backend = linear._deepgemm_linear
    out = torch.full(
        (x.shape[0], linear.N), -1.0, device=x.device, dtype=torch.bfloat16
    )
    value = x.shape[1] * size
    observe = Mock(return_value=None)
    reduce = Mock(wraps=_out_of_place_sum)
    with backend.register_forward_hook(observe) if rank == 0 else nullcontext():
        result = linear.forward_all_reduce(
            x, group=group, out=out, fallback_all_reduce=reduce
        )
    assert observe.call_count == int(rank == 0) and result is out
    reduce.assert_called_once()
    _assert_constant(out, value)

    for module in (backend, linear):
        zero = Mock(side_effect=lambda module, args, local: torch.zeros_like(local))
        with module.register_forward_hook(zero):
            result = linear.forward_all_reduce(
                x, group=group, fallback_all_reduce=_out_of_place_sum
            )
        zero.assert_called_once()
        _assert_constant(result, 0)

    with _spy(backend, "forward") as overridden:
        result = linear.forward_all_reduce(
            x, group=group, fallback_all_reduce=_out_of_place_sum
        )
    overridden.assert_called_once()
    _assert_constant(result, value)


def _check_real_projections(comm, group):
    from rtp_llm.utils.module_util import has_module

    if not has_module("deep_gemm"):
        return
    from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
    from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
        CudaFp8GEMMLinear,
    )
    from rtp_llm.models_py.modules.qwen4_exp import gdn_prefill_norm as gdn
    from rtp_llm.models_py.triton_kernels.common.layernorm_gated import RmsNormGated

    device, k = comm.device, 6144 // comm.world_size
    generator = torch.Generator(device=device).manual_seed(1234 + comm.rank * 97)

    def rand(rows, cols):
        return torch.randn(
            (rows, cols), generator=generator, device=device, dtype=torch.bfloat16
        )

    def projection(weight):
        return CudaFp8GEMMLinear(
            weight=weight,
            weight_scales=_unit_scales(weight.shape[0], k, device),
            quant_config=Fp8BlockWiseQuantConfig(is_quanted=True),
        )

    linear = projection(rand(2560, k).to(torch.float8_e4m3fn))
    for m in (16, 2048):
        x = rand(m, k)
        with _spy(comm, "fused_gemm_allreduce") as fused:
            actual = linear.forward_all_reduce(x, group=group)
        assert fused.call_count == int(not linear._should_use_flashinfer(x))
        _assert_reduced(actual, linear(x))

    weight = torch.ones(128, device=device, dtype=torch.bfloat16)
    native_norm = RmsNormGated(weight, group_size=128, activation="sigmoid")
    norm = gdn.Qwen4PrefillGatedNorm(native_norm, role="PDFUSION")
    for m in (16, 3072):
        x, gate = rand(m, k), rand(m, k)
        eligible_shape = m >= 2048 and k in (1536, 3072)
        nq = _spy(gdn, "norm_quant") if gdn.norm_quant is not None else nullcontext()
        with nq as norm_quant, _spy(comm, "fused_gemm_allreduce") as fused:
            actual = norm.forward_project_all_reduce(x, gate, linear, group=group)
        if norm_quant is not None:
            assert norm_quant.call_count == int(eligible_shape)
        if norm_quant is not None or not eligible_shape:
            fused.assert_called_once()
        _assert_reduced(actual, norm.forward_project(x, gate, linear))

    constant = projection(
        torch.ones((128, k), dtype=torch.float8_e4m3fn, device=device)
    )
    x = torch.ones((16, k), device=device, dtype=torch.bfloat16)
    _check_wrapped_fallback(constant, x, group, comm.rank, comm.world_size)


def _check_startup_failures(comm, adapter):
    from rtp_kernel.gemm_ar import sm120_fp8

    group, device, rank = comm.group, comm.device, comm.rank
    adapter.destroy_sm120_fused_gemm_allreduce()
    assert adapter.get_sm120_fused_gemm_allreduce() is None

    def expect_decline(enabled):
        dist.barrier(group=group)
        start = time.monotonic()
        result = adapter.init_sm120_fused_gemm_allreduce(group, device, enabled=enabled)
        elapsed = time.monotonic() - start
        assert result is None and adapter.get_sm120_fused_gemm_allreduce() is None
        assert (
            elapsed < 2.0
        ), f"rank {rank} spent {elapsed:.2f}s declining initialization"

    expect_decline(enabled=(rank == 0))
    failure = patch.object(
        sm120_fp8, "load_sm120_fp8_ops", side_effect=RuntimeError("rank 0 load failure")
    )
    with failure if rank == 0 else nullcontext() as loader:
        expect_decline(enabled=True)
        if rank == 0:
            loader.assert_called_once()

    # Leave a live workspace for the normal distributed-environment teardown.
    restored = adapter.init_sm120_fused_gemm_allreduce(group, device, enabled=True)
    assert restored is not None and adapter.get_sm120_fused_gemm_allreduce() is restored


def _worker(rank, world_size, port):
    os.environ["QWEN_SM120_FUSED_GEMM_AR"] = "1"

    from rtp_kernel.gemm_ar.sm120_fp8 import Sm120Fp8GemmAllReduceWorkspace

    from rtp_llm.config.collective_config import CollectiveConfig
    from rtp_llm.config.server_config_setup import set_parallelism_config
    from rtp_llm.models_py.distributed import collective_torch as collective
    from rtp_llm.models_py.distributed import sm120_fused_gemm_allreduce as adapter
    from rtp_llm.models_py.distributed.rank_layout import Group
    from rtp_llm.ops import ParallelismConfig

    torch.cuda.set_device(rank)
    pc = ParallelismConfig()
    pc.tp_size = pc.ep_size = pc.world_size = pc.local_world_size = world_size
    pc.world_rank = pc.local_rank = rank
    set_parallelism_config(pc)
    collective.init_distributed_environment(
        pc,
        SimpleNamespace(nccl_ip="127.0.0.1"),
        port,
        collective_config=CollectiveConfig("nccl", False),
    )
    try:
        comm = adapter.get_sm120_fused_gemm_allreduce()
        assert comm is not None and (comm.rank, comm.world_size) == (rank, world_size)
        assert len(comm.canon_ranks) == world_size
        if world_size == 8:
            assert len(comm.socket_peers) == 4 and comm.twin_rank in set(range(8)) - {
                rank
            }
        _check_quantized_dispatch(comm, Group.TP)
        _check_real_projections(comm, Group.TP)
        _check_startup_failures(comm, adapter)
    finally:
        workspace = Sm120Fp8GemmAllReduceWorkspace
        with patch.object(
            workspace, "destroy", autospec=True, side_effect=workspace.destroy
        ) as release:
            collective.destroy_distributed_environment()
    release.assert_called_once()
    assert adapter.get_sm120_fused_gemm_allreduce() is None


def _assert_rtp_kernel_available(world_size):
    try:
        from rtp_kernel.gemm_ar import sm120_fp8
    except ImportError as exc:
        raise AssertionError(
            "SM120 requires the CUDA13 rtp-kernel wheel with gemm_ar.sm120_fp8"
        ) from exc
    supported = tuple(getattr(sm120_fp8, "SUPPORTED_WORLD_SIZES", (2,)))
    assert (
        world_size in supported
    ), f"rtp-kernel supports {supported}, missing TP{world_size}"


class Sm120FusedGemmAllReduceIntegrationTest(unittest.TestCase):
    def _run_tp(self, size):
        if torch.version.hip is not None or not torch.cuda.is_available():
            self.skipTest("requires NVIDIA CUDA")
        if torch.cuda.device_count() < size:
            self.skipTest(f"requires {size} NVIDIA GPUs")
        for i in range(size):
            props = torch.cuda.get_device_properties(i)
            if (props.major, props.minor, props.multi_processor_count) != (12, 0, 110):
                self.skipTest(f"cuda:{i} must be SM120 with 110 SMs")
            for j in range(size):
                if i != j and not torch.cuda.can_device_access_peer(i, j):
                    self.skipTest(f"P2P unavailable between cuda:{i} and cuda:{j}")
        _assert_rtp_kernel_available(size)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        mp.spawn(_worker, args=(size, port), nprocs=size)

    def test_tp2_collective_wiring_and_graph_replay(self):
        self._run_tp(2)

    def test_tp4_collective_wiring_and_graph_replay(self):
        self._run_tp(4)

    def test_tp8_collective_wiring_and_graph_replay(self):
        self._run_tp(8)


if __name__ == "__main__":
    unittest.main()
