# SPDX-License-Identifier: Apache-2.0
"""SM120 Qwen4 NVFP4 decode runners with model-local CUTLASS tactics."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch


def prepare_verify_runner(executor, *, draft=False):
    import flashinfer

    # FlashInfer assigns numeric tactic IDs within a particular native build.
    if (
        flashinfer.__version__ != "0.6.9+8c4f4dcf"
        or torch.version.cuda != "13.0"
        or executor.tp_size != 1
        or executor.ep_size != 2
        or executor.w1.shape != (256, 1280, 160)
        or executor.w2.shape != (256, 2560, 40)
        or executor.w1.dtype != torch.int64
        or executor.w2.dtype != torch.int64
        or torch.cuda.get_device_name(executor.w1.device)
        != "NVIDIA RTX PRO 5000 72GB Blackwell"
    ):
        return None
    library = os.getenv("RTP_QWEN4_SM120_NVFP4_LIBRARY")
    if draft and not library:
        return None
    return _runner_for_device(executor.w1.device, library)


@lru_cache(maxsize=None)
def _load_sm120_module(library):
    import tvm_ffi

    path = Path(library).resolve(strict=True)
    # v0.7.3 from 775207de, compiled for SM120f. The per-call ABI and tactic
    # numbering belong to this module; keep it separate from the installed one.
    expected = os.environ.get(
        "RTP_QWEN4_SM120_NVFP4_SHA256",
        "e7f411c8710c11a3c5cafb411deacc289b4efbe3b3bb22ee5ddc091ac97f18db",
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unrecognized FlashInfer SM120 decode library SHA256")
    return tvm_ffi.load_module(str(path))


@lru_cache(maxsize=None)
def _runner_for_device(device, library):
    from flashinfer import ActivationType
    from flashinfer.autotuner import AutoTuner
    from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module

    with torch.cuda.device(device):
        if library:
            module = _load_sm120_module(library)
            runner = module.init(
                torch.bfloat16,
                torch.int64,
                torch.bfloat16,
                False,
                False,
                False,
                False,
                False,
                False,
            )
            counts = (16, 16)
            supported_rows = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
        else:
            module = gen_cutlass_fused_moe_sm120_module().build_and_load()
            runner = module.init(
                torch.bfloat16, torch.int64, torch.bfloat16, False, False, False, False
            )
            counts = (12, 24)
            supported_rows = (8, 16, 32, 64)
        if (runner.get_gemm1_tactic_count(), runner.get_gemm2_tactic_count()) != counts:
            return None

    tuner = AutoTuner.get()

    def run(executor, payload):
        x = payload.expert_x
        ids, weights = payload.expert_topk_ids, payload.expert_topk_weights
        # Honor the installed public operator's explicit and in-memory tuning.
        if (
            tuner.is_tuning_mode
            or tuner.profiling_cache
            or tuner._file_configs
            or os.getenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE") == "1"
            or x.shape[0] not in supported_rows
            or x.dtype != torch.bfloat16
            or payload.expert_x_origin_dtype not in (None, torch.bfloat16)
            or ids.shape != (x.shape[0], 10)
            or ids.dtype != torch.int32
            or weights.dtype != torch.float32
            or not (
                x.is_contiguous() and ids.is_contiguous() and weights.is_contiguous()
            )
        ):
            return None
        output = torch.empty_like(x)
        if library:
            # 0.7.3 uses separate activation parameters, workspace, and NVFP4
            # recipe arguments. Recipe 0 preserves the ordinary NVFP4 scales.
            runner.run_moe(
                output,
                x,
                ids,
                weights,
                executor.w1,
                None,
                executor.w2,
                None,
                executor.quant_scales,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                True,
                1,
                0,
                2,
                executor.ep_rank,
                1,
                0,
                False,
                False,
                [13, 29],
                True,
                ActivationType.Swiglu,
                None,
                0,
            )
            return output
        # Use the same argument and scale order as flashinfer/fused_moe/core.py
        # at 8c4f4dcf. Keep GEMM1's fallback and select GEMM2 per row bucket.
        runner.run_moe(
            output,
            x,
            ids,
            weights,
            executor.w1,
            None,
            executor.w2,
            None,
            executor.quant_scales,
            None,
            None,
            None,
            None,
            True,
            1,
            0,
            2,
            executor.ep_rank,
            1,
            0,
            False,
            False,
            [-1, 14 if x.shape[0] == 8 else 13],
            True,
            ActivationType.Swiglu,
        )
        return output

    return run
