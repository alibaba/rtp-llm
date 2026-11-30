"""PPU provider entry for the V4.1 backend contract.

The shared compute ops (L1) and the model/weight wiring (L2, this batch) are
integrated: ``get_backend()`` returns the complete ``V41Backend`` —
``name="ppu"``, ``strategy=PPU_STRATEGY``, bound ops, ``model_cls =
DeepSeekV41PPUModel`` and ``weight_cls = DeepSeekV41PPUWeight`` — and
``check_capabilities`` probes the accelerator kernel surface exactly as the
preflight does.

``get_backend`` refuses to register the provider when the PPU runtime surface
is incomplete (the model wiring dispatches on
``rtp_llm.device.device_type.is_ppu``, so a partial/simulated device module
means the provider is not integrated on that host) or when the model/weight
modules cannot import; both failures raise ``RuntimeError`` with
"not integrated" in the message instead of registering a half-integrated
backend. No NVIDIA or CPU fallback; PPU890 MegaMoE is an explicit option.

This module stays import-light: importing it never imports torch, the ops
package, or an accelerator library, so the device-dispatch contract tests
run it on a CPU host.
"""

from __future__ import annotations

import importlib
import inspect
import os

from rtp_llm.models_py.modules.dsv41.ppu.moe_precision import (
    gc_moe_mode,
    megamoe_module_name,
    moe_backend,
    moe_kernel_name,
    moe_precision,
)

PROVIDER_NAME = "ppu"


COMMON_KERNEL_SYMBOLS = (
    ("deep_ep", ("Buffer",)),
    ("flash_mla", ("flash_mla_sparse_fwd",)),
    # Wheel package is fast-hadamard-transform (import name and symbol per
    # tools/v41/preflight.py and the 2026-11-03 8-rank hw probe).
    ("fast_hadamard_transform", ("hadamard_transform",)),
)


def kernel_symbols(env=None):
    precision = moe_precision(env)
    backend = moe_backend(env)
    functions = (moe_kernel_name(precision, backend),)
    if backend == "megamoe":
        functions += (
            "get_symm_buffer_for_mega_moe",
            "transform_weights_for_mega_moe",
            "mega_moe_pre_dispatch",
        )
    elif precision == "w4a8":
        functions += ("preprocess_weights_and_scales",)
    provider = megamoe_module_name(env) if backend == "megamoe" else "deep_gemm"
    return ((provider, functions),) + COMMON_KERNEL_SYMBOLS


# Compatibility for callers inspecting the default kernel surface. Runtime
# probes use kernel_symbols() so an explicit W4A4 environment is honored.
KERNEL_SYMBOLS = kernel_symbols()


def check_moe_preprocess(module, env=None):
    if moe_precision(env) == "w4a8" and not hasattr(
        getattr(module, "PreprocessMode", None), "W4A8_MXFP4_MMA"
    ):
        raise RuntimeError("deep_gemm.PreprocessMode.W4A8_MXFP4_MMA is missing")


def check_capabilities(runtime) -> None:
    """Raise unless the PPU device and the required kernel symbols exist.

    Import probes only: no process groups, no allocations. The rank-local
    collective probes run in the model initializer once A1 creates groups.
    """
    from rtp_llm.device.device_type import is_ppu

    if not is_ppu():
        raise RuntimeError(
            "V4.1 PPU backend requires a PPU device; this host is not one"
        )
    if runtime is not None:
        from rtp_llm.config.v41_runtime import PPU_STRATEGY

        strategy = getattr(runtime, "strategy", None)
        if strategy is not None and strategy != PPU_STRATEGY:
            raise ValueError(
                f"unapproved V4.1 PPU strategy {strategy!r}; expected {PPU_STRATEGY}"
            )
    missing: list[str] = []
    required = kernel_symbols()
    role = getattr(runtime, "role", None)
    if role in ("DECODE", "PDFUSION") and gc_moe_mode() != "off":
        gc_symbols = (("gc_moe", (
            "get_symm_buffer_for_gc_moe_ppu",
            "transform_weights_for_gc_moe_ppu",
            "ppu_fp4_fp4_gc_moe",
        )), ("deep_gemm", ("fp8_gemm_nt",)))
        if role == "DECODE":
            required = COMMON_KERNEL_SYMBOLS
        required += gc_symbols
    for module_name, symbols in required:
        try:
            module = importlib.import_module(module_name)
        except Exception as error:  # noqa: BLE001 - report any import failure
            missing.append(f"{module_name} (import failed: {error})")
            continue
        for symbol in symbols:
            if not callable(getattr(module, symbol, None)):
                missing.append(f"{module_name}.{symbol}")
        if module_name == "gc_moe" and getattr(runtime, "cuda_graph", False):
            allocate = getattr(module, "get_symm_buffer_for_gc_moe_ppu", None)
            if callable(allocate):
                try:
                    # Newer wheels forward workspace keywords through **kwargs.
                    inspect.signature(allocate).bind_partial(graph_safe=True)
                except (TypeError, ValueError):
                    missing.append("a PPU GC MoE wheel with graph_safe workspace support")
        if module_name == "deep_gemm":
            try:
                check_moe_preprocess(module)
            except RuntimeError as error:
                missing.append(str(error))
    if missing:
        raise RuntimeError("V4.1 PPU kernels missing: " + ", ".join(missing))


def get_ops(**kwargs):
    """Construct the integrated L1 shared-compute ops (see PPUOps)."""
    from rtp_llm.models_py.modules.dsv41.ppu.ops import PPUOps

    return PPUOps(**kwargs)


def _not_integrated(reason: str) -> RuntimeError:
    return RuntimeError(
        f"V4.1 ppu backend is not integrated on this host: {reason}. "
        "The L1 shared compute ops remain available via "
        "rtp_llm.models_py.modules.dsv41.ppu.backend.get_ops. "
        "No NVIDIA or CPU fallback."
    )


def _native_graph_smoke_selected(env=None):
    """Exact isolated fixture opt-in; no change to normal provider selection."""
    env = os.environ if env is None else env
    selector = "RTP_V41_N4_NATIVE_GRAPH_SMOKE"
    if selector not in env:
        return False
    expected = {
        selector: "1", "RTP_V41_BACKEND": "ppu",
        "MODEL_TYPE": "deepseek_v41", "ROLE_TYPE": "DECODE",
        "RTP_V41_PPU_MOE_BACKEND": "megamoe", "RTP_V41_PPU_MOE_PRECISION": "w4a4",
    }
    if any(env.get(key) != value for key, value in expected.items()):
        raise ValueError("N4 native Graph smoke requires explicit PPU/deepseek_v41/DECODE/MegaMoE/W4A4 selection")
    return True


def _native_optimized_smoke_selected(env=None):
    """N5 fixture uses the same explicit canonical-provider seam as N4."""
    env = os.environ if env is None else env
    selector = "RTP_V41_N5_NATIVE_OPTIMIZED_SMOKE"
    if selector not in env:
        return False
    expected = {
        selector: "1", "RTP_V41_BACKEND": "ppu",
        "MODEL_TYPE": "deepseek_v41", "ROLE_TYPE": "DECODE",
        "RTP_V41_PPU_MOE_BACKEND": "megamoe", "RTP_V41_PPU_MOE_PRECISION": "w4a4",
    }
    if any(env.get(key) != value for key, value in expected.items()):
        raise ValueError("N5 native smoke requires explicit PPU/deepseek_v41/DECODE/MegaMoE/W4A4 selection")
    if "RTP_V41_N4_NATIVE_GRAPH_SMOKE" in env:
        raise ValueError("N4 and N5 isolated native fixture selectors are exclusive")
    return True


def get_backend():
    """Return the complete V41Backend for the PPU provider.

    Fails loudly (never registers a partial backend) when the device runtime
    surface is incomplete or the model/weight wiring cannot import.
    """
    try:
        from rtp_llm.device.device_type import is_ppu  # noqa: F401
    except Exception as error:  # noqa: BLE001 - report any import failure
        raise _not_integrated(
            f"the device dispatch surface is incomplete (is_ppu unavailable: "
            f"{error})"
        ) from error
    from rtp_llm.config.v41_runtime import PPU_STRATEGY
    from rtp_llm.models_py.modules.dsv41.backend import V41Backend

    native_graph_smoke = _native_graph_smoke_selected()
    native_optimized_smoke = _native_optimized_smoke_selected()
    verify_moe_smoke = os.environ.get("RTP_V41_TEST_VERIFY_MOE_OVERLAP")
    if verify_moe_smoke is not None:
        expected = {
            "RTP_V41_TEST_VERIFY_MOE_OVERLAP": "1", "RTP_V41_BACKEND": "ppu",
            "MODEL_TYPE": "deepseek_v41", "ROLE_TYPE": "DECODE",
            "RTP_V41_PPU_MOE_BACKEND": "megamoe", "RTP_V41_PPU_MOE_PRECISION": "w4a4",
        }
        if native_graph_smoke or native_optimized_smoke or any(
            os.environ.get(key) != value for key, value in expected.items()
        ):
            raise ValueError("Verify MoE fixture requires isolated PPU/DECODE/MegaMoE/W4A4 selection")
    try:
        from rtp_llm.models_py.modules.dsv41.ppu.model import DeepSeekV41PPUModel
        from rtp_llm.models_py.modules.dsv41.ppu.model_weights import DeepSeekV41PPUWeight

        model_cls = DeepSeekV41PPUModel
        if verify_moe_smoke is not None:
            if not is_ppu():
                raise ValueError("Verify MoE fixture requires an actual PPU device")
            from rtp_llm.models_py.modules.dsv41.ppu.test.verify_moe_overlap_role import native_smoke_model_class

            model_cls = native_smoke_model_class()
        elif native_graph_smoke:
            if not is_ppu():
                raise ValueError("native Graph smoke requires an actual PPU device")
            from rtp_llm.models_py.modules.dsv41.ppu.test.graph_fidelity_role import native_smoke_model_class

            model_cls = native_smoke_model_class()
        elif native_optimized_smoke:
            if not is_ppu():
                raise ValueError("native optimized smoke requires an actual PPU device")
            from rtp_llm.models_py.modules.dsv41.ppu.test.optimized_smoke_role import native_smoke_model_class

            model_cls = native_smoke_model_class()
    except Exception as error:  # noqa: BLE001 - report any import failure
        raise _not_integrated(
            f"shared model/weight wiring import failed ({error})"
        ) from error
    if not DeepSeekV41PPUWeight.framework_base_available():
        raise _not_integrated("framework weight descriptor base is unavailable")
    return V41Backend(
        name=PROVIDER_NAME,
        strategy=PPU_STRATEGY,
        # Representative ops instance for contract validation; the model
        # constructor builds the rank-configured PPUOps (real EP/ENP groups).
        ops=get_ops(ep_size=8),
        model_cls=model_cls,
        weight_cls=DeepSeekV41PPUWeight,
        check_capabilities=check_capabilities,
    )
