"""DeepGEMM fused BF16 MoE gate (``bf16_mega_gate``) wrapper and graph helpers.

Replaces BF16 GEMM + sqrtsoftplus + bias + top-K + normalization with
``deep_gemm.bf16_mega_gate`` on SM100. Unsupported cases return ``False`` /
``None`` so callers fall back to Triton/eager routing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import torch

from rtp_llm.config.cuda_graph import register_pre_capture_hook

_SUPPORTED_SCORE_FUNCS = ("sqrtsoftplus",)
_BIAS_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)
_MAX_NUM_TOKENS, _MAX_EXPERTS, _MAX_TOPK = 1 << 20, 512, 32
_HIDDEN_MULTIPLE, _EXPERT_MULTIPLE, _ALL_TRUE_MASK_MIN_CAP = 256, 4, 2048

# (device_index, cuda_stream_ptr) pairs that ran T > 0 outside graph capture.
_WARMED_STREAMS: set[tuple[int, int]] = set()
_LAST_SPEC_BY_DEVICE: dict[int, "MegaGateSpec"] = {}
_WARMED_JIT_KEYS: set[tuple[Any, ...]] = set()
_ALL_TRUE_MASK_CACHE: dict[int, torch.Tensor] = {}
_CUBLAS_INITIALIZED_DEVICES: set[int] = set()


def _is_tensor(value: Any) -> bool:
    return type(value) in _TENSOR_TYPES


@dataclass(frozen=True)
class MegaGateSpec:
    hidden: int
    num_experts: int
    topk: int
    scoring_func: str
    has_bias: bool
    is_hash: bool
    has_bias_vl: bool


def _load_mega_gate(need_config: bool = False):
    try:
        from deep_gemm import bf16_mega_gate as fn
    except Exception:
        return (None, None) if need_config else None
    fn = fn if callable(fn) else None
    if not need_config:
        return fn
    try:
        from deep_gemm import get_bf16_mega_gate_config as cfg
    except Exception:
        return fn, None
    return fn, cfg if callable(cfg) else None


def is_bf16_mega_gate_available() -> bool:
    return _load_mega_gate() is not None


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    try:
        return int(torch.cuda.current_device())
    except Exception:
        return 0


def _is_sm100_device(dev: torch.device) -> bool:
    if type(dev) is not torch.device or dev.type != "cuda":
        return False
    try:
        cap = torch.cuda.get_device_capability(_device_index(dev))
        return torch.cuda.is_available() and int(cap[0]) == 10
    except Exception:
        return False


def _stream_key(dev: torch.device) -> tuple[int, int]:
    idx = _device_index(dev)
    return (idx, int(torch.cuda.current_stream(idx).cuda_stream))


def _ensure_cublas_initialized(dev: torch.device) -> None:
    """Warm ATen's per-device cuBLAS handle once outside CUDA graph capture."""
    if type(dev) is not torch.device or dev.type != "cuda":
        return
    if torch.cuda.is_current_stream_capturing() or not torch.cuda.is_available():
        return
    idx = _device_index(dev)
    if idx in _CUBLAS_INITIALIZED_DEVICES:
        return
    a = torch.zeros((1, 16), dtype=torch.bfloat16, device=dev)
    b = torch.zeros((16, 16), dtype=torch.bfloat16, device=dev)
    torch.nn.functional.linear(a, b)
    _CUBLAS_INITIALIZED_DEVICES.add(idx)


def _as_fp32_contiguous(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if t is None or (t.dtype == torch.float32 and t.is_contiguous()):
        return t
    return t.to(dtype=torch.float32).contiguous()


def _get_all_true_mask(dev: torch.device, tokens: int) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return torch.ones((tokens,), dtype=torch.bool, device=dev)
    idx = _device_index(dev)
    cached = _ALL_TRUE_MASK_CACHE[idx] if idx in _ALL_TRUE_MASK_CACHE else None
    if cached is not None and cached.device == dev and cached.numel() >= tokens:
        return cached[:tokens]
    cap = max(tokens, _ALL_TRUE_MASK_MIN_CAP)
    cached = torch.ones((cap,), dtype=torch.bool, device=dev)
    _ALL_TRUE_MASK_CACHE[idx] = cached
    return cached[:tokens]


def _is_valid_1d_bias(t: Any, dev: torch.device, num_experts: int) -> bool:
    if not _is_tensor(t) or t.device != dev or t.dim() != 1:
        return False
    return int(t.shape[0]) == num_experts and t.dtype in _BIAS_DTYPES


def _ced_row_projection_of(gate: Any) -> Any:
    try:
        return gate._get_ced_row_projection()
    except AttributeError:
        try:
            return gate._ced_row_projection
        except AttributeError:
            return None


def _spec_from_gate(
    gate: Any, *, allow_fp32_weight: bool = False
) -> Optional[MegaGateSpec]:
    """Extract a canonical ``MegaGateSpec`` from a Gate module if eligible."""
    w, sf = gate.weight, gate.score_func
    valid_dtypes = (
        (torch.bfloat16, torch.float32) if allow_fp32_weight else (torch.bfloat16,)
    )
    if not _is_tensor(w) or w.dim() != 2 or w.dtype not in valid_dtypes:
        return None
    if sf not in _SUPPORTED_SCORE_FUNCS or _ced_row_projection_of(gate) is not None:
        return None
    ne, h, k = int(w.shape[0]), int(w.shape[1]), int(gate.topk or 0)
    if h <= 0 or h % _HIDDEN_MULTIPLE or not 0 < ne <= _MAX_EXPERTS:
        return None
    if ne % _EXPERT_MULTIPLE or not 0 < k <= min(ne, _MAX_TOPK):
        return None
    is_hash, has_bias = bool(gate.hash), gate.bias is not None
    has_vl = gate.bias_vl is not None and (is_hash or has_bias)
    return MegaGateSpec(h, ne, k, str(sf), has_bias, is_hash, has_vl)


def can_use_bf16_mega_gate(
    gate: Any, x: torch.Tensor, input_ids: Optional[torch.Tensor] = None
) -> bool:
    """Return whether ``gate(x, input_ids)`` can execute via ``bf16_mega_gate``."""
    if bool(gate._fp32_gemm) or not bool(gate._fused_gate):
        return False
    spec = _spec_from_gate(gate)
    if (
        spec is None
        or not _is_tensor(x)
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or not x.is_contiguous()
        or not _is_sm100_device(x.device)
        or not is_bf16_mega_gate_available()
    ):
        return False
    dev, tokens, h, w = x.device, int(x.shape[0]), int(x.shape[1]), gate.weight
    if (
        not 0 < tokens <= _MAX_NUM_TOKENS
        or h != spec.hidden
        or w.device != dev
        or not w.is_contiguous()
        or (
            torch.cuda.is_current_stream_capturing()
            and _stream_key(dev) not in _WARMED_STREAMS
        )
        or (
            gate.bias is not None
            and not _is_valid_1d_bias(gate.bias, dev, spec.num_experts)
        )
    ):
        return False
    valid_ids = (
        _is_tensor(input_ids)
        and input_ids.device == dev
        and input_ids.numel() == tokens
    )
    if spec.is_hash:
        t2e = gate.tid2eid
        if not (
            valid_ids
            and _is_tensor(t2e)
            and t2e.device == dev
            and t2e.dim() == 2
            and int(t2e.shape[1]) == spec.topk
        ):
            return False
    if spec.has_bias_vl and gate._visual_routing_active() and input_ids is not None:
        return (
            valid_ids
            and _is_valid_1d_bias(gate.bias_vl, dev, spec.num_experts)
            and int(gate.vocab_size or 0) > 0
        )
    return True


def _validate_out_pair(
    out: tuple[torch.Tensor, torch.Tensor], tokens: int, topk: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if type(out) is not tuple or len(out) != 2:
        raise ValueError("out must be a (topk_idx, topk_weights) tuple")
    for t, dt in ((out[0], torch.int64), (out[1], torch.float32)):
        if t.device != dev or t.dtype != dt or not t.is_contiguous():
            raise ValueError(
                f"invalid mega_gate out: expected {dt} contiguous on {dev}"
            )
        if tuple(t.shape) != (tokens, topk):
            raise ValueError(f"invalid mega_gate out shape: expected {(tokens, topk)}")
    return out


def _invoke_mega_gate(
    fn, x: torch.Tensor, weight: torch.Tensor, topk: int, scale: float, sf: str, **kw
):
    return fn(
        x,
        weight,
        topk,
        False,  # use_shared_as_routed
        0,  # num_shared_experts
        scale,
        0,  # ep_rank (unused when to_physical_map is None)
        scoring_func=sf,
        mask=None,
        bias=kw["bias"] if "bias" in kw else None,
        image_bias=kw["image_bias"] if "image_bias" in kw else None,
        image_token_mask=(kw["image_token_mask"] if "image_token_mask" in kw else None),
        fix_routing_mask=(kw["fix_routing_mask"] if "fix_routing_mask" in kw else None),
        to_physical_map=None,
        logical_count=None,
        unmapped_topk_idx=(
            kw["unmapped_topk_idx"] if "unmapped_topk_idx" in kw else None
        ),
        force_random=None,
        out=kw["out"] if "out" in kw else None,
    )


def _launch_spec(fn, spec: MegaGateSpec, tokens: int, dev: torch.device) -> None:
    def _z(shape, dt):
        return torch.zeros(shape, dtype=dt, device=dev)

    bf16, f32, i64 = torch.bfloat16, torch.float32, torch.int64
    ne, h, k = spec.num_experts, spec.hidden, spec.topk
    _invoke_mega_gate(
        fn,
        _z((tokens, h), bf16),
        _z((ne, h), bf16),
        k,
        1.0,
        spec.scoring_func,
        bias=_z((ne,), f32) if spec.has_bias else None,
        image_bias=_z((ne,), f32) if spec.has_bias_vl else None,
        image_token_mask=_z((tokens,), torch.bool) if spec.has_bias_vl else None,
        fix_routing_mask=_get_all_true_mask(dev, tokens) if spec.is_hash else None,
        unmapped_topk_idx=_z((tokens, k), i64) if spec.is_hash else None,
    )


def run_bf16_mega_gate(
    gate: Any,
    x: torch.Tensor,
    input_ids: Optional[torch.Tensor] = None,
    *,
    out: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    chunk_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute ``deep_gemm.bf16_mega_gate`` and return ``(topk_idx, topk_weights)``."""
    fn = _load_mega_gate()
    if fn is None:
        raise RuntimeError("deep_gemm.bf16_mega_gate is unavailable")

    dev, tokens, topk = x.device, int(x.shape[0]), int(gate.topk)
    w, sf, scale = gate.weight, str(gate.score_func), float(gate.route_scale)
    bias, is_hash = _as_fp32_contiguous(gate.bias), bool(gate.hash)
    flat_ids = None if input_ids is None else input_ids.reshape(-1)
    vl_on = gate._visual_routing_active() and flat_ids is not None
    if vl_on and (is_hash or bias is not None):
        img_bias = _as_fp32_contiguous(gate.bias_vl)
        img_mask = (flat_ids >= int(gate.vocab_size)).contiguous()
    else:
        img_bias = img_mask = None

    if is_hash:
        assert flat_ids is not None
        fix_mask = (
            (~img_mask).contiguous()
            if img_mask is not None
            else _get_all_true_mask(dev, tokens)
        )
        safe_ids = (
            torch.where(img_mask, 0, flat_ids) if img_mask is not None else flat_ids
        )
        unmapped = gate.tid2eid[safe_ids].to(dtype=torch.int64).contiguous()
    else:
        fix_mask = unmapped = None

    step = int(chunk_rows) if chunk_rows > 0 else 0
    chunked = step > 0 and tokens > step
    out_pair: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    if out is not None:
        out_pair = _validate_out_pair(out, tokens, topk, dev)
    elif chunked:
        out_pair = (
            torch.empty((tokens, topk), dtype=torch.int64, device=dev),
            torch.empty((tokens, topk), dtype=torch.float32, device=dev),
        )

    def _call(s: int, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        sub_out = None if out_pair is None else (out_pair[0][s:e], out_pair[1][s:e])
        return _invoke_mega_gate(
            fn,
            x[s:e],
            w,
            topk,
            scale,
            sf,
            bias=bias,
            image_bias=img_bias,
            image_token_mask=None if img_mask is None else img_mask[s:e],
            fix_routing_mask=None if fix_mask is None else fix_mask[s:e],
            unmapped_topk_idx=None if unmapped is None else unmapped[s:e],
            out=sub_out,
        )

    if chunked:
        for start in range(0, tokens, step):
            _call(start, min(start + step, tokens))
        assert out_pair is not None
        topk_idx, topk_weights = out_pair
    else:
        topk_idx, topk_weights = _call(0, tokens)

    if tokens > 0:
        _WARMED_STREAMS.add(_stream_key(dev))
        _ensure_cublas_initialized(dev)
        if not torch.cuda.is_current_stream_capturing():
            register_pre_capture_hook(prepare_capture_stream_barrier)
            if (spec := _spec_from_gate(gate)) is not None:
                _LAST_SPEC_BY_DEVICE[_device_index(dev)] = spec
    return topk_idx, topk_weights


def try_bf16_mega_gate(
    gate: Any, x: torch.Tensor, input_ids: Optional[torch.Tensor] = None
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Run ``bf16_mega_gate`` if supported and return ``(topk_weights, topk_idx)``."""
    if not can_use_bf16_mega_gate(gate, x, input_ids):
        return None
    chunk = int(gate._prefill_gate_chunk_rows or 0)
    idx, w = run_bf16_mega_gate(gate, x, input_ids, chunk_rows=chunk)
    return w, idx


def _deduplicate_mega_gate_token_counts(
    *, hidden: int, num_experts: int, topk: int, max_tokens: int, config_fn=None
) -> list[int]:
    """Return one token count per distinct DeepGEMM ``bf16_mega_gate`` bucket."""
    cap = max(int(max_tokens), 0)
    if cap <= 0:
        return []
    if config_fn is None:
        _, config_fn = _load_mega_gate(need_config=True)
    if config_fn is None:
        return [1] if cap == 1 else [1, cap]
    dense = min(cap, 2048)
    candidates, val = list(range(1, dense + 1)), dense
    while val < cap:
        val = min(val + max(128, val // 8), cap)
        candidates.append(val)
    seen: set[tuple[tuple[str, Any], ...]] = set()
    reps: list[int] = []
    for n in candidates:
        sig = tuple(sorted(config_fn(n, hidden, num_experts, topk).items()))
        if sig not in seen:
            seen.add(sig)
            reps.append(n)
    return [1, *reps] if reps and reps[0] != 1 else reps


def _gate_classes() -> tuple[type, ...]:
    from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import (
        Gate as FusedMoeGate,
    )

    classes: list[type] = [FusedMoeGate]
    try:
        from rtp_llm.models_py.modules.dsv41.moe.gate import Gate as Dsv41Gate

        classes.append(Dsv41Gate)
    except ImportError:
        pass
    return tuple(classes)


def collect_mega_gate_specs_from_model(model: Any) -> list[MegaGateSpec]:
    """Collect unique ``MegaGateSpec`` entries across all MoE Gate submodules."""
    gate_classes = _gate_classes()
    dsv41_gate_cls = gate_classes[1] if len(gate_classes) > 1 else None
    try:
        modules_iter = model.modules()
    except AttributeError:
        return []
    specs: dict[MegaGateSpec, None] = {}
    for module in modules_iter:
        if type(module) in gate_classes:
            spec = _spec_from_gate(
                module, allow_fp32_weight=(type(module) is dsv41_gate_cls)
            )
            if spec is not None:
                specs[spec] = None
    return list(specs)


@torch.inference_mode()
def warmup_bf16_mega_gate_specs(
    specs: Iterable[MegaGateSpec],
    *,
    max_tokens: int,
    device: torch.device,
    fused_gate: bool = True,
) -> int:
    """JIT-compile unique ``bf16_mega_gate`` layer specs across heuristic buckets."""
    cap = max(int(max_tokens), 0)
    if not fused_gate or cap <= 0:
        return 0
    dev = torch.device(device)
    fn, cfg_fn = _load_mega_gate(need_config=True)
    if not _is_sm100_device(dev) or fn is None:
        return 0
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "bf16_mega_gate warmup must not run inside CUDA graph capture"
        )
    unique_specs = list(dict.fromkeys(s for s in specs if s is not None))
    if not unique_specs:
        return 0
    dev_idx, compiled = _device_index(dev), 0
    register_pre_capture_hook(prepare_capture_stream_barrier)
    _ensure_cublas_initialized(dev)
    for spec in unique_specs:
        buckets = _deduplicate_mega_gate_token_counts(
            hidden=spec.hidden,
            num_experts=spec.num_experts,
            topk=spec.topk,
            max_tokens=cap,
            config_fn=cfg_fn,
        )
        for tokens in buckets:
            jit_key = (dev_idx, spec, tokens)
            if jit_key not in _WARMED_JIT_KEYS:
                _launch_spec(fn, spec, tokens, dev)
                _WARMED_JIT_KEYS.add(jit_key)
                compiled += 1
        _WARMED_STREAMS.add(_stream_key(dev))
        _LAST_SPEC_BY_DEVICE[dev_idx] = spec
    if compiled > 0:
        logging.info(
            "[bf16_mega_gate] JIT warmup compiled %d variant(s) across %d spec(s), max_tokens=%d",
            compiled,
            len(unique_specs),
            cap,
        )
    return compiled


@torch.inference_mode()
def prepare_capture_stream_barrier(device: Optional[torch.device] = None) -> bool:
    """Initialize DeepGEMM's per-stream ``score_barriers`` on the current capture stream."""
    fn = _load_mega_gate()
    if fn is None:
        return False
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if not _is_sm100_device(dev) or torch.cuda.is_current_stream_capturing():
        return False
    dev_idx, key = _device_index(dev), _stream_key(dev)
    spec = _LAST_SPEC_BY_DEVICE[dev_idx] if dev_idx in _LAST_SPEC_BY_DEVICE else None
    if key in _WARMED_STREAMS or spec is None:
        return False
    with torch.cuda.device(dev_idx):
        _ensure_cublas_initialized(dev)
        _launch_spec(fn, spec, 1, dev)
        torch.cuda.current_stream(dev_idx).synchronize()
    _WARMED_STREAMS.add(key)
    return True


register_pre_capture_hook(prepare_capture_stream_barrier)

__all__ = [
    "MegaGateSpec",
    "can_use_bf16_mega_gate",
    "collect_mega_gate_specs_from_model",
    "is_bf16_mega_gate_available",
    "prepare_capture_stream_barrier",
    "run_bf16_mega_gate",
    "try_bf16_mega_gate",
    "warmup_bf16_mega_gate_specs",
]
