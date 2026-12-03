# -*- coding: utf-8 -*-
"""Zero-numpy multimodal feature wire serialization and MRoPE normalization for TPU engine proxies."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...protocol import (
    INPUT_MM_EXTRA_INPUT,
    INPUT_MM_FEATURES,
    INPUT_MM_FEATURE_LOCS,
    INPUT_MROPE_POSITIONS,
    INPUT_TEXT_TOKENS_MASK,
)

__all__ = [
    "extract_multimodal_payload",
    "normalize_1d_positions",
    "normalize_mrope_positions",
    "slice_mrope_positions",
]


def _tensor_to_wire(tensor: Any) -> Tuple[bytes, str, List[int]]:
    import torch
    from .parallel import tensor_to_bytes

    t = torch.as_tensor(tensor, dtype=torch.bfloat16) if type(tensor) in (list, tuple) else tensor.detach()
    if t.dim() == 3 and t.size(0) == 1:
        t = t.squeeze(0)
    if t.dim() != 2:
        raise ValueError(f"multimodal feature tensor must be 2-D [L, H], got {tuple(t.shape)}")
    dt_map = {torch.bfloat16: "bfloat16", torch.float16: "float16", torch.float32: "float32"}
    out = t if t.dtype in dt_map else t.to(torch.bfloat16)
    return tensor_to_bytes(out), (dt_map[t.dtype] if t.dtype in dt_map else "bfloat16"), [int(d) for d in out.shape]


def _to_raw_nested(value: Any) -> Any:
    if value is None:
        return None
    if type(value) in (list, tuple):
        return list(value)
    if int(value.numel()) == 0:
        return None
    v = value.detach()
    return (v.cpu() if v.device.type != "cpu" else v).tolist()


def _nested_dims(raw: Any) -> Tuple[int, Tuple[int, ...]]:
    shape: List[int] = []
    cur = raw
    while type(cur) in (list, tuple):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    return len(shape), tuple(shape)


def _flatten_ints(raw: Any) -> List[int]:
    if raw is None:
        return []
    out: List[int] = []
    stack = [raw]
    while stack:
        item = stack.pop()
        if type(item) in (list, tuple):
            stack.extend(reversed(item))
        else:
            out.append(int(item))
    return out


def normalize_mrope_positions(combo_position_ids: Any, total_tokens: int) -> Optional[List[List[int]]]:
    t_len = int(total_tokens)
    if t_len <= 0 or (raw := _to_raw_nested(combo_position_ids)) is None:
        return None
    ndim, shape = _nested_dims(raw)
    if not shape or any(d == 0 for d in shape):
        return None
    if ndim == 1:
        if shape[0] == t_len:
            return None
        if shape[0] == 3 * t_len:
            return [[int(raw[t * 3 + axis]) for t in range(t_len)] for axis in range(3)]
        raise ValueError(f"combo_position_ids length {shape[0]} matches neither {t_len} nor 3*{t_len}")
    if ndim == 2:
        r, c = shape
        if r == 3 and c == t_len and t_len != 3:
            return [[int(v) for v in row] for row in raw]
        if r == t_len and c == 3 and t_len != 3:
            return [[int(raw[i][axis]) for i in range(t_len)] for axis in range(3)]
        if r == 3 and c == 3:
            col_text = any(int(raw[0][k]) == int(raw[1][k]) == int(raw[2][k]) for k in range(3))
            row_text = any(int(raw[k][0]) == int(raw[k][1]) == int(raw[k][2]) for k in range(3))
            if col_text and not row_text:
                return [[int(v) for v in row] for row in raw]
            return [[int(raw[i][axis]) for i in range(3)] for axis in range(3)]
        raise ValueError(f"combo_position_ids 2-D shape {shape} incompatible with total_tokens={t_len}")
    raise ValueError(f"combo_position_ids must be 1-D or 2-D, got {ndim}-D")


def slice_mrope_positions(
    mrope: Optional[Sequence[Sequence[int]]], start: int, end: int
) -> Optional[List[List[int]]]:
    return None if mrope is None else [[int(v) for v in row[int(start) : int(end)]] for row in mrope]


def normalize_1d_positions(
    combo_position_ids: Any, total_tokens: int, seq_lens: Sequence[int], q_lens: Sequence[int]
) -> List[int]:
    t_len = int(total_tokens)
    if (raw := _to_raw_nested(combo_position_ids)) is not None and _nested_dims(raw) == (1, (t_len,)):
        return [int(v) for v in raw]
    return [int(seq_lens[i]) + j for i, q in enumerate(q_lens) for j in range(int(q))]


def extract_multimodal_payload(
    inputs: Any,
    total_tokens: int,
    *,
    token_offset: int = 0,
    token_limit: Optional[int] = None,
    precomputed_mrope: Optional[List[List[int]]] = None,
) -> Dict[str, Any]:
    t_len = int(total_tokens)
    start = max(0, int(token_offset))
    end = t_len if token_limit is None else min(t_len, start + int(token_limit))
    extra: Dict[str, Any] = {}
    mrope = (
        precomputed_mrope
        if precomputed_mrope is not None
        else normalize_mrope_positions(inputs.combo_position_ids, t_len)
    )
    if mrope is not None:
        extra[INPUT_MROPE_POSITIONS] = slice_mrope_positions(mrope, start, end)
    mm = inputs.multimodal_inputs
    mm_extra_raw = mm.mm_extra_input if mm is not None else None
    wires: List[Tuple[bytes, str, List[int]]] = []
    wlocs: List[int] = []
    wire_extra: List[List[int]] = []
    has_extra = bool(mm_extra_raw)
    if mm is not None and (feats := mm.multimodal_features):
        locs = _flatten_ints(_to_raw_nested(mm.mm_features_locs))
        if len(locs) != len(feats):
            raise ValueError(f"mm_features_locs length {len(locs)} != multimodal_features count {len(feats)}")
        for idx, (feat, loc) in enumerate(zip(feats, locs)):
            if feat is not None and len(feat) > 0:
                ov_s = max(start, int(loc))
                ov_e = min(end, int(loc) + len(feat))
                if ov_e > ov_s:
                    rel_s = ov_s - int(loc)
                    rel_e = ov_e - int(loc)
                    wires.append(_tensor_to_wire(feat[rel_s:rel_e]))
                    wlocs.append(ov_s - start)
                    if has_extra:
                        ex_raw = _to_raw_nested(mm_extra_raw[idx]) if idx < len(mm_extra_raw) else None
                        wire_extra.append(_flatten_ints(ex_raw)[rel_s:rel_e] if ex_raw is not None else [])
    if wires:
        extra[INPUT_MM_FEATURES] = wires
        extra[INPUT_MM_FEATURE_LOCS] = wlocs
        if any(wire_extra):
            extra[INPUT_MM_EXTRA_INPUT] = wire_extra
    emb = inputs.embedding_inputs
    tflat = _flatten_ints(_to_raw_nested(emb.text_tokens_mask if emb is not None else None))
    sl = tflat[start:end] if tflat else []
    if sl and (wires or any(v == 0 for v in sl)):
        extra[INPUT_TEXT_TOKENS_MASK] = sl
    return extra
