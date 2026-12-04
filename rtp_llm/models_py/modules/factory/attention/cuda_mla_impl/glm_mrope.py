"""GLM axial RoPE rows, separate from causal positions and KV cache slots."""

import torch


def glm_mrope_axes(sections):
    if len(sections) != 3 or any(type(n) is not int or n <= 0 for n in sections):
        raise ValueError("GLM MRoPE needs three positive integer sections")
    remaining = list(sections)
    axes = []
    for lane in range(sum(sections)):
        axis = lane % 3
        while not remaining[axis]:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


class GlmMropeRows:
    """Prepare a batch's rotary rows once for MLA and DSA fused kernels.

    Input coordinates are token-major [T, 3], including already-local CP
    padding. They must never replace the scalar causal positions or page
    indices. Kernels index the resulting rows with row_ids, not token offsets.
    Fixed storage is refreshed in place for CUDA graph replay.
    """

    def __init__(self, cos_sin_cache, sections):
        width = 2 * sum(sections)
        axes = glm_mrope_axes(sections)
        if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != width:
            raise ValueError("GLM MRoPE sections must partition the rotary cache")
        if not cos_sin_cache.is_floating_point():
            raise ValueError("GLM rotary cache must be floating point")
        self.cache = cos_sin_cache
        self.axes = torch.tensor(axes * 2, device=cos_sin_cache.device)
        self.lanes = torch.arange(width, device=cos_sin_cache.device)
        self.rows = None
        self.row_ids = None
        self.valid = torch.empty((), device=cos_sin_cache.device, dtype=torch.bool)

    def prepare(self, positions, *, forbid_realloc=False):
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("GLM MRoPE expects token-major [T, 3] positions")
        if positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("GLM MRoPE positions must be integers")
        # Reject negative coordinates too: Python advanced indexing would
        # otherwise silently wrap to the end of the rotary cache.
        fused_check = (
            positions.is_cuda
            and positions.device == self.cache.device
            and positions.shape[0] * self.cache.shape[1] <= 16384
        )
        if not fused_check:
            valid = ((positions >= 0) & (positions < self.cache.shape[0])).all()
            if positions.is_cuda:
                torch._assert_async(valid, "GLM MRoPE position outside rotary cache")
            elif not bool(valid):
                raise ValueError("GLM MRoPE position outside rotary cache")
        shape = (positions.shape[0], self.cache.shape[1])
        if self.rows is None or self.rows.shape != shape:
            if forbid_realloc:
                raise ValueError("GLM MRoPE replay changed token capacity")
            self.rows = torch.empty(
                shape, device=self.cache.device, dtype=torch.float32
            )
            self.row_ids = torch.arange(
                shape[0], device=self.cache.device, dtype=torch.int32
            )
        if positions.is_cuda and positions.device == self.cache.device:
            from rtp_llm.models_py.triton_kernels.sparse_mla.glm_mrope_rows import (
                prepare_rows,
                prepare_rows_checked,
            )

            if fused_check:
                prepare_rows_checked(
                    self.cache, positions, self.axes, self.rows, self.valid
                )
                torch._assert_async(
                    self.valid, "GLM MRoPE position outside rotary cache"
                )
            else:
                prepare_rows(self.cache, positions, self.axes, self.rows)
            return self.rows, self.row_ids
        coords = positions.to(device=self.cache.device, dtype=torch.long)
        self.rows.copy_(self.cache[coords[:, self.axes], self.lanes].float())
        return self.rows, self.row_ids


def resolve_rotary_inputs(positions, default_cache):
    if isinstance(positions, GlmMropeRows):
        if positions.rows is None:
            raise RuntimeError("GLM MRoPE rows have not been prepared")
        return positions.rows, positions.row_ids
    return default_cache, positions


class RotaryParamsView:
    """Override rotary coordinates only in projection helpers, never attention."""

    def __init__(self, params, rows):
        self.params = params
        self.positions_d = rows
        self.full_rope_pos_ids = rows

    def __getattr__(self, name):
        return getattr(self.params, name)


def normalize_glm_position_rows(positions, scalar_positions):
    """Accept engine [T,3] and graph/broadcast flat-3T transport layouts."""
    rows = scalar_positions.numel()
    if positions is None or positions.numel() == 0:
        positions = scalar_positions
    if positions.ndim == 1:
        if positions.numel() == 3 * rows:
            return positions.reshape(rows, 3)
        if positions.numel() == rows:
            return positions[:, None].expand(-1, 3)
    elif positions.ndim == 2 and positions.shape == (rows, 3):
        return positions
    raise ValueError("GLM MRoPE coordinates do not match the local token capacity")
