"""LongCat-2.5 Vision Tower, 8-level RVQ Quantizer, Embedding Bridge, and Preprocessor."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import OrderedDict
from io import BytesIO
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageSequence
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

try:
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except ImportError:
    _flash_attn_varlen_func = None

from rtp_llm.config.py_config_modules import VitConfig

if triton is not None:
    from rtp_llm.multimodal.multimodal_mixins.longcat_vl._vision_rope_triton import (
        fused_vision_rope,
    )
else:
    fused_vision_rope = None  # type: ignore[assignment]
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    ImageEmbeddingInterface,
)
from rtp_llm.multimodal.multimodal_mixins.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionPatchEmbed,
    Qwen2_5_VisionRotaryEmbedding,
    apply_rotary_pos_emb_vision,
)
from rtp_llm.multimodal.multimodal_util import get_bytes_io_from_url
from rtp_llm.ops import MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType


def _is_multiframe_image(img: Image.Image) -> bool:
    try:
        img.seek(1)
    except EOFError:
        return False
    img.seek(0)
    return True


_VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".flv", ".wmv"}
)
_ANIMATED_IMAGE_EXTENSIONS = frozenset({".gif", ".webp", ".apng"})
_DEFAULT_MAX_VIDEO_FRAMES = 16
_HARD_MAX_VIDEO_FRAMES = 32


def _url_extension(url: str) -> str:
    if url.startswith("data:"):
        header = url[5:].split(",", 1)[0].split(";", 1)[0].strip().lower()
        if "/" in header:
            return "." + header.split("/", 1)[1]
        return ""
    return os.path.splitext(urlparse(url).path)[1].lower()


def _sample_frame_indices(
    total_frames: int, video_fps: float, preprocess_cfg: Any
) -> List[int]:
    if total_frames <= 0:
        return []
    cfg_max = preprocess_cfg.max_frames if preprocess_cfg is not None else -1
    cfg_min = preprocess_cfg.min_frames if preprocess_cfg is not None else -1
    cfg_fps = preprocess_cfg.fps if preprocess_cfg is not None else -1

    max_target = (
        min(int(cfg_max), _HARD_MAX_VIDEO_FRAMES)
        if cfg_max is not None and int(cfg_max) > 0
        else _DEFAULT_MAX_VIDEO_FRAMES
    )
    min_target = max(2, int(cfg_min)) if cfg_min is not None and int(cfg_min) > 0 else 2
    min_target = min(min_target, max_target)

    if cfg_fps is not None and int(cfg_fps) > 0 and video_fps > 0:
        n_target = int(round(total_frames / float(video_fps) * float(cfg_fps)))
        n_target = max(min_target, min(n_target, max_target, total_frames))
    else:
        n_target = min(max_target, total_frames)
        n_target = max(min(min_target, total_frames), n_target)

    if total_frames >= 2 and n_target < 2:
        n_target = 2
    if n_target == 1:
        return [0]
    return np.linspace(0, total_frames - 1, n_target).round().astype(int).tolist()


def _opt(mapping: Dict[str, Any], key: str, default: Any = None) -> Any:
    return mapping[key] if key in mapping else default


def _ensure_min_two_frames(frames: List[Image.Image]) -> List[Image.Image]:
    if not frames:
        raise RuntimeError("Decoded 0 video frames")
    if len(frames) == 1:
        return [frames[0], frames[0].copy()]
    return frames


def _extract_pil_frames(img: Image.Image, preprocess_cfg: Any) -> List[Image.Image]:
    raw = [frame.convert("RGB") for frame in ImageSequence.Iterator(img)]
    if not raw:
        raise RuntimeError("Animated image contains 0 frames")
    idx = _sample_frame_indices(len(raw), 1.0, preprocess_cfg)
    return _ensure_min_two_frames([raw[i] for i in idx])


def _decode_video_frames(
    data: BytesIO, ext: str, preprocess_cfg: Any, url: str = ""
) -> List[Image.Image]:
    last_err: Optional[Exception] = None

    if ext in _ANIMATED_IMAGE_EXTENSIONS or ext not in _VIDEO_EXTENSIONS:
        try:
            data.seek(0)
            img = Image.open(data)
            if ext in _ANIMATED_IMAGE_EXTENSIONS or _is_multiframe_image(img):
                return _extract_pil_frames(img, preprocess_cfg)
            if ext not in _VIDEO_EXTENSIONS:
                return _ensure_min_two_frames([img.convert("RGB")])
        except Exception as exc:
            last_err = exc

    try:
        from decord import VideoReader, cpu

        data.seek(0)
        vr = VideoReader(data, ctx=cpu(0), num_threads=1)
        total = len(vr)
        if total > 0:
            fps = float(vr.get_avg_fps() or 0.0)
            idx = _sample_frame_indices(total, fps, preprocess_cfg)
            arr = vr.get_batch(idx).asnumpy()
            return _ensure_min_two_frames(
                [Image.fromarray(arr[i]).convert("RGB") for i in range(arr.shape[0])]
            )
    except ImportError:
        pass
    except Exception as exc:
        last_err = exc

    try:
        import av

        data.seek(0)
        with av.open(data) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or 0.0) if stream.average_rate else 0.0
            decoded = [
                frame.to_image().convert("RGB") for frame in container.decode(video=0)
            ]
        if decoded:
            idx = _sample_frame_indices(len(decoded), fps, preprocess_cfg)
            return _ensure_min_two_frames([decoded[i] for i in idx])
    except ImportError:
        pass
    except Exception as exc:
        last_err = exc

    try:
        import imageio.v3 as iio

        data.seek(0)
        arr = iio.imread(data, index=None)
        if arr.ndim == 4 and arr.shape[0] > 0:
            idx = _sample_frame_indices(arr.shape[0], 0.0, preprocess_cfg)
            return _ensure_min_two_frames(
                [Image.fromarray(arr[i]).convert("RGB") for i in idx]
            )
    except ImportError:
        pass
    except Exception as exc:
        last_err = exc

    try:
        import cv2

        data.seek(0)
        suffix = ext if ext in _VIDEO_EXTENSIONS else ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(data.read())
            tmp.flush()
            cap = cv2.VideoCapture(tmp.name)
            try:
                if cap.isOpened():
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    frames_rgb: List[Image.Image] = []
                    if total > 0:
                        idx_set = _sample_frame_indices(total, fps, preprocess_cfg)
                        for target_idx in idx_set:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                            ok, bgr = cap.read()
                            if ok and bgr is not None:
                                frames_rgb.append(
                                    Image.fromarray(bgr[..., ::-1]).convert("RGB")
                                )
                    else:
                        while True:
                            ok, bgr = cap.read()
                            if not ok or bgr is None:
                                break
                            frames_rgb.append(
                                Image.fromarray(bgr[..., ::-1]).convert("RGB")
                            )
                        if frames_rgb:
                            idx = _sample_frame_indices(
                                len(frames_rgb), fps, preprocess_cfg
                            )
                            frames_rgb = [frames_rgb[i] for i in idx]
                    if frames_rgb:
                        return _ensure_min_two_frames(frames_rgb)
            finally:
                cap.release()
    except ImportError:
        pass
    except Exception as exc:
        last_err = exc

    raise RuntimeError(
        f"Failed to decode video input ({url!r}): {last_err or 'no video decoder available'}"
    )


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 50176,
    max_pixels: int = 3211264,
) -> Tuple[int, int]:
    """Resize dimensions to be divisible by ``factor`` within ``[min_pixels, max_pixels]``."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(height * width, 1))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


class LongcatImageProcessor:
    """Preprocessor matching LongCat-VL ``merge-group-first`` patchify."""

    DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
    DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        spatial_merge_size: int = 2,
        min_pixels: int = 50176,
        max_pixels: int = 3211264,
        image_mean: Optional[Sequence[float]] = None,
        image_std: Optional[Sequence[float]] = None,
    ):
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.image_mean = tuple(float(x) for x in (image_mean or self.DEFAULT_MEAN))
        self.image_std = tuple(float(x) for x in (image_std or self.DEFAULT_STD))

    def _normalize_resize_rgb(
        self, image: Image.Image, target_size: Optional[Tuple[int, int]] = None
    ) -> Tuple[np.ndarray, int, int]:
        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size
        if target_size is None:
            factor = self.patch_size * self.spatial_merge_size
            resized_h, resized_w = smart_resize(
                orig_h,
                orig_w,
                factor=factor,
                min_pixels=self.min_pixels,
                max_pixels=self.max_pixels,
            )
        else:
            resized_h, resized_w = target_size
        if (resized_w, resized_h) != (orig_w, orig_h):
            rgb = rgb.resize((resized_w, resized_h), resample=Image.BICUBIC)

        arr = np.asarray(rgb, dtype=np.float64) / 255.0  # [H, W, 3]
        mean = np.array(self.image_mean, dtype=np.float64).reshape(1, 1, 3)
        std = np.array(self.image_std, dtype=np.float64).reshape(1, 1, 3)
        arr = (arr - mean) / std
        return arr.transpose(2, 0, 1), resized_h, resized_w  # [3, H, W]

    def _patchify_frames(
        self, frames: np.ndarray, grid_t: int, resized_h: int, resized_w: int
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        grid_h = resized_h // self.patch_size
        grid_w = resized_w // self.patch_size
        m = self.spatial_merge_size
        p = self.patch_size
        c = frames.shape[1]

        patches = frames.reshape(
            grid_t,
            self.temporal_patch_size,
            c,
            grid_h // m,
            m,
            p,
            grid_w // m,
            m,
            p,
        )
        patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flat = np.ascontiguousarray(
            patches.reshape(
                grid_t * grid_h * grid_w, c * self.temporal_patch_size * p * p
            ),
            dtype=np.float32,
        )
        pixel_values = torch.from_numpy(flat)
        grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.int64)
        n_merged_tokens = grid_t * (grid_h // m) * (grid_w // m)
        return pixel_values, grid_thw, n_merged_tokens

    def process_image(
        self, image: Image.Image
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        chw, resized_h, resized_w = self._normalize_resize_rgb(image)
        frames = np.repeat(chw[None, ...], self.temporal_patch_size, axis=0)
        return self._patchify_frames(frames, 1, resized_h, resized_w)

    def process_video(
        self, frames: Sequence[Image.Image]
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Preprocess a frame sequence into LongCat-VL video patch tokens.

        Pairs consecutive frames modulo ``temporal_patch_size`` (replicating the
        final frame when needed so ``grid_t = ceil(n_frames / temporal_patch_size)``).
        """
        if len(frames) == 0:
            raise ValueError("process_video requires at least one frame")
        chw0, resized_h, resized_w = self._normalize_resize_rgb(frames[0])
        chw_list = [chw0]
        for frame in frames[1:]:
            chw, _, _ = self._normalize_resize_rgb(
                frame, target_size=(resized_h, resized_w)
            )
            chw_list.append(chw)
        video_frames = np.stack(chw_list, axis=0)  # [T, 3, H, W]

        rem = video_frames.shape[0] % self.temporal_patch_size
        if rem != 0:
            pad_n = self.temporal_patch_size - rem
            pad_frames = np.repeat(video_frames[-1:], pad_n, axis=0)
            video_frames = np.concatenate([video_frames, pad_frames], axis=0)

        grid_t = video_frames.shape[0] // self.temporal_patch_size
        return self._patchify_frames(video_frames, grid_t, resized_h, resized_w)


if triton is not None:

    @triton.jit
    def _vit_varlen_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        cu_seqlens_ptr,
        cu_blocks_ptr,
        num_segs,
        sm_scale,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_ot,
        stride_oh,
        stride_od,
        head_dim: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_block = tl.program_id(0)
        pid_h = tl.program_id(1)

        total_blocks = tl.load(cu_blocks_ptr + num_segs - 1)
        if pid_block >= total_blocks:
            return

        lo = 0
        hi = num_segs - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            val = tl.load(cu_blocks_ptr + mid)
            if val <= pid_block:
                lo = mid + 1
            else:
                hi = mid
        seg = lo
        prev_blocks = tl.load(cu_blocks_ptr + seg - 1) if seg > 0 else 0
        local_block = pid_block - prev_blocks

        seg_start = tl.load(cu_seqlens_ptr + seg).to(tl.int64)
        seg_end = tl.load(cu_seqlens_ptr + seg + 1).to(tl.int64)
        seg_len = (seg_end - seg_start).to(tl.int32)
        m_start = local_block * BLOCK_M
        if m_start >= seg_len:
            return

        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < head_dim
        q_mask = (offs_m[:, None] < seg_len) & d_mask[None, :]

        q = tl.load(
            q_ptr
            + (seg_start + offs_m[:, None]) * stride_qt
            + pid_h * stride_qh
            + offs_d[None, :] * stride_qd,
            mask=q_mask,
            other=0.0,
        )

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for k_start in range(0, seg_len, BLOCK_N):
            offs_n = k_start + tl.arange(0, BLOCK_N)
            n_valid = offs_n < seg_len
            kv_mask = n_valid[:, None] & d_mask[None, :]
            k = tl.load(
                k_ptr
                + (seg_start + offs_n[:, None]) * stride_kt
                + pid_h * stride_kh
                + offs_d[None, :] * stride_kd,
                mask=kv_mask,
                other=0.0,
            )
            v = tl.load(
                v_ptr
                + (seg_start + offs_n[:, None]) * stride_vt
                + pid_h * stride_vh
                + offs_d[None, :] * stride_vd,
                mask=kv_mask,
                other=0.0,
            )
            if IS_FP32:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k))
            qk = qk * sm_scale
            qk = tl.where(n_valid[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if IS_FP32:
                acc = tl.dot(p, v, acc=acc, input_precision="ieee")
            else:
                acc = tl.dot(p.to(v.dtype), v, acc=acc)
            m_i = m_ij

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = (acc * inv_l[:, None]).to(o_ptr.dtype.element_ty)
        tl.store(
            o_ptr
            + (seg_start + offs_m[:, None]) * stride_ot
            + pid_h * stride_oh
            + offs_d[None, :] * stride_od,
            out,
            mask=q_mask,
        )


def _triton_varlen_bidirectional_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    seq_len, num_heads, head_dim = q.shape
    out = torch.empty_like(q)
    num_segs = cu_seqlens.numel() - 1
    if seq_len == 0 or num_segs <= 0:
        return out
    if cu_seqlens.device != q.device:
        cu_seqlens = cu_seqlens.to(device=q.device)

    block_m = 128 if num_segs <= 4 else 64
    block_n = 64
    block_d = triton.next_power_of_2(head_dim)
    num_warps = 8 if block_m == 128 else 4
    num_stages = 3

    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).clamp_min(0)
    cu_blocks = torch.cumsum(
        (seqlens + block_m - 1) // block_m, dim=0, dtype=torch.int32
    )
    max_blocks = triton.cdiv(seq_len, block_m) + num_segs
    sm_scale = 1.0 / math.sqrt(head_dim)

    _vit_varlen_attn_fwd_kernel[(max_blocks, num_heads)](
        q,
        k,
        v,
        out,
        cu_seqlens,
        cu_blocks,
        num_segs,
        sm_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        head_dim=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        IS_FP32=(q.dtype == torch.float32),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


class LongcatVisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = hidden_size // self.num_heads
        self.qkv_proj = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        max_seqlen: Optional[int] = None,
        use_fused: bool = True,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        q, k, v = (
            self.qkv_proj(hidden_states)
            .reshape(seq_len, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        fused = (
            fused_vision_rope(q, k, cos, sin)
            if (use_fused and fused_vision_rope is not None)
            else None
        )
        if fused is not None:
            q, k = fused
        else:
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        if seq_len == 0:
            return self.proj(torch.empty_like(q).reshape(0, -1))

        if (
            use_fused
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and self.head_dim <= 256
            and cu_seqlens.numel() >= 2
        ):
            cu_i32 = (
                cu_seqlens.to(device=q.device, dtype=torch.int32)
                if (cu_seqlens.device != q.device or cu_seqlens.dtype != torch.int32)
                else cu_seqlens
            )
            max_seq_i = int(max_seqlen) if max_seqlen is not None else seq_len
            try:
                flash_attn_fwd = torch.ops.aten._flash_attention_forward
            except AttributeError:
                flash_attn_fwd = None
            if flash_attn_fwd is not None:
                attn_out = flash_attn_fwd(
                    q,
                    k,
                    v,
                    cu_i32,
                    cu_i32,
                    max_seq_i,
                    max_seq_i,
                    0.0,
                    False,
                    False,
                )[0]
                return self.proj(attn_out.reshape(seq_len, -1))
            if _flash_attn_varlen_func is not None:
                attn_out = _flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_i32,
                    cu_seqlens_k=cu_i32,
                    max_seqlen_q=max_seq_i,
                    max_seqlen_k=max_seq_i,
                    dropout_p=0.0,
                    causal=False,
                )
                return self.proj(attn_out.reshape(seq_len, -1))

        if (
            use_fused
            and triton is not None
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self.head_dim <= 256
            and cu_seqlens.numel() >= 2
        ):
            attn_out = _triton_varlen_bidirectional_attn(q, k, v, cu_seqlens)
            return self.proj(attn_out.reshape(seq_len, -1))

        attn_out = torch.empty_like(q)
        cu_list = cu_seqlens.tolist()
        for idx in range(1, len(cu_list)):
            s, e = int(cu_list[idx - 1]), int(cu_list[idx])
            if e <= s:
                continue
            qs = q[s:e].transpose(0, 1).unsqueeze(0)
            ks = k[s:e].transpose(0, 1).unsqueeze(0)
            vs = v[s:e].transpose(0, 1).unsqueeze(0)
            attn_out[s:e] = (
                F.scaled_dot_product_attention(
                    qs, ks, vs, attn_mask=None, dropout_p=0.0
                )
                .squeeze(0)
                .transpose(0, 1)
            )
        return self.proj(attn_out.reshape(seq_len, -1))


class LongcatVisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _LongcatRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        xf = hidden_states.float()
        normed = xf * torch.rsqrt(
            xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        return (normed * self.weight.float()).to(hidden_states.dtype)


class LongcatVisionBlock(nn.Module):
    def __init__(
        self, hidden_size: int, num_heads: int, intermediate_size: int
    ) -> None:
        super().__init__()
        self.norm1 = _LongcatRMSNorm(hidden_size, eps=1e-6)
        self.norm2 = _LongcatRMSNorm(hidden_size, eps=1e-6)
        self.attn = LongcatVisionAttention(hidden_size, num_heads)
        self.mlp = LongcatVisionMLP(hidden_size, intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        max_seqlen: Optional[int] = None,
        use_fused: bool = True,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            max_seqlen=max_seqlen,
            use_fused=use_fused,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class LongcatVisionEncoder(nn.Module):
    """Qwen2.5-VL window-attention ViT matching ``model.visual_model.discrete_visualModel``."""

    def __init__(self, vision_cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.hidden_size = int(_opt(vision_cfg, "hidden_size", 1280))
        self.depth = int(_opt(vision_cfg, "depth", 32))
        self.num_heads = int(_opt(vision_cfg, "num_heads", 16))
        self.intermediate_size = int(_opt(vision_cfg, "intermediate_size", 3420))
        self.patch_size = int(_opt(vision_cfg, "patch_size", 14))
        self.temporal_patch_size = int(_opt(vision_cfg, "temporal_patch_size", 2))
        self.spatial_merge_size = int(_opt(vision_cfg, "spatial_merge_size", 2))
        self.in_channels = int(_opt(vision_cfg, "in_channels", 3))
        self.window_size = int(_opt(vision_cfg, "window_size", 112))
        self.fullatt_block_indexes = list(
            _opt(vision_cfg, "fullatt_block_indexes", [7, 15, 23, 31])
        )
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen2_5_VisionPatchEmbed(
            patch_size=self.patch_size,
            temporal_patch_size=self.temporal_patch_size,
            in_channels=self.in_channels,
            embed_dim=self.hidden_size,
        )
        head_dim = self.hidden_size // self.num_heads
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(head_dim // 2)
        self.blocks = nn.ModuleList(
            [
                LongcatVisionBlock(
                    self.hidden_size, self.num_heads, self.intermediate_size
                )
                for _ in range(self.depth)
            ]
        )
        self._grid_cache: OrderedDict[
            Tuple[str, Optional[int], Tuple[Tuple[int, int, int], ...]],
            Tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                int,
                torch.Tensor,
                int,
            ],
        ] = OrderedDict()
        self._grid_cache_max_entries = 32

    def _apply(self, fn):
        super()._apply(fn)
        dim = (self.hidden_size // self.num_heads) // 2
        device = self.rotary_pos_emb.inv_freq.device
        with torch.inference_mode(False), torch.no_grad():
            self.rotary_pos_emb.inv_freq = 1.0 / (
                10000.0
                ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
            )
        self._grid_cache.clear()
        return self

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        pos_ids = []
        m = self.spatial_merge_size
        for t, h, w in grid_thw.tolist():
            t_i, h_i, w_i = int(t), int(h), int(w)
            hpos = (
                torch.arange(h_i, device=grid_thw.device)
                .unsqueeze(1)
                .expand(-1, w_i)
                .reshape(h_i // m, m, w_i // m, m)
                .permute(0, 2, 1, 3)
                .flatten()
            )
            wpos = (
                torch.arange(w_i, device=grid_thw.device)
                .unsqueeze(0)
                .expand(h_i, -1)
                .reshape(h_i // m, m, w_i // m, m)
                .permute(0, 2, 1, 3)
                .flatten()
            )
            pos_ids.append(torch.stack([hpos, wpos], dim=-1).repeat(t_i, 1))
        pos_cat = torch.cat(pos_ids, dim=0)
        max_grid = int(grid_thw[:, 1:].max().item())
        rope_full = self.rotary_pos_emb(max_grid)
        return rope_full[pos_cat].flatten(1)

    def get_window_index(
        self, grid_thw: torch.Tensor
    ) -> Tuple[torch.Tensor, List[int]]:
        window_index: List[torch.Tensor] = []
        cu_window_seqlens: List[int] = [0]
        window_index_id = 0
        vit_win = max(1, self.window_size // self.spatial_merge_size // self.patch_size)
        m = self.spatial_merge_size

        for grid_t, grid_h, grid_w in grid_thw.tolist():
            gt, gh, gw = int(grid_t), int(grid_h), int(grid_w)
            lh, lw = gh // m, gw // m
            index = torch.arange(gt * lh * lw, device=grid_thw.device).reshape(
                gt, lh, lw
            )
            pad_h = vit_win - lh % vit_win
            pad_w = vit_win - lw % vit_win
            nh = (lh + pad_h) // vit_win
            nw = (lw + pad_w) // vit_win
            padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
            padded = padded.reshape(gt, nh, vit_win, nw, vit_win).permute(0, 1, 3, 2, 4)
            padded = padded.reshape(gt, nh * nw, vit_win, vit_win)
            seqlens = (padded != -100).sum([2, 3]).reshape(-1)
            flat = padded.reshape(-1)
            window_index.append(flat[flat != -100] + window_index_id)
            cu_tmp = seqlens.cumsum(0) * self.spatial_merge_unit + cu_window_seqlens[-1]
            cu_window_seqlens.extend(cu_tmp.tolist())
            window_index_id += gt * lh * lw
        return torch.cat(window_index, dim=0), cu_window_seqlens

    def _get_cached_grid_data(
        self, grid_thw: torch.Tensor, target_device: torch.device
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        torch.Tensor,
        int,
    ]:
        thw_key = tuple(tuple(int(v) for v in row) for row in grid_thw.tolist())
        cache_key = (target_device.type, target_device.index, thw_key)
        cached = self._grid_cache[cache_key] if cache_key in self._grid_cache else None
        if cached is not None:
            self._grid_cache.move_to_end(cache_key)
            return cached

        with torch.inference_mode(False), torch.no_grad():
            grid_thw_dev = torch.tensor(
                thw_key, device=target_device, dtype=torch.int64
            )
            window_index, cu_window_seqlens = self.get_window_index(grid_thw_dev)
            reverse_indices = torch.argsort(window_index)

            rot_emb = self.rot_pos_emb(grid_thw_dev)
            seq_len = int(rot_emb.shape[0])
            rot_emb = rot_emb.reshape(
                seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
            )[window_index].reshape(seq_len, -1)
            rotary_pos_emb = torch.cat((rot_emb.float(), rot_emb.float()), dim=-1)

            cu_window_i32 = torch.unique_consecutive(
                torch.tensor(cu_window_seqlens, device=target_device, dtype=torch.int32)
            )
            max_win_seqlen = (
                int((cu_window_i32[1:] - cu_window_i32[:-1]).max().item())
                if cu_window_i32.numel() >= 2
                else 0
            )

            cu_full_i32 = torch.repeat_interleave(
                grid_thw_dev[:, 1] * grid_thw_dev[:, 2], grid_thw_dev[:, 0]
            ).cumsum(dim=0, dtype=torch.int32)
            cu_full_i32 = F.pad(cu_full_i32, (1, 0), value=0)
            max_full_seqlen = (
                int((cu_full_i32[1:] - cu_full_i32[:-1]).max().item())
                if cu_full_i32.numel() >= 2
                else 0
            )

        entry = (
            rotary_pos_emb,
            window_index,
            reverse_indices,
            cu_window_i32,
            max_win_seqlen,
            cu_full_i32,
            max_full_seqlen,
        )
        self._grid_cache[cache_key] = entry
        if len(self._grid_cache) > self._grid_cache_max_entries:
            self._grid_cache.popitem(last=False)
        return entry

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        use_fused: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden_states = self.patch_embed(pixel_values)
        seq_len = hidden_states.shape[0]
        if seq_len == 0:
            return hidden_states, grid_thw.new_empty((0,), dtype=torch.int64)

        (
            rotary_pos_emb,
            window_index,
            _,
            cu_window_i32,
            max_win_seqlen,
            cu_full_i32,
            max_full_seqlen,
        ) = self._get_cached_grid_data(grid_thw, hidden_states.device)

        hidden_states = hidden_states.reshape(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
        )[window_index].reshape(seq_len, -1)
        position_embeddings = (rotary_pos_emb.cos(), rotary_pos_emb.sin())

        for idx, blk in enumerate(self.blocks):
            if idx in self.fullatt_block_indexes:
                cu_now = cu_full_i32
                max_now = max_full_seqlen
            else:
                cu_now = cu_window_i32
                max_now = max_win_seqlen
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_now,
                position_embeddings=position_embeddings,
                max_seqlen=max_now,
                use_fused=use_fused,
            )

        return hidden_states, window_index


class LongcatVisionBridge(nn.Module):
    """Spatial patch merger matching ``model.visual_model.discrete_visualBridgeModel``."""

    def __init__(
        self,
        context_dim: int,
        out_hidden_size: int,
        spatial_merge_size: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = _LongcatRMSNorm(context_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, out_hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln_q(x).view(-1, self.hidden_size)
        return self.mlp(x)


class LongcatVisualCodebook(nn.Module):
    def __init__(self, codebook_size: int, codebook_dim: int) -> None:
        super().__init__()
        self.embed = nn.Parameter(
            torch.empty((codebook_size, codebook_dim), dtype=torch.float32)
        )

    def _apply(self, fn):
        fp32_embed = self.embed.data
        super()._apply(fn)
        # Keep codebook pinned to float32 across module-wide .to(bfloat16) calls.
        if not fp32_embed.is_meta and self.embed.data.device.type != "meta":
            self.embed.data = fp32_embed.to(
                device=self.embed.data.device, dtype=torch.float32
            )
        else:
            self.embed.data = self.embed.data.float()
        return self


class LongcatVisualQuantizer(nn.Module):
    """8-level Residual Vector Quantizer matching ``model.visual_model.visual_quantizer``."""

    def __init__(self, quant_cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.depth = int(_opt(quant_cfg, "depth", 8))
        self.codebook_size = int(_opt(quant_cfg, "codebook_size", 16384))
        self.codebook_dim = int(_opt(quant_cfg, "codebook_dim", 3584))
        in_channels = int(_opt(quant_cfg, "in_channels", self.codebook_dim))
        self.use_quant_conv = bool(_opt(quant_cfg, "quant_conv", True))
        if self.use_quant_conv:
            self.quant_conv = nn.Sequential(
                nn.LayerNorm(in_channels),
                nn.Linear(in_channels, in_channels),
                nn.GELU(),
                nn.Linear(in_channels, self.codebook_dim),
            )
        else:
            self.quant_conv = None
        self.codebook = LongcatVisualCodebook(self.codebook_size, self.codebook_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = (
            self.quant_conv(hidden_states)
            if self.quant_conv is not None
            else hidden_states
        )
        residual = x.float()
        codebook = self.codebook.embed.float()
        cb_sq = (codebook * codebook).sum(dim=-1).unsqueeze(0)  # [1, C]

        indices: List[torch.Tensor] = []
        for _ in range(self.depth):
            res_sq = (residual * residual).sum(dim=-1, keepdim=True)  # [N, 1]
            dist = res_sq + cb_sq - 2.0 * torch.matmul(residual, codebook.t())
            idx = dist.argmin(dim=-1)  # [N]
            indices.append(idx)
            residual = residual - F.embedding(idx, codebook)
        return torch.stack(indices, dim=-1)


class LongcatVisionTower(nn.Module):
    """Combined ViT encoder + spatial bridge + 8-level RVQ quantizer."""

    def __init__(self, vision_cfg: Dict[str, Any], quant_cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.encoder = LongcatVisionEncoder(vision_cfg)
        self.bridge = LongcatVisionBridge(
            context_dim=int(_opt(vision_cfg, "hidden_size", 1280)),
            out_hidden_size=int(_opt(vision_cfg, "out_hidden_size", 3584)),
            spatial_merge_size=int(_opt(vision_cfg, "spatial_merge_size", 2)),
        )
        self.quantizer = LongcatVisualQuantizer(quant_cfg)

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        encoded, _ = self.encoder(pixel_values, grid_thw)
        merged = self.bridge(encoded)
        if encoded.shape[0] == 0:
            return self.quantizer(merged)
        _, _, reverse_indices, _, _, _, _ = self.encoder._get_cached_grid_data(
            grid_thw, merged.device
        )
        merged = merged[reverse_indices, :]
        return self.quantizer(merged)


class LongcatVisualEmbeddingBridge(nn.Module):
    """RVQ index lookup + LayerNorm + SwiGLU MLP projecting back to LM hidden size."""

    def __init__(
        self,
        depth: int,
        codebook_size: int,
        hidden_size: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.depth = int(depth)
        self.codebook_size = int(codebook_size)
        self.hidden_size = int(hidden_size)
        self.eps = float(rms_norm_eps)

        self.embedding_layers = nn.ModuleList(
            [
                nn.Embedding(self.codebook_size, self.hidden_size)
                for _ in range(self.depth)
            ]
        )
        self.post_attention_layernorm = nn.LayerNorm(self.hidden_size, eps=self.eps)
        self.gate_proj = nn.Linear(self.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, self.hidden_size, bias=False)
        self._stacked_embed_cache: Optional[torch.Tensor] = None

    def get_stacked_embeds(self) -> torch.Tensor:
        if self._stacked_embed_cache is None:
            self._stacked_embed_cache = torch.stack(
                [layer.weight for layer in self.embedding_layers], dim=0
            ).contiguous()
        return self._stacked_embed_cache

    def invalidate_cache(self) -> None:
        self._stacked_embed_cache = None

    def forward(self, rvq_indices: torch.Tensor) -> torch.Tensor:
        if rvq_indices.shape[0] == 0:
            return self.gate_proj.weight.new_empty((0, self.hidden_size))
        from rtp_llm.models_py.modules.longcat._vision_bridge_triton import (
            fused_rvq_embed_layernorm,
        )

        stacked = self.get_stacked_embeds()
        normed, residual = fused_rvq_embed_layernorm(
            rvq_indices,
            stacked,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.bias,
            eps=self.eps,
        )
        normed = normed.to(self.gate_proj.weight.dtype)
        mlp_out = self.down_proj(F.silu(self.gate_proj(normed)) * self.up_proj(normed))
        return residual.to(mlp_out.dtype) + mlp_out


def map_longcat_vision_ckpt_key(ckpt_key: str) -> Optional[str]:
    """Map a HuggingFace LongCat-VL checkpoint tensor name to ``LongcatVLImageEmbedding`` param name."""
    if ckpt_key.startswith("model.visual_model.discrete_visualModel."):
        sub = ckpt_key[len("model.visual_model.discrete_visualModel.") :]
        sub = sub.replace(".attn.qkv.", ".attn.qkv_proj.")
        return f"vision_tower.encoder.{sub}"
    if ckpt_key.startswith("model.visual_model.discrete_visualBridgeModel."):
        sub = ckpt_key[len("model.visual_model.discrete_visualBridgeModel.") :]
        return f"vision_tower.bridge.{sub}"
    if ckpt_key.startswith("model.visual_model.visual_quantizer."):
        sub = ckpt_key[len("model.visual_model.visual_quantizer.") :]
        if "embed_ema" in sub or "cluster_size_ema" in sub or "codebook_used" in sub:
            return None
        if "quantize.codebooks.0.embed" in sub:
            return "vision_tower.quantizer.codebook.embed"
        if "quantize.codebooks." in sub:
            return None
        return f"vision_tower.quantizer.{sub}"
    if ckpt_key.startswith("model.visual_bridge_model.embedding_layers."):
        sub = ckpt_key[len("model.visual_bridge_model.") :]
        return f"visual_embedding_bridge.{sub}"
    if ckpt_key.startswith("model.visual_bridge_model.transformer_block."):
        sub = ckpt_key[len("model.visual_bridge_model.transformer_block.") :]
        if sub.startswith("mlp."):
            sub = sub[len("mlp.") :]
        return f"visual_embedding_bridge.{sub}"
    return None


def load_longcat_vision_weights_from_dir(
    vision_tower: Optional[LongcatVisionTower],
    visual_embedding_bridge: Optional[LongcatVisualEmbeddingBridge],
    ckpt_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
) -> int:
    """Load real or mini LongCat-VL vision weights directly from safetensors shards."""
    from safetensors import safe_open

    index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
    shard_paths: List[str] = []
    if os.path.exists(index_path):
        with open(index_path) as f:
            wm = _opt(json.load(f), "weight_map", {})
        shard_names = sorted({fn for k, fn in wm.items() if "visual" in k})
        shard_paths = [os.path.join(ckpt_path, fn) for fn in shard_names]
    else:
        for fn in sorted(os.listdir(ckpt_path)):
            if fn.endswith(".safetensors"):
                shard_paths.append(os.path.join(ckpt_path, fn))

    params: Dict[str, nn.Parameter] = {}
    if vision_tower is not None:
        for k, p in vision_tower.named_parameters():
            params[f"vision_tower.{k}"] = p
    if visual_embedding_bridge is not None:
        for k, p in visual_embedding_bridge.named_parameters():
            params[f"visual_embedding_bridge.{k}"] = p

    loaded = 0
    for spath in shard_paths:
        with safe_open(spath, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                target_name = map_longcat_vision_ckpt_key(k)
                if target_name is None or target_name not in params:
                    continue
                p = params[target_name]
                t = sf.get_tensor(k)
                if target_name == "vision_tower.quantizer.codebook.embed":
                    if t.shape[0] > p.shape[0]:
                        t = t[: p.shape[0]]
                    p.data = t.to(device=device, dtype=torch.float32).contiguous()
                else:
                    p.data = (
                        t.reshape(p.shape).to(device=device, dtype=dtype).contiguous()
                    )
                loaded += 1
    if visual_embedding_bridge is not None:
        visual_embedding_bridge.invalidate_cache()
    return loaded


class LongcatVLImageEmbedding(ImageEmbeddingInterface):
    """Top-level LongCat-2.5 ViT + RVQ + Embedding Bridge wrapper for RTP-LLM."""

    def __init__(self, mm_related_params) -> None:
        cfg = mm_related_params.config or {}
        vision_cfg = _opt(cfg, "vision_config") or {}
        video_cfg = _opt(cfg, "video_config") or {}
        quant_cfg = _opt(cfg, "quantizer_config") or {}
        bridge_cfg = _opt(cfg, "bridge_config") or {}

        self.vision_tower = LongcatVisionTower(vision_cfg, quant_cfg)
        depth = int(_opt(quant_cfg, "depth", 8))
        codebook_size = int(_opt(quant_cfg, "codebook_size", 16384))
        lm_hidden = int(_opt(cfg, "hidden_size", 8192))
        bridge_inter = int(
            _opt(
                bridge_cfg,
                "intermediate_size",
                _opt(vision_cfg, "bridge_intermediate_size", 16384),
            )
        )
        rms_eps = float(_opt(cfg, "rms_norm_eps", 1e-5))
        self.visual_embedding_bridge = LongcatVisualEmbeddingBridge(
            depth=depth,
            codebook_size=codebook_size,
            hidden_size=lm_hidden,
            intermediate_size=bridge_inter,
            rms_norm_eps=rms_eps,
        )
        self.image_processor = self._build_processor(
            vision_cfg, {}, default_min_pixels=50176, default_max_pixels=3211264
        )
        self.video_processor = (
            self._build_processor(
                video_cfg,
                vision_cfg,
                default_min_pixels=100352,
                default_max_pixels=150528,
            )
            if video_cfg
            else self.image_processor
        )

    @staticmethod
    def _build_processor(
        primary_cfg: Dict[str, Any],
        fallback_cfg: Dict[str, Any],
        default_min_pixels: int,
        default_max_pixels: int,
    ) -> LongcatImageProcessor:
        def pick(key: str, default: Any = None) -> Any:
            val = _opt(primary_cfg, key)
            if val is not None:
                return val
            val = _opt(fallback_cfg, key)
            return default if val is None else val

        return LongcatImageProcessor(
            patch_size=int(pick("patch_size", 14)),
            temporal_patch_size=int(pick("temporal_patch_size", 2)),
            spatial_merge_size=int(pick("spatial_merge_size", 2)),
            min_pixels=int(pick("min_pixels", default_min_pixels)),
            max_pixels=int(pick("max_pixels", default_max_pixels)),
            image_mean=pick("image_mean"),
            image_std=pick("image_std"),
        )

    @property
    def _data_type(self):
        return self.vision_tower.encoder.patch_embed.proj.weight.dtype

    @property
    def _device(self):
        return self.vision_tower.encoder.patch_embed.proj.weight.device

    def parameters(self, recurse: bool = True):
        yield from self.vision_tower.parameters(recurse=recurse)
        yield from self.visual_embedding_bridge.parameters(recurse=recurse)

    def _embed_items(
        self,
        items: Sequence[Any],
        process_fn: Callable[[Any], Tuple[torch.Tensor, torch.Tensor, int]],
    ) -> List[torch.Tensor]:
        if len(items) == 0:
            return []
        device = self._device
        dtype = self._data_type
        pixels_list = []
        thw_list = []
        counts = []
        for item in items:
            pix, thw, n_tok = process_fn(item)
            pixels_list.append(pix)
            thw_list.append(thw)
            counts.append(n_tok)

        pixel_values = torch.cat(pixels_list, dim=0).to(device=device, dtype=dtype)
        grid_thw = torch.cat(thw_list, dim=0).to(device=device)
        rvq_indices = self.vision_tower(pixel_values, grid_thw)
        embeds = self.visual_embedding_bridge(rvq_indices)
        return list(torch.split(embeds, counts, dim=0))

    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput],
        vit_config: VitConfig,
        **kwargs,
    ) -> Any:
        assert len(mm_inputs) == 1
        mm_input = mm_inputs[0]
        ext = _url_extension(mm_input.url)
        is_video = (mm_input.mm_type == MMUrlType.VIDEO) or (ext in _VIDEO_EXTENSIONS)
        if is_video:
            data = get_bytes_io_from_url(
                mm_input.url,
                vit_config.download_headers,
                max_file_size_kb=vit_config.mm_video_max_file_size_kb,
            )
            return _decode_video_frames(
                data,
                ext,
                mm_input.mm_preprocess_config,
                url=mm_input.url,
            )

        data = get_bytes_io_from_url(
            mm_input.url,
            vit_config.download_headers,
            max_file_size_kb=vit_config.mm_image_max_file_size_kb,
        )
        data.seek(0)
        img = Image.open(data)
        try:
            n_frames = int(img.n_frames)
        except AttributeError:
            n_frames = 1
        if mm_input.mm_type == MMUrlType.DEFAULT and n_frames > 1:
            return _extract_pil_frames(img, mm_input.mm_preprocess_config)
        return img.convert("RGB")

    @torch.inference_mode()
    def image_embedding(self, images: List[Image.Image]) -> List[torch.Tensor]:
        return self._embed_items(images, self.image_processor.process_image)

    @torch.inference_mode()
    def video_embedding(
        self, videos: List[Sequence[Image.Image]]
    ) -> List[torch.Tensor]:
        return self._embed_items(videos, self.video_processor.process_video)

    @torch.inference_mode()
    def embedding(
        self, data: Any, mm_type: MMUrlType = MMUrlType.DEFAULT, **kwargs
    ) -> Tuple[torch.Tensor, None]:
        match data:
            case list() | tuple():
                return self.video_embedding([data])[0], None
            case _:
                if mm_type == MMUrlType.VIDEO:
                    return self.video_embedding([[data, data]])[0], None
                return self.image_embedding([data])[0], None

    @torch.inference_mode()
    def batched_embedding(
        self, data_list: List[Any], mm_types: List[MMUrlType], **kwargs
    ) -> List[Tuple[torch.Tensor, None]]:
        if len(data_list) == 0:
            return []
        device = self._device
        dtype = self._data_type
        pixels_list: List[torch.Tensor] = []
        thw_list: List[torch.Tensor] = []
        counts: List[int] = []
        for data, mm_type in zip(data_list, mm_types):
            match data:
                case list() | tuple():
                    pix, thw, n_tok = self.video_processor.process_video(list(data))
                case _:
                    if mm_type == MMUrlType.VIDEO:
                        pix, thw, n_tok = self.video_processor.process_video(
                            [data, data]
                        )
                    else:
                        pix, thw, n_tok = self.image_processor.process_image(data)
            pixels_list.append(pix)
            thw_list.append(thw)
            counts.append(n_tok)

        pixel_values = torch.cat(pixels_list, dim=0).to(device=device, dtype=dtype)
        grid_thw = torch.cat(thw_list, dim=0).to(device=device)
        rvq_indices = self.vision_tower(pixel_values, grid_thw)
        embeds = self.visual_embedding_bridge(rvq_indices)
        return [(emb, None) for emb in torch.split(embeds, counts, dim=0)]
