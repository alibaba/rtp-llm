"""Hy4-flash (hy_v4_flash) image and video preprocessing.

Transcribed from the HunYuan Hy4-flash reference processors (transformers PR
#50903 @ c2ec850):

- image ``smart_resize``: image_processing_hy_v4_flash.py:58-84 (PIL twin
  image_processing_pil_hy_v4_flash.py:55-81). Aspect-preserving resize to a
  ``factor`` (patch_size * merge_size = 32) multiple, bounded by
  ``min_pixels`` / ``max_pixels``.
- the resize resample is BICUBIC regardless of the shipped ``resample=1``
  (image_processing_hy_v4_flash.py:147-174 hardcodes BICUBIC).
- image patchify: image_processing_hy_v4_flash.py:176-209 (PIL twin
  image_processing_pil_hy_v4_flash.py:165-200). Patch tokens are in PLAIN
  ROW-MAJOR order over the (grid_h, grid_w) patch grid with per-token layout
  (C, temporal_patch_size, patch, patch) — NOT Qwen2-VL's merge-block-major
  order.
- video frame sampling: video_processing_hy_v4_flash.py:127-173. Uniform
  sampling of ``fps`` frames per second (metadata fps fallback 24), clamped
  to [min_frames, max_frames] and the total frame count; frames are never
  padded up.
- video resize budget: video_processing_hy_v4_flash.py:343-380. Per frame the
  token cost is ``rows * (cols + 1)`` merged patches (one newline token per
  merged row), the whole clip stays inside ``max_pixels`` and each frame
  inside the per-frame pixel cap; frames are never upscaled.
- video patchify: video_processing_hy_v4_flash.py:202-235. Per-frame
  row-major order; temporal_patch_size = 1, so frames never mix and no frame
  padding ever happens.
- token accounting: processing_hy_v4_flash.py:110-113 —
  ``_num_frame_tokens = (grid_h // merge) * (grid_w // merge + 1)``; a video
  contributes ``grid_t`` frame blocks.

Normalization follows the SHIPPED processor_config.json of the Hy4-flash
checkpoints: image_mean = image_std = [0.5, 0.5, 0.5] for BOTH image and video
(overriding the reference class defaults, which are CLIP stats for images and
IMAGENET stats for video — the model was trained and served with 0.5/0.5).
The same file sets image min_pixels 4096 / max_pixels 4194304, the video clip
budget 61440000, fps 2, max_frames 2048 and min_frames 2. The shipped
``video_max_image_size: 1024`` key is NOT consumed by the reference (the class
reads ``max_image_size["longest_edge"]`` in PIXELS, default 1024 * 1024), so
the per-frame cap keeps the class default of 1024 * 1024 pixels.

Resize uses torchvision BICUBIC with antialias on the uint8 decode, matching
the shipped TorchvisionBackend numerics (image_processing_hy_v4_flash.py is
the primary reference; the PIL twin applies an equivalent kernel).
"""

import hashlib
import io
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Annotated, Dict, Optional, Tuple, Union

import numpy as np
import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    ValidationError,
    WrapValidator,
    field_validator,
)

if TYPE_CHECKING:
    from rtp_llm.config.py_config_modules import MMPreprocessConfig

from PIL import Image, ImageFile
from pillow_heif import register_heif_opener

try:
    from decord import VideoReader, cpu
except ModuleNotFoundError:
    VideoReader = None
    cpu = None

try:
    import av
except ModuleNotFoundError:
    av = None
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvF

ImageFile.LOAD_TRUNCATED_IMAGES = True
register_heif_opener()

# Token ids from the shipped config.json (HYV4FlashConfig defaults,
# configuration_hy_v4_flash.py:330-331).
DEFAULT_IMAGE_TOKEN_ID = 120120
DEFAULT_VIDEO_TOKEN_ID = 120124
DEFAULT_IMAGE_START_TOKEN_ID = 120118
DEFAULT_IMAGE_END_TOKEN_ID = 120119
DEFAULT_IMAGE_NEWLINE_TOKEN_ID = 120121
DEFAULT_VIDEO_START_TOKEN_ID = 120122
DEFAULT_VIDEO_END_TOKEN_ID = 120123


@dataclass(frozen=True)
class Hy4ProcessorConfig:
    """Frozen preprocessing contract; ``identity`` keys the embedding cache.

    Defaults are the SHIPPED served values (processor_config.json of the
    Hy4-flash checkpoints), not the reference class defaults: min/max pixels
    4096/4194304 for images, 61440000 clip budget for video, fps 2,
    max_frames 2048, mean/std 0.5.
    """

    # vision geometry (vision_config of config.json)
    patch_size: int = 16
    merge_size: int = 2
    temporal_patch_size: int = 1

    # image sizing (shipped processor_config.json image_processor)
    image_min_pixels: int = 4096
    image_max_pixels: int = 4194304

    # video sizing (shipped processor_config.json video_processor)
    video_min_pixels: int = 16384
    video_max_pixels: int = 61440000
    video_fps: float = 2.0
    video_min_frames: int = 2
    video_max_frames: int = 2048
    # HYV4FlashVideoProcessor.max_image_size class default, in pixels per frame
    # (video_processing_hy_v4_flash.py:119); the shipped
    # "video_max_image_size" json key is a different, unconsumed name.
    video_max_image_pixels: int = 1024 * 1024

    # normalization (shipped processor_config.json, both processors)
    image_mean: Tuple[float, ...] = (0.5, 0.5, 0.5)
    image_std: Tuple[float, ...] = (0.5, 0.5, 0.5)

    # multimodal token ids (config.json top level)
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID
    video_token_id: int = DEFAULT_VIDEO_TOKEN_ID
    image_start_token_id: int = DEFAULT_IMAGE_START_TOKEN_ID
    image_end_token_id: int = DEFAULT_IMAGE_END_TOKEN_ID
    image_newline_token_id: int = DEFAULT_IMAGE_NEWLINE_TOKEN_ID
    video_start_token_id: int = DEFAULT_VIDEO_START_TOKEN_ID
    video_end_token_id: int = DEFAULT_VIDEO_END_TOKEN_ID

    @property
    def factor(self) -> int:
        """Merged patch edge in pixels; every resized dimension is its multiple."""
        return self.patch_size * self.merge_size

    @classmethod
    def from_model_config(
        cls, vision_config: Optional[dict], text_config: Optional[dict]
    ) -> "Hy4ProcessorConfig":
        """Build the config from the stashed ``hy4_config`` dictionaries.

        Geometry comes from ``vision_config`` (the vision tower is the truth),
        token ids from ``text_config`` (the merged top-level config.json dict
        that models/hy4flash/desc.py stashes), pixel budgets from the shipped
        defaults.
        """
        vision = vision_config or {}
        text = text_config or {}

        def _vision_int(key: str, default: int) -> int:
            value = vision[key] if key in vision else None
            return int(value) if value is not None else default

        def _text_int(key: str, default: int) -> int:
            value = text[key] if key in text else None
            return int(value) if value is not None else default

        return cls(
            patch_size=_vision_int("patch_size", 16),
            merge_size=_vision_int("spatial_merge_size", 2),
            temporal_patch_size=_vision_int("temporal_patch_size", 1),
            image_token_id=_text_int("image_token_id", DEFAULT_IMAGE_TOKEN_ID),
            video_token_id=_text_int("video_token_id", DEFAULT_VIDEO_TOKEN_ID),
            image_start_token_id=_text_int(
                "image_start_token_id", DEFAULT_IMAGE_START_TOKEN_ID
            ),
            image_end_token_id=_text_int(
                "image_end_token_id", DEFAULT_IMAGE_END_TOKEN_ID
            ),
            image_newline_token_id=_text_int(
                "image_newline_token_id", DEFAULT_IMAGE_NEWLINE_TOKEN_ID
            ),
            video_start_token_id=_text_int(
                "video_start_token_id", DEFAULT_VIDEO_START_TOKEN_ID
            ),
            video_end_token_id=_text_int(
                "video_end_token_id", DEFAULT_VIDEO_END_TOKEN_ID
            ),
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Optional[str],
        vision_config: Optional[dict],
        text_config: Optional[dict],
    ) -> "Hy4ProcessorConfig":
        """Overlay the checkpoint's processor_config.json on the model config.

        Only the served pixel/frame budgets and normalization stats are taken
        from the json; geometry stays bound to ``vision_config`` so the
        processor and the tower can never drift apart.
        """
        base = cls.from_model_config(vision_config, text_config)
        if not ckpt_path:
            return base
        path = os.path.join(ckpt_path, "processor_config.json")
        if not os.path.isfile(path):
            return base
        with open(path, encoding="utf-8") as reader:
            raw = json.load(reader)
        parsed = _ProcessorConfigJsonSchema.model_validate(raw)
        image = parsed.image_processor
        video = parsed.video_processor

        overrides = {}
        if image.min_pixels is not None:
            overrides["image_min_pixels"] = image.min_pixels
        if image.max_pixels is not None:
            overrides["image_max_pixels"] = image.max_pixels
        if image.image_mean is not None:
            overrides["image_mean"] = image.image_mean
        if image.image_std is not None:
            overrides["image_std"] = image.image_std
        if video.min_pixels is not None:
            overrides["video_min_pixels"] = video.min_pixels
        if video.max_pixels is not None:
            overrides["video_max_pixels"] = video.max_pixels
        if video.fps is not None:
            overrides["video_fps"] = float(video.fps)
        if video.min_frames is not None:
            overrides["video_min_frames"] = video.min_frames
        if video.max_frames is not None:
            overrides["video_max_frames"] = video.max_frames
        if video.image_mean is not None:
            overrides["image_mean"] = video.image_mean
        if video.image_std is not None:
            overrides["image_std"] = video.image_std
        return replace(base, **overrides)

    @property
    def identity(self) -> str:
        """Content hash of the whole preprocessing contract."""
        payload = asdict(self)
        payload["image_mean"] = list(self.image_mean)
        payload["image_std"] = list(self.image_std)
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()


def _fallback_invalid_json_field(value, handler):
    try:
        return handler(value)
    except ValidationError:
        return None


_OptStrictInt = Annotated[
    Optional[StrictInt], WrapValidator(_fallback_invalid_json_field)
]
_OptStrictNum = Annotated[
    Optional[Union[StrictInt, StrictFloat]], WrapValidator(_fallback_invalid_json_field)
]
_OptMeanStd = Annotated[
    Optional[Tuple[float, float, float]], WrapValidator(_fallback_invalid_json_field)
]


class _ImageProcessorJsonSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    min_pixels: _OptStrictInt = None
    max_pixels: _OptStrictInt = None
    image_mean: _OptMeanStd = None
    image_std: _OptMeanStd = None


class _VideoProcessorJsonSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    min_pixels: _OptStrictInt = None
    max_pixels: _OptStrictInt = None
    fps: _OptStrictNum = None
    min_frames: _OptStrictInt = None
    max_frames: _OptStrictInt = None
    image_mean: _OptMeanStd = None
    image_std: _OptMeanStd = None


class _ProcessorConfigJsonSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    image_processor: _ImageProcessorJsonSchema = Field(
        default_factory=_ImageProcessorJsonSchema
    )
    video_processor: _VideoProcessorJsonSchema = Field(
        default_factory=_VideoProcessorJsonSchema
    )

    @field_validator("image_processor", "video_processor", mode="before")
    @classmethod
    def _coerce_null_section(cls, value):
        return {} if value is None else value


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 4096,
    max_pixels: int = 4194304,
) -> Tuple[int, int]:
    """image_processing_hy_v4_flash.py:58-84.

    Both dimensions become multiples of ``factor``, the pixel count stays
    within [min_pixels, max_pixels] and the aspect ratio is preserved as
    closely as possible. Python ``round`` (banker's rounding) is load-bearing:
    the reference rounds half-to-even.
    """
    if (
        min(height, width, factor) <= 0
        or min_pixels <= 0
        or max_pixels < min_pixels
    ):
        raise ValueError(
            "smart_resize requires positive dimensions/factor and "
            f"0 < min_pixels <= max_pixels (got height={height}, width={width}, "
            f"factor={factor}, min={min_pixels}, max={max_pixels})"
        )
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return h_bar, w_bar


def smart_resize_video(
    frame_height: int,
    frame_width: int,
    num_frames: int,
    *,
    factor: int,
    max_pixels: int,
    max_image_size: int,
) -> Tuple[int, int]:
    """video_processing_hy_v4_flash.py:343-380 (the served static method).

    Largest aligned (height, width) such that ``num_frames * rows * (cols+1)``
    stays inside the visual token budget (``max_pixels`` in pixels, one
    newline token per merged row) and each frame inside ``max_image_size``
    pixels. Never upscales; idempotent on its own output.
    """
    if (
        min(num_frames, frame_height, frame_width, factor, max_pixels, max_image_size)
        <= 0
    ):
        raise ValueError(
            "Video dimensions, resize factor, and pixel budgets must be positive."
        )
    if max(frame_height, frame_width) / min(frame_height, frame_width) > 200:
        ratio = max(frame_height, frame_width) / min(frame_height, frame_width)
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {ratio}")
    max_rows = max(1, frame_height // factor)
    max_cols = max(1, frame_width // factor)
    visual_budget = max_pixels // (factor * factor)
    for rows in range(max_rows, 0, -1):
        low_cols = 1 if rows == 1 else max(1, frame_width * rows // frame_height)
        high_cols = min(
            max_cols, max(1, -(-frame_width * (rows + 1) // frame_height) - 1)
        )
        budget_cols = (
            visual_budget // (num_frames * rows) - 1 if visual_budget > 0 else 0
        )
        cap_cols = max_image_size // (factor * factor * rows)
        cols = min(high_cols, budget_cols, cap_cols)
        if cols >= low_cols:
            return rows * factor, cols * factor
    return factor, factor


def get_image_grid(
    height: int, width: int, config: Hy4ProcessorConfig
) -> Tuple[int, int]:
    """image_processing_hy_v4_flash.py:268-297 (grid planning without an image)."""
    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=config.factor,
        min_pixels=config.image_min_pixels,
        max_pixels=config.image_max_pixels,
    )
    return resized_height // config.patch_size, resized_width // config.patch_size


def num_frame_tokens(grid_h: int, grid_w: int, merge_size: int = 2) -> int:
    """processing_hy_v4_flash.py:110-113: one newline token per merged row."""
    return (grid_h // merge_size) * (grid_w // merge_size + 1)


def num_media_tokens(grid_t: int, grid_h: int, grid_w: int, merge_size: int = 2) -> int:
    """Placeholder tokens a whole image (t=1) or video (t=grid_t) expands to."""
    return grid_t * num_frame_tokens(grid_h, grid_w, merge_size)


def _resize_and_normalize(
    values: torch.Tensor, config: Hy4ProcessorConfig
) -> torch.Tensor:
    """rescale 1/255 then (x - mean) / std on the resized uint8 decode."""
    values = values.float().div_(255.0)
    mean = torch.tensor(config.image_mean, dtype=values.dtype).view(-1, 1, 1)
    std = torch.tensor(config.image_std, dtype=values.dtype).view(-1, 1, 1)
    return (values - mean) / std


def _decode_to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL RGB image to a (C, H, W) uint8 tensor."""
    return (
        torch.from_numpy(np.asarray(image, dtype=np.uint8))
        .permute(2, 0, 1)
        .contiguous()
    )


def _resize_image(
    values: torch.Tensor, resized_height: int, resized_width: int
) -> torch.Tensor:
    """TorchvisionBackend resize with hardcoded BICUBIC (147-174)."""
    return tvF.resize(
        values,
        [resized_height, resized_width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )


def preprocess_image(
    image: Image.Image,
    config: Hy4ProcessorConfig,
    *,
    min_pixels: int = -1,
    max_pixels: int = -1,
    target_height: int = -1,
    target_width: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Image -> (pixel_values (grid_h * grid_w, patch_dim) float32, grid [[1, gh, gw]]).

    Order follows image_processing_hy_v4_flash.py:211-266: RGB convert ->
    smart_resize (BICUBIC) -> rescale -> normalize -> patchify (row-major).
    ``target_height``/``target_width`` replace the decoded geometry for
    planning only (qwen3_vl_mixin.py:96-113 request semantics); negative
    values keep the decoded geometry.
    """
    image = image.convert("RGB")
    height, width = image.height, image.width
    if target_height > 0 and target_width > 0:
        height, width = target_height, target_width
    if min_pixels <= 0:
        min_pixels = config.image_min_pixels
    if max_pixels <= 0:
        max_pixels = config.image_max_pixels
    else:
        max_pixels = min(int(max_pixels), int(config.image_max_pixels))
    min_pixels = min(int(min_pixels), int(max_pixels))
    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=config.factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    values = _resize_image(_decode_to_tensor(image), resized_height, resized_width)
    if values.shape[-2:] != (resized_height, resized_width):
        raise RuntimeError(
            f"resize produced {tuple(values.shape[-2:])}, "
            f"expected {(resized_height, resized_width)}"
        )
    values = _resize_and_normalize(values, config)
    patch = config.patch_size
    merge = config.merge_size
    temporal_patch_size = config.temporal_patch_size
    channel, resized_height, resized_width = values.shape
    grid_h, grid_w = resized_height // patch, resized_width // patch
    if grid_h < merge or grid_w < merge:
        raise ValueError(
            f"image grid {grid_h}x{grid_w} smaller than one merged patch {merge}x{merge}"
        )
    # image_processing_pil_hy_v4_flash.py:178-199: (C, gh//m, m, P, gw//m, m, P)
    # -> (gh//m, m, gw//m, m, C, P, P): plain row-major over the patch grid.
    patches = values.reshape(
        channel, grid_h // merge, merge, patch, grid_w // merge, merge, patch
    ).permute(1, 2, 4, 5, 0, 3, 6)
    # temporal broadcast sits between C and patch height (PIL twin 190-194).
    patches = patches.unsqueeze(5).expand(
        -1, -1, -1, -1, -1, temporal_patch_size, -1, -1
    )
    pixel_values = patches.reshape(
        grid_h * grid_w, channel * temporal_patch_size * patch * patch
    )
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    return pixel_values, grid_thw


def sample_frame_indices(
    total_frames: int,
    video_fps: float,
    config: Hy4ProcessorConfig,
    *,
    fps: float = -1.0,
    min_frames: int = -1,
    max_frames: int = -1,
) -> np.ndarray:
    """video_processing_hy_v4_flash.py:127-173: uniform sampling at target fps.

    ``num_frames = int(total / metadata_fps * fps)`` clamped to
    [min_frames, max_frames] and the total; indices are linspace-rounded.
    A missing/invalid metadata fps falls back to 24 like the reference.
    """
    target_fps = fps if fps > 0 else config.video_fps
    minimum = min_frames if min_frames > 0 else config.video_min_frames
    maximum = max_frames if max_frames > 0 else config.video_max_frames
    if video_fps is None or video_fps <= 0:
        video_fps = 24.0
    num_frames = int(total_frames / video_fps * target_fps)
    num_frames = min(max(num_frames, minimum), maximum, total_frames)
    if num_frames < 1:
        raise ValueError(
            f"cannot sample a positive frame count from {total_frames} frames"
        )
    return np.linspace(0, total_frames - 1, num_frames).round().astype(int)


def load_video_bytes(
    data: io.BytesIO,
    config: Hy4ProcessorConfig,
    mm_preprocess_config: "Optional[MMPreprocessConfig]" = None,
) -> torch.Tensor:
    """Decode raw video bytes into a (T, C, H, W) uint8 frame tensor.

    ``data`` is the BytesIO payload from
    ``rtp_llm.multimodal.multimodal_util.get_bytes_io_from_url``; frames are
    sampled with ``sample_frame_indices`` honoring the request's
    fps/min_frames/max_frames overrides. Uses ``decord`` when installed and
    falls back to ``av`` (PyAV) otherwise.
    """
    data.seek(0)
    configs = mm_preprocess_config
    if configs is not None:
        fps_cfg = configs.fps
        min_cfg = configs.min_frames
        max_cfg = configs.max_frames
    else:
        fps_cfg = -1
        min_cfg = -1
        max_cfg = -1
    target_fps = float(fps_cfg) if fps_cfg is not None else -1.0
    min_frames = int(min_cfg) if min_cfg is not None else -1
    max_frames = int(max_cfg) if max_cfg is not None else -1

    if VideoReader is not None:
        reader = VideoReader(data, ctx=cpu(0), num_threads=1)
        try:
            total_frames = len(reader)
            video_fps = reader.get_avg_fps()
            indices = sample_frame_indices(
                total_frames,
                float(video_fps) if video_fps else 0.0,
                config,
                fps=target_fps,
                min_frames=min_frames,
                max_frames=max_frames,
            )
            frames = reader.get_batch(indices).asnumpy()
        finally:
            del reader
    elif av is not None:
        with av.open(data) as container:
            video_streams = container.streams.video
            if not video_streams:
                raise ValueError("video container has no video stream")
            stream = video_streams[0]
            rate = stream.average_rate or stream.base_rate
            video_fps = float(rate) if rate else 0.0
            try:
                stream_frames = int(stream.frames or 0)
            except AttributeError:
                stream_frames = 0
            total_frames = stream_frames
            if total_frames <= 0:
                total_frames = sum(1 for _ in container.decode(video=0))
                data.seek(0)
            if total_frames <= 0:
                raise ValueError("video container has no decodable frames")
            indices = sample_frame_indices(
                total_frames,
                video_fps,
                config,
                fps=target_fps,
                min_frames=min_frames,
                max_frames=max_frames,
            )
            idx_list = [int(i) for i in indices.tolist()]
            target_set = set(idx_list)
            max_idx = max(idx_list)
            sampled_frames: Dict[int, np.ndarray] = {}

            def _collect_targets(src_container) -> None:
                for idx, frame in enumerate(src_container.decode(video=0)):
                    if idx in target_set:
                        sampled_frames[idx] = frame.to_ndarray(format="rgb24")
                    if idx >= max_idx:
                        break

            if stream_frames <= 0:
                with av.open(data) as reopen_container:
                    _collect_targets(reopen_container)
            else:
                _collect_targets(container)
                if len(sampled_frames) < len(target_set):
                    # Header stream.frames overestimated actual stream length: recount cleanly.
                    data.seek(0)
                    with av.open(data) as probe_container:
                        actual_total = sum(1 for _ in probe_container.decode(video=0))
                    if actual_total <= 0:
                        raise ValueError("video container has no decodable frames")
                    indices = sample_frame_indices(
                        actual_total,
                        video_fps,
                        config,
                        fps=target_fps,
                        min_frames=min_frames,
                        max_frames=max_frames,
                    )
                    idx_list = [int(i) for i in indices.tolist()]
                    target_set = set(idx_list)
                    max_idx = max(idx_list)
                    sampled_frames.clear()
                    data.seek(0)
                    with av.open(data) as retry_container:
                        _collect_targets(retry_container)

            frames = np.stack([sampled_frames[i] for i in idx_list], axis=0)
    else:
        raise ImportError(
            "decord or av is required for Hy4-flash video processing. "
            "Install one of them with `pip install decord` or `pip install av`."
        )
    # (T, H, W, C) uint8 -> (T, C, H, W) uint8
    return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()


def preprocess_video(
    frames: torch.Tensor, config: Hy4ProcessorConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(T, C, H, W) uint8 frames -> (pixel_values (t*gh*gw, patch_dim) f32, grid [[t, gh, gw]]).

    video_processing_hy_v4_flash.py:237-293: clip-budget resize (BICUBIC,
    never upscales) -> rescale -> normalize -> per-frame row-major patchify
    (202-235). temporal_patch_size = 1, so no frame padding ever happens.
    """
    num_frames, channel, height, width = frames.shape
    resized_height, resized_width = smart_resize_video(
        height,
        width,
        num_frames,
        factor=config.factor,
        max_pixels=config.video_max_pixels,
        max_image_size=config.video_max_image_pixels,
    )
    frames = tvF.resize(
        frames,
        [resized_height, resized_width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    values = frames.float().div_(255.0)
    mean = torch.tensor(config.image_mean, dtype=values.dtype).view(1, -1, 1, 1)
    std = torch.tensor(config.image_std, dtype=values.dtype).view(1, -1, 1, 1)
    values = (values - mean) / std

    patch = config.patch_size
    merge = config.merge_size
    temporal_patch_size = config.temporal_patch_size
    num_frames, channel, resized_height, resized_width = values.shape
    if temporal_patch_size != 1:
        pad = -num_frames % temporal_patch_size
        if pad:
            # REF pads by repeating the last frame (video_processing_
            # hy_v4_flash.py:210-212) on its 5-D (B, T, C, H, W) layout —
            # videos[:, -1:].expand(-1, pad, -1, -1, -1), cat dim=1 (the
            # temporal axis). This module carries the 4-D (T, C, H, W)
            # layout: repeat the last frame on dim 0 instead. The original
            # transcription kept the 5-D indexing and axis, which crashed
            # on every tps != 1 pad (found by the REF-pinned processor
            # test, 2026-11-20; production tps=1 was unaffected).
            values = torch.cat((values, values[-1:].expand(pad, -1, -1, -1)), dim=0)
            num_frames += pad
    grid_t = num_frames // temporal_patch_size
    grid_h, grid_w = resized_height // patch, resized_width // patch
    if grid_h < merge or grid_w < merge:
        raise ValueError(
            f"video grid {grid_h}x{grid_w} smaller than one merged patch {merge}x{merge}"
        )
    # video_processing_hy_v4_flash.py:216-235: (gt, tps, C, gh//m, m, P, gw//m, m, P)
    # -> (gt, gh//m, m, gw//m, m, C, tps, P, P): row-major within each frame.
    patches = values.reshape(
        grid_t,
        temporal_patch_size,
        channel,
        grid_h // merge,
        merge,
        patch,
        grid_w // merge,
        merge,
        patch,
    ).permute(0, 3, 4, 6, 7, 2, 1, 5, 8)
    pixel_values = patches.reshape(
        grid_t * grid_h * grid_w, channel * temporal_patch_size * patch * patch
    )
    grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)
    return pixel_values, grid_thw


__all__ = [
    "Hy4ProcessorConfig",
    "get_image_grid",
    "load_video_bytes",
    "num_frame_tokens",
    "num_media_tokens",
    "preprocess_image",
    "preprocess_video",
    "sample_frame_indices",
    "smart_resize",
    "smart_resize_video",
]
