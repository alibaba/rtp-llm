"""Exact Inkling-2 image processor port.

Implements the upstream Inkling-2 preprocessing contract with zero
approximation:

1. Transparent images (RGBA / LA / PA / palette with transparency) are
   alpha-composited onto an 8x8 checkerboard with light=204 and dark=153 using
   rounded integer blending ``((rgb * alpha + bg * (255 - alpha) + 127) // 255)``.
2. Optional request-level resize (disabled by default to match
   ``processor_config.json``) respects ``max_pixels`` / ``min_pixels`` /
   ``max_long_side_pixel`` while preserving aspect ratio, or explicit
   ``resized_height`` / ``resized_width``.
3. Right- and bottom-padding to a multiple of ``patch_size * spatial_merge_size``
   (default 40x40) filled with ``-1.0`` on the ``0..255`` scale.
4. Rescaling by ``1/255.0`` and normalizing with ``mean=0.5, std=0.5`` (so
   ``0..255`` maps to ``[-1.0, 1.0]`` and ``-1.0`` padding maps to
   ``-1.0 - 2.0 / 255.0``).
5. Tiling into ``(num_image_tokens, tile_h, tile_w, 3)`` patches in raster
   order along with ``image_grid_thw = [1, rows, cols]``.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as tvF

DEFAULT_PATCH_SIZE = 20
DEFAULT_SPATIAL_MERGE_SIZE = 2
DEFAULT_TILE_SIZE = DEFAULT_PATCH_SIZE * DEFAULT_SPATIAL_MERGE_SIZE  # 40
DEFAULT_RESCALE_FACTOR = 1.0 / 255.0
DEFAULT_IMAGE_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
DEFAULT_IMAGE_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)
DEFAULT_PAD_FILL_VALUE = -1.0
CHECKERBOARD_BLOCK_SIZE = 8
CHECKERBOARD_LIGHT = 204
CHECKERBOARD_DARK = 153
DEFAULT_IMAGE_TOKEN = "<|unused_200054|>"
DEFAULT_IMAGE_TOKEN_ID = 200054

ImageInputType = Union[Image.Image, torch.Tensor, np.ndarray]


@dataclass(frozen=True)
class Inkling2ImageProcessorConfig:
    """Immutable, picklable preprocessing configuration for Inkling-2."""

    patch_size: int = DEFAULT_PATCH_SIZE
    spatial_merge_size: int = DEFAULT_SPATIAL_MERGE_SIZE
    tile_height: int = DEFAULT_TILE_SIZE
    tile_width: int = DEFAULT_TILE_SIZE
    do_convert_rgb: bool = True
    do_rescale: bool = True
    rescale_factor: float = DEFAULT_RESCALE_FACTOR
    do_normalize: bool = True
    image_mean: Tuple[float, float, float] = DEFAULT_IMAGE_MEAN
    image_std: Tuple[float, float, float] = DEFAULT_IMAGE_STD
    pad_fill_value: float = DEFAULT_PAD_FILL_VALUE
    max_pixels: Optional[int] = None
    min_pixels: Optional[int] = None
    max_long_side_pixel: Optional[int] = None
    image_token: str = DEFAULT_IMAGE_TOKEN
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID

    def __post_init__(self) -> None:
        if self.patch_size <= 0 or self.spatial_merge_size <= 0:
            raise ValueError(
                f"patch_size ({self.patch_size}) and spatial_merge_size "
                f"({self.spatial_merge_size}) must be positive"
            )
        expected_tile = self.patch_size * self.spatial_merge_size
        if self.tile_height != expected_tile or self.tile_width != expected_tile:
            raise ValueError(
                f"tile size ({self.tile_height}, {self.tile_width}) must equal "
                f"patch_size * spatial_merge_size ({expected_tile})"
            )

    @classmethod
    def from_dict(
        cls,
        processor_dict: Optional[Dict[str, Any]] = None,
        vision_config: Optional[Dict[str, Any]] = None,
    ) -> "Inkling2ImageProcessorConfig":
        def _opt(mapping: Dict[str, Any], key: str, default: Any = None) -> Any:
            return mapping[key] if key in mapping else default

        proc = dict(processor_dict or {})
        match _opt(proc, "image_processor"):
            case dict() as nested_proc:
                image_proc = dict(nested_proc)
            case _:
                image_proc = proc
        image_token = _opt(proc, "image_token", DEFAULT_IMAGE_TOKEN)

        vcfg = dict(vision_config or {})
        patch_size = int(
            _opt(
                vcfg, "native_patch_size", _opt(vcfg, "patch_size", DEFAULT_PATCH_SIZE)
            )
        )
        merge_size = int(
            _opt(
                vcfg,
                "adapter_merge_size",
                _opt(vcfg, "spatial_merge_size", DEFAULT_SPATIAL_MERGE_SIZE),
            )
        )
        default_tile = patch_size * merge_size
        size_cfg = _opt(image_proc, "size") or {}
        tile_height = int(_opt(size_cfg, "height", default_tile))
        tile_width = int(_opt(size_cfg, "width", default_tile))

        mean_raw = _opt(image_proc, "image_mean", DEFAULT_IMAGE_MEAN)
        std_raw = _opt(image_proc, "image_std", DEFAULT_IMAGE_STD)
        mean = tuple(float(x) for x in mean_raw)
        std = tuple(float(x) for x in std_raw)
        if len(mean) != 3 or len(std) != 3:
            raise ValueError(
                f"Expected 3-channel image_mean/image_std, got {mean!r} and {std!r}"
            )

        max_pixels = _opt(image_proc, "max_pixels")
        min_pixels = _opt(image_proc, "min_pixels")
        max_long_side = _opt(image_proc, "max_long_side_pixel")

        return cls(
            patch_size=patch_size,
            spatial_merge_size=merge_size,
            tile_height=tile_height,
            tile_width=tile_width,
            do_convert_rgb=bool(_opt(image_proc, "do_convert_rgb", True)),
            do_rescale=bool(_opt(image_proc, "do_rescale", True)),
            rescale_factor=float(
                _opt(image_proc, "rescale_factor", DEFAULT_RESCALE_FACTOR)
            ),
            do_normalize=bool(_opt(image_proc, "do_normalize", True)),
            image_mean=mean,  # type: ignore[arg-type]
            image_std=std,  # type: ignore[arg-type]
            pad_fill_value=float(
                _opt(image_proc, "pad_fill_value", DEFAULT_PAD_FILL_VALUE)
            ),
            max_pixels=int(max_pixels) if max_pixels is not None else None,
            min_pixels=int(min_pixels) if min_pixels is not None else None,
            max_long_side_pixel=(
                int(max_long_side) if max_long_side is not None else None
            ),
            image_token=str(image_token),
            image_token_id=int(
                _opt(
                    proc,
                    "image_token_id",
                    _opt(vcfg, "image_token_id", DEFAULT_IMAGE_TOKEN_ID),
                )
            ),
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Optional[str],
        vision_config: Optional[Dict[str, Any]] = None,
    ) -> "Inkling2ImageProcessorConfig":
        proc_dict: Dict[str, Any] = {}
        if ckpt_path:
            for filename in ("processor_config.json", "preprocessor_config.json"):
                path = os.path.join(ckpt_path, filename)
                if os.path.isfile(path):
                    with open(path, "r", encoding="utf-8") as reader:
                        proc_dict = json.load(reader)
                    break
        return cls.from_dict(proc_dict, vision_config)


def composite_rgba_on_checkerboard(rgba: torch.Tensor) -> torch.Tensor:
    """Alpha-composite a ``(4, H, W)`` uint8 tensor onto an 8x8 checkerboard.

    Matches ``Inkling2ImageProcessor.convert_to_rgb`` bit-for-bit:
    checkerboard cells alternate 204 and 153 on an 8x8 pixel grid, with
    rounded integer compositing ``((rgb * alpha + bg * (255 - alpha) + 127) // 255)``.
    """
    if rgba.ndim != 3 or rgba.shape[0] != 4:
        raise ValueError(
            f"Expected RGBA tensor of shape (4, H, W), got {tuple(rgba.shape)}"
        )
    height, width = rgba.shape[-2:]
    rows = torch.arange(height, device=rgba.device)[:, None] // CHECKERBOARD_BLOCK_SIZE
    columns = (
        torch.arange(width, device=rgba.device)[None, :] // CHECKERBOARD_BLOCK_SIZE
    )
    background = torch.where(
        (rows + columns) % 2 == 0, CHECKERBOARD_LIGHT, CHECKERBOARD_DARK
    )
    rgba_i32 = rgba.to(torch.int32)
    alpha = rgba_i32[3:4]
    composited = (rgba_i32[:3] * alpha + background * (255 - alpha) + 127) // 255
    return composited.to(torch.uint8)


def _pil_has_transparency(image: Image.Image) -> bool:
    try:
        if image.has_transparency_data:
            return True
    except AttributeError:
        pass
    if image.mode in ("RGBA", "LA", "PA"):
        return True
    return image.mode == "P" and "transparency" in image.info


def _ndarray_to_chw_tensor(arr: np.ndarray) -> torch.Tensor:
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(arr))
    return tensor.permute(2, 0, 1) if arr.shape[2] in (1, 3, 4) else tensor


def _tensor_to_chw(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3:
        raise ValueError(
            f"Expected 2D or 3D image tensor, got shape {tuple(tensor.shape)}"
        )
    if tensor.shape[0] not in (1, 3, 4) and tensor.shape[-1] in (1, 3, 4):
        return tensor.permute(2, 0, 1)
    return tensor


def to_rgb_chw_tensor(
    image: ImageInputType,
    do_convert_rgb: bool = True,
) -> torch.Tensor:
    """Convert PIL Image / ndarray / tensor into a 3-channel ``(3, H, W)`` tensor."""
    match image:
        case Image.Image():
            if do_convert_rgb:
                converted = image.convert(
                    "RGBA" if _pil_has_transparency(image) else "RGB"
                )
                tensor = tvF.pil_to_tensor(converted)
            else:
                tensor = tvF.pil_to_tensor(image)
        case np.ndarray():
            tensor = _ndarray_to_chw_tensor(image)
        case torch.Tensor():
            tensor = _tensor_to_chw(image)
        case _:
            raise TypeError(f"Unsupported image input type: {type(image).__name__}")

    channels = tensor.shape[0]
    if do_convert_rgb:
        if channels == 4:
            tensor = composite_rgba_on_checkerboard(tensor)
        elif channels == 1:
            tensor = tensor.expand(3, -1, -1).contiguous()
        elif channels != 3:
            raise ValueError(f"Unsupported image channel count: {channels}")
    return tensor.contiguous()


def _positive_int(value: Optional[int]) -> Optional[int]:
    return int(value) if value is not None and value > 0 else None


def _compute_resized_hw(
    height: int,
    width: int,
    *,
    resized_height: Optional[int] = None,
    resized_width: Optional[int] = None,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
    max_long_side_pixel: Optional[int] = None,
) -> Tuple[int, int]:
    """Compute target ``(height, width)`` when explicit resize bounds are set.

    When all resize constraints are unset / non-positive (the default Inkling-2
    behavior), returns the original ``(height, width)`` unchanged.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({height}, {width})")

    rh, rw = _positive_int(resized_height), _positive_int(resized_width)
    if rh is not None and rw is not None:
        return rh, rw

    target_h, target_w = height, width
    max_long = _positive_int(max_long_side_pixel)
    if max_long is not None and max(target_h, target_w) > max_long:
        scale = max_long / float(max(target_h, target_w))
        target_h = max(1, int(round(target_h * scale)))
        target_w = max(1, int(round(target_w * scale)))

    max_px = _positive_int(max_pixels)
    if max_px is not None and target_h * target_w > max_px:
        scale = math.sqrt(max_px / float(target_h * target_w))
        target_h = max(1, int(math.floor(target_h * scale)))
        target_w = max(1, int(math.floor(target_w * scale)))

    min_px = _positive_int(min_pixels)
    if min_px is not None and target_h * target_w < min_px:
        scale = math.sqrt(min_px / float(target_h * target_w))
        target_h = max(1, int(math.ceil(target_h * scale)))
        target_w = max(1, int(math.ceil(target_w * scale)))

    return target_h, target_w


def unfold_token_patches_to_native(
    pixel_values: torch.Tensor,
    patch_size: int = DEFAULT_PATCH_SIZE,
    spatial_merge_size: int = DEFAULT_SPATIAL_MERGE_SIZE,
) -> torch.Tensor:
    """Unfold ``(N_tok, tile_h, tile_w, C)`` tiles into ``(N_tok * m^2, p * p * C)`` native patches.

    Patches are ordered in merge-block-major order ``(tok, mh, mw)`` with
    channels-last pixel layout ``(ph, pw, C)`` matching
    ``Inkling2VisionEmbeddings.patch_embedding`` ``[1024, 1200]``.
    """
    tile_size = patch_size * spatial_merge_size
    if (
        pixel_values.ndim != 4
        or pixel_values.shape[1] != tile_size
        or pixel_values.shape[2] != tile_size
    ):
        raise ValueError(
            f"Expected pixel_values of shape (N_tok, {tile_size}, {tile_size}, C), "
            f"got {tuple(pixel_values.shape)}"
        )
    channels = pixel_values.shape[-1]
    patches = pixel_values.reshape(
        -1, spatial_merge_size, patch_size, spatial_merge_size, patch_size, channels
    ).transpose(2, 3)
    return patches.reshape(-1, patch_size * patch_size * channels)


class Inkling2ImageProcessor:
    """Pure-PyTorch exact port of HuggingFace ``Inkling2ImageProcessor``."""

    def __init__(
        self,
        config: Optional[Inkling2ImageProcessorConfig] = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = (
                Inkling2ImageProcessorConfig.from_dict(kwargs)
                if kwargs
                else Inkling2ImageProcessorConfig()
            )
        self.config = config

    @property
    def patch_size(self) -> int:
        return self.config.patch_size

    @property
    def spatial_merge_size(self) -> int:
        return self.config.spatial_merge_size

    @property
    def tile_height(self) -> int:
        return self.config.tile_height

    @property
    def tile_width(self) -> int:
        return self.config.tile_width

    def count_image_tokens(self, height: int, width: int) -> Tuple[int, int, int]:
        """Return ``(rows, cols, rows * cols)`` merged visual tokens for ``(H, W)``."""
        if height <= 0 or width <= 0:
            raise ValueError(
                f"Image dimensions must be positive, got ({height}, {width})"
            )
        rows = math.ceil(height / self.tile_height)
        cols = math.ceil(width / self.tile_width)
        return rows, cols, rows * cols

    def _rescale_and_normalize(self, image: torch.Tensor) -> torch.Tensor:
        """Apply fused rescale + normalize matching HF ``BaseImageProcessorFast``."""
        cfg = self.config
        img = image.to(torch.float32)
        if cfg.do_normalize:
            mean = torch.tensor(
                cfg.image_mean, dtype=torch.float32, device=img.device
            ).view(3, 1, 1)
            std = torch.tensor(
                cfg.image_std, dtype=torch.float32, device=img.device
            ).view(3, 1, 1)
            if cfg.do_rescale:
                mean = mean / cfg.rescale_factor
                std = std / cfg.rescale_factor
            return (img - mean) / std
        if cfg.do_rescale:
            return img * cfg.rescale_factor
        return img

    def preprocess_one(
        self,
        image: ImageInputType,
        *,
        resized_height: Optional[int] = None,
        resized_width: Optional[int] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        max_long_side_pixel: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Preprocess a single image into ``(pixel_values, image_grid_thw)``.

        Returns:
            pixel_values: float32 tensor of shape ``(rows * cols, 40, 40, 3)``
                with values in ``[-1, 1]`` (padded pixels at ``-1 - 2/255``).
            image_grid_thw: int64 tensor of shape ``(1, 3)`` containing
                ``[[1, rows, cols]]``.
        """
        cfg = self.config
        tensor = to_rgb_chw_tensor(image, do_convert_rgb=cfg.do_convert_rgb)
        channels, height, width = tensor.shape

        eff_min_pixels = (
            min_pixels
            if (min_pixels is not None and min_pixels > 0)
            else cfg.min_pixels
        )
        eff_max_pixels = (
            max_pixels
            if (max_pixels is not None and max_pixels > 0)
            else cfg.max_pixels
        )
        eff_max_long = (
            max_long_side_pixel
            if (max_long_side_pixel is not None and max_long_side_pixel > 0)
            else cfg.max_long_side_pixel
        )
        target_h, target_w = _compute_resized_hw(
            height,
            width,
            resized_height=resized_height,
            resized_width=resized_width,
            min_pixels=eff_min_pixels,
            max_pixels=eff_max_pixels,
            max_long_side_pixel=eff_max_long,
        )
        if (target_h, target_w) != (height, width):
            tensor = tvF.resize(
                tensor,
                [target_h, target_w],
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
            height, width = target_h, target_w

        rows, cols, _ = self.count_image_tokens(height, width)
        pad_h = rows * self.tile_height - height
        pad_w = cols * self.tile_width - width

        img = tensor.to(torch.float32)
        if pad_h > 0 or pad_w > 0:
            # Pad right and bottom ONLY with fill_value=-1.0 on the 0..255 scale.
            img = F.pad(
                img, (0, pad_w, 0, pad_h), mode="constant", value=cfg.pad_fill_value
            )

        img = self._rescale_and_normalize(img)
        patches = (
            img.reshape(channels, rows, self.tile_height, cols, self.tile_width)
            .permute(1, 3, 2, 4, 0)
            .flatten(0, 1)
            .contiguous()
        )
        grid_thw = torch.tensor([[1, rows, cols]], dtype=torch.int64)
        return patches, grid_thw

    def preprocess(
        self,
        images: Union[ImageInputType, Sequence[ImageInputType]],
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """Preprocess one or more images into batched ``pixel_values`` & ``image_grid_thw``."""
        match images:
            case Image.Image() | torch.Tensor() | np.ndarray():
                image_list: Sequence[ImageInputType] = [images]
            case _:
                image_list = list(images)

        if not image_list:
            return {
                "pixel_values": torch.empty(
                    (0, self.tile_height, self.tile_width, 3), dtype=torch.float32
                ),
                "image_grid_thw": torch.empty((0, 3), dtype=torch.int64),
            }

        patches_list: List[torch.Tensor] = []
        grids_list: List[torch.Tensor] = []
        for img in image_list:
            patches, grid = self.preprocess_one(img, **kwargs)
            patches_list.append(patches)
            grids_list.append(grid)

        return {
            "pixel_values": torch.cat(patches_list, dim=0),
            "image_grid_thw": torch.cat(grids_list, dim=0),
        }

    def __call__(
        self,
        images: Union[ImageInputType, Sequence[ImageInputType]],
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        return self.preprocess(images, **kwargs)


__all__ = [
    "CHECKERBOARD_BLOCK_SIZE",
    "CHECKERBOARD_DARK",
    "CHECKERBOARD_LIGHT",
    "DEFAULT_IMAGE_MEAN",
    "DEFAULT_IMAGE_STD",
    "DEFAULT_IMAGE_TOKEN",
    "DEFAULT_IMAGE_TOKEN_ID",
    "DEFAULT_PAD_FILL_VALUE",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_RESCALE_FACTOR",
    "DEFAULT_SPATIAL_MERGE_SIZE",
    "DEFAULT_TILE_SIZE",
    "Inkling2ImageProcessor",
    "Inkling2ImageProcessorConfig",
    "composite_rgba_on_checkerboard",
    "to_rgb_chw_tensor",
    "unfold_token_patches_to_native",
]
