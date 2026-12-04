"""Hy4-flash multimodal CPU unit tests: image/video processor, merger numerics,
3D M-RoPE position ids, engine M-RoPE text continuation, and token accounting.

Numerical oracles transcribe the reference processors and model
(transformers PR #50903 @ c2ec850) plus the C++ engine MROPE assembler.
Runs strictly on CPU with synthetic images and tiny seeded random weights.
"""

import itertools
import json
import math
import os
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvF_v1
from torchvision.transforms.v2 import functional as tvF_v2

from rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_processor import (
    Hy4ProcessorConfig,
    get_image_grid,
    num_frame_tokens,
    num_media_tokens,
    preprocess_image,
    preprocess_video,
    sample_frame_indices,
    smart_resize,
    smart_resize_video,
)
from rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision import (
    Hy4FlashVisionEmbedding,
    Hy4VisionAttention,
    Hy4VisionPatchMerger,
)

# --------------------------------------------------------------------------
# Reference transcriptions (verbatim math, REF line ranges in each docstring)
# --------------------------------------------------------------------------


def _ref_smart_resize(
    height, width, factor=28, min_pixels=56 * 56, max_pixels=14 * 14 * 4 * 1280
):
    """image_processing_hy_v4_flash.py:58-84 (REF default args kept verbatim;
    tests always pass the served factor/min/max explicitly)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _ref_video_smart_resize(
    frame_height, frame_width, num_frames, *, factor, max_pixels, max_image_size
):
    """video_processing_hy_v4_flash.py:343-380 (the served static method)."""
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


def _ref_patchify(images, patch_size, merge_size, temporal_patch_size):
    """image_processing_hy_v4_flash.py:176-209 (batch dim kept, REF spelling)."""
    batch_size, channel, resized_height, resized_width = images.shape
    grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
    patches = images.reshape(
        batch_size,
        channel,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # Flatten patches in row-major order in comparison to Qwen
    patches = patches.permute(0, 2, 3, 5, 6, 1, 4, 7)

    flatten_patches = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(
            batch_size,
            grid_h * grid_w,
            channel * temporal_patch_size * patch_size * patch_size,
        )
    )

    return flatten_patches, grid_h, grid_w


def _ref_video_patchify(videos, patch_size, merge_size, temporal_patch_size):
    """video_processing_hy_v4_flash.py:202-235 (5-D REF layout, batch 1)."""
    batch_size, num_frames, channel, resized_height, resized_width = videos.shape
    if pad := -num_frames % temporal_patch_size:
        videos = torch.cat((videos, videos[:, -1:].expand(-1, pad, -1, -1, -1)), dim=1)
        num_frames += pad

    grid_t = num_frames // temporal_patch_size
    grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
    patches = videos.view(
        batch_size,
        grid_t,
        temporal_patch_size,
        channel,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # Key difference: row-major order within each merged block, as in the image processor
    patches = patches.permute(0, 1, 4, 5, 7, 8, 3, 2, 6, 9)
    flatten_patches = patches.reshape(
        batch_size,
        grid_t * grid_h * grid_w,
        channel * temporal_patch_size * patch_size * patch_size,
    )
    return flatten_patches, grid_t, grid_h, grid_w


def _ref_sample_frames(total_num_frames, fps, metadata_fps, min_frames, max_frames):
    """video_processing_hy_v4_flash.py:154-173 (the fps branch of sample_frames)."""
    if metadata_fps is None:
        metadata_fps = 24
    num_frames = int(total_num_frames / metadata_fps * fps)
    num_frames = min(max(num_frames, min_frames), max_frames, total_num_frames)
    indices = np.linspace(0, total_num_frames - 1, num_frames).round().astype(int)
    return indices


def _ref_num_frame_tokens(grid_h, grid_w, merge_size):
    """processing_hy_v4_flash.py:110-113 (One extra newline token per merged row)."""
    return (grid_h // merge_size) * (grid_w // merge_size + 1)


def _ref_get_number_of_image_patches(
    height, width, min_pixels, max_pixels, patch_size, merge_size
):
    """image_processing_hy_v4_flash.py:268-297 (grid planning without an image)."""
    factor = patch_size * merge_size
    resized_height, resized_width = _ref_smart_resize(
        height, width, factor, min_pixels=min_pixels, max_pixels=max_pixels
    )
    return resized_height // patch_size, resized_width // patch_size


def _ref_resize(image_tensor, resized_height, resized_width):
    """image_processing_hy_v4_flash.py:147-174: dynamic smart resize, hardcoded
    BICUBIC through the v2 torchvision functional (the module under test uses
    the v1 functional with the same BICUBIC + antialias kernel)."""
    return tvF_v2.resize(
        image_tensor,
        [resized_height, resized_width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )


def _ref_rescale_and_normalize(values, mean, std):
    """image_processing_hy_v4_flash.py:246-248 rescale_and_normalize call:
    /255 then (x - mean) / std, applied after the resize (231-239)."""
    values = values.float() / 255.0
    mean = torch.tensor(mean, dtype=values.dtype).view(1, -1, 1, 1)
    std = torch.tensor(std, dtype=values.dtype).view(1, -1, 1, 1)
    return (values - mean) / std


def _ref_preprocess_image(image, config):
    """image_processing_hy_v4_flash.py:211-266 _preprocess chain for one image:
    RGB -> resize (147-174) -> rescale/normalize -> patchify (176-209)."""
    image = image.convert("RGB")
    height, width = image.height, image.width
    resized_height, resized_width = _ref_smart_resize(
        height,
        width,
        factor=config.factor,
        min_pixels=config.image_min_pixels,
        max_pixels=config.image_max_pixels,
    )
    decoded = (
        torch.from_numpy(np.asarray(image, dtype=np.uint8))
        .permute(2, 0, 1)
        .contiguous()
    )
    values = _ref_resize(decoded.unsqueeze(0), resized_height, resized_width)
    values = _ref_rescale_and_normalize(values, config.image_mean, config.image_std)
    patches, grid_h, grid_w = _ref_patchify(
        values, config.patch_size, config.merge_size, config.temporal_patch_size
    )
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    return patches.squeeze(0), grid_thw


def _ref_preprocess_video(frames, config):
    """video_processing_hy_v4_flash.py:237-293 _preprocess chain for one clip:
    clip-budget resize (175-200 -> smart_resize 343-380) -> rescale/normalize
    (273-275) -> video patchify (202-235)."""
    num_frames, channel, height, width = frames.shape
    resized_height, resized_width = _ref_video_smart_resize(
        height,
        width,
        num_frames,
        factor=config.factor,
        max_pixels=config.video_max_pixels,
        max_image_size=config.video_max_image_pixels,
    )
    videos = frames.unsqueeze(0)  # REF stacks clips on a leading batch axis
    videos = _ref_resize(videos, resized_height, resized_width)
    values = _ref_rescale_and_normalize(videos, config.image_mean, config.image_std)
    patches, grid_t, grid_h, grid_w = _ref_video_patchify(
        values, config.patch_size, config.merge_size, config.temporal_patch_size
    )
    grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)
    return patches.squeeze(0), grid_thw


def _arange_image(height, width, offset=0):
    """Synthetic RGB PIL image (deepseek_v41_processor_test.py image_data precedent)."""
    values = (
        (
            np.arange(width * height * 3, dtype=np.uint32).reshape(height, width, 3)
            + offset
        )
        % 256
    ).astype(np.uint8)
    return Image.fromarray(values, "RGB")


def _module_mirror_resized_normalized(image, config):
    """Same decode/resize/rescale/normalize ops as the module under test (used
    only for the first-principles row-major patch-slice assertions, where the
    oracle must be the module's own v1 kernel, not the REF v2 one)."""
    resized_height, resized_width = _ref_smart_resize(
        image.height,
        image.width,
        factor=config.factor,
        min_pixels=config.image_min_pixels,
        max_pixels=config.image_max_pixels,
    )
    decoded = (
        torch.from_numpy(np.asarray(image, dtype=np.uint8))
        .permute(2, 0, 1)
        .contiguous()
    )
    values = tvF_v1.resize(
        decoded,
        [resized_height, resized_width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    values = values.float().div_(255.0)
    mean = torch.tensor(config.image_mean, dtype=values.dtype).view(-1, 1, 1)
    std = torch.tensor(config.image_std, dtype=values.dtype).view(-1, 1, 1)
    return (values - mean) / std


class Hy4SmartResizeTest(unittest.TestCase):
    FACTOR = 32  # patch 16 * merge 2 of the shipped config
    MIN_PIXELS = 4096
    MAX_PIXELS = 4194304

    def test_smart_resize_reference_table_and_boundaries(self):
        # Hand-derived boundary table (config defaults factor=32, min=4096,
        # max=4194304). (80, 80) pins Python round's banker's rounding:
        # round(80/32) == round(2.5) == 2 -> 64.
        table = [
            ((64, 96), (64, 96)),  # already in-budget multiples: identity
            ((80, 80), (64, 64)),  # banker's rounding on the 2.5 half
            ((100, 100), (96, 96)),  # round(3.125) == 3
            ((4096, 4096), (2048, 2048)),  # max_pixels branch, beta == 2
            ((32, 32), (64, 64)),  # min_pixels branch upscale
            ((8, 8), (64, 64)),  # round(0.25) == 0 -> min branch from zero
        ]
        for (height, width), expected in table:
            with self.subTest(shape=(height, width)):
                got = smart_resize(
                    height,
                    width,
                    factor=self.FACTOR,
                    min_pixels=self.MIN_PIXELS,
                    max_pixels=self.MAX_PIXELS,
                )
                self.assertEqual(got, expected)
                self.assertEqual(
                    _ref_smart_resize(
                        height,
                        width,
                        factor=self.FACTOR,
                        min_pixels=self.MIN_PIXELS,
                        max_pixels=self.MAX_PIXELS,
                    ),
                    expected,
                )
                resized_h, resized_w = got
                self.assertEqual(resized_h % self.FACTOR, 0)
                self.assertEqual(resized_w % self.FACTOR, 0)
                self.assertGreaterEqual(resized_h * resized_w, self.MIN_PIXELS)
                self.assertLessEqual(resized_h * resized_w, self.MAX_PIXELS)

    def test_smart_resize_rejects_extreme_aspect(self):
        for target in (smart_resize, _ref_smart_resize):
            with self.assertRaises(ValueError):
                target(
                    1,
                    201,
                    factor=self.FACTOR,
                    min_pixels=self.MIN_PIXELS,
                    max_pixels=self.MAX_PIXELS,
                )


class Hy4GridPlanningTest(unittest.TestCase):
    def test_get_image_grid_matches_reference_planning(self):
        config = Hy4ProcessorConfig()
        table = [
            (32, 32, (4, 4)),
            (64, 96, (4, 6)),
            (1024, 1024, (64, 64)),
            (544, 977, (34, 62)),  # non-aligned size: 544 x 992 after planning
        ]
        for height, width, expected in table:
            with self.subTest(shape=(height, width)):
                self.assertEqual(get_image_grid(height, width, config), expected)
                self.assertEqual(
                    _ref_get_number_of_image_patches(
                        height,
                        width,
                        min_pixels=config.image_min_pixels,
                        max_pixels=config.image_max_pixels,
                        patch_size=config.patch_size,
                        merge_size=config.merge_size,
                    ),
                    expected,
                )

        # Custom config (patch 16, merge 2) with a raised min budget: the
        # 32x32 image is planned up to 128x128 -> grid (8, 8).
        raised = replace(config, image_min_pixels=16384)
        self.assertEqual(get_image_grid(32, 32, raised), (8, 8))
        self.assertEqual(
            _ref_get_number_of_image_patches(
                32,
                32,
                min_pixels=16384,
                max_pixels=raised.image_max_pixels,
                patch_size=16,
                merge_size=2,
            ),
            (8, 8),
        )
        # Custom geometry patch 8 / merge 2 (factor 16): 32x32 -> 64x64 -> (8, 8).
        small_patch = replace(config, patch_size=8)
        self.assertEqual(get_image_grid(32, 32, small_patch), (8, 8))
        self.assertEqual(
            _ref_get_number_of_image_patches(
                32,
                32,
                min_pixels=small_patch.image_min_pixels,
                max_pixels=small_patch.image_max_pixels,
                patch_size=8,
                merge_size=2,
            ),
            (8, 8),
        )

    def test_num_frame_tokens_newline_accounting(self):
        # REF _num_frame_tokens: one newline token per merged row.
        for (grid_h, grid_w), expected in [((4, 6), 8), ((2, 2), 2), ((4, 4), 6)]:
            with self.subTest(grid=(grid_h, grid_w)):
                self.assertEqual(num_frame_tokens(grid_h, grid_w), expected)
                self.assertEqual(_ref_num_frame_tokens(grid_h, grid_w, 2), expected)
                merged_rows = grid_h // 2
                merged_cols = grid_w // 2
                # Every merged row carries exactly one newline token (P).
                self.assertEqual(
                    num_frame_tokens(grid_h, grid_w) - merged_rows * merged_cols,
                    merged_rows,
                )
        # REF replace_video_token counts grid_t frame blocks
        # (processing_hy_v4_flash.py:48-51).
        self.assertEqual(num_media_tokens(1, 4, 6), 8)
        self.assertEqual(num_media_tokens(3, 4, 4), 3 * 6)


class Hy4PreprocessImageTest(unittest.TestCase):
    def test_preprocess_image_matches_reference_transcription(self):
        config = Hy4ProcessorConfig()
        image = _arange_image(64, 96)
        pixel_values, grid_thw = preprocess_image(image, config)
        ref_values, ref_grid = _ref_preprocess_image(image, config)

        self.assertEqual(tuple(pixel_values.shape), (24, 768))
        self.assertEqual(grid_thw.tolist(), [[1, 4, 6]])
        self.assertEqual(grid_thw.dtype, torch.long)
        self.assertEqual(ref_grid.tolist(), [[1, 4, 6]])
        # v1 (module) vs v2 (REF transcription) BICUBIC+antialias share the
        # kernel in one build; 1e-6 absorbs the rescale-order ulps.
        torch.testing.assert_close(pixel_values, ref_values, atol=1e-6, rtol=1e-6)

    def test_preprocess_image_constant_and_row_major_first_principles(self):
        config = Hy4ProcessorConfig()

        # Constant image: BICUBIC preserves constants, so every normalized
        # pixel equals (c / 255 - 0.5) / 0.5 (32x32 upscales to 64x64, min
        # branch; grid (4, 4)).
        constant = Image.fromarray(np.full((32, 32, 3), 137, dtype=np.uint8), "RGB")
        pixel_values, grid_thw = preprocess_image(constant, config)
        self.assertEqual(grid_thw.tolist(), [[1, 4, 4]])
        expected = (137 / 255.0 - 0.5) / 0.5
        torch.testing.assert_close(
            pixel_values, torch.full_like(pixel_values, expected), atol=1e-5, rtol=1e-5
        )

        # Row-major patch order: token 1 is the RIGHT neighbor of token 0
        # (image_processing_hy_v4_flash.py:196 "Flatten patches in row-major
        # order in comparison to Qwen"), not the block below it.
        image = _arange_image(32, 32)
        pixel_values, grid_thw = preprocess_image(image, config)
        self.assertEqual(grid_thw.tolist(), [[1, 4, 4]])
        normalized = _module_mirror_resized_normalized(image, config)
        patch = config.patch_size
        self.assertTrue(
            torch.equal(pixel_values[0], normalized[:, 0:patch, 0:patch].flatten())
        )
        self.assertTrue(
            torch.equal(
                pixel_values[1], normalized[:, 0:patch, patch : 2 * patch].flatten()
            )
        )
        # Anti-Qwen2-VL merge-block-major guard: the below block differs.
        self.assertFalse(
            torch.equal(
                pixel_values[1], normalized[:, patch : 2 * patch, 0:patch].flatten()
            )
        )

    def test_preprocess_image_request_overrides_and_submerge_guard(self):
        config = Hy4ProcessorConfig()

        # min_pixels override: 1024 budget keeps 32x32 at 32x32 -> grid (2, 2).
        pixel_values, grid_thw = preprocess_image(
            _arange_image(32, 32), config, min_pixels=1024
        )
        self.assertEqual(grid_thw.tolist(), [[1, 2, 2]])
        self.assertEqual(tuple(pixel_values.shape), (4, 768))

        # target_height/target_width replace the decoded geometry for planning:
        # a 32x32 image planned at 64x96 -> grid (4, 6), resized to 64x96.
        pixel_values, grid_thw = preprocess_image(
            _arange_image(32, 32), config, target_height=64, target_width=96
        )
        self.assertEqual(grid_thw.tolist(), [[1, 4, 6]])
        self.assertEqual(tuple(pixel_values.shape), (24, 768))

        # Sub-merge guard: the planner always returns positive multiples of
        # factor = patch * merge, so a planned geometry with fewer than one
        # merged patch per side can only come from a degenerate plan; pin the
        # guard by injecting a sub-merge planned size (16x32 with patch 16 /
        # merge 2 -> grid 1x2). The spec's "40x40 + patch 32 + merge 2" table
        # entry plans to 64x64 -> grid (2, 2) and does NOT raise; the raising
        # geometry is h == 1 patch.
        module_path = "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_processor.smart_resize"
        with patch(module_path, return_value=(16, 32)):
            with self.assertRaises(ValueError) as ctx:
                preprocess_image(_arange_image(40, 40), config)
        self.assertIn("smaller than one merged patch", str(ctx.exception))


class Hy4FrameSamplingTest(unittest.TestCase):
    def test_sample_frame_indices_matches_reference(self):
        config = Hy4ProcessorConfig()
        # (total, metadata fps, target fps, min_frames, max_frames, overrides)
        cases = [
            (100, 24.0, 2.0, 2, 2048, {}),
            (100, 0.0, 2.0, 2, 2048, {}),  # invalid metadata fps -> 24 fallback
            (100, None, 2.0, 2, 2048, {}),  # missing metadata fps -> 24 fallback
            (10, 24.0, 2.0, 2, 2048, {}),  # int(10/24*2)=0 clamps to min_frames
            (100, 24.0, 2.0, 2, 4, {"max_frames": 4}),  # max_frames clamp
            (5, 1.0, 24.0, 2, 2048, {}),  # num > total clamps to total
            (100, 24.0, -1.0, 2, 2048, {}),  # fps -1 -> config.video_fps 2.0
        ]
        for total, metadata_fps, fps, min_frames, max_frames, overrides in cases:
            with self.subTest(case=(total, metadata_fps, fps, min_frames, max_frames)):
                got = sample_frame_indices(
                    total,
                    metadata_fps,
                    config,
                    fps=fps,
                    min_frames=min_frames,
                    max_frames=max_frames,
                )
                ref = _ref_sample_frames(
                    total,
                    fps if fps > 0 else config.video_fps,
                    (
                        None
                        if metadata_fps is None
                        else (24.0 if metadata_fps <= 0 else metadata_fps)
                    ),
                    min_frames,
                    max_frames,
                )
                np.testing.assert_array_equal(got, ref)
                # First principles: endpoints always selected, strictly
                # increasing, inside [0, total - 1].
                self.assertEqual(got[0], 0)
                self.assertEqual(got[-1], total - 1)
                self.assertEqual(got.dtype, np.dtype(np.int64))
                self.assertEqual(got.tolist(), sorted(set(got.tolist())))
                self.assertTrue(all(0 <= index < total for index in got.tolist()))

        # Concrete clamps: 100@24fps sampled at fps 2 -> 8 linspace indices.
        self.assertEqual(
            sample_frame_indices(100, 24.0, config, fps=2.0).tolist(),
            [0, 14, 28, 42, 57, 71, 85, 99],
        )
        self.assertEqual(
            sample_frame_indices(10, 24.0, config, fps=2.0).tolist(), [0, 9]
        )
        self.assertEqual(
            sample_frame_indices(100, 24.0, config, fps=2.0, max_frames=4).tolist(),
            [0, 33, 66, 99],
        )


class Hy4VideoResizeTest(unittest.TestCase):
    def test_smart_resize_video_budget_properties_and_reference(self):
        max_pixels = 61440000
        max_image_size = 1024 * 1024
        factor = 32
        table = [(720, 1280, 4), (2048, 2048, 1), (32, 32, 2), (96, 64, 3)]
        for height, width, num_frames in table:
            with self.subTest(case=(height, width, num_frames)):
                got = smart_resize_video(
                    height,
                    width,
                    num_frames,
                    factor=factor,
                    max_pixels=max_pixels,
                    max_image_size=max_image_size,
                )
                ref = _ref_video_smart_resize(
                    height,
                    width,
                    num_frames,
                    factor=factor,
                    max_pixels=max_pixels,
                    max_image_size=max_image_size,
                )
                self.assertEqual(got, ref)
                resized_h, resized_w = got
                rows, cols = resized_h // factor, resized_w // factor
                # Invariants (P): aligned, clip token budget, per-frame cap,
                # never upscales, idempotent.
                self.assertEqual(resized_h % factor, 0)
                self.assertEqual(resized_w % factor, 0)
                self.assertLessEqual(
                    num_frames * rows * (cols + 1), max_pixels // (factor * factor)
                )
                self.assertLessEqual(rows * cols * factor * factor, max_image_size)
                self.assertLessEqual(resized_h, height)
                self.assertLessEqual(resized_w, width)
                self.assertEqual(
                    smart_resize_video(
                        resized_h,
                        resized_w,
                        num_frames,
                        factor=factor,
                        max_pixels=max_pixels,
                        max_image_size=max_image_size,
                    ),
                    got,
                )


class Hy4PreprocessVideoTest(unittest.TestCase):
    @staticmethod
    def _frames():
        # (3, C=3, H=96, W=64) uint8 synthetic clip; smart_resize_video keeps
        # 96x64 (grid (6, 4)).
        return torch.from_numpy(
            (np.arange(3 * 3 * 96 * 64, dtype=np.uint32) % 256).astype(np.uint8)
        ).reshape(3, 3, 96, 64)

    def test_preprocess_video_patchify_and_padding(self):
        config = Hy4ProcessorConfig()
        frames = self._frames()
        pixel_values, grid_thw = preprocess_video(frames, config)
        ref_values, ref_grid = _ref_preprocess_video(frames, config)

        self.assertEqual(grid_thw.tolist(), [[3, 6, 4]])
        self.assertEqual(tuple(pixel_values.shape), (72, 768))
        self.assertEqual(ref_grid.tolist(), [[3, 6, 4]])
        torch.testing.assert_close(pixel_values, ref_values, atol=1e-6, rtol=1e-6)

        # Frames never mix: module block k equals the REF chain applied to
        # frame k alone (resize -> rescale/normalize -> patchify). The block
        # equality also pins frame order — a swap would mismatch the blocks.
        tokens_per_frame = 6 * 4
        for k in range(3):
            with self.subTest(frame=k):
                single = _ref_preprocess_video(frames[k : k + 1], config)[0]
                torch.testing.assert_close(
                    pixel_values[k * tokens_per_frame : (k + 1) * tokens_per_frame],
                    single,
                    atol=1e-6,
                    rtol=1e-6,
                )

    def test_preprocess_video_temporal_padding_contract(self):
        # temporal_patch_size = 2 with 3 frames: REF pads one copy of the last
        # frame (video_processing_hy_v4_flash.py:210-212), grid_t becomes 2,
        # and the last temporal group packs [frame3, frame3-copy] so each of
        # its tokens repeats the same frame data twice.
        config = Hy4ProcessorConfig(temporal_patch_size=2)
        frames = self._frames()
        pixel_values, grid_thw = preprocess_video(frames, config)
        ref_values, ref_grid = _ref_preprocess_video(frames, config)

        self.assertEqual(grid_thw.tolist(), [[2, 6, 4]])
        self.assertEqual(ref_grid.tolist(), [[2, 6, 4]])
        self.assertEqual(tuple(pixel_values.shape), (48, 1536))
        torch.testing.assert_close(pixel_values, ref_values, atol=1e-6, rtol=1e-6)

        # The padded temporal group repeats the original third frame: within
        # every token of the last group the two temporal halves are identical.
        last_group = pixel_values[24:48]
        half = 3 * 16 * 16
        self.assertTrue(torch.equal(last_group[:, :half], last_group[:, half:]))
        # ... and that frame data is exactly the third input frame's tokens
        # (frame 2 of the clip, one temporal slot per token).
        single = _ref_preprocess_video(frames[2:3], Hy4ProcessorConfig())[0]
        self.assertTrue(torch.equal(last_group[:, :half], single))


class Hy4ProcessorConfigTest(unittest.TestCase):
    def test_processor_config_defaults_token_ids_and_overlay(self):
        config = Hy4ProcessorConfig()
        # Shipped processor_config.json of the Hy4-flash checkpoints.
        self.assertEqual(config.image_min_pixels, 4096)
        self.assertEqual(config.image_max_pixels, 4194304)
        self.assertEqual(config.video_min_pixels, 16384)
        self.assertEqual(config.video_max_pixels, 61440000)
        self.assertEqual(config.video_fps, 2.0)
        self.assertEqual(config.video_min_frames, 2)
        self.assertEqual(config.video_max_frames, 2048)
        self.assertEqual(config.video_max_image_pixels, 1024 * 1024)
        self.assertEqual(config.image_mean, (0.5, 0.5, 0.5))
        self.assertEqual(config.image_std, (0.5, 0.5, 0.5))
        self.assertEqual(config.factor, 32)

        # image/video token ids anchor REF configuration_hy_v4_flash.py:330-331
        # (HYV4FlashConfig.image_token_id / video_token_id).
        self.assertEqual(config.image_token_id, 120120)
        self.assertEqual(config.video_token_id, 120124)
        # The five separator ids are pinned as literals from the shipped
        # config.json (hand-verified against the checkpoint; the test never
        # reads the /mnt path itself).
        self.assertEqual(
            (
                config.image_start_token_id,
                config.image_end_token_id,
                config.image_newline_token_id,
                config.video_start_token_id,
                config.video_end_token_id,
            ),
            (120118, 120119, 120121, 120122, 120123),
        )

        # from_model_config: full mapping from the stashed config dicts.
        vision = {"patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 1}
        text = {
            "image_token_id": 1,
            "video_token_id": 2,
            "image_start_token_id": 3,
            "image_end_token_id": 4,
            "image_newline_token_id": 5,
            "video_start_token_id": 6,
            "video_end_token_id": 7,
        }
        mapped = Hy4ProcessorConfig.from_model_config(vision, text)
        self.assertEqual(mapped.patch_size, 16)
        self.assertEqual(mapped.merge_size, 2)
        self.assertEqual(mapped.temporal_patch_size, 1)
        self.assertEqual(mapped.image_token_id, 1)
        self.assertEqual(mapped.video_token_id, 2)
        self.assertEqual(mapped.image_start_token_id, 3)
        self.assertEqual(mapped.image_end_token_id, 4)
        self.assertEqual(mapped.image_newline_token_id, 5)
        self.assertEqual(mapped.video_start_token_id, 6)
        self.assertEqual(mapped.video_end_token_id, 7)
        # Missing keys fall back to the shipped defaults.
        fallback = Hy4ProcessorConfig.from_model_config({}, {})
        self.assertEqual(fallback, Hy4ProcessorConfig())

        # from_checkpoint: processor_config.json overrides budgets/stats.
        with tempfile.TemporaryDirectory() as tmp:
            payload = {
                # patch_size 8 here must NOT win: geometry is owned by
                # vision_config so the processor can never drift from the
                # tower (json patch_size is simply not consumed).
                "patch_size": 8,
                "image_processor": {
                    "min_pixels": 4097,
                    "max_pixels": 8388608,
                    "image_mean": [0.4, 0.4, 0.4],
                    "image_std": [0.6, 0.6, 0.6],
                },
                "video_processor": {
                    "min_pixels": 16385,
                    "max_pixels": 61440001,
                    "fps": 3.0,
                    "min_frames": 3,
                    "max_frames": 1024,
                },
            }
            with open(
                os.path.join(tmp, "processor_config.json"), "w", encoding="utf-8"
            ) as writer:
                json.dump(payload, writer)
            loaded = Hy4ProcessorConfig.from_checkpoint(
                tmp,
                {"patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 1},
                {},
            )
        self.assertEqual(loaded.patch_size, 16)
        self.assertEqual(loaded.merge_size, 2)
        self.assertEqual(loaded.image_min_pixels, 4097)
        self.assertEqual(loaded.image_max_pixels, 8388608)
        self.assertEqual(loaded.image_mean, (0.4, 0.4, 0.4))
        self.assertEqual(loaded.image_std, (0.6, 0.6, 0.6))
        self.assertEqual(loaded.video_min_pixels, 16385)
        self.assertEqual(loaded.video_max_pixels, 61440001)
        self.assertEqual(loaded.video_fps, 3.0)
        self.assertEqual(loaded.video_min_frames, 3)
        self.assertEqual(loaded.video_max_frames, 1024)

        # identity keys the embedding cache: same contract -> same hash, any
        # mean change -> different hash.
        self.assertEqual(Hy4ProcessorConfig().identity, Hy4ProcessorConfig().identity)
        self.assertNotEqual(
            Hy4ProcessorConfig().identity,
            replace(Hy4ProcessorConfig(), image_mean=(0.4, 0.4, 0.4)).identity,
        )


# --------------------------------------------------------------------------
# Reference transcriptions
# --------------------------------------------------------------------------


def _ref_get_vision_position_ids(
    start_position, grid_thw, temp_merge_size=1, spatial_merge_size=1
):
    """modeling_hy_v4_flash.py:1541-1556 (get_vision_position_ids body).

    Returns (3, T * H * (W + 1)): every merged row ends with a newline token
    (W + 1 columns) and every frame starts a new block of max(H, W + 1)
    positions, all offset by start_position.
    """
    llm_grid_t, llm_grid_h, llm_grid_w = (
        grid_thw[0] // temp_merge_size,
        grid_thw[1] // spatial_merge_size,
        grid_thw[2] // spatial_merge_size,
    )
    position_temporal = torch.arange(llm_grid_t) * max(llm_grid_h, llm_grid_w + 1)
    position_height = torch.arange(llm_grid_h)
    position_width = torch.arange(llm_grid_w + 1)

    T_grid, H_grid, W_grid = torch.meshgrid(
        position_temporal, position_height, position_width, indexing="ij"
    )
    vision_position_ids = torch.stack(
        [T_grid, H_grid + T_grid, W_grid + T_grid], dim=0
    ).reshape(3, -1)
    vision_position_ids += start_position
    return vision_position_ids


def _ref_get_rope_index(
    input_ids, mm_token_type_ids, image_grids, video_grids, spatial_merge_size=2
):
    """modeling_hy_v4_flash.py:1558-1659 (get_rope_index, batch 1,
    attention_mask None). Returns (3, 1, L) position ids and the rope delta."""
    position_ids = torch.zeros(3, 1, input_ids.shape[1], dtype=torch.long)
    grid_iters = {
        1: iter([list(grid) for grid in image_grids]) if image_grids else None,
        2: iter([list(grid) for grid in video_grids]) if video_grids else None,
    }
    current_input_ids = input_ids[0]
    input_token_type = mm_token_type_ids[0]
    input_type_group = []
    for key, group in itertools.groupby(
        enumerate(input_token_type.tolist()), lambda x: x[1]
    ):
        group = list(group)
        start_index = group[0][0]
        end_index = group[-1][0] + 1
        input_type_group.append((key, start_index, end_index))

    current_pos = 0
    llm_pos_ids_list = []
    for modality_type, start_idx, end_idx in input_type_group:
        if modality_type == 0:
            text_len = end_idx - start_idx
            llm_pos_ids_list.append(
                torch.arange(text_len).view(1, -1).expand(3, -1) + current_pos
            )
            current_pos += text_len
        else:
            grid_thw = next(grid_iters[modality_type])
            vision_position_ids = _ref_get_vision_position_ids(
                current_pos, grid_thw, 1, spatial_merge_size
            )
            llm_pos_ids_list.append(vision_position_ids)
            # the next token starts after the last frame's block, including
            # the newline column
            current_pos = vision_position_ids.max().item() + 1
    llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
    position_ids[:, 0] = llm_positions
    mrope_position_delta = llm_positions.max() + 1 - len(current_input_ids)
    return position_ids, mrope_position_delta.item()


def _ref_rmsnorm(hidden_states, weight, eps):
    """modeling_hy_v4_flash.py:59-73 (HYV4FlashRMSNorm.forward, fp32 path)."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return weight * hidden_states.to(input_dtype)


def _ref_merger_forward(state, hidden_states, size, eps):
    """modeling_hy_v4_flash.py:961-983 (HYV4FlashVisionPatchMerger.forward):
    before_rms -> frames to the batch axis -> proj_conv (k=stride=merge) ->
    GELU (ACT2FN["gelu"], exact erf) -> proj_out (1x1) -> ONE newline column
    per merged row -> frames packed back into one sequence."""
    h, w = size
    hidden_states = _ref_rmsnorm(hidden_states, state["norm.weight"], eps)
    dtype = hidden_states.dtype
    hidden_states = hidden_states.reshape(-1, h, w, hidden_states.shape[-1]).permute(
        0, 3, 1, 2
    )
    hidden_states = F.conv2d(
        hidden_states, state["proj.0.weight"], state["proj.0.bias"], stride=2
    )
    hidden_states = F.gelu(hidden_states)
    hidden_states = F.conv2d(
        hidden_states, state["proj.2.weight"], state["proj.2.bias"]
    )
    batch_size, channels, height, width = hidden_states.shape
    hidden_states = torch.cat(
        [
            hidden_states,
            state["image_newline"]
            .reshape(1, channels, 1, 1)
            .expand(batch_size, channels, height, 1)
            .to(dtype, non_blocking=True),
        ],
        dim=-1,
    )
    hidden_states = hidden_states.reshape(batch_size, channels, -1).permute(0, 2, 1)
    return hidden_states.reshape(1, -1, channels)


def _py_engine_mrope_assembler(input_len, mm_locs, mm_position_ids):
    """rtp_llm/cpp/models/position_ids/PositionIdsGenerator.cc:49-85 (MROPE
    branch): text tokens carry the same now_id on all three planes, vision
    tokens get their (tokens, 3) ids offset by the running now_id, and now_id
    resumes at max(planes of the last vision token) + 1."""
    res = torch.zeros(input_len, 3, dtype=torch.int32)
    now_pos, now_id, mm_idx = 0, 0, 0
    while now_pos < input_len:
        if mm_idx >= len(mm_locs) or now_pos < mm_locs[mm_idx]:
            res[now_pos, 0] = res[now_pos, 1] = res[now_pos, 2] = now_id
            now_pos += 1
            now_id += 1
        else:
            feature_len = mm_position_ids[mm_idx].shape[0]
            mm_pos = mm_position_ids[mm_idx]
            for i in range(feature_len):
                now_pos_tmp = now_pos + i
                res[now_pos_tmp, 0] = mm_pos[i, 0] + now_id
                res[now_pos_tmp, 1] = mm_pos[i, 1] + now_id
                res[now_pos_tmp, 2] = mm_pos[i, 2] + now_id
            now_pos = now_pos + feature_len
            now_id = (
                max(
                    int(res[now_pos - 1, 0]),
                    int(res[now_pos - 1, 1]),
                    int(res[now_pos - 1, 2]),
                )
                + 1
            )
            mm_idx += 1
    return res, now_id


MERGER_CONFIG = {
    "hidden_size": 8,
    "spatial_merge_size": 2,
    "out_hidden_size": 16,
    "hidden_act": "gelu",
    "rms_norm_eps": 1e-5,
}


def _build_merger():
    """Deterministic tiny merger: fixed seed under fork_rng(devices=[]); the
    torch.empty image_newline is initialized finite explicitly."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        merger = Hy4VisionPatchMerger(dict(MERGER_CONFIG))
        merger.image_newline.data.normal_(0, 0.25)
    state = {key: value.detach().clone() for key, value in merger.state_dict().items()}
    return merger, state


def _randn_input(t, h, w, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return torch.randn(1, t * h * w, MERGER_CONFIG["hidden_size"]) * 0.3


class Hy4PositionIdsTest(unittest.TestCase):
    MERGE = 2

    @staticmethod
    def _ours(grid):
        tower = SimpleNamespace(spatial_merge_size=2)
        return Hy4FlashVisionEmbedding.get_position_ids(
            tower, torch.tensor([grid], dtype=torch.long)
        )[0]

    def test_get_position_ids_matches_reference_frame_block_layout(self):
        # (1, 4, 6) H < W + 1; (1, 6, 2) H > W + 1; (1, 4, 4) H == W + 1 - 1;
        # (3, 4, 4) video; (2, 2, 2) minimal.
        grids = [(1, 4, 6), (1, 6, 2), (1, 4, 4), (3, 4, 4), (2, 2, 2)]
        for grid in grids:
            with self.subTest(grid=grid):
                ours = self._ours(grid)
                ref = _ref_get_vision_position_ids(0, grid, 1, self.MERGE)
                expected_rows = grid[0] * (grid[1] // 2) * (grid[2] // 2 + 1)
                self.assertEqual(tuple(ours.shape), (expected_rows, 3))
                self.assertEqual(ours.dtype, torch.int32)
                self.assertEqual(ours.device.type, "cpu")
                self.assertTrue(torch.equal(ours.t().long(), ref.long()))

        # REF docstring worked example (modeling_hy_v4_flash.py:1573-1583),
        # grid (2, 4, 4): a 2 x 3 block of 6 tokens per frame, 12 tokens
        # total, each frame a new block of max(2, 3) = 3 positions.
        ours = self._ours((2, 4, 4)).t().tolist()
        self.assertEqual(ours[0], [0] * 6 + [3] * 6)  # Temporal IDs
        self.assertEqual(ours[1], [0, 0, 0, 1, 1, 1, 3, 3, 3, 4, 4, 4])  # Height IDs
        self.assertEqual(ours[2], [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5])  # Width IDs

    def test_get_position_ids_engine_offset_property(self):
        # The C++ assembler shortcut now_id = max(planes of the last vision
        # token) + 1 equals the REF segment max + 1 only if the whole-segment
        # three-plane max is attained by the last token; and the assembler
        # adds the running text offset on top of the H/W planes, which
        # requires both planes to start at 0.
        for grid in [(1, 4, 6), (1, 6, 2), (1, 4, 4), (3, 4, 4), (2, 2, 2)]:
            with self.subTest(grid=grid):
                ours = self._ours(grid)
                self.assertEqual(int(ours.max()), int(ours[-1].max()))
                self.assertEqual(int(ours[:, 1].min()), 0)
                self.assertEqual(int(ours[:, 2].min()), 0)


class Hy4MropeTest(unittest.TestCase):
    MERGE = 2

    @staticmethod
    def _vision_ids(grid):
        tower = SimpleNamespace(spatial_merge_size=2)
        return Hy4FlashVisionEmbedding.get_position_ids(
            tower, torch.tensor([grid], dtype=torch.long)
        )[0]

    def _check_sequence(self, types, image_grids, video_grids):
        length = len(types)
        input_ids = torch.zeros(1, length, dtype=torch.long)
        mm_token_type_ids = torch.tensor([types])
        ref_pos, ref_delta = _ref_get_rope_index(
            input_ids, mm_token_type_ids, image_grids, video_grids, self.MERGE
        )
        mm_locs = [index for index, value in enumerate(types) if value != 0][:1]
        vision = image_grids or video_grids
        ours_pos, final_now_id = _py_engine_mrope_assembler(
            length, mm_locs, [self._vision_ids(vision[0])]
        )
        for plane in range(3):
            self.assertTrue(
                torch.equal(ours_pos[:, plane].long(), ref_pos[plane, 0]),
                f"plane {plane} mismatch",
            )
        self.assertEqual(final_now_id - length, ref_delta)
        return ref_pos

    def test_mrope_text_continuation_and_rope_delta_match_reference(self):
        # Image sequence [text*2, image(1, 4, 6), text*1]; the placeholder
        # span is sized with num_media_tokens, pinning processor accounting
        # alongside the rope layout.
        image_tokens = num_media_tokens(1, 4, 6, self.MERGE)
        self.assertEqual(image_tokens, 8)
        self._check_sequence([0, 0] + [1] * image_tokens + [0], [[1, 4, 6]], [])

        # Video sequence [text*2, video(2, 4, 4), text*3].
        video_tokens = num_media_tokens(2, 4, 4, self.MERGE)
        self.assertEqual(video_tokens, 12)
        self._check_sequence([0, 0] + [2] * video_tokens + [0, 0, 0], [], [[2, 4, 4]])

        # REF docstring anchor (modeling_hy_v4_flash.py:1583): after a
        # (2, 4, 4) video at start_position 0 the next text token continues at
        # max(ids) + 1 = 6, all three planes equal.
        ref_pos = self._check_sequence([2] * video_tokens + [0], [], [[2, 4, 4]])
        self.assertEqual(ref_pos[0, 0, -1].item(), 6)
        self.assertEqual(ref_pos[1, 0, -1].item(), 6)
        self.assertEqual(ref_pos[2, 0, -1].item(), 6)


class Hy4MergerTest(unittest.TestCase):
    MERGE = 2

    def test_merger_matches_reference_numerics(self):
        merger, state = _build_merger()
        for t, h, w in [(2, 4, 6), (3, 4, 4)]:
            with self.subTest(grid=(t, h, w)):
                # (3, 4, 4) pins video frames riding the batch axis.
                hidden = _randn_input(t, h, w, seed=7)
                got = merger(hidden, size=(h, w))
                ref = _ref_merger_forward(
                    state, hidden, (h, w), MERGER_CONFIG["rms_norm_eps"]
                )
                self.assertEqual(tuple(got.shape), (1, t * (h // 2) * (w // 2 + 1), 16))
                torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)

    def test_merger_newline_column_and_frame_independence(self):
        merger, state = _build_merger()
        t, h, w = 3, 4, 4
        hidden = _randn_input(t, h, w, seed=9)
        output = merger(hidden, size=(h, w)).reshape(t, h // 2, w // 2 + 1, 16)

        # Every merged row's last column is exactly image_newline.
        for frame in range(t):
            for row in range(h // 2):
                self.assertTrue(
                    torch.equal(
                        output[frame, row, w // 2], merger.image_newline.detach()
                    )
                )

        # Frames are independent: dropping the newline column, frame k's
        # output equals the merger applied to frame k's features alone.
        for frame in range(t):
            with self.subTest(frame=frame):
                single = merger(
                    hidden[0, frame * h * w : (frame + 1) * h * w].unsqueeze(0),
                    size=(h, w),
                ).reshape(h // 2, w // 2 + 1, 16)
                self.assertTrue(
                    torch.equal(output[frame, :, : w // 2], single[:, : w // 2])
                )

    def test_merger_rejects_degenerate_grid(self):
        # A patch grid with h == 1 (grid (1, 1, 2)) cannot form one merged
        # patch; the module asserts spatial height/width > 1 exactly like the
        # REF torch_compilable_check at modeling_hy_v4_flash.py:966-967.
        # (The spec's "(1, 2, 2)" entry resolves to size (2, 2) which is
        # legal; the raising geometry is h == 1 patches, i.e. grid (1, 1, 2).)
        merger, _ = _build_merger()
        with self.assertRaises(ValueError) as ctx:
            merger(torch.randn(1, 1 * 1 * 2, 8), size=(1, 2))
        self.assertIn("greater than 1", str(ctx.exception))

    def test_merger_state_dict_keys_match_checkpoint_slots(self):
        # The loader maps vit.perceive.* onto these slots 1:1 with no rename
        # (mixin strict=True load); proj.1 is the GELU and carries no tensor.
        merger, _ = _build_merger()
        self.assertEqual(
            set(merger.state_dict().keys()),
            {
                "norm.weight",
                "proj.0.weight",
                "proj.0.bias",
                "proj.2.weight",
                "proj.2.bias",
                "image_newline",
            },
        )

    def test_token_accounting_three_way_contract(self):
        # num_media_tokens (processor placeholder accounting) == position id
        # rows (engine MROPE layout) == merger output rows (feature rows):
        # the three-way contract that mm_position_ids_style=2 wires together.
        # A mismatch here is exactly the silent-loss bug class the review
        # flagged for undeclared mm_position_ids_style.
        merger, _ = _build_merger()
        tower = SimpleNamespace(spatial_merge_size=2)
        for grid in [(1, 4, 6), (2, 4, 4), (3, 4, 4), (1, 6, 2), (1, 4, 4), (2, 2, 2)]:
            with self.subTest(grid=grid):
                t, h, w = grid
                expected = num_media_tokens(t, h, w, self.MERGE)
                positions = Hy4FlashVisionEmbedding.get_position_ids(
                    tower, torch.tensor([grid], dtype=torch.long)
                )[0]
                features = merger(_randn_input(t, h, w, seed=31), size=(h, w))
                self.assertEqual(expected, positions.shape[0])
                self.assertEqual(expected, features.shape[1])


class Hy4EmbeddingContractTest(unittest.TestCase):
    def test_embedding_contract_cpu_tiny_tower(self):
        # Full py chain on CPU: synthetic image -> preprocess_image ->
        # embedding((pixel_values, grid)) -> ([features], [position_ids], []).
        vision_config = {
            "num_hidden_layers": 1,
            "hidden_size": 8,
            "num_attention_heads": 1,
            "intermediate_size": 16,
            "out_hidden_size": 16,
            "patch_size": 16,
            "max_image_size": 512,
            "spatial_merge_size": 2,
            "hidden_act": "gelu",
            "rms_norm_eps": 1e-5,
            "num_channels": 3,
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4321)
            tower = Hy4FlashVisionEmbedding(vision_config)

        import numpy as np
        from PIL import Image

        values = (
            np.arange(32 * 32 * 3, dtype=np.uint32).reshape(32, 32, 3) % 256
        ).astype(np.uint8)
        image = Image.fromarray(values, "RGB")
        pixel_values, grid = preprocess_image(image, Hy4ProcessorConfig())
        self.assertEqual(grid.tolist(), [[1, 4, 4]])

        embeds, positions, extra = tower.embedding((pixel_values, grid))
        self.assertEqual(len(embeds), 1)
        self.assertEqual(tuple(embeds[0].shape), (num_media_tokens(1, 4, 4, 2), 16))
        self.assertEqual(embeds[0].dtype, torch.float32)
        self.assertEqual(extra, [])
        self.assertEqual(len(positions), 1)
        self.assertEqual(positions[0].dtype, torch.int32)
        self.assertTrue(
            torch.equal(
                positions[0],
                Hy4FlashVisionEmbedding.get_position_ids(tower, grid)[0],
            )
        )


class Hy4VisionAttentionTest(unittest.TestCase):
    def test_sdpa_matches_eager_uniform_mixed_and_empty(self):
        torch.manual_seed(0)
        attn = Hy4VisionAttention(
            {"hidden_size": 1152, "num_attention_heads": 16}
        ).eval()
        with torch.inference_mode():
            for cu_list in ([0, 16, 32], [0, 12, 31], [0, 7, 13, 20], [0, 7, 7, 20]):
                total = cu_list[-1]
                hidden = torch.randn(1, total, 1152, dtype=torch.float32)
                cu = torch.tensor(cu_list, dtype=torch.int32)
                actual = attn(hidden, cu)

                q = (
                    attn.q_proj(hidden)
                    .view(1, total, 16, 72)
                    .transpose(1, 2)
                    .contiguous()
                )
                k = (
                    attn.k_proj(hidden)
                    .view(1, total, 16, 72)
                    .transpose(1, 2)
                    .contiguous()
                )
                v = (
                    attn.v_proj(hidden)
                    .view(1, total, 16, 72)
                    .transpose(1, 2)
                    .contiguous()
                )
                lengths = (cu[1:] - cu[:-1]).tolist()
                eager_chunks = [
                    (
                        attn._eager_attention(qs, ks, vs)
                        if qs.size(2) > 0
                        else qs.transpose(1, 2)
                    )
                    for qs, ks, vs in zip(
                        torch.split(q, lengths, dim=2),
                        torch.split(k, lengths, dim=2),
                        torch.split(v, lengths, dim=2),
                    )
                ]
                expected = attn.o_proj(
                    torch.cat(eager_chunks, dim=1).reshape(1, total, -1)
                )
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

            empty = torch.empty(1, 0, 1152, dtype=torch.float32)
            out_empty = attn(empty, torch.tensor([0], dtype=torch.int32))
            self.assertEqual(tuple(out_empty.shape), (1, 0, 1152))


class Hy4VideoPreprocessInputAndLoaderTest(unittest.TestCase):
    def test_preprocess_input_dispatches_default_video_urls_and_rejects_audio(self):
        import io

        from rtp_llm.config.py_config_modules import VitConfig
        from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
        from rtp_llm.utils.base_model_datatypes import MMUrlType

        def _mm_in(url, mm_type):
            return MultimodalInput(url, mm_type, torch.empty(0), MMPreprocessConfig())

        vit_config = VitConfig()
        fake_video = torch.zeros((2, 3, 64, 64), dtype=torch.uint8)
        fake_grid_video = torch.tensor([[2, 4, 4]], dtype=torch.long)
        fake_pv_video = torch.zeros((32, 768), dtype=torch.float32)
        fake_grid_img = torch.tensor([[1, 4, 4]], dtype=torch.long)
        fake_pv_img = torch.zeros((16, 768), dtype=torch.float32)
        sentinel_img = Image.new("RGB", (64, 64))

        for url in (
            "data/model/llava/1.mp4",
            "https://example.com/clip.MP4?Expires=999",
            "data:video/mp4;base64,AAAA",
        ):
            with self.subTest(video_url=url):
                with patch(
                    "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision.get_bytes_io_from_url",
                    return_value=io.BytesIO(b"video"),
                ) as mock_fetch, patch(
                    "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision.load_video_bytes",
                    return_value=fake_video,
                ) as mock_load, patch(
                    "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision.preprocess_video",
                    return_value=(fake_pv_video, fake_grid_video),
                ) as mock_pv:
                    pv, grid = Hy4FlashVisionEmbedding.preprocess_input(
                        [_mm_in(url, MMUrlType.DEFAULT)], vit_config
                    )
                    self.assertTrue(torch.equal(pv, fake_pv_video))
                    self.assertTrue(torch.equal(grid, fake_grid_video))
                    self.assertEqual(
                        mock_fetch.call_args.kwargs["max_file_size_kb"],
                        vit_config.mm_video_max_file_size_kb,
                    )
                    mock_load.assert_called_once()
                    mock_pv.assert_called_once()

        # MMUrlType.DEFAULT with image extension & explicit MMUrlType.IMAGE on .mp4
        # stay on the image branch; explicit MMUrlType.VIDEO always picks video.
        for url, mm_type in (
            ("data/model/llava/1.jpg", MMUrlType.DEFAULT),
            ("https://example.com/misnamed.mp4", MMUrlType.IMAGE),
        ):
            with self.subTest(image_url=url, mm_type=mm_type):
                with patch(
                    "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision.get_bytes_io_from_url",
                    return_value=io.BytesIO(b"img"),
                ), patch(
                    "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision.Image.open",
                    return_value=sentinel_img,
                ), patch(
                    "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision.preprocess_image",
                    return_value=(fake_pv_img, fake_grid_img),
                ) as mock_pi:
                    pv, grid = Hy4FlashVisionEmbedding.preprocess_input(
                        [_mm_in(url, mm_type)], vit_config
                    )
                    self.assertTrue(torch.equal(pv, fake_pv_img))
                    self.assertTrue(torch.equal(grid, fake_grid_img))
                    mock_pi.assert_called_once()

        with patch(
            "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision.get_bytes_io_from_url",
            return_value=io.BytesIO(b"video"),
        ), patch(
            "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision.load_video_bytes",
            return_value=fake_video,
        ), patch(
            "rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision.preprocess_video",
            return_value=(fake_pv_video, fake_grid_video),
        ) as mock_pv:
            pv, grid = Hy4FlashVisionEmbedding.preprocess_input(
                [_mm_in("blob://no_ext", MMUrlType.VIDEO)], vit_config
            )
            self.assertTrue(torch.equal(grid, fake_grid_video))
            mock_pv.assert_called_once()

        with self.assertRaises(ValueError):
            Hy4FlashVisionEmbedding.preprocess_input(
                [_mm_in("clip.wav", MMUrlType.AUDIO)], vit_config
            )

    def test_load_video_bytes_pyav_fallback_and_errors(self):
        import io

        from rtp_llm.multimodal.multimodal_mixins.hy4flash import (
            hy4flash_processor as proc,
        )

        raw_arrays = [
            np.full((32, 32, 3), fill_value=idx * 20, dtype=np.uint8)
            for idx in range(10)
        ]

        class _FakeFrame:
            def __init__(self, arr):
                self._arr = arr

            def to_ndarray(self, format="rgb24"):
                assert format == "rgb24"
                return self._arr

        class _FakeContainer:
            def __init__(self):
                self.streams = SimpleNamespace(
                    video=[SimpleNamespace(average_rate=24, base_rate=24)]
                )

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def decode(self, video=0):
                assert video == 0
                return [_FakeFrame(arr) for arr in raw_arrays]

        fake_av = SimpleNamespace(open=lambda data: _FakeContainer())
        cfg = Hy4ProcessorConfig()
        buf = io.BytesIO(b"dummy")
        buf.seek(3)

        with patch.object(proc, "VideoReader", None), patch.object(proc, "av", fake_av):
            out = proc.load_video_bytes(buf, cfg)
            self.assertEqual(tuple(out.shape), (2, 3, 32, 32))
            self.assertEqual(out.dtype, torch.uint8)
            self.assertEqual(int(out[0, 0, 0, 0]), 0)
            self.assertEqual(int(out[1, 0, 0, 0]), 9 * 20)

        class _EmptyContainer:
            streams = SimpleNamespace(video=[])

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        empty_av = SimpleNamespace(open=lambda data: _EmptyContainer())
        with patch.object(proc, "VideoReader", None), patch.object(
            proc, "av", empty_av
        ):
            with self.assertRaises(ValueError):
                proc.load_video_bytes(io.BytesIO(b"empty"), cfg)

        with patch.object(proc, "VideoReader", None), patch.object(proc, "av", None):
            with self.assertRaises(ImportError):
                proc.load_video_bytes(io.BytesIO(b"none"), cfg)

    def test_smart_resize_thin_strip_and_bounded_pyav_and_max_pixels_clamp(self):
        import io
        from rtp_llm.multimodal.multimodal_mixins.hy4flash import (
            hy4flash_processor as proc,
        )

        # Thin strip (< factor) must never collapse to 0; min_pixels<=0 must fail loud.
        h, w = proc.smart_resize(10, 1000, factor=32, min_pixels=4096, max_pixels=4194304)
        self.assertGreaterEqual(h, 32)
        self.assertGreaterEqual(w, 32)
        with self.assertRaises(ValueError):
            proc.smart_resize(10, 1000, factor=32, min_pixels=0, max_pixels=4194304)

        # Request max_pixels above config.image_max_pixels must clamp cleanly.
        cfg = Hy4ProcessorConfig(image_min_pixels=4096, image_max_pixels=16384)
        _, grid = proc.preprocess_image(
            _arange_image(512, 512), cfg, max_pixels=10_000_000
        )
        self.assertLessEqual(
            int(grid[0, 1]) * int(grid[0, 2]) * (cfg.patch_size**2),
            cfg.image_max_pixels,
        )

        # Bounded PyAV decoding must only invoke to_ndarray on sampled indices.
        converted_indices = []

        class _TrackingFrame:
            def __init__(self, idx):
                self._idx = idx

            def to_ndarray(self, format="rgb24"):
                assert format == "rgb24"
                converted_indices.append(self._idx)
                return np.full((32, 32, 3), fill_value=self._idx % 256, dtype=np.uint8)

        class _StreamingContainer:
            streams = SimpleNamespace(
                video=[SimpleNamespace(average_rate=24, base_rate=24, frames=100)]
            )

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def decode(self, video=0):
                assert video == 0
                return (_TrackingFrame(i) for i in range(100))

        with patch.object(proc, "VideoReader", None), patch.object(
            proc, "av", SimpleNamespace(open=lambda data: _StreamingContainer())
        ):
            out = proc.load_video_bytes(io.BytesIO(b"stream"), Hy4ProcessorConfig())
        self.assertEqual(tuple(out.shape), (8, 3, 32, 32))
        self.assertEqual(len(converted_indices), 8)


if __name__ == "__main__":
    unittest.main()
