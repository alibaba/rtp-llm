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
from rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_processor import (Hy4ProcessorConfig, get_image_grid,
    num_frame_tokens, num_media_tokens, preprocess_image, preprocess_video, sample_frame_indices, smart_resize,
    smart_resize_video)
from rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision import (Hy4FlashVisionEmbedding,
    Hy4VisionAttention, Hy4VisionPatchMerger)
def _ref_smart_resize(height, width, factor=28, min_pixels=56 * 56, max_pixels=14 * 14 * 4 * 1280):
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
def _ref_patchify(images, patch_size, merge_size, temporal_patch_size):
    batch_size, channel, resized_height, resized_width = images.shape
    grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
    patches = images.reshape(batch_size, channel, grid_h // merge_size, merge_size, patch_size, grid_w // merge_size,
        merge_size, patch_size)
    patches = patches.permute(0, 2, 3, 5, 6, 1, 4, 7)
    flatten_patches = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(batch_size, grid_h * grid_w, channel * temporal_patch_size * patch_size * patch_size,)
    )
    return flatten_patches, grid_h, grid_w
def _ref_get_number_of_image_patches(height, width, min_pixels, max_pixels, patch_size, merge_size):
    factor = patch_size * merge_size
    resized_height, resized_width = _ref_smart_resize(
        height, width, factor, min_pixels=min_pixels, max_pixels=max_pixels
    )
    return resized_height // patch_size, resized_width // patch_size
def _ref_resize(image_tensor, resized_height, resized_width):
    return tvF_v2.resize(image_tensor, [resized_height, resized_width], interpolation=InterpolationMode.BICUBIC,
        antialias=True)
def _ref_rescale_and_normalize(values, mean, std):
    values = values.float() / 255.0
    mean = torch.tensor(mean, dtype=values.dtype).view(1, -1, 1, 1)
    std = torch.tensor(std, dtype=values.dtype).view(1, -1, 1, 1)
    return (values - mean) / std
def _ref_preprocess_image(image, config):
    image = image.convert("RGB")
    height, width = image.height, image.width
    resized_height, resized_width = _ref_smart_resize(height, width, factor=config.factor,
        min_pixels=config.image_min_pixels, max_pixels=config.image_max_pixels)
    decoded = (torch.from_numpy(np.asarray(image, dtype=np.uint8)) .permute(2, 0, 1) .contiguous())
    values = _ref_resize(decoded.unsqueeze(0), resized_height, resized_width)
    values = _ref_rescale_and_normalize(values, config.image_mean, config.image_std)
    patches, grid_h, grid_w = _ref_patchify(values, config.patch_size, config.merge_size, config.temporal_patch_size)
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    return patches.squeeze(0), grid_thw
def _arange_image(height, width, offset=0):
    values = (
        (np.arange(width * height * 3, dtype=np.uint32).reshape(height, width, 3) + offset)
        % 256
    ).astype(np.uint8)
    return Image.fromarray(values, "RGB")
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
                    _ref_get_number_of_image_patches(height, width, min_pixels=config.image_min_pixels,
                        max_pixels=config.image_max_pixels, patch_size=config.patch_size,
                        merge_size=config.merge_size),
                    expected,
                )
        raised = replace(config, image_min_pixels=16384)
        self.assertEqual(get_image_grid(32, 32, raised), (8, 8))
        self.assertEqual(
            _ref_get_number_of_image_patches(32, 32, min_pixels=16384, max_pixels=raised.image_max_pixels,
                patch_size=16, merge_size=2),
            (8, 8),
        )
        small_patch = replace(config, patch_size=8)
        self.assertEqual(get_image_grid(32, 32, small_patch), (8, 8))
        self.assertEqual(
            _ref_get_number_of_image_patches(32, 32, min_pixels=small_patch.image_min_pixels,
                max_pixels=small_patch.image_max_pixels, patch_size=8, merge_size=2),
            (8, 8),
        )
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
        torch.testing.assert_close(pixel_values, ref_values, atol=1e-6, rtol=1e-6)
def _ref_get_vision_position_ids(start_position, grid_thw, temp_merge_size=1, spatial_merge_size=1):
    llm_grid_t, llm_grid_h, llm_grid_w = (grid_thw[0] // temp_merge_size, grid_thw[1] // spatial_merge_size,
        grid_thw[2] // spatial_merge_size)
    position_temporal = torch.arange(llm_grid_t) * max(llm_grid_h, llm_grid_w + 1)
    position_height = torch.arange(llm_grid_h)
    position_width = torch.arange(llm_grid_w + 1)
    T_grid, H_grid, W_grid = torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")
    vision_position_ids = torch.stack([T_grid, H_grid + T_grid, W_grid + T_grid], dim=0).reshape(3, -1)
    vision_position_ids += start_position
    return vision_position_ids
MERGER_CONFIG = {"hidden_size": 8, "spatial_merge_size": 2, "out_hidden_size": 16, "hidden_act": "gelu",
    "rms_norm_eps": 1e-5}
class Hy4PositionIdsTest(unittest.TestCase):
    MERGE = 2
    @staticmethod
    def _ours(grid):
        tower = SimpleNamespace(spatial_merge_size=2)
        return Hy4FlashVisionEmbedding.get_position_ids(tower, torch.tensor([grid], dtype=torch.long))[0]
    def test_get_position_ids_matches_reference_frame_block_layout(self):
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
        ours = self._ours((2, 4, 4)).t().tolist()
        self.assertEqual(ours[0], [0] * 6 + [3] * 6)  # Temporal IDs
        self.assertEqual(ours[1], [0, 0, 0, 1, 1, 1, 3, 3, 3, 4, 4, 4])  # Height IDs
        self.assertEqual(ours[2], [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5])  # Width IDs
class Hy4EmbeddingContractTest(unittest.TestCase):
    def test_embedding_contract_cpu_tiny_tower(self):
        vision_config = {"num_hidden_layers": 1, "hidden_size": 8, "num_attention_heads": 1, "intermediate_size": 16,
            "out_hidden_size": 16, "patch_size": 16, "max_image_size": 512, "spatial_merge_size": 2,
            "hidden_act": "gelu", "rms_norm_eps": 1e-5, "num_channels": 3}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4321)
            tower = Hy4FlashVisionEmbedding(vision_config)
        import numpy as np
        from PIL import Image
        values = (np.arange(32 * 32 * 3, dtype=np.uint32).reshape(32, 32, 3) % 256).astype(np.uint8)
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
        self.assertTrue(torch.equal(positions[0], Hy4FlashVisionEmbedding.get_position_ids(tower, grid)[0],))
if __name__ == "__main__":
    unittest.main()
