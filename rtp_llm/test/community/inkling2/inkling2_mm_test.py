"""Unit, parity, and contract tests for Inkling-2 vision tower and multimodal mixin."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.multimodal.multimodal_mixin_register import get_multimodal_mixin_cls
from rtp_llm.multimodal.multimodal_mixins.inkling2 import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IMAGE_TOKEN_ID,
    Inkling2ImageEmbedding,
    Inkling2ImageProcessor,
    Inkling2ImageProcessorConfig,
    Inkling2MultimodalMixin,
    Inkling2VisionConfig,
    Inkling2VisionModel,
    Inkling2VitWeight,
    composite_rgba_on_checkerboard,
    load_inkling2_vision_weights_from_dir,
    unfold_token_patches_to_native,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType, VitParameters


def _reference_bilinear_pos_emb(
    pos_table: torch.Tensor, grid_size: int, h_patches: int, w_patches: int, merge: int
) -> torch.Tensor:
    """Independent reference implementation of bilinear position interpolation (sglang/HF formula)."""
    grid = pos_table.float().reshape(grid_size, grid_size, -1)

    def _weights(indices: torch.Tensor, target: int, size: int) -> torch.Tensor:
        center = (size / float(target)) * (indices.float() + 0.5)
        dist = (
            torch.arange(size, device=grid.device, dtype=torch.float32)[None, :] + 0.5
        )
        w = (1.0 - (dist - center[:, None]).abs()).clamp(min=0.0)
        return w / w.sum(dim=1, keepdim=True)

    rows = h_patches // merge
    cols = w_patches // merge
    ys = torch.arange(h_patches, device=grid.device)
    xs = torch.arange(w_patches, device=grid.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    # Merge-block-major order (r, c, mh, mw)
    gy_m = gy.reshape(rows, merge, cols, merge).permute(0, 2, 1, 3).reshape(-1)
    gx_m = gx.reshape(rows, merge, cols, merge).permute(0, 2, 1, 3).reshape(-1)
    wy = _weights(gy_m, h_patches, grid_size)
    wx = _weights(gx_m, w_patches, grid_size)
    return torch.einsum("ni,nj,ijd->nd", wy, wx, grid)


def _reference_inkling2_vision_forward(
    model: Inkling2VisionModel,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
) -> torch.Tensor:
    """Exact eager reference matching upstream ``modeling_inkling2.py`` Inkling2VisionModel."""
    cfg = model.config
    merge = cfg.spatial_merge_size
    patch = cfg.patch_size
    dtype = model.proj_out.weight.dtype
    device = model.proj_out.weight.device
    pixel_values = pixel_values.to(device=device, dtype=dtype)

    # 1. Patch projection
    patches = (
        pixel_values.reshape(-1, merge, patch, merge, patch, cfg.num_channels)
        .transpose(2, 3)
        .reshape(-1, cfg.num_channels * patch * patch)
    )
    patch_embeds = F.linear(patches, model.backbone.embeddings.patch_embedding.weight)

    # 2. Interpolated position embeddings + CLS prepending + 1-indexed 2D RoPE coords
    grids = image_grid_thw.cpu().tolist()
    pos_embs = []
    rope_coords = []
    lengths = []
    patch_indices = []
    offset = 0
    for _, rows, cols in grids:
        hp, wp = rows * merge, cols * merge
        n_p = hp * wp
        pos_embs.append(
            _reference_bilinear_pos_emb(
                model.backbone.embeddings.position_embedding,
                cfg.posemb_grid_size,
                hp,
                wp,
                merge,
            ).to(dtype)
        )
        ys = torch.arange(hp, device=device) + 1
        xs = torch.arange(wp, device=device) + 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = (
            torch.stack((gy, gx), dim=-1)
            .reshape(rows, merge, cols, merge, 2)
            .permute(0, 2, 1, 3, 4)
            .reshape(n_p, 2)
        )
        rope_coords.append(torch.zeros((1, 2), dtype=torch.long, device=device))
        rope_coords.append(coords)
        patch_indices.append(torch.arange(offset + 1, offset + 1 + n_p, device=device))
        lengths.append(n_p + 1)
        offset += n_p + 1

    patch_embeds = patch_embeds + torch.cat(pos_embs, dim=0)
    cls_emb = (
        model.backbone.embeddings.class_embedding
        + model.backbone.embeddings.cls_position_embedding
    ).to(dtype)
    hidden = cls_emb.unsqueeze(0).repeat(offset, 1)
    patch_index = torch.cat(patch_indices, dim=0)
    hidden[patch_index] = patch_embeds
    hidden = model.backbone.ln_pre(hidden)

    # 3. Axial 2D RoPE (width first, height second, pairwise interleaved)
    positions = torch.cat(rope_coords, dim=0)
    spatial_dim = cfg.head_dim // 2
    inv_freq = 1.0 / (
        cfg.rope_theta
        ** (
            torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=device)
            / spatial_dim
        )
    )
    freqs = positions[..., None].float() * inv_freq
    cos = torch.cat([freqs[:, 1].cos(), freqs[:, 0].cos()], dim=-1).repeat_interleave(
        2, dim=-1
    )
    sin = torch.cat([freqs[:, 1].sin(), freqs[:, 0].sin()], dim=-1).repeat_interleave(
        2, dim=-1
    )

    def _rot_pair(t: torch.Tensor) -> torch.Tensor:
        t2 = t.view(*t.shape[:-1], -1, 2)
        x1, x2 = t2.unbind(dim=-1)
        return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)

    # 4. Eager attention layers
    scaling = cfg.head_dim**-0.5
    for layer in model.backbone.layers:
        h = layer.ln_1(hidden)
        q = layer.self_attn.q_proj(h).view(-1, cfg.num_attention_heads, cfg.head_dim)
        k = layer.self_attn.k_proj(h).view(-1, cfg.num_attention_heads, cfg.head_dim)
        v = layer.self_attn.v_proj(h).view(-1, cfg.num_attention_heads, cfg.head_dim)
        q = (q.float() * cos[:, None, :] + _rot_pair(q.float()) * sin[:, None, :]).to(
            dtype
        )
        k = (k.float() * cos[:, None, :] + _rot_pair(k.float()) * sin[:, None, :]).to(
            dtype
        )

        attn_outs = []
        for qi, ki, vi in zip(q.split(lengths), k.split(lengths), v.split(lengths)):
            # (H, S, D)
            qh = qi.transpose(0, 1).float()
            kh = ki.transpose(0, 1).float()
            vh = vi.transpose(0, 1).float()
            scores = torch.matmul(qh, kh.transpose(-2, -1)) * scaling
            probs = F.softmax(scores, dim=-1).to(dtype)
            out = torch.matmul(probs.float(), vh).to(dtype).transpose(0, 1)
            attn_outs.append(out)
        attn_out = torch.cat(attn_outs, dim=0).reshape(-1, cfg.hidden_size)
        attn_out = layer.self_attn.out_proj(attn_out)
        hidden = hidden + layer.ls_1.gamma * attn_out

        mlp_out = layer.mlp.c_proj(F.gelu(layer.mlp.c_fc(layer.ln_2(hidden))))
        hidden = hidden + layer.ls_2.gamma * mlp_out

    # 5. Drop CLS + 2x2 merge + projector
    patch_states = hidden[patch_index]
    merged = patch_states.reshape(-1, merge**2 * cfg.hidden_size)
    return model.proj_out(F.gelu(model.proj_in(merged)))


def _init_random_vision_model(
    model: Inkling2VisionModel, seed: int = 42
) -> Inkling2VisionModel:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "ln_" in name and name.endswith(".weight"):
                param.fill_(1.0)
            elif "ln_" in name and name.endswith(".bias"):
                param.zero_()
            elif name.endswith(".gamma"):
                param.copy_(
                    torch.empty(param.shape, dtype=torch.float32)
                    .uniform_(0.05, 0.2, generator=gen)
                    .to(device=param.device, dtype=param.dtype)
                )
            else:
                param.copy_(
                    torch.empty(param.shape, dtype=torch.float32)
                    .normal_(0.0, 0.02, generator=gen)
                    .to(device=param.device, dtype=param.dtype)
                )
    model.eval().requires_grad_(False)
    return model


class Inkling2ImageProcessorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.processor = Inkling2ImageProcessor()

    def test_rgb_exact_tile_and_normalization(self) -> None:
        # 40x80 image -> exactly 1x2 = 2 tokens, zero padding
        arr = np.zeros((40, 80, 3), dtype=np.uint8)
        arr[:, :40, :] = 0
        arr[:, 40:, :] = 255
        img = Image.fromarray(arr, mode="RGB")

        pixel_values, grid_thw = self.processor.preprocess_one(img)
        self.assertEqual(tuple(pixel_values.shape), (2, 40, 40, 3))
        self.assertEqual(grid_thw.tolist(), [[1, 1, 2]])
        self.assertTrue(
            torch.allclose(pixel_values[0], torch.full((40, 40, 3), -1.0), atol=1e-6)
        )
        self.assertTrue(
            torch.allclose(pixel_values[1], torch.full((40, 40, 3), 1.0), atol=1e-6)
        )

    def test_non_multiple_dimensions_and_minus_one_padding(self) -> None:
        # 50x65 -> ceil(50/40)=2 rows, ceil(65/40)=2 cols -> 4 tokens (80x80 padded)
        arr = np.full((50, 65, 3), 127, dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")

        pixel_values, grid_thw = self.processor.preprocess_one(img)
        self.assertEqual(tuple(pixel_values.shape), (4, 40, 40, 3))
        self.assertEqual(grid_thw.tolist(), [[1, 2, 2]])

        # Reconstruct padded 80x80x3 image from raster-ordered tiles
        padded = (
            pixel_values.reshape(2, 2, 40, 40, 3)
            .permute(0, 2, 1, 3, 4)
            .reshape(80, 80, 3)
        )
        expected_real = (127.0 / 255.0 - 0.5) / 0.5
        expected_pad = (-1.0 / 255.0 - 0.5) / 0.5  # -1.0078431...

        # Top-left (0:50, 0:65) must be real pixels (no top/left padding!)
        self.assertTrue(
            torch.allclose(
                padded[:50, :65, :],
                torch.full((50, 65, 3), expected_real),
                atol=1e-6,
            )
        )
        # Right strip (0:50, 65:80) and bottom strip (50:80, 0:80) must be -1.0 fill
        self.assertTrue(
            torch.allclose(
                padded[:50, 65:, :],
                torch.full((50, 15, 3), expected_pad),
                atol=1e-6,
            )
        )
        self.assertTrue(
            torch.allclose(
                padded[50:, :, :],
                torch.full((30, 80, 3), expected_pad),
                atol=1e-6,
            )
        )
        # Verify padded pixel is strictly below black pixel (-1.0)
        self.assertLess(expected_pad, -1.0)

    def test_rgba_checkerboard_alpha_compositing(self) -> None:
        # 16x16 image covers 2x2 checkerboard blocks of size 8x8:
        # (0..7, 0..7) -> 204; (0..7, 8..15) -> 153; (8..15, 0..7) -> 153; (8..15, 8..15) -> 204
        rgba = torch.zeros((4, 16, 16), dtype=torch.uint8)
        # Row block 0: alpha=0 (fully transparent -> pure checkerboard)
        rgba[:3, :8, :] = 10
        rgba[3, :8, :] = 0
        # Row block 1 left: alpha=255 (fully opaque -> pure foreground)
        rgba[0, 8:, :8] = 42
        rgba[1, 8:, :8] = 100
        rgba[2, 8:, :8] = 200
        rgba[3, 8:, :8] = 255
        # Row block 1 right: alpha=128 (semi-transparent -> exact integer blend with bg=204)
        rgba[0, 8:, 8:] = 50
        rgba[1, 8:, 8:] = 100
        rgba[2, 8:, 8:] = 250
        rgba[3, 8:, 8:] = 128

        rgb = composite_rgba_on_checkerboard(rgba)
        self.assertEqual(tuple(rgb.shape), (3, 16, 16))
        self.assertEqual(rgb.dtype, torch.uint8)
        # Fully transparent top-left -> 204, top-right -> 153
        self.assertTrue(torch.all(rgb[:, :8, :8] == 204))
        self.assertTrue(torch.all(rgb[:, :8, 8:] == 153))
        # Fully opaque bottom-left -> exact foreground
        self.assertTrue(torch.all(rgb[0, 8:, :8] == 42))
        self.assertTrue(torch.all(rgb[1, 8:, :8] == 100))
        self.assertTrue(torch.all(rgb[2, 8:, :8] == 200))
        # Semi-transparent bottom-right (bg=204): ((fg * 128 + 204 * 127 + 127) // 255)
        for ch, fg in ((0, 50), (1, 100), (2, 250)):
            expected = (fg * 128 + 204 * (255 - 128) + 127) // 255
            self.assertTrue(torch.all(rgb[ch, 8:, 8:] == expected))

        # Verify PIL RGBA path produces identical pixels to direct tensor path
        pil_rgba = Image.fromarray(rgba.permute(1, 2, 0).numpy(), mode="RGBA")
        pv_pil, grid_pil = self.processor.preprocess_one(pil_rgba)
        pv_ten, grid_ten = self.processor.preprocess_one(rgba)
        self.assertEqual(grid_pil.tolist(), [[1, 1, 1]])
        self.assertEqual(grid_ten.tolist(), [[1, 1, 1]])
        self.assertTrue(torch.equal(pv_pil, pv_ten))

    def test_aspect_ratios_and_optional_resize(self) -> None:
        for h, w in ((1, 1), (39, 41), (40, 40), (200, 37), (37, 200)):
            img = Image.fromarray(np.full((h, w, 3), 128, dtype=np.uint8), mode="RGB")
            pv, grid = self.processor.preprocess_one(img)
            exp_r, exp_c = math.ceil(h / 40), math.ceil(w / 40)
            self.assertEqual(grid.tolist(), [[1, exp_r, exp_c]])
            self.assertEqual(tuple(pv.shape), (exp_r * exp_c, 40, 40, 3))

        # Optional max_pixels resize shrinks oversized image while keeping aspect ratio
        big = Image.fromarray(np.full((400, 800, 3), 100, dtype=np.uint8), mode="RGB")
        pv_resized, grid_resized = self.processor.preprocess_one(
            big, max_pixels=80 * 160
        )
        self.assertEqual(grid_resized.tolist(), [[1, 2, 4]])
        self.assertEqual(tuple(pv_resized.shape), (8, 40, 40, 3))

    def test_unfold_patches_channels_last_layout(self) -> None:
        # 1 token tile (40x40x3) -> 4 native patches (20x20x3 = 1200)
        tile = torch.arange(1 * 40 * 40 * 3, dtype=torch.float32).reshape(1, 40, 40, 3)
        native = unfold_token_patches_to_native(
            tile, patch_size=20, spatial_merge_size=2
        )
        self.assertEqual(tuple(native.shape), (4, 1200))
        # Patch 0 = top-left (0:20, 0:20, :), Patch 1 = top-right (0:20, 20:40, :),
        # Patch 2 = bottom-left (20:40, 0:20, :), Patch 3 = bottom-right (20:40, 20:40, :)
        self.assertTrue(torch.equal(native[0], tile[0, :20, :20, :].reshape(-1)))
        self.assertTrue(torch.equal(native[1], tile[0, :20, 20:, :].reshape(-1)))
        self.assertTrue(torch.equal(native[2], tile[0, 20:, :20, :].reshape(-1)))
        self.assertTrue(torch.equal(native[3], tile[0, 20:, 20:, :].reshape(-1)))

    def test_config_from_checkpoint_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            proc_json = {
                "image_processor": {
                    "do_convert_rgb": True,
                    "do_normalize": True,
                    "do_rescale": True,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "rescale_factor": 0.00392156862745098,
                    "size": {"height": 40, "width": 40},
                },
                "image_token": DEFAULT_IMAGE_TOKEN,
            }
            with open(os.path.join(tmpdir, "processor_config.json"), "w") as f:
                json.dump(proc_json, f)
            cfg = Inkling2ImageProcessorConfig.from_checkpoint(tmpdir)
            self.assertEqual(cfg.tile_height, 40)
            self.assertEqual(cfg.tile_width, 40)
            self.assertEqual(cfg.image_token, DEFAULT_IMAGE_TOKEN)
            self.assertEqual(cfg.image_token_id, DEFAULT_IMAGE_TOKEN_ID)


class Inkling2VisionModelTest(unittest.TestCase):
    def test_checkpoint_state_dict_keys_small_and_mini(self) -> None:
        for text_hidden in (4608, 2304):
            cfg = Inkling2VisionConfig(text_hidden_size=text_hidden)
            model = Inkling2VisionModel(cfg, dtype=torch.bfloat16)
            sd = model.state_dict()
            # 4 embeddings + 2 ln_pre + 23 * 18 layer params + 2 projector weights = 422
            self.assertEqual(len(sd), 422)
            self.assertEqual(
                tuple(sd["backbone.embeddings.patch_embedding.weight"].shape),
                (1024, 1200),
            )
            self.assertEqual(
                tuple(sd["backbone.embeddings.position_embedding"].shape), (1024, 1024)
            )
            self.assertEqual(
                tuple(sd["backbone.embeddings.class_embedding"].shape), (1024,)
            )
            self.assertEqual(
                tuple(sd["backbone.embeddings.cls_position_embedding"].shape), (1024,)
            )
            self.assertEqual(tuple(sd["backbone.ln_pre.weight"].shape), (1024,))
            self.assertEqual(tuple(sd["backbone.layers.0.ls_1.gamma"].shape), (1024,))
            self.assertEqual(
                tuple(sd["backbone.layers.22.mlp.c_fc.weight"].shape), (4096, 1024)
            )
            self.assertEqual(tuple(sd["proj_in.weight"].shape), (4096, 4096))
            self.assertEqual(tuple(sd["proj_out.weight"].shape), (text_hidden, 4096))
            # Non-persistent rotary buffer must not leak into state_dict
            self.assertFalse(any("inv_freq" in k for k in sd))

    def test_numerical_parity_cpu_fp32_batched_and_isolation(self) -> None:
        # Compact 4-layer config for fast exact CPU FP32 parity against upstream reference
        cfg = Inkling2VisionConfig(
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            mlp_ratio=4.0,
            posemb_grid_size=8,
            projection_hidden_dim=256,
            text_hidden_size=192,
        )
        model = _init_random_vision_model(
            Inkling2VisionModel(cfg, dtype=torch.float32, use_flash_attn=False), seed=7
        )
        proc = Inkling2ImageProcessor()
        rng = np.random.default_rng(123)
        img1 = Image.fromarray(
            rng.integers(0, 256, (65, 95, 3), dtype=np.uint8), mode="RGB"
        )
        img2 = Image.fromarray(
            rng.integers(0, 256, (40, 120, 4), dtype=np.uint8), mode="RGBA"
        )
        batch = proc([img1, img2])

        with torch.no_grad():
            out = model(batch["pixel_values"], batch["image_grid_thw"])
            ref = _reference_inkling2_vision_forward(
                model, batch["pixel_values"], batch["image_grid_thw"]
            )

        self.assertEqual(tuple(out.shape), (2 * 3 + 1 * 3, 192))
        cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        max_diff = (out - ref).abs().max().item()
        self.assertGreater(cos, 0.999999)
        self.assertLess(max_diff, 1e-5)

        # Verify zero cross-image leakage in varlen packed attention
        pv1, g1 = proc.preprocess_one(img1)
        pv2, g2 = proc.preprocess_one(img2)
        with torch.no_grad():
            out1 = model(pv1, g1)
            out2 = model(pv2, g2)
        self.assertTrue(torch.allclose(out[:6], out1, atol=1e-5))
        self.assertTrue(torch.allclose(out[6:], out2, atol=1e-5))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_full_23l_bf16_cuda_parity_and_flash_vs_sdpa(self) -> None:
        for text_hidden in (2304, 4608):
            cfg = Inkling2VisionConfig(text_hidden_size=text_hidden)
            model = Inkling2VisionModel(cfg, dtype=torch.bfloat16).to("cuda")
            _init_random_vision_model(model, seed=text_hidden)

            proc = Inkling2ImageProcessor()
            rng = np.random.default_rng(text_hidden)
            img_a = Image.fromarray(
                rng.integers(0, 256, (75, 110, 3), dtype=np.uint8), mode="RGB"
            )
            img_b = Image.fromarray(
                rng.integers(0, 256, (40, 40, 4), dtype=np.uint8), mode="RGBA"
            )
            batch = proc([img_a, img_b])

            with torch.inference_mode():
                out_flash = model(
                    batch["pixel_values"], batch["image_grid_thw"], use_flash_attn=True
                )
                out_sdpa = model(
                    batch["pixel_values"], batch["image_grid_thw"], use_flash_attn=False
                )
                ref = _reference_inkling2_vision_forward(
                    model, batch["pixel_values"], batch["image_grid_thw"]
                )

            self.assertEqual(tuple(out_flash.shape), (2 * 3 + 1 * 1, text_hidden))
            self.assertEqual(out_flash.dtype, torch.bfloat16)
            cos_ref = F.cosine_similarity(
                out_flash.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            cos_sdpa = F.cosine_similarity(
                out_flash.float().flatten(), out_sdpa.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos_ref, 0.9999)
            self.assertGreater(cos_sdpa, 0.9999)

    def test_empty_grid_returns_empty_embeddings(self) -> None:
        cfg = Inkling2VisionConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            projection_hidden_dim=128,
            text_hidden_size=96,
        )
        model = Inkling2VisionModel(cfg, dtype=torch.float32)
        out = model(
            torch.empty((0, 40, 40, 3), dtype=torch.float32),
            torch.empty((0, 3), dtype=torch.int64),
        )
        self.assertEqual(tuple(out.shape), (0, 96))


class Inkling2MultimodalMixinTest(unittest.TestCase):
    def test_mixin_registration_and_vit_weight_prefix(self) -> None:
        for model_type in ("inkling2", "inkling2_loop"):
            self.assertIs(get_multimodal_mixin_cls(model_type), Inkling2MultimodalMixin)

        params = VitParameters()
        params.config = {
            "vision_config": {
                "native_patch_size": 20,
                "adapter_merge_size": 2,
                "hidden_size": 1024,
                "num_hidden_layers": 23,
                "num_attention_heads": 16,
                "mlp_ratio": 4.0,
                "posemb_grid_size": 32,
                "projection_hidden_dim": 4096,
                "projector_bias": False,
                "layer_norm_eps": 1e-5,
            },
            "text_config": {"hidden_size": 4608},
        }
        mm_part = Inkling2ImageEmbedding(params)
        self.assertEqual(mm_part.visual.text_hidden_size, 4608)
        self.assertEqual(mm_part.image_token_id, DEFAULT_IMAGE_TOKEN_ID)

        vw = Inkling2VitWeight({"visual": mm_part.visual}, with_prefix=False)
        self.assertEqual(vw.ckpt_prefix, "model.visual.")
        self.assertEqual(vw.ft_prefix, "self.mm_part.visual.")
        self.assertEqual(len(vw.weight_names), 422)
        self.assertIn("backbone.embeddings.patch_embedding.weight", vw.weight_names)
        self.assertIn("proj_out.weight", vw.weight_names)

    def test_preprocess_input_preserves_rgba_and_embedding_contract(self) -> None:
        params = VitParameters()
        params.config = {
            "vision_config": {
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "mlp_ratio": 4.0,
                "posemb_grid_size": 8,
                "projection_hidden_dim": 128,
                "projector_bias": False,
                "text_hidden_size": 96,
            }
        }
        mm_part = Inkling2ImageEmbedding(params, use_flash_attn=False)
        _init_random_vision_model(mm_part.visual, seed=99)

        with tempfile.TemporaryDirectory() as tmpdir:
            rgba = np.zeros((45, 70, 4), dtype=np.uint8)
            rgba[:, :, 0] = 200
            rgba[:, :, 3] = 0  # fully transparent -> must become checkerboard
            img_path = os.path.join(tmpdir, "alpha.png")
            Image.fromarray(rgba, mode="RGBA").save(img_path)

            mm_in = MultimodalInput(
                img_path, MMUrlType.IMAGE, torch.empty(0), MMPreprocessConfig()
            )
            mm_part.validate_inputs([mm_in])
            vit_cfg = VitConfig()
            data = Inkling2ImageEmbedding.preprocess_input(
                [mm_in], vit_cfg, **mm_part.get_preprocess_params()
            )
            pv, grid = data
            self.assertEqual(grid.tolist(), [[1, 2, 2]])
            # Verify top-left 8x8 block became checkerboard light=204, NOT black 0
            expected_light = (204.0 / 255.0 - 0.5) / 0.5
            self.assertTrue(
                torch.allclose(
                    pv[0, :8, :8, :], torch.full((8, 8, 3), expected_light), atol=1e-6
                )
            )

            est = mm_part.estimate_work(data, MMUrlType.IMAGE)
            self.assertIsNotNone(est)
            assert est is not None
            self.assertEqual(est.output_tokens, 4)
            self.assertEqual(est.input_patches, 4 * 4 + 1)

            emb, pos = mm_part.embedding(data)
            self.assertIsNone(pos)
            self.assertEqual(tuple(emb.shape), (4, 96))

            # Batched embedding matches single embedding
            batch_res = mm_part.batched_embedding(
                [data, data], [MMUrlType.IMAGE, MMUrlType.IMAGE]
            )
            self.assertEqual(len(batch_res), 2)
            for b_emb, b_pos in batch_res:
                self.assertIsNone(b_pos)
                self.assertTrue(torch.allclose(b_emb, emb, atol=1e-5))

        # Reject non-image modalities
        bad_video = MultimodalInput(
            "x.mp4", MMUrlType.VIDEO, torch.empty(0), MMPreprocessConfig()
        )
        with self.assertRaises(ValueError):
            mm_part.validate_inputs([bad_video])

    def test_load_weights_from_safetensors_dir(self) -> None:
        from safetensors.torch import save_file

        cfg = Inkling2VisionConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            posemb_grid_size=8,
            projection_hidden_dim=128,
            text_hidden_size=96,
        )
        src = _init_random_vision_model(
            Inkling2VisionModel(cfg, dtype=torch.bfloat16), seed=11
        )
        dst = Inkling2VisionModel(cfg, dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_tensors = {
                f"model.visual.{k}": v.cpu() for k, v in src.state_dict().items()
            }
            save_file(
                ckpt_tensors, os.path.join(tmpdir, "model-00001-of-00001.safetensors")
            )
            count = load_inkling2_vision_weights_from_dir(
                dst, tmpdir, device="cpu", dtype=torch.bfloat16
            )
            self.assertEqual(count, len(src.state_dict()))
            for k, v in src.state_dict().items():
                self.assertTrue(torch.equal(dst.state_dict()[k], v))


if __name__ == "__main__":
    unittest.main()
