"""Checkpoint-native vision tower and media sidecars for GLM Loop."""

import json
import math
from pathlib import Path

import torch

from rtp_llm.multimodal.mm_embedding_cache import GLM54_VISION_LAYOUT_MAGIC

from .glm5_3_flash_mixin import (
    GLM53_MM_LAYOUT_MAGIC,
    Glm53FlashImageEmbedding,
    Glm53FlashMixin,
    Glm53FlashVitWeight,
)


def configure_glm54_vit(config, checkpoint_config, checkpoint_path):
    vision = dict(checkpoint_config["vision_config"])
    if vision.get("model_type", "glm_loop_vision") not in (
        "glm_loop_vision",
        "glm5_next_vision",
    ):
        raise ValueError("Unsupported GLM Loop vision model type")
    for field, alias in (
        ("num_heads", "num_attention_heads"),
        ("depth", "num_hidden_layers"),
    ):
        if alias in vision:
            if field in vision and vision[field] != vision[alias]:
                raise ValueError(f"GLM Loop vision {field} conflicts with {alias}")
            vision[field] = vision[alias]
    if vision.get("hidden_act", "silu") not in ("silu", "swish"):
        raise ValueError("GLM Loop vision requires a SwiGLU activation")
    for field, default in (
        ("depth", 24),
        ("hidden_size", 1024),
        ("num_heads", 16),
        ("in_channels", 3),
        ("patch_size", 14),
        ("temporal_patch_size", 2),
        ("spatial_merge_size", 2),
        ("intermediate_size", 4096),
        ("out_hidden_size", 1536),
        ("projection_intermediate_size", 10240),
    ):
        value = vision.setdefault(field, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"GLM Loop vision {field} must be a positive integer")
    if vision["hidden_size"] % (4 * vision["num_heads"]):
        raise ValueError("GLM Loop vision head dimension must be divisible by four")
    if vision["out_hidden_size"] != config.hidden_size:
        raise ValueError("GLM Loop vision output width must match the language model")
    rms_norm_eps = float(vision.get("rms_norm_eps", 1e-5))
    rope = vision.get("rope_parameters") or {}
    if rope.get("rope_type", "axial") != "axial":
        raise ValueError("GLM Loop vision requires axial 2D RoPE")
    rope_theta = float(rope.get("rope_theta", 10000.0))
    if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0:
        raise ValueError("GLM Loop vision RMSNorm epsilon must be positive and finite")
    if not math.isfinite(rope_theta) or rope_theta <= 0:
        raise ValueError("GLM Loop vision RoPE theta must be positive and finite")
    bias = vision.get("attention_bias", True)
    if type(bias) is not bool:
        raise ValueError("GLM Loop vision attention_bias must be boolean")
    vision.update(
        attention_bias=bias,
        attention_output_bias=bias,
        mlp_bias=bias,
        rms_norm_eps=rms_norm_eps,
        qk_norm_eps=rms_norm_eps,
        merger_norm_eps=rms_norm_eps,
        axial_rope_theta=rope_theta,
    )
    limit = vision.get("swiglu_limit")
    if limit is not None:
        limit = float(limit)
        if not math.isfinite(limit):
            raise ValueError("GLM Loop vision SwiGLU clamp must be finite")
        if limit <= 0:
            limit = None
    with (Path(checkpoint_path) / "processor_config.json").open(encoding="utf-8") as f:
        processor = json.load(f)
    for media_type in ("image", "video"):
        media = processor.get(f"{media_type}_processor")
        if not isinstance(media, dict):
            raise ValueError(f"GLM Loop checkpoint lacks its {media_type} processor")
        for field, expected in (
            ("patch_size", vision["patch_size"]),
            ("temporal_patch_size", vision["temporal_patch_size"]),
            ("merge_size", vision["spatial_merge_size"]),
        ):
            if media.get(field) != expected:
                raise ValueError(
                    f"GLM Loop {media_type} processor {field} disagrees with the tower"
                )
        if media.get("resize_mode") not in (None, "pad", "resize"):
            raise ValueError(f"Unsupported GLM Loop {media_type} processor resize mode")

    special_token_ids = {
        name: int(checkpoint_config[f"{name}_token_id"])
        for name in ("image_start", "image_end", "video_start", "video_end")
    }
    config.mm_model_config.is_multimodal = True
    config.mm_model_config.include_sep_tokens = False
    config.mm_model_config.mm_sep_tokens = [
        [special_token_ids["image_start"], special_token_ids["image_end"]],
        [special_token_ids["video_start"], special_token_ids["video_end"]],
    ]
    config.mm_model_config.mm_position_ids_style = 2
    config.mm_related_params.config.update(
        {
            "ckpt_path": checkpoint_path,
            "vision_config": vision,
            "processor_config": processor,
            "swiglu_limit": limit,
            "vision_special_token_ids": special_token_ids,
        }
    )


class Glm54ImageEmbedding(Glm53FlashImageEmbedding):
    supports_inspection_sources = True
    uses_routing_segments = True
    timestamp_tokenizer_model_type = "glm_5"

    def __init__(self, mm_related_params):
        super().__init__(mm_related_params)
        for media_type, processor in (
            ("image", self.processor),
            ("video", self.video_processor),
        ):
            config = self.processor_config[f"{media_type}_processor"]
            processor.rescale_factor = config.get("rescale_factor", 1 / 255)
            processor.do_normalize = config.get("do_normalize", True)

    def get_preprocess_params(self):
        return dict(
            super().get_preprocess_params(), use_checkpoint_processor_options=True
        )

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, **kwargs):
        if len(data_list) != len(mm_types):
            raise ValueError("GLM54 media and type counts differ")
        if len(data_list) < 2 or self._device.type != "cuda":
            return super().batched_embedding(data_list, mm_types, **kwargs)

        grids = []
        sizes = []
        for data in data_list:
            grid = data[1].cpu()
            if grid.shape != (1, 3):
                raise ValueError("GLM Loop expects a single media grid per ViT result")
            frames, height, width = grid[0].tolist()
            merge = self.visual.spatial_merge_size
            if (
                frames <= 0
                or height <= 0
                or width <= 0
                or height % merge
                or width % merge
            ):
                raise ValueError(
                    "GLM Loop vision grid does not match the spatial merge"
                )
            if data[0].shape[0] != frames * height * width:
                raise ValueError("GLM Loop patch count does not match the media grid")
            if len(data) == 2 and frames != 1:
                raise ValueError(
                    "GLM Loop expects a still image to have one temporal patch"
                )
            if len(data) > 2 and len(data[2]) != frames:
                raise ValueError(
                    "GLM Loop timestamp count does not match temporal grid"
                )
            grids.append(grid)
            sizes.append(frames * height * width // (merge * merge))

        pixels = torch.cat(
            [data[0].to(self._device, dtype=self._data_type) for data in data_list]
        )
        embeddings = self.visual(pixels, torch.cat(grids), preserve_media_shapes=True)
        return [
            self._format_embeddings(features.clone(), data)
            for features, data in zip(embeddings.split(sizes), data_list)
        ]

    def _format_embeddings(self, embeddings, data):
        grid_thw = data[1]
        if grid_thw.shape != (1, 3):
            raise ValueError("GLM Loop expects a single media grid per ViT result")
        frames, height, width = grid_thw[0].tolist()
        merge = self.visual.spatial_merge_size
        if frames <= 0 or height <= 0 or width <= 0 or height % merge or width % merge:
            raise ValueError("GLM Loop vision grid does not match the spatial merge")
        if len(data) == 2 and frames != 1:
            raise ValueError(
                "GLM Loop expects a still image to have one temporal patch"
            )
        grid_h, grid_w = height // merge, width // merge
        if embeddings.shape != (
            frames * grid_h * grid_w,
            self.visual.config.out_hidden_size,
        ):
            raise ValueError("GLM Loop vision output does not match the media grid")
        h, w = torch.meshgrid(
            torch.arange(grid_h, dtype=torch.int32, device="cpu"),
            torch.arange(grid_w, dtype=torch.int32, device="cpu"),
            indexing="ij",
        )
        # Text timestamps separate video frames. Coordinates restart within
        # each frame; the prompt position generator applies its text offset.
        positions = torch.stack((torch.zeros_like(h), h, w), dim=-1).reshape(-1, 3)
        frame_embeddings, _, layouts = super()._format_embeddings(embeddings, data)
        for layout in layouts:
            if layout[0] != GLM53_MM_LAYOUT_MAGIC:
                raise ValueError("Invalid GLM Loop vision layout")
            layout[0] = GLM54_VISION_LAYOUT_MAGIC
        return frame_embeddings, [positions] * frames, layouts


class Glm54VitMixin(Glm53FlashMixin):
    def _init_multimodal(self):
        self.mm_part = Glm54ImageEmbedding(self.mm_related_params)
        self.mm_related_params.vit_weights = Glm53FlashVitWeight(
            {"vit": self.mm_part.visual}
        )
