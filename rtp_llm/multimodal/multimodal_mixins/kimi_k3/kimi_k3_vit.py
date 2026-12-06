"""Kimi-K3 MoonViT configuration and assembly."""

import json
import math
import os
import threading
from io import BytesIO
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from PIL import Image, ImageOps
from transformers import AutoTokenizer
from transformers.configuration_utils import PretrainedConfig

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.multimodal.mm_error_messages import raise_mm
from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_image_processor import (
    EXIF_TRANSPOSE_ORIENTATIONS,
    MAX_KIMI_K3_IMAGE_PIXELS,
    KimiK3VisionProcessor,
    normalize_kimi_k3_image,
)
from rtp_llm.multimodal.multimodal_mixins.kimi_k3.kimi_k3_moonvit import (
    MoonViT3dPretrainedModel,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    ImageEmbeddingInterface,
    MMWorkEstimate,
)
from rtp_llm.multimodal.multimodal_util import MMUrlType, get_bytes_io_from_url

# Serialize MoonViT forwards; the vision tower is shared across the media
# preprocessing thread pool and is not safe to run concurrently.
mm_lock = threading.Lock()


class KimiK3VisionConfig(PretrainedConfig):
    """Vision-only subset of the K3 checkpoint configuration."""

    model_type = "kimi_k3_vision"

    def __init__(
        self,
        vt_hidden_size: int = 1024,
        vt_intermediate_size: int = 4096,
        vt_num_hidden_layers: int = 27,
        vt_num_attention_heads: int = 12,
        qkv_hidden_size: int = 1536,
        patch_size: int = 14,
        num_channels: int = 3,
        merge_kernel_size=(2, 2),
        merge_type: str = "sd2_tpool",
        mm_projector_type: str = "patchmergerv2",
        mm_hidden_size: int | None = None,
        text_hidden_size: int = 7168,
        projector_hidden_act: str = "gelu",
        projector_ln_eps: float = 1e-5,
        init_pos_emb_height: int = 64,
        init_pos_emb_width: int = 64,
        init_pos_emb_time: int = 4,
        pos_emb_type: str = "divided_fixed",
        pos_emb_interpolation_mode: str = "bilinear",
        video_attn_type: str = "spatial_temporal",
        norm_type: str = "rmsnorm",
        mlp_type: str = "mlp2",
        attn_bias: bool = False,
        linear_bias: bool = False,
        patch_embed_proj_bias: bool = False,
        rope_theta: float = 10000.0,
        max_pos_emb_height: int = 512,
        max_pos_emb_width: int = 512,
        **kwargs: Any,
    ) -> None:
        self.vt_hidden_size = vt_hidden_size
        self.vt_intermediate_size = vt_intermediate_size
        self.vt_num_hidden_layers = vt_num_hidden_layers
        self.vt_num_attention_heads = vt_num_attention_heads
        self.qkv_hidden_size = qkv_hidden_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.merge_kernel_size = (
            [merge_kernel_size, merge_kernel_size]
            if type(merge_kernel_size) is int
            else list(merge_kernel_size)
        )
        self.merge_type = merge_type
        self.mm_projector_type = mm_projector_type
        self.mm_hidden_size = (
            mm_hidden_size if mm_hidden_size is not None else vt_hidden_size
        )
        self.text_hidden_size = text_hidden_size
        self.projector_hidden_act = projector_hidden_act
        self.projector_ln_eps = projector_ln_eps
        self.init_pos_emb_height = init_pos_emb_height
        self.init_pos_emb_width = init_pos_emb_width
        self.init_pos_emb_time = init_pos_emb_time
        self.pos_emb_type = pos_emb_type
        self.pos_emb_interpolation_mode = pos_emb_interpolation_mode
        self.video_attn_type = video_attn_type
        self.norm_type = norm_type
        self.mlp_type = mlp_type
        self.attn_bias = attn_bias
        self.linear_bias = linear_bias
        self.patch_embed_proj_bias = patch_embed_proj_bias
        self.rope_theta = rope_theta
        self.max_pos_emb_height = max_pos_emb_height
        self.max_pos_emb_width = max_pos_emb_width
        super().__init__(**kwargs)


class KimiK3PatchMergerMLPV2(nn.Module):
    """K3 patch merger matching mm_projector checkpoint names."""

    def __init__(self, config: KimiK3VisionConfig) -> None:
        super().__init__()
        merge_h, merge_w = config.merge_kernel_size
        self.hidden_size = config.mm_hidden_size * merge_h * merge_w
        if config.mm_projector_type != "patchmergerv2":
            raise NotImplementedError(
                f"mm_projector_type={config.mm_projector_type} not supported"
            )
        if config.projector_hidden_act != "gelu":
            raise ValueError(
                "KimiK3PatchMergerMLPV2 only supports projector_hidden_act='gelu', "
                f"got {config.projector_hidden_act!r}"
            )
        proj_in = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        proj_out = nn.Linear(self.hidden_size, config.text_hidden_size, bias=False)
        self.proj = nn.Sequential(proj_in, nn.GELU(), proj_out)
        self.post_norm = nn.RMSNorm(
            config.text_hidden_size, eps=config.projector_ln_eps
        )
        for module in (proj_in, proj_out):
            nn.init.trunc_normal_(module.weight, std=math.sqrt(2 / module.in_features))

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        hidden = image_features.flatten(start_dim=-2)
        return self.post_norm(self.proj(hidden))


@torch.inference_mode()
def mm_projector_forward(
    mm_projector: KimiK3PatchMergerMLPV2,
    vision_outputs: List[torch.Tensor],
) -> List[torch.Tensor]:
    if len(vision_outputs) == 1:
        return [mm_projector(vision_outputs[0])]
    lengths = [output.shape[0] for output in vision_outputs]
    batched = torch.cat(vision_outputs, dim=0)
    projected = mm_projector(batched)
    return list(torch.split(projected, lengths, dim=0))


class KimiK3ImageEmbedding(ImageEmbeddingInterface):
    """K3 MoonViT and projector exposed through RTP-LLM's image interface."""

    def __init__(self, mm_related_params) -> None:
        config = mm_related_params.config or {}
        vision_config = config["vision_config"] if "vision_config" in config else None
        self.vision_config = KimiK3VisionConfig(**(vision_config or {}))
        self.vision_tower = MoonViT3dPretrainedModel(self.vision_config)
        self.mm_projector = KimiK3PatchMergerMLPV2(self.vision_config)
        self.image_processor = KimiK3VisionProcessor(config["media_proc_cfg"])
        self._ckpt_path = config["ckpt_path"] if "ckpt_path" in config else None
        self._tokenizer = None
        self._word_embedding_weight = None
        self._text_embedding_cache: Optional[Dict[int, torch.Tensor]] = None
        self._embed_shard_path: Optional[str] = None

    @property
    def _device(self):
        return self.vision_tower.patch_embed.proj.weight.device

    @property
    def _data_type(self):
        return self.vision_tower.patch_embed.proj.weight.dtype

    def _work_geometry(self, image: Image.Image) -> tuple[int, int]:
        if not issubclass(type(image), Image.Image):
            raise TypeError(
                f"Kimi-K3 work estimation expects PIL.Image, got {type(image)}"
            )

        processor_config = self.image_processor.media_proc_cfg
        patch_size = int(processor_config["patch_size"])
        merge_size = int(processor_config["merge_kernel_size"])
        resize = self.image_processor.resize_config_for_size(*image.size)
        padded_height = int(resize["new_height"]) + int(resize["pad_height"])
        padded_width = int(resize["new_width"]) + int(resize["pad_width"])
        if padded_height <= 0 or padded_width <= 0:
            raise ValueError(
                "Kimi-K3 resize produced a non-positive padded size: "
                f"{(padded_height, padded_width)}"
            )
        if padded_height % patch_size or padded_width % patch_size:
            raise ValueError(
                "Kimi-K3 resized image is not patch-aligned: "
                f"{(padded_height, padded_width)} vs patch size {patch_size}"
            )

        grid_h = padded_height // patch_size
        grid_w = padded_width // patch_size
        if grid_h % merge_size or grid_w % merge_size:
            raise ValueError(
                f"Kimi-K3 patch grid {(grid_h, grid_w)} is not merge-aligned "
                f"to {merge_size}"
            )
        return grid_h * grid_w, (grid_h // merge_size) * (grid_w // merge_size)

    def _estimated_workspace_bytes(self, input_patches: int, output_tokens: int) -> int:
        # Estimate per-forward activations using the loaded tower's compute dtype.
        # Static weights and transport staging are outside this workspace budget.
        dtype_bytes = self.vision_tower.patch_embed.proj.weight.element_size()
        config = self.vision_config
        qkv_hidden_size = config.qkv_hidden_size or config.vt_hidden_size
        vision_elements = input_patches * (
            config.num_channels * config.patch_size**2
            + 2 * config.vt_hidden_size
            + 6 * qkv_hidden_size
            + 2 * config.vt_intermediate_size
        )
        projector_elements = (
            2 * input_patches * config.mm_hidden_size
            + output_tokens * config.text_hidden_size
        )
        embedding_bytes = output_tokens * config.text_hidden_size * dtype_bytes
        return dtype_bytes * (vision_elements + projector_elements) + embedding_bytes

    def estimate_work(
        self, data: Any, mm_type: Optional[MMUrlType] = None
    ) -> MMWorkEstimate:
        if mm_type not in (None, MMUrlType.DEFAULT, MMUrlType.IMAGE):
            raise ValueError("Kimi-K3 only supports image multimodal inputs")

        input_patches, output_tokens = self._work_geometry(data)
        return MMWorkEstimate(
            input_patches=input_patches,
            output_tokens=output_tokens,
            estimated_workspace_bytes=self._estimated_workspace_bytes(
                input_patches, output_tokens
            ),
            max_attention_segment=input_patches,
            attention_work=input_patches**2,
        )

    def get_batch_work_budget(self, max_batch_media: int) -> Optional[MMWorkEstimate]:
        if max_batch_media >= 1 << 30:
            return None

        reference_patches = self.image_processor.max_padded_patch_count()
        merge_size = int(self.image_processor.media_proc_cfg["merge_kernel_size"])
        reference_output_tokens = reference_patches // merge_size**2
        # Additive costs scale with image count; the largest attention segment
        # remains bounded by one reference image.
        return MMWorkEstimate(
            input_patches=reference_patches * max_batch_media,
            output_tokens=reference_output_tokens * max_batch_media,
            estimated_workspace_bytes=self._estimated_workspace_bytes(
                reference_patches, reference_output_tokens
            )
            * max_batch_media,
            max_attention_segment=reference_patches,
            attention_work=reference_patches**2 * max_batch_media,
        )

    @staticmethod
    def preprocess_input(mm_inputs, vit_config, **kwargs):
        assert len(mm_inputs) == 1
        mm_input = mm_inputs[0]
        if mm_input.mm_type not in (MMUrlType.DEFAULT, MMUrlType.IMAGE):
            raise_mm(
                f"Kimi-K3 only supports image multimodal inputs, got {mm_input.mm_type!r}"
            )
        data = get_bytes_io_from_url(
            mm_input.url,
            vit_config.download_headers,
            max_file_size_kb=vit_config.mm_image_max_file_size_kb,
        )
        # The URL cache can return a shared BytesIO to parallel requests.
        # Decode from a private cursor so one request cannot seek another.
        data = BytesIO(data.getbuffer())
        try:
            with Image.open(data) as image:
                width, height = image.size
                if width * height <= 0 or width * height > MAX_KIMI_K3_IMAGE_PIXELS:
                    raise ValueError(
                        f"Kimi-K3 image pixel count {width * height} ({width}x{height}) "
                        f"exceeds limit {MAX_KIMI_K3_IMAGE_PIXELS}"
                    )
                transparency = image.info.get("transparency")
                exif = image.getexif()
                is_heif = image.format in ("HEIF", "HEIC")
                if is_heif:
                    detached = Image.frombytes(image.mode, image.size, image.tobytes())
                    if transparency is not None:
                        detached.info["transparency"] = transparency
                    if exif:
                        detached.info["exif"] = exif.tobytes()
                    image = detached
                if exif and exif.get(274) in EXIF_TRANSPOSE_ORIENTATIONS:
                    transposed = ImageOps.exif_transpose(image)
                    if (
                        transparency is not None
                        and "transparency" not in transposed.info
                    ):
                        transposed.info["transparency"] = transparency
                    return transposed
                return image if is_heif else image.copy()
        except Exception as exc:
            raise FtRuntimeException(
                ExceptionType.MM_WRONG_FORMAT_ERROR,
                f"Failed to open Kimi K3 image: {exc}",
            ) from exc

    def _image_embedding_microbatch(
        self, images: List[Image.Image]
    ) -> List[torch.Tensor]:
        medias = [{"type": "image", "image": image} for image in images]
        processed = self.image_processor.preprocess(medias, return_tensors="pt")
        pixel_values = processed["pixel_values"]
        if self._device.type == "cuda":
            staged = torch.empty(
                pixel_values.shape,
                dtype=self._data_type,
                pin_memory=True,
            )
            staged.copy_(pixel_values)
            pixel_values = staged.to(device=self._device, non_blocking=True)
        else:
            pixel_values = pixel_values.to(device=self._device, dtype=self._data_type)
        # Shape metadata stays on CPU so Python consumers never synchronize CUDA.
        grid_thws = processed["grid_thws"]
        vision_outputs = self.vision_tower(pixel_values, grid_thws)
        return mm_projector_forward(self.mm_projector, vision_outputs)

    @torch.inference_mode()
    def image_embedding(self, images: List[Image.Image]) -> List[torch.Tensor]:
        if not images:
            return []
        normalized = [normalize_kimi_k3_image(image) for image in images]
        if len(normalized) == 1:
            return self._image_embedding_microbatch(normalized)
        try:
            patch_budget = self.image_processor.max_padded_patch_count()
        except AttributeError:
            return self._image_embedding_microbatch(normalized)

        # Cap per-forward ViT memory by splitting large multi-image batches
        # into patch-budgeted micro-batches (always admitting >= 1 image).
        patch_size = int(self.image_processor.media_proc_cfg["patch_size"])
        results: List[torch.Tensor] = []
        batch: List[Image.Image] = []
        batch_patches = 0
        for image in normalized:
            resize_cfg = self.image_processor._resize_config(image)
            img_patches = (
                (resize_cfg["new_height"] + resize_cfg["pad_height"]) // patch_size
            ) * ((resize_cfg["new_width"] + resize_cfg["pad_width"]) // patch_size)
            if batch and batch_patches + img_patches > patch_budget:
                results.extend(self._image_embedding_microbatch(batch))
                batch = []
                batch_patches = 0
            batch.append(image)
            batch_patches += img_patches
        if batch:
            results.extend(self._image_embedding_microbatch(batch))
        return results

    _TEXT_EMBEDDING_KEY = "language_model.model.embed_tokens.weight"

    def preload_text_embeddings(self) -> None:
        """Load tokenizer and a compact table of image-prompt token embeddings.

        Avoids holding the full language-model vocabulary matrix (~2.35 GB for K3)
        resident in every ViT worker process and avoids cold-request disk I/O under
        ``mm_lock``.
        """
        if self._word_embedding_weight is not None or (
            self._tokenizer is not None and self._text_embedding_cache is not None
        ):
            return
        if not self._ckpt_path:
            raise ValueError("Kimi-K3 ViT needs ckpt_path for image prompt embeddings")

        from safetensors import safe_open

        key = self._TEXT_EMBEDDING_KEY
        index_path = os.path.join(self._ckpt_path, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as file:
                weight_map = json.load(file)["weight_map"]
            shard_path = os.path.join(self._ckpt_path, weight_map[key])
        else:
            shard_path = os.path.join(self._ckpt_path, "model.safetensors")

        tokenizer = AutoTokenizer.from_pretrained(
            self._ckpt_path, trust_remote_code=True, verbose=False, use_fast=True
        )
        # Collect token IDs that can appear in `<|media_begin|>image WxH<|media_content|><|media_pad|><|media_end|>`.
        seed_ids = set(tokenizer.encode("<|media_pad|>"))
        for dim in (
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            14,
            28,
            56,
            112,
            224,
            448,
            512,
            768,
            1024,
            2048,
        ):
            seed_ids.update(
                tokenizer.encode(self.image_processor.make_image_prompt(dim, dim))
            )
        for digit in "0123456789x ":
            seed_ids.update(tokenizer.encode(digit))

        cache: Dict[int, torch.Tensor] = {}
        with safe_open(shard_path, framework="pt", device="cpu") as file:
            emb_slice = file.get_slice(key)
            shape = emb_slice.get_shape()
            if len(shape) != 2 or shape[1] != self.vision_config.text_hidden_size:
                raise ValueError("Kimi-K3 ViT and text embedding hidden sizes disagree")
            for tid in sorted(seed_ids):
                if 0 <= tid < shape[0]:
                    cache[tid] = emb_slice[tid].clone()

        self._tokenizer = tokenizer
        self._embed_shard_path = shard_path
        self._text_embedding_cache = cache

    def _ensure_text_embeddings(self) -> None:
        if self._word_embedding_weight is not None or (
            self._tokenizer is not None and self._text_embedding_cache is not None
        ):
            return
        self.preload_text_embeddings()

    def _lookup_text_embeddings(
        self, ids: List[int], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self._word_embedding_weight is not None:
            return self._word_embedding_weight[ids].to(device=device, dtype=dtype)
        cache = self._text_embedding_cache
        assert cache is not None
        missing = [tid for tid in ids if tid not in cache]
        if missing:
            from safetensors import safe_open

            assert self._embed_shard_path is not None
            with safe_open(
                self._embed_shard_path, framework="pt", device="cpu"
            ) as file:
                emb_slice = file.get_slice(self._TEXT_EMBEDDING_KEY)
                for tid in set(missing):
                    cache[tid] = emb_slice[tid].clone()
        return torch.stack([cache[tid] for tid in ids], dim=0).to(
            device=device, dtype=dtype
        )

    def _assemble_image(
        self, image: Image.Image, vision_features: torch.Tensor
    ) -> torch.Tensor:
        """Reproduce the original full K3 image prompt in embedding space."""
        self._ensure_text_embeddings()
        image = normalize_kimi_k3_image(image)
        prompt = self.image_processor.make_image_prompt(*image.size)
        token_ids = list(self._tokenizer.encode(prompt))
        pad_ids = list(self._tokenizer.encode("<|media_pad|>"))
        if len(pad_ids) != 1 or token_ids.count(pad_ids[0]) != 1:
            raise ValueError("Kimi-K3 image prompt must contain one media pad token")
        pad_index = token_ids.index(pad_ids[0])

        def text_embedding(ids: List[int]) -> torch.Tensor:
            if not ids:
                return vision_features.new_empty((0, vision_features.shape[1]))
            return self._lookup_text_embeddings(
                ids, vision_features.device, vision_features.dtype
            )

        return torch.cat(
            [
                text_embedding(token_ids[:pad_index]),
                vision_features,
                text_embedding(token_ids[pad_index + 1 :]),
            ],
            dim=0,
        ).contiguous()

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        """Single-image entry used by the multimodal processing engine."""
        with mm_lock:
            self._ensure_text_embeddings()
            normalized = normalize_kimi_k3_image(data)
            vision_features = self.image_embedding([normalized])[0].to(self._data_type)
            features = self._assemble_image(normalized, vision_features)
        return features, None

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, **kwargs):
        """Batched entry: run the vision tower once over the whole batch."""
        del mm_types  # K3 only supports images; type is validated in preprocess.
        with mm_lock:
            self._ensure_text_embeddings()
            normalized = [normalize_kimi_k3_image(image) for image in data_list]
            embeddings = [
                self._assemble_image(image, features.to(self._data_type))
                for image, features in zip(normalized, self.image_embedding(normalized))
            ]
        return [(embedding, None) for embedding in embeddings]
