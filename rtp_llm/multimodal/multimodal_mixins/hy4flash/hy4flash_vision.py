"""Hy4-flash (hy_v4_flash) vision tower and multimodal embedding interface.

Plain-torch eager port of the HunYuan Hy4-flash ViT (transformers PR #50903 @
c2ec850, ``modeling_hy_v4_vl.py``; the flash copy ``modeling_hy_v4_flash.py``
is byte-identical for every class ported here — anchors given per class):

- ``Hy4RMSNorm``                 — modeling_hy_v4_vl.py:744-762
- ``Hy4VisionPatchEmbed``        — modeling_hy_v4_vl.py:765-822 (flash 1086-1143)
- ``Hy4VisionPatchMerger``       — modeling_hy_v4_vl.py:825-869 (flash 939-983)
- ``Hy4VisionAttention``         — modeling_hy_v4_vl.py:872-951; eager math
                                   modeling_hy_v4_flash.py:449-480
                                   (no sinks, no mask, no dropout in the tower)
- ``Hy4VisionMLP``               — modeling_hy_v4_vl.py:954-966
- ``Hy4VisionBlock``             — modeling_hy_v4_vl.py:969-1000
- ``Hy4FlashVisionEmbedding``    — modeling_hy_v4_vl.py:1003-1071 (flash
                                   1277-1370), per-image feature split
                                   modeling_hy_v4_flash.py:1676-1687
                                   (get_image_features) and 3D position ids
                                   modeling_hy_v4_flash.py:1504-1556
                                   (get_vision_position_ids)

Checkpoint naming: this module's state_dict keys are the sub-keys under the
top-level ``vit.*`` prefix of the Hy4-flash checkpoints (441 BF16 tensors),
so the loader maps ``vit.`` + state_dict_key one-to-one:

- ``embeddings.patch_embedding`` / ``embeddings.position_embedding``
- ``layers.N.input_layernorm`` / ``layers.N.post_attention_layernorm``
  (nn.LayerNorm WITH bias; the eps is rms_norm_eps read through the
  attribute_map alias ``layer_norm_eps``,
  configuration_hy_v4_flash.py:41)
- ``layers.N.self_attn.{q,k,v,o}_proj`` (every projection has bias)
- ``layers.N.mlp.dense_h_to_4h`` / ``layers.N.mlp.dense_4h_to_h``
- ``perceive.norm`` (T5-style RMSNorm, NO bias), ``perceive.proj.0``
  (Conv2d k=2 s=2), ``perceive.proj.2`` (Conv2d k=1) — ``perceive.proj.1`` is
  the exact-erf GELU slot and carries no tensor — and
  ``perceive.image_newline``.

Contract highlights transcribed exactly (see the module docstring anchors):

- No cls token: position table row 0 exists but is never read; positions are
  arange(1, 16385) over a 16385 x 1152 table.
- The position-embed interpolation is NEVER an identity: scale_factor
  (size + 0.1) / 128 keeps a ~0.05-pixel sampling offset even at h == w ==
  128; computed in float32 (modeling_hy_v4_vl.py:786-805).
- Patch tokens are PLAIN ROW-MAJOR over the (h, w) patch grid — NOT
  Qwen2-VL's merge-block-major order; the merger reshape(-1, h, w, C)
  assumes it.
- Video frames are independent everywhere: attention is per frame
  (cu_seqlens splits each t*h*w clip into t segments of h*w,
  transformers/vision_utils.py:36-57 with merge_temporal=False), every frame
  reuses the same spatial position embedding (repeat(t, 1)), and the merger
  processes frames on the batch axis.
- No rotary embeddings in the tower (rope_2d_theta / rope_2d_percent in the
  shipped vision_config are not reference fields); spatial structure enters
  only through the learned position table and, LLM-side, the 3D M-RoPE
  position ids returned per image.
- MHA head geometry: 16 heads, head_dim 72 (1152 // 16), scaling 72 ** -0.5,
  num_key_value_groups 1.
- The merger appends ONE image_newline feature per merged row: output width
  is w // 2 + 1 and the per-image token count is t * (h // 2) * (w // 2 + 1)
  (modeling_hy_v4_flash.py:1683-1686).

Dtype discipline: tensors follow the engine compute dtype (BF16 for the
served FP8 checkpoint); the merger RMSNorm weight is kept in float32 and
loaded through the fp32-safe mixin loader (see hy4flash_mixin.py), computing
in float32 and casting the result back to the input dtype.
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.metrics.kmonitor_metric_reporter import GaugeMetrics
from rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_processor import (
    Hy4ProcessorConfig,
    load_video_bytes,
    preprocess_image,
    preprocess_video,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    MultiModalEmbeddingInterface,
)
from rtp_llm.multimodal.multimodal_util import get_bytes_io_from_url
from rtp_llm.multimodal.vit_metrics import (
    record_vit_preprocess_value,
    vit_preprocess_timer,
)
from rtp_llm.ops import MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType

_VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".flv", ".wmv"}
)


def _url_extension(url: str) -> str:
    if url.startswith("data:"):
        header = url[5:].split(",", 1)[0].split(";", 1)[0].strip().lower()
        if "/" in header:
            return "." + header.split("/", 1)[1]
        return ""
    return os.path.splitext(urlparse(url).path)[1].lower()


def _vision_int(config: dict, key: str, default: int) -> int:
    value = config[key] if key in config else None
    return int(value) if value is not None else default


def _vision_float(config: dict, key: str, default: float) -> float:
    value = config[key] if key in config else None
    return float(value) if value is not None else default


def _vision_str(config: dict, key: str, default: str) -> str:
    value = config[key] if key in config else None
    return str(value) if value is not None else default


class Hy4RMSNorm(nn.Module):
    """T5-style RMSNorm without bias (modeling_hy_v4_vl.py:744-762).

    The reference computes the variance in float32 and multiplies by the
    (bf16) weight after casting the normalized value back to the input dtype.
    Here the weight itself is created float32 (the V41 dtype discipline), so
    the multiply happens in float32 and the result is cast once to the input
    dtype — a strictly more precise form of the same math.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class Hy4VisionPatchEmbed(nn.Module):
    """Conv patchifier + interpolated learned position table (765-822).

    Row 0 of the table is the unused cls slot; ``position_edge`` is
    max_image_size // patch_size (128) and the table is
    position_edge**2 + 1 rows (16385 x 1152).
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.embed_dim = _vision_int(config, "hidden_size", 1152)
        self.patch_size = _vision_int(config, "patch_size", 16)
        self.num_channels = _vision_int(config, "num_channels", 3)
        self.interpolate_mode = _vision_str(config, "interpolate_mode", "bilinear")
        max_image_size = _vision_int(config, "max_image_size", 2048)
        self.max_num_patches = (max_image_size // self.patch_size) ** 2
        self.num_positions = self.max_num_patches + 1
        self.position_edge = max_image_size // self.patch_size

        self.patch_embedding = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=True,
        )
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)

    def interpolate_pos_encoding(
        self, embeddings: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        """(786-805). scale_factor (size + 0.1) / edge is load-bearing."""
        positions = torch.arange(1, self.position_edge**2 + 1, device=embeddings.device)
        patch_pos_embed = self.position_embedding(positions).reshape(
            1, self.position_edge, self.position_edge, self.embed_dim
        )
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2).float()
        scale_h = (int(height) + 0.1) / self.position_edge
        scale_w = (int(width) + 0.1) / self.position_edge
        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            scale_factor=(scale_h, scale_w),
            mode=self.interpolate_mode,
            align_corners=False,
        )
        return (
            patch_pos_embed.permute(0, 2, 3, 1)
            .reshape(1, -1, self.embed_dim)
            .to(embeddings.dtype)
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        grid_thw_rows: Optional[Sequence[Sequence[int]]] = None,
    ) -> torch.Tensor:
        """pixel_values (num_patches, C * patch * patch) -> (1, num_patches, D).

        temporal_patch_size is 1 for this model, so the per-token layout
        (C, patch, patch) reshape is exact. Pixel values are cast to the conv
        weight dtype (811-813); every (t, h, w) grid row repeats the same
        interpolated spatial grid t times (817-820).
        """
        num_patches, _ = pixel_values.shape
        pixel_values = pixel_values.reshape(
            1, num_patches, self.num_channels, self.patch_size, self.patch_size
        )
        batch_size, sequence_len, channel, height, width = pixel_values.shape
        target_dtype = self.patch_embedding.weight.dtype
        pixel_values = pixel_values.reshape(
            batch_size * sequence_len, channel, height, width
        )
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))
        embeddings = patch_embeds.flatten(-2).squeeze(-1)
        embeddings = embeddings.reshape(batch_size, sequence_len, -1).squeeze(0)

        rows = (
            grid_thw_rows
            if grid_thw_rows is not None
            else grid_thw.detach().to(device="cpu").tolist()
        )
        position_embeddings_list = []
        for t, h, w in rows:
            position_embeddings_list.append(
                self.interpolate_pos_encoding(embeddings, h, w).squeeze(0).repeat(t, 1)
            )
        position_embeddings = torch.concat(position_embeddings_list, dim=0)
        return (embeddings + position_embeddings).unsqueeze(0)


class Hy4VisionAttention(nn.Module):
    """MHA with per-frame segments from cu_seqlens (872-951).

    Follows modeling_hy_v4_flash.py:449-480 with the tower's fixed config:
    attention_mask None, sinks None, dropout 0.0, is_causal False,
    num_key_value_groups 1 (16 == 16 heads). Uses ``scaled_dot_product_attention``
    (batched directly when all segments share length, e.g. single image or
    video frames, and per-segment otherwise) to avoid O(L^2) eager matrices.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.embed_dim = _vision_int(config, "hidden_size", 1152)
        self.num_heads = _vision_int(config, "num_attention_heads", 16)
        num_key_value_heads = _vision_int(config, "num_key_value_heads", self.num_heads)
        if num_key_value_heads != self.num_heads:
            raise ValueError(
                f"Hy4 vision attention is MHA: num_key_value_heads "
                f"{num_key_value_heads} != num_attention_heads {self.num_heads}"
            )
        self.num_key_value_groups = 1
        # No head_dim config key: 1152 // 16 = 72 (879).
        self.head_dim = self.embed_dim // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            self.embed_dim, self.num_heads * self.head_dim, bias=True
        )
        self.k_proj = nn.Linear(
            self.embed_dim, self.num_heads * self.head_dim, bias=True
        )
        self.v_proj = nn.Linear(
            self.embed_dim, self.num_heads * self.head_dim, bias=True
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.embed_dim, bias=True
        )

    def _eager_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """modeling_hy_v4_flash.py:449-480 minus sinks/mask/dropout/repeat_kv."""
        attn_weights = torch.matmul(query, key.transpose(2, 3)) * self.scaling
        # Subtract max for BF16/FP16 numerical stability (471).
        attn_weights = attn_weights - attn_weights.max(dim=-1, keepdim=True).values
        probs = F.softmax(attn_weights, dim=-1, dtype=attn_weights.dtype)
        probs = probs.to(value.dtype)
        attn_output = torch.matmul(probs, value)
        return attn_output.transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        *,
        lengths: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """hidden_states (1, S, D) -> (1, S, D), split per frame segment."""
        batch_size, seq_len, _ = hidden_states.shape
        if seq_len == 0 or cu_seqlens.numel() < 2:
            return self.o_proj(torch.empty_like(hidden_states))

        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)

        seg_lengths = (
            list(lengths)
            if lengths is not None
            else (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        )
        if (
            batch_size == 1
            and seg_lengths
            and seg_lengths[0] > 0
            and all(length == seg_lengths[0] for length in seg_lengths)
        ):
            num_segments = len(seg_lengths)
            seg_len = seg_lengths[0]
            q_batched = query.view(
                num_segments, seg_len, self.num_heads, self.head_dim
            ).transpose(1, 2)
            k_batched = key.view(
                num_segments, seg_len, self.num_heads, self.head_dim
            ).transpose(1, 2)
            v_batched = value.view(
                num_segments, seg_len, self.num_heads, self.head_dim
            ).transpose(1, 2)
            attn_output = (
                F.scaled_dot_product_attention(
                    q_batched, k_batched, v_batched, scale=self.scaling, is_causal=False
                )
                .transpose(1, 2)
                .reshape(batch_size, seq_len, -1)
            )
            return self.o_proj(attn_output)

        query_states = query.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        attn_outputs = [
            (
                F.scaled_dot_product_attention(
                    q, k, v, scale=self.scaling, is_causal=False
                ).transpose(1, 2)
                if q.size(2) > 0
                else q.transpose(1, 2)
            )
            for q, k, v in zip(
                torch.split(query_states, seg_lengths, dim=2),
                torch.split(key_states, seg_lengths, dim=2),
                torch.split(value_states, seg_lengths, dim=2),
            )
        ]
        attn_output = torch.cat(attn_outputs, dim=1)
        attn_output = attn_output.reshape(batch_size, seq_len, -1).contiguous()
        return self.o_proj(attn_output)


class Hy4VisionMLP(nn.Module):
    """dense_h_to_4h -> exact erf GELU -> dense_4h_to_h (954-966).

    Attribute names are the CHECKPOINT names (mlp.dense_h_to_4h /
    mlp.dense_4h_to_h, the original framework's spelling); the HF reference
    calls the same tensors mlp.fc1 / mlp.fc2, but the loader maps checkpoint
    keys 1:1 onto state_dict keys with no rename hook, so the module must
    carry the checkpoint spelling.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        hidden_act = _vision_str(config, "hidden_act", "gelu")
        if hidden_act != "gelu":
            raise ValueError(
                f"Hy4 vision MLP expects the exact erf GELU, got hidden_act {hidden_act!r}"
            )
        self.dense_h_to_4h = nn.Linear(
            _vision_int(config, "hidden_size", 1152),
            _vision_int(config, "intermediate_size", 4304),
            bias=True,
        )
        self.dense_4h_to_h = nn.Linear(
            _vision_int(config, "intermediate_size", 4304),
            _vision_int(config, "hidden_size", 1152),
            bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(F.gelu(self.dense_h_to_4h(hidden_states)))


class Hy4VisionBlock(nn.Module):
    """Pre-norm block (969-1000): LayerNorm1 -> attn -> +, LayerNorm2 -> MLP -> +.

    The layernorms are nn.LayerNorm WITH bias; the eps is rms_norm_eps read
    through the attribute_map alias layer_norm_eps
    (configuration_hy_v4_flash.py:41, 48). Attribute names are the CHECKPOINT
    names (input_layernorm / post_attention_layernorm); the HF reference
    calls the same tensors layer_norm1 / layer_norm2, but the loader maps
    checkpoint keys 1:1 onto state_dict keys with no rename hook.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        embed_dim = _vision_int(config, "hidden_size", 1152)
        # attribute_map: layer_norm_eps -> rms_norm_eps
        layer_norm_eps = _vision_float(config, "rms_norm_eps", 1e-5)
        self.input_layernorm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.self_attn = Hy4VisionAttention(config)
        self.post_attention_layernorm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.mlp = Hy4VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        *,
        lengths: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cu_seqlens, lengths=lengths)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Hy4VisionPatchMerger(nn.Module):
    """RMSNorm + strided-conv 2x2 merge + 1x1 project + newline column (825-869).

    ``perceive.proj`` is the checkpoint's nn.Sequential: slot 0 Conv2d
    (1152 -> 4608, k2 s2, bias), slot 1 the GELU activation (no tensor), slot
    2 Conv2d (4608 -> 3072, k1, bias). Output projects DIRECTLY to the text
    width (no mlp / after_rms / begin-end separators: comment 838-839).
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.hidden_size = _vision_int(config, "hidden_size", 1152)
        self.spatial_merge_size = _vision_int(config, "spatial_merge_size", 2)
        self.out_hidden_size = _vision_int(config, "out_hidden_size", 3072)
        hidden_act = _vision_str(config, "hidden_act", "gelu")
        if hidden_act != "gelu":
            raise ValueError(
                f"Hy4 vision merger expects the exact erf GELU, got hidden_act {hidden_act!r}"
            )
        self.norm = Hy4RMSNorm(
            self.hidden_size, eps=_vision_float(config, "rms_norm_eps", 1e-5)
        )
        self.proj = nn.Sequential(
            nn.Conv2d(
                self.hidden_size,
                self.hidden_size * self.spatial_merge_size**2,
                kernel_size=self.spatial_merge_size,
                stride=self.spatial_merge_size,
                bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(
                self.hidden_size * self.spatial_merge_size**2,
                self.out_hidden_size,
                kernel_size=1,
                bias=True,
            ),
        )
        self.image_newline = nn.Parameter(torch.empty(self.out_hidden_size))

    def forward(
        self, hidden_states: torch.Tensor, size: Tuple[int, int]
    ) -> torch.Tensor:
        """(1, t*h*w, 1152) -> (1, t*(h/2)*(w/2+1), out_hidden).

        Order (847-869): before_rms -> frames to the batch axis
        (reshape(-1, h, w, C) then permute to (t, C, h, w)) -> assert h > 1
        and w > 1 -> proj -> ONE newline column appended per merged row ->
        frames packed back into one sequence.
        """
        hidden_states = self.norm(hidden_states)
        dtype = hidden_states.dtype
        h, w = size
        hidden_states = hidden_states.reshape(
            -1, h, w, hidden_states.shape[-1]
        ).permute(0, 3, 1, 2)
        if hidden_states.shape[2] <= 1 or hidden_states.shape[3] <= 1:
            raise ValueError(
                f"Spatial height and width must be greater than 1, got {(h, w)}"
            )
        hidden_states = self.proj(hidden_states)
        batch_size, channels, height, width = hidden_states.shape
        hidden_states = torch.cat(
            [
                hidden_states,
                self.image_newline.reshape(1, channels, 1, 1)
                .expand(batch_size, channels, height, 1)
                .to(dtype, non_blocking=True),
            ],
            dim=-1,
        )
        hidden_states = hidden_states.reshape(batch_size, channels, -1).permute(0, 2, 1)
        return hidden_states.reshape(1, -1, channels)


def build_vision_cu_seqlens(grid_thw: torch.Tensor) -> torch.Tensor:
    """transformers/vision_utils.py:36-57 (merge_temporal=False).

    int32 cumulative sequence boundaries with num_segments + 1 entries; each
    VIDEO FRAME is its own segment of h * w tokens
    (repeat_interleave(h * w, t)).
    """
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)


class Hy4FlashVisionEmbedding(nn.Module, MultiModalEmbeddingInterface):
    """ViT tower + patch merger implementing the multimodal embedding contract.

    State-dict keys are the sub-keys under the top-level ``vit.`` checkpoint
    prefix; ``Hy4FlashVitWeights`` in hy4flash_mixin.py maps them 1:1.
    ``embedding`` returns per-grid-row (tokens, out_hidden) features, CPU
    int32 (tokens, 3) M-RoPE position ids (temporal, height + temporal,
    width + temporal per token, modeling_hy_v4_flash.py:1504-1556), and no
    extra input.
    """

    def __init__(
        self,
        vision_config: Optional[dict],
        text_config: Optional[dict] = None,
        processor_config: Optional[Hy4ProcessorConfig] = None,
        *,
        device=None,
    ) -> None:
        super().__init__()
        config = dict(vision_config or {})
        self.vision_config = config
        self.spatial_merge_size = _vision_int(config, "spatial_merge_size", 2)
        self.out_hidden_size = _vision_int(config, "out_hidden_size", 3072)
        self.embeddings = Hy4VisionPatchEmbed(config)
        self.layers = nn.ModuleList(
            [
                Hy4VisionBlock(config)
                for _ in range(_vision_int(config, "num_hidden_layers", 27))
            ]
        )
        self.perceive = Hy4VisionPatchMerger(config)
        self.processor_config = (
            processor_config
            if processor_config is not None
            else Hy4ProcessorConfig.from_model_config(config, text_config or {})
        )
        if device is not None:
            self.to(device=device)

    @property
    def _device(self) -> torch.device:
        return self.embeddings.patch_embedding.weight.device

    @property
    def _data_type(self) -> torch.dtype:
        return self.embeddings.patch_embedding.weight.dtype

    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput],
        vit_config: VitConfig,
        processor_config: Optional[Hy4ProcessorConfig] = None,
        **kwargs,
    ):
        """URL -> (pixel_values (sum(t*h*w), patch_dim) f32, grid_thw (n, 3)).

        One media per work item (the default preprocess_batch_size is 1);
        image and video share the same tower contract, so both return
        2-D pixel_values plus their grid rows.
        """
        assert len(mm_inputs) == 1
        mm_input = mm_inputs[0]
        mm_type = mm_input.mm_type
        config = (
            processor_config if processor_config is not None else Hy4ProcessorConfig()
        )
        mm_preprocess_config = mm_input.mm_preprocess_config
        is_video = (mm_type == MMUrlType.VIDEO) or (
            mm_type == MMUrlType.DEFAULT
            and _url_extension(mm_input.url) in _VIDEO_EXTENSIONS
        )
        if not is_video and mm_type not in (MMUrlType.DEFAULT, MMUrlType.IMAGE):
            raise ValueError(f"unsupported mm url type for hy4flash: {mm_type}")

        if not is_video:
            tags = {"model": "hy4flash", "mm_type": "image"}
            with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_FETCH_RT_US_METRIC, tags):
                data = get_bytes_io_from_url(
                    mm_input.url,
                    vit_config.download_headers,
                    max_file_size_kb=vit_config.mm_image_max_file_size_kb,
                )
            with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC, tags):
                image = Image.open(data)
            with vit_preprocess_timer(
                GaugeMetrics.VIT_IMAGE_PROCESSOR_RT_US_METRIC, tags
            ):
                if mm_preprocess_config is not None:
                    min_pixels = mm_preprocess_config.min_pixels
                    max_pixels = mm_preprocess_config.max_pixels
                    target_height = mm_preprocess_config.height
                    target_width = mm_preprocess_config.width
                else:
                    min_pixels = -1
                    max_pixels = -1
                    target_height = -1
                    target_width = -1
                pixel_values, grid_thw = preprocess_image(
                    image,
                    config,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                    target_height=target_height,
                    target_width=target_width,
                )
            record_vit_preprocess_value(
                GaugeMetrics.VIT_RESIZED_PIXEL_COUNT_METRIC,
                int(grid_thw[0, 1]) * int(grid_thw[0, 2]) * config.patch_size**2,
                tags,
            )
            return pixel_values, grid_thw
        else:
            tags = {"model": "hy4flash", "mm_type": "video"}
            with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_FETCH_RT_US_METRIC, tags):
                data = get_bytes_io_from_url(
                    mm_input.url,
                    vit_config.download_headers,
                    max_file_size_kb=vit_config.mm_video_max_file_size_kb,
                )
            with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC, tags):
                frames = load_video_bytes(data, config, mm_preprocess_config)
            with vit_preprocess_timer(
                GaugeMetrics.VIT_IMAGE_PROCESSOR_RT_US_METRIC, tags
            ):
                pixel_values, grid_thw = preprocess_video(frames, config)
            record_vit_preprocess_value(
                GaugeMetrics.VIT_RESIZED_PIXEL_COUNT_METRIC,
                int(grid_thw[0, 0])
                * int(grid_thw[0, 1])
                * int(grid_thw[0, 2])
                * config.patch_size**2,
                tags,
            )
            return pixel_values, grid_thw

    def get_preprocess_params(self) -> Dict[str, Hy4ProcessorConfig]:
        return {"processor_config": self.processor_config}

    def get_position_ids(self, grid_thw: torch.Tensor) -> List[torch.Tensor]:
        """Per grid row a contiguous CPU int32 (tokens, 3) tensor.

        modeling_hy_v4_flash.py:1504-1556 with start_position 0: per frame a
        block of max(H, W + 1) positions (H = h // merge rows, W + 1 = w //
        merge + 1 newline columns); T ids = frame * block, H/W ids = index +
        the frame's T id; row i of the result is (T_i, H_i, W_i) in merged
        token order. The engine's MROPE assembler offsets these by the
        running text position and continues text at max + 1.
        """
        merge = self.spatial_merge_size
        results: List[torch.Tensor] = []
        for t, h, w in grid_thw.tolist():
            llm_grid_t = t
            llm_grid_h = h // merge
            llm_grid_w = w // merge
            position_temporal = torch.arange(llm_grid_t, dtype=torch.int32) * max(
                llm_grid_h, llm_grid_w + 1
            )
            position_height = torch.arange(llm_grid_h, dtype=torch.int32)
            position_width = torch.arange(llm_grid_w + 1, dtype=torch.int32)
            t_grid, h_grid, w_grid = torch.meshgrid(
                position_temporal, position_height, position_width, indexing="ij"
            )
            vision_position_ids = torch.stack(
                (t_grid, h_grid + t_grid, w_grid + t_grid), dim=0
            ).reshape(3, -1)
            results.append(vision_position_ids.t().contiguous())
        return results

    @torch.inference_mode()
    def forward_vision(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        grid_thw_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """modeling_hy_v4_vl.py:1034-1071: embed -> 27 blocks -> per-image merger.

        Returns the concatenated pooler output
        (1, sum(t * (h/2) * (w/2+1)), out_hidden_size).
        """
        grid_cpu = (
            grid_thw_cpu
            if (grid_thw_cpu is not None and not grid_thw_cpu.is_cuda)
            else grid_thw.detach().to(device="cpu")
        )
        grid_rows = grid_cpu.tolist()
        hidden_states = self.embeddings(
            pixel_values, grid_thw, grid_thw_rows=grid_rows
        )
        cu_seqlens = build_vision_cu_seqlens(grid_cpu)
        lengths = [int(h * w) for t, h, w in grid_rows for _ in range(int(t))]
        for layer in self.layers:
            hidden_states = layer(hidden_states, cu_seqlens, lengths=lengths)

        split_sizes = [int(t * h * w) for t, h, w in grid_rows]
        split_items = torch.split(hidden_states, split_sizes, dim=1)
        processed_items = []
        for grid, item in zip(grid_rows, split_items):
            _, h, w = grid
            processed_items.append(self.perceive(item, size=(h, w)))
        return torch.cat(processed_items, dim=1)

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        """data (pixel_values, grid_thw) -> ([features], [position_ids], []).

        Features follow the get_image_features split (1676-1687): each grid
        row contributes t * (h // merge) * (w // merge + 1) rows of
        out_hidden_size. Position ids are CPU int32 (tokens, 3) per grid row
        so the engine's MROPE style can consume them.
        """
        pixel_values, grid_thw = data
        grid_thw_cpu = grid_thw.to(device="cpu")
        pixel_values = pixel_values.to(self._device)
        features = self.forward_vision(
            pixel_values, grid_thw, grid_thw_cpu=grid_thw_cpu
        )
        merge = self.spatial_merge_size
        split_sizes = (
            grid_thw_cpu[:, 0]
            * (grid_thw_cpu[:, 1] // merge)
            * (grid_thw_cpu[:, 2] // merge + 1)
        ).tolist()
        embeds = [
            chunk.contiguous().to(self._data_type)
            for chunk in torch.split(features.squeeze(0), split_sizes, dim=0)
        ]
        positions = self.get_position_ids(grid_thw_cpu)
        return embeds, positions, []


__all__ = [
    "Hy4FlashVisionEmbedding",
    "Hy4RMSNorm",
    "Hy4VisionAttention",
    "Hy4VisionBlock",
    "Hy4VisionMLP",
    "Hy4VisionPatchEmbed",
    "Hy4VisionPatchMerger",
    "build_vision_cu_seqlens",
]
