"""Exact Inkling-2 Vision Tower (23-layer ViT + 2x2 spatial merger + MLP projector).

Ports ``Inkling2VisionModel`` (all BF16 by default) with checkpoint-native
module names so all 422 tensors under ``model.visual.*`` map 1-to-1 with zero
key renaming:

- ``backbone.embeddings.patch_embedding.weight`` ``[1024, 1200]`` (Linear, no bias)
- ``backbone.embeddings.position_embedding`` ``[1024, 1024]`` (32x32 learned grid)
- ``backbone.embeddings.class_embedding`` ``[1024]``
- ``backbone.embeddings.cls_position_embedding`` ``[1024]``
- ``backbone.ln_pre.{weight, bias}`` ``[1024]`` (LayerNorm, eps=1e-5)
- ``backbone.layers.{0..22}.{ln_1, ln_2, self_attn.{q,k,v,out}_proj, mlp.{c_fc,c_proj}, ls_1.gamma, ls_2.gamma}``
- ``proj_in.weight`` ``[4096, 4096]`` (Linear, bias=False)
- ``proj_out.weight`` ``[text_hidden_size, 4096]`` (4608 Small / 2304 Mini)
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtp_llm.multimodal.multimodal_mixins.inkling2.image_processor import (
    unfold_token_patches_to_native,
)
from rtp_llm.utils.flash_attn_utils import can_use_flash_attn

logger = logging.getLogger(__name__)

_flash_attn_varlen_func = None
try:
    from flash_attn import (
        flash_attn_varlen_func as _flash_attn_varlen_func,  # type: ignore
    )
except Exception:
    _flash_attn_varlen_func = None


@dataclass(frozen=True)
class Inkling2VisionConfig:
    """Configuration for the Inkling-2 vision tower (Small and Mini)."""

    hidden_size: int = 1024
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    mlp_ratio: float = 4.0
    intermediate_size: Optional[int] = None
    num_channels: int = 3
    patch_size: int = 20
    spatial_merge_size: int = 2
    posemb_grid_size: int = 32
    layer_norm_eps: float = 1e-5
    projection_hidden_dim: int = 4096
    projector_bias: bool = False
    text_hidden_size: int = 4608
    rope_theta: float = 10000.0
    layer_scale_init_value: float = 0.1

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_attention_heads <= 0:
            raise ValueError("hidden_size and num_attention_heads must be positive")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        head_dim = self.hidden_size // self.num_attention_heads
        if head_dim % 4 != 0:
            raise ValueError(
                f"Vision head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE"
            )
        if self.intermediate_size is None:
            inter = self.hidden_size * self.mlp_ratio
            if inter != int(inter) or inter <= 0:
                raise ValueError(
                    f"hidden_size * mlp_ratio must be a positive integer, got {inter}"
                )
            object.__setattr__(self, "intermediate_size", int(inter))

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(
        cls,
        vision_config: Optional[Dict[str, Any]] = None,
        text_hidden_size: Optional[int] = None,
    ) -> "Inkling2VisionConfig":
        def _opt(mapping: Dict[str, Any], key: str, default: Any = None) -> Any:
            return mapping[key] if key in mapping else default

        cfg = dict(vision_config or {})
        rope_params = _opt(cfg, "rope_parameters") or {}
        rope_theta = float(
            _opt(rope_params, "rope_theta", _opt(cfg, "rope_theta", 10000.0))
        )
        resolved_text_hidden = _opt(cfg, "text_hidden_size")
        if resolved_text_hidden is None:
            resolved_text_hidden = text_hidden_size
        if resolved_text_hidden is None:
            resolved_text_hidden = 4608

        inter = _opt(cfg, "intermediate_size")
        return cls(
            hidden_size=int(_opt(cfg, "hidden_size", 1024)),
            num_hidden_layers=int(_opt(cfg, "num_hidden_layers", 23)),
            num_attention_heads=int(_opt(cfg, "num_attention_heads", 16)),
            mlp_ratio=float(_opt(cfg, "mlp_ratio", 4.0)),
            intermediate_size=int(inter) if inter is not None else None,
            num_channels=int(_opt(cfg, "num_channels", 3)),
            patch_size=int(_opt(cfg, "native_patch_size", _opt(cfg, "patch_size", 20))),
            spatial_merge_size=int(
                _opt(cfg, "adapter_merge_size", _opt(cfg, "spatial_merge_size", 2))
            ),
            posemb_grid_size=int(_opt(cfg, "posemb_grid_size", 32)),
            layer_norm_eps=float(_opt(cfg, "layer_norm_eps", 1e-5)),
            projection_hidden_dim=int(_opt(cfg, "projection_hidden_dim", 4096)),
            projector_bias=bool(_opt(cfg, "projector_bias", False)),
            text_hidden_size=int(resolved_text_hidden),
            rope_theta=rope_theta,
            layer_scale_init_value=float(_opt(cfg, "layer_scale_init_value", 0.1)),
        )


def rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    """Rotate each interleaved channel pair ``(x1, x2)`` to ``(-x2, x1)``."""
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply pairwise interleaved axial 2D RoPE in float32, returning input dtype."""
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    qf = q.float()
    kf = k.float()
    cos_f = cos.unsqueeze(-2).float()
    sin_f = sin.unsqueeze(-2).float()
    q_embed = (qf * cos_f) + (rotate_pairwise(qf) * sin_f)
    k_embed = (kf * cos_f) + (rotate_pairwise(kf) * sin_f)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class Inkling2VisionRotaryEmbedding(nn.Module):
    """1-indexed axial 2D RoPE (CLS at ``(0, 0)``, patches at ``(row+1, col+1)``).

    Concatenates ``[freq_w, freq_h]`` (width first, height second) and repeats
    each frequency for one interleaved pair. ``inv_freq`` is always float32 and
    non-persistent so it is not included in checkpoint ``state_dict()``.
    """

    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (
            theta
            ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (total_seq, 2) — column 0 = h coords, column 1 = w coords
        inv_freq = self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
        freqs = position_ids[..., None].float() * inv_freq
        cos = freqs.cos()
        sin = freqs.sin()
        # Concatenate width then height frequencies, pairwise interleaved
        cos = torch.cat([cos[:, 1], cos[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
        sin = torch.cat([sin[:, 1], sin[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
        return cos, sin


class Inkling2VisionLayerScale(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        init_value: float = 0.1,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((hidden_size,), init_value, dtype=dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * self.gamma


class Inkling2VisionAttention(nn.Module):
    """Multi-head bidirectional self-attention over variable-length image sequences."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.embed_dim = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)

    def _sdpa_varlen(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        lengths: List[int],
    ) -> torch.Tensor:
        outputs = [
            F.scaled_dot_product_attention(
                qi.transpose(0, 1).unsqueeze(0),
                ki.transpose(0, 1).unsqueeze(0),
                vi.transpose(0, 1).unsqueeze(0),
                scale=self.scaling,
                is_causal=False,
            )
            .squeeze(0)
            .transpose(0, 1)
            for qi, ki, vi in zip(
                q.split(lengths, dim=0),
                k.split(lengths, dim=0),
                v.split(lengths, dim=0),
            )
        ]
        return torch.cat(outputs, dim=0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        lengths: List[int],
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        use_flash_attn: bool = True,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        if (
            use_flash_attn
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        ):
            cu_i32 = (
                cu_seqlens
                if (
                    cu_seqlens.device == hidden_states.device
                    and cu_seqlens.dtype == torch.int32
                )
                else cu_seqlens.to(device=hidden_states.device, dtype=torch.int32)
            )
            device_idx = hidden_states.device.index or 0
            if _flash_attn_varlen_func is not None and can_use_flash_attn(device_idx):
                attn_res = _flash_attn_varlen_func(
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    cu_seqlens_q=cu_i32,
                    cu_seqlens_k=cu_i32,
                    max_seqlen_q=max_seqlen,
                    max_seqlen_k=max_seqlen,
                    softmax_scale=self.scaling,
                    causal=False,
                )
                match attn_res:
                    case tuple():
                        attn_out = attn_res[0]
                    case _:
                        attn_out = attn_res
            else:
                try:
                    aten_flash_fn = torch.ops.aten._flash_attention_forward
                except AttributeError:
                    aten_flash_fn = None
                if aten_flash_fn is not None:
                    # Native PyTorch varlen FlashAttention (supports Hopper + Blackwell SM100/SM103).
                    attn_out = aten_flash_fn(
                        q.contiguous(),
                        k.contiguous(),
                        v.contiguous(),
                        cu_i32,
                        cu_i32,
                        max_seqlen,
                        max_seqlen,
                        0.0,
                        False,
                        False,
                    )[0]
                else:
                    attn_out = self._sdpa_varlen(q, k, v, lengths)
        else:
            attn_out = self._sdpa_varlen(q, k, v, lengths)

        return self.out_proj(attn_out.reshape(seq_len, self.embed_dim).contiguous())


class Inkling2VisionMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.c_fc = nn.Linear(hidden_size, intermediate_size, bias=True, dtype=dtype)
        self.c_proj = nn.Linear(intermediate_size, hidden_size, bias=True, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(hidden_states)))


class Inkling2VisionLayer(nn.Module):
    def __init__(
        self,
        config: Inkling2VisionConfig,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        width = config.hidden_size
        eps = config.layer_norm_eps
        assert config.intermediate_size is not None
        self.ln_1 = nn.LayerNorm(width, eps=eps, dtype=dtype)
        self.self_attn = Inkling2VisionAttention(
            width, config.num_attention_heads, dtype=dtype
        )
        self.ls_1 = Inkling2VisionLayerScale(
            width, init_value=config.layer_scale_init_value, dtype=dtype
        )
        self.ln_2 = nn.LayerNorm(width, eps=eps, dtype=dtype)
        self.mlp = Inkling2VisionMLP(width, config.intermediate_size, dtype=dtype)
        self.ls_2 = Inkling2VisionLayerScale(
            width, init_value=config.layer_scale_init_value, dtype=dtype
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        lengths: List[int],
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        use_flash_attn: bool = True,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.ls_1(
            self.self_attn(
                self.ln_1(hidden_states),
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                lengths=lengths,
                position_embeddings=position_embeddings,
                use_flash_attn=use_flash_attn,
            )
        )
        hidden_states = hidden_states + self.ls_2(self.mlp(self.ln_2(hidden_states)))
        return hidden_states


class Inkling2VisionEmbeddings(nn.Module):
    def __init__(
        self,
        config: Inkling2VisionConfig,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.merge_size = config.spatial_merge_size
        self.grid_size = config.posemb_grid_size
        self.num_channels = config.num_channels
        self.hidden_size = config.hidden_size

        self.patch_embedding = nn.Linear(
            config.num_channels * config.patch_size**2,
            config.hidden_size,
            bias=False,
            dtype=dtype,
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(config.posemb_grid_size**2, config.hidden_size, dtype=dtype)
        )
        self.class_embedding = nn.Parameter(
            torch.zeros(config.hidden_size, dtype=dtype)
        )
        self.cls_position_embedding = nn.Parameter(
            torch.zeros(config.hidden_size, dtype=dtype)
        )

    def _interpolate_position_embedding(
        self,
        rows: int,
        cols: int,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Bilinearly interpolate the 32x32 table to ``(rows*m, cols*m)`` in merge-block order."""
        merge = self.merge_size
        h_patches = rows * merge
        w_patches = cols * merge
        grid = (
            self.position_embedding.float()
            .view(1, self.grid_size, self.grid_size, self.hidden_size)
            .permute(0, 3, 1, 2)
        )
        interp = F.interpolate(
            grid,
            size=(h_patches, w_patches),
            mode="bilinear",
            align_corners=False,
        )
        # Reorder (H_p, W_p, D) -> merge-block-major (rows, cols, mh, mw, D) -> (H_p*W_p, D)
        interp = (
            interp.squeeze(0)
            .permute(1, 2, 0)
            .reshape(rows, merge, cols, merge, self.hidden_size)
            .permute(0, 2, 1, 3, 4)
            .reshape(h_patches * w_patches, self.hidden_size)
        )
        return interp.to(target_dtype)

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_list: List[Tuple[int, int, int]],
        patch_index: torch.Tensor,
    ) -> torch.Tensor:
        weight_dtype = self.patch_embedding.weight.dtype
        patches = unfold_token_patches_to_native(
            pixel_values, self.patch_size, self.merge_size
        )
        patch_embeddings = self.patch_embedding(patches.to(weight_dtype))

        pos_list = [
            self._interpolate_position_embedding(rows, cols, weight_dtype)
            for _, rows, cols in grid_list
        ]
        position_embeddings = torch.cat(pos_list, dim=0)
        patch_embeddings = patch_embeddings + position_embeddings

        cls_embedding = (self.class_embedding + self.cls_position_embedding).to(
            weight_dtype
        )
        total_tokens = patch_embeddings.shape[0] + len(grid_list)
        embeddings = cls_embedding.unsqueeze(0).expand(total_tokens, -1).clone()
        embeddings[patch_index] = patch_embeddings
        return embeddings


class Inkling2VisionBackbone(nn.Module):
    def __init__(
        self,
        config: Inkling2VisionConfig,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.embeddings = Inkling2VisionEmbeddings(config, dtype=dtype)
        self.ln_pre = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, dtype=dtype
        )
        self.layers = nn.ModuleList(
            [
                Inkling2VisionLayer(config, dtype=dtype)
                for _ in range(config.num_hidden_layers)
            ]
        )


class Inkling2VisionModel(nn.Module):
    """Inkling-2 23L Vision Transformer + 2x2 merger + projector."""

    def __init__(
        self,
        config: Union[Inkling2VisionConfig, Dict[str, Any]],
        text_hidden_size: Optional[int] = None,
        *,
        dtype: Optional[torch.dtype] = None,
        use_flash_attn: bool = True,
    ) -> None:
        super().__init__()
        match config:
            case dict():
                config = Inkling2VisionConfig.from_dict(
                    config, text_hidden_size=text_hidden_size
                )
            case Inkling2VisionConfig() if (
                text_hidden_size is not None
                and config.text_hidden_size != text_hidden_size
            ):
                config = replace(config, text_hidden_size=text_hidden_size)

        self.config = config
        self.patch_size = config.patch_size
        self.merge_size = config.spatial_merge_size
        self.text_hidden_size = config.text_hidden_size
        self.use_flash_attn = use_flash_attn

        self.backbone = Inkling2VisionBackbone(config, dtype=dtype)
        self.rotary_emb = Inkling2VisionRotaryEmbedding(
            head_dim=config.head_dim, theta=config.rope_theta
        )
        self.proj_in = nn.Linear(
            config.spatial_merge_size**2 * config.hidden_size,
            config.projection_hidden_dim,
            bias=config.projector_bias,
            dtype=dtype,
        )
        self.proj_out = nn.Linear(
            config.projection_hidden_dim,
            config.text_hidden_size,
            bias=config.projector_bias,
            dtype=dtype,
        )

    def _build_sequence_metadata(
        self,
        grid_list: List[Tuple[int, int, int]],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int], int]:
        """Build ``(patch_index, position_ids, cu_seqlens, lengths, max_seqlen)``."""
        merge = self.merge_size
        lengths: List[int] = []
        pos_parts: List[torch.Tensor] = []
        patch_indices: List[torch.Tensor] = []
        offset = 0

        for t, rows, cols in grid_list:
            if t != 1 or rows <= 0 or cols <= 0:
                raise ValueError(
                    f"Inkling2 vision requires nonempty image grids with t=1, got {(t, rows, cols)}"
                )
            h_p = rows * merge
            w_p = cols * merge
            n_patches = h_p * w_p
            seq_len = n_patches + 1
            lengths.append(seq_len)

            # Patches occupy [offset + 1, offset + seq_len)
            patch_indices.append(
                torch.arange(
                    offset + 1, offset + seq_len, dtype=torch.long, device=device
                )
            )

            # 1-indexed (row, col) coordinates in merge-block-major order, CLS at (0, 0)
            row_ids = torch.arange(1, h_p + 1, dtype=torch.int64, device=device)
            col_ids = torch.arange(1, w_p + 1, dtype=torch.int64, device=device)
            grid_h, grid_w = torch.meshgrid(row_ids, col_ids, indexing="ij")
            patch_pos = (
                torch.stack((grid_h, grid_w), dim=-1)
                .reshape(rows, merge, cols, merge, 2)
                .permute(0, 2, 1, 3, 4)
                .reshape(n_patches, 2)
            )
            cls_pos = torch.zeros((1, 2), dtype=torch.int64, device=device)
            pos_parts.append(cls_pos)
            pos_parts.append(patch_pos)
            offset += seq_len

        patch_index = torch.cat(patch_indices, dim=0)
        position_ids = torch.cat(pos_parts, dim=0)
        cu_seqlens = torch.tensor(
            [0, *lengths], dtype=torch.int32, device=device
        ).cumsum(0, dtype=torch.int32)
        max_seqlen = max(lengths)
        return patch_index, position_ids, cu_seqlens, lengths, max_seqlen

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        *,
        use_flash_attn: Optional[bool] = None,
    ) -> torch.Tensor:
        """Encode tiled image patches into LLM-space embeddings.

        Args:
            pixel_values: ``(N_tok, 40, 40, 3)`` normalized patches in ``[-1, 1]``.
            image_grid_thw: ``(num_images, 3)`` integer tensor ``[1, rows, cols]``.
            use_flash_attn: Optional per-call override (defaults to ``self.use_flash_attn``).

        Returns:
            ``(N_tok, text_hidden_size)`` projected visual embeddings.
        """
        if image_grid_thw.ndim != 2 or image_grid_thw.shape[1] != 3:
            raise ValueError(
                f"Expected image_grid_thw of shape (num_images, 3), got {tuple(image_grid_thw.shape)}"
            )
        grid_list = [
            (int(t), int(h), int(w)) for t, h, w in image_grid_thw.cpu().tolist()
        ]
        if not grid_list:
            return self.proj_out.weight.new_empty((0, self.text_hidden_size))

        expected_tokens = sum(h * w for _, h, w in grid_list)
        if pixel_values.shape[0] != expected_tokens:
            raise ValueError(
                f"pixel_values token count ({pixel_values.shape[0]}) does not match "
                f"image_grid_thw sum ({expected_tokens})"
            )

        device = self.proj_out.weight.device
        pixel_values = pixel_values.to(device=device)
        patch_index, position_ids, cu_seqlens, lengths, max_seqlen = (
            self._build_sequence_metadata(grid_list, device)
        )

        hidden_states = self.backbone.embeddings(pixel_values, grid_list, patch_index)
        hidden_states = self.backbone.ln_pre(hidden_states)
        position_embeddings = self.rotary_emb(position_ids)

        flash = self.use_flash_attn if use_flash_attn is None else use_flash_attn
        for layer in self.backbone.layers:
            hidden_states = layer(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                lengths=lengths,
                position_embeddings=position_embeddings,
                use_flash_attn=flash,
            )

        # Drop CLS tokens; patches are already in merge-block-major (r, c, mh, mw) order.
        patch_states = hidden_states[patch_index]
        merged = patch_states.reshape(
            expected_tokens, self.merge_size**2 * hidden_states.shape[-1]
        )
        return self.proj_out(F.gelu(self.proj_in(merged)))


def _resolve_safetensor_shards(ckpt_path: str, prefix: str) -> List[str]:
    if os.path.isfile(ckpt_path):
        return [ckpt_path]
    index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as reader:
            raw_index = json.load(reader)
        weight_map = raw_index["weight_map"] if "weight_map" in raw_index else {}
        shard_names = sorted(
            {fn for key, fn in weight_map.items() if key.startswith(prefix)}
        )
        return [os.path.join(ckpt_path, fn) for fn in shard_names]
    return [
        os.path.join(ckpt_path, fn)
        for fn in sorted(os.listdir(ckpt_path))
        if fn.endswith(".safetensors")
    ]


def load_inkling2_vision_weights_from_dir(
    model: Inkling2VisionModel,
    ckpt_path: str,
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: Optional[torch.dtype] = torch.bfloat16,
    prefix: str = "model.visual.",
) -> int:
    """Load real ``model.visual.*`` weights from a checkpoint directory or single safetensors file."""
    from safetensors import safe_open

    shard_paths = _resolve_safetensor_shards(ckpt_path, prefix)
    expected = model.state_dict()
    loaded_state: Dict[str, torch.Tensor] = {}
    for shard_path in shard_paths:
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                if not key.startswith(prefix):
                    continue
                sub_key = key[len(prefix) :]
                if sub_key not in expected:
                    continue
                tensor = sf.get_tensor(key)
                target_dtype = dtype if dtype is not None else expected[sub_key].dtype
                loaded_state[sub_key] = (
                    tensor.reshape(expected[sub_key].shape)
                    .to(device=device, dtype=target_dtype)
                    .contiguous()
                )

    missing = sorted(set(expected.keys()) - set(loaded_state.keys()))
    if missing:
        raise KeyError(
            f"Missing {len(missing)} Inkling2 vision weights from {ckpt_path!r}: "
            f"{missing[:5]}"
        )
    model.load_state_dict(loaded_state, strict=True, assign=True)
    model.eval().requires_grad_(False)
    return len(loaded_state)


__all__ = [
    "Inkling2VisionAttention",
    "Inkling2VisionBackbone",
    "Inkling2VisionConfig",
    "Inkling2VisionEmbeddings",
    "Inkling2VisionLayer",
    "Inkling2VisionLayerScale",
    "Inkling2VisionMLP",
    "Inkling2VisionModel",
    "Inkling2VisionRotaryEmbedding",
    "apply_rotary_pos_emb_vision",
    "load_inkling2_vision_weights_from_dir",
    "rotate_pairwise",
]
