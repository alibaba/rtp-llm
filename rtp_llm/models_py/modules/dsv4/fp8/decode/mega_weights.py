"""Immutable TP1 DSV4 CSA & HCA megakernel weight layouts (Pro & Flash geometries)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import torch

HC, HC_MIX, HC_SINKHORN_ITERS = 4, 24, 20
HEAD_DIM, ROPE_DIM, O_LORA_RANK = 512, 64, 1024
INDEX_HEADS, INDEX_HEAD_DIM, COMPRESS_RATIO = 64, 128, 4
HCA_COMPRESS_RATIO = HCA_APE_ROWS = 128
HCA_STATE_WIDTH = HEAD_DIM
MAX_BATCH, MQA_SPLIT_KV = 256, 256


@dataclass(frozen=True)
class CSAGeometry:
    """Width-class parameters differentiating DeepSeek-V4 Pro and Flash."""

    dim: int
    q_lora_rank: int
    main_heads: int
    o_groups: int
    index_topk: int

    @property
    def n_main(self) -> int:
        return self.main_heads * HEAD_DIM

    @property
    def n_index(self) -> int:
        return INDEX_HEADS * INDEX_HEAD_DIM

    @property
    def n_merged(self) -> int:
        return self.n_main + self.n_index

    @property
    def front_fp8_rows(self) -> int:
        return self.q_lora_rank + HEAD_DIM

    @property
    def front_bf16_rows(self) -> int:
        return 2624

    @property
    def front_out_dim(self) -> int:
        return self.front_fp8_rows + self.front_bf16_rows

    @property
    def sf_k(self) -> int:
        return self.dim // 128

    @property
    def sf_q(self) -> int:
        return self.q_lora_rank // 128


PRO_GEOMETRY = CSAGeometry(7168, 1536, 128, 16, 1024)
FLASH_GEOMETRY = CSAGeometry(4096, 1024, 64, 8, 512)
GEOMETRY_BY_DIM = {g.dim: g for g in (PRO_GEOMETRY, FLASH_GEOMETRY)}
DIM, Q_LORA_RANK = PRO_GEOMETRY.dim, PRO_GEOMETRY.q_lora_rank
MAIN_HEADS, O_GROUPS = PRO_GEOMETRY.main_heads, PRO_GEOMETRY.o_groups


def _req(
    name: str, t: torch.Tensor, shape: Tuple[int, ...], dtypes: Tuple[torch.dtype, ...]
) -> None:
    if tuple(int(v) for v in t.shape) != shape:
        raise ValueError(f"{name} shape {tuple(t.shape)} != {shape}")
    if t.dtype not in dtypes:
        raise TypeError(f"{name} dtype {t.dtype} not in {dtypes}")


def _norm_scale(name: str, t: torch.Tensor, ws: Tuple[int, int]) -> torch.Tensor:
    n, k = ws
    if t.dtype in (torch.float8_e8m0fnu, torch.uint8):
        _req(name, t, (n // 128, k // 128), (t.dtype,))
        return t.contiguous().view(torch.float8_e8m0fnu)
    if t.dtype == torch.int32:
        _req(name, t, (n, k // 512), (torch.int32,))
        u8 = t.contiguous().view(torch.uint8)
        return u8.reshape(n, k // 128)[::128].contiguous().view(torch.float8_e8m0fnu)
    raise TypeError(f"{name} bad scale dtype {t.dtype}")


def _fp8_pair(
    get, name: str, wt: str, st: str, shape: Tuple[int, int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    w = get(wt)
    _req(name, w, shape, (torch.float8_e4m3fn,))
    return w, _norm_scale(f"{name}_sf", get(st), tuple(w.shape))


def _cat_rows(
    name: str, ts: Tuple[torch.Tensor, ...], shape: Tuple[int, int]
) -> torch.Tensor:
    out = torch.cat(ts, dim=0).contiguous()
    _req(name, out, shape, (out.dtype,))
    return out


def _extract_shared(lw: Dict[str, torch.Tensor], g: CSAGeometry) -> tuple:
    from rtp_llm.utils.model_weight import W

    def get(tag: str) -> torch.Tensor:
        if tag not in lw:
            raise KeyError(f"missing DSV4 mega weight {tag!r}")
        return lw[tag]

    def fp32(tag: str, shape: Tuple[int, ...], flat: bool = False) -> torch.Tensor:
        t = get(tag).float()
        t = t.reshape(-1).contiguous() if flat else t.contiguous()
        _req(tag, t, shape, (torch.float32,))
        return t

    wq_a, wq_as = _fp8_pair(
        get, "wq_a", W.v4_attn_wq_a_w, W.v4_attn_wq_a_s, (g.q_lora_rank, g.dim)
    )
    wkv, wkvs = _fp8_pair(
        get, "wkv", W.v4_attn_wkv_w, W.v4_attn_wkv_s, (HEAD_DIM, g.dim)
    )
    an = get(W.v4_attn_norm).contiguous()
    _req(W.v4_attn_norm, an, (g.dim,), (torch.bfloat16,))
    ff = _cat_rows("front_fp8", (wq_a, wkv), (g.front_fp8_rows, g.dim))
    fs = _cat_rows("front_sf", (wq_as, wkvs), (g.front_fp8_rows // 128, g.sf_k))
    qn, wn = fp32(W.v4_attn_q_norm, (g.q_lora_rank,)), fp32(
        W.v4_attn_kv_norm, (HEAD_DIM,)
    )
    mcn, hf = fp32(W.v4_compressor_norm, (HEAD_DIM,)), fp32(
        W.v4_hc_attn_fn, (HC_MIX, HC * g.dim)
    )
    hb, hs = fp32(W.v4_hc_attn_base, (HC_MIX,)), fp32(
        W.v4_hc_attn_scale, (3,), flat=True
    )
    return get, fp32, ff, fs, qn, wn, mcn, hf, hb, hs, an


@dataclass(frozen=True)
class MegaCSAWeights:
    """Fused CSA extension layouts built once from checkpoint tensors."""

    front_fp8: torch.Tensor
    front_sf: torch.Tensor
    front_bf16: torch.Tensor
    wq_b_fp8: torch.Tensor
    wq_b_sf: torch.Tensor
    q_norm: torch.Tensor
    window_norm: torch.Tensor
    indexer_norm: torch.Tensor
    main_compressor_norm: torch.Tensor
    main_ape: torch.Tensor
    indexer_ape: torch.Tensor
    hc_fn: torch.Tensor
    hc_base: torch.Tensor
    hc_scale: torch.Tensor
    attn_norm: torch.Tensor
    geometry: CSAGeometry = field(default=PRO_GEOMETRY)

    @classmethod
    def from_layer_weights(
        cls,
        layer_weights: Dict[str, torch.Tensor],
        geometry: CSAGeometry = PRO_GEOMETRY,
    ) -> "MegaCSAWeights":
        from rtp_llm.utils.model_weight import W

        g = geometry
        get, fp32, ff, fs, qn, wn, mcn, hf, hb, hs, an = _extract_shared(
            layer_weights, g
        )
        mwq, mwqs = _fp8_pair(
            get,
            "main_wq_b",
            W.v4_attn_wq_b_w,
            W.v4_attn_wq_b_s,
            (g.n_main, g.q_lora_rank),
        )
        iwq, iwqs = _fp8_pair(
            get,
            "index_wq_b",
            W.v4_indexer_wq_b_w,
            W.v4_indexer_wq_b_s,
            (g.n_index, g.q_lora_rank),
        )
        bf = []
        for tag, r in (
            (W.v4_compressor_wkv, 1024),
            (W.v4_compressor_wgate, 1024),
            (W.v4_indexer_compressor_wkv, 256),
            (W.v4_indexer_compressor_wgate, 256),
            (W.v4_indexer_weights_proj_w, INDEX_HEADS),
        ):
            t = get(tag)
            _req(tag, t, (r, g.dim), (torch.bfloat16,))
            bf.append(t)
        bf[-1] = (bf[-1] * (INDEX_HEAD_DIM**-0.5 * INDEX_HEADS**-0.5)).contiguous()
        fb = _cat_rows("front_bf16", tuple(bf), (g.front_bf16_rows, g.dim))
        wb = _cat_rows("wq_b_fp8", (iwq, mwq), (g.n_merged, g.q_lora_rank))
        wbs = _cat_rows("wq_b_sf", (iwqs, mwqs), (g.n_merged // 128, g.sf_q))
        inorm = fp32(W.v4_indexer_compressor_norm, (INDEX_HEAD_DIM,))
        mape = fp32(W.v4_compressor_ape, (COMPRESS_RATIO, 1024))
        iape = fp32(W.v4_indexer_compressor_ape, (COMPRESS_RATIO, 256))
        return cls(
            ff, fs, fb, wb, wbs, qn, wn, inorm, mcn, mape, iape, hf, hb, hs, an, g
        )


@dataclass(frozen=True)
class MegaHCAWeights:
    """Fused HCA extension layouts built once from checkpoint tensors."""

    front_fp8: torch.Tensor
    front_sf: torch.Tensor
    front_bf16: torch.Tensor
    wq_b_fp8: torch.Tensor
    wq_b_sf: torch.Tensor
    q_norm: torch.Tensor
    window_norm: torch.Tensor
    compressor_norm: torch.Tensor
    compressor_ape: torch.Tensor
    hc_fn: torch.Tensor
    hc_base: torch.Tensor
    hc_scale: torch.Tensor
    attn_norm: torch.Tensor
    geometry: CSAGeometry = field(default=PRO_GEOMETRY)

    @classmethod
    def from_layer_weights(
        cls,
        layer_weights: Dict[str, torch.Tensor],
        geometry: CSAGeometry = PRO_GEOMETRY,
    ) -> "MegaHCAWeights":
        from rtp_llm.utils.model_weight import W

        g = geometry
        get, fp32, ff, fs, qn, wn, mcn, hf, hb, hs, an = _extract_shared(
            layer_weights, g
        )
        wqb, wqbs = _fp8_pair(
            get, "wq_b", W.v4_attn_wq_b_w, W.v4_attn_wq_b_s, (g.n_main, g.q_lora_rank)
        )
        cw, cg = get(W.v4_compressor_wkv), get(W.v4_compressor_wgate)
        _req("hca_compressor_wkv", cw, (HCA_STATE_WIDTH, g.dim), (torch.bfloat16,))
        _req("hca_compressor_wgate", cg, (HCA_STATE_WIDTH, g.dim), (torch.bfloat16,))
        fb = _cat_rows("front_bf16", (cw, cg), (2 * HCA_STATE_WIDTH, g.dim))
        ape = fp32(W.v4_compressor_ape, (HCA_APE_ROWS, HCA_STATE_WIDTH))
        return cls(
            ff,
            fs,
            fb,
            wqb.contiguous(),
            wqbs.contiguous(),
            qn,
            wn,
            mcn,
            ape,
            hf,
            hb,
            hs,
            an,
            g,
        )


__all__ = (
    "COMPRESS_RATIO CSAGeometry DIM FLASH_GEOMETRY GEOMETRY_BY_DIM "
    "HC HCA_APE_ROWS HCA_COMPRESS_RATIO HCA_STATE_WIDTH HC_MIX HC_SINKHORN_ITERS "
    "HEAD_DIM INDEX_HEADS INDEX_HEAD_DIM MAIN_HEADS MAX_BATCH MQA_SPLIT_KV "
    "MegaCSAWeights MegaHCAWeights O_GROUPS O_LORA_RANK PRO_GEOMETRY Q_LORA_RANK "
    "ROPE_DIM"
).split()
