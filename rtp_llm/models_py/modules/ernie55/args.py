"""ERNIE-5.5 module arguments.

Materialized from ``ModelConfig.attn_config`` (H-layer geometry) plus the
``ModelConfig.ernie55_config`` dict (D-layer geometry, MoE, mHC, MTP and
activation extras) filled by ``rtp_llm.models.ernie55.desc.Ernie55._from_hf``.

Reference: Megatron-Bridge modeling_ernie55 (configuration_ernie55.py,
ernie55_bridge.py).
"""

import dataclasses
import functools
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    import torch


@dataclasses.dataclass
class Ernie55Args:
    # geometry
    vocab_size: int = 201216
    dim: int = 4096
    n_layers: int = 43
    n_mtp_layers: int = 0

    # H-layer attention (compress ratio 128)
    h_heads: int = 64
    h_head_dim: int = 512
    h_q_lora_rank: int = 1024
    h_rope_head_dim: int = 64
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratio: int = 128

    # D-layer attention (ratio -2, latent MQA + DSA)
    d_heads: int = 64
    d_q_lora_rank: int = 1024
    d_kv_lora_rank: int = 512
    d_qk_nope_head_dim: int = 192
    d_qk_rope_head_dim: int = 64
    d_v_head_dim: int = 256
    # indexer
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 2048

    # rope
    rope_theta: float = 8.0e6
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    original_seq_len: int = 65536
    max_position_embeddings: int = 1048576

    # moe
    moe_inter_dim: int = 2048
    moe_latent_size: int = 2048
    n_routed_experts: int = 512
    n_activated_experts: int = 10
    n_shared_experts: int = 1
    route_scale: float = 3.0
    norm_topk_prob: bool = True
    moe_norm_eps: float = 1e-20

    # dense mlp (layer 0)
    inter_dim: int = 14336
    first_k_dense: int = 1

    # activation (SiTU-GLU)
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: Optional[float] = 25.0

    # mhc
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    # attention extras
    vha_rank: int = 16
    sigmoid_gate_fp32: bool = False

    # general
    norm_eps: float = 1e-6

    # ERNIE-5.5-Preview extras (MXFP4/NVFP4 experts, FlashIndexer, DSpARK, NVFP4 KV)
    expert_weight_dtype: str = ""
    kv_cache_quant_method: str = ""
    has_compressor: bool = True
    has_flashindexer: bool = False
    flashindexer_topk_heads: int = 8
    use_plain_rope: bool = False
    dspark_enable_confidence_head: bool = False

    # runtime
    max_seq_len: int = 4096
    is_mtp: bool = False

    # per-layer attention schedule (128 = H, -2 = D), decoder layers only
    compress_ratios: List[int] = dataclasses.field(default_factory=list)

    # parallelism configuration (populated by the model_desc)
    tp_size: int = 1
    tp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    cp_size: int = 1
    cp_rank: int = 0
    cp_kv_cache_sharded: bool = False

    def is_h_layer(self, layer_id: int) -> bool:
        if layer_id < 0 or layer_id >= len(self.compress_ratios):
            return True
        return self.compress_ratios[layer_id] == 128

    @property
    def is_nvfp4_experts(self) -> bool:
        return str(self.expert_weight_dtype or "").lower() in (
            "nvfp4",
            "fp4",
            "modelopt_fp4",
            "modelopt_nvfp4",
        )

    @property
    def is_nvfp4_kv(self) -> bool:
        return str(self.kv_cache_quant_method or "").lower() == "nvfp4"

    @classmethod
    def from_model_config(cls, model_config) -> "Ernie55Args":
        attn = model_config.attn_config
        ernie = dict(model_config.ernie55_config or {})

        def _ernie(key: str, default=None):
            return ernie[key] if key in ernie else default

        q_cfg = model_config.quant_config
        q_str = str(model_config.quantization or "").strip().upper()
        is_modelopt_fp4 = (
            q_cfg is not None and q_cfg.get_method() == "modelopt_fp4"
        ) or q_str in ("MODELOPT_FP4", "MODELOPT_NVFP4")
        expert_weight_dtype = str(
            _ernie("expert_weight_dtype") or model_config.expert_weight_dtype or ""
        )
        if not expert_weight_dtype and is_modelopt_fp4:
            expert_weight_dtype = "nvfp4"
        kv_quant = str(_ernie("kv_cache_quant_method") or "")
        if not kv_quant and (
            is_modelopt_fp4 or expert_weight_dtype.lower() in ("nvfp4", "fp4")
        ):
            q_kv = q_cfg.kv_cache_quant_method if q_cfg is not None else None
            kv_quant = (
                str(q_kv).lower()
                if q_kv is not None
                else ("fp8" if str(attn.kv_cache_dtype).endswith("FP8") else "nvfp4")
            )
        return cls(
            vocab_size=int(model_config.vocab_size),
            dim=int(model_config.hidden_size),
            n_layers=int(model_config.num_layers),
            n_mtp_layers=int(_ernie("num_nextn_predict_layers", 0) or 0),
            h_heads=int(attn.head_num),
            h_head_dim=int(attn.size_per_head),
            h_q_lora_rank=int(attn.q_lora_rank),
            h_rope_head_dim=int(attn.rope_head_dim),
            o_groups=int(attn.o_groups),
            o_lora_rank=int(attn.o_lora_rank),
            window_size=int(attn.sliding_window),
            compress_ratio=128,
            d_heads=int(_ernie("hybrid_mla_num_attention_heads", attn.head_num)),
            d_q_lora_rank=int(_ernie("hybrid_mla_q_lora_rank", attn.q_lora_rank)),
            d_kv_lora_rank=int(
                _ernie("hybrid_mla_kv_lora_rank", attn.kv_lora_rank or 512)
            ),
            d_qk_nope_head_dim=int(_ernie("hybrid_mla_qk_nope_head_dim", 192)),
            d_qk_rope_head_dim=int(_ernie("hybrid_mla_qk_rope_head_dim", 64)),
            d_v_head_dim=int(_ernie("hybrid_mla_v_head_dim", 256)),
            index_n_heads=int(attn.indexer_head_num),
            index_head_dim=int(attn.indexer_head_dim),
            index_topk=int(attn.indexer_topk),
            rope_theta=float(attn.rope_config.base),
            compress_rope_theta=float(attn.compress_rope_theta),
            rope_factor=float(attn.rope_config.scale or 1.0),
            beta_fast=int(attn.rope_config.factor2 or 32),
            beta_slow=int(attn.rope_config.factor1 or 1),
            original_seq_len=int(attn.rope_config.max_pos or 65536),
            max_position_embeddings=int(model_config.max_seq_len),
            moe_inter_dim=int(model_config.moe_inter_size),
            moe_latent_size=int(_ernie("moe_latent_size", 0) or 0),
            n_routed_experts=int(model_config.expert_num),
            n_activated_experts=int(model_config.moe_k),
            n_shared_experts=int(model_config.n_shared_experts),
            route_scale=float(model_config.routed_scaling_factor),
            norm_topk_prob=bool(model_config.has_moe_norm),
            inter_dim=int(_ernie("intermediate_size", 14336)),
            first_k_dense=int(_ernie("first_k_dense_replace", 1) or 0),
            activation_situ_beta=float(_ernie("activation_situ_beta", 4.0)),
            activation_situ_linear_beta=_ernie("activation_situ_linear_beta", None),
            hc_mult=int(model_config.hc_mult),
            hc_sinkhorn_iters=int(model_config.hc_sinkhorn_iters),
            hc_eps=float(model_config.hc_eps),
            vha_rank=int(_ernie("vha_rank", 16)),
            sigmoid_gate_fp32=bool(_ernie("sigmoid_gate_fusion", False)),
            norm_eps=float(model_config.layernorm_eps),
            expert_weight_dtype=expert_weight_dtype,
            kv_cache_quant_method=kv_quant,
            has_compressor=bool(_ernie("has_compressor", True)),
            has_flashindexer=bool(_ernie("has_flashindexer", False)),
            flashindexer_topk_heads=int(_ernie("flashindexer_topk_heads", 8) or 8),
            use_plain_rope=bool(_ernie("use_plain_rope", False)),
            dspark_enable_confidence_head=bool(
                _ernie("dspark_enable_confidence_head", False)
            ),
            max_seq_len=int(model_config.max_seq_len),
            is_mtp=bool(model_config.is_mtp),
            compress_ratios=[int(r) for r in (attn.layer_compress_ratios or [])],
        )


def rope_table_len(max_pos: int) -> int:
    """Power-of-two (>= 256) RoPE table length so shared cache stays bounded."""
    n = 256
    while n < max_pos:
        n *= 2
    return n


@functools.cache
def is_sm103_idx(device_index: int) -> bool:
    import torch

    return tuple(torch.cuda.get_device_capability(device_index)) == (10, 3)


def is_sm103_device(device: "torch.device") -> bool:
    if device.type != "cuda":
        return False
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    return is_sm103_idx(int(idx))
