"""Hy4-flash module arguments (parsed from ModelConfig + hy4_config dict).

E1 (``rtp_llm/models/hy4flash/desc.py``) stashes the full text_config dict
on ``model_config.hy4_config``; this module turns it (plus the ModelConfig
fields) into the typed argument object the hy4flash python modules consume.

Reference: transformers PR #50903 @ c2ec850
``src/transformers/models/hy_v4_flash/modular_hy_v4_flash.py`` (config
class + attention/indexer/MoE/engram/hc constants).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rtp_llm.utils.model_weight import W


def _layer_type(layer_types: List[str], layer_idx: int) -> str:
    name = str(layer_types[layer_idx])
    if name in ("indexed_attention", "deepseek_sparse_attention", "full"):
        return "indexed_attention"
    if name in ("sliding_attention", "sliding"):
        return "sliding_attention"
    raise ValueError(f"hy_v4_flash: unknown layer_types[{layer_idx}] = {name!r}")


def _resolve_fp8_kv_cache(model_config) -> bool:
    try:
        from rtp_llm.models.hy4flash.kv_cache import resolve_hy4_kv_cache_mode

        return resolve_hy4_kv_cache_mode(model_config) == "fp8"
    except Exception:
        try:
            from rtp_llm.ops import KvCacheDataType

            return model_config.attn_config.kv_cache_dtype == KvCacheDataType.FP8
        except AttributeError:
            return False


def _resolve_nvfp4_kv_cache(model_config) -> bool:
    try:
        from rtp_llm.models.hy4flash.kv_cache import resolve_hy4_kv_cache_mode

        return resolve_hy4_kv_cache_mode(model_config) == "nvfp4"
    except Exception:
        return False


@dataclass
class Hy4Args:
    # geometry
    dim: int = 3072
    n_layers: int = 42
    vocab_size: int = 120832
    norm_eps: float = 1e-5
    # attention (indexed-layer shape primary; sliding shape separate)
    heads: int = 32
    swa_heads: int = 64
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    qk_nope: int = 192
    qk_rope: int = 64
    v_head: int = 256
    sliding_window: int = 512
    # rope (interleaved mrope, dual theta)
    mrope_section: List[int] = field(default_factory=lambda: [12, 10, 10])
    rope_theta_indexed: float = 1e7
    rope_theta_sliding: float = 1e4
    # indexer (compressed Lightning indexer on Hy4-flash; token-level DSA on Hy4)
    use_compressed_indexer: bool = True
    indexer_heads: int = 16
    indexer_head_dim: int = 128
    indexer_group_topk: int = 512
    indexer_compress_ratio: int = 4
    index_topk: int = 2048
    # sandwich norms (post_proj_norm, post_fc2_norm, combine_output_norm)
    sandwich_norm: bool = True
    # l-MoE (routed_expert_hidden == 0 means full-width non-latent MoE)
    n_routed_experts: int = 512
    n_activated_experts: int = 16
    n_shared_experts: int = 1
    moe_inter_dim: int = 1536
    routed_expert_hidden: int = 1536
    route_scale: float = 3.998
    swiglu_limit: float = 10.0
    dense_inter_dim: int = 13824
    # Token budget below which the fused executor takes the masked path
    # (engine MoeConfig default 256; the model_desc overrides this from the
    # real MoeConfig when the engine provides one).
    masked_max_token_num: int = 256
    # Executor / model-desc runtime knobs (explicitly typed on Hy4Args so
    # blocks, MoE, and paged bridge read them statically).
    fused_moe_executor: bool = True
    fused_moe_cuda_graph: bool = False
    anchor_shard_elems: int = 0
    # iHC streams
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_magnitude: float = 2.0
    # engram
    engram_layer_ids: List[int] = field(default_factory=list)  # 0-based
    engram_max_ngram: int = 3
    engram_n_head_per_ngram: int = 8
    engram_n_embed_per_ngram: int = 768
    engram_head_vocab_sizes: Dict[int, List[List[int]]] = field(default_factory=dict)
    engram_pad_id: int = 120002
    engram_lookup_table_size: int = 120818
    engram_fp8_embedding: bool = True
    engram_seed: int = 0
    engram_prefetch_lookahead: int = 6
    engram_prefetch_max_ctas: Optional[int] = 8
    fp8_kv_cache: bool = False
    nvfp4_kv_cache: bool = False
    # DFLY Target->Draft top-k snapshot sharing producer layers (sorted unique)
    dfly_target_index_layers: Tuple[int, ...] = ()
    dfly_target_index_topk: int = 2048
    # per-layer schedules (0-based)
    layer_types: List[str] = field(default_factory=list)
    indexer_types: List[str] = field(default_factory=list)
    mlp_layer_types: List[str] = field(default_factory=list)
    # image / video token ids (multimodal injection contract)
    image_token_id: int = 120120
    video_token_id: int = 120124
    # module-TP/EP/CP/DP: populated from ParallelismConfig in
    # model_desc/hy4flash/model.py. Defaults keep every standalone/test
    # consumer single-rank.
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    cp_enabled: bool = False
    cp_size: int = 1
    cp_rank: int = 0

    # ------------------------------------------------------------------
    # derived helpers
    # ------------------------------------------------------------------
    @property
    def is_dfly_args(self) -> bool:
        return False

    def is_indexed(self, layer_id: int) -> bool:
        return self.layer_types[layer_id] == "indexed_attention"

    def has_own_indexer(self, layer_id: int) -> bool:
        if not self.is_indexed(layer_id):
            return False
        if not self.indexer_types or layer_id >= len(self.indexer_types):
            return True
        return str(self.indexer_types[layer_id]) == "full"

    def is_shared_indexer(self, layer_id: int) -> bool:
        return self.is_indexed(layer_id) and not self.has_own_indexer(layer_id)

    def heads_for(self, layer_id: int) -> int:
        """LOCAL head count for this rank (attention heads split across TP).

        The loader slices the head-major weights (q_b/kc/vc/gate/sink rows,
        o_w cols) to the local window, so the modules view them through the
        local count. Fails loud when the per-layer head count (indexed 32 /
        sliding 64 at the released pin) is not divisible by tp_size.
        """
        full = self.heads if self.is_indexed(layer_id) else self.swa_heads
        if full % self.tp_size != 0:
            raise ValueError(
                f"HY4_MODULE_TP_HEADS: layer {layer_id} "
                f"({self.layer_types[layer_id]}) has {full} heads, not "
                f"divisible by tp_size={self.tp_size}"
            )
        return full // self.tp_size

    def is_sparse_mlp(self, layer_id: int) -> bool:
        return self.mlp_layer_types[layer_id] == "sparse"

    def has_engram(self, layer_id: int) -> bool:
        return layer_id in self.engram_layer_ids

    @property
    def candidate_topk(self) -> int:
        if self.use_compressed_indexer:
            return self.indexer_group_topk * self.indexer_compress_ratio
        return self.index_topk

    def engram_head_vocab_flat(self, layer_id: int) -> List[int]:
        """Prime moduli of one engram layer (0-based layer_id; the config
        dict is keyed by the reference's ONE-BASED engram_layer_ids),
        n-gram-major then head order."""
        sizes = self.engram_head_vocab_sizes[layer_id + 1]
        return [prime for order in sizes for prime in order]

    def q_b_key(self, layer_id: int):
        """W key of the query-B projection (hy4 namespace; layer 0 is the
        BF16 exception — its scale companion is simply absent)."""
        return W.hy4_q_b_w

    def gate_key(self, layer_id: int):
        return W.hy4_gate_w

    def o_key(self, layer_id: int):
        return W.hy4_o_w

    @classmethod
    def from_model_config(cls, model_config) -> "Hy4Args":
        text = dict(model_config.hy4_config or {})
        attn = model_config.attn_config
        n_layers = int(model_config.num_layers)

        def _t(key: str, default=None):
            return text[key] if key in text else default

        layer_types = [
            _layer_type(
                _t("layer_types") or ["sliding_attention"] * n_layers,
                idx,
            )
            for idx in range(n_layers)
        ]
        raw_indexer_types = _t("indexer_types")
        if raw_indexer_types:
            indexer_types = [
                str(raw_indexer_types[i]) if i < len(raw_indexer_types) else "full"
                for i in range(n_layers)
            ]
        else:
            indexer_types = ["full"] * n_layers
        mlp_types = _t("mlp_layer_types") or (
            ["dense"] + ["sparse"] * max(n_layers - 1, 0)
        )
        mlp_types = list(mlp_types[:n_layers])
        rope_parameters = _t("rope_parameters") or {}
        indexed_rope = (
            (
                rope_parameters["deepseek_sparse_attention"]
                if "deepseek_sparse_attention" in rope_parameters
                else None
            )
            or (
                rope_parameters["indexed_attention"]
                if "indexed_attention" in rope_parameters
                else None
            )
            or rope_parameters
        )
        sliding_rope = (
            rope_parameters["sliding_attention"]
            if "sliding_attention" in rope_parameters
            else None
        ) or rope_parameters
        if "use_compressed_indexer" in text:
            use_compressed_indexer = bool(text["use_compressed_indexer"])
        else:
            use_compressed_indexer = any(
                k in text
                for k in (
                    "compressed_indexer_compress_ratio",
                    "compressed_indexer_group_topk",
                    "compressed_indexer_num_attention_heads",
                    "compressed_indexer_head_dim",
                )
            )
        if "sandwich_norm" in text:
            sandwich_norm = bool(text["sandwich_norm"])
        else:
            sandwich_norm = (
                str(_t("model_type") or "") == "hy_v4_flash" or use_compressed_indexer
            )
        if use_compressed_indexer:
            indexer_heads = int(_t("compressed_indexer_num_attention_heads", 16))
            indexer_head_dim = int(_t("compressed_indexer_head_dim", 128))
            indexer_group_topk = int(_t("compressed_indexer_group_topk", 512))
            indexer_compress_ratio = int(_t("compressed_indexer_compress_ratio", 4))
            index_topk = indexer_group_topk * indexer_compress_ratio
        else:
            indexer_heads = int(_t("index_n_heads", 32))
            indexer_head_dim = int(_t("index_head_dim", 128))
            index_topk = int(_t("index_topk", 2048))
            indexer_group_topk = index_topk
            indexer_compress_ratio = 1
        engram_ids = [int(x) - 1 for x in (_t("engram_layer_ids") or [])]
        engram_sizes = {
            int(layer_id): sizes
            for layer_id, sizes in (_t("engram_layer_head_vocab_sizes") or {}).items()
        }
        swa_heads = int(_t("swa_num_attention_heads", 0)) or int(attn.head_num)
        default_img_tok = (
            model_config.mm_model_config.mm_sep_tokens[0][0]
            if (
                model_config.mm_model_config is not None
                and model_config.mm_model_config.mm_sep_tokens
                and model_config.mm_model_config.mm_sep_tokens[0]
            )
            else 120120
        )
        return cls(
            dim=int(model_config.hidden_size),
            n_layers=n_layers,
            vocab_size=int(model_config.vocab_size),
            norm_eps=float(model_config.layernorm_eps),
            heads=int(attn.head_num),
            swa_heads=swa_heads,
            q_lora_rank=int(attn.q_lora_rank),
            kv_lora_rank=int(attn.kv_lora_rank),
            qk_nope=int(attn.nope_head_dim),
            qk_rope=int(attn.rope_head_dim),
            v_head=int(attn.v_head_dim),
            sliding_window=int(_t("sliding_window", 0)),
            mrope_section=list(
                (
                    indexed_rope["mrope_section"]
                    if "mrope_section" in indexed_rope
                    else None
                )
                or (
                    sliding_rope["mrope_section"]
                    if "mrope_section" in sliding_rope
                    else None
                )
                or [12, 10, 10]
            ),
            rope_theta_indexed=float(
                indexed_rope["rope_theta"] if "rope_theta" in indexed_rope else 1e7
            ),
            rope_theta_sliding=float(
                sliding_rope["rope_theta"] if "rope_theta" in sliding_rope else 1e4
            ),
            use_compressed_indexer=use_compressed_indexer,
            indexer_heads=indexer_heads,
            indexer_head_dim=indexer_head_dim,
            indexer_group_topk=indexer_group_topk,
            indexer_compress_ratio=indexer_compress_ratio,
            index_topk=index_topk,
            sandwich_norm=sandwich_norm,
            n_routed_experts=int(model_config.expert_num),
            n_activated_experts=int(model_config.moe_k),
            n_shared_experts=int(model_config.n_shared_experts),
            moe_inter_dim=int(model_config.moe_inter_size),
            routed_expert_hidden=int(_t("routed_expert_hidden_size") or 0),
            route_scale=float(model_config.routed_scaling_factor),
            swiglu_limit=float(_t("swiglu_limit", 10.0)),
            dense_inter_dim=int(_t("intermediate_size", 13824)),
            hc_mult=int(model_config.hc_mult),
            hc_eps=float(model_config.hc_eps),
            hc_magnitude=float(_t("hc_magnitude", 2.0)),
            engram_layer_ids=[i for i in engram_ids if 0 <= i < n_layers],
            engram_max_ngram=int(_t("engram_max_ngram_size", 3)),
            engram_n_head_per_ngram=int(_t("engram_n_head_per_ngram", 8)),
            engram_n_embed_per_ngram=int(_t("engram_n_embed_per_ngram", 768)),
            engram_head_vocab_sizes=engram_sizes,
            engram_pad_id=int(_t("engram_pad_id", 120002)),
            engram_lookup_table_size=int(_t("engram_lookup_table_size", 120818)),
            engram_fp8_embedding=bool(_t("engram_fp8_embedding", True)),
            engram_seed=int(_t("engram_seed", 0)),
            fp8_kv_cache=_resolve_fp8_kv_cache(model_config),
            nvfp4_kv_cache=_resolve_nvfp4_kv_cache(model_config),
            dfly_target_index_layers=tuple(
                sorted({int(x) for x in (_t("dfly_target_index_layer") or ())})
            ),
            dfly_target_index_topk=int(_t("dfly_target_index_topk") or 2048),
            layer_types=layer_types,
            indexer_types=indexer_types,
            mlp_layer_types=mlp_types,
            image_token_id=int(_t("image_token_id", default_img_tok)),
            video_token_id=int(_t("video_token_id", 120124)),
        )
