"""Self-contained synthetic checkpoint builders for E2E speculative tests.

All builders write minimal SM103-compatible BF16 (or standard FP8-expert where
required by WeightInfo) ``config.json`` + ``safetensors`` files into a
``tempfile.TemporaryDirectory`` with zero external checkpoint dependencies.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from safetensors.torch import save_file


def _write_minimal_tokenizer(ckpt_dir: Path, vocab_size: int = 256) -> None:
    """Write self-contained offline HF tokenizer files compatible with all tokenizer classes."""
    tok_json = ckpt_dir / "tokenizer.json"
    tok_cfg = ckpt_dir / "tokenizer_config.json"
    if tok_json.exists() and tok_cfg.exists():
        return
    vocab: Dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<unk>": 3,
    }
    for i in range(4, max(16, vocab_size)):
        vocab[f"tok_{i}"] = i
    if not tok_json.exists():
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers

            tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(str(tok_json))
        except ImportError:
            _write_json(
                tok_json,
                {
                    "version": "1.0",
                    "truncation": None,
                    "padding": None,
                    "added_tokens": [
                        {
                            "id": 0,
                            "content": "<|endoftext|>",
                            "single_word": False,
                            "lstrip": False,
                            "rstrip": False,
                            "normalized": False,
                            "special": True,
                        },
                        {
                            "id": 1,
                            "content": "<|im_start|>",
                            "single_word": False,
                            "lstrip": False,
                            "rstrip": False,
                            "normalized": False,
                            "special": True,
                        },
                        {
                            "id": 2,
                            "content": "<|im_end|>",
                            "single_word": False,
                            "lstrip": False,
                            "rstrip": False,
                            "normalized": False,
                            "special": True,
                        },
                        {
                            "id": 3,
                            "content": "<unk>",
                            "single_word": False,
                            "lstrip": False,
                            "rstrip": False,
                            "normalized": False,
                            "special": True,
                        },
                    ],
                    "normalizer": None,
                    "pre_tokenizer": {"type": "Whitespace"},
                    "post_processor": None,
                    "decoder": None,
                    "model": {
                        "type": "WordLevel",
                        "vocab": vocab,
                        "unk_token": "<unk>",
                    },
                },
            )
    if not tok_cfg.exists():
        _write_json(
            tok_cfg,
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<|im_start|>",
                "eos_token": "<|endoftext|>",
                "unk_token": "<unk>",
                "pad_token": "<|endoftext|>",
            },
        )


@dataclass
class SyntheticCheckpointPair:
    """Self-contained synthetic target + draft checkpoint directory pair."""

    family: str
    root_dir: tempfile.TemporaryDirectory
    target_dir: str
    draft_dir: str
    target_model_type: str
    draft_model_type: str
    sp_type: str
    vocab_size: int
    hidden_size: int
    gen_num_per_cycle: int
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _write_minimal_tokenizer(Path(self.target_dir), self.vocab_size)
        _write_minimal_tokenizer(Path(self.draft_dir), self.vocab_size)

    def cleanup(self) -> None:
        self.root_dir.cleanup()


def _det_bf16(shape: tuple[int, ...], seed: int, scale: float = 0.05) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(
        torch.bfloat16
    )


def _det_f32(shape: tuple[int, ...], seed: int, scale: float = 0.05) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32) * scale


def _norm_bf16(dim: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (0.9 + 0.2 * torch.rand((dim,), generator=g, dtype=torch.float32)).to(
        torch.bfloat16
    )


def _fp8_weight_and_scale(
    out_dim: int, in_dim: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    w_bf16 = _det_bf16((out_dim, in_dim), seed=seed, scale=0.04)
    wq = w_bf16.to(torch.float8_e4m3fn)
    nb = math.ceil(out_dim / 128)
    kb = math.ceil(in_dim / 128)
    scale = torch.ones((nb, kb), dtype=torch.float32) * 0.25
    return wq, scale


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# 1. Generic toy Qwen2/MTP checkpoint (fast baseline for generic engine tests)
# ---------------------------------------------------------------------------


def build_toy_qwen2_mtp_pair(
    *,
    vocab_size: int = 128,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    intermediate_size: int = 128,
    gen_num_per_cycle: int = 2,
) -> SyntheticCheckpointPair:
    tmp = tempfile.TemporaryDirectory(prefix="e2e_toy_qwen2_mtp_")
    root = Path(tmp.name)
    target_path = root / "target"
    draft_path = root / "draft"
    target_path.mkdir(parents=True, exist_ok=True)
    draft_path.mkdir(parents=True, exist_ok=True)

    head_dim = hidden_size // num_heads
    base_cfg = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "torch_dtype": "bfloat16",
        "eos_token_id": vocab_size - 1,
    }
    _write_json(target_path / "config.json", base_cfg)

    draft_cfg = dict(base_cfg)
    draft_cfg["num_hidden_layers"] = 1
    draft_cfg["architectures"] = ["Qwen2MtpForCausalLM"]
    _write_json(draft_path / "config.json", draft_cfg)

    def _layer_tensors(prefix: str, seed_base: int) -> Dict[str, torch.Tensor]:
        return {
            f"{prefix}.input_layernorm.weight": _norm_bf16(hidden_size, seed_base + 1),
            f"{prefix}.post_attention_layernorm.weight": _norm_bf16(
                hidden_size, seed_base + 2
            ),
            f"{prefix}.self_attn.q_proj.weight": _det_bf16(
                (num_heads * head_dim, hidden_size), seed_base + 3
            ),
            f"{prefix}.self_attn.q_proj.bias": torch.zeros(
                (num_heads * head_dim,), dtype=torch.bfloat16
            ),
            f"{prefix}.self_attn.k_proj.weight": _det_bf16(
                (num_kv_heads * head_dim, hidden_size), seed_base + 4
            ),
            f"{prefix}.self_attn.k_proj.bias": torch.zeros(
                (num_kv_heads * head_dim,), dtype=torch.bfloat16
            ),
            f"{prefix}.self_attn.v_proj.weight": _det_bf16(
                (num_kv_heads * head_dim, hidden_size), seed_base + 5
            ),
            f"{prefix}.self_attn.v_proj.bias": torch.zeros(
                (num_kv_heads * head_dim,), dtype=torch.bfloat16
            ),
            f"{prefix}.self_attn.o_proj.weight": _det_bf16(
                (hidden_size, num_heads * head_dim), seed_base + 6
            ),
            f"{prefix}.mlp.gate_proj.weight": _det_bf16(
                (intermediate_size, hidden_size), seed_base + 7
            ),
            f"{prefix}.mlp.up_proj.weight": _det_bf16(
                (intermediate_size, hidden_size), seed_base + 8
            ),
            f"{prefix}.mlp.down_proj.weight": _det_bf16(
                (hidden_size, intermediate_size), seed_base + 9
            ),
        }

    t_tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _det_bf16((vocab_size, hidden_size), 10),
        "model.norm.weight": _norm_bf16(hidden_size, 11),
        "lm_head.weight": _det_bf16((vocab_size, hidden_size), 12),
    }
    for i in range(num_layers):
        t_tensors.update(_layer_tensors(f"model.layers.{i}", 100 + i * 20))
    save_file(t_tensors, str(target_path / "model.safetensors"))

    d_tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": t_tensors["model.embed_tokens.weight"].clone(),
        "model.norm.weight": _norm_bf16(hidden_size, 21),
        "lm_head.weight": t_tensors["lm_head.weight"].clone(),
        "model.layers.0.enorm.weight": _norm_bf16(hidden_size, 22),
        "model.layers.0.hnorm.weight": _norm_bf16(hidden_size, 23),
        "model.layers.0.eh_proj.weight": _det_bf16((hidden_size, 2 * hidden_size), 24),
    }
    d_tensors.update(_layer_tensors("model.layers.0", 500))
    save_file(d_tensors, str(draft_path / "model.safetensors"))

    return SyntheticCheckpointPair(
        family="qwen2_mtp",
        root_dir=tmp,
        target_dir=str(target_path),
        draft_dir=str(draft_path),
        target_model_type="qwen_2",
        draft_model_type="qwen_2_mtp",
        sp_type="mtp",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen_num_per_cycle=gen_num_per_cycle,
    )


# ---------------------------------------------------------------------------
# 6. Pre-existing framework models (extensible for Area E & Tiers 2-4)
# ---------------------------------------------------------------------------


def build_qwen3_dspark_or_dflash_pair(
    *,
    variant: str = "qwen3_dspark",  # "qwen3_dspark" or "qwen3_dflash"
    vocab_size: int = 64,
    hidden_size: int = 64,
    draft_layers: int = 2,
    block_size: int = 4,
    target_layer_ids: Optional[List[int]] = None,
) -> SyntheticCheckpointPair:
    tmp = tempfile.TemporaryDirectory(prefix=f"e2e_{variant}_")
    root = Path(tmp.name)
    target_path = root / "target"
    draft_path = root / "draft"
    target_path.mkdir(parents=True, exist_ok=True)
    draft_path.mkdir(parents=True, exist_ok=True)

    heads = 4
    kv_heads = 2
    head_dim = 16
    inter = 128
    target_layers = 4
    if target_layer_ids is None:
        target_layer_ids = [1, 3]

    target_cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": hidden_size,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_hidden_layers": target_layers,
        "vocab_size": vocab_size,
        "dtype": "bfloat16",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "eos_token_id": vocab_size - 1,
    }
    _write_json(target_path / "config.json", target_cfg)

    is_dflash = variant == "qwen3_dflash"
    draft_cfg: Dict[str, Any] = {
        "architectures": [
            "DFlashDraftModel" if is_dflash else "Qwen3DSparkForCausalLM"
        ],
        "model_type": "qwen_3_dflash" if is_dflash else "qwen_3_dspark",
        "hidden_size": hidden_size,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_hidden_layers": draft_layers,
        "vocab_size": vocab_size,
        "dtype": "bfloat16",
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
        "layer_types": ["full_attention"] * draft_layers,
        "block_size": block_size,
        "mask_token_id": vocab_size - 1,
        "aux_hidden_state_layer_ids": target_layer_ids,
        "lm_head_source": "target",
    }
    if not is_dflash:
        draft_cfg.update(
            {
                "markov_rank": 4,
                "sample_from_anchor": True,
                "enable_confidence_head": True,
                "confidence_head_with_markov": True,
            }
        )
    else:
        draft_cfg["dflash_config"] = {
            "target_layer_ids": target_layer_ids,
            "mask_token_id": vocab_size - 1,
        }
    _write_json(draft_path / "config.json", draft_cfg)

    def _qwen3_layers(n_layers: int, seed_off: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for i in range(n_layers):
            p = f"model.layers.{i}."
            out.update(
                {
                    f"{p}input_layernorm.weight": _norm_bf16(
                        hidden_size, seed_off + i * 20 + 1
                    ),
                    f"{p}post_attention_layernorm.weight": _norm_bf16(
                        hidden_size, seed_off + i * 20 + 2
                    ),
                    f"{p}self_attn.q_norm.weight": _norm_bf16(
                        head_dim, seed_off + i * 20 + 3
                    ),
                    f"{p}self_attn.k_norm.weight": _norm_bf16(
                        head_dim, seed_off + i * 20 + 4
                    ),
                    f"{p}self_attn.q_proj.weight": _det_bf16(
                        (heads * head_dim, hidden_size), seed_off + i * 20 + 5
                    ),
                    f"{p}self_attn.k_proj.weight": _det_bf16(
                        (kv_heads * head_dim, hidden_size), seed_off + i * 20 + 6
                    ),
                    f"{p}self_attn.v_proj.weight": _det_bf16(
                        (kv_heads * head_dim, hidden_size), seed_off + i * 20 + 7
                    ),
                    f"{p}self_attn.o_proj.weight": _det_bf16(
                        (hidden_size, heads * head_dim), seed_off + i * 20 + 8
                    ),
                    f"{p}mlp.gate_proj.weight": _det_bf16(
                        (inter, hidden_size), seed_off + i * 20 + 9
                    ),
                    f"{p}mlp.up_proj.weight": _det_bf16(
                        (inter, hidden_size), seed_off + i * 20 + 10
                    ),
                    f"{p}mlp.down_proj.weight": _det_bf16(
                        (hidden_size, inter), seed_off + i * 20 + 11
                    ),
                }
            )
        return out

    t_tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _det_bf16((vocab_size, hidden_size), 1),
        "model.norm.weight": _norm_bf16(hidden_size, 2),
        "lm_head.weight": _det_bf16((vocab_size, hidden_size), 3),
    }
    t_tensors.update(_qwen3_layers(target_layers, 100))
    save_file(t_tensors, str(target_path / "model.safetensors"))

    d_tensors: Dict[str, torch.Tensor] = {
        "fc.weight": _det_bf16((hidden_size, len(target_layer_ids) * hidden_size), 10),
        "hidden_norm.weight": _norm_bf16(hidden_size, 11),
        "model.embed_tokens.weight": t_tensors["model.embed_tokens.weight"].clone(),
        "model.norm.weight": _norm_bf16(hidden_size, 12),
    }
    if not is_dflash:
        d_tensors["markov_head.markov_w1.weight"] = _det_bf16((vocab_size, 4), 13)
        d_tensors["markov_head.markov_w2.weight"] = _det_bf16((vocab_size, 4), 14)
    d_tensors.update(_qwen3_layers(draft_layers, 500))
    save_file(d_tensors, str(draft_path / "model.safetensors"))

    return SyntheticCheckpointPair(
        family=variant,
        root_dir=tmp,
        target_dir=str(target_path),
        draft_dir=str(draft_path),
        target_model_type="qwen_3",
        draft_model_type="qwen_3_dflash" if is_dflash else "qwen_3_dspark",
        sp_type="dflash" if is_dflash else "dspark",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen_num_per_cycle=block_size - 1 if is_dflash else block_size,
        extra={"target_layer_ids": target_layer_ids},
    )


def _v4_fp8_pair(
    out_dim: int, in_dim: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    w = _det_bf16((out_dim, in_dim), seed=seed, scale=0.04).to(torch.float8_e4m3fn)
    nb = math.ceil(out_dim / 128)
    kb = math.ceil(in_dim / 128)
    s = torch.full((nb, kb), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return w, s


def _v4_fp4_pair(
    out_dim: int, in_dim: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randint(-8, 8, (out_dim, in_dim // 2), generator=g, dtype=torch.int8)
    s = torch.full((out_dim, in_dim // 32), 125, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    return w, s


def build_deepseek_v4_pair(
    *,
    variant: str = "mtp",  # "mtp", "dspark", "v41_dspark"
    vocab_size: int = 256,
    hidden_size: int = 256,
    target_layers: int = 2,
    include_quant_config: bool = True,
) -> SyntheticCheckpointPair:
    """Build synthetic DeepSeek V4 MTP, V4 DSpARK, or V4.1 DSpARK checkpoints."""
    if variant not in ("mtp", "dspark", "v41_dspark"):
        raise ValueError(f"Unsupported deepseek_v4 variant: {variant!r}")

    tmp = tempfile.TemporaryDirectory(prefix=f"e2e_dsv4_{variant}_")
    root = Path(tmp.name)
    target_path = root / "target"
    draft_path = root / "draft"
    target_path.mkdir(parents=True, exist_ok=True)
    draft_path.mkdir(parents=True, exist_ok=True)

    heads = 4
    head_dim = 512
    rope_dim = 64
    q_lora = 128
    o_groups = 2
    o_lora = 128
    moe_inter = 128
    n_routed = 4
    n_shared = 1
    hc_mult = 4
    markov_rank = 16
    draft_layers = 1 if variant == "mtp" else 3
    compress_ratios = [0] * (target_layers + draft_layers)

    base_cfg: Dict[str, Any] = {
        "architectures": [
            (
                "DeepseekV41ForCausalLM"
                if variant == "v41_dspark"
                else "DeepseekV4ForCausalLM"
            )
        ],
        "model_type": "deepseek_v41" if variant == "v41_dspark" else "deepseek_v4",
        "num_hidden_layers": target_layers,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "num_attention_heads": heads,
        "num_key_value_heads": 1,
        "head_dim": head_dim,
        "qk_rope_head_dim": rope_dim,
        "q_lora_rank": q_lora,
        "o_groups": o_groups,
        "o_lora_rank": o_lora,
        "sliding_window": 128,
        "compress_ratios": compress_ratios,
        "index_head_dim": 128,
        "index_n_heads": 4,
        "index_topk": 64,
        "scoring_func": "sqrtsoftplus",
        "routed_scaling_factor": 1.5,
        "num_experts_per_tok": 2,
        "n_routed_experts": n_routed,
        "moe_intermediate_size": moe_inter,
        "n_shared_experts": n_shared,
        "hc_mult": hc_mult,
        "hc_sinkhorn_iters": 4,
        "hc_eps": 1e-6,
        "swiglu_limit": 10.0,
        "num_hash_layers": 0,
        "rope_theta": 10000,
        "compress_rope_theta": 160000,
        "torch_dtype": "bfloat16",
        "dspark_noise_token_id": vocab_size - 1,
        "dspark_target_layer_ids": list(range(target_layers)),
        "dspark_markov_rank": markov_rank,
        "bos_token_id": 0,
        "eos_token_id": 1,
    }
    if include_quant_config:
        base_cfg["quantization_config"] = {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        }
    if variant == "v41_dspark":
        base_cfg.update(
            {
                "num_nextn_predict_layers": draft_layers,
                "dspark_n_routed_experts": n_routed,
                "dspark_num_experts_per_tok": 2,
                "image_token_id": vocab_size - 2,
                "kv_source_layer_ids": [],
                "index_source_layer_ids": [],
                "engram_layer_ids": [],
                "max_position_embeddings": 4096,
            }
        )
    _write_json(target_path / "config.json", base_cfg)

    draft_cfg = dict(base_cfg)
    if variant == "mtp":
        draft_cfg["architectures"] = ["DeepseekV4ForCausalLMNextN"]
        draft_cfg["model_type"] = "deepseek_v4_mtp"
    elif variant == "dspark":
        draft_cfg["architectures"] = ["DSparkDraftModel"]
        draft_cfg["model_type"] = "deepseek_v4_dspark"
    else:
        draft_cfg["architectures"] = ["DeepseekV41DSparkForCausalLM"]
        draft_cfg["model_type"] = "deepseek_v41_dspark"
    _write_json(draft_path / "config.json", draft_cfg)

    def _v4_layer_tensors(prefix: str, seed_base: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            f"{prefix}.attn_norm.weight": _norm_bf16(hidden_size, seed_base + 1),
            f"{prefix}.attn.q_norm.weight": _norm_bf16(q_lora, seed_base + 2),
            f"{prefix}.attn.kv_norm.weight": _norm_bf16(head_dim, seed_base + 3),
            f"{prefix}.attn.attn_sink": torch.zeros((heads,), dtype=torch.float32),
            f"{prefix}.ffn_norm.weight": _norm_bf16(hidden_size, seed_base + 4),
            f"{prefix}.ffn.gate.weight": _det_f32(
                (n_routed, hidden_size), seed_base + 5
            ),
            f"{prefix}.ffn.gate.bias": torch.zeros((n_routed,), dtype=torch.float32),
        }
        for tag in ("attn", "ffn"):
            out[f"{prefix}.hc_{tag}_base"] = torch.ones((hc_mult,), dtype=torch.float32)
            out[f"{prefix}.hc_{tag}_fn"] = _det_f32((hc_mult, hc_mult), seed_base + 6)
            out[f"{prefix}.hc_{tag}_scale"] = torch.ones((1,), dtype=torch.float32)
        for name, (od, idim), off in (
            ("attn.wq_a", (q_lora, hidden_size), 10),
            ("attn.wq_b", (heads * head_dim, q_lora), 11),
            ("attn.wkv", (head_dim, hidden_size), 12),
            ("attn.wo_a", (o_groups * o_lora, heads * head_dim), 13),
            ("attn.wo_b", (hidden_size, o_groups * o_lora), 14),
            ("ffn.shared_experts.w1", (moe_inter, hidden_size), 15),
            ("ffn.shared_experts.w3", (moe_inter, hidden_size), 16),
            ("ffn.shared_experts.w2", (hidden_size, moe_inter), 17),
        ):
            w, s = _v4_fp8_pair(od, idim, seed_base + off)
            out[f"{prefix}.{name}.weight"] = w
            out[f"{prefix}.{name}.scale"] = s
        for e in range(n_routed):
            for sub, (od, idim), off in (
                ("w1", (moe_inter, hidden_size), 30),
                ("w3", (moe_inter, hidden_size), 40),
                ("w2", (hidden_size, moe_inter), 50),
            ):
                w, s = _v4_fp4_pair(od, idim, seed_base + off + e)
                out[f"{prefix}.ffn.experts.{e}.{sub}.weight"] = w
                out[f"{prefix}.ffn.experts.{e}.{sub}.scale"] = s
        return out

    t_tensors: Dict[str, torch.Tensor] = {
        "embed.weight": _det_bf16((vocab_size, hidden_size), 1),
        "head.weight": _det_bf16((vocab_size, hidden_size), 2),
        "norm.weight": _norm_bf16(hidden_size, 3),
    }
    if variant != "v41_dspark":
        t_tensors["hc_head_base"] = torch.ones((hc_mult,), dtype=torch.float32)
        t_tensors["hc_head_fn"] = _det_f32((hc_mult, hc_mult), 4)
        t_tensors["hc_head_scale"] = torch.ones((1,), dtype=torch.float32)
    for i in range(target_layers):
        t_tensors.update(_v4_layer_tensors(f"layers.{i}", 100 + i * 70))
    save_file(t_tensors, str(target_path / "model.safetensors"))

    last_stage = draft_layers - 1
    d_tensors: Dict[str, torch.Tensor] = {
        "embed.weight": t_tensors["embed.weight"].clone(),
        "head.weight": t_tensors["head.weight"].clone(),
        f"mtp.{last_stage}.norm.weight": _norm_bf16(hidden_size, 501),
    }
    if variant != "v41_dspark":
        d_tensors[f"mtp.{last_stage}.hc_head_base"] = torch.ones(
            (hc_mult,), dtype=torch.float32
        )
        d_tensors[f"mtp.{last_stage}.hc_head_fn"] = _det_f32((hc_mult, hc_mult), 502)
        d_tensors[f"mtp.{last_stage}.hc_head_scale"] = torch.ones(
            (1,), dtype=torch.float32
        )
    if variant == "mtp":
        d_tensors["mtp.0.enorm.weight"] = _norm_bf16(hidden_size, 503)
        d_tensors["mtp.0.hnorm.weight"] = _norm_bf16(hidden_size, 504)
        ew, es = _v4_fp8_pair(hidden_size, hidden_size, 505)
        hw, hs = _v4_fp8_pair(hidden_size, hidden_size, 506)
        d_tensors["mtp.0.e_proj.weight"] = ew
        d_tensors["mtp.0.e_proj.scale"] = es
        d_tensors["mtp.0.h_proj.weight"] = hw
        d_tensors["mtp.0.h_proj.scale"] = hs
    else:
        d_tensors["mtp.0.main_norm.weight"] = _norm_bf16(hidden_size, 507)
        mw, ms = _v4_fp8_pair(hidden_size, 2 * hidden_size, 508)
        d_tensors["mtp.0.main_proj.weight"] = mw
        d_tensors["mtp.0.main_proj.scale"] = ms
        if variant == "v41_dspark":
            d_tensors[f"mtp.{last_stage}.markov_head.embed.weight"] = _det_bf16(
                (vocab_size, markov_rank), 509
            )
            d_tensors[f"mtp.{last_stage}.markov_head.head.weight"] = _det_bf16(
                (vocab_size, markov_rank), 510
            )
        else:
            d_tensors[f"mtp.{last_stage}.markov_head.markov_w1.weight"] = _det_bf16(
                (vocab_size, markov_rank), 509
            )
            d_tensors[f"mtp.{last_stage}.markov_head.markov_w2.weight"] = _det_bf16(
                (vocab_size, markov_rank), 510
            )
    for i in range(draft_layers):
        d_tensors.update(_v4_layer_tensors(f"mtp.{i}", 700 + i * 70))
    save_file(d_tensors, str(draft_path / "model.safetensors"))

    return SyntheticCheckpointPair(
        family=f"deepseek_v4_{variant}",
        root_dir=tmp,
        target_dir=str(target_path),
        draft_dir=str(draft_path),
        target_model_type=base_cfg["model_type"],
        draft_model_type=draft_cfg["model_type"],
        sp_type="mtp" if variant == "mtp" else "dspark",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen_num_per_cycle=1 if variant == "mtp" else 3,
        extra={
            "hc_mult": hc_mult,
            "draft_layers": draft_layers,
            "markov_rank": markov_rank,
        },
    )


def build_deepseek_v3_mtp_pair(
    *,
    vocab_size: int = 128,
    hidden_size: int = 64,
    num_target_layers: int = 2,
) -> SyntheticCheckpointPair:
    """Build synthetic deepseek3 target + deepseek-v3-mtp draft checkpoints."""
    tmp = tempfile.TemporaryDirectory(prefix="e2e_dsv3_mtp_")
    root = Path(tmp.name)
    target_path = root / "target"
    draft_path = root / "draft"
    target_path.mkdir(parents=True, exist_ok=True)
    draft_path.mkdir(parents=True, exist_ok=True)

    heads = 4
    q_lora = 32
    kv_lora = 32
    qk_nope = 32
    qk_rope = 32
    v_head = 32
    n_routed = 4
    moe_inter = 64
    inter = 64

    base_cfg: Dict[str, Any] = {
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "hidden_size": hidden_size,
        "intermediate_size": inter,
        "vocab_size": vocab_size,
        "num_hidden_layers": num_target_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "q_lora_rank": q_lora,
        "kv_lora_rank": kv_lora,
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": v_head,
        "n_routed_experts": n_routed,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": moe_inter,
        "n_shared_experts": 1,
        "first_k_dense_replace": 0,
        "moe_layer_freq": 1,
        "routed_scaling_factor": 1.0,
        "scoring_func": "sigmoid",
        "n_group": 1,
        "topk_group": 1,
        "rms_norm_eps": 1e-6,
        "torch_dtype": "bfloat16",
        "eos_token_id": vocab_size - 1,
    }
    _write_json(target_path / "config.json", base_cfg)

    draft_cfg = dict(base_cfg)
    draft_cfg["architectures"] = ["DeepseekV3ForCausalLMNextN"]
    draft_cfg["model_type"] = "deepseek-v3-mtp"
    draft_cfg["num_hidden_layers"] = 1
    _write_json(draft_path / "config.json", draft_cfg)

    def _dsv3_layer(prefix: str, seed_off: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            f"{prefix}.input_layernorm.weight": _norm_bf16(hidden_size, seed_off + 1),
            f"{prefix}.post_attention_layernorm.weight": _norm_bf16(
                hidden_size, seed_off + 2
            ),
            f"{prefix}.self_attn.q_a_proj.weight": _det_bf16(
                (q_lora, hidden_size), seed_off + 3
            ),
            f"{prefix}.self_attn.q_a_layernorm.weight": _norm_bf16(
                q_lora, seed_off + 4
            ),
            f"{prefix}.self_attn.q_b_proj.weight": _det_bf16(
                (heads * (qk_nope + qk_rope), q_lora), seed_off + 5
            ),
            f"{prefix}.self_attn.kv_a_proj_with_mqa.weight": _det_bf16(
                (kv_lora + qk_rope, hidden_size), seed_off + 6
            ),
            f"{prefix}.self_attn.kv_a_layernorm.weight": _norm_bf16(
                kv_lora, seed_off + 7
            ),
            f"{prefix}.self_attn.kv_b_proj.weight": _det_bf16(
                (heads * (qk_nope + v_head), kv_lora), seed_off + 8
            ),
            f"{prefix}.self_attn.o_proj.weight": _det_bf16(
                (hidden_size, heads * v_head), seed_off + 9
            ),
            f"{prefix}.mlp.gate.weight": _det_f32(
                (n_routed, hidden_size), seed_off + 10
            ),
            f"{prefix}.mlp.gate.e_score_correction_bias": torch.zeros(
                (n_routed,), dtype=torch.float32
            ),
            f"{prefix}.mlp.shared_experts.gate_proj.weight": _det_bf16(
                (moe_inter, hidden_size), seed_off + 11
            ),
            f"{prefix}.mlp.shared_experts.up_proj.weight": _det_bf16(
                (moe_inter, hidden_size), seed_off + 12
            ),
            f"{prefix}.mlp.shared_experts.down_proj.weight": _det_bf16(
                (hidden_size, moe_inter), seed_off + 13
            ),
        }
        for e in range(n_routed):
            out.update(
                {
                    f"{prefix}.mlp.experts.{e}.gate_proj.weight": _det_bf16(
                        (moe_inter, hidden_size), seed_off + 20 + e
                    ),
                    f"{prefix}.mlp.experts.{e}.up_proj.weight": _det_bf16(
                        (moe_inter, hidden_size), seed_off + 30 + e
                    ),
                    f"{prefix}.mlp.experts.{e}.down_proj.weight": _det_bf16(
                        (hidden_size, moe_inter), seed_off + 40 + e
                    ),
                }
            )
        return out

    t_tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _det_bf16((vocab_size, hidden_size), 1),
        "model.norm.weight": _norm_bf16(hidden_size, 2),
        "lm_head.weight": _det_bf16((vocab_size, hidden_size), 3),
    }
    for i in range(num_target_layers):
        t_tensors.update(_dsv3_layer(f"model.layers.{i}", 100 + i * 60))
    save_file(t_tensors, str(target_path / "model.safetensors"))

    d_tensors: Dict[str, torch.Tensor] = {
        "model.layers.0.embed_tokens.weight": t_tensors[
            "model.embed_tokens.weight"
        ].clone(),
        "model.layers.0.shared_head.head.weight": t_tensors["lm_head.weight"].clone(),
        "model.layers.0.shared_head.norm.weight": _norm_bf16(hidden_size, 501),
        "model.layers.0.enorm.weight": _norm_bf16(hidden_size, 502),
        "model.layers.0.hnorm.weight": _norm_bf16(hidden_size, 503),
        "model.layers.0.eh_proj.weight": _det_bf16((hidden_size, 2 * hidden_size), 504),
    }
    d_tensors.update(_dsv3_layer("model.layers.0", 600))
    save_file(d_tensors, str(draft_path / "model.safetensors"))

    return SyntheticCheckpointPair(
        family="deepseek-v3-mtp",
        root_dir=tmp,
        target_dir=str(target_path),
        draft_dir=str(draft_path),
        target_model_type="deepseek3",
        draft_model_type="deepseek-v3-mtp",
        sp_type="mtp",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen_num_per_cycle=1,
    )


def build_qwen2_mtp_pair(
    *,
    vocab_size: int = 128,
    hidden_size: int = 128,
    num_layers: int = 2,
    vocab_prune: bool = False,
) -> SyntheticCheckpointPair:
    """Build synthetic qwen_2 target + qwen_2-mtp (QwenV2MTP) checkpoints."""
    tmp = tempfile.TemporaryDirectory(prefix="e2e_qwen2_mtp_real_")
    root = Path(tmp.name)
    target_path = root / "target"
    draft_path = root / "draft"
    target_path.mkdir(parents=True, exist_ok=True)
    draft_path.mkdir(parents=True, exist_ok=True)

    heads = 2
    kv_heads = 2
    head_dim = hidden_size // heads
    inter = 128

    base_cfg = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": hidden_size,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "torch_dtype": "bfloat16",
        "eos_token_id": vocab_size - 1,
    }
    _write_json(target_path / "config.json", base_cfg)

    draft_cfg = dict(base_cfg)
    draft_cfg["num_hidden_layers"] = 1
    draft_cfg["model_type"] = "qwen_2-mtp"
    _write_json(draft_path / "config.json", draft_cfg)

    def _qwen2_layer(prefix: str, seed_base: int) -> Dict[str, torch.Tensor]:
        return {
            f"{prefix}.input_layernorm.weight": _norm_bf16(hidden_size, seed_base + 1),
            f"{prefix}.post_attention_layernorm.weight": _norm_bf16(
                hidden_size, seed_base + 2
            ),
            f"{prefix}.self_attn.q_proj.weight": _det_bf16(
                (heads * head_dim, hidden_size), seed_base + 3
            ),
            f"{prefix}.self_attn.q_proj.bias": torch.zeros(
                (heads * head_dim,), dtype=torch.bfloat16
            ),
            f"{prefix}.self_attn.k_proj.weight": _det_bf16(
                (kv_heads * head_dim, hidden_size), seed_base + 4
            ),
            f"{prefix}.self_attn.k_proj.bias": torch.zeros(
                (kv_heads * head_dim,), dtype=torch.bfloat16
            ),
            f"{prefix}.self_attn.v_proj.weight": _det_bf16(
                (kv_heads * head_dim, hidden_size), seed_base + 5
            ),
            f"{prefix}.self_attn.v_proj.bias": torch.zeros(
                (kv_heads * head_dim,), dtype=torch.bfloat16
            ),
            f"{prefix}.self_attn.o_proj.weight": _det_bf16(
                (hidden_size, heads * head_dim), seed_base + 6
            ),
            f"{prefix}.mlp.gate_proj.weight": _det_bf16(
                (inter, hidden_size), seed_base + 7
            ),
            f"{prefix}.mlp.up_proj.weight": _det_bf16(
                (inter, hidden_size), seed_base + 8
            ),
            f"{prefix}.mlp.down_proj.weight": _det_bf16(
                (hidden_size, inter), seed_base + 9
            ),
        }

    t_tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _det_bf16((vocab_size, hidden_size), 10),
        "model.norm.weight": _norm_bf16(hidden_size, 11),
        "lm_head.weight": _det_bf16((vocab_size, hidden_size), 12),
    }
    for i in range(num_layers):
        t_tensors.update(_qwen2_layer(f"model.layers.{i}", 100 + i * 20))
    save_file(t_tensors, str(target_path / "model.safetensors"))

    d_tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": t_tensors["model.embed_tokens.weight"].clone(),
        "lm_head.weight": t_tensors["lm_head.weight"].clone(),
        "model.layers.0.e_norm.weight": _norm_bf16(hidden_size, 22),
        "model.layers.0.h_norm.weight": _norm_bf16(hidden_size, 23),
        "model.layers.0.eh_proj.weight": _det_bf16((2 * hidden_size, hidden_size), 24),
        "model.layers.0.final_head.norm.weight": _norm_bf16(hidden_size, 25),
    }
    if vocab_prune:
        d_tensors["model.d2t"] = torch.arange(vocab_size, dtype=torch.int64)
        d_tensors["model.t2d"] = torch.ones((vocab_size,), dtype=torch.bool)
    d_tensors.update(_qwen2_layer("model.layers.0", 500))
    save_file(d_tensors, str(draft_path / "model.safetensors"))

    return SyntheticCheckpointPair(
        family="qwen_2-mtp",
        root_dir=tmp,
        target_dir=str(target_path),
        draft_dir=str(draft_path),
        target_model_type="qwen_2",
        draft_model_type="qwen_2-mtp",
        sp_type="mtp",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen_num_per_cycle=1,
        extra={"vocab_prune": vocab_prune},
    )


def build_qwen3_next_or_qwen35_mtp_pair(
    *,
    variant: str = "qwen35_dense_mtp",  # "qwen3_next_mtp", "qwen35_moe_mtp", "qwen35_dense_mtp"
    vocab_size: int = 128,
    hidden_size: int = 128,
) -> SyntheticCheckpointPair:
    """Build synthetic Qwen3-Next / Qwen3.5 MoE / Qwen3.5 Dense MTP checkpoints."""
    if variant not in ("qwen3_next_mtp", "qwen35_moe_mtp", "qwen35_dense_mtp"):
        raise ValueError(f"Unsupported qwen3_next/35 variant: {variant!r}")

    tmp = tempfile.TemporaryDirectory(prefix=f"e2e_{variant}_")
    root = Path(tmp.name)
    target_path = root / "target"
    draft_path = root / "draft"
    target_path.mkdir(parents=True, exist_ok=True)
    draft_path.mkdir(parents=True, exist_ok=True)

    heads = 4
    kv_heads = 1
    head_dim = 64
    inter = 256
    moe_inter = 64
    n_routed = 4
    target_layers = 4
    lin_k_heads = 2
    lin_v_heads = 4
    lin_k_dim = 32
    lin_v_dim = 32
    lin_conv = 4

    is_qwen3_next = variant == "qwen3_next_mtp"
    is_dense = variant == "qwen35_dense_mtp"
    target_model_type = (
        "qwen3_next"
        if is_qwen3_next
        else ("qwen35_dense" if is_dense else "qwen35_moe")
    )

    text_cfg: Dict[str, Any] = {
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_hidden_layers": target_layers,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6,
        "intermediate_size": inter,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": lin_conv,
        "linear_key_head_dim": lin_k_dim,
        "linear_num_key_heads": lin_k_heads,
        "linear_num_value_heads": lin_v_heads,
        "linear_value_head_dim": lin_v_dim,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [4, 2, 2],
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
        "eos_token_id": vocab_size - 1,
    }
    if is_qwen3_next:
        text_cfg.update(
            {
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
            }
        )
    if not is_dense:
        text_cfg.update(
            {
                "num_experts": n_routed,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": moe_inter,
                "shared_expert_intermediate_size": moe_inter,
            }
        )

    if is_qwen3_next:
        target_cfg = {
            "architectures": ["Qwen3NextForCausalLM"],
            "model_type": "qwen3_next",
            **text_cfg,
        }
        draft_cfg = {
            "architectures": ["Qwen3NextMTPForCausalLM"],
            "model_type": "qwen3_next_mtp",
            **text_cfg,
        }
    else:
        target_cfg = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "language_model_only": True,
            "vision_start_token_id": 120,
            "vision_end_token_id": 121,
            "text_config": text_cfg,
        }
        draft_cfg = {
            "architectures": (
                ["Qwen35DenseMTPForCausalLM"]
                if is_dense
                else ["Qwen35MoeMTPForCausalLM"]
            ),
            "language_model_only": True,
            "vision_start_token_id": 120,
            "vision_end_token_id": 121,
            "text_config": text_cfg,
        }

    _write_json(target_path / "config.json", target_cfg)
    _write_json(draft_path / "config.json", draft_cfg)

    def _ffn_or_moe(prefix: str, seed_off: int) -> Dict[str, torch.Tensor]:
        if is_dense:
            return {
                f"{prefix}.mlp.gate_proj.weight": _det_bf16(
                    (inter, hidden_size), seed_off + 1
                ),
                f"{prefix}.mlp.up_proj.weight": _det_bf16(
                    (inter, hidden_size), seed_off + 2
                ),
                f"{prefix}.mlp.down_proj.weight": _det_bf16(
                    (hidden_size, inter), seed_off + 3
                ),
            }
        out: Dict[str, torch.Tensor] = {
            f"{prefix}.mlp.gate.weight": _det_f32(
                (n_routed, hidden_size), seed_off + 1
            ),
            f"{prefix}.mlp.shared_expert.gate_proj.weight": _det_bf16(
                (moe_inter, hidden_size), seed_off + 2
            ),
            f"{prefix}.mlp.shared_expert.up_proj.weight": _det_bf16(
                (moe_inter, hidden_size), seed_off + 3
            ),
            f"{prefix}.mlp.shared_expert.down_proj.weight": _det_bf16(
                (hidden_size, moe_inter), seed_off + 4
            ),
            f"{prefix}.mlp.shared_expert_gate.weight": _det_bf16(
                (1, hidden_size), seed_off + 5
            ),
        }
        for e in range(n_routed):
            out.update(
                {
                    f"{prefix}.mlp.experts.{e}.gate_proj.weight": _det_bf16(
                        (moe_inter, hidden_size), seed_off + 10 + e
                    ),
                    f"{prefix}.mlp.experts.{e}.up_proj.weight": _det_bf16(
                        (moe_inter, hidden_size), seed_off + 20 + e
                    ),
                    f"{prefix}.mlp.experts.{e}.down_proj.weight": _det_bf16(
                        (hidden_size, moe_inter), seed_off + 30 + e
                    ),
                }
            )
        return out

    def _mqa_attn(prefix: str, seed_off: int) -> Dict[str, torch.Tensor]:
        return {
            f"{prefix}.self_attn.q_proj.weight": _det_bf16(
                (2 * heads * head_dim, hidden_size), seed_off + 1
            ),
            f"{prefix}.self_attn.k_proj.weight": _det_bf16(
                (kv_heads * head_dim, hidden_size), seed_off + 2
            ),
            f"{prefix}.self_attn.v_proj.weight": _det_bf16(
                (kv_heads * head_dim, hidden_size), seed_off + 3
            ),
            f"{prefix}.self_attn.o_proj.weight": _det_bf16(
                (hidden_size, heads * head_dim), seed_off + 4
            ),
            f"{prefix}.self_attn.q_norm.weight": _norm_bf16(head_dim, seed_off + 5),
            f"{prefix}.self_attn.k_norm.weight": _norm_bf16(head_dim, seed_off + 6),
        }

    t_prefix = "model." if is_qwen3_next else "model.language_model."
    t_tensors: Dict[str, torch.Tensor] = {
        f"{t_prefix}embed_tokens.weight": _det_bf16((vocab_size, hidden_size), 1),
        f"{t_prefix}norm.weight": _norm_bf16(hidden_size, 2),
        "lm_head.weight": _det_bf16((vocab_size, hidden_size), 3),
    }
    qkv_dim = lin_k_heads * lin_k_dim * 2 + lin_v_heads * lin_v_dim
    conv_dim = qkv_dim
    for i in range(target_layers):
        lp = f"{t_prefix}layers.{i}"
        t_tensors[f"{lp}.input_layernorm.weight"] = _norm_bf16(hidden_size, 100 + i)
        t_tensors[f"{lp}.post_attention_layernorm.weight"] = _norm_bf16(
            hidden_size, 110 + i
        )
        if (i + 1) % 4 == 0:
            t_tensors.update(_mqa_attn(lp, 200 + i * 20))
        else:
            t_tensors.update(
                {
                    f"{lp}.linear_attn.norm.weight": _norm_bf16(
                        lin_v_dim, 300 + i * 20
                    ),
                    f"{lp}.linear_attn.dt_bias": torch.zeros(
                        (lin_v_heads,), dtype=torch.bfloat16
                    ),
                    f"{lp}.linear_attn.conv1d.weight": _det_bf16(
                        (conv_dim, 1, lin_conv), 301 + i * 20
                    ),
                    f"{lp}.linear_attn.A_log": torch.zeros(
                        (lin_v_heads,), dtype=torch.float32
                    ),
                    f"{lp}.linear_attn.out_proj.weight": _det_bf16(
                        (hidden_size, lin_v_heads * lin_v_dim), 302 + i * 20
                    ),
                }
            )
            if is_qwen3_next:
                qkvz_dim = qkv_dim + lin_v_heads * lin_v_dim
                t_tensors[f"{lp}.linear_attn.in_proj_qkvz.weight"] = _det_bf16(
                    (qkvz_dim, hidden_size), 303 + i * 20
                )
                t_tensors[f"{lp}.linear_attn.in_proj_ba.weight"] = _det_bf16(
                    (2 * lin_v_heads, hidden_size), 304 + i * 20
                )
            else:
                t_tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = _det_bf16(
                    (qkv_dim, hidden_size), 303 + i * 20
                )
                t_tensors[f"{lp}.linear_attn.in_proj_z.weight"] = _det_bf16(
                    (lin_v_heads * lin_v_dim, hidden_size), 304 + i * 20
                )
                t_tensors[f"{lp}.linear_attn.in_proj_b.weight"] = _det_bf16(
                    (lin_v_heads, hidden_size), 305 + i * 20
                )
                t_tensors[f"{lp}.linear_attn.in_proj_a.weight"] = _det_bf16(
                    (lin_v_heads, hidden_size), 306 + i * 20
                )
        t_tensors.update(_ffn_or_moe(lp, 400 + i * 50))
    save_file(t_tensors, str(target_path / "model.safetensors"))

    d_tensors: Dict[str, torch.Tensor] = {
        f"{t_prefix}embed_tokens.weight": t_tensors[
            f"{t_prefix}embed_tokens.weight"
        ].clone(),
        "lm_head.weight": t_tensors["lm_head.weight"].clone(),
        "mtp.pre_fc_norm_embedding.weight": _norm_bf16(hidden_size, 701),
        "mtp.pre_fc_norm_hidden.weight": _norm_bf16(hidden_size, 702),
        "mtp.fc.weight": _det_bf16((hidden_size, 2 * hidden_size), 703),
        "mtp.norm.weight": _norm_bf16(hidden_size, 704),
        "mtp.layers.0.input_layernorm.weight": _norm_bf16(hidden_size, 705),
        "mtp.layers.0.post_attention_layernorm.weight": _norm_bf16(hidden_size, 706),
    }
    d_tensors.update(_mqa_attn("mtp.layers.0", 720))
    d_tensors.update(_ffn_or_moe("mtp.layers.0", 740))
    save_file(d_tensors, str(draft_path / "model.safetensors"))

    return SyntheticCheckpointPair(
        family=variant,
        root_dir=tmp,
        target_dir=str(target_path),
        draft_dir=str(draft_path),
        target_model_type=target_model_type,
        draft_model_type=variant,
        sp_type="mtp",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen_num_per_cycle=1,
        extra={"model_prefix": t_prefix},
    )


def build_qwen4_exp_mtp_pair(
    *,
    vocab_size: int = 128,
    hidden_size: int = 128,
    num_target_layers: int = 4,
    stacked_moe: bool = True,
) -> SyntheticCheckpointPair:
    """Build synthetic qwen4_exp + qwen4_exp_mtp checkpoints with all 31 mtp.* keys."""
    tmp = tempfile.TemporaryDirectory(prefix="e2e_qwen4_exp_mtp_")
    root = Path(tmp.name)
    target_path = root / "target"
    draft_path = root / "draft"
    target_path.mkdir(parents=True, exist_ok=True)
    draft_path.mkdir(parents=True, exist_ok=True)

    hc_count = 4
    heads = 4
    kv_heads = 1
    head_dim = 64
    n_experts = 4
    moe_inter = 64
    shared_inter = 64
    idx_heads = 2
    idx_dim = 64
    mix_rank = 32
    ngram_size = 3
    heads_per_ngram = 8
    ple_conv_kernel_size = 4
    split_ngram_parts = 4
    ple_embed_dim = hidden_size
    ple_layer_ids = [2] if num_target_layers >= 2 else [1]

    cfg: Dict[str, Any] = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "torch_dtype": "bfloat16",
        "image_token_id": 120,
        "model_type": "qwen4_exp",
        "video_token_id": 121,
        "vision_start_token_id": 122,
        "vision_end_token_id": 123,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_exp_text",
            "torch_dtype": "bfloat16",
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "num_hidden_layers": num_target_layers,
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "eos_token_id": vocab_size - 1,
            "layer_types": [
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                for i in range(num_target_layers)
            ],
            "num_experts": n_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 32,
            "hc_count": hc_count,
            "indexer_budget": 64,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": idx_dim,
            "indexer_kv_heads": 1,
            "indexer_n_heads": idx_heads,
            "ngram_size": ngram_size,
            "heads_per_ngram": heads_per_ngram,
            "ngram_vocab_size_base": 1000,
            "ple_conv_kernel_size": ple_conv_kernel_size,
            "ple_embed_dim": ple_embed_dim,
            "ple_layer_ids": ple_layer_ids,
            "split_ngram_parts": split_ngram_parts,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [4, 2, 2],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "mtp": {
                "hybrid": True,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": None,
                "num_hidden_layers": 1,
                "rope_theta": 10000,
            },
        },
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "num_position_embeddings": 64,
            "out_hidden_size": hidden_size,
            "patch_size": 16,
        },
    }
    _write_json(target_path / "config.json", cfg)
    _write_json(draft_path / "config.json", cfg)

    hc_dim = hc_count * hidden_size

    def _hc_unit(
        prefix: str, seed_off: int, with_inject: bool
    ) -> Dict[str, torch.Tensor]:
        out = {
            f"{prefix}.hc_norm.weight": _norm_bf16(hc_dim, seed_off + 1),
            f"{prefix}.input_mix_weight_down.weight": _det_bf16(
                (mix_rank, hc_dim), seed_off + 2
            ),
            f"{prefix}.input_mix_weight_up.weight": _det_bf16(
                (hc_dim, mix_rank), seed_off + 3
            ),
        }
        if with_inject:
            out[f"{prefix}.block_inject_weight.weight"] = _det_bf16(
                (hc_count, hc_dim), seed_off + 4
            )
        return out

    def _qwen4_moe(prefix: str, seed_off: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            f"{prefix}.mlp.gate.weight": _det_f32(
                (n_experts, hidden_size), seed_off + 1
            ),
            f"{prefix}.mlp.shared_expert.gate_proj.weight": _det_bf16(
                (shared_inter, hidden_size), seed_off + 2
            ),
            f"{prefix}.mlp.shared_expert.up_proj.weight": _det_bf16(
                (shared_inter, hidden_size), seed_off + 3
            ),
            f"{prefix}.mlp.shared_expert.down_proj.weight": _det_bf16(
                (hidden_size, shared_inter), seed_off + 4
            ),
            f"{prefix}.mlp.shared_expert_gate.weight": _det_bf16(
                (1, hidden_size), seed_off + 5
            ),
        }
        if stacked_moe:
            out[f"{prefix}.mlp.experts.gate_up_proj"] = _det_bf16(
                (n_experts, 2 * moe_inter, hidden_size), seed_off + 6
            )
            out[f"{prefix}.mlp.experts.down_proj"] = _det_bf16(
                (n_experts, hidden_size, moe_inter), seed_off + 7
            )
        else:
            for e in range(n_experts):
                out[f"{prefix}.mlp.experts.{e}.gate_proj.weight"] = _det_bf16(
                    (moe_inter, hidden_size), seed_off + 10 + e
                )
                out[f"{prefix}.mlp.experts.{e}.up_proj.weight"] = _det_bf16(
                    (moe_inter, hidden_size), seed_off + 20 + e
                )
                out[f"{prefix}.mlp.experts.{e}.down_proj.weight"] = _det_bf16(
                    (hidden_size, moe_inter), seed_off + 30 + e
                )
        return out

    t_tensors: Dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": _det_bf16(
            (vocab_size, hidden_size), 1
        ),
        "lm_head.weight": _det_bf16((vocab_size, hidden_size), 2),
    }
    t_tensors.update(
        _hc_unit("model.language_model.hyper_connection_mixer", 10, with_inject=False)
    )
    qkv_dim = 2 * 32 * 2 + 4 * 32
    for i in range(num_target_layers):
        lp = f"model.language_model.layers.{i}"
        t_tensors.update(_hc_unit(f"{lp}.attn_hyper_connection", 50 + i * 20, True))
        t_tensors.update(_hc_unit(f"{lp}.mlp_hyper_connection", 60 + i * 20, True))
        if (i + 1) % 4 == 0:
            t_tensors.update(
                {
                    f"{lp}.self_attn.q_proj.weight": _det_bf16(
                        (2 * heads * head_dim, hidden_size), 100 + i
                    ),
                    f"{lp}.self_attn.k_proj.weight": _det_bf16(
                        (kv_heads * head_dim, hidden_size), 110 + i
                    ),
                    f"{lp}.self_attn.v_proj.weight": _det_bf16(
                        (kv_heads * head_dim, hidden_size), 120 + i
                    ),
                    f"{lp}.self_attn.o_proj.weight": _det_bf16(
                        (hidden_size, heads * head_dim), 130 + i
                    ),
                    f"{lp}.self_attn.q_norm.weight": _norm_bf16(head_dim, 140 + i),
                    f"{lp}.self_attn.k_norm.weight": _norm_bf16(head_dim, 150 + i),
                    f"{lp}.self_attn.indexer.index_qk_proj.weight": _det_bf16(
                        ((idx_heads + 1) * idx_dim, hidden_size), 160 + i
                    ),
                    f"{lp}.self_attn.indexer.q_layernorm.weight": _norm_bf16(
                        idx_dim, 170 + i
                    ),
                    f"{lp}.self_attn.indexer.k_layernorm.weight": _norm_bf16(
                        idx_dim, 180 + i
                    ),
                }
            )
        else:
            t_tensors.update(
                {
                    f"{lp}.linear_attn.norm.weight": _norm_bf16(32, 200 + i),
                    f"{lp}.linear_attn.dt_bias": torch.zeros(
                        (4,), dtype=torch.bfloat16
                    ),
                    f"{lp}.linear_attn.conv1d.weight": _det_bf16(
                        (qkv_dim, 1, 4), 210 + i
                    ),
                    f"{lp}.linear_attn.A_log": torch.zeros((4,), dtype=torch.float32),
                    f"{lp}.linear_attn.out_proj.weight": _det_bf16(
                        (hidden_size, 4 * 32), 220 + i
                    ),
                    f"{lp}.linear_attn.in_proj_qkv.weight": _det_bf16(
                        (qkv_dim, hidden_size), 230 + i
                    ),
                    f"{lp}.linear_attn.in_proj_z.weight": _det_bf16(
                        (4 * 32, hidden_size), 240 + i
                    ),
                    f"{lp}.linear_attn.in_proj_b.weight": _det_bf16(
                        (4, hidden_size), 250 + i
                    ),
                    f"{lp}.linear_attn.in_proj_a.weight": _det_bf16(
                        (4, hidden_size), 260 + i
                    ),
                }
            )
        t_tensors.update(_qwen4_moe(lp, 300 + i * 40))

    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ple_head_dim = ple_embed_dim // ngram_heads
    head_vocab = 61
    shard_rows = math.ceil((ngram_heads * head_vocab) / split_ngram_parts)
    for layer_id in ple_layer_ids:
        ple_p = f"model.language_model.layers.{layer_id - 1}.ple"
        t_tensors.update(
            {
                f"{ple_p}.conv1d.weight": _det_bf16(
                    (hc_dim, 1, ple_conv_kernel_size), 400 + layer_id
                ),
                f"{ple_p}.key_proj.weight": _det_bf16(
                    (hc_dim, ple_embed_dim), 410 + layer_id
                ),
                f"{ple_p}.value_proj.weight": _det_bf16(
                    (hidden_size, ple_embed_dim), 420 + layer_id
                ),
                f"{ple_p}.norm_conv.weight": _norm_bf16(hc_dim, 430 + layer_id),
                f"{ple_p}.norm_key.weight": _norm_bf16(hc_dim, 440 + layer_id),
                f"{ple_p}.norm_query.weight": _norm_bf16(hc_dim, 450 + layer_id),
                f"{ple_p}.ple_embedding.layer_multipliers": torch.tensor(
                    [23703573157769, 20109073645365, 17998172635411][:ngram_size],
                    dtype=torch.int64,
                ),
                f"{ple_p}.ple_embedding.ngram_heads_offsets": (
                    torch.arange(ngram_heads, dtype=torch.int64) * head_vocab
                ),
                f"{ple_p}.ple_embedding.ngram_heads_vocab_sizes": torch.full(
                    (ngram_heads,), head_vocab, dtype=torch.int64
                ),
            }
        )
        for s in range(split_ngram_parts):
            t_tensors[f"{ple_p}.ple_embedding.ngram_embedding.shard_{s}.weight"] = (
                _det_bf16((shard_rows, ple_head_dim), 460 + layer_id * 10 + s)
            )

    save_file(t_tensors, str(target_path / "model.safetensors"))

    d_tensors: Dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": t_tensors[
            "model.language_model.embed_tokens.weight"
        ].clone(),
        "lm_head.weight": t_tensors["lm_head.weight"].clone(),
        "mtp.fc_embedding.weight": _det_bf16((hidden_size, hidden_size), 501),
        "mtp.fc_hidden.weight": _det_bf16((hidden_size, hidden_size), 502),
        "mtp.pre_fc_norm_embedding.weight": _norm_bf16(hidden_size, 503),
        "mtp.pre_fc_norm_hidden.weight": _norm_bf16(hc_dim, 504),
    }
    d_tensors.update(_hc_unit("mtp.hyper_connection_mixer", 510, with_inject=False))
    d_tensors.update(
        _hc_unit("mtp.layers.0.attn_hyper_connection", 520, with_inject=True)
    )
    d_tensors.update(
        _hc_unit("mtp.layers.0.mlp_hyper_connection", 530, with_inject=True)
    )
    d_tensors.update(
        {
            "mtp.layers.0.self_attn.q_proj.weight": _det_bf16(
                (2 * heads * head_dim, hidden_size), 540
            ),
            "mtp.layers.0.self_attn.k_proj.weight": _det_bf16(
                (kv_heads * head_dim, hidden_size), 541
            ),
            "mtp.layers.0.self_attn.v_proj.weight": _det_bf16(
                (kv_heads * head_dim, hidden_size), 542
            ),
            "mtp.layers.0.self_attn.o_proj.weight": _det_bf16(
                (hidden_size, heads * head_dim), 543
            ),
            "mtp.layers.0.self_attn.q_norm.weight": _norm_bf16(head_dim, 544),
            "mtp.layers.0.self_attn.k_norm.weight": _norm_bf16(head_dim, 545),
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": _det_bf16(
                ((idx_heads + 1) * idx_dim, hidden_size), 546
            ),
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight": _norm_bf16(
                idx_dim, 547
            ),
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight": _norm_bf16(
                idx_dim, 548
            ),
        }
    )
    d_tensors.update(_qwen4_moe("mtp.layers.0", 560))
    save_file(d_tensors, str(draft_path / "model.safetensors"))

    return SyntheticCheckpointPair(
        family="qwen4_exp_mtp",
        root_dir=tmp,
        target_dir=str(target_path),
        draft_dir=str(draft_path),
        target_model_type="qwen4_exp",
        draft_model_type="qwen4_exp_mtp",
        sp_type="mtp",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen_num_per_cycle=1,
        extra={
            "hc_count": hc_count,
            "stacked_moe": stacked_moe,
            "ple_layer_ids": ple_layer_ids,
        },
    )


def build_glm5_mtp_pair(
    *,
    layout: str = "A",  # "A" (extracted offset=0) or "B" (full offset=num_main_layers)
    vocab_size: int = 128,
    hidden_size: int = 64,
    num_main_layers: int = 2,
) -> SyntheticCheckpointPair:
    """Build synthetic glm_5 + glm_5_mtp checkpoints in Layout A or Layout B."""
    if layout not in ("A", "B"):
        raise ValueError(f"Unsupported glm_5_mtp layout: {layout!r}")

    tmp = tempfile.TemporaryDirectory(prefix=f"e2e_glm5_mtp_{layout}_")
    root = Path(tmp.name)
    target_path = root / "target"
    draft_path = root / "draft"
    target_path.mkdir(parents=True, exist_ok=True)
    draft_path.mkdir(parents=True, exist_ok=True)

    heads = 4
    q_lora = 32
    kv_lora = 32
    qk_nope = 32
    qk_rope = 32
    v_head = 32
    idx_dim = 128
    idx_heads = 2
    idx_topk = 16
    n_routed = 4
    moe_inter = 64
    inter = 64

    base_cfg: Dict[str, Any] = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_5",
        "hidden_size": hidden_size,
        "intermediate_size": inter,
        "vocab_size": vocab_size,
        "num_hidden_layers": num_main_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "q_lora_rank": q_lora,
        "kv_lora_rank": kv_lora,
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": v_head,
        "index_head_dim": idx_dim,
        "index_n_heads": idx_heads,
        "index_topk": idx_topk,
        "n_routed_experts": n_routed,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": moe_inter,
        "n_shared_experts": 1,
        "first_k_dense_replace": 0,
        "moe_layer_freq": 1,
        "routed_scaling_factor": 1.0,
        "scoring_func": "sigmoid",
        "n_group": 1,
        "topk_group": 1,
        "rms_norm_eps": 1e-6,
        "torch_dtype": "bfloat16",
        "eos_token_id": vocab_size - 1,
    }
    _write_json(target_path / "config.json", base_cfg)

    draft_cfg = dict(base_cfg)
    draft_cfg["architectures"] = ["GlmMoeDsaMtpForCausalLM"]
    draft_cfg["model_type"] = "glm_5_mtp"
    if layout == "A":
        draft_cfg["num_hidden_layers"] = 1
        mtp_idx = 0
    else:
        draft_cfg["num_hidden_layers"] = num_main_layers
        draft_cfg["num_nextn_predict_layers"] = 1
        mtp_idx = num_main_layers
    _write_json(draft_path / "config.json", draft_cfg)

    def _glm5_layer(prefix: str, seed_off: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            f"{prefix}.input_layernorm.weight": _norm_bf16(hidden_size, seed_off + 1),
            f"{prefix}.post_attention_layernorm.weight": _norm_bf16(
                hidden_size, seed_off + 2
            ),
            f"{prefix}.self_attn.q_a_proj.weight": _det_bf16(
                (q_lora, hidden_size), seed_off + 3
            ),
            f"{prefix}.self_attn.q_a_layernorm.weight": _norm_bf16(
                q_lora, seed_off + 4
            ),
            f"{prefix}.self_attn.q_b_proj.weight": _det_bf16(
                (heads * (qk_nope + qk_rope), q_lora), seed_off + 5
            ),
            f"{prefix}.self_attn.kv_a_proj_with_mqa.weight": _det_bf16(
                (kv_lora + qk_rope, hidden_size), seed_off + 6
            ),
            f"{prefix}.self_attn.kv_a_layernorm.weight": _norm_bf16(
                kv_lora, seed_off + 7
            ),
            f"{prefix}.self_attn.kv_b_proj.weight": _det_bf16(
                (heads * (qk_nope + v_head), kv_lora), seed_off + 8
            ),
            f"{prefix}.self_attn.o_proj.weight": _det_bf16(
                (hidden_size, heads * v_head), seed_off + 9
            ),
            f"{prefix}.self_attn.indexer.wq_b.weight": _det_bf16(
                (idx_heads * idx_dim, q_lora), seed_off + 10
            ),
            f"{prefix}.self_attn.indexer.wk.weight": _det_bf16(
                (idx_dim, hidden_size), seed_off + 11
            ),
            f"{prefix}.self_attn.indexer.k_norm.weight": _norm_bf16(
                idx_dim, seed_off + 12
            ),
            f"{prefix}.self_attn.indexer.k_norm.bias": torch.zeros(
                (idx_dim,), dtype=torch.bfloat16
            ),
            f"{prefix}.self_attn.indexer.weights_proj.weight": _det_f32(
                (idx_heads, hidden_size), seed_off + 13
            ),
            f"{prefix}.mlp.gate.weight": _det_f32(
                (n_routed, hidden_size), seed_off + 14
            ),
            f"{prefix}.mlp.gate.e_score_correction_bias": torch.zeros(
                (n_routed,), dtype=torch.float32
            ),
            f"{prefix}.mlp.shared_experts.gate_proj.weight": _det_bf16(
                (moe_inter, hidden_size), seed_off + 15
            ),
            f"{prefix}.mlp.shared_experts.up_proj.weight": _det_bf16(
                (moe_inter, hidden_size), seed_off + 16
            ),
            f"{prefix}.mlp.shared_experts.down_proj.weight": _det_bf16(
                (hidden_size, moe_inter), seed_off + 17
            ),
        }
        for e in range(n_routed):
            out.update(
                {
                    f"{prefix}.mlp.experts.{e}.gate_proj.weight": _det_bf16(
                        (moe_inter, hidden_size), seed_off + 20 + e
                    ),
                    f"{prefix}.mlp.experts.{e}.up_proj.weight": _det_bf16(
                        (moe_inter, hidden_size), seed_off + 30 + e
                    ),
                    f"{prefix}.mlp.experts.{e}.down_proj.weight": _det_bf16(
                        (hidden_size, moe_inter), seed_off + 40 + e
                    ),
                }
            )
        return out

    t_tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _det_bf16((vocab_size, hidden_size), 1),
        "model.norm.weight": _norm_bf16(hidden_size, 2),
        "lm_head.weight": _det_bf16((vocab_size, hidden_size), 3),
    }
    for i in range(num_main_layers):
        t_tensors.update(_glm5_layer(f"model.layers.{i}", 100 + i * 60))
    save_file(t_tensors, str(target_path / "model.safetensors"))

    lp = f"model.layers.{mtp_idx}"
    d_tensors: Dict[str, torch.Tensor] = {
        f"{lp}.shared_head.norm.weight": _norm_bf16(hidden_size, 501),
        f"{lp}.enorm.weight": _norm_bf16(hidden_size, 502),
        f"{lp}.hnorm.weight": _norm_bf16(hidden_size, 503),
        f"{lp}.eh_proj.weight": _det_bf16((hidden_size, 2 * hidden_size), 504),
    }
    if layout == "A":
        d_tensors["model.layers.0.embed_tokens.weight"] = t_tensors[
            "model.embed_tokens.weight"
        ].clone()
        d_tensors["model.layers.0.shared_head.head.weight"] = t_tensors[
            "lm_head.weight"
        ].clone()
    else:
        d_tensors["model.embed_tokens.weight"] = t_tensors[
            "model.embed_tokens.weight"
        ].clone()
        d_tensors["lm_head.weight"] = t_tensors["lm_head.weight"].clone()
    d_tensors.update(_glm5_layer(lp, 600))
    save_file(d_tensors, str(draft_path / "model.safetensors"))

    return SyntheticCheckpointPair(
        family=f"glm_5_mtp_{layout}",
        root_dir=tmp,
        target_dir=str(target_path),
        draft_dir=str(draft_path),
        target_model_type="glm_5",
        draft_model_type="glm_5_mtp",
        sp_type="mtp",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen_num_per_cycle=1,
        extra={"layout": layout, "mtp_layer_offset": mtp_idx, "index_topk": idx_topk},
    )


def build_qwen3_moe_eagle3_pair(
    *,
    vocab_size: int = 128,
    hidden_size: int = 64,
    num_draft_layers: int = 1,
) -> SyntheticCheckpointPair:
    """Build synthetic qwen_3_moe + qwen_3_moe_eagle3 checkpoints."""
    tmp = tempfile.TemporaryDirectory(prefix="e2e_qwen3_eagle3_")
    root = Path(tmp.name)
    target_path = root / "target"
    draft_path = root / "draft"
    target_path.mkdir(parents=True, exist_ok=True)
    draft_path.mkdir(parents=True, exist_ok=True)

    heads = 4
    kv_heads = 2
    head_dim = 16
    inter = 128

    target_cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": hidden_size,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_hidden_layers": 2,
        "vocab_size": vocab_size,
        "dtype": "bfloat16",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "eos_token_id": vocab_size - 1,
    }
    _write_json(target_path / "config.json", target_cfg)

    draft_cfg = {
        "architectures": ["Qwen3MoeForCausalLMEagle"],
        "model_type": "qwen_3_moe_eagle3",
        "hidden_size": hidden_size,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_hidden_layers": num_draft_layers,
        "vocab_size": vocab_size,
        "dtype": "bfloat16",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "eos_token_id": vocab_size - 1,
    }
    _write_json(draft_path / "config.json", draft_cfg)

    def _dense_qwen3_layers(n_layers: int, seed_off: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for i in range(n_layers):
            p = f"model.layers.{i}"
            out.update(
                {
                    f"{p}.input_layernorm.weight": _norm_bf16(
                        hidden_size, seed_off + i * 20 + 1
                    ),
                    f"{p}.post_attention_layernorm.weight": _norm_bf16(
                        hidden_size, seed_off + i * 20 + 2
                    ),
                    f"{p}.self_attn.q_norm.weight": _norm_bf16(
                        head_dim, seed_off + i * 20 + 3
                    ),
                    f"{p}.self_attn.k_norm.weight": _norm_bf16(
                        head_dim, seed_off + i * 20 + 4
                    ),
                    f"{p}.self_attn.q_proj.weight": _det_bf16(
                        (heads * head_dim, hidden_size), seed_off + i * 20 + 5
                    ),
                    f"{p}.self_attn.k_proj.weight": _det_bf16(
                        (kv_heads * head_dim, hidden_size), seed_off + i * 20 + 6
                    ),
                    f"{p}.self_attn.v_proj.weight": _det_bf16(
                        (kv_heads * head_dim, hidden_size), seed_off + i * 20 + 7
                    ),
                    f"{p}.self_attn.o_proj.weight": _det_bf16(
                        (hidden_size, heads * head_dim), seed_off + i * 20 + 8
                    ),
                    f"{p}.mlp.gate_proj.weight": _det_bf16(
                        (inter, hidden_size), seed_off + i * 20 + 9
                    ),
                    f"{p}.mlp.up_proj.weight": _det_bf16(
                        (inter, hidden_size), seed_off + i * 20 + 10
                    ),
                    f"{p}.mlp.down_proj.weight": _det_bf16(
                        (hidden_size, inter), seed_off + i * 20 + 11
                    ),
                }
            )
        return out

    t_tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _det_bf16((vocab_size, hidden_size), 1),
        "model.norm.weight": _norm_bf16(hidden_size, 2),
        "lm_head.weight": _det_bf16((vocab_size, hidden_size), 3),
    }
    t_tensors.update(_dense_qwen3_layers(2, 100))
    save_file(t_tensors, str(target_path / "model.safetensors"))

    d_tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": t_tensors["model.embed_tokens.weight"].clone(),
        "model.norm.weight": _norm_bf16(hidden_size, 20),
        "lm_head.weight": t_tensors["lm_head.weight"].clone(),
        "fc.weight": _det_bf16((hidden_size, 3 * hidden_size), 21),
        "model.layers.0.hidden_norm.weight": _norm_bf16(hidden_size, 22),
    }
    d_tensors.update(_dense_qwen3_layers(num_draft_layers, 500))
    save_file(d_tensors, str(draft_path / "model.safetensors"))

    return SyntheticCheckpointPair(
        family="qwen_3_moe_eagle3",
        root_dir=tmp,
        target_dir=str(target_path),
        draft_dir=str(draft_path),
        target_model_type="qwen_3",
        draft_model_type="qwen_3_moe_eagle3",
        sp_type="eagle3",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        gen_num_per_cycle=1,
        extra={"num_draft_layers": num_draft_layers},
    )
