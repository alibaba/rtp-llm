import functools
import json
import os
import struct
from typing import Any, Dict, List, Optional

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.hybrid_kv_cache import build_hybrid_kv_cache_spec_descs
from rtp_llm.models.qwen3_next.qwen3_next import (
    Qwen35Dense,
    Qwen35Moe,
    Qwen3Next,
    Qwen3NextBase,
)
from rtp_llm.models.qwen3_next.qwen3_next_weight import (
    Qwen3NextWeight,
    build_qwen35_dense_ffn_weights,
    plus_one,
)
from rtp_llm.ops import HybridAttentionType, KVCacheSpecType, RopeStyle
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, sp_id, transpose

_D2T_KEY_CANDIDATES = (
    ("mtp.d2t_map", False),
    ("d2t_map", False),
    ("model.d2t", False),
    ("d2t", True),
    ("mtp.d2t", True),
)
_FP4_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_E2M1_LUT = _FP4_E2M1_POS + tuple(-v for v in _FP4_E2M1_POS)


def _d2t_offset_to_absolute(ts: List[torch.Tensor]) -> torch.Tensor:
    """Normalize offset d2t delta table (target_id - draft_id) to int64 target token ids."""
    offsets = identity(ts).to(torch.int64)
    return offsets + torch.arange(
        offsets.numel(), dtype=offsets.dtype, device=offsets.device
    )


def _identity_int64(ts: List[torch.Tensor]) -> torch.Tensor:
    return identity(ts).to(torch.int64)


def _dequantize_mxfp4_to_bf16(
    packed: torch.Tensor, scale_u8: torch.Tensor
) -> torch.Tensor:
    """Dequantize group-32 packed MXFP4 [N, K // 2] + E8M0 scale [N, K // 32] into BF16 [N, K]."""
    if packed.dim() != 2 or scale_u8.dim() != 2:
        raise ValueError(
            f"MXFP4 lm_head expects 2D weight and scale, got {tuple(packed.shape)} and {tuple(scale_u8.shape)}"
        )
    rows, half_k = packed.shape
    k = half_k * 2
    if k % 32 != 0 or scale_u8.shape != (rows, k // 32):
        raise ValueError(
            f"Incompatible MXFP4 weight shape {tuple(packed.shape)} and scale shape {tuple(scale_u8.shape)}"
        )
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=packed.device)
    packed_u8 = packed.contiguous().view(torch.uint8)
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    codes = torch.stack((lo, hi), dim=-1).reshape(rows, k // 32, 32)
    vals = lut[codes]

    exp_i32 = scale_u8.contiguous().view(torch.uint8).to(torch.int32)
    scales = (exp_i32.clamp(1, 254) << 23).view(torch.float32)
    scales = torch.where(exp_i32 == 0, torch.full_like(scales, 2.0**-127), scales)
    scales = torch.where(exp_i32 == 255, torch.zeros_like(scales), scales)
    return (
        (vals * scales.unsqueeze(-1)).reshape(rows, k).to(torch.bfloat16).contiguous()
    )


def _dequantize_fp8_per_block_rows_to_bf16(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    row_indices: Optional[torch.Tensor],
    block_size: int = 128,
) -> torch.Tensor:
    """Slice optional rows and dequantize FP8 E4M3 blockwise/rowwise/scalar lm_head to BF16."""
    w_sel = (
        weight.index_select(0, row_indices) if row_indices is not None else weight
    ).contiguous()
    rows, cols = w_sel.shape
    s = scale_inv.to(device=w_sel.device, dtype=torch.float32)
    if s.dim() == 0 or s.numel() == 1:
        return (w_sel.to(torch.float32) * s.reshape(())).to(torch.bfloat16).contiguous()
    if s.dim() == 2 and s.shape[0] == weight.shape[0] and s.shape[1] == 1:
        s_rows = s.index_select(0, row_indices) if row_indices is not None else s
        return (w_sel.to(torch.float32) * s_rows).to(torch.bfloat16).contiguous()
    if s.dim() != 2:
        raise ValueError(f"Unsupported FP8 lm_head scale_inv shape {tuple(s.shape)}")

    if row_indices is not None:
        block_rows = (row_indices // block_size).to(torch.long)
    else:
        block_rows = (
            torch.arange(rows, device=w_sel.device, dtype=torch.long) // block_size
        )
    s_rows = s.index_select(0, block_rows)
    expanded = s_rows.repeat_interleave(block_size, dim=1)[:, :cols]
    return (w_sel.to(torch.float32) * expanded).to(torch.bfloat16).contiguous()


def _load_pruned_mtp_lm_head(
    ts: List[torch.Tensor],
    has_scale: bool,
    d2t_is_offset: bool,
    expected_draft_vocab: int,
) -> torch.Tensor:
    expected_len = 3 if has_scale else 2
    if len(ts) != expected_len:
        raise ValueError(
            f"Expected {expected_len} tensors for pruned MTP lm_head, got {len(ts)}"
        )
    raw_w = ts[0]
    raw_scale = ts[1] if has_scale else None
    raw_d2t = ts[-1]
    d2t_abs = (
        _d2t_offset_to_absolute([raw_d2t]) if d2t_is_offset else raw_d2t.to(torch.int64)
    )
    if d2t_abs.dim() != 1 or d2t_abs.numel() <= 0:
        raise ValueError(
            f"MTP d2t_map must be non-empty 1D tensor, got {tuple(d2t_abs.shape)}"
        )
    draft_vocab = d2t_abs.numel()
    if expected_draft_vocab > 0 and draft_vocab != expected_draft_vocab:
        raise ValueError(
            f"MTP d2t_map length ({draft_vocab}) != configured draft vocab_size ({expected_draft_vocab})"
        )
    if raw_w.dim() != 2:
        raise ValueError(f"MTP lm_head weight must be 2D, got {tuple(raw_w.shape)}")

    if raw_w.shape[0] == draft_vocab:
        row_idx = None
    elif raw_w.shape[0] > draft_vocab:
        row_idx = d2t_abs.to(device=raw_w.device, dtype=torch.long)
        min_id = int(row_idx.min().item())
        max_id = int(row_idx.max().item())
        if min_id < 0 or max_id >= raw_w.shape[0]:
            raise ValueError(
                f"MTP d2t_map target token id out of range [0, {raw_w.shape[0]}): [{min_id}, {max_id}]"
            )
    else:
        raise ValueError(
            f"MTP lm_head rows ({raw_w.shape[0]}) smaller than draft vocab ({draft_vocab})"
        )

    if raw_scale is not None:
        if raw_w.dtype in (torch.int8, torch.uint8):
            w_sel = (
                raw_w.index_select(0, row_idx) if row_idx is not None else raw_w
            ).contiguous()
            s_sel = (
                raw_scale.index_select(0, row_idx) if row_idx is not None else raw_scale
            ).contiguous()
            return _dequantize_mxfp4_to_bf16(w_sel, s_sel)
        if raw_w.dtype == torch.float8_e4m3fn:
            return _dequantize_fp8_per_block_rows_to_bf16(raw_w, raw_scale, row_idx)
        raise ValueError(
            f"Unsupported quantized MTP lm_head weight dtype {raw_w.dtype} with scale dtype {raw_scale.dtype}"
        )

    if row_idx is not None:
        return raw_w.index_select(0, row_idx).contiguous()
    return raw_w.contiguous()


class _PrunedMtpLmHeadWeight(AtomicWeight):
    """AtomicWeight preserving raw checkpoint dtypes until row-slicing/dequantization."""

    def _get_split_func(self):
        return sp_id

    def _load_raw_tensor(
        self,
        tensor_source: Any,
        layer_id: Optional[int],
        device: str,
        load_config: Any,
    ):
        before_merge_tensors = []
        convert_type = (
            self.data_type if self.data_type is not None else load_config.compute_dtype
        )
        for ckpt_weight in self.weights:
            name = ckpt_weight.tensor_name(layer_id)
            raw_list = tensor_source.load_tensor(name, None)
            before_merge_tensors.append(
                ckpt_weight.merge_fun([x.to(device) for x in raw_list])
            )
        after_merge_tensor = self.process_fun(before_merge_tensors).to(device)
        # Quantized inputs emit BF16 directly; unquantized float lm_head honors compute dtype.
        if convert_type is not None and len(before_merge_tensors) == 2:
            after_merge_tensor = after_merge_tensor.to(convert_type)
        return {self.name: after_merge_tensor}


def _read_safetensors_header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            return {}
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        if header_len == 0 or header_len > 64 * 1024 * 1024:
            return {}
        return json.loads(f.read(header_len).decode("utf-8"))


def _infer_draft_vocab_size_from_ckpt(ckpt_path: str) -> Optional[int]:
    cfg_path = os.path.join(ckpt_path, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        if isinstance(raw_cfg, dict):
            text_cfg = raw_cfg.get("text_config")
            for source in (text_cfg, raw_cfg):
                if isinstance(source, dict):
                    for key in ("draft_vocab_size", "mtp_vocab_size"):
                        if source.get(key) is not None:
                            return int(source[key])

    index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
    candidate_files: List[tuple[str, str]] = []
    if os.path.isfile(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map", {})
            for key, _is_offset in _D2T_KEY_CANDIDATES:
                if key in weight_map:
                    candidate_files.append(
                        (key, os.path.join(ckpt_path, weight_map[key]))
                    )
        except Exception:
            candidate_files = []
    elif os.path.isdir(ckpt_path):
        single = os.path.join(ckpt_path, "model.safetensors")
        if os.path.isfile(single):
            candidate_files = [(key, single) for key, _ in _D2T_KEY_CANDIDATES]

    for key, shard_path in candidate_files:
        if not os.path.isfile(shard_path):
            continue
        try:
            header = _read_safetensors_header(shard_path)
            meta = header.get(key)
            if isinstance(meta, dict) and meta.get("shape"):
                return int(meta["shape"][0])
        except Exception:
            continue
    return None


class Qwen3NextMTPWeight(Qwen3NextWeight):
    def __init__(self, *args: List[Any], **kwargs: Dict[str, Any]):
        super().__init__(*args, **kwargs)
        self.prefix = "mtp."
        self.model_prefix = "model."
        self._d2t_ckpt_name: Optional[str] = None
        self._d2t_is_offset: bool = False
        self._lm_head_ckpt_name: str = "lm_head.weight"
        self._lm_head_scale_ckpt_name: Optional[str] = None

    def _process_meta(self, meta_dicts: Any, weight_keys: Any):
        super()._process_meta(meta_dicts, weight_keys)
        self._d2t_ckpt_name = None
        self._d2t_is_offset = False
        for candidate, is_offset in _D2T_KEY_CANDIDATES:
            if candidate in weight_keys:
                self._d2t_ckpt_name = candidate
                self._d2t_is_offset = is_offset
                break

        if "mtp.lm_head.weight" in weight_keys:
            self._lm_head_ckpt_name = "mtp.lm_head.weight"
        elif "lm_head.weight" in weight_keys:
            self._lm_head_ckpt_name = "lm_head.weight"
        elif self._d2t_ckpt_name is not None and getattr(
            self, "_tie_word_embeddings", False
        ):
            self._lm_head_ckpt_name = self.model_prefix + "embed_tokens.weight"
        else:
            self._lm_head_ckpt_name = "lm_head.weight"

        lm_prefix = (
            self._lm_head_ckpt_name[: -len(".weight")]
            if self._lm_head_ckpt_name.endswith(".weight")
            else self._lm_head_ckpt_name
        )
        if f"{lm_prefix}.weight_scale_inv" in weight_keys:
            self._lm_head_scale_ckpt_name = f"{lm_prefix}.weight_scale_inv"
        elif f"{lm_prefix}.weight_scale" in weight_keys:
            self._lm_head_scale_ckpt_name = f"{lm_prefix}.weight_scale"
        else:
            self._lm_head_scale_ckpt_name = None

    def _fix_tie_lm_head(self, origin_weight_info: ModelWeightInfo) -> ModelWeightInfo:
        if self._d2t_ckpt_name is not None:
            return origin_weight_info
        return super()._fix_tie_lm_head(origin_weight_info)

    def _build_lm_head_weight(self) -> AtomicWeight:
        if self._d2t_ckpt_name is None:
            return AtomicWeight(
                W.lm_head,
                [CkptWeightInfo(self._lm_head_ckpt_name, identity)],
                identity,
            )
        ckpt_infos = [CkptWeightInfo(self._lm_head_ckpt_name, identity)]
        has_scale = self._lm_head_scale_ckpt_name is not None
        if has_scale:
            ckpt_infos.append(CkptWeightInfo(self._lm_head_scale_ckpt_name, identity))
        ckpt_infos.append(CkptWeightInfo(self._d2t_ckpt_name, identity))
        expected_draft_vocab = int(getattr(self.model_config, "vocab_size", 0) or 0)
        return _PrunedMtpLmHeadWeight(
            W.lm_head,
            ckpt_infos,
            functools.partial(
                _load_pruned_mtp_lm_head,
                has_scale=has_scale,
                d2t_is_offset=self._d2t_is_offset,
                expected_draft_vocab=expected_draft_vocab,
            ),
        )

    def _get_weight_info(self):
        weights: List[WeightModule] = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo(self.model_prefix + "embed_tokens.weight", identity)],
                identity,
            ),
            self._build_lm_head_weight(),
            AtomicWeight(
                W.multi_tokens_predict_enorm,
                [
                    CkptWeightInfo(
                        self.prefix + "pre_fc_norm_embedding.weight", plus_one
                    )
                ],
                identity,
            ),
            AtomicWeight(
                W.multi_tokens_predict_hnorm,
                [CkptWeightInfo(self.prefix + "pre_fc_norm_hidden.weight", plus_one)],
                identity,
            ),
            AtomicWeight(
                W.multi_tokens_predict_eh_proj,
                [CkptWeightInfo(self.prefix + "fc.weight", identity)],
                transpose,
            ),
            AtomicWeight(
                W.final_ln_gamma,
                [CkptWeightInfo(self.prefix + "norm.weight", plus_one)],
                identity,
            ),
        ]
        if self._d2t_ckpt_name is not None:
            d2t_transform = (
                _d2t_offset_to_absolute if self._d2t_is_offset else _identity_int64
            )
            weights.append(
                AtomicWeight(
                    W.multi_tokens_predict_d2t_map,
                    [CkptWeightInfo(self._d2t_ckpt_name, identity)],
                    d2t_transform,
                    data_type=torch.int64,
                )
            )

        all_layer_weights: List[List[WeightModule]] = []
        for _ in range(self._num_layers):
            layer_weights: List[WeightModule] = []
            layer_weights.extend(self._create_mqa_weight())
            layer_weights.extend(self._create_ffn_weight())
            layer_weights.extend(self._create_layer_norm_weight())
            all_layer_weights.append(layer_weights)

        return ModelWeightInfo(
            layer_weights=all_layer_weights,
            weights=weights,
        )


class Qwen35MoeMTPWeight(Qwen3NextMTPWeight):
    def __init__(self, *args: List[Any], **kwargs: Dict[str, Any]):
        super().__init__(*args, **kwargs)
        self.model_prefix = "model.language_model."


class Qwen35DenseMTPWeight(Qwen35MoeMTPWeight):
    def _create_ffn_weight(self) -> List[WeightModule]:
        return build_qwen35_dense_ffn_weights(
            self.prefix, self._align_size, self.ffn_config
        )


def _ckpt_has_weight_key(ckpt_path: Optional[str], weight_key: str) -> bool:
    if not ckpt_path or not os.path.isdir(ckpt_path):
        return False
    index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map", {})
            return weight_key in weight_map
        except Exception:
            return False
    single = os.path.join(ckpt_path, "model.safetensors")
    if os.path.isfile(single):
        try:
            return weight_key in _read_safetensors_header(single)
        except Exception:
            return False
    return False


class Qwen3NextMTPMixin:
    _mtp_moe_layer_index = (0,)
    _mtp_use_base_rope = False

    def support_pp(self) -> bool:
        return False

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model: Qwen3NextBase, draft_model_config: ModelConfig
    ) -> tuple[str, ...]:
        """Borrow shared target embedding and lm_head tensors when semantically compatible."""
        if not isinstance(target_model, Qwen3NextBase) or isinstance(
            target_model, Qwen3NextMTPMixin
        ):
            raise TypeError("Qwen3Next MTP requires a Qwen3NextBase target owner")
        if target_model.weight is None:
            return ()

        target_config = target_model.model_config
        if int(getattr(draft_model_config, "hidden_size", 0)) != int(
            getattr(target_config, "hidden_size", -1)
        ):
            return ()
        if getattr(draft_model_config, "data_type", None) != getattr(
            target_config, "data_type", None
        ):
            return ()

        def _target_has_global_weight(name: str) -> bool:
            get_global = getattr(target_model.weight, "get_global_weight_or_none", None)
            if callable(get_global):
                return get_global(name) is not None
            global_weights = getattr(target_model.weight, "global_weights", None)
            if isinstance(global_weights, dict):
                return name in global_weights
            return True

        draft_ckpt = getattr(draft_model_config, "ckpt_path", None)
        names: list[str] = []
        draft_input_vocab = int(
            getattr(draft_model_config, "input_vocab_size", 0)
            or getattr(draft_model_config, "vocab_size", 0)
        )
        if (
            draft_input_vocab == int(getattr(target_config, "vocab_size", -1))
            and _target_has_global_weight(W.embedding)
            and not _ckpt_has_weight_key(draft_ckpt, "mtp.embed_tokens.weight")
        ):
            names.append(W.embedding)

        if (
            int(getattr(draft_model_config, "vocab_size", -1))
            == int(getattr(target_config, "vocab_size", -2))
            and not bool(getattr(target_config, "enable_output_vocab_pruning", False))
            and not bool(
                getattr(draft_model_config, "enable_output_vocab_pruning", False)
            )
            and bool(getattr(target_config, "lm_head_replicated", False))
            == bool(getattr(draft_model_config, "lm_head_replicated", False))
            and bool(getattr(target_config, "enable_fp32_lm_head", False))
            == bool(getattr(draft_model_config, "enable_fp32_lm_head", False))
            and _target_has_global_weight(W.lm_head)
            and not _ckpt_has_weight_key(draft_ckpt, "mtp.lm_head.weight")
        ):
            names.append(W.lm_head)

        return tuple(names)

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        draft_vocab_size = _infer_draft_vocab_size_from_ckpt(ckpt_path)
        if (
            draft_vocab_size is not None
            and draft_vocab_size > 0
            and draft_vocab_size != int(config.vocab_size)
        ):
            config.input_vocab_size = int(config.vocab_size)
            config.vocab_size = int(draft_vocab_size)
            config.lm_head_replicated = True
            # Keep pruned draft lm_head in BF16 by default (enables W4A8_MXFP4 & fast BF16 GEMM)
            # unless the caller explicitly enables enable_fp32_lm_head via CLI/args.
            config.enable_fp32_lm_head = False
        # MTP layers always use full MQA, even when the target layer at the same
        # index uses linear attention.
        config.hybrid_attention_config.hybrid_attention_types = [
            HybridAttentionType.NONE
        ]
        # MTP has no recurrent-state pool, even when the target model supports
        # reclaim. Its shared KV-cache options must not imply that capability.
        config.linear_attention_config.supports_history_state_reclaim = False
        config.moe_layer_index = list(cls._mtp_moe_layer_index)
        config.num_layers = 1
        config.is_mtp = True
        if cls._mtp_use_base_rope:
            # Draft MTP consumes text tokens only. Plain RoPE keeps the
            # PyFlashinfer prefill CUDA graph implementation eligible.
            config.attn_config.rope_config.style = RopeStyle.Base
        return config

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        model_config.kv_cache_spec_descs = build_hybrid_kv_cache_spec_descs(
            [HybridAttentionType.NONE],
            KVCacheSpecType.MHA,
        )

    def _create_python_model(self) -> Optional[Any]:
        from rtp_llm.models_py.model_desc.qwen3_next_mtp import Qwen3NextMTPModel

        model_config = self.model_config
        parallelism_config = self.parallelism_config
        fmha_config = self.fmha_config
        py_hw_kernel_config = self.hw_kernel_config
        moe_config = self.moe_config
        self.py_model = Qwen3NextMTPModel(
            model_config,
            parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            moe_config=moe_config,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )


class Qwen3NextMTP(Qwen3NextMTPMixin, Qwen3Next):
    @staticmethod
    def get_weight_cls():
        return Qwen3NextMTPWeight


class Qwen35MoeMTP(Qwen3NextMTPMixin, Qwen35Moe):
    _mtp_use_base_rope = True

    @staticmethod
    def get_weight_cls():
        return Qwen35MoeMTPWeight


class Qwen35DenseMTP(Qwen3NextMTPMixin, Qwen35Dense):
    _mtp_moe_layer_index = ()
    _mtp_use_base_rope = True

    @staticmethod
    def get_weight_cls():
        return Qwen35DenseMTPWeight


register_model("qwen3_next_mtp", Qwen3NextMTP, ["Qwen3NextMTPForCausalLM"])
register_model("qwen35_moe_mtp", Qwen35MoeMTP, ["Qwen35MoeMTPForCausalLM"])
register_model("qwen35_dense_mtp", Qwen35DenseMTP)
