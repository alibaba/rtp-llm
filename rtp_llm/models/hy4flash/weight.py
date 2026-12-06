"""Hy4-flash weight descriptors (checkpoint name mapping).

Checkpoint: tencent/Hy4-flash-FP8 @ HF pin 003107fa
(``model.safetensors.index.json``, 1964 tensors).  Prefix convention is the
DeepSeek-V3 one (``model.layers.{i}....``), so the MLA core and the router
gate reuse the generic ``mla_*`` / ``attn_*`` / ``moe_*`` W keys — including
their per-block FP8 loader support (``.weight_scale_inv`` scales, e4m3
128x128) and TP split strategies.  Hy4-specific tensors use the ``hy4.*``
W namespace.

Per-layer heterogeneity (from ``layer_types`` / ``mlp_layer_types`` /
``engram_layer_ids`` in config.hy4_config):
  * indexed layers carry the compressed Lightning indexer tensors;
  * head counts differ per layer type (32 indexed / 64 sliding), so every
    attention AtomicWeight's MlaConfig is built per layer;
  * layer 0 is dense FFN, the rest l-MoE;
  * Engram layers (0-based 1/11/21/31) load their hash tables + projections
    host-side in the module layer (dsv41 precedent) and are NOT declared
    here; the loader tolerates the undeclared checkpoint keys.
"""

import functools
from typing import List, Optional, Tuple

import torch

from rtp_llm.model_loader.attn_weight import MlaAttnAtomicWeight, MlaConfig
from rtp_llm.model_loader.ffn_weight import (
    FfnAtomicWeight,
    FfnConfig,
    MoeAtomicWeight,
    MoeConfig,
)
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.deepseek_v2 import DeepSeekV2Weight
from rtp_llm.models.hy4flash.nvfp4_weight import (
    Hy4Nvfp4MoeWeight,
    Hy4OnlineFp8BlockWeight,
    is_hy4_hybrid_fp8,
    is_hy4_nvfp4_moe,
)
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    identity,
    stack_,
    stack_moe_w1,
    transpose_slice_k,
    zeros,
)

# Legacy ``deepseek_sparse_attention`` spelling from the checkpoint maps onto
# the reference ``indexed_attention`` layer type.  Lives here (not in desc.py)
# so weight.py never imports desc.py and the package import graph stays a DAG.
_INDEXED_SPELINGS = ("indexed_attention", "deepseek_sparse_attention", "full")
_SLIDING_SPELINGS = ("sliding_attention", "sliding")


def _dequant_block_fp8_2d(
    kernel: torch.Tensor, scale: torch.Tensor, block_size: int = 128
) -> torch.Tensor:
    """Dequantize 2-D block-128 FP8 kernel [R, C] + scale [ceil(R/128), ceil(C/128)]."""
    rows, cols = kernel.shape
    s = scale.float()
    s = s.repeat_interleave(block_size, dim=0)[:rows]
    s = s.repeat_interleave(block_size, dim=1)[:, :cols]
    return (kernel.float() * s).to(torch.bfloat16)


def _hy4_kv_slice_v(
    ts: List[torch.Tensor],
    head_num: int,
    nope_head_dim: int,
    v_head_dim: int,
    lora_rank: int,
) -> torch.Tensor:
    """kv_b VALUE slice in the hy4 module contract [H, v, lora].

    The shared dsv3 ``transpose_slice_v`` ends with ``transpose(0, 1)``,
    emitting [H, lora, v]; the hy4 module consumes ``vc`` as [H, v, lora]
    (attention.py re-VIEWS the flat bytes — a silent scramble when the
    layouts disagree; the E2E-numerics hunt C1, the deterministic-garbage
    root cause: keys stayed bit-correct, values scrambled on every layer).
    ``permute(1, 2, 0)`` is bit-identical to the module tests' direct-read
    layout. Applied to the target AND the DFLY draft twin.
    """
    t = ts[0]
    t = t.transpose(0, 1).view(lora_rank, head_num, nope_head_dim + v_head_dim)
    return t[:, :, nope_head_dim:].permute(1, 2, 0).contiguous()


def _hy4_dequant_kv_slice_k(
    ts: List[torch.Tensor],
    head_num: int,
    nope_head_dim: int,
    v_head_dim: int,
    lora_rank: int,
) -> torch.Tensor:
    """Dequantize block-128 FP8 kv_b_proj BEFORE slicing kc [H, nope, lora]."""
    w = _dequant_block_fp8_2d(ts[0], ts[1])
    return transpose_slice_k(
        [w],
        head_num=head_num,
        nope_head_dim=nope_head_dim,
        v_head_dim=v_head_dim,
        lora_rank=lora_rank,
    )


def _hy4_dequant_kv_slice_v(
    ts: List[torch.Tensor],
    head_num: int,
    nope_head_dim: int,
    v_head_dim: int,
    lora_rank: int,
) -> torch.Tensor:
    """Dequantize block-128 FP8 kv_b_proj BEFORE slicing vc [H, v, lora]."""
    w = _dequant_block_fp8_2d(ts[0], ts[1])
    return _hy4_kv_slice_v(
        [w],
        head_num=head_num,
        nope_head_dim=nope_head_dim,
        v_head_dim=v_head_dim,
        lora_rank=lora_rank,
    )


class _Hy4DequantKvBAtomicWeight(MlaAttnAtomicWeight):
    """Load block-128 FP8 kv_b_proj + F32 scale, dequantizing before slicing.

    Every FP8 e4m3 value converts to BF16 without precision loss, while the
    companion block scale is loaded explicitly in FP32 so scale precision is
    preserved across the block-128 expansion before kc/vc head slicing.
    """

    def _load_raw_tensor(
        self,
        tensor_source,
        layer_id: Optional[int],
        device: str,
        load_config,
    ):
        convert_type = (
            self.data_type if self.data_type is not None else load_config.compute_dtype
        )
        w_info, s_info = self.weights
        w_name = w_info.tensor_name(layer_id)
        s_name = s_info.tensor_name(layer_id)
        w_tensor = w_info.merge_fun(
            [x.to(device) for x in tensor_source.load_tensor(w_name, convert_type)]
        )
        s_tensor = s_info.merge_fun(
            [x.to(device) for x in tensor_source.load_tensor(s_name, torch.float32)]
        )
        out = self.process_fun([w_tensor, s_tensor]).to(device).to(convert_type)
        return {self.name: out}


def _layer_type(layer_types: list, layer_idx: int) -> str:
    name = str(layer_types[layer_idx])
    if name in _INDEXED_SPELINGS:
        return "indexed_attention"
    if name in _SLIDING_SPELINGS:
        return "sliding_attention"
    raise ValueError(f"hy_v4_flash: unknown layer_types[{layer_idx}] = {name!r}")


class Hy4FlashWeight(DeepSeekV2Weight):
    """Hy4 / Hy4-flash weight info (target model)."""

    def _process_meta(self, meta_dict, weight_keys):  # type: ignore[override]
        super()._process_meta(meta_dict, weight_keys)
        # q_a_layernorm presence flips q_use_lora in the base class; Hy4
        # always has the q_lora path.
        self.q_use_lora = True
        hy4 = dict(self.model_config.hy4_config or {})

        def _h(key: str, default=None):
            return hy4[key] if key in hy4 else default

        layer_types = _h("layer_types") or ["sliding_attention"] * self._num_layers
        self._hy4 = hy4
        self._weight_keys = set(weight_keys or ())
        self._is_indexed = [
            _layer_type(layer_types, idx) == "indexed_attention"
            for idx in range(self._num_layers)
        ]
        raw_indexer_types = _h("indexer_types")
        if raw_indexer_types:
            self._has_own_indexer = [
                self._is_indexed[idx]
                and (
                    idx >= len(raw_indexer_types)
                    or str(raw_indexer_types[idx]) == "full"
                )
                for idx in range(self._num_layers)
            ]
        else:
            self._has_own_indexer = list(self._is_indexed)
        self._swa_head_num = int(_h("swa_num_attention_heads", 0)) or None
        engram_ids = [int(x) - 1 for x in (_h("engram_layer_ids") or [])]
        self._engram_layer_ids = [
            idx for idx in engram_ids if 0 <= idx < self._num_layers
        ]
        key_set = set(self._weight_keys)
        if any(
            k.endswith(".weight_scale") and f"{k}_2" not in key_set
            for k in self._weight_keys
        ):
            self._scale_suffix = ".weight_scale"
        elif any(
            k.endswith(".weight_scale_inv") or k.endswith("_scale_inv")
            for k in self._weight_keys
        ):
            self._scale_suffix = ".weight_scale_inv"
        else:
            qc = _h("quantization_config")
            quant_method = (
                (qc["quant_method"] if "quant_method" in qc else "")
                if type(qc) is dict
                else ""
            )
            is_ct = str(quant_method).lower() == "compressed-tensors"
            self._scale_suffix = ".weight_scale" if is_ct else ".weight_scale_inv"

        # Compressed Lightning indexer (Hy4-flash) vs token-level DSA (Hy4).
        if any("compressed_indexer" in k for k in self._weight_keys):
            self._use_compressed_indexer = True
        elif any(".self_attn.indexer." in k for k in self._weight_keys):
            self._use_compressed_indexer = False
        elif "use_compressed_indexer" in hy4:
            self._use_compressed_indexer = bool(hy4["use_compressed_indexer"])
        else:
            self._use_compressed_indexer = any(
                k in hy4
                for k in (
                    "compressed_indexer_compress_ratio",
                    "compressed_indexer_group_topk",
                    "compressed_indexer_num_attention_heads",
                    "compressed_indexer_head_dim",
                )
            )

        # Split per-expert MoE (Hy4-FP8: mlp.experts.{E}.{gate,up,down}_proj)
        # vs stacked 3D experts (Hy4-flash-FP8: mlp.experts.gate_up_proj).
        if any(".mlp.experts.0." in k for k in self._weight_keys):
            self._split_experts = True
        elif any(".mlp.experts.gate_up_proj" in k for k in self._weight_keys):
            self._split_experts = False
        else:
            self._split_experts = not self._use_compressed_indexer and not int(
                _h("routed_expert_hidden_size") or 0
            )
        has_backbone_full_keys = any(
            ".self_attn.o_proj.weight" in k and ".dfly_layers." not in k
            for k in self._weight_keys
        )
        self._has_backbone_full_keys = has_backbone_full_keys

        # Sandwich norms (post_proj_norm, post_fc2_norm, combine_output_norm):
        # present in Hy4-flash, absent in Hy4-FP8.
        if any(
            (
                "post_proj_norm" in k
                or "post_fc2_norm" in k
                or "combine_output_norm" in k
            )
            and ".dfly_layers." not in k
            for k in self._weight_keys
        ):
            self._has_sandwich_norm = True
        elif has_backbone_full_keys:
            self._has_sandwich_norm = False
        elif "sandwich_norm" in hy4:
            self._has_sandwich_norm = bool(hy4["sandwich_norm"])
        else:
            self._has_sandwich_norm = (
                str(_h("model_type") or "") == "hy_v4_flash"
                or self._use_compressed_indexer
            )
        if any("routed_expert_down_proj" in k for k in self._weight_keys):
            self._has_routed_latent = True
        elif has_backbone_full_keys:
            self._has_routed_latent = False
        else:
            self._has_routed_latent = bool(
                int(_h("routed_expert_hidden_size") or 0) > 0
            )
        if any(
            f".self_attn.q_b_proj{self._scale_suffix}" in k and ".dfly_layers." not in k
            for k in self._weight_keys
        ):
            self._has_q_b_scale = True
        elif has_backbone_full_keys:
            self._has_q_b_scale = False
        else:
            self._has_q_b_scale = self._scale_suffix == ".weight_scale_inv"

        # MoE FP8 scales presence (split per-expert and stacked 3D layouts).
        if self._split_experts:
            if any(
                f".mlp.experts.0.gate_proj{self._scale_suffix}" in k
                for k in self._weight_keys
            ):
                self._has_fp8_moe = True
            elif any(".mlp.experts.0.gate_proj.weight" in k for k in self._weight_keys):
                self._has_fp8_moe = False
            else:
                self._has_fp8_moe = True
        else:
            if any(
                ".mlp.experts.gate_up_proj_scale_inv" in k for k in self._weight_keys
            ):
                self._has_fp8_moe = True
            elif any(".mlp.experts.gate_up_proj" in k for k in self._weight_keys):
                self._has_fp8_moe = False
            else:
                self._has_fp8_moe = True
        self._nvfp4_moe = is_hy4_nvfp4_moe(self._quant_config)
        self._hybrid_fp8 = is_hy4_hybrid_fp8(self._quant_config)
        if any(
            k.endswith(".weight_scale_2") and ".mlp.experts." in k
            for k in self._weight_keys
        ):
            self._has_nvfp4_moe = True
        elif self._weight_keys:
            self._has_nvfp4_moe = False
        else:
            self._has_nvfp4_moe = bool(
                self._nvfp4_moe and self._quant_config.is_quanted()
            )
        self._has_kv_b_scale = any(
            f".self_attn.kv_b_proj{self._scale_suffix}" in k
            and ".dfly_layers." not in k
            for k in self._weight_keys
        )

    def _linear_group(
        self,
        atomic_cls,
        weight_name: str,
        ckpt_rel: str,
        scale_name: str,
        has_scale: bool,
        config=None,
    ) -> List[WeightModule]:
        ckpt_w = [CkptWeightInfo(self._key(ckpt_rel), identity)]
        kw = {"config": config} if config is not None else {}
        stem = ckpt_rel[:-7] if ckpt_rel.endswith(".weight") else ckpt_rel
        scale_rel = f"{stem}{self._scale_suffix}"
        if self._hybrid_fp8:
            return [
                Hy4OnlineFp8BlockWeight(
                    atomic_cls(weight_name, ckpt_w, identity, **kw),
                    scale_name=scale_name,
                    quant_config=self._quant_config,
                    scale_ckpt_name=self._key(scale_rel) if has_scale else None,
                )
            ]
        out: List[WeightModule] = [
            atomic_cls(
                weight_name,
                ckpt_w,
                identity,
                data_type=torch.float8_e4m3fn if has_scale else None,
                **kw,
            )
        ]
        if has_scale:
            out.append(
                AtomicWeight(
                    scale_name,
                    [CkptWeightInfo(self._key(scale_rel), identity)],
                    identity,
                    data_type=torch.float32,
                )
            )
        return out

    def _build_kv_bc(
        self, cfg: MlaConfig, head_num: int, use_dequant_scale: bool
    ) -> Tuple[WeightModule, WeightModule]:
        dim_kw = dict(
            head_num=head_num,
            nope_head_dim=self.nope_head_dim,
            v_head_dim=self.v_head_dim,
            lora_rank=self.kv_lora_rank,
        )
        if use_dequant_scale:
            infos = [
                CkptWeightInfo(self._key("self_attn.kv_b_proj.weight"), identity),
                CkptWeightInfo(
                    self._key(f"self_attn.kv_b_proj{self._scale_suffix}"), identity
                ),
            ]
            return (
                _Hy4DequantKvBAtomicWeight(
                    W.hy4_kv_kc,
                    infos,
                    functools.partial(_hy4_dequant_kv_slice_k, **dim_kw),
                    config=cfg,
                ),
                _Hy4DequantKvBAtomicWeight(
                    W.hy4_kv_vc,
                    infos,
                    functools.partial(_hy4_dequant_kv_slice_v, **dim_kw),
                    config=cfg,
                ),
            )
        info = [CkptWeightInfo(self._key("self_attn.kv_b_proj.weight"), identity)]
        return (
            MlaAttnAtomicWeight(
                W.hy4_kv_kc,
                info,
                functools.partial(transpose_slice_k, **dim_kw),
                config=cfg,
            ),
            MlaAttnAtomicWeight(
                W.hy4_kv_vc,
                info,
                functools.partial(_hy4_kv_slice_v, **dim_kw),
                config=cfg,
            ),
        )

    def _head_num_for(self, layer_id: int) -> int:
        if self._is_indexed[layer_id]:
            return self._head_num
        return self._swa_head_num or self._head_num

    def _mla_cfg(self, layer_id: int) -> MlaConfig:
        return MlaConfig(
            head_num=self._head_num_for(layer_id),
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            ope_head_dim=self.nope_head_dim,
            v_head_dim=self.v_head_dim,
            use_mla=True,
            q_use_lora=True,
        )

    def _key(self, suffix: str) -> str:
        return f"model.layers.{{i}}.{suffix}"

    def _build_hc(self, layer_id: int) -> List[WeightModule]:
        cfg = self._mla_cfg(layer_id)
        entries = (
            (W.hy4_hc_attn_fn, "hc_attn_layer.hc_pre.hc_fn"),
            (W.hy4_hc_attn_base, "hc_attn_layer.hc_pre.hc_base"),
            (W.hy4_hc_attn_scale, "hc_attn_layer.hc_pre.hc_scale"),
            (W.hy4_hc_ffn_fn, "hc_mlp_layer.hc_pre.hc_fn"),
            (W.hy4_hc_ffn_base, "hc_mlp_layer.hc_pre.hc_base"),
            (W.hy4_hc_ffn_scale, "hc_mlp_layer.hc_pre.hc_scale"),
        )
        return [
            MlaAttnAtomicWeight(
                weight_name,
                [CkptWeightInfo(self._key(suffix), identity)],
                identity,
                config=cfg,
                data_type=torch.float32,
            )
            for weight_name, suffix in entries
        ]

    def _build_indexer(self, layer_id: int) -> List[WeightModule]:
        cfg = self._mla_cfg(layer_id)
        if not self._use_compressed_indexer:
            # Token-level DSA indexer (Hy4-FP8): BF16 wq_b, wk, k_norm.{w,b},
            # weights_proj on full-indexer layers only.
            entries = (
                (W.hy4_indexer_wq, "self_attn.indexer.wq_b.weight"),
                (W.hy4_indexer_wk, "self_attn.indexer.wk.weight"),
                (W.hy4_indexer_key_norm, "self_attn.indexer.k_norm.weight"),
                (W.hy4_indexer_key_norm_b, "self_attn.indexer.k_norm.bias"),
                (W.hy4_indexer_head_w, "self_attn.indexer.weights_proj.weight"),
            )
            return [
                MlaAttnAtomicWeight(
                    weight_name,
                    [CkptWeightInfo(self._key(suffix), identity)],
                    identity,
                    config=cfg,
                )
                for weight_name, suffix in entries
            ]
        # key_value / key_gate projections are F32 in the checkpoint and in
        # the REF's _keep_in_fp32_modules_strict (modeling_hy_v4_flash.py):
        # a bf16 interior loses the ordering of the 4-slot gated-softmax
        # near-ties and flips which token groups a query recalls — a
        # SILENT fidelity break for exactly the >2048-context regime the
        # compressed indexer exists for. key_norm is NOT in the REF strict
        # list (the REF itself loads it bf16) — the default dtype there is
        # REF-equivalent (branch review P1).
        entries = (
            (W.hy4_indexer_wq, "self_attn.compressed_indexer.query_projection.weight"),
            (
                W.hy4_indexer_head_w,
                "self_attn.compressed_indexer.head_weight_projection.weight",
            ),
            (
                W.hy4_indexer_wk,
                "self_attn.compressed_indexer.token_key_projection.weight",
            ),
            (
                W.hy4_indexer_token_norm,
                "self_attn.compressed_indexer.token_key_norm.weight",
            ),
            (W.hy4_indexer_key_norm, "self_attn.compressed_indexer.key_norm.weight"),
        )
        weights = [
            MlaAttnAtomicWeight(
                weight_name,
                [CkptWeightInfo(self._key(suffix), identity)],
                identity,
                config=cfg,
            )
            for weight_name, suffix in entries
        ]
        weights.extend(
            [
                MlaAttnAtomicWeight(
                    W.hy4_indexer_ape,
                    [
                        CkptWeightInfo(
                            self._key("self_attn.compressed_indexer.intra_group_ape"),
                            identity,
                        )
                    ],
                    identity,
                    config=cfg,
                    data_type=torch.float32,
                ),
                MlaAttnAtomicWeight(
                    W.hy4_indexer_kv_proj,
                    [
                        CkptWeightInfo(
                            self._key(
                                "self_attn.compressed_indexer.key_value_projection.weight"
                            ),
                            identity,
                        )
                    ],
                    identity,
                    config=cfg,
                    data_type=torch.float32,
                ),
                MlaAttnAtomicWeight(
                    W.hy4_indexer_kgate,
                    [
                        CkptWeightInfo(
                            self._key(
                                "self_attn.compressed_indexer.key_gate_projection.weight"
                            ),
                            identity,
                        )
                    ],
                    identity,
                    config=cfg,
                    data_type=torch.float32,
                ),
            ]
        )
        return weights

    def _has_layer_scale(self, layer_id: int, proj: str, default: bool) -> bool:
        if layer_id == 0:
            return False
        if self._has_backbone_full_keys:
            return (
                f"model.layers.{layer_id}.self_attn.{proj}{self._scale_suffix}"
                in self._weight_keys
            )
        return default

    def _build_attn(self, layer_id: int) -> List[WeightModule]:
        cfg = self._mla_cfg(layer_id)
        head_num = self._head_num_for(layer_id)
        kv_kc_weight, kv_vc_weight = self._build_kv_bc(
            cfg, head_num, self._has_kv_b_scale
        )
        weights: List[WeightModule] = []
        weights.extend(
            self._linear_group(
                MlaAttnAtomicWeight,
                W.hy4_q_a_w,
                "self_attn.q_a_proj.weight",
                W.hy4_q_a_s,
                self._hybrid_fp8 and self._has_layer_scale(layer_id, "q_a_proj", False),
                cfg,
            )
        )
        weights.append(
            MlaAttnAtomicWeight(
                W.mla_q_a_ln_gamma,
                [CkptWeightInfo(self._key("self_attn.q_a_layernorm.weight"), identity)],
                identity,
                config=cfg,
            )
        )
        weights.extend(
            self._linear_group(
                MlaAttnAtomicWeight,
                W.hy4_q_b_w,
                "self_attn.q_b_proj.weight",
                W.hy4_q_b_s,
                self._has_layer_scale(layer_id, "q_b_proj", self._has_q_b_scale),
                cfg,
            )
        )
        weights.extend(
            self._linear_group(
                MlaAttnAtomicWeight,
                W.hy4_kv_a_w,
                "self_attn.kv_a_proj_with_mqa.weight",
                W.hy4_kv_a_s,
                self._hybrid_fp8
                and self._has_layer_scale(layer_id, "kv_a_proj_with_mqa", False),
                cfg,
            )
        )
        weights.append(
            MlaAttnAtomicWeight(
                W.mla_kv_a_ln_gamma,
                [
                    CkptWeightInfo(
                        self._key("self_attn.kv_a_layernorm.weight"), identity
                    )
                ],
                identity,
                config=cfg,
            )
        )
        weights.extend([kv_kc_weight, kv_vc_weight])
        weights.extend(
            self._linear_group(
                MlaAttnAtomicWeight,
                W.hy4_gate_w,
                "self_attn.linear_gate.weight",
                W.hy4_gate_s,
                self._has_layer_scale(layer_id, "linear_gate", True),
                cfg,
            )
        )
        weights.extend(
            self._linear_group(
                MlaAttnAtomicWeight,
                W.hy4_o_w,
                "self_attn.o_proj.weight",
                W.hy4_o_s,
                self._has_layer_scale(layer_id, "o_proj", True),
                cfg,
            )
        )
        if self._has_sandwich_norm:
            weights.append(
                MlaAttnAtomicWeight(
                    W.hy4_post_proj_norm,
                    [
                        CkptWeightInfo(
                            self._key("self_attn.post_proj_norm.weight"), identity
                        )
                    ],
                    identity,
                    config=cfg,
                )
            )
        weights.append(
            MlaAttnAtomicWeight(
                W.hy4_attn_sink,
                [CkptWeightInfo(self._key("self_attn.learnable_sink_param"), identity)],
                identity,
                config=cfg,
                data_type=torch.float32,
            )
        )
        return weights

    def _build_dense_ffn(self, layer_id: int) -> List[WeightModule]:
        ffn_config = FfnConfig(align_size=self._align_size, is_gated_activation=True)
        weights: List[WeightModule] = []
        for w_name, s_name, proj in (
            (W.hy4_dense_w1, W.hy4_dense_s1, "gate_proj"),
            (W.hy4_dense_w2, W.hy4_dense_s2, "down_proj"),
            (W.hy4_dense_w3, W.hy4_dense_s3, "up_proj"),
        ):
            has_s = self._hybrid_fp8 and (
                f"model.layers.{layer_id}.mlp.{proj}{self._scale_suffix}"
                in self._weight_keys
            )
            weights.extend(
                self._linear_group(
                    FfnAtomicWeight,
                    w_name,
                    f"mlp.{proj}.weight",
                    s_name,
                    has_s,
                    ffn_config,
                )
            )
        if self._has_sandwich_norm:
            weights.append(
                AtomicWeight(
                    W.hy4_post_fc2_norm,
                    [CkptWeightInfo(self._key("mlp.post_fc2_norm.weight"), identity)],
                    identity,
                )
            )
        return weights

    def _build_moe(self, layer_id: int) -> List[WeightModule]:
        moe_config = MoeConfig(
            expert_num=self.model_config.expert_num,
            align_size=self._align_size,
            routed_scaling_factor=self.model_config.routed_scaling_factor,
        )
        weights: List[WeightModule] = [
            MoeAtomicWeight(
                W.moe_gate,
                [CkptWeightInfo(self._key("mlp.gate.weight"), identity)],
                identity,
                config=moe_config,
                data_type=torch.float32,
            ),
        ]
        expert_dtype = (
            None
            if self._nvfp4_moe
            else (torch.float8_e4m3fn if self._has_fp8_moe else None)
        )
        routed_specs = (
            (
                W.hy4_moe_gate_up_w,
                W.hy4_moe_gate_up_s,
                W.hy4_moe_gate_up_s2,
                W.hy4_moe_gate_up_i_s,
                ("gate_proj", "up_proj"),
                "gate_up_proj",
                stack_moe_w1,
            ),
            (
                W.hy4_moe_down_w,
                W.hy4_moe_down_s,
                W.hy4_moe_down_s2,
                W.hy4_moe_down_i_s,
                ("down_proj",),
                "down_proj",
                stack_,
            ),
        )
        for dst_w, dst_s, dst_s2, dst_is, split_projs, stack_proj, fn in routed_specs:
            if self._split_experts:
                k_infos = [
                    CkptWeightInfo(
                        self._key(f"mlp.experts.{{expert_id}}.{p}.weight"), identity
                    )
                    for p in split_projs
                ]
                s_infos = [
                    CkptWeightInfo(
                        self._key(f"mlp.experts.{{expert_id}}.{p}{self._scale_suffix}"),
                        identity,
                    )
                    for p in split_projs
                ]
                k_fn, is_stacked = fn, False
            else:
                k_infos = [
                    CkptWeightInfo(self._key(f"mlp.experts.{stack_proj}"), identity)
                ]
                s_infos = [
                    CkptWeightInfo(
                        self._key(f"mlp.experts.{stack_proj}_scale_inv"), identity
                    )
                ]
                k_fn, is_stacked = stack_, True
            kernel = MoeAtomicWeight(
                dst_w,
                k_infos,
                k_fn,
                config=moe_config,
                data_type=expert_dtype,
                stacked_ckpt_keys=is_stacked,
            )
            if self._nvfp4_moe:
                weights.append(
                    Hy4Nvfp4MoeWeight(
                        kernel,
                        scale_name=dst_s,
                        scale_2_name=dst_s2,
                        input_scale_name=dst_is,
                        quant_config=self._quant_config,
                        prequant_nvfp4=self._has_nvfp4_moe,
                        source_fp8_scale_ckpts=s_infos if self._has_fp8_moe else (),
                    )
                )
            else:
                weights.append(kernel)
                if self._has_fp8_moe:
                    if is_stacked:
                        weights.append(
                            AtomicWeight(
                                dst_s, s_infos, identity, data_type=torch.float32
                            )
                        )
                    else:
                        weights.append(
                            MoeAtomicWeight(
                                dst_s,
                                s_infos,
                                k_fn,
                                config=moe_config,
                                data_type=torch.float32,
                                stacked_ckpt_keys=False,
                            )
                        )
        if self.model_config.n_shared_experts > 0:
            ffn_config = FfnConfig(
                align_size=self._align_size, is_gated_activation=True
            )
            for w_name, s_name, proj in (
                (W.hy4_shared_w1, W.hy4_shared_s1, "gate_proj"),
                (W.hy4_shared_w2, W.hy4_shared_s2, "down_proj"),
                (W.hy4_shared_w3, W.hy4_shared_s3, "up_proj"),
            ):
                weights.extend(
                    self._linear_group(
                        FfnAtomicWeight,
                        w_name,
                        f"mlp.shared_experts.{proj}.weight",
                        s_name,
                        False,
                        ffn_config,
                    )
                )
        if self._has_routed_latent:
            for w_name, s_name, ckpt_rel in (
                (
                    W.hy4_routed_expert_down_w,
                    W.hy4_routed_expert_down_s,
                    "mlp.routed_expert_down_proj.weight",
                ),
                (
                    W.hy4_routed_expert_up_w,
                    W.hy4_routed_expert_up_s,
                    "mlp.routed_expert_up_proj.weight",
                ),
            ):
                weights.extend(
                    self._linear_group(AtomicWeight, w_name, ckpt_rel, s_name, False)
                )
        if self._has_sandwich_norm:
            weights.append(
                AtomicWeight(
                    W.hy4_moe_norm,
                    [
                        CkptWeightInfo(
                            self._key("mlp.combine_output_norm.weight"), identity
                        )
                    ],
                    identity,
                )
            )
        if self.has_e_score_correction_bias:
            weights.append(
                AtomicWeight(
                    W.e_score_correction_b,
                    [
                        CkptWeightInfo(
                            self._key("mlp.gate.e_score_correction_bias"), identity
                        )
                    ],
                    identity,
                    data_type=torch.float32,
                )
            )
        return weights

    def _get_hf_layer_weight_info(self, layer_id: int):
        layer_weights: List[WeightModule] = [
            AtomicWeight(
                W.pre_ln_gamma,
                [CkptWeightInfo(self._key("input_layernorm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.post_ln_gamma,
                [
                    CkptWeightInfo(
                        self._key("post_attention_layernorm.weight"), identity
                    )
                ],
                identity,
            ),
        ]
        layer_weights.extend(self._build_hc(layer_id))
        layer_weights.extend(self._build_attn(layer_id))
        if self._has_own_indexer[layer_id]:
            layer_weights.extend(self._build_indexer(layer_id))
        if layer_id in self.model_config.moe_layer_index:
            layer_weights.extend(self._build_moe(layer_id))
        else:
            layer_weights.extend(self._build_dense_ffn(layer_id))
        return layer_weights

    def _get_weight_info(self):
        layer_weights: List[List[WeightModule]] = []
        weights = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo("model.embed_tokens.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_gamma,
                [CkptWeightInfo("model.norm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_beta,
                [],
                functools.partial(zeros, shape=[self._hidden_size]),
            ),
            AtomicWeight(
                W.lm_head, [CkptWeightInfo("lm_head.weight", identity)], identity
            ),
            AtomicWeight(
                W.hy4_hc_head_fn,
                [CkptWeightInfo("model.hc_head.hc_head_fn", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.hy4_hc_head_base,
                [CkptWeightInfo("model.hc_head.hc_head_base", identity)],
                identity,
                data_type=torch.float32,
            ),
            AtomicWeight(
                W.hy4_hc_head_scale,
                [CkptWeightInfo("model.hc_head.hc_head_scale", identity)],
                identity,
                data_type=torch.float32,
            ),
        ]
        for layer in range(self._num_layers):
            layer_weights.append(self._get_hf_layer_weight_info(layer))
        return ModelWeightInfo(layer_weights=layer_weights, weights=weights)


class Hy4FlashDflyWeight(Hy4FlashWeight):
    """DFLY draft weight info (``model.dfly_layers.{0..4}.*``, 117 tensors).

    Every draft layer is the indexed attention shape (32 heads, NO indexer
    tensors, NO iHC, NO MoE): the fp8 trio + block scales ride the hy4
    namespace on EVERY layer (no BF16 layer-0 exception), kv_b is BF16
    sliced like the target, and the dense MLP is FP8+scale (unlike the
    target's BF16 layer-0 dense — the hy4_dfly_dense_s* companions).
    ``embedding``/``lm_head`` are DECLARED against the shared checkpoint
    tensors: the desc's ``speculative_weight_alias_names`` borrows them
    from the target owner (DeepSeekV4DSpark pattern, deepseek_v4.py:1210)
    — the loader validates alias names against the declarations and
    overrides the loaded values, so the declaration is required even
    though the values come from the target.
    """

    def _process_meta(self, meta_dict, weight_keys):  # type: ignore[override]
        super()._process_meta(meta_dict, weight_keys)
        # The base slices the TARGET layer_types over the draft count; the
        # draft uses the indexed head shape on every layer (no indexer).
        self._is_indexed = [True] * self._num_layers
        self._has_own_indexer = [False] * self._num_layers

        has_dfly_full_keys = any(
            "dfly_layers.0.self_attn.o_proj.weight" in k for k in self._weight_keys
        )

        def _dfly_flag(substr: str, fallback: bool) -> bool:
            if any(substr in k for k in self._weight_keys):
                return True
            if has_dfly_full_keys:
                return False
            return fallback

        is_ct = self._scale_suffix == ".weight_scale"
        self._dfly_has_post_proj_norm = _dfly_flag(
            "dfly_layers.0.self_attn.post_proj_norm", self._has_sandwich_norm
        )
        self._dfly_has_q_a_scale = _dfly_flag(
            f"dfly_layers.0.self_attn.q_a_proj{self._scale_suffix}", is_ct
        )
        self._dfly_has_q_b_scale = _dfly_flag(
            f"dfly_layers.0.self_attn.q_b_proj{self._scale_suffix}", True
        )
        self._dfly_has_kv_a_scale = _dfly_flag(
            f"dfly_layers.0.self_attn.kv_a_proj_with_mqa{self._scale_suffix}", is_ct
        )
        self._dfly_has_kv_b_scale = _dfly_flag(
            f"dfly_layers.0.self_attn.kv_b_proj{self._scale_suffix}", is_ct
        )
        self._dfly_has_gate_scale = _dfly_flag(
            f"dfly_layers.0.self_attn.linear_gate{self._scale_suffix}", True
        )
        self._dfly_has_o_scale = _dfly_flag(
            f"dfly_layers.0.self_attn.o_proj{self._scale_suffix}", True
        )
        self._dfly_has_mlp_scale = _dfly_flag(
            f"dfly_layers.0.mlp.gate_proj{self._scale_suffix}", True
        )
        self._dfly_has_corr_scale = _dfly_flag(
            f"dfly_layers.hidden_correction.gate_proj{self._scale_suffix}", is_ct
        )

    def _key(self, suffix: str) -> str:
        return f"model.dfly_layers.{{i}}.{suffix}"

    def _get_hf_layer_weight_info(self, layer_id: int):
        cfg = self._mla_cfg(layer_id)
        head_num = self._head_num_for(layer_id)
        ffn_config = FfnConfig(align_size=self._align_size, is_gated_activation=True)
        kv_kc_weight, kv_vc_weight = self._build_kv_bc(
            cfg, head_num, self._dfly_has_kv_b_scale
        )
        weights: List[WeightModule] = [
            AtomicWeight(
                W.pre_ln_gamma,
                [CkptWeightInfo(self._key("input_layernorm.weight"), identity)],
                identity,
            ),
            AtomicWeight(
                W.post_ln_gamma,
                [
                    CkptWeightInfo(
                        self._key("post_attention_layernorm.weight"), identity
                    )
                ],
                identity,
            ),
        ]
        for w_name, ckpt_rel, s_name, has_s in (
            (
                W.hy4_q_a_w,
                "self_attn.q_a_proj.weight",
                W.hy4_dfly_q_a_s,
                self._dfly_has_q_a_scale,
            ),
        ):
            weights.extend(
                self._linear_group(
                    MlaAttnAtomicWeight, w_name, ckpt_rel, s_name, has_s, cfg
                )
            )
        weights.append(
            MlaAttnAtomicWeight(
                W.mla_q_a_ln_gamma,
                [CkptWeightInfo(self._key("self_attn.q_a_layernorm.weight"), identity)],
                identity,
                config=cfg,
            )
        )
        for w_name, ckpt_rel, s_name, has_s in (
            (
                W.hy4_q_b_w,
                "self_attn.q_b_proj.weight",
                W.hy4_q_b_s,
                self._dfly_has_q_b_scale,
            ),
            (
                W.hy4_kv_a_w,
                "self_attn.kv_a_proj_with_mqa.weight",
                W.hy4_dfly_kv_a_s,
                self._dfly_has_kv_a_scale,
            ),
        ):
            weights.extend(
                self._linear_group(
                    MlaAttnAtomicWeight, w_name, ckpt_rel, s_name, has_s, cfg
                )
            )
        weights.append(
            MlaAttnAtomicWeight(
                W.mla_kv_a_ln_gamma,
                [
                    CkptWeightInfo(
                        self._key("self_attn.kv_a_layernorm.weight"), identity
                    )
                ],
                identity,
                config=cfg,
            )
        )
        weights.extend([kv_kc_weight, kv_vc_weight])
        for w_name, ckpt_rel, s_name, has_s in (
            (
                W.hy4_gate_w,
                "self_attn.linear_gate.weight",
                W.hy4_gate_s,
                self._dfly_has_gate_scale,
            ),
            (W.hy4_o_w, "self_attn.o_proj.weight", W.hy4_o_s, self._dfly_has_o_scale),
        ):
            weights.extend(
                self._linear_group(
                    MlaAttnAtomicWeight, w_name, ckpt_rel, s_name, has_s, cfg
                )
            )
        if self._dfly_has_post_proj_norm:
            weights.append(
                MlaAttnAtomicWeight(
                    W.hy4_post_proj_norm,
                    [
                        CkptWeightInfo(
                            self._key("self_attn.post_proj_norm.weight"), identity
                        )
                    ],
                    identity,
                    config=cfg,
                )
            )
        weights.append(
            MlaAttnAtomicWeight(
                W.hy4_attn_sink,
                [CkptWeightInfo(self._key("self_attn.learnable_sink_param"), identity)],
                identity,
                config=cfg,
                data_type=torch.float32,
            )
        )
        for w_name, ckpt_rel, s_name in (
            (W.hy4_dense_w1, "mlp.gate_proj.weight", W.hy4_dfly_dense_s1),
            (W.hy4_dense_w2, "mlp.down_proj.weight", W.hy4_dfly_dense_s2),
            (W.hy4_dense_w3, "mlp.up_proj.weight", W.hy4_dfly_dense_s3),
        ):
            weights.extend(
                self._linear_group(
                    FfnAtomicWeight,
                    w_name,
                    ckpt_rel,
                    s_name,
                    self._dfly_has_mlp_scale,
                    ffn_config,
                )
            )
        return weights

    def _get_weight_info(self):
        layer_weights: List[WeightModule] = [
            self._get_hf_layer_weight_info(layer) for layer in range(self._num_layers)
        ]
        _dfly_global = "model.dfly_layers"
        # DSpARK Markov globals: the engine REQUIRES defined dspark_markov_w1/w2
        # (MtpExecutor.cc:853-864: CUDA 2-D [vocab, rank] / [draft_vocab, rank],
        # matching rank + dtype) and applies the previous-token bias
        # w1[prev] @ w2^T engine-side (SpeculativeSampler.sampleDSparkDraft).
        # DFLY does its correction in-model (hy4_dfly_corr_*); the checkpoint
        # carries no Markov head, so declare zero rank-1 [vocab, 1] rows whose
        # bias is exactly 0.0 — a no-op that satisfies every shape check
        # (w1.rows >= vocab; draft_vocab == vocab so no d2t map is needed;
        # EngineTest.cc:49 uses the same zero shape).
        _markov = functools.partial(zeros, shape=[int(self.model_config.vocab_size), 1])
        corr_dtype = torch.float8_e4m3fn if self._dfly_has_corr_scale else None
        scale = functools.partial(AtomicWeight, data_type=torch.float32)
        weights: List[WeightModule] = [
            # The alias-borrowed pair MUST be declared (loader.py:114 validates
            # alias names against the declared descriptors, then overrides the
            # loaded values with the target owner's tensors): pointing at the
            # shared checkpoint's real tensors keeps the declaration loadable
            # even if the alias ever goes missing.
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo("model.embed_tokens.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.lm_head,
                [CkptWeightInfo("lm_head.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_gamma,
                [CkptWeightInfo(f"{_dfly_global}.final_norm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_beta,
                [],
                functools.partial(zeros, shape=[self._hidden_size]),
            ),
            AtomicWeight(
                W.dspark_markov_w1,
                [],
                _markov,
                data_type=torch.bfloat16,
            ),
            AtomicWeight(
                W.dspark_markov_w2,
                [],
                _markov,
                data_type=torch.bfloat16,
            ),
            AtomicWeight(
                W.hy4_dfly_fusion_eh_proj,
                [CkptWeightInfo(f"{_dfly_global}.mtp_fusion.eh_proj.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.hy4_dfly_fusion_enorm,
                [CkptWeightInfo(f"{_dfly_global}.mtp_fusion.enorm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.hy4_dfly_fusion_hnorm,
                [CkptWeightInfo(f"{_dfly_global}.mtp_fusion.hnorm.weight", identity)],
                identity,
            ),
            # fusion gate: checkpoint stores BF16 — the fp32 declaration
            # silently promoted the MTP fusion tail's gate to fp32 against
            # bf16 hiddens (branch review P2; same class as the conf_b fix)
            AtomicWeight(
                W.hy4_dfly_fusion_gate,
                [CkptWeightInfo(f"{_dfly_global}.mtp_fusion.gate", identity)],
                identity,
            ),
            AtomicWeight(
                W.hy4_dfly_corr_gate,
                [
                    CkptWeightInfo(
                        f"{_dfly_global}.hidden_correction.gate_proj.weight", identity
                    )
                ],
                identity,
                data_type=corr_dtype,
            ),
            *(
                [
                    scale(
                        W.hy4_dfly_corr_gate_s,
                        [
                            CkptWeightInfo(
                                f"{_dfly_global}.hidden_correction.gate_proj{self._scale_suffix}",
                                identity,
                            )
                        ],
                        identity,
                    )
                ]
                if self._dfly_has_corr_scale
                else []
            ),
            AtomicWeight(
                W.hy4_dfly_corr_up,
                [
                    CkptWeightInfo(
                        f"{_dfly_global}.hidden_correction.up_proj.weight", identity
                    )
                ],
                identity,
                data_type=corr_dtype,
            ),
            *(
                [
                    scale(
                        W.hy4_dfly_corr_up_s,
                        [
                            CkptWeightInfo(
                                f"{_dfly_global}.hidden_correction.up_proj{self._scale_suffix}",
                                identity,
                            )
                        ],
                        identity,
                    )
                ]
                if self._dfly_has_corr_scale
                else []
            ),
            AtomicWeight(
                W.hy4_dfly_corr_down,
                [
                    CkptWeightInfo(
                        f"{_dfly_global}.hidden_correction.down_proj.weight", identity
                    )
                ],
                identity,
                data_type=corr_dtype,
            ),
            *(
                [
                    scale(
                        W.hy4_dfly_corr_down_s,
                        [
                            CkptWeightInfo(
                                f"{_dfly_global}.hidden_correction.down_proj{self._scale_suffix}",
                                identity,
                            )
                        ],
                        identity,
                    )
                ]
                if self._dfly_has_corr_scale
                else []
            ),
            AtomicWeight(
                W.hy4_dfly_corr_hidden_norm,
                [
                    CkptWeightInfo(
                        f"{_dfly_global}.hidden_correction.hidden_norm.weight", identity
                    )
                ],
                identity,
            ),
            AtomicWeight(
                W.hy4_dfly_corr_embed_norm,
                [
                    CkptWeightInfo(
                        f"{_dfly_global}.hidden_correction.embed_norm.weight", identity
                    )
                ],
                identity,
            ),
            AtomicWeight(
                W.hy4_dfly_conf_w,
                [
                    CkptWeightInfo(
                        f"{_dfly_global}.confidence_head.proj.weight", identity
                    )
                ],
                identity,
            ),
            # confidence bias: the checkpoint stores BF16 — declaring fp32
            # here loads weight=bf16 + bias=fp32 and the confidence head's
            # F.linear then raises a mixed-dtype RuntimeError the moment
            # the DFLY acceptance strategy is wired (branch review P1).
            AtomicWeight(
                W.hy4_dfly_conf_b,
                [CkptWeightInfo(f"{_dfly_global}.confidence_head.proj.bias", identity)],
                identity,
            ),
        ]
        return ModelWeightInfo(layer_weights=layer_weights, weights=weights)
