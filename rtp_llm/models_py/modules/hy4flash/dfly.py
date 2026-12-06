"""Hy4-flash DFLY speculative DRAFT modules (DFly2, eager oracle form).

Reference: vLLM PR #68296 @ af127016 (the vLLM Hy4-flash support PR),
DFLY draft files:

  * ``vllm_models_hy_v4_nvidia_dfly.py``
      - ``HYV4DFlyFusion.forward`` :93-99 —
        ``out = anchors + gate * eh_proj(cat(enorm(anchors),
        hnorm(target_hidden)))``.
      - ``HYV4DFlyHiddenCorrection.forward`` :130-138 —
        ``hidden + down(silu_mul(gate_up(cat(hidden_norm(hidden),
        embed_norm(prev_embed)))))`` (merged gate_up = [gate; up] column
        layout; the checkpoint stores gate/up separately).
      - ``HYV4DFlyModel.forward`` :297-312 — plain pre-norm residual layer
        stack (NO iHC: the dfly checkpoint carries no ``hc_*`` tensors),
        final ``norm(hidden + residual)``.
      - ``HYV4DFlyForCausalLM.apply_hidden_correction`` :365-368 — the
        correction consumes ``embed(previous_ids)`` (shared embedding).
  * ``vllm_models_hy_v4_nvidia_dfly_speculator.py``
      - ``HYV4DFlyQueryModel.forward`` :84-98 — the draft loop: embed the
        query block, REPLACE slot 0's embedding with
        ``mtp_fusion(slot0_embed, target_hidden)`` (config
        ``dfly_mtp_fusion = "slot0"``), run the layer stack ONCE over the
        whole ``(num_speculative_tokens + 1)``-token block, then per step
        ``token = sample(hidden_correction(hidden[:, step + 1],
        embed(previous_sampled)))`` — the sampled tokens never re-enter the
        transformer; they enter only through the correction's embed_norm.
      - ``query_width = num_speculative_tokens + 1`` :61-74, :214.
  * ``vllm_models_hy_v4_nvidia_dfly_inputs.py``
      - ``_build_dfly_reuse_indices_kernel`` :161-213 — per query token the
        attention sees the target index layer's top-k history (positions <
        anchor - local_window), the local window (anchor-w .. anchor-1) and
        the causal query block (anchor .. anchor + offset).
  * ``vllm_models_hy_v4_nvidia_dfly_target_reuse.py``
      - ``HYV4DFlyTargetReuse`` :17-116 — draft layer ``i`` shares the KV
        cache of target layer ``dfly_target_kv_layers[i]`` and the top-k
        snapshot of target index layer ``dfly_target_index_layer[i]``.

Checkpoint tensor facts (tencent/Hy4-flash-FP8, ``model-00148-of-00148``):
  * 5 draft layers ``model.dfly_layers.{0..4}``:
    ``input/post_attention_layernorm`` [3072] +
    ``self_attn`` {q_a_proj [1024,3072] BF16, q_a_layernorm [1024],
    q_b_proj [8192,1024] FP8+scale, kv_a_proj_with_mqa [576,3072] BF16,
    kv_a_layernorm [512], kv_b_proj [14336,512] BF16, linear_gate
    [8192,3072] FP8+scale, o_proj [3072,8192] FP8+scale, post_proj_norm
    [3072], learnable_sink_param [32]} + dense ``mlp`` {gate,up}_proj
    [9216,3072] FP8+scale + down_proj [3072,9216] FP8+scale (NO
    post_fc2_norm — that sandwich norm is Flash-target-only).
  * Globals: ``mtp_fusion`` {eh_proj [3072,6144], enorm/hnorm [3072], gate
    [3072]}, ``hidden_correction`` {gate,up}_proj [3072,6144] + down_proj
    [3072,3072] + {embed,hidden}_norm [3072] (BF16), ``confidence_head.proj``
    {weight [1,3072], bias [1]}, ``final_norm`` [3072]. No draft
    embed_tokens / lm_head / hc_* / indexer tensors — embedding and LM head
    are shared with the target (vLLM ``maybe_share_target_embed`` /
    ``share_target_lm_head``); KV storage is the target layer's pool.
  * config ``dfly_*`` keys: num_hidden_layers 5, target_{index,kv}_layers
    [25,29,33,37,41], target_index_topk 2048, mask_token_id 120009,
    enable_hidden_correction True, mtp_fusion "slot0",
    context_local_window null (-> 0).

The draft layers use the SAME gated-MLA attention form as the target's
indexed layers (32 heads, learnable sinks, post_proj_norm) minus the
indexer, with the DFly reuse mask replacing the causal+indexer mask. The
frozen :class:`Hy4GatedMla` has no external mask hook, so
:class:`Hy4DflyAttention` subclasses it and overrides only ``forward()``:
projections, rope, expand_kv, sinks, gate and o_proj all come from the
frozen parent.

R8 draft-side kernels (``dfly_kernels.py``, the SGLang dfly borrow, PR
#51672): the reuse mask's ~10-op eager torch chain dispatches to ONE
Triton launch (K3 ``build_dfly_reuse_mask``) behind the
``use_dfly_kernels`` spec-config field (DEFAULT ON since 2026-11-20; gate
miss keeps ``_reuse_mask_eager`` verbatim, bit-exact when hit);
``forward_query``/``propose`` accept the target index layers' topk
snapshots at the anchor (``history_snapshots`` — the plane-mapped
producer form, the same mask semantics); ``plan_query_block`` drives K1
into fixed-address buffers (the P2 decode-graph geometry) and
``build_reuse_indices_rows`` exposes K2's sparse-row form — the
engine-side consumers (the composite decode graph, the paged KV bridge,
the dsa metadata override) are the recorded follow-ups.

The confidence head has no vLLM consumption (the draft loader ignores its
weights, ``vllm_models_hy_v4_nvidia_dfly.py:334``), so this module exposes
the natural ``sigmoid(linear(hidden))`` reading for the engine-side
acceptance strategy; that contract lands with the verify milestone.
"""

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, NamedTuple, Optional

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash import (
    dfly_kernels,
    flash_mla_decode,
    fused_kv_write,
)
from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
from rtp_llm.models_py.modules.hy4flash.attention import (
    Hy4GatedMla,
    OracleKVCache,
    _linear_fp8_or_bf16,
    _linear_fp8_prequant,
    _prepare_fp8_linear,
    attn_fp8_usable,
)
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.models_py.modules.hy4flash.norm_kernels import (
    add_rmsnorm,
    add_rmsnorm_with_sum,
    dual_rmsnorm_cat,
    rmsnorm_ue8m0,
)
from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope, apply_hy4_rope
from rtp_llm.utils.model_weight import W

_CACHED_SILU_AND_MUL: Optional[Any] = None
_CACHED_SGL_GROUP_QUANT_FP8: Optional[Any] = None


def _get_silu_and_mul():
    global _CACHED_SILU_AND_MUL
    fn = _CACHED_SILU_AND_MUL
    if fn is None:
        from rtp_llm.models_py.modules.hy4flash.router_kernels import silu_and_mul

        _CACHED_SILU_AND_MUL = silu_and_mul
        fn = silu_and_mul
    return fn


def _get_sgl_group_quant_fp8():
    global _CACHED_SGL_GROUP_QUANT_FP8
    fn = _CACHED_SGL_GROUP_QUANT_FP8
    if fn is None:
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
            sgl_per_token_group_quant_fp8,
        )

        _CACHED_SGL_GROUP_QUANT_FP8 = sgl_per_token_group_quant_fp8
        fn = sgl_per_token_group_quant_fp8
    return fn


class DflyW:
    """Weight-dict keys for the DFLY-only globals.

    Aliases of the ``W`` enum entries (single source of truth): the loader
    declares ``model.dfly_layers.{mtp_fusion,hidden_correction,
    confidence_head}`` onto the W keys; these constants keep the module-side
    call sites stable. Per-layer keys follow ``Hy4DflyArgs`` (hy4-ns fp8
    trio + the shared hy4 dense/kv keys — every draft layer is FP8+scale,
    no BF16 layer-0 exception).
    """

    FUSION_EH_PROJ = W.hy4_dfly_fusion_eh_proj
    FUSION_ENORM = W.hy4_dfly_fusion_enorm
    FUSION_HNORM = W.hy4_dfly_fusion_hnorm
    FUSION_GATE = W.hy4_dfly_fusion_gate
    CORR_GATE_PROJ = W.hy4_dfly_corr_gate
    CORR_UP_PROJ = W.hy4_dfly_corr_up
    CORR_DOWN_PROJ = W.hy4_dfly_corr_down
    CORR_HIDDEN_NORM = W.hy4_dfly_corr_hidden_norm
    CORR_EMBED_NORM = W.hy4_dfly_corr_embed_norm
    CONF_WEIGHT = W.hy4_dfly_conf_w
    CONF_BIAS = W.hy4_dfly_conf_b


_DFLY_GLOBAL_KEYS = (
    DflyW.FUSION_EH_PROJ,
    DflyW.FUSION_ENORM,
    DflyW.FUSION_HNORM,
    DflyW.FUSION_GATE,
    DflyW.CORR_GATE_PROJ,
    DflyW.CORR_UP_PROJ,
    DflyW.CORR_DOWN_PROJ,
    DflyW.CORR_HIDDEN_NORM,
    DflyW.CORR_EMBED_NORM,
    DflyW.CONF_WEIGHT,
    DflyW.CONF_BIAS,
)


@dataclass
class Hy4DflyArgs(Hy4Args):
    """Draft-layer args (derived from the ModelConfig ``dfly_*`` keys).

    The draft schedule invariants are enforced here: every draft layer uses
    the indexed-layer attention shape (32 heads at the released pin) and a
    dense MLP; the draft carries no engram blocks. ``num_speculative_tokens``
    is engine-owned (the vLLM ``--speculative-config`` carries it, not the
    checkpoint config) and defaults to the README's 5.
    """

    num_speculative_tokens: int = 5
    mask_token_id: int = 120009
    target_kv_layers: List[int] = field(default_factory=list)
    target_index_layers: List[int] = field(default_factory=list)
    target_index_topk: int = 2048
    context_local_window: int = 0
    enable_hidden_correction: bool = True
    mtp_fusion_mode: str = "slot0"
    anchor_shard_elems: int = 0
    # R8 draft-side kernel dispatch (dfly_kernels.py, the SGLang dfly
    # borrow): DEFAULT ON (the optimized lanes are the production path
    # since 2026-11-20). Gate miss (no triton, CPU tensors, grad,
    # out-of-bounds geometry) keeps the eager bodies below verbatim —
    # the kernel is an accelerator, never a semantic change: K3's mask
    # is bit-exact vs the eager ``_reuse_mask``.
    use_dfly_kernels: bool = True

    def __post_init__(self):
        if self.n_layers < 1:
            raise ValueError(
                f"HY4_DFLY_CONFIG: dfly_num_hidden_layers={self.n_layers} must be >= 1"
            )
        if self.num_speculative_tokens < 1:
            raise ValueError(
                f"HY4_DFLY_CONFIG: num_speculative_tokens="
                f"{self.num_speculative_tokens} must be >= 1"
            )
        if len(self.layer_types) != self.n_layers or any(
            t != "indexed_attention" for t in self.layer_types
        ):
            raise ValueError(
                "HY4_DFLY_LAYER_TYPES: draft layers must all use the indexed "
                f"attention shape, got {self.layer_types}"
            )
        if len(self.mlp_layer_types) != self.n_layers or any(
            t != "dense" for t in self.mlp_layer_types
        ):
            raise ValueError(
                "HY4_DFLY_MLP_TYPES: draft layers must all be dense MLP, got "
                f"{self.mlp_layer_types}"
            )
        if self.engram_layer_ids:
            raise ValueError(
                f"HY4_DFLY_ENGRAM: draft layers carry no engram, got {self.engram_layer_ids}"
            )
        for name, layers in (
            ("dfly_target_kv_layers", self.target_kv_layers),
            ("dfly_target_index_layer", self.target_index_layers),
        ):
            if len(layers) != self.n_layers:
                raise ValueError(
                    f"HY4_DFLY_TARGET_LAYERS: {name} has {len(layers)} entries "
                    f"but dfly_num_hidden_layers={self.n_layers}"
                )
        if self.mtp_fusion_mode != "slot0":
            raise ValueError(
                f"HY4_DFLY_FUSION_MODE: only 'slot0' is supported, got "
                f"{self.mtp_fusion_mode!r}"
            )

    @property
    def is_dfly_args(self) -> bool:
        return True

    @property
    def query_width(self) -> int:
        """Tokens per draft query block: anchor + num_speculative_tokens."""
        return self.num_speculative_tokens + 1

    # Every draft layer stores q_b / linear_gate / o_proj as e4m3 + 128x128
    # block scales (no BF16 layer-0 exception as in the target backbone).
    # The loader declarations must ride the hy4 namespace for the same
    # quant-dispatch escape as the target (the generic W.mla_q_b_w family
    # is claimed by PerBlockFp8Weight, whose qwen-layout convert scrambles
    # the Hy4 [out, in] layout); the modules read the same hy4 keys.
    def q_b_key(self, layer_id: int):
        return W.hy4_q_b_w

    def gate_key(self, layer_id: int):
        return W.hy4_gate_w

    def o_key(self, layer_id: int):
        return W.hy4_o_w

    @classmethod
    def from_model_config(
        cls, model_config, num_speculative_tokens: Optional[int] = None
    ) -> "Hy4DflyArgs":
        """Derive the draft args from a ModelConfig whose ``hy4_config``
        carries the top-level ``dfly_*`` keys (``Hy4Flash._create_config``
        merges the raw config into it; ``Hy4FlashDfly`` additionally sets
        num_layers / dense-only MLP / is_mtp on the draft ModelConfig).
        """
        text = dict(model_config.hy4_config or {})

        def _require(key: str):
            if key not in text:
                raise ValueError(
                    f"HY4_DFLY_CONFIG: required key {key!r} missing from the "
                    "hy4_config dict (checkpoint config.json dfly_* keys)"
                )
            return text[key]

        n = int(_require("dfly_num_hidden_layers"))
        kv_layers = [int(x) for x in _require("dfly_target_kv_layers")]
        index_layers = [int(x) for x in _require("dfly_target_index_layer")]
        topk = int(_require("dfly_target_index_topk"))
        mask_token_id = int(_require("dfly_mask_token_id"))
        enable_correction = bool(_require("dfly_enable_hidden_correction"))
        fusion_mode = str(_require("dfly_mtp_fusion"))
        if num_speculative_tokens is not None and int(num_speculative_tokens) > 0:
            gamma = int(num_speculative_tokens)
        elif int(model_config.gen_num_per_cycle or 0) > 0:
            gamma = int(model_config.gen_num_per_cycle)
        elif "dfly_block_size" in text and int(text["dfly_block_size"] or 0) > 1:
            gamma = int(text["dfly_block_size"]) - 1
        else:
            gamma = 5
        # The text dict keeps the TARGET layer count even on the derived
        # draft ModelConfig (num_layers there is the draft count).
        target_layers = int(_require("num_hidden_layers"))
        for name, layers in (
            ("dfly_target_kv_layers", kv_layers),
            ("dfly_target_index_layer", index_layers),
        ):
            out_of_range = [x for x in layers if not 0 <= x < target_layers]
            if out_of_range:
                raise ValueError(
                    f"HY4_DFLY_TARGET_LAYERS: {name} entries {out_of_range} "
                    f"outside the target layer range [0, {target_layers})"
                )
        window_raw = (
            text["dfly_context_local_window"]
            if "dfly_context_local_window" in text
            else None
        )
        window = int(window_raw) if window_raw else 0

        from rtp_llm.models.hy4flash.kv_cache import dfly_anchor_shard_elems

        base = Hy4Args.from_model_config(model_config)
        updated = replace(
            base,
            n_layers=n,
            layer_types=["indexed_attention"] * n,
            indexer_types=["full"] * n,
            mlp_layer_types=["dense"] * n,
            engram_layer_ids=[],
            anchor_shard_elems=dfly_anchor_shard_elems(base.dim, n),
        )
        return cls(
            **asdict(updated),
            num_speculative_tokens=gamma,
            mask_token_id=mask_token_id,
            target_kv_layers=kv_layers,
            target_index_layers=index_layers,
            target_index_topk=topk,
            context_local_window=window,
            enable_hidden_correction=enable_correction,
            mtp_fusion_mode=fusion_mode,
        )


class Hy4DflyFusion:
    """MTP fusion (vLLM ``HYV4DFlyFusion``, dfly.py:77-99):

    ``out = anchors + gate * eh_proj(cat(enorm(anchors), hnorm(target_hidden)))``

    ``anchors`` is the anchor (slot-0) token embedding row; ``target_hidden``
    is the target's final hidden state at that position.
    """

    def __init__(self, args: Hy4DflyArgs, gw: Dict):
        d = args.dim
        eh_proj = gw[DflyW.FUSION_EH_PROJ]
        enorm = gw[DflyW.FUSION_ENORM]
        hnorm = gw[DflyW.FUSION_HNORM]
        gate = gw[DflyW.FUSION_GATE]
        if tuple(eh_proj.shape) != (d, 2 * d):
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: mtp_fusion.eh_proj {tuple(eh_proj.shape)}"
                f" != {(d, 2 * d)}"
            )
        for name, tensor in (("enorm", enorm), ("hnorm", hnorm), ("gate", gate)):
            if tuple(tensor.shape) != (d,):
                raise ValueError(
                    f"HY4_DFLY_WEIGHT_SHAPE: mtp_fusion.{name} "
                    f"{tuple(tensor.shape)} != {(d,)}"
                )
        self.eh_proj = eh_proj
        self.enorm = enorm
        self.hnorm = hnorm
        self.gate = gate
        self.eps = args.norm_eps

    def project_combined(self, combined: torch.Tensor) -> torch.Tensor:
        """Compute ``eh_proj(combined)`` from a pre-normalized ``[B, 2*D]`` tensor."""
        return F.linear(combined, self.eh_proj)

    def project(
        self, anchors: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        """Compute ``eh_proj(cat(enorm(anchors), hnorm(target_hidden)))``."""
        combined = dfly_kernels.dfly_dual_rmsnorm_cat(
            anchors, self.enorm, target_hidden, self.hnorm, self.eps
        )
        if combined is None:
            combined = dual_rmsnorm_cat(
                anchors, self.enorm, target_hidden, self.hnorm, self.eps
            )
        return F.linear(combined, self.eh_proj)

    def forward(
        self, anchors: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        fused = self.project(anchors, target_hidden)
        out = dfly_kernels.dfly_gated_residual_add(anchors, self.gate, fused)
        if out is not None:
            return out
        return anchors + self.gate * fused

    def __call__(self, anchors, target_hidden):
        return self.forward(anchors, target_hidden)


def _dfly_qa_kva_fp8_usable(
    qa_w: Optional[torch.Tensor],
    qa_s: Optional[torch.Tensor],
    kva_w: Optional[torch.Tensor],
    kva_s: Optional[torch.Tensor],
) -> bool:
    """Whether draft ``q_a`` [128*k, C] + ``kv_a`` [576, C] can run concatenated
    (128-row-padded) through DeepGEMM FP8 instead of BF16 cuBLASLt."""
    if not attn_fp8_usable(qa_w, qa_s):
        return False
    if (
        kva_s is None
        or not torch.is_tensor(kva_w)
        or not torch.is_tensor(kva_s)
        or not kva_w.is_cuda
        or not kva_s.is_cuda
        or kva_w.device != qa_w.device
        or kva_w.dtype != torch.float8_e4m3fn
        or kva_w.dim() != 2
        or kva_s.dim() != 2
    ):
        return False
    kv_rows, k = int(kva_w.shape[0]), int(kva_w.shape[1])
    if kv_rows < 128 or k != int(qa_w.shape[1]):
        return False
    return tuple(kva_s.shape) == ((kv_rows + 127) // 128, k // 128)


def _swiglu_fp8_down_or_bf16(
    gate_up: torch.Tensor,
    inter: int,
    down_proj: torch.Tensor,
    down_fp8: Optional[tuple],
) -> torch.Tensor:
    """Compute ``down(silu(gate) * up)`` with fused SwiGLU+UE8M0 quant when eligible."""
    batch_shape = gate_up.shape[:-1]
    t = gate_up.numel() // (2 * inter) if inter > 0 else 0
    if (
        down_fp8 is not None
        and bool(down_fp8[2])
        and not gate_up.requires_grad
        and 0 < t <= 1024
        and (inter % 512) == 0
        and gate_up.is_contiguous()
    ):
        act_q, act_s = _get_sgl_group_quant_fp8()(
            gate_up.view(t, 2 * inter),
            group_size=128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            fuse_silu_and_mul=True,
            preserve_silu_mul_rounding=True,
        )
        return _linear_fp8_prequant(act_q, act_s, down_fp8, batch_shape)
    return _linear_fp8_or_bf16(_get_silu_and_mul()(gate_up), down_proj, down_fp8)


class Hy4DflyHiddenCorrection:
    """Hidden correction (vLLM ``HYV4DFlyHiddenCorrection``, dfly.py:102-138):

    ``hidden + down(silu(gate(combined)) * up(combined))`` with
    ``combined = cat(hidden_norm(hidden), embed_norm(previous_embed))``.

    vLLM merges gate/up into one ``MergedColumnParallelLinear(2d, [i, i])``
    and applies ``SiluAndMul`` on the [gate; up] split; the checkpoint stores
    gate/up separately ([i, 2d] each), so this module keeps them separate —
    numerically identical. ``i`` (intermediate) is checkpoint-derived
    (3072 at the FP8 pin; vLLM reads
    ``config.hidden_correction_intermediate_size``).
    """

    def __init__(self, args: Hy4DflyArgs, gw: Dict):
        d = args.dim
        gate_proj = gw[DflyW.CORR_GATE_PROJ]
        up_proj = gw[DflyW.CORR_UP_PROJ]
        down_proj = gw[DflyW.CORR_DOWN_PROJ]
        hidden_norm = gw[DflyW.CORR_HIDDEN_NORM]
        embed_norm = gw[DflyW.CORR_EMBED_NORM]
        if gate_proj.dim() != 2 or gate_proj.shape[1] != 2 * d:
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: hidden_correction.gate_proj "
                f"{tuple(gate_proj.shape)} must be [i, {2 * d}]"
            )
        inter = int(gate_proj.shape[0])
        if tuple(up_proj.shape) != (inter, 2 * d):
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: hidden_correction.up_proj "
                f"{tuple(up_proj.shape)} != {(inter, 2 * d)}"
            )
        if tuple(down_proj.shape) != (d, inter):
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: hidden_correction.down_proj "
                f"{tuple(down_proj.shape)} != {(d, inter)}"
            )
        for name, tensor in (("hidden_norm", hidden_norm), ("embed_norm", embed_norm)):
            if tuple(tensor.shape) != (d,):
                raise ValueError(
                    f"HY4_DFLY_WEIGHT_SHAPE: hidden_correction.{name} "
                    f"{tuple(tensor.shape)} != {(d,)}"
                )
        self.inter = inter
        gate_s = gw[W.hy4_dfly_corr_gate_s] if W.hy4_dfly_corr_gate_s in gw else None
        up_s = gw[W.hy4_dfly_corr_up_s] if W.hy4_dfly_corr_up_s in gw else None
        down_s = gw[W.hy4_dfly_corr_down_s] if W.hy4_dfly_corr_down_s in gw else None
        self._gate_up = None
        self._gate_up_fp8 = None
        if (
            gate_s is not None
            and up_s is not None
            and attn_fp8_usable(gate_proj, gate_s)
            and attn_fp8_usable(up_proj, up_s)
        ):
            gu_raw = torch.cat([gate_proj, up_proj], dim=0).contiguous()
            gu_s_raw = torch.cat([gate_s, up_s], dim=0).contiguous()
            self._gate_up, self._gate_up_fp8 = _prepare_fp8_linear(gu_raw, gu_s_raw)
            self.gate_proj = gate_proj
            self.up_proj = up_proj
        else:
            self.gate_proj, _ = _prepare_fp8_linear(gate_proj, gate_s)
            self.up_proj, _ = _prepare_fp8_linear(up_proj, up_s)
            if (
                self.gate_proj.is_cuda
                and self.up_proj.is_cuda
                and self.gate_proj.dtype == torch.bfloat16
                and self.up_proj.dtype == torch.bfloat16
            ):
                self._gate_up = torch.cat(
                    [self.gate_proj, self.up_proj], dim=0
                ).contiguous()
                self.gate_proj = self._gate_up[:inter]
                self.up_proj = self._gate_up[inter:]
        self.down_proj, self._down_fp8 = _prepare_fp8_linear(down_proj, down_s)
        self.hidden_norm = hidden_norm
        self.embed_norm = embed_norm
        self.eps = args.norm_eps

    def forward(
        self, hidden: torch.Tensor, previous_embed: torch.Tensor
    ) -> torch.Tensor:
        combined = dfly_kernels.dfly_dual_rmsnorm_cat(
            hidden, self.hidden_norm, previous_embed, self.embed_norm, self.eps
        )
        if combined is None:
            combined = dual_rmsnorm_cat(
                hidden, self.hidden_norm, previous_embed, self.embed_norm, self.eps
            )
        if (
            self._gate_up is not None
            and combined.is_cuda
            and combined.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            gate_up = _linear_fp8_or_bf16(combined, self._gate_up, self._gate_up_fp8)
            return hidden + _swiglu_fp8_down_or_bf16(
                gate_up, self.inter, self.down_proj, self._down_fp8
            )
        gate_w = self.gate_proj
        up_w = self.up_proj
        if self._gate_up_fp8 is not None and gate_w.dtype != combined.dtype:
            # Autograd/fallback guard: dequantize on the rare non-inference path.
            gate_w, _ = _prepare_fp8_linear(self.gate_proj, None)
            up_w, _ = _prepare_fp8_linear(self.up_proj, None)
        activated = F.silu(F.linear(combined, gate_w)) * F.linear(combined, up_w)
        return hidden + _linear_fp8_or_bf16(activated, self.down_proj, self._down_fp8)

    def __call__(self, hidden, previous_embed):
        return self.forward(hidden, previous_embed)


class Hy4DflyConfidenceHead:
    """Per-token draft confidence head.

    Checkpoint: ``confidence_head.proj.weight`` [1, C] + ``bias`` [1]
    (``model.dfly_layers.confidence_head.*``). vLLM's draft loader IGNORES
    these weights (``_ignored_prefixes``, vllm_models_hy_v4_nvidia_dfly.py:334)
    so no reference formula exists there; this module exposes the natural
    ``sigmoid(linear(hidden))`` reading and the engine-side acceptance
    strategy owns the consumption contract.
    """

    def __init__(self, args: Hy4DflyArgs, gw: Dict):
        weight = gw[DflyW.CONF_WEIGHT]
        bias = gw[DflyW.CONF_BIAS]
        if tuple(weight.shape) != (1, args.dim):
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: confidence_head.proj.weight "
                f"{tuple(weight.shape)} != {(1, args.dim)}"
            )
        if tuple(bias.shape) != (1,):
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: confidence_head.proj.bias "
                f"{tuple(bias.shape)} != {(1,)}"
            )
        self.weight = weight
        self.bias = bias

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """[..., C] -> [..., 1] scalar logit per token."""
        return F.linear(hidden, self.weight, self.bias)

    def confidence(self, hidden: torch.Tensor) -> torch.Tensor:
        """[..., C] -> [...] sigmoid confidence in (0, 1)."""
        return torch.sigmoid(self.logits(hidden)).squeeze(-1)

    def __call__(self, hidden):
        return self.confidence(hidden)


class Hy4DflyDenseMlp:
    """Dense SiLU MLP (vLLM ``HYV4FeedForward`` via ``HYV4DFlyDecoderLayer``,
    dfly.py:141-175): ``down(silu(gate(x)) * up(x))``.

    The checkpoint stores separate gate/up/down ([i, C] / [C, i]); the draft
    MLP carries NO post_fc2_norm (that sandwich norm is Flash-target-only).
    The width ``i`` is checkpoint-derived (9216 at the FP8 pin; vLLM streams
    it from the weights via ``materialize_ffn``).
    """

    def __init__(self, args: Hy4DflyArgs, lw: Dict):
        w1 = lw[W.hy4_dense_w1]
        w2 = lw[W.hy4_dense_w2]
        w3 = lw[W.hy4_dense_w3]
        if w1.dim() != 2 or w1.shape[1] != args.dim:
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: mlp.gate_proj {tuple(w1.shape)} must "
                f"be [i, {args.dim}]"
            )
        if tuple(w3.shape) != tuple(w1.shape):
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: mlp.up_proj {tuple(w3.shape)} != "
                f"gate_proj {tuple(w1.shape)}"
            )
        if tuple(w2.shape) != (args.dim, w1.shape[0]):
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: mlp.down_proj {tuple(w2.shape)} != "
                f"{(args.dim, int(w1.shape[0]))}"
            )
        self.inter = int(w1.shape[0])
        s1 = lw[W.hy4_dfly_dense_s1] if W.hy4_dfly_dense_s1 in lw else None
        s2 = lw[W.hy4_dfly_dense_s2] if W.hy4_dfly_dense_s2 in lw else None
        s3 = lw[W.hy4_dfly_dense_s3] if W.hy4_dfly_dense_s3 in lw else None
        self._w13 = None
        self._w13_fp8 = None
        if (
            s1 is not None
            and s3 is not None
            and attn_fp8_usable(w1, s1)
            and attn_fp8_usable(w3, s3)
        ):
            w13_raw = torch.cat([w1, w3], dim=0).contiguous()
            s13_raw = torch.cat([s1, s3], dim=0).contiguous()
            self._w13, self._w13_fp8 = _prepare_fp8_linear(w13_raw, s13_raw)
            self.w1 = w1
            self.w3 = w3
        else:
            self.w1, _ = _prepare_fp8_linear(w1, s1)
            self.w3, _ = _prepare_fp8_linear(w3, s3)
            if (
                self.w1.is_cuda
                and self.w3.is_cuda
                and self.w1.dtype == torch.bfloat16
                and self.w3.dtype == torch.bfloat16
            ):
                self._w13 = torch.cat([self.w1, self.w3], dim=0).contiguous()
                self.w1 = self._w13[: self.inter]
                self.w3 = self._w13[self.inter :]
        self.w2, self._w2_fp8 = _prepare_fp8_linear(w2, s2)

    def _mlp_tail(self, gate_up: torch.Tensor) -> torch.Tensor:
        return _swiglu_fp8_down_or_bf16(gate_up, self.inter, self.w2, self._w2_fp8)

    def forward_prequant(
        self, x_fp8: torch.Tensor, x_s: torch.Tensor, batch_shape: tuple
    ) -> torch.Tensor:
        """Compute DenseMLP from pre-quantized UE8M0 FP8 input ``(x_fp8, x_s)``."""
        gate_up = _linear_fp8_prequant(x_fp8, x_s, self._w13_fp8, batch_shape)
        return self._mlp_tail(gate_up)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._w13 is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            gate_up = _linear_fp8_or_bf16(x, self._w13, self._w13_fp8)
            return self._mlp_tail(gate_up)
        act = F.silu(F.linear(x, self.w1)) * F.linear(x, self.w3)
        return _linear_fp8_or_bf16(act, self.w2, self._w2_fp8)

    def __call__(self, x):
        return self.forward(x)


class Hy4DflyAttention(Hy4GatedMla):
    """Draft-layer attention: the frozen parent's gated-MLA form (dual q_lora
    projections, compressed latent + rope KV, per-head sigmoid gate,
    learnable sinks with row-max subtraction, o_proj + post_proj_norm) minus
    the indexer, with the DFly reuse mask replacing the parent's
    causal/indexer mask.

    Mask semantics (vLLM ``_build_dfly_reuse_indices_kernel``,
    dfly_inputs.py:161-213): the query block (S rows) was just appended to
    the shared cache (rows K-S .. K-1; anchor = row K-S); a query at block
    offset ``s`` sees
      * history rows selected by the target index layer's top-k snapshot,
        restricted to ids ``< K-S-w`` (``w = dfly_context_local_window``; 0
        in the released config — NOT the target's sliding_window 512),
      * the local window rows ``[K-S-w, K-S)``,
      * the causal block rows ``[K-S, K-S+s]``.
    ``history_indices=None`` falls back to the full history ``[0, K-S-w)``
    (oracle runs without index share).

    KV protocol: the caller passes an :class:`OracleKVCache` keyed by DRAFT
    layer ids, pre-populated with the shared target KV rows for each layer
    (the engine aliases draft layer ``i`` with target layer
    ``dfly_target_kv_layers[i]``, vLLM ``HYV4DFlyTargetReuse``); this module
    only appends the query block's latent/rope.
    """

    def __init__(self, args: Hy4DflyArgs, lw: Dict, layer_id: int, rope: Hy4Rope):
        heads = args.heads_for(layer_id)
        expected = {
            W.hy4_q_a_w: (args.q_lora_rank, args.dim),
            W.mla_q_a_ln_gamma: (args.q_lora_rank,),
            args.q_b_key(layer_id): (
                heads * (args.qk_nope + args.qk_rope),
                args.q_lora_rank,
            ),
            W.hy4_kv_a_w: (args.kv_lora_rank + args.qk_rope, args.dim),
            W.mla_kv_a_ln_gamma: (args.kv_lora_rank,),
            W.hy4_kv_kc: (heads * args.qk_nope * args.kv_lora_rank,),
            W.hy4_kv_vc: (heads * args.v_head * args.kv_lora_rank,),
            args.gate_key(layer_id): (heads * args.v_head, args.dim),
            args.o_key(layer_id): (args.dim, heads * args.v_head),
            W.hy4_attn_sink: (heads,),
        }
        if W.hy4_post_proj_norm in lw:
            expected[W.hy4_post_proj_norm] = (args.dim,)
        missing = sorted(key for key in expected if key not in lw)
        if missing:
            raise ValueError(
                f"HY4_DFLY_WEIGHT_MISSING: draft layer {layer_id} misses {missing}"
            )
        for key, shape in expected.items():
            tensor = lw[key]
            # The kv_b slices arrive flat [H*nope*lora] OR head-major
            # [H, nope, lora] depending on the loader's split path — the
            # parent consumes both (``.view(heads, nope, kv_lora)``), so
            # validate by numel and rank<=3 for those two keys.
            if key in (W.hy4_kv_kc, W.hy4_kv_vc):
                if tensor.numel() != shape[0] or tensor.dim() > 3:
                    raise ValueError(
                        f"HY4_DFLY_WEIGHT_SHAPE: draft layer {layer_id} {key} "
                        f"{tuple(tensor.shape)} != flat {shape} (or its 3-D view)"
                    )
            elif tuple(tensor.shape) != shape:
                raise ValueError(
                    f"HY4_DFLY_WEIGHT_SHAPE: draft layer {layer_id} {key} "
                    f"{tuple(tensor.shape)} != {shape}"
                )
        super().__init__(args, lw, layer_id, rope, indexer=None)
        qa_s = lw[W.hy4_dfly_q_a_s] if W.hy4_dfly_q_a_s in lw else None
        kva_s = lw[W.hy4_dfly_kv_a_s] if W.hy4_dfly_kv_a_s in lw else None
        self._q_kv_a_fp8 = None
        self._q_kv_a_out_cols = self.q_lora + self.kv_lora + self.rope_dim
        self._q_a_s_raw = None
        self._kv_a_s_raw = None
        if _dfly_qa_kva_fp8_usable(self.q_a, qa_s, self.kv_a, kva_s):
            kv_rows = int(self.kv_a.shape[0])
            kv_pad_rows = ((kv_rows + 127) // 128) * 128
            pad = kv_pad_rows - kv_rows
            kva_pad = (
                torch.cat(
                    [
                        self.kv_a,
                        torch.zeros(
                            (pad, args.dim),
                            dtype=self.kv_a.dtype,
                            device=self.kv_a.device,
                        ),
                    ],
                    dim=0,
                )
                if pad > 0
                else self.kv_a
            )
            w_cat = torch.cat([self.q_a, kva_pad], dim=0).contiguous()
            s_cat = torch.cat([qa_s, kva_s], dim=0).contiguous()
            _, self._q_kv_a_fp8 = _prepare_fp8_linear(w_cat, s_cat)
            self._q_a_s_raw = qa_s
            self._kv_a_s_raw = kva_s
        elif (qa_s is not None and self.q_a.dtype == torch.float8_e4m3fn) or (
            kva_s is not None and self.kv_a.dtype == torch.float8_e4m3fn
        ):
            self.q_a, _ = _prepare_fp8_linear(self.q_a, qa_s)
            self.kv_a, _ = _prepare_fp8_linear(self.kv_a, kva_s)
            if (
                self.q_a.is_cuda
                and self.kv_a.is_cuda
                and self.q_a.dtype == torch.bfloat16
                and self.kv_a.dtype == torch.bfloat16
                and self.q_a.shape[1] == self.kv_a.shape[1]
                and self.q_lora in (512, 1024, 2048)
                and self.kv_lora == 512
                and self.rope_dim == 64
                and int(self.q_a.shape[0]) == self.q_lora
                and int(self.kv_a.shape[0]) == self.kv_lora + self.rope_dim
            ):
                self._q_kv_a = torch.cat([self.q_a, self.kv_a], dim=0).contiguous()
                self.q_a = self._q_kv_a[: self.q_lora]
                self.kv_a = self._q_kv_a[self.q_lora :]
                self._q_kv_a_ptrs = (self.q_a.data_ptr(), self.kv_a.data_ptr())
        # DFly local window (config dfly_context_local_window), distinct from
        # the parent's target sliding_window field.
        self.dfly_window = int(args.context_local_window)
        # R8 K3 dispatch (dfly_kernels.build_dfly_reuse_mask): DEFAULT ON;
        # gate miss keeps the eager mask body below verbatim. Flip state
        # rides the spec config (``use_dfly_kernels``, default True);
        # tests pin the eager bodies by setting it False.
        self.use_dfly_kernels = bool(args.use_dfly_kernels)

    def _wants_pre_gate_fp8(self) -> bool:
        return bool(
            (self._gate_fp8 is not None and bool(self._gate_fp8[2]))
            or (self._q_kv_a_fp8 is not None and bool(self._q_kv_a_fp8[2]))
        )

    def _eval_q_kv_a(
        self,
        hidden: torch.Tensor,
        *,
        pre_gate_fp8: Optional[tuple] = None,
    ) -> torch.Tensor:
        if (
            self._q_kv_a_fp8 is not None
            and pre_gate_fp8 is not None
            and bool(self._q_kv_a_fp8[2])
            and not hidden.requires_grad
        ):
            out = _linear_fp8_prequant(
                pre_gate_fp8[0],
                pre_gate_fp8[1],
                self._q_kv_a_fp8,
                hidden.shape[:-1],
            )
            return out[..., : self._q_kv_a_out_cols]
        if (
            self._q_kv_a_fp8 is not None
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not hidden.requires_grad
        ):
            out = _linear_fp8_or_bf16(hidden, self._q_kv_a, self._q_kv_a_fp8)
            return out[..., : self._q_kv_a_out_cols]
        return F.linear(hidden, self._q_kv_a)

    def _project(
        self,
        hidden: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        *,
        pre_gate_fp8: Optional[tuple] = None,
    ):
        if (
            self._q_kv_a_fp8 is None
            or not hidden.is_cuda
            or hidden.dtype != torch.bfloat16
            or torch.is_grad_enabled()
            or hidden.requires_grad
        ):
            if self._q_kv_a_fp8 is not None and self.q_a.dtype == torch.float8_e4m3fn:
                # Rare grad/CPU fallback on FP8 draft q_a/kv_a.
                q_a_bf16, _ = _prepare_fp8_linear(self.q_a, self._q_a_s_raw)
                kv_a_bf16, _ = _prepare_fp8_linear(self.kv_a, self._kv_a_s_raw)
                q_resid = hy4_rmsnorm(F.linear(hidden, q_a_bf16), self.q_a_ln, self.eps)
                compressed_kv = F.linear(hidden, kv_a_bf16)
                q = _linear_fp8_or_bf16(q_resid, self.q_b, self._q_b_fp8).view(
                    *hidden.shape[:-1], self.heads, -1
                )
                gate = _linear_fp8_or_bf16(hidden, self.gate_w, self._gate_fp8).view(
                    *hidden.shape[:-1], self.heads, self.v
                )
                self._kv_rope_fused = False
                latent, k_rope = compressed_kv.split(
                    [self.kv_lora, self.rope_dim], dim=-1
                )
                latent = hy4_rmsnorm(latent, self.kv_a_ln, self.eps)
                return q, gate, latent, k_rope, q_resid
            return super()._project(hidden, cos, sin, pre_gate_fp8=pre_gate_fp8)
        B, S, _ = hidden.shape
        qkv = self._eval_q_kv_a(hidden, pre_gate_fp8=pre_gate_fp8)
        fused_kv_row = None
        q_fp8_pair = None
        if cos is not None and sin is not None and self.use_fused_kv_write:
            want_q_fp8 = (
                self._q_b_fp8 is not None
                and bool(self._q_b_fp8[2])
                and not hidden.requires_grad
            )
            fused = fused_kv_write.fused_qkv_norm_rope(
                qkv.contiguous(),
                self.q_a_ln,
                self.kv_a_ln,
                cos,
                sin,
                q_lora=self.q_lora,
                kv_lora=self.kv_lora,
                rope_dim=self.rope_dim,
                eps=self.eps,
                return_q_fp8_ue8m0=want_q_fp8,
            )
            if fused is not None:
                q_out, fused_kv_row = fused
                if want_q_fp8:
                    q_fp8_pair = q_out
                    q_resid = None
                else:
                    q_resid = q_out
        if fused_kv_row is None:
            q_raw, compressed_kv = qkv.split(
                [self.q_lora, self.kv_lora + self.rope_dim], dim=-1
            )
            q_resid = hy4_rmsnorm(q_raw, self.q_a_ln, self.eps)
        if q_fp8_pair is not None:
            q = _linear_fp8_prequant(
                q_fp8_pair[0], q_fp8_pair[1], self._q_b_fp8, (B, S)
            ).view(B, S, self.heads, -1)
        else:
            q = _linear_fp8_or_bf16(q_resid, self.q_b, self._q_b_fp8).view(
                B, S, self.heads, -1
            )
        if (
            pre_gate_fp8 is not None
            and self._gate_fp8 is not None
            and bool(self._gate_fp8[2])
            and not hidden.requires_grad
        ):
            gate = _linear_fp8_prequant(
                pre_gate_fp8[0], pre_gate_fp8[1], self._gate_fp8, (B, S)
            ).view(B, S, self.heads, self.v)
        else:
            gate = _linear_fp8_or_bf16(hidden, self.gate_w, self._gate_fp8).view(
                B, S, self.heads, self.v
            )
        if fused_kv_row is not None:
            self._kv_rope_fused = True
            latent, k_rope = fused_kv_row.split([self.kv_lora, self.rope_dim], dim=-1)
            return q, gate, latent, k_rope, q_resid
        fused_row = None
        if cos is not None and sin is not None and self.use_fused_kv_write:
            fused_row = fused_kv_write.fused_kv_norm_rope(
                compressed_kv, self.kv_a_ln, cos, sin, eps=self.eps
            )
        self._kv_rope_fused = fused_row is not None
        if fused_row is not None:
            latent, k_rope = fused_row.split([self.kv_lora, self.rope_dim], dim=-1)
        else:
            latent, k_rope = compressed_kv.split([self.kv_lora, self.rope_dim], dim=-1)
            latent = hy4_rmsnorm(latent, self.kv_a_ln, self.eps)
        return q, gate, latent, k_rope, q_resid

    def _reuse_mask(
        self,
        B: int,
        S: int,
        K: int,
        history_indices: Optional[torch.Tensor],
        device,
    ) -> torch.Tensor:
        """[B, 1, S, K] bool, True = masked. Block rows are K-S .. K-1.

        Flag on + gate hit: ONE Triton launch (K3) computes the same
        integers bit-exactly — the eager body below stays as the reference
        and the gate-miss fallback; flag off: eager verbatim (the
        byte-identical pre-R8 path)."""
        if self.use_dfly_kernels:
            mask = dfly_kernels.build_dfly_reuse_mask(
                history_indices=history_indices,
                batch_size=B,
                width=S,
                cache_len=K,
                window=self.dfly_window,
                device=device,
            )
            if mask is not None:
                return mask.unsqueeze(1)
        return self._reuse_mask_eager(B, S, K, history_indices, device)

    def _reuse_mask_eager(
        self,
        B: int,
        S: int,
        K: int,
        history_indices: Optional[torch.Tensor],
        device,
    ) -> torch.Tensor:
        """The pre-R8 eager mask body (the K3 parity reference, kept
        verbatim)."""
        block_start = K - S
        if block_start < 0:
            raise ValueError(
                f"HY4_DFLY_CACHE: cache rows {K} smaller than the query block {S}"
            )
        window = self.dfly_window
        rows = torch.arange(K, device=device)
        q_off = torch.arange(S, device=device)
        window_rows = (rows >= block_start - window) & (rows < block_start)
        block = (rows[None, :] >= block_start) & (
            rows[None, :] <= block_start + q_off[:, None]
        )
        if history_indices is None:
            history = rows < (block_start - window)
            visible = (
                history[None, None, None, :]
                | window_rows[None, None, None, :]
                | block[None, None, :, :]
            )
        else:
            if history_indices.dim() != 2 or history_indices.shape[0] != B:
                raise ValueError(
                    "HY4_DFLY_HISTORY: history_indices must be [B, T], got "
                    f"{tuple(history_indices.shape)} for B={B}"
                )
            indices = history_indices.to(device=device, dtype=torch.long)
            win_start = block_start - window
            valid = (indices >= 0) & (indices < win_start)
            scratch = torch.where(valid, indices, torch.full_like(indices, K))
            keep = torch.zeros(B, K + 1, dtype=torch.bool, device=device)
            keep.scatter_(1, scratch, True)
            selected = keep[:, :K]
            if int(indices.shape[1]) > 0:
                h0 = indices[:, :1]
                dense_sel = (h0 == -2) & (rows[None, :] < win_start)
                t_hist = int(indices.shape[1])
                rec_base = max(win_start - t_hist, 0)
                rec_sel = (
                    (h0 == -3)
                    & (rows[None, :] >= rec_base)
                    & (rows[None, :] < win_start)
                )
                selected = selected | dense_sel | rec_sel
            else:
                selected = selected | (rows[None, :] < win_start)
            visible = (
                selected[:, None, None, :]
                | window_rows[None, None, None, :]
                | block[None, None, :, :]
            )
        return ~visible

    def forward(
        self,
        hidden: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        cache: Optional[OracleKVCache] = None,
        history_indices: Optional[torch.Tensor] = None,
        *,
        cos_sin=None,
        step_index_cache: Optional[Dict] = None,
        pre_gate_fp8: Optional[tuple] = None,
        skip_post_norm: bool = False,
    ):
        """hidden [B, S, C]; position_ids [3, B, S] or [B, S] (global
        positions of the query block); returns the post-normed attention
        output [B, S, C] (parent contract; raw o_proj output when
        ``skip_post_norm=True`` for fused post_norm+add+post_ln)."""
        B, S, C = hidden.shape
        if cos_sin is not None:
            cos, sin = cos_sin
        else:
            cos, sin = self.rope.cos_sin(position_ids, self.layer_type)
        if cache is not None:
            try:
                cp_plan = cache.cp_plan
            except AttributeError:
                cp_plan = None
            if cp_plan is not None:
                out, _ = self._forward_cp_impl(
                    hidden,
                    position_ids,
                    cache,
                    cos=cos,
                    sin=sin,
                    step_index_cache=step_index_cache,
                )
                return out
        direct_paged = (
            cache is not None
            and cache.supports_direct_paged
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )
        kv_pool = None
        kv_3d = None
        kv_stride_slots = 0
        q_pe_deferred = False
        latent_full, rope_full = None, None

        if direct_paged:
            kv_pool, kv_3d, kv_stride_slots = cache.kv_pool_meta(self.layer_id)
            fused_q_res = None
            want_q_fp8 = False
            try:
                kv_is_nvfp4 = bool(kv_pool.is_nvfp4)
            except AttributeError:
                kv_is_nvfp4 = False
            if (
                self.use_fused_kv_write
                and kv_pool.dtype in (torch.bfloat16, torch.uint8)
                and not kv_is_nvfp4
                and kv_pool.device == hidden.device
                and (
                    (self._q_kv_a_fp8 is not None and not hidden.requires_grad)
                    or (
                        self._q_kv_a is not None
                        and self._q_kv_a_ptrs
                        == (self.q_a.data_ptr(), self.kv_a.data_ptr())
                    )
                )
            ):
                qkv = self._eval_q_kv_a(hidden, pre_gate_fp8=pre_gate_fp8)
                validate = not cache.graph_mode
                flags = kv_pool._flags() if validate else kv_pool.table
                want_q_fp8 = (
                    self._q_b_fp8 is not None
                    and bool(self._q_b_fp8[2])
                    and not hidden.requires_grad
                )
                fused_q_res = fused_kv_write.fused_qkv_norm_rope_paged_write(
                    qkv,
                    self.q_a_ln,
                    self.kv_a_ln,
                    cos,
                    sin,
                    kv_pool.flat,
                    cache.write_starts_t,
                    kv_pool.table,
                    flags,
                    q_lora=self.q_lora,
                    kv_lora=self.kv_lora,
                    rope_dim=self.rope_dim,
                    seq=kv_pool.seq,
                    row_stride=kv_pool.row,
                    n_blocks=kv_pool.n_blocks,
                    eps=self.eps,
                    validate=validate,
                    return_q_fp8_ue8m0=want_q_fp8,
                )
                if fused_q_res is not None and validate and bool(flags.any()):
                    raise RuntimeError(
                        f"HY4_PAGED_BLOCK_ID: tag={kv_pool.tag} layer "
                        f"{self.layer_id}: invalid block id in fused write "
                        f"(pool [0, {kv_pool.n_blocks}))"
                    )
            if fused_q_res is not None:
                if want_q_fp8:
                    q = _linear_fp8_prequant(
                        fused_q_res[0], fused_q_res[1], self._q_b_fp8, (B, S)
                    ).view(B, S, self.heads, -1)
                else:
                    q = _linear_fp8_or_bf16(fused_q_res, self.q_b, self._q_b_fp8).view(
                        B, S, self.heads, -1
                    )
                if (
                    pre_gate_fp8 is not None
                    and self._gate_fp8 is not None
                    and bool(self._gate_fp8[2])
                    and not hidden.requires_grad
                ):
                    gate = _linear_fp8_prequant(
                        pre_gate_fp8[0], pre_gate_fp8[1], self._gate_fp8, (B, S)
                    ).view(B, S, self.heads, self.v)
                else:
                    gate = _linear_fp8_or_bf16(
                        hidden, self.gate_w, self._gate_fp8
                    ).view(B, S, self.heads, self.v)
                q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
                can_flash = (
                    self.use_flash_mla_decode
                    and flash_mla_decode.can_use_flash_mla(
                        q_pass, self.sink, self.kv_lora, self.rope_dim, window=None
                    )
                )
                q_pe_deferred = True
            else:
                q, gate, latent, k_rope, _ = self._project(
                    hidden, cos, sin, pre_gate_fp8=pre_gate_fp8
                )
                q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
                can_flash = (
                    self.use_flash_mla_decode
                    and flash_mla_decode.can_use_flash_mla(
                        q_pass, self.sink, self.kv_lora, self.rope_dim, window=None
                    )
                )
                if can_flash and self._kv_rope_fused:
                    q_pe_deferred = True
                else:
                    q_rot, k_rope = self._rope_qk(q_rot, k_rope, cos, sin, B, S)
                cache.write_only(self.layer_id, latent, k_rope)
            K = int(cache.K_max)
        else:
            q, gate, latent, k_rope, _ = self._project(
                hidden, cos, sin, pre_gate_fp8=pre_gate_fp8
            )
            q_pass, q_rot = q.split([self.nope, self.rope_dim], dim=-1)
            can_flash = (
                self.use_flash_mla_decode
                and 1 <= S <= flash_mla_decode.PREFILL_MAX_Q_LEN
                and flash_mla_decode.can_use_flash_mla(
                    q_pass, self.sink, self.kv_lora, self.rope_dim, window=None
                )
            )
            if can_flash and self._kv_rope_fused:
                q_pe_deferred = True
            else:
                q_rot, k_rope = self._rope_qk(q_rot, k_rope, cos, sin, B, S)
            if cache is not None:
                latent_full, rope_full = cache.update(self.layer_id, latent, k_rope)
                K = latent_full.shape[1]
            else:
                latent_full, rope_full = latent, k_rope
                K = latent_full.shape[1]

        flash_attn = None
        if can_flash:
            q_pe_cos_sin = (cos, sin) if q_pe_deferred else None
            use_o_fp8_ue8m0 = (
                self._o_fp8 is not None
                and bool(self._o_fp8[2])
                and hidden.is_cuda
                and hidden.dtype == torch.bfloat16
                and not hidden.requires_grad
            )
            if direct_paged:
                sink_pad = self._get_sink_pad()
                if history_indices is None:
                    flash_attn = flash_mla_decode.direct_paged_window_flash_mla(
                        q_nope=q_pass,
                        q_pe=q_rot,
                        kc=self.kc,
                        vc=self.vc,
                        gate=gate,
                        sink=self.sink,
                        kv_3d=kv_3d,
                        table=kv_pool.table,
                        seq=kv_pool.seq,
                        stride_slots=kv_stride_slots,
                        n_blocks=kv_pool.n_blocks,
                        ends=cache.ends,
                        q_len=S,
                        window=None,
                        max_width=K,
                        scale=self.scale,
                        step_index_cache=step_index_cache,
                        q_pe_cos_sin=q_pe_cos_sin,
                        return_fp8_ue8m0=use_o_fp8_ue8m0,
                        sink_pad=sink_pad,
                    )
                else:
                    flash_attn = flash_mla_decode.direct_dfly_reuse_paged_flash_mla(
                        q_nope=q_pass,
                        q_pe=q_rot,
                        kc=self.kc,
                        vc=self.vc,
                        gate=gate,
                        sink=self.sink,
                        kv_3d=kv_3d,
                        table=kv_pool.table,
                        seq=kv_pool.seq,
                        stride_slots=kv_stride_slots,
                        n_blocks=kv_pool.n_blocks,
                        ends=cache.ends,
                        q_len=S,
                        history_indices=history_indices,
                        dfly_window=self.dfly_window,
                        max_visible=K,
                        scale=self.scale,
                        step_index_cache=step_index_cache,
                        q_pe_cos_sin=q_pe_cos_sin,
                        return_fp8_ue8m0=use_o_fp8_ue8m0,
                        sink_pad=sink_pad,
                    )
            elif history_indices is None:
                kv_lens = cache.kv_lens(self.layer_id) if cache is not None else None
                if kv_lens is None:
                    if step_index_cache is not None:
                        lkey = ("dfly_lens", B, K, hidden.device)
                        kv_lens = (
                            step_index_cache[lkey] if lkey in step_index_cache else None
                        )
                        if kv_lens is None:
                            kv_lens = torch.full(
                                (B,), K, dtype=torch.long, device=hidden.device
                            )
                            step_index_cache[lkey] = kv_lens
                    else:
                        kv_lens = torch.full(
                            (B,), K, dtype=torch.long, device=hidden.device
                        )
                if S <= flash_mla_decode.PREFILL_MAX_Q_LEN:
                    flash_attn = flash_mla_decode.dense_causal_flash_mla(
                        q_nope=q_pass,
                        q_pe=q_rot,
                        kc=self.kc,
                        vc=self.vc,
                        gate=gate,
                        sink=self.sink,
                        latent_full=latent_full,
                        rope_full=rope_full,
                        kv_lens=kv_lens,
                        q_len=S,
                        scale=self.scale,
                        step_index_cache=step_index_cache,
                        q_pe_cos_sin=q_pe_cos_sin,
                        return_fp8_ue8m0=use_o_fp8_ue8m0,
                    )
            else:
                max_vis = min(K, int(history_indices.shape[1]) + self.dfly_window + S)
                if (
                    self.use_dfly_kernels
                    and history_indices.dim() == 2
                    and int(history_indices.shape[0]) == B
                ):
                    flash_attn = flash_mla_decode.direct_dfly_reuse_flash_mla(
                        q_nope=q_pass,
                        q_pe=q_rot,
                        kc=self.kc,
                        vc=self.vc,
                        gate=gate,
                        sink=self.sink,
                        latent_full=latent_full,
                        rope_full=rope_full,
                        history_indices=history_indices,
                        dfly_window=self.dfly_window,
                        max_visible=max_vis,
                        scale=self.scale,
                        step_index_cache=step_index_cache,
                        q_pe_cos_sin=q_pe_cos_sin,
                        return_fp8_ue8m0=use_o_fp8_ue8m0,
                    )
                if flash_attn is None:
                    neg_mask = self._reuse_mask(B, S, K, history_indices, hidden.device)
                    flash_attn = flash_mla_decode.compact_neg_mask_flash_mla(
                        q_nope=q_pass,
                        q_pe=q_rot,
                        kc=self.kc,
                        vc=self.vc,
                        gate=gate,
                        sink=self.sink,
                        latent_full=latent_full,
                        rope_full=rope_full,
                        neg_mask=neg_mask,
                        max_visible=max_vis,
                        scale=self.scale,
                        q_pe_cos_sin=q_pe_cos_sin,
                        return_fp8_ue8m0=use_o_fp8_ue8m0,
                    )

        if flash_attn is not None:
            attn = flash_attn
        else:
            if latent_full is None:
                latent_full, rope_full = cache.read_full(self.layer_id)
            if q_pe_deferred:
                q_rot, _ = apply_hy4_rope(
                    q_rot, self._k_rope_stub(B, S, q_rot), cos, sin
                )
            key, value = self._expand_kv(latent_full, rope_full)
            q_full = torch.cat([q_pass, q_rot], dim=-1).transpose(1, 2)  # [B, H, S, qk]

            scores = (
                torch.matmul(q_full.float(), key.float().transpose(-1, -2)) * self.scale
            )
            kv_lens_eager = cache.kv_lens(self.layer_id) if cache is not None else None
            if history_indices is None and kv_lens_eager is not None:
                neg_mask = self._causal_mask(kv_lens_eager, S, K, hidden.device)
            else:
                neg_mask = self._reuse_mask(B, S, K, history_indices, hidden.device)
            scores = scores.masked_fill(neg_mask, float("-inf"))
            # Sinks: append one logit column per head, subtract the row max, then
            # drop the sink column after softmax (parent / reference math).
            sink_col = self.sink.view(1, self.heads, 1, 1).expand(B, self.heads, S, 1)
            combined = torch.cat([scores, sink_col.to(scores.dtype)], dim=-1)
            combined = combined - combined.max(dim=-1, keepdim=True).values
            probs = torch.softmax(combined, dim=-1)
            probs = probs[..., :-1]

            attn = torch.matmul(probs.to(value.dtype), value)  # [B, H, S, v]
            gate_sig = torch.sigmoid(gate).transpose(1, 2)  # [B, H, S, v]
            attn = attn * gate_sig
            attn = attn.transpose(1, 2).reshape(B, S, self.heads * self.v)
        if not torch.is_tensor(attn):
            out = self._linear_o_fp8_prequant(attn[0], attn[1], B, S)
        else:
            out = self._linear_o(attn)
        if self.post_norm is not None and not skip_post_norm:
            return hy4_rmsnorm(out, self.post_norm, self.eps)
        return out


class Hy4DflyLayer:
    """One DFLY draft decoder layer: plain pre-norm residual (NO iHC — the
    dfly checkpoint has no ``hc_*`` tensors).

    Matches vLLM's ``(hidden, residual)`` decoder contract
    (``HYV4DFlyDecoderLayer`` -> ``HYV4DecoderLayer``; final
    ``norm(hidden + residual)``, dfly.py:297-312):
    ``x' = x + attn(ln1(x))`` then ``x'' = x' + mlp(ln2(x'))``.
    """

    def __init__(self, args: Hy4DflyArgs, lw: Dict, layer_id: int, rope: Hy4Rope):
        for key in (W.pre_ln_gamma, W.post_ln_gamma):
            if key not in lw or tuple(lw[key].shape) != (args.dim,):
                raise ValueError(
                    f"HY4_DFLY_WEIGHT_SHAPE: draft layer {layer_id} {key} "
                    f"must be [{args.dim}]"
                )
        self.args = args
        self.layer_id = layer_id
        self.eps = args.norm_eps
        self.input_ln = lw[W.pre_ln_gamma]
        self.post_ln = lw[W.post_ln_gamma]
        self.attn = Hy4DflyAttention(args, lw, layer_id, rope)
        self.mlp = Hy4DflyDenseMlp(args, lw)

    def _forward_step(
        self,
        hidden: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        cache: Optional[Any] = None,
        history_indices: Optional[torch.Tensor] = None,
        *,
        cos_sin=None,
        step_index_cache: Optional[Dict] = None,
        prefused_normed: Optional[torch.Tensor] = None,
        prefused_gate_fp8: Optional[tuple] = None,
        next_ln: Optional[torch.Tensor] = None,
        next_want_gate_fp8: bool = False,
        need_next_hidden: bool = True,
        inplace_hidden: bool = False,
        write_cache_store_impl: Optional[Any] = None,
    ):
        normed = (
            prefused_normed
            if prefused_normed is not None
            else hy4_rmsnorm(hidden, self.input_ln, self.eps)
        )
        cp_plan = None
        if cache is not None:
            try:
                cp_plan = cache.cp_plan
            except AttributeError:
                cp_plan = None
        can_fuse_post_norm = (
            self.attn.post_norm is not None
            and cp_plan is None
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous()
            and not torch.is_grad_enabled()
            and not hidden.requires_grad
            and 1 <= int(hidden.shape[-1]) <= 8192
            and torch.version.hip is None
        )
        attn_out = self.attn(
            normed,
            position_ids,
            cache,
            history_indices,
            cos_sin=cos_sin,
            step_index_cache=step_index_cache,
            pre_gate_fp8=prefused_gate_fp8,
            skip_post_norm=can_fuse_post_norm,
        )
        if write_cache_store_impl is not None:
            write_cache_store_impl(self.layer_id)
        want_mlp_fp8 = (
            self.mlp._w13_fp8 is not None
            and bool(self.mlp._w13_fp8[2])
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
            and not hidden.requires_grad
            and (hidden.shape[-1] % 512) == 0
        )
        fused_post = None
        if can_fuse_post_norm:
            fused_post = dfly_kernels.dfly_norm_add_rmsnorm_ue8m0(
                hidden,
                attn_out,
                self.attn.post_norm,
                self.post_ln,
                self.eps,
                return_fp8_ue8m0=want_mlp_fp8,
                return_bf16=not want_mlp_fp8,
                inplace=inplace_hidden,
            )
            if fused_post is None:
                attn_out = hy4_rmsnorm(attn_out, self.attn.post_norm, self.eps)
        if fused_post is not None:
            hidden, normed_fb, mlp_q, mlp_s = fused_post
            if mlp_q is not None:
                mlp_out = self.mlp.forward_prequant(mlp_q, mlp_s, hidden.shape[:-1])
            else:
                mlp_out = self.mlp(
                    normed_fb
                    if normed_fb is not None
                    else hy4_rmsnorm(hidden, self.post_ln, self.eps)
                )
        elif want_mlp_fp8:
            hidden, normed_fb, mlp_q, mlp_s = add_rmsnorm_with_sum(
                hidden,
                attn_out,
                self.post_ln,
                self.eps,
                return_fp8_ue8m0=True,
                return_bf16=False,
            )
            if mlp_q is not None:
                mlp_out = self.mlp.forward_prequant(mlp_q, mlp_s, hidden.shape[:-1])
            else:
                mlp_out = self.mlp(
                    normed_fb
                    if normed_fb is not None
                    else hy4_rmsnorm(hidden, self.post_ln, self.eps)
                )
        else:
            hidden, normed = add_rmsnorm_with_sum(
                hidden, attn_out, self.post_ln, self.eps
            )
            mlp_out = self.mlp(normed)
        if next_ln is not None:
            if next_want_gate_fp8:
                return add_rmsnorm_with_sum(
                    hidden,
                    mlp_out,
                    next_ln,
                    self.eps,
                    return_fp8_ue8m0=True,
                    return_bf16=True,
                )
            if not need_next_hidden:
                return None, add_rmsnorm(hidden, mlp_out, next_ln, self.eps)
            return add_rmsnorm_with_sum(hidden, mlp_out, next_ln, self.eps)
        return hidden + mlp_out, None

    def forward(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Optional[OracleKVCache] = None,
        history_indices: Optional[torch.Tensor] = None,
        *,
        cos_sin=None,
        step_index_cache: Optional[Dict] = None,
    ) -> torch.Tensor:
        out, _ = self._forward_step(
            hidden,
            position_ids,
            cache,
            history_indices,
            cos_sin=cos_sin,
            step_index_cache=step_index_cache,
        )
        return out

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Hy4DflyProposeResult(NamedTuple):
    """One draft propose step's outputs (vLLM ``HYV4DFlyQueryModel`` loop).

    ``draft_tokens`` uses greedy argmax (the vLLM greedy oracle sampling;
    the production gumbel/probabilistic strategy wraps ``step_logits``).
    """

    draft_tokens: torch.Tensor  # [B, N] long — greedy argmax per step
    step_hiddens: torch.Tensor  # [B, N, C] — corrected hiddens fed to the head
    step_logits: torch.Tensor  # [B, N, V] — shared target lm_head logits
    step_confidence: torch.Tensor  # [B, N] — sigmoid confidence per step
    query_hiddens: torch.Tensor  # [B, Q, C] — final-normed block hiddens


class Hy4DflyDraft:
    """The DFLY draft model: fusion + 5 plain draft layers + hidden
    correction + confidence head over a shared target embedding/lm_head.

    Weight layout: ``gw`` / ``layer_weights`` dicts keyed by ``W`` names
    (per-layer attention/MLP/norm tensors, dequantized to the compute dtype
    by the loader when the checkpoint stores e4m3 + ``weight_scale_inv``)
    plus the :class:`DflyW` global keys for the DFLY-only tensors.
    ``gw[W.embedding]`` is the shared target embedding; the lm_head is passed
    per call (engine-owned, vLLM ``share_target_lm_head``).
    """

    def __init__(
        self,
        args: Hy4DflyArgs,
        gw: Dict,
        layer_weights: List[Dict],
        rope: Optional[Hy4Rope] = None,
    ):
        if not args.is_dfly_args:
            raise ValueError(
                "HY4_DFLY_ARGS: Hy4DflyDraft requires Hy4DflyArgs (the draft "
                "key overrides and dfly_* fields), got "
                f"{type(args).__name__}"
            )
        if len(layer_weights) != args.n_layers:
            raise ValueError(
                f"HY4_DFLY_LAYERS: {len(layer_weights)} layer weight dicts for "
                f"dfly_num_hidden_layers={args.n_layers}"
            )
        required_globals = (W.embedding, W.final_ln_gamma) + _DFLY_GLOBAL_KEYS
        missing = sorted(key for key in required_globals if key not in gw)
        if missing:
            raise ValueError(
                f"HY4_DFLY_WEIGHT_MISSING: draft globals missing {missing}"
            )
        if gw[W.embedding].dim() != 2 or gw[W.embedding].shape[1] != args.dim:
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: shared embedding {tuple(gw[W.embedding].shape)}"
                f" must be [V, {args.dim}]"
            )
        if tuple(gw[W.final_ln_gamma].shape) != (args.dim,):
            raise ValueError(
                f"HY4_DFLY_WEIGHT_SHAPE: final_norm {tuple(gw[W.final_ln_gamma].shape)}"
                f" != {(args.dim,)}"
            )
        self.args = args
        self.eps = args.norm_eps
        self.embed = gw[W.embedding]
        self.final_ln = gw[W.final_ln_gamma]
        self.fusion = Hy4DflyFusion(args, gw)
        self.hidden_correction = Hy4DflyHiddenCorrection(args, gw)
        self.confidence_head = Hy4DflyConfidenceHead(args, gw)
        self.rope = rope if rope is not None else Hy4Rope(args)
        self.layers = [
            Hy4DflyLayer(args, layer_weights[i], i, self.rope)
            for i in range(args.n_layers)
        ]
        widths = {layer.mlp.inter for layer in self.layers}
        if len(widths) > 1:
            raise ValueError(
                f"HY4_DFLY_MLP_WIDTH: inconsistent draft MLP widths {sorted(widths)}"
            )
        self.mlp_inter = next(iter(widths)) if widths else None

    # ------------------------------------------------------------------
    # pieces (each maps onto one vLLM method)
    # ------------------------------------------------------------------
    @property
    def is_dfly_args(self) -> bool:
        return True

    @property
    def query_width(self) -> int:
        return self.args.query_width

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed[input_ids]

    def fuse_slot0(
        self,
        embeddings: torch.Tensor,
        target_hidden: torch.Tensor,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        """Replace slot-0 (anchor) embeddings with the fused rows (vLLM
        speculator ``embeddings[::query_width] = mtp_fusion(...)``,
        dfly_speculator.py:84-87; config ``dfly_mtp_fusion = "slot0"``)."""
        if embeddings.dim() != 3 or embeddings.shape[1] < 1:
            raise ValueError(
                f"HY4_DFLY_QUERY_BLOCK: embeddings must be [B, Q, C], got "
                f"{tuple(embeddings.shape)}"
            )
        out = embeddings if inplace else embeddings.clone()
        out[:, 0, :] = self.fusion(out[:, 0, :], target_hidden)
        return out

    def apply_hidden_correction(
        self, hidden: torch.Tensor, previous_ids: torch.Tensor
    ) -> torch.Tensor:
        """vLLM ``HYV4DFlyForCausalLM.apply_hidden_correction`` (dfly.py:365-368):
        ``hidden_correction(hidden, embed(previous_ids))``."""
        return self.hidden_correction(hidden, self.embed_input_ids(previous_ids))

    def history_rows_from_snapshots(
        self, history_snapshots: torch.Tensor, batch_size: int
    ) -> List[torch.Tensor]:
        """Per-draft-layer [B, T] history rows from the target index layers'
        topk snapshots at the anchor (the K2 plane-map semantics,
        ``dfly_kernels.dfly_draft_topk_planes``): draft layer ``i`` reads the
        plane of ``dfly_target_index_layer[i]``; draft layers sharing a
        target index layer share its plane. The rows are zero-copy plane
        VIEWS — the window-member/-1 filtering happens inside the attention
        mask exactly as for the plain oracle form, so the propose/commit
        semantics are UNCHANGED (the snapshot is the raw target topk at the
        anchor; the draft never recomputes it)."""
        if history_snapshots.dim() != 3:
            raise ValueError(
                "HY4_DFLY_HISTORY: history_snapshots must be [producers, B, T], "
                f"got {tuple(history_snapshots.shape)}"
            )
        planes = dfly_kernels.dfly_draft_topk_planes(self.args.target_index_layers)
        expected = (len(set(planes)), batch_size, history_snapshots.shape[2])
        if tuple(history_snapshots.shape) != expected:
            raise ValueError(
                "HY4_DFLY_HISTORY: history_snapshots must be "
                f"{expected} (distinct target index layers, B, topk) for "
                f"B={batch_size}; got {tuple(history_snapshots.shape)}"
            )
        return [history_snapshots[plane] for plane in planes]

    def forward_query(
        self,
        embeddings: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        cache: Optional[OracleKVCache] = None,
        history_indices: Optional[List[Optional[torch.Tensor]]] = None,
        history_snapshots: Optional[torch.Tensor] = None,
        *,
        cos_sin=None,
        slot0_fused_delta: Optional[torch.Tensor] = None,
        inplace_slot0: bool = False,
        write_cache_store_impl: Optional[Any] = None,
    ) -> torch.Tensor:
        """Run the layer stack over the whole query block (vLLM
        ``HYV4DFlyModel.forward`` :297-312) -> final-normed [B, Q, C].

        History: the oracle ``history_indices`` (per-layer [B, T] rows), OR
        ``history_snapshots`` ``[producers, B, T]`` — the target index
        layers' topk snapshots at the anchor, plane-mapped per layer
        (the engine seam's producer form; both feed the same mask
        semantics). Both given at once is ambiguous and fails loud."""
        if history_indices is not None and history_snapshots is not None:
            raise ValueError(
                "HY4_DFLY_HISTORY: pass history_indices (oracle rows) OR "
                "history_snapshots (target topk planes), not both"
            )
        if history_indices is None and history_snapshots is not None:
            history_indices = self.history_rows_from_snapshots(
                history_snapshots, embeddings.shape[0]
            )
        history = (
            [None] * len(self.layers)
            if history_indices is None
            else list(history_indices)
        )
        if len(history) != len(self.layers):
            raise ValueError(
                f"HY4_DFLY_HISTORY: expected {len(self.layers)} per-layer history "
                f"index tensors, got {len(history)}"
            )
        hidden = embeddings
        n_layers = len(self.layers)
        if n_layers == 0:
            if slot0_fused_delta is not None:
                hidden = hidden if inplace_slot0 else hidden.clone()
                hidden[:, 0, :] = hidden[:, 0, :] + self.fusion.gate * slot0_fused_delta
            return hy4_rmsnorm(hidden, self.final_ln, self.eps)
        if cos_sin is None:
            cos_sin = self.rope.cos_sin(position_ids, self.layers[0].attn.layer_type)
        step_index_cache: Dict = {}
        prefused_normed = None
        prefused_gate_fp8 = None
        can_gate_q = (
            hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
            and not hidden.requires_grad
            and (self.args.dim % 512) == 0
        )
        want_gate0 = can_gate_q and self.layers[0].attn._wants_pre_gate_fp8()
        if slot0_fused_delta is not None:
            fused0 = dfly_kernels.dfly_slot0_add_rmsnorm_ue8m0(
                hidden,
                slot0_fused_delta,
                self.fusion.gate,
                self.layers[0].input_ln,
                self.eps,
                return_fp8_ue8m0=want_gate0,
                inplace=inplace_slot0,
            )
            if fused0 is not None:
                hidden, prefused_normed, q0, s0 = fused0
                if q0 is not None:
                    prefused_gate_fp8 = (q0, s0)
            else:
                hidden = hidden if inplace_slot0 else hidden.clone()
                hidden[:, 0, :] = hidden[:, 0, :] + self.fusion.gate * slot0_fused_delta
        if prefused_normed is None and want_gate0:
            n0, q0, s0 = rmsnorm_ue8m0(
                hidden, self.layers[0].input_ln, self.eps, return_bf16=True
            )
            if n0 is not None and q0 is not None:
                prefused_normed = n0
                prefused_gate_fp8 = (q0, s0)
        for i, (layer, layer_history) in enumerate(zip(self.layers, history)):
            has_next = i + 1 < n_layers
            next_ln = self.layers[i + 1].input_ln if has_next else self.final_ln
            next_want_gate = (
                can_gate_q
                and has_next
                and self.layers[i + 1].attn._wants_pre_gate_fp8()
            )
            res = layer._forward_step(
                hidden,
                position_ids,
                cache,
                layer_history,
                cos_sin=cos_sin,
                step_index_cache=step_index_cache,
                prefused_normed=prefused_normed,
                prefused_gate_fp8=prefused_gate_fp8,
                next_ln=next_ln,
                next_want_gate_fp8=next_want_gate,
                need_next_hidden=has_next,
                inplace_hidden=(i > 0 or inplace_slot0),
                write_cache_store_impl=write_cache_store_impl,
            )
            if next_want_gate:
                hidden, prefused_normed, nq, ns = res
                prefused_gate_fp8 = (nq, ns) if nq is not None else None
            else:
                hidden, prefused_normed = res
                prefused_gate_fp8 = None
        return (
            prefused_normed
            if prefused_normed is not None
            else hy4_rmsnorm(hidden, self.final_ln, self.eps)
        )

    # ------------------------------------------------------------------
    # the draft loop (vLLM HYV4DFlyQueryModel.forward, dfly_speculator.py:84-98)
    # ------------------------------------------------------------------
    def propose(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        lm_head: torch.Tensor,
        cache: Optional[OracleKVCache] = None,
        history_indices: Optional[List[Optional[torch.Tensor]]] = None,
        history_snapshots: Optional[torch.Tensor] = None,
    ) -> Hy4DflyProposeResult:
        """One draft propose step.

        * ``input_ids`` [B, Q]: query block — column 0 is the anchor (last
          accepted) token, columns 1..Q-1 must be ``dfly_mask_token_id``
          (the reference fills exactly this block, dfly_inputs.py:95).
        * ``positions`` [B, Q] or [3, B, Q]: global positions anchor ..
          anchor+Q-1.
        * ``target_hidden`` [B, C]: the target's final hidden at the anchor
          row (fused into slot 0's embedding).
        * ``lm_head`` [V, C]: the shared target LM head weight (fp32 for the
          ``enable_lm_head_fp32`` path — dtype is the caller's contract).
        * ``history_indices`` / ``history_snapshots``: the per-layer history
          rows or the target index layers' topk snapshots at the anchor
          (``[producers, B, T]``, plane-mapped — see ``forward_query``).

        Returns per-step corrected hiddens, logits, greedy tokens and
        confidence for ``num_speculative_tokens`` steps. The gumbel /
        probabilistic sampling strategy (vLLM ``draft_sample_method``) wraps
        ``step_logits`` engine-side; inactive-row -1 masking is batch
        plumbing that belongs there too.
        """
        args = self.args
        if input_ids.dim() != 2:
            raise ValueError(
                f"HY4_DFLY_QUERY_BLOCK: input_ids must be [B, Q], got "
                f"{tuple(input_ids.shape)}"
            )
        B, Q = input_ids.shape
        if Q != args.query_width:
            raise ValueError(
                f"HY4_DFLY_QUERY_WIDTH: input_ids has Q={Q} but "
                f"num_speculative_tokens={args.num_speculative_tokens} "
                f"needs Q={args.query_width}"
            )
        if (
            not (input_ids.is_cuda and torch.cuda.is_current_stream_capturing())
            and (input_ids[:, 1:] != args.mask_token_id).any()
        ):
            raise ValueError(
                "HY4_DFLY_QUERY_BLOCK: query columns 1..Q-1 must hold "
                f"dfly_mask_token_id={args.mask_token_id}"
            )
        if tuple(target_hidden.shape) != (B, args.dim):
            raise ValueError(
                f"HY4_DFLY_TARGET_HIDDEN: target_hidden {tuple(target_hidden.shape)}"
                f" != {(B, args.dim)}"
            )
        if lm_head.dim() != 2 or lm_head.shape[1] != args.dim:
            raise ValueError(
                f"HY4_DFLY_LM_HEAD: lm_head {tuple(lm_head.shape)} must be "
                f"[V, {args.dim}]"
            )
        embeddings = self.embed_input_ids(input_ids.long())
        embeddings = self.fuse_slot0(embeddings, target_hidden)
        hidden = self.forward_query(
            embeddings, positions, cache, history_indices, history_snapshots
        )

        previous = input_ids[:, 0].long()
        hiddens = []
        logits = []
        confidences = []
        tokens = []
        for step in range(args.num_speculative_tokens):
            raw = hidden[:, step + 1]
            corrected = (
                self.apply_hidden_correction(raw, previous)
                if args.enable_hidden_correction
                else raw
            )
            step_logits = F.linear(corrected, lm_head)
            token = step_logits.argmax(dim=-1)
            hiddens.append(corrected)
            logits.append(step_logits)
            confidences.append(self.confidence_head.confidence(corrected))
            tokens.append(token)
            previous = token
        return Hy4DflyProposeResult(
            draft_tokens=torch.stack(tokens, dim=1),
            step_hiddens=torch.stack(hiddens, dim=1),
            step_logits=torch.stack(logits, dim=1),
            step_confidence=torch.stack(confidences, dim=1),
            query_hiddens=hidden,
        )

    def __call__(self, *args, **kwargs):
        return self.propose(*args, **kwargs)


__all__ = [
    "DflyW",
    "Hy4DflyArgs",
    "Hy4DflyFusion",
    "Hy4DflyHiddenCorrection",
    "Hy4DflyConfidenceHead",
    "Hy4DflyDenseMlp",
    "Hy4DflyAttention",
    "Hy4DflyLayer",
    "Hy4DflyDraft",
    "Hy4DflyProposeResult",
]
