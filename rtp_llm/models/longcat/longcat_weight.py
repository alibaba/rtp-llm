import functools
import os
from typing import Dict, List, Optional, cast

import torch
import torch.distributed as dist

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.attn_weight import MlaAttnAtomicWeight, MlaConfig
from rtp_llm.model_loader.ffn_weight import (
    FfnAtomicWeight,
    FfnConfig,
    FfnWeight,
    MoeAtomicWeight,
    MoeConfig,
    MoeWeight,
    w13_func_wrap,
)
from rtp_llm.model_loader.load_config import LoadConfig
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.tensor_source import TensorSource
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.deepseek_v2 import DeepSeekV2Weight
from rtp_llm.ops import ParallelismConfig
from rtp_llm.utils.ckpt_file_info import pread_safetensors_dim0_slice
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    concat_0_tranpose,
    identity,
    mla_pad_t,
    stack_,
    stack_moe_w1,
    transpose,
    transpose_pad,
    transpose_slice_k,
    transpose_slice_v,
    zeros,
)

_FASTSAFETENSORS_SINGLE_TENSOR_CAP_BYTES = 3 * 1024 * 1024 * 1024


class _OversizedSafeAtomicWeight(AtomicWeight):
    """AtomicWeight that bypasses fastsafetensors 4 GiB single-tensor caps via direct/sliced reads."""

    def __init__(
        self,
        name: str,
        weights: List[CkptWeightInfo],
        process_fun=identity,
        data_type: Optional[torch.dtype] = None,
        vocab_slice: Optional[int] = None,
        allow_rank0_broadcast: bool = False,
        **kwargs,
    ) -> None:
        self._vocab_slice = vocab_slice
        self._allow_rank0_broadcast = allow_rank0_broadcast
        super().__init__(
            name, weights, process_fun=process_fun, data_type=data_type, **kwargs
        )

    def create_from(self, *args, **kwargs) -> "_OversizedSafeAtomicWeight":
        kwargs.setdefault("vocab_slice", self._vocab_slice)
        kwargs.setdefault("allow_rank0_broadcast", self._allow_rank0_broadcast)
        return _OversizedSafeAtomicWeight(*args, **kwargs)

    def _has_oversized_tensor(self, load_config: LoadConfig) -> bool:
        db = load_config.database
        if db is None:
            return False
        for ckpt_w in self.weights:
            tname = ckpt_w.tensor_name(None)
            if not db.has_tensor(tname):
                continue
            try:
                shape = db.get_tensor_shape(tname)
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                if numel * 2 >= _FASTSAFETENSORS_SINGLE_TENSOR_CAP_BYTES:
                    return True
            except Exception:
                continue
        return False

    def get_tensor_names(self, layer_id, load_config) -> set[str]:
        if layer_id is None and self._has_oversized_tensor(load_config):
            return set()
        return super().get_tensor_names(layer_id, load_config)

    @staticmethod
    def _read_oversized_dim0_slice(
        db,
        shard_path: Optional[str],
        name: str,
        vocab_slice: int,
        convert_type: torch.dtype,
    ) -> torch.Tensor:
        """Read ``[0:vocab_slice]`` via raw pread/O_DIRECT with safe_open fallback."""
        sliced = (
            pread_safetensors_dim0_slice(shard_path, name, 0, vocab_slice)
            if shard_path is not None
            else None
        )
        if sliced is None:
            return db.load_tensor_slice(
                name, (slice(0, vocab_slice), slice(None)), convert_type
            )
        db.note_tensor_slice_read(name, sliced.numel() * sliced.element_size())
        return sliced

    def _load_raw_tensor(
        self,
        tensor_source: TensorSource,
        layer_id: Optional[int],
        device: str,
        load_config: LoadConfig,
    ):
        if self._vocab_slice is not None and layer_id is None:
            db = tensor_source.get_safetensor_database()
            if db is not None:
                convert_type = (
                    self.data_type
                    if self.data_type is not None
                    else load_config.compute_dtype
                )
                target_dev = torch.device(device)
                bcast_backend = (
                    dist.get_backend()
                    if dist.is_initialized() and dist.get_world_size() > 1
                    else ""
                )
                can_bcast = (
                    self._allow_rank0_broadcast
                    and dist.is_initialized()
                    and dist.get_world_size() > 1
                    and (
                        (target_dev.type == "cuda" and bcast_backend == "nccl")
                        or (target_dev.type == "cpu" and bcast_backend == "gloo")
                    )
                )
                world_rank = dist.get_rank() if can_bcast else 0
                before_merge_tensors = []
                for ckpt_w in self.weights:
                    name = ckpt_w.tensor_name(layer_id)
                    if db.has_tensor(name):
                        shape = db.get_tensor_shape(name)
                        if len(shape) >= 1 and int(shape[0]) > self._vocab_slice:
                            shard_path = db.get_tensor_file_path(name)
                            if can_bcast:
                                expected_shape = (
                                    self._vocab_slice,
                                    *(int(d) for d in shape[1:]),
                                )
                                if world_rank == 0:
                                    sliced = self._read_oversized_dim0_slice(
                                        db,
                                        shard_path,
                                        name,
                                        self._vocab_slice,
                                        convert_type,
                                    )
                                    sliced_dev = sliced.to(
                                        device=target_dev, dtype=convert_type
                                    ).contiguous()
                                    if tuple(sliced_dev.shape) != expected_shape:
                                        raise ValueError(
                                            f"{name} slice shape {tuple(sliced_dev.shape)} != {expected_shape}"
                                        )
                                else:
                                    sliced_dev = torch.empty(
                                        expected_shape,
                                        dtype=convert_type,
                                        device=target_dev,
                                    )
                                dist.broadcast(sliced_dev, src=0)
                            else:
                                sliced = self._read_oversized_dim0_slice(
                                    db,
                                    shard_path,
                                    name,
                                    self._vocab_slice,
                                    convert_type,
                                )
                                sliced_dev = sliced.to(
                                    device=target_dev, dtype=convert_type
                                )
                            before_merge_tensors.append(ckpt_w.merge_fun([sliced_dev]))
                            continue
                    before_merge_tensors.append(
                        ckpt_w.merge_fun(
                            [
                                x.to(device)
                                for x in tensor_source.load_tensor(name, convert_type)
                            ]
                        )
                    )
                after = (
                    self.process_fun(before_merge_tensors).to(device).to(convert_type)
                )
                return {self.name: after}
        return super()._load_raw_tensor(tensor_source, layer_id, device, load_config)


def slice_vocab(ts: List[torch.Tensor], vocab_size: int) -> torch.Tensor:
    """Slice padded checkpoint vocab matrices down to configured vocab_size."""
    t = ts[0]
    if t.shape[0] > vocab_size:
        return t[:vocab_size].contiguous()
    return t


def concat_oe_embeds(ts: List[torch.Tensor]) -> torch.Tensor:
    """Concatenate per-head Over-Embedding tables along vocab dim."""
    return torch.cat(ts, dim=0).contiguous()


def stack_oe_projs(ts: List[torch.Tensor]) -> torch.Tensor:
    """Stack [H, oe_dim] Linear projection weights into [N_grams, oe_dim, H] for bmm."""
    return torch.stack([t.transpose(0, 1) for t in ts], dim=0).contiguous()


def fix_merge_lc_w13(
    sub_weight_dict: Dict[str, FfnAtomicWeight]
) -> Dict[str, FfnAtomicWeight]:
    """Merge Lane-1 gate (lc_ffn1_w1) and up (lc_ffn1_w3) weights into lc_ffn1_w13."""
    origin_w1 = sub_weight_dict[W.lc_ffn1_w1]
    origin_w3 = sub_weight_dict[W.lc_ffn1_w3]
    w13 = FfnAtomicWeight(
        name=W.lc_ffn1_w13,
        weights=origin_w1.weights + origin_w3.weights,
        process_fun=functools.partial(
            w13_func_wrap, origin_w1=origin_w1, origin_w3=origin_w3
        ),
        data_type=origin_w1.data_type,
        config=origin_w1.config,
    )
    sub_weight_dict.pop(W.lc_ffn1_w1)
    sub_weight_dict.pop(W.lc_ffn1_w3)
    sub_weight_dict[W.lc_ffn1_w13] = w13
    return sub_weight_dict


class LongCatFfn1Weight(FfnWeight):
    """FfnWeight variant for LongCat-2.5 mlps.1 merging lc_ffn1_w1/w3 into lc_ffn1_w13."""

    def __init__(
        self,
        sub_weights: List[FfnAtomicWeight],
        config: FfnConfig,
        *args,
        **kwargs,
    ):
        sub_weight_dict = {sub_weight.name: sub_weight for sub_weight in sub_weights}
        if W.lc_ffn1_w1 in sub_weight_dict and W.lc_ffn1_w3 in sub_weight_dict:
            self.origin_w1 = sub_weight_dict[W.lc_ffn1_w1]
            self.origin_w3 = sub_weight_dict[W.lc_ffn1_w3]
            sub_weight_dict = fix_merge_lc_w13(sub_weight_dict)
        super().__init__(list(sub_weight_dict.values()), config=config, *args, **kwargs)
        self.w13 = (
            self.sub_weights[W.lc_ffn1_w13]
            if W.lc_ffn1_w13 in self.sub_weights
            else None
        )
        self.w2 = (
            self.sub_weights[W.lc_ffn1_w2] if W.lc_ffn1_w2 in self.sub_weights else None
        )


class LongCat25Weight(DeepSeekV2Weight):
    """LongCat-2.5 weight loader supporting dual-lane ScMoE, zero experts, and OE."""

    q_use_lora = True
    has_e_score_correction_bias = True

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: ParallelismConfig,
        *args,
        **kwargs,
    ):
        super().__init__(model_config, parallelism_config, *args, **kwargs)
        self.world_rank = int(parallelism_config.world_rank)
        self.world_size = int(parallelism_config.world_size)
        extra = self.model_config.longcat_extra_config or {}
        self.has_lane1 = bool(extra["use_scmoe"] if "use_scmoe" in extra else False)
        self.has_oe = bool(
            extra["enable_over_embedding"]
            if "enable_over_embedding" in extra
            else False
        )
        oe_neighbor = int(extra["oe_neighbor_num"] if "oe_neighbor_num" in extra else 5)
        oe_split = int(extra["oe_split_num"] if "oe_split_num" in extra else 4)
        self.oe_num = max(1, (oe_neighbor - 1) * oe_split)
        self.oe_cpu_offload = False
        self.oe_gpu_shard = False
        self._defer_oe_gpu_shard_load = False
        self.offloaded_oe_ckpt_keys: List[str] = []

    def _process_meta(self, meta_dict, weight_keys):
        self.q_use_lora = True
        self.has_e_score_correction_bias = True
        if not any(k.startswith("model.layers.") for k in weight_keys):
            return
        extra = self.model_config.longcat_extra_config or {}
        self.has_lane1 = any("self_attn.1." in k for k in weight_keys)
        self.has_oe = bool(
            extra["enable_over_embedding"]
            if "enable_over_embedding" in extra
            else False
        ) and any("oe_embed_tokens0." in k for k in weight_keys)
        self.oe_cpu_offload = False
        self.oe_gpu_shard = False
        self._defer_oe_gpu_shard_load = False
        self.offloaded_oe_ckpt_keys = []
        if self.has_oe:
            from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
                _OE_AUTO_QUANT_THRESHOLD_BYTES,
                resolve_oe_placement,
            )

            oe_ratio = float(
                extra["oe_vocab_size_ratio"] if "oe_vocab_size_ratio" in extra else 0.0
            )
            oe_dim = int(
                (extra["oe_embed_dim"] if "oe_embed_dim" in extra else 512) or 512
            )
            est_bytes = (
                int(self.model_config.vocab_size * oe_ratio) * oe_dim * 2 * self.oe_num
            )
            self.oe_cpu_offload, self.oe_gpu_shard = resolve_oe_placement(
                world_size=self.world_size,
                oe_num=self.oe_num,
                est_table_bytes=est_bytes,
            )
            ckpt_path = self.model_config.ckpt_path or ""
            has_index_json = bool(
                ckpt_path
                and os.path.isfile(
                    os.path.join(ckpt_path, "model.safetensors.index.json")
                )
            )
            if (
                self.oe_gpu_shard
                and est_bytes > _OE_AUTO_QUANT_THRESHOLD_BYTES
                and has_index_json
            ):
                self._defer_oe_gpu_shard_load = True
            if self.oe_cpu_offload or self._defer_oe_gpu_shard_load:
                self.offloaded_oe_ckpt_keys = [
                    f"model.oe_embed_tokens{j}.weight" for j in range(self.oe_num)
                ]

    def _attn_prefix(self) -> str:
        return "model.layers.{i}.self_attn.0"

    def _build_mla_lane_weights(
        self,
        prefix: str,
        attn_config: MlaConfig,
        include_indexer: bool,
        *,
        pre_ln_ckpt: str,
        post_ln_ckpt: str,
        pre_ln_w_key: str,
        post_ln_w_key: str,
        o_w_key: str,
        kv_b_w_key: str,
        kv_a_ln_key: str,
        q_b_w_key: str,
        q_a_ln_key: str,
        fused_w_key: str,
        kc_w_key: str,
        vc_w_key: str,
    ) -> List[WeightModule]:
        weights: List[WeightModule] = [
            AtomicWeight(
                pre_ln_w_key,
                [CkptWeightInfo(pre_ln_ckpt, identity)],
                identity,
            ),
            MlaAttnAtomicWeight(
                o_w_key,
                [CkptWeightInfo(prefix + ".o_proj.weight", identity)],
                functools.partial(
                    mla_pad_t,
                    head_num=self._head_num,
                    nope_head_dim=self.v_head_dim,
                    rope_head_dim=0,
                ),
                config=attn_config,
            ),
            MlaAttnAtomicWeight(
                post_ln_w_key,
                [CkptWeightInfo(post_ln_ckpt, identity)],
                identity,
                config=attn_config,
            ),
            MlaAttnAtomicWeight(
                kv_b_w_key,
                [CkptWeightInfo(prefix + ".kv_b_proj.weight", identity)],
                transpose,
                config=attn_config,
            ),
            MlaAttnAtomicWeight(
                kv_a_ln_key,
                [CkptWeightInfo(prefix + ".kv_a_layernorm.weight", identity)],
                identity,
                config=attn_config,
            ),
            MlaAttnAtomicWeight(
                q_b_w_key,
                [CkptWeightInfo(prefix + ".q_b_proj.weight", identity)],
                transpose,
                config=attn_config,
            ),
            MlaAttnAtomicWeight(
                q_a_ln_key,
                [CkptWeightInfo(prefix + ".q_a_layernorm.weight", identity)],
                identity,
                config=attn_config,
            ),
            MlaAttnAtomicWeight(
                fused_w_key,
                [
                    CkptWeightInfo(prefix + ".q_a_proj.weight", identity),
                    CkptWeightInfo(prefix + ".kv_a_proj_with_mqa.weight", identity),
                ],
                concat_0_tranpose,
                config=attn_config,
            ),
        ]

        if include_indexer and self.model_config.attn_config.is_sparse:
            weights.extend(
                [
                    MlaAttnAtomicWeight(
                        W.mla_indexer_qb_w,
                        [CkptWeightInfo(prefix + ".indexer.wq_b.weight", identity)],
                        transpose,
                    ),
                    MlaAttnAtomicWeight(
                        W.mla_indexer_k_w,
                        [CkptWeightInfo(prefix + ".indexer.wk.weight", identity)],
                        transpose,
                    ),
                    AtomicWeight(
                        W.mla_indexer_k_norm_w,
                        [CkptWeightInfo(prefix + ".indexer.k_norm.weight", identity)],
                        identity,
                    ),
                    AtomicWeight(
                        W.mla_indexer_k_norm_b,
                        [],
                        functools.partial(
                            zeros,
                            shape=[self.model_config.attn_config.indexer_head_dim],
                        ),
                    ),
                    AtomicWeight(
                        W.mla_indexer_weights_proj_w,
                        [
                            CkptWeightInfo(
                                prefix + ".indexer.weights_proj.weight", identity
                            )
                        ],
                        transpose,
                        data_type=torch.float32,
                    ),
                ]
            )

        if self.model_config.attn_config.use_mla:
            weights.append(
                MlaAttnAtomicWeight(
                    kc_w_key,
                    [CkptWeightInfo(prefix + ".kv_b_proj.weight", identity)],
                    functools.partial(
                        transpose_slice_k,
                        head_num=self._head_num,
                        nope_head_dim=self.nope_head_dim,
                        v_head_dim=self.v_head_dim,
                        lora_rank=self.kv_lora_rank,
                    ),
                    config=attn_config,
                )
            )
            weights.append(
                MlaAttnAtomicWeight(
                    vc_w_key,
                    [CkptWeightInfo(prefix + ".kv_b_proj.weight", identity)],
                    functools.partial(
                        transpose_slice_v,
                        head_num=self._head_num,
                        nope_head_dim=self.nope_head_dim,
                        v_head_dim=self.v_head_dim,
                        lora_rank=self.kv_lora_rank,
                    ),
                    config=attn_config,
                )
            )
        return weights

    def _get_weight_info(self):
        weight_info = super()._get_weight_info()
        slice_fn = functools.partial(
            slice_vocab, vocab_size=self.model_config.vocab_size
        )
        new_globals: List[WeightModule] = []
        for w in weight_info.weights:
            if w.name in (W.embedding, W.lm_head):
                atomic_w = cast(AtomicWeight, w)
                new_globals.append(
                    _OversizedSafeAtomicWeight(
                        atomic_w.name,
                        atomic_w.weights,
                        slice_fn,
                        data_type=atomic_w.data_type,
                        vocab_slice=self.model_config.vocab_size,
                        allow_rank0_broadcast=(self.pp_size == 1),
                    )
                )
            else:
                new_globals.append(w)

        if self.has_oe:
            if not self.oe_cpu_offload and not self._defer_oe_gpu_shard_load:
                oe_indices = (
                    [
                        j
                        for j in range(self.oe_num)
                        if j % self.world_size == self.world_rank
                    ]
                    if self.oe_gpu_shard
                    else list(range(self.oe_num))
                )
                if oe_indices:
                    new_globals.append(
                        _OversizedSafeAtomicWeight(
                            W.lc_oe_embed_merged,
                            [
                                CkptWeightInfo(
                                    f"model.oe_embed_tokens{j}.weight", identity
                                )
                                for j in oe_indices
                            ],
                            concat_oe_embeds,
                        )
                    )
            new_globals.append(
                AtomicWeight(
                    W.lc_oe_proj_stacked,
                    [
                        CkptWeightInfo(f"model.oe_embed_proj{j}.weight", identity)
                        for j in range(self.oe_num)
                    ],
                    stack_oe_projs,
                )
            )

        return ModelWeightInfo(
            layer_weights=weight_info.layer_weights, weights=new_globals
        )

    def _get_hf_layer_weight_info(self, layer_id: int):
        attn_config = MlaConfig(
            head_num=self._head_num,
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            ope_head_dim=self.nope_head_dim,
            v_head_dim=self.v_head_dim,
            use_mla=self.model_config.attn_config.use_mla,
            q_use_lora=self.q_use_lora,
        )
        layer_weights = self._build_mla_lane_weights(
            self._attn_prefix(),
            attn_config,
            include_indexer=True,
            pre_ln_ckpt="model.layers.{i}.input_layernorm.0.weight",
            post_ln_ckpt="model.layers.{i}.post_attention_layernorm.0.weight",
            pre_ln_w_key=W.pre_ln_gamma,
            post_ln_w_key=W.post_ln_gamma,
            o_w_key=W.attn_o_w,
            kv_b_w_key=W.mla_kv_b_w,
            kv_a_ln_key=W.mla_kv_a_ln_gamma,
            q_b_w_key=W.mla_q_b_w,
            q_a_ln_key=W.mla_q_a_ln_gamma,
            fused_w_key=W.mla_fusedqkrope_w,
            kc_w_key=W.mla_kc,
            vc_w_key=W.mla_vc,
        )

        if self.has_lane1:
            layer_weights.extend(
                self._build_mla_lane_weights(
                    "model.layers.{i}.self_attn.1",
                    attn_config,
                    include_indexer=False,
                    pre_ln_ckpt="model.layers.{i}.input_layernorm.1.weight",
                    post_ln_ckpt="model.layers.{i}.post_attention_layernorm.1.weight",
                    pre_ln_w_key=W.lc_pre_ln1_gamma,
                    post_ln_w_key=W.lc_post_ln1_gamma,
                    o_w_key=W.lc_attn1_o_w,
                    kv_b_w_key=W.lc_attn1_kv_b_w,
                    kv_a_ln_key=W.lc_attn1_kv_a_ln_gamma,
                    q_b_w_key=W.lc_attn1_q_b_w,
                    q_a_ln_key=W.lc_attn1_q_a_ln_gamma,
                    fused_w_key=W.lc_attn1_fusedqkrope_w,
                    kc_w_key=W.lc_attn1_kc,
                    vc_w_key=W.lc_attn1_vc,
                )
            )

        layer_weights.extend(self._get_hf_ffn_layer_weight_info(layer_id))
        return layer_weights

    def _get_hf_ffn_layer_weight_info(self, layer_id: int):
        align_size = self._align_size
        ffn_config = FfnConfig(
            align_size=align_size,
            is_gated_activation=self._is_gated_activation,
            is_moe=False,
        )
        moe_config = MoeConfig(align_size=align_size, expert_num=self.expert_num_)

        layer_weights: List[WeightModule] = [
            FfnWeight(
                sub_weights=[
                    FfnAtomicWeight(
                        W.ffn_w1,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlps.0.gate_proj.weight", identity
                            )
                        ],
                        functools.partial(transpose_pad, align_size=align_size, dim=0),
                        config=ffn_config,
                    ),
                    FfnAtomicWeight(
                        W.ffn_w2,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlps.0.down_proj.weight", identity
                            )
                        ],
                        functools.partial(transpose_pad, align_size=align_size, dim=1),
                        config=ffn_config,
                    ),
                    FfnAtomicWeight(
                        W.ffn_w3,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlps.0.up_proj.weight", identity
                            )
                        ],
                        functools.partial(transpose_pad, align_size=align_size, dim=0),
                        config=ffn_config,
                    ),
                ],
                config=ffn_config,
            ),
            MoeWeight(
                sub_weights=[
                    MoeAtomicWeight(
                        W.moe_gate,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.router.classifier.weight",
                                identity,
                            )
                        ],
                        transpose,
                        data_type=torch.float32,
                        config=moe_config,
                    ),
                    MoeAtomicWeight(
                        W.moe_w2,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.experts.{expert_id}.down_proj.weight",
                                identity,
                            )
                        ],
                        stack_,
                        config=moe_config,
                    ),
                    MoeAtomicWeight(
                        W.moe_w1,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.experts.{expert_id}.up_proj.weight",
                                identity,
                            )
                        ]
                        + [
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.experts.{expert_id}.gate_proj.weight",
                                identity,
                            )
                        ],
                        stack_moe_w1,
                        config=moe_config,
                    ),
                ],
                config=moe_config,
            ),
            AtomicWeight(
                W.e_score_correction_b,
                [
                    CkptWeightInfo(
                        "model.layers.{i}.mlp.router.e_score_correction_bias",
                        identity,
                    )
                ],
                identity,
                data_type=torch.float32,
            ),
        ]

        if self.has_lane1:
            layer_weights.append(
                LongCatFfn1Weight(
                    sub_weights=[
                        FfnAtomicWeight(
                            W.lc_ffn1_w1,
                            [
                                CkptWeightInfo(
                                    "model.layers.{i}.mlps.1.gate_proj.weight",
                                    identity,
                                )
                            ],
                            functools.partial(
                                transpose_pad, align_size=align_size, dim=0
                            ),
                            config=ffn_config,
                        ),
                        FfnAtomicWeight(
                            W.lc_ffn1_w2,
                            [
                                CkptWeightInfo(
                                    "model.layers.{i}.mlps.1.down_proj.weight",
                                    identity,
                                )
                            ],
                            functools.partial(
                                transpose_pad, align_size=align_size, dim=1
                            ),
                            config=ffn_config,
                        ),
                        FfnAtomicWeight(
                            W.lc_ffn1_w3,
                            [
                                CkptWeightInfo(
                                    "model.layers.{i}.mlps.1.up_proj.weight",
                                    identity,
                                )
                            ],
                            functools.partial(
                                transpose_pad, align_size=align_size, dim=0
                            ),
                            config=ffn_config,
                        ),
                    ],
                    config=ffn_config,
                )
            )
        return layer_weights


class LongCat25MtpWeight(LongCat25Weight):
    """LongCat-2.5 single-layer dense MTP draft weight loader."""

    has_e_score_correction_bias = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.has_lane1 = False
        self.has_oe = False
        self._enorm_key = "model.mtp.layers.0.enorm.m.weight"
        self._hnorm_key = "model.mtp.layers.0.hnorm.m.weight"
        self._mlp_prefix = "model.mtp.layers.{i}.transformer_layer.mlp"
        self._embed_key = "model.mtp.embed_tokens.weight"

    def _process_meta(self, meta_dict, weight_keys):
        self.q_use_lora = True
        self.has_e_score_correction_bias = False
        self.has_lane1 = False
        self.has_oe = False
        if (
            "model.mtp.layers.0.enorm.m.weight" not in weight_keys
            and "model.mtp.layers.0.enorm.weight" in weight_keys
        ):
            self._enorm_key = "model.mtp.layers.0.enorm.weight"
        if (
            "model.mtp.layers.0.hnorm.m.weight" not in weight_keys
            and "model.mtp.layers.0.hnorm.weight" in weight_keys
        ):
            self._hnorm_key = "model.mtp.layers.0.hnorm.weight"
        if (
            "model.mtp.layers.0.transformer_layer.mlp.gate_proj.weight"
            not in weight_keys
            and "model.mtp.layers.0.mlp.gate_proj.weight" in weight_keys
        ):
            self._mlp_prefix = "model.mtp.layers.{i}.mlp"
        if (
            "model.mtp.embed_tokens.weight" not in weight_keys
            and "model.embed_tokens.weight" in weight_keys
        ):
            self._embed_key = "model.embed_tokens.weight"

    def _attn_prefix(self) -> str:
        return "model.mtp.layers.{i}.self_attn"

    def _get_hf_layer_weight_info(self, layer_id: int):
        attn_config = MlaConfig(
            head_num=self._head_num,
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            ope_head_dim=self.nope_head_dim,
            v_head_dim=self.v_head_dim,
            use_mla=self.model_config.attn_config.use_mla,
            q_use_lora=self.q_use_lora,
        )
        layer_weights = self._build_mla_lane_weights(
            self._attn_prefix(),
            attn_config,
            include_indexer=True,
            pre_ln_ckpt="model.mtp.layers.{i}.input_layernorm.weight",
            post_ln_ckpt="model.mtp.layers.{i}.post_attention_layernorm.weight",
            pre_ln_w_key=W.pre_ln_gamma,
            post_ln_w_key=W.post_ln_gamma,
            o_w_key=W.attn_o_w,
            kv_b_w_key=W.mla_kv_b_w,
            kv_a_ln_key=W.mla_kv_a_ln_gamma,
            q_b_w_key=W.mla_q_b_w,
            q_a_ln_key=W.mla_q_a_ln_gamma,
            fused_w_key=W.mla_fusedqkrope_w,
            kc_w_key=W.mla_kc,
            vc_w_key=W.mla_vc,
        )

        align_size = self._align_size
        ffn_config = FfnConfig(
            align_size=align_size,
            is_gated_activation=self._is_gated_activation,
            is_moe=False,
        )
        layer_weights.append(
            FfnWeight(
                sub_weights=[
                    FfnAtomicWeight(
                        W.ffn_w1,
                        [
                            CkptWeightInfo(
                                self._mlp_prefix + ".gate_proj.weight", identity
                            )
                        ],
                        functools.partial(transpose_pad, align_size=align_size, dim=0),
                        config=ffn_config,
                    ),
                    FfnAtomicWeight(
                        W.ffn_w2,
                        [
                            CkptWeightInfo(
                                self._mlp_prefix + ".down_proj.weight", identity
                            )
                        ],
                        functools.partial(transpose_pad, align_size=align_size, dim=1),
                        config=ffn_config,
                    ),
                    FfnAtomicWeight(
                        W.ffn_w3,
                        [
                            CkptWeightInfo(
                                self._mlp_prefix + ".up_proj.weight", identity
                            )
                        ],
                        functools.partial(transpose_pad, align_size=align_size, dim=0),
                        config=ffn_config,
                    ),
                ],
                config=ffn_config,
            )
        )
        layer_weights.extend(
            [
                AtomicWeight(
                    W.multi_tokens_predict_enorm,
                    [CkptWeightInfo(self._enorm_key, identity)],
                    identity,
                ),
                AtomicWeight(
                    W.multi_tokens_predict_hnorm,
                    [CkptWeightInfo(self._hnorm_key, identity)],
                    identity,
                ),
                AtomicWeight(
                    W.multi_tokens_predict_eh_proj,
                    [CkptWeightInfo("model.mtp.layers.0.eh_proj.weight", identity)],
                    transpose,
                ),
            ]
        )
        return layer_weights

    def _get_weight_info(self):
        slice_fn = functools.partial(
            slice_vocab, vocab_size=self.model_config.vocab_size
        )
        weights: List[WeightModule] = [
            _OversizedSafeAtomicWeight(
                W.embedding,
                [CkptWeightInfo(self._embed_key, identity)],
                slice_fn,
                vocab_slice=self.model_config.vocab_size,
                allow_rank0_broadcast=(self.pp_size == 1),
            ),
            _OversizedSafeAtomicWeight(
                W.lm_head,
                [CkptWeightInfo("lm_head.weight", identity)],
                slice_fn,
                vocab_slice=self.model_config.vocab_size,
                allow_rank0_broadcast=(self.pp_size == 1),
            ),
            AtomicWeight(
                W.final_ln_gamma,
                [CkptWeightInfo("model.mtp.norm.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.final_ln_beta, [], functools.partial(zeros, shape=[self._hidden_size])
            ),
        ]
        rope_w = self._create_rope_w()
        if rope_w is not None:
            weights.append(rope_w)

        assert self._num_layers == 1
        layer_weights = [self._get_hf_layer_weight_info(0)]
        return ModelWeightInfo(layer_weights=layer_weights, weights=weights)
