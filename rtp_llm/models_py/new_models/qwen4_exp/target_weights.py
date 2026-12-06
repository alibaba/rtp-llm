"""Complete target checkpoint tree for Qwen4's split NVFP4/BF16 recipe.

This owner is deliberately not registered as a runnable model until its native
runtime integration is verified. It is also not a new internal weight naming
system: the child hierarchy follows the actual checkpoint module hierarchy.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from safetensors import safe_open

from rtp_llm.models_py.downstream_heads import DecoderHandlerOwner, needs_generation_projection
from rtp_llm.models_py.layers.embedding import ParallelLMHead, output_vocab_head_kwargs
from rtp_llm.models_py.module_base import RtpModule
from rtp_llm.models_py.weight_mapper import WeightsMapper
from rtp_llm.models_py.new_models.qwen4_exp.attention_weights import Qwen4AttentionWeights
from rtp_llm.models_py.new_models.qwen4_exp.checkpoint_validation import validate_checkpoint_directory
from rtp_llm.models_py.new_models.qwen4_exp.gdn_weights import Qwen4GDNWeights
from rtp_llm.models_py.new_models.qwen4_exp.hyper_connection import Qwen4TensorWeight, Qwen4HyperConnection, Qwen4ProjectionWeight
from rtp_llm.models_py.new_models.qwen4_exp.dense_weights import Qwen4ShardedProjection
from rtp_llm.models_py.new_models.qwen4_exp.expert_factory import make_qwen4_experts
from rtp_llm.models_py.new_models.qwen4_exp.ple_layer import Qwen4PLELayer
from rtp_llm.models_py.new_models.qwen4_exp.qsa_indexer import Qwen4QSAIndexer
from rtp_llm.models_py.new_models.qwen4_exp.resident_checkpoint import Qwen4ResidentOwner
from rtp_llm.utils.model_weight import sp_0_pad8, sp_0_pad8_size


class Qwen4CheckpointPlan:
    """Header-only construction facts, checked before allocating model storage."""
    def __init__(self, directory, model_config=None):
        self.model_config = model_config
        self.root = Path(directory)
        self.source_config = validate_checkpoint_directory(self.root)
        source_config = self.source_config
        self.text = (
            source_config["text_config"]
            if "text_config" in source_config
            else source_config
        )
        quant = (
            source_config["quantization_config"]
            if "quantization_config" in source_config
            else {}
        )
        self.source_kind = (
            "bf16"
            if not quant
            else (
                "nvfp4"
                if ("quant_method" in quant and quant["quant_method"] == "modelopt")
                else "fp8"
            )
        )
        self.source_fp8 = self.source_kind == "fp8"
        default_dense_storage = "fp8" if self.source_fp8 else "source_bf16"
        if model_config is None:
            self.dense_storage = default_dense_storage
            self.vocab_storage = self.dense_storage
            self.ple_prefetch_mb = 256
        elif type(model_config) is dict:
            dense_storage = (
                model_config["_qwen4_dense_storage"]
                if "_qwen4_dense_storage" in model_config
                else None
            )
            self.dense_storage = (
                default_dense_storage if dense_storage is None else dense_storage
            )
            vocab_storage = (
                model_config["_qwen4_vocab_storage"]
                if "_qwen4_vocab_storage" in model_config
                else None
            )
            self.vocab_storage = (
                self.dense_storage if vocab_storage is None else vocab_storage
            )
            self.ple_prefetch_mb = (
                model_config["qwen4_ple_prefetch_mb"]
                if "qwen4_ple_prefetch_mb" in model_config
                else 256
            )
        else:
            from rtp_llm.config.qwen4_exp_config import Qwen4ModelConfig

            if issubclass(type(model_config), Qwen4ModelConfig):
                dense_storage = model_config._qwen4_dense_storage
                vocab_storage = model_config._qwen4_vocab_storage
                self.ple_prefetch_mb = model_config.qwen4_ple_prefetch_mb
            else:
                try:
                    dense_storage = model_config._qwen4_dense_storage
                except AttributeError:
                    dense_storage = None
                try:
                    vocab_storage = model_config._qwen4_vocab_storage
                except AttributeError:
                    vocab_storage = None
                self.ple_prefetch_mb = 256
            self.dense_storage = (
                default_dense_storage if dense_storage is None else dense_storage
            )
            self.vocab_storage = (
                self.dense_storage if vocab_storage is None else vocab_storage
            )
        if self.dense_storage not in ("fp8", "source_bf16") or self.vocab_storage not in ("fp8", "source_bf16"):
            raise ValueError("Invalid Qwen4 dense/vocabulary storage recipe")
        self.dense_fp8 = self.source_fp8 and self.dense_storage == "fp8"
        self.vocab_fp8 = self.source_fp8 and self.vocab_storage == "fp8"
        index = self.root / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
        else:
            # Ordinary BF16 HF releases need not have an index when stored in
            # one file. Quantized releases retain main's strict manifest check.
            weight_map = {}
            for path in sorted(self.root.glob("*.safetensors")):
                with safe_open(str(path), framework="pt", device="cpu") as shard:
                    for name in shard.keys():
                        if name in weight_map:
                            raise ValueError(f"Duplicate Qwen4 checkpoint tensor: {name}")
                        weight_map[name] = path.name
            if not weight_map:
                raise ValueError("Qwen4 checkpoint contains no safetensors weights")
        self.shapes = {}
        self.dtypes = {}
        for filename in set(weight_map.values()):
            relative = Path(filename)
            if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".safetensors":
                raise ValueError("Qwen4 checkpoint shards must be relative safetensors")
            with safe_open(str(self.root / relative), framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    if name not in weight_map or weight_map[name] != filename:
                        raise ValueError(f"Qwen4 shard/index mismatch: {name}")
                    view = shard.get_slice(name)
                    self.shapes[name] = tuple(view.get_shape())
                    self.dtypes[name] = view.get_dtype()
        if set(weight_map) != set(self.shapes):
            raise ValueError("Qwen4 index contains tensors absent from shards")
        for name, dtype in self.dtypes.items():
            host_fp8 = self.source_fp8 and ".ple_embedding.ngram_embedding.shard_" in name
            if ".mlp.experts." not in name and not host_fp8 and name.endswith(".weight") and dtype not in ("BF16", "F16", "F32", "F64"):
                raise ValueError(f"Qwen4 NVFP4 source requires floating BF16-compatible non-expert weights: {name} ({dtype})")
        anchor = "layers.0.attn_hyper_connection.hc_norm.weight"
        prefixes = [name[:-len(anchor)] for name in self.shapes if name.endswith(anchor) and not name.startswith("mtp.")]
        if len(prefixes) != 1:
            raise ValueError("Qwen4 target prefix must be uniquely anchored by HC weights")
        self.prefix = prefixes[0]
        self.num_layers = self.positive("num_hidden_layers")
        self.hidden_size = self.positive("hidden_size")
        self.hc_mult = self.positive("hc_count")
        self.vocab_size = self.positive("vocab_size")
        self.layer_types = []
        for i in range(self.num_layers):
            base = self.prefix + f"layers.{i}."
            linear = any(name.startswith(base+"linear_attn.") for name in self.shapes)
            full = any(name.startswith(base+"self_attn.") for name in self.shapes)
            if linear == full:
                raise ValueError(f"Qwen4 layer {i} needs exactly one attention subtree")
            kind = "linear_attention" if linear else "full_attention"
            declared = (
                self.text["layer_types"] if "layer_types" in self.text else None
            )
            if declared is not None and (len(declared) != self.num_layers or declared[i] != kind):
                raise ValueError("Qwen4 layer types disagree with checkpoint")
            self.layer_types.append(kind)
        ple_layer_ids = (
            self.text["ple_layer_ids"] if "ple_layer_ids" in self.text else ()
        )
        self.ple_layers = tuple(int(i) - 1 for i in ple_layer_ids)
        if len(set(self.ple_layers)) != len(self.ple_layers) or any(not 0 <= i < self.num_layers for i in self.ple_layers):
            raise ValueError("Qwen4 PLE layer IDs must be unique one-based layer indices")

    def positive(self, name):
        value = self.text[name] if name in self.text else None
        if type(value) is not int or value <= 0:
            raise ValueError(f"Qwen4 {name} must be a positive integer")
        return value

    def lowrank(self, relative):
        name = self.prefix+relative+".input_mix_weight_down.weight"
        shape = self.shapes[name] if name in self.shapes else None
        if shape is None or len(shape) != 2 or shape[1] != self.hidden_size*self.hc_mult or shape[0] <= 0:
            raise ValueError(f"Qwen4 HC projection shape is invalid: {name}")
        return shape[0]


class _Qwen4VocabStorage:
    def process_weights_after_loading(self):
        if self._storage_ready:
            return
        # Main quantizes vocabulary matrices even for dimensions not aligned to
        # 16; only ordinary projections use the alignment eligibility check.
        if self.fp8_storage:
            values = self.weight.float()
            scale = values.abs().amax().clamp_min(1e-12).reshape(1) / 448.0
            self.weight.data = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
            self.storage_scale = scale
            self.weight._rtp_requires_restart_for_update = True
            self.storage_scale._rtp_requires_restart_for_update = True
        self._storage_ready = True


def qwen4_input_vocab_size(plan):
    config = plan.model_config
    configured = (
        0
        if config is None
        else (config["input_vocab_size"] if "input_vocab_size" in config else 0)
        if type(config) is dict
        else config.input_vocab_size
    )
    text = plan.text
    text_vocab = text["input_vocab_size"] if "input_vocab_size" in text else None
    size = configured or text_vocab or plan.vocab_size
    if type(size) is not int or size <= 0:
        raise ValueError("Qwen4 input vocabulary must have a positive size")
    return size


def qwen4_head_dtype(config, load):
    enable_fp32 = (
        False
        if config is None
        else (
            config["enable_fp32_lm_head"]
            if "enable_fp32_lm_head" in config
            else False
        )
        if type(config) is dict
        else config.enable_fp32_lm_head
    )
    return torch.float32 if enable_fp32 else load.compute_dtype


def qwen4_pad_head(load):
    # AtomicWeight's FT exporter bypasses sp_0_pad8 only on a single TP/DP/EP lane.
    dp_size = load.parallelism_config.dp_size if load.parallelism_config is not None else 1
    return max(load.lm_head_tp_size, load.ep_size, dp_size) > 1


class Qwen4VocabWeight(_Qwen4VocabStorage, Qwen4ProjectionWeight):
    @staticmethod
    def local_shape(vocab_size, hidden_size, tp_size, embedding, pad_head=False):
        axis = int(embedding)
        rows = sp_0_pad8_size(vocab_size, tp_size) if pad_head and not embedding else vocab_size
        shape = [rows, hidden_size]
        if tp_size <= 0 or shape[axis] % tp_size:
            raise ValueError("Qwen4 vocabulary shard dimension must divide TP")
        shape[axis] //= tp_size
        return tuple(shape)

    def __init__(self, vocab_size, hidden_size, *, tp_size, tp_rank, embedding, dtype, fp8_storage=False, pad_head=False):
        if not 0 <= tp_rank < tp_size:
            raise ValueError("Qwen4 vocabulary TP rank out of range")
        self.full_shape = (vocab_size, hidden_size)
        self.axis, self.tp_size, self.tp_rank = int(embedding), tp_size, tp_rank
        self.pad_head = pad_head and not embedding
        shape = self.local_shape(vocab_size, hidden_size, tp_size, embedding, self.pad_head)
        super().__init__(shape, dtype=dtype, fp8_storage=fp8_storage)

    def prepare_weight_updates(self, weights):
        from rtp_llm.models_py.runtime_weight_update import prepare_leaf_weight_updates
        return prepare_leaf_weight_updates(self, weights)

    def load_weights(self, weights):
        for name, tensor in weights.items():
            if name != "weight" or tuple(tensor.shape) != self.full_shape:
                raise ValueError("Invalid Qwen4 vocabulary tensor")
            if self.pad_head:
                local = sp_0_pad8(tensor, self.tp_size, self.tp_rank)
            else:
                count = self.full_shape[self.axis] // self.tp_size
                local = tensor.narrow(self.axis, self.tp_rank*count, count)
            super().load_weights({"weight":local})


class Qwen4PrunedLMHead(_Qwen4VocabStorage, ParallelLMHead):
    """Select the engine's token IDs before applying Qwen4's storage recipe."""

    supports_independent_weight_updates = False

    def __init__(self, *args, fp8_storage=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.fp8_storage = fp8_storage
        self.register_buffer("storage_scale", None)
        self._storage_ready = False


class Qwen4SharedExpertWeights(RtpModule):
    def __init__(self, hidden, intermediate, dtype, *, tp_size=1, tp_rank=0, fp8_storage=False):
        super().__init__()
        self.fp8_storage = fp8_storage
        self._storage_ready = False
        self.register_buffer("up_storage_scale", None)
        self.gate_proj = Qwen4ShardedProjection(
            (intermediate, hidden), axis=0, tp_size=tp_size, tp_rank=tp_rank, dtype=dtype
        )
        self.up_proj = Qwen4ShardedProjection(
            (intermediate, hidden), axis=0, tp_size=tp_size, tp_rank=tp_rank, dtype=dtype
        )
        self.down_proj = Qwen4ShardedProjection((hidden, intermediate), axis=1,
            tp_size=tp_size, tp_rank=tp_rank, dtype=dtype, fp8_storage=fp8_storage)

    def process_weights_after_loading(self):
        if self._storage_ready:
            return
        # Main's merged shared FFN has one amax domain for gate + up, not two
        # independently quantized scalar domains.
        weight = torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
        if self.fp8_storage and all(size % 16 == 0 for size in weight.shape):
            values = weight.float()
            scale = values.abs().amax().clamp_min(1e-12).reshape(1) / 448.0
            weight = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            self.up_storage_scale = scale
        width = self.gate_proj.weight.shape[0]
        self.gate_proj.weight.data, self.up_proj.weight.data = weight[:width], weight[width:]
        self.down_proj.process_weights_after_loading()
        self._storage_ready = True


class Qwen4MoeWeights(RtpModule):
    def __init__(self, plan, layer_idx, load):
        super().__init__()
        h = plan.hidden_size
        experts = plan.positive("num_experts")
        intermediate = plan.positive("moe_intermediate_size")
        self.gate = Qwen4ProjectionWeight((experts,h), dtype=load.compute_dtype, fp8_storage=plan.dense_fp8)
        self.experts = make_qwen4_experts(plan, layer_idx, load)
        base = plan.prefix+f"layers.{layer_idx}.mlp."
        shared_key = base + "shared_expert.gate_proj.weight"
        shared_shape = plan.shapes[shared_key] if shared_key in plan.shapes else None
        self.shared_expert = None if shared_shape is None else Qwen4SharedExpertWeights(h, shared_shape[0], load.compute_dtype,
            tp_size=load.ffn_tp_size, tp_rank=load.ffn_tp_rank, fp8_storage=plan.dense_fp8)
        self.shared_expert_gate = None
        if base+"shared_expert_gate.weight" in plan.shapes:
            self.shared_expert_gate = Qwen4ProjectionWeight((1,h),dtype=load.compute_dtype, fp8_storage=plan.dense_fp8)


class Qwen4DecoderWeights(RtpModule):
    def __init__(self, plan, layer_idx, load):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = plan.layer_types[layer_idx]
        h, text, dtype = plan.hidden_size, plan.text, load.compute_dtype
        eps = float(text["rms_norm_eps"] if "rms_norm_eps" in text else 1e-6)
        role = (
            load.parallelism_config.role_type
            if load.parallelism_config is not None
            else "PDFUSION"
        )
        self.attn_hyper_connection = Qwen4HyperConnection(
            h,
            plan.hc_mult,
            plan.lowrank(f"layers.{layer_idx}.attn_hyper_connection"),
            norm_eps=eps,
            dtype=dtype,
            fp8_storage=plan.dense_fp8,
            role=role,
        )
        self.mlp_hyper_connection = Qwen4HyperConnection(
            h,
            plan.hc_mult,
            plan.lowrank(f"layers.{layer_idx}.mlp_hyper_connection"),
            norm_eps=eps,
            dtype=dtype,
            fp8_storage=plan.dense_fp8,
            role=role,
        )
        if self.layer_type == "linear_attention":
            fields = ("linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads", "linear_num_value_heads", "linear_conv_kernel_dim")
            la = SimpleNamespace(**{name:plan.positive(name) for name in fields})
            self.linear_attn = Qwen4GDNWeights(la,h,eps,load.attn_tp_size,load.attn_tp_rank,dtype,None,f"layers.{layer_idx}.linear_attn",fp8_storage=plan.dense_fp8)
        else:
            qsa = None
            if int(text["indexer_head_dim"] if "indexer_head_dim" in text else 0) > 0:
                # Checkpoint-only dictionaries have no native attention config;
                # target and draft services have their own finalized RoPE style.
                attn_config = (
                    None
                    if plan.model_config is None or type(plan.model_config) is dict
                    else plan.model_config.attn_config
                )
                qsa = Qwen4QSAIndexer(h,n_heads=plan.positive("indexer_n_heads"),
                    head_dim=plan.positive("indexer_head_dim"), token_budget=plan.positive("indexer_budget"),
                    compress_ratio=plan.positive("indexer_compress_ratio"),kv_heads=plan.positive("indexer_kv_heads"),norm_eps=eps,dtype=dtype,fp8_storage=plan.dense_fp8,
                    rope_config=attn_config.rope_config if attn_config is not None else None)
            self.self_attn = Qwen4AttentionWeights(h,plan.positive("num_attention_heads"),plan.positive("num_key_value_heads"),
                plan.positive("head_dim"),tp_size=load.attn_tp_size,tp_rank=load.attn_tp_rank,norm_eps=eps,dtype=dtype,qsa_indexer=qsa,fp8_storage=plan.dense_fp8)
        self.mlp = Qwen4MoeWeights(plan,layer_idx,load)
        self.ple = None
        if layer_idx in plan.ple_layers:
            ngram = plan.positive("ngram_size")
            heads = int(text["heads_per_ngram"] if "heads_per_ngram" in text else 8)
            total = plan.positive("ple_embed_dim")
            if total % ((ngram-1)*heads):
                raise ValueError("Qwen4 PLE total width must divide ngram head count")
            source_eos = (
                plan.source_config["eos_token_id"]
                if "eos_token_id" in plan.source_config
                else None
            )
            eos = text["eos_token_id"] if "eos_token_id" in text else source_eos
            if eos is None and plan.model_config is not None and type(plan.model_config) is not dict:
                from rtp_llm.config.qwen4_exp_config import ple_eos_token_id
                eos = ple_eos_token_id(plan.model_config)
            if type(eos) is not int or not 0 <= eos < plan.vocab_size:
                raise ValueError("Qwen4 PLE requires a resolved eos_token_id in the vocabulary")
            self.ple = Qwen4PLELayer(hidden_size=h,hc_mult=plan.hc_mult,ngram_size=ngram,
                heads_per_ngram=heads,shard_count=plan.positive("split_ngram_parts"),
                embedding_dim=total//((ngram-1)*heads),conv_kernel_size=plan.positive("ple_conv_kernel_size"),
                eos_token_id=eos,tp_size=load.attn_tp_size,tp_rank=load.attn_tp_rank,norm_eps=eps,dtype=dtype,
                source_fp8=plan.source_fp8,fp8_storage=plan.dense_fp8,preserve_fp8_tables=plan.source_fp8,
                prefetch_budget_mb=plan.ple_prefetch_mb)


class Qwen4TargetWeights(Qwen4ResidentOwner, DecoderHandlerOwner, RtpModule):
    def __init__(self, model_config, load_config, *, checkpoint_plan=None):
        super().__init__()
        directory = (
            (model_config["ckpt_path"] if "ckpt_path" in model_config else None)
            if type(model_config) is dict
            else model_config.ckpt_path
        )
        self.checkpoint_plan = plan = checkpoint_plan or self._resident_plan(
            load_config.resident_construction, directory, model_config
        ) or Qwen4CheckpointPlan(directory, model_config)
        self.WEIGHTS_MAPPER = WeightsMapper(prefix_mapping={plan.prefix:""})
        self._init_decoder_handlers(load_config, plan.hidden_size)
        pc = load_config.parallelism_config
        pp_size = 1 if pc is None else int(pc.pp_size)
        self._pipeline_partitioned = pp_size > 1
        if self._pipeline_partitioned:
            from rtp_llm.config.layer_partition import stage_layer_range

            if not pc.pp_stage_layer_counts:
                raise ValueError(
                    "Qwen4 PP stage layer partition must be finalized before loading"
                )
            self._owned_layer_ids = stage_layer_range(
                pc.pp_stage_layer_counts, pc.pp_rank
            )
        else:
            self._owned_layer_ids = range(plan.num_layers)
        self._owned_layer_id_set = frozenset(self._owned_layer_ids)
        owns_input = 0 in self._owned_layer_id_set
        owns_output = (plan.num_layers - 1) in self._owned_layer_id_set
        self.embed_tokens = (
            Qwen4VocabWeight(
                qwen4_input_vocab_size(plan),
                plan.hidden_size,
                tp_size=load_config.attn_tp_size,
                tp_rank=load_config.attn_tp_rank,
                embedding=True,
                dtype=load_config.compute_dtype,
                fp8_storage=plan.vocab_fp8,
            )
            if owns_input
            else None
        )
        head_options = output_vocab_head_kwargs(model_config)
        if not owns_output or not needs_generation_projection(model_config):
            self.lm_head = None
        elif head_options:
            self.lm_head = Qwen4PrunedLMHead(
                plan.vocab_size, plan.hidden_size,
                tp_size=load_config.lm_head_tp_size, tp_rank=load_config.lm_head_tp_rank,
                params_dtype=qwen4_head_dtype(model_config, load_config),
                fp8_storage=plan.vocab_fp8, **head_options,
            )
        else:
            self.lm_head = Qwen4VocabWeight(plan.vocab_size,plan.hidden_size,tp_size=load_config.lm_head_tp_size,
                tp_rank=load_config.lm_head_tp_rank,embedding=False,dtype=qwen4_head_dtype(model_config, load_config),
                fp8_storage=plan.vocab_fp8, pad_head=qwen4_pad_head(load_config))
        source_tied = (
            plan.source_config["tie_word_embeddings"]
            if "tie_word_embeddings" in plan.source_config
            else False
        )
        default_tied = (
            plan.text["tie_word_embeddings"]
            if "tie_word_embeddings" in plan.text
            else source_tied
        )
        tied = (
            (
                model_config["tie_word_embeddings"]
                if "tie_word_embeddings" in model_config
                else default_tied
            )
            if type(model_config) is dict
            else model_config.tie_word_embeddings
        )
        self._untied_vocab = not tied
        # Unlike the output head, Qwen4's input embedding shards hidden
        # columns. Derive the mirror from its full HF source, never its shard.
        self._head_from_embedding = self.lm_head is not None and tied and not (
            "lm_head.weight" in plan.shapes or plan.prefix + "lm_head.weight" in plan.shapes
        )
        owned_layers = {
            str(i): Qwen4DecoderWeights(plan, i, load_config)
            for i in self._owned_layer_ids
        }
        self.layers = (
            nn.ModuleDict(owned_layers)
            if self._pipeline_partitioned
            else nn.ModuleList(owned_layers.values())
        )
        self.hyper_connection_mixer = (
            Qwen4HyperConnection(
                plan.hidden_size,
                plan.hc_mult,
                plan.lowrank("hyper_connection_mixer"),
                with_inject=False,
                norm_eps=float(
                    plan.text["rms_norm_eps"] if "rms_norm_eps" in plan.text else 1e-6
                ),
                dtype=load_config.compute_dtype,
                fp8_storage=plan.dense_fp8,
                role=(
                    load_config.parallelism_config.role_type
                    if load_config.parallelism_config is not None
                    else "PDFUSION"
                ),
            )
            if owns_output
            else None
        )

    def _iter_layers(self):
        return self.layers.values() if self._pipeline_partitioned else self.layers

    def load_weights(self, weights):
        items = weights.items() if issubclass(type(weights), dict) else weights
        def mapped_weights():
            for name, tensor in self.WEIGHTS_MAPPER.apply(self._capture_handler_inputs(items)):
                if name == "embed_tokens.weight":
                    if self.embed_tokens is not None:
                        yield name, tensor
                    if self._head_from_embedding:
                        if tensor.shape[0] < self.checkpoint_plan.vocab_size:
                            raise ValueError("Qwen4 tied embedding does not cover the output vocabulary")
                        yield "lm_head.weight", tensor[:self.checkpoint_plan.vocab_size]
                else:
                    yield name, tensor
        return super().load_weights(mapped_weights())

    def checkpoint_weight_name_filter(self):
        ple_filters = [
            layer.ple.checkpoint_name_filter(f"layers.{layer.layer_idx}.ple.")
            for layer in self._iter_layers()
            if layer.ple is not None
        ]
        prefix = self.checkpoint_plan.prefix
        owned_layers = self._owned_layer_id_set
        pipeline_partitioned = self._pipeline_partitioned
        needs_embed = self.embed_tokens is not None or self._head_from_embedding
        needs_head = self.lm_head is not None
        needs_mixer = self.hyper_connection_mixer is not None

        def keep(name):
            if name in self._handler_checkpoint_names:
                return True
            if self.WEIGHTS_MAPPER.map_name(name) == "lm_head.weight":
                return needs_head
            if not name.startswith(prefix):
                return False
            rel = name[len(prefix) :]
            if rel == "embed_tokens.weight":
                return needs_embed
            if rel.startswith("hyper_connection_mixer."):
                return needs_mixer
            if pipeline_partitioned and rel.startswith("layers."):
                parts = rel.split(".", 2)
                if (
                    len(parts) < 3
                    or not parts[1].isdigit()
                    or int(parts[1]) not in owned_layers
                ):
                    return False
            return all(predicate(rel) for predicate in ple_filters)

        return keep

    def close(self):
        for layer in self._iter_layers():
            if layer.ple is not None:
                layer.ple.close()
