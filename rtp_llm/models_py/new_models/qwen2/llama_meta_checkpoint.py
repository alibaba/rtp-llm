"""Module-owned import of Meta Llama's raw consolidated tensors."""

import torch

from rtp_llm.models_py.layers.groupwise_ffn import _PaddedFFN
from rtp_llm.models_py.meta_checkpoint import RuntimeTensorBinding
from rtp_llm.models_py.module_base import RtpModule
from rtp_llm.models_py.quant_methods.unquantized import UnquantizedLinearMethod
from rtp_llm.models_py.quant_methods.weight_only_int8 import WeightOnlyInt8LinearMethod
from rtp_llm.models_py.read_spec import LoadedCheckpointTensor


def load_meta_checkpoint(model, checkpoint):
    params = checkpoint.params
    first = model.layers[0].self_attn
    for name, expected in (
        ("dim", model.embed_tokens.embedding_dim),
        ("n_layers", len(model.layers)),
        ("n_heads", first.num_heads),
    ):
        value = params[name] if name in params else None
        if type(value) is not int or value != expected:
            raise ValueError(
                f"Meta params.json {name} does not match model: {value!r} vs {expected}"
            )
    n_kv_heads = params["n_kv_heads"] if "n_kv_heads" in params else params["n_heads"]
    if n_kv_heads != first.num_kv_heads:
        raise ValueError("Meta params.json n_kv_heads does not match model")
    norm_eps = params["norm_eps"] if "norm_eps" in params else None
    if norm_eps != model.norm.eps:
        raise ValueError("Meta params.json norm_eps does not match model")
    generated = {}
    for index, layer in enumerate(model.layers):
        for path in (
            "self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"
        ):
            linear = layer.get_submodule(path)
            method = type(linear.quant_method)
            if method in (UnquantizedLinearMethod, WeightOnlyInt8LinearMethod):
                continue
            from rtp_llm.models_py.quant_methods.fp8 import (
                Fp8BlockOnlineLinearMethod,
                Fp8OnlineLinearMethod,
                Fp8PerChannelOnlineLinearMethod,
            )
            # The raw FP rows are staged exactly as for unquantized import.
            # Only online methods derive this scale after all rows are bound.
            # Use exact types: the prequantized block method subclasses online.
            if method in (Fp8OnlineLinearMethod, Fp8PerChannelOnlineLinearMethod, Fp8BlockOnlineLinearMethod):
                generated[f"layers.{index}.{path}.weight_scale"] = linear.weight_scale
                continue
            raise ValueError(
                "Meta consolidated import supports unquantized, online W8A16 "
                "and online FP8 projections only"
            )

    def local(name, dim, leaf, leaf_name="weight", wrapped=False):
        shape = checkpoint.shape(name, dim)
        spec = (
            leaf.checkpoint_read_spec(leaf_name, shape)
            if issubclass(type(leaf), RtpModule)
            else None
        )
        rows = spec.row_indices if spec is not None else None
        tensor = (
            checkpoint.read_rows(name, dim, rows)
            if rows is not None
            else checkpoint.read_slice(name, dim, spec.slices if spec else None)
        )
        if not tensor.is_floating_point():
            raise ValueError(
                "Raw Meta checkpoint weights must be floating point"
            )
        # Meta consolidated files are raw model weights, not FT runtime snapshots:
        # checkpoint dtype is converted to the requested parameter compute dtype.
        tensor = tensor.to(dtype=leaf.weight.dtype)
        if issubclass(type(leaf), _PaddedFFN):
            # The owner read only real channels from this rank's global FFN
            # interval. Meta binds the tensor directly, bypassing load_weights.
            width = leaf.padded_intermediate_size // leaf.tp_size
            missing = width - tensor.shape[dim]
            if missing:
                tensor = torch.nn.functional.pad(
                    tensor, (0, missing) if dim == 1 else (0, 0, 0, missing)
                )
        return LoadedCheckpointTensor(tensor, spec) if wrapped and spec else tensor

    def permute(value, head_dim):
        if head_dim % 2 or value.ndim != 2 or value.shape[0] % head_dim:
            raise ValueError(
                "Meta rotary Q/K layout must contain complete even-sized heads"
            )
        heads = value.shape[0] // head_dim
        return (
            value.reshape(heads, head_dim // 2, 2, value.shape[1])
            .transpose(1, 2)
            .reshape(value.shape)
        )

    bindings = []

    def add(names, target, reader):
        bindings.append(
            RuntimeTensorBinding(
                tuple(names), target, lambda values: values[0], lambda: (reader(),)
            )
        )

    def vocabulary(name, target, dim, leaf):
        def prepare(values):
            # prepare_weight_updates runs the actual leaf loader on isolated
            # storage. Embedding owns suppression of its live tied-head weakref.
            updates = leaf.prepare_weight_updates({"weight": values[0]})
            if len(updates) != 1 or updates[0].name != "weight":
                raise ValueError("Meta vocabulary conversion must produce one weight")
            return updates[0].source

        bindings.append(
            RuntimeTensorBinding(
                (name,),
                target,
                prepare,
                lambda: (local(name, dim, leaf, wrapped=True),),
                lambda values: leaf.load_weights({"weight": values[0]}),
            )
        )

    vocabulary("tok_embeddings.weight", "embed_tokens.weight", 1, model.embed_tokens)
    if model.lm_head is not None:
        vocabulary("output.weight", "lm_head.weight", 0, model.lm_head)
    else:
        # Meta import only supports PP=1; no head here denotes an explicit
        # non-generation task. Only the unused LM projection may be skipped.
        checkpoint.entries.pop("output.weight", None)
    add(("norm.weight",), "norm.weight", lambda: local("norm.weight", None, model.norm))
    for index, layer in enumerate(model.layers):
        src = f"layers.{index}."
        dst = f"layers.{index}."
        for name, target, leaf, dim in (
            (
                "attention_norm.weight",
                "input_layernorm.weight",
                layer.input_layernorm,
                None,
            ),
            (
                "ffn_norm.weight",
                "post_attention_layernorm.weight",
                layer.post_attention_layernorm,
                None,
            ),
            (
                "attention.wo.weight",
                "self_attn.o_proj.weight",
                layer.self_attn.o_proj,
                1,
            ),
            ("feed_forward.w2.weight", "mlp.down_proj.weight", layer.mlp.down_proj, 1),
        ):
            full = src + name
            add(
                (full,),
                dst + target,
                lambda full=full, dim=dim, leaf=leaf: local(full, dim, leaf),
            )
        qkv_names = tuple(src + f"attention.w{part}.weight" for part in "qkv")

        def qkv(names=qkv_names, leaf=layer.self_attn.qkv_proj):
            values = [
                local(name, 0, leaf, f"{part}_proj.weight")
                for name, part in zip(names, "qkv")
            ]
            values[:2] = [permute(value, leaf.head_dim) for value in values[:2]]
            return torch.cat(values, dim=0)

        add(qkv_names, dst + "self_attn.qkv_proj.weight", qkv)
        mlp_names = (src + "feed_forward.w1.weight", src + "feed_forward.w3.weight")

        def mlp(names=mlp_names, leaf=layer.mlp.gate_up_proj):
            return torch.cat(
                (
                    local(names[0], 0, leaf, "gate_proj.weight"),
                    local(names[1], 0, leaf, "up_proj.weight"),
                ),
                dim=0,
            )

        add(mlp_names, dst + "mlp.gate_up_proj.weight", mlp)
    checkpoint.load_parameters(model, tuple(bindings), generated_parameters=generated)
