"""Build a reduced BF16 checkpoint with the native GLM Loop text and ViT schema."""

import argparse
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.models.glm5 import _read_glm5_checkpoint_config
from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm54_vit import (
    Glm54VitMixin,
    configure_glm54_vit,
)
from rtp_llm.utils.base_model_datatypes import VitParameters

INDEX = "model.safetensors.index.json"
ASSETS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
SHARD_BYTES = 128 * 1024**2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def make_config(donor, hidden_size, moe_intermediate_size):
    formal = read_json(donor / "config.json")
    text = formal["text_config"]
    vision = formal["vision_config"]
    if (
        formal.get("model_type") != "glm_loop"
        or formal.get("architectures") != ["GlmLoopForConditionalGeneration"]
        or [
            text[k]
            for k in (
                "num_hidden_layers",
                "loop_prelude_layers",
                "loop_layers",
                "loop_cycles",
                "loop_coda_layers",
                "loop_swa_window",
                "num_nextn_predict_layers",
                "num_attention_heads",
                "kv_lora_rank",
                "qk_nope_head_dim",
                "qk_rope_head_dim",
                "v_head_dim",
                "index_n_heads",
                "index_head_dim",
            )
        ]
        != [78, 26, 28, 2, 24, 128, 1, 64, 512, 192, 64, 256, 32, 128]
        or [
            vision[k]
            for k in ("patch_size", "temporal_patch_size", "spatial_merge_size")
        ]
        != [14, 2, 2]
    ):
        raise ValueError("Unexpected native GLM Loop checkpoint schema")
    formal.pop("quantization_config", None)
    text.pop("quantization_config", None)
    text.update(
        hidden_size=hidden_size,
        q_lora_rank=128,
        intermediate_size=256,
        moe_intermediate_size=moe_intermediate_size,
        n_routed_experts=8,
        num_experts_per_tok=2,
        dtype="bfloat16",
    )
    vision.update(
        hidden_size=128,
        depth=2,
        num_heads=4,
        intermediate_size=256,
        projection_intermediate_size=256,
        out_hidden_size=text["hidden_size"],
    )
    return formal


def text_shapes(config):
    text = config["text_config"]
    hidden = text["hidden_size"]
    heads = text["num_attention_heads"]
    q_rank = text["q_lora_rank"]
    kv_rank = text["kv_lora_rank"]
    nope = text["qk_nope_head_dim"]
    rope = text["qk_rope_head_dim"]
    value = text["v_head_dim"]
    index_heads = text["index_n_heads"]
    index_dim = text["index_head_dim"]
    vocab = text["vocab_size"]
    physical = text["num_hidden_layers"]
    experts = text["n_routed_experts"]
    intermediate = text["moe_intermediate_size"]

    yield "model.language_model.embed_tokens.weight", (vocab, hidden)
    yield "model.language_model.norm.weight", (hidden,)
    yield "lm_head.weight", (vocab, hidden)
    for cycle in range(text["loop_cycles"]):
        yield f"loop_region_gate_1_{cycle}.weight", (1, hidden)
        yield f"loop_region_gate_1_{cycle}.bias", (1,)

    attention = {
        "q_a_layernorm.weight": (q_rank,),
        "q_a_proj.weight": (q_rank, hidden),
        "q_b_proj.weight": (heads * (nope + rope), q_rank),
        "kv_a_layernorm.weight": (kv_rank,),
        "kv_a_proj_with_mqa.weight": (kv_rank + rope, hidden),
        "kv_b_proj.weight": (heads * (nope + value), kv_rank),
        "o_proj.weight": (hidden, heads * value),
    }
    indexer = {
        "indexer.wq_b.weight": (index_heads * index_dim, q_rank),
        "indexer.wk.weight": (index_dim, hidden),
        "indexer.k_norm.weight": (index_dim,),
        "indexer.k_norm.bias": (index_dim,),
        "indexer.weights_proj.weight": (index_heads, hidden),
    }

    def mlp(prefix, width):
        yield prefix + ".gate_proj.weight", (width, hidden)
        yield prefix + ".up_proj.weight", (width, hidden)
        yield prefix + ".down_proj.weight", (hidden, width)

    for i in range(physical + text["num_nextn_predict_layers"]):
        prefix = f"model.language_model.layers.{i}."
        yield prefix + "input_layernorm.weight", (hidden,)
        yield prefix + "post_attention_layernorm.weight", (hidden,)
        for key, shape in attention.items():
            yield prefix + "self_attn." + key, shape
        if i >= physical or text["indexer_types"][i] == "full":
            for key, shape in indexer.items():
                yield prefix + "self_attn." + key, shape
        if i < text["first_k_dense_replace"]:
            yield from mlp(prefix + "mlp", text["intermediate_size"])
        else:
            yield prefix + "mlp.gate.weight", (experts, hidden)
            yield prefix + "mlp.gate.e_score_correction_bias", (experts,)
            yield from mlp(
                prefix + "mlp.shared_experts", intermediate * text["n_shared_experts"]
            )
            for expert in range(experts):
                yield from mlp(prefix + f"mlp.experts.{expert}", intermediate)
        if i >= physical:
            yield prefix + "eh_proj.weight", (hidden, 2 * hidden)
            yield prefix + "enorm.weight", (hidden,)
            yield prefix + "hnorm.weight", (hidden,)
            yield prefix + "shared_head.norm.weight", (hidden,)


def vision_shapes(config, donor):
    model_config = SimpleNamespace(
        hidden_size=config["text_config"]["hidden_size"],
        mm_model_config=SimpleNamespace(),
        mm_related_params=VitParameters(),
    )
    configure_glm54_vit(model_config, config, str(donor))
    tower = Glm54VitMixin._get_mm_module(model_config.mm_related_params, VitConfig())
    for name, parameter in tower.named_parameters():
        yield "model.visual." + name, tuple(parameter.shape)


def target_keys(donor, config):
    expert_count = config["text_config"]["n_routed_experts"]
    vision_depth = config["vision_config"]["depth"]
    for key in read_json(donor / INDEX)["weight_map"]:
        expert = re.search(r"\.mlp\.experts\.(\d+)\.", key)
        vision_block = re.match(r"model\.visual\.blocks\.(\d+)\.", key)
        if (
            not key.endswith(".weight_scale_inv")
            and (expert is None or int(expert[1]) < expert_count)
            and (vision_block is None or int(vision_block[1]) < vision_depth)
        ):
            yield key


def group_shards(shapes):
    current = {}
    size = 0
    for name, shape in shapes.items():
        tensor_bytes = math.prod(shape) * 2
        if current and size + tensor_bytes > SHARD_BYTES:
            yield current
            current = {}
            size = 0
        current[name] = shape
        size += tensor_bytes
    if current:
        yield current


def make_tensor(name, shape, generator):
    if name == "loop_region_gate_1_0.bias":
        return torch.full(shape, 0.5, dtype=torch.bfloat16)
    if name == "loop_region_gate_1_1.bias":
        return torch.full(shape, -0.5, dtype=torch.bfloat16)
    if name.endswith("bias"):
        return torch.zeros(shape, dtype=torch.bfloat16)
    if len(shape) == 1:
        return torch.ones(shape, dtype=torch.bfloat16)
    return torch.empty(shape, dtype=torch.bfloat16).normal_(
        0, 0.02, generator=generator
    )


def write_checkpoint(destination, donor, config, groups, seed, size):
    if os.path.lexists(destination):
        raise FileExistsError(f"Fixture already exists: {destination}")
    stage = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    try:
        for asset in ASSETS:
            shutil.copyfile(donor / asset, stage / asset)
        write_json(stage / "config.json", config)
        _read_glm5_checkpoint_config(stage)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        weight_map = {}
        for i, group in enumerate(groups, 1):
            name = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
            shards = {
                key: make_tensor(key, shape, generator) for key, shape in group.items()
            }
            save_file(shards, stage / name, metadata={"format": "pt"})
            del shards
            with safe_open(stage / name, framework="pt", device="cpu") as shard:
                if set(shard.keys()) != group.keys():
                    raise ValueError(f"Invalid keys in fixture shard {name}")
                for key, shape in group.items():
                    tensor = shard.get_slice(key)
                    if (
                        tensor.get_dtype() != "BF16"
                        or tuple(tensor.get_shape()) != shape
                    ):
                        raise ValueError(f"Invalid fixture tensor {key}")
            weight_map.update(dict.fromkeys(group, name))
        write_json(
            stage / INDEX, {"metadata": {"total_size": size}, "weight_map": weight_map}
        )
        write_json(stage / ".native-mock-verified.json", {"seed": seed, "size": size})
        destination.symlink_to(stage.name, target_is_directory=True)
    finally:
        # A concurrent publisher cannot overwrite an existing fixture. Retain
        # the stage only when the link names this invocation's verified tree.
        if not destination.is_symlink() or os.readlink(destination) != stage.name:
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=54)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--moe-intermediate-size", type=int, default=2048)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    # FP8 MegaMoE TMA rows carry one scale byte per 32 channels.
    for name, size in (
        ("--hidden-size", args.hidden_size),
        ("--moe-intermediate-size", args.moe_intermediate_size),
    ):
        if size <= 0 or size % 512:
            parser.error(f"{name} must be a positive multiple of 512 for FP8 MegaMoE")
    destination = args.destination.absolute()
    donor = args.donor.resolve(strict=True)
    config = make_config(donor, args.hidden_size, args.moe_intermediate_size)
    shapes = dict(text_shapes(config))
    shapes.update(vision_shapes(config, donor))
    expected = set(target_keys(donor, config))
    if shapes.keys() != expected:
        missing = sorted(expected - shapes.keys())
        extra = sorted(shapes.keys() - expected)
        raise ValueError(
            f"Fixture differs from native key schema. Missing {missing[:20]}, extra {extra[:20]}"
        )
    groups = list(group_shards(shapes))
    size = sum(math.prod(shape) * 2 for shape in shapes.values())
    if not args.plan:
        write_checkpoint(destination, donor, config, groups, args.seed, size)
    print(
        f"Native GLM Loop fixture: {len(shapes)} tensors in {len(groups)} shards, {size} BF16 bytes"
    )
    if not args.plan:
        print(f"Published {destination}")


if __name__ == "__main__":
    main()
