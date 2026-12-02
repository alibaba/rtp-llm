"""Make a GLM-5.3 text checkpoint exercise the shared decoder loop and Flash ViT."""

import json
import math
import struct
from pathlib import Path

import numpy as np
from smoke.data.model.glm5.glm54_mock_gates import GATE_SHARD, make_mock_gate_shard


def write_fake_vit(path, spec):
    # Keep the real GPU work shapes. Write one chunk at a time: the 24-layer
    # Flash reference tower has over a gigabyte of BF16 parameters.
    depth = spec["vision_config"]["depth"]
    shapes = {}
    for name, shape in spec["tensor_shapes"].items():
        for layer in range(depth if "{layer}" in name else 1):
            shapes[name.format(layer=layer)] = shape
    header = {}
    offset = 0
    for name, shape in shapes.items():
        end = offset + 2 * math.prod(shape)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    raw_header = json.dumps(header, separators=(",", ":")).encode("ascii")
    raw_header += b" " * (-len(raw_header) % 8)
    rng = np.random.default_rng(1764)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        for name, shape in shapes.items():
            remaining = math.prod(shape)
            while remaining:
                count = min(remaining, 1 << 20)
                if name.endswith(".bias"):
                    data = np.zeros(count, dtype="<u2")
                elif "norm" in name and len(shape) == 1:
                    data = np.full(count, 0x3F80, dtype="<u2")
                else:
                    values = rng.standard_normal(count, dtype=np.float32)
                    values *= math.prod(shape[1:]) ** -0.5
                    data = (values.view(np.uint32) >> 16).astype("<u2")
                f.write(data.tobytes())
                remaining -= count
    return shapes, offset


def build_checkpoint(donor, destination):
    spec = json.loads(Path(__file__).with_name("glm54_fake_vit_spec.json").read_text())
    config = json.loads((donor / "config.json").read_text())
    if (
        config["architectures"] != ["GlmMoeDsaForCausalLM"]
        or config["num_hidden_layers"] != 78
        or config["num_nextn_predict_layers"] != 1
        or config["indexer_types"][26] != "full"
        or config["quantization_config"]["expert_dtype"] != "fp4"
    ):
        raise ValueError(f"Expected the GLM-5.3 78-layer FP4 MoE text donor at {donor}")
    tokens = {
        x["content"]: x["id"]
        for x in json.loads((donor / "tokenizer.json").read_text())["added_tokens"]
    }
    config.update(
        glm54_mock_vit=True,
        glm5_loop_layer_range=[26, 54],
        vision_config=spec["vision_config"],
        image_start_token_id=tokens["<|begin_of_image|>"],
        image_end_token_id=tokens["<|end_of_image|>"],
        image_token_id=tokens["<|image|>"],
        video_start_token_id=tokens["<|begin_of_video|>"],
        video_end_token_id=tokens["<|end_of_video|>"],
        video_token_id=tokens["<|video|>"],
    )
    index_file = "model.safetensors.index.json"
    index = json.loads((donor / index_file).read_text())
    weights = index["weight_map"]
    if "model.layers.78.input_layernorm.weight" not in weights or any(
        k.startswith("model.visual.") for k in weights
    ):
        raise ValueError("Expected MTP weights and a text-only donor")
    gate_keys, gate_shard, gate_size = make_mock_gate_shard(config["hidden_size"])
    if GATE_SHARD in weights.values() or any(name in weights for name in gate_keys):
        raise ValueError("The text donor already contains GLM5 loop gate weights")
    destination.mkdir()
    for name in {
        *weights.values(),
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
    }:
        if Path(name).name != name:
            raise ValueError(f"Unexpected donor asset name {name}")
        (destination / name).symlink_to((donor / name).resolve(strict=True))
    vision_file = "synthetic-vision.safetensors"
    shapes, payload_size = write_fake_vit(destination / vision_file, spec)
    (destination / GATE_SHARD).write_bytes(gate_shard)
    weights.update(dict.fromkeys(shapes, vision_file))
    weights.update(dict.fromkeys(gate_keys, GATE_SHARD))
    index["metadata"]["total_size"] += payload_size + gate_size
    for name, value in (
        (index_file, index),
        ("config.json", config),
        ("processor_config.json", spec["processor_config"]),
    ):
        (destination / name).write_text(json.dumps(value))
    print(
        f"GLM5.3 donor {donor}, 78 source / 106 logical / one MTP layer, "
        f"{len(shapes)} synthetic ViT tensors and two synthetic Damp Gates",
        flush=True,
    )
