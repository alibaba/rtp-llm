"""Export an external-weight ROCm ViT shared library."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import zipfile

import torch
from torch.export.graph_signature import InputKind
from atom.models.qwen3_5_vl import Qwen3VisionTransformer

from .bundles import vision_norm_eps


def _new_tower(config_path):
    config = json.loads(config_path.read_text())
    with torch.device("meta"):
        return Qwen3VisionTransformer(
            SimpleNamespace(**config["vision_config"]),
            norm_eps=vision_norm_eps(config),
        )


@torch.no_grad()
def make_placeholder_tower(config_path):
    tower = _new_tower(config_path).to(dtype=torch.bfloat16)
    if tuple(tower.buffers()):
        raise ValueError("Config-only ViT export requires explicit buffer initialization")
    tower = tower.to_empty(device="cuda").eval()
    for parameter in tower.parameters():
        parameter.zero_()
    return tower


def load_model(checkpoint):
    from safetensors import safe_open

    tower = _new_tower(checkpoint / "config.json")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights = {}
    for shard in sorted({v for k, v in index.items() if k.startswith("model.visual.")}):
        with safe_open(checkpoint / shard, framework="pt") as f:
            for key in f.keys():
                if key.startswith("model.visual."):
                    weights[key.removeprefix("model.visual.")] = f.get_tensor(key)
    tower.load_state_dict(weights, assign=True, strict=True)
    return tower.eval().to("cuda", torch.bfloat16)


class DynamicEncoder(torch.nn.Module):
    """One patch sequence and the geometric tables for that exact image grid."""

    def __init__(self, tower):
        super().__init__()
        self.patch_embed = tower.patch_embed
        self.blocks = tower.blocks
        self.merger = tower.merger

    def forward(self, pixels, position, cos, sin):
        x = (self.patch_embed(pixels) + position).unsqueeze(1)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.merger(x)


class Encoder(DynamicEncoder):
    def __init__(self, tower, grid):
        super().__init__(tower)
        self.register_buffer("position", tower._compute_pos_embed(grid))
        cos, sin = tower._compute_rotary_emb(grid)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, pixels):
        return super().forward(pixels, self.position, self.cos, self.sin)


def export(checkpoint, output, dynamic=False):
    export_tower(load_model(checkpoint), output, dynamic=dynamic)


@torch.no_grad()
def export_tower(tower, output, dynamic=False):
    grid = [[1, 40, 18]]
    pixels = torch.zeros(720, 1536, device="cuda", dtype=torch.bfloat16)
    inputs = (pixels,)
    shapes = None
    if dynamic:
        encoder = DynamicEncoder(tower).eval()
        inputs += (tower._compute_pos_embed(grid), *tower._compute_rotary_emb(grid))
        if (
            tuple(t.shape[1] for t in inputs) != (1536, 1152, 72, 72)
            or tower.spatial_merge_size != 2
        ):
            raise ValueError("Unsupported Qwen4 dynamic ViT layout")
        # A spatial merge combines four neighboring patches into one visual token.
        merged = torch.export.Dim("visual_tokens", min=2, max=16384)
        shapes = tuple({0: 4 * merged} for _ in inputs)
    else:
        encoder = Encoder(tower, grid).eval()
    torch.testing.assert_close(encoder(*inputs), tower(pixels, grid), rtol=0, atol=0)
    program = torch.export.export(encoder, inputs, dynamic_shapes=shapes, strict=True)
    # Lift parameters and fixed-grid buffers into ordinary graph arguments.
    # The serving process binds these handles once from its existing ATOM tower.
    names = []
    args = []
    user_inputs = iter(inputs)
    for spec in program.graph_signature.input_specs:
        if spec.kind == InputKind.USER_INPUT:
            args.append(next(user_inputs))
        elif spec.kind in (InputKind.PARAMETER, InputKind.BUFFER):
            names.append(spec.target)
            args.append(program.state_dict[spec.target])
        else:
            raise ValueError(f"Unsupported compiled ViT input: {spec}")
    if len(args) != len(names) + len(inputs) or any(
        a is not b for a, b in zip(args[len(names) :], inputs)
    ):
        raise ValueError("Expected bound weights followed by the image inputs")
    flat_shapes = (None,) * len(names) + shapes if dynamic else None
    # The lifted FX module has flat forward arguments (weights, then image inputs).
    program = torch.export.export(
        program.graph_module, tuple(args), dynamic_shapes=flat_shapes, strict=True
    )
    if program.state_dict or any(
        s.kind != InputKind.USER_INPUT for s in program.graph_signature.input_specs
    ):
        raise ValueError("ViT export retained model constants")
    output.mkdir(parents=True, exist_ok=True)
    package = output / "vit.pt2"
    torch._inductor.aoti_compile_and_package(
        program,
        package_path=str(package),
        inductor_configs={
            "emulate_precision_casts": True,
            "aot_inductor.precompile_headers": False,
            "aot_inductor.embed_kernel_binary": True,
        },
    )
    with zipfile.ZipFile(package) as archive:
        (library,) = [name for name in archive.namelist() if name.endswith(".so")]
        graph = output / ("vit-dynamic.so" if dynamic else "vit-external.so")
        with archive.open(library) as src, graph.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    manifest = {
        **(
            {"input_layout": "dynamic_spatial_v1", "patch_range": [8, 65536]}
            if dynamic
            else {}
        ),
        "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
        "weights": [
            [name, list(tensor.shape), list(tensor.stride()), str(tensor.dtype)]
            for name, tensor in zip(names, args)
        ],
    }
    graph.with_suffix(".inputs.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Use a shared symbolic patch dimension for still images",
    )
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.dynamic)
