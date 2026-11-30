"""Export a checkpoint-specific fixed-grid ROCm ViT shared library."""

import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import zipfile

import torch
from safetensors import safe_open
from atom.models.qwen3_5_vl import Qwen3VisionTransformer


def load_model(checkpoint):
    conf = json.loads((checkpoint / "config.json").read_text())
    with torch.device("meta"):
        tower = Qwen3VisionTransformer(
            SimpleNamespace(**conf["vision_config"]),
            norm_eps=conf["text_config"]["rms_norm_eps"],
        )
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


class Encoder(torch.nn.Module):
    def __init__(self, tower, grid):
        super().__init__()
        self.patch_embed = tower.patch_embed
        self.blocks = tower.blocks
        self.merger = tower.merger
        self.register_buffer("position", tower._compute_pos_embed(grid))
        cos, sin = tower._compute_rotary_emb(grid)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, pixels):
        x = (self.patch_embed(pixels) + self.position).unsqueeze(1)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        return self.merger(x)


@torch.no_grad()
def export(checkpoint, output):
    tower = load_model(checkpoint)
    grid = [[1, 40, 18]]
    pixels = torch.zeros(720, 1536, device="cuda", dtype=torch.bfloat16)
    encoder = Encoder(tower, grid).eval()
    torch.testing.assert_close(encoder(pixels), tower(pixels, grid), rtol=0, atol=0)
    program = torch.export.export(encoder, (pixels,), strict=True)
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
        with archive.open(library) as src, (output / "vit.so").open("wb") as dst:
            shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
