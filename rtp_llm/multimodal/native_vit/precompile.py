"""Build the supported ATOM Qwen image tower using only its model configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from .bundles import ARTIFACTS, config_digest, runtime_target


def write_manifest(directory, model_config, device):
    hashes = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ARTIFACTS
    }
    weights = json.loads((directory / "vit-dynamic.inputs.json").read_text())
    if (
        weights["input_layout"] != "dynamic_spatial_v1"
        or weights["graph_sha256"] != hashes["vit-dynamic.so"]
    ):
        raise ValueError("The dynamic ViT graph does not match its weight manifest")
    record = {
        "model_types": ["qwen4_exp", "atom_qwen4_exp"],
        "embedding_class": "atom.plugin.rtpllm.models.qwen4_exp_vision_impl.Qwen4ExpImageEmbedding",
        "tower_class": "atom.models.qwen3_5_vl.Qwen3VisionTransformer",
        "checkpoint_config_sha256": config_digest(model_config),
        "dtype": "torch.bfloat16",
        "target": runtime_target(device),
        "sha256": hashes,
    }
    (directory / "bundle.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    from .export import export_tower, make_placeholder_tower
    from .qwen_image_preprocess import load_extension

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    if directory.exists() or not directory.name.isidentifier():
        parser.error("--output must be a new directory with a valid Python module name")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
        work = Path(temporary)
        export_tower(make_placeholder_tower(args.model_config), work, dynamic=True)
        subprocess.run(
            ["bash", str(Path(__file__).with_name("build_encoder_bridge.sh")), str(work / "bridge.so")],
            check=True,
        )
        shutil.copyfile(load_extension().__file__, work / "mi308x_qwen_image_preprocess.so")
        (work / "vit.pt2").unlink()
        write_manifest(work, args.model_config, "cuda")
        work.rename(directory)


if __name__ == "__main__":
    main()
