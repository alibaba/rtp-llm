"""Build the supported ATOM Qwen image tower using only its model configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from .bundles import ARTIFACTS, BUNDLE_ROOT, config_digest, runtime_target

MODEL_CONFIG = (
    Path(__file__).with_name("configs") / "qwen38_flash_next_ptpc_fp8" / "config.json"
)
BUNDLE_NAME = "qwen38_flash_next_mi308x"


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--install", action="store_true", help="Build into the installed RTP-LLM package"
    )
    args = parser.parse_args()
    if args.install:
        if args.model_config is not None or args.output is not None:
            parser.error("--install cannot be combined with --model-config or --output")
        args.model_config = MODEL_CONFIG
        args.output = BUNDLE_ROOT / BUNDLE_NAME
    elif args.model_config is None or args.output is None:
        parser.error("provide --install or both --model-config and --output")
    if not args.model_config.is_file():
        parser.error(f"model configuration not found: {args.model_config}")
    directory = args.output.resolve()
    if directory.exists() or not directory.name.isidentifier():
        parser.error("--output must be a new directory with a valid Python module name")

    if args.install:
        import torch

        if not torch.version.hip or not torch.cuda.is_available():
            parser.error("--install requires a visible ROCm MI308X device")
        properties = torch.cuda.get_device_properties(0)
        if "MI308X" not in properties.name or not properties.gcnArchName.startswith(
            "gfx942"
        ):
            parser.error(f"--install requires MI308X, found {properties.name}")

    from .export import export_tower, make_placeholder_tower
    from .qwen_image_preprocess import load_extension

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
        if args.install:
            # RUN builds as root, while serving workers may use another UID.
            work.chmod(0o755)
        work.rename(directory)
    print(f"Built ViT bundle at {directory}")


if __name__ == "__main__":
    main()
