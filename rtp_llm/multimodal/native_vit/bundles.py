"""Select release-built ViT graphs. Serving never exports or compiles a graph."""

import hashlib
from importlib import metadata
import json
import logging
from pathlib import Path
import platform


BUNDLE_ROOT = Path(__file__).with_name("precompiled")
ARTIFACTS = (
    "bridge.so",
    "vit-dynamic.so",
    "vit-dynamic.inputs.json",
    "mi308x_qwen_image_preprocess.so",
)


def config_digest(config_path):
    config = json.loads(Path(config_path).read_text())
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def runtime_target(device):
    import torch

    gpu = torch.cuda.get_device_properties(device)
    return {
        "machine": platform.machine(),
        "gpu": gpu.name,
        "arch": gpu.gcnArchName,
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "hip": torch.version.hip,
        "cxx11_abi": torch.compiled_with_cxx11_abi(),
        "atom": metadata.version("atom"),
        "aiter": metadata.version("amd-aiter"),
    }


def select_bundle(model_config, mm_part, device):
    import torch

    if not torch.version.hip or torch.device(device).type != "cuda":
        return None

    part = type(mm_part)
    entries = []
    for path in sorted(BUNDLE_ROOT.glob("*/bundle.json")):
        record = json.loads(path.read_text())
        if (
            model_config.model_type in record["model_types"]
            and f"{part.__module__}.{part.__qualname__}" == record["embedding_class"]
        ):
            entries.append((path.parent, record))
    if not entries:
        return None

    checkpoint = model_config.ckpt_path
    if not checkpoint or not (Path(checkpoint) / "config.json").is_file():
        return None
    digest = config_digest(Path(checkpoint) / "config.json")
    try:
        target = runtime_target(device)
    except metadata.PackageNotFoundError:
        return None
    tower = type(mm_part.visual)
    for directory, record in entries:
        if (
            record["checkpoint_config_sha256"] != digest
            or record["target"] != target
            or record["tower_class"] != f"{tower.__module__}.{tower.__qualname__}"
            or str(next(mm_part.visual.parameters()).dtype) != record["dtype"]
        ):
            continue
        for name in ARTIFACTS:
            data = (directory / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != record["sha256"][name]:
                raise ValueError(f"Corrupt packaged ViT artifact: {directory / name}")
        logging.info("Selected release ViT bundle %s", directory.name)
        return directory
    logging.info("No matching release ViT bundle for %s on %s", checkpoint, target["arch"])
    return None
