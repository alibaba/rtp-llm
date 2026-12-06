"""Select release-built ViT graphs. Serving never exports or compiles a graph."""

import hashlib
from importlib import metadata
import json
import logging
from pathlib import Path
import platform


BUNDLE_ROOT = Path(__file__).with_name("precompiled")
RELEASE_MODEL_CONFIG = (
    Path(__file__).with_name("configs") / "qwen38_flash_next_ptpc_fp8" / "config.json"
)
ARTIFACTS = (
    "bridge.so",
    "vit-dynamic.so",
    "vit-dynamic.inputs.json",
    "mi308x_qwen_image_preprocess.so",
)

# These spellings describe the same ATOM image path when omitted or explicit.
_VISION_DEFAULTS = {
    "deepstack_visual_indexes": [],
    "enable_3d_vit": False,
    "hidden_act": "silu",
    "patch_embed_type": "conv3d",
    "tpool_mode": "mean",
}


def _config_digest(config):
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def config_digest(config_path):
    """Return the whole-config digest used in legacy bundle manifests."""
    return _config_digest(json.loads(Path(config_path).read_text()))


def vision_norm_eps(config):
    # ATOM passes this value from text_config to the vision LayerNorm modules.
    return float(config.get("text_config", {}).get("rms_norm_eps", 1e-6))


def vision_graph_digest(config):
    vision = {**_VISION_DEFAULTS, **config["vision_config"]}
    # The tower class is checked separately and trained weights are bound at runtime.
    vision.pop("model_type", None)
    vision.pop("initializer_range", None)
    return _config_digest(
        {"vision_config": vision, "norm_eps": vision_norm_eps(config)}
    )


def _matches_config(record, config):
    if "vision_graph_sha256" in record:
        return record["vision_graph_sha256"] == vision_graph_digest(config)

    checkpoint_digest = record["checkpoint_config_sha256"]
    if checkpoint_digest == _config_digest(config):
        return True
    # Older internal images carry the entire checkpoint digest. Only derive a
    # compatible signature from a reference that verifies against that digest.
    if not RELEASE_MODEL_CONFIG.is_file():
        return False
    reference = json.loads(RELEASE_MODEL_CONFIG.read_text())
    return checkpoint_digest == _config_digest(reference) and (
        vision_graph_digest(config) == vision_graph_digest(reference)
    )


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
        if f"{part.__module__}.{part.__qualname__}" == record["embedding_class"]:
            entries.append((path.parent, record))
    if not entries:
        return None

    checkpoint = model_config.ckpt_path
    if not checkpoint or not (Path(checkpoint) / "config.json").is_file():
        return None
    config = json.loads((Path(checkpoint) / "config.json").read_text())
    try:
        target = runtime_target(device)
    except metadata.PackageNotFoundError:
        return None
    tower = type(mm_part.visual)
    for directory, record in entries:
        if (
            record["target"] != target
            or record["tower_class"] != f"{tower.__module__}.{tower.__qualname__}"
            or str(next(mm_part.visual.parameters()).dtype) != record["dtype"]
        ):
            continue
        try:
            if not _matches_config(record, config):
                continue
        except (KeyError, TypeError, ValueError):
            logging.info("Cannot match ViT graph configuration for %s", checkpoint)
            continue
        for name in ARTIFACTS:
            data = (directory / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != record["sha256"][name]:
                raise ValueError(f"Corrupt packaged ViT artifact: {directory / name}")
        logging.info("Selected release ViT bundle %s", directory.name)
        return directory
    logging.info("No matching release ViT bundle for %s on %s", checkpoint, target["arch"])
    return None
