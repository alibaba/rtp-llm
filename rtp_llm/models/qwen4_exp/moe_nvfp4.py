"""Manifest validation for Qwen4 ModelOpt NVFP4 checkpoints."""

import re


def validate_nvfp4_manifest(config, weight_map):
    quant = config.get("quantization_config") or {}
    if (
        quant.get("quant_method") != "modelopt"
        or str(quant.get("quant_algo", "")).upper() != "NVFP4"
        or type(quant.get("group_size")) is not int
        or quant["group_size"] != 16
        or quant.get("with_input_scale") is not True
    ):
        raise ValueError("Qwen4 NVFP4 requires ModelOpt group-16 quantization")
    text = config["text_config"]
    prefixes = [("model.language_model", int(text["num_hidden_layers"]))]
    if any(name.startswith("mtp.") for name in weight_map):
        prefixes.append(("mtp", 1))
    expected = {
        f"{prefix}.layers.{layer}.mlp.experts.{expert}.{projection}_proj.weight"
        for prefix, layers in prefixes
        for layer in range(layers)
        for expert in range(int(text["num_experts"]))
        for projection in ("gate", "up", "down")
    }
    experts = {
        name
        for name in weight_map
        if re.fullmatch(
            r"(?:model\.language_model|mtp)\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate|up|down)_proj\.weight",
            name,
        )
    }
    if experts != expected:
        raise ValueError("Qwen4 NVFP4 requires complete split expert projections")
    for suffix in (".weight_scale", ".weight_scale_2", ".input_scale"):
        actual = {name for name in weight_map if name.endswith(suffix)}
        if actual != {name.removesuffix(".weight") + suffix for name in expected}:
            raise ValueError("Qwen4 NVFP4 scales must cover exactly the routed experts")
