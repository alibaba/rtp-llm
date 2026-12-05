"""Preserve ModelOpt NVFP4 experts and the checkpoint's BF16 dense tensors."""

import json
import re
import struct
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open

from rtp_llm.config.quant_config import ModelOptFp4Config
from rtp_llm.model_loader.ffn_weight import MoeWeight
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.per_group_fp4_quant_weight import PerGroupFp4Weight
from rtp_llm.utils.model_weight import W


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


class Qwen4Nvfp4MoeWeight(PerGroupFp4Weight):
    supports_fastsafetensors_iteration = False

    def __init__(self, src_weight_info, quant_config):
        super().__init__(src_weight_info, quant_config, name=src_weight_info.name)

    @classmethod
    def support(cls, quant_config, src_weight_info):
        # Installed only by the model-owned weight mapping.
        return False

    def _load_raw_tensor(self, tensor_source, layer_id, device, load_config):
        if self.kernel.name == W.moe_w1:
            # The common fused descriptor has one outer scale for up/gate.
            # Preserve the checkpoint exactly; never replace unequal scales
            # with their maximum without rescaling the packed weights.
            for expert in load_config.get_selected_experts(
                layer_id, self.kernel.config.expert_num
            ):
                scales = [
                    tensor_source.load_tensor(
                        self.kernel._ckpt_name(weight, layer_id, expert).removesuffix(
                            ".weight"
                        )
                        + ".weight_scale_2",
                        torch.float32,
                    )
                    for weight in self.kernel.weights
                ]
                if (
                    len(scales) != 2
                    or any(len(scale) != 1 or scale[0].numel() != 1 for scale in scales)
                    or not torch.equal(scales[0][0], scales[1][0])
                ):
                    raise ValueError("Qwen4 NVFP4 requires equal up/gate outer scales")
        return super()._load_raw_tensor(tensor_source, layer_id, device, load_config)


class Qwen4Nvfp4WeightInfo(ModelWeightInfo):
    def to_quant_weight_info(self, quant_config):
        if (
            not isinstance(quant_config, ModelOptFp4Config)
            or not quant_config.is_quanted()
            or quant_config.group_size() != 16
        ):
            raise ValueError("Qwen4 NVFP4 requires a prequantized group-16 recipe")
        layers = []
        for layer in self.layer_weights:
            converted = []
            for weight in layer:
                if isinstance(weight, MoeWeight):
                    weight = MoeWeight(
                        [
                            (
                                Qwen4Nvfp4MoeWeight(child, quant_config)
                                if child.name in (W.moe_w1, W.moe_w2)
                                else child
                            )
                            for child in weight.sub_weights.values()
                        ],
                        config=weight.config,
                    )
                converted.append(weight)
            layers.append(converted)
        return ModelWeightInfo(self.weights, layers)


_PLE_MODULE = re.compile(
    r"model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding$"
)
_PLE_WEIGHT = re.compile(
    r"(model\.language_model\.layers\.\d+\.ple\.ple_embedding\."
    r"ngram_embedding)\.shard_(\d+)\.weight$"
)
_DRAFT_MODULE = "mtp.layers.0.mlp.experts"
_PROJECTIONS = ("gate", "up", "down")
_NVFP4_SUFFIXES = ("weight", "weight_scale", "weight_scale_2", "input_scale")


def _is_mapping(value) -> bool:
    return type(value) is dict or issubclass(type(value), Mapping)


def is_qwen4_nvfp4_checkpoint(config_json: dict) -> bool:
    """Recognize the family; the validator rejects unsupported mixed recipes."""
    if not _is_mapping(config_json):
        return False
    text = (config_json["text_config"] if "text_config" in config_json else None) or {}
    quant = (
        config_json["quantization_config"]
        if "quantization_config" in config_json
        else None
    ) or {}
    return (
        _is_mapping(text)
        and _is_mapping(quant)
        and (
            ("model_type" in config_json and config_json["model_type"] == "qwen4_exp")
            or ("model_type" in text and text["model_type"] == "qwen4_exp_text")
        )
        and "quant_method" in quant
        and quant["quant_method"] == "modelopt"
        and "quant_algo" in quant
        and quant["quant_algo"] == "MIXED_PRECISION"
    )


def _positive_int(text, name):
    value = text[name] if name in text else None
    if type(value) is not int or value <= 0:
        raise ValueError(f"Qwen4 NVFP4 requires positive integer {name}")
    return value


def _group_spec(algo):
    if algo == "FP8":
        return {"weights": {"dynamic": False, "num_bits": 8, "type": "float"}}
    bits, size = (4, 16) if algo == "NVFP4" else (8, 128)
    weights = {
        "dynamic": False,
        "num_bits": bits,
        "type": "float",
        "group_size": size,
    }
    activations = dict(weights, dynamic=algo == "FP8_PB_WO")
    return {"weights": weights, "input_activations": activations}


def _quantized_modules(config_json):
    if not is_qwen4_nvfp4_checkpoint(config_json):
        raise ValueError("Qwen4 NVFP4 requires ModelOpt MIXED_PRECISION metadata")
    text = config_json["text_config"] if "text_config" in config_json else None
    if not _is_mapping(text):
        raise ValueError("Qwen4 NVFP4 requires text_config geometry")
    layers = _positive_int(text, "num_hidden_layers")
    experts = _positive_int(text, "num_experts")
    quant = config_json["quantization_config"]
    modules = quant["quantized_layers"] if "quantized_layers" in quant else None
    groups = quant["config_groups"] if "config_groups" in quant else None
    if not _is_mapping(modules) or not modules:
        raise ValueError("Qwen4 NVFP4 requires explicit quantized_layers")
    if not _is_mapping(groups) or not groups:
        raise ValueError("Qwen4 NVFP4 requires explicit config_groups")

    target = {
        f"model.language_model.layers.{layer}.mlp.experts" for layer in range(layers)
    }
    ple = set()
    for name, spec in modules.items():
        if type(name) is not str or not _is_mapping(spec):
            raise ValueError("Qwen4 NVFP4 malformed quantized_layers entry")
        if name in target:
            expected = {"quant_algo": "NVFP4", "group_size": 16}
        elif name == _DRAFT_MODULE:
            expected = {"quant_algo": "FP8_PB_WO", "group_size": 128}
        elif (match := _PLE_MODULE.fullmatch(name)) and int(match[1]) < layers:
            expected = {"quant_algo": "FP8"}
            ple.add(name)
        else:
            raise ValueError(f"Qwen4 NVFP4 unsupported quantized module: {name}")
        if spec != expected:
            raise ValueError(
                f"Qwen4 NVFP4 unsupported quantization specification: {name}"
            )
    if not target.issubset(modules):
        raise ValueError("Qwen4 NVFP4 quantized_layers must cover every target layer")
    if len(ple) > 1:
        raise ValueError("Qwen4 NVFP4 supports at most one FP8 PLE module")

    grouped = set()
    for group in groups.values():
        if not _is_mapping(group):
            raise ValueError("Qwen4 NVFP4 malformed config_groups entry")
        targets = group["targets"] if "targets" in group else None
        if type(targets) is not list or not targets:
            raise ValueError("Qwen4 NVFP4 config_groups requires explicit targets")
        for name in targets:
            if type(name) is not str or name not in modules or name in grouped:
                raise ValueError(
                    "Qwen4 NVFP4 config_groups targets disagree with quantized_layers"
                )
            expected = _group_spec(modules[name]["quant_algo"])
            actual = {key: value for key, value in group.items() if key != "targets"}
            if actual != expected:
                raise ValueError(
                    f"Qwen4 NVFP4 config_groups specification disagrees: {name}"
                )
            grouped.add(name)
    if grouped != set(modules):
        raise ValueError(
            "Qwen4 NVFP4 config_groups must cover exactly quantized_layers"
        )
    return target, _DRAFT_MODULE in modules, ple, experts


def _manifest_tensors(config_json, weight_map):
    target, has_draft, ple, experts = _quantized_modules(config_json)
    if not _is_mapping(weight_map) or not weight_map:
        raise ValueError("Qwen4 NVFP4 requires a non-empty weight_map")
    if not all(type(name) is str for name in weight_map):
        raise ValueError("Qwen4 NVFP4 weight_map names must be strings")
    keys = set(weight_map)
    nvfp4 = {
        f"{module}.{expert}.{projection}_proj.{suffix}"
        for module in target
        for expert in range(experts)
        for projection in _PROJECTIONS
        for suffix in _NVFP4_SUFFIXES
    }
    draft = (
        {
            f"{_DRAFT_MODULE}.{expert}.{projection}_proj.{suffix}"
            for expert in range(experts)
            for projection in _PROJECTIONS
            for suffix in ("weight", "weight_scale_inv")
        }
        if has_draft
        else set()
    )
    if not nvfp4.issubset(keys):
        raise ValueError(
            "Qwen4 NVFP4 manifest is missing target expert projections or companions"
        )
    if not draft.issubset(keys):
        raise ValueError(
            "Qwen4 NVFP4 manifest is missing draft FP8 projections or companions"
        )

    ple_weights = {name for name in keys if _PLE_WEIGHT.fullmatch(name)}
    if {name.rsplit(".shard_", 1)[0] for name in ple_weights} != ple:
        raise ValueError("Qwen4 NVFP4 PLE manifest disagrees with quantized_layers")
    for module in ple:
        indices = sorted(
            int(_PLE_WEIGHT.fullmatch(name)[2])
            for name in ple_weights
            if name.startswith(module + ".")
        )
        if indices != list(range(len(indices))):
            raise ValueError(
                "Qwen4 NVFP4 PLE shard indices must be contiguous from zero"
            )
    ple_scales = {module + ".weight_scale" for module in ple}
    if not ple_scales.issubset(keys):
        raise ValueError("Qwen4 NVFP4 PLE table is missing its global scale")
    known = nvfp4 | draft | ple_weights | ple_scales
    for name in keys - known:
        suffix = name.rsplit(".", 1)[-1]
        if ".mlp.experts." in name or suffix.startswith(
            ("weight_scale", "input_scale")
        ):
            raise ValueError(
                f"Qwen4 NVFP4 unexpected expert or quantization tensor: {name}"
            )
    return nvfp4, draft, ple_weights, ple_scales


def validate_moe_nvfp4_manifest(config_json: dict, weight_map: Mapping) -> None:
    """Validate complete namespaces without opening checkpoint shard files."""
    _manifest_tensors(config_json, weight_map)


def _tensor_contract(name, nvfp4, draft, ple_weights, ple_scales, hidden, intermediate):
    if name in ple_scales:
        return ("BF16", "F32"), [1], True
    if name in ple_weights:
        return ("F8_E4M3",), None, False
    if name not in nvfp4 and name not in draft:
        return None
    n, k = (hidden, intermediate) if ".down_proj." in name else (intermediate, hidden)
    suffix = name.rsplit(".", 1)[-1]
    if name in draft:
        if suffix == "weight_scale_inv":
            return ("BF16", "F32"), [(n + 127) // 128, (k + 127) // 128], False
        return ("F8_E4M3",), [n, k], False
    if suffix == "weight":
        return ("U8",), [n, k // 2], False
    if suffix == "weight_scale":
        return ("F8_E4M3",), [n, k // 16], False
    return ("F32",), [1], True


def validate_moe_nvfp4_checkpoint(config_json: dict, weight_map: Mapping, root) -> None:
    """Validate shard headers and small scalar scales, never materialize weights.

    safe_open verifies offsets against file sizes.  Only per-tensor scalar
    scales are read; expert/PLE weights and block scale arrays remain unmapped
    as tensors.  Cross-expert activation-scale and gate/up-scale compatibility
    is a separate loader/consumer contract.
    """
    namespaces = _manifest_tensors(config_json, weight_map)
    text = config_json["text_config"]
    hidden = _positive_int(text, "hidden_size")
    intermediate = _positive_int(text, "moe_intermediate_size")
    if hidden % 16 or intermediate % 16:
        raise ValueError(
            "Qwen4 NVFP4 expert dimensions must be multiples of group size 16"
        )
    root = Path(root).resolve()
    by_shard = {}
    for name, shard in weight_map.items():
        if type(shard) is not str:
            raise ValueError("Qwen4 NVFP4 requires relative safetensors shard paths")
        path = Path(shard)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".safetensors":
            raise ValueError("Qwen4 NVFP4 requires relative safetensors shard paths")
        if not (root / path).resolve().is_relative_to(root):
            raise ValueError("Qwen4 NVFP4 shard path escapes checkpoint directory")
        by_shard.setdefault(shard, []).append(name)
    for shard, names in by_shard.items():
        path = root / shard
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            with path.open("rb") as source:
                header_size = struct.unpack("<Q", source.read(8))[0]
                header = json.loads(source.read(header_size))
            if set(tensors.keys()) != set(names):
                raise ValueError(f"Qwen4 NVFP4 shard/index keys disagree: {shard}")
            for name in names:
                metadata = header[name]
                contract = _tensor_contract(name, *namespaces, hidden, intermediate)
                if contract is None:
                    if metadata["dtype"].startswith("F8_") or (
                        name.endswith(".weight") and metadata["dtype"] == "U8"
                    ):
                        raise ValueError(
                            f"Qwen4 NVFP4 undeclared quantized tensor: {name}"
                        )
                    continue
                dtypes, shape, scalar = contract
                actual_shape = metadata["shape"]
                shape_matches = (
                    actual_shape == shape
                    if shape is not None
                    else len(actual_shape) == 2 and min(actual_shape) > 0
                )
                if metadata["dtype"] not in dtypes or not shape_matches:
                    raise ValueError(f"Qwen4 NVFP4 tensor dtype/shape mismatch: {name}")
                if scalar:
                    value = tensors.get_tensor(name).float()
                    if not bool(torch.isfinite(value).all()) or not bool(
                        (value > 0).all()
                    ):
                        raise ValueError(
                            "Qwen4 NVFP4 scalar scale must be finite and positive: "
                            f"{name}"
                        )
