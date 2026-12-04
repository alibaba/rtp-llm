"""Bias-free HF Llama checkpoint owner, including compatible Mistral HF weights."""

import json
import re
from pathlib import Path

from rtp_llm.models_py.module_base import MetaCheckpointOwnerMixin
from rtp_llm.models_py.new_models.qwen2.language import Qwen2ForCausalLM
from rtp_llm.models_py.new_models.qwen2.llama_smooth_checkpoint import (
    LlamaSmoothCheckpointMapper,
)
from rtp_llm.models_py.new_models.qwen2.trt_checkpoint import Qwen2CheckpointMapper


class LlamaCheckpointMapper(Qwen2CheckpointMapper):
    """Map Yi-style ln1/ln2 layer norm aliases in addition to HF/TRT names."""

    _YI_NORM = re.compile(r"^model\.layers\.(\d+)\.(ln1|ln2)\.weight$")

    def map_name(self, name):
        match = self._YI_NORM.fullmatch(name)
        if match is not None:
            target = (
                "input_layernorm"
                if match[2] == "ln1"
                else "post_attention_layernorm"
            )
            return f"layers.{match[1]}.{target}.weight"
        return super().map_name(name)


def _check_window(hf, max_seq_len):
    window = hf["sliding_window"] if "sliding_window" in hf else None
    if window is None:
        return
    # Llama/Yi exports may preserve a numeric training setting even when
    # explicitly configured as full attention. Never override a layer's
    # declared local-attention type, or Mistral's native window semantics.
    model_type = hf["model_type"] if "model_type" in hf else "llama"
    use_sliding_window = (
        hf["use_sliding_window"] if "use_sliding_window" in hf else None
    )
    layer_types = hf["layer_types"] if "layer_types" in hf else None
    if (
        model_type in ("llama", "yi")
        and use_sliding_window is False
        and all(t == "full_attention" for t in (layer_types or ()))
    ):
        return
    if not 0 < max_seq_len <= window:
        raise ValueError("The llama route requires max_seq_len <= sliding_window")


class LlamaForCausalLM(MetaCheckpointOwnerMixin, Qwen2ForCausalLM):
    # The HF Q/K rotary channel ordering, gated MLP and TP slicing are the
    # same as Qwen2. Do not create (or falsely require) a packed QKV bias.
    QKV_BIAS = False
    WEIGHTS_MAPPER = LlamaCheckpointMapper()

    def checkpoint_weight_name_filter(self):
        inherited = super().checkpoint_weight_name_filter()
        if not issubclass(type(self.WEIGHTS_MAPPER), LlamaSmoothCheckpointMapper):
            return inherited
        unused = self.WEIGHTS_MAPPER.unused_calibration
        return lambda name: not unused(name) and (inherited is None or inherited(name))

    def load_meta_checkpoint(self, checkpoint):
        from rtp_llm.models_py.new_models.qwen2.llama_meta_checkpoint import (
            load_meta_checkpoint,
        )

        load_meta_checkpoint(self, checkpoint)

    def __init__(self, model_config, load_config):
        if (
            load_config.quant_config is not None
            and load_config.quant_config.quant_type == "smooth_quant"
        ):
            self.WEIGHTS_MAPPER = LlamaSmoothCheckpointMapper()
        if type(model_config) is dict:
            path = model_config["ckpt_path"] if "ckpt_path" in model_config else None
            max_seq_len = (
                model_config["max_seq_len"] if "max_seq_len" in model_config else 0
            )
            hf = model_config
        else:
            path = model_config.ckpt_path
            max_seq_len = model_config.max_seq_len
            hf = {}
        if path:
            root = Path(path)
            if (root / "config.json").is_file():
                with (root / "config.json").open() as stream:
                    hf = json.load(stream)
            elif (
                not (root / "params.json").is_file()
                and load_config.resident_construction is None
            ):
                raise ValueError("Missing Llama config.json or Meta params.json metadata")
        family = str(hf["model_type"] if "model_type" in hf else "llama").lower()
        expected = {
            "llama": {"LlamaForCausalLM", "LLaMAForCausalLM", "YiForCausalLM"},
            "yi": {"YiForCausalLM", "LlamaForCausalLM"},
            "mistral": {"MistralForCausalLM"},
        }
        if family not in expected:
            raise ValueError(f"Unsupported HF decoder for llama checkpoint: {family!r}")
        architectures = (
            hf["architectures"] if "architectures" in hf else expected[family]
        )
        if not expected[family].intersection(architectures):
            raise ValueError(f"Unsupported HF decoder for llama checkpoint: {family!r}")
        attention_bias = hf["attention_bias"] if "attention_bias" in hf else None
        mlp_bias = hf["mlp_bias"] if "mlp_bias" in hf else None
        hidden_act = hf["hidden_act"] if "hidden_act" in hf else "silu"
        if attention_bias or mlp_bias or hidden_act != "silu":
            raise ValueError("The llama checkpoint owner requires bias-free SwiGLU")
        # This is the explicitly requested llama route, not a Mistral runtime
        # registration. Full and sliding causal attention agree only within
        # one window; never silently run full attention past that point.
        _check_window(hf, max_seq_len)
        super().__init__(model_config, load_config)
