"""V4.1 target ownership on the unmodified main target forward/cache runtime."""

import logging

import torch

from rtp_llm.models_py.model_desc.deepseek_v41_model import (
    DeepSeekV41Model,
    _V41ImageEmbedding,
)
from rtp_llm.models_py.module_base import RtpModule
from rtp_llm.models_py.new_models.deepseek_v4.handler_owner import V4TargetHandlerOwner
from rtp_llm.models_py.new_models.deepseek_v41.owner import OwnedV41Mixin


class _OwnedImageEmbedding(_V41ImageEmbedding):
    def __init__(self, base, owner):
        torch.nn.Module.__init__(self)
        self.base = base
        # A runtime callback is not a child module: registering the model here
        # would make model -> embed -> owner a cyclic parameter graph.
        object.__setattr__(self, "owner", owner)


class DeepSeekV41ForCausalLM(V4TargetHandlerOwner, OwnedV41Mixin, DeepSeekV41Model, RtpModule):
    @staticmethod
    def _default_engram_runtime():
        from rtp_llm.models_py.modules.dsv41.engram_distributed import process_runtime

        return process_runtime

    def _load_owned_extra_weights(self):
        import os

        from rtp_llm.models_py.modules.dsv41.engram import Engram, EngramLayout
        from rtp_llm.models_py.modules.dsv41.engram_distributed import (
            EngramModelAttachment,
            EngramRuntime,
        )
        from rtp_llm.models_py.new_models.deepseek_v41.engram import OwnedEngram

        if not issubclass(type(self.v4.embed), _OwnedImageEmbedding):
            self.v4.embed = _OwnedImageEmbedding(self.v4.embed, self)
        config = self._v4_args.v41_config
        if "checkpoint_path" not in config:
            config = {**config, "checkpoint_path": self._owned_checkpoint_path}
            self._v4_args.v41_config = config
        layout = EngramLayout(config)
        if not layout.layer_ids:
            return
        if self._owned_source_method is None:
            raise RuntimeError(
                "NewLoader must publish its selected method before V4.1 Engram loading"
            )
        try:
            runtime = self._engram_runtime
        except AttributeError:
            runtime = EngramRuntime()
            self._engram_runtime = runtime
        try:
            resident_bank = self._resident_bank
        except AttributeError:
            resident_bank = None
        resident_weights = (
            resident_bank.global_weights if resident_bank is not None else None
        )
        device = self.v4.embed.weight.device
        scale_group = None
        if device.type == "cuda":
            from rtp_llm.models_py.modules.dsv41._engram_scale_shards import (
                select_scale_group,
            )

            scale_group = select_scale_group(
                device,
                signature={
                    "checkpoint": self._owned_checkpoint_path,
                    "layers": [
                        i for i in layout.layer_ids if i < len(self.v4.layers)
                    ],
                },
                enabled=(
                    os.getenv("DSV41_ENGRAM_SHARD_SCALES", "1") == "1"
                    and os.getenv("DSV41_ENGRAM_DEVICE_SCALES", "1") == "1"
                    and os.getenv("DSV41_ENGRAM_DIRECT_FP8", "1") == "1"
                    and layout.head_dim == 256
                    and layout.n_hash_cols == 24
                ),
            )

        def build_layer(
            layer_config,
            layer_id,
            checkpoint_path,
            target_device,
            *,
            external_storage=None,
            scale_group=None,
        ):
            if external_storage is not None:
                return Engram.from_checkpoint(
                    layer_config,
                    layer_id,
                    checkpoint_path,
                    target_device,
                    external_storage=external_storage,
                    scale_group=scale_group,
                )
            return OwnedEngram.from_checkpoint(
                layer_config,
                layer_id,
                checkpoint_path,
                target_device,
                load_method=self._owned_source_method,
                resident_weights=resident_weights,
                scale_group=scale_group,
            )

        attachment = EngramModelAttachment.bind(
            self,
            runtime,
            layer_factory=build_layer,
            scale_group=scale_group,
        )
        if attachment.phase == "EMPTY":
            return
        if attachment.layer_indices:
            logging.getLogger(__name__).info(
                "DeepSeek V4.1 Engram initialized on layers %s",
                [layer_id for layer_id, _ in attachment.layer_indices],
            )
