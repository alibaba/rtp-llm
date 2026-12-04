"""Classification/reranking heads on a V4-family target (never on drafts)."""

from rtp_llm.models_py.downstream_heads import ReplicatedHandlerHeads
from rtp_llm.models_py.module_base import RtpModelMixin


_HANDLER_NAME_MAP = {
    "embed.weight": "embed_tokens.weight",
    "head.weight": "lm_head.weight",
}


class _HandlerNames:
    @staticmethod
    def map_name(name):
        return _HANDLER_NAME_MAP[name] if name in _HANDLER_NAME_MAP else name


class V4TargetHandlerOwner(RtpModelMixin):
    supports_custom_weight_mappings = True
    supports_handler_projection_layers = True

    def __init__(self, model_config, load_config):
        super().__init__(model_config, load_config)
        mappings = load_config.custom_weight_mappings
        self._handler_sources = frozenset(item[1] for item in mappings)
        self.handler_heads = (
            ReplicatedHandlerHeads(
                mappings, _HandlerNames, self._v4_args.dim, load_config.compute_dtype,
                projection_layers=load_config.custom_projection_layers,
                protected_roots={
                    "embed_tokens", "lm_head", "norm", "layers", "handler_heads",
                    "v4", "engram", "hc_head_fn", "hc_head_scale", "hc_head_base",
                },
            )
            if mappings else None
        )

    def checkpoint_weight_name_filter(self):
        accepts = super().checkpoint_weight_name_filter()
        return lambda name: name in self._handler_sources or (
            (name != "head.weight" or self.v4.head is not None) and accepts(name)
        )

    def allow_checkpoint_read_spec(self, name):
        # Handler weights are replicated even when the language owner shards
        # the very same checkpoint matrix across TP ranks.
        return name not in self._handler_sources and super().allow_checkpoint_read_spec(name)

    def load_weights(self, weights):
        if self.handler_heads is None:
            return super().load_weights(weights)
        items = weights.items() if issubclass(type(weights), dict) else weights

        def captured():
            for name, value in items:
                if name in self._handler_sources:
                    value = self.handler_heads.capture(_HandlerNames.map_name(name), value)
                    if name != "embed.weight" and not (name == "head.weight" and self.v4.head is not None):
                        continue
                yield name, value

        super().load_weights(captured())

    def validate_weights_loaded(self, loaded_tensor_ids=None):
        if self.handler_heads is not None:
            self.handler_heads.validate()
        super().validate_weights_loaded(loaded_tensor_ids)

    def runtime_weight_view(self):
        result = super().runtime_weight_view()
        if self.handler_heads is not None:
            result.update(self.handler_heads.exports())
        return result

    def resident_constructor_state(self):
        result = dict(super().resident_constructor_state())
        if self.handler_heads is not None:
            result["handler_shapes"] = self.handler_heads.resident_shapes()
        return result

    def prepare_resident_checkpoint_restore(self, state, values):
        super().prepare_resident_checkpoint_restore(state, values)
        if self.handler_heads is not None:
            self.handler_heads.bind_resident_parameters_from_record(state["handler_shapes"], values)
