"""Direct Qwen4 target integration with native execution views.

The public parameter tree owns checkpoint loading. The existing main model is
a borrowed execution view, not another state_dict or legacy ModelWeights map.
"""
from dataclasses import replace
from rtp_llm.models_py.module_base import RtpModule
from rtp_llm.models_py.new_models.qwen4_exp.attention_weights import _PlainOutputProjection
from rtp_llm.models_py.new_models.qwen4_exp.target_weights import Qwen4TargetWeights


class Qwen4ForCausalLM(Qwen4TargetWeights):
    def __init__(self, model_config, load_config, *, checkpoint_plan=None):
        # The frontend must use main's resolved/frozen Qwen4 deployment config.
        # Raw JSON is only accepted by the checkpoint-only CPU owner.
        if type(model_config) is dict or load_config.parallelism_config is None:
            raise ValueError("Qwen4 runtime requires its resolved model and parallelism configs")
        from rtp_llm.config.qwen4_exp_config import freeze_runtime_config, resolve_qwen4_parallelism, validate_qwen4_runtime
        parallelism = resolve_qwen4_parallelism(model_config,load_config.parallelism_config)
        load_config = replace(load_config,parallelism_config=parallelism,
            ffn_tp_size=parallelism.get_ffn_tp_size(),ffn_tp_rank=parallelism.get_ffn_tp_rank())
        validate_qwen4_runtime(model_config,parallelism)
        freeze_runtime_config(model_config,parallelism)
        super().__init__(model_config,load_config,checkpoint_plan=checkpoint_plan)
        self.config = model_config
        self.load_config = load_config
        object.__setattr__(self,"_runtime",None)

    def process_weights_after_loading(self):
        if self._runtime is not None:
            return
        # Finalize checkpoint consumers before constructing the borrowed runtime.
        # Hooks are idempotent when the loader subsequently visits each child.
        for module in reversed(tuple(self.modules())):
            if module is not self and issubclass(type(module), RtpModule):
                module.process_weights_after_loading()
        from rtp_llm.models_py.new_models.qwen4_exp.runtime_bindings import bind_target
        runtime = bind_target(self,self.config,self.load_config)
        # Scaled/packed vocab, tied mirrors, and prepared decoder copies do
        # not have a complete online refresh contract.
        direct = set()
        if self._untied_vocab:
            for leaf in (self.embed_tokens, self.lm_head):
                if leaf is not None and not leaf.fp8_storage and leaf.storage_scale is None:
                    leaf.supports_independent_weight_updates = True
                    direct.add(id(leaf.weight))
        # Only publish an ordinary o_proj if the actual execution backend
        # kept the original NK tensor (same storage, offset, size and stride).
        for layer, bound in zip(self._iter_layers(), runtime.layers):
            modules = layer._modules
            attention = modules["self_attn"] if "self_attn" in modules else None
            if attention is None:
                continue
            leaf = attention.o_proj
            if not issubclass(type(leaf), _PlainOutputProjection):
                continue
            weight = bound.self_attn.o_proj.weight
            if weight is not None and weight.is_set_to(leaf.weight):
                leaf.supports_independent_weight_updates = True
                direct.add(id(leaf.weight))
        for parameter in self.parameters():
            if id(parameter) not in direct:
                parameter._rtp_requires_restart_for_update = True
        object.__setattr__(self,"_runtime",runtime)

    def online_checkpoint_name(self, name):
        # RL clients use model.layers.* even for nested language checkpoints.
        # Translate public decoder/vocab names only; loading still requires
        # the actual checkpoint prefix and ownership.
        if name.startswith(("model.layers.", "model.embed_tokens.")):
            return self.checkpoint_plan.prefix + name.removeprefix("model.")
        return name

    def __getattr__(self,name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            state = self.__dict__
            runtime = state["_runtime"] if "_runtime" in state else None
            if runtime is None:
                raise
            try:
                return type(runtime).__getattribute__(runtime, name)
            except AttributeError:
                try:
                    fallback = type(runtime).__getattribute__(runtime, "__getattr__")
                except AttributeError:
                    raise AttributeError(
                        f"'{type(runtime).__name__}' object has no attribute '{name}'"
                    ) from None
                return fallback(name)

    def forward(self,*args,**kwargs):
        if self._runtime is None:
            raise RuntimeError("Qwen4 target weights/runtime are not finalized")
        return self._runtime(*args,**kwargs)

    @property
    def kv_cache(self):
        state = self.__dict__
        runtime = state["_runtime"] if "_runtime" in state else None
        return None if runtime is None else runtime.kv_cache

    @kv_cache.setter
    def kv_cache(self, cache):
        state = self.__dict__
        runtime = state["_runtime"] if "_runtime" in state else None
        if runtime is None:
            raise RuntimeError("Finalize Qwen4 runtime before installing its KV cache")
        runtime.kv_cache = cache

    def runtime_weight_view(self):
        weights = self.handler_heads.exports()
        if self.embed_tokens is not None:
            weights["embedding"] = self.embed_tokens.weight
            if self.embed_tokens.storage_scale is not None:
                weights["embedding.qwen4_fp8_storage_scale"] = (
                    self.embed_tokens.storage_scale
                )
        if self.lm_head is not None:
            weights["lm_head"] = self.lm_head.weight
            if self.lm_head.storage_scale is not None:
                weights["lm_head.weight_only_quant_scale"] = (
                    self.lm_head.storage_scale
                )
        return weights

    def close(self):
        state = self.__dict__
        runtime = state["_runtime"] if "_runtime" in state else None
        if runtime is not None:
            runtime.close()
        else:
            super().close()
