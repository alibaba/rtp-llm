"""Service boundary for loading directly into the Python model's parameters."""

import logging
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable

import torch

from rtp_llm.models.downstream_modules.custom_module import CustomModule
from rtp_llm.models_py.borrowed_parameters import aliases_from_runtime_exports
from rtp_llm.models_py.model_loader import (
    NewLoaderConfig,
    NewLoaderLoadMethod,
    NewModelLoader,
)
from rtp_llm.models_py.module_base import OnlineUpdateMixin
from rtp_llm.models_py.quant_methods import QuantizationConfig
from rtp_llm.models_py.registry import get_model_class, is_model_registered


@runtime_checkable
class _RuntimeLoanOwner(Protocol):
    def capture_runtime_loan(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class _FinalizableInputVocab(Protocol):
    def finalize_runtime_input_vocab(self, config: Any, tokenizer: Any) -> None: ...


@dataclass
class RuntimeWeightView:
    """Non-owning tensor references used by main's engine and custom handlers.

    The engine's MTP constructor uses len(weights) for layer cardinality even
    when a direct Python module owns the layer. An interior PP stage need not
    export any global tensors. Nothing here maps checkpoint names to tensors.
    """

    weights: list
    global_weights: dict
    dtype: torch.dtype
    device: str

    def get_global_weight(self, name):
        return self.global_weights[name]

    def get_global_weight_or_none(self, name):
        return self.global_weights[name] if name in self.global_weights else None


def _runtime_view(module, config, device):
    exports = module.runtime_weight_view()
    if type(exports) is not dict or not all(
        type(k) is str and k and issubclass(type(t), torch.Tensor)
        for k, t in exports.items()
    ):
        raise TypeError("runtime_weight_view must return named tensor references")
    return RuntimeWeightView(
        [{} for _ in range(config.num_layers)], exports, config.compute_dtype, device
    )


def _resolve_owner_loans(service, config, device, publish_runtime):
    aliases = {}
    prepared_loan = None
    admin_lock = None
    if service._weight_alias_names:
        owner_cls = get_model_class(config.model_type)
        source = service._weight_alias_owner
        if source is None or source.py_model is None or source.weight is None:
            raise RuntimeError("draft parameter loans require an already loaded target")
        # Target and draft wrappers share the same Parameter storage; share
        # the target's update lock so online updates remain mutually exclusive.
        if publish_runtime:
            admin_lock = (
                source.py_model._weight_update_lock
                if issubclass(type(source.py_model), OnlineUpdateMixin)
                else None
            )
            if admin_lock is None:
                raise RuntimeError("draft parameter loans require the target's update lock")
        exports = {
            name: source.weight.get_global_weight(name)
            for name in service._weight_alias_names
        }
        try:
            capture_runtime_loan = owner_cls.capture_runtime_loan
        except AttributeError:
            capture_runtime_loan = None
        if callable(capture_runtime_loan):
            prepared_loan = capture_runtime_loan(
                source.py_model, source.model_config, config, exports, device
            )
        if prepared_loan is None:
            aliases = aliases_from_runtime_exports(
                source.py_model, exports, owner_cls.runtime_parameter_paths
            )
    return aliases, prepared_loan, admin_lock


def load_owned_model(service, *, publish_runtime=True):
    """Build locally first; never expose a half-loaded module to serving."""
    config = service.model_config
    if not is_model_registered(config.model_type):
        raise ValueError(
            f"Cannot serve model_type={config.model_type!r}: no direct checkpoint "
            "owner is registered. Architecture detection alone does not provide "
            "a loader. Check rtp_llm.models_py.registry.list_models()."
        )
    device = service._get_device_str()
    if (
        not publish_runtime
        and torch.device(device).type == "cuda"
        and not torch.cuda.is_available()
    ):
        device = "cpu"
    admin_lock = None
    source_quant = config.quant_config
    quant_type = "none"
    if source_quant is not None:
        # Shared main quant config parser distinguishes prequantized vs online
        # representations for the same get_method() value.
        from rtp_llm.models_py.quant_methods.moe_quant_key import (
            moe_checkpoint_method_key,
        )

        quant_type = moe_checkpoint_method_key(source_quant)
    method = (
        service.load_method.value
        if issubclass(type(service.load_method), Enum)
        else service.load_method
    )
    load_config = NewLoaderConfig.from_runtime(
        service.parallelism_config,
        device=device,

        compute_dtype=config.compute_dtype,
        load_method=method,
        quant_config=QuantizationConfig(
            quant_type,
            source_config=source_quant,
            hw_kernel_config=service.hw_kernel_config,
        ),
        moe_config=service.moe_config,
        fmha_config=service.fmha_config,
        py_hw_kernel_config=service.hw_kernel_config,
        max_generate_batch_size=service.max_generate_batch_size,
        force_cpu_load_weights=service.force_cpu_load_weights,
        reserve_runtime_mem_mb=service.reserve_runtime_mem_mb,
        moe_pure_tp_preshard=service.moe_pure_tp_preshard,
        custom_weight_mappings=(
            service.custom_module.checkpoint_weight_mappings()
            if service.custom_module is not None
            else ()
        ),
        custom_projection_layers=(
            service.custom_module.handler.checkpoint_projection_layers()
            if issubclass(type(service.custom_module), CustomModule)
            and service.custom_module.handler is not None
            else ()
        ),
    )
    loader = NewModelLoader(
        config, load_config, model_path=config.ckpt_path
    )
    logging.info(
        "Using NewModelLoader for model_type=%s requested=%s", config.model_type, method
    )
    adapters = config.lora_infos or {}
    merged_adapter = (
        next(iter(adapters.items()))
        if len(adapters) == 1 and service.merge_lora
        else None
    )
    if adapters and merged_adapter is None:
        logging.warning(
            "Starting with unmodified base weights: %d configured LoRA adapter(s), "
            "merge_lora=%s. Per-request LoRA selection is not supported by the "
            "native engine; requests naming an adapter will be rejected.",
            len(adapters),
            service.merge_lora,
        )
    def prepare_loans():
        nonlocal admin_lock
        aliases, prepared, admin_lock = _resolve_owner_loans(service, config, device, publish_runtime)
        return aliases, prepared

    def load(**resident_options):
        # The resident manager and load route were agreed by this loader's
        # group, even for owners whose checkpoint reads are isolated.
        if "resident" in resident_options and resident_options["resident"] is not None:
            resident_options["coordinated_resident_load"] = True
        return loader.load(
            startup_lora=merged_adapter,
            prepare_loans=prepare_loans,
            **resident_options,
        )

    residency = service.resident_weights_config
    module = (
        service._load_with_residency(device, load, group=loader.checkpoint_group())
        if residency and residency.enable
        else load()
    )
    actual = loader.loaded_method
    requested = load_config.load_method
    if actual is None or (
        requested != NewLoaderLoadMethod.AUTO and actual != requested
    ):
        raise RuntimeError(
            f"Direct checkpoint backend mismatch: requested={requested}, loaded={actual}"
        )
    if not publish_runtime:
        # Offline conversion needs the loaded, postprocessed parameter owner,
        # not serving state, a second loader, or a second checkpoint read.
        service.checkpoint_owner = module
        service.model_weights_loader = loader
        service.device = device
        return
    try:
        finalize_input_vocab = module.finalize_runtime_input_vocab
    except AttributeError:
        finalize_input_vocab = None
    if callable(finalize_input_vocab):
        finalize_input_vocab(config, service.tokenizer)
    view = _runtime_view(module, config, device)
    module.weight = view
    try:
        init_cp_collectives = module.initialize_prefill_cp_collectives
    except AttributeError:
        init_cp_collectives = None
    if callable(init_cp_collectives):
        init_cp_collectives(torch.device(device))
    if service.custom_module is not None:
        service.custom_module.init(view)
    from rtp_llm.models_py.lora_checkpoint import RankLocalCheckpointAdapters
    from rtp_llm.models_py.new_weight_manager import NewLoaderWeightManager

    # Live base updates and adapter restore/merge coordinate on the same lock.
    # Construct both before publishing anything that RPC workers can observe.
    if admin_lock is None:
        admin_lock = threading.RLock()
    rank_local_lora = RankLocalCheckpointAdapters(
        module,
        loader,
        startup_adapters=(merged_adapter[0],) if merged_adapter else (),
        admin_lock=admin_lock,
        resident_weights_enabled=bool(residency and residency.enable),
    )
    weight_manager = NewLoaderWeightManager(
        module, loader, adapters=rank_local_lora, admin_lock=admin_lock,
        resident_weights_enabled=bool(residency and residency.enable),
    )
    service.device = device
    service.weight = view
    service.py_model = module
    service.checkpoint_owner = module
    service.model_weights_loader = loader
    service.py_eplb = None
    service.weight_manager = weight_manager
    service.rank_local_lora = rank_local_lora
    logging.info(
        "NewModelLoader: model loaded successfully: model_type=%s selected=%s",
        config.model_type,
        actual.value,
    )
