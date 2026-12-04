"""Online checkpoint updates for NewLoader's stable parameter/storage owners.

The service must pause every rank before updating and resume only after all
updates succeed. The shared lock also excludes in-flight model forwards.
Incoming names and tensors use global HF checkpoint layout; leaf loaders own
TP slicing and fusion. Each RPC validates/stages before changing local live
tensors. The RPC has no distributed commit or rollback across ranks.
"""

import re
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import replace

import torch

from rtp_llm.models_py.borrowed_parameters import borrowed_parameter_names
from rtp_llm.models_py.layers.embedding import ParallelLMHead
from rtp_llm.models_py.module_base import (
    CheckpointModelMixin,
    OnlineUpdateLeafMixin,
    OnlineUpdateMixin,
    RtpModule,
)
from rtp_llm.models_py.runtime_weight_update import (
    RuntimeWeightTransaction,
    TensorUpdate,
    _signature,
)


_PP_GLOBAL_WEIGHT_ALIASES = {
    "embedding": "embed_tokens.weight",
    "lm_head": "lm_head.weight",
    "final_layernorm.gamma": "norm.weight",
    "final_layernorm.beta": "norm.bias",
}


def _checkpoint_wire_name(name):
    # Public RL clients use HF/verl names or Megatron's decoder spellings.
    # Normalize only the wire vocabulary; TP and fusion remain leaf-owned.
    prefix = ""
    value = name.removeprefix("decoder.").removeprefix("model.")
    match = re.match(r"layers\.([0-9]+)\.(.+)$", value)
    if match:
        prefix, value = f"layers.{match[1]}.", match[2]
    aliases = {
        "embedding.word_embeddings.weight": "embed_tokens.weight",
        "mbedding.word_embeddings.weight": "embed_tokens.weight",
        "self_attention.linear_proj.weight": "self_attn.o_proj.weight",
        "self_attention.linear_proj.bias": "self_attn.o_proj.bias",
        "self_attention.linear_qkv.weight": "self_attn.qkv_proj.weight",
        "self_attention.linear_qkv.bias": "self_attn.qkv_proj.bias",
        "mlp.linear_fc1.layer_norm_weight": "post_attention_layernorm.weight",
    }
    if name.startswith("decoder.") or value in aliases:
        return "model." + prefix + (aliases[value] if value in aliases else value)
    return name


def _supports_custom_weight_updates(module) -> bool:
    return (
        issubclass(type(module), RtpModule)
        and type(module).prepare_weight_updates is not RtpModule.prepare_weight_updates
    )


class NewLoaderWeightManager:
    def __init__(self, model, loader, *, adapters=None, admin_lock=None, resident_weights_enabled=False):
        self._resident_weights_enabled = resident_weights_enabled
        self._full_model_contract = issubclass(type(model), CheckpointModelMixin) and bool(
            model.supports_checkpoint_weight_updates
        )
        self._independent_owners = {
            module
            for module in model.modules()
            if _supports_custom_weight_updates(module)
            and module.supports_independent_weight_updates
        }
        # Update capability belongs to the requested parameter owner, not the
        # model-wide quantization setting. FP4 models still own ordinary
        # embedding/norm/head (and bias) parameters supported by the old RPC.
        self._model = model
        self._loader = loader
        self._adapters = adapters
        self._lock = admin_lock if admin_lock is not None else threading.RLock()
        model._weight_update_lock = self._lock
        self.version = 0
        independent_parameters = {
            id(tensor)
            for module in self._independent_owners
            for tensor in module.parameters(recurse=False)
        }
        self._parameter_contract = {
            name: (tensor, _signature(tensor))
            for name, tensor in model.named_parameters(remove_duplicate=False)
            if self._full_model_contract or id(tensor) in independent_parameters
        }
        self._runtime_contract = {
            name: (tensor, _signature(tensor))
            for name, tensor in model.runtime_weight_view().items()
        }

    def _ensure_writable(self):
        if self._resident_weights_enabled:
            raise RuntimeError(
                "weight updates are not supported while the resident weights mode is enabled"
            )

    def _validate_contract(self):
        current = dict(self._model.named_parameters(remove_duplicate=False))
        if (
            self._full_model_contract
            and current.keys() != self._parameter_contract.keys()
        ):
            raise RuntimeError(
                "NewLoader parameter registrations changed after loading"
            )
        for name, (original, signature) in self._parameter_contract.items():
            if (
                name not in current
                or current[name] is not original
                or _signature(current[name]) != signature
            ):
                raise RuntimeError(f"NewLoader parameter/storage changed for {name!r}")
        exported = self._model.runtime_weight_view()
        if exported.keys() != self._runtime_contract.keys():
            raise RuntimeError(
                "Exported runtime weight registrations changed after loading"
            )
        for name, (tensor, signature) in self._runtime_contract.items():
            if (
                _signature(tensor) != signature
                or _signature(exported[name]) != signature
            ):
                raise RuntimeError(f"Exported runtime storage changed for {name!r}")

    @contextmanager
    def _exclusive_update(self):
        # The RPC holds the engine lifecycle mutex. Waiting here for a forward
        # in a collective would also prevent SetRestart from releasing peers.
        if not self._lock.acquire(blocking=False):
            raise BlockingIOError(
                "A model forward or update is active; retry after all ranks are idle"
            )
        try:
            yield
        finally:
            self._lock.release()

    @torch.inference_mode()
    def update_tensors(self, weights: dict[str, torch.Tensor], *, _wire_layout=False) -> None:
        self._ensure_writable()
        if not issubclass(type(weights), dict) or not weights:
            raise ValueError("Online updates require a non-empty tensor mapping")
        with self._exclusive_update():
            guard = (
                self._adapters.base_update_guard()
                if self._adapters is not None
                else nullcontext()
            )
            with guard:
                transaction = self._stage_update_transaction(
                    weights, _wire_layout=_wire_layout
                )
                if transaction is None:
                    return
                transaction.install()
                transaction.commit()
                self.version += 1

    def _stage_update_transaction(
        self, weights: dict[str, torch.Tensor], *, _wire_layout=False
    ):
        self._validate_contract()
        devices = {
            tensor.device
            for tensor, _ in self._parameter_contract.values()
            if tensor.is_cuda
        }
        for device in devices:
            torch.cuda.synchronize(device)
        groups = {}
        vocab_paths = (
            self._model.runtime_parameter_paths
            if issubclass(type(self._model), CheckpointModelMixin)
            else {}
        )
        embedding_path = (
            vocab_paths["embedding"]
            if "embedding" in vocab_paths
            else "embed_tokens.weight"
        )
        head_path = (
            vocab_paths["lm_head"] if "lm_head" in vocab_paths else "lm_head.weight"
        )
        modules = dict(self._model.named_modules())
        embedding_key = embedding_path.rpartition(".")[0]
        head_key = head_path.rpartition(".")[0]
        embedding = modules[embedding_key] if embedding_key in modules else None
        output_head = modules[head_key] if head_key in modules else None
        is_lm_head = issubclass(type(output_head), ParallelLMHead)
        # The checkpoint may have supplied a distinct explicit head even
        # when the config permits tying. PP stages need the config fallback
        # because they may not own the head at all.
        tie_word_embeddings = issubclass(
            type(self._model), CheckpointModelMixin
        ) and bool(
            self._model.tie_word_embeddings
        )
        tied_output = (
            (is_lm_head and output_head._tied_checkpoint_loaded)
            or tie_word_embeddings
        ) and not (is_lm_head and output_head._explicit_checkpoint_loaded)
        for name, canonical, tensor in self._local_checkpoint_tensors(weights):
            mapped = self._loader._mapped_checkpoint_name(self._model, canonical)
            if canonical in vocab_paths.values():
                mapped = canonical
            elif canonical in self._runtime_contract:
                # Old RPC clients may pass a published global view name.
                # Resolve it by the tensor already exported by this model;
                # do not introduce a parallel name→parameter registry.
                _, signature = self._runtime_contract[canonical]
                paths = [
                    p
                    for p, (_, v) in self._parameter_contract.items()
                    if v == signature
                ]
                if len(paths) != 1:
                    raise ValueError(
                        f"Published global {canonical!r} has no unique parameter owner"
                    )
                mapped = paths[0]
            if mapped == head_path and tied_output:
                raise ValueError(
                    "Tied LM head is a non-owning alias; update the embedding instead"
                )
            if (
                mapped == embedding_path
                and embedding is None
                and is_lm_head
                and output_head._explicit_checkpoint_loaded
            ):
                # An explicit head supersedes the tied checkpoint on this
                # PP stage. An embedding update only belongs to the first.
                continue
            target, _ = self._model.resolve_checkpoint_load_plan(
                mapped, tuple(tensor.shape)
            )
            if target is not None and issubclass(
                type(target.module), OnlineUpdateLeafMixin
            ):
                target = target.module.online_checkpoint_target(target)
            if target is None or not _supports_custom_weight_updates(target.module):
                # A custom parent loader (for example MLA attention) may
                # own dispatch for its children. Exact canonical paths to
                # explicitly independent leaves still have their own
                # conversion contract. Do not guess aliases or descend
                # into an arbitrary projection behind that custom loader.
                path, separator, parameter_name = mapped.rpartition(".")
                try:
                    owner = self._model.get_submodule(path) if separator else None
                except AttributeError:
                    owner = None
                if owner in self._independent_owners:
                    target = self._model._direct_checkpoint_target(
                        owner, parameter_name
                    )
            if target is None or not _supports_custom_weight_updates(target.module):
                raise NotImplementedError(
                    f"No online checkpoint update contract for {name!r}"
                )
            # The serving RPC never silently casts an ordinary parameter.
            # A fused shard (q_proj.weight, etc.) still targets the same
            # parameter dtype. Quantization units own their source dtypes.
            param_key = target.name.rsplit(".", 1)[-1]
            param = (
                target.module._parameters[param_key]
                if param_key in target.module._parameters
                else None
            )
            quant_config = target.module.quant_config
            quant = quant_config.quant_type if quant_config is not None else "none"
            expected_dtype = param.dtype if param is not None else None
            if (
                mapped == embedding_path
                and tied_output
                and target.module is output_head
            ):
                # On the last PP stage the head is a mirror, often FP32.
                # Validate the source embedding contract just like stage 0.
                expected_dtype = self._loader.load_config.compute_dtype
                rows = output_head._tied_checkpoint_source_rows
                if rows is not None and tensor.shape != (
                    rows, output_head.hidden_size
                ):
                    raise ValueError(
                        "Tied embedding checkpoint shape does not match the model"
                    )
            if (
                expected_dtype is not None
                and quant == "none"
                and tensor.dtype != expected_dtype
            ):
                raise TypeError(
                    f"Update for {name!r} requires {expected_dtype}, got {tensor.dtype}"
                )
            group = groups.setdefault(target.module, {})
            if target.name in group:
                raise ValueError(f"Duplicate mapped checkpoint tensor {mapped!r}")
            group[target.name] = tensor.detach().to(device="cpu", copy=True)
            if (
                mapped == embedding_path
                and tied_output
                and output_head is not None
            ):
                groups.setdefault(output_head, {})["weight"] = group[
                    target.name
                ]

        if not groups:
            return None  # PP client broadcasts global requests to every rank.
        module_names = {module: name for name, module in modules.items()}
        # Validate ownership and quantized-target capability for the entire
        # request before even running private conversion of another leaf.
        for module, incoming in groups.items():
            module_name = module_names[module]
            if (
                not self._full_model_contract
                and module not in self._independent_owners
            ):
                raise NotImplementedError(
                    f"{module_name} has no independent online update contract; "
                    "only parameter owners with an explicit conversion contract are enabled"
                )
            borrowed = borrowed_parameter_names(module)
            if borrowed:
                raise PermissionError(
                    f"{module_name} has non-owning parameters {sorted(borrowed)}; "
                    "update their owner instead"
                )
            if (
                issubclass(type(module), RtpModule)
                and module.quant_method is not None
                and module.quant_config is not None
                and module.quant_config.quant_type != "none"
            ):
                from rtp_llm.models_py.quantized_weight_update import (
                    validate_quantized_weight_update,
                )

                validate_quantized_weight_update(module, incoming)
        updates = []
        for module, incoming in groups.items():
            module_name = module_names[module]
            if (
                module is output_head
                and tied_output
                and set(incoming) == {"weight"}
            ):
                source = module._prepare_checkpoint_weight(
                    incoming["weight"], None, tied=True
                ).to(dtype=module.weight.dtype)
                leaf_updates = [TensorUpdate("weight", module.weight, source)]
            else:
                # Some rank-local leaves consume a layout prepared by their
                # parent (e.g. GDN). Reuse that conversion before staging.
                parent_path = module_name.rpartition(".")[0]
                parent = self._model.get_submodule(parent_path)
                leaf_updates = None
                if _wire_layout and issubclass(type(module), OnlineUpdateLeafMixin):
                    leaf_updates = module.prepare_wire_weight_updates(incoming)
                if leaf_updates is None and issubclass(
                    type(parent), OnlineUpdateLeafMixin
                ):
                    leaf_updates = parent.prepare_child_weight_updates(module, incoming)
                if leaf_updates is None:
                    leaf_updates = module.prepare_weight_updates(incoming)
            if not leaf_updates:
                raise RuntimeError(
                    "Checkpoint conversion produced no runtime updates"
                )
            allowed_buffers = (
                module._checkpoint_update_buffers
                if issubclass(type(module), RtpModule)
                else ()
            )
            for update in leaf_updates:
                if update.name in module._parameters:
                    target_tensor = module._parameters[update.name]
                elif (
                    update.name in allowed_buffers
                    and update.name in module._buffers
                ):
                    target_tensor = module._buffers[update.name]
                else:
                    raise KeyError(update.name)
                if target_tensor is None:
                    raise ValueError(
                        f"Runtime update target {module_name}.{update.name} is uninitialized"
                    )
                try:
                    requires_restart = target_tensor._rtp_requires_restart_for_update
                except AttributeError:
                    requires_restart = False
                if requires_restart:
                    raise PermissionError(
                        f"Parameter {module_name}.{update.name} requires restart to update"
                    )
                source = update.source
                if module is output_head and update.name == "weight":
                    if issubclass(type(self._model), CheckpointModelMixin):
                        if self._model.normalize_lm_head_weight:
                            source = torch.nn.functional.normalize(source, dim=1)
                        source = source * self._model.logit_scale
                name = (
                    f"{module_name}.{update.name}" if module_name else update.name
                )
                updates.append(
                    replace(
                        update,
                        name=name,
                        target=target_tensor,
                        source=source,
                    )
                )
        return RuntimeWeightTransaction(updates)

    def _local_checkpoint_tensors(self, weights):
        is_checkpoint_model = issubclass(type(self._model), CheckpointModelMixin)
        is_online_model = issubclass(type(self._model), OnlineUpdateMixin)
        for name, tensor in weights.items():
            if (
                type(name) is not str
                or not name
                or not issubclass(type(tensor), torch.Tensor)
            ):
                raise TypeError("Online updates require named checkpoint tensors")
            canonical = _checkpoint_wire_name(name)
            if (
                is_checkpoint_model
                and self._model._pipeline_partitioned
                and self._model.supports_pp_global_weight_aliases
            ):
                # Resolve published names before stage filtering: the
                # stage that does not export a view cannot reverse-map it.
                if canonical in _PP_GLOBAL_WEIGHT_ALIASES:
                    canonical = _PP_GLOBAL_WEIGHT_ALIASES[canonical]
            if is_online_model:
                canonical = self._model.online_checkpoint_name(canonical)
            if not self._local_request(canonical):
                continue
            if is_online_model:
                for logical, part in self._model.expand_checkpoint_tensor(
                    canonical, tensor
                ):
                    yield name, logical, part
            else:
                yield name, canonical, tensor

    def _local_request(self, name):
        is_online_model = issubclass(type(self._model), OnlineUpdateMixin)
        if is_online_model and self._model.is_nonlocal_online_weight(name):
            return False
        scoped = name.removeprefix("model.language_model.")
        layer = re.match(r"^(?:model\.)?layers\.(\d+)\.", scoped)
        if layer and int(layer[1]) >= self._loader.model_config.num_layers:
            raise ValueError(f"Checkpoint layer out of range: {name}")
        if (
            is_online_model
            and type(self._model).online_weight_name_filter
            is not OnlineUpdateMixin.online_weight_name_filter
        ):
            owns = self._model.online_weight_name_filter()
        elif issubclass(type(self._model), RtpModule):
            owns = self._model.checkpoint_weight_name_filter()
        else:
            owns = None
        if owns is None:
            return True
        # Classify globals by the same model mapping that resolves the update;
        # an unknown LM-head suffix must not become a successful no-op.
        if layer or self._loader._mapped_checkpoint_name(self._model, name) in (
            "embed_tokens.weight",
            "norm.weight",
            "norm.bias",
            "lm_head.weight",
        ):
            return owns(name)
        return True

    def update(self, req: dict[str, str]) -> None:
        self._ensure_writable()
        for field in ("name", "method", "desc"):
            if field not in req or type(req[field]) is not str or not req[field]:
                raise ValueError(f"Missing or invalid online update field {field!r}")
        # Import transport dependencies only for RPC callers. Conversion tests
        # and local update_tensors do not require CUDA IPC runtime libraries.
        if req["method"] == "shm":
            from rtp_llm.model_loader.tipc import (
                SharedMemIpcMeta,
                SharedMemoryIPCHelper,
            )

            tensor = SharedMemoryIPCHelper().build_from_meta(
                SharedMemIpcMeta.decode(req["desc"])
            )
        elif req["method"] == "cuda_ipc":
            from rtp_llm.model_loader.tipc import CudaIpcHelper

            tensor = CudaIpcHelper().build_from_meta(bytes.fromhex(req["desc"]))
        else:
            raise ValueError(f"Unsupported online update transport {req['method']!r}")
        name = _checkpoint_wire_name(req["name"])
        # The existing RPC's full fused/linear matrices are in GEMM [in,out]
        # order (including square O projections); shape heuristics silently
        # transpose the wrong values. Local update_tensors uses HF [out,in].
        canonical = (
            self._model.online_checkpoint_name(name)
            if issubclass(type(self._model), OnlineUpdateMixin)
            else name
        )
        mapped = self._loader._mapped_checkpoint_name(self._model, canonical)
        if tensor.ndim == 2 and mapped.endswith(
            (
                ".self_attn.qkv_proj.weight",
                ".self_attn.o_proj.weight",
                ".mlp.gate_proj.weight",
                ".mlp.up_proj.weight",
                ".mlp.down_proj.weight",
            )
        ):
            tensor = tensor.t()
        self.update_tensors({name: tensor}, _wire_layout=True)
