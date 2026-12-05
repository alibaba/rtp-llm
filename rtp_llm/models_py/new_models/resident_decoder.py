"""Separate immutable decoder parameters from process-local execution objects.

The cold owner finalizes checkpoint-dependent tensors and adapters before T1.
The ordinary post-load pass builds executors *after* relocation in both workers.
"""

import json

import torch

from rtp_llm.models_py.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    RowParallelLinear,
)
from rtp_llm.models_py.layers.moe_experts import BaseMoEExperts
from rtp_llm.models_py.module_base import (
    ResidentOwnerMixin,
    ResidentProjectionMixin,
    RtpModule,
)


def _physical(value):
    return [list(value.shape), str(value.dtype)]


def _collect_leaf_flags(leaf):
    flags = {}
    if issubclass(type(leaf), LinearBase):
        flags["output_size"] = leaf.output_size
        flags["input_size"] = leaf.input_size
        if issubclass(type(leaf), ColumnParallelLinear):
            flags["output_size_per_partition"] = leaf.output_size_per_partition
        if issubclass(type(leaf), RowParallelLinear):
            flags["input_size_per_partition"] = leaf.input_size_per_partition
    return flags


def _apply_leaf_flag(leaf, key, value, prefix):
    if value is not None and type(value) not in (str, int, bool):
        raise ValueError(f"Invalid resident quantizer field: {prefix}{key}")
    if key == "output_size":
        leaf.output_size = value
    elif key == "output_size_per_partition":
        leaf.output_size_per_partition = value
    elif key == "input_size":
        leaf.input_size = value
    elif key == "input_size_per_partition":
        leaf.input_size_per_partition = value
    else:
        raise ValueError(f"Invalid resident quantizer field: {prefix}{key}")


def _layout(leaf):
    method = leaf.quant_method
    facts = {
        "method": type(method).__name__,
        "params": {
            k: _physical(v) for k, v in leaf._parameters.items() if v is not None
        },
        "buffers": {
            k: _physical(v)
            for k, v in leaf._buffers.items()
            if v is not None and k not in leaf._non_persistent_buffers_set
        },
        "flags": _collect_leaf_flags(leaf),
        "quant_state": method.export_resident_state(leaf),
    }
    if issubclass(type(leaf), BaseMoEExperts):
        leaf.validate_weights_loaded()
        facts["expert"] = [
            leaf.num_local_experts,
            list(leaf.PROJ_NAMES),
            sorted(leaf._required_aux_param_names()),
            leaf._expert_layout_ready,
        ]
    else:
        facts["loaded"] = sorted(leaf._loaded_parameter_names)
    return facts


def _restore_layout(leaf, facts, values, prefix):
    method = leaf.quant_method
    if facts["method"] != type(method).__name__:
        raise ValueError(f"Resident quantizer changed: {prefix}")
    for k, v in facts["flags"].items():
        _apply_leaf_flag(leaf, k, v, prefix)
    renamed_params = method.resident_renamed_parameters or {}
    if renamed_params:
        param_fields = facts["params"]
        for old_name, new_name in renamed_params.items():
            if (
                old_name in leaf._parameters
                and old_name not in param_fields
                and new_name in param_fields
            ):
                if new_name in leaf._parameters:
                    raise ValueError(
                        f"Unexpected resident Parameter: {prefix}{new_name}"
                    )
                try:
                    leaf.register_parameter(new_name, None)
                except KeyError as exc:
                    raise ValueError(
                        f"Unexpected resident Parameter: {prefix}{new_name}"
                    ) from exc
                del leaf._parameters[old_name]
    released_buffers = method.resident_released_buffers
    for kind, declared in (("params", leaf._parameters), ("buffers", leaf._buffers)):
        fields = facts[kind]
        for name, desc in fields.items():
            value = values[prefix + name]
            if desc != _physical(value):
                raise ValueError(f"Invalid resident quantized layout: {prefix}{name}")
            if kind == "buffers":
                # Newly derived scales are registered by the quant method on cold
                # start; reject collisions with methods, Parameters or private state.
                try:
                    leaf.register_buffer(name, value)
                except KeyError as exc:
                    raise ValueError(
                        f"Unexpected resident buffer: {prefix}{name}"
                    ) from exc
            else:
                if name not in declared:
                    raise ValueError(f"Undeclared resident Parameter: {prefix}{name}")
                if declared[name] is None:
                    leaf.register_parameter(
                        name, torch.nn.Parameter(value, requires_grad=False)
                    )
                else:
                    declared[name].data = value
        # A quantizer may release its scratch scales once packed.
        for name in set(declared) - fields.keys():
            if declared[name] is None or (
                kind == "buffers" and name in leaf._non_persistent_buffers_set
            ):
                continue
            if kind == "buffers" and name in released_buffers:
                del leaf._buffers[name]
                leaf._non_persistent_buffers_set.discard(name)
            else:
                raise ValueError(f"Missing resident {kind}: {prefix}{name}")
    if issubclass(type(leaf), BaseMoEExperts):
        count, projections, aux, ready = facts["expert"]
        if (
            count != leaf.num_local_experts
            or tuple(projections) != tuple(leaf.PROJ_NAMES)
            or aux != sorted(leaf._required_aux_param_names())
        ):
            raise ValueError(f"Resident expert placement changed: {prefix}")
        leaf._loaded_keys = {(i, p) for i in range(count) for p in projections}
        leaf._loaded_aux_keys = {(*key, a) for key in leaf._loaded_keys for a in aux}
        leaf._loaded_count = len(leaf._loaded_keys)
        leaf._expert_layout_ready = ready
    else:
        leaf._loaded_parameter_names = set(facts["loaded"])
        leaf._main_weight_loaded = bool(
            leaf._loaded_parameter_names & {"weight", "qweight"}
        )
        leaf._post_load_done = True
    method.restore_resident_state(
        leaf,
        facts["quant_state"] if "quant_state" in facts else {},
        values,
        prefix,
    )


class ResidentDecoderOwner(ResidentOwnerMixin):
    resident_after_post_load = False

    def _finalize_resident_head(self) -> None:
        pass

    def prepare_resident_weights(self):
        # This hook is the owner's head normalization/scaling, not a recursive
        # module walk. Applying it after attach would write into read-only VMM.
        self._finalize_resident_head()
        for leaf in self.modules():
            if issubclass(type(leaf), RtpModule) and leaf._rtp_borrowed_parameter_names:
                continue
            if issubclass(type(leaf), BaseMoEExperts):
                if leaf.fused_moe is not None:
                    raise RuntimeError("Resident expert already has a live executor")
                leaf.process_weights_during_staged_load()
            elif issubclass(type(leaf), LinearBase):
                leaf.process_weights_after_loading()
            if issubclass(type(leaf), ResidentProjectionMixin):
                leaf.prepare_resident_projection()

    def resident_constructor_state(self):
        head = self._modules["lm_head"] if "lm_head" in self._modules else None
        heads = (
            self._modules["handler_heads"] if "handler_heads" in self._modules else None
        )
        layouts, indices, owners = [], {}, {}
        projections = {}
        for name, leaf in self.named_modules():
            if issubclass(type(leaf), ResidentProjectionMixin):
                proj_facts = leaf.resident_projection_facts()
                if proj_facts is not None:
                    projections[name] = proj_facts
            if (
                not issubclass(type(leaf), (LinearBase, BaseMoEExperts))
                or leaf._rtp_borrowed_parameter_names
            ):
                continue
            facts = _layout(leaf)
            # Most layers have exactly the same geometry. Store it once,
            # not hundreds of copies in the store's control-plane message.
            key = json.dumps(facts, sort_keys=True)
            if key not in indices:
                indices[key] = len(layouts)
                layouts.append(facts)
            owners[name] = indices[key]
        return {
            "handlers": {} if heads is None else heads.resident_shapes(),
            "head": (
                None
                if head is None
                else [head._explicit_checkpoint_loaded, head._tied_checkpoint_loaded]
            ),
            "leaves": owners,
            "layouts": layouts,
            "projections": projections,
        }

    def prepare_resident_checkpoint_restore(self, state, values):
        heads = (
            self._modules["handler_heads"] if "handler_heads" in self._modules else None
        )
        if heads is not None:
            heads.bind_resident_parameters_from_record(state["handlers"], values)
        self._lm_head_postprocessed = True
        head = self._modules["lm_head"] if "lm_head" in self._modules else None
        if (head is None) != (state["head"] is None):
            raise ValueError("Resident decoder head ownership changed")
        if head is not None:
            (
                head._explicit_checkpoint_loaded,
                head._tied_checkpoint_loaded,
            ) = state["head"]
        leaves = dict(self.named_modules())
        for name, spec in state["projections"].items():
            leaf = leaves[name] if name in leaves else None
            if not issubclass(type(leaf), ResidentProjectionMixin):
                raise ValueError(f"Invalid resident projection owner: {name}")
            leaf.restore_resident_projection(spec, values, name + ".")
        expected = {
            name
            for name, leaf in leaves.items()
            if issubclass(type(leaf), (LinearBase, BaseMoEExperts))
            and not leaf._rtp_borrowed_parameter_names
        }
        if expected != state["leaves"].keys():
            raise ValueError("Resident decoder parameter owners changed")
        for name, index in state["leaves"].items():
            if type(index) is not int or not 0 <= index < len(state["layouts"]):
                raise ValueError(f"Invalid resident layout index: {name}")
            _restore_layout(leaves[name], state["layouts"][index], values, name + ".")

    def finish_resident_checkpoint_restore(self):
        # Validate actual registrations after bind, before constructing any kernel view.
        for leaf in self.modules():
            if issubclass(type(leaf), ResidentProjectionMixin):
                leaf.finish_resident_projection_restore()
