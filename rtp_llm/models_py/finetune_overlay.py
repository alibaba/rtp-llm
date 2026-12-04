"""Legacy ptuning_path checkpoint overlays, not a prefix-tuning runtime.

OldLoader's database gives tensors in ptuning_path/pytorch_model.bin priority
over identically named base tensors. Reuse checkpoint names and ReadSpecs so
this behavior does not require an intermediate runtime-weight namespace.
"""

from collections.abc import Generator
import os
import re

import torch

from rtp_llm.models_py.read_spec import ReadSpec
from rtp_llm.models_py.weight_mapper import (
    StackedExpertSliceExpander,
    _can_map_cpu_archive,
    _unwrap_pytorch_state_dict,
)

_PREFIX_ENCODER = re.compile(r"(?:^|\.)prefix_encoder(?:\.|$)")


class _OverlayBaseExpander(StackedExpertSliceExpander):
    """Wrap a slice expander to skip keys shadowed by a finetune overlay."""

    def __init__(self, expander, shadowed_names):
        self._expander = expander
        self._shadowed_names = shadowed_names

    @property
    def num_experts(self):
        return self._expander.num_experts

    @property
    def ep_size(self):
        return self._expander.ep_size

    @property
    def start_expert(self):
        return self._expander.start_expert

    def handles_safetensor(self, name):
        # Native FST expands stacked experts before the ordinary
        # ReadSpec callback. Shadowed sources must take the skip path.
        return name not in self._shadowed_names and self._expander.handles_safetensor(
            name
        )

    def expand_safetensor(self, name, shape):
        return self._expander.expand_safetensor(name, shape)

    def stacked_read_specs(self, name, shape):
        return self._expander.stacked_read_specs(name, shape)

    def _placement(self, name):
        return self._expander._placement(name)


class FinetuneCheckpointOverlay:
    def __init__(self, path: str):
        self.path = path
        self._identity = self._file_identity(path)
        metadata = _unwrap_pytorch_state_dict(
            torch.load(path, map_location="meta", weights_only=True)
        )
        self.names = frozenset(
            name
            for name, value in metadata.items()
            if type(name) is str and issubclass(type(value), torch.Tensor)
        )
        if any(_PREFIX_ENCODER.search(name) for name in self.names):
            raise ValueError(
                "prefix_encoder checkpoint tensors have no executable prefix-tuning "
                "runtime; ptuning_path supports ordinary finetune weight overlays only"
            )

    @staticmethod
    def _file_identity(path):
        stat = os.stat(path)
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    @classmethod
    def discover(cls, directory, base_files, cached=None):
        # Match the legacy database: no path, a missing directory, or a directory
        # containing only safetensors does not add a finetune checkpoint.
        if not directory:
            return None
        path = os.path.join(directory, "pytorch_model.bin")
        if not os.path.isfile(path):
            return None
        if os.path.realpath(path) in {os.path.realpath(p) for p in base_files}:
            return None
        # EPLB asks for the overlay once per staged layer. Cache only names,
        # never CPU payloads, and rediscover a replaced or updated archive.
        if (
            cached is not None
            and cached.path == path
            and cached._identity == cls._file_identity(path)
        ):
            return cached
        return cls(path)

    def base_filter(self, name_filter):
        return lambda name: name not in self.names and (
            name_filter is None or name_filter(name)
        )

    def base_read_spec_resolver(self, resolver):
        def resolve(name, shape):
            # Native FST resolves metadata before yielding to name_filter.
            # Do not construct a destination plan using a shadowed base shape.
            return (
                ReadSpec.skip(name, shape)
                if name in self.names
                else resolver(name, shape)
            )

        return resolve

    def base_slice_expander(self, expander):
        if expander is None:
            return None
        return _OverlayBaseExpander(expander, self.names)

    def weights(self, name_filter=None, read_spec_resolver=None, slice_expander=None):
        selected = (
            self.names if name_filter is None else {name for name in self.names if name_filter(name)}
        )
        if not selected:
            return
        # When available, private mmap avoids eagerly copying all expert
        # payloads. Legacy pre-ZIP archives still use weights-only eager load.
        payload = torch.load(
            self.path, map_location="cpu", weights_only=True, mmap=_can_map_cpu_archive(self.path)
        )
        state = _unwrap_pytorch_state_dict(payload)
        for name in state:
            if name not in selected:
                continue
            tensor = state[name]
            if slice_expander is not None and slice_expander.handles_safetensor(name):
                for expanded_name, index in slice_expander.expand_safetensor(
                    name, tuple(tensor.shape)
                ):
                    yield expanded_name, tensor[index]
                continue
            if read_spec_resolver is not None:
                spec = read_spec_resolver(name, tuple(tensor.shape))
                if not spec.load:
                    continue
                if spec.is_local_shard:
                    yield spec.output_name, spec.materialize(tensor)
                    continue
            yield name, tensor

    def prepend(
        self,
        base_weights,
        name_filter=None,
        read_spec_resolver=None,
        slice_expander=None,
    ):
        try:
            yield from self.weights(name_filter, read_spec_resolver, slice_expander)
            yield from base_weights
        finally:
            if issubclass(type(base_weights), Generator):
                base_weights.close()
