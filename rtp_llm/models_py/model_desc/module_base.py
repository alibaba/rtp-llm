import logging
from typing import Any, Optional

import torch
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.block_map import select_block_map_for_layer
from rtp_llm.models_py.modules import AttnImplFactory
from rtp_llm.ops import DeviceResourceConfig
from rtp_llm.ops.compute_ops import (
    KVCache,
    LayerKVCache,
    PyAttentionInputs,
    PyModelInitResources,
    PyModelInputs,
    PyModelOutputs,
)
from rtp_llm.utils.model_weight import W
from torch import Tensor, nn


class GptModelBase(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        parallelism_config,
        weight: ModelWeights,
        max_generate_batch_size: int,
        fmha_config=None,  # Optional FMHAConfig
        py_hw_kernel_config=None,  # Optional HWKernelConfig
        device_resource_config: Optional[
            DeviceResourceConfig
        ] = None,  # Optional DeviceResourceConfig
    ) -> None:
        super().__init__()
        self.config = config
        self.parallelism_config = parallelism_config
        self.weight = weight
        self.fmha_config = fmha_config
        self.py_hw_kernel_config = py_hw_kernel_config
        self.micro_batch_size: int = (
            1
            if device_resource_config
            and device_resource_config.enable_layer_micro_batch == 0
            else 2
        )
        self.layer_num: int = config.num_layers
        self.vocab_size: int = config.vocab_size
        self._mtp_aux_capture_layer_ids = tuple(
            getattr(config, "capture_aux_hidden_layer_ids", None) or ()
        )
        self._mtp_aux_capture_layer_id_set = set(self._mtp_aux_capture_layer_ids)
        self._mtp_target_hidden_states: Optional[Tensor] = None
        self._mtp_target_graph_buffer: Optional[Tensor] = None
        self._mtp_target_prompt_buffer: Optional[Tensor] = None
        self._mtp_aux_capture_buffer: Optional[Tensor] = None

        self.kv_cache: Optional[KVCache] = None
        self.pinned_mla_groups = {}
        self._pinned_mla_cache_key = None
        self.layered_prefill_cache = None
        self._layered_prefill_cache_key = None
        self.device_type: DeviceType = get_device_type()

        ## (batch_size -> fmha_params)
        self.params_dict: dict[int, Any] = {}

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        self.kv_cache = init_resource.kv_cache
        if self.kv_cache is not None and getattr(
            self.kv_cache, "dsa_mla_resident_tokens", 0
        ):
            if self.micro_batch_size != 1:
                raise ValueError(
                    "Pinned MLA working sets require enable_layer_micro_batch=0"
                )
            from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.pinned_mla_cache import (
                build_working_sets,
            )

            # PyWrappedModel initializes again before CUDA Graph capture.
            # Pybind may return a new wrapper for the same tensor storage.
            cache_key = (
                self.kv_cache.get_layer_cache(0).kv_cache_base.data_ptr(),
                self.kv_cache.block_generations.data_ptr(),
                self.kv_cache.dsa_mla_resident_tokens,
                self.kv_cache.dsa_mla_hbm_blocks,
                self.kv_cache.mla_hbm_cache_by_layer[0].data_ptr(),
            )
            if cache_key != self._pinned_mla_cache_key:
                self.pinned_mla_groups = {}
                self.pinned_mla_groups = build_working_sets(self.kv_cache, self.config)
                self._pinned_mla_cache_key = cache_key
        else:
            self.pinned_mla_groups = {}
            self._pinned_mla_cache_key = None
        staging_tokens = getattr(self.kv_cache, "dsa_prefill_staging_tokens", 0)
        if staging_tokens:
            if self.micro_batch_size != 1:
                raise ValueError("Layered prefill requires enable_layer_micro_batch=0")
            from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.layered_prefill_cache import (
                ContiguousPrefillCache,
            )
            from rtp_llm.utils.dsa_indexing import build_dsa_indexer_kv_slot_mapping

            backing = [
                self.kv_cache.get_layer_cache(i).kv_cache_base
                for i in range(self.layer_num)
            ]
            key = (staging_tokens, *(tensor.data_ptr() for tensor in backing))
            if key != self._layered_prefill_cache_key:
                mapping = build_dsa_indexer_kv_slot_mapping(self.config, self.layer_num)
                hbm_layers = self.kv_cache.dsa_prefill_hbm_layers
                self.layered_prefill_cache = ContiguousPrefillCache(
                    backing,
                    mapping,
                    staging_tokens,
                    hbm_layers,
                    self.kv_cache.dsa_prefill_staging_layers,
                )
                self._layered_prefill_cache_key = key
        else:
            self.layered_prefill_cache = None
            self._layered_prefill_cache_key = None
        if self.kv_cache is not None:
            num_layers = len(self.kv_cache.kv_cache_base_by_layer)
            layer0_shape = (
                self.kv_cache.kv_cache_base_by_layer[0].shape
                if num_layers > 0
                and self.kv_cache.kv_cache_base_by_layer[0] is not None
                else None
            )
            num_scale_layers = len(self.kv_cache.kv_scale_base_by_layer)
            logging.info(
                f"GptModelBase initialized with "
                f"num_kv_layers={num_layers}, "
                f"layer0_kv_cache_shape={layer0_shape}, "
                f"num_scale_layers={num_scale_layers}, "
            )
        return True

    ## for cuda graph attn kernel params' fill
    def fill_params(
        self,
        sequence_lengths: Tensor,
        input_lengths: Tensor,
        kv_cache_block_id_host: Tensor,
        replay_batch_size: int,
        capture_batch_size: int,
        seq_size_per_block: int,
    ):
        assert capture_batch_size in self.params_dict
        params_ptr = self.params_dict[capture_batch_size]
        assert params_ptr is not None
        params_ptr.fillParams(
            sequence_lengths,
            input_lengths,
            kv_cache_block_id_host,
            replay_batch_size,
            seq_size_per_block,
        )

    def prepare_fmha_impl(
        self, inputs: PyModelInputs, is_cuda_graph: bool = False
    ) -> Any:
        fmha_impl = AttnImplFactory.get_fmha_impl(
            self.config,
            self.parallelism_config,
            self.weight,
            inputs.attention_inputs,
            self.fmha_config,
            is_cuda_graph,
        )
        return fmha_impl

    def begin_aux_hidden_capture(
        self, hidden_states: Tensor, is_target_verify: bool
    ) -> None:
        """Reserve separate prompt/verify storage for decoder output features."""
        self._mtp_target_hidden_states = None
        self._mtp_aux_capture_buffer = None
        self._mtp_aux_capture_rows = int(hidden_states.shape[0])
        self._mtp_aux_capture_index = 0
        if not self._mtp_aux_capture_layer_ids:
            return

        width = len(self._mtp_aux_capture_layer_ids) * int(hidden_states.shape[-1])
        buffer = (
            self._mtp_target_graph_buffer
            if is_target_verify
            else self._mtp_target_prompt_buffer
        )
        # Prompt growth must not invalidate the addresses held by verify graphs.
        if (
            buffer is None
            or int(buffer.shape[0]) < self._mtp_aux_capture_rows
            or int(buffer.shape[1]) != width
            or buffer.dtype != hidden_states.dtype
            or buffer.device != hidden_states.device
        ):
            buffer = torch.empty(
                (self._mtp_aux_capture_rows, width),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            if is_target_verify:
                self._mtp_target_graph_buffer = buffer
            else:
                self._mtp_target_prompt_buffer = buffer
        self._mtp_aux_capture_buffer = buffer[: self._mtp_aux_capture_rows]

    def capture_aux_hidden(
        self, layer_id: int, hidden_states: Tensor, residual: Optional[Tensor] = None
    ) -> None:
        """Materialize a layer OUTPUT before later layers reuse its storage."""
        if layer_id not in self._mtp_aux_capture_layer_id_set:
            return
        buffer = self._mtp_aux_capture_buffer
        if buffer is None:
            raise RuntimeError(
                "auxiliary hidden capture was not initialized for this forward"
            )
        hidden_width = int(hidden_states.shape[-1])
        start = self._mtp_aux_capture_index * hidden_width
        target = buffer[:, start : start + hidden_width]
        if residual is None:
            target.copy_(hidden_states)
        else:
            torch.add(hidden_states, residual, out=target)
        self._mtp_aux_capture_index += 1

    def finish_aux_hidden_capture(self) -> None:
        if not self._mtp_aux_capture_layer_ids:
            return
        expected = len(self._mtp_aux_capture_layer_ids)
        if self._mtp_aux_capture_index != expected:
            raise RuntimeError(
                "auxiliary hidden capture missed configured layers: "
                f"captured={self._mtp_aux_capture_index}, expected={expected}"
            )
        if self._mtp_aux_capture_buffer is None:
            raise RuntimeError("auxiliary hidden capture buffer is unavailable")
        self._mtp_target_hidden_states = self._mtp_aux_capture_buffer

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[Tensor]:
        hidden = self._mtp_target_hidden_states
        if hidden is None:
            return None
        if num_tokens < 0:
            return hidden
        if num_tokens > hidden.shape[0]:
            raise RuntimeError(
                f"requested {num_tokens} MTP target rows from "
                f"{hidden.shape[0]} captured rows"
            )
        return hidden[:num_tokens]

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        raise NotImplementedError("forward method must be implemented in subclass")

    def prepare_decoder_layer(
        self,
        attention_inputs: PyAttentionInputs,
        layer_idx: int,
        layer_group_ids: Optional[list[int]] = None,
    ) -> Optional[LayerKVCache]:
        if self.layered_prefill_cache is not None:
            self.layered_prefill_cache.before_layer(layer_idx)
        select_block_map_for_layer(attention_inputs, layer_idx, layer_group_ids)
        return self.kv_cache.get_layer_cache(layer_idx) if self.kv_cache else None
