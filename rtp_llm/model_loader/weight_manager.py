from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch

from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.model_weight_info import ModelWeights

# Assuming these imports are from your project and accessible
from rtp_llm.model_loader.weight_module import WeightModule

from .tipc import CudaIpcHelper, SharedMemIpcMeta, SharedMemoryIPCHelper

# Dictionary for renaming specific layer weight names from an external format
# (e.g., 'verl') to the internal 'rtp-llm' format.
RENAME_DICTIONARY = {
    # verl
    "embed_tokens.weight": "embedding",
    "norm.weight": "final_layernorm.gamma",
    "norm.bias": "final_layernorm.beta",
    "lm_head.weight": "lm_head",
    "input_layernorm.weight": "pre_layernorm_weights.gamma",
    "post_attention_layernorm.weight": "post_layernorm_weights.gamma",
    "self_attn.qkv_proj.weight": "self_attention_weights.query_weight.kernel",
    "self_attn.qkv_proj.bias": "self_attention_weights.query_weight.bias",
    "self_attn.o_proj.weight": "self_attention_weights.attention_output_weight.kernel",
    "mlp.gate_proj.weight": "ffn_weights.intermediate_weight.kernel",
    "mlp.up_proj.weight": "ffn_weights.intermediate_weight3.kernel",
    "mlp.down_proj.weight": "ffn_weights.intermediate_weight2.kernel",
    # roll - megatron
    "mbedding.word_embeddings.weight": "embedding",
    "self_attention.linear_proj.weight": "self_attention_weights.attention_output_weight.kernel",
    "self_attention.linear_proj.bias": "self_attention_weights.attention_output_weight.bias",
    "self_attention.linear_qkv.weight": "self_attention_weights.query_weight.kernel",
    "self_attention.linear_qkv.bias": "self_attention_weights.query_weight.bias",
    "mlp.linear_fc1.layer_norm_weight": "post_layernorm_weights.gamma",
    # ???
    "mlp.linear_fc1.weight": "",
}


def rename_function(layer_name: str) -> str:
    """
    Transforms a layer weight name from an external format (e.g., 'verl')
    into the format required by 'rtp-llm'.
    The input format is expected to be like 'model.layers.1.self_attn_qkv_proj.bias'.
    Args:
        layer_name: The layer weight name string from an external source.
    Returns:
        The transformed layer weight name in 'rtp-llm's internal format.
        For example, 'model.layers.1.self_attn_qkv_proj.bias' might become
        'self_attention_weights.query_weight.bias' if it matches a pattern
        and is in the RENAME_DICTIONARY.
    Error Handling:
        This function does not explicitly raise errors but performs string manipulations
        and dictionary lookups. If an unexpected `layer_name` format is provided,
        it might return a string that is not correctly transformed or recognized
        by downstream components.
    """
    # Remove the "model." prefix
    if layer_name.startswith("model."):
        name: str = layer_name[len("model.") :]
    elif layer_name.startswith("decoder."):
        name: str = layer_name[len("decoder.") :]
    else:
        name: str = layer_name
    if "layers" in layer_name:
        # Remove "layers." prefix
        name = name[len("layers.") :]
        # Remove the layer number and the dot following it (e.g., "1." from "1.self_attn...")
        # This assumes the format "layers.<number>.<rest_of_name>"
        first_dot_after_layers = name.find(".")
        if first_dot_after_layers != -1:
            name = name[first_dot_after_layers + 1 :]
        if name in RENAME_DICTIONARY:
            return RENAME_DICTIONARY[name]
        return name
    else:
        if name in RENAME_DICTIONARY:
            return RENAME_DICTIONARY[name]
        return name


class WeightManager:
    """
    Manages model weight updates, including renaming weights from an external
    source and handling inter-process communication (IPC) for tensor transfer.
    It ensures that incoming tensors are correctly processed and sharded/replicated
    as per the rtp-llm model's internal structure (e.g., for Tensor Parallelism (TP)
    or Pipeline Parallelism (PP)).
    """

    _resident_weights_enabled: bool = False

    def __init__(
        self,
        device,
        weight: ModelWeights,
        model_weights_loader: ModelLoader,
        non_owned_global_weights: Sequence[str] = (),
        rl_vmm_weight_manager=None,
        resident_weights_enabled: bool = False,
        rl_mode: bool = False,
        rl_run_id: str = "",
        rl_manifest_dir: str = "",
    ) -> None:
        """
        Initializes the WeightManager with a model's weights, device information, and weight loader.
        """
        self._s_helper = SharedMemoryIPCHelper()

        # Use the explicit device/weights/loader passed in by the caller (e.g. BaseModel),
        # instead of relying on any global "engine" object.
        if isinstance(device, torch.device):
            self._device = device
        else:
            self._device = torch.device(device)

        self._weights: ModelWeights = weight
        self._weights_loader: ModelLoader = model_weights_loader
        self._weight_module = self._weights_loader._model_weights_info
        self._non_owned_global_weights = frozenset(non_owned_global_weights)
        self._rl_vmm_weight_manager = rl_vmm_weight_manager
        self._rl_vmm_startup_inventory = None
        self._rl_vmm_last_remap = None
        self._resident_weights_enabled = resident_weights_enabled
        self._working_stream: torch.cuda.Stream = torch.cuda.Stream(
            device=self._device,
        )
        # TODO: Consider the actual need for this lock. If updates are always
        # serialized via the server's request handling, a per-update lock might
        # be redundant or require finer-grained locking within _weights.update_...
        self._lock = threading.Lock()
        self._rl_mode = bool(rl_mode)
        self._rl_run_id = str(rl_run_id or "")
        self._rl_manifest_dir = str(rl_manifest_dir or "")
        self._rl_update = None
        self._rl_source_shapes = None
        self._rl_source_dtypes = None
        if self._rl_mode:
            self._validate_rl_model_contract()
            self._rl_required_names = self._weights_loader.get_rl_hf_source_names()
            self._write_rl_manifest_if_configured()

    def _validate_rl_model_contract(self) -> None:
        config = self._weights_loader.model_config
        if config.enable_fp32_lm_head:
            raise ValueError(
                "RL mode requires a BF16 LM head (enable_fp32_lm_head=False)"
            )
        if config.quant_algo.isQuant() or getattr(config, "online_mxfp8", False):
            raise ValueError(
                "RL in-place BF16 update rejects quantized / FP8 / MXFP8 / NVFP4 runtime weights"
            )
        validate_model_refit = getattr(
            self._weights_loader, "validate_rl_bf16_refit", None
        )
        if callable(validate_model_refit):
            validate_model_refit()
        if (
            self._non_owned_global_weights
            or self._weights_loader.get_load_config().compute_dtype != torch.bfloat16
        ):
            raise ValueError("RL updates require owned BF16 weights")
        lm_head = self._weights.get_global_weight_or_none("lm_head")
        if lm_head is not None and lm_head.dtype != torch.bfloat16:
            raise ValueError(f"RL mode requires live BF16 lm_head, got {lm_head.dtype}")

    def _write_rl_manifest_if_configured(self) -> None:
        directory = self._rl_manifest_dir
        if not directory:
            return
        config = self._weights_loader.model_config
        load = self._weights_loader.get_load_config()
        tp_rank = int(load.tp_rank)
        tp_size = int(load.tp_size)
        dp_rank = int(getattr(load, "dp_rank", 0))
        dp_size = int(getattr(load, "dp_size", 1))
        world_rank = dp_rank * tp_size + tp_rank
        world_size = tp_size * dp_size
        record = {
            "schema": "rtp-required-hf-v2",
            "model_type": config.model_type,
            "pid": os.getpid(),
            "device": str(self._device),
            "gpu_uuid": str(
                getattr(torch.cuda.get_device_properties(self._device), "uuid", "")
            ),
            "world_rank": world_rank,
            "world_size": world_size,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "dp_rank": dp_rank,
            "dp_size": dp_size,
            "ep_rank": int(getattr(load, "ep_rank", 0)),
            "ep_size": int(getattr(load, "ep_size", 1)),
            "pp_size": 1,
            "is_request_entry": tp_rank == 0,
            "num_nodes": int(load.num_nodes),
            "local_world_size": world_size // max(1, int(load.num_nodes)),
            "incarnation_id": self._rl_run_id,
            "ffn_tp_size": int(getattr(load, "ffn_tp_size", tp_size)),
            "names": list(self._rl_required_names),
            "names_sha256": hashlib.sha256(
                "\n".join(self._rl_required_names).encode()
            ).hexdigest(),
        }
        if self._rl_vmm_weight_manager is not None:
            record["rl_vmm"] = {
                "initial_allocations": self._rl_vmm_weight_manager.inventory_summary(),
                "startup_verification": self._rl_vmm_startup_inventory,
                "last_remap_verification": self._rl_vmm_last_remap,
            }
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"rank-{world_rank:05d}.json"
        temporary = output.with_name(output.name + f".writing-{os.getpid()}")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(output)

    def record_rl_vmm_startup(self, inventory: dict) -> None:
        """Store the pre-graph stable-VA inventory in the existing RL weight manifest."""
        if self._rl_vmm_weight_manager is None:
            raise RuntimeError(
                "RL VMM startup verification was reported without a VMM manager"
            )
        self._rl_vmm_startup_inventory = inventory
        self._write_rl_manifest_if_configured()

    def publish_frozen_moe_ipc(self, py_model) -> Optional[str]:
        """Publish this rank's frozen MXFP4 MegaMoE experts for the co-located trainer.

        Writes ``frozen_moe.rank-<world_rank>.json`` into the RL manifest directory
        once the Python model owns its final expert tensors. Models without MXFP4
        MegaMoE layers publish nothing.
        """
        if not self._rl_mode or not self._rl_manifest_dir:
            return None
        from rtp_llm.model_loader.rl_ipc_manifest import (
            build_frozen_moe_record,
            frozen_moe_executors,
            frozen_moe_filename,
            write_private_json,
        )
        from rtp_llm.rl.topology import canonical_uuid

        executors = frozen_moe_executors(py_model)
        if not executors:
            return None
        load = self._weights_loader.get_load_config()
        world_rank = int(getattr(load, "dp_rank", 0)) * int(load.tp_size) + int(
            load.tp_rank
        )
        vmm = self._rl_vmm_weight_manager
        with torch.cuda.device(self._device):
            record = build_frozen_moe_record(
                executors,
                incarnation=self._rl_run_id,
                world_rank=world_rank,
                gpu_uuid=canonical_uuid(
                    torch.cuda.get_device_properties(self._device).uuid
                ),
                checkpoint=self._weights_loader.model_config.ckpt_path,
                owns_sleepable=None if vmm is None else vmm.owns_tensor,
            )
        path = write_private_json(
            Path(self._rl_manifest_dir) / frozen_moe_filename(world_rank), record
        )
        logging.info(
            "Published %d frozen MoE layers for the co-located trainer: %s",
            len(record["layers"]),
            path,
        )
        return str(path)

    def rl_unmap_weights(self) -> int:
        """Release sleepable weight backing while retaining each target virtual address."""
        if self._rl_vmm_weight_manager is None:
            raise RuntimeError("RL VMM weight sleep was not enabled for this model")
        if self._rl_update is not None:
            raise RuntimeError(
                "cannot sleep RL weights during an active refit transaction"
            )
        with self._lock:
            released_bytes = self._rl_vmm_weight_manager.unmap_sleepable()
            logging.info("RL VMM weights unmapped: released_bytes=%d", released_bytes)
            self._write_rl_manifest_if_configured()
            return released_bytes

    def rl_remap_weights(self) -> None:
        """Restore sleepable weight backing and verify the original live target addresses."""
        if self._rl_vmm_weight_manager is None:
            raise RuntimeError("RL VMM weight wake was not enabled for this model")
        if self._rl_update is not None:
            raise RuntimeError(
                "cannot remap RL weights during an active refit transaction"
            )
        with self._lock:
            self._rl_vmm_weight_manager.remap_sleepable()
            self._rl_vmm_last_remap = (
                self._rl_vmm_weight_manager.verify_remapped_weights(self._weights)
            )
            logging.info(
                "RL VMM weights remapped and live tensor addresses verified: inventory_sha256=%s",
                self._rl_vmm_last_remap["inventory_sha256"],
            )
            self._write_rl_manifest_if_configured()

    def _load_rl_source_manifest(
        self,
    ) -> tuple[dict[str, tuple[int, ...]], dict[str, torch.dtype]]:
        from safetensors import safe_open

        config = self._weights_loader.model_config
        checkpoint = Path(config.ckpt_path)
        required = set(self._weights_loader.get_rl_hf_source_names())
        index_path = checkpoint / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text())["weight_map"]
            missing_sources = required - set(index)
            if missing_sources:
                raise ValueError(
                    f"RL source keys missing from checkpoint index: {sorted(missing_sources)}"
                )
            shard_files = sorted({index[name] for name in required})
        else:
            single_path = checkpoint / "model.safetensors"
            if not single_path.is_file():
                raise FileNotFoundError(
                    f"RL checkpoint lacks both model.safetensors.index.json and model.safetensors: {checkpoint}"
                )
            index = None
            shard_files = ["model.safetensors"]
        dtype_map = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
        }
        shapes: dict[str, tuple[int, ...]] = {}
        dtypes: dict[str, torch.dtype] = {}
        for filename in shard_files:
            with safe_open(
                checkpoint / filename, framework="pt", device="cpu"
            ) as handle:
                for name in handle.keys():
                    if name in required and (
                        index is None or index.get(name) == filename
                    ):
                        sl = handle.get_slice(name)
                        shapes[name] = tuple(sl.get_shape())
                        dt = sl.get_dtype()
                        if dt not in dtype_map:
                            raise ValueError(
                                f"Unsupported RL checkpoint dtype {dt!r} for {name}"
                            )
                        dtypes[name] = dtype_map[dt]
        if set(shapes) != required:
            missing = sorted(required - set(shapes))
            raise ValueError(
                f"checkpoint HF shape manifest is incomplete for required mutable weights: missing={missing[:8]}"
            )
        return shapes, dtypes

    def rl_begin(
        self,
        max_buffer_bytes: int,
        expected_source_names: Sequence[str] | None = None,
    ) -> None:
        """Called only by the native RL control RPC after engine quiescence."""
        from rtp_llm.model_loader.rl_weight_update import RlWeightUpdate

        if self._rl_update is not None:
            raise RuntimeError("another RL weight transaction is active")
        self._validate_rl_model_contract()
        if max_buffer_bytes <= 0:
            raise ValueError("max_buffer_bytes must be positive")
        if self._rl_source_shapes is None or self._rl_source_dtypes is None:
            self._rl_source_shapes, self._rl_source_dtypes = (
                self._load_rl_source_manifest()
            )
        frozen_source_names: frozenset[str] = frozenset()
        frozen_target_keys: set[tuple[int, str]] = set()
        if expected_source_names is not None:
            frozen_source_names, frozen_target_keys = (
                self._weights_loader.resolve_rl_source_omissions(
                    self._rl_source_shapes, expected_source_names
                )
            )
        source_shapes = {
            name: shape
            for name, shape in self._rl_source_shapes.items()
            if name not in frozen_source_names
        }
        source_dtypes = {
            name: dtype
            for name, dtype in self._rl_source_dtypes.items()
            if name not in frozen_source_names
        }
        self._rl_update = RlWeightUpdate(
            self._weights_loader,
            self._weights,
            self._device,
            source_shapes,
            max_buffer_bytes,
            borrow_singleton_sources=os.environ.get(
                "RTP_RL_BORROW_SINGLETON_HF_SOURCES", "1"
            )
            != "0",
            source_dtypes=source_dtypes,
            frozen_source_names=frozen_source_names,
            frozen_target_keys=frozen_target_keys,
        )

    def rl_push(self, name: str, metadata: bytes, timeout: float) -> None:
        from rtp_llm.utils.cuda_ipc import CudaIpcV2

        if self._rl_update is None:
            raise RuntimeError("no active RL weight transaction")
        tensor = CudaIpcV2.import_tensor(metadata)
        self._rl_update.push(name, tensor, timeout=timeout)

    def rl_finish(self, timeout: float) -> dict:
        if self._rl_update is None:
            raise RuntimeError("no active RL weight transaction")
        try:
            return self._rl_update.finish(timeout=timeout)
        finally:
            self._rl_update = None

    def extract_layer_number(self, s: str) -> int | None:
        """
        Extracts the layer number (an integer) from a string that follows
        the pattern 'layers.<number>'.
        Args:
            s: The input string, e.g., 'model.layers.2.mlp.gate_proj.weight'.
        Returns:
            The extracted layer number as an integer if found; otherwise, returns `None`.
        Error Handling:
            Returns `None` if the pattern 'layers.<number>' is not found,
            or if the captured group cannot be converted to an integer.
        """
        match = re.search(r"layers\.(\d+)", s)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                return None
        else:
            return None

    def update(self, req: dict[str, str]) -> None:
        """
        Receives an Inter-Process Communication (IPC) tensor description and
        updates the corresponding model weights.
        For models with Tensor Parallelism (TP) or Pipeline Parallelism (PP),
        this function expects the transmitted tensor to be a complete, unsharded tensor.
        It then handles the internal sharding or replication according to the
        rtp-llm's specific model parallelism configuration.
        Args:
            req: A dictionary containing the IPC request details. Expected keys are:
                 - "desc": A string describing the tensor's IPC metadata
                           (e.g., `CuIpcTensorMeta` or `SharedMemIpcMeta` encoded string).
                 - "name": A string representing the original name of the weight
                           (e.g., 'model.layers.1.self_attn_qkv_proj.bias').
                 - "method": A string indicating the IPC method used ("cuda_ipc" or "shm").
        Returns:
            None. The method updates internal model weights directly.
        Error Handling:
            - `RuntimeError`: If this process holds resident weights
                              (`--resident_weights_mode` dev/prod), checked before the request is parsed.
            - `KeyError`: If "desc", "name", or "method" fields are missing from `req`.
            - `ValueError`: If the "method" is invalid (not "cuda_ipc" or "shm"),
                            or if a layer weight name is invalid and its ID cannot be extracted.
            - `NotImplementedError`: If "cuda_ipc" method is attempted (currently disallowed).
            - `Exception`: If the tensor cannot be built from the IPC metadata (e.g., invalid descriptor).
                          This is a general catch-all for unexpected failures in `_t_helper.build_from_meta`.
        """
        # Capability boundary: resident weights support inference and engine restarts
        # only, not RL or other online base-weight updates. Missing pieces:
        #   - resident tensors are read-only mappings; an update needs new memory and a swap;
        #   - the published record would no longer match its checkpoint identity, and it has
        #     no version or in-progress marker (like EPLB's begin/commit) a restart could trust;
        #   - packed outputs of initialize-time transforms do not follow a raw-tensor update;
        #   - an engine attaching the same slot meanwhile could map a half-updated record.
        # The configuration decides, not whether this process ended up holding resident
        # weights: ranks of one engine can differ there (a target that fell back to a
        # checkpoint load beside a resident draft on the last stage), and accepting on some
        # ranks would leave the stages on different weights.
        if self._resident_weights_enabled:
            raise RuntimeError(
                "weight updates are not supported while the resident weights mode is enabled"
            )
        if "desc" not in req:
            raise KeyError(
                "Update request is missing the 'desc' field. "
                "It must contain IPC tensor metadata."
            )
        if "name" not in req:
            raise KeyError(
                "Update request is missing the 'name' field. "
                "It must specify the weight name to update."
            )
        if "method" not in req:
            raise KeyError(
                "Update request is missing the 'method' field. "
                "It must specify the IPC method (e.g., 'cuda_ipc' or 'shm')."
            )
        internal_name = rename_function(req["name"])
        layer_id = (
            self.extract_layer_number(req["name"]) if "layers" in req["name"] else None
        )
        # Before mapping IPC or allocating a shard: a retired checkpoint name
        # must not be resurrected while a graph uses its quantized compute copy.
        self._weights.assert_weight_update_supported(layer_id, internal_name)
        if layer_id is not None and 0 <= layer_id < len(self._weights.weights):
            destination = self._weights.weights[layer_id].get(internal_name)
            if getattr(destination, "_rtp_requires_restart_for_update", False):
                raise PermissionError(
                    f"shared projection {internal_name!r} requires a service restart to update"
                )
        method: str = req["method"]
        desc: str = req["desc"]
        name: str = req["name"]
        stored_name: str = name

        if method not in {"cuda_ipc", "shm"}:
            raise ValueError(
                f"Invalid IPC method '{method}' provided. Only 'cuda_ipc' and 'shm' are allowed."
            )
        tensor: torch.Tensor | None = None

        if method == "cuda_ipc":
            helper = CudaIpcHelper()
            tensor = helper.build_from_meta(bytes.fromhex(desc))
        else:  # method == "shm"
            sm_meta: SharedMemIpcMeta = SharedMemIpcMeta.decode(desc)
            tensor = self._s_helper.build_from_meta(sm_meta)

        if tensor is None:
            logging.error(
                f"Fail to build tensor from ipc description {desc}, method: {method}"
            )
            # This should ideally not be reached if build_from_meta consistently returns a tensor or raises an error.
            raise Exception(
                f"Failed to build tensor from IPC description '{desc}' using method '{method}'. Tensor is None."
            )

        logging.info(
            f"update weight request: {name}, shape: {tensor.shape}, device: {tensor.device}, dtype: {tensor.dtype}"
        )
        with torch.cuda.stream(self._working_stream):
            config = self._weights_loader.get_load_config()
            if "layers" in name:
                # This is a layer-specific weight
                layer_id: int | None = self.extract_layer_number(name)
                if layer_id is None:
                    raise ValueError(
                        f"Invalid layer weight name format: '{name}'. "
                        "Could not extract layer number. Expected format like 'model.layers.<id>...'"
                    )
                if not 0 <= layer_id < config.num_layers:
                    raise ValueError(
                        f"Layer id {layer_id} from weight '{stored_name}' is out of "
                        f"range for a model with {config.num_layers} layers."
                    )
                if layer_id not in config.layer_range:
                    return
                name: str = rename_function(name)
                fail: bool = True

                for receptor in self._weight_module.layer_weights[layer_id]:
                    if receptor.name == name or (
                        "ffn_weights" in name and receptor.name == "__ffn_weights__"
                    ):
                        assert isinstance(receptor, WeightModule)

                        # split tensor into shards
                        shard = receptor.update(
                            tensor=tensor,
                            device=self._device,
                            load_config=config,
                            module_name=name,
                        )
                        if isinstance(shard, dict):
                            shard = next(iter(shard.values()))

                        # update tensor weight
                        self._weights.update_layer_weight(
                            layer_id=layer_id, name=name, data=shard
                        )
                        fail = False

                if fail:
                    raise KeyError(
                        f"{stored_name} not found. wanted name list is {[w.name for w in self._weight_module.layer_weights[layer_id]]}"
                    )

            else:
                # weight is global weight

                name: str = rename_function(name)
                if name in self._non_owned_global_weights:
                    raise PermissionError(
                        f"global weight {name!r} is a non-owning alias; update its owner instead"
                    )
                if not self._weights_loader.is_global_weight_local(name):
                    return
                fail: bool = True
                for weight in self._weight_module.weights:
                    if weight.name == name:
                        shard: dict = weight.update(
                            tensor,
                            self._device,
                            load_config=self._weights_loader.get_load_config(),
                        )
                        if isinstance(shard, dict):
                            shard = next(iter(shard.values()))
                        self._weights.update_global_weight(name=name, data=shard)
                        fail = False

                if fail:
                    raise KeyError(
                        f"{stored_name} not found. wanted name list is {[w.name for w in self._weight_module.weights]}"
                    )

            self._working_stream.synchronize()
