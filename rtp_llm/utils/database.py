import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Collection, Dict, Generator, List, Optional, Tuple, Union

import torch
from tqdm.auto import tqdm

from rtp_llm.lora.lora_file import LoraCkpt
from rtp_llm.utils import ckpt_file_info
from rtp_llm.utils.ckpt_file_info import CkptFileInfo, CkptMetaCache, FinetuneType

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\.")

# Parsed model.safetensors.index.json cache: every CkptDatabase construction
# reads the index up to three times (load_hf_meta / _parse_weight_style /
# _parse_ft_weight_params); with target + eplb + draft databases on the same
# checkpoint directory that is up to a dozen cold reads per model load.
_INDEX_CACHE = CkptMetaCache()

_HF_INDEX_NAME = "model.safetensors.index.json"


def _parse_index_json(path: str) -> Any:
    with open(path, "r") as reader:
        return json.loads(reader.read())


def _read_hf_index(ckpt_path: str) -> Optional[Dict[str, Any]]:
    """Return the cached parsed index.json of ``ckpt_path`` (None when absent)."""
    index = os.path.join(ckpt_path, _HF_INDEX_NAME)
    if not os.path.exists(index):
        return None
    return _INDEX_CACHE.get_or_load(index, _parse_index_json)


class BaseDatabase:

    def get_pretrain_tensor_names(self) -> List[str]:
        raise NotImplementedError

    def get_lora_tensor_names(self, name: str) -> List[str]:
        raise NotImplementedError

    def load_tensor(
        self, name: str, data_type: Optional[torch.dtype] = torch.float16
    ) -> List[torch.Tensor]:
        raise NotImplementedError

    def has_tensor(self, name: str) -> bool:
        raise NotImplementedError

    def get_tensor_order(self, name: str) -> List[int]:
        raise NotImplementedError

    def get_tensor_type(self, name: str) -> torch.dtype:
        raise NotImplementedError

    def get_max_file_size(self) -> int:
        raise NotImplementedError

    def finish_loading_layer(self) -> None:
        pass

    @property
    def is_safetensor(self) -> bool:
        return False

    @property
    def is_ft_style(self) -> bool:
        return False

    @property
    def ft_weight_params(self) -> Optional[Dict[str, Any]]:
        return None


class CkptDatabase(BaseDatabase):

    pretrain_file_list: List[CkptFileInfo]
    finetune_file_list: List[CkptFileInfo]
    lora_ckpt: LoraCkpt

    finetune_type: FinetuneType

    def __init__(
        self,
        path: Optional[str],
        ptuning_path: Optional[str] = None,
        recycle_handles: bool = False,
        *,
        release_safetensor_handles_per_layer: bool = False,
    ) -> None:

        self._release_safetensor_handles_per_layer = (
            release_safetensor_handles_per_layer
        )
        if path is None:
            return

        self.pretrain_file_list = []
        self.finetune_file_list = []
        self.lora_ckpt = LoraCkpt()
        self._tensor_index: Dict[str, CkptFileInfo] = {}
        self._loaded_layer = -1
        # Safe only because ROCm reads copy out of the mmap; handles reopen lazily.
        self._recycle_handles = recycle_handles and ckpt_file_info.ROCM_COPY_OUT
        self._file_max_layer: Dict[CkptFileInfo, int] = {}

        if os.path.isfile(path):
            raise Exception(f"CkptDatabase needs directory contains checkpoint files")

        self.load_hf_meta(path)
        self._recycle_handles = self._recycle_handles and self.is_safetensor

        self.load_ptuning_meta(ptuning_path)

        self._is_ft_style: bool = self._parse_weight_style(path)

        self._ft_weight_params = (
            self._parse_ft_weight_params(path) if self._is_ft_style else None
        )

        for ckpt_file in self.pretrain_file_list:
            for tname in ckpt_file.metadata.keys():
                self._tensor_index[tname] = ckpt_file
                if self._recycle_handles and (match := _LAYER_RE.search(tname)):
                    self._file_max_layer[ckpt_file] = max(
                        self._file_max_layer.get(ckpt_file, -1), int(match.group(1))
                    )
        for ckpt_file in self.finetune_file_list:
            for tname in ckpt_file.metadata.keys():
                self._tensor_index[tname] = ckpt_file

        # Lazy formatting: the previous f-string built the full tensor-name
        # list (48 shards x ~1k names, multi-MB string) on every construction
        # even when DEBUG was filtered out in production.
        file_hits, file_misses = ckpt_file_info._FILE_META_CACHE.stats()
        index_hits, index_misses = _INDEX_CACHE.stats()
        logging.debug(
            "CkptDatabase tensors=%d files=%d file_meta_cache(hits=%d misses=%d) "
            "index_cache(hits=%d misses=%d)",
            len(self._tensor_index),
            len(self.pretrain_file_list),
            file_hits,
            file_misses,
            index_hits,
            index_misses,
        )

        logging.info(
            f"CkptDatabase recycle_handles={self._recycle_handles} (asked={recycle_handles},"
            f" copy_out={ckpt_file_info.ROCM_COPY_OUT}, shards={len(self._file_max_layer)})"
        )
        if self._recycle_handles and not self._file_max_layer:
            logging.warning("recycle_handles on but no layer-numbered tensors; no-op")

    def _recycle_consumed_shards(self, name: str) -> None:
        """Close shards fully below the previous layer (one-layer in-flight slack)."""
        match = _LAYER_RE.search(name) if self._recycle_handles else None
        if match is None:
            return
        layer = int(match.group(1))
        if layer <= self._loaded_layer:
            return
        self._loaded_layer = layer
        for ckpt, max_layer in self._file_max_layer.items():
            if max_layer < layer - 1:
                ckpt.close_safetensor_handle()

    def finish_loading_layer(self) -> None:
        if self._release_safetensor_handles_per_layer:
            # Release private mmap pages created during CUDA copies. Tensor
            # views that are still in use retain their own storage.
            for ckpt in self.pretrain_file_list + self.finetune_file_list:
                ckpt.close_safetensor_handle()

    @property
    def is_ft_style(self) -> bool:
        return self._is_ft_style

    @property
    def is_safetensor(self) -> bool:
        return all(map(lambda file: file.is_safetensor(), self.pretrain_file_list))

    @property
    def ft_weight_params(self) -> Optional[Dict[str, Any]]:
        return self._ft_weight_params

    def _fastsafetensors_files(
        self, excluded_keys: Optional[Collection[str]] = None
    ) -> List[CkptFileInfo]:
        if not excluded_keys:
            return list(self.pretrain_file_list)
        excluded_key_set = frozenset(excluded_keys)
        return [
            file
            for file in self.pretrain_file_list
            if not set(file.get_tensor_names()).issubset(excluded_key_set)
        ]

    def get_max_file_size(
        self, excluded_keys: Optional[Collection[str]] = None
    ) -> int:
        files = self._fastsafetensors_files(excluded_keys)
        if not files:
            return 0
        return max([file.file_size for file in files])

    def filter_by_tensor_name_regexes(
        self, required_tensor_patterns: List[re.Pattern[str]]
    ):
        """Keep only pretrain checkpoint files containing tensors required by the model.

        Finetune files, such as ptuning weights, are intentionally left untouched
        because they are small and still need to be applied after pretrain loading.
        """
        if len(self.pretrain_file_list) <= 1 or not required_tensor_patterns:
            return

        def is_required_file(ckpt_file: CkptFileInfo) -> bool:
            return any(
                pattern.fullmatch(tensor_name)
                for tensor_name in ckpt_file.get_tensor_names()
                for pattern in required_tensor_patterns
            )

        original_count = len(self.pretrain_file_list)
        filtered_file_list = [
            ckpt for ckpt in self.pretrain_file_list if is_required_file(ckpt)
        ]
        if not filtered_file_list:
            logging.warning(
                "filter_by_tensor_name_regexes found no matching checkpoint files; "
                "keep original pretrain_file_list"
            )
            return

        self.pretrain_file_list = filtered_file_list
        logging.info(
            f"filter_by_tensor_name_regexes: {original_count} -> {len(self.pretrain_file_list)} files"
        )

    def load_hf_meta(self, path: str):
        # avoid consolidated.safetensors in Mistral-Nemo-Instruct-2407
        meta_json = _read_hf_index(path)
        if meta_json is not None:
            files = set(meta_json["weight_map"].values())
            for f in files:
                ckpt = CkptFileInfo(file_name=os.path.join(path, f))
                self.pretrain_file_list.append(ckpt)
            return

        # standard HF
        patterns = ["*.safetensors", "*.bin", "*.pth", "*.pt"]
        glob_files = {}

        for pattern in patterns:
            glob_files[pattern] = [file for file in Path(path).glob(pattern)]

        for _, value in glob_files.items():
            if len(value) != 0:
                exclude_pattern: re.Pattern[str] = re.compile(
                    r".*adapter_model\.bin.*|.*training_args\.bin.*"
                )
                for f in value:
                    if not exclude_pattern.match(f.name):
                        ckpt = CkptFileInfo(file_name=str(f))
                        self.pretrain_file_list.append(ckpt)
                break

    def load_ptuning_meta(self, ptuning_path: Optional[str]):
        if ptuning_path is None or not os.path.exists(ptuning_path):
            return
        for f in Path(ptuning_path).glob("pytorch_model.bin"):
            if not self._contains(f):
                ckpt = CkptFileInfo(
                    file_name=str(f), finetune_type=FinetuneType.ptuning
                )
                self.finetune_file_list.append(ckpt)

    def _contains(self, path: Path):
        for info in self.pretrain_file_list + self.finetune_file_list:
            if Path(info.file_name).resolve() == path.resolve():
                return True
        return False

    def get_pretrain_tensor_names(self) -> List[str]:
        tensor_names = []
        for ckptfile in self.pretrain_file_list:
            tensor_names.extend(ckptfile.get_tensor_names())

        for ckptfile in self.finetune_file_list:
            tensor_names.extend(ckptfile.get_tensor_names())

        return tensor_names

    def load_tensor(
        self, name: str, data_type: Optional[torch.dtype] = torch.float16
    ) -> List[torch.Tensor]:
        ckpt_file = self._tensor_index.get(name)
        if ckpt_file is not None:
            self._recycle_consumed_shards(name)
            return [ckpt_file.load_tensor(name, data_type)]
        return []

    def load_tensor_slice(
        self,
        name: str,
        tensor_slice: Tuple[Union[int, slice], ...],
        data_type: torch.dtype,
    ) -> torch.Tensor:
        ckpt_file = self._tensor_index[name]
        self._recycle_consumed_shards(name)
        return ckpt_file.load_tensor_slice(name, tensor_slice, data_type)

    def get_tensor_shape(self, name: str) -> torch.Size:
        return self._tensor_index[name].get_tensor_shape(name)

    def has_tensor(self, name: str) -> bool:
        return name in self._tensor_index

    def get_tensor_type(self, name: str) -> torch.dtype:
        return self.pretrain_file_list[0].get_tensor_type(name)

    def get_tensor_order(self, name: str) -> List[int]:
        orders = []
        for ckpt_file in self.pretrain_file_list:
            if name in ckpt_file.get_tensor_names():
                orders.append(
                    (ckpt_file.file_name, ckpt_file.get_tensor_read_order(name))
                )

        for ckpt_file in self.finetune_file_list:
            if name in ckpt_file.get_tensor_names():
                orders.append(
                    (ckpt_file.file_name, ckpt_file.get_tensor_read_order(name))
                )

        return orders

    def load_tensors_by_prefix(
        self, prefix_list: List[str], device: str, direct_io: bool
    ) -> dict[str, List[torch.Tensor]]:
        try:
            from fast_safetensors import LoadWithShm

            loader = LoadWithShm(2 * 1024 * 1024 * 1024, device, direct_io)
            load_tensors = lambda ckptfile: loader.load_safetensors_to_device(
                ckptfile.file_name
            )
        except (ModuleNotFoundError, ImportError):
            load_tensors = lambda ckptfile: ckptfile.load_tensors(device, direct_io)

        res = {}
        for ckptfile in self.pretrain_file_list:
            if any(
                tensor.startswith(prefix_list) for tensor in ckptfile.get_tensor_names()
            ):
                tensors = load_tensors(ckptfile)
                for k, v in tensors.items():
                    if not k.startswith(prefix_list):
                        continue
                    if k not in res:
                        res[k] = [v]
                    else:
                        res[k].append(v)
        return res

    def fastsafetensors_weights_iterator(
        self,
        device: str,
        use_tqdm_on_load: bool,
        stacked_key_config: Optional[Dict[str, str]] = None,
        excluded_keys: Optional[Collection[str]] = None,
    ):
        from fastsafetensors import ParallelLoader, SingleGroup

        from rtp_llm.model_loader.per_expert_parallel_loader import (
            PerExpertParallelLoader,
        )

        excluded_key_set = frozenset(excluded_keys) if excluded_keys else frozenset()

        def iterator(device: str, use_tqdm_on_load: bool):
            selected_files = self._fastsafetensors_files(excluded_key_set)
            skipped_files = len(self.pretrain_file_list) - len(selected_files)
            if skipped_files:
                logging.info(
                    f"fastsafetensors: skipped {skipped_files}/{len(self.pretrain_file_list)} "
                    f"checkpoint files containing only excluded tensors"
                )
            hf_weights_files = sorted([file.file_name for file in selected_files])
            if not hf_weights_files:
                return

            if torch.distributed.is_initialized():
                pg = torch.distributed.group.WORLD
            else:
                pg = SingleGroup()

            if device == "cuda":
                device = f"cuda:{pg.rank()}"
                logging.debug(f"origin device is cuda, set to {device}")

            # FASTSAFETENSORS_NOGDS=1 forces the 'nogds' copier (skips the
            # fast_safetensors C++ extension), needed when the patched
            # 0.1.20+ali wheel is installed without the underscore-named
            # native helper (e.g. dev environments where torch ABI does not
            # match the prebuilt fast_safetensors).
            use_nogds = os.environ.get("FASTSAFETENSORS_NOGDS", "0") == "1"
            loader_kwargs: Dict[str, Any] = dict(
                pg=pg,
                hf_weights_files=hf_weights_files,
                use_tqdm_on_load=use_tqdm_on_load,
                device=device,
                set_numa=False,
                bbuf_size_kb=1024 * 1024 * 2,
                use_shm=not use_nogds,
                nogds=use_nogds,
            )
            if stacked_key_config or excluded_key_set:
                loader = PerExpertParallelLoader(
                    stacked_key_config or {},
                    excluded_keys=excluded_key_set,
                    **loader_kwargs,
                )
                try:
                    yield from loader.iterate_weights()
                finally:
                    loader.loader.close()
            else:
                loader = ParallelLoader(**loader_kwargs)
                pg_size = pg.size()
                try:
                    for key, tensor in loader.iterate_weights():
                        if PerExpertParallelLoader._needs_storage_detach(
                            tensor, pg_size
                        ):
                            # Detach tensors backed by a larger safetensors shard
                            # buffer before batch.fb.close() so the shard
                            # allocation is not pinned in HBM.
                            tensor = tensor.clone().detach()
                        yield key, tensor
                finally:
                    loader.loader.close()

        return iterator(device, use_tqdm_on_load)

    def get_lora_tensor_names(self, config_name: str) -> List[str]:
        return self.lora_ckpt.get_lora_tensor_names(config_name)

    def load_lora_tensor(
        self, lora_name: str, tensor_name: str, data_type: torch.dtype
    ) -> List[torch.Tensor]:
        return self.lora_ckpt.load_lora_tensor(lora_name, tensor_name, data_type)

    def load_lora(self, config_name: str, lora_path: str):
        self.lora_ckpt.load_lora(config_name, lora_path)

    def remove_lora(self, name: str):
        return self.lora_ckpt.remove_lora(name)

    def get_lora_config(self, config_name: str):
        return self.lora_ckpt.get_lora_config(config_name)

    def has_lora(self):
        return self.lora_ckpt.has_lora()

    def get_first_lora_name(self):
        return self.lora_ckpt.get_first_lora_name()

    def dump_lora_info(self) -> None:
        self.lora_ckpt.dump_lora_info()

    def _parse_weight_style(self, ckpt_path: str):
        meta_json = _read_hf_index(ckpt_path) if ckpt_path else None
        if meta_json is not None:
            logging.info(f"read weight style from: {os.path.join(ckpt_path, _HF_INDEX_NAME)}")
            return meta_json.get("is_ft_style_weight", False)
        return False

    def _parse_ft_weight_params(self, ckpt_path: str):
        meta_json = _read_hf_index(ckpt_path)
        if meta_json is None:
            return None
        return meta_json.get("__env__params__", None)
