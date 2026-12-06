import inspect
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union

import torch
from rtp_llm.lora.lora_file import LoraCkpt
from rtp_llm.utils import ckpt_file_info
from rtp_llm.utils.ckpt_file_info import CkptFileInfo, CkptMetaCache, FinetuneType
from tqdm.auto import tqdm

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\.")

# Share the parsed model.safetensors.index.json across target, EPLB and
# draft databases that use the same checkpoint directory.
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

    def get_tensor_shape(self, name: str) -> torch.Size:
        raise NotImplementedError

    def load_tensor_slice(
        self,
        name: str,
        tensor_slice: Tuple[Union[int, slice], ...],
        data_type: torch.dtype,
    ) -> torch.Tensor:
        raise NotImplementedError

    def get_tensor_file_path(self, name: str) -> Optional[str]:
        return None

    def note_tensor_slice_read(self, name: str, nbytes: int) -> None:
        del name, nbytes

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
    ) -> None:
        self.path: Optional[str] = path
        self._all_pretrain_file_list: List[CkptFileInfo] = []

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

        hf_index = self.load_hf_meta(path)
        self._all_pretrain_file_list = list(self.pretrain_file_list)
        self._recycle_handles = self._recycle_handles and self.is_safetensor

        self.load_ptuning_meta(ptuning_path)

        self._is_ft_style: bool = False
        self._ft_weight_params = None
        if path and hf_index is not None:
            logging.info(
                "read weight style from: %s", os.path.join(path, _HF_INDEX_NAME)
            )
            self._is_ft_style = hf_index.get("is_ft_style_weight", False)
            if self._is_ft_style:
                self._ft_weight_params = hf_index.get("__env__params__")
        del hf_index

        if logging.getLogger().isEnabledFor(logging.DEBUG):
            logging.debug(
                "CkptDatabase all tensor names = %s",
                self.get_pretrain_tensor_names(),
            )

        self._preshuffled_keys: frozenset = (
            self._parse_preshuffled_keys(path) if self._is_ft_style else frozenset()
        )

        for ckpt_file in self.pretrain_file_list:
            for tname in ckpt_file.get_tensor_names():
                self._tensor_index[tname] = ckpt_file
                if self._recycle_handles and (match := _LAYER_RE.search(tname)):
                    self._file_max_layer[ckpt_file] = max(
                        self._file_max_layer.get(ckpt_file, -1), int(match.group(1))
                    )
        for ckpt_file in self.finetune_file_list:
            for tname in ckpt_file.get_tensor_names():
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

    @property
    def is_ft_style(self) -> bool:
        return self._is_ft_style

    @property
    def preshuffled_keys(self) -> frozenset:
        """Tensor names dumped with the AITER preshuffle layout (ft-style only)."""
        return self._preshuffled_keys

    @property
    def is_safetensor(self) -> bool:
        return all(map(lambda file: file.is_safetensor(), self.pretrain_file_list))

    @property
    def ft_weight_params(self) -> Optional[Dict[str, Any]]:
        return self._ft_weight_params

    def get_max_file_size(self) -> int:
        if not self.pretrain_file_list:
            return 0
        return max([file.file_size for file in self.pretrain_file_list])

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

        if not self._all_pretrain_file_list:
            self._all_pretrain_file_list = list(self.pretrain_file_list)
        self.pretrain_file_list = filtered_file_list
        # Keep _tensor_index complete. pretrain_file_list limits the shards fed
        # to the bulk AutoLoader, while late-bound/misc weights may still use
        # load_tensor() as a targeted fallback from a filtered-out shard.
        logging.info(
            f"filter_by_tensor_name_regexes: {original_count} -> {len(self.pretrain_file_list)} files"
        )

    def load_hf_meta(self, path: str) -> Optional[Dict[str, Any]]:
        # avoid consolidated.safetensors in Mistral-Nemo-Instruct-2407
        hf_index = _read_hf_index(path)
        if hf_index is not None:
            weight_map = hf_index["weight_map"]
            shard_to_tensor_names: Dict[str, List[str]] = {}
            for tensor_name, shard_name in weight_map.items():
                shard_to_tensor_names.setdefault(shard_name, []).append(tensor_name)
            for shard_name, tensor_names in shard_to_tensor_names.items():
                ckpt = CkptFileInfo(
                    file_name=os.path.join(path, shard_name),
                    tensor_names=tensor_names,
                )
                self.pretrain_file_list.append(ckpt)
            return hf_index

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
        return None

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

    def add_pretrain_file(self, ckpt_file: CkptFileInfo) -> None:
        """Register an extra pretrain safetensors shard across single- and multi-rank indexes."""
        if self._contains(Path(ckpt_file.file_name)):
            return
        self.pretrain_file_list.append(ckpt_file)
        if self._all_pretrain_file_list is not None:
            self._all_pretrain_file_list.append(ckpt_file)
        max_layer = -1
        for tname in ckpt_file.get_tensor_names():
            self._tensor_index[tname] = ckpt_file
            match = _LAYER_RE.search(tname)
            if match:
                max_layer = max(max_layer, int(match.group(1)))
        if max_layer >= 0:
            self._file_max_layer[ckpt_file.file_name] = max_layer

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

    def get_tensor_file_path(self, name: str) -> Optional[str]:
        ckpt_file = self._tensor_index[name] if name in self._tensor_index else None
        if ckpt_file is None or not ckpt_file.is_safetensor():
            return None
        return ckpt_file.file_name

    def note_tensor_slice_read(self, name: str, nbytes: int) -> None:
        ckpt_file = self._tensor_index[name] if name in self._tensor_index else None
        if ckpt_file is not None:
            self._recycle_consumed_shards(name)
            ckpt_file._note_bytes_read(nbytes)

    def get_tensor_shape(self, name: str) -> torch.Size:
        return self._tensor_index[name].get_tensor_shape(name)

    def has_tensor(self, name: str) -> bool:
        return name in self._tensor_index

    def get_tensor_type(self, name: str) -> torch.dtype:
        ckpt_file = self._tensor_index.get(name)
        if ckpt_file is None:
            raise KeyError(f"Tensor '{name}' not found in checkpoint")
        return ckpt_file.get_tensor_type(name)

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

    def _legacy_fastsafetensors_weights_iterator(
        self,
        device: str,
        use_tqdm_on_load: bool,
        stacked_key_config: Optional[Dict[str, str]] = None,
    ):
        from fastsafetensors import ParallelLoader, SingleGroup
        from fastsafetensors.parallel_loader import PipelineParallel

        def iterator(device: str, use_tqdm_on_load: bool):
            if torch.distributed.is_initialized():
                pg = torch.distributed.group.WORLD
            else:
                pg = SingleGroup()

            hf_weights_files = sorted(
                [file.file_name for file in self._fastsafetensors_pretrain_files(pg)]
            )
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
            native_split = (
                "split_large_tensors_before_broadcast"
                in inspect.signature(PipelineParallel.__init__).parameters
            )
            if stacked_key_config and native_split:
                # New wheels own ordered batches and expert broadcasts. Do not
                # override their consumer with the legacy queue implementation.
                loader = ParallelLoader(
                    split_large_tensors_before_broadcast=stacked_key_config,
                    **loader_kwargs,
                )
            elif stacked_key_config:
                from rtp_llm.model_loader.per_expert_parallel_loader import (
                    PerExpertParallelLoader,
                )

                loader = PerExpertParallelLoader(stacked_key_config, **loader_kwargs)
            else:
                loader = ParallelLoader(**loader_kwargs)
            try:
                yield from loader.iterate_weights()
            finally:
                if native_split:
                    loader.close()
                else:
                    loader.loader.close()

        return iterator(device, use_tqdm_on_load)

    def _fastsafetensors_pretrain_files(self, pg) -> List[CkptFileInfo]:
        if (
            self._all_pretrain_file_list
            and torch.distributed.is_initialized()
            and pg.size() > 1
        ):
            return self._all_pretrain_file_list
        return self.pretrain_file_list

    def _fastsafetensors_read_filter(self, local_filter, stacked_key_config, pg):
        if local_filter is None:
            return None
        names = sorted(
            {
                name
                for shard in self._fastsafetensors_pretrain_files(pg)
                for name in shard.get_tensor_names()
            }
        )
        # Stacked checkpoint keys expand into per-expert names only after the
        # read. Keep their source tensors when a requested weight uses them.
        stacked_keys = stacked_key_config or {}
        needed = [name in stacked_keys or local_filter(name) for name in names]
        if names and torch.distributed.is_initialized():
            # Read/broadcast plans must agree even when EP ranks need disjoint
            # experts. Rank-local filtering alone happens after GPU staging and
            # can OOM while loading a tiny draft from otherwise large shards.
            mask_device = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.distributed.get_backend(pg) == "nccl"
                else torch.device("cpu")
            )
            mask = torch.tensor(needed, dtype=torch.uint8, device=mask_device)
            torch.distributed.all_reduce(
                mask, op=torch.distributed.ReduceOp.MAX, group=pg
            )
            needed = mask.tolist()
        shared_names = {name for name, keep in zip(names, needed) if keep}
        return shared_names.__contains__

    def fastsafetensors_weights_iterator(
        self,
        device: str,
        use_tqdm_on_load: bool,
        stacked_key_config: Optional[Dict[str, str]] = None,
        local_copyout_filter: Optional[Callable[[str], bool]] = None,
    ):
        if os.environ.get("FASTSAFETENSORS_NOGDS", "0") == "1":
            return self._legacy_fastsafetensors_weights_iterator(
                device, use_tqdm_on_load, stacked_key_config
            )
        try:
            from fastsafetensors import AutoLoader, SingleGroup
        except ImportError:
            # Older platform wheels keep ParallelLoader's ABI. The consumer
            # still fans out each tensor to every registered weight collector.
            return self._legacy_fastsafetensors_weights_iterator(
                device, use_tqdm_on_load, stacked_key_config
            )

        # Progress and buffering are configured by the pinned wrapper.
        del use_tqdm_on_load

        def iterator(device: str):
            if torch.distributed.is_initialized():
                pg = torch.distributed.group.WORLD
            else:
                pg = SingleGroup()

            pretrain_files = self._fastsafetensors_pretrain_files(pg)
            tensor_filter = self._fastsafetensors_read_filter(
                local_copyout_filter, stacked_key_config, pg
            )
            if tensor_filter is not None:
                filtered_files = [
                    file.file_name
                    for file in pretrain_files
                    if any(tensor_filter(name) for name in file.get_tensor_names())
                ]
            else:
                filtered_files = []
            hf_weights_files = sorted(
                filtered_files
                if filtered_files
                else [file.file_name for file in pretrain_files]
            )
            if device == "cuda":
                device = f"cuda:{pg.rank()}"
                logging.debug(f"origin device is cuda, set to {device}")

            # Keep staging allocations bounded, including direct database users.
            from rtp_llm.utils.fastsafetensors_config import (
                ensure_fastsafetensors_configured,
            )

            ensure_fastsafetensors_configured()

            loader = AutoLoader(
                pg,
                hf_weights_files,
                device=device,
                tensor_filter=tensor_filter,
                local_copyout_filter=local_copyout_filter,
                stacked_moe_tensors=stacked_key_config,
            )
            try:
                yield from loader.iterate_weights()
            except BaseException:
                try:
                    loader.close()
                except BaseException:
                    logging.warning(
                        "FastSafeTensors close failed while preserving active error",
                        exc_info=True,
                    )
                raise
            else:
                loader.close()

        return iterator(device)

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

    def _parse_preshuffled_keys(self, ckpt_path: str) -> frozenset:
        # dump_weight_as_ft_style records the AITER preshuffle markers here:
        # safetensors cannot persist the Python tensor attribute, so
        # _load_from_ft_style restores it from this list.
        meta_json = _read_hf_index(ckpt_path)
        if meta_json is None:
            return frozenset()
        keys = meta_json.get("moe_weights_preshuffled", [])
        if not isinstance(keys, list):
            return frozenset()
        return frozenset(key for key in keys if isinstance(key, str))
