import atexit
import concurrent.futures
import io
import json
import logging
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2VLImageProcessor

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.metrics.kmonitor_metric_reporter import GaugeMetrics
from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
    BaseVitWeights,
    VitParameters,
)
from rtp_llm.multimodal.multimodal_mixins.qwen2_5_vl.qwen2_5_vl_mixin import (
    smart_resize,
)
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_vit import (
    Qwen3_5MoeVisionConfig,
    Qwen3_5MoeVisionModel,
)
from rtp_llm.multimodal.multimodal_mixins.qwen3_vl_mixin import (
    Qwen3_VLImageEmbedding,
    Qwen3_VLMixin,
)
from rtp_llm.multimodal.multimodal_util import get_bytes_io_from_url
from rtp_llm.multimodal.vit_metrics import (
    record_vit_preprocess_value,
    vit_preprocess_timer,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.flash_attn_utils import can_use_flash_attn

default_attn_impl = "sdpa"
try:
    if can_use_flash_attn():
        from flash_attn import flash_attn_varlen_func  # noqa: F401

        default_attn_impl = "flash_attention_2"
except Exception as e:
    logging.info(
        f"initialize flash_attn failed, exception {e}, using sdpa attention in qwen3_5 vl vit"
    )


_RAW_PREPROCESS_POOL_LOCK = threading.Lock()
_RAW_PREPROCESS_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_TV_DECODE_LOCK = threading.Lock()
_TV_DECODE_PNG = None
_TV_IMAGE_READ_MODE = None
_TV_DECODE_CHECKED = False
_FAST_PNG_LOGGED = False
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _get_tv_decode_png():
    global _TV_DECODE_PNG, _TV_IMAGE_READ_MODE, _TV_DECODE_CHECKED
    if _TV_DECODE_CHECKED:
        return _TV_DECODE_PNG, _TV_IMAGE_READ_MODE
    with _TV_DECODE_LOCK:
        if not _TV_DECODE_CHECKED:
            try:
                from torchvision.io import ImageReadMode, decode_png

                _TV_DECODE_PNG = decode_png
                _TV_IMAGE_READ_MODE = ImageReadMode
            except Exception as exc:
                logging.debug("torchvision.io.decode_png unavailable: %s", exc)
                _TV_DECODE_PNG = None
                _TV_IMAGE_READ_MODE = None
            _TV_DECODE_CHECKED = True
    return _TV_DECODE_PNG, _TV_IMAGE_READ_MODE


def _try_fast_decode_png_rgb(image_data: Any) -> Optional[torch.Tensor]:
    decode_png, image_read_mode = _get_tv_decode_png()
    if decode_png is None or image_read_mode is None:
        return None

    mv: Optional[memoryview] = None
    own_mv = False
    if isinstance(image_data, io.BytesIO):
        mv = image_data.getbuffer()
        own_mv = True
    elif isinstance(image_data, memoryview):
        mv = image_data
    elif isinstance(image_data, (bytes, bytearray)):
        mv = memoryview(image_data)
        own_mv = True
    else:
        return None

    try:
        if len(mv) < len(_PNG_MAGIC) or bytes(mv[: len(_PNG_MAGIC)]) != _PNG_MAGIC:
            return None
        buf = torch.from_numpy(np.frombuffer(mv, dtype=np.uint8).copy())
    finally:
        if own_mv and mv is not None:
            mv.release()

    try:
        chw = decode_png(buf, mode=image_read_mode.RGB)
        if (
            not isinstance(chw, torch.Tensor)
            or chw.dtype != torch.uint8
            or chw.ndim != 3
            or chw.shape[0] != 3
            or chw.shape[1] <= 0
            or chw.shape[2] <= 0
        ):
            return None
        return chw if chw.is_contiguous() else chw.contiguous()
    except Exception as exc:
        logging.debug("fast PNG decode failed, falling back to PIL: %s", exc)
        return None


_RAW_PREPROCESS_POOL_ATEXIT_REGISTERED = False


def _shutdown_raw_preprocess_pool() -> None:
    global _RAW_PREPROCESS_POOL
    with _RAW_PREPROCESS_POOL_LOCK:
        pool = _RAW_PREPROCESS_POOL
        _RAW_PREPROCESS_POOL = None
    if pool is not None:
        pool.shutdown(wait=False)


def _get_raw_preprocess_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _RAW_PREPROCESS_POOL, _RAW_PREPROCESS_POOL_ATEXIT_REGISTERED
    pool = _RAW_PREPROCESS_POOL
    if pool is not None:
        return pool
    with _RAW_PREPROCESS_POOL_LOCK:
        if _RAW_PREPROCESS_POOL is None:
            _RAW_PREPROCESS_POOL = concurrent.futures.ThreadPoolExecutor(
                max_workers=6,
                thread_name_prefix="qwen35-raw-preprocess",
            )
            if not _RAW_PREPROCESS_POOL_ATEXIT_REGISTERED:
                atexit.register(_shutdown_raw_preprocess_pool)
                _RAW_PREPROCESS_POOL_ATEXIT_REGISTERED = True
        return _RAW_PREPROCESS_POOL


def _preprocess_single_image(
    mm_input: MultimodalInput,
    vit_config: VitConfig,
    processor,
    factor: int = 32,
):
    global _FAST_PNG_LOGGED
    tags = {"model": "qwen3_5", "mm_type": "image"}
    with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_FETCH_RT_US_METRIC, tags):
        image_data = get_bytes_io_from_url(
            mm_input.url,
            vit_config.download_headers,
            max_file_size_kb=vit_config.mm_image_max_file_size_kb,
        )
    image = None
    raw_is_chw = False
    with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC, tags):
        raw_rgb = _try_fast_decode_png_rgb(image_data)
        if raw_rgb is not None:
            if not _FAST_PNG_LOGGED:
                _FAST_PNG_LOGGED = True
                logging.info(
                    "Qwen3.5 ViT fast PNG decode active (torchvision.io.decode_png -> RGB uint8)"
                )
            raw_is_chw = True
            orig_h, orig_w = int(raw_rgb.shape[1]), int(raw_rgb.shape[2])
        else:
            if isinstance(image_data, io.BytesIO):
                image_data.seek(0)
            image = Image.open(image_data)
            if image.mode != "RGB":
                image = image.convert("RGB")
            orig_w, orig_h = image.size
    if (
        mm_input.mm_preprocess_config.height != -1
        and mm_input.mm_preprocess_config.width != -1
    ):
        resized_height, resized_width = smart_resize(
            mm_input.mm_preprocess_config.height,
            mm_input.mm_preprocess_config.width,
            factor=factor,
        )
    else:
        ip = getattr(processor, "image_processor", processor)
        size_cfg = getattr(ip, "size", None) or {}
        default_min = int(size_cfg.get("shortest_edge", 65536))
        default_max = int(size_cfg.get("longest_edge", 16777216))
        min_pixels = (
            default_min
            if mm_input.mm_preprocess_config.min_pixels == -1
            else mm_input.mm_preprocess_config.min_pixels
        )
        max_pixels = (
            default_max
            if mm_input.mm_preprocess_config.max_pixels == -1
            else mm_input.mm_preprocess_config.max_pixels
        )
        resized_height, resized_width = smart_resize(
            orig_h,
            orig_w,
            factor=factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    record_vit_preprocess_value(
        GaugeMetrics.VIT_RESIZED_PIXEL_COUNT_METRIC,
        resized_width * resized_height,
        tags,
    )
    with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_PROCESSOR_RT_US_METRIC, tags):
        if raw_rgb is None:
            assert image is not None
            raw_rgb = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True))
            raw_is_chw = False
    tag = "__raw_rgb_chw_uint8__" if raw_is_chw else "__raw_rgb_uint8__"
    return (tag, raw_rgb, int(resized_height), int(resized_width))


class Qwen3_5MoeImageEmbedding(Qwen3_VLImageEmbedding):
    image_processor_class = Qwen2VLImageProcessor

    def __init__(
        self,
        mm_related_params: VitParameters,
        vit_config: Optional[VitConfig] = None,
    ):
        self.mm_processor = AutoProcessor.from_pretrained(
            mm_related_params.config["ckpt_path"]
        )
        if self.image_processor_class is not None:
            self.mm_processor.image_processor = (
                self.image_processor_class.from_pretrained(
                    mm_related_params.config["ckpt_path"]
                )
            )
        config_hf = Qwen3_5MoeVisionConfig.from_pretrained(
            mm_related_params.config["ckpt_path"]
        )
        config_hf._attn_implementation = default_attn_impl
        if vit_config is not None:
            cfg_fp8 = getattr(vit_config, "enable_vit_fp8", None)
            if cfg_fp8 is not None:
                config_hf.enable_vit_fp8 = cfg_fp8
        self.visual = Qwen3_5MoeVisionModel._from_config(config_hf)
        self.visual.eval().requires_grad_(False)
        self._pinned_u8_lock = threading.Lock()
        self._pinned_u8_staging: Optional[torch.Tensor] = None
        self._pinned_h2d_event: Optional[torch.cuda.Event] = None

    def _stage_u8_batch_to_device(
        self, tensors: List[torch.Tensor], device: torch.device
    ) -> torch.Tensor:
        """Stack raw uint8 images into a reusable pinned CPU buffer and H2D copy."""
        t0 = tensors[0]
        batch_shape = (len(tensors), *t0.shape)
        need_elems = len(tensors) * t0.numel()
        use_pinned = device.type == "cuda" and torch.cuda.is_available()
        lock = getattr(self, "_pinned_u8_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._pinned_u8_lock = lock
        with lock:
            if use_pinned:
                prev_event = getattr(self, "_pinned_h2d_event", None)
                if prev_event is not None:
                    prev_event.synchronize()
            buf = getattr(self, "_pinned_u8_staging", None)
            if buf is None or buf.dtype != t0.dtype or buf.numel() < need_elems:
                alloc_elems = max(need_elems, buf.numel() if buf is not None else 0)
                buf = torch.empty(alloc_elems, dtype=t0.dtype, pin_memory=use_pinned)
                self._pinned_u8_staging = buf
            staging_view = buf[:need_elems].view(batch_shape)
            torch.stack(tensors, dim=0, out=staging_view)
            gpu_u8 = staging_view.to(device=device, non_blocking=True)
            if use_pinned:
                ev = getattr(self, "_pinned_h2d_event", None)
                if ev is None:
                    ev = torch.cuda.Event()
                    self._pinned_h2d_event = ev
                ev.record(torch.cuda.current_stream(device))
            return gpu_u8

    @property
    def _data_type(self):
        return self.visual.dtype

    @property
    def _device(self):
        return self.visual.device

    def get_preprocess_params(self):
        return {
            "processor": self.mm_processor,
            "factor": self.visual.spatial_merge_size * self.visual.patch_size,
        }

    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput],
        vit_config: VitConfig,
        processor,
        factor: int = 32,
    ):
        if not mm_inputs:
            raise ValueError("mm_inputs must be non-empty")
        if len(mm_inputs) == 1:
            mm_input = mm_inputs[0]
            if mm_input.mm_type not in (MMUrlType.DEFAULT, MMUrlType.IMAGE):
                return Qwen3_VLImageEmbedding.preprocess_input(
                    mm_inputs, vit_config, processor, factor=factor
                )
            return _preprocess_single_image(mm_input, vit_config, processor, factor=factor)

        def _preprocess_one(item: MultimodalInput):
            if item.mm_type not in (MMUrlType.DEFAULT, MMUrlType.IMAGE):
                return Qwen3_VLImageEmbedding.preprocess_input(
                    [item], vit_config, processor, factor=factor
                )
            return _preprocess_single_image(item, vit_config, processor, factor=factor)

        pool = _get_raw_preprocess_pool()
        futures = [pool.submit(_preprocess_one, item) for item in mm_inputs]
        results = [fut.result() for fut in futures]
        return ("__raw_rgb_uint8_batch__", results)

    def _get_norm_params(self) -> tuple[float, torch.Tensor, torch.Tensor]:
        ip = getattr(self.mm_processor, "image_processor", self.mm_processor)
        mean = tuple(getattr(ip, "image_mean", (0.5, 0.5, 0.5)))
        std = tuple(getattr(ip, "image_std", (0.5, 0.5, 0.5)))
        rescale = float(getattr(ip, "rescale_factor", 1.0 / 255.0))
        key = (str(self._device), mean, std)
        cached = getattr(self, "_gpu_norm_cache", None)
        if cached is not None and cached[0] == key:
            return rescale, cached[1], cached[2]
        mean_t = torch.tensor(mean, device=self._device, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        inv_std_t = (
            1.0
            / torch.tensor(std, device=self._device, dtype=torch.float32).view(
                1, 3, 1, 1
            )
        )
        self._gpu_norm_cache = (key, mean_t, inv_std_t)
        return rescale, mean_t, inv_std_t

    def _gpu_preprocess_images_with_grids(
        self, data_list: List[Any]
    ) -> tuple[List[tuple[torch.Tensor, torch.Tensor]], Optional[List[List[int]]]]:
        if any(
            isinstance(d, (tuple, list))
            and len(d) == 2
            and d[0] == "__raw_rgb_uint8_batch__"
            for d in data_list
        ):
            expanded: List[Any] = []
            for d in data_list:
                if (
                    isinstance(d, (tuple, list))
                    and len(d) == 2
                    and d[0] == "__raw_rgb_uint8_batch__"
                ):
                    expanded.extend(d[1])
                else:
                    expanded.append(d)
            data_list = expanded
        device = self._device
        dtype = self._data_type
        p = int(self.visual.patch_size)
        m = int(self.visual.spatial_merge_size)
        tp = int(getattr(self.visual.config, "temporal_patch_size", 2))

        resolved: List[Optional[tuple[torch.Tensor, torch.Tensor]]] = [None] * len(
            data_list
        )
        grid_rows_per_item: List[Optional[List[List[int]]]] = [None] * len(data_list)
        all_grids_known = True
        raw_groups: Dict[
            tuple[str, int, int, int, int], List[tuple[int, torch.Tensor]]
        ] = {}
        for idx, data in enumerate(data_list):
            if (
                isinstance(data, (tuple, list))
                and len(data) == 4
                and data[0] in ("__raw_rgb_uint8__", "__raw_rgb_chw_uint8__")
            ):
                tag, raw_rgb, rh, rw = data
                if tag == "__raw_rgb_chw_uint8__":
                    orig_h, orig_w = int(raw_rgb.shape[1]), int(raw_rgb.shape[2])
                    layout = "chw"
                else:
                    orig_h, orig_w = int(raw_rgb.shape[0]), int(raw_rgb.shape[1])
                    layout = "hwc"
                key = (layout, orig_h, orig_w, int(rh), int(rw))
                raw_groups.setdefault(key, []).append((idx, raw_rgb))
            else:
                gt_in = data[1]
                if not gt_in.is_cuda:
                    grid_rows_per_item[idx] = [
                        [int(v) for v in row] for row in gt_in.tolist()
                    ]
                else:
                    all_grids_known = False
                resolved[idx] = (
                    data[0].to(device=device, dtype=dtype),
                    gt_in.to(device=device),
                )

        if raw_groups:
            rescale, mean_t, inv_std_t = self._get_norm_params()
            for (layout, orig_h, orig_w, rh, rw), group in raw_groups.items():
                gpu_u8 = self._stage_u8_batch_to_device(
                    [item[1] for item in group], device
                )
                if layout == "chw":
                    gpu_x = gpu_u8.to(torch.float32)
                else:
                    gpu_x = gpu_u8.permute(0, 3, 1, 2).to(torch.float32)
                if (orig_h, orig_w) != (rh, rw):
                    gpu_x = F.interpolate(
                        gpu_x,
                        size=(rh, rw),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    ).clamp(0.0, 255.0)
                gpu_x = (gpu_x * rescale - mean_t) * inv_std_t
                grid_t = 1
                grid_h = rh // p
                grid_w = rw // p
                bs = len(group)
                patches = (
                    gpu_x.to(dtype)
                    .unsqueeze(1)
                    .unsqueeze(2)
                    .expand(bs, grid_t, tp, 3, rh, rw)
                    .reshape(bs, grid_t, tp, 3, grid_h // m, m, p, grid_w // m, m, p)
                    .permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
                    .contiguous()
                    .reshape(bs, -1, 3 * tp * p * p)
                )
                grid_row_py = [grid_t, grid_h, grid_w]
                grid_row = torch.tensor(
                    [grid_row_py], device=device, dtype=torch.int64
                )
                for k, (orig_idx, _) in enumerate(group):
                    resolved[orig_idx] = (patches[k], grid_row)
                    grid_rows_per_item[orig_idx] = [grid_row_py]
        grid_thw_rows: Optional[List[List[int]]] = None
        if all_grids_known and all(r is not None for r in grid_rows_per_item):
            grid_thw_rows = [
                row for rows in grid_rows_per_item for row in rows  # type: ignore[union-attr]
            ]
        return resolved, grid_thw_rows  # type: ignore[return-value]

    def _gpu_preprocess_images(
        self, data_list: List[Any]
    ) -> List[tuple[torch.Tensor, torch.Tensor]]:
        resolved, _ = self._gpu_preprocess_images_with_grids(data_list)
        return resolved

    @staticmethod
    def _split_sizes_and_pos_from_list(
        grid_thw_rows: List[List[int]], spatial_merge_size: int
    ) -> tuple[List[int], List[torch.Tensor]]:
        split_sizes: List[int] = []
        pos_list: List[torch.Tensor] = []
        for t, h, w in grid_thw_rows:
            mh = h // spatial_merge_size
            mw = w // spatial_merge_size
            split_sizes.append(t * mh * mw)
            if t == 0 or mh == 0 or mw == 0:
                pos_list.append(torch.empty((0, 3), device="cpu", dtype=torch.int32))
                continue
            t_grid = torch.arange(t, device="cpu", dtype=torch.int32).view(t, 1, 1).expand(-1, mh, mw)
            h_grid = torch.arange(mh, device="cpu", dtype=torch.int32).view(1, mh, 1).expand(t, -1, mw)
            w_grid = torch.arange(mw, device="cpu", dtype=torch.int32).view(1, 1, mw).expand(t, mh, -1)
            pos_list.append(
                torch.stack((t_grid.reshape(-1), h_grid.reshape(-1), w_grid.reshape(-1)), dim=1)
            )
        return split_sizes, pos_list

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        prepared, grid_thw_rows = self._gpu_preprocess_images_with_grids([data])
        pixel_values, grid_thw = prepared[0]
        visual_kwargs = dict(kwargs)
        if grid_thw_rows is not None:
            visual_kwargs["grid_thw_list"] = grid_thw_rows
        vision_output = self.visual(
            pixel_values, grid_thw=grid_thw, return_dict=True, **visual_kwargs
        )
        image_embeds = vision_output.pooler_output
        rows_for_split = (
            grid_thw_rows if grid_thw_rows is not None else grid_thw.tolist()
        )
        split_sizes, pos_list = self._split_sizes_and_pos_from_list(
            rows_for_split, self.visual.spatial_merge_size
        )
        image_embeds = torch.split(image_embeds, split_sizes)
        return image_embeds[0].to(self._data_type), pos_list[0]

    @torch.inference_mode()
    def batched_embedding(
        self, data_list: List[Any], mm_types: List[MMUrlType], **kwargs
    ):
        if not all(mm_type == MMUrlType.IMAGE for mm_type in mm_types):
            return super().batched_embedding(data_list, mm_types, **kwargs)
        return self._batched_vision_embedding(data_list, **kwargs)

    def _batched_vision_embedding(self, data_list, **kwargs):
        """Pack already preprocessed media through the shared vision tower."""
        group_sizes = [
            len(d[1])
            if isinstance(d, (tuple, list))
            and len(d) == 2
            and d[0] == "__raw_rgb_uint8_batch__"
            else 1
            for d in data_list
        ]
        res_list = []
        prepared, grid_thw_rows = self._gpu_preprocess_images_with_grids(data_list)
        pixel_values_list = [pv for pv, _ in prepared]
        grid_thw_list = [gt for _, gt in prepared]
        pixel_values = (
            pixel_values_list[0]
            if len(pixel_values_list) == 1
            else torch.concat(pixel_values_list, dim=0)
        )
        grid_thw = (
            grid_thw_list[0]
            if len(grid_thw_list) == 1
            else torch.concat(grid_thw_list, dim=0)
        )
        visual_kwargs = dict(kwargs)
        if grid_thw_rows is not None:
            visual_kwargs["grid_thw_list"] = grid_thw_rows
        vision_output = self.visual(
            pixel_values, grid_thw=grid_thw, return_dict=True, **visual_kwargs
        )
        image_embeds = vision_output.pooler_output
        rows_for_split = (
            grid_thw_rows if grid_thw_rows is not None else grid_thw.tolist()
        )
        split_sizes, pos_id = self._split_sizes_and_pos_from_list(
            rows_for_split, self.visual.spatial_merge_size
        )
        image_embeds = torch.split(image_embeds, split_sizes)
        offset = 0
        for gs in group_sizes:
            if gs == 1:
                res_list.append(
                    (image_embeds[offset].to(self._data_type), pos_id[offset])
                )
            else:
                res_list.append(
                    (
                        [e.to(self._data_type) for e in image_embeds[offset : offset + gs]],
                        list(pos_id[offset : offset + gs]),
                    )
                )
            offset += gs
        return res_list

    def get_position_ids(self, grid_thw: torch.Tensor = None) -> List[torch.Tensor]:
        _, pos_list = Qwen3_5MoeImageEmbedding._split_sizes_and_pos_from_list(
            grid_thw.tolist(), self.visual.spatial_merge_size
        )
        return pos_list


class Qwen3_5MoeVitWeight(BaseVitWeights):
    def _set_weight_prefix(self):
        self._ckpt_prefix = "model.visual."
        self._ft_prefix = "self.mm_part.visual."

    def detect_ckpt_prefix(self, tensor_names: List[str]):
        suffix = "blocks.0.norm1.weight"
        suffix_with_visual = "visual." + suffix
        for name in tensor_names:
            if name.endswith(suffix_with_visual):
                # Extract the prefix ending at the visual module closest to the anchor.
                self._ckpt_prefix = name[: -len(suffix)]
                break
        else:
            raise ValueError(
                f"Qwen3_5MoeVitWeight: cannot determine visual prefix, no key ending "
                f"with {suffix_with_visual!r} in {len(tensor_names)} ckpt keys"
            )


class Qwen3_5MoeMixin(Qwen3_VLMixin):
    def _init_multimodal(self):
        self.mm_part = Qwen3_5MoeImageEmbedding(
            self.mm_related_params, vit_config=self.vit_config
        )
        self.mm_related_params.vit_weights = Qwen3_5MoeVitWeight(
            {"vit": self.mm_part.visual}
        )

    def load_mm_weight(self, ctype, device):
        super().load_mm_weight(ctype, device)
        if torch.device(device).type == "cuda" and hasattr(self.mm_part, "visual"):
            self.mm_part.visual._apply_vit_runtime_opts()

    def _prepare_vit_weights(self, database: CkptDatabase) -> None:
        vit_weights = self.mm_related_params.vit_weights
        if isinstance(vit_weights, Qwen3_5MoeVitWeight):
            vit_weights.detect_ckpt_prefix(database.get_pretrain_tensor_names())

    @classmethod
    def _get_mm_module(cls, mm_related_params: VitParameters, vit_config: VitConfig):
        # Inherits from Qwen3_VLMixin but uses Qwen3_5MoeImageEmbedding for the ViT;
        # without this override, eval_mm_model_size would instantiate the wrong class
        # and underreport / mis-shape the ViT parameter count.
        return Qwen3_5MoeImageEmbedding(
            mm_related_params, vit_config=vit_config
        ).visual


register_multimodal_mixin(["qwen35_moe"], Qwen3_5MoeMixin)
register_multimodal_mixin(["qwen35_dense"], Qwen3_5MoeMixin)
register_multimodal_mixin(["qwen35_dense_mtp"], Qwen3_5MoeMixin)
register_multimodal_mixin(["qwen35_moe_mtp"], Qwen3_5MoeMixin)
