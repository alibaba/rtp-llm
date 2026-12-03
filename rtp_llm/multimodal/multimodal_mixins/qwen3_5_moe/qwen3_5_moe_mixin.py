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

default_attn_impl = "flash_attention_2" if can_use_flash_attn() else "sdpa"

_RAW_PREPROCESS_POOL_LOCK, _RAW_PREPROCESS_POOL = threading.Lock(), None
_TV_DECODE_LOCK, _TV_DECODE_PNG, _TV_IMAGE_READ_MODE, _TV_DECODE_CHECKED = threading.Lock(), None, None, False
_FAST_PNG_LOGGED, _PNG_MAGIC, _RAW_PREPROCESS_POOL_ATEXIT = False, b"\x89PNG\r\n\x1a\n", False


def _get_tv_decode_png():
    global _TV_DECODE_PNG, _TV_IMAGE_READ_MODE, _TV_DECODE_CHECKED
    if not _TV_DECODE_CHECKED:
        with _TV_DECODE_LOCK:
            if not _TV_DECODE_CHECKED:
                try:
                    from torchvision.io import ImageReadMode, decode_png
                    _TV_DECODE_PNG, _TV_IMAGE_READ_MODE = decode_png, ImageReadMode
                except Exception:
                    _TV_DECODE_PNG = _TV_IMAGE_READ_MODE = None
                _TV_DECODE_CHECKED = True
    return _TV_DECODE_PNG, _TV_IMAGE_READ_MODE


def _try_fast_decode_png_rgb(image_data: Any) -> Optional[torch.Tensor]:
    decode_png, mode = _get_tv_decode_png()
    if decode_png is None or mode is None:
        return None
    own_mv = type(image_data) in (io.BytesIO, bytes, bytearray)
    if type(image_data) is io.BytesIO:
        mv = image_data.getbuffer()
    elif type(image_data) in (memoryview, bytes, bytearray):
        mv = image_data if type(image_data) is memoryview else memoryview(image_data)
    else:
        return None
    try:
        if len(mv) < len(_PNG_MAGIC) or bytes(mv[: len(_PNG_MAGIC)]) != _PNG_MAGIC:
            return None
        buf = torch.from_numpy(np.frombuffer(mv, dtype=np.uint8).copy())
    finally:
        if own_mv:
            mv.release()
    try:
        chw = decode_png(buf, mode=mode.RGB)
        if type(chw) is torch.Tensor and chw.dtype == torch.uint8 and chw.ndim == 3 and chw.shape[0] == 3 and chw.shape[1] > 0 and chw.shape[2] > 0:
            return chw if chw.is_contiguous() else chw.contiguous()
    except Exception:
        pass
    return None


def _shutdown_raw_preprocess_pool() -> None:
    global _RAW_PREPROCESS_POOL
    with _RAW_PREPROCESS_POOL_LOCK:
        pool, _RAW_PREPROCESS_POOL = _RAW_PREPROCESS_POOL, None
    if pool is not None:
        pool.shutdown(wait=False)


def _get_raw_preprocess_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _RAW_PREPROCESS_POOL, _RAW_PREPROCESS_POOL_ATEXIT
    if _RAW_PREPROCESS_POOL is None:
        with _RAW_PREPROCESS_POOL_LOCK:
            if _RAW_PREPROCESS_POOL is None:
                _RAW_PREPROCESS_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=6, thread_name_prefix="qwen35-raw-preprocess")
                if not _RAW_PREPROCESS_POOL_ATEXIT:
                    atexit.register(_shutdown_raw_preprocess_pool)
                    _RAW_PREPROCESS_POOL_ATEXIT = True
    return _RAW_PREPROCESS_POOL


def _preprocess_single_image(mm_input: MultimodalInput, vit_config: VitConfig, processor, factor: int = 32):
    global _FAST_PNG_LOGGED
    tags = {"model": "qwen3_5", "mm_type": "image"}
    with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_FETCH_RT_US_METRIC, tags):
        image_data = get_bytes_io_from_url(mm_input.url, vit_config.download_headers, max_file_size_kb=vit_config.mm_image_max_file_size_kb)
    image = None
    with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC, tags):
        raw_rgb = _try_fast_decode_png_rgb(image_data)
        if raw_rgb is not None:
            if not _FAST_PNG_LOGGED:
                _FAST_PNG_LOGGED = True
                logging.info("Qwen3.5 ViT fast PNG decode active (torchvision.io.decode_png -> RGB uint8)")
            raw_is_chw, (orig_h, orig_w) = True, (int(raw_rgb.shape[1]), int(raw_rgb.shape[2]))
        else:
            if type(image_data) is io.BytesIO:
                image_data.seek(0)
            image = Image.open(image_data)
            if image.mode != "RGB":
                image = image.convert("RGB")
            raw_is_chw, (orig_w, orig_h) = False, image.size
    cfg = mm_input.mm_preprocess_config
    if cfg.height != -1 and cfg.width != -1:
        rh, rw = smart_resize(cfg.height, cfg.width, factor=factor)
    else:
        try:
            ip = processor.image_processor
        except AttributeError:
            ip = processor
        try:
            sz = ip.size or {}
        except AttributeError:
            sz = {}
        rh, rw = smart_resize(
            orig_h, orig_w, factor=factor,
            min_pixels=(
                int(sz["shortest_edge"] if "shortest_edge" in sz else 65536)
                if cfg.min_pixels == -1
                else cfg.min_pixels
            ),
            max_pixels=(
                int(sz["longest_edge"] if "longest_edge" in sz else 16777216)
                if cfg.max_pixels == -1
                else cfg.max_pixels
            ),
        )
    record_vit_preprocess_value(GaugeMetrics.VIT_RESIZED_PIXEL_COUNT_METRIC, rw * rh, tags)
    with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_PROCESSOR_RT_US_METRIC, tags):
        if raw_rgb is None:
            assert image is not None
            raw_rgb = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True))
    return ("__raw_rgb_chw_uint8__" if raw_is_chw else "__raw_rgb_uint8__", raw_rgb, int(rh), int(rw))


class Qwen3_5MoeImageEmbedding(Qwen3_VLImageEmbedding):
    image_processor_class = Qwen2VLImageProcessor
    _pinned_u8_lock: Optional[threading.Lock] = None
    _pinned_u8_staging: Optional[torch.Tensor] = None
    _pinned_h2d_event: Optional[torch.cuda.Event] = None
    _gpu_norm_cache: Optional[tuple[Any, torch.Tensor, torch.Tensor]] = None

    def __init__(self, mm_related_params: VitParameters, vit_config: Optional[VitConfig] = None):
        ckpt_path = mm_related_params.config["ckpt_path"]
        self.mm_processor = AutoProcessor.from_pretrained(ckpt_path)
        if self.image_processor_class is not None:
            self.mm_processor.image_processor = self.image_processor_class.from_pretrained(ckpt_path)
        config_hf = Qwen3_5MoeVisionConfig.from_pretrained(ckpt_path)
        config_hf._attn_implementation = default_attn_impl
        if vit_config is not None:
            config_hf.enable_vit_fp8 = vit_config.enable_vit_fp8
        self.visual = Qwen3_5MoeVisionModel._from_config(config_hf)
        self.visual.eval().requires_grad_(False)
        self._pinned_u8_lock, self._pinned_u8_staging, self._pinned_h2d_event, self._gpu_norm_cache = threading.Lock(), None, None, None

    def _stage_u8_batch_to_device(self, tensors: List[torch.Tensor], device: torch.device) -> torch.Tensor:
        t0, need = tensors[0], len(tensors) * tensors[0].numel()
        use_pin = device.type == "cuda" and torch.cuda.is_available()
        lock = self._pinned_u8_lock or threading.Lock()
        self._pinned_u8_lock = lock
        with lock:
            if use_pin and self._pinned_h2d_event is not None:
                self._pinned_h2d_event.synchronize()
            buf = self._pinned_u8_staging
            if buf is None or buf.dtype != t0.dtype or buf.numel() < need:
                buf = torch.empty(max(need, buf.numel() if buf is not None else 0), dtype=t0.dtype, pin_memory=use_pin)
                self._pinned_u8_staging = buf
            view = buf[:need].view((len(tensors), *t0.shape))
            torch.stack(tensors, dim=0, out=view)
            gpu_u8 = view.to(device=device, non_blocking=True)
            if use_pin:
                if self._pinned_h2d_event is None:
                    self._pinned_h2d_event = torch.cuda.Event()
                self._pinned_h2d_event.record(torch.cuda.current_stream(device))
            return gpu_u8

    @property
    def _data_type(self):
        return self.visual.dtype

    @property
    def _device(self):
        return self.visual.device

    def get_preprocess_params(self):
        return {"processor": self.mm_processor, "factor": self.visual.spatial_merge_size * self.visual.patch_size}

    @staticmethod
    def preprocess_input(mm_inputs: List[MultimodalInput], vit_config: VitConfig, processor, factor: int = 32):
        if not mm_inputs:
            raise ValueError("mm_inputs must be non-empty")
        def _one(item: MultimodalInput):
            if item.mm_type not in (MMUrlType.DEFAULT, MMUrlType.IMAGE):
                return Qwen3_VLImageEmbedding.preprocess_input([item], vit_config, processor, factor=factor)
            return _preprocess_single_image(item, vit_config, processor, factor=factor)
        if len(mm_inputs) == 1:
            return _one(mm_inputs[0])
        pool = _get_raw_preprocess_pool()
        return ("__raw_rgb_uint8_batch__", [fut.result() for fut in [pool.submit(_one, item) for item in mm_inputs]])

    def _get_norm_params(self) -> tuple[float, torch.Tensor, torch.Tensor]:
        try:
            ip = self.mm_processor.image_processor
        except AttributeError:
            ip = self.mm_processor
        try:
            mean = tuple(ip.image_mean)
        except AttributeError:
            mean = (0.5, 0.5, 0.5)
        try:
            std = tuple(ip.image_std)
        except AttributeError:
            std = (0.5, 0.5, 0.5)
        try:
            rescale = float(ip.rescale_factor)
        except AttributeError:
            rescale = 1.0 / 255.0
        key = (str(self._device), mean, std)
        if self._gpu_norm_cache is None or self._gpu_norm_cache[0] != key:
            self._gpu_norm_cache = (
                key,
                torch.tensor(mean, device=self._device, dtype=torch.float32).view(1, 3, 1, 1),
                1.0 / torch.tensor(std, device=self._device, dtype=torch.float32).view(1, 3, 1, 1),
            )
        return rescale, self._gpu_norm_cache[1], self._gpu_norm_cache[2]

    def _gpu_preprocess_images_with_grids(self, data_list: List[Any]) -> tuple[List[tuple[torch.Tensor, torch.Tensor]], Optional[List[List[int]]]]:
        if any(type(d) in (tuple, list) and len(d) == 2 and d[0] == "__raw_rgb_uint8_batch__" for d in data_list):
            data_list = [x for d in data_list for x in (d[1] if type(d) in (tuple, list) and len(d) == 2 and d[0] == "__raw_rgb_uint8_batch__" else (d,))]
        device, dtype = self._device, self._data_type
        p, m, tp = int(self.visual.patch_size), int(self.visual.spatial_merge_size), int(self.visual.config.temporal_patch_size)
        resolved: List[Any] = [None] * len(data_list)
        grid_rows: List[Optional[List[List[int]]]] = [None] * len(data_list)
        all_known, raw_groups = True, {}
        for idx, d in enumerate(data_list):
            if type(d) in (tuple, list) and len(d) == 4 and d[0] in ("__raw_rgb_uint8__", "__raw_rgb_chw_uint8__"):
                tag, raw_rgb, rh, rw = d
                is_chw = tag == "__raw_rgb_chw_uint8__"
                oh, ow = int(raw_rgb.shape[1 if is_chw else 0]), int(raw_rgb.shape[2 if is_chw else 1])
                raw_groups.setdefault(("chw" if is_chw else "hwc", oh, ow, int(rh), int(rw)), []).append((idx, raw_rgb))
            else:
                gt = d[1]
                if not gt.is_cuda:
                    grid_rows[idx] = [[int(v) for v in row] for row in gt.tolist()]
                else:
                    all_known = False
                resolved[idx] = (d[0].to(device=device, dtype=dtype), gt.to(device=device))
        if raw_groups:
            rescale, m_t, inv_s = self._get_norm_params()
            for (layout, oh, ow, rh, rw), group in raw_groups.items():
                u8 = self._stage_u8_batch_to_device([x[1] for x in group], device)
                gx = u8.to(torch.float32) if layout == "chw" else u8.permute(0, 3, 1, 2).to(torch.float32)
                if (oh, ow) != (rh, rw):
                    gx = F.interpolate(gx, size=(rh, rw), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 255.0)
                gx = (gx * rescale - m_t) * inv_s
                gh, gw, bs = rh // p, rw // p, len(group)
                patches = gx.to(dtype).unsqueeze(1).unsqueeze(2).expand(bs, 1, tp, 3, rh, rw).reshape(bs, 1, tp, 3, gh // m, m, p, gw // m, m, p).permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).contiguous().reshape(bs, -1, 3 * tp * p * p)
                grow = torch.tensor([[1, gh, gw]], device=device, dtype=torch.int64)
                for k, (oidx, _) in enumerate(group):
                    resolved[oidx], grid_rows[oidx] = (patches[k], grow), [[1, gh, gw]]
        thw_rows = [r for rows in grid_rows for r in rows] if all_known and all(r is not None for r in grid_rows) else None  # type: ignore[union-attr]
        return resolved, thw_rows

    def _gpu_preprocess_images(self, data_list: List[Any]) -> List[tuple[torch.Tensor, torch.Tensor]]:
        return self._gpu_preprocess_images_with_grids(data_list)[0]

    @staticmethod
    def _split_sizes_and_pos_from_list(grid_thw_rows: List[List[int]], spatial_merge_size: int) -> tuple[List[int], List[torch.Tensor]]:
        splits, pos_list = [], []
        for t, h, w in grid_thw_rows:
            mh, mw = h // spatial_merge_size, w // spatial_merge_size
            splits.append(t * mh * mw)
            if t == 0 or mh == 0 or mw == 0:
                pos_list.append(torch.empty((0, 3), device="cpu", dtype=torch.int32))
                continue
            tg = torch.arange(t, device="cpu", dtype=torch.int32).view(t, 1, 1).expand(-1, mh, mw)
            hg = torch.arange(mh, device="cpu", dtype=torch.int32).view(1, mh, 1).expand(t, -1, mw)
            wg = torch.arange(mw, device="cpu", dtype=torch.int32).view(1, 1, mw).expand(t, mh, -1)
            pos_list.append(torch.stack((tg.reshape(-1), hg.reshape(-1), wg.reshape(-1)), dim=1))
        return splits, pos_list

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        prepared, thw_rows = self._gpu_preprocess_images_with_grids([data])
        pv, gt = prepared[0]
        vkw = {**kwargs, "grid_thw_list": thw_rows} if thw_rows is not None else dict(kwargs)
        embeds = self.visual(pv, grid_thw=gt, return_dict=True, **vkw).pooler_output
        splits, pos_list = self._split_sizes_and_pos_from_list(thw_rows if thw_rows is not None else gt.tolist(), self.visual.spatial_merge_size)
        return torch.split(embeds, splits)[0].to(self._data_type), pos_list[0]

    @torch.inference_mode()
    def batched_embedding(self, data_list: List[Any], mm_types: List[MMUrlType], **kwargs):
        return self._batched_vision_embedding(data_list, **kwargs) if all(m == MMUrlType.IMAGE for m in mm_types) else super().batched_embedding(data_list, mm_types, **kwargs)

    def _batched_vision_embedding(self, data_list, **kwargs):
        gsizes = [len(d[1]) if type(d) in (tuple, list) and len(d) == 2 and d[0] == "__raw_rgb_uint8_batch__" else 1 for d in data_list]
        prepared, thw_rows = self._gpu_preprocess_images_with_grids(data_list)
        pvs, gts = [pv for pv, _ in prepared], [gt for _, gt in prepared]
        pv = pvs[0] if len(pvs) == 1 else torch.concat(pvs, dim=0)
        gt = gts[0] if len(gts) == 1 else torch.concat(gts, dim=0)
        vkw = {**kwargs, "grid_thw_list": thw_rows} if thw_rows is not None else dict(kwargs)
        embeds = self.visual(pv, grid_thw=gt, return_dict=True, **vkw).pooler_output
        splits, pos_id = self._split_sizes_and_pos_from_list(thw_rows if thw_rows is not None else gt.tolist(), self.visual.spatial_merge_size)
        embeds = torch.split(embeds, splits)
        res_list, off = [], 0
        for gs in gsizes:
            res_list.append((embeds[off].to(self._data_type), pos_id[off]) if gs == 1 else ([e.to(self._data_type) for e in embeds[off : off + gs]], list(pos_id[off : off + gs])))
            off += gs
        return res_list

    def get_position_ids(self, grid_thw: torch.Tensor = None) -> List[torch.Tensor]:
        return Qwen3_5MoeImageEmbedding._split_sizes_and_pos_from_list(grid_thw.tolist(), self.visual.spatial_merge_size)[1]


class Qwen3_5MoeVitWeight(BaseVitWeights):
    def _set_weight_prefix(self):
        self._ckpt_prefix, self._ft_prefix = "model.visual.", "self.mm_part.visual."

    def detect_ckpt_prefix(self, tensor_names: List[str]):
        suffix = "blocks.0.norm1.weight"
        for name in tensor_names:
            if name.endswith("visual." + suffix):
                self._ckpt_prefix = name[: -len(suffix)]
                return
        raise ValueError(f"Qwen3_5MoeVitWeight: cannot determine visual prefix, no key ending with {'visual.' + suffix!r} in {len(tensor_names)} ckpt keys")


class Qwen3_5MoeMixin(Qwen3_VLMixin):
    def _init_multimodal(self):
        self.mm_part = Qwen3_5MoeImageEmbedding(self.mm_related_params, vit_config=self.vit_config)
        self.mm_related_params.vit_weights = Qwen3_5MoeVitWeight({"vit": self.mm_part.visual})

    def load_mm_weight(self, ctype, device):
        super().load_mm_weight(ctype, device)
        if torch.device(device).type == "cuda":
            self.mm_part.visual._apply_vit_runtime_opts()

    def _prepare_vit_weights(self, database: CkptDatabase) -> None:
        if Qwen3_5MoeVitWeight in type(self.mm_related_params.vit_weights).__mro__:
            self.mm_related_params.vit_weights.detect_ckpt_prefix(database.get_pretrain_tensor_names())

    @classmethod
    def _get_mm_module(cls, mm_related_params: VitParameters, vit_config: VitConfig):
        return Qwen3_5MoeImageEmbedding(mm_related_params, vit_config=vit_config).visual


register_multimodal_mixin(["qwen35_moe"], Qwen3_5MoeMixin)
register_multimodal_mixin(["qwen35_dense"], Qwen3_5MoeMixin)
register_multimodal_mixin(["qwen35_dense_mtp"], Qwen3_5MoeMixin)
register_multimodal_mixin(["qwen35_moe_mtp"], Qwen3_5MoeMixin)
