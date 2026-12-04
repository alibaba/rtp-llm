from typing import List

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.metrics.kmonitor_metric_reporter import GaugeMetrics
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
    BaseMultiModalMixin,
    BaseVitWeights,
    VitParameters,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    MultiModalEmbeddingInterface,
    get_bytes_io_from_url,
)
from rtp_llm.ops import MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType

try:
    from decord import VideoReader, cpu
except ModuleNotFoundError:
    VideoReader = None
    cpu = None

import math

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)
from rtp_llm.multimodal.multimodal_mixins.qwen2_vl.modeling_qwen2_vl import (
    Qwen2VisionTransformerPretrainedModel,
)
from rtp_llm.multimodal.vit_metrics import (
    record_vit_preprocess_value,
    video_resized_pixel_count,
    vit_preprocess_timer,
)

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200

VIDEO_MIN_PIXELS = 128 * 28 * 28
VIDEO_MAX_PIXELS = 768 * 28 * 28
VIDEO_TOTAL_PIXELS = 24576 * 28 * 28
FRAME_FACTOR = 2
FPS = 2.0
FPS_MIN_FRAMES = 4
FPS_MAX_FRAMES = 768


def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """
    Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


class Qwen2_VLVitWeight(BaseVitWeights):
    def _set_weight_prefix(self):
        self._ckpt_prefix = "visual."
        self._ft_prefix = "self.mm_part.visual."


class Qwen2_VLImageEmbedding(MultiModalEmbeddingInterface):
    def __init__(self, mm_related_params: VitParameters, *, share_memory=True):
        self.mm_related_params = mm_related_params
        self.image_processor = Qwen2VLImageProcessor.from_pretrained(
            mm_related_params.config["ckpt_path"]
        )

        self.visual = Qwen2VisionTransformerPretrainedModel(mm_related_params.config)
        if share_memory:
            self.visual.share_memory()
        self.spatial_merge_size = mm_related_params.config.get("spatial_merge_size", 2)

    def prepare_newloader_runtime_buffers(self, device: str) -> None:
        pass

    @property
    def _data_type(self):
        return self.visual.get_dtype()

    @property
    def _device(self):
        return self.visual.get_device()

    @staticmethod
    def load_image(data, configs, **kwargs):
        tags = kwargs.get("vit_metrics_tags", {"model": "qwen2_vl", "mm_type": "image"})
        with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC, tags):
            image = Image.open(data).convert("RGB")
        size_factor = IMAGE_FACTOR
        if configs.height != -1 and configs.width != -1:
            resized_height, resized_width = smart_resize(
                configs.height,
                configs.width,
                factor=size_factor,
            )
        else:
            width, height = image.size
            min_pixels = MIN_PIXELS if configs.min_pixels == -1 else configs.min_pixels
            max_pixels = MAX_PIXELS if configs.max_pixels == -1 else configs.max_pixels
            resized_height, resized_width = smart_resize(
                height,
                width,
                factor=size_factor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
        with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_RESIZE_RT_US_METRIC, tags):
            image = image.resize((resized_width, resized_height))
        record_vit_preprocess_value(
            GaugeMetrics.VIT_RESIZED_PIXEL_COUNT_METRIC,
            resized_width * resized_height,
            tags,
        )
        return image

    @staticmethod
    def load_video(data, configs, **kwargs):
        if VideoReader is None:
            raise ImportError(
                "decord is required for video processing in Qwen2-VL. "
                "Install it with `pip install decord`."
            )
        tags = kwargs.get("vit_metrics_tags", {"model": "qwen2_vl", "mm_type": "video"})
        with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_DECODE_RT_US_METRIC, tags):
            vr = VideoReader(data, ctx=cpu(0), num_threads=1)
            frames = len(vr)

            fps = FPS if configs.fps == -1 else configs.fps
            size_factor = FRAME_FACTOR
            nframes = frames / vr.get_avg_fps() * fps
            nframes = round_by_factor(nframes, size_factor)
            min_frames = (
                FPS_MIN_FRAMES if configs.min_frames == -1 else configs.min_frames
            )
            if nframes < min_frames:
                nframes = ceil_by_factor(min_frames, size_factor)
            max_frames = (
                FPS_MAX_FRAMES if configs.max_frames == -1 else configs.max_frames
            )
            if nframes > max_frames:
                nframes = floor_by_factor(max_frames, size_factor)

            idx = torch.linspace(0, frames - 1, nframes).round().long().tolist()
            height, width = vr[0].shape[:2]
            video = torch.tensor(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2)
            del vr

        if configs.height != -1 and configs.width != -1:
            resized_height, resized_width = smart_resize(
                configs.height,
                configs.width,
                factor=size_factor,
            )
        else:
            min_pixels = (
                VIDEO_MIN_PIXELS if configs.min_pixels == -1 else configs.min_pixels
            )
            total_pixels = (
                VIDEO_TOTAL_PIXELS if configs.max_pixels == -1 else configs.max_pixels
            )
            max_pixels = max(
                min(VIDEO_MAX_PIXELS, total_pixels / nframes * size_factor),
                min_pixels * 1.05,
            )
            resized_height, resized_width = smart_resize(
                height,
                width,
                factor=size_factor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )

        with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_RESIZE_RT_US_METRIC, tags):
            video = transforms.functional.resize(
                video,
                [resized_height, resized_width],
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ).float()
        record_vit_preprocess_value(
            GaugeMetrics.VIT_RESIZED_PIXEL_COUNT_METRIC,
            video_resized_pixel_count(video.shape[0], resized_height, resized_width),
            tags,
        )
        return video

    def get_position_ids(self, grid_thw: torch.Tensor = None) -> torch.Tensor:
        spatial_merge_size = self.spatial_merge_size
        device = grid_thw.device
        dtype = torch.int32

        t_all = grid_thw[:, 0].to(dtype)
        h_all = (grid_thw[:, 1] // spatial_merge_size).to(dtype)
        w_all = (grid_thw[:, 2] // spatial_merge_size).to(dtype)

        pos_list = []
        for t, h, w in zip(t_all.tolist(), h_all.tolist(), w_all.tolist()):
            if t == 0 or h == 0 or w == 0:
                pos_list.append(torch.empty((0, 3), device=device, dtype=dtype))
                continue

            t_grid = (
                torch.arange(t, device=device, dtype=dtype)
                .view(t, 1, 1)
                .expand(-1, h, w)
            )
            h_grid = (
                torch.arange(h, device=device, dtype=dtype)
                .view(1, h, 1)
                .expand(t, -1, w)
            )
            w_grid = (
                torch.arange(w, device=device, dtype=dtype)
                .view(1, 1, w)
                .expand(t, h, -1)
            )

            pos = torch.stack(
                (t_grid.reshape(-1), h_grid.reshape(-1), w_grid.reshape(-1)), dim=1
            )
            pos_list.append(pos)

        return pos_list

    @staticmethod
    def preprocess_input(
        mm_inputs: List[MultimodalInput],
        vit_config: VitConfig,
        processor,
    ):
        assert len(mm_inputs) == 1
        mm_input = mm_inputs[0]
        mm_type = mm_input.mm_type
        if mm_type == MMUrlType.DEFAULT or mm_type == MMUrlType.IMAGE:
            tags = {"model": "qwen2_vl", "mm_type": "image"}
            with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_FETCH_RT_US_METRIC, tags):
                data = get_bytes_io_from_url(
                    mm_input.url,
                    vit_config.download_headers,
                    max_file_size_kb=vit_config.mm_image_max_file_size_kb,
                )
            data = Qwen2_VLImageEmbedding.load_image(
                data,
                mm_input.mm_preprocess_config,
                vit_metrics_tags=tags,
            )
            with vit_preprocess_timer(
                GaugeMetrics.VIT_IMAGE_PROCESSOR_RT_US_METRIC, tags
            ):
                res = processor(images=data, videos=None, return_tensors="pt")
            return res["pixel_values"], res["image_grid_thw"]
        elif mm_type == MMUrlType.VIDEO:
            tags = {"model": "qwen2_vl", "mm_type": "video"}
            with vit_preprocess_timer(GaugeMetrics.VIT_IMAGE_FETCH_RT_US_METRIC, tags):
                data = get_bytes_io_from_url(
                    mm_input.url,
                    vit_config.download_headers,
                    max_file_size_kb=vit_config.mm_video_max_file_size_kb,
                )
            data = Qwen2_VLImageEmbedding.load_video(
                data,
                mm_input.mm_preprocess_config,
                vit_metrics_tags=tags,
            )
            with vit_preprocess_timer(
                GaugeMetrics.VIT_IMAGE_PROCESSOR_RT_US_METRIC, tags
            ):
                res = processor(images=None, videos=data, return_tensors="pt")
            return res["pixel_values_videos"], res["video_grid_thw"]
        else:
            raise ValueError(f"unknown mm url type: {mm_type}")

    def get_preprocess_params(self):
        return {
            "processor": self.image_processor,
        }

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        pixel_values = data[0].to(self._device).to(self._data_type)
        grid_thw = data[1].to(self._device)
        embeddings = self.visual(pixel_values, grid_thw=grid_thw).to(self._device)
        pos_id = self.get_position_ids(grid_thw)[0]
        return embeddings, pos_id


class Qwen2_VLMixin(BaseMultiModalMixin):
    _new_vision_embedding = Qwen2_VLImageEmbedding
    _new_vision_prefix = "visual."

    @classmethod
    def from_new_loader(
        cls,
        compute_dtype,
        device,
        mm_related_params,
        load_method,
        vit_config,
        ckpt_path,
    ):
        from rtp_llm.models_py.new_models.qwen_service_vision import load_service_vision

        # Subclasses with a different tower must opt in explicitly.
        cls_dict = cls.__dict__
        embedding = (
            cls_dict["_new_vision_embedding"]
            if "_new_vision_embedding" in cls_dict
            else None
        )
        if embedding is None:
            raise NotImplementedError(
                f"{cls.__name__} has no direct visual weight owner"
            )
        result = cls.__new__(cls)
        result.compute_dtype = compute_dtype
        result.mm_related_params = mm_related_params
        result.load_method = load_method
        result.vit_config = vit_config
        result.ckpt_path = ckpt_path
        kwargs = {"share_memory": False} if embedding is Qwen2_VLImageEmbedding else {}
        # Use the same processor, model, dtype and non-persistent rotary buffers
        # as the service. Construct only one tower; do not initialize a legacy loader.
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(compute_dtype)
            with torch.device("cpu"):
                result.mm_part = embedding(mm_related_params, **kwargs)
        finally:
            torch.set_default_dtype(previous)
        result.mm_part.prepare_newloader_runtime_buffers(device)
        load_service_vision(
            result.mm_part.visual,
            ckpt_path,
            compute_dtype,
            device,
            load_method,
            prefix=cls._new_vision_prefix,
        )
        result._patch_vit_attention_linears()
        return result

    def _patch_vit_attention_linears(self) -> None:
        pass

    def _init_multimodal(self):
        self.mm_part = Qwen2_VLImageEmbedding(self.mm_related_params)
        self.mm_related_params.vit_weights = Qwen2_VLVitWeight(
            {"vit": self.mm_part.visual}
        )

    @classmethod
    def _get_mm_module(cls, mm_related_params: VitParameters, vit_config: VitConfig):
        return Qwen2_VLImageEmbedding(mm_related_params).visual


register_multimodal_mixin(["qwen2_vl"], Qwen2_VLMixin)
