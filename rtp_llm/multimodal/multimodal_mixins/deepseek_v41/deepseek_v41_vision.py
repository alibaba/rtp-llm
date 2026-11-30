"""V4.1 ViT/aligner adapter with row-major image spans and three delimiters."""

import hashlib
import json
import logging
import os
import sys
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from functools import partial
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.metrics import AccMetrics, GaugeMetrics
from rtp_llm.models_py.modules.dsv41.vision_preprocess_tables import (
    ResizeTables,
    is_supported_shape,
    prepare_resize_tables,
)
from rtp_llm.multimodal.media_network import accepts_source_bytes
from rtp_llm.multimodal.mm_error_messages import MMErr, media_error_detail
from rtp_llm.multimodal.mm_preprocess_result import (
    ImageSourceIdentity,
    MMPreprocessResult,
    is_single_image_input,
)
from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_v41_processor import (
    _METRIC_TAGS,
    V41ImageProcessorConfig,
    _preprocess_rgb_on_device,
    _rgb_tensor,
    image_download_deadline,
    load_image_source,
    num_image_tokens,
    plan_image_grid,
    preprocess_image,
)
from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_vision import (
    Aligner,
    Attention,
    RMSNorm,
    ViT,
    _vision_cos_sin,
)
from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.gpu_input_transfer import (
    RGBBatchUploader,
    UploadedImage,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    MMWorkEstimate,
    MultiModalEmbeddingInterface,
)
from rtp_llm.multimodal.preprocess_ipc import (
    pack_preprocess_tensors,
    packed_preprocess_enabled,
)
from rtp_llm.multimodal.vit_metrics import (
    VIT_PHASE_METRICS,
    record_vit_preprocess_value,
    report_vit_phase,
    vit_preprocess_timer,
)
from rtp_llm.telemetry import vit_media
from rtp_llm.utils.base_model_datatypes import MMUrlType


@dataclass(frozen=True)
class _DecodedImage:
    """CPU-only result of the generic media decoder inside the ViT backend."""

    rgb: torch.Tensor
    resize_tables: ResizeTables | None = None


@dataclass(frozen=True)
class _PreparedVisionItem:
    batch: object
    index: int
    original: object


class _PreparedVisionBatch:
    def __init__(self, data_list, *, lead=None, remote=None):
        self.lead = lead
        self.remote = remote
        self.data_list = [
            _PreparedVisionItem(weakref.ref(self), i, data)
            for i, data in enumerate(data_list)
        ]

    def wait(self):
        # Staging completion is consumed by the encoder's CUDA stream events.
        pass

    def close(self):
        remote, self.remote = self.remote, None
        self.lead = None
        self.data_list.clear()
        if remote is not None:
            remote.close()


def _pack_preprocessed_images(images):
    # Pack one worker result, then restore the RGB/resize-table or CPU-patch
    # views in the order expected by the embedding stage.
    tensors = []
    for image in images:
        if isinstance(image, _RuntimeImage):
            tensors.append(image.patches)
            continue
        tables = image.resize_tables
        tensors.append(image.rgb)
        if tables.horizontal is not None:
            tensors.extend(tables.horizontal)
        if tables.vertical is not None:
            tensors.extend(tables.vertical)
        tensors.append(tables.normalization)

    packed = iter(pack_preprocess_tensors(tensors))
    results = []
    for image in images:
        if isinstance(image, _RuntimeImage):
            results.append(replace(image, patches=next(packed)))
            continue
        tables = image.resize_tables
        rgb = next(packed)
        horizontal = (
            (next(packed), next(packed)) if tables.horizontal is not None else None
        )
        vertical = (next(packed), next(packed)) if tables.vertical is not None else None
        results.append(
            _DecodedImage(
                rgb,
                replace(
                    tables,
                    horizontal=horizontal,
                    vertical=vertical,
                    normalization=next(packed),
                ),
            )
        )
    return results


@dataclass(frozen=True)
class _RuntimeImage:
    """Backend-only patches and grid consumed by V4.1 ViT/aligner."""

    patches: torch.Tensor
    n_vit_h: int
    n_vit_w: int


def _patch_kpad_width(k):
    """Round the patch-projection K up to 64-column alignment (588 -> 640)."""
    return (k + 63) // 64 * 64


def _balsq_chunk_count(count):
    """Use two balanced chunks up to 45 images, three above; keep tiny batches whole."""
    if count < 8:
        return 1
    return 2 if count <= 45 else 3


def _balsq_partition(sizes, chunks):
    """Balance sum(s^2) (attention cost) across K serial chunks.

    Sort images by patch count descending, greedily assign each to the chunk
    with the smallest current sum of squared lengths, then restore original
    image order within each chunk. Deterministic; ties keep the lower chunk
    index, matching the validated reference implementation.

    Two chunks use a 60/40 squared-length split; larger counts use greedy balancing.
    """
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    if chunks == 2:
        target = 0.6 * sum(s * s for s in sizes)
        load = [0, 0]
        parts = [[], []]
        for i in order:
            chosen = 0 if load[0] < target else 1
            parts[chosen].append(i)
            load[chosen] += sizes[i] * sizes[i]
        return [sorted(part) for part in parts if part]
    load = [0] * chunks
    parts = [[] for _ in range(chunks)]
    for i in order:
        chosen = min(range(chunks), key=lambda c: load[c])
        parts[chosen].append(i)
        load[chosen] += sizes[i] * sizes[i]
    return [sorted(part) for part in parts if part]


def _ds_sub_chunks(plan):
    """Flatten budget-chunk partitions into pipelined execution order.

    Each entry is (global_image_indices, grids). Indices keep the original
    image order within a chunk and the concatenation is a permutation of all
    image positions; the scheduler places outputs back by these indices.
    """
    sub_chunks = []
    for offset, _end, grids, _work, partitions in plan:
        for indices in partitions:
            sub_chunks.append(
                ([offset + i for i in indices], [grids[i] for i in indices])
            )
    return sub_chunks


class V41VisionAttention(Attention):
    def __init__(self, config):
        super().__init__(config)
        self._attention_backend = os.environ.get("V41_VISION_ATTN_BACKEND", "fa4")
        if self._attention_backend not in ("sdpa", "fa4"):
            raise ValueError("V41_VISION_ATTN_BACKEND must be sdpa or fa4")

    def _attention(self, q, k, v):
        if self._attention_backend == "fa4":
            from rtp_llm.models_py.modules.dsv41.vision_attention import (
                apply_vision_fa4,
            )

            result = apply_vision_fa4(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))
            if result is not None:
                return result.squeeze(0)
        return super()._attention(q, k, v)

    def _apply_packed_rotary(self, q, k, cos, sin):
        from .packed_rotary import apply_packed_vision_qk_rope

        return apply_packed_vision_qk_rope(q, k, cos, sin)

    def _apply_rotary(self, q, k, cos, sin):
        if q.is_cuda and not torch.is_grad_enabled():
            from rtp_llm.models_py.modules.dsv41._vision_rope_triton import (
                apply_vision_qk_rope,
            )

            result = apply_vision_qk_rope(q, k, cos, sin)
            if result is not None:
                return result
        return super()._apply_rotary(q, k, cos, sin)


def _executor_isolation_enabled():
    """Run GPU preparation and execution in a persistent child when enabled."""
    return os.environ.get("V41_VISION_EXECUTOR_ISOLATION", "0") == "1"


class DeepSeekV41VisionEmbedding(nn.Module, MultiModalEmbeddingInterface):
    strict_work_budget = True
    supports_inspection_sources = True
    # Bounded per-shape DS chunk-graph cache (bounded CUDA graphs).
    _DS_GRAPH_MAX_ENTRIES = 8
    _DS_GRAPH_MAX_BYTES = 8 * 1024**3

    def __init__(
        self,
        config,
        *,
        device=None,
        max_batch_images=sys.maxsize,
        batch_max_bytes=0,
        graph_max_entries=4,
        graph_max_bytes=0,
        cache_reserved_bytes=2 * 1024**3,
    ):
        super().__init__()
        self.processor_config = V41ImageProcessorConfig.from_model_config(config)
        self._model_config = config
        # CPU workers decode RGB; the GPU owner transforms and packs images.
        # Existing MMScheduler owns cross-request admission and cancellation.
        self._rgb_uploader = None
        self._ds_streams = None
        self._xbatch_stream = None
        self._ds_graph_cache = None
        self._ds_graph_failed = None
        if max_batch_images < 1:
            raise ValueError("V4.1 packed image budget must be positive")
        if (
            min(
                batch_max_bytes,
                graph_max_entries,
                graph_max_bytes,
                cache_reserved_bytes,
            )
            < 0
        ):
            raise ValueError("V4.1 resource budgets must be nonnegative")
        self._packed_max_images = max_batch_images
        self._batch_max_bytes = batch_max_bytes
        self._graph_max_bytes = graph_max_bytes
        self._cache_reserved_bytes = cache_reserved_bytes
        self._resource_budget = None
        self._resource_lock = threading.Lock()
        self._staging_max_bytes = 4 * 1024**3
        params = config.vision_parameters()
        # Conservative live intermediates for packed projection, QKV/rotary,
        # residuals and FFN, plus input patches. Backend scratch varies; this is
        # admission estimation, not a promise that CUDA allocations cannot fail.
        self._workspace_per_patch = 2 * (
            3 * params["vision_patch_size"] ** 2
            + 16 * params["vision_dim"]
            + 6 * params["vision_inter_dim"]
        )
        self._packed_stats_lock = threading.Lock()
        self._packed_batch_histogram = {}
        from .packed_graph import PackedVisionGraph

        self._packed_graph = PackedVisionGraph(
            self._packed_max_images,
            max_entries=graph_max_entries,
            max_bytes=graph_max_bytes,
        )
        self.vision = ViT(config.vision_parameters(), attention_cls=V41VisionAttention)
        self.aligner = Aligner(config.vision_parameters())
        hidden_size = config.text["hidden_size"]
        self.image_start = nn.Parameter(torch.empty(hidden_size))
        self.image_newline = nn.Parameter(torch.empty(hidden_size))
        self.image_end = nn.Parameter(torch.empty(hidden_size))
        self.to(device=device, dtype=torch.bfloat16)
        # Spawn accepts a plain-data spec; the weight loader binds its checkpoint
        # only after successfully installing the corresponding parent weights.
        self._isolated_executor = None
        self._iso_start_lock = threading.RLock()
        self._execution_stats = dict(
            isolated_batches=0, isolation_fallbacks=0, staged_batches=0, graph_batches=0
        )
        self._iso_failed_at = 0.0
        self._last_iso_ipc = None
        self._iso_checkpoint = None
        self._iso_spec = dict(
            vision_params=dict(params),
            processor=dict(
                patch_size=self.processor_config.vision_patch_size,
                downsample_ratio=self.processor_config.vision_downsample_ratio,
                max_image_tokens=self.processor_config.vision_max_n_token,
                min_pixels=self.processor_config.vision_min_pixels,
            ),
            hidden_size=hidden_size,
            device=str(self._device),
            ctor_kwargs=dict(
                max_batch_images=max_batch_images,
                batch_max_bytes=batch_max_bytes,
                graph_max_entries=graph_max_entries,
                graph_max_bytes=graph_max_bytes,
                cache_reserved_bytes=cache_reserved_bytes,
            ),
        )

    def _apply(self, fn, recurse=True):
        if getattr(self, "_isolated_executor", None) is not None:
            self.close_embedding_executor()
        graph = getattr(self, "_packed_graph", None)
        if graph is not None:
            graph.clear()
        self._resource_budget = None
        self._rgb_uploader = None
        self._ds_streams = None
        self._xbatch_stream = None
        self._ds_graph_clear()
        return super()._apply(fn, recurse=recurse)

    def load_state_dict(self, *args, **kwargs):
        # Weight reload requires the same quiescent model lifecycle as before.
        # No old-address graph or pending job may survive replacement weights.
        self.close_embedding_executor()
        self._iso_checkpoint = None
        if self._packed_graph is not None:
            self._packed_graph.clear()
        self._ds_graph_clear()
        self._resource_budget = None
        self._restore_patch_embed_k()
        result = super().load_state_dict(*args, **kwargs)
        self._pad_patch_embed_k()
        self._apply_weight_nn_layout()
        if self._device.type == "cuda":
            from rtp_llm.models_py.modules.dsv41.vision_preprocess_triton import (
                warmup_preprocess,
            )

            warmup_preprocess(
                self._device, patch_size=self.processor_config.vision_patch_size
            )
            self._warmup_packed_kernels()
        return result

    def _natural_patch_k(self):
        return 3 * self.processor_config.vision_patch_size**2

    def _patch_row_width(self):
        """GEMM input row width: the (possibly K-padded) projection weight K.

        Derived from the installed weight shape, not the live env: the shared
        patch buffer, the DS/xbatch staging buffers and the packed row reuse
        must always match the weight the GEMM will actually run against.
        """
        natural = self._natural_patch_k()
        width = self.vision.patch_embed.proj.weight.shape[1]
        return width if width > natural else natural

    def _restore_patch_embed_k(self):
        # Narrow a previously K-padded weight back to the checkpoint layout so
        # a strict reload matches shapes; padding is re-applied after loading.
        proj = self.vision.patch_embed.proj
        natural = self._natural_patch_k()
        weight = proj.weight
        if not weight.is_meta and weight.shape[1] != natural:
            proj.weight = nn.Parameter(
                weight[:, :natural].clone(), requires_grad=weight.requires_grad
            )

    def _pad_patch_embed_k(self):
        """Zero-pad patch-projection weights to 64-aligned K at load time.

        Changing the GEMM kernel can change BF16 rounding. Checkpoint files are
        unchanged; strict reload restores the original shape before loading."""
        proj = self.vision.patch_embed.proj
        weight = proj.weight
        natural = self._natural_patch_k()
        if (
            weight.is_meta
            or weight.shape[1] != natural
            or not weight.is_floating_point()
        ):
            return
        width = _patch_kpad_width(natural)
        if width == natural:
            return
        proj.weight = nn.Parameter(
            F.pad(weight, (0, width - natural)), requires_grad=weight.requires_grad
        )

    def _apply_weight_nn_layout(self):
        """Build non-persistent transposed weights after each checkpoint load."""
        for block in self.vision.blocks:
            attn, mlp = block.attn, block.mlp
            for module, name, linear in (
                (attn, "_nn_wqkv", attn.wqkv),
                (attn, "_nn_wo", attn.wo),
                (mlp, "_nn_w2", mlp.w2),
            ):
                # Only modules that registered the buffer participate; foreign
                # attention/MLP classes keep their shipped forward untouched.
                if name not in getattr(module, "_buffers", {}):
                    continue
                weight = linear.weight
                if not weight.is_meta and weight.is_floating_point():
                    setattr(module, name, weight.detach().t().contiguous())
                else:
                    setattr(module, name, None)

    @torch.inference_mode()
    def _warmup_packed_kernels(self):
        """Warm native packed kernels before accepting requests."""
        from rtp_llm.models_py.modules.dsv41._vision_rope_triton import (
            apply_vision_qk_rope,
        )
        from rtp_llm.models_py.modules.dsv41.vision_residual_add import (
            apply_vision_residual_rmsnorm,
        )
        from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

        if (
            not self.vision.blocks
            or torch.cuda.get_device_capability(self._device)[0] != 10
        ):
            return
        block = self.vision.blocks[0]
        if (block.attn.n_heads, block.attn.head_dim) != (16, 64):
            return
        with cuda_graph_gate.operation(), torch.cuda.device(self._device):
            qkv = torch.zeros(8, 3072, device=self._device, dtype=torch.bfloat16)
            q, k, _ = [part.view(8, 16, 64) for part in qkv.chunk(3, -1)]
            cos = torch.ones(8, 1, 32, device=self._device)
            sin = torch.zeros_like(cos)
            apply_vision_qk_rope(q, k, cos, sin)
            x = torch.zeros(8, 1024, device=self._device, dtype=torch.bfloat16)
            apply_vision_residual_rmsnorm(x, x, block.norm1.weight, block.norm1.eps)
            if block.attn._attention_backend == "fa4":
                from rtp_llm.models_py.modules.dsv41.vision_attention import (
                    warmup_vision_fa4_varlen,
                )

                warmup_vision_fa4_varlen(self._device)
            torch.cuda.current_stream().synchronize()

    def _resolve_resource_budget(self):
        with self._resource_lock:
            if self._resource_budget is not None:
                return self._resource_budget
            if self._device.type == "cuda":
                from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

                with cuda_graph_gate.operation():
                    free, _ = torch.cuda.mem_get_info(self._device)
                self._staging_max_bytes = min(
                    4 * 1024**3, max(16 * 1024**2, free // 16)
                )
                # Resolve once AFTER weights are loaded. Reserve both current
                # and prefetched RGB, result cache, and 10% free-memory headroom.
                available = free - max(free // 10, 1024**3)
                available -= 2 * self._staging_max_bytes + self._cache_reserved_bytes
                if available <= 0:
                    raise RuntimeError(
                        "insufficient free memory for ViT resource budgets"
                    )
            else:
                # CPU/meta inspection does not initialize a CUDA context.
                available = 64 * 1024**3
            graph_bytes = self._graph_max_bytes or available // 2
            if self._packed_graph is None or not self._packed_graph.max_entries:
                graph_bytes = 0
            batch_bytes = self._batch_max_bytes or (available - graph_bytes)
            if batch_bytes <= 0 or batch_bytes + graph_bytes > available:
                raise ValueError("ViT batch and graph budgets exceed available memory")
            if self._packed_graph is not None:
                self._packed_graph.max_bytes = graph_bytes
            self._resource_budget = MMWorkEstimate(
                estimated_workspace_bytes=batch_bytes
            )
            logging.info(
                "V4.1 resources: image_cap=%d workspace_bytes=%d graph_bytes=%d "
                "graph_entries=%d staging_bytes_per_batch=%d",
                self._packed_max_images,
                batch_bytes,
                graph_bytes,
                self._packed_graph.max_entries if self._packed_graph else 0,
                self._staging_max_bytes,
            )
            return self._resource_budget

    def _graph_context(self):
        return tuple(
            getattr(block.attn, "_attention_backend", "sdpa")
            for block in self.vision.blocks
        ) + (
            self.training,
            "residual_rmsnorm_r4_bf16",
            "quack_concat",
            "batched_merger_nn_kpad",
        )

    def _forward_packed(
        self, patches, grids, *, rotary=None, cu_seqlens=None, merger_meta=None
    ):
        from .packed_vision import forward_packed

        return forward_packed(
            self.vision,
            self.aligner,
            patches,
            grids,
            rotary=rotary,
            cu_seqlens=cu_seqlens,
            merger_meta=merger_meta,
        )

    def _prepare_graph_forward(self, grids):
        # Own each table, including when >32 distinct geometries evict the
        # global rotary LRU. Replay must never reference an evicted allocation.
        rotary = [
            _vision_cos_sin(
                h, w, self.vision.rope_dim, self.vision.rope_theta, str(self._device)
            )
            for h, w in grids
        ]
        from .packed_vision import prepare_fa4_cu_seqlens

        cu_seqlens = None
        if (
            self.vision.blocks
            and self.vision.blocks[0].attn._attention_backend == "fa4"
        ):
            cu_seqlens = prepare_fa4_cu_seqlens(grids, self._device)
        # Build the merger meta table here, OUTSIDE capture: an H2D tensor
        # construction inside the graph would bake a host pointer into replay.
        from rtp_llm.models_py.modules.dsv41.vision_merger_pack_triton import (
            merger_meta as build_merger_meta,
        )

        merger_meta = build_merger_meta(
            grids, self._device, self.aligner.downsample_ratio
        )
        forward = partial(
            self._forward_packed,
            rotary=rotary,
            cu_seqlens=cu_seqlens,
            merger_meta=merger_meta,
        )
        # Conservative per-entry charge even for tables shared with other keys.
        forward.graph_owned_bytes = sum(
            tensor.numel() * tensor.element_size() for pair in rotary for tensor in pair
        )
        if cu_seqlens is not None:
            forward.graph_owned_bytes += cu_seqlens.numel() * cu_seqlens.element_size()
        if merger_meta is not None:
            forward.graph_owned_bytes += (
                merger_meta.numel() * merger_meta.element_size()
            )
        return forward

    def run_embedding_idle_work(self):
        if self._packed_graph is None or self.training or self._device.type != "cuda":
            return False
        return self._packed_graph.build_one(
            self._forward_packed,
            context=self._graph_context(),
            prepare_forward=self._prepare_graph_forward,
        )

    @property
    def _device(self):
        return self.image_start.device

    @property
    def _data_type(self):
        return self.image_start.dtype

    @classmethod
    def from_model_weights(cls, config, global_weights):
        """Bind the framework-installed vision tensors without duplicate allocation."""
        with torch.device("meta"):
            model = cls(config, device="meta")
        model.requires_grad_(False)
        expected = model.state_dict()
        state = {}
        for name in expected:
            state[name] = global_weights["v41." + name]
            if (
                "norm" in name
                and name.endswith("weight")
                and state[name].dtype != torch.bfloat16
            ):
                raise ValueError(
                    "FlashInfer vision norm weights must be loaded as BF16"
                )
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()

    def load_checkpoint(self, checkpoint: str | Path) -> dict[str, int]:
        """Load real vision tensors into the selected backend's parameter dtype."""
        from safetensors import safe_open

        checkpoint = Path(checkpoint)
        with (checkpoint / "model.safetensors.index.json").open(
            encoding="utf-8"
        ) as reader:
            mapping = json.load(reader)["weight_map"]
        required = set(self.state_dict())
        state = {}
        for shard in sorted({mapping[name] for name in required}):
            with safe_open(checkpoint / shard, framework="pt", device="cpu") as tensors:
                for name in sorted(required):
                    if mapping[name] == shard:
                        state[name] = tensors.get_tensor(name)
        self.load_state_dict(state, strict=True)
        self.set_executor_checkpoint(checkpoint)
        norms = [
            module for module in self.vision.modules() if isinstance(module, RMSNorm)
        ]
        return {
            "weight_tensors": len(required),
            "fp32_norm_tensors": sum(m.weight.dtype == torch.float32 for m in norms),
            "bf16_norm_tensors": sum(m.weight.dtype == torch.bfloat16 for m in norms),
        }

    @torch.inference_mode()
    def encode_image(self, image: _RuntimeImage) -> torch.Tensor:
        vit_h, vit_w = image.n_vit_h, image.n_vit_w
        patches = image.patches.to(device=self._device, dtype=self._data_type)
        aligned = self.aligner(self.vision(patches, vit_h, vit_w), vit_h, vit_w)
        return self._assemble_image_span(aligned, image)

    def _assemble_image_span(self, aligned, image):
        ratio = self.processor_config.vision_downsample_ratio
        llm_h = (image.n_vit_h + ratio - 1) // ratio
        llm_w = (image.n_vit_w + ratio - 1) // ratio
        return self._assemble_canonical_span(aligned, llm_h, llm_w)

    def _assemble_canonical_span(self, aligned, llm_h, llm_w):
        hidden = self.image_start.numel()
        # Static slices avoid CUDA nonzero and its device-to-host synchronization.
        result = self.image_start.new_empty((num_image_tokens(llm_h, llm_w), hidden))
        result[0].copy_(self.image_start)
        result[-1].copy_(self.image_end)
        rows = result[1:-1].view(llm_h, llm_w + 1, hidden)
        rows[:, :llm_w].copy_(aligned.view(llm_h, llm_w, hidden))
        rows[:, llm_w].copy_(self.image_newline)
        return result

    def estimate_work(self, data, mm_type=None):
        data = self._image_group(data)
        grids = [self._vit_grid(image) for image in data]
        sizes = [height * width for height, width in grids]
        ratio = self.processor_config.vision_downsample_ratio
        output_tokens = sum(
            num_image_tokens((h + ratio - 1) // ratio, (w + ratio - 1) // ratio)
            for h, w in grids
        )
        rgb_bytes = sum(
            image.rgb.numel() * image.rgb.element_size()
            for image in data
            if isinstance(image, (_DecodedImage, UploadedImage))
        )
        return MMWorkEstimate(
            input_patches=sum(sizes),
            output_tokens=output_tokens,
            estimated_workspace_bytes=(
                sum(sizes) * self._workspace_per_patch
                + rgb_bytes
                + output_tokens * self.image_start.numel() * 2 * 4
            ),
            max_attention_segment=max(sizes, default=0),
            attention_work=sum(size * size for size in sizes),
        )

    def get_batch_work_budget(self, max_batch_media):
        return self._resolve_resource_budget()

    def packed_forward_stats(self):
        with self._packed_stats_lock:
            return {
                "enabled": True,
                "stats_enabled": True,
                "image_batch_histogram": dict(self._packed_batch_histogram),
            }

    def packed_graph_stats(self):
        if self._packed_graph is None:
            return {"enabled": False, "captures": 0, "replays": 0, "eager": 0}
        return {
            "enabled": self._packed_graph.max_entries > 0,
            **self._packed_graph.stats(),
        }

    def input_transfer_stats(self):
        if self._rgb_uploader is None:
            return {"batches": 0, "bytes": 0, "budget_fallbacks": 0}
        return self._rgb_uploader.stats()

    def validate_prepared_images(self, records):
        """Validate legacy frontend patches before any GPU work is admitted."""
        processor = self.processor_config
        config = self._model_config
        # Schema v1 hashes all fields of the original frontend processor config.
        legacy_config = {
            **asdict(processor),
            "vision_max_wh_ratio": config.vision.get("max_wh_ratio"),
            "image_token_id": config.image_token_id,
            "vocab_size": config.text["vocab_size"],
            "max_seq_len": config.text["max_position_embeddings"],
        }
        identity = hashlib.sha256(
            json.dumps(legacy_config, sort_keys=True).encode()
        ).hexdigest()
        images = []
        previous_end = 0
        for record in records:
            height, width = record["n_vit_h"], record["n_vit_w"]
            if (
                type(height) is not int
                or type(width) is not int
                or min(height, width) <= 0
            ):
                raise ValueError("V4.1 image grid must contain positive integers")
            ratio = processor.vision_downsample_ratio
            rows, columns = (height + ratio - 1) // ratio, (width + ratio - 1) // ratio
            if num_image_tokens(rows, columns) > processor.vision_max_n_token:
                raise ValueError("V4.1 image exceeds the configured token limit")
            patch_size = processor.vision_patch_size
            patches = record["patches"]
            if (
                record["processor_identity"] != identity
                or not isinstance(patches, torch.Tensor)
                or patches.dtype != torch.bfloat16
                or tuple(patches.shape) != (height * width, 3, patch_size, patch_size)
            ):
                raise ValueError("Invalid V4.1 prepared patches or processor identity")
            # Wire types are START, PATCH, NEW_LINE, END (0 through 3).
            expected_types = [0] + ([1] * columns + [2]) * rows + [3]
            types = record["types"]
            start = record["start"]
            if (
                not isinstance(types, torch.Tensor)
                or types.device.type != "cpu"
                or types.ndim != 1
                or types.dtype not in (torch.int32, torch.int64)
                or types.tolist() != expected_types
                or type(start) is not int
                or start < previous_end
            ):
                raise ValueError("Invalid V4.1 prepared image token types or span")
            previous_end = start + len(expected_types)
            images.append(_RuntimeImage(patches, height, width))
        return images

    def prepare_embedding_batch(self, data_list, mm_types):
        if _executor_isolation_enabled() and self._device.type == "cuda":
            remote = self._prepare_isolated_batch(data_list, mm_types)
            if remote is not None:
                return _PreparedVisionBatch(data_list, remote=remote)
        lead = self.stage_next_batch(data_list, mm_types)
        if lead is not None:
            self._execution_stats["staged_batches"] += 1
            return _PreparedVisionBatch(data_list, lead=lead)
        if self._device.type != "cuda":
            return None
        if len(data_list) != len(mm_types) or any(
            t != MMUrlType.IMAGE for t in mm_types
        ):
            raise ValueError("V4.1 staging requires matching IMAGE inputs")
        groups = [self._image_group(data) for data in data_list]
        if not all(
            isinstance(image, _DecodedImage) for group in groups for image in group
        ):
            return None
        self._resolve_resource_budget()
        if self._rgb_uploader is None:
            self._rgb_uploader = RGBBatchUploader(self._device, self._staging_max_bytes)
        staged = self._rgb_uploader.upload(
            [[image.rgb for image in group] for group in groups],
            [isinstance(data, _DecodedImage) for data in data_list],
        )
        if staged is not None:
            for index, (original, uploaded) in enumerate(zip(groups, staged.data_list)):
                items = [
                    replace(dst, resize_tables=src.resize_tables)
                    for src, dst in zip(original, self._image_group(uploaded))
                ]
                staged.data_list[index] = (
                    items[0] if isinstance(uploaded, UploadedImage) else items
                )
        return staged

    def _packed_chunk_plan(self, images):
        """Budget-bounded chunks with length-balanced sub-partitions.

        Yields (offset, end, grids, work, partitions) per budget chunk;
        partitions index into images[offset:end] and keep original image
        order. Shared by the serial and DS-pipelined encode paths so both
        use the identical admission/chunking policy.
        """
        budget = self._resolve_resource_budget()
        estimates = [self.estimate_work(image) for image in images]
        if any(not estimate.fits_within(budget) for estimate in estimates):
            raise ValueError("V4.1 image exceeds packed workspace budget")
        offset = 0
        while offset < len(images):
            end, work = offset, MMWorkEstimate()
            while end < len(images) and end - offset < self._packed_max_images:
                candidate = work + estimates[end]
                if not candidate.fits_within(budget):
                    break
                work = candidate
                end += 1
            grids = [self._vit_grid(image) for image in images[offset:end]]
            # Length-balanced serial sub-chunks (attention cost ~ sum s^2).
            # Per-image attention is independent and row GEMMs are permutation
            # invariant, so this only changes scheduling; outputs are placed
            # back at the original image positions by the caller.
            sizes = [height * width for height, width in grids]
            chunk_count = (
                _balsq_chunk_count(end - offset) if self._device.type == "cuda" else 1
            )
            partitions = (
                _balsq_partition(sizes, chunk_count)
                if chunk_count > 1
                else [list(range(end - offset))]
            )
            yield offset, end, grids, work, partitions
            offset = end

    @torch.inference_mode()
    def encode_images_packed(self, images) -> list[torch.Tensor]:
        """Encode independent images together, preserving image and span order.

        The caller owns stream dependencies for CUDA patches and completion.
        Each bounded chunk uses the production packed ViT/aligner path and owns
        independent assembled outputs for its callers.
        """
        from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

        images = list(images)
        if not images:
            return []
        outputs = []
        for offset, end, grids, work, partitions in self._packed_chunk_plan(images):
            chunk = images[offset:end]
            with cuda_graph_gate.operation():
                patches = [
                    image.patches.to(device=self._device, dtype=self._data_type)
                    for image in chunk
                ]
            chunk_outputs = [None] * len(chunk)
            for indices in partitions:
                sub_chunk = [chunk[i] for i in indices]
                sub_grids = [grids[i] for i in indices]
                sub_patches = [patches[i] for i in indices]
                sub_bytes = (
                    work.estimated_workspace_bytes
                    if len(indices) == len(chunk)
                    else sum(
                        self.estimate_work(image).estimated_workspace_bytes
                        for image in sub_chunk
                    )
                )

                def consume(aligned, sub_chunk=sub_chunk):
                    if len(aligned) != len(sub_chunk):
                        raise RuntimeError("Packed V4.1 aligner output count mismatch")
                    return [
                        self._assemble_image_span(value, image)
                        for value, image in zip(aligned, sub_chunk)
                    ]

                if self._packed_graph is None:
                    with cuda_graph_gate.operation():
                        sub_outputs = consume(
                            self._forward_packed(sub_patches, sub_grids)
                        )
                else:
                    sub_outputs = self._packed_graph.run(
                        sub_patches,
                        sub_grids,
                        self._forward_packed,
                        consume,
                        context=self._graph_context(),
                        estimated_bytes=sub_bytes,
                    )
                for i, value in zip(indices, sub_outputs):
                    chunk_outputs[i] = value
            outputs.extend(chunk_outputs)
            with self._packed_stats_lock:
                count = len(chunk)
                self._packed_batch_histogram[count] = (
                    self._packed_batch_histogram.get(count, 0) + 1
                )
            if VIT_PHASE_METRICS:
                for unit, value in (
                    ("batch", 1),
                    ("image", count),
                    ("patch", work.input_patches),
                ):
                    report_vit_phase(
                        AccMetrics.VIT_PACKED_FORWARD_WORK_QPS_METRIC,
                        value,
                        {"unit": unit},
                    )
        return outputs

    def _ds_applies(self, images):
        """Whether the stream-pipelined (DS) encode form applies to a batch.

        Requires decoded RGB inputs (the GPU preprocess path), CUDA inference
        and enough images for >= 2 scheduled chunks; anything else keeps the
        serial path (including its graph replay policy) unchanged.
        """
        return (
            not self.training
            and self._device.type == "cuda"
            and len(images) >= 2
            and all(
                isinstance(image, (_DecodedImage, UploadedImage)) for image in images
            )
            and (
                _balsq_chunk_count(len(images)) > 1
                or len(images) > self._packed_max_images
            )
        )

    def _ds_prepare_tables(self, sub_chunks):
        """Per-chunk rotary / FA4 cu_seqlens / merger meta, on the current stream.

        Factored out of the DS encode so the cross-batch staging path can build
        the identical tables on its wait-free staging stream. Building them here
        (outside the side-stream forwards) avoids pageable H2D copies that would
        host-synchronize behind a pending cross-stream wait_event.
        """
        from rtp_llm.models_py.modules.dsv41.vision_merger_pack_triton import (
            merger_meta as build_merger_meta,
        )

        from .packed_vision import prepare_fa4_cu_seqlens

        device = self._device
        fa4 = (
            self.vision.blocks
            and self.vision.blocks[0].attn._attention_backend == "fa4"
        )
        prepared = []
        for _indices, grids in sub_chunks:
            rotary = [
                _vision_cos_sin(
                    h, w, self.vision.rope_dim, self.vision.rope_theta, str(device)
                )
                for h, w in grids
            ]
            cu_seqlens = prepare_fa4_cu_seqlens(grids, device) if fa4 else None
            merger_meta = build_merger_meta(
                grids, device, self.aligner.downsample_ratio
            )
            prepared.append((rotary, cu_seqlens, merger_meta))
        return prepared

    @torch.inference_mode()
    def stage_next_batch(self, data_list, mm_types):
        """Cross-batch staging: pre-upload H2D + preprocess chunk 0 of the NEXT
        batch on a dedicated wait-free staging stream, overlapping the CURRENT
        batch's ViT (continuous-serving form of the DS pipeline).

        Returns a lead handle consumed by ``batched_embedding(..., lead=handle)``,
        or None when the DS form does not apply (caller falls back to the normal
        path). Scheduling only: the same preprocess kernels and order run, just
        earlier and on another stream, so results stay bit-exact vs serial.

        The staging stream never waits on the main-stream compute tail, so its
        pageable RGB H2D does not host-stall behind in-flight ViT work. Double
        buffering is implicit: each call owns a fresh chunk-0 staging buffer whose
        lifetime is tracked with record_stream across the staging/compute streams.
        """
        if (
            self.training
            or self._device.type != "cuda"
            or len(data_list) != len(mm_types)
            or any(t != MMUrlType.IMAGE for t in mm_types)
        ):
            return None
        groups = [self._image_group(data) for data in data_list]
        flat = [image for group in groups for image in group]
        if not self._ds_applies(flat):
            return None
        plan = list(self._packed_chunk_plan(flat))
        sub_chunks = _ds_sub_chunks(plan)
        if len(sub_chunks) < 2:
            return None
        device = self._device
        s_stage = getattr(self, "_xbatch_stream", None)
        if s_stage is None or s_stage.device != device:
            s_stage = torch.cuda.Stream(device=device)
            self._xbatch_stream = s_stage
        streams = getattr(self, "_ds_streams", None)
        if streams is None or streams[0].device != device:
            streams = tuple(torch.cuda.Stream(device=device) for _ in range(3))
            self._ds_streams = streams
        patch = self.processor_config.vision_patch_size
        natural = 3 * patch * patch
        width = self._patch_row_width()
        max_rows = max(sum(h * w for h, w in grids) for _, grids in sub_chunks)
        indices0, grids0 = sub_chunks[0]
        from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

        with cuda_graph_gate.operation(), torch.cuda.stream(s_stage):
            prepared = self._ds_prepare_tables(sub_chunks)
            try:
                buffer = torch.empty(
                    max_rows, width, dtype=torch.bfloat16, device=device
                )
            except torch.cuda.OutOfMemoryError:
                return None
            if width > natural:
                # K-pad zero tail (same layout as the serial direct-write buffer).
                buffer[:, natural:].zero_()
            buffer.record_stream(s_stage)
            patches, rows = [], 0
            for i, (h, w) in zip(indices0, grids0):
                count = h * w
                out = buffer[rows : rows + count, :natural]
                rows += count
                image = self._materialize_image(flat[i], out=out)
                patches.append(image.patches)
            lead_done = torch.cuda.Event()
            lead_done.record(s_stage)
        return dict(
            plan=plan,
            sub_chunks=sub_chunks,
            prepared=prepared,
            lead_indices=indices0,
            lead_grids=grids0,
            lead_patches=patches,
            lead_buffer=buffer,
            lead_done=lead_done,
            n_images=len(flat),
        )

    @torch.inference_mode()
    def _encode_images_ds(self, images, lead=None):
        """Pipeline preprocessing, ViT and aligner over bounded balanced chunks.

        Prefer cached chunk graphs; retain eager execution when capture is busy,
        unsupported or exceeds the graph budget."""
        from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

        from .packed_vision import forward_packed_aligner, forward_packed_vit

        if lead is not None:
            plan = lead["plan"]
            sub_chunks = lead["sub_chunks"]
        else:
            plan = list(self._packed_chunk_plan(images))
            sub_chunks = _ds_sub_chunks(plan)
        if len(sub_chunks) < 2:
            # Nothing to overlap; keep the serial path and its graph policy.
            return self.encode_images_packed(self._materialize_batch([images])[0])

        device = self._device
        streams = getattr(self, "_ds_streams", None)
        if streams is None or streams[0].device != device:
            streams = tuple(torch.cuda.Stream(device=device) for _ in range(3))
            self._ds_streams = streams
        s_pre, s_comp, s_align = streams
        main = torch.cuda.current_stream(device)

        # Precompute per-chunk tables BEFORE pipelining (same policy as
        # _prepare_graph_forward). Building them inside the side-stream forwards
        # would issue pageable H2D copies that host-synchronize behind the pending
        # cross-stream wait_event, stalling CPU run-ahead and serializing the
        # pipeline. With a lead the tables were already built on the staging
        # stream; otherwise build them here on the main stream.
        if lead is not None:
            prepared = lead["prepared"]
        else:
            prepared = self._ds_prepare_tables(sub_chunks)

        outputs = self._encode_images_ds_graph(images, sub_chunks, prepared, lead)
        if outputs is not None:
            self._execution_stats["graph_batches"] += 1
            self._ds_report_stats(plan)
            return outputs
        # Capture unavailable/failed this call: fall through to eager DS.

        patch = self.processor_config.vision_patch_size
        natural = 3 * patch * patch
        width = self._patch_row_width()
        max_rows = max(sum(h * w for h, w in grids) for _, grids in sub_chunks)
        try:
            staging = [
                torch.empty(max_rows, width, dtype=torch.bfloat16, device=device)
                for _ in range(2)
            ]
        except torch.cuda.OutOfMemoryError:
            return self.encode_images_packed(self._materialize_batch([images])[0])
        if width > natural:
            # K-pad zero tail, written once on the main stream; preprocess only
            # fills the natural-K columns, so slot reuse keeps the tail zero.
            for buffer in staging:
                buffer[:, natural:].zero_()

        # Enter the side streams AFTER the staging zero-tail work above, so the
        # recorded main-stream position covers it (no reader of the tail can
        # start before the zeros land).
        s_pre.wait_stream(main)
        if lead is not None:
            # Cross-batch: compute/align enter on the staged chunk-0 completion,
            # not on the main-stream previous-batch tail (which would re-expose
            # the leading preprocess bubble). Same-stream order still serializes
            # ViT(k+1) after ViT(k); tables were built on the staging stream
            # before lead_done, so this event covers them too.
            s_comp.wait_event(lead["lead_done"])
            s_align.wait_event(lead["lead_done"])
        else:
            s_comp.wait_stream(main)
            s_align.wait_stream(main)

        outputs = [None] * len(images)
        comp_events = []
        with cuda_graph_gate.operation():
            for ci, (indices, grids) in enumerate(sub_chunks):
                rotary, cu_seqlens, merger_meta = prepared[ci]
                if lead is not None and ci == 0:
                    # Cross-batch staged chunk 0: already H2D + preprocessed on
                    # the wait-free staging stream; consume its patches/event.
                    patches = lead["lead_patches"]
                    pre_done = lead["lead_done"]
                    lead["lead_buffer"].record_stream(s_comp)
                else:
                    slot = ci % 2
                    if ci >= 2:
                        # Slot reuse: ViT(ci-2) must have consumed its patch rows.
                        s_pre.wait_event(comp_events[ci - 2])
                    buffer = staging[slot]
                    with torch.cuda.stream(s_pre):
                        buffer.record_stream(s_pre)
                        patches, rows = [], 0
                        for i, (h, w) in zip(indices, grids):
                            count = h * w
                            out = buffer[rows : rows + count, :natural]
                            rows += count
                            image = self._materialize_image(images[i], out=out)
                            patches.append(image.patches)
                        pre_done = torch.cuda.Event()
                        pre_done.record(s_pre)
                with torch.cuda.stream(s_comp):
                    s_comp.wait_event(pre_done)
                    for part in patches:
                        part.record_stream(s_comp)
                    x = forward_packed_vit(
                        self.vision,
                        patches,
                        grids,
                        rotary=rotary,
                        cu_seqlens=cu_seqlens,
                    )
                    comp_done = torch.cuda.Event()
                    comp_done.record(s_comp)
                    comp_events.append(comp_done)
                    x.record_stream(s_align)
                with torch.cuda.stream(s_align):
                    s_align.wait_event(comp_done)
                    aligned = forward_packed_aligner(
                        self.aligner, x, grids, merger_meta=merger_meta
                    )
                    if len(aligned) != len(indices):
                        raise RuntimeError("Packed V4.1 aligner output count mismatch")
                    spans = [
                        self._assemble_image_span(value, _RuntimeImage(part, h, w))
                        for value, part, (h, w) in zip(aligned, patches, grids)
                    ]
                for i, span in zip(indices, spans):
                    outputs[i] = span
            main.wait_stream(s_comp)
            main.wait_stream(s_align)
        self._ds_report_stats(plan)
        return outputs

    def _ds_report_stats(self, plan):
        for offset, end, grids, work, partitions in plan:
            with self._packed_stats_lock:
                count = end - offset
                self._packed_batch_histogram[count] = (
                    self._packed_batch_histogram.get(count, 0) + 1
                )
            if VIT_PHASE_METRICS:
                for unit, value in (
                    ("batch", 1),
                    ("image", count),
                    ("patch", work.input_patches),
                ):
                    report_vit_phase(
                        AccMetrics.VIT_PACKED_FORWARD_WORK_QPS_METRIC,
                        value,
                        {"unit": unit},
                    )

    def _ds_graph_clear(self):
        """Drop every cached DS chunk graph (weight reload / device move).

        Captured replays reference installed weights, per-chunk tables and
        static buffers; none may survive replacement. Waits for the last
        replay of each entry before releasing its private allocator pool.
        """
        cache = getattr(self, "_ds_graph_cache", None)
        if cache:
            for entry in cache.values():
                entry["done"].synchronize()
        self._ds_graph_cache = None
        self._ds_graph_failed = None

    def _ds_graph_reject(self, key):
        # Remember failed/over-budget shapes so a hostile capture does not
        # re-run its multi-pass warmup on every call (eager DS instead).
        failed = self._ds_graph_failed
        failed[key] = None
        failed.move_to_end(key)
        while len(failed) > self._DS_GRAPH_MAX_ENTRIES:
            failed.popitem(last=False)

    def _ds_graph_trim(self):
        cache = self._ds_graph_cache
        max_entries, max_bytes = self._ds_graph_limits()
        while len(cache) > 1 and (
            len(cache) > max_entries
            or sum(e["charged"] for e in cache.values()) > max_bytes
        ):
            _key, victim = cache.popitem(last=False)
            victim["done"].synchronize()

    def _ds_graph_limits(self):
        # Keep the existing topology/resource policy, including graph-disabled
        # integrated workers whose other CUDA producers do not use our gate.
        entries = self._packed_graph.max_entries if self._packed_graph else 0
        resolved_bytes = self._packed_graph.max_bytes if self._packed_graph else 0
        return min(entries, self._DS_GRAPH_MAX_ENTRIES), min(
            self._graph_max_bytes or resolved_bytes or self._DS_GRAPH_MAX_BYTES,
            self._DS_GRAPH_MAX_BYTES,
        )

    def _ds_materialize_chunk(self, images, indices, grids, buffer):
        """H2D + preprocess one chunk into (a slice view of) a patch buffer."""
        natural = self._natural_patch_k()
        patches, rows = [], 0
        for i, (h, w) in zip(indices, grids):
            count = h * w
            out = buffer[rows : rows + count, :natural]
            rows += count
            image = self._materialize_image(images[i], out=out)
            patches.append(image.patches)
        return patches

    def _ds_graph_capture(self, images, indices, grids, prepared, width, natural):
        """Capture one chunk body (ViT+aligner+assemble) into a CUDA graph.

        Follows the validated final_sweep_graph probe: dedicated static patch
        buffer (K-pad zero tail written once), eager reference run, 3 warmup
        runs on a side stream, capture, then a bit-exact replay gate against
        the reference. Returns the cache entry, or None on any failure (the
        caller falls back to the eager DS form). The entry keeps the prepared
        tables alive: replay reads their captured addresses.
        """
        from .packed_vision import forward_packed_aligner, forward_packed_vit

        device = self._device
        rows = sum(h * w for h, w in grids)
        try:
            buffer = torch.empty(rows, width, dtype=torch.bfloat16, device=device)
            if width > natural:
                buffer[:, natural:].zero_()
            patches = self._ds_materialize_chunk(images, indices, grids, buffer)
            torch.cuda.synchronize(device)
            rotary, cu_seqlens, merger_meta = prepared

            def body():
                x = forward_packed_vit(
                    self.vision,
                    patches,
                    grids,
                    rotary=rotary,
                    cu_seqlens=cu_seqlens,
                )
                aligned = forward_packed_aligner(
                    self.aligner, x, grids, merger_meta=merger_meta
                )
                if len(aligned) != len(indices):
                    raise RuntimeError("Packed V4.1 aligner output count mismatch")
                return [
                    self._assemble_image_span(value, _RuntimeImage(part, h, w))
                    for value, part, (h, w) in zip(aligned, patches, grids)
                ]

            ref = [span.clone() for span in body()]
            torch.cuda.synchronize(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    body()
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                spans = body()
            graph.replay()
            torch.cuda.synchronize(device)
            if not all(torch.equal(a, b) for a, b in zip(spans, ref)):
                return None
            done = torch.cuda.Event()
            done.record(torch.cuda.current_stream(device))
            pool = graph.pool()
            pool_bytes = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if tuple(segment.get("segment_pool_id", ())) == tuple(pool)
                and segment["device"] == device.index
            )
            table_bytes = sum(
                t.numel() * t.element_size() for pair in rotary for t in pair
            )
            if cu_seqlens is not None:
                table_bytes += cu_seqlens.numel() * cu_seqlens.element_size()
            if merger_meta is not None:
                table_bytes += merger_meta.numel() * merger_meta.element_size()
            charged = (
                buffer.numel() * buffer.element_size()
                + sum(s.numel() * s.element_size() for s in spans)
                + table_bytes
                # Without pool accounting, charge the conservative live
                # workspace estimate instead of publishing an unbounded entry.
                + (pool_bytes or rows * self._workspace_per_patch)
            )
            return dict(
                buf=buffer,
                patches=patches,
                graph=graph,
                spans=spans,
                done=done,
                rows=rows,
                charged=charged,
                prepared=prepared,
            )
        except Exception:
            logging.warning(
                "V4.1 DS chunk-graph capture failed; eager DS", exc_info=True
            )
            try:
                torch.cuda.synchronize(device)
            except Exception:
                pass
            return None

    def _encode_images_ds_graph(self, images, sub_chunks, prepared, lead):
        """Replay bounded chunk graphs with preprocessing on a separate stream.

        A staged first chunk is consumed through its completion event. Outputs
        are cloned before the next replay can reuse graph storage."""
        from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

        max_entries, max_bytes = self._ds_graph_limits()
        if not max_entries:
            return None
        device = self._device
        width = self._patch_row_width()
        natural = self._natural_patch_k()
        if self._ds_graph_cache is None:
            self._ds_graph_cache = OrderedDict()
            self._ds_graph_failed = OrderedDict()
        cache, failed = self._ds_graph_cache, self._ds_graph_failed
        keys = [
            (width, tuple(tuple(g) for g in grids), self._graph_context())
            for _indices, grids in sub_chunks
        ]
        if len(set(keys)) > max_entries:
            return None
        if any(key in failed for key in keys):
            return None
        if any(key not in cache for key in keys):
            # Capture misses need the exclusive idle capture window (same
            # discipline as the serial graph builder); a busy gate defers to
            # the eager form for this call rather than queueing ahead of work.
            with cuda_graph_gate.try_capture() as acquired:
                if not acquired:
                    return None
                for ci, (indices, grids) in enumerate(sub_chunks):
                    key = keys[ci]
                    if key in cache:
                        continue
                    entry = self._ds_graph_capture(
                        images, indices, grids, prepared[ci], width, natural
                    )
                    if entry is None or entry["charged"] > max_bytes:
                        self._ds_graph_reject(key)
                        return None
                    cache[key] = entry
                    self._ds_graph_trim()
        # Several individually admissible chunks may exceed the total budget.
        # Eviction must cause eager fallback, not a missing-key error on replay.
        for key in keys:
            if key not in cache:
                self._ds_graph_reject(key)
                return None
        entries = []
        for key in keys:
            cache.move_to_end(key)
            entries.append(cache[key])

        s_pre, s_comp = self._ds_streams[0], self._ds_streams[1]
        main = torch.cuda.current_stream(device)
        outputs = [None] * len(images)
        with cuda_graph_gate.operation():
            s_pre.wait_stream(main)
            if lead is not None:
                # Tables were built on the staging stream before lead_done;
                # compute enters on it, not on the main-stream batch tail.
                s_comp.wait_event(lead["lead_done"])
            else:
                s_comp.wait_stream(main)
            for ci, (indices, grids) in enumerate(sub_chunks):
                entry = entries[ci]
                with torch.cuda.stream(s_pre):
                    entry["buf"].record_stream(s_pre)
                    if lead is not None and ci == 0:
                        # Staged chunk 0: copy the already-preprocessed rows
                        # (incl. K-pad zero tail) into the captured buffer.
                        s_pre.wait_event(lead["lead_done"])
                        lead["lead_buffer"].record_stream(s_pre)
                        entry["buf"].copy_(lead["lead_buffer"][: entry["rows"]])
                    else:
                        self._ds_materialize_chunk(images, indices, grids, entry["buf"])
                    pre_done = torch.cuda.Event()
                    pre_done.record(s_pre)
                with torch.cuda.stream(s_comp):
                    s_comp.wait_event(pre_done)
                    entry["graph"].replay()
                    # Replay reuses the static span storage: hand the caller
                    # independently owned results (same-stream ordered).
                    spans = [span.clone() for span in entry["spans"]]
                    entry["done"].record(s_comp)
                for i, span in zip(indices, spans):
                    outputs[i] = span
            main.wait_stream(s_comp)
        return outputs

    @staticmethod
    @accepts_source_bytes
    def preprocess_input(
        mm_inputs,
        vit_config,
        *,
        processor_config,
        gpu_preprocess=True,
        capture_inspection_sources=False,
        deadline=None,
        prepared_sources=None,
    ):
        """Decode one bounded work item in MMProcessEngine's CPU executor.

        GPU mode returns owned CPU RGB plus immutable CPU resize tables.
        The tables stay with the work item through asynchronous H2D staging;
        resize, pad, normalization and patch folding
        are submitted by the GPU-owning scheduler thread.
        """
        if not mm_inputs or any(
            media.mm_type != MMUrlType.IMAGE for media in mm_inputs
        ):
            raise ValueError("V4.1 preprocessing requires non-empty IMAGE inputs")
        results = []
        inspection_sources = []
        result_bytes = 0
        source_identity = None
        capture_identity = os.environ.get(
            "MM_EMB_BENCHMARK_TIMING"
        ) == "1" and is_single_image_input(mm_inputs)
        deadline = image_download_deadline(deadline)
        for media_index, media in enumerate(mm_inputs):
            with vit_media.input_scope(media_index):
                with vit_preprocess_timer(
                    GaugeMetrics.VIT_IMAGE_FETCH_RT_US_METRIC, _METRIC_TAGS
                ):
                    if (
                        prepared_sources is not None
                        and prepared_sources[media_index] is not None
                    ):
                        payload = BytesIO(prepared_sources[media_index])
                    else:
                        payload = load_image_source(
                            media.url,
                            vit_config.download_headers,
                            max_file_size_kb=vit_config.mm_image_max_file_size_kb,
                            deadline=deadline,
                        )
                if capture_inspection_sources or capture_identity:
                    # Hash the same owned buffer passed to Image.open below. Never
                    # re-download a URL to derive identity or approve cached pixels.
                    source = payload.getvalue()
                    if capture_inspection_sources:
                        # Supplied bytes are already owned by the parent. Only
                        # locally loaded sources need to cross the return pipe.
                        inspection_sources.append(
                            None
                            if prepared_sources is not None
                            and prepared_sources[media_index] is not None
                            else source
                        )
                    if capture_identity:
                        source_identity = ImageSourceIdentity.from_bytes(source)
                try:
                    with Image.open(payload) as image:
                        config = media.mm_preprocess_config
                        grid_size = (
                            (config.width, config.height)
                            if config.width > 0 and config.height > 0
                            else image.size
                        )
                        grid = plan_image_grid(*grid_size, processor_config)
                        target_hw = grid[2:]
                        patch_size = processor_config.vision_patch_size
                        # Either grid source can exceed the GPU filter's downsampling limit.
                        if gpu_preprocess and is_supported_shape(
                            (image.height, image.width),
                            target_hw,
                            patch_size=patch_size,
                        ):
                            rgb = _rgb_tensor(image)
                            tables = prepare_resize_tables(
                                tuple(rgb.shape[:2]), target_hw, patch_size=patch_size
                            )
                            results.append(_DecodedImage(rgb, tables))
                            if VIT_PHASE_METRICS:
                                result_bytes += rgb.numel() * rgb.element_size()
                        else:
                            patches, vit_h, vit_w, _, _ = preprocess_image(
                                image, processor_config, grid=grid
                            )
                            results.append(_RuntimeImage(patches, vit_h, vit_w))
                            if VIT_PHASE_METRICS:
                                result_bytes += patches.numel() * patches.element_size()
                except OSError as error:
                    raise FtRuntimeException(
                        ExceptionType.MM_WRONG_FORMAT_ERROR,
                        f"{MMErr.IMG_OPEN}: {media_error_detail(error)}",
                    ) from error
        # Preserve the original scalar contract; existing embedding interfaces
        # already accept ordered image groups for multi-media work items.
        if VIT_PHASE_METRICS:
            record_vit_preprocess_value(
                GaugeMetrics.VIT_PREPROCESS_RESULT_BYTES_METRIC,
                result_bytes,
                {"representation": "rgb" if gpu_preprocess else "patches"},
            )
        if results and gpu_preprocess and packed_preprocess_enabled():
            results = _pack_preprocessed_images(results)
        data = results[0] if len(results) == 1 else results
        return (
            MMPreprocessResult(data, inspection_sources, source_identity)
            if capture_inspection_sources or capture_identity
            else data
        )

    def get_preprocess_params(self):
        # Picklable CPU-only values: do not pass self or CUDA state to workers.
        return {
            "processor_config": self.processor_config,
            "gpu_preprocess": self._device.type == "cuda",
        }

    def validate_inputs(self, mm_inputs):
        for media in mm_inputs:
            if media.mm_type != MMUrlType.IMAGE:
                raise ValueError("V4.1 supports IMAGE inputs only")

    def get_preprocess_params(self):
        # Picklable CPU-only values: do not pass self or CUDA state to workers.
        return {
            "processor_config": self.processor_config,
            "gpu_preprocess": self._device.type == "cuda",
        }

    def validate_inputs(self, mm_inputs):
        for media in mm_inputs:
            if media.mm_type != MMUrlType.IMAGE:
                raise ValueError("V4.1 supports IMAGE inputs only")

    @staticmethod
    def _image_group(data):
        if isinstance(data, (_DecodedImage, UploadedImage, _RuntimeImage)):
            return [data]
        return list(data)

    def _vit_grid(self, image):
        if not isinstance(image, (_DecodedImage, UploadedImage)):
            return image.n_vit_h, image.n_vit_w
        if image.resize_tables is not None:
            target_h, target_w = image.resize_tables.target_hw
        else:
            height, width = image.rgb.shape[:2]
            _, _, target_h, target_w = plan_image_grid(
                width, height, self.processor_config
            )
        patch = self.processor_config.vision_patch_size
        return target_h // patch, target_w // patch

    def _materialize_image(self, image, *, out=None):
        if not isinstance(image, (_DecodedImage, UploadedImage)):
            return image
        n_vit_h, n_vit_w = self._vit_grid(image)
        if not self.estimate_work(image).fits_within(self._resolve_resource_budget()):
            raise ValueError("V4.1 decoded image exceeds packed workspace budget")
        patch = self.processor_config.vision_patch_size
        with torch.profiler.record_function("v41_gpu_preprocess"):
            patches = _preprocess_rgb_on_device(
                image.rgb,
                (n_vit_h * patch, n_vit_w * patch),
                patch,
                self._device,
                **(
                    {"tables": image.resize_tables}
                    if image.resize_tables is not None
                    else {}
                ),
                **({"out": out} if out is not None else {}),
            )
        return _RuntimeImage(patches, n_vit_h, n_vit_w)

    def _materialize_batch(self, groups):
        """Materialize decoded images directly into a shared padded patch buffer.

        CPU and unsupported inputs retain the generic preprocessing path."""
        flat = [image for group in groups for image in group]
        if self._device.type != "cuda" or not any(
            isinstance(image, (_DecodedImage, UploadedImage)) for image in flat
        ):
            return [
                [self._materialize_image(image) for image in group] for group in groups
            ]
        patch = self.processor_config.vision_patch_size
        natural = 3 * patch * patch
        width = self._patch_row_width()
        counts = []
        for image in flat:
            if isinstance(image, (_DecodedImage, UploadedImage)):
                height, width_grid = self._vit_grid(image)
                counts.append(height * width_grid)
            else:
                counts.append(0)
        try:
            buffer = torch.empty(
                sum(counts),
                width,
                dtype=torch.bfloat16,
                device=self._device,
            )
        except torch.cuda.OutOfMemoryError:
            return [
                [self._materialize_image(image) for image in group] for group in groups
            ]
        if width > natural:
            # K-pad zero tail: written once here; preprocess only fills the
            # natural-K columns of each row (row-strided direct write).
            buffer[:, natural:].zero_()
        images, offset = [], 0
        for image, count in zip(flat, counts):
            out = buffer[offset : offset + count, :natural] if count else None
            offset += count
            images.append(self._materialize_image(image, out=out))
        result, offset = [], 0
        for group in groups:
            result.append(images[offset : offset + len(group)])
            offset += len(group)
        return result

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        images = self._image_group(data)
        if self._ds_applies(images):
            outputs = self._encode_images_ds(images)
        else:
            images = self._materialize_batch([images])[0]
            outputs = self.encode_images_packed(images)
        return (
            (
                outputs[0]
                if isinstance(data, (_DecodedImage, UploadedImage, _RuntimeImage))
                else outputs
            ),
            [],
            [],
        )

    def executor_stats(self):
        return dict(
            self._execution_stats,
            ds_streams=self._ds_streams is not None,
            graph_entries=len(self._ds_graph_cache or {}),
            graph_rejected=len(self._ds_graph_failed or {}),
        )

    def close_embedding_executor(self):
        with self._iso_start_lock:
            executor, self._isolated_executor = self._isolated_executor, None
        if executor is not None:
            executor.close()

    def set_executor_checkpoint(self, checkpoint: str | Path):
        """Bind the checkpoint that produced the currently installed weights."""
        self.close_embedding_executor()
        self._iso_checkpoint = str(Path(checkpoint).resolve())
        self._iso_failed_at = 0.0

    def _executor_failure(self):
        self._execution_stats["isolation_fallbacks"] += 1
        self._iso_failed_at = time.monotonic()
        self.close_embedding_executor()
        logging.warning(
            "ViT child failed; stopped child before in-process fallback", exc_info=True
        )

    def _prepare_isolated_batch(self, data_list, mm_types):
        if len(data_list) != len(mm_types) or any(
            t != MMUrlType.IMAGE for t in mm_types
        ):
            return None
        groups = [self._image_group(data) for data in data_list]
        payload = []
        output_tokens = 0
        for group in groups:
            items = []
            for image in group:
                if not isinstance(image, (_DecodedImage, UploadedImage)):
                    return None
                rgb = image.rgb
                if rgb.device.type != "cpu" or rgb.dtype != torch.uint8:
                    return None
                if image.resize_tables is not None:
                    target = tuple(image.resize_tables.target_hw)
                else:
                    h, w = rgb.shape[:2]
                    target = tuple(plan_image_grid(w, h, self.processor_config)[2:])
                output_tokens += self.estimate_work(image).output_tokens
                items.append((rgb, target))
            payload.append(items)
        try:
            with self._iso_start_lock:
                if self._isolated_executor is None:
                    cooldown = float(
                        os.environ.get("V41_VISION_EXECUTOR_RETRY_S", "30")
                    )
                    if (
                        time.monotonic() - self._iso_failed_at < cooldown
                        or not self._iso_checkpoint
                    ):
                        return None
                    from .vision_executor_isolation import IsolatedVisionExecutor

                    spec = dict(
                        self._iso_spec,
                        checkpoint=self._iso_checkpoint,
                        num_threads=torch.get_num_threads(),
                    )
                    spec["device"] = str(
                        torch.device(
                            "cuda",
                            (
                                self._device.index
                                if self._device.index is not None
                                else torch.cuda.current_device()
                            ),
                        )
                    )
                    self._isolated_executor = IsolatedVisionExecutor(spec)
                executor = self._isolated_executor
            return executor.prepare(
                payload, output_tokens * self.image_start.numel() * 2
            )
        except Exception:
            self._executor_failure()
            return None

    def _consume_isolated_batch(self, remote, indices, data_list):
        try:
            executor = remote.client()
            if executor is None:
                raise RuntimeError("ViT child owner was released")
            spans_per_group, ipc = executor.embed_prepared(
                remote, indices, self._device
            )
            self._last_iso_ipc = ipc
            self._execution_stats["isolated_batches"] += 1
            return [
                (
                    (
                        spans[0]
                        if isinstance(
                            data, (_DecodedImage, UploadedImage, _RuntimeImage)
                        )
                        else spans
                    ),
                    [],
                    [],
                )
                for data, spans in zip(data_list, spans_per_group)
            ]
        except Exception:
            self._executor_failure()
            return None

    def _try_isolated_batched_embedding(self, data_list, mm_types):
        remote = self._prepare_isolated_batch(data_list, mm_types)
        if remote is None:
            return None
        try:
            return self._consume_isolated_batch(
                remote, list(range(len(data_list))), data_list
            )
        finally:
            remote.close()

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, *, lead=None, **kwargs):
        prepared_input = bool(data_list) and isinstance(
            data_list[0], _PreparedVisionItem
        )
        if prepared_input:
            owner = data_list[0].batch()
            if owner is None or not all(
                isinstance(item, _PreparedVisionItem) and item.batch() is owner
                for item in data_list
            ):
                raise ValueError("prepared ViT batch owner mismatch")
            indices = [item.index for item in data_list]
            data_list = [item.original for item in data_list]
            if owner.remote is not None:
                result = self._consume_isolated_batch(owner.remote, indices, data_list)
                if result is not None:
                    return result
            elif indices == list(range(len(owner.data_list))):
                lead = owner.lead
        if len(data_list) != len(mm_types):
            raise ValueError("V4.1 batch data/type counts differ")
        if any(mm_type != MMUrlType.IMAGE for mm_type in mm_types):
            raise ValueError("V4.1 supports IMAGE inputs only")
        if (
            not prepared_input
            and lead is None
            and _executor_isolation_enabled()
            and self._device.type == "cuda"
        ):
            isolated = self._try_isolated_batched_embedding(data_list, mm_types)
            if isolated is not None:
                return isolated
        groups = [self._image_group(data) for data in data_list]
        flat = [image for group in groups for image in group]
        if self._ds_applies(flat):
            outputs = self._encode_images_ds(flat, lead=lead)
        else:
            groups = self._materialize_batch(groups)
            outputs = self.encode_images_packed(
                [image for group in groups for image in group]
            )
        if len(outputs) != sum(map(len, groups)):
            raise RuntimeError("Packed V4.1 embedding output count mismatch")
        results, offset = [], 0
        for data, group in zip(data_list, groups):
            end = offset + len(group)
            values = outputs[offset:end]
            results.append(
                (
                    (
                        values[0]
                        if isinstance(
                            data, (_DecodedImage, UploadedImage, _RuntimeImage)
                        )
                        else values
                    ),
                    [],
                    [],
                )
            )
            offset = end
        return results


__all__ = ["DeepSeekV41VisionEmbedding", "V41VisionAttention"]
