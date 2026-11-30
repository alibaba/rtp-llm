"""In-process Qwen3.8 image preparation from encoded bytes to CPU tensors."""

from functools import lru_cache
from pathlib import Path
import sys

from PIL import Image
from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def load_extension():
    # Import registers the native image decoder with Torch's dispatcher.
    import torchvision.io  # noqa: F401

    return load(
        name="mi308x_qwen_image_preprocess",
        sources=[
            str(Path(__file__).with_name(f"{name}.cpp"))
            for name in ("qwen_image_preprocess", "forward_workers")
        ],
        extra_cflags=["-O3"],
        extra_ldflags=["-ldl"] if sys.platform.startswith("linux") else [],
        with_cuda=False,
    )


def create_worker_pool(processor, workers, max_queued):
    """Read preprocessing parameters from the same image processor as RTP."""
    if not all(
        getattr(processor, name, False)
        for name in ("do_resize", "do_rescale", "do_normalize")
    ):
        raise ValueError("the C++ Qwen worker requires resize, rescale and normalize")
    if processor.resample != Image.Resampling.BICUBIC:
        raise ValueError("the C++ Qwen worker requires bicubic resize")
    return load_extension().WorkerPool(
        workers,
        max_queued,
        processor.patch_size,
        processor.temporal_patch_size,
        processor.merge_size,
        processor.size["shortest_edge"],
        processor.size["longest_edge"],
        processor.rescale_factor,
        processor.image_mean,
        processor.image_std,
    )
