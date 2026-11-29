"""Lazily import the compiled CUDA Graph test binding staged by setup.py."""

import importlib

def load_cuda_graph_test_binding():
    try:
        binding = importlib.import_module("rtp_llm.libs.test.libtest_cuda_graph_runner")
    except ImportError as exc:
        raise ImportError(
            "libtest_cuda_graph_runner.so not found under rtp_llm/libs/test; "
            "run `python setup.py build_ext --inplace` before pytest"
        ) from exc
    return binding


class CudaGraphRunner:
    """Instantiate the native runner only after pytest marker selection.

    The CUDA Graph driver modules must remain importable on non-CUDA workers so
    pytest can deselect their H20-marked tests before execution.
    """

    def __new__(cls, *args, **kwargs):
        return load_cuda_graph_test_binding().CudaGraphRunner(*args, **kwargs)

    @staticmethod
    def topologyWidths(*args, **kwargs):
        return load_cuda_graph_test_binding().CudaGraphRunner.topologyWidths(
            *args, **kwargs
        )


__all__ = ["CudaGraphRunner", "load_cuda_graph_test_binding"]
