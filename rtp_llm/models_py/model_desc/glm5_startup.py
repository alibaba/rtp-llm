"""GLM5 participants in the shared weight/runtime startup lifecycle."""

import torch


class Glm5StartupMixin:
    audit_phase_allocator_tensors = True

    @property
    def _startup_device(self):
        return next(iter(self.weight.global_weights.values())).device

    def startup_runtime_pools(self):
        from rtp_llm.models_py.distributed import pynccl_cp

        yield from pynccl_cp.startup_runtime_pools(self._startup_device)

    def _initialize_mtp_indexer_state(self):
        if getattr(self, "_mtp_topk_buffer_spec", None) is None:
            return
        if self._mtp_shared_topk_indices is None:
            shape, device = self._mtp_topk_buffer_spec
            self._mtp_shared_topk_indices = torch.zeros(
                shape, dtype=torch.int32, device=device
            )

    def initialize_phase_runtime(self) -> None:
        self._initialize_mtp_indexer_state()
        if self.config.attn_config.is_sparse:
            from rtp_llm.models_py.modules.base.cuda.indexer_workspace import (
                _get_topk_workspace,
            )

            _get_topk_workspace(self._startup_device)

    def startup_tensors(self):
        from rtp_llm.models_py.distributed import pynccl_cp
        from rtp_llm.models_py.modules.base.cuda.indexer_workspace import (
            _persistent_topk_workspace,
        )
        from rtp_llm.utils.model_startup import iter_tensor_values

        yield from super().startup_tensors()
        workspace = _persistent_topk_workspace.get(self._startup_device)
        yield from iter_tensor_values("indexer.topk_workspace", workspace)
        yield from pynccl_cp.startup_tensors(self._startup_device)
