"""SM120 Decode dispatch using the CUDA 13 FlashInfer APIs."""

from functools import cache
from importlib.metadata import PackageNotFoundError, version
from weakref import WeakValueDictionary

import torch

_B12X_ROWS = (2, 4)
_PROFILE_ROWS = (2, 4, 8, 16)
# Both stages use the validated 128 x 32 x 128 kernels in this build.
_CUTLASS_PROFILES = (13, 29)
_WORKSPACES = WeakValueDictionary()


@cache
def uses_validated_wheel():
    # Tactic numbers belong to a particular FlashInfer build. The dependency
    # itself is pinned by the standard CUDA 13 lock.
    try:
        return version("flashinfer-python") == "0.7.5+57f949b8.cu132"
    except PackageNotFoundError:
        return False


@cache
def b12x_available():
    from rtp_llm.models_py.utils.cutlass import (
        cuda13_cutlass_is_intact,
        setup_cutlass_import_path,
    )

    setup_cutlass_import_path()
    if not cuda13_cutlass_is_intact():
        return False
    try:
        from flashinfer import B12xMoEWrapper

        return callable(B12xMoEWrapper)
    except (ImportError, OSError, RuntimeError):
        return False


@cache
def cutlass_profiles_available(device):
    from flashinfer import ActivationType
    from flashinfer.fused_moe.core import get_cutlass_fused_moe_module
    from flashinfer.utils import device_support_pdl

    with torch.cuda.device(device):
        runner = (
            get_cutlass_fused_moe_module("120")
            .MoERunner(
                torch.bfloat16,
                torch.int64,
                torch.bfloat16,
                10,
                1,
                0,
                2,
                0,
                1,
                0,
                False,
                False,
                False,
                False,
                False,
                device_support_pdl(device),
                ActivationType.Swiglu,
                False,
                False,
                False,
            )
            .fused_moe_runner
        )
    return (runner.get_gemm1_tactic_count(), runner.get_gemm2_tactic_count()) == (
        16,
        16,
    ) and all(runner.get_tactic_occupancy(t) > 0 for t in _CUTLASS_PROFILES)


class _B12xWorkspace:
    def __init__(self, model_config, device, experts, hidden, intermediate, top_k):
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import (
            allocate_sm120_moe_workspace,
        )

        # Retain the key owner while this workspace is shared by its routed
        # layers. CUDA Graph executes those layers on the same stream.
        self.model_config = model_config
        self.storage = allocate_sm120_moe_workspace(
            state_E=experts,
            weight_E=experts,
            max_rows=max(_B12X_ROWS) * top_k,
            k=hidden,
            n=intermediate,
            num_topk=top_k,
            device=device,
            quant_mode="nvfp4",
            backend="static",
        )


class Sm120DecodeMoE:
    def __init__(self, w1, w2, scales, rank, model_config, top_k, b12x_max_rows):
        self.w1, self.w2, self.scales = w1, w2, scales
        self.rank = rank
        self.b12x_max_rows = b12x_max_rows
        self.profile_table_matches = cutlass_profiles_available(w1.device)
        self.micro = b12x_max_rows >= min(_B12X_ROWS) and b12x_available()
        if not self.micro:
            return

        from flashinfer import B12xMoEWrapper
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

        self.experts, hidden, packed = w2.shape
        intermediate = packed * 16
        device = w1.device
        key = (id(model_config), device, self.experts, hidden, intermediate, top_k)
        pool = _WORKSPACES.get(key)
        if pool is None:
            pool = _B12xWorkspace(
                model_config, device, self.experts, hidden, intermediate, top_k
            )
            _WORKSPACES[key] = pool
        self.workspace = pool
        self.wrapper = B12xMoEWrapper(
            num_experts=self.experts,
            top_k=top_k,
            hidden_size=hidden,
            intermediate_size=intermediate,
            max_num_tokens=max(_B12X_ROWS),
            use_cuda_graph=True,
            device=device,
            quant_mode="nvfp4",
            shared_static_workspace=pool.storage,
        )

        def mma(scale, rows, columns):
            return convert_sf_to_mma_layout(
                scale.contiguous().view(torch.float8_e4m3fn),
                rows,
                columns,
                num_groups=self.experts,
                sf_vec_size=16,
            )

        self.w1_b12x = w1.view(torch.uint8)
        self.w2_b12x = w2.view(torch.uint8)
        self.sf1 = mma(scales[1], 2 * intermediate, hidden)
        self.sf2 = mma(scales[4], hidden, intermediate)
        # These derived scales are fixed for the lifetime of the weight views.
        # Versioned tensors let the wrapper cache the FC1 fold during replay.
        with torch.inference_mode(False), torch.no_grad():
            self.up_input = scales[0].reciprocal().expand(self.experts).contiguous()
            self.down_input = scales[3].reciprocal().expand(self.experts).contiguous()
            # B12xMoEWrapper folds this dequantizer into the FC1 multiplier.
            self.w1_alpha = (scales[2] / self.up_input).contiguous()

    def execute(self, x, ids, router):
        rows = x.shape[0]
        if self.micro and rows in _B12X_ROWS and rows <= self.b12x_max_rows:
            local = ids - self.rank * self.experts
            owned = (local >= 0) & (local < self.experts)
            # Negative routes are skipped by FlashInfer's W4A4 kernels.
            return self.wrapper.run(
                x,
                self.w1_b12x,
                self.sf1,
                self.w2_b12x,
                self.sf2,
                torch.where(owned, local, -1),
                router,
                w1_alpha=self.w1_alpha,
                w2_alpha=self.scales[5],
                input_global_scale=self.up_input,
                fc2_input_scale=self.down_input,
            )

        if not self.profile_table_matches or rows not in _PROFILE_ROWS:
            return None

        from flashinfer import ActivationType
        from flashinfer.fused_moe import cutlass_fused_moe

        output = cutlass_fused_moe(
            input=x,
            token_selected_experts=ids,
            token_final_scales=router,
            fc1_expert_weights=self.w1,
            fc2_expert_weights=self.w2,
            output_dtype=torch.bfloat16,
            quant_scales=self.scales,
            ep_size=2,
            ep_rank=self.rank,
            activation_type=ActivationType.Swiglu,
            profile_ids=list(_CUTLASS_PROFILES),
            use_fused_finalize=False,
            nvfp4_4over6=None,
        )
        return output[0] if isinstance(output, (tuple, list)) else output
