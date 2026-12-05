"""PPU overrides for the DeepSeek-V4 GptModelBase orchestrator."""

from typing import Any, Tuple

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc import deepseek_v4_model as _d4
from rtp_llm.models_py.modules.dsv4.ppu import chunk_env as _ce
from rtp_llm.models_py.modules.dsv4.ppu.decode import forward as _df
from rtp_llm.models_py.modules.dsv4.ppu.prefill.forward import forward_prefill
from rtp_llm.models_py.modules.dsv4.ppu.transformer import V4Transformer

Dsv4MtpHiddenBufferSpec = _d4.Dsv4MtpHiddenBufferSpec
Dsv4SharedRuntimeBufferStore = _d4.Dsv4SharedRuntimeBufferStore
build_paged_pool_specs = _df.build_paged_pool_specs


class DeepSeekV4Model(_d4.DeepSeekV4Model):
    """PPU-specialized DeepSeek-V4 model reusing shared base lifecycle and warmup."""

    _captures_aux_hidden = True
    _prefill_fn = staticmethod(forward_prefill)
    _decode_fn = staticmethod(_df.forward_decode)

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config,
        weights: ModelWeights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
        platform_provider=None,
    ):
        if platform_provider is None:
            raise ValueError("PPU model requires an instance-owned provider")
        self._platform_provider = platform_provider
        self._execution_options = platform_provider.execution_options
        super().__init__(
            model_config,
            parallelism_config,
            weights,
            moe_config,
            max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )

    def _resolve_chunk_params(self) -> Tuple[bool, int]:
        opts = self._execution_options
        return (
            _ce.chunked_moe_enabled(opts),
            _ce.moe_chunk_tokens_from_env(options=opts),
        )

    def _build_v4_on_meta(self, device_str: str) -> None:
        del device_str
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                pp, va, wt = self._platform_provider, self._v4_args, self.weight
                if not va.commit_only:
                    self.v4 = pp.build_transformer(
                        V4Transformer, va, wt, platform_provider=pp
                    )
                else:
                    self.v4 = V4Transformer(va, mw=wt, platform_provider=pp)
        finally:
            torch.set_default_dtype(prev)

    def _wrap_decode_fmha(self, impl_cls, cfg, *, device, attn_inputs) -> Any:
        return self._platform_provider.build_decode_metadata(
            impl_cls, cfg, device=device, attn_inputs=attn_inputs
        )
