"""M890P DeepSeek V4 construction adapter."""

import importlib
import os
from types import MappingProxyType
from typing import Any, Callable

import torch

from rtp_llm.models_py.modules.dsv4.ppu.attention.attention_contract import (
    scheduler_key,
    validate_dual_pool,
    validate_swa_pool,
)

_MODS = "rtp_llm.models_py.modules"
_PPU = f"{_MODS}.dsv4.ppu"


def _imp(mod: str) -> Any:
    return importlib.import_module(mod)


class PpuModuleProvider:
    name = "m890p-dsv4-candidate"
    indexer_mode = "FP4"
    owns_runtime_buffers = True
    paged_indexer_query_chunk_size = 2
    validate_swa_pool = staticmethod(validate_swa_pool)
    validate_dual_pool = staticmethod(validate_dual_pool)
    scheduler_key = staticmethod(scheduler_key)

    def __init__(self, execution_options=None):
        opts = os.environ if execution_options is None else execution_options
        self.execution_options = MappingProxyType(dict(opts))
        self._hca_split = False

    def _bool(self, name, default=False):
        raw = self.execution_options.get(name)
        if raw is None:
            return default
        val = raw.strip().lower()
        if val in ("1", "true", "on", "yes"):
            return True
        if val in ("0", "false", "off", "no"):
            return False
        raise ValueError(
            "expected one of ['0', '1', 'false', 'no', 'off', 'on', 'true', 'yes']"
        )

    def _build_with_provider(
        self, op: str, default_factory: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        existing = (
            kwargs["platform_provider"] if "platform_provider" in kwargs else None
        )
        if existing is not None and existing is not self:
            raise TypeError(
                f"DSV4 M890P {op} factory received duplicate platform_provider"
            )
        kwargs.setdefault("platform_provider", self)
        return default_factory(*args, **kwargs)

    def _build_hc_head(self, head_cls, *args, **kwargs):
        tp_size, tp_rank = kwargs.pop("tp_size"), kwargs.pop("tp_rank")
        head = head_cls(*args, options=self.execution_options, **kwargs)
        head.tp_size, head.tp_rank = tp_size, tp_rank
        return head

    def build_shared_expert(self, *args, platform_provider=None, **kwargs):
        if platform_provider is not None and platform_provider is not self:
            raise ValueError("Shared expert received a different model adapter")
        sglang = kwargs.pop("sglang_moe", self._bool("DSV4_PPU_SGLANG_MOE", False))
        cls = _imp(f"{_PPU}.moe.ppu_shared_expert").PpuSharedExpert
        return cls(*args, platform_provider=self, sglang_moe=sglang, **kwargs)

    def build_shared_expert_executor(self, **kwargs):
        del kwargs
        return _imp(f"{_PPU}.moe.ppu_shared_expert").PpuSharedExpertExecutor()

    def build_block(self, default_factory, *args: Any, **kwargs: Any) -> Any:
        del default_factory
        cls = _imp(f"{_PPU}.block").PpuBlock
        return self._build_with_provider("block", cls, *args, **kwargs)

    def build_transformer(self, default_factory, *args: Any, **kwargs: Any) -> Any:
        del default_factory
        cls = _imp(f"{_PPU}.transformer").PpuV4Transformer
        return self._build_with_provider("transformer", cls, *args, **kwargs)

    def run_compress_kv_write(self, *args, **kwargs):
        kwargs.setdefault("hca_split", self._hca_split)
        mod = _imp("rtp_llm.models_py.kernels.ppu.attention.compressor")
        return mod.run_fused_compress_kv_write(*args, **kwargs)

    def build_fp8_linear(self, default_factory, *args: Any, **kwargs: Any) -> Any:
        del default_factory
        cls = _imp(f"{_MODS}.factory.linear.ppu_impl.fp8_linear").PpuFp8Linear
        sq = self._bool("DSV4_PPU_SHARED_QKV_QUANT", False)
        return cls(*args, share_input_quantization=sq, **kwargs)

    def build_wo_a_fp8_linear(self, default_factory, *args: Any, **kwargs: Any) -> Any:
        del default_factory
        cls = _imp(f"{_PPU}.attention.ppu_wo_a").PpuWoAFp8Linear
        sg = self._bool("DSV4_PPU_SGLANG_WO_A", False)
        return cls(*args, sglang_layout=sg, **kwargs)

    def run_bf16_fp32_linear(self, default_factory, *args: Any, **kwargs: Any) -> Any:
        del default_factory
        x, weight = args if len(args) == 2 else (kwargs["x"], kwargs["weight"])
        return torch.mm(x, weight.t(), out_dtype=torch.float32)

    def run_fp8_mqa_logits(self, default_factory, *args: Any, **kwargs: Any) -> Any:
        del default_factory
        import deep_gemm

        if args:
            if len(args) != 7:
                raise TypeError(f"expected 7 FP8 MQA arguments, got {len(args)}")
            q, kv_s, w, cs, ce, clean, _ = args
        else:
            q, kv_s, w = kwargs["q"], kwargs["kv_s"], kwargs["weights"]
            cs, ce = kwargs["cu_seq_len_k_start"], kwargs["cu_seq_len_k_end"]
            clean = kwargs["clean_logits"] if "clean_logits" in kwargs else True
        return deep_gemm.fp8_mqa_logits(q, kv_s, w, cs, ce, clean)

    def build_attention(self, default_factory, *args, **kwargs):
        del default_factory
        cls = _imp(f"{_PPU}.attention.ppu_fp4_indexer").PpuFP4Attention
        return self._build_with_provider("attention", cls, *args, **kwargs)

    def build_moe(self, default_factory, *args, **kwargs):
        del default_factory
        if "ep_size" in kwargs and kwargs["ep_size"] == 1:
            cls = _imp(f"{_PPU}.moe.ppu_tp_moe").PpuTPMoE
            return cls(*args, platform_provider=self, **kwargs)
        cls = _imp(f"{_PPU}.moe.ppu_ep_moe").PpuEPMoE
        st = _imp(f"{_PPU}.moe.ppu_legacy_deepep").PpuLegacyDeepEPStrategy
        skw = {"options": self.execution_options}
        kw = dict(platform_provider=self, strategy_type=st, strategy_kwargs=skw)
        return cls(*args, **kw, **kwargs)

    def build_hc_unit(self, *args, **kwargs):
        norm = self.execution_options.get("DSV4_PPU_PREFILL_HC_NORM", "fused")
        if norm not in ("separate", "fused"):
            raise ValueError("PPU Prefill HC norm must be separate or fused")
        cls = _imp(f"{_PPU}.hc.ppu_hc").PpuHCUnit
        kw = dict(options=self.execution_options, fuse_norm=norm == "fused")
        return cls(*args, **kw, **kwargs)

    def build_hc_head(self, *args, **kwargs):
        cls = _imp(f"{_PPU}.hc.ppu_hc_head").PpuHCHead
        return self._build_hc_head(cls, *args, **kwargs)

    def build_decode_metadata(self, default_factory, *args, **kwargs):
        return default_factory(*args, **kwargs)

    def build_mtp_input_fusion(self, enorm, hnorm, e_proj, h_proj):
        del enorm, hnorm, e_proj, h_proj
        return None
