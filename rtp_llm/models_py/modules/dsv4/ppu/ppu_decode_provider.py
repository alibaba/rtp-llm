"""Decode composition with engine-owned DP/EP resources."""

import weakref

import torch

from rtp_llm.models_py.modules.dsv4.ppu.manifest import (
    DECODE_EXECUTION_OPTIONS,
    _check_execution_options,
)
from rtp_llm.models_py.modules.dsv4.ppu.ppu_module_provider import (
    _MODS,
    _PPU,
    PpuModuleProvider,
    _imp,
)


class PpuDecodeProvider(PpuModuleProvider):
    name = "m890p-dsv4-fp4-decode-candidate"
    indexer_mode = "FP4"
    _moe_hint = "capacity"
    _moe_output_dtype = torch.bfloat16

    def __init__(self, opts, *, ep_size=None, tp_size=None, attn_profile="auto"):
        super().__init__(opts)
        self._ep_size, self._tp_size = ep_size, tp_size
        self._attn_profile, self._hca_split = (
            attn_profile,
            attn_profile == "large_ep_full",
        )
        sup = _check_execution_options(self.execution_options, DECODE_EXECUTION_OPTIONS)
        if not sup.supported:
            raise ValueError(sup.reason)
        _o, _b = self._opt, self._bit
        self._mtp_query_overlap = _b("DSV4_PPU_MTP_QUERY_OVERLAP")
        self._mtp_metadata_graph = _b("DSV4_PPU_MTP_METADATA_GRAPH")
        self._moe_hint = _o("DSV4_PPU_MTP_MOE_HINT", "capacity", ("capacity", "batch"))
        self._moe_tile = _o("DSV4_PPU_MTP_MOE_TILE", "auto", ("auto", "n128"))
        self._mask_inactive = _b("DSV4_PPU_MTP_MASK_INACTIVE")
        if self._mask_inactive and not self._mtp_metadata_graph:
            raise ValueError("Inactive MoE masking requires PPU metadata Graph")
        self._mtp_batch_indexer = _b("DSV4_PPU_MTP_BATCH_INDEXER")
        self._decode_fusions = self._bool("DSV4_PPU_DECODE_FUSIONS", False)
        mb = _o("DSV4_PPU_DECODE_MOE_BACKEND", "deepep", ("deepep", "megamoe"))
        self._moe_backend = mb
        self._mega_resources, self._mega_module_name = None, "deep_gemm_mega"
        if mb == "megamoe":
            mm = self._mega_module_name
            _o("DSV4_PPU_MEGAMOE_PACKAGE", mm, (mm,))
            self._mega_resources = _imp(
                f"{_PPU}.moe.ppu_mega_moe"
            ).PpuMegaMoEResources()
        pool_cls = _imp("rtp_llm.models_py.kernels.ppu.runtime").PpuStreamPool
        self.stream_pool, self._decode_attention_refs = pool_cls(), []

    def _opt(self, key: str, default: str, allowed: tuple[str, ...]) -> str:
        val = self.execution_options[key] if key in self.execution_options else default
        if val not in allowed:
            raise ValueError(f"{key} must be {' or '.join(allowed)}")
        return val

    def _bit(self, key: str) -> bool:
        return self._opt(key, "0", ("0", "1")) == "1"

    def build_moe(self, default_factory, *args, **kwargs):
        del default_factory
        if "is_decode_role" not in kwargs or not kwargs["is_decode_role"]:
            raise ValueError("PPU Decode MoE requires Decode resources")
        stype = _imp(f"{_PPU}.moe.ppu_deepep_fp4").PpuDeepEPFP4Strategy
        skw = dict(
            expected_m_policy=self._moe_hint, output_dtype=self._moe_output_dtype
        )
        skw["gemm_tile"] = self._moe_tile
        if self._moe_backend == "megamoe":
            stype = _imp(f"{_PPU}.moe.ppu_mega_moe").PpuMegaMoEFP4Strategy
            res, mod = self._mega_resources, self._mega_module_name
            skw.update(resources=res, module_name=mod)
        cls = _imp(f"{_PPU}.moe.ppu_ep_moe").PpuEPMoE
        kw = dict(platform_provider=self, strategy_type=stype, strategy_kwargs=skw)
        return cls(*args, **kw, **kwargs)

    def build_fp8_linear(self, default_factory, *args, **kwargs):
        return super().build_fp8_linear(
            default_factory, *args, quantization="v2_column", **kwargs
        )

    def build_wo_a_fp8_linear(self, default_factory, *args, **kwargs):
        lin = super().build_wo_a_fp8_linear(
            default_factory, *args, quantization="v2_row", **kwargs
        )
        lin.fuse_inverse_rope_quant = self._decode_fusions
        return lin

    def build_shared_expert(self, *args, **kwargs):
        sh = super().build_shared_expert(*args, **kwargs)
        sh.fuse_activation_quant = self._decode_fusions
        return sh

    def build_attention(self, default_factory, *args, **kwargs):
        akw = dict(decode_stream_pool=self.stream_pool, decode_qkv_mode="merged")
        akw.update(
            decode_indexer_mode="overlap", decode_mtp_overlap=self._mtp_query_overlap
        )
        akw["decode_mtp_batch_indexer"] = self._mtp_batch_indexer
        attn = super().build_attention(default_factory, *args, **akw, **kwargs)
        attn._fuse_qkv_quant = f = self._decode_fusions
        self._decode_attention_refs.append(weakref.ref(attn))
        lin_types = (
            _imp(f"{_MODS}.factory.linear.ppu_impl.fp8_linear").PpuFp8Linear,
            _imp(f"{_PPU}.attention.ppu_wo_a").PpuWoAFp8Linear,
        )
        for lin in (attn.wq_b, attn.wo_a, attn.wo_b):
            if type(lin) in lin_types:
                lin._decode_attention_gemm, lin._attn_gemm_profile = (
                    f,
                    self._attn_profile,
                )
                lin._attn_gemm_ep_size, lin._attn_gemm_tp_size = (
                    self._ep_size,
                    self._tp_size,
                )
        if attn.indexer is not None:
            attn.indexer._fuse_query_slices = attn.indexer._fuse_topk_order = f
            attn.indexer.compressor._fuse_decode_queries = f
            attn.indexer.compressor._fuse_decode_store = f
        return attn

    def build_shared_expert_executor(self, **kwargs):
        del kwargs
        cls = _imp(f"{_PPU}.moe.ppu_shared_expert").PpuSharedExpertExecutor
        return cls(stream_pool=self.stream_pool, start_before_routing=True)

    def build_hc_unit(self, *args, **kwargs):
        f = self._decode_fusions
        cls = _imp(f"{_PPU}.hc.ppu_hc").PpuHCUnit
        kw = dict(options=self.execution_options, allow_graph=True, fuse_prenorm=True)
        return cls(
            *args, **kw, fuse_norm=True, fuse_moe_sum=f, fuse_pre_quant=f, **kwargs
        )

    def build_hc_head(self, *args, **kwargs):
        if not self._decode_fusions:
            return super().build_hc_head(*args, **kwargs)
        cls = _imp(f"{_PPU}.hc.ppu_hc_head").PpuDecodeHCHead
        return self._build_hc_head(cls, *args, **kwargs)

    def build_mtp_input_fusion(self, enorm, hnorm, e_proj, h_proj):
        if not self._decode_fusions:
            return None
        cls = _imp(f"{_PPU}.mtp.ppu_mtp_input").PpuMtpInputFusion
        return cls(enorm, hnorm, e_proj, h_proj)

    def build_decode_metadata(self, default_factory, *args, **kwargs):
        if not self._mtp_metadata_graph:
            return default_factory(*args, **kwargs)
        impl = _imp(f"{_MODS}.dsv4.fp8.decode.decode_fmha_impl").DSv4DecodeFmhaImplFP8
        if default_factory is not impl:
            raise ValueError("PPU metadata Graph requires the FP8 Decode factory")
        tables = {}
        for ref in self._decode_attention_refs:
            attn = ref()
            if attn is None:
                raise RuntimeError(
                    "Decode Attention was released before metadata construction"
                )
            tables[id(attn.freqs_cis)] = attn.freqs_cis
        if not tables:
            raise ValueError("Shared RoPE requires constructed Decode Attention layers")
        cls = _imp(f"{_PPU}.metadata.ppu_decode_metadata").PpuDecodeMetadataGraph
        kw = dict(fused_state_slots=True, mask_inactive=self._mask_inactive)
        return cls(*args, **kw, shared_rope_tables=tuple(tables.values()), **kwargs)
