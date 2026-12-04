"""DeepSeek-V4 integration into RTP-LLM's ``GptModelBase`` framework."""

import logging
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Optional, Tuple

import torch

from rtp_llm.config.cuda_graph import (
    CudaGraphSelectionMode,
    GenerationPrefillCudaGraphUnsupportedBackend,
)
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules.dsv4 import _profiler
from rtp_llm.models_py.modules.dsv4.chunk_env import (
    chunked_moe_enabled,
    moe_chunk_tokens_from_env,
)
from rtp_llm.models_py.modules.dsv4.decode.forward import (
    build_paged_pool_specs,
    forward_decode,
)
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import primary_attention_inputs
from rtp_llm.models_py.modules.dsv4.prefill.forward import forward_prefill
from rtp_llm.models_py.modules.dsv4.transformer import V4Args, V4Transformer
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    cp_padded_tokens_per_rank_bound,
    resolve_moe_max_tokens_per_rank,
)
from rtp_llm.ops.compute_ops import PyModelInitResources, PyModelInputs, PyModelOutputs
from rtp_llm.utils.warmup import model_warm_up_enabled


def _is_decode_fmha(fmha_impl: Any) -> bool:
    if fmha_impl is None:
        return False
    from rtp_llm.models_py.modules.dsv4.decode.decode_fmha_impl import (
        DSv4DecodeFmhaImpl,
    )

    dtypes: tuple = (DSv4DecodeFmhaImpl,)
    try:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplFP8,
        )

        dtypes = (DSv4DecodeFmhaImpl, DSv4DecodeFmhaImplFP8)
    except ImportError:
        pass
    return any(t in type(fmha_impl).__mro__ for t in dtypes)


@dataclass(frozen=True)
class Dsv4MtpHiddenBufferSpec:
    token_capacity: int
    hc_dim: int


class Dsv4SharedRuntimeBufferStore:
    _instance: Optional["Dsv4SharedRuntimeBufferStore"] = None
    _mtp_hidden_requested = False

    def __init__(
        self, device, dtype, mtp_hidden_enabled: bool, mtp_hidden=None
    ) -> None:
        self._mtp_hidden_enabled = bool(mtp_hidden_enabled)
        cap = int(mtp_hidden.token_capacity) if mtp_hidden is not None else 0
        hd = int(mtp_hidden.hc_dim) if mtp_hidden is not None else 0
        self._mtp_hidden_token_capacity, self._mtp_hidden_hc_dim = cap, hd
        dev = torch.device(device)
        if self._mtp_hidden_enabled:
            self._mtp_hidden_storage = torch.empty(cap, hd, dtype=dtype, device=dev)
        else:
            self._mtp_hidden_storage = None
        self._subscribers: list[torch.nn.Module] = []

    @classmethod
    def instance(cls) -> "Dsv4SharedRuntimeBufferStore":
        assert cls._instance is not None, "Dsv4SharedRuntimeBufferStore is not bound"
        return cls._instance

    @classmethod
    def _reset_for_test(cls) -> None:
        cls._instance, cls._mtp_hidden_requested = None, False

    @classmethod
    def mtp_hidden_requested(cls) -> bool:
        ins = cls._instance
        return cls._mtp_hidden_requested or (ins is not None and ins.mtp_hidden_enabled)

    @classmethod
    def enable_mtp_hidden(cls) -> None:
        if cls._instance is not None and not cls._instance.mtp_hidden_enabled:
            raise RuntimeError(
                "Dsv4SharedRuntimeBufferStore: cannot enable MTP hidden buffer after allocation"
            )
        cls._mtp_hidden_requested = True

    @classmethod
    def get_or_create(cls, device, dtype, mtp_hidden=None):
        if cls._instance is None:
            en = cls._mtp_hidden_requested
            cls._instance = cls(device, dtype, en, mtp_hidden=mtp_hidden)
        else:
            cap = int(mtp_hidden.token_capacity) if mtp_hidden is not None else 0
            cls._instance._validate_request(mtp_hidden_token_capacity=cap)
        return cls._instance

    @property
    def mtp_hidden_enabled(self) -> bool:
        return self._mtp_hidden_enabled

    def bind(self, module: torch.nn.Module) -> Optional[torch.Tensor]:
        if not any(e is module for e in self._subscribers):
            self._subscribers.append(module)
        for sub in self._subscribers:
            sub._bind_runtime_buffers(self._mtp_hidden_storage)
        return self._mtp_hidden_storage

    def _validate_request(self, *, mtp_hidden_token_capacity: int) -> None:
        if mtp_hidden_token_capacity > self._mtp_hidden_token_capacity:
            old, new = self._mtp_hidden_token_capacity, mtp_hidden_token_capacity
            raise RuntimeError(
                f"Dsv4SharedRuntimeBufferStore: cannot grow MTP hidden capacity from {old} to {new}"
            )


def _resolve_dsv4_moe_strategy(moe_config) -> str:
    if moe_config is None:
        return "auto"
    return str(moe_config.moe_strategy or "auto").strip() or "auto"


def _resolve_dsv4_moe_inter_dim(mc: ModelConfig) -> int:
    ns, mid, sid = int(mc.n_shared_experts), int(mc.moe_inter_size), int(mc.inter_size)
    if ns < 0:
        raise ValueError(f"DeepSeek-V4 n_shared_experts must be >= 0, got {ns}")
    if mid <= 0:
        if ns > 0 and sid > 0 and sid % ns == 0:
            mid = sid // ns
        else:
            raise ValueError(
                "DeepSeek-V4 moe_inter_size must resolve to a positive routed expert "
                f"width, got moe_inter_size={mid}, inter_size={sid}, "
                f"n_shared_experts={ns}"
            )
    if ns > 0 and sid != ns * mid:
        raise ValueError(
            "DeepSeek-V4 shared-expert width is inconsistent with routed expert "
            f"metadata: inter_size={sid}, expected "
            f"n_shared_experts * moe_inter_size={ns * mid}"
        )
    return mid


def _args_from_model_config(
    mc: ModelConfig, max_generate_batch_size: int = 4, moe_config=None
) -> V4Args:
    from rtp_llm.ops import KvCacheDataType

    ac, rc = mc.attn_config, mc.attn_config.rope_config
    ms, mtp = (int(mc.max_seq_len) or 4096), mc.moe_prefill_max_tokens_per_rank
    kw = dict(vocab_size=mc.vocab_size, dim=mc.hidden_size, n_heads=ac.head_num)
    kw.update(n_layers=mc.num_layers, n_mtp_layers=0, q_lora_rank=ac.q_lora_rank)
    kw.update(head_dim=ac.size_per_head, rope_head_dim=ac.rope_head_dim)
    kw.update(o_groups=ac.o_groups, o_lora_rank=ac.o_lora_rank)
    kw.update(window_size=ac.sliding_window, rope_theta=float(rc.base))
    kw.update(kernel_tokens_per_block=ac.kernel_tokens_per_block)
    kw.update(compress_ratios=list(ac.layer_compress_ratios)[: mc.num_layers])
    kw.update(compress_rope_theta=float(ac.compress_rope_theta))
    kw.update(rope_factor=float(rc.scale) if rc.scale else 1.0)
    kw.update(beta_fast=int(rc.factor2) if rc.factor2 else 32)
    kw.update(beta_slow=int(rc.factor1) if rc.factor1 else 1)
    kw.update(original_seq_len=int(rc.max_pos) if rc.max_pos else 0)
    kw.update(index_n_heads=ac.indexer_head_num, index_head_dim=ac.indexer_head_dim)
    kw.update(index_topk=ac.indexer_topk, moe_inter_dim=_resolve_dsv4_moe_inter_dim(mc))
    kw.update(n_routed_experts=mc.expert_num, n_shared_experts=int(mc.n_shared_experts))
    kw.update(n_physical_experts=int(mc.eplb_config.phy_exp_num(mc.expert_num)))
    kw.update(moe_strategy=_resolve_dsv4_moe_strategy(moe_config))
    kw.update(n_activated_experts=mc.moe_k, route_scale=float(mc.routed_scaling_factor))
    kw["score_func"] = {0: "softmax", 1: "sigmoid", 2: "sqrtsoftplus"}[mc.scoring_func]
    kw.update(
        swiglu_limit=float(mc.swiglu_limit), n_hash_layers=int(mc.num_hash_layers)
    )
    kw.update(hc_mult=int(mc.hc_mult), hc_sinkhorn_iters=int(mc.hc_sinkhorn_iters))
    kw.update(hc_eps=float(mc.hc_eps), norm_eps=float(mc.layernorm_eps))
    kw.update(max_batch_size=max_generate_batch_size, max_seq_len=ms)
    kw["max_tokens_per_rank"] = int(mtp if mtp is not None else ms)
    kw["fp8_kv_cache"] = ac.kv_cache_dtype == KvCacheDataType.FP8
    return V4Args(**kw)


def _read_mtp_buf(
    is_decode_role: bool,
    buf,
    valid: int,
    num_tokens: int,
    *,
    require_valid: bool = False,
):
    if buf is None:
        return None
    req = int(num_tokens)
    if req < 0:
        req = valid
        if not require_valid:
            assert not is_decode_role and req > 0, "MTP hidden buffer empty"
    ok = req <= buf.size(0) and (not require_valid or req <= valid)
    assert (
        ok
    ), f"MTP hidden overflow: requested={req}, capacity={buf.size(0)}, valid={valid}"
    return buf[:req]


class DeepSeekV4Model(GptModelBase):
    """Framework-facing orchestrator owning ``V4Transformer`` and runtime buffers."""

    _captures_aux_hidden, kv_cache, fp8_kv_cache = True, None, True
    _is_decode_role, _is_speculative, _gen_num_per_cycle = False, False, 0
    _prepare_decode_hidden: ClassVar[Optional[Callable[..., torch.Tensor]]] = None
    _prepare_prefill_hidden: ClassVar[Optional[Callable[..., torch.Tensor]]] = None
    _prefill_fn = staticmethod(forward_prefill)
    _decode_fn = staticmethod(forward_decode)

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config,
        weights: ModelWeights,
        moe_config,
        max_generate_batch_size: int,
        fmha_config=None,
        py_hw_kernel_config=None,
    ):
        skw = dict(
            max_generate_batch_size=max_generate_batch_size, fmha_config=fmha_config
        )
        skw["py_hw_kernel_config"] = py_hw_kernel_config
        super().__init__(model_config, parallelism_config, weights, **skw)
        args = _args_from_model_config(
            model_config, max_generate_batch_size, moe_config
        )
        self._max_generate_batch_size = int(max_generate_batch_size)
        assert self._max_generate_batch_size > 0, self._max_generate_batch_size
        self._gen_num_per_cycle = int(model_config.gen_num_per_cycle)
        cids = model_config.capture_aux_hidden_layer_ids or ()
        self._capture_aux_hidden_layer_ids = tuple(int(lid) for lid in cids)
        if self._capture_aux_hidden_layer_ids:
            Dsv4SharedRuntimeBufferStore.enable_mtp_hidden()
        cp_size, pc = 1, parallelism_config
        if pc is not None:
            args.tp_size = int(pc.get_attn_tp_size() or 1)
            args.tp_rank = int(pc.get_attn_tp_rank() or 0)
            args.ep_size = int(pc.ep_size or 1)
            args.ep_rank = int(pc.ep_rank or 0)
            args.dp_size = int(pc.dp_size or 1)
            args.dp_rank = int(pc.dp_rank or 0)
            args.world_size = int(pc.world_size or 1)
            args.world_rank = int(pc.world_rank or 0)
            pcp = pc.prefill_cp_config
            if pcp is not None and pcp.is_enabled():
                cp_size = int(pc.tp_size or 1)
        self._prefill_cp_size, self._is_speculative = int(cp_size), False
        self._is_decode_role, self._shared_runtime_buffers = False, None
        self._v4_args, self.fp8_kv_cache = args, bool(args.fp8_kv_cache)
        self.v4, self._materialized = None, False
        self._ckpt_path = model_config.ckpt_path
        self._init_capture_context(
            self._capture_canonical_layer, self._capture_canonical_final
        )
        msg = (
            f"[DeepSeekV4Model] L={args.n_layers} H={args.n_heads} D={args.head_dim} "
            f"W={args.world_size} tp={args.tp_rank}/{args.tp_size} "
            f"ep={args.ep_rank}/{args.ep_size}"
        )
        logging.info(msg)

    def _capture_canonical_layer(
        self, hidden_states: torch.Tensor, residual
    ) -> torch.Tensor:
        del residual
        return hidden_states.mean(dim=-2)

    def _capture_canonical_final(
        self, hidden_states: torch.Tensor, residual
    ) -> torch.Tensor:
        del residual
        return hidden_states

    def get_eplb_layers(self):
        return [
            layer.ffn.fused_moe.eplb_layer
            for layer in self.v4.layers
            if layer.ffn is not None
        ]

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        try:
            return self._initialize_impl(init_resource)
        except BaseException as e:
            import traceback

            logging.error(
                "[DeepSeekV4Model] initialize() failed: %s\n%s",
                e,
                traceback.format_exc(),
            )
            raise

    def _resolve_shared_token_capacity(self) -> int:
        va = self._v4_args
        if self._is_decode_role:
            kw = dict(max_seq_len=int(va.max_seq_len), cp_size=1, is_decode_role=True)
            kw.update(current_max_tokens_per_rank=int(va.max_tokens_per_rank))
            kw.update(max_generate_batch_size=int(self._max_generate_batch_size))
            kw.update(
                is_speculative=self._is_speculative,
                gen_num_per_cycle=self._gen_num_per_cycle,
            )
            return resolve_moe_max_tokens_per_rank(**kw)
        cp_size = int(self._prefill_cp_size)
        if cp_size > 1:
            return (
                cp_padded_tokens_per_rank_bound(int(va.max_seq_len), cp_size)
                * self._max_context_batch_size
            )
        return va.max_seq_len * self._max_context_batch_size

    def _resolve_mtp_hidden_token_capacity(self) -> int:
        return self._resolve_shared_token_capacity()

    def _resolve_prefill_q_token_capacity(self) -> int:
        return self._resolve_shared_token_capacity()

    def _resolve_mtp_last_hidden_token_capacity(self) -> Optional[int]:
        return None

    def _resolve_prefill_ws_gather_widths(self) -> Tuple[int, int]:
        return 4 * int(self._v4_args.head_dim), 4 * int(self._v4_args.index_head_dim)

    def _build_v4_on_meta(self, device_str: str) -> None:
        del device_str
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                self.v4 = V4Transformer(self._v4_args, mw=self.weight)
        finally:
            torch.set_default_dtype(prev)

    def _initialize_commit_only(self, init_resource, device_str: str) -> bool:
        del init_resource
        self._build_v4_on_meta(device_str)
        for layer in self.v4.layers:
            layer.attn.init_rope_cache(device=device_str)
        self._load_extra_weights(self.weight)
        del self.weight
        self._bind_runtime_buffers(torch.device(device_str))
        self._materialized = True
        return True

    def _bind_runtime_buffers(self, device: torch.device) -> None:
        assert self.v4 is not None
        va, mtp_hidden, mtp_last_cap = self._v4_args, None, None
        if Dsv4SharedRuntimeBufferStore.mtp_hidden_requested():
            if self._capture_aux_hidden_layer_ids:
                hc_dim = len(self._capture_aux_hidden_layer_ids) * int(va.dim)
            else:
                hc_dim = int(va.hc_mult) * int(va.dim)
            cap = self._resolve_mtp_hidden_token_capacity()
            mtp_hidden = Dsv4MtpHiddenBufferSpec(token_capacity=cap, hc_dim=hc_dim)
            if self._is_speculative:
                mtp_last_cap = self._resolve_mtp_last_hidden_token_capacity()
        cp_size = int(self._prefill_cp_size)
        q_rows = int(self._resolve_prefill_q_token_capacity())
        q_dim = int(va.n_heads) * int(va.head_dim)
        if cp_size > 1:
            mw, iw = self._resolve_prefill_ws_gather_widths()
            full_rows, main_w, idx_w = q_rows * cp_size, mw, iw
        else:
            full_rows = main_w = idx_w = 0
        self.v4._bind_prefill_workspace_dims(q_rows, q_dim, full_rows, main_w, idx_w)
        store = Dsv4SharedRuntimeBufferStore.get_or_create(
            device, torch.bfloat16, mtp_hidden
        )
        self._shared_runtime_buffers = store
        store.bind(self.v4)
        if mtp_last_cap is not None:
            self.v4._allocate_mtp_last_hidden_buffer(device, mtp_last_cap)

    def _resolve_chunk_params(self) -> Tuple[bool, int]:
        return chunked_moe_enabled(), moe_chunk_tokens_from_env()

    def _warmup_mega_moe(self, device_str: str) -> None:
        import torch.distributed as dist

        moe_layer = self.v4.layers[0].ffn
        try:
            strategy_name = moe_layer.strategy_name
        except AttributeError:
            return
        if strategy_name not in ("mega_moe", "mega_moe_se"):
            return
        executor = moe_layer.fused_moe.fused_experts
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        cfg = executor.cfg
        x = torch.zeros((1, int(cfg.dim)), dtype=torch.bfloat16, device=device_str)
        weights = torch.zeros(
            (1, int(cfg.n_activated_experts)), dtype=torch.float32, device=device_str
        )
        weights[:, 0] = 1.0
        start = int(cfg.local_expert_start)
        end = max(int(cfg.local_expert_end), start + 1)
        # The direct executor consumes physical IDs, bypassing logical mapping.
        indices = (
            torch.arange(
                int(cfg.n_activated_experts), dtype=torch.int64, device=device_str
            )
            % (end - start)
        ) + start
        executor(x, weights, indices.unsqueeze(0).contiguous(), expert_load=None)
        torch.cuda.synchronize()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        logging.info("[DeepSeekV4Model] MegaMoE prewarm done")

    def _initialize_impl(self, init_resource: PyModelInitResources) -> bool:
        super().initialize(init_resource)
        if self._materialized:
            return True
        gw = self.weight.global_weights
        device_str = str(next(iter(gw.values())).device if gw else "cuda:0")
        self._is_speculative = bool(init_resource.is_speculative)
        self._is_decode_role = bool(init_resource.is_decode_role)
        self._max_context_batch_size = init_resource.max_context_batch_size
        va = self._v4_args
        va.is_decode_role = self._is_decode_role
        chunk_en, chunk_toks = self._resolve_chunk_params()
        mkw = dict(max_seq_len=int(va.max_seq_len), cp_size=self._prefill_cp_size)
        mkw.update(current_max_tokens_per_rank=int(va.max_tokens_per_rank))
        mkw.update(max_generate_batch_size=int(self._max_generate_batch_size))
        mkw.update(max_context_batch_size=self._max_context_batch_size)
        mkw.update(
            is_decode_role=self._is_decode_role, is_speculative=self._is_speculative
        )
        mkw.update(gen_num_per_cycle=self._gen_num_per_cycle, chunking_enabled=chunk_en)
        va.max_tokens_per_rank = resolve_moe_max_tokens_per_rank(
            **mkw, chunk_tokens=chunk_toks
        )
        if va.commit_only:
            return self._initialize_commit_only(init_resource, device_str)
        self._build_v4_on_meta(device_str)
        if self._captures_aux_hidden:
            self.v4.set_aux_hidden_capture_layer_ids(self._capture_aux_hidden_layer_ids)
        for layer in self.v4.layers:
            layer.attn.init_rope_cache(device=device_str)
        self._load_extra_weights(self.weight)
        del self.weight
        if device_str.startswith("cuda") and model_warm_up_enabled():
            from rtp_llm.models_py.modules.dsv4.dsv4_kernel_jit_warmup import (
                warmup_dsv4_model_jit,
            )

            warmup_dsv4_model_jit(self, device_str)
        self._bind_runtime_buffers(torch.device(device_str))
        self._materialized = True
        return True

    def _should_capture_cuda_graph(self, attn: Any, is_target_verify: bool) -> bool:
        return not (bool(attn.is_prefill) and not is_target_verify)

    def _load_extra_weights(self, weights: ModelWeights) -> None:
        del weights

    def _wrap_decode_fmha(self, impl_cls, cfg, *, device, attn_inputs) -> Any:
        return impl_cls(cfg, device=device, attn_inputs=attn_inputs)

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        if cuda_graph_selection_mode == CudaGraphSelectionMode.GENERATION_PREFILL_GRAPH:
            raise GenerationPrefillCudaGraphUnsupportedBackend(
                "DeepSeek V4 does not support generation prefill CUDA graphs"
            )
        if not is_cuda_graph:
            return None
        attn = primary_attention_inputs(inputs.attention_inputs, self.kv_cache)
        if attn is None:
            return None
        is_tv = bool(attn.is_target_verify)
        bad = not self._should_capture_cuda_graph(attn, is_tv) or self.kv_cache is None
        if bad or (is_tv and not self.fp8_kv_cache):
            return None
        if self.fp8_kv_cache:
            from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_fmha_impl import (
                DSv4DecodeFmhaImplConfigFP8 as _Cfg,
            )
            from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_fmha_impl import (
                DSv4DecodeFmhaImplFP8 as _Impl,
            )
        else:
            from rtp_llm.models_py.modules.dsv4.decode.decode_fmha_impl import (
                DSv4DecodeFmhaImpl as _Impl,
            )
            from rtp_llm.models_py.modules.dsv4.decode.decode_fmha_impl import (
                DSv4DecodeFmhaImplConfig as _Cfg,
            )
        va, has_in = self._v4_args, attn.input_lengths.numel() > 0
        ql = int(attn.input_lengths[0]) if has_in else 1
        ckw = dict(max_batch_size=int(attn.input_lengths.size(0)) if has_in else 1)
        ckw.update(q_len=ql, index_topk=int(va.index_topk))
        ckw.update(window_size=int(va.window_size), head_dim=int(va.head_dim))
        ckw.update(max_seq_len=int(va.max_seq_len))
        ckw["compress_ratios"] = list(va.compress_ratios)[: va.n_layers]
        specs = build_paged_pool_specs(
            self.kv_cache, self.v4, max_seq_len=int(va.max_seq_len)
        )
        ckw["paged_pool_specs"] = specs
        ckw["group_tags"] = [str(t) for t in (self.kv_cache.group_tags or [])]
        ikw = dict(
            device=self.v4.embed.weight.device, attn_inputs=inputs.attention_inputs
        )
        return self._wrap_decode_fmha(_Impl, _Cfg(**ckw), **ikw)

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        if self.v4 is None:
            raise RuntimeError("DeepSeekV4Model: v4 transformer not initialized")
        req = int(num_tokens)
        return _read_mtp_buf(
            self._is_decode_role if req < 0 else False,
            self.v4._mtp_hidden_buffer,
            int(self.v4._mtp_hidden_valid_tokens) if req < 0 else 0,
            req,
        )

    def has_mtp_hidden_buffer(self) -> bool:
        return self.v4 is not None and self.v4._mtp_hidden_buffer is not None

    def get_mtp_last_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        if self.v4 is None:
            raise RuntimeError("DeepSeekV4Model: v4 transformer not initialized")
        assert not self._is_decode_role, "decode MTP last-hidden reads are unsupported"
        buf, vt = self.v4._mtp_last_hidden_buffer, int(
            self.v4._mtp_last_hidden_valid_tokens
        )
        return _read_mtp_buf(
            self._is_decode_role, buf, vt, num_tokens, require_valid=True
        )

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        if self.kv_cache is None:
            shape = (max(inputs.input_ids.numel(), 1), self._v4_args.dim)
            z = torch.zeros(
                *shape, dtype=torch.bfloat16, device=self.v4.embed.weight.device
            )
            return PyModelOutputs(z)
        attn = primary_attention_inputs(inputs.attention_inputs, self.kv_cache)
        if attn is None:
            raise RuntimeError(
                "DeepSeekV4Model.forward: PyModelInputs has no attn_inputs"
            )
        p_dec, p_pre = self._prepare_decode_hidden, self._prepare_prefill_hidden
        is_tv = bool(attn.is_target_verify)
        if not _is_decode_fmha(fmha_impl) and not is_tv and attn.is_prefill:
            with _profiler.moe_record_function_scope():
                cap = self.capture_context(inputs.capture_hidden_states)
            args = (self.v4, self.kv_cache, self.parallelism_config, inputs)
            return self._prefill_fn(*args, prepare_hidden_fn=p_pre, capture_context=cap)
        if is_tv:
            assert self.v4.fp8_kv_cache, "target verify requires fp8 kv cache"
        args = (self.v4, self.kv_cache, self._v4_args, inputs, fmha_impl)
        return self._decode_fn(*args, prepare_hidden_fn=p_dec)
