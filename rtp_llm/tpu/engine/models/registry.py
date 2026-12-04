# -*- coding: utf-8 -*-
"""Unified TPU engine model registry: draft proxy bases + all 8 target/draft model families."""
from dataclasses import dataclass, replace
import logging, math, os
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from rtp_llm.model_factory_register import register_model
from rtp_llm.utils.model_weight import W
from ...mamba_budget import check_compact_mamba_echo
from ...protocol import (
    FETCH_TIMEOUT_MS_DEFAULT, MTP_INPUT_DEFER_ROUND_IDS, MTP_INPUT_PAIRED_HIDDENS_HANDLE,
    MTP_INPUT_SEED_FROM_FUTURE_MAP, MTP_INPUT_SEED_HIDDENS_HANDLE, MTP_INPUT_SKIP_WIRE_HIDDENS,
    WorkerClient, validate_mtp_round_fetch_ack, validate_mtp_round_submit_ack,
)
from ..proxy.tpu_proxy_model import TpuProxyModel
from .base import (
    TpuDsparkSpec, TpuEngineFaceBase, TpuMtpDraftModelBase, TpuMtpSpec, TpuProxyExtraArgs,
    TpuSpecConfigError, _check_face, _check_pool_kv, _check_pp_layers, _check_quant_fp8, _default_worker_init_fragment, _mv,
    apply_vit_separation_mm_flag, check_hf_signature, cross_check_tpu_glm5_moe_state,
    extract_seed_hidden_shape, is_glm5_layout, is_sp_config_active, read_dict_int, read_hf_config_json,
    read_mtp_layers, read_text_config, resolve_dspark_spec_from_model_config,
    resolve_mtp_spec_from_model_config, resolve_tpu_glm5_moe_request,
)
from .weights import (
    TpuDsparkDraftDsv41Weight, TpuDsparkDraftQwen3Weight, TpuDsv32Weight, TpuDsv41Weight,
    TpuGlm53Weight, TpuGlm5Weight, TpuKimiWeight, TpuQwen35Weight, TpuQwen38Weight, TpuQwen3Weight,
)

logger = logging.getLogger(__name__)
_DSPARK_PHASE_KEY, _DSPARK_PHASE_PROPOSE, _DSPARK_PHASE_COMMIT = "dspark_phase", "propose", "commit"
_DSV32_KV_TAGS, _DSV41_RUNNER_NAME, _TAG_SWA_KV, _DSV41_POOL_TAGS, _DSV41_TAG_MAP = ("mla_kv", "indexer_kv"), "dsv41_runner", "swa_kv", ("swa_kv", "global_kv_2", "global_kv_1", "indexer_kv", "csa_state"), {"csa_kv": "global_kv_2", "hca_kv": "global_kv_1"}
_GLM53_ONLY_KEYS = ("indexer_types", "index_topk_freq", "index_skip_topk_offset", "index_topk_pattern", "index_share_for_mtp_iteration", "mlp_layer_types", "moe_router_dtype")
_GLM5_PAGE_SIZE, _GLM5_RUNNER_NAME, _GLM5_KV_TAGS, _GLM5_FORWARD_FACES, _GLM5_DSA_BACKEND, _GLM5_MLA_BPT, _GLM5_IDX_BPT = 1024, "glm5_runner", ("mla_kv", "indexer_kv"), ("full_trunk", "jax_trunk"), "jax", 640, 256
_GLM53_PAGE_SIZE, _GLM53_KV_TAGS, _GLM53_RUNNER_NAME, _GLM53_FORWARD_FACES, _GLM53_DRAFT_TAG_MAP = 1024, ("mla_kv", "indexer_kv"), "glm53_runner", ("full_trunk", "jax_trunk", "pp_stage_jit"), {"default": "draft_mla_kv", "indexer_kv": "draft_indexer_kv"}
_QWEN35_RUNNER_NAME, _QWEN35_POOL_TAGS, _TAG_DRAFT_KV, _TAG_FULL_ATTN_KV, _RPA_PACKING = "qwen35_runner", ("gdn_state", "full_attn_kv"), "draft_kv", "full_attn_kv", 2
_QWEN38_RUNNER_NAME, _TAG_QSA_KV, _QWEN38_POOL_TAGS, _QWEN38_DRAFT_TAG_MAP = "qwen38_runner", "qsa_kv", ("gdn_state", "qsa_kv", "indexer_k", "ple_conv", "draft_kv"), {"full": "draft_kv", "indexer_kv": "draft_indexer_kv", "indexer_state": "draft_indexer_state"}
HIDDEN_WIDTH_MTP_SEED, HIDDEN_WIDTH_PLAIN = "mtp_seed", "plain"


def _load_host_base(name: str, loader: Callable[[], type], fallback: type = object) -> type:
    if (cached := _mv(globals(), name)) is not None:
        return cached
    try:
        return loader()
    except ModuleNotFoundError as exc:
        err = exc
        def _fail(*_a: Any, **_k: Any) -> Any:
            raise err
        return type(f"_Missing_{name}", (fallback,), {"__init__": _fail, "_create_config": classmethod(_fail)})


def _imp_dsv2() -> type:
    from rtp_llm.models.deepseek_v2 import DeepSeekV2
    return DeepSeekV2
def _imp_dsv41() -> type:
    from rtp_llm.models.deepseek_v41 import DeepSeekV41
    return DeepSeekV41
def _imp_glm5() -> type:
    from rtp_llm.models.glm5 import Glm5
    return Glm5
def _imp_kimi() -> type:
    from rtp_llm.models.kimi_linear.kimi_linear import KimiLinear
    return KimiLinear
def _imp_qwenv3() -> type:
    from rtp_llm.models.qwen_v3 import QwenV3
    return QwenV3
def _imp_qwen35_moe() -> type:
    from rtp_llm.models.qwen3_next.qwen3_next import Qwen35Moe
    return Qwen35Moe
def _imp_qwen35_dense() -> type:
    from rtp_llm.models.qwen3_next.qwen3_next import Qwen35Dense
    return Qwen35Dense
def _imp_qwen35_mtp() -> type:
    from rtp_llm.models.qwen3_next.qwen3_next_mtp import Qwen35MoeMTP
    return Qwen35MoeMTP
def _imp_qwen4_exp() -> type:
    from rtp_llm.models.qwen4_exp.qwen4_exp import Qwen4Exp
    return Qwen4Exp
def _imp_qwen4_exp_mtp() -> type:
    from rtp_llm.models.qwen4_exp.qwen4_exp_mtp import Qwen4ExpMTP
    return Qwen4ExpMTP


DeepSeekV2, DeepSeekV41 = _load_host_base("DeepSeekV2", _imp_dsv2), _load_host_base("DeepSeekV41", _imp_dsv41)
Glm5, KimiLinear = _load_host_base("Glm5", _imp_glm5), _load_host_base("KimiLinear", _imp_kimi)
QwenV3, Qwen35Moe = _load_host_base("QwenV3", _imp_qwenv3), _load_host_base("Qwen35Moe", _imp_qwen35_moe)
Qwen35Dense, Qwen35MoeMTP, Qwen4Exp = _load_host_base("Qwen35Dense", _imp_qwen35_dense), _load_host_base("Qwen35MoeMTP", _imp_qwen35_mtp, fallback=Qwen35Moe), _load_host_base("Qwen4Exp", _imp_qwen4_exp)
Qwen4ExpMTP = _load_host_base("Qwen4ExpMTP", _imp_qwen4_exp_mtp, fallback=Qwen4Exp)


class TpuMtpDraftProxyBase(TpuProxyModel):
    is_draft_model, _spec_error_cls, _native_pd_bridge, _client, _worker_addr, _kv_cache_tag = True, RuntimeError, None, None, ("127.0.0.1", 9790), None

    def __init__(self, *args, gen_num_per_circle: int = 1, **kwargs):
        if int(gen_num_per_circle) < 1:
            raise self._spec_error_cls(f"gen_num_per_circle must be >= 1, got {int(gen_num_per_circle)}")
        super().__init__(*args, **kwargs)
        self.gen_num_per_circle = int(gen_num_per_circle)
        self._pending_seed_hiddens = None
        pc = args[1] if len(args) > 1 else _mv(kwargs, "parallelism_config")
        rt = pc.role_type if (pc is not None and "role_type" in dir(pc)) else None
        if (fn := _mv(globals(), "resolve_engine_role")) is None:
            from rtp_llm.tpu.engine.proxy.kv_sync import resolve_engine_role as fn
        if fn(rt, None, None) == "PREFILL":
            self.mtp_commit_and_propose_batch = self.mtp_round_submit_batch = self.mtp_round_fetch_batch = None

    def _mtp_client(self):
        if self._native_pd_bridge is not None:
            return self._native_pd_bridge
        if self._client is None:
            self._client = WorkerClient(*self._worker_addr)
        return self._client

    def _prepare_spec_round_payload(self, inputs: Dict[str, Any], *, skip_wire_hiddens: bool = True, defer_round_ids: bool = True, paired_hiddens_handle: Optional[int] = None, seed_tokens_from_future_map: bool = False) -> Dict[str, Any]:
        payload = dict(inputs)
        if paired_hiddens_handle is not None and MTP_INPUT_PAIRED_HIDDENS_HANDLE not in payload:
            payload[MTP_INPUT_PAIRED_HIDDENS_HANDLE] = int(paired_hiddens_handle)
        eff_sync = bool(self.sync_debug) if "sync_debug" in dir(self) else False
        payload.setdefault(MTP_INPUT_SKIP_WIRE_HIDDENS, False if eff_sync else bool(skip_wire_hiddens))
        payload.setdefault(MTP_INPUT_DEFER_ROUND_IDS, False if eff_sync else bool(defer_round_ids))
        if seed_tokens_from_future_map:
            payload.setdefault(MTP_INPUT_SEED_FROM_FUTURE_MAP, True)
        return payload

    def _validate_seed_hidden_shape(self, inputs: Dict[str, Any]) -> None:
        del inputs

    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_seed_hidden_shape(inputs)
        return self._mtp_client().mtp_propose(inputs)

    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self._mtp_client().mtp_commit(inputs)

    def mtp_commit_and_propose(self, inputs: Dict[str, Any], **round_kw: Any) -> Dict[str, Any]:
        return self._mtp_client().mtp_commit_and_propose(self._prepare_spec_round_payload(inputs, **round_kw))

    def mtp_round_submit(self, inputs: Dict[str, Any], **round_kw: Any) -> Dict[str, Any]:
        raw = self._mtp_client().mtp_round_submit(self._prepare_spec_round_payload(inputs, **round_kw))
        validate_mtp_round_submit_ack(raw)
        return raw

    def mtp_round_fetch(self, handle: int, *, block: bool = True, timeout_ms: int = FETCH_TIMEOUT_MS_DEFAULT) -> Dict[str, Any]:
        raw = self._mtp_client().mtp_round_fetch(handle, block=block, timeout_ms=timeout_ms)
        validate_mtp_round_fetch_ack(raw)
        return raw

    def forward(self, inputs: Any, fmha_impl: Any = None):
        from rtp_llm.tpu.engine.models.base import draft_forward_via_commit
        return draft_forward_via_commit(self, inputs, outputs_cls=_mv(globals(), "PyModelOutputs"), attn_getter=_mv(globals(), "get_attention_inputs_value"))

    def mtp_commit_and_propose_batch(self, accept_tokens: Any, accept_len: Any, target_hiddens: Any, kv_block_ids: Any, seq_lens: Any, propose_steps: int) -> Tuple[Any, bool]:
        from rtp_llm.tpu.engine.models.draft_outputs import mtp_commit_and_propose_batch
        return mtp_commit_and_propose_batch(self, accept_tokens, accept_len, target_hiddens, kv_block_ids, seq_lens, propose_steps)
    def mtp_round_submit_batch(self, accept_tokens: Any, accept_len: Any, target_hiddens: Any, kv_block_ids: Any, seq_lens: Any, propose_steps: int, *, seed_tokens_from_future_map: bool = False) -> Tuple[int, Dict[str, Any]]:
        from rtp_llm.tpu.engine.models.draft_outputs import mtp_round_submit_batch
        return mtp_round_submit_batch(self, accept_tokens, accept_len, target_hiddens, kv_block_ids, seq_lens, propose_steps, seed_tokens_from_future_map=seed_tokens_from_future_map)
    def mtp_round_fetch_batch(self, handle: int, round_ctx: Dict[str, Any], *, block: bool = True, timeout_ms: Optional[int] = None) -> Optional[Tuple[Any, bool]]:
        from rtp_llm.tpu.engine.models.draft_outputs import mtp_round_fetch_batch
        return mtp_round_fetch_batch(self, handle, round_ctx, block=block, timeout_ms=timeout_ms)
    def mtp_propose_batch(self, seed_tokens: Any, seed_hiddens: Any, kv_block_ids: Any, seq_lens: Any, propose_steps: int) -> Any:
        from rtp_llm.tpu.engine.models.draft_outputs import mtp_propose_batch
        return mtp_propose_batch(self, seed_tokens, seed_hiddens, kv_block_ids, seq_lens, propose_steps)


class TpuDsparkDraftProxyBase(TpuMtpDraftProxyBase):
    mtp_commit_and_propose_batch = mtp_round_submit_batch = mtp_round_fetch_batch = mtp_propose_batch = None
    _dspark_phase: Optional[str] = None
    _dspark_seed_hiddens_handle: Optional[int] = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dspark_phase = self._dspark_seed_hiddens_handle = None

    def _run_dspark_phase(self, phase: str, seed_h: Optional[int], call_fn) -> Any:
        self._dspark_phase, self._dspark_seed_hiddens_handle = phase, seed_h
        try:
            return call_fn()
        finally:
            self._dspark_phase = self._dspark_seed_hiddens_handle = None

    def forward(self, inputs: Any, fmha_impl: Any = None) -> Any:
        return super(TpuMtpDraftProxyBase, self).forward(inputs, fmha_impl=fmha_impl)

    def forward_propose(self, inputs: Any, fmha_impl: Any = None) -> Any:
        return self._run_dspark_phase(_DSPARK_PHASE_PROPOSE, None, lambda: self.forward(inputs, fmha_impl=fmha_impl))

    def forward_commit(self, inputs: Any, fmha_impl: Any = None, *, seed_hiddens_handle: Optional[int] = None) -> Any:
        return self._run_dspark_phase(_DSPARK_PHASE_COMMIT, seed_hiddens_handle, lambda: self.forward(inputs, fmha_impl=fmha_impl))

    def forward_propose_submit(self, inputs: Any, *, client_window: int = 2, skip_wire_hidden: bool = False) -> Tuple[Any, "ForwardFetchContext"]:
        return self._run_dspark_phase(_DSPARK_PHASE_PROPOSE, None, lambda: self.forward_submit(inputs, client_window=client_window, skip_wire_hidden=skip_wire_hidden, cache_device_hidden=True))

    def forward_commit_submit(self, inputs: Any, *, seed_hiddens_handle: Optional[int] = None, client_window: int = 2, skip_wire_hidden: bool = True) -> Tuple[Any, "ForwardFetchContext"]:
        return self._run_dspark_phase(_DSPARK_PHASE_COMMIT, seed_hiddens_handle, lambda: self.forward_submit(inputs, client_window=client_window, skip_wire_hidden=skip_wire_hidden, cache_device_hidden=True))

    def forward_propose_fetch(self, handle: int, ctx: "ForwardFetchContext", *, block: bool = True, timeout_ms: Optional[int] = None) -> Any:
        return self.forward_fetch(handle, ctx, block=block, timeout_ms=timeout_ms)

    forward_commit_fetch = forward_propose_fetch

    def _extra_payload_inputs(self, block_tables: Any, mode: str, num_seqs: int, seq_lens: Any) -> Optional[Dict[str, Any]]:
        if self._dspark_phase is None:
            return None
        return {_DSPARK_PHASE_KEY: self._dspark_phase, **({MTP_INPUT_SEED_HIDDENS_HANDLE: int(self._dspark_seed_hiddens_handle)} if self._dspark_seed_hiddens_handle is not None else {})}


_VALID_PARALLEL_MODES = frozenset({"single", "tp", "tp_ep", "cp_ep", "dp_ep"})
def _head_dim_value(mc: Any) -> Optional[int]:
    return a.size_per_head if (mc is not None and (a := mc.attn_config) is not None and type(a.size_per_head) is int and a.size_per_head > 0) else None
def _draft_proxy_args(model: Any, *, tag_map: Dict[str, str], hidden_width: Optional[int] = None, hidden_geometry: Any = None) -> TpuProxyExtraArgs:
    pd_prefix = bool(model._supports_draft_pd_prefix_cache)
    if (pd_opt := model._native_pd_extra_options(tag_map=tag_map)) is not None:
        return TpuProxyExtraArgs(kv_cache_tag="full", kv_cache_head_dim=_head_dim_value(model.model_config), supports_pd_prefix_cache=pd_prefix, native_pd=pd_opt, hidden_width=hidden_width, hidden_geometry=hidden_geometry)
    return TpuProxyExtraArgs(supports_pd_prefix_cache=pd_prefix, hidden_width=hidden_width, hidden_geometry=hidden_geometry)
def _linear_layer_count(mc: Any) -> int:
    return sum(1 for k in (mc.hybrid_attention_config.hybrid_attention_types or []) if k.name == "LINEAR")
def _check_spmd_dims(mapping: Dict[str, Any], pairs: Sequence[Tuple[str, int]], *, prefix: str = "") -> None:
    for key, ev in pairs:
        if ev > 1 and (wv := _mv(mapping, key)) is not None and int(wv or 1) != ev:
            raise RuntimeError(f"{prefix}{key} mismatch: worker={wv} vs engine={ev}")
@dataclass(frozen=True)
class _ParallelDims:
    tp_size: int = 1
    dp_size: int = 1
    pp_size: int = 1
    world_size: int = 1
    cp_size: int = 1
def _pc_dims(pc: Any) -> _ParallelDims:
    if pc is None:
        return _ParallelDims()
    cp_cfg = pc.prefill_cp_config
    return _ParallelDims(tp_size=int(pc.tp_size or 1), dp_size=int(pc.dp_size or 1), pp_size=int(pc.pp_size or 1), world_size=int(pc.world_size or 1), cp_size=int(cp_cfg.prefill_cp_size or 1) if cp_cfg is not None else 1)
def _check_parallel_state(model: Any, st: Dict[str, Any], mode: str) -> None:
    d, wtp_raw = _pc_dims(model.parallelism_config), _mv(st, "tp_size")
    wtp = int(wtp_raw or 1)
    if mode == "spmd_unified":
        if bool(_mv(st, "uses_spmd_unified")):
            _check_spmd_dims(st, (("pp_size", d.pp_size), ("dp_size", d.dp_size)), prefix="SPMD ")
            if d.tp_size > 1 and wtp_raw is not None:
                model._check_tp_equal(wtp_raw)
        elif wtp_raw is not None:
            model._check_tp_equal(wtp_raw)
    elif mode in ("qwen35", "qwen38"):
        par, is35 = (pr if type(pr := _mv(st, "parallel")) is dict else {}), (mode == "qwen35")
        active = bool(_mv(st, "spmd") or _mv(st, "parallel_mode") or (par and (str(_mv(par, "prefill_parallel_mode") or "single") != "single" or str(_mv(par, "decode_parallel_mode") or "single") != "single" or int(_mv(par, "stage_devices_count", 1) or 1) > 1))) if is35 else bool(par)
        ptp = int(_mv(par, "tp_size", wtp) or wtp) if is35 else 1
        world = max(wtp, ptp, int(_mv(par, "stage_devices_count", 1) or 1) if is35 else 1, int(_mv(par, "cp_size", 1) or 1) * max(1, int(_mv(par, "prefill_tp_size", ptp) or ptp)), int(_mv(par, "dp_size", 1) or 1) * max(1, int(_mv(par, "decode_tp_size", ptp) or ptp)))
        if not active:
            model._check_tp_equal(wtp)
        elif d.tp_size > world:
            raise RuntimeError(f"TP mismatch: engine tp_size={d.tp_size} > worker world {world} ({par})")
        if is35:
            _check_spmd_dims(st, (("dp_size", d.dp_size), ("pp_size", d.pp_size)))
    elif mode == "kimi":
        pmode = _mv(st, "parallel_mode") or {}
        if not (_mv(st, "spmd") or pmode):
            model._check_tp_equal(wtp)
        else:
            wdp, wcp = int(_mv(st, "dp_size", _mv(pmode, "decode_dp_size", 1)) or 1), int(_mv(st, "cp_size", _mv(pmode, "prefill_cp_size", 1)) or 1)
            if d.world_size > 1 and wtp != d.tp_size:
                raise RuntimeError(f"TP mismatch: worker tp_size={wtp} vs engine tp_size={d.tp_size}")
            if d.dp_size > 1 and wdp != d.dp_size:
                raise RuntimeError(f"DP mismatch: worker dp_size={wdp} vs engine dp_size={d.dp_size}")
            if wtp < 1 or wdp < 1 or wcp < 1:
                raise RuntimeError(f"invalid SPMD sizes: tp={wtp}, dp={wdp}, cp={wcp}")
    elif mode == "dsv41":
        if not (_mv(st, "spmd_parallel") or _mv(st, "parallel_summary")):
            model._check_tp_equal(wtp)
        elif type(s := _mv(st, "parallel_summary") or {}) is dict:
            for key in ("prefill_mode", "decode_mode"):
                if (mv := _mv(s, key)) is not None and mv not in _VALID_PARALLEL_MODES:
                    raise RuntimeError(f"worker parallel_summary[{key!r}] invalid: {mv!r}")
            _check_spmd_dims(s, (("pp_size", d.pp_size),), prefix="PP ")
    elif type(spmd := _mv(st, "spmd")) is dict:
        if (d.world_size > 1 or d.tp_size > 1) and int(_mv(spmd, "tp_size", 1) or 1) != d.tp_size:
            raise RuntimeError(f"TP mismatch: worker={_mv(spmd, 'tp_size')} vs engine={d.tp_size}")
        _check_spmd_dims(spmd, (("pp_size", d.pp_size), ("dp_size", d.dp_size), ("cp_size", d.cp_size)))
    elif wtp != d.tp_size:
        raise RuntimeError(f"TP mismatch: worker tp_size={wtp} vs engine tp_size={d.tp_size}")


for _fam in ("Qwen35", "Qwen38", "Kimi", "Dsv41", "Dsv32", "Glm5", "Glm53"):
    globals()[f"Tpu{_fam}ConfigError"] = type(f"Tpu{_fam}ConfigError", (ValueError,), {})
    globals()[f"Tpu{_fam}SpecConfigError"] = type(f"Tpu{_fam}SpecConfigError", (TpuSpecConfigError,), {})

class TpuMtpDraftProxyModel(TpuMtpDraftProxyBase): _spec_error_cls = TpuSpecConfigError
class TpuDsparkDraftProxyModel(TpuDsparkDraftProxyBase): _spec_error_cls = TpuSpecConfigError
class TpuMtpDraftKimiProxyModel(TpuMtpDraftProxyBase): _spec_error_cls = TpuKimiSpecConfigError
class TpuDsparkDraftDsv41ProxyModel(TpuDsparkDraftProxyBase): _spec_error_cls = TpuDsv41SpecConfigError
class TpuMtpDraftDsv32ProxyModel(TpuMtpDraftProxyBase): _spec_error_cls = TpuDsv32SpecConfigError
class TpuMtpDraftGlm5ProxyModel(TpuMtpDraftProxyBase): _spec_error_cls = TpuGlm5SpecConfigError
class TpuMtpDraftGlm53ProxyModel(TpuMtpDraftProxyBase): _spec_error_cls, supports_draft_kv_sync = TpuGlm53SpecConfigError, True


class TpuQwen3Model(TpuEngineFaceBase, QwenV3):
    @staticmethod
    def get_weight_cls(): return TpuQwen3Weight
    def _proxy_extra_args(self) -> TpuProxyExtraArgs:
        return TpuProxyExtraArgs(capture_aux_hidden=self._speculative_aux_active())
    def _check_worker_runner_state(self, runner_state) -> None:
        page_sz, num_pgs = _mv(runner_state, "page_size"), _mv(runner_state, "num_pages")
        self._check_kv_page(page_sz, label="page_size")
        self._check_kv_capacity(num_pgs)
        if type(page_sz) is int and type(num_pgs) is int and page_sz > 0 and num_pgs > 0 and self.model_config is not None:
            msl = int((self.model_config.max_seq_len if "max_seq_len" in dir(self.model_config) else 0) or 0)
            ppr = int(_mv(runner_state, "pages_per_rank") or num_pgs)
            if msl > 0 and msl > ppr * page_sz:
                raise RuntimeError(f"Qwen3 max_seq_len={msl} exceeds worker rank KV capacity {ppr} * {page_sz} = {ppr * page_sz}")
        _check_parallel_state(self, runner_state, "spmd_unified")

class TpuMtpDraftQwen3Model(TpuMtpDraftModelBase, TpuQwen3Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_worker_flag = TpuSpecConfigError, TpuMtpDraftProxyModel, "qwen_3_tpu_mtp", ("mtp_enabled", True, "Qwen3 MTP draft")

class TpuDsparkDraftQwen3Model(TpuMtpDraftModelBase, TpuQwen3Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_spec_kind = TpuSpecConfigError, TpuDsparkDraftProxyModel, "qwen_3_tpu_dspark", "dspark"
    @staticmethod
    def get_weight_cls(): return TpuDsparkDraftQwen3Weight
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(ds := read_hf_config_json(ckpt_path)) is not dict: raise ValueError(f"config.json missing under {ckpt_path}")
        if type(bb := _mv(ds, "transformer_layer_config", ds)) is not dict: raise TypeError("transformer_layer_config must be an object")
        cfg = cls._create_config_from_json(ckpt_path, bb)
        cfg.attn_config.is_causal, cfg.input_vocab_size, cfg.vocab_size, cfg.dspark_noise_token_id = False, int(bb["vocab_size"]), int(_mv(ds, "draft_vocab_size", bb["vocab_size"])), int(ds["mask_token_id"])
        tids = [int(x) for x in ds["aux_hidden_state_layer_ids"]]
        if _mv(ds, "speculators_model_type") == "dspark":
            tids = [x - 1 for x in tids]
            if any(x < 0 for x in tids): raise ValueError("Speculators DSpark aux_hidden_state_layer_ids must be positive")
        cfg.dspark_target_layer_ids, cfg.dspark_markov_rank, cfg.dspark_sample_from_anchor = tids, int(_mv(ds, "markov_rank", 0) or 0), bool(_mv(ds, "sample_from_anchor", False))
        if cfg.dspark_markov_rank <= 0: raise ValueError("Qwen3 DSpark requires markov_rank > 0")
        if (src := _mv(ds, "lm_head_source", "checkpoint")) not in ("checkpoint", "target"): raise ValueError("DSpark lm_head_source must be 'checkpoint' or 'target'")
        cfg.dspark_share_target_lm_head = src == "target"
        return cfg
    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        if not draft_model_config.dspark_share_target_lm_head: return ()
        tc, dc = target_model.model_config, draft_model_config
        if (bad := [f"{n}={tv!r}/{dv!r}" for n, tv, dv in (("hidden_size", tc.hidden_size, dc.hidden_size), ("vocab_size", tc.vocab_size, dc.vocab_size), ("data_type", tc.data_type, dc.data_type), ("enable_fp32_lm_head", tc.enable_fp32_lm_head, dc.enable_fp32_lm_head), ("normalize_lm_head_weight", tc.normalize_lm_head_weight, dc.normalize_lm_head_weight)) if tv != dv]):
            raise ValueError("DSpark cannot share incompatible target lm-head: " + ", ".join(bad))
        return (W.lm_head,)
    def _check_draft_worker_state(self) -> None:
        if _mv(self._last_runner_state, "dspark_draft_weights") == "random":
            raise TpuSpecConfigError("Qwen3 DSpARK draft worker fell back to random weights")
        self._require_draft_worker_flag("dspark_enabled", strict=True, label="Qwen3 DSpARK draft", layers_key="dspark_num_layers")


def resolve_tpu_qwen35_draft_spec(model_config: Any, config_json: Any) -> TpuMtpSpec:
    spec = resolve_mtp_spec_from_model_config(model_config, draft_model_type="qwen_3_5_tpu_mtp", error_cls=TpuQwen35SpecConfigError)
    if (hidden := read_dict_int(read_text_config(config_json, TpuQwen35SpecConfigError), "hidden_size", TpuQwen35SpecConfigError)) < 1: raise TpuQwen35SpecConfigError(f"hidden_size must be >= 1, got {hidden}")
    if (layers := read_mtp_layers(config_json, TpuQwen35SpecConfigError)) < 1: raise TpuQwen35SpecConfigError(f"ckpt missing MTP layers (mtp_num_hidden_layers={layers})")
    return replace(spec, hidden_size=hidden, mtp_num_layers=layers)
def _validate_qwen35_signature(cfg: Dict[str, Any], family_moe: Optional[bool]) -> None:
    if family_moe is None:
        for fam in (True, False):
            try:
                _validate_qwen35_signature(cfg, fam)
                return
            except TpuQwen35ConfigError:
                continue
        raise TpuQwen35ConfigError("config.json matches neither qwen3.5 moe nor dense signature")
    mt, arch = ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration") if family_moe else ("qwen3_5", "Qwen3_5ForConditionalGeneration")
    text = check_hf_signature(cfg, model_type=mt, arch=arch, err_cls=TpuQwen35ConfigError, require_text_config=True)
    if family_moe:
        if type(_mv(text, "num_experts")) is not int: raise TpuQwen35ConfigError(f"text_config.num_experts must be int, got {_mv(text, 'num_experts')!r}")
    elif type(_mv(text, "intermediate_size")) is not int: raise TpuQwen35ConfigError(f"text_config.intermediate_size must be int, got {_mv(text, 'intermediate_size')!r}")
    elif _mv(text, "num_experts") is not None: raise TpuQwen35ConfigError("dense config must not declare text_config.num_experts")
def _rpa_kv_cache_shape_mirror(num_pages: int, page_size: int, num_kv_heads: int, head_dim: int) -> Tuple[int, ...]:
    ah = (num_kv_heads * 2 + _RPA_PACKING - 1) // _RPA_PACKING * _RPA_PACKING
    return (num_pages, page_size, ah // _RPA_PACKING, _RPA_PACKING, (head_dim + 127) // 128 * 128)


def _qwen35_norm_dtype(raw: Any, default: str = "bfloat16") -> str:
    if raw is None: return default
    t = (raw if type(raw) is str else (raw.name if "name" in dir(raw) else str(raw))).strip().lower().rsplit(".", 1)[-1]
    if not t or t in ("auto", "type_invalid", "invalid", "none"): return default
    if t in ("bf16", "bfloat16", "type_bf16"): return "bfloat16"
    if t in ("fp32", "f32", "float32", "type_fp32"): return "float32"
    if t in ("fp16", "f16", "float16", "type_fp16"): return "float16"
    return t


def _check_qwen35_layer_table(model: Any, lt: Dict[str, Any], el: int, total_h: int) -> None:
    nl = total_h or int(model.model_config.num_layers or 0)
    seen_by_key: Dict[str, set] = {}
    for key, exp in (("gdn_layers", el), ("full_attn_layers", total_h - el)):
        if (wval := _mv(lt, key)) is None:
            continue
        if type(wval) in (list, tuple):
            if any(type(x) is not int or (nl > 0 and not 0 <= x < nl) for x in wval):
                raise RuntimeError(f"layer_table.{key} contains invalid layer index (expected int in [0, {nl})): {wval!r}")
            uniq = set(wval)
            if len(uniq) != len(wval):
                raise RuntimeError(f"layer_table.{key} contains duplicate layer indices: {wval!r}")
            if len(wval) != exp:
                raise RuntimeError(f"layer_table mismatch ({key}): worker={len(wval)} vs engine={exp}")
            seen_by_key[key] = uniq
        else:
            model._check_int_pairs("layer_table", lt, ((key, exp),))
    if len(seen_by_key) == 2 and (overlap := sorted(seen_by_key["gdn_layers"] & seen_by_key["full_attn_layers"])):
        raise RuntimeError(f"layer_table gdn_layers and full_attn_layers overlap: {overlap}")


class TpuQwen35ProxyModel(TpuProxyModel):
    supports_mixed_pd_step = True
    supports_layer_scoped_kv_copy = True
class _TpuQwen35EngineMixin(TpuEngineFaceBase):
    _qwen35_family_moe, _qwen35_config_json, _supports_pd_prefix_cache = False, None, True
    _default_prefill_token_buckets = (128, 256, 512, 1024, 2048, 4096, 8192)
    _strict_prefill_bucket_limit = _auto_enable_chunked_prefill = False
    @staticmethod
    def get_weight_cls(): return TpuQwen35Weight
    def _proxy_class(self): return TpuQwen35ProxyModel
    def _qwen35_linear_dtypes(self) -> Tuple[str, str]:
        mc, kv = self.model_config, self.kv_cache_config
        lc = mc.linear_attention_config if (mc is not None and "linear_attention_config" in dir(mc)) else None
        kv_s = kv.ssm_state_dtype if (kv is not None and "ssm_state_dtype" in dir(kv)) else None
        s_kv = _qwen35_norm_dtype(kv_s, "")
        s_raw = s_kv if s_kv else (lc.ssm_state_dtype if (lc is not None and "ssm_state_dtype" in dir(lc)) else None)
        c_raw = (lc.conv_state_dtype if (lc is not None and "conv_state_dtype" in dir(lc)) else None) or (mc.data_type if (mc is not None and "data_type" in dir(mc)) else None)
        return _qwen35_norm_dtype(s_raw, "bfloat16"), _qwen35_norm_dtype(c_raw, "bfloat16")
    def _qwen35_expected_block_bytes(self) -> Optional[Dict[str, int]]:
        mc, kv, par = self.model_config, self.kv_cache_config, self.parallelism_config
        if mc is None or kv is None or "attn_config" not in dir(mc) or "linear_attention_config" not in dir(mc): return None
        page = int((kv.seq_size_per_block if "seq_size_per_block" in dir(kv) else 0) or 0)
        a, lc, tp = mc.attn_config, mc.linear_attention_config, max(1, int((par.tp_size if (par is not None and "tp_size" in dir(par)) else 1) or 1))
        if page <= 0 or a is None or lc is None: return None
        kvh, hd = int((a.kv_head_num if "kv_head_num" in dir(a) else 0) or 0), int((a.size_per_head if "size_per_head" in dir(a) else 0) or 0)
        nk, nv, dk, dv, ck = int((lc.linear_num_key_heads if "linear_num_key_heads" in dir(lc) else 0) or 0), int((lc.linear_num_value_heads if "linear_num_value_heads" in dir(lc) else 0) or 0), int((lc.linear_key_head_dim if "linear_key_head_dim" in dir(lc) else 0) or 0), int((lc.linear_value_head_dim if "linear_value_head_dim" in dir(lc) else 0) or 0), int((lc.linear_conv_kernel_dim if "linear_conv_kernel_dim" in dir(lc) else 0) or 0)
        if kvh <= 0 or hd <= 0 or nv <= 0 or dk <= 0 or dv <= 0: return None
        from rtp_llm.tpu.engine.proxy.kv_sync import rpa_packed_block_bytes
        lk, lv = max(1, nk // tp), max(1, nv // tp)
        sdt, cdt = self._qwen35_linear_dtypes()
        eb = lambda dt: 4 if dt == "float32" else 2
        return {"full": rpa_packed_block_bytes(page, max(1, kvh // tp), hd, 2), "linear": (lv * dv * dk) * eb(sdt) + (max(0, ck - 1) * (2 * lk * dk + lv * dv)) * eb(cdt)}
    def _ensure_worker_ready(self) -> None:
        if self._is_draft_face or self.model_config is None or "linear_attention_config" not in dir(self.model_config):
            super()._ensure_worker_ready()
            return
        from rtp_llm.tpu.engine.config.tpu_config import _CONFIG_STATE, TPU_WORKER_INIT_CONFIG_ENV
        import json as _json
        sdt, cdt = self._qwen35_linear_dtypes()
        mc = self.model_config
        mcb = int(mc._tpu_max_context_batch_size) if ("_tpu_max_context_batch_size" in dir(mc) and int(mc._tpu_max_context_batch_size or 0) > 0) else (int(mc.max_context_batch_size) if ("max_context_batch_size" in dir(mc) and int(mc.max_context_batch_size or 0) > 0) else 0)
        env_s = str(_mv(os.environ, "RTP_LLM_TPU_PREFILL_S_MAX") or "").strip()
        extra_init = {"ssm_state_dtype": sdt, "conv_state_dtype": cdt, **({"max_context_batch_size": mcb} if mcb > 0 else {}), **({"prefill_s_max": int(env_s)} if env_s else {})}
        if (act := _CONFIG_STATE.active) is not None:
            prev = dict(act.worker_init_config)
            for k, v in extra_init.items(): act.worker_init_config.setdefault(k, v)
            try: super()._ensure_worker_ready()
            finally:
                act.worker_init_config.clear()
                act.worker_init_config.update(prev)
            return
        prev_env = _mv(os.environ, TPU_WORKER_INIT_CONFIG_ENV)
        frag = _json.loads(prev_env) if prev_env else {}
        for k, v in extra_init.items(): frag.setdefault(k, v)
        os.environ[TPU_WORKER_INIT_CONFIG_ENV] = _json.dumps(frag, sort_keys=True)
        try: super()._ensure_worker_ready()
        finally:
            if prev_env is None: os.environ.pop(TPU_WORKER_INIT_CONFIG_ENV, None)
            else: os.environ[TPU_WORKER_INIT_CONFIG_ENV] = prev_env
    @classmethod
    def configure_engine_config(cls, engine_config, model_config) -> None:
        from rtp_llm.tpu.engine.config.tpu_config import apply_qwen35_mixed_scheduler_default
        rc = engine_config.runtime_config if (engine_config is not None and "runtime_config" in dir(engine_config)) else None
        fifo = rc.fifo_scheduler_config if (rc is not None and "fifo_scheduler_config" in dir(rc)) else None
        mcb = int(fifo.max_context_batch_size or 0) if (fifo is not None and "max_context_batch_size" in dir(fifo)) else 0
        if mcb > 0 and model_config is not None: model_config._tpu_max_context_batch_size = mcb
        apply_qwen35_mixed_scheduler_default(model_type=model_config.model_type, role_type=engine_config.pd_sep_config.role_type, parallelism_config=engine_config.parallelism_config, sp_config=engine_config.sp_config, runtime_config=engine_config.runtime_config, model_config=model_config)
        super().configure_engine_config(engine_config, model_config)
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg_json := read_hf_config_json(ckpt_path)) is dict: _validate_qwen35_signature(cfg_json, family_moe=cls._qwen35_family_moe)
        cfg = cls._init_multimodal_config(super()._create_config(ckpt_path), ckpt_path)
        if type(cfg_json) is dict and "tie_word_embeddings" in cfg_json and (type(tc := _mv(cfg_json, "text_config")) is not dict or "tie_word_embeddings" not in tc): cfg.tie_word_embeddings = bool(cfg_json["tie_word_embeddings"])
        return cfg
    @classmethod
    def _post_build_model_config(cls, model_config) -> None:
        super()._post_build_model_config(model_config)
        apply_vit_separation_mm_flag(cls.__name__, model_config)
    def _after_weights_load(self) -> None: self._qwen35_config_json = read_hf_config_json(p) if (p := self.model_config.ckpt_path or "") else None
    def _check_worker_runner_state(self, runner_state) -> None:
        self._check_runner_name(runner_state, _QWEN35_RUNNER_NAME)
        pools = _mv(runner_state, "pools") or {}
        self._check_required_keys(pools, _QWEN35_POOL_TAGS, label="pools", optional=(_TAG_DRAFT_KV,))
        check_compact_mamba_echo("gdn_state", _mv(pools, "gdn_state") or {})
        if not self._is_draft_face and self.model_config is not None and "linear_attention_config" in dir(self.model_config):
            gdn, (exp_sdt, exp_cdt) = _mv(pools, "gdn_state") or {}, self._qwen35_linear_dtypes()
            for dk_key, exp_dt in (("ssm_state_dtype", exp_sdt), ("conv_state_dtype", exp_cdt)):
                if (wdt := _mv(gdn, dk_key)) is not None and _qwen35_norm_dtype(wdt, "") != exp_dt: raise RuntimeError(f"worker gdn_state.{dk_key}={wdt!r} != engine {exp_dt!r}")
        draft = _mv(pools, _TAG_DRAFT_KV)
        if _mv(runner_state, "mtp_enabled"):
            if type(db := _mv(draft, "num_blocks")) is not int or db < 1: raise RuntimeError(f"worker mtp_enabled=True but pools.{_TAG_DRAFT_KV}.num_blocks={db!r}")
        elif draft is not None: raise RuntimeError(f"worker mtp_enabled is off but pools includes {_TAG_DRAFT_KV!r}")
        kv_pool = _check_pool_kv(self, pools, _TAG_FULL_ATTN_KV)
        if not _mv(runner_state, "weights_ready"): raise RuntimeError("worker weights_ready=False")
        if (summary := _mv(runner_state, "config") or {}):
            if self._is_draft_face and "is_mtp" in dir(self.model_config) and bool(self.model_config.is_mtp):
                self._check_int_pairs("geometry", summary, (("hidden_size", self.model_config.hidden_size),))
                if (mtp_s := _mv(summary, "mtp") or {}):
                    self._check_int_pairs("mtp", mtp_s, (("num_layers", self.model_config.num_layers),))
            else:
                self._check_layers_and_hidden(summary)
                self._check_int_pairs("geometry", summary, (("vocab_size", self.model_config.vocab_size),))
                if (lt := _mv(summary, "layer_table") or {}):
                    el = _linear_layer_count(self.model_config)
                    total_h = len(self.model_config.hybrid_attention_config.hybrid_attention_types or [])
                    _check_qwen35_layer_table(self, lt, el, total_h)
                if (fa := _mv(summary, "full_attn_geometry") or {}):
                    a = self.model_config.attn_config
                    self._check_int_pairs("full-attn geometry", fa, (("num_heads", a.head_num), ("num_kv_heads", a.kv_head_num), ("head_dim", a.size_per_head)))
                if (wt := _mv(summary, "tie_word_embeddings")) is not None and bool(wt) != bool(self.model_config.tie_word_embeddings): raise RuntimeError(f"tie_word_embeddings mismatch: worker={wt} vs engine={self.model_config.tie_word_embeddings}")
                if (moe := _mv(summary, "moe") or {}) and self._qwen35_family_moe is not None and (wm := _mv(moe, "is_moe")) is not None and bool(wm) != bool(self._qwen35_family_moe): raise RuntimeError(f"family mismatch: worker moe.is_moe={wm} vs engine={self._qwen35_family_moe}")
                if self._is_draft_face and self._qwen35_config_json is not None and (mtp_s := _mv(summary, "mtp") or {}):
                    self._check_int_pairs("mtp", mtp_s, (("num_layers", read_mtp_layers(self._qwen35_config_json, TpuQwen35SpecConfigError)),))
        if (kvs := _mv(runner_state, "kv_pool") or {}) and type(shape := _mv(kvs, "shape")) in (list, tuple):
            if (kb := _mv(kvs, "kv_bits")) is not None and int(kb) != 16: raise RuntimeError(f"kv_pool kv_bits={kb} (expected 16)")
            blocks = _mv(kv_pool, "num_blocks") if _mv(kv_pool, "num_blocks") is not None else (_mv(kvs, "num_blocks") if _mv(kvs, "num_blocks") is not None else _mv(kvs, "num_pages"))
            page = _mv(kv_pool, "page_tokens") if _mv(kv_pool, "page_tokens") is not None else (_mv(kvs, "page_tokens") if _mv(kvs, "page_tokens") is not None else _mv(kvs, "page_size"))
            if blocks is not None and page is not None:
                a, shards, ktp, eff = self.model_config.attn_config, int(_mv(kvs, "kv_shards", 1) or 1), int(_mv(kvs, "tp_size", 1) or 1), int(_mv(kvs, "pages_per_rank") or blocks)
                if shards > 1 and _mv(kvs, "pages_per_rank") is not None and eff * shards != int(blocks): raise RuntimeError(f"kv_pool shard capacity mismatch: {eff} * {shards} != {blocks}")
                exp = _rpa_kv_cache_shape_mirror(eff, int(page), max(1, rkvh // ktp) if (rkvh := int(a.kv_head_num or 0)) else 0, int(a.size_per_head or 0))
                if [int(v) for v in shape] != [int(v) for v in exp]: raise RuntimeError(f"kv_pool shape drift: worker={list(shape)} vs expected={list(exp)}")
        _check_parallel_state(self, runner_state, "qwen35")
    def _proxy_extra_args(self) -> TpuProxyExtraArgs:
        st = self._last_runner_state or {}
        cap = self._last_runner_mtp_enabled() or (self.model_config is not None and (int(self.model_config.num_nextn_predict_layers or 0) > 0 or int(self.model_config.gen_num_per_cycle or 0) > 1)) or is_sp_config_active(self.sp_config)
        return TpuProxyExtraArgs(kv_cache_tag="full", kv_cache_head_dim=int(self.model_config.attn_config.size_per_head or 256), capture_aux_hidden=cap, supports_pd_prefix_cache=True, max_prefill_tokens=self._resolved_max_prefill_tokens(), native_pd=self._native_pd_extra_options(expected_block_bytes=self._qwen35_expected_block_bytes()), supports_device_lm_head=bool(_mv(st, "supports_device_lm_head", False)), supports_device_sampling=bool(_mv(st, "supports_device_sampling", False)))

class TpuQwen35MoeModel(_TpuQwen35EngineMixin, Qwen35Moe): _qwen35_family_moe = True
class TpuQwen35DenseModel(_TpuQwen35EngineMixin, Qwen35Dense): _qwen35_family_moe = False
class TpuMtpDraftQwen35ProxyModel(TpuMtpDraftProxyBase):
    _spec_error_cls, hidden_width, supports_draft_kv_sync = TpuQwen35SpecConfigError, None, True
    def __init__(self, *args, gen_num_per_circle: int = 1, hidden_width: Optional[int] = None, **kwargs):
        super().__init__(*args, gen_num_per_circle=gen_num_per_circle, **kwargs)
        self.hidden_width = hidden_width
    def _validate_seed_hidden_shape(self, inputs: Dict[str, Any]) -> None:
        if self.hidden_width is not None and (dims := extract_seed_hidden_shape(inputs)) is not None and (not dims or dims[-1] != int(self.hidden_width)): raise TpuQwen35SpecConfigError(f"MTP seed hidden shape {dims} width != hidden {self.hidden_width}")
class TpuMtpDraftQwen35Model(TpuMtpDraftModelBase, TpuQwen35MoeModel, Qwen35MoeMTP):
    _qwen35_family_moe, _mtp_spec_error_cls, _draft_proxy_cls, _expected_target_model_cls, _draft_model_label, _draft_worker_flag = None, TpuQwen35SpecConfigError, TpuMtpDraftQwen35ProxyModel, (TpuQwen35MoeModel, TpuQwen35DenseModel), "qwen_3_5_tpu_mtp", ("mtp_enabled", False, "Qwen3.5 MTP draft")
    _supports_draft_pd_prefix_cache = True
    @classmethod
    def _parse_moe_config(cls, config_json: Dict[str, Any], config) -> None: (Qwen35Moe if _mv(config_json, "num_experts") is not None else Qwen35Dense)._parse_moe_config(config_json, config)
    def _resolve_mtp_spec(self):
        if self._qwen35_config_json is None: raise TpuQwen35SpecConfigError("MTP draft missing ckpt config.json (_qwen35_config_json unset)")
        return resolve_tpu_qwen35_draft_spec(self.model_config, self._qwen35_config_json)
    def _draft_proxy_extra_args(self, spec) -> TpuProxyExtraArgs: return _draft_proxy_args(self, tag_map={"full": _TAG_DRAFT_KV, "default": _TAG_DRAFT_KV}, hidden_width=spec.hidden_size)


@dataclass(frozen=True)
class Qwen38HiddenGeometry:
    hidden_size: int
    hc_count: int
    @classmethod
    def from_text_config(cls, text_config: Any) -> "Qwen38HiddenGeometry":
        if type(text_config) is not dict: raise TpuQwen38SpecConfigError(f"text_config must be dict, got {type(text_config).__name__}")
        if (h := read_dict_int(text_config, "hidden_size", TpuQwen38SpecConfigError)) < 1: raise TpuQwen38SpecConfigError(f"hidden_size must be >= 1, got {h}")
        if (hc := read_dict_int(text_config, "hc_count", TpuQwen38SpecConfigError)) < 2: raise TpuQwen38SpecConfigError(f"hc_count must be >= 2, got {hc}")
        return cls(hidden_size=h, hc_count=hc)
    @property
    def hc_dim(self) -> int: return self.hc_count * self.hidden_size
    @property
    def plain_hidden_width(self) -> int: return self.hidden_size
    def classify_hidden_width(self, width: Any) -> str:
        if type(width) is not int: raise TpuQwen38SpecConfigError(f"hidden width must be int, got {width!r}")
        if width == self.hc_dim: return HIDDEN_WIDTH_MTP_SEED
        if width == self.hidden_size: return HIDDEN_WIDTH_PLAIN
        raise TpuQwen38SpecConfigError(f"hidden width {width} matches neither hc_dim={self.hc_dim} nor hidden={self.hidden_size}")
    def is_mtp_seed_hidden(self, shape: Sequence[int]) -> bool:
        if not (dims := list(shape) if shape is not None else []): raise TpuQwen38SpecConfigError(f"hidden shape must be non-empty, got {shape!r}")
        return self.classify_hidden_width(dims[-1]) == HIDDEN_WIDTH_MTP_SEED

def resolve_tpu_qwen38_draft_spec(model_config: Any, config_json: Any) -> TpuMtpSpec:
    spec = resolve_mtp_spec_from_model_config(model_config, draft_model_type="qwen_4_exp_tpu_mtp", error_cls=TpuQwen38SpecConfigError)
    geom = Qwen38HiddenGeometry.from_text_config(read_text_config(config_json, TpuQwen38SpecConfigError))
    if (layers := read_mtp_layers(config_json, TpuQwen38SpecConfigError)) < 1: raise TpuQwen38SpecConfigError(f"ckpt missing MTP layers (mtp_num_hidden_layers={layers})")
    return replace(spec, geometry=geom, mtp_num_layers=layers)

def _validate_qwen38_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    text = check_hf_signature(cfg, model_type="qwen4_exp", arch="Qwen4ExpForConditionalGeneration", err_cls=TpuQwen38ConfigError, require_text_config=True)
    if type(_mv(text, "mtp")) is not dict: raise TpuQwen38ConfigError("text_config missing nested mtp dict")
    if type(quant := _mv(cfg, "quantization_config")) is not dict: raise TpuQwen38ConfigError(f"quantization_config must be dict, got {type(quant).__name__}")
    method = str(_mv(quant, "quant_method") or "")
    if method == "fp8":
        if type(block := _mv(quant, "weight_block_size")) not in (list, tuple) or list(block) != [128, 128]: raise TpuQwen38ConfigError(f"fp8 weight_block_size must be [128, 128], got {block!r}")
    elif method == "modelopt":
        if str(_mv(quant, "quant_algo") or "").upper() != "NVFP4": raise TpuQwen38ConfigError(f"modelopt quant_algo must be 'NVFP4', got {_mv(quant, 'quant_algo')!r}")
        if type(group_size := _mv(quant, "group_size")) is not int or group_size != 16: raise TpuQwen38ConfigError(f"modelopt NVFP4 group_size must be 16, got {group_size!r}")
        if _mv(quant, "with_input_scale") is not True: raise TpuQwen38ConfigError(f"modelopt NVFP4 with_input_scale must be True, got {_mv(quant, 'with_input_scale')!r}")
    else: raise TpuQwen38ConfigError(f"unsupported quant_method {method!r}; expected 'fp8' or 'modelopt'")
    return text

_validate_qwen38_signature = _validate_qwen38_cfg


class TpuQwen38Model(TpuEngineFaceBase, Qwen4Exp):
    qwen38_geometry = _qwen38_config_json = None
    _supports_pd_prefix_cache = True
    @staticmethod
    def get_weight_cls(): return TpuQwen38Weight
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict: _validate_qwen38_cfg(cfg)
        return cls._init_multimodal_config(super()._create_config(ckpt_path), ckpt_path)
    @classmethod
    def _parse_mm_config(cls, config_json: Dict[str, Any], config) -> None:
        if type(config_json) is dict and type(_mv(config_json, "vision_config")) is dict and "vision_start_token_id" in config_json and "vision_end_token_id" in config_json:
            Qwen4Exp._parse_mm_config(config_json, config)
            return
        config.mm_model_config.is_multimodal = False
    @classmethod
    def _parse_normalization_config(cls, config_json: Dict[str, Any], config) -> None:
        super()._parse_normalization_config(config_json, config)
        config.has_post_decoder_layernorm = False
    @classmethod
    def configure_engine_config(cls, engine_config: Any, model_config: Any) -> None:
        if (kv_cfg := engine_config.kv_cache_config if engine_config is not None else None) is not None:
            if int(kv_cfg.seq_size_per_block) in (0, 8, 16, 64):
                if int(kv_cfg.kernel_seq_size_per_block) in (0, int(kv_cfg.seq_size_per_block)): kv_cfg.kernel_seq_size_per_block = 128
                kv_cfg.seq_size_per_block = 128
            if int(kv_cfg.kernel_seq_size_per_block) == 0: kv_cfg.kernel_seq_size_per_block = 128
            if int(kv_cfg.seq_size_per_block) != 128 or int(kv_cfg.kernel_seq_size_per_block) != 128:
                raise TpuQwen38ConfigError(f"qwen4_exp TPU requires 128-token KV cache pages (got seq_size_per_block={kv_cfg.seq_size_per_block}, kernel_seq_size_per_block={kv_cfg.kernel_seq_size_per_block})")
        super().configure_engine_config(engine_config, model_config)
    @classmethod
    def _post_build_model_config(cls, model_config: Any) -> None:
        if (attn := model_config.attn_config if model_config is not None else None) is not None:
            if int(attn.tokens_per_block) in (0, 8, 16, 64):
                if int(attn.kernel_tokens_per_block) in (0, int(attn.tokens_per_block)): attn.kernel_tokens_per_block = 128
                attn.tokens_per_block = 128
            if int(attn.kernel_tokens_per_block) == 0: attn.kernel_tokens_per_block = 128
            if int(attn.tokens_per_block) != 128 or int(attn.kernel_tokens_per_block) != 128:
                raise TpuQwen38ConfigError(f"qwen4_exp TPU requires 128-token physical and kernel cache pages (got tokens_per_block={attn.tokens_per_block}, kernel_tokens_per_block={attn.kernel_tokens_per_block})")
        super()._post_build_model_config(model_config)
        apply_vit_separation_mm_flag(cls.__name__, model_config)
    def _after_weights_load(self) -> None:
        if type(raw := read_hf_config_json(ckpt := self.model_config.ckpt_path or "")) is not dict: raise TpuQwen38ConfigError(f"ckpt config.json unreadable ({ckpt!r})")
        self._qwen38_config_json, self.qwen38_geometry = raw, Qwen38HiddenGeometry.from_text_config(_validate_qwen38_cfg(raw))
    def _check_worker_runner_state(self, runner_state) -> None:
        self._check_runner_name(runner_state, _QWEN38_RUNNER_NAME)
        if self._is_draft_face:
            if (summary := _mv(runner_state, "config") or {}):
                self._check_int_pairs("geometry", summary, (("hidden_size", self.model_config.hidden_size),))
                if (hc := _mv(summary, "hyper_connection") or {}) and self.qwen38_geometry is not None:
                    self._check_int_pairs("hyper_connection", hc, (("hc_count", self.qwen38_geometry.hc_count), ("hc_dim", self.qwen38_geometry.hc_dim)))
                if (mtp_s := _mv(summary, "mtp") or {}):
                    self._check_int_pairs("mtp", mtp_s, (("num_layers", self.model_config.num_layers),))
            return
        pools = _mv(runner_state, "pools") or {}
        if pools and (missing := [t for t in _QWEN38_POOL_TAGS if t not in pools]): raise RuntimeError(f"worker pools missing qwen38 tags {missing}")
        _check_pool_kv(self, pools, _TAG_QSA_KV)
        if (summary := _mv(runner_state, "config") or {}):
            self._check_layers_and_hidden(summary)
            if (hc := _mv(summary, "hyper_connection") or {}) and self.qwen38_geometry is not None:
                self._check_int_pairs("hyper_connection", hc, (("hc_count", self.qwen38_geometry.hc_count), ("hc_dim", self.qwen38_geometry.hc_dim)))
        _check_parallel_state(self, runner_state, "qwen38")
    def _proxy_extra_args(self) -> TpuProxyExtraArgs:
        st = self._last_runner_state or {}
        return TpuProxyExtraArgs(kv_cache_tag="full", kv_cache_head_dim=_head_dim_value(self.model_config), capture_aux_hidden=self._last_runner_mtp_enabled(), supports_pd_prefix_cache=True, native_pd=self._native_pd_extra_options(), supports_device_lm_head=bool(_mv(st, "supports_device_lm_head", False)), supports_device_sampling=bool(_mv(st, "supports_device_sampling", False)))

class TpuMtpDraftQwen38ProxyModel(TpuMtpDraftProxyBase):
    _spec_error_cls, hidden_geometry, supports_draft_kv_sync = TpuQwen38SpecConfigError, None, True
    def __init__(self, *args, gen_num_per_circle: int = 1, hidden_geometry: Optional[Qwen38HiddenGeometry] = None, **kwargs):
        super().__init__(*args, gen_num_per_circle=gen_num_per_circle, **kwargs)
        self.hidden_geometry = hidden_geometry
    def _validate_seed_hidden_shape(self, inputs: Dict[str, Any]) -> None:
        if (g := self.hidden_geometry) is not None and (dims := extract_seed_hidden_shape(inputs)) is not None and not g.is_mtp_seed_hidden(dims):
            raise TpuQwen38SpecConfigError(f"MTP seed hidden shape {dims} is not pre-mixer [B, hc_dim={g.hc_dim}] (got plain width {g.plain_hidden_width})")
class TpuMtpDraftQwen38Model(TpuMtpDraftModelBase, TpuQwen38Model, Qwen4ExpMTP):
    _mtp_spec_error_cls, _draft_proxy_cls, _expected_target_model_cls, _draft_model_label, _draft_worker_flag = TpuQwen38SpecConfigError, TpuMtpDraftQwen38ProxyModel, (TpuQwen38Model,), "qwen_4_exp_tpu_mtp", ("mtp_enabled", False, "Qwen3.8 MTP draft")
    _supports_draft_pd_prefix_cache = True
    @staticmethod
    def _configure_precision_recipe(config: Any) -> None:
        raw = str(config.quantization or "").strip().lower()
        if "_qwen4_fp8_source" in dir(config) and bool(config._qwen4_fp8_source) and raw in ("fp8", "fp8_per_block", "fp8-per-block"):
            config.quantization = None
        elif "_qwen4_nvfp4_source" in dir(config) and bool(config._qwen4_nvfp4_source) and raw in ("nvfp4", "modelopt_fp4", "modelopt-fp4"):
            config.quantization = None
        if "_configure_precision_recipe" in dir(Qwen4ExpMTP):
            Qwen4ExpMTP._configure_precision_recipe(config)
    def _resolve_mtp_spec(self): return resolve_tpu_qwen38_draft_spec(self.model_config, self._qwen38_config_json)
    def _draft_proxy_extra_args(self, spec) -> TpuProxyExtraArgs: return _draft_proxy_args(self, tag_map=_QWEN38_DRAFT_TAG_MAP, hidden_geometry=spec.geometry)


class TpuKimiModel(TpuEngineFaceBase, KimiLinear):
    _kda_slot_capacity: Optional[int] = None
    _default_prefill_token_buckets = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    _strict_prefill_bucket_limit = _auto_enable_chunked_prefill = True
    @staticmethod
    def get_weight_cls(): return TpuKimiWeight
    @classmethod
    def configure_engine_config(cls, engine_config, model_config) -> None:
        if engine_config is not None and engine_config.kv_cache_config is not None and bool(engine_config.kv_cache_config.reuse_cache): raise TpuKimiConfigError("kimi_linear_tpu does not support reuse_cache=True (KDA recurrent state prefix replay is unbridged)")
        super().configure_engine_config(engine_config, model_config)
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict:
            check_hf_signature(cfg, model_type="kimi_linear", arch="KimiLinearForCausalLM", err_cls=TpuKimiConfigError)
            if type(lin := _mv(cfg, "linear_attn_config")) is not dict: raise TpuKimiConfigError(f"linear_attn_config must be dict, got {type(lin).__name__}")
        return KimiLinear._create_config(ckpt_path)
    def _on_worker_handshake_skipped(self) -> None:
        self._kda_slot_capacity = None
        super()._on_worker_handshake_skipped()
    def _check_worker_runner_state(self, runner_state) -> None:
        pools = _mv(runner_state, "pools") or {}
        kda_pool = _mv(pools, "kda_state") or {}
        self._kda_slot_capacity = int(kda_pool["slots"]) if _mv(kda_pool, "slots") else None
        if self._kda_slot_capacity is not None and int(self.max_generate_batch_size or 0) > 0 and (self._kda_slot_capacity - 1) < int(self.max_generate_batch_size):
            raise RuntimeError(f"kda_state.slots={self._kda_slot_capacity} insufficient for max_generate_batch_size={self.max_generate_batch_size}")
        check_compact_mamba_echo("kda_state", kda_pool)
        _check_pool_kv(self, pools, "mla_kv")
        if (summary := _mv(runner_state, "config") or {}):
            self._check_layers_and_hidden(summary)
            if (mla := _mv(summary, "mla_geometry") or {}): self._check_mla(mla, with_q=False)
            if (wkda := _mv(summary, "kda_layers")) is not None and len(wkda) != (el := _linear_layer_count(self.model_config)): raise RuntimeError(f"KDA layer count mismatch: worker={len(wkda)} vs engine={el}")
        if _mv(runner_state, "mtp_enabled") and (type(mb := _mv(runner_state, "mtp_num_blocks")) is not int or mb < 1): raise RuntimeError(f"worker mtp_enabled=True but mtp_num_blocks={mb!r}")
        _check_parallel_state(self, runner_state, "kimi")
    def _proxy_extra_args(self) -> TpuProxyExtraArgs:
        hd = (a.kv_lora_rank + a.rope_head_dim) if (self.model_config is not None and (a := self.model_config.attn_config) is not None and type(a.kv_lora_rank) is int and type(a.rope_head_dim) is int and (a.kv_lora_rank + a.rope_head_dim) > 0) else None
        return TpuProxyExtraArgs(kv_cache_tag="full", kv_cache_head_dim=hd, native_pd=self._native_pd_extra_options(), max_prefill_tokens=self._resolved_max_prefill_tokens())

class TpuMtpDraftKimiModel(TpuMtpDraftModelBase, TpuKimiModel):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_worker_flag = TpuKimiSpecConfigError, TpuMtpDraftKimiProxyModel, "kimi_linear_tpu_mtp", ("mtp_enabled", False, "Kimi MTP draft")


def validate_dsv41_dspark_ckpt(text_config: Any) -> None:
    if type(text_config) is not dict: raise TpuDsv41SpecConfigError(f"text_config must be dict, got {type(text_config).__name__}")
    if type(nextn := _mv(text_config, "num_nextn_predict_layers")) is not int or nextn < 1: raise TpuDsv41SpecConfigError(f"text_config.num_nextn_predict_layers must be int >= 1, got {nextn!r}")
    for key in ("dspark_noise_token_id", "dspark_target_layer_ids", "dspark_markov_rank"):
        if _mv(text_config, key) is None: raise TpuDsv41SpecConfigError(f"text_config.{key} is missing")

class TpuDsv41Model(TpuEngineFaceBase, DeepSeekV41):
    _worker_tag_block_bytes: Dict[str, int] = {}
    @staticmethod
    def get_weight_cls(): return TpuDsv41Weight
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict:
            text = check_hf_signature(cfg, model_type="deepseek_v41", arch="DeepseekV41ForCausalLM", err_cls=TpuDsv41ConfigError, require_text_config=True)
            ratios, kv_sources = _mv(text, "compress_ratios"), _mv(text, "kv_source_layer_ids")
            for name, val in (("compress_ratios", ratios), ("kv_source_layer_ids", kv_sources)):
                if type(val) is not list or not val or any(type(v) is not int for v in val): raise TpuDsv41ConfigError(f"text_config.{name} must be non-empty int list, got {val!r}")
            if type(nl := _mv(text, "num_hidden_layers")) is not int or nl <= 0 or len(ratios) < nl: raise TpuDsv41ConfigError(f"text_config.num_hidden_layers / compress_ratios invalid: nl={nl!r}")
            if not ([i for i in kv_sources if 0 <= i < nl and ratios[i] == 2] and [i for i in kv_sources if 0 <= i < nl and ratios[i] == 1]): raise TpuDsv41ConfigError("kv_source_layer_ids must include both ratio-2 and ratio-1 sources")
            _check_quant_fp8(cfg, TpuDsv41ConfigError, block=(32, 32), expert_dtype="fp4")
        return cls._init_multimodal_config(super()._create_config(ckpt_path), ckpt_path)
    @classmethod
    def _post_build_model_config(cls, model_config) -> None:
        super()._post_build_model_config(model_config)
        apply_vit_separation_mm_flag(cls.__name__, model_config)
    def _on_worker_handshake_skipped(self) -> None:
        self._worker_tag_block_bytes = {}
        super()._on_worker_handshake_skipped()
    def _check_worker_runner_state(self, runner_state) -> None:
        self._check_runner_name(runner_state, _DSV41_RUNNER_NAME)
        if self._is_draft_face: return
        wtags, per_tag = set(_mv(runner_state, "tags") or []), _mv(_mv(runner_state, "pools_summary") or {}, "per_tag") or {}
        if not wtags and not per_tag: raise RuntimeError(f"worker state missing pool tags (expected {list(_DSV41_POOL_TAGS)})")
        if per_tag and set(per_tag) != wtags: raise RuntimeError(f"worker pool tags inconsistent: tags={sorted(wtags)} vs per_tag={sorted(per_tag)}")
        if (etags := self._engine_pool_tags()) != wtags: raise RuntimeError(f"pool tags mismatch: worker={sorted(wtags)} vs engine={sorted(etags)}")
        self._check_kv_page(_mv(runner_state, "block_size"), label="block_size", always_check_kernel=True)
        tag_bytes: Dict[str, int] = {}
        if per_tag:
            if (known := {t: n for t, e in per_tag.items() if (n := _mv(e, "num_blocks")) is not None}):
                if len(set(known.values())) != 1: raise RuntimeError(f"worker per-tag num_blocks disagree: {known}")
                self._check_kv_capacity(next(iter(known.values())))
            for wt, e in per_tag.items():
                if type(e) is not dict: continue
                if type(g := _mv(e, "geometry")) is dict and type(_mv(g, "block_bytes")) is int and g["block_bytes"] > 0: tag_bytes[str(wt)] = int(g["block_bytes"])
                elif type(tb := _mv(e, "array_bytes_total")) is int and type(nb := _mv(e, "num_blocks")) is int and nb > 0 and (lyrs := _mv(e, "layers") or ()) and (d := nb * len(lyrs)) > 0 and tb % d == 0: tag_bytes[str(wt)] = tb // d
        self._worker_tag_block_bytes = tag_bytes
        if (wlayers := list(_mv(runner_state, "layers") or [])):
            nl, pp = int(self.model_config.num_layers), int(_mv(runner_state, "pp_size", 1) or 1)
            ids = _check_pp_layers(wlayers, nl, pp)
            if pp <= 1:
                elbt, wset = self._engine_pool_layers_by_tag(), set(ids)
                for tag in wtags:
                    if (wc := len(set(_mv(_mv(per_tag, tag) or {}, "layers") or ()) & wset)) != (ec := len(_mv(elbt, tag, set()))): raise RuntimeError(f"pool layer count mismatch ({tag}): worker={wc} vs engine={ec}")
        _check_parallel_state(self, runner_state, "dsv41")
    def _engine_pool_tags(self) -> set: return set(self._engine_pool_layers_by_tag())
    def _engine_pool_layers_by_tag(self) -> Dict[str, set]:
        out: Dict[str, set] = {}
        for lid, lyr in enumerate(self.model_config.kv_cache_spec_descs or []):
            for d in lyr or []:
                if d.tag: out.setdefault(_mv(_DSV41_TAG_MAP, str(d.tag), str(d.tag)), set()).add(int(lid))
        return out
    def _proxy_extra_args(self) -> TpuProxyExtraArgs:
        return TpuProxyExtraArgs(
            kv_cache_tag=_TAG_SWA_KV,
            capture_aux_hidden=self._speculative_aux_active(),
            native_pd=self._native_pd_extra_options(tag_map=_DSV41_TAG_MAP, layout="mla", expected_block_bytes=self._worker_tag_block_bytes or None),
        )

class TpuDsparkDraftDsv41Model(TpuMtpDraftModelBase, TpuDsv41Model):
    _mtp_spec_error_cls, _draft_proxy_cls = TpuDsv41SpecConfigError, TpuDsparkDraftDsv41ProxyModel
    @staticmethod
    def get_weight_cls(): return TpuDsparkDraftDsv41Weight
    @classmethod
    def _create_config(cls, ckpt_path: str):
        cfg = super()._create_config(ckpt_path)
        text = dict(cfg.deepseek_v41_config)
        validate_dsv41_dspark_ckpt(text)
        layers, ratios = int(text["num_nextn_predict_layers"]), text["compress_ratios"][cfg.num_layers :]
        if len(ratios) != layers or any(ratios): raise TpuDsv41SpecConfigError(f"DSpARK requires {layers} trailing SWA draft layers (compress_ratios={list(ratios)!r})")
        cfg.num_layers, cfg.attn_config.layer_compress_ratios, cfg.attn_config.v41_kv_source_layer_ids = layers, [0] * layers, []
        cfg.expert_num, cfg.moe_k, cfg.moe_layer_index, cfg.num_hash_layers, cfg.is_mtp = int(text["dspark_n_routed_experts"]), int(text["dspark_num_experts_per_tok"]), list(range(layers)), 0, True
        text.update(kv_source_layer_ids=[], index_source_layer_ids=[], engram_layer_ids=[])
        cfg.deepseek_v41_config = text
        return cfg
    def _resolve_mtp_spec(self) -> TpuDsparkSpec:
        spec = resolve_dspark_spec_from_model_config(self.model_config, draft_model_type="dsv_41_tpu_dspark", error_cls=TpuDsv41SpecConfigError)
        if (cfg_json := read_hf_config_json(spec.checkpoint_path)) is None: raise TpuDsv41SpecConfigError(f"ckpt config.json unreadable ({spec.checkpoint_path!r})")
        validate_dsv41_dspark_ckpt(_mv(cfg_json, "text_config", cfg_json))
        return spec
    def _draft_proxy_extra_args(self, spec) -> TpuProxyExtraArgs:
        del spec
        tag = str(descs[0][0].tag or "").strip() if ((descs := self._spec_descs()) and descs[0]) else ""
        return TpuProxyExtraArgs(kv_cache_tag=tag or _TAG_SWA_KV)
    def _check_draft_worker_state(self) -> None: self._require_draft_worker_flag("dspark_enabled", strict=True, label="DSV4.1 DSpARK draft", layers_key="dspark_num_layers", page_key="dspark_page_size", runner_name=_DSV41_RUNNER_NAME)


class TpuDsv32Model(TpuEngineFaceBase, DeepSeekV2):
    _kv_cache_tag = "default"
    @staticmethod
    def get_weight_cls(): return TpuDsv32Weight
    def _proxy_extra_args(self) -> TpuProxyExtraArgs:
        return TpuProxyExtraArgs(kv_cache_tag=self._kv_cache_tag, native_pd=self._native_pd_extra_options(tag_map={"default": "mla_kv", "indexer_kv": "indexer_kv"}, layout="mla"))
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict:
            check_hf_signature(cfg, model_type="deepseek_v32", arch="DeepseekV32ForCausalLM", err_cls=TpuDsv32ConfigError)
            _check_quant_fp8(cfg, TpuDsv32ConfigError, block=(128, 128), fmt="e4m3")
            if type(ql := _mv(cfg, "q_lora_rank")) is not int or ql <= 0: raise TpuDsv32ConfigError(f"q_lora_rank must be positive int, got {ql!r}")
            if (h := _mv(cfg, "num_attention_heads")) != (kh := _mv(cfg, "num_key_value_heads")) or type(h) is not int: raise TpuDsv32ConfigError(f"num_key_value_heads {kh!r} != heads {h!r}")
        return DeepSeekV2._create_config(ckpt_path)
    def _check_worker_runner_state(self, runner_state) -> None:
        pools = _mv(runner_state, "pools") or {}
        for tag in _DSV32_KV_TAGS: _check_pool_kv(self, pools, tag, always_check_kernel=True)
        if (summary := _mv(runner_state, "config") or {}):
            self._check_layers_and_hidden(summary, check_hidden=False)
            if (mla := _mv(summary, "mla_geometry") or {}): self._check_mla(mla, with_heads=True)
        self._check_tp_equal(int(_mv(runner_state, "tp_size", 1) or 1))

class TpuMtpDraftDsv32Model(TpuMtpDraftModelBase, TpuDsv32Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_kv_cache_tag = TpuDsv32SpecConfigError, TpuMtpDraftDsv32ProxyModel, "dsv_32_tpu_mtp", "default"
    def _check_draft_worker_state(self) -> None:
        if (st := self._last_runner_state) is not None and ("mtp_draft_pool" in {_mv(e, "segment") for e in (_mv(st, "pending") or []) if type(e) is dict} or _mv(st, "mtp_enabled") is not True):
            raise TpuDsv32SpecConfigError(f"worker MTP draft pool is pending or disabled (mtp_enabled={_mv(st, 'mtp_enabled')!r}) for dsv_32_tpu_mtp")


class _TpuGlm5EngineMixin(TpuEngineFaceBase):
    _kv_cache_tag = "default"
    _default_prefill_token_buckets = (128, 256, 512, 1024, 2048, 4096)
    _strict_prefill_bucket_limit = _auto_enable_chunked_prefill = True
    @staticmethod
    def get_weight_cls(): return TpuGlm5Weight
    def _proxy_extra_args(self) -> TpuProxyExtraArgs:
        return TpuProxyExtraArgs(kv_cache_tag=self._kv_cache_tag, max_prefill_tokens=self._resolved_max_prefill_tokens())
    def _pre_handshake_checks(self) -> None:
        if (pe := _mv(os.environ, "TPU_PAGE_SIZE")) is None or int(pe) != _GLM5_PAGE_SIZE: raise RuntimeError(f"TPU_PAGE_SIZE={pe!r} (must be {_GLM5_PAGE_SIZE})")
    def _check_worker_runner_state(self, runner_state) -> None:
        self._check_runner_name(runner_state, _GLM5_RUNNER_NAME)
        if not _mv(runner_state, "weights_ready"): raise RuntimeError("worker weights_ready=False")
        _check_face(runner_state, _GLM5_FORWARD_FACES, required=True)
        if (backend := _mv(runner_state, "dsa_backend")) is not None and backend != _GLM5_DSA_BACKEND: raise RuntimeError(f"worker dsa_backend={backend!r} (expected {_GLM5_DSA_BACKEND!r})")
        cross_check_tpu_glm5_moe_state(resolve_tpu_glm5_moe_request(), runner_state)
        memory, num_blocks = _mv(runner_state, "memory") or {}, _mv(runner_state, "num_blocks") or {}
        self._check_kv_page(_mv(memory, "page_size"), expected_page=_GLM5_PAGE_SIZE, label="memory.page_size")
        self._check_required_keys(num_blocks, _GLM5_KV_TAGS, label="num_blocks")
        for tag in _GLM5_KV_TAGS: self._check_kv_capacity(num_blocks[tag], tag=tag)
        pp, loaded = int(_mv(runner_state, "pp_size", 1) or 1), _mv(runner_state, "loaded_layers")
        if loaded is not None: _check_pp_layers(loaded, int(self.model_config.num_layers), pp, exact_range=True)
        if (summary := _mv(runner_state, "config") or {}):
            self._check_layers_and_hidden(summary)
            self._check_int_pairs("geometry", summary, (("vocab_size", self.model_config.vocab_size),))
            if (mla := _mv(summary, "mla_geometry") or {}): self._check_mla(mla, check_qk_sum=True)
            if (idx := _mv(summary, "indexer_geometry") or {}):
                a = self.model_config.attn_config
                self._check_int_pairs("indexer geometry", idx, (("n_heads", a.indexer_head_num), ("head_dim", a.indexer_head_dim), ("topk", a.indexer_topk)))
            if (wf := _mv(summary, "full_indexer_layers")) is not None and [int(x) for x in wf] != (ef := list(range(int(self.model_config.num_layers)))): raise RuntimeError(f"indexer topology mismatch: worker={list(wf)} vs engine={ef}")
        if memory:
            exp_rows = (len(loaded) if (pp > 1 and loaded is not None) else int(self.model_config.num_layers)) + (1 if bool(_mv(runner_state, "mtp_enabled", False)) and int(_mv(summary, "mtp_layer_count", 0) or 0) else 0)
            self._check_int_pairs("pool rows", memory, (("mla_rows", exp_rows), ("indexer_rows", exp_rows)))
            self._check_int_pairs("pool block_bytes", _mv(memory, "block_bytes") or {}, (("mla_kv", _GLM5_PAGE_SIZE * _GLM5_MLA_BPT), ("indexer_kv", _GLM5_PAGE_SIZE * _GLM5_IDX_BPT)))
        self._check_tp_equal(int(_mv(runner_state, "tp_size", 1) or 1))

class TpuGlm5Model(_TpuGlm5EngineMixin, Glm5):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if is_glm5_layout(cfg := read_hf_config_json(ckpt_path)):
            config = DeepSeekV2._create_config(ckpt_path)
            if (present := sorted(set(cfg) & set(_GLM53_ONLY_KEYS))): raise TpuGlm5ConfigError(f"GLM-5 config contains GLM-5.3 keys {present} (use glm_53_tpu)")
            if config.config_dtype is None: config.config_dtype = _mv(cfg, "dtype")
            nope, rope = int(config.attn_config.nope_head_dim), int(config.attn_config.rope_head_dim)
            if (qk := _mv(cfg, "qk_head_dim")) is not None and int(qk) != nope + rope: raise TpuGlm5ConfigError(f"GLM-5 qk_head_dim {qk} != nope+rope ({nope + rope})")
            if (hd := _mv(cfg, "head_dim")) is None or int(hd) != rope: raise TpuGlm5ConfigError(f"GLM-5 head_dim must equal qk_rope_head_dim {rope}, got {hd!r}")
            config.num_nextn_predict_layers = int(_mv(cfg, "num_nextn_predict_layers", 0) or 0)
            return config
        return Glm5._create_config(ckpt_path)

class TpuMtpDraftGlm5Model(TpuMtpDraftModelBase, TpuGlm5Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_kv_cache_tag, _draft_worker_flag = TpuGlm5SpecConfigError, TpuMtpDraftGlm5ProxyModel, "glm_5_tpu_mtp", "default", ("mtp_enabled", True, "GLM-5 MTP draft")
    def _check_draft_worker_state(self) -> None:
        if (st := self._last_runner_state) is not None and ("mtp_draft_pool" in {_mv(e, "segment") for e in (_mv(st, "pending") or []) if type(e) is dict} or _mv(st, "mtp_enabled") is not True):
            raise TpuGlm5SpecConfigError(f"worker MTP draft pool is pending or disabled (mtp_enabled={_mv(st, 'mtp_enabled')!r}) for glm_5_tpu_mtp")


class TpuGlm53Model(TpuEngineFaceBase, Glm5):
    _kv_cache_tag, _supports_pd_prefix_cache, _strict_prefill_bucket_limit, _auto_enable_chunked_prefill = "default", True, True, True
    _default_prefill_token_buckets = (128, 256, 512, 1024, 2048, 4096, 8192)
    @classmethod
    def _effective_default_prefill_buckets(cls, parallelism_config: Any = None, model_config: Any = None, kv_cache_config: Any = None) -> Optional[Tuple[int, ...]]:
        frag = _default_worker_init_fragment()
        cp_raw = _mv(frag, "prefill_cp_size") if _mv(frag, "prefill_cp_size") is not None else _mv(frag, "cp_size")
        cp_sz = int(cp_raw) if (cp_raw is not None and type(cp_raw) is not bool and int(cp_raw) > 0) else _pc_dims(parallelism_config).cp_size
        max_seq = int((model_config.max_seq_len if (model_config is not None and "max_seq_len" in dir(model_config)) else 0) or _mv(frag, "max_seq_len") or _mv(frag, "max_model_len") or 0)
        raw_nb = _mv(frag, "num_blocks") if _mv(frag, "num_blocks") is not None else (kv_cache_config.test_block_num if (kv_cache_config is not None and "test_block_num" in dir(kv_cache_config)) else None)
        nb_val = int(raw_nb) if (raw_nb is not None and type(raw_nb) is not bool and int(raw_nb) > 0) else None
        if cp_sz >= 32 and max_seq >= 32768 and (nb_val is None or nb_val >= 32): return cls._default_prefill_token_buckets + (16384, 32768)
        if cp_sz >= 16 and max_seq >= 16384: return cls._default_prefill_token_buckets + (16384,)
        return cls._default_prefill_token_buckets
    @staticmethod
    def get_weight_cls(): return TpuGlm53Weight
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict:
            if is_glm5_layout(cfg): raise TpuGlm53ConfigError(f"glm_53_tpu received GLM-5 vestigial layout (head_dim={_mv(cfg, 'head_dim')!r}); use glm_5_tpu")
            if (mt := _mv(cfg, "model_type")) is not None and mt != "glm_moe_dsa": raise TpuGlm53ConfigError(f"model_type must be glm_moe_dsa, got {mt!r}")
        return Glm5._create_config(ckpt_path)
    @classmethod
    def _post_build_model_config(cls, model_config) -> None:
        n = int(model_config.num_layers)
        if type(it := model_config.indexer_types) is list and len(it) > n: model_config.indexer_types = it[:n]
        if type(fl := model_config.indexer_full_layers) is list and any(int(x) >= n for x in fl): model_config.indexer_full_layers = [int(x) for x in fl if int(x) < n]
        super()._post_build_model_config(model_config)
        from rtp_llm.ops import DataType, KVCacheSpecDesc, KVCacheSpecType, OpaqueBlockEntryCountMode
        if KVCacheSpecDesc is None or DataType is None or KVCacheSpecType is None or OpaqueBlockEntryCountMode is None: return
        from rtp_llm.utils.dsa_indexing import dsa_layer_has_indexer
        def _desc(t: str, e: int) -> Any:
            d = KVCacheSpecDesc()
            d.tag, d.cache_type, d.dtype, d.entry_dtype, d.entry_elems, d.entry_count_mode, d.compression_ratio = t, KVCacheSpecType.OPAQUE_KV, DataType.TYPE_UINT8, DataType.TYPE_UINT8, e, OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED, 1
            return d
        mla_desc, idx_desc = _desc("default", _GLM5_MLA_BPT), _desc("indexer_kv", _GLM5_IDX_BPT)
        model_config.kv_cache_spec_descs = [([mla_desc, idx_desc] if dsa_layer_has_indexer(model_config, i) else [mla_desc]) for i in range(n)]
    @staticmethod
    def _glm53_native_pd(face: Any, *, draft: bool = False):
        tmap = _GLM53_DRAFT_TAG_MAP if draft else {"default": "mla_kv", "indexer_kv": "indexer_kv"}
        return face._native_pd_extra_options(tag_map=tmap, layout="opaque", expected_block_bytes={tmap["default"]: _GLM53_PAGE_SIZE * _GLM5_MLA_BPT, tmap["indexer_kv"]: _GLM53_PAGE_SIZE * _GLM5_IDX_BPT})
    def _proxy_extra_args(self) -> TpuProxyExtraArgs:
        st = (self._last_runner_state if "_last_runner_state" in dir(self) else None) or {}
        return TpuProxyExtraArgs(kv_cache_tag="default", capture_aux_hidden=self._last_runner_mtp_enabled(), supports_pd_prefix_cache=True, max_prefill_tokens=self._resolved_max_prefill_tokens(), native_pd=TpuGlm53Model._glm53_native_pd(self), supports_device_lm_head=bool(_mv(st, "supports_device_lm_head", False)), supports_device_sampling=bool(_mv(st, "supports_device_sampling", False)))
    def _check_worker_runner_state(self, runner_state) -> None:
        self._check_runner_name(runner_state, _GLM53_RUNNER_NAME)
        self._check_kv_page(_mv(runner_state, "page_size"), expected_page=_GLM53_PAGE_SIZE)
        face = _check_face(runner_state, _GLM53_FORWARD_FACES)
        if face == "jax_trunk" or (face == "pp_stage_jit" and type(_mv(runner_state, "jax_trunk")) is dict):
            if type(panel := _mv(runner_state, "jax_trunk")) is not dict: raise RuntimeError(f"worker forward_face=jax_trunk missing jax_trunk panel (got {panel!r})")
            if _mv(panel, "face") != "jax_trunk": raise RuntimeError(f"jax_trunk panel face={_mv(panel, 'face')!r} (expected 'jax_trunk')")
            if _mv(panel, "k_scale_policy") != "static": raise RuntimeError(f"jax_trunk k_scale_policy={_mv(panel, 'k_scale_policy')!r} (expected 'static')")
            if type(ks := _mv(panel, "k_scale")) not in (int, float) or not (math.isfinite(ks) and ks > 0): raise RuntimeError(f"jax_trunk k_scale={ks!r} (must be positive finite)")
        if (lp := _mv(runner_state, "layer_plan") or {}):
            self._check_int_pairs("layer_plan", lp, (("num_layers", self.model_config.num_layers),))
            if (wf := _mv(lp, "full_indexer_layers")) is not None and (ef := self.model_config.indexer_full_layers) is not None and [int(x) for x in wf] != [int(x) for x in ef]: raise RuntimeError(f"indexer topology mismatch: worker={wf} vs engine={list(ef)}")
        num_blocks = _mv(runner_state, "num_blocks") or {}
        for tag in _GLM53_KV_TAGS: self._check_kv_capacity(_mv(num_blocks, tag), tag=tag)
        _check_parallel_state(self, runner_state, "glm53")

class TpuMtpDraftGlm53Model(TpuMtpDraftModelBase, TpuGlm53Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _expected_target_model_cls, _draft_model_label, _draft_model_type, _draft_worker_flag, _draft_kv_cache_tag = TpuGlm53SpecConfigError, TpuMtpDraftGlm53ProxyModel, (TpuGlm53Model,), "glm_53_tpu_mtp", "glm_53_tpu_mtp", ("mtp_enabled", False, "GLM-5.3 MTP draft"), "default"
    _supports_draft_pd_prefix_cache = True
    def _draft_proxy_extra_args(self, spec) -> TpuProxyExtraArgs:
        del spec
        return TpuProxyExtraArgs(kv_cache_tag=self._draft_kv_cache_tag, supports_pd_prefix_cache=bool(self._supports_draft_pd_prefix_cache), native_pd=TpuGlm53Model._glm53_native_pd(self, draft=True))


for _k, _v in (
    ("qwen_3_tpu", TpuQwen3Model), ("qwen_3_tpu_mtp", TpuMtpDraftQwen3Model), ("qwen_3_tpu_dspark", TpuDsparkDraftQwen3Model),
    ("qwen_3_5_tpu", TpuQwen35MoeModel), ("qwen_3_5_dense_tpu", TpuQwen35DenseModel), ("qwen_3_5_tpu_mtp", TpuMtpDraftQwen35Model),
    ("qwen_4_exp_tpu", TpuQwen38Model), ("qwen_4_exp_tpu_mtp", TpuMtpDraftQwen38Model),
    ("kimi_linear_tpu", TpuKimiModel), ("kimi_linear_tpu_mtp", TpuMtpDraftKimiModel),
    ("dsv_41_tpu", TpuDsv41Model), ("dsv_41_tpu_dspark", TpuDsparkDraftDsv41Model),
    ("dsv_32_tpu", TpuDsv32Model), ("dsv_32_tpu_mtp", TpuMtpDraftDsv32Model),
    ("glm_5_tpu", TpuGlm5Model), ("glm_5_tpu_mtp", TpuMtpDraftGlm5Model),
    ("glm_53_tpu", TpuGlm53Model), ("glm_53_tpu_mtp", TpuMtpDraftGlm53Model),
):
    register_model(_k, _v)
__all__ = [
    "TpuMtpDraftProxyBase", "TpuDsparkDraftProxyBase", "HIDDEN_WIDTH_MTP_SEED", "HIDDEN_WIDTH_PLAIN", "Qwen38HiddenGeometry", "resolve_tpu_qwen35_draft_spec", "resolve_tpu_qwen38_draft_spec", "validate_dsv41_dspark_ckpt",
    "TpuQwen3Model", "TpuMtpDraftProxyModel", "TpuMtpDraftQwen3Model", "TpuDsparkDraftProxyModel", "TpuDsparkDraftQwen3Model", "TpuQwen35ProxyModel", "TpuQwen35MoeModel", "TpuQwen35DenseModel", "TpuMtpDraftQwen35ProxyModel", "TpuMtpDraftQwen35Model", "TpuQwen35ConfigError", "TpuQwen35SpecConfigError",
    "TpuQwen38Model", "TpuMtpDraftQwen38ProxyModel", "TpuMtpDraftQwen38Model", "TpuQwen38ConfigError", "TpuQwen38SpecConfigError", "TpuKimiModel", "TpuMtpDraftKimiProxyModel", "TpuMtpDraftKimiModel", "TpuKimiConfigError", "TpuKimiSpecConfigError",
    "TpuDsv41Model", "TpuDsparkDraftDsv41ProxyModel", "TpuDsparkDraftDsv41Model", "TpuDsv41ConfigError", "TpuDsv41SpecConfigError", "TpuDsv32Model", "TpuMtpDraftDsv32ProxyModel", "TpuMtpDraftDsv32Model", "TpuDsv32ConfigError", "TpuDsv32SpecConfigError",
    "TpuGlm5Model", "TpuMtpDraftGlm5ProxyModel", "TpuMtpDraftGlm5Model", "TpuGlm5ConfigError", "TpuGlm5SpecConfigError", "TpuGlm53Model", "TpuMtpDraftGlm53ProxyModel", "TpuMtpDraftGlm53Model", "TpuGlm53ConfigError", "TpuGlm53SpecConfigError",
]
