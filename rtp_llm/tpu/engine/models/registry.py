# -*- coding: utf-8 -*-
"""Unified TPU engine model registry: draft proxy bases + all 8 target/draft model families."""
from dataclasses import dataclass, replace
import logging
import math
import os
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
    TpuDsparkSpec, TpuEngineFaceBase, TpuMtpDraftModelBase, TpuMtpSpec, TpuSpecConfigError,
    apply_vit_separation_mm_flag, check_hf_signature, cross_check_tpu_glm5_moe_state,
    extract_seed_hidden_shape, is_glm5_layout, is_sp_config_active, read_dict_int, read_hf_config_json,
    read_mtp_layers, read_text_config, resolve_dspark_spec_from_model_config,
    resolve_mtp_spec_from_model_config, resolve_tpu_glm5_moe_request,
)
from .weights import (
    TpuDsparkDraftDsv41Weight, TpuDsv32Weight, TpuDsv41Weight, TpuGlm53Weight, TpuGlm5Weight,
    TpuKimiWeight, TpuQwen35Weight, TpuQwen38Weight, TpuQwen3Weight,
)

logger = logging.getLogger(__name__)
_DSPARK_PHASE_KEY, _DSPARK_PHASE_PROPOSE, _DSPARK_PHASE_COMMIT = "dspark_phase", "propose", "commit"
_DSV32_KV_TAGS, _DSV41_RUNNER_NAME, _TAG_SWA_KV, _DSV41_POOL_TAGS, _DSV41_TAG_MAP = ("mla_kv", "indexer_kv"), "dsv41_runner", "swa_kv", ("swa_kv", "global_kv_2", "global_kv_1", "indexer_kv", "csa_state"), {"csa_kv": "global_kv_2", "hca_kv": "global_kv_1"}
_GLM53_ONLY_KEYS = ("indexer_types", "index_topk_freq", "index_skip_topk_offset", "index_topk_pattern", "index_share_for_mtp_iteration", "mlp_layer_types", "moe_router_dtype")
_GLM5_PAGE_SIZE, _GLM5_RUNNER_NAME, _GLM5_KV_TAGS, _GLM5_FORWARD_FACES, _GLM5_DSA_BACKEND, _GLM5_MLA_BPT, _GLM5_IDX_BPT = 1024, "glm5_runner", ("mla_kv", "indexer_kv"), ("full_trunk", "jax_trunk"), "jax", 640, 256
_GLM53_PAGE_SIZE, _GLM53_KV_TAGS, _GLM53_RUNNER_NAME, _GLM53_FORWARD_FACES = 1024, ("mla_kv", "indexer_kv"), "glm53_runner", ("full_trunk", "jax_trunk", "pp_stage_jit")
_QWEN35_RUNNER_NAME, _QWEN35_POOL_TAGS, _TAG_DRAFT_KV, _TAG_FULL_ATTN_KV, _RPA_PACKING = "qwen35_runner", ("gdn_state", "full_attn_kv"), "draft_kv", "full_attn_kv", 2
_QWEN38_RUNNER_NAME, _TAG_QSA_KV, _QWEN38_POOL_TAGS, _QWEN38_DRAFT_TAG_MAP = "qwen38_runner", "qsa_kv", ("gdn_state", "qsa_kv", "indexer_k", "ple_conv", "draft_kv"), {"full": "draft_kv", "indexer_kv": "draft_indexer_kv", "indexer_state": "draft_indexer_state"}
HIDDEN_WIDTH_MTP_SEED, HIDDEN_WIDTH_PLAIN = "mtp_seed", "plain"


def _load_host_base(name: str, loader: Callable[[], type], fallback: type = object) -> type:
    if (cached := globals().get(name)) is not None:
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
def _imp_qwen4_exp() -> type:
    from rtp_llm.models.qwen4_exp.qwen4_exp import Qwen4Exp
    return Qwen4Exp
def _imp_qwen4_exp_mtp() -> type:
    from rtp_llm.models.qwen4_exp.qwen4_exp_mtp import Qwen4ExpMTP
    return Qwen4ExpMTP


DeepSeekV2, DeepSeekV41 = _load_host_base("DeepSeekV2", _imp_dsv2), _load_host_base("DeepSeekV41", _imp_dsv41)
Glm5, KimiLinear = _load_host_base("Glm5", _imp_glm5), _load_host_base("KimiLinear", _imp_kimi)
QwenV3, Qwen35Moe = _load_host_base("QwenV3", _imp_qwenv3), _load_host_base("Qwen35Moe", _imp_qwen35_moe)
Qwen35Dense, Qwen4Exp = _load_host_base("Qwen35Dense", _imp_qwen35_dense), _load_host_base("Qwen4Exp", _imp_qwen4_exp)
Qwen4ExpMTP = _load_host_base("Qwen4ExpMTP", _imp_qwen4_exp_mtp, fallback=Qwen4Exp)


class TpuMtpDraftProxyBase(TpuProxyModel):
    is_draft_model, _spec_error_cls, _native_pd_bridge, _client, _worker_addr, _kv_cache_tag = True, RuntimeError, None, None, ("127.0.0.1", 9790), None

    def __init__(self, *args, gen_num_per_circle: int = 1, **kwargs):
        if int(gen_num_per_circle) < 1:
            raise self._spec_error_cls(f"gen_num_per_circle must be >= 1, got {int(gen_num_per_circle)}")
        super().__init__(*args, **kwargs)
        self.gen_num_per_circle = int(gen_num_per_circle)

    def _mtp_client(self):
        if self._native_pd_bridge is not None:
            return self._native_pd_bridge
        if self._client is None:
            self._client = WorkerClient(*self._worker_addr)
        return self._client

    @staticmethod
    def _prepare_spec_round_payload(inputs: Dict[str, Any], *, skip_wire_hiddens: bool = True, defer_round_ids: bool = True, paired_hiddens_handle: Optional[int] = None, seed_tokens_from_future_map: bool = False) -> Dict[str, Any]:
        payload = dict(inputs)
        if paired_hiddens_handle is not None and MTP_INPUT_PAIRED_HIDDENS_HANDLE not in payload:
            payload[MTP_INPUT_PAIRED_HIDDENS_HANDLE] = int(paired_hiddens_handle)
        payload.setdefault(MTP_INPUT_SKIP_WIRE_HIDDENS, bool(skip_wire_hiddens))
        payload.setdefault(MTP_INPUT_DEFER_ROUND_IDS, bool(defer_round_ids))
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
        return draft_forward_via_commit(self, inputs, outputs_cls=globals().get("PyModelOutputs"), attn_getter=globals().get("get_attention_inputs_value"))


class TpuDsparkDraftProxyBase(TpuMtpDraftProxyBase):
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

    def forward_propose_submit(self, inputs: Any, *, client_window: int = 2, skip_wire_hidden: bool = False) -> Tuple[Any, Dict[str, Any]]:
        return self._run_dspark_phase(_DSPARK_PHASE_PROPOSE, None, lambda: self.forward_submit(inputs, client_window=client_window, skip_wire_hidden=skip_wire_hidden, cache_device_hidden=True))

    def forward_commit_submit(self, inputs: Any, *, seed_hiddens_handle: Optional[int] = None, client_window: int = 2, skip_wire_hidden: bool = True) -> Tuple[Any, Dict[str, Any]]:
        return self._run_dspark_phase(_DSPARK_PHASE_COMMIT, seed_hiddens_handle, lambda: self.forward_submit(inputs, client_window=client_window, skip_wire_hidden=skip_wire_hidden, cache_device_hidden=True))

    def forward_propose_fetch(self, handle: int, ctx: Dict[str, Any], *, block: bool = True, timeout_ms: Optional[int] = None) -> Any:
        return self.forward_fetch(handle, ctx, block=block, timeout_ms=timeout_ms)

    forward_commit_fetch = forward_propose_fetch

    def _extra_payload_inputs(self, block_tables: Any, mode: str, num_seqs: int, seq_lens: Any) -> Optional[Dict[str, Any]]:
        if self._dspark_phase is None:
            return None
        return {_DSPARK_PHASE_KEY: self._dspark_phase, **({MTP_INPUT_SEED_HIDDENS_HANDLE: int(self._dspark_seed_hiddens_handle)} if self._dspark_seed_hiddens_handle is not None else {})}


_VALID_PARALLEL_MODES = frozenset({"single", "tp", "tp_ep", "cp_ep", "dp_ep"})
def _head_dim_kw(mc: Any) -> Dict[str, Any]:
    return {"kv_cache_head_dim": a.size_per_head} if (mc is not None and (a := mc.attn_config) is not None and type(a.size_per_head) is int and a.size_per_head > 0) else {}
def _draft_pd_kw(model: Any, extra: Dict[str, Any], tag_map: Dict[str, str]) -> Dict[str, Any]:
    if (pd_kw := model._native_pd_extra_kwargs(tag_map=tag_map)):
        extra.update(kv_cache_tag="full", **_head_dim_kw(model.model_config), **pd_kw)
    return extra
def _linear_layer_count(mc: Any) -> int:
    return sum(1 for k in (mc.hybrid_attention_config.hybrid_attention_types or []) if k.name == "LINEAR")
def _check_quant_fp8(cfg: Dict[str, Any], err_cls: type, *, block: Tuple[int, int], fmt: Optional[str] = None, expert_dtype: Optional[str] = None) -> None:
    if type(q := cfg.get("quantization_config")) is not dict:
        raise err_cls(f"quantization_config must be dict, got {type(q).__name__}")
    blk = q.get("weight_block_size")
    ok_blk = type(blk) is list and len(blk) == 2 and all(type(b) is int for b in blk) and tuple(blk) == block
    if q.get("quant_method") != "fp8" or q.get("scale_fmt") != "ue8m0" or not ok_blk or (fmt and q.get("fmt") != fmt) or (expert_dtype and q.get("expert_dtype") != expert_dtype):
        raise err_cls(f"quant contract mismatch: {q!r}")
def _check_spmd_dims(mapping: Dict[str, Any], pairs: Sequence[Tuple[str, int]], *, prefix: str = "") -> None:
    for key, ev in pairs:
        if ev > 1 and (wv := mapping.get(key)) is not None and int(wv or 1) != ev:
            raise RuntimeError(f"{prefix}{key} mismatch: worker={wv} vs engine={ev}")
def _pc_dims(pc: Any) -> Dict[str, int]:
    if pc is None:
        return {"tp_size": 1, "dp_size": 1, "pp_size": 1, "world_size": 1, "cp_size": 1}
    cp_cfg = pc.prefill_cp_config
    return {"tp_size": int(pc.tp_size or 1), "dp_size": int(pc.dp_size or 1), "pp_size": int(pc.pp_size or 1), "world_size": int(pc.world_size or 1), "cp_size": int(cp_cfg.prefill_cp_size or 1) if cp_cfg is not None else 1}
def _check_parallel_state(model: Any, st: Dict[str, Any], mode: str) -> None:
    d, wtp_raw = _pc_dims(model.parallelism_config), st.get("tp_size")
    wtp = int(wtp_raw or 1)
    if mode == "spmd_unified":
        if bool(st.get("uses_spmd_unified")):
            _check_spmd_dims(st, (("pp_size", d["pp_size"]), ("dp_size", d["dp_size"])), prefix="SPMD ")
            if d["tp_size"] > 1 and wtp_raw is not None:
                model._check_tp_equal(wtp_raw)
        elif wtp_raw is not None:
            model._check_tp_equal(wtp_raw)
    elif mode in ("qwen35", "qwen38"):
        par, is35 = (pr if type(pr := st.get("parallel")) is dict else {}), (mode == "qwen35")
        active = bool(st.get("spmd") or st.get("parallel_mode") or (par and (str(par.get("prefill_parallel_mode") or "single") != "single" or str(par.get("decode_parallel_mode") or "single") != "single" or int(par.get("stage_devices_count", 1) or 1) > 1))) if is35 else bool(par)
        ptp = int(par.get("tp_size", wtp) or wtp) if is35 else 1
        world = max(wtp, ptp, int(par.get("stage_devices_count", 1) or 1) if is35 else 1, int(par.get("cp_size", 1) or 1) * max(1, int(par.get("prefill_tp_size", ptp) or ptp)), int(par.get("dp_size", 1) or 1) * max(1, int(par.get("decode_tp_size", ptp) or ptp)))
        if not active:
            model._check_tp_equal(wtp)
        elif d["tp_size"] > world:
            raise RuntimeError(f"TP mismatch: engine tp_size={d['tp_size']} > worker world {world} ({par})")
        if is35:
            _check_spmd_dims(st, (("dp_size", d["dp_size"]), ("pp_size", d["pp_size"])))
    elif mode == "kimi":
        pmode = st.get("parallel_mode") or {}
        if not (st.get("spmd") or pmode):
            model._check_tp_equal(wtp)
        else:
            wdp, wcp = int(st.get("dp_size", pmode.get("decode_dp_size", 1)) or 1), int(st.get("cp_size", pmode.get("prefill_cp_size", 1)) or 1)
            if d["world_size"] > 1 and wtp != d["tp_size"]:
                raise RuntimeError(f"TP mismatch: worker tp_size={wtp} vs engine tp_size={d['tp_size']}")
            if d["dp_size"] > 1 and wdp != d["dp_size"]:
                raise RuntimeError(f"DP mismatch: worker dp_size={wdp} vs engine dp_size={d['dp_size']}")
            if wtp < 1 or wdp < 1 or wcp < 1:
                raise RuntimeError(f"invalid SPMD sizes: tp={wtp}, dp={wdp}, cp={wcp}")
    elif mode == "dsv41":
        if not (st.get("spmd_parallel") or st.get("parallel_summary")):
            model._check_tp_equal(wtp)
        elif type(s := st.get("parallel_summary") or {}) is dict:
            for key in ("prefill_mode", "decode_mode"):
                if (mv := s.get(key)) is not None and mv not in _VALID_PARALLEL_MODES:
                    raise RuntimeError(f"worker parallel_summary[{key!r}] invalid: {mv!r}")
            _check_spmd_dims(s, (("pp_size", d["pp_size"]),), prefix="PP ")
    elif type(spmd := st.get("spmd")) is dict:
        if (d["world_size"] > 1 or d["tp_size"] > 1) and int(spmd.get("tp_size", 1) or 1) != d["tp_size"]:
            raise RuntimeError(f"TP mismatch: worker={spmd.get('tp_size')} vs engine={d['tp_size']}")
        _check_spmd_dims(spmd, (("pp_size", d["pp_size"]), ("dp_size", d["dp_size"]), ("cp_size", d["cp_size"])))
    elif wtp != d["tp_size"]:
        raise RuntimeError(f"TP mismatch: worker tp_size={wtp} vs engine tp_size={d['tp_size']}")
def _check_pool_kv(model: Any, pools: Dict[str, Any], tag: str, *, always_check_kernel: bool = False) -> Dict[str, Any]:
    kv = pools.get(tag) or {}
    model._check_kv_page(kv.get("page_tokens"), label=f"{tag}.page_tokens", always_check_kernel=always_check_kernel)
    model._check_kv_capacity(kv.get("num_blocks"), tag=tag)
    return kv
def _check_pp_layers(raw: Any, nl: int, pp: int, *, exact_range: bool = False) -> list:
    ids = [int(x) for x in raw]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"worker duplicate layer ids: {list(raw)}")
    if pp > 1:
        if not ids or any(x < 0 or x >= nl for x in ids):
            raise RuntimeError(f"worker pipeline layers out of bounds: {list(raw)} (pp_size={pp}, num_layers={nl})")
    elif exact_range and ids != list(range(nl)):
        raise RuntimeError(f"worker loaded_layers={list(raw)} != expected {list(range(nl))}")
    elif not exact_range and len(ids) != nl:
        raise RuntimeError(f"worker layer count {len(ids)} != engine num_layers={nl}")
    return ids
def _check_face(st: Dict[str, Any], allowed: Sequence[str], *, required: bool = False) -> Optional[str]:
    face = st.get("forward_face")
    if (required or face is not None) and face not in allowed:
        raise RuntimeError(f"worker forward_face={face!r} (expected one of {allowed!r})")
    return face


for _fam in ("Qwen35", "Qwen38", "Kimi", "Dsv41", "Dsv32", "Glm5", "Glm53"):
    globals()[f"Tpu{_fam}ConfigError"] = type(f"Tpu{_fam}ConfigError", (ValueError,), {})
    globals()[f"Tpu{_fam}SpecConfigError"] = type(f"Tpu{_fam}SpecConfigError", (TpuSpecConfigError,), {})

class TpuMtpDraftProxyModel(TpuMtpDraftProxyBase): _spec_error_cls = TpuSpecConfigError
class TpuDsparkDraftProxyModel(TpuDsparkDraftProxyBase): _spec_error_cls = TpuSpecConfigError
class TpuMtpDraftKimiProxyModel(TpuMtpDraftProxyBase): _spec_error_cls = TpuKimiSpecConfigError
class TpuDsparkDraftDsv41ProxyModel(TpuDsparkDraftProxyBase): _spec_error_cls = TpuDsv41SpecConfigError
class TpuMtpDraftDsv32ProxyModel(TpuMtpDraftProxyBase): _spec_error_cls = TpuDsv32SpecConfigError
class TpuMtpDraftGlm5ProxyModel(TpuMtpDraftProxyBase): _spec_error_cls = TpuGlm5SpecConfigError
class TpuMtpDraftGlm53ProxyModel(TpuMtpDraftProxyBase): _spec_error_cls = TpuGlm53SpecConfigError


class TpuQwen3Model(TpuEngineFaceBase, QwenV3):
    @staticmethod
    def get_weight_cls(): return TpuQwen3Weight
    def _proxy_extra_kwargs(self) -> Dict[str, Any]: return {"capture_aux_hidden": True} if self._speculative_aux_active() else {}
    def _check_worker_runner_state(self, runner_state) -> None:
        self._check_kv_page(runner_state.get("page_size"), label="page_size")
        self._check_kv_capacity(runner_state.get("num_pages"))
        _check_parallel_state(self, runner_state, "spmd_unified")

class TpuMtpDraftQwen3Model(TpuMtpDraftModelBase, TpuQwen3Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_worker_flag = TpuSpecConfigError, TpuMtpDraftProxyModel, "qwen_3_tpu_mtp", ("mtp_enabled", True, "Qwen3 MTP draft")

class TpuDsparkDraftQwen3Model(TpuMtpDraftModelBase, TpuQwen3Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_spec_kind = TpuSpecConfigError, TpuDsparkDraftProxyModel, "qwen_3_tpu_dspark", "dspark"
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(ds := read_hf_config_json(ckpt_path)) is not dict: raise ValueError(f"config.json missing under {ckpt_path}")
        if type(bb := ds.get("transformer_layer_config", ds)) is not dict: raise TypeError("transformer_layer_config must be an object")
        cfg = cls._create_config_from_json(ckpt_path, bb)
        cfg.attn_config.is_causal, cfg.input_vocab_size, cfg.vocab_size, cfg.dspark_noise_token_id = False, int(bb["vocab_size"]), int(ds.get("draft_vocab_size", bb["vocab_size"])), int(ds["mask_token_id"])
        tids = [int(x) for x in ds["aux_hidden_state_layer_ids"]]
        if ds.get("speculators_model_type") == "dspark":
            tids = [x - 1 for x in tids]
            if any(x < 0 for x in tids): raise ValueError("Speculators DSpark aux_hidden_state_layer_ids must be positive")
        cfg.dspark_target_layer_ids, cfg.dspark_markov_rank, cfg.dspark_sample_from_anchor = tids, int(ds.get("markov_rank", 0) or 0), bool(ds.get("sample_from_anchor", False))
        if cfg.dspark_markov_rank <= 0: raise ValueError("Qwen3 DSpark requires markov_rank > 0")
        if (src := ds.get("lm_head_source", "checkpoint")) not in ("checkpoint", "target"): raise ValueError("DSpark lm_head_source must be 'checkpoint' or 'target'")
        cfg.dspark_share_target_lm_head = src == "target"
        return cfg
    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        if not draft_model_config.dspark_share_target_lm_head: return ()
        tc, dc = target_model.model_config, draft_model_config
        if (bad := [f"{n}={tv!r}/{dv!r}" for n, tv, dv in (("hidden_size", tc.hidden_size, dc.hidden_size), ("vocab_size", tc.vocab_size, dc.vocab_size), ("data_type", tc.data_type, dc.data_type), ("enable_fp32_lm_head", tc.enable_fp32_lm_head, dc.enable_fp32_lm_head), ("normalize_lm_head_weight", tc.normalize_lm_head_weight, dc.normalize_lm_head_weight)) if tv != dv]):
            raise ValueError("DSpark cannot share incompatible target lm-head: " + ", ".join(bad))
        return (W.lm_head,)
    def _check_draft_worker_state(self) -> None: self._require_draft_worker_flag("dspark_enabled", strict=True, label="Qwen3 DSpARK draft", layers_key="dspark_num_layers")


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
        if type(text.get("num_experts")) is not int: raise TpuQwen35ConfigError(f"text_config.num_experts must be int, got {text.get('num_experts')!r}")
    elif type(text.get("intermediate_size")) is not int: raise TpuQwen35ConfigError(f"text_config.intermediate_size must be int, got {text.get('intermediate_size')!r}")
    elif text.get("num_experts") is not None: raise TpuQwen35ConfigError("dense config must not declare text_config.num_experts")
def _rpa_kv_cache_shape_mirror(num_pages: int, page_size: int, num_kv_heads: int, head_dim: int) -> Tuple[int, ...]:
    ah = (num_kv_heads * 2 + _RPA_PACKING - 1) // _RPA_PACKING * _RPA_PACKING
    return (num_pages, page_size, ah // _RPA_PACKING, _RPA_PACKING, (head_dim + 127) // 128 * 128)


class TpuQwen35ProxyModel(TpuProxyModel): supports_mixed_pd_step = True
class _TpuQwen35EngineMixin(TpuEngineFaceBase):
    _qwen35_family_moe, _qwen35_config_json = False, None
    @staticmethod
    def get_weight_cls(): return TpuQwen35Weight
    def _proxy_class(self): return TpuQwen35ProxyModel
    @classmethod
    def configure_engine_config(cls, engine_config, model_config) -> None:
        from ..config.tpu_config import apply_qwen35_mixed_scheduler_default
        apply_qwen35_mixed_scheduler_default(model_type=model_config.model_type, role_type=engine_config.pd_sep_config.role_type, parallelism_config=engine_config.parallelism_config, sp_config=engine_config.sp_config, runtime_config=engine_config.runtime_config, model_config=model_config)
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg_json := read_hf_config_json(ckpt_path)) is dict: _validate_qwen35_signature(cfg_json, family_moe=cls._qwen35_family_moe)
        cfg = cls._init_multimodal_config(super()._create_config(ckpt_path), ckpt_path)
        if type(cfg_json) is dict and "tie_word_embeddings" in cfg_json and (type(tc := cfg_json.get("text_config")) is not dict or "tie_word_embeddings" not in tc): cfg.tie_word_embeddings = bool(cfg_json["tie_word_embeddings"])
        return cfg
    @classmethod
    def _post_build_model_config(cls, model_config) -> None:
        super()._post_build_model_config(model_config)
        apply_vit_separation_mm_flag(cls.__name__, model_config)
    def _after_weights_load(self) -> None: self._qwen35_config_json = read_hf_config_json(p) if (p := self.model_config.ckpt_path or "") else None
    def _check_worker_runner_state(self, runner_state) -> None:
        self._check_runner_name(runner_state, _QWEN35_RUNNER_NAME)
        pools = runner_state.get("pools") or {}
        self._check_required_keys(pools, _QWEN35_POOL_TAGS, label="pools", optional=(_TAG_DRAFT_KV,))
        check_compact_mamba_echo("gdn_state", pools.get("gdn_state") or {})
        draft = pools.get(_TAG_DRAFT_KV)
        if runner_state.get("mtp_enabled"):
            if type(db := (draft or {}).get("num_blocks")) is not int or db < 1: raise RuntimeError(f"worker mtp_enabled=True but pools.{_TAG_DRAFT_KV}.num_blocks={db!r}")
        elif draft is not None: raise RuntimeError(f"worker mtp_enabled is off but pools includes {_TAG_DRAFT_KV!r}")
        kv_pool = _check_pool_kv(self, pools, _TAG_FULL_ATTN_KV)
        if not runner_state.get("weights_ready"): raise RuntimeError("worker weights_ready=False")
        if (summary := runner_state.get("config") or {}):
            self._check_layers_and_hidden(summary)
            self._check_int_pairs("geometry", summary, (("vocab_size", self.model_config.vocab_size),))
            if (lt := summary.get("layer_table") or {}):
                el = _linear_layer_count(self.model_config)
                total_h = len(self.model_config.hybrid_attention_config.hybrid_attention_types or [])
                self._check_int_pairs("layer_table", lt, (("gdn_layers", el), ("full_attn_layers", total_h - el)))
            if (fa := summary.get("full_attn_geometry") or {}):
                a = self.model_config.attn_config
                self._check_int_pairs("full-attn geometry", fa, (("num_heads", a.head_num), ("num_kv_heads", a.kv_head_num), ("head_dim", a.size_per_head)))
            if (wt := summary.get("tie_word_embeddings")) is not None and bool(wt) != bool(self.model_config.tie_word_embeddings): raise RuntimeError(f"tie_word_embeddings mismatch: worker={wt} vs engine={self.model_config.tie_word_embeddings}")
            if (moe := summary.get("moe") or {}) and self._qwen35_family_moe is not None and (wm := moe.get("is_moe")) is not None and bool(wm) != bool(self._qwen35_family_moe): raise RuntimeError(f"family mismatch: worker moe.is_moe={wm} vs engine={self._qwen35_family_moe}")
        if (kvs := runner_state.get("kv_pool") or {}) and type(shape := kvs.get("shape")) in (list, tuple):
            if (kb := kvs.get("kv_bits")) is not None and int(kb) != 16: raise RuntimeError(f"kv_pool kv_bits={kb} (expected 16)")
            blocks, page = (kv_pool.get("num_blocks") if kv_pool.get("num_blocks") is not None else kvs.get("num_pages")), (kv_pool.get("page_tokens") if kv_pool.get("page_tokens") is not None else kvs.get("page_size"))
            if blocks is not None and page is not None:
                a, shards, ktp, eff = self.model_config.attn_config, int(kvs.get("kv_shards", 1) or 1), int(kvs.get("tp_size", 1) or 1), int(kvs.get("pages_per_rank") or blocks)
                if shards > 1 and kvs.get("pages_per_rank") is not None and eff * shards != int(blocks): raise RuntimeError(f"kv_pool shard capacity mismatch: {eff} * {shards} != {blocks}")
                exp = _rpa_kv_cache_shape_mirror(eff, int(page), max(1, rkvh // ktp) if (rkvh := int(a.kv_head_num or 0)) else 0, int(a.size_per_head or 0))
                if [int(v) for v in shape] != [int(v) for v in exp]: raise RuntimeError(f"kv_pool shape drift: worker={list(shape)} vs expected={list(exp)}")
        _check_parallel_state(self, runner_state, "qwen35")
    def _proxy_extra_kwargs(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {"kv_cache_tag": "full", "kv_cache_head_dim": int(self.model_config.attn_config.size_per_head or 256)}
        if bool((self._last_runner_state or {}).get("mtp_enabled")) or (self.model_config is not None and (int(self.model_config.num_nextn_predict_layers or 0) > 0 or int(self.model_config.gen_num_per_cycle or 0) > 1)) or is_sp_config_active(self.sp_config): extra["capture_aux_hidden"] = True
        return {**extra, **self._native_pd_extra_kwargs()}

class TpuQwen35MoeModel(_TpuQwen35EngineMixin, Qwen35Moe): _qwen35_family_moe = True
class TpuQwen35DenseModel(_TpuQwen35EngineMixin, Qwen35Dense): _qwen35_family_moe = False
class TpuMtpDraftQwen35ProxyModel(TpuMtpDraftProxyBase):
    _spec_error_cls, hidden_width = TpuQwen35SpecConfigError, None
    def __init__(self, *args, gen_num_per_circle: int = 1, hidden_width: Optional[int] = None, **kwargs):
        super().__init__(*args, gen_num_per_circle=gen_num_per_circle, **kwargs)
        self.hidden_width = hidden_width
    def _validate_seed_hidden_shape(self, inputs: Dict[str, Any]) -> None:
        if self.hidden_width is not None and (dims := extract_seed_hidden_shape(inputs)) is not None and (not dims or dims[-1] != int(self.hidden_width)): raise TpuQwen35SpecConfigError(f"MTP seed hidden shape {dims} width != hidden {self.hidden_width}")
class TpuMtpDraftQwen35Model(TpuMtpDraftModelBase, TpuQwen35MoeModel):
    _qwen35_family_moe, _mtp_spec_error_cls, _draft_proxy_cls, _expected_target_model_cls, _draft_model_label, _draft_worker_flag = None, TpuQwen35SpecConfigError, TpuMtpDraftQwen35ProxyModel, (TpuQwen35MoeModel, TpuQwen35DenseModel), "qwen_3_5_tpu_mtp", ("mtp_enabled", False, "Qwen3.5 MTP draft")
    @classmethod
    def _parse_moe_config(cls, config_json: Dict[str, Any], config) -> None: (Qwen35Moe if config_json.get("num_experts") is not None else Qwen35Dense)._parse_moe_config(config_json, config)
    def _resolve_mtp_spec(self):
        if self._qwen35_config_json is None: raise TpuQwen35SpecConfigError("MTP draft missing ckpt config.json (_qwen35_config_json unset)")
        return resolve_tpu_qwen35_draft_spec(self.model_config, self._qwen35_config_json)
    def _draft_proxy_extra_kwargs(self, spec) -> Dict[str, Any]: return _draft_pd_kw(self, {"hidden_width": spec.hidden_size}, {"full": _TAG_DRAFT_KV, "default": _TAG_DRAFT_KV})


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
    if type(text.get("mtp")) is not dict: raise TpuQwen38ConfigError("text_config missing nested mtp dict")
    if type(quant := cfg.get("quantization_config")) is not dict: raise TpuQwen38ConfigError(f"quantization_config must be dict, got {type(quant).__name__}")
    method = str(quant.get("quant_method") or "")
    if method == "fp8":
        if type(block := quant.get("weight_block_size")) not in (list, tuple) or list(block) != [128, 128]: raise TpuQwen38ConfigError(f"fp8 weight_block_size must be [128, 128], got {block!r}")
    elif method == "modelopt":
        if str(quant.get("quant_algo") or "").upper() != "NVFP4": raise TpuQwen38ConfigError(f"modelopt quant_algo must be 'NVFP4', got {quant.get('quant_algo')!r}")
        if type(group_size := quant.get("group_size")) is not int or group_size != 16: raise TpuQwen38ConfigError(f"modelopt NVFP4 group_size must be 16, got {group_size!r}")
        if quant.get("with_input_scale") is not True: raise TpuQwen38ConfigError(f"modelopt NVFP4 with_input_scale must be True, got {quant.get('with_input_scale')!r}")
    else: raise TpuQwen38ConfigError(f"unsupported quant_method {method!r}; expected 'fp8' or 'modelopt'")
    return text

_validate_qwen38_signature = _validate_qwen38_cfg


class TpuQwen38Model(TpuEngineFaceBase, Qwen4Exp):
    qwen38_geometry = _qwen38_config_json = None
    @staticmethod
    def get_weight_cls(): return TpuQwen38Weight
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict: _validate_qwen38_cfg(cfg)
        return cls._init_multimodal_config(super()._create_config(ckpt_path), ckpt_path)
    @classmethod
    def _parse_mm_config(cls, config_json: Dict[str, Any], config) -> None:
        if type(config_json) is dict and type(config_json.get("vision_config")) is dict and "vision_start_token_id" in config_json and "vision_end_token_id" in config_json:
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
        pools = runner_state.get("pools") or {}
        if pools and (missing := [t for t in _QWEN38_POOL_TAGS if t not in pools]): raise RuntimeError(f"worker pools missing qwen38 tags {missing}")
        _check_pool_kv(self, pools, _TAG_QSA_KV)
        if (summary := runner_state.get("config") or {}):
            self._check_layers_and_hidden(summary)
            if (hc := summary.get("hyper_connection") or {}) and self.qwen38_geometry is not None:
                self._check_int_pairs("hyper_connection", hc, (("hc_count", self.qwen38_geometry.hc_count), ("hc_dim", self.qwen38_geometry.hc_dim)))
        _check_parallel_state(self, runner_state, "qwen38")
    def _proxy_extra_kwargs(self) -> Dict[str, Any]:
        return {"kv_cache_tag": "full", "supports_pd_prefix_cache": True, **_head_dim_kw(self.model_config), **({"capture_aux_hidden": True} if (self._last_runner_state or {}).get("mtp_enabled") else {}), **self._native_pd_extra_kwargs()}

class TpuMtpDraftQwen38ProxyModel(TpuMtpDraftProxyBase):
    _spec_error_cls, hidden_geometry = TpuQwen38SpecConfigError, None
    def __init__(self, *args, gen_num_per_circle: int = 1, hidden_geometry: Optional[Qwen38HiddenGeometry] = None, **kwargs):
        super().__init__(*args, gen_num_per_circle=gen_num_per_circle, **kwargs)
        self.hidden_geometry = hidden_geometry
    def _validate_seed_hidden_shape(self, inputs: Dict[str, Any]) -> None:
        if (g := self.hidden_geometry) is not None and (dims := extract_seed_hidden_shape(inputs)) is not None and not g.is_mtp_seed_hidden(dims):
            raise TpuQwen38SpecConfigError(f"MTP seed hidden shape {dims} is not pre-mixer [B, hc_dim={g.hc_dim}] (got plain width {g.plain_hidden_width})")
class TpuMtpDraftQwen38Model(TpuMtpDraftModelBase, TpuQwen38Model, Qwen4ExpMTP):
    _mtp_spec_error_cls, _draft_proxy_cls, _expected_target_model_cls, _draft_model_label, _draft_worker_flag = TpuQwen38SpecConfigError, TpuMtpDraftQwen38ProxyModel, (TpuQwen38Model,), "qwen_4_exp_tpu_mtp", ("mtp_enabled", False, "Qwen3.8 MTP draft")
    def _resolve_mtp_spec(self): return resolve_tpu_qwen38_draft_spec(self.model_config, self._qwen38_config_json)
    def _draft_proxy_extra_kwargs(self, spec) -> Dict[str, Any]: return _draft_pd_kw(self, {"hidden_geometry": spec.geometry}, _QWEN38_DRAFT_TAG_MAP)


class TpuKimiModel(TpuEngineFaceBase, KimiLinear):
    _kda_slot_capacity: Optional[int] = None
    @staticmethod
    def get_weight_cls(): return TpuKimiWeight
    @classmethod
    def configure_engine_config(cls, engine_config, model_config) -> None:
        del model_config
        if engine_config is not None and engine_config.kv_cache_config is not None and bool(engine_config.kv_cache_config.reuse_cache): raise TpuKimiConfigError("kimi_linear_tpu does not support reuse_cache=True (KDA recurrent state prefix replay is unbridged)")
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict:
            check_hf_signature(cfg, model_type="kimi_linear", arch="KimiLinearForCausalLM", err_cls=TpuKimiConfigError)
            if type(lin := cfg.get("linear_attn_config")) is not dict: raise TpuKimiConfigError(f"linear_attn_config must be dict, got {type(lin).__name__}")
        return KimiLinear._create_config(ckpt_path)
    def _on_worker_handshake_skipped(self) -> None:
        self._kda_slot_capacity = None
        super()._on_worker_handshake_skipped()
    def _check_worker_runner_state(self, runner_state) -> None:
        pools = runner_state.get("pools") or {}
        kda_pool = pools.get("kda_state") or {}
        self._kda_slot_capacity = int(kda_pool["slots"]) if kda_pool.get("slots") else None
        if self._kda_slot_capacity is not None and int(self.max_generate_batch_size or 0) > 0 and (self._kda_slot_capacity - 1) < int(self.max_generate_batch_size):
            raise RuntimeError(f"kda_state.slots={self._kda_slot_capacity} insufficient for max_generate_batch_size={self.max_generate_batch_size}")
        check_compact_mamba_echo("kda_state", kda_pool)
        _check_pool_kv(self, pools, "mla_kv")
        if (summary := runner_state.get("config") or {}):
            self._check_layers_and_hidden(summary)
            if (mla := summary.get("mla_geometry") or {}): self._check_mla(mla, with_q=False)
            if (wkda := summary.get("kda_layers")) is not None and len(wkda) != (el := _linear_layer_count(self.model_config)): raise RuntimeError(f"KDA layer count mismatch: worker={len(wkda)} vs engine={el}")
        if runner_state.get("mtp_enabled") and (type(mb := runner_state.get("mtp_num_blocks")) is not int or mb < 1): raise RuntimeError(f"worker mtp_enabled=True but mtp_num_blocks={mb!r}")
        _check_parallel_state(self, runner_state, "kimi")
    def _proxy_extra_kwargs(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {"kv_cache_tag": "full"}
        if self.model_config is not None and (a := self.model_config.attn_config) is not None and type(a.kv_lora_rank) is int and type(a.rope_head_dim) is int and (a.kv_lora_rank + a.rope_head_dim) > 0: extra["kv_cache_head_dim"] = a.kv_lora_rank + a.rope_head_dim
        return {**extra, **self._native_pd_extra_kwargs()}

class TpuMtpDraftKimiModel(TpuMtpDraftModelBase, TpuKimiModel):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_worker_flag = TpuKimiSpecConfigError, TpuMtpDraftKimiProxyModel, "kimi_linear_tpu_mtp", ("mtp_enabled", False, "Kimi MTP draft")


def validate_dsv41_dspark_ckpt(text_config: Any) -> None:
    if type(text_config) is not dict: raise TpuDsv41SpecConfigError(f"text_config must be dict, got {type(text_config).__name__}")
    if type(nextn := text_config.get("num_nextn_predict_layers")) is not int or nextn < 1: raise TpuDsv41SpecConfigError(f"text_config.num_nextn_predict_layers must be int >= 1, got {nextn!r}")
    for key in ("dspark_noise_token_id", "dspark_target_layer_ids", "dspark_markov_rank"):
        if text_config.get(key) is None: raise TpuDsv41SpecConfigError(f"text_config.{key} is missing")

class TpuDsv41Model(TpuEngineFaceBase, DeepSeekV41):
    _worker_tag_block_bytes: Dict[str, int] = {}
    @staticmethod
    def get_weight_cls(): return TpuDsv41Weight
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict:
            text = check_hf_signature(cfg, model_type="deepseek_v41", arch="DeepseekV41ForCausalLM", err_cls=TpuDsv41ConfigError, require_text_config=True)
            ratios, kv_sources = text.get("compress_ratios"), text.get("kv_source_layer_ids")
            for name, val in (("compress_ratios", ratios), ("kv_source_layer_ids", kv_sources)):
                if type(val) is not list or not val or any(type(v) is not int for v in val): raise TpuDsv41ConfigError(f"text_config.{name} must be non-empty int list, got {val!r}")
            if type(nl := text.get("num_hidden_layers")) is not int or nl <= 0 or len(ratios) < nl: raise TpuDsv41ConfigError(f"text_config.num_hidden_layers / compress_ratios invalid: nl={nl!r}")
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
        wtags, per_tag = set(runner_state.get("tags") or []), (runner_state.get("pools_summary") or {}).get("per_tag") or {}
        if not wtags and not per_tag: raise RuntimeError(f"worker state missing pool tags (expected {list(_DSV41_POOL_TAGS)})")
        if per_tag and set(per_tag) != wtags: raise RuntimeError(f"worker pool tags inconsistent: tags={sorted(wtags)} vs per_tag={sorted(per_tag)}")
        if (etags := self._engine_pool_tags()) != wtags: raise RuntimeError(f"pool tags mismatch: worker={sorted(wtags)} vs engine={sorted(etags)}")
        self._check_kv_page(runner_state.get("block_size"), label="block_size", always_check_kernel=True)
        tag_bytes: Dict[str, int] = {}
        if per_tag:
            if (known := {t: n for t, e in per_tag.items() if (n := (e or {}).get("num_blocks")) is not None}):
                if len(set(known.values())) != 1: raise RuntimeError(f"worker per-tag num_blocks disagree: {known}")
                self._check_kv_capacity(next(iter(known.values())))
            for wt, e in per_tag.items():
                if type(e) is not dict: continue
                if type(g := e.get("geometry")) is dict and type(g.get("block_bytes")) is int and g["block_bytes"] > 0: tag_bytes[str(wt)] = int(g["block_bytes"])
                elif type(tb := e.get("array_bytes_total")) is int and type(nb := e.get("num_blocks")) is int and nb > 0 and (lyrs := e.get("layers") or ()) and (d := nb * len(lyrs)) > 0 and tb % d == 0: tag_bytes[str(wt)] = tb // d
        self._worker_tag_block_bytes = tag_bytes
        if (wlayers := list(runner_state.get("layers") or [])):
            nl, pp = int(self.model_config.num_layers), int(runner_state.get("pp_size", 1) or 1)
            ids = _check_pp_layers(wlayers, nl, pp)
            if pp <= 1:
                elbt, wset = self._engine_pool_layers_by_tag(), set(ids)
                for tag in wtags:
                    if (wc := len(set((per_tag.get(tag) or {}).get("layers") or ()) & wset)) != (ec := len(elbt.get(tag, set()))): raise RuntimeError(f"pool layer count mismatch ({tag}): worker={wc} vs engine={ec}")
        _check_parallel_state(self, runner_state, "dsv41")
    def _engine_pool_tags(self) -> set: return set(self._engine_pool_layers_by_tag())
    def _engine_pool_layers_by_tag(self) -> Dict[str, set]:
        out: Dict[str, set] = {}
        for lid, lyr in enumerate(self.model_config.kv_cache_spec_descs or []):
            for d in lyr or []:
                if d.tag: out.setdefault(_DSV41_TAG_MAP.get(str(d.tag), str(d.tag)), set()).add(int(lid))
        return out
    def _proxy_extra_kwargs(self) -> Dict[str, Any]:
        return {"kv_cache_tag": _TAG_SWA_KV, **({"capture_aux_hidden": True} if self._speculative_aux_active() else {}), **self._native_pd_extra_kwargs(tag_map=_DSV41_TAG_MAP, layout="mla", expected_block_bytes=self._worker_tag_block_bytes or None)}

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
        validate_dsv41_dspark_ckpt(cfg_json.get("text_config", cfg_json))
        return spec
    def _draft_proxy_extra_kwargs(self, spec) -> Dict[str, Any]:
        del spec
        tag = str(descs[0][0].tag or "").strip() if ((descs := self._spec_descs()) and descs[0]) else ""
        return {"kv_cache_tag": tag or _TAG_SWA_KV}
    def _check_draft_worker_state(self) -> None: self._require_draft_worker_flag("dspark_enabled", strict=True, label="DSV4.1 DSpARK draft", layers_key="dspark_num_layers", page_key="dspark_page_size", runner_name=_DSV41_RUNNER_NAME)


class TpuDsv32Model(TpuEngineFaceBase, DeepSeekV2):
    _kv_cache_tag = "default"
    @staticmethod
    def get_weight_cls(): return TpuDsv32Weight
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict:
            check_hf_signature(cfg, model_type="deepseek_v32", arch="DeepseekV32ForCausalLM", err_cls=TpuDsv32ConfigError)
            _check_quant_fp8(cfg, TpuDsv32ConfigError, block=(128, 128), fmt="e4m3")
            if type(ql := cfg.get("q_lora_rank")) is not int or ql <= 0: raise TpuDsv32ConfigError(f"q_lora_rank must be positive int, got {ql!r}")
            if (h := cfg.get("num_attention_heads")) != (kh := cfg.get("num_key_value_heads")) or type(h) is not int: raise TpuDsv32ConfigError(f"num_key_value_heads {kh!r} != heads {h!r}")
        return DeepSeekV2._create_config(ckpt_path)
    def _check_worker_runner_state(self, runner_state) -> None:
        pools = runner_state.get("pools") or {}
        for tag in _DSV32_KV_TAGS: _check_pool_kv(self, pools, tag, always_check_kernel=True)
        if (summary := runner_state.get("config") or {}):
            self._check_layers_and_hidden(summary, check_hidden=False)
            if (mla := summary.get("mla_geometry") or {}): self._check_mla(mla, with_heads=True)
        self._check_tp_equal(int(runner_state.get("tp_size", 1) or 1))

class TpuMtpDraftDsv32Model(TpuMtpDraftModelBase, TpuDsv32Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_kv_cache_tag = TpuDsv32SpecConfigError, TpuMtpDraftDsv32ProxyModel, "dsv_32_tpu_mtp", "default"
    def _check_draft_worker_state(self) -> None:
        if (st := self._last_runner_state) is not None and ("mtp_draft_pool" in {e.get("segment") for e in (st.get("pending") or []) if type(e) is dict} or st.get("mtp_enabled") is not True):
            raise TpuDsv32SpecConfigError(f"worker MTP draft pool is pending or disabled (mtp_enabled={st.get('mtp_enabled')!r}) for dsv_32_tpu_mtp")


class _TpuGlm5EngineMixin(TpuEngineFaceBase):
    _kv_cache_tag = "default"
    @staticmethod
    def get_weight_cls(): return TpuGlm5Weight
    def _pre_handshake_checks(self) -> None:
        if (pe := os.environ.get("TPU_PAGE_SIZE")) is None or int(pe) != _GLM5_PAGE_SIZE: raise RuntimeError(f"TPU_PAGE_SIZE={pe!r} (must be {_GLM5_PAGE_SIZE})")
    def _check_worker_runner_state(self, runner_state) -> None:
        self._check_runner_name(runner_state, _GLM5_RUNNER_NAME)
        if not runner_state.get("weights_ready"): raise RuntimeError("worker weights_ready=False")
        _check_face(runner_state, _GLM5_FORWARD_FACES, required=True)
        if (backend := runner_state.get("dsa_backend")) is not None and backend != _GLM5_DSA_BACKEND: raise RuntimeError(f"worker dsa_backend={backend!r} (expected {_GLM5_DSA_BACKEND!r})")
        cross_check_tpu_glm5_moe_state(resolve_tpu_glm5_moe_request(), runner_state)
        memory, num_blocks = runner_state.get("memory") or {}, runner_state.get("num_blocks") or {}
        self._check_kv_page(memory.get("page_size"), expected_page=_GLM5_PAGE_SIZE, label="memory.page_size")
        self._check_required_keys(num_blocks, _GLM5_KV_TAGS, label="num_blocks")
        for tag in _GLM5_KV_TAGS: self._check_kv_capacity(num_blocks[tag], tag=tag)
        pp, loaded = int(runner_state.get("pp_size", 1) or 1), runner_state.get("loaded_layers")
        if loaded is not None: _check_pp_layers(loaded, int(self.model_config.num_layers), pp, exact_range=True)
        if (summary := runner_state.get("config") or {}):
            self._check_layers_and_hidden(summary)
            self._check_int_pairs("geometry", summary, (("vocab_size", self.model_config.vocab_size),))
            if (mla := summary.get("mla_geometry") or {}): self._check_mla(mla, check_qk_sum=True)
            if (idx := summary.get("indexer_geometry") or {}):
                a = self.model_config.attn_config
                self._check_int_pairs("indexer geometry", idx, (("n_heads", a.indexer_head_num), ("head_dim", a.indexer_head_dim), ("topk", a.indexer_topk)))
            if (wf := summary.get("full_indexer_layers")) is not None and [int(x) for x in wf] != (ef := list(range(int(self.model_config.num_layers)))): raise RuntimeError(f"indexer topology mismatch: worker={list(wf)} vs engine={ef}")
        if memory:
            exp_rows = (len(loaded) if (pp > 1 and loaded is not None) else int(self.model_config.num_layers)) + (1 if bool(runner_state.get("mtp_enabled", False)) and int(summary.get("mtp_layer_count", 0) or 0) else 0)
            self._check_int_pairs("pool rows", memory, (("mla_rows", exp_rows), ("indexer_rows", exp_rows)))
            self._check_int_pairs("pool block_bytes", memory.get("block_bytes") or {}, (("mla_kv", _GLM5_PAGE_SIZE * _GLM5_MLA_BPT), ("indexer_kv", _GLM5_PAGE_SIZE * _GLM5_IDX_BPT)))
        self._check_tp_equal(int(runner_state.get("tp_size", 1) or 1))

class TpuGlm5Model(_TpuGlm5EngineMixin, Glm5):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if is_glm5_layout(cfg := read_hf_config_json(ckpt_path)):
            config = DeepSeekV2._create_config(ckpt_path)
            if (present := sorted(set(cfg) & set(_GLM53_ONLY_KEYS))): raise TpuGlm5ConfigError(f"GLM-5 config contains GLM-5.3 keys {present} (use glm_53_tpu)")
            if config.config_dtype is None: config.config_dtype = cfg.get("dtype")
            nope, rope = int(config.attn_config.nope_head_dim), int(config.attn_config.rope_head_dim)
            if (qk := cfg.get("qk_head_dim")) is not None and int(qk) != nope + rope: raise TpuGlm5ConfigError(f"GLM-5 qk_head_dim {qk} != nope+rope ({nope + rope})")
            if (hd := cfg.get("head_dim")) is None or int(hd) != rope: raise TpuGlm5ConfigError(f"GLM-5 head_dim must equal qk_rope_head_dim {rope}, got {hd!r}")
            config.num_nextn_predict_layers = int(cfg.get("num_nextn_predict_layers", 0) or 0)
            return config
        return Glm5._create_config(ckpt_path)

class TpuMtpDraftGlm5Model(TpuMtpDraftModelBase, TpuGlm5Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _draft_model_type, _draft_kv_cache_tag, _draft_worker_flag = TpuGlm5SpecConfigError, TpuMtpDraftGlm5ProxyModel, "glm_5_tpu_mtp", "default", ("mtp_enabled", True, "GLM-5 MTP draft")


class TpuGlm53Model(TpuEngineFaceBase, Glm5):
    _kv_cache_tag = "default"
    @staticmethod
    def get_weight_cls(): return TpuGlm53Weight
    @classmethod
    def _create_config(cls, ckpt_path: str):
        if type(cfg := read_hf_config_json(ckpt_path)) is dict:
            if is_glm5_layout(cfg): raise TpuGlm53ConfigError(f"glm_53_tpu received GLM-5 vestigial layout (head_dim={cfg.get('head_dim')!r}); use glm_5_tpu")
            if (mt := cfg.get("model_type")) is not None and mt != "glm_moe_dsa": raise TpuGlm53ConfigError(f"model_type must be glm_moe_dsa, got {mt!r}")
        return Glm5._create_config(ckpt_path)
    @classmethod
    def _post_build_model_config(cls, model_config) -> None:
        n = int(model_config.num_layers)
        if type(it := model_config.indexer_types) is list and len(it) > n: model_config.indexer_types = it[:n]
        if type(fl := model_config.indexer_full_layers) is list and any(int(x) >= n for x in fl): model_config.indexer_full_layers = [int(x) for x in fl if int(x) < n]
        super()._post_build_model_config(model_config)
    def _check_worker_runner_state(self, runner_state) -> None:
        self._check_runner_name(runner_state, _GLM53_RUNNER_NAME)
        self._check_kv_page(runner_state.get("page_size"), expected_page=_GLM53_PAGE_SIZE)
        face = _check_face(runner_state, _GLM53_FORWARD_FACES)
        if face == "jax_trunk" or (face == "pp_stage_jit" and type(runner_state.get("jax_trunk")) is dict):
            if type(panel := runner_state.get("jax_trunk")) is not dict: raise RuntimeError(f"worker forward_face=jax_trunk missing jax_trunk panel (got {panel!r})")
            if panel.get("face") != "jax_trunk": raise RuntimeError(f"jax_trunk panel face={panel.get('face')!r} (expected 'jax_trunk')")
            if panel.get("k_scale_policy") != "static": raise RuntimeError(f"jax_trunk k_scale_policy={panel.get('k_scale_policy')!r} (expected 'static')")
            if type(ks := panel.get("k_scale")) not in (int, float) or not (math.isfinite(ks) and ks > 0): raise RuntimeError(f"jax_trunk k_scale={ks!r} (must be positive finite)")
        if (lp := runner_state.get("layer_plan") or {}):
            self._check_int_pairs("layer_plan", lp, (("num_layers", self.model_config.num_layers),))
            if (wf := lp.get("full_indexer_layers")) is not None and (ef := self.model_config.indexer_full_layers) is not None and [int(x) for x in wf] != [int(x) for x in ef]: raise RuntimeError(f"indexer topology mismatch: worker={wf} vs engine={list(ef)}")
        num_blocks = runner_state.get("num_blocks") or {}
        for tag in _GLM53_KV_TAGS: self._check_kv_capacity(num_blocks.get(tag), tag=tag)
        _check_parallel_state(self, runner_state, "glm53")

class TpuMtpDraftGlm53Model(TpuMtpDraftModelBase, TpuGlm53Model):
    _mtp_spec_error_cls, _draft_proxy_cls, _expected_target_model_cls, _draft_model_label, _draft_model_type, _draft_worker_flag, _draft_kv_cache_tag = TpuGlm53SpecConfigError, TpuMtpDraftGlm53ProxyModel, (TpuGlm53Model,), "glm_53_tpu_mtp", "glm_53_tpu_mtp", ("mtp_enabled", False, "GLM-5.3 MTP draft"), "default"


register_model("qwen_3_tpu", TpuQwen3Model)
register_model("qwen_3_tpu_mtp", TpuMtpDraftQwen3Model)
register_model("qwen_3_tpu_dspark", TpuDsparkDraftQwen3Model)
register_model("qwen_3_5_tpu", TpuQwen35MoeModel)
register_model("qwen_3_5_dense_tpu", TpuQwen35DenseModel)
register_model("qwen_3_5_tpu_mtp", TpuMtpDraftQwen35Model)
register_model("qwen_4_exp_tpu", TpuQwen38Model)
register_model("qwen_4_exp_tpu_mtp", TpuMtpDraftQwen38Model)
register_model("kimi_linear_tpu", TpuKimiModel)
register_model("kimi_linear_tpu_mtp", TpuMtpDraftKimiModel)
register_model("dsv_41_tpu", TpuDsv41Model)
register_model("dsv_41_tpu_dspark", TpuDsparkDraftDsv41Model)
register_model("dsv_32_tpu", TpuDsv32Model)
register_model("dsv_32_tpu_mtp", TpuMtpDraftDsv32Model)
register_model("glm_5_tpu", TpuGlm5Model)
register_model("glm_5_tpu_mtp", TpuMtpDraftGlm5Model)
register_model("glm_53_tpu", TpuGlm53Model)
register_model("glm_53_tpu_mtp", TpuMtpDraftGlm53Model)
__all__ = [
    "TpuMtpDraftProxyBase", "TpuDsparkDraftProxyBase", "HIDDEN_WIDTH_MTP_SEED", "HIDDEN_WIDTH_PLAIN", "Qwen38HiddenGeometry", "resolve_tpu_qwen35_draft_spec", "resolve_tpu_qwen38_draft_spec", "validate_dsv41_dspark_ckpt",
    "TpuQwen3Model", "TpuMtpDraftProxyModel", "TpuMtpDraftQwen3Model", "TpuDsparkDraftProxyModel", "TpuDsparkDraftQwen3Model", "TpuQwen35ProxyModel", "TpuQwen35MoeModel", "TpuQwen35DenseModel", "TpuMtpDraftQwen35ProxyModel", "TpuMtpDraftQwen35Model", "TpuQwen35ConfigError", "TpuQwen35SpecConfigError",
    "TpuQwen38Model", "TpuMtpDraftQwen38ProxyModel", "TpuMtpDraftQwen38Model", "TpuQwen38ConfigError", "TpuQwen38SpecConfigError", "TpuKimiModel", "TpuMtpDraftKimiProxyModel", "TpuMtpDraftKimiModel", "TpuKimiConfigError", "TpuKimiSpecConfigError",
    "TpuDsv41Model", "TpuDsparkDraftDsv41ProxyModel", "TpuDsparkDraftDsv41Model", "TpuDsv41ConfigError", "TpuDsv41SpecConfigError", "TpuDsv32Model", "TpuMtpDraftDsv32ProxyModel", "TpuMtpDraftDsv32Model", "TpuDsv32ConfigError", "TpuDsv32SpecConfigError",
    "TpuGlm5Model", "TpuMtpDraftGlm5ProxyModel", "TpuMtpDraftGlm5Model", "TpuGlm5ConfigError", "TpuGlm5SpecConfigError", "TpuGlm53Model", "TpuMtpDraftGlm53ProxyModel", "TpuMtpDraftGlm53Model", "TpuGlm53ConfigError", "TpuGlm53SpecConfigError",
]
