# -*- coding: utf-8 -*-
"""GLM-5.3 TPU worker runner (SPMD trunk, MTP mixin, async chain, PD KV wire)."""
from __future__ import annotations

import contextlib, gc, json, os, threading
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_BLOCK_TABLES, INPUT_CACHE_DEVICE_HIDDEN, INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_COMPUTE_LM_HEAD, INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE, INPUT_NEED_ALL_LOGITS,
    INPUT_POSITIONS, INPUT_RETURN_SAMPLED_TOKENS, INPUT_SEQ_LENS, INPUT_SKIP_WIRE_HIDDEN, INPUT_TOKEN_IDS,
    MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS, MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_REQUEST_SLOTS, MTP_INPUT_SKIP_WIRE_HIDDENS, OUTPUT_LOGITS, OUTPUT_SAMPLED_TOKENS, TensorPayload,
    WIRE_HIDDEN_SKIPPED_KEY, WorkerRequestError,
)
from rtp_llm.tpu.worker.modules.speculative import mtp
from rtp_llm.tpu.worker.runtime import async_chain, batch_meta, bf16_wire, kv_pools, pd_wire, runner_base, spmd_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.weights import pp_stage_slice, spec_bind as sbind

from .config import (
    DEFAULT_PREFILL_TOKEN_BUCKETS, DsaStepMeta, FORWARD_FACE_FULL_TRUNK, FORWARD_FACE_JAX_TRUNK,
    FORWARD_FACE_PP_STAGE_JIT, GAPS, Glm53Geometry, Glm53KvPlan, Glm53KvPools, Glm53LayerPlan,
    Glm53TopkBuffer, Glm53TopkBufferPlan, LayerRoleError, OOB_PAGE, PAGE_SIZE, RopeLayoutPlan,
    TAG_INDEXER_KV, TAG_MLA_KV, TOPK, VERIFY_TOKEN_BUCKETS, _DEFAULT_BLOCKS, _mval, build_step_meta, classify_quant_config,
    engine_gate_enabled, infer_positions, jax_trunk_config, mtp_draft_jit_config, normalize_glm53_tag,
    resolve_hack_layer_num, resolve_mtp_verify_width, validate_moe_router_dtype,
)
from .exec_spmd import _i32_wire, attach_spmd_controller, run_stage_rotate_forward
from .mtp_draft import _unpermute_hiddens, wire_mtp_draft_jit
from .types import Glm53LayerJaxWeights, Glm53StageTopWeights
from .weights import build_runner_weights
from . import weights_stream


def _resolve_rope_layout(cfg: Mapping[str, Any], geom: Glm53Geometry) -> Optional[RopeLayoutPlan]:
    if not batch_meta.resolve_flag(cfg, "tpu_rope_packed64", default=False).value:
        return None
    from rtp_llm.tpu.worker.kernels.glm53.mla.sparse import rope_packed64 as rp64

    rc = rp64.rope_cache_plan(int(geom.rope), PAGE_SIZE, env={rp64.ROPE_PACKED64_ENV: "1"})
    return RopeLayoutPlan(rc.form, rc.token_bytes, rc.tokens_per_row, rc.rows_per_page)


def _expand_last_u16(h_u16: Any, lt_idx: Optional[Sequence[int]], total_tokens: int) -> Any:
    if lt_idx and int(total_tokens) > (n_lt := len(lt_idx)) and int(h_u16.shape[0]) == n_lt:
        import numpy as np

        exp = np.zeros((int(total_tokens), int(h_u16.shape[1])), np.uint16)
        exp[np.asarray(lt_idx, np.int64)] = h_u16
        return exp
    return h_u16


def _hidden_only_device_get(fut: Any, lt_idx: Optional[Sequence[int]]) -> Any:
    with fut._lock:
        if fut._cached_hidden is not None:
            return fut._cached_hidden
    host_h = bf16_wire.as_bf16_u16(fut._hidden_fut.device_get())
    if lt_idx and int(host_h.shape[0]) > len(lt_idx):
        host_h = host_h[: len(lt_idx)]
    with fut._lock:
        fut._cached_hidden = host_h
        return host_h


class _Glm53AsyncFuture(async_chain.MultiTensorFuture):
    """Defers finite-probe read to async fetch so submit/dispatch performs 0 host syncs."""

    def __init__(self, hidden: Any, aux: Any, probe: Any, *, skip_aux_wire: bool = False, lt_idx: Optional[Sequence[int]] = None, total_tokens: int = 0) -> None:
        super().__init__(hidden, aux)
        self._probe, self._skip_aux_wire = probe, bool(skip_aux_wire)
        self._lt_idx, self._total_tokens = (list(lt_idx) if lt_idx else None), int(total_tokens)

    def aux_wire(self, total_tokens: int) -> Any:
        return None if self._skip_aux_wire else super().aux_wire(total_tokens)

    def device_get(self) -> Any:
        import numpy as np

        raw_h = _hidden_only_device_get(self, self._lt_idx) if self._skip_aux_wire else super().device_get()
        h_u16 = _expand_last_u16(raw_h, self._lt_idx, self._total_tokens) if self._skip_aux_wire else raw_h
        if self._probe is not None and not bool(np.asarray(async_chain.async_d2h_get(self._probe)).all()):
            raise ValueError("Non-finite hidden_states produced in Glm53SpmdTrunkController")
        return h_u16


class _Glm53SampledAsyncFuture(runner_base.SampledOutputFuture):
    """SampledOutputFuture preserving deferred finite-probe check on fetch."""

    def __init__(self, hidden: Any, aux: Any = None, *, probe: Any = None, lt_idx: Optional[Sequence[int]] = None, total_tokens: int = 0, **kw: Any) -> None:
        super().__init__(hidden, aux, **kw)
        self._probe, self._probe_ok = probe, False
        self._lt_idx, self._total_tokens = (list(lt_idx) if lt_idx else None), int(total_tokens)

    def _check_probe(self) -> None:
        if self._probe is not None and not self._probe_ok:
            import numpy as np

            if not bool(np.asarray(async_chain.async_d2h_get(self._probe)).all()):
                raise ValueError("Non-finite hidden_states produced in Glm53SpmdTrunkController")
            self._probe_ok = True

    def device_get(self) -> Any:
        h_u16 = _hidden_only_device_get(self, self._lt_idx) if self._skip_aux_wire else super().device_get()
        if self._skip_aux_wire and self._lt_idx:
            h_u16 = _expand_last_u16(h_u16, self._lt_idx, self._total_tokens)
        self._check_probe()
        return h_u16

    def extra_keys(self) -> Dict[str, Any]:
        self._check_probe()
        return super().extra_keys()


def _preload_tpu_trace_context() -> None:
    """Import lazy Pallas/tokamax modules before JIT warmup so jax.trace_context stays constant."""
    try: import jax.experimental.pallas.tpu as _pltpu  # noqa: F401
    except ImportError: pass
    try: import tokamax as _tokamax  # noqa: F401
    except ImportError: pass


class Glm53Runner(mtp.MtpRunnerMixin, TpuSpmdRunner):
    name: str = "glm53_runner"
    _default_kv_tag: Optional[str] = TAG_MLA_KV
    _mtp_disabled_exc_type: Any = RuntimeError
    supports_kv_wire: bool = True
    supports_concurrent_kv_io: bool = True
    supports_device_lm_head: bool = True
    supports_device_sampling: bool = True
    supports_copy_blocks: bool = True
    accepts_kv_tag: bool = True

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.geometry = self.layer_plan = self.kv_plan = self.topk_buffer_plan = self.rope_layout = self.stage = self.weights = self.kv_pools = self.topk_buffer = self._stage_ckpt_form = self._jax_trunk = self._mtp_draft_jit = self._mtp_proposer = self._mtp_draft_jit_cfg = self._spmd_kv_invalidate = self._layer_exec = None
        self.num_blocks: Dict[str, int] = {}
        self.page_size, self.device_index = PAGE_SIZE, 0
        self.mtp_enabled = self.numeric_first_layer = self.numeric_full_trunk = self.glm53_runner = self._plan_ready = self._stage_active = self._release_host_weights = False
        self._stage_layers: Dict[int, Glm53LayerJaxWeights] = {}
        self._stage_top: Glm53StageTopWeights = Glm53StageTopWeights()
        self._layer_device_map: Dict[int, Any] = {}
        self._kv_pool_lock = threading.RLock()
        self._rep_sharding_cache: Dict[Tuple[str, int], Any] = {}

    def _kv_wire_read(self, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes:
        return super()._kv_wire_read(blocks, layers, tag)

    def _kv_wire_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int:
        return super()._kv_wire_write(blocks, layers, payload, tag)

    @property
    def layer_exec(self) -> Any: return self._layer_exec
    def _mtp_round_future_map_sharding(self) -> Any:
        return None if self._mtp_proposer is None else spmd_mesh.make_sharding(self._mtp_proposer.draft_ctrl._meshes.for_phase("decode"), ())

    def _parse_kv_groups(self) -> None:
        cfg = self.config
        raw = _mval(cfg, "kv_groups") or _mval(cfg, "pools") or _mval(cfg, "num_blocks")
        if type(raw) in (dict, MappingProxyType):
            nm = _mval(raw, TAG_MLA_KV, _mval(raw, "default"))
            ni = _mval(raw, TAG_INDEXER_KV, _mval(raw, TAG_MLA_KV, _mval(raw, "default")))
            b_mla = runner_base.positive_pool_field(TAG_MLA_KV, "num_blocks", _mval(nm, "num_blocks") if type(nm) in (dict, MappingProxyType) else nm, _DEFAULT_BLOCKS)
            b_idx = runner_base.positive_pool_field(TAG_INDEXER_KV, "num_blocks", _mval(ni, "num_blocks") if type(ni) in (dict, MappingProxyType) else ni, b_mla)
        else:
            b_mla = b_idx = int(raw) if (type(raw) is int and raw > 0) else int(_mval(cfg, "num_kv_blocks", _DEFAULT_BLOCKS))
        self.num_blocks = {TAG_MLA_KV: b_mla, TAG_INDEXER_KV: b_idx}

    def init_plan(self) -> None:
        cfg, model_dir = self.config, _mval(self.config, "model_path")
        if type(model_dir) is not str or not model_dir: raise ValueError("init config requires model_path (str)")
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as fh: raw_cfg: Dict[str, Any] = json.load(fh)
        layers_cfg = _mval(cfg, "layers") or {}
        raw_idx = layers_cfg["indexer_types"] if _mval(layers_cfg, "indexer_types") is not None else _mval(raw_cfg, "indexer_types")
        self.geometry, idx_types = resolve_hack_layer_num(raw_cfg, cfg, raw_idx)
        self._stage_ckpt_form = classify_quant_config(_mval(raw_cfg, "quantization_config"), num_hidden_layers=_mval(raw_cfg, "num_hidden_layers"), num_nextn_predict_layers=int(_mval(raw_cfg, "num_nextn_predict_layers", 0) or 0))
        validate_moe_router_dtype(_mval(raw_cfg, "moe_router_dtype", "float32"))
        if idx_types is not None and _mval(layers_cfg, "num") is not None and int(layers_cfg["num"]) != self.geometry.num_layers: raise LayerRoleError(f"layers.num {layers_cfg['num']} != num_hidden_layers {self.geometry.num_layers}")
        has_pp = int(_mval(cfg, "pp_size", 1) or 1) > 1 or _mval(cfg, "layer_range") is not None or _mval(cfg, "stage_layers") is not None or bool(_mval(cfg, "stage_device_rotate", False))
        self.stage = pp_stage_slice.resolve_pp_stage(cfg, self.geometry.num_layers, respect_hack_layer_num=True) if has_pp else None
        self._stage_active = self.stage is not None
        self.is_first_stage, self.is_last_stage = (True, True) if self.stage is None else (bool(self.stage.is_first_stage), bool(self.stage.is_last_stage))
        self.layer_plan = Glm53LayerPlan.from_geometry(self.geometry, idx_types, stage=self.stage)
        self.layer_plan.validate()
        self.layers = tuple(self.layer_plan.backbone_layers())
        if (raw_mtp := _mval(cfg, "mtp_enabled")) is not None and type(raw_mtp) is not bool: raise LayerRoleError(f"mtp_enabled must be bool, got {raw_mtp!r}")
        self.mtp_enabled, self.rope_layout = bool(raw_mtp), _resolve_rope_layout(cfg, self.geometry)
        if self.rope_layout is not None and self.rope_layout.form == "packed" and self.mtp_enabled: raise LayerRoleError("tpu_rope_packed64 is incompatible with mtp_enabled")
        self.kv_plan = Glm53KvPlan.from_layer_plan(self.layer_plan, mtp_enabled=self.mtp_enabled, rope_layout=self.rope_layout)
        self._parse_kv_groups()
        jcfg = jax_trunk_config(cfg)
        self._jax_trunk = attach_spmd_controller(self, jcfg) if (jcfg is not None and not bool(_mval(cfg, "stage_device_rotate", False))) else None
        default_max_toks = max(self._jax_trunk.plan.prefill_token_buckets) if self._jax_trunk is not None else max(DEFAULT_PREFILL_TOKEN_BUCKETS)
        max_toks, topk, page_size = _mval(cfg, "max_num_batched_tokens", default_max_toks), int(_mval(cfg, "topk", TOPK)), int(_mval(cfg, "page_size", PAGE_SIZE))
        if type(max_toks) is not int or max_toks <= 0 or topk != TOPK or page_size != PAGE_SIZE: raise LayerRoleError(f"invalid max_toks={max_toks!r} / frozen topk={topk} (expected {TOPK}) / page_size={page_size} (expected {PAGE_SIZE})")
        self.topk_buffer_plan = Glm53TopkBufferPlan(max_toks, topk)
        self.topk_buffer_plan.validate()
        self.page_size, self.device_index, self.glm53_runner = page_size, int(_mval(cfg, "device_index", 0)), engine_gate_enabled(cfg)
        self._mtp_draft_jit_cfg = mtp_draft_jit_config(cfg, mtp_enabled=self.mtp_enabled, jax_trunk_attached=self._jax_trunk is not None)
        self._release_host_weights = batch_meta.resolve_flag(cfg, "release_host_weights", default=False, env_key="TPU_RELEASE_HOST_WEIGHTS", env_overrides=False).value
        if self._release_host_weights and self.mtp_enabled and self._mtp_draft_jit_cfg is None: raise LayerRoleError("release_host_weights with mtp_enabled requires glm53_mtp_draft_jit")
        if self._jax_trunk is not None: self._arm_compile_cache(model_dir=model_dir, buckets=self._jax_trunk.plan.decode_buckets, pages_per_seq=1, num_layers=len(self.layers), page_size=self.page_size, num_pages=self.num_blocks[TAG_MLA_KV])
        raw_k = _mval(cfg, "mtp_gen_num_per_cycle") or _mval(cfg, "gen_num_per_cycle") or _mval(cfg, "mtp_steps") or _mval(cfg, "num_draft_tokens")
        row_width = max(1, (int(raw_k) if raw_k is not None else 4) + 1) if self.mtp_enabled else 1
        self._init_async_runner(cfg, chain_name="glm53_async_chain", capacity=max(64, int(_mval(cfg, "max_num_seqs", 64) or 64)), row_width=row_width)
        self._plan_ready = True

    def init(self) -> None:
        if not self._plan_ready: self.init_plan()
        jax = runner_base.require_worker_jax(self.name, "init_plan only on CPU hosts")
        assert self.geometry is not None and self.layer_plan is not None and self.kv_plan is not None and self.topk_buffer_plan is not None
        all_devs = spmd_mesh.select_worker_devices(jax.devices(), self.config)
        if str(jax.default_backend()) == "tpu": _preload_tpu_trace_context()
        if self._jax_trunk is None and self._stage_active:
            stage_devs = spmd_mesh.slice_stage_devices(all_devs, pp_size=int(_mval(self.config, "pp_size", 1) or 1), pp_rank=int(_mval(self.config, "pp_rank", 0) or 0))
            owned = self.layer_plan.backbone_layers()
            self._layer_device_map = pp_stage_slice.assign_stage_layer_devices(owned, owned[0] if owned else 0, stage_devs)
            self.kv_pools = Glm53KvPools(self.kv_plan, self.num_blocks, layer_devices=self._layer_device_map)
            self.topk_buffer = Glm53TopkBuffer(self.topk_buffer_plan, device=stage_devs[0])
            self._stage_layers, self._stage_top, self._stage_ckpt_form = weights_stream.stream_rotate_weights(self.config["model_path"], self.geometry, self.layer_plan, self._layer_device_map, stage_devs=stage_devs, cfg_map=self.config, use_tpu=(str(jax.default_backend()) == "tpu"))
        elif self._jax_trunk is not None:
            dev0 = all_devs[min(self.device_index, len(all_devs) - 1)]
            self.topk_buffer = Glm53TopkBuffer(self.topk_buffer_plan, device=dev0, lazy=True)
            self._jax_trunk.build()
            if self._jax_trunk._use_tpu or batch_meta.resolve_flag(self.config, "glm53_warmup_buckets", default=False).value:
                self._jax_trunk.warmup()
            self.spmd_exec = self._jax_trunk._exec
            self._layer_exec = self._jax_trunk._layer_exec
        else:
            self.weights = build_runner_weights(self.config["model_path"], self.geometry, self.layer_plan, include_mtp=(self.mtp_enabled and self.is_last_stage), stage=self.stage, cfg_map=self.config)
            self._stage_ckpt_form = self.weights.ckpt_form
            dev0 = all_devs[min(self.device_index, len(all_devs) - 1)]
            self.kv_pools = Glm53KvPools(self.kv_plan, self.num_blocks, device=dev0)
            self.topk_buffer = Glm53TopkBuffer(self.topk_buffer_plan, device=dev0)
        if self.mtp_enabled and self.is_last_stage:
            wire_mtp_draft_jit(self)
            if self._mtp_draft_jit is not None and (
                (self._jax_trunk is not None and self._jax_trunk._use_tpu)
                or batch_meta.resolve_flag(self.config, "glm53_warmup_buckets", default=False).value
            ):
                raw_k = _mval(self.config, "mtp_gen_num_per_cycle") or _mval(self.config, "gen_num_per_cycle") or _mval(self.config, "mtp_steps") or _mval(self.config, "num_draft_tokens")
                self._mtp_draft_jit.warmup(k_steps_list=((max(1, int(raw_k)),) if raw_k is not None else (1, 2, 3, 4)))
        if self._release_host_weights:
            self.weights = None
            gc.collect()
        if self._jax_trunk is not None and self.is_last_stage:
            warm_all = self._jax_trunk._use_tpu or batch_meta.resolve_flag(self.config, "glm53_warmup_buckets", default=False).value
            if warm_all or (self.token_substitutor is not None and self.token_substitutor.enabled):
                import jax.numpy as jnp
                from rtp_llm.tpu.worker.modules.base import sampling

                plan_w = self._jax_trunk.plan
                vw_w = max(resolve_mtp_verify_width(self.config), 4) if self.mtp_enabled else 1
                tv_caps = [plan_w.decode_verify_token_bucket(int(db) * vw_w, allow_raise=False) or 0 for db in plan_w.decode_buckets] if vw_w > 1 else [0]
                max_dec = max((0, *plan_w.decode_buckets))
                max_w = max((0, max_dec, *tv_caps))
                warm_b = tuple(sorted({*plan_w.decode_buckets, *(b for b in sampling.DEFAULT_SAMPLE_BUCKETS if b <= max_w)}))
                fm_b = tuple(sorted({*plan_w.decode_buckets, *(b for b in sampling.DEFAULT_SAMPLE_BUCKETS if b <= max_dec)}))
                pf_b = tuple(sorted({*(b for b in sampling.DEFAULT_SAMPLE_BUCKETS if b <= plan_w.max_prefill_seqs)})) or (1,)
                h_dts_w = (jnp.float32,) if (not self._jax_trunk._use_tpu or self._jax_trunk.parity) else (jnp.bfloat16,)
                phases_w = ("prefill",) if plan_w.pd_role == "prefill" else (("decode",) if plan_w.pd_role == "decode" else ("prefill", "decode"))
                warm_logits = batch_meta.resolve_flag(self.config, "glm53_prewarm_logits", default=False).value
                for ph_warm in (phases_w if warm_all else (("prefill",) if plan_w.pd_role == "prefill" else ("decode",))):
                    self._jax_trunk._ensure_phase_weights(ph_warm)
                    jw_w = _mval(self._jax_trunk._jw_by_phase, ph_warm)
                    rep_w = spmd_mesh.make_sharding(self._jax_trunk._meshes.for_phase(ph_warm), ())
                    is_pf_w = ph_warm == "prefill"
                    gb_w = None if is_pf_w else plan_w.decode_buckets
                    src_w = (plan_w.max_prefill_seqs,) if is_pf_w else tuple(sorted({*plan_w.decode_buckets, *(c for c in tv_caps if c > 0), *(b for b in VERIFY_TOKEN_BUCKETS if b <= max_w)}))
                    greedy_b_w = pf_b if is_pf_w else tuple(sorted({*plan_w.decode_buckets, *(b for b in (1, 2, 4, 8, 16, 24, 32, 40, 64) if b <= max_w)}))
                    self.prewarm_sampling_and_future_map(
                        buckets=(pf_b if is_pf_w else warm_b), lm_head=(None if jw_w is None else jw_w.lm_head),
                        hidden_size=self.geometry.hidden, sharding_or_device=rep_w, hidden_sharding=rep_w,
                        warm_rows=(bool(self.mtp_enabled) and not is_pf_w), hidden_dtypes=h_dts_w,
                        prewarm_pad_rows=False, prewarm_logits=warm_logits,
                        gather_buckets=(gb_w if (warm_all and gb_w is not None) else None), slice_sources=(src_w if warm_all else None),
                        warm_alias=False, warm_future_map=(not is_pf_w), future_map_buckets=(None if is_pf_w else fm_b),
                        gather_max_rows=(plan_w.max_prefill_seqs if is_pf_w else max_dec),
                        gather_sharding=("tok" if (is_pf_w and plan_w.uses_cp) else None),
                        greedy_buckets=greedy_b_w,
                    )
        p = self.kv_pools
        assert p is not None
        descs = [
            pd_wire.TagWireDesc(TAG_MLA_KV, lambda: int(p.num_blocks[TAG_MLA_KV]), lambda: sorted(p.mla_nope), lambda l: p.mla_pair(l), lambda l, a: p.replace_mla(l, a[0], a[1]), "mla_kv block", False, post_write=self._after_kv_write, write_lock=lambda: self._kv_pool_lock),
            pd_wire.TagWireDesc(TAG_INDEXER_KV, lambda: int(p.num_blocks[TAG_INDEXER_KV]), lambda: sorted(p.indexer_kv), lambda l: (p.indexer_row(l),), lambda l, a: p.replace_indexer(l, a[0]), "indexer_kv block", False, post_write=self._after_kv_write, write_lock=lambda: self._kv_pool_lock),
        ]
        if self._mtp_draft_jit is not None and (ml := int(self.layer_plan.mtp_layer)) in p.mla_nope:
            _dl = lambda l, _ml=ml: (_ml if int(l) == 0 else int(l))
            descs.append(pd_wire.TagWireDesc("draft_mla_kv", lambda: int(p.num_blocks[TAG_MLA_KV]), lambda: (0,), lambda l: p.mla_pair(_dl(l)), lambda l, a: p.replace_mla(_dl(l), a[0], a[1]), "draft mla_kv block", False, post_write=self._after_kv_write, write_lock=lambda: self._kv_pool_lock, lock_tag=TAG_MLA_KV, lock_layer=ml))
            if ml in p.indexer_kv:
                descs.append(pd_wire.TagWireDesc("draft_indexer_kv", lambda: int(p.num_blocks[TAG_INDEXER_KV]), lambda: (0,), lambda l: (p.indexer_row(_dl(l)),), lambda l, a: p.replace_indexer(_dl(l), a[0]), "draft indexer_kv block", False, post_write=self._after_kv_write, write_lock=lambda: self._kv_pool_lock, lock_tag=TAG_INDEXER_KV, lock_layer=ml))
        self.register_kv_wire(tuple(descs), aliases={"default": TAG_MLA_KV}, default_tag=TAG_MLA_KV, label="glm53")
        if self._jax_trunk is not None and (
            bool(self._jax_trunk.plan.pd_role)
            or batch_meta.resolve_flag(self.config, "enable_memory_cache", default=False, env_key="ENABLE_MEMORY_CACHE").value
            or batch_meta.resolve_flag(self.config, "enable_disk_cache", default=False, env_key="ENABLE_DISK_CACHE").value
        ) and (self._jax_trunk._use_tpu or batch_meta.resolve_flag(self.config, "glm53_warmup_buckets", default=False).value):
            mla_ids, idx_ids = sorted(p.mla_nope), sorted(p.indexer_kv)
            sample_arrs = [*(p.mla_pair(mla_ids[0]) if mla_ids else ()), *((p.indexer_row(idx_ids[0]),) if idx_ids else ())]
            pd_wire.prewarm_kv_gather(sample_arrs)
            pd_wire.prewarm_kv_scatter(sample_arrs)
        self._weights_ready = True

    def _face(self) -> str:
        if self._stage_active:
            return FORWARD_FACE_PP_STAGE_JIT
        return FORWARD_FACE_JAX_TRUNK if self._jax_trunk is not None else FORWARD_FACE_FULL_TRUNK

    def _prepare_batch(self, inputs: Mapping[str, Any]) -> Tuple[List[int], List[int], DsaStepMeta, str, Optional[List[int]], List[int]]:
        if not self._weights_ready:
            raise RuntimeError("Glm53Runner.init() must complete before forward()")
        if _mval(inputs, INPUT_SEQ_LENS) is not None:
            front, order, cu_orig = self.parse_forward_front(inputs, reorder_decode_first=True)
            kv_lens = [int(s) + int(q) for s, q in zip(front.seq_lens, front.q_lens)]
            if front.mode == "prefill" and not bool(_mval(inputs, INPUT_IS_TARGET_VERIFY, False)):
                reused = {int(b) for i, row in enumerate(front.block_tables) for p_i, b in enumerate(row) if 0 <= int(b) != OOB_PAGE and p_i * self.page_size < int(front.seq_lens[i])}
                fresh = [int(b) for i, row in enumerate(front.block_tables) for p_i, b in enumerate(row) if 0 <= int(b) != OOB_PAGE and p_i * self.page_size >= int(front.seq_lens[i]) and int(b) not in reused]
                if fresh: self.free_blocks(fresh)
        else:
            kv_in = [int(x) for x in inputs["kv_lens"]]
            eff_in = {**inputs, "seq_lens": kv_in, **({INPUT_POSITIONS: infer_positions([int(x) for x in inputs["cu_seqlens"]], kv_in)} if _mval(inputs, INPUT_POSITIONS) is None else {})}
            front, order, cu_orig = self.parse_forward_front(eff_in, reorder_decode_first=True)
            kv_lens = list(front.seq_lens)
        step = build_step_meta({"cu_seqlens": front.cu_q, "kv_lens": kv_lens, "block_tables": front.block_tables}, num_blocks=self.num_blocks, page_size=self.page_size)
        return front.token_ids, front.positions, step, front.mode, order, cu_orig

    def _permute_wire_in(self, val: Any, order: Optional[List[int]], cu_orig: Sequence[int]) -> Any:
        if val is None or order is None:
            return val
        import numpy as np

        idx = [r for s in order for r in range(cu_orig[s], cu_orig[s + 1])]
        if type(val) is tuple and len(val) == 3 and type(val[0]) in (bytes, bytearray, memoryview):
            raw, dt, shp = val
            np_dt = np.uint16 if dt == "bfloat16" else (np.int32 if dt == "int32" else np.float32)
            perm = np.ascontiguousarray(np.frombuffer(bytes(raw), np_dt).reshape(tuple(shp))[idx])
            return (perm.tobytes(), dt, list(perm.shape))
        return np.asarray(val)[idx]

    def _rep_sharding(self, phase: str) -> Any:
        if self._jax_trunk is None:
            return None
        mesh = self._jax_trunk._meshes.for_phase(phase)
        if mesh is None:
            return None
        ckey = (str(phase), id(mesh))
        sh = self._rep_sharding_cache[ckey] if ckey in self._rep_sharding_cache else None
        if sh is None:
            sh = spmd_mesh.make_sharding(mesh, ())
            self._rep_sharding_cache[ckey] = sh
        return sh

    def _update_future_tokens_decode(self, inputs: Mapping[str, Any], h_dev: Any, n_seq: int, *, next_token_ids: Any = None) -> None:
        if self.token_substitutor is None or not self.token_substitutor.enabled or not self.is_last_stage or self._jax_trunk is None:
            return
        dec_jw = _mval(self._jax_trunk._jw_by_phase, "decode")
        lm_head = None if dec_jw is None else dec_jw.lm_head
        rep = self._rep_sharding("decode")
        self.update_future_map_greedy(h_dev, lm_head, inputs, n_seq, sharding_or_device=rep, next_token_ids=next_token_ids, align_hidden=False)

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, async_chain.ForwardMeta]:
        if self._jax_trunk is None or self.geometry is None or not self._weights_ready:
            raise async_chain.PreEnqueueError("Glm53Runner.init() must complete before forward()")
        try:
            tok_ids, pos, step, mode, order, _ = self._prepare_batch(inputs)
            if order is not None:
                raise async_chain.PreEnqueueError("async dispatch requires decode-first ordered batch")
            phase = "decode" if str(mode).lower() == "decode" else "prefill"
            if self._jax_trunk.plan.pd_role in ("prefill", "decode") and phase != self._jax_trunk.plan.pd_role:
                raise async_chain.PreEnqueueError(f"pd_role={self._jax_trunk.plan.pd_role!r} forbids phase {phase!r}")
            is_tv = bool(_mval(inputs, INPUT_IS_TARGET_VERIFY, False))
            if phase == "decode":
                plan = self._jax_trunk.plan
                _, s_b, _ = plan.bucket_decode_shape(int(step.num_seqs), int(step.pages_per_seq))
                if int(step.total_tokens) > int(step.num_seqs):
                    p_sz = max(1, int(plan.dp_size))
                    s_loc = max(1, s_b // p_sz)
                    q_l = [int(x) for x in step.q_lens]
                    max_rq = max((sum(q_l[r * s_loc : min(int(step.num_seqs), (r + 1) * s_loc)]) for r in range(p_sz)), default=1)
                    if p_sz <= 1 or max_rq > s_loc:
                        plan.decode_verify_token_bucket(int(step.total_tokens) if p_sz <= 1 else p_sz * max_rq, allow_raise=True)
            else:
                self._jax_trunk.plan.bucket_prefill_shape(int(step.total_tokens), int(step.num_seqs), int(step.pages_per_seq))
        except async_chain.PreEnqueueError:
            raise
        except (ValueError, KeyError, TypeError, WorkerRequestError) as exc:
            raise async_chain.PreEnqueueError(str(exc)) from exc
        cap_aux = bool(_mval(inputs, INPUT_CAPTURE_AUX_HIDDEN, False))
        cache_dev = bool(_mval(inputs, INPUT_CACHE_DEVICE_HIDDEN, False))
        want_lm = bool(_mval(inputs, INPUT_COMPUTE_LM_HEAD, False))
        need_all = bool(_mval(inputs, INPUT_NEED_ALL_LOGITS, False))
        skip_wire = bool(_mval(inputs, INPUT_SKIP_WIRE_HIDDEN, False))
        if want_lm and not self.is_last_stage:
            raise async_chain.PreEnqueueError("compute_lm_head requires is_last_stage=True")
        fmap = self._future_token_ids_map if (self.token_substitutor is not None and self.token_substitutor.enabled) else None
        lt_idx = batch_meta.last_token_indices(inputs, step.total_tokens) if (self.is_last_stage and not need_all and not is_tv) else None
        keep_full_aux = bool(cap_aux and cache_dev)
        pass_lt = lt_idx if not keep_full_aux else None
        raw_dr = _mval(inputs, "dp_ranks")
        if raw_dr is None and _mval(inputs, "dp_rank") is not None:
            raw_dr = [int(inputs["dp_rank"])] * int(step.num_seqs)
        h_dev, aux_dev, carry_dev, probe = self._jax_trunk.forward_device(
            tok_ids, pos, step, mode=mode, capture_aux_hidden=cap_aux, future_map=fmap,
            hidden_in=_mval(inputs, "hidden_states"), stage_carry_in=_mval(inputs, "stage_carry"),
            last_token_indices=pass_lt,
            request_ids=batch_meta.explicit_row_request_ids(inputs),
            dp_ranks=raw_dr,
        )
        h_wire_dev = h_dev
        if keep_full_aux and lt_idx is not None and int(h_dev.shape[0]) > len(lt_idx):
            from rtp_llm.tpu.worker.modules.base import sampling

            h_wire_dev = sampling.compiled_gather_rows_bucketed(h_dev, lt_idx, out_sharding=self._rep_sharding(phase))
        tot_rows = int(step.total_tokens) if keep_full_aux else (len(lt_idx) if lt_idx is not None else int(step.total_tokens))
        bucket_rows = int((aux_dev if (keep_full_aux and aux_dev is not None) else h_wire_dev).shape[0])
        meta = async_chain.make_forward_meta(tot_rows, bucket_rows, self.geometry.hidden, mode=mode, num_seqs=step.num_seqs, stage_carry_dev=carry_dev, skip_wire_hidden=skip_wire)
        if want_lm:
            jw_phase = _mval(self._jax_trunk._jw_by_phase, phase)
            lm_head = None if jw_phase is None else jw_phase.lm_head
            if lm_head is None:
                raise RuntimeError(f"Glm53Runner lm_head missing for phase={phase!r}")
            out_sh = self._rep_sharding(phase)
            fut, _ = runner_base.build_sampled_step_output(
                h_wire_dev, aux_dev, inputs, lm_head, n_seq=int(step.num_seqs), total_toks=int(step.total_tokens),
                cu_q=step.cu_q_lens, mode=mode, out_sharding=out_sh,
                last_only_rows=(len(lt_idx) if lt_idx is not None else (int(step.total_tokens) if is_tv else None)),
                after_sample_fn=(lambda s_tok: self._update_future_tokens_decode(inputs, h_dev, int(step.num_seqs), next_token_ids=s_tok) if (mode == "decode" and not is_tv) else None),
                future_cls=_Glm53SampledAsyncFuture, probe=probe, lt_idx=lt_idx, total_tokens=int(step.total_tokens),
            )
            return fut, None, meta
        if mode == "decode" and not is_tv:
            self._update_future_tokens_decode(inputs, h_dev, int(step.num_seqs))
        return _Glm53AsyncFuture(h_wire_dev, aux_dev, probe, skip_aux_wire=keep_full_aux, lt_idx=lt_idx, total_tokens=int(step.total_tokens)), None, meta

    def _forward_chunked_prefill(self, inputs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self._jax_trunk is None or not bool(_mval(self.config, "prefill_chunk_oversized", False)): return None
        tok_ids, pos, step, mode, order, cu_orig = self._prepare_batch(inputs)
        if str(mode).lower() == "decode" or order is not None or _mval(inputs, "hidden_states") is not None:
            return None
        q_chunk, s_max, n_seq = int(self._jax_trunk.plan.q_chunk), int(self._jax_trunk.plan.max_prefill_seqs), len(cu_orig) - 1
        if int(step.total_tokens) <= q_chunk and n_seq <= s_max:
            return None
        from collections import deque
        import numpy as np

        done, s_len = [0] * n_seq, [int(cu_orig[s + 1]) - int(cu_orig[s]) for s in range(n_seq)]
        raw_sl = [int(x) for x in inputs[INPUT_SEQ_LENS]] if _mval(inputs, INPUT_SEQ_LENS) is not None else [max(0, int(x) - s_len[i]) for i, x in enumerate(_mval(inputs, "kv_lens") or [0] * n_seq)]
        bts = [[int(b) for b in r] for r in inputs[INPUT_BLOCK_TABLES]]
        want_lm, want_sampled = bool(_mval(inputs, INPUT_COMPUTE_LM_HEAD, False)), bool(_mval(inputs, INPUT_RETURN_SAMPLED_TOKENS, False))
        need_all, skip_wire = bool(_mval(inputs, INPUT_NEED_ALL_LOGITS, False)), bool(_mval(inputs, INPUT_SKIP_WIRE_HIDDEN, False))
        cache_dev, cap_aux = bool(_mval(inputs, INPUT_CACHE_DEVICE_HIDDEN, False)), bool(_mval(inputs, INPUT_CAPTURE_AUX_HIDDEN, False))
        last_only = batch_meta.last_token_indices(inputs, int(step.total_tokens)) is not None and self.is_last_stage and not need_all
        seq_h, seq_a, seq_out = [[] for _ in range(n_seq)], [[] for _ in range(n_seq)], [[] for _ in range(n_seq)]
        last_h, last_a, last_out = [None] * n_seq, [None] * n_seq, [None] * n_seq
        chunks: List[Tuple[List[Tuple[int, int, int, int, bool]], List[int], bool, Dict[str, Any]]] = []
        while True:
            items, tok_cnt = [], 0
            for s in range(n_seq):
                if (rem := s_len[s] - done[s]) <= 0:
                    continue
                if (avail := q_chunk - tok_cnt) <= 0 or len(items) >= s_max:
                    break
                take = min(rem, avail)
                items.append((s, int(cu_orig[s]) + done[s], take, raw_sl[s] + done[s], (done[s] + take) == s_len[s]))
                done[s] += take
                tok_cnt += take
                if tok_cnt >= q_chunk or len(items) >= s_max:
                    break
            if not items:
                break
            c_toks, c_pos, c_sl, c_ql, c_cu, c_bt = [], [], [], [], [0], []
            for s, lo, take, kv_off, _ in items:
                c_toks.extend(tok_ids[lo : lo + take])
                c_pos.extend(pos[lo : lo + take])
                c_sl.append(kv_off)
                c_ql.append(take)
                c_cu.append(len(c_toks))
                c_bt.append(bts[s])
            chunk_lm = want_lm and (need_all or any(it[4] for it in items))
            c_in: Dict[str, Any] = {
                INPUT_TOKEN_IDS: c_toks, INPUT_POSITIONS: c_pos, INPUT_SEQ_LENS: c_sl,
                "q_lens": c_ql, "cu_seqlens": c_cu, INPUT_BLOCK_TABLES: c_bt, INPUT_MODE: "prefill",
                **({INPUT_CAPTURE_AUX_HIDDEN: True} if cap_aux else {}), **({INPUT_LAST_TOKEN_ONLY: True} if last_only else {}),
                **({INPUT_SKIP_WIRE_HIDDEN: True} if skip_wire else {}), **({INPUT_COMPUTE_LM_HEAD: True} if chunk_lm else {}),
                **({INPUT_RETURN_SAMPLED_TOKENS: True} if (chunk_lm and want_sampled) else {}), **({INPUT_NEED_ALL_LOGITS: True} if (chunk_lm and need_all) else {}),
            }
            chunks.append((items, c_cu, chunk_lm, c_in))

        def _consume(items: Sequence[Tuple[int, int, int, int, bool]], c_cu: Sequence[int], chunk_lm: bool, c_resp: Mapping[str, Any]) -> None:
            h_u16 = bf16_wire.wire_to_bf16_u16(bytes(c_resp["hidden_states"][0]), c_resp["hidden_states"][2]) if "hidden_states" in c_resp else None
            a_u16 = bf16_wire.wire_to_bf16_u16(bytes(c_resp[AUX_HIDDEN_STATES_KEY][0]), c_resp[AUX_HIDDEN_STATES_KEY][2]) if AUX_HIDDEN_STATES_KEY in c_resp else None
            lm_k = OUTPUT_SAMPLED_TOKENS if want_sampled else OUTPUT_LOGITS
            lm_arr = np.frombuffer(bytes(c_resp[lm_k][0]), (np.int32 if want_sampled else np.float32)).reshape(tuple(c_resp[lm_k][2])) if (chunk_lm and lm_k in c_resp) else None
            for j, (s, _lo, _tk, _kv, is_fin) in enumerate(items):
                if last_only and is_fin:
                    if h_u16 is not None: last_h[s] = h_u16[j : j + 1]
                    if a_u16 is not None: last_a[s] = a_u16[j : j + 1]
                elif not last_only and h_u16 is not None:
                    seq_h[s].append(h_u16[c_cu[j] : c_cu[j + 1]])
                    if a_u16 is not None: seq_a[s].append(a_u16[c_cu[j] : c_cu[j + 1]])
                if lm_arr is not None:
                    if need_all: seq_out[s].append(lm_arr[c_cu[j] : c_cu[j + 1]])
                    elif is_fin: last_out[s] = lm_arr[j : j + 1]

        if self.async_enabled and self.async_chain is not None:
            win, inflight = min(max(1, int(self.async_chain.max_in_flight)), 2), deque()
            for items, c_cu, chunk_lm, c_in in chunks:
                inflight.append((items, c_cu, chunk_lm, self.submit_async(c_in)))
                if len(inflight) >= win:
                    it0, cu0, clm0, hdl0 = inflight.popleft()
                    _consume(it0, cu0, clm0, self.async_chain.fetch(hdl0, timeout_s=None))
            while inflight:
                it0, cu0, clm0, hdl0 = inflight.popleft()
                _consume(it0, cu0, clm0, self.async_chain.fetch(hdl0, timeout_s=None))
        else:
            for items, c_cu, chunk_lm, c_in in chunks:
                _consume(items, c_cu, chunk_lm, self.forward(c_in))
        _cat = lambda ps, ls: np.concatenate([x for x in ls if x is not None], axis=0) if last_only else np.concatenate([np.concatenate(p, axis=0) for p in ps if p], axis=0)
        out: Dict[str, Any] = {WIRE_HIDDEN_SKIPPED_KEY: True} if skip_wire else {"hidden_states": bf16_wire.hidden_to_wire((h_all := _cat(seq_h, last_h)), int(h_all.shape[0]))}
        if cap_aux and not cache_dev and (any((x is not None) for x in last_a) or any(seq_a)):
            out[AUX_HIDDEN_STATES_KEY] = bf16_wire.hidden_to_wire((a_all := _cat(seq_a, last_a)), int(a_all.shape[0]))
        if want_lm:
            lm_all = np.ascontiguousarray(np.concatenate([np.concatenate(p, axis=0) for p in seq_out if p], axis=0) if need_all else np.concatenate([x for x in last_out if x is not None], axis=0), dtype=(np.int32 if want_sampled else np.float32))
            out[OUTPUT_SAMPLED_TOKENS if want_sampled else OUTPUT_LOGITS] = (lm_all.tobytes(), ("int32" if want_sampled else "float32"), [int(d) for d in lm_all.shape])
        return out

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if (chunked := self._forward_chunked_prefill(inputs)) is not None: return chunked
        if not _mval(inputs, "return_device_handle") and _mval(inputs, "hidden_states") is None:
            if self.async_enabled: return self._forward_via_chain(inputs)
            if self._jax_trunk is not None and _mval(inputs, INPUT_COMPUTE_LM_HEAD):
                with self._profiler_step(inputs): return self.forward_materialize(*self.forward_dispatch(inputs))
        return self.forward_stage(inputs)

    def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np

        tok_ids, pos, step, mode, order, cu_orig = self._prepare_batch(inputs)
        cap_aux = bool(_mval(inputs, "capture_aux_hidden", False))
        h_in = self._permute_wire_in(_mval(inputs, "hidden_states"), order, cu_orig)
        c_in = self._permute_wire_in(_mval(inputs, "stage_carry"), order, cu_orig)
        if self._jax_trunk is not None:
            fmap = self._future_token_ids_map if (self.token_substitutor is not None and self.token_substitutor.enabled) else None
            if _mval(inputs, "return_device_handle"):
                assert self.geometry is not None
                h_dev, aux_dev, carry_dev, _ = self._jax_trunk.forward_device(tok_ids, pos, step, mode=mode, capture_aux_hidden=cap_aux, future_map=fmap, hidden_in=h_in, stage_carry_in=c_in)
                resp: Dict[str, Any] = {
                    "hidden_states": bf16_wire.DeviceHiddenHandle(h_dev, total_tokens=step.total_tokens, hidden_size=self.geometry.hidden),
                    **({AUX_HIDDEN_STATES_KEY: bf16_wire.jax_to_wire(aux_dev, rows=step.total_tokens)} if aux_dev is not None else {}),
                    **({"stage_carry": _i32_wire(carry_dev, step.total_tokens)} if carry_dev is not None else {}),
                }
            else:
                resp = self._jax_trunk.forward(tok_ids, pos, step, mode=mode, capture_aux_hidden=cap_aux, future_map=fmap, hidden_in=h_in, stage_carry_in=c_in, last_token_inputs=(inputs if order is None else None))
        else:
            lt_rot = batch_meta.last_token_indices(inputs, step.total_tokens) if (self.is_last_stage and order is None) else None
            resp = run_stage_rotate_forward(self, tok_ids, pos, step, hidden_in=h_in, stage_carry_in=c_in, capture_aux_hidden=cap_aux, last_token_indices=lt_rot)
        if order is not None and not _mval(inputs, "return_device_handle"):
            resp = batch_meta.unpermute_wire_resp(resp, order, cu_orig)
            if "stage_carry" in resp:
                raw, dt, shp = resp["stage_carry"]
                arr, out_c, pos_c = np.frombuffer(bytes(raw), np.int32).reshape(tuple(shp)), np.empty(tuple(shp), np.int32), 0
                for idx in order:
                    s0, s1 = cu_orig[idx], cu_orig[idx + 1]
                    out_c[s0:s1] = arr[pos_c : pos_c + (s1 - s0)]
                    pos_c += s1 - s0
                resp["stage_carry"] = (out_c.tobytes(), dt, list(out_c.shape))
            if self.is_last_stage and (l_idx := batch_meta.last_token_indices(inputs, step.total_tokens)):
                hs = _mval(resp, "hidden_states")
                if type(hs) is tuple and len(hs) == 3 and type(hs[0]) in (bytes, bytearray, memoryview):
                    raw_b, dt_h, shp_h = bytes(hs[0]), hs[1], hs[2]
                    rows_h = int(shp_h[0])
                    rb = len(raw_b) // rows_h if rows_h > 0 else 0
                    if rb > 0:
                        resp["hidden_states"] = (b"".join(raw_b[i * rb : (i + 1) * rb] for i in l_idx), dt_h, [len(l_idx), *shp_h[1:]])
        if _mval(inputs, AUX_HIDDEN_STATES_KEY) is not None:
            resp[AUX_HIDDEN_STATES_KEY] = mtp.merge_aux_hidden_wire(inputs[AUX_HIDDEN_STATES_KEY], resp[AUX_HIDDEN_STATES_KEY]) if AUX_HIDDEN_STATES_KEY in resp else inputs[AUX_HIDDEN_STATES_KEY]
        return resp

    def mtp_commit(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        last_only, skip_greedy = bool(_mval(inputs, "last_only_rows", False)), bool(_mval(inputs, "skip_greedy", False))
        prop = self._mtp_proposer
        if prop is None or (not last_only and not skip_greedy) or "_commit_device" not in dir(prop):
            return super().mtp_commit(inputs)
        import numpy as np

        acc = [[int(t) for t in r] for r in inputs[MTP_INPUT_ACCEPTED_TOKENS]]
        tables = [[int(b) for b in r] for r in inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]]
        kv_lens = [int(x) for x in inputs[MTP_INPUT_DRAFT_KV_LENS]]
        raw_p = inputs[MTP_INPUT_PAIRED_HIDDENS]
        if type(raw_p) is mtp.DevicePairedHiddens or mtp._is_jax_array(raw_p):
            paired: Any = raw_p
        else:
            w = TensorPayload.from_wire(raw_p)
            w.validate()
            paired = mtp.mtp_hidden_from_wire(w.data, list(w.shape))
        jax, _, _ = sbind.require_worker_jax()
        n_seq, skip_wire = len(acc), bool(_mval(inputs, MTP_INPUT_SKIP_WIRE_HIDDENS, False))
        guard = prop.draft_ctrl._guard_ctx(jax, "glm53_mtp.commit")
        try:
            with guard if guard is not None else contextlib.nullcontext():
                h_dev, first_dev, last_dev, order, cu, _ = prop._commit_device(acc, paired, tables, kv_lens, skip_greedy=skip_greedy)
        finally:
            if guard is not None:
                prop.draft_ctrl._last_guard_report = guard.report
        if skip_greedy or first_dev is None:
            first = [0] * n_seq
        else:
            first = [int(v) for v in np.asarray(spmd_mesh.to_host_np(jax, first_dev)).reshape(-1).tolist()[:n_seq]]
        if last_only or skip_wire:
            last_np = np.asarray(spmd_mesh.to_host_np(jax, last_dev), np.float32)[:n_seq]
            if last_only:
                return {"last_hidden": mtp.mtp_hidden_to_wire(last_np), "last_only_rows_used": True, "hidden_lens": [len(r) for r in acc], "first_proposal": first}
            return {"hiddens": mtp._zero_wire([cu[-1], int(last_np.shape[-1])]), "hidden_lens": [len(r) for r in acc], "first_proposal": first, "last_hidden": mtp.mtp_hidden_to_wire(last_np)}
        h_ord_raw = spmd_mesh.to_host_np(jax, h_dev)
        h_orig, last_h = _unpermute_hiddens(np.asarray(h_ord_raw, np.float32)[: cu[-1]], order, cu, n_seq)
        return {"hiddens": mtp.mtp_hidden_to_wire(np.asarray(h_orig, np.float32)), "hidden_lens": [len(r) for r in acc], "first_proposal": first, "last_hidden": mtp.mtp_hidden_to_wire(last_h)}

    def mtp_round_dispatch(self, inputs: Mapping[str, Any]) -> Any:
        req_slots, subst = _mval(inputs, MTP_INPUT_REQUEST_SLOTS), self.token_substitutor
        lean = bool(_mval(inputs, MTP_INPUT_SKIP_WIRE_HIDDENS, True))
        ctx = self._mtp_proposer._lean_round_ctx(lean) if (self._mtp_proposer is not None and "_lean_round_ctx" in dir(self._mtp_proposer)) else contextlib.nullcontext()
        with ctx:
            if req_slots is not None and subst is not None and subst.enabled:
                out = super().mtp_round_dispatch({k: v for k, v in inputs.items() if k != MTP_INPUT_REQUEST_SLOTS})
                dev_toks = out.device_tokens
                if dev_toks is not None:
                    import jax, numpy as np

                    rows_b, sl = int(dev_toks.shape[0]), np.asarray(req_slots, dtype=np.int32).reshape(-1)
                    if int(sl.shape[0]) < rows_b:
                        pad = np.full((rows_b,), -1, dtype=np.int32)
                        pad[: int(sl.shape[0])] = sl
                        sl = pad
                    sh = self._mtp_round_future_map_sharding()
                    self.update_device_future_map(spmd_mesh.put_to_target(jax, sl, sh) if sh is not None else sl, dev_toks, sharding_or_device=sh)
                return out
            return super().mtp_round_dispatch(inputs)

    def update_device_future_map(self, req_slot_indices: Any, next_tokens_or_rows: Any, valid_mask: Any = None, *, donate_map: bool = False, sharding_or_device: Any = None) -> Any:
        import numpy as np

        c = lambda v, dt: (np.asarray(v, dtype=dt) if type(v) in (list, tuple) else v)
        return super().update_device_future_map(c(req_slot_indices, np.int32), c(next_tokens_or_rows, np.int32), c(valid_mask, np.bool_), donate_map=donate_map, sharding_or_device=sharding_or_device)

    def _after_kv_write(self, blocks: Sequence[int], _layers: Sequence[int], *, register_used: bool = True) -> None:
        del blocks, _layers, register_used
        if self._spmd_kv_invalidate is not None and (self._jax_trunk is None or self._jax_trunk._kv_phase != self._jax_trunk.plan.primary_phase):
            self._spmd_kv_invalidate()

    def free_blocks(self, block_ids: Sequence[int]) -> Dict[str, Any]:
        if not (bids := kv_pools.norm_block_indices(block_ids, "block_ids")): return {"freed_blocks": 0}
        return {"freed_blocks": len(bids)}

    def zero_blocks(self, block_ids: Sequence[int], tag: Optional[str] = None) -> None:
        if self.kv_pools is None: raise RuntimeError("Glm53Runner KV pools are not initialized")
        tags = (TAG_MLA_KV, TAG_INDEXER_KV) if tag is None else (normalize_glm53_tag(tag),)
        lock_specs = [(t, l) for t, lm in ((TAG_MLA_KV, self.kv_pools.mla_nope), (TAG_INDEXER_KV, self.kv_pools.indexer_kv)) if t in tags for l in sorted(lm)]
        with contextlib.ExitStack() as stk:
            for t, l in lock_specs: stk.enter_context(pd_wire.get_layer_io_lock(t, l))
            with self._kv_pool_lock:
                self.kv_pools.zero_blocks(block_ids, tag=tag)
                self._after_kv_write(block_ids, (), register_used=False)

    def copy_blocks(self, source_blocks: Sequence[int], target_blocks: Sequence[int], layers: Optional[Sequence[int]] = None, *, tag: Optional[str] = None, token_lengths: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        if self.kv_pools is None: raise RuntimeError("Glm53Runner KV pools are not initialized")
        srcs, dsts = kv_pools.norm_block_indices(source_blocks, "source_blocks"), kv_pools.norm_block_indices(target_blocks, "target_blocks")
        if len(srcs) != len(dsts): raise ValueError(f"source_blocks len {len(srcs)} != target_blocks len {len(dsts)}")
        if len(set(dsts)) != len(dsts): raise ValueError(f"target_blocks must be unique, got {dsts!r}")
        if not srcs: return {"copied_blocks": 0, "completed": True}
        tags = (TAG_MLA_KV, TAG_INDEXER_KV) if tag is None else (normalize_glm53_tag(tag),)
        mla_set, idx_set = set(self.kv_pools.mla_nope), set(self.kv_pools.indexer_kv)
        owned_for_tags = (mla_set if TAG_MLA_KV in tags else set()) | (idx_set if TAG_INDEXER_KV in tags else set())
        if layers is None:
            mla_layers = sorted(mla_set) if TAG_MLA_KV in tags else ()
            idx_layers = sorted(idx_set) if TAG_INDEXER_KV in tags else ()
        else:
            req_layers = [int(l) for l in layers]
            if any(l not in owned_for_tags for l in req_layers):
                raise LayerRoleError(f"requested layers {req_layers} not in owned pool layers {sorted(owned_for_tags)}")
            mla_layers = [l for l in req_layers if l in mla_set] if TAG_MLA_KV in tags else ()
            idx_layers = [l for l in req_layers if l in idx_set] if TAG_INDEXER_KV in tags else ()
        lock_specs = [*((TAG_MLA_KV, l) for l in sorted(set(mla_layers))), *((TAG_INDEXER_KV, l) for l in sorted(set(idx_layers)))]
        with contextlib.ExitStack() as stk:
            for t, l in lock_specs: stk.enter_context(pd_wire.get_layer_io_lock(t, l))
            with self._kv_pool_lock:
                for t_tag in tags:
                    cap = int(self.num_blocks[t_tag])
                    for b in (*srcs, *dsts):
                        if not 0 <= int(b) < cap: raise ValueError(f"{t_tag} block {b} out of range [0, {cap})")
                self.kv_pools.copy_blocks(srcs, dsts, mla_layers=mla_layers, indexer_layers=idx_layers, token_lengths=token_lengths)
                self._after_kv_write(dsts, (*mla_layers, *idx_layers))
        return {"copied_blocks": len(srcs), "completed": True}

    def kv_wait_ready(self, layers: Optional[List[int]] = None, *, tag: Optional[str] = None) -> None:
        if self.kv_pools is None: return
        ad = self._pd_kv_wire_adapter()
        desc, _ = ad.parse(tag)
        for lyr in sorted(set(pd_wire.validate_layer_indices(layers, desc.known_layers(), desc.tag))):
            with ad._layer_lock(desc, lyr), self._kv_pool_lock:
                pd_wire.LayerReadyGroup(desc.get_arrays(lyr)).block_until_ready()

    def state(self) -> Dict[str, Any]:
        jax_panel = None if self._jax_trunk is None else self._jax_trunk.state()
        sp = None if self._jax_trunk is None else self._jax_trunk.plan
        extra: Dict[str, Any] = {
            "plan_ready": bool(self._plan_ready), "mtp_enabled": bool(self.mtp_enabled), "supports_device_lm_head": True,
            "supports_device_sampling": True, "numeric_first_layer": bool(self.numeric_first_layer),
            "numeric_full_trunk": bool(self.numeric_full_trunk), "glm53_runner": bool(self.glm53_runner),
            "forward_face": self._face(), "pending": [f"{gid}: {note}" for gid, note in GAPS],
            **({"mtp": {"mtp_layer": (None if self.layer_plan is None else self.layer_plan.mtp_layer), "proposer_ready": self._mtp_proposer is not None, "skip_topk": (True if self._mtp_proposer is None else self._mtp_proposer.skip_topk), "pool_pages": _mval(self.num_blocks, TAG_MLA_KV), **({"draft_jit": self._mtp_draft_jit.state()} if self._mtp_draft_jit is not None else {})}} if self.mtp_enabled else {}),
            **({"jax_trunk": jax_panel} if jax_panel is not None else {}),
            **({"layer_plan": self.layer_plan.summary()} if self.layer_plan is not None else {}),
            **({"kv_plan": self.kv_plan.summary(), "num_blocks": dict(self.num_blocks)} if self.kv_plan is not None else {}),
            **({"topk_buffer": {"shape": list(self.topk_buffer_plan.shape()), "dtype": self.topk_buffer_plan.dtype, "num_full_writers": len(self.layer_plan.full_indexer_layers)}} if (self.topk_buffer_plan is not None and self.layer_plan is not None) else {}),
            **({"loaded_layers": list(self.stage.loaded_layers())} if self.stage is not None else {}),
            **({"layer_devices": {int(k): str(v) for k, v in self._layer_device_map.items()}} if self._layer_device_map else {}),
            **({"ckpt_form": self._stage_ckpt_form} if self._stage_ckpt_form is not None else {}),
            **({"spmd": (ss := sp.summary()), **({"tp_size": ss["tp_size"], "pp_size": int(sp.pp_size)} if (sp.is_spmd or sp.pp_size > 1) else {})} if sp is not None else {}),
            **({"aot_dispatch": jax_panel["aot_dispatch"]} if (jax_panel is not None and "aot_dispatch" in jax_panel) else {}),
            **({"compile_guard": jax_panel["compile_guard"]} if (jax_panel is not None and "compile_guard" in jax_panel) else {}),
            **({"hbm_stats": hbm} if (hbm := self._local_hbm_stats()) is not None else {}),
        }
        return self.base_state_panel(extra)

    def _local_hbm_stats(self) -> Optional[Dict[str, Any]]:
        try:
            from rtp_llm.tpu.worker.weights import spec_bind as sbind
            jax, _, _ = sbind.require_worker_jax()
            rows = [r for d in jax.local_devices() if "memory_stats" in dir(d) and type(r := d.memory_stats()) is dict and "bytes_in_use" in r]
            if not rows: return None
            return {"num_local_devices": len(rows), "max_in_use_gib": round(max(int(r["bytes_in_use"]) for r in rows) / (1024**3), 3), "max_peak_gib": round(max(int(r["peak_bytes_in_use"]) for r in rows if "peak_bytes_in_use" in r) / (1024**3), 3) if any("peak_bytes_in_use" in r for r in rows) else None, "limit_gib": round(int(rows[0]["bytes_limit"]) / (1024**3), 3) if "bytes_limit" in rows[0] else None}
        except Exception: return None


def runner_factory(config: Dict[str, Any]) -> Glm53Runner: return Glm53Runner(config)
