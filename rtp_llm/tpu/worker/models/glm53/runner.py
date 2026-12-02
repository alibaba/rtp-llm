# -*- coding: utf-8 -*-
"""GLM-5.3 TPU worker runner (SPMD trunk, MTP mixin, async chain, PD KV wire)."""
from __future__ import annotations

import gc
import json
import os
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import AUX_HIDDEN_STATES_KEY, INPUT_POSITIONS, WorkerRequestError
from rtp_llm.tpu.worker.modules.speculative import mtp
from rtp_llm.tpu.worker.runtime import async_chain, batch_meta, bf16_wire, pd_wire, runner_base, spmd_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.weights import pp_stage_slice

from .config import (
    DsaStepMeta,
    FORWARD_FACE_FULL_TRUNK,
    FORWARD_FACE_JAX_TRUNK,
    FORWARD_FACE_PP_STAGE_JIT,
    GAPS,
    Glm53Geometry,
    Glm53KvPlan,
    Glm53KvPools,
    Glm53LayerPlan,
    Glm53TopkBuffer,
    Glm53TopkBufferPlan,
    LayerRoleError,
    PAGE_SIZE,
    RopeLayoutPlan,
    TAG_INDEXER_KV,
    TAG_MLA_KV,
    TOPK,
    _DEFAULT_BLOCKS,
    build_step_meta,
    classify_quant_config,
    engine_gate_enabled,
    infer_positions,
    jax_trunk_config,
    mtp_draft_jit_config,
    resolve_hack_layer_num,
    validate_moe_router_dtype,
)
from .exec_spmd import _i32_wire, attach_spmd_controller, run_stage_rotate_forward
from .mtp_draft import wire_mtp_draft_jit
from .weights import _layer_to_jax_dict, build_runner_weights


def _resolve_rope_layout(cfg: Mapping[str, Any], geom: Glm53Geometry) -> Optional[RopeLayoutPlan]:
    if not batch_meta.resolve_flag(cfg, "tpu_rope_packed64", default=False).value:
        return None
    from rtp_llm.tpu.worker.kernels.glm53.mla.sparse import rope_packed64 as rp64

    rc = rp64.rope_cache_plan(int(geom.rope), PAGE_SIZE, env={rp64.ROPE_PACKED64_ENV: "1"})
    return RopeLayoutPlan(rc.form, rc.token_bytes, rc.tokens_per_row, rc.rows_per_page)


class _Glm53AsyncFuture(async_chain.MultiTensorFuture):
    """Defers finite-probe read to async fetch so submit/dispatch performs 0 host syncs."""

    def __init__(self, hidden: Any, aux: Any, probe: Any) -> None:
        super().__init__(hidden, aux)
        self._probe = probe

    def device_get(self) -> Any:
        import numpy as np

        h_u16 = super().device_get()
        if self._probe is not None and not bool(np.asarray(async_chain.async_d2h_get(self._probe)).all()):
            raise ValueError("Non-finite hidden_states produced in Glm53SpmdTrunkController")
        return h_u16


class Glm53Runner(mtp.MtpRunnerMixin, TpuSpmdRunner):
    name: str = "glm53_runner"
    _default_kv_tag: Optional[str] = TAG_MLA_KV
    _mtp_disabled_exc_type: Any = RuntimeError

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.geometry = self.layer_plan = self.kv_plan = self.topk_buffer_plan = self.rope_layout = self.stage = self.weights = self.kv_pools = self.topk_buffer = self._stage_ckpt_form = self._jax_trunk = self._mtp_draft_jit = self._mtp_proposer = self._mtp_draft_jit_cfg = self._spmd_kv_invalidate = self._layer_exec = None
        self.num_blocks: Dict[str, int] = {}
        self.page_size, self.device_index = PAGE_SIZE, 0
        self.mtp_enabled = self.numeric_first_layer = self.numeric_full_trunk = self.glm53_runner = self._plan_ready = self._stage_active = self._release_host_weights = False
        self._stage_layers: Dict[int, Dict[str, Any]] = {}
        self._stage_top: Dict[str, Any] = {}
        self._layer_device_map: Dict[int, Any] = {}

    @property
    def layer_exec(self) -> Any:
        return self._layer_exec

    def _mtp_round_future_map_sharding(self) -> Any:
        if self._mtp_proposer is None:
            return None
        return spmd_mesh.make_sharding(self._mtp_proposer.draft_ctrl._meshes["decode"], ())

    def _parse_kv_groups(self) -> None:
        cfg = self.config
        raw = cfg.get("kv_groups") or cfg.get("pools") or cfg.get("num_blocks")
        if type(raw) in (dict, MappingProxyType):
            nm = raw.get(TAG_MLA_KV, raw.get("default"))
            ni = raw.get(TAG_INDEXER_KV, raw.get(TAG_MLA_KV, raw.get("default")))
            b_mla = runner_base.positive_pool_field(TAG_MLA_KV, "num_blocks", nm.get("num_blocks") if type(nm) in (dict, MappingProxyType) else nm, _DEFAULT_BLOCKS)
            b_idx = runner_base.positive_pool_field(TAG_INDEXER_KV, "num_blocks", ni.get("num_blocks") if type(ni) in (dict, MappingProxyType) else ni, b_mla)
        else:
            b_mla = b_idx = int(raw) if (type(raw) is int and raw > 0) else int(cfg.get("num_kv_blocks", _DEFAULT_BLOCKS))
        self.num_blocks = {TAG_MLA_KV: b_mla, TAG_INDEXER_KV: b_idx}

    def init_plan(self) -> None:
        cfg, model_dir = self.config, self.config.get("model_path")
        if type(model_dir) is not str or not model_dir:
            raise ValueError("init config requires model_path (str)")
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as fh:
            raw_cfg: Dict[str, Any] = json.load(fh)
        layers_cfg = cfg.get("layers") or {}
        raw_idx = layers_cfg.get("indexer_types") if layers_cfg.get("indexer_types") is not None else raw_cfg.get("indexer_types")
        self.geometry, idx_types = resolve_hack_layer_num(raw_cfg, cfg, raw_idx)
        self._stage_ckpt_form = classify_quant_config(raw_cfg.get("quantization_config"))
        validate_moe_router_dtype(raw_cfg.get("moe_router_dtype", "float32"))
        if idx_types is not None and layers_cfg.get("num") is not None and int(layers_cfg["num"]) != self.geometry.num_layers:
            raise LayerRoleError(f"layers.num {layers_cfg['num']} != num_hidden_layers {self.geometry.num_layers}")
        has_pp = int(cfg.get("pp_size", 1) or 1) > 1 or cfg.get("layer_range") is not None or cfg.get("stage_layers") is not None or bool(cfg.get("stage_device_rotate", False))
        self.stage = pp_stage_slice.resolve_pp_stage(cfg, self.geometry.num_layers, respect_hack_layer_num=True) if has_pp else None
        self._stage_active = self.stage is not None
        self.is_first_stage = True if self.stage is None else bool(self.stage.is_first_stage)
        self.is_last_stage = True if self.stage is None else bool(self.stage.is_last_stage)
        self.layer_plan = Glm53LayerPlan.from_geometry(self.geometry, idx_types, stage=self.stage)
        self.layer_plan.validate()
        self.layers = tuple(self.layer_plan.backbone_layers())
        if (raw_mtp := cfg.get("mtp_enabled", None)) is not None and type(raw_mtp) is not bool:
            raise LayerRoleError(f"mtp_enabled must be bool, got {raw_mtp!r}")
        self.mtp_enabled, self.rope_layout = bool(raw_mtp), _resolve_rope_layout(cfg, self.geometry)
        if self.rope_layout is not None and self.rope_layout.form == "packed" and self.mtp_enabled:
            raise LayerRoleError("tpu_rope_packed64 is incompatible with mtp_enabled")
        self.kv_plan = Glm53KvPlan.from_layer_plan(self.layer_plan, mtp_enabled=self.mtp_enabled, rope_layout=self.rope_layout)
        self._parse_kv_groups()
        max_toks = cfg.get("max_num_batched_tokens", int(self.num_blocks[TAG_MLA_KV]) * PAGE_SIZE)
        topk, page_size = int(cfg.get("topk", TOPK)), int(cfg.get("page_size", PAGE_SIZE))
        if type(max_toks) is not int or max_toks <= 0 or topk != TOPK or page_size != PAGE_SIZE:
            raise LayerRoleError(f"invalid max_toks={max_toks!r} / frozen topk={topk} (expected {TOPK}) / page_size={page_size} (expected {PAGE_SIZE})")
        self.topk_buffer_plan = Glm53TopkBufferPlan(max_toks, topk)
        self.topk_buffer_plan.validate()
        self.page_size, self.device_index, self.glm53_runner = page_size, int(cfg.get("device_index", 0)), engine_gate_enabled(cfg)
        jcfg = jax_trunk_config(cfg)
        self._jax_trunk = attach_spmd_controller(self, jcfg) if (jcfg is not None and not bool(cfg.get("stage_device_rotate", False))) else None
        self._mtp_draft_jit_cfg = mtp_draft_jit_config(cfg, mtp_enabled=self.mtp_enabled, jax_trunk_attached=self._jax_trunk is not None)
        self._release_host_weights = batch_meta.resolve_flag(cfg, "release_host_weights", default=False, env_key="TPU_RELEASE_HOST_WEIGHTS", env_overrides=False).value
        if self._release_host_weights and self.mtp_enabled and self._mtp_draft_jit_cfg is None:
            raise LayerRoleError("release_host_weights with mtp_enabled requires glm53_mtp_draft_jit")
        if self._jax_trunk is not None:
            self._arm_compile_cache(model_dir=model_dir, buckets=self._jax_trunk.plan.decode_buckets, pages_per_seq=1, num_layers=len(self.layers), page_size=self.page_size, num_pages=self.num_blocks[TAG_MLA_KV])
        self._init_async_runner(cfg, chain_name="glm53_async_chain", capacity=int(cfg.get("max_num_seqs", 64)))
        self._plan_ready = True

    def init(self) -> None:
        if not self._plan_ready:
            self.init_plan()
        jax = runner_base.require_worker_jax(self.name, "init_plan only on CPU hosts")
        assert self.geometry is not None and self.layer_plan is not None and self.kv_plan is not None and self.topk_buffer_plan is not None
        self.weights = build_runner_weights(self.config["model_path"], self.geometry, self.layer_plan, include_mtp=(self.mtp_enabled and self.is_last_stage), stage=self.stage, cfg_map=self.config)
        self._stage_ckpt_form = self.weights.ckpt_form
        all_devs = spmd_mesh.select_worker_devices(jax.devices(), self.config)
        if self._jax_trunk is None and self._stage_active:
            stage_devs = spmd_mesh.slice_stage_devices(all_devs, pp_size=int(self.config.get("pp_size", 1) or 1), pp_rank=int(self.config.get("pp_rank", 0) or 0))
            owned = self.layer_plan.backbone_layers()
            self._layer_device_map = pp_stage_slice.assign_stage_layer_devices(owned, owned[0] if owned else 0, stage_devs)
            use_tpu = str(jax.default_backend()) == "tpu"
            dt = jax.numpy.bfloat16 if use_tpu else jax.numpy.float32
            self.kv_pools = Glm53KvPools(self.kv_plan, self.num_blocks, layer_devices=self._layer_device_map)
            self.topk_buffer = Glm53TopkBuffer(self.topk_buffer_plan, device=stage_devs[0])
            self._stage_layers = {l: _layer_to_jax_dict(self.weights.layers[l], use_tpu=use_tpu, device=self._layer_device_map[l]) for l in owned}
            self._stage_top = {
                "embed": None if self.weights.embed_tokens is None else jax.device_put(jax.numpy.asarray(self.weights.embed_tokens, dt), stage_devs[0]),
                "final_norm": None if self.weights.final_norm is None else jax.device_put(jax.numpy.asarray(self.weights.final_norm, jax.numpy.float32), stage_devs[-1]),
            }
        else:
            dev0 = all_devs[min(self.device_index, len(all_devs) - 1)]
            self.kv_pools = Glm53KvPools(self.kv_plan, self.num_blocks, device=dev0)
            self.topk_buffer = Glm53TopkBuffer(self.topk_buffer_plan, device=dev0)
            if self._jax_trunk is not None:
                self._jax_trunk.build()
                self.spmd_exec = self._jax_trunk._exec
                self._layer_exec = self._jax_trunk._layer_exec
        if self.mtp_enabled and self.is_last_stage:
            wire_mtp_draft_jit(self)
        if self._release_host_weights:
            self.weights = None
            gc.collect()
        p = self.kv_pools
        assert p is not None
        self.register_kv_wire(
            (
                pd_wire.TagWireDesc(TAG_MLA_KV, lambda: int(p.num_blocks[TAG_MLA_KV]), lambda: sorted(p.mla_nope), lambda l: p.mla_pair(l), lambda l, a: p.replace_mla(l, a[0], a[1]), "mla_kv block", False, None, None, self._after_kv_write),
                pd_wire.TagWireDesc(TAG_INDEXER_KV, lambda: int(p.num_blocks[TAG_INDEXER_KV]), lambda: sorted(p.indexer_kv), lambda l: (p.indexer_row(l),), lambda l, a: p.replace_indexer(l, a[0]), "indexer_kv block", False, None, None, self._after_kv_write),
            ),
            aliases={"default": TAG_MLA_KV},
            default_tag=TAG_MLA_KV,
            label="glm53",
        )
        self._weights_ready = True

    def _face(self) -> str:
        if self._stage_active:
            return FORWARD_FACE_PP_STAGE_JIT
        return FORWARD_FACE_JAX_TRUNK if self._jax_trunk is not None else FORWARD_FACE_FULL_TRUNK

    def _prepare_batch(self, inputs: Mapping[str, Any]) -> Tuple[List[int], List[int], DsaStepMeta, str, Optional[List[int]], List[int]]:
        if not self._weights_ready:
            raise RuntimeError("Glm53Runner.init() must complete before forward()")
        kv_in = [int(x) for x in inputs["kv_lens"]]
        eff_in = {**inputs, "seq_lens": kv_in, **({INPUT_POSITIONS: infer_positions([int(x) for x in inputs["cu_seqlens"]], kv_in)} if inputs.get(INPUT_POSITIONS) is None else {})}
        front, order, cu_orig = self.parse_forward_front(eff_in, reorder_decode_first=True)
        step = build_step_meta({"cu_seqlens": front.cu_q, "kv_lens": front.seq_lens, "block_tables": front.block_tables}, num_blocks=self.num_blocks, page_size=self.page_size)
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

    def _update_future_tokens_decode(self, inputs: Mapping[str, Any], h_dev: Any, n_seq: int) -> None:
        if self.token_substitutor is None or not self.token_substitutor.enabled or not self.is_last_stage or self._jax_trunk is None:
            return
        lm_head = self._jax_trunk._jw_by_phase.get("decode", {}).get("lm_head")
        rep = spmd_mesh.make_sharding(self._jax_trunk._meshes["decode"], ())
        self.update_future_map_greedy(h_dev, lm_head, inputs, n_seq, sharding_or_device=rep, align_hidden=False)

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
        assert self._jax_trunk is not None and self.geometry is not None
        tok_ids, pos, step, mode, order, _ = self._prepare_batch(inputs)
        if order is not None:
            raise WorkerRequestError("async dispatch requires decode-first ordered batch")
        cap_aux = bool(inputs.get("capture_aux_hidden", False))
        fmap = self._future_token_ids_map if (self.token_substitutor is not None and self.token_substitutor.enabled) else None
        h_dev, aux_dev, carry_dev, probe = self._jax_trunk.forward_device(tok_ids, pos, step, mode=mode, capture_aux_hidden=cap_aux, future_map=fmap, hidden_in=inputs.get("hidden_states"), stage_carry_in=inputs.get("stage_carry"))
        if mode == "decode":
            self._update_future_tokens_decode(inputs, h_dev, int(step.num_seqs))
        h_dev = batch_meta.maybe_slice_last_token_device(h_dev, inputs, total_rows=step.total_tokens) if (self.is_last_stage and not cap_aux) else h_dev
        tot_rows = int(h_dev.shape[0]) if (inputs.get("last_token_only") and self.is_last_stage and not cap_aux) else int(step.total_tokens)
        meta = async_chain.make_forward_meta(tot_rows, int(h_dev.shape[0]), self.geometry.hidden, mode=mode, num_seqs=step.num_seqs)
        if carry_dev is not None:
            meta["_stage_carry_dev"] = carry_dev
        return _Glm53AsyncFuture(h_dev, aux_dev, probe), None, meta

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self.async_enabled and not inputs.get("return_device_handle") and inputs.get("hidden_states") is None:
            return self._forward_via_chain(inputs)
        return self.forward_stage(inputs)

    def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np

        tok_ids, pos, step, mode, order, cu_orig = self._prepare_batch(inputs)
        cap_aux = bool(inputs.get("capture_aux_hidden", False))
        h_in = self._permute_wire_in(inputs.get("hidden_states"), order, cu_orig)
        c_in = self._permute_wire_in(inputs.get("stage_carry"), order, cu_orig)
        if self._jax_trunk is not None:
            fmap = self._future_token_ids_map if (self.token_substitutor is not None and self.token_substitutor.enabled) else None
            if inputs.get("return_device_handle"):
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
            resp = run_stage_rotate_forward(self, tok_ids, pos, step, hidden_in=h_in, stage_carry_in=c_in, capture_aux_hidden=cap_aux)
        if order is not None and not inputs.get("return_device_handle"):
            resp = batch_meta.unpermute_wire_resp(resp, order, cu_orig)
            if "stage_carry" in resp:
                raw, dt, shp = resp["stage_carry"]
                arr, out_c, pos_c = np.frombuffer(bytes(raw), np.int32).reshape(tuple(shp)), np.empty(tuple(shp), np.int32), 0
                for idx in order:
                    s0, s1 = cu_orig[idx], cu_orig[idx + 1]
                    out_c[s0:s1] = arr[pos_c : pos_c + (s1 - s0)]
                    pos_c += s1 - s0
                resp["stage_carry"] = (out_c.tobytes(), dt, list(out_c.shape))
        if inputs.get(AUX_HIDDEN_STATES_KEY) is not None:
            resp[AUX_HIDDEN_STATES_KEY] = mtp.merge_aux_hidden_wire(inputs[AUX_HIDDEN_STATES_KEY], resp[AUX_HIDDEN_STATES_KEY]) if AUX_HIDDEN_STATES_KEY in resp else inputs[AUX_HIDDEN_STATES_KEY]
        return resp

    def update_device_future_map(self, req_slot_indices: Any, next_tokens_or_rows: Any, valid_mask: Any = None, *, donate_map: bool = False, sharding_or_device: Any = None) -> Any:
        import numpy as np

        c = lambda v, dt: (np.asarray(v, dtype=dt) if type(v) in (list, tuple) else v)
        return super().update_device_future_map(c(req_slot_indices, np.int32), c(next_tokens_or_rows, np.int32), c(valid_mask, np.bool_), donate_map=donate_map, sharding_or_device=sharding_or_device)

    def _after_kv_write(self, blocks: Sequence[int], _layers: Sequence[int]) -> None:
        if self._spmd_kv_invalidate is not None:
            self._spmd_kv_invalidate()
        if self._jax_trunk is not None:
            self._jax_trunk.invalidate_dp_blocks(blocks)
        if self._mtp_draft_jit is not None:
            self._mtp_draft_jit.invalidate_dp_blocks(blocks)

    def zero_blocks(self, block_ids: Sequence[int], tag: Optional[str] = None) -> None:
        if self.kv_pools is None:
            raise RuntimeError("Glm53Runner KV pools are not initialized")
        self.kv_pools.zero_blocks(block_ids, tag=tag)
        self._after_kv_write(block_ids, ())

    def kv_copy_skip_reason(self) -> Optional[str]:
        return None if self.kv_pools is not None else "kv_pools not initialized"

    def state(self) -> Dict[str, Any]:
        jax_panel = None if self._jax_trunk is None else self._jax_trunk.state()
        sp = None if self._jax_trunk is None else self._jax_trunk.plan
        extra: Dict[str, Any] = {
            "plan_ready": bool(self._plan_ready),
            "mtp_enabled": bool(self.mtp_enabled),
            "numeric_first_layer": bool(self.numeric_first_layer),
            "numeric_full_trunk": bool(self.numeric_full_trunk),
            "glm53_runner": bool(self.glm53_runner),
            "forward_face": self._face(),
            "pending": [f"{gid}: {note}" for gid, note in GAPS],
            **({"mtp": {"mtp_layer": (None if self.layer_plan is None else self.layer_plan.mtp_layer), "proposer_ready": self._mtp_proposer is not None, "skip_topk": (True if self._mtp_proposer is None else self._mtp_proposer.skip_topk), "pool_pages": self.num_blocks.get(TAG_MLA_KV), **({"draft_jit": self._mtp_draft_jit.state()} if self._mtp_draft_jit is not None else {})}} if self.mtp_enabled else {}),
            **({"jax_trunk": jax_panel} if jax_panel is not None else {}),
            **({"layer_plan": self.layer_plan.summary()} if self.layer_plan is not None else {}),
            **({"kv_plan": self.kv_plan.summary(), "num_blocks": dict(self.num_blocks)} if self.kv_plan is not None else {}),
            **({"topk_buffer": {"shape": list(self.topk_buffer_plan.shape()), "dtype": self.topk_buffer_plan.dtype, "num_full_writers": len(self.layer_plan.full_indexer_layers)}} if (self.topk_buffer_plan is not None and self.layer_plan is not None) else {}),
            **({"loaded_layers": list(self.stage.loaded_layers())} if self.stage is not None else {}),
            **({"layer_devices": {int(k): str(v) for k, v in self._layer_device_map.items()}} if self._layer_device_map else {}),
            **({"ckpt_form": self._stage_ckpt_form} if self._stage_ckpt_form is not None else {}),
            **({"spmd": (ss := sp.summary()), **({"tp_size": ss["tp_size"], "pp_size": int(sp.pp_size)} if (sp.is_spmd or sp.pp_size > 1) else {})} if sp is not None else {}),
            **({"aot_dispatch": jax_panel["aot_dispatch"]} if (jax_panel is not None and "aot_dispatch" in jax_panel) else {}),
        }
        return self.base_state_panel(extra)


def runner_factory(config: Dict[str, Any]) -> Glm53Runner:
    return Glm53Runner(config)
