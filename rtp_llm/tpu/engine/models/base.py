# -*- coding: utf-8 -*-
"""Shared TPU engine model-face base, spec/MoE config helpers, and MTP forward plumbing (stdlib + protocol)."""
from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import os
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ...protocol import (
    AUX_HIDDEN_STATES_KEY, INPUT_CACHE_BLOCK_TABLES, MODE_DECODE, MODE_PREFILL, MTP_INPUT_ACCEPTED_TOKENS,
    MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS, MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_PAIRED_HIDDENS_HANDLE, MTP_INPUT_PAIRED_HIDDEN_LENS, MTP_INPUT_PAIRED_HIDDEN_ROWS,
    MTP_INPUT_SEED_HIDDENS, MTP_INPUT_SKIP_WIRE_HIDDENS, TensorPayload, WorkerClient,
)
from ..config.engine_config import cfg_int as _cfg_int, cfg_str as _cfg_str
from ..runtime.spawn import (
    ensure_worker as _ensure_worker, resolved_worker_addr as _resolved_worker_addr,
    spawn_enabled as _spawn_enabled, wait_worker_ready as _wait_worker_ready,
)

logger = logging.getLogger(__name__)
_INACTIVE_SP_TYPES, _LM_HEAD_ALIAS = frozenset({"", "none", "sp_type_none", "0"}), "lm_head"
_VISION_KEY_PREFIXES: Tuple[str, ...] = ("model.visual.", "visual.", "vision.", "aligner.", "image_start", "image_newline", "image_end")
TPU_GLM5_MOE_MODE_KEY, TPU_GLM5_MOE_MESH_SIZE_KEY, TPU_GLM5_MOE_DTYPE_KEY, TPU_GLM5_MOE_CHIP_BYTES_KEY = "glm5_moe_mode", "glm5_moe_mesh_size", "glm5_moe_dtype", "glm5_moe_chip_bytes"
GLM5_MOE_INIT_KEYS = (TPU_GLM5_MOE_MODE_KEY, TPU_GLM5_MOE_MESH_SIZE_KEY, TPU_GLM5_MOE_DTYPE_KEY, TPU_GLM5_MOE_CHIP_BYTES_KEY)
GLM5_MOE_MODES, GLM5_MOE_DTYPES = ("reference", "device", "mesh"), ("bf16", "f32", "fp8")


def is_vision_weight_key(key: str) -> bool:
    return any(str(key).startswith(p) for p in _VISION_KEY_PREFIXES)


class TpuMinimalEngineWeightError(ValueError):
    pass


class TpuSpecConfigError(RuntimeError):
    pass


class TpuGlm5MoeConfigError(ValueError):
    pass


@dataclass(frozen=True)
class TpuMtpSpec:
    model_type: str
    gen_num_per_circle: int = 1
    checkpoint_path: str = ""
    hidden_size: int = 0
    mtp_num_layers: int = 0
    geometry: Any = None

    @property
    def reserve_step(self) -> int:
        return self.gen_num_per_circle + 1

    def require_hidden_size(self) -> int:
        if self.hidden_size < 1:
            raise TpuSpecConfigError("spec missing resolved hidden_size")
        return self.hidden_size

    def is_mtp_seed_hidden(self, shape: Sequence[int]) -> bool:
        if self.geometry is not None:
            return bool(self.geometry.is_mtp_seed_hidden(shape))
        if not (dims := list(shape) if shape is not None else []):
            raise TpuSpecConfigError(f"hidden shape must be non-empty, got {shape!r}")
        if type(dims[-1]) is not int:
            raise TpuSpecConfigError(f"hidden width must be int, got {dims[-1]!r}")
        return dims[-1] == self.require_hidden_size()

    @property
    def plain_hidden_width(self) -> int:
        return int(self.geometry.plain_hidden_width) if self.geometry is not None else self.require_hidden_size()


@dataclass(frozen=True)
class TpuDsparkSpec:
    model_type: str
    gen_num_per_circle: int = 1
    checkpoint_path: str = ""
    sample_from_anchor: bool = False

    @property
    def reserve_step(self) -> int:
        return 3 * self.gen_num_per_circle

    @property
    def query_width(self) -> int:
        return self.gen_num_per_circle + (0 if self.sample_from_anchor else 1)


@dataclass(frozen=True)
class TpuGlm5MoeRequest:
    mode: str
    mesh_size: Optional[int] = None
    moe_dtype: Optional[str] = None
    chip_bytes: Optional[int] = None

    def init_config(self) -> Dict[str, Any]:
        return {k: v for k, v in ((TPU_GLM5_MOE_MODE_KEY, self.mode), (TPU_GLM5_MOE_MESH_SIZE_KEY, self.mesh_size), (TPU_GLM5_MOE_DTYPE_KEY, self.moe_dtype), (TPU_GLM5_MOE_CHIP_BYTES_KEY, self.chip_bytes)) if v is not None}


def sp_type_name(value: Any) -> str:
    return "" if value is None else str(value if type(value) in (str, int, float, bool) else value.name).rsplit(".", 1)[-1]


def parse_int_value(value: Any, name: str, error_cls: type = TpuSpecConfigError) -> int:
    if type(value) is not bool:
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    raise error_cls(f"spec field {name} must be int, got {value!r}")


def parse_str_value(value: Any, name: str, error_cls: type = TpuSpecConfigError) -> str:
    if value is None:
        return ""
    if type(value) is not str:
        raise error_cls(f"spec field {name} must be str, got {value!r}")
    return value.strip()


def _parse_draft_base(model_config: Any, label: str, error_cls: type) -> Tuple[int, str]:
    if model_config is None:
        raise error_cls(f"{label} draft model is missing model_config")
    if (gen := parse_int_value(model_config.gen_num_per_cycle, "gen_num_per_cycle", error_cls)) < 1:
        raise error_cls(f"model_config.gen_num_per_cycle must be >= 1, got {gen}")
    if not (ckpt := parse_str_value(model_config.ckpt_path, "ckpt_path", error_cls)):
        raise error_cls(f"{label} draft model_config.ckpt_path is empty")
    return gen, ckpt


def resolve_mtp_spec_from_model_config(model_config: Any, *, draft_model_type: str, error_cls: type = TpuSpecConfigError) -> TpuMtpSpec:
    gen, ckpt = _parse_draft_base(model_config, "MTP", error_cls)
    return TpuMtpSpec(model_type=draft_model_type, gen_num_per_circle=gen, checkpoint_path=ckpt)


def resolve_dspark_spec_from_model_config(model_config: Any, *, draft_model_type: str, error_cls: type = TpuSpecConfigError) -> TpuDsparkSpec:
    gen, ckpt = _parse_draft_base(model_config, "DSpARK", error_cls)
    return TpuDsparkSpec(model_type=draft_model_type, gen_num_per_circle=gen, checkpoint_path=ckpt, sample_from_anchor=bool(model_config.dspark_sample_from_anchor))


def read_text_config(config_json: Any, error_cls: type = TpuSpecConfigError) -> Dict[str, Any]:
    if type(config_json) is not dict:
        raise error_cls(f"config.json must be dict, got {type(config_json).__name__}")
    if type(text := config_json.get("text_config")) is not dict:
        raise error_cls("config.json missing nested text_config")
    return text


def read_dict_int(raw: Dict[str, Any], name: str, error_cls: type = TpuSpecConfigError) -> int:
    if type(val := raw.get(name)) is not int:
        raise error_cls(f"config.json key {name!r} must be int, got {val!r}")
    return val


def read_mtp_layers(config_json: Any, error_cls: type = TpuSpecConfigError) -> int:
    if (layers := read_dict_int(read_text_config(config_json, error_cls), "mtp_num_hidden_layers", error_cls)) < 0:
        raise error_cls(f"mtp_num_hidden_layers must be >= 0, got {layers}")
    return layers


def is_sp_config_active(sp_config: Any) -> bool:
    return False if sp_config is None else ((sp_type_name(sp_config.type).strip().lower() not in _INACTIVE_SP_TYPES) if sp_config.type is not None else bool(sp_config.model_type or sp_config.checkpoint_path))


def is_speculative_aux_active(model: Any) -> bool:
    return is_sp_config_active(model.sp_config) or (model.model_config is not None and bool(model.model_config.capture_aux_hidden_layer_ids or int(model.model_config.gen_num_per_cycle or 0) > 1))


def _glm5_pos_int(env: Mapping[str, Any], key: str) -> int:
    raw = env.get(key, "")
    try:
        val = int(str(raw).strip())
    except (TypeError, ValueError):
        raise TpuGlm5MoeConfigError(f"{key} 须整数，得到 {raw!r}") from None
    if val < 1:
        raise TpuGlm5MoeConfigError(f"{key} 须 >= 1，得到 {val}")
    return val


def resolve_tpu_glm5_moe_request(cfg: Optional[Mapping[str, Any]] = None) -> Optional[TpuGlm5MoeRequest]:
    if cfg is None:
        from rtp_llm.tpu.engine.config.tpu_config import get_active_tpu_config
        source: Mapping[str, Any] = get_active_tpu_config().to_worker_init_fragment()
    else:
        source = cfg
    _s = lambda k: ("" if (v := source.get(k, "")) is None else str(v).strip()) or None
    raw_mode, sub = _s(TPU_GLM5_MOE_MODE_KEY), {k: _s(k) for k in GLM5_MOE_INIT_KEYS[1:]}
    if not raw_mode:
        if (present := sorted(k for k, v in sub.items() if v is not None)):
            raise TpuGlm5MoeConfigError(f"MoE mesh 专属键 {present} 在场而 {TPU_GLM5_MOE_MODE_KEY} 缺席（半配置非法）")
        return None
    if raw_mode not in GLM5_MOE_MODES:
        raise TpuGlm5MoeConfigError(f"{TPU_GLM5_MOE_MODE_KEY} 须 {'|'.join(GLM5_MOE_MODES)}，得到 {raw_mode!r}")
    if (dt := sub[TPU_GLM5_MOE_DTYPE_KEY]) is not None and dt not in GLM5_MOE_DTYPES:
        raise TpuGlm5MoeConfigError(f"{TPU_GLM5_MOE_DTYPE_KEY} 须 {'|'.join(GLM5_MOE_DTYPES)}，得到 {dt!r}")
    return TpuGlm5MoeRequest(mode=raw_mode, moe_dtype=dt, mesh_size=_glm5_pos_int(source, TPU_GLM5_MOE_MESH_SIZE_KEY) if sub[TPU_GLM5_MOE_MESH_SIZE_KEY] else None, chip_bytes=_glm5_pos_int(source, TPU_GLM5_MOE_CHIP_BYTES_KEY) if sub[TPU_GLM5_MOE_CHIP_BYTES_KEY] else None)


def glm5_moe_init_config_from_cfg(cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    return {} if (req := resolve_tpu_glm5_moe_request(cfg)) is None else req.init_config()


def cross_check_tpu_glm5_moe_state(request: Optional[TpuGlm5MoeRequest], runner_state: Mapping[str, Any]) -> None:
    if request is None:
        return
    if (wm := runner_state.get("moe_mode")) != request.mode:
        raise RuntimeError(f"worker moe_mode={wm!r} != 引擎请求 {request.mode!r}（init config 透传缺失）")
    if request.mode != "mesh":
        return
    if type(mesh := runner_state.get("moe_mesh")) is not dict:
        raise RuntimeError("worker mesh 面缺 moe_mesh 摘要")
    for key, exp, cast in (("num_devices", request.mesh_size, int), ("dtype", request.moe_dtype, str), ("chip_bytes", request.chip_bytes, int)):
        if exp is None:
            continue
        got = mesh.get(key)
        try:
            gval = cast(got)
        except (TypeError, ValueError):
            raise RuntimeError(f"worker moe_mesh.{key}={got!r} 不可解析（期望 {exp!r}）") from None
        if gval != exp:
            raise RuntimeError(f"worker moe_mesh.{key}={gval!r} != 引擎请求 {exp!r}")


def _pack_outputs(hidden: Any, result: Any, aux_key: str, outputs_cls: Any) -> Any:
    if outputs_cls is None:
        from rtp_llm.ops.compute_ops import PyModelOutputs as outputs_cls
    if (aux := result.get(aux_key) if type(result) is dict else None) is None:
        return outputs_cls(hidden.contiguous())
    from rtp_llm.tpu.engine.proxy.parallel import decode_wire_bfloat16
    return outputs_cls(hidden.contiguous(), mtp_target_hidden_states=decode_wire_bfloat16(aux, aux_key, TensorPayload).contiguous())


def decode_target_outputs(proxy: Any, result: Any, outputs_cls: Any = None) -> Any:
    return _pack_outputs(proxy._decode_hidden(result), result, AUX_HIDDEN_STATES_KEY, outputs_cls)


def _publish_draft_prefill_kv(proxy: Any, attn: Any, attn_by_tag: Optional[Dict[str, Any]]) -> int:
    kv_cache = proxy.kv_cache
    if kv_cache is None:
        return 0
    bridge = proxy._native_pd_bridge
    if bridge is not None and bool(bridge.enabled):
        from rtp_llm.tpu.engine.proxy.kv_sync import proxy_forward_store_hook
        return 1 if proxy_forward_store_hook(proxy, attn_by_tag if attn_by_tag is not None else attn, mode=MODE_PREFILL) else 0
    writer = primary = None
    for c in [attn] + ([c for c in attn_by_tag.values() if c is not attn] if attn_by_tag is not None else []):
        cw, ci = c.cache_store_writer, c.cache_store_inputs
        if cw is not None and ci is not None:
            writer, primary = cw, c
            break
        writer = writer if writer is not None else cw
        primary = primary if primary is not None else (c if ci is not None else None)
    if writer is None or primary is None:
        return 0
    from rtp_llm.tpu.engine.proxy.kv_sync import layer_cache_groups, write_layer_kv_group
    written = 0
    for _lid, groups in layer_cache_groups(kv_cache, kv_cache.layer_count):
        for lkv in groups:
            write_layer_kv_group(writer, lkv, primary, attn_by_tag)
            written += 1
    if written:
        print(f"[native-pd] draft published layers={written}", flush=True)
    return written


def draft_forward_via_commit(
    proxy: Any, inputs: Any, outputs_cls: Any = None, attn_getter: Optional[Callable[[Any], Any]] = None,
    *, paired_hiddens_handle: Optional[int] = None, paired_hidden_rows: Optional[List[int]] = None,
    skip_wire_hiddens: bool = False,
) -> Any:
    if attn_getter is None:
        from rtp_llm.models_py.model_desc.block_map import get_attention_inputs_value as attn_getter
    raw_attn = attn_getter(inputs)
    attn_by_tag = raw_attn if type(raw_attn) is dict else None
    ptag = (proxy._kv_cache_tag if (proxy._kv_cache_tag and proxy._kv_cache_tag in raw_attn) else ("full" if "full" in raw_attn else next(iter(raw_attn)))) if attn_by_tag is not None else None
    attn = raw_attn[ptag] if attn_by_tag is not None else raw_attn
    tids, mode = [int(t) for t in inputs.input_ids.tolist()], MODE_PREFILL if attn.is_prefill else MODE_DECODE
    prefs, seqs, inps = (x.tolist() if x is not None else [] for x in (attn.prefix_lengths, attn.sequence_lengths, attn.input_lengths))
    n, seq_lens, q_lens = (len(seqs) or len(prefs), seqs, [1] * (len(seqs) or len(prefs))) if mode == MODE_DECODE else (len(inps), prefs[:len(inps)] + [0] * max(0, len(inps) - len(prefs)), [int(q) for q in inps])
    assert sum(q_lens) == len(tids), f"q_lens sum {sum(q_lens)} != token count {len(tids)} (mode={mode})"
    if not q_lens or any(q < 1 for q in q_lens):
        raise ValueError(f"MTP draft forward requires non-empty per-sequence q_lens >= 1, got {q_lens!r}")
    blocks = attn.kv_cache_kernel_block_id.tolist() if attn.kv_cache_kernel_block_id is not None else [[] for _ in range(n)]
    accepted, pos = [], 0
    for q in q_lens:
        accepted.append(tids[pos : pos + q])
        pos += q
    payload: Dict[str, Any] = {
        MTP_INPUT_ACCEPTED_TOKENS: accepted, MTP_INPUT_PAIRED_HIDDEN_LENS: q_lens,
        MTP_INPUT_DRAFT_BLOCK_TABLES: [[int(b) for b in row] for row in blocks],
        MTP_INPUT_DRAFT_KV_LENS: [int(s) for s in seq_lens],
    }
    if paired_hiddens_handle is not None:
        payload[MTP_INPUT_PAIRED_HIDDENS_HANDLE] = int(paired_hiddens_handle)
        if paired_hidden_rows is not None:
            payload[MTP_INPUT_PAIRED_HIDDEN_ROWS] = [int(r) for r in paired_hidden_rows]
    else:
        if (hw := proxy._input_hiddens_wire(inputs)) is None:
            raise ValueError("MTP draft forward requires non-empty inputs.input_hiddens")
        payload[MTP_INPUT_PAIRED_HIDDENS] = hw
    if skip_wire_hiddens:
        payload[MTP_INPUT_SKIP_WIRE_HIDDENS] = True
    if attn_by_tag is not None:
        from rtp_llm.tpu.engine.proxy.mixed_pd import extract_cache_block_tables
        if (cbt := extract_cache_block_tables(attn_by_tag, ptag)):
            payload[INPUT_CACHE_BLOCK_TABLES] = cbt
    if inputs.multimodal_inputs is not None:
        from rtp_llm.tpu.engine.proxy.multimodal import extract_multimodal_payload
        from rtp_llm.tpu.protocol import INPUT_MM_FEATURES, INPUT_MM_FEATURE_LOCS
        mm_extra = extract_multimodal_payload(inputs, len(tids))
        if INPUT_MM_FEATURES in mm_extra:
            payload[INPUT_MM_FEATURES] = mm_extra[INPUT_MM_FEATURES]
            payload[INPUT_MM_FEATURE_LOCS] = mm_extra[INPUT_MM_FEATURE_LOCS]
    res = proxy.mtp_commit(payload)
    if mode == MODE_PREFILL:
        _publish_draft_prefill_kv(proxy, attn, attn_by_tag)
    if bool(res.get("wire_hiddens_skipped", False)):
        import torch
        cls = outputs_cls
        if cls is None:
            from rtp_llm.ops.compute_ops import PyModelOutputs as cls
        return cls(torch.empty((0, 0), dtype=torch.bfloat16))
    from rtp_llm.tpu.engine.proxy.parallel import decode_wire_bfloat16
    return _pack_outputs(decode_wire_bfloat16(res["hiddens"], "hiddens", TensorPayload), res, "multi_hiddens", outputs_cls)


def _default_worker_init_fragment() -> Dict[str, Any]:
    from rtp_llm.tpu.engine.config.tpu_config import get_active_tpu_config
    frag = dict(get_active_tpu_config().to_worker_init_fragment())
    if not frag.get("jit_cache_dir") and frag.get("jit_cache") is not False and (env_dir := (os.environ.get("JAX_COMPILATION_CACHE_DIR") or "").strip()):
        frag["jit_cache_dir"] = os.path.expanduser(env_dir)
    frag.setdefault("async_max_in_flight", 2)
    return frag


def _resolve_role(model: Any) -> Any:
    if (fn := globals().get("resolve_engine_role")) is not None:
        return fn(None, model, None)
    from rtp_llm.tpu.engine.proxy.kv_sync import resolve_engine_role
    return resolve_engine_role(None, model, None)


def _install_pd_seam(model: Any) -> Any:
    if (fn := globals().get("install_engine_pd_seam")) is not None:
        return fn(model)
    from rtp_llm.tpu.engine.proxy.kv_sync import install_engine_pd_seam
    return install_engine_pd_seam(model)


def read_hf_config_json(ckpt_path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path := os.path.join(ckpt_path, "config.json")):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def check_hf_signature(config_json: Dict[str, Any], *, model_type: str, arch: str, err_cls: type, require_text_config: bool = False) -> Dict[str, Any]:
    if config_json.get("model_type") != model_type:
        raise err_cls(f"model_type must be {model_type!r}, got {config_json.get('model_type')!r}")
    if arch not in (archs := config_json.get("architectures") or []):
        raise err_cls(f"architectures must include {arch!r}, got {archs}")
    if not require_text_config:
        return config_json
    if type(text := config_json.get("text_config")) is not dict:
        raise err_cls(f"text_config must be dict, got {type(text).__name__}")
    return text


def ckpt_has_vision_weights(ckpt_path: Optional[str]) -> bool:
    if not ckpt_path or not os.path.isdir(ckpt_path) or os.path.isfile(os.path.join(ckpt_path, "tpu_engine_minimal.json")):
        return False
    if os.path.isfile(idx_path := os.path.join(ckpt_path, "model.safetensors.index.json")):
        try:
            with open(idx_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            wmap = data.get("weight_map") if type(data) is dict else None
            return type(wmap) is dict and any(is_vision_weight_key(k) for k in wmap)
        except Exception:
            return False
    if not os.path.isfile(single := os.path.join(ckpt_path, "model.safetensors")):
        return False
    try:
        with open(single, "rb") as fh:
            if len(raw := fh.read(8)) != 8 or not (0 < (hlen := struct.unpack("<Q", raw)[0]) <= 64 * 1024 * 1024):
                return False
            hdr = json.loads(fh.read(hlen).decode("utf-8"))
        return type(hdr) is dict and any(k != "__metadata__" and is_vision_weight_key(k) for k in hdr)
    except Exception:
        return False


def apply_vit_separation_mm_flag(cls_name: str, model_config: Any) -> None:
    if (mm_cfg := model_config.mm_model_config) is None:
        return
    arch_mm, vit_sep, ckpt = bool(model_config._tpu_arch_is_multimodal), model_config.vit_separation, model_config.ckpt_path or ""
    sep_int = vit_sep if type(vit_sep) is int else None
    sep_name = "" if (vit_sep is None or type(vit_sep) is int) else (vit_sep.rsplit(".", 1)[-1] if type(vit_sep) is str else (vit_sep.name or ""))
    if sep_name == "VIT_SEPARATION_REMOTE" or sep_int == 2:
        mm_cfg.is_multimodal = arch_mm
    elif sep_name == "VIT_SEPARATION_ROLE" or sep_int == 1:
        has_vis = ckpt_has_vision_weights(ckpt)
        if arch_mm and not has_vis:
            raise RuntimeError(f"{cls_name} started with VIT_SEPARATION_ROLE but ckpt_path={ckpt!r} has no vision weights")
        mm_cfg.is_multimodal = bool(arch_mm and has_vis)
    else:
        mm_cfg.is_multimodal = bool(arch_mm and ckpt_has_vision_weights(ckpt))


def extract_seed_hidden_shape(inputs: Dict[str, Any]) -> Optional[List[int]]:
    if (seed := inputs.get(MTP_INPUT_SEED_HIDDENS)) is None or type(seed) in (bytes, bytearray, dict, str, int, float, bool):
        return None
    shape = (seed[2] if len(seed) == 3 else None) if type(seed) in (tuple, list) else seed.shape
    return None if shape is None else list(shape)


def is_glm5_layout(config_json: Optional[Dict[str, Any]]) -> bool:
    if type(config_json) is not dict:
        return False
    vals = (config_json.get("head_dim"), config_json.get("qk_rope_head_dim"), config_json.get("qk_nope_head_dim"))
    return all(type(v) is int for v in vals) and vals[0] == vals[1] and vals[0] != vals[2]


class TpuEngineFaceBase:
    """Engine-side TPU model mixin placed before the host ``BaseModel``."""
    model_config = parallelism_config = hw_kernel_config = kv_cache_config = fmha_config = weight = sp_config = py_model = _last_runner_state = _kv_cache_tag = None
    max_generate_batch_size, _is_draft_face = 0, False

    def _get_device_str(self) -> str:
        return "cpu"

    def _after_weights_load(self) -> None:
        return None

    def _pre_handshake_checks(self) -> None:
        return None

    def _on_worker_handshake_skipped(self) -> None:
        self._last_runner_state = None

    def _on_worker_state_fetched(self, runner_state: Dict[str, Any]) -> None:
        self._last_runner_state = runner_state

    def _check_worker_runner_state(self, runner_state: Dict[str, Any]) -> None:
        raise NotImplementedError

    def _speculative_aux_active(self) -> bool:
        return is_speculative_aux_active(self)

    @classmethod
    def _init_multimodal_config(cls, config: Any, ckpt_path: str) -> Any:
        arch_mm = bool(config.mm_model_config.is_multimodal)
        config._tpu_arch_is_multimodal, config.mm_model_config.is_multimodal = arch_mm, bool(arch_mm and ckpt_has_vision_weights(ckpt_path))
        return config

    def load(self, skip_python_model: bool = False):
        self.custom_module, self.model_weights_loader = self._init_custom_module(), self.create_model_loader()
        self.py_eplb = self.model_weights_loader._py_eplb
        self._load(self._get_device_str())
        self.weight_manager = None
        self._after_weights_load()
        self._ensure_worker_ready()
        self._validate_worker_geometry()
        self.pd_seam = None
        if not skip_python_model:
            self._create_python_model()
            self.pd_seam = _install_pd_seam(self)

    def _ensure_worker_ready(self) -> None:
        if not _spawn_enabled():
            return
        fragment = dict(_default_worker_init_fragment())
        from rtp_llm.tpu.engine.config.engine_config import project_host_config_to_fragment
        project_host_config_to_fragment(fragment, parallelism_config=self.parallelism_config, hw_kernel_config=self.hw_kernel_config)
        raw_gen = self.model_config.gen_num_per_cycle if self.model_config is not None else 0
        try:
            gen_num_per_cycle = int(raw_gen or 0)
        except (TypeError, ValueError):
            gen_num_per_cycle = 0
        if gen_num_per_cycle > 1:
            fragment.setdefault("gen_num_per_cycle", gen_num_per_cycle)
        if int(self.parallelism_config.local_rank or 0) != 0:
            _wait_worker_ready()
            return
        kv_cfg, runner_kw = self.kv_cache_config, {}
        if kv_cfg.reuse_cache:
            fragment.setdefault("reuse_cache", True)
        if (model_type := str(self.model_config.model_type or "").strip()):
            from rtp_llm.tpu.engine.runtime.spawn import resolve_runner_for_model_type
            if (resolved := resolve_runner_for_model_type(model_type, pp_size=int(fragment.get("pp_size", 1) or 1), extra_init_config=fragment)) is not None:
                runner_kw["runner"] = resolved
        h = _ensure_worker(str(self.model_config.ckpt_path or ""), page_size=int(kv_cfg.seq_size_per_block) if kv_cfg.seq_size_per_block else None, num_blocks=int(kv_cfg.test_block_num) if kv_cfg.test_block_num else None, extra_init_config=fragment or None, **runner_kw)
        logger.info("TPU worker ensured at %s:%d (spawned=%s, pid=%s)", h.host, h.port, h.spawned, h.pid)

    def _validate_worker_geometry(self) -> None:
        if (addr := self._resolved_worker_addr()) is None:
            logger.warning("worker address unpublished; skipping worker geometry handshake")
            self._on_worker_handshake_skipped()
            return
        host, port = addr
        self._pre_handshake_checks()
        self._check_env_page_size_override()
        client = WorkerClient(host, int(port))
        try:
            info = client.state()
        finally:
            try:
                client.close()
            except Exception:
                pass
        if not (st := info.get("state") or {}):
            raise RuntimeError(f"TPU worker {host}:{port} runner not initialized (empty state)")
        self._on_worker_state_fetched(st)
        self._check_worker_runner_state(st)

    def _check_runner_name(self, runner_state: Dict[str, Any], expected: str) -> Optional[str]:
        if (name := runner_state.get("runner")) is not None and name != expected:
            raise RuntimeError(f"worker runner={name!r} (expected {expected!r})")
        return name

    def _check_kv_page(self, worker_page: Any, *, expected_page: Optional[int] = None, label: str = "page_size", always_check_kernel: bool = False) -> None:
        ep, kp = self.kv_cache_config.seq_size_per_block, (self.kv_cache_config.kernel_seq_size_per_block or self.kv_cache_config.seq_size_per_block)
        if expected_page is not None:
            if worker_page is not None and int(worker_page) != expected_page:
                raise RuntimeError(f"KV page mismatch: worker {label}={worker_page} != {expected_page}")
            if ep != expected_page or kp != ep:
                raise RuntimeError(f"KV page mismatch: engine seq_size_per_block={ep}, kernel_seq_size_per_block={kp} (expected {expected_page})")
            return
        if worker_page is not None and (int(worker_page) != ep or kp != ep):
            raise RuntimeError(f"KV page mismatch: worker {label}={worker_page}, engine seq_size_per_block={ep}, kernel_seq_size_per_block={kp}")
        if always_check_kernel and kp != ep:
            raise RuntimeError(f"KV page mismatch: kernel_seq_size_per_block={kp} != seq_size_per_block={ep}")

    def _check_kv_capacity(self, worker_blocks: Any, *, tag: str = "") -> None:
        if worker_blocks is not None and (eb := self.kv_cache_config.test_block_num or 0) and (eb - 1) >= int(worker_blocks):
            raise RuntimeError(f"KV pool capacity insufficient{f' ({tag})' if tag else ''}: engine test_block_num={eb} (allocatable {eb - 1}) >= worker num_blocks={worker_blocks}")

    @staticmethod
    def _check_int_pairs(section: str, mapping: Dict[str, Any], pairs: Sequence[Tuple[str, Any]]) -> None:
        for key, eval_ in pairs:
            if (wval := mapping.get(key)) is not None and eval_ is not None and int(wval) != int(eval_):
                raise RuntimeError(f"{section} mismatch ({key}): worker={wval} vs engine={eval_}")

    @staticmethod
    def _check_required_keys(mapping: Dict[str, Any], required: Sequence[str], *, label: str, optional: Sequence[str] = ()) -> None:
        if not mapping:
            raise RuntimeError(f"worker state missing {label} (expected {tuple(required)!r})")
        extra, missing = sorted(set(mapping) - set(required) - set(optional)), sorted(set(required) - set(mapping))
        if extra or missing:
            raise RuntimeError(f"worker {label} mismatch: got {sorted(mapping)}, expected {list(required)} (extra={extra}, missing={missing})")

    def _check_layers_and_hidden(self, summary: Dict[str, Any], *, check_hidden: bool = True) -> None:
        self._check_int_pairs("geometry", summary, [("num_hidden_layers", self.model_config.num_layers)] + ([("hidden_size", self.model_config.hidden_size)] if check_hidden else []))

    def _check_mla(self, mla: Dict[str, Any], *, with_heads: bool = False, with_q: bool = True, check_qk_sum: bool = False) -> None:
        a = self.model_config.attn_config
        self._check_int_pairs("MLA geometry", mla, ([("num_attention_heads", a.head_num)] if with_heads else []) + ([("q_lora_rank", a.q_lora_rank)] if with_q else []) + [("kv_lora_rank", a.kv_lora_rank), ("qk_nope_head_dim", a.nope_head_dim), ("qk_rope_head_dim", a.rope_head_dim), ("v_head_dim", a.v_head_dim)])
        if check_qk_sum and (wqk := mla.get("qk_head_dim")) is not None and a.nope_head_dim is not None and a.rope_head_dim is not None and int(wqk) != int(a.nope_head_dim) + int(a.rope_head_dim):
            raise RuntimeError(f"MLA qk_head_dim mismatch: worker={wqk} vs engine={int(a.nope_head_dim) + int(a.rope_head_dim)}")

    def _check_tp_equal(self, worker_tp: Any) -> None:
        if int(worker_tp) != (etp := int(self.parallelism_config.tp_size or 1)):
            raise RuntimeError(f"TP mismatch: worker tp_size={worker_tp} vs engine tp_size={etp}")

    def _check_env_page_size_override(self) -> None:
        raw = os.environ.get("TPU_PAGE_SIZE")
        if raw is None or not str(raw).strip() or self.kv_cache_config is None or not self.kv_cache_config.seq_size_per_block:
            return
        try:
            env_page = int(str(raw).strip())
        except ValueError as exc:
            raise RuntimeError(f"TPU_PAGE_SIZE={raw!r} is not an integer") from exc
        if env_page != int(self.kv_cache_config.seq_size_per_block):
            raise RuntimeError(f"KV page mismatch: TPU_PAGE_SIZE={env_page} != engine seq_size_per_block={self.kv_cache_config.seq_size_per_block}")

    def _resolved_worker_addr(self) -> Optional[Tuple[str, int]]:
        if (addr := _resolved_worker_addr()) is not None:
            return addr
        host, port = _cfg_str(None, "worker_host"), _cfg_int(None, "worker_port", 0)
        return (host, int(port)) if (host and port) else None

    def _spec_descs(self) -> Any:
        return None if self.model_config is None else self.model_config.kv_cache_spec_descs

    def _local_tier_kv_cache_enabled(self) -> bool:
        kv_cfg = self.kv_cache_config
        return kv_cfg is not None and (bool(kv_cfg.enable_memory_cache) or bool(kv_cfg.enable_disk_cache))

    def _native_pd_extra_kwargs(self, *, tag_map: Optional[Dict[str, str]] = None, layout: Optional[str] = None, expected_block_bytes: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        role = _resolve_role(self)
        if role not in ("PREFILL", "DECODE") and not (role == "PDFUSION" and self._local_tier_kv_cache_enabled()):
            return {}
        if not (etags := list(dict.fromkeys(str(d.tag or "").strip() for lyr in (self._spec_descs() or []) for d in (lyr or []) if str(d.tag or "").strip()))):
            return {}
        out: Dict[str, Any] = {"native_pd_tags": tuple(etags)}
        if tag_map:
            out["native_pd_tag_map"] = dict(tag_map)
        if layout is not None:
            out["native_pd_layout"] = layout
        if expected_block_bytes:
            out["native_pd_expected_block_bytes"] = dict(expected_block_bytes)
        return out

    def _proxy_extra_kwargs(self) -> Dict[str, Any]:
        return {"kv_cache_tag": self._kv_cache_tag} if self._kv_cache_tag is not None else {}

    def _proxy_class(self):
        if (cls := globals().get("TpuProxyModel")) is not None:
            return cls
        from rtp_llm.tpu.engine.proxy.tpu_proxy_model import TpuProxyModel
        return TpuProxyModel

    def _create_python_model(self):
        self.py_model = self._proxy_class()(self.model_config, self.parallelism_config, self.weight, max_generate_batch_size=self.max_generate_batch_size, fmha_config=self.fmha_config, py_hw_kernel_config=self.hw_kernel_config, worker_addr=self._resolved_worker_addr(), **self._proxy_extra_kwargs())


class TpuMtpDraftModelBase:
    """Template mixin for MTP/DSpARK draft models creating a draft proxy."""
    _mtp_spec_error_cls, _is_draft_face, _expected_target_model_cls, _draft_model_label, _draft_model_type, _draft_spec_kind, _draft_worker_flag, _draft_kv_cache_tag = RuntimeError, True, (), "", "", "mtp", None, None
    model_config = parallelism_config = weight = fmha_config = hw_kernel_config = None
    max_generate_batch_size: int = 0

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        lbl = cls._draft_model_label or cls.__name__
        if cls._expected_target_model_cls and type(target_model) not in cls._expected_target_model_cls:
            raise TypeError(f"{lbl} requires target owner {tuple(c.__name__ for c in cls._expected_target_model_cls)}")
        for attr, tv, dv in (("vocab_size", target_model.model_config.vocab_size, draft_model_config.vocab_size), ("hidden_size", target_model.model_config.hidden_size, draft_model_config.hidden_size)):
            if tv != dv:
                raise ValueError(f"{lbl} {attr} mismatch: target={tv!r} draft={dv!r}")
        return (_LM_HEAD_ALIAS,)

    def _resolve_mtp_spec(self):
        if not self._draft_model_type:
            raise NotImplementedError
        return (resolve_dspark_spec_from_model_config if self._draft_spec_kind == "dspark" else resolve_mtp_spec_from_model_config)(self.model_config, draft_model_type=self._draft_model_type, error_cls=self._mtp_spec_error_cls)

    @property
    def _draft_proxy_cls(self):
        raise NotImplementedError

    def _draft_proxy_extra_kwargs(self, spec) -> Dict[str, Any]:
        del spec
        return {"kv_cache_tag": self._draft_kv_cache_tag} if self._draft_kv_cache_tag is not None else {}

    def _check_draft_worker_state(self) -> None:
        if self._draft_worker_flag is not None:
            self._require_draft_worker_flag(self._draft_worker_flag[0], strict=self._draft_worker_flag[1], label=self._draft_worker_flag[2])

    def _require_draft_worker_flag(self, flag_key: str, *, strict: bool, label: str, layers_key: Optional[str] = None, page_key: Optional[str] = None, runner_name: Optional[str] = None) -> None:
        if (st := self._last_runner_state) is None:
            return
        if runner_name is not None:
            self._check_runner_name(st, runner_name)
        val = st.get(flag_key)
        if (val is not True) if strict else (val is False):
            raise self._mtp_spec_error_cls(f"worker {flag_key}={val!r} for {label}")
        if layers_key is not None and (wl := st.get(layers_key)) is not None and int(wl) != int(self.model_config.num_layers):
            raise self._mtp_spec_error_cls(f"draft depth mismatch: worker {layers_key}={wl} vs engine={int(self.model_config.num_layers)}")
        if page_key is not None and self.kv_cache_config is not None and (ep := self.kv_cache_config.seq_size_per_block) and (wp := st.get(page_key)) is not None and int(wp) != int(ep):
            raise self._mtp_spec_error_cls(f"draft page_size mismatch: worker={wp} vs engine={ep}")

    def _create_python_model(self):
        spec = self._resolve_mtp_spec()
        if _resolve_role(self) in ("PREFILL", "DECODE"):
            from rtp_llm.tpu.engine.config.engine_config import cfg_bool
            if not cfg_bool(None, "pd_spec_draft", default=False):
                raise self._mtp_spec_error_cls("TPU MTP draft conflicts with PD role engine (role_type=PREFILL/DECODE)")
        self._check_draft_worker_state()
        addr, self.mtp_spec = self._resolved_worker_addr(), spec
        self.py_model = self._draft_proxy_cls(self.model_config, self.parallelism_config, self.weight, max_generate_batch_size=self.max_generate_batch_size, fmha_config=self.fmha_config, py_hw_kernel_config=self.hw_kernel_config, worker_addr=addr, gen_num_per_circle=spec.gen_num_per_circle, **self._draft_proxy_extra_kwargs(spec))
        logger.info("%s draft proxy ready: p=%d ckpt=%s worker=%s reserve_step=%d", type(self).__name__, spec.gen_num_per_circle, spec.checkpoint_path, addr, spec.reserve_step)


__all__ = [
    "is_vision_weight_key", "TpuMinimalEngineWeightError", "TpuSpecConfigError", "TpuMtpSpec", "TpuDsparkSpec", "sp_type_name", "parse_int_value", "parse_str_value", "resolve_mtp_spec_from_model_config", "resolve_dspark_spec_from_model_config", "read_text_config", "read_dict_int", "read_mtp_layers", "is_sp_config_active", "is_speculative_aux_active",
    "TPU_GLM5_MOE_MODE_KEY", "TPU_GLM5_MOE_MESH_SIZE_KEY", "TPU_GLM5_MOE_DTYPE_KEY", "TPU_GLM5_MOE_CHIP_BYTES_KEY", "GLM5_MOE_INIT_KEYS", "GLM5_MOE_MODES", "GLM5_MOE_DTYPES", "TpuGlm5MoeConfigError", "TpuGlm5MoeRequest", "resolve_tpu_glm5_moe_request", "glm5_moe_init_config_from_cfg", "cross_check_tpu_glm5_moe_state",
    "decode_target_outputs", "draft_forward_via_commit", "read_hf_config_json", "check_hf_signature", "ckpt_has_vision_weights", "apply_vit_separation_mm_flag", "extract_seed_hidden_shape", "is_glm5_layout", "TpuEngineFaceBase", "TpuMtpDraftModelBase",
]
