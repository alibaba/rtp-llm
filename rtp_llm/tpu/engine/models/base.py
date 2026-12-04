# -*- coding: utf-8 -*-
"""Shared TPU engine model-face base, spec/MoE config helpers, and MTP forward plumbing (stdlib + protocol)."""
from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import os
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...protocol import MTP_INPUT_SEED_HIDDENS, WorkerClient
from .draft_outputs import decode_target_outputs, draft_forward_via_commit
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
GLM5_MOE_MODES, GLM5_MOE_DTYPES = ("mesh",), ("bf16", "f32", "fp8")


def _mv(m: Any, key: str, default: Any = None) -> Any:
    return m[key] if (m is not None and key in m) else default


def _check_quant_fp8(cfg: Dict[str, Any], err_cls: type, *, block: Tuple[int, int], fmt: Optional[str] = None, expert_dtype: Optional[str] = None) -> None:
    if type(q := _mv(cfg, "quantization_config")) is not dict:
        raise err_cls(f"quantization_config must be dict, got {type(q).__name__}")
    blk = _mv(q, "weight_block_size")
    ok_blk = type(blk) is list and len(blk) == 2 and all(type(b) is int for b in blk) and tuple(blk) == block
    if _mv(q, "quant_method") != "fp8" or _mv(q, "scale_fmt") != "ue8m0" or not ok_blk or (fmt and _mv(q, "fmt") != fmt) or (expert_dtype and _mv(q, "expert_dtype") != expert_dtype):
        raise err_cls(f"quant contract mismatch: {q!r}")


def _check_pool_kv(model: Any, pools: Dict[str, Any], tag: str, *, always_check_kernel: bool = False) -> Dict[str, Any]:
    kv = _mv(pools, tag) or {}
    model._check_kv_page(_mv(kv, "page_tokens"), label=f"{tag}.page_tokens", always_check_kernel=always_check_kernel)
    model._check_kv_capacity(_mv(kv, "num_blocks"), tag=tag)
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
    face = _mv(st, "forward_face")
    if (required or face is not None) and face not in allowed:
        raise RuntimeError(f"worker forward_face={face!r} (expected one of {allowed!r})")
    return face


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
    if type(text := _mv(config_json, "text_config")) is not dict:
        raise error_cls("config.json missing nested text_config")
    return text


def read_dict_int(raw: Dict[str, Any], name: str, error_cls: type = TpuSpecConfigError) -> int:
    if type(val := _mv(raw, name)) is not int:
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
    raw = env[key] if key in env else ""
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
    _s = lambda k: ("" if (v := (source[k] if k in source else "")) is None else str(v).strip()) or None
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
    if (wm := _mv(runner_state, "moe_mode")) != request.mode:
        raise RuntimeError(f"worker moe_mode={wm!r} != 引擎请求 {request.mode!r}（init config 透传缺失）")
    if type(mesh := _mv(runner_state, "moe_mesh")) is not dict:
        raise RuntimeError("worker mesh 面缺 moe_mesh 摘要")
    for key, exp, cast in (("num_devices", request.mesh_size, int), ("dtype", request.moe_dtype, str), ("chip_bytes", request.chip_bytes, int)):
        if exp is None:
            continue
        got = _mv(mesh, key)
        try:
            gval = cast(got)
        except (TypeError, ValueError):
            raise RuntimeError(f"worker moe_mesh.{key}={got!r} 不可解析（期望 {exp!r}）") from None
        if gval != exp:
            raise RuntimeError(f"worker moe_mesh.{key}={gval!r} != 引擎请求 {exp!r}")


def _default_worker_init_fragment() -> Dict[str, Any]:
    from rtp_llm.tpu.engine.config.engine_config import resolve_sync_debug
    from rtp_llm.tpu.engine.config.tpu_config import get_active_tpu_config
    frag = dict(get_active_tpu_config().to_worker_init_fragment())
    if not _mv(frag, "jit_cache_dir") and _mv(frag, "jit_cache") is not False and (env_dir := (_mv(os.environ, "JAX_COMPILATION_CACHE_DIR", "") or "").strip()):
        frag["jit_cache_dir"] = os.path.expanduser(env_dir)
    if resolve_sync_debug(frag):
        frag["sync_debug"] = True
        frag["async_max_in_flight"] = 1
        frag["async_token_subst"] = False
    else:
        frag.setdefault("async_max_in_flight", 2)
    return frag


def _resolve_role(model: Any) -> Any:
    if (fn := _mv(globals(), "resolve_engine_role")) is not None:
        return fn(None, model, None)
    from rtp_llm.tpu.engine.proxy.kv_sync import resolve_engine_role
    return resolve_engine_role(None, model, None)


def _install_pd_seam(model: Any) -> Any:
    if (fn := _mv(globals(), "install_engine_pd_seam")) is not None:
        return fn(model)
    from rtp_llm.tpu.engine.proxy.kv_sync import install_engine_pd_seam
    return install_engine_pd_seam(model)


def read_hf_config_json(ckpt_path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path := os.path.join(ckpt_path, "config.json")):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def check_hf_signature(config_json: Dict[str, Any], *, model_type: str, arch: str, err_cls: type, require_text_config: bool = False) -> Dict[str, Any]:
    if _mv(config_json, "model_type") != model_type:
        raise err_cls(f"model_type must be {model_type!r}, got {_mv(config_json, 'model_type')!r}")
    if arch not in (archs := _mv(config_json, "architectures") or []):
        raise err_cls(f"architectures must include {arch!r}, got {archs}")
    if not require_text_config:
        return config_json
    if type(text := _mv(config_json, "text_config")) is not dict:
        raise err_cls(f"text_config must be dict, got {type(text).__name__}")
    return text


def ckpt_has_vision_weights(ckpt_path: Optional[str]) -> bool:
    if not ckpt_path or not os.path.isdir(ckpt_path) or os.path.isfile(os.path.join(ckpt_path, "tpu_engine_minimal.json")):
        return False
    if os.path.isfile(idx_path := os.path.join(ckpt_path, "model.safetensors.index.json")):
        try:
            with open(idx_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            wmap = _mv(data, "weight_map") if type(data) is dict else None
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
    if (seed := _mv(inputs, MTP_INPUT_SEED_HIDDENS)) is None or type(seed) in (bytes, bytearray, dict, str, int, float, bool):
        return None
    shape = (seed[2] if len(seed) == 3 else None) if type(seed) in (tuple, list) else seed.shape
    return None if shape is None else list(shape)


def is_glm5_layout(config_json: Optional[Dict[str, Any]]) -> bool:
    if type(config_json) is not dict:
        return False
    vals = (_mv(config_json, "head_dim"), _mv(config_json, "qk_rope_head_dim"), _mv(config_json, "qk_nope_head_dim"))
    return all(type(v) is int for v in vals) and vals[0] == vals[1] and vals[0] != vals[2]


def _ckpt_num_hidden_layers(ckpt_path: str) -> int:
    if not ckpt_path or not os.path.isdir(ckpt_path):
        return 0
    if type(cfg := read_hf_config_json(ckpt_path)) is dict:
        src = _mv(cfg, "text_config") if type(_mv(cfg, "text_config")) is dict else cfg
        if type(val := _mv(src, "num_hidden_layers")) is int and val > 0:
            return val
    if os.path.isfile(mpath := os.path.join(ckpt_path, "tpu_engine_minimal.json")):
        try:
            with open(mpath, "r", encoding="utf-8") as fh:
                mf = json.load(fh)
            if type(mf) is dict and type(val := (_mv(mf, "num_hidden_layers") if _mv(mf, "num_hidden_layers") is not None else _mv(mf, "num_layers"))) is int and val > 0:
                return val
        except Exception:
            return 0
    return 0


def _read_mem_available_bytes() -> Optional[int]:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:") and len(parts := line.split()) >= 2:
                    return int(parts[1]) * 1024
    except Exception:
        return None
    return None


def _dt_nbytes(dt: Any) -> int:
    name = str(dt).upper()
    if any(tok in name for tok in ("UINT8", "INT8", "FP8", "E4M3", "E5M2")):
        return 1
    if any(tok in name for tok in ("BF16", "FP16", "BFLOAT16", "FLOAT16", "INT16", "UINT16")):
        return 2
    if any(tok in name for tok in ("FP32", "FLOAT32", "INT32", "UINT32")):
        return 4
    return 2


def _estimate_host_kv_bytes(model_config: Any, kv_cfg: Any, par_cfg: Any) -> int:
    if model_config is None or kv_cfg is None:
        return 0
    mem_on = bool(kv_cfg.enable_memory_cache if "enable_memory_cache" in dir(kv_cfg) else False)
    mem_mb = int((kv_cfg.memory_cache_size_mb if "memory_cache_size_mb" in dir(kv_cfg) else 0) or 0) if mem_on else 0
    total = max(0, mem_mb) * 1024 * 1024
    tb = int((kv_cfg.test_block_num if "test_block_num" in dir(kv_cfg) else 0) or 0)
    descs = model_config.kv_cache_spec_descs if "kv_cache_spec_descs" in dir(model_config) else None
    if tb <= 0 or not descs:
        return total
    tpb = int((kv_cfg.seq_size_per_block if "seq_size_per_block" in dir(kv_cfg) else 0) or 128)
    ktpb = int((kv_cfg.kernel_seq_size_per_block if "kernel_seq_size_per_block" in dir(kv_cfg) else 0) or tpb or 128)
    lin_blocks = int((kv_cfg.linear_pool_blocks if "linear_pool_blocks" in dir(kv_cfg) else 0) or 0)
    swa_blocks = int((kv_cfg.swa_pool_blocks if "swa_pool_blocks" in dir(kv_cfg) else 0) or 0)
    attn = model_config.attn_config if "attn_config" in dir(model_config) else None
    lcfg = model_config.linear_attention_config if "linear_attention_config" in dir(model_config) else None
    tp_size = max(1, int((par_cfg.tp_size if par_cfg is not None and "tp_size" in dir(par_cfg) else 1) or 1))
    group_bytes: Dict[str, int] = {}
    group_blocks: Dict[str, int] = {}
    for layer_descs in descs:
        for desc in (layer_descs or ()):
            tag = str((desc.tag if "tag" in dir(desc) else "") or "default").strip() or "default"
            ct = str(desc.cache_type if "cache_type" in dir(desc) else "").upper()
            if "OPAQUE" in ct:
                elems = int((desc.entry_elems if "entry_elems" in dir(desc) else 0) or 0)
                dt_raw = desc.entry_dtype if "entry_dtype" in dir(desc) else (desc.dtype if "dtype" in dir(desc) else (desc.data_type if "data_type" in dir(desc) else ""))
                dt_b = _dt_nbytes(dt_raw)
                mode = str(desc.entry_count_mode if "entry_count_mode" in dir(desc) else "").upper()
                cr = max(1, int((desc.compression_ratio if "compression_ratio" in dir(desc) else 1) or 1))
                if "KERNEL_BLOCK_COMPRESSED" in mode:
                    entries = max(1, ktpb // cr)
                elif "EXPLICIT" in mode:
                    entries = max(1, int((desc.explicit_entry_count if "explicit_entry_count" in dir(desc) else 1) or 1))
                elif "STATE_RING" in mode:
                    entries = max(1, tpb // cr)
                else:
                    entries = max(1, tpb)
                dbytes = elems * entries * dt_b
            elif "MLA" in ct:
                kv_lora = int((attn.kv_lora_rank if attn is not None and "kv_lora_rank" in dir(attn) else 512) or 512)
                rope_dim = int((attn.rope_head_dim if attn is not None and "rope_head_dim" in dir(attn) else 64) or 64)
                dbytes = tpb * (kv_lora + rope_dim) * 2
            elif "LINEAR" in ct:
                if lcfg is None:
                    dbytes = 0
                else:
                    nv = int((lcfg.linear_num_value_heads if "linear_num_value_heads" in dir(lcfg) else 0) or 0)
                    kd = int((lcfg.linear_key_head_dim if "linear_key_head_dim" in dir(lcfg) else 0) or 0)
                    vd = int((lcfg.linear_value_head_dim if "linear_value_head_dim" in dir(lcfg) else 0) or 0)
                    nk = int((lcfg.linear_num_key_heads if "linear_num_key_heads" in dir(lcfg) else 0) or 0)
                    ck = int((lcfg.linear_conv_kernel_dim if "linear_conv_kernel_dim" in dir(lcfg) else 0) or 0)
                    conv_dim = max(0, nk * kd * 2 + nv * vd)
                    dbytes = (nv * kd * vd * 4) + (max(0, ck - 1) * conv_dim * 2)
            else:
                kvh = int((attn.kv_head_num if attn is not None and "kv_head_num" in dir(attn) else 0) or 0)
                local_kvh = max(1, kvh // tp_size) if kvh > 0 else 1
                hd = int((attn.size_per_head if attn is not None and "size_per_head" in dir(attn) else 128) or 128)
                dbytes = 2 * tpb * local_kvh * hd * 2
            group_bytes[tag] = (group_bytes[tag] if tag in group_bytes else 0) + max(0, dbytes)
            if tag not in group_blocks:
                if "LINEAR" in ct and lin_blocks > 0:
                    group_blocks[tag] = lin_blocks
                elif "SWA" in ct and swa_blocks > 0:
                    group_blocks[tag] = swa_blocks
                else:
                    group_blocks[tag] = tb
    return total + sum(group_bytes[t] * group_blocks[t] for t in group_bytes)


def _is_explicit_false(val: Any) -> bool:
    if val is False or val == 0:
        return True
    return type(val) is str and val.strip().lower() in ("0", "false", "no", "off")


def _pos_int_buckets(raw: Any) -> Tuple[int, ...]:
    return tuple(sorted({int(x) for x in raw if type(x) is not bool and int(x) > 0})) if type(raw) in (list, tuple, set, frozenset) else ()


def _resolve_max_prefill_tokens(default_buckets: Optional[Tuple[int, ...]] = None, hw_kernel_config: Any = None, worker_init_fragment: Optional[Mapping[str, Any]] = None, fallback_cap: Optional[int] = None) -> Optional[int]:
    frag = worker_init_fragment or {}
    buckets = _pos_int_buckets(_mv(frag, "prefill_token_buckets"))
    if not buckets and hw_kernel_config is not None and "generation_prefill_capture_token_buckets" in dir(hw_kernel_config):
        buckets = _pos_int_buckets(hw_kernel_config.generation_prefill_capture_token_buckets)
    cap = max(buckets) if buckets else (int(fallback_cap) if fallback_cap is not None else (max(b) if (b := _pos_int_buckets(default_buckets)) else None))
    if cap is not None and (raw_b := _mv(frag, "max_num_batched_tokens")) is not None and type(raw_b) is not bool:
        try:
            if (mb := int(raw_b)) > 0:
                cap = min(cap, mb)
        except (TypeError, ValueError):
            pass
    return cap


def _align_tpu_scheduler_chunk_size(model_cls: Any, engine_config: Any, model_config: Any) -> None:
    hw_cfg = engine_config.hw_kernel_config if (engine_config is not None and "hw_kernel_config" in dir(engine_config)) else None
    par_cfg = engine_config.parallelism_config if (engine_config is not None and "parallelism_config" in dir(engine_config)) else None
    kv_cfg = engine_config.kv_cache_config if (engine_config is not None and "kv_cache_config" in dir(engine_config)) else None
    def_buckets = model_cls._effective_default_prefill_buckets(par_cfg, model_config, kv_cfg)
    if (max_prefill := _resolve_max_prefill_tokens(def_buckets, hw_cfg, _default_worker_init_fragment())) is None:
        return
    if model_config is not None:
        model_config._tpu_max_prefill_tokens = max_prefill
    pd_cfg = engine_config.pd_sep_config if (engine_config is not None and "pd_sep_config" in dir(engine_config)) else None
    raw_role = pd_cfg.role_type if (pd_cfg is not None and "role_type" in dir(pd_cfg)) else None
    role_src = _mv(os.environ, "ROLE_TYPE", "PDFUSION") if raw_role is None else (raw_role.name if "name" in dir(raw_role) else raw_role)
    if model_cls._is_draft_face or (str(role_src).strip().upper().rsplit(".", 1)[-1] or "PDFUSION") not in ("PREFILL", "PDFUSION"):
        return
    rt = engine_config.runtime_config if (engine_config is not None and "runtime_config" in dir(engine_config)) else None
    fifo = rt.fifo_scheduler_config if (rt is not None and "fifo_scheduler_config" in dir(rt)) else None
    if fifo is None:
        return
    attn = model_config.attn_config if (model_config is not None and "attn_config" in dir(model_config)) else None
    block_sz = int((attn.tokens_per_block if (attn is not None and "tokens_per_block" in dir(attn)) else 0) or 0) or int((kv_cfg.seq_size_per_block if (kv_cfg is not None and "seq_size_per_block" in dir(kv_cfg)) else 0) or 0)
    if (aligned_cap := (max_prefill // block_sz) * block_sz if block_sz > 0 else max_prefill) <= 0:
        raise ValueError(f"TPU preflight: max(prefill_token_buckets)={max_prefill} < block_size={block_sz}")
    cur = int((fifo.prefill_chunk_size if "prefill_chunk_size" in dir(fifo) else 0) or 0)
    if cur > aligned_cap:
        logger.warning("TPU %s prefill_chunk_size=%d exceeds bucket cap %d; capping to %d", model_cls.__name__, cur, aligned_cap, aligned_cap)
        fifo.prefill_chunk_size = aligned_cap
    elif cur <= 0 and model_cls._auto_enable_chunked_prefill:
        max_seq = int((model_config.max_seq_len if (model_config is not None and "max_seq_len" in dir(model_config)) else 0) or 0)
        use_bds = bool(rt.use_batch_decode_scheduler) if "use_batch_decode_scheduler" in dir(rt) else False
        pdf_mode = str(fifo.pdfusion_scheduler_mode or "") if "pdfusion_scheduler_mode" in dir(fifo) else ""
        cap_layers = bool(model_config.hidden_state_capture_layer_ids) if (model_config is not None and "hidden_state_capture_layer_ids" in dir(model_config)) else False
        mm_cfg = model_config.mm_model_config if (model_config is not None and "mm_model_config" in dir(model_config)) else None
        is_mm = bool(mm_cfg.is_multimodal) if (mm_cfg is not None and "is_multimodal" in dir(mm_cfg)) else False
        if max_seq > max_prefill and not use_bds and pdf_mode != "mixed" and not cap_layers and not is_mm:
            fifo.prefill_chunk_size = aligned_cap
            logger.info("TPU %s auto-enabled chunked prefill: prefill_chunk_size=%d (max_seq_len=%d > max_bucket=%d)", model_cls.__name__, aligned_cap, max_seq, max_prefill)
    if model_config is not None:
        model_config._tpu_prefill_chunk_size = int(fifo.prefill_chunk_size or 0)


class TpuEngineFaceBase:
    """Engine-side TPU model mixin placed before the host ``BaseModel``."""
    model_config = parallelism_config = hw_kernel_config = kv_cache_config = fmha_config = weight = sp_config = py_model = _last_runner_state = _kv_cache_tag = None
    max_generate_batch_size, _is_draft_face, _supports_pd_prefix_cache, _supports_draft_pd_prefix_cache = 0, False, False, False
    _default_prefill_token_buckets: Optional[Tuple[int, ...]] = None
    _strict_prefill_bucket_limit = _auto_enable_chunked_prefill = False

    @classmethod
    def configure_engine_config(cls, engine_config: Any, model_config: Any) -> None:
        idx = cls.__mro__.index(TpuEngineFaceBase) if TpuEngineFaceBase in cls.__mro__ else -1
        if idx >= 0 and any(c is not object and "configure_engine_config" in dir(c) for c in cls.__mro__[idx + 1 :]):
            super(TpuEngineFaceBase, cls).configure_engine_config(engine_config, model_config)
        _align_tpu_scheduler_chunk_size(cls, engine_config, model_config)

    @classmethod
    def _effective_default_prefill_buckets(cls, parallelism_config: Any = None, model_config: Any = None, kv_cache_config: Any = None) -> Optional[Tuple[int, ...]]:
        del parallelism_config, model_config, kv_cache_config
        return cls._default_prefill_token_buckets

    def _resolved_max_prefill_tokens(self) -> Optional[int]:
        fb = self.model_config._tpu_max_prefill_tokens if (self.hw_kernel_config is None and self.model_config is not None and "_tpu_max_prefill_tokens" in dir(self.model_config)) else None
        return _resolve_max_prefill_tokens(self._effective_default_prefill_buckets(self.parallelism_config, self.model_config, self.kv_cache_config), self.hw_kernel_config, _default_worker_init_fragment(), fallback_cap=fb)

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
        self._preflight_before_worker_spawn()
        self._ensure_worker_ready()
        self._validate_worker_geometry()
        self.pd_seam = None
        if not skip_python_model:
            self._create_python_model()
            self.pd_seam = _install_pd_seam(self)

    def _preflight_before_worker_spawn(self) -> None:
        role = _resolve_role(self)
        if self._is_draft_face:
            self._resolve_mtp_spec()
            if role in ("PREFILL", "DECODE"):
                from rtp_llm.tpu.engine.config.engine_config import cfg_bool
                if not cfg_bool(None, "pd_spec_draft", default=False):
                    raise self._mtp_spec_error_cls("TPU MTP draft conflicts with PD role engine (role_type=PREFILL/DECODE)")
        kv_cfg, par_cfg = self.kv_cache_config, self.parallelism_config
        tp_size = int((par_cfg.tp_size if par_cfg is not None and "tp_size" in dir(par_cfg) else 1) or 1)
        if kv_cfg is not None:
            if "enable_remote_cache" in dir(kv_cfg) and bool(kv_cfg.enable_remote_cache):
                raise ValueError("TPU preflight: enable_remote_cache is not supported")
            if "enable_disk_cache" in dir(kv_cfg) and bool(kv_cfg.enable_disk_cache):
                if "disk_cache_paths" in dir(kv_cfg) and not str(kv_cfg.disk_cache_paths or "").strip():
                    raise ValueError("TPU preflight: enable_disk_cache=True requires non-empty disk_cache_paths")
            if role in ("PREFILL", "DECODE", "PDFUSION"):
                allow_pd = bool(self._supports_draft_pd_prefix_cache if self._is_draft_face else self._supports_pd_prefix_cache)
                checks = [("enable_memory_cache", bool(kv_cfg.enable_memory_cache) if "enable_memory_cache" in dir(kv_cfg) else False), ("enable_disk_cache", bool(kv_cfg.enable_disk_cache) if "enable_disk_cache" in dir(kv_cfg) else False)]
                if role in ("PREFILL", "DECODE") and "reuse_cache" in dir(kv_cfg):
                    checks.insert(0, ("reuse_cache", bool(kv_cfg.reuse_cache)))
                for opt_name, enabled in checks:
                    if enabled:
                        if not allow_pd:
                            raise ValueError(f"TPU preflight: native TPU PD {opt_name} is not implemented for {type(self).__name__}")
                        if tp_size > 1:
                            raise ValueError(f"TPU preflight: native TPU PD {opt_name} is not supported under TP (tp_size={tp_size} > 1)")
            if (need_bytes := _estimate_host_kv_bytes(self.model_config, kv_cfg, par_cfg)) > 0 and (avail := _read_mem_available_bytes()) is not None and need_bytes > avail:
                raise MemoryError(f"TPU preflight: host KV + memory cache requires {need_bytes / (1024 ** 3):.2f} GiB > MemAvailable {avail / (1024 ** 3):.2f} GiB")
        if role == "DECODE" and self.model_config is not None and "model_type" in dir(self.model_config) and str(self.model_config.model_type or "").strip() == "qwen_4_exp_tpu":
            frag = dict(_default_worker_init_fragment())
            if "segment_rs_pool" in frag and _is_explicit_false(frag["segment_rs_pool"]):
                raise ValueError("TPU preflight: qwen_4_exp_tpu DECODE requires segment_rs_pool != False")
        if not self._is_draft_face and role != "DECODE" and self._strict_prefill_bucket_limit:
            if (max_prefill := self._resolved_max_prefill_tokens()) is not None:
                mc = self.model_config
                if mc is not None and "_tpu_prefill_chunk_size" in dir(mc):
                    chunk_sz = int(mc._tpu_prefill_chunk_size or 0)
                else:
                    try:
                        chunk_sz = int(raw_c) if (raw_c := _mv(os.environ, "PREFILL_CHUNK_SIZE", "").strip()) else 0
                    except ValueError:
                        chunk_sz = 0
                if chunk_sz > max_prefill:
                    raise ValueError(f"TPU preflight: prefill_chunk_size={chunk_sz} exceeds max(prefill_token_buckets)={max_prefill}")
                max_seq = int((mc.max_seq_len if mc is not None and "max_seq_len" in dir(mc) else 0) or 0)
                if chunk_sz == 0 and max_seq > max_prefill:
                    raise ValueError(f"TPU preflight: max_seq_len={max_seq} exceeds max(prefill_token_buckets)={max_prefill} without chunked prefill enabled")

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
        if not self._is_draft_face and self.model_config is not None and "num_layers" in dir(self.model_config):
            is_mtp = bool(self.model_config.is_mtp) if "is_mtp" in dir(self.model_config) else False
            nl = int(self.model_config.num_layers or 0)
            hack_nl = int((self.model_config.hack_layer_num if "hack_layer_num" in dir(self.model_config) else 0) or 0)
            ckpt_path = str(self.model_config.ckpt_path or "") if "ckpt_path" in dir(self.model_config) else ""
            ckpt_nl = _ckpt_num_hidden_layers(ckpt_path)
            if nl > 0 and not is_mtp and "hack_layer_num" not in fragment and (hack_nl > 0 or (ckpt_nl > 0 and nl != ckpt_nl)):
                fragment["hack_layer_num"] = nl
        if int(self.parallelism_config.local_rank or 0) != 0:
            _wait_worker_ready()
            return
        kv_cfg, runner_kw = self.kv_cache_config, {}
        if kv_cfg.reuse_cache:
            fragment.setdefault("reuse_cache", True)
        if (model_type := str(self.model_config.model_type or "").strip()):
            from rtp_llm.tpu.engine.runtime.spawn import resolve_runner_for_model_type
            if (resolved := resolve_runner_for_model_type(model_type, pp_size=int(_mv(fragment, "pp_size", 1) or 1), extra_init_config=fragment)) is not None:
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
        if not (st := _mv(info, "state") or {}):
            raise RuntimeError(f"TPU worker {host}:{port} runner not initialized (empty state)")
        self._on_worker_state_fetched(st)
        self._check_worker_runner_state(st)

    def _check_runner_name(self, runner_state: Dict[str, Any], expected: str) -> Optional[str]:
        if (name := _mv(runner_state, "runner")) is not None and name != expected:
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
        if worker_blocks is None or not (eb := self.kv_cache_config.test_block_num or 0):
            return
        pc = self.parallelism_config if "parallelism_config" in dir(self) else None
        dp_size = int(pc.dp_size or 1) if (pc is not None and "dp_size" in dir(pc)) else 1
        if dp_size > 1:
            if int(eb) != int(worker_blocks):
                raise RuntimeError(f"KV pool capacity mismatch{f' ({tag})' if tag else ''} for dp_size={dp_size}: engine test_block_num={eb} != worker num_blocks={worker_blocks}")
        elif (eb - 1) >= int(worker_blocks):
            raise RuntimeError(f"KV pool capacity insufficient{f' ({tag})' if tag else ''}: engine test_block_num={eb} (allocatable {eb - 1}) >= worker num_blocks={worker_blocks}")

    @staticmethod
    def _check_int_pairs(section: str, mapping: Dict[str, Any], pairs: Sequence[Tuple[str, Any]]) -> None:
        for key, eval_ in pairs:
            if (wval := _mv(mapping, key)) is not None and eval_ is not None and int(wval) != int(eval_):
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
        if check_qk_sum and (wqk := _mv(mla, "qk_head_dim")) is not None and a.nope_head_dim is not None and a.rope_head_dim is not None and int(wqk) != int(a.nope_head_dim) + int(a.rope_head_dim):
            raise RuntimeError(f"MLA qk_head_dim mismatch: worker={wqk} vs engine={int(a.nope_head_dim) + int(a.rope_head_dim)}")

    def _check_tp_equal(self, worker_tp: Any) -> None:
        if int(worker_tp) != (etp := int(self.parallelism_config.tp_size or 1)):
            raise RuntimeError(f"TP mismatch: worker tp_size={worker_tp} vs engine tp_size={etp}")

    def _check_env_page_size_override(self) -> None:
        raw = _mv(os.environ, "TPU_PAGE_SIZE")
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

    def _last_runner_mtp_enabled(self) -> bool:
        return bool(_mv(self._last_runner_state, "mtp_enabled")) if self._last_runner_state else False

    def _native_pd_extra_options(
        self,
        *,
        tag_map: Optional[Dict[str, str]] = None,
        layout: Optional[str] = None,
        expected_block_bytes: Optional[Dict[str, int]] = None,
    ) -> Optional["NativePdProxyOptions"]:
        role = _resolve_role(self)
        if role not in ("PREFILL", "DECODE") and not (role == "PDFUSION" and self._local_tier_kv_cache_enabled()):
            return None
        if not (etags := list(dict.fromkeys(str(d.tag or "").strip() for lyr in (self._spec_descs() or []) for d in (lyr or []) if str(d.tag or "").strip()))):
            return None
        return NativePdProxyOptions(
            native_pd_tags=tuple(etags),
            native_pd_tag_map=dict(tag_map) if tag_map else None,
            native_pd_layout=layout,
            native_pd_expected_block_bytes=dict(expected_block_bytes) if expected_block_bytes else None,
        )

    def _proxy_extra_args(self) -> "TpuProxyExtraArgs":
        st = self._last_runner_state or {}
        return TpuProxyExtraArgs(
            kv_cache_tag=self._kv_cache_tag,
            supports_device_lm_head=bool(_mv(st, "supports_device_lm_head", False)),
            supports_device_sampling=bool(_mv(st, "supports_device_sampling", False)),
        )

    def _proxy_class(self):
        if (cls := _mv(globals(), "TpuProxyModel")) is not None:
            return cls
        from rtp_llm.tpu.engine.proxy.tpu_proxy_model import TpuProxyModel
        return TpuProxyModel

    def _create_python_model(self):
        self.py_model = self._proxy_class()(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
            worker_addr=self._resolved_worker_addr(),
            **self._proxy_extra_args().to_kwargs(),
        )


@dataclass(frozen=True)
class NativePdProxyOptions:
    """Host-only typed Native-PD configuration passed into TpuProxyModel.__init__."""

    native_pd_tags: Tuple[str, ...]
    native_pd_tag_map: Optional[Dict[str, str]] = None
    native_pd_layout: Optional[str] = None
    native_pd_expected_block_bytes: Optional[Dict[str, int]] = None


@dataclass(frozen=True)
class TpuProxyExtraArgs:
    """Host-only typed proxy constructor options returned by _proxy_extra_args / _draft_proxy_extra_args."""

    kv_cache_tag: Optional[str] = None
    kv_cache_head_dim: Optional[int] = None
    capture_aux_hidden: bool = False
    supports_pd_prefix_cache: bool = False
    native_pd: Optional[NativePdProxyOptions] = None
    hidden_width: Optional[int] = None
    hidden_geometry: Any = None
    max_prefill_tokens: Optional[int] = None
    supports_device_lm_head: bool = False
    supports_device_sampling: bool = False

    def to_kwargs(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.kv_cache_tag is not None:
            out["kv_cache_tag"] = self.kv_cache_tag
        if self.kv_cache_head_dim is not None:
            out["kv_cache_head_dim"] = self.kv_cache_head_dim
        if self.capture_aux_hidden:
            out["capture_aux_hidden"] = True
        if self.supports_pd_prefix_cache:
            out["supports_pd_prefix_cache"] = True
        if self.native_pd is not None:
            out["native_pd_tags"] = self.native_pd.native_pd_tags
            if self.native_pd.native_pd_tag_map:
                out["native_pd_tag_map"] = dict(self.native_pd.native_pd_tag_map)
            if self.native_pd.native_pd_layout is not None:
                out["native_pd_layout"] = self.native_pd.native_pd_layout
            if self.native_pd.native_pd_expected_block_bytes:
                out["native_pd_expected_block_bytes"] = dict(self.native_pd.native_pd_expected_block_bytes)
        if self.hidden_width is not None:
            out["hidden_width"] = self.hidden_width
        if self.hidden_geometry is not None:
            out["hidden_geometry"] = self.hidden_geometry
        if self.max_prefill_tokens is not None:
            out["max_prefill_tokens"] = int(self.max_prefill_tokens)
        if self.supports_device_lm_head:
            out["supports_device_lm_head"] = True
        if self.supports_device_sampling:
            out["supports_device_sampling"] = True
        return out


class TpuMtpDraftModelBase:
    """Template mixin for MTP/DSpARK draft models creating a draft proxy."""
    _mtp_spec_error_cls, _is_draft_face, _supports_draft_pd_prefix_cache, _expected_target_model_cls, _draft_model_label, _draft_model_type, _draft_spec_kind, _draft_worker_flag, _draft_kv_cache_tag = RuntimeError, True, False, (), "", "", "mtp", None, None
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

    def _draft_proxy_extra_args(self, spec) -> TpuProxyExtraArgs:
        del spec
        return TpuProxyExtraArgs(kv_cache_tag=self._draft_kv_cache_tag)

    def _check_draft_worker_state(self) -> None:
        if self._draft_worker_flag is not None:
            self._require_draft_worker_flag(self._draft_worker_flag[0], strict=self._draft_worker_flag[1], label=self._draft_worker_flag[2])

    def _require_draft_worker_flag(self, flag_key: str, *, strict: bool, label: str, layers_key: Optional[str] = None, page_key: Optional[str] = None, runner_name: Optional[str] = None) -> None:
        if (st := self._last_runner_state) is None:
            return
        if runner_name is not None:
            self._check_runner_name(st, runner_name)
        val = _mv(st, flag_key)
        if (val is not True) if strict else (val is False):
            raise self._mtp_spec_error_cls(f"worker {flag_key}={val!r} for {label}")
        if layers_key is not None and (wl := _mv(st, layers_key)) is not None and int(wl) != int(self.model_config.num_layers):
            raise self._mtp_spec_error_cls(f"draft depth mismatch: worker {layers_key}={wl} vs engine={int(self.model_config.num_layers)}")
        if page_key is not None and self.kv_cache_config is not None and (ep := self.kv_cache_config.seq_size_per_block) and (wp := _mv(st, page_key)) is not None and int(wp) != int(ep):
            raise self._mtp_spec_error_cls(f"draft page_size mismatch: worker={wp} vs engine={ep}")

    def _create_python_model(self):
        spec = self._resolve_mtp_spec()
        if _resolve_role(self) in ("PREFILL", "DECODE"):
            from rtp_llm.tpu.engine.config.engine_config import cfg_bool
            if not cfg_bool(None, "pd_spec_draft", default=False):
                raise self._mtp_spec_error_cls("TPU MTP draft conflicts with PD role engine (role_type=PREFILL/DECODE)")
        self._check_draft_worker_state()
        addr, self.mtp_spec = self._resolved_worker_addr(), spec
        self.py_model = self._draft_proxy_cls(self.model_config, self.parallelism_config, self.weight, max_generate_batch_size=self.max_generate_batch_size, fmha_config=self.fmha_config, py_hw_kernel_config=self.hw_kernel_config, worker_addr=addr, gen_num_per_circle=spec.gen_num_per_circle, **self._draft_proxy_extra_args(spec).to_kwargs())
        logger.info("%s draft proxy ready: p=%d ckpt=%s worker=%s reserve_step=%d", type(self).__name__, spec.gen_num_per_circle, spec.checkpoint_path, addr, spec.reserve_step)


__all__ = [
    "is_vision_weight_key", "TpuMinimalEngineWeightError", "TpuSpecConfigError", "TpuMtpSpec", "TpuDsparkSpec", "NativePdProxyOptions", "TpuProxyExtraArgs", "sp_type_name", "parse_int_value", "parse_str_value", "resolve_mtp_spec_from_model_config", "resolve_dspark_spec_from_model_config", "read_text_config", "read_dict_int", "read_mtp_layers", "is_sp_config_active", "is_speculative_aux_active",
    "TPU_GLM5_MOE_MODE_KEY", "TPU_GLM5_MOE_MESH_SIZE_KEY", "TPU_GLM5_MOE_DTYPE_KEY", "TPU_GLM5_MOE_CHIP_BYTES_KEY", "GLM5_MOE_INIT_KEYS", "GLM5_MOE_MODES", "GLM5_MOE_DTYPES", "TpuGlm5MoeConfigError", "TpuGlm5MoeRequest", "resolve_tpu_glm5_moe_request", "glm5_moe_init_config_from_cfg", "cross_check_tpu_glm5_moe_state",
    "decode_target_outputs", "draft_forward_via_commit", "read_hf_config_json", "check_hf_signature", "ckpt_has_vision_weights", "apply_vit_separation_mm_flag", "extract_seed_hidden_shape", "is_glm5_layout", "TpuEngineFaceBase", "TpuMtpDraftModelBase", "_mv", "_check_quant_fp8", "_check_pool_kv", "_check_pp_layers", "_check_face",
]
