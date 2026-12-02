# -*- coding: utf-8 -*-
"""Critical Qwen3.8 NVFP4/FP8 model face, weight-tree atomic load, lazy registry, and handshake contract tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from _ast_util import load_registry_namespace
from _fakes import FakeQwen4ExpHost, _FakeTpuProxyModel, _FakeWorkerClient, ensure_ops_stub, kv_cache_cfg, tp1_parallel_cfg

_HERE = Path(__file__).resolve().parent
_PUBLIC = _HERE.parents[3]
ensure_ops_stub(_PUBLIC)


def test_qwen38_fp8_nvfp4_signature_and_128_page_alignment() -> None:
    ns = load_registry_namespace(
        __name__="qwen38_nvfp4_test",
        Qwen4Exp=FakeQwen4ExpHost,
        Qwen4ExpMTP=type("_FakeQwen4ExpMTP", (FakeQwen4ExpHost,), {}),
    )
    validate, cls, err = ns["_validate_qwen38_signature"], ns["TpuQwen38Model"], ns["TpuQwen38ConfigError"]
    base = lambda q: {"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": q, "text_config": {"hidden_size": 64, "hc_count": 4, "mtp": {"num_hidden_layers": 1}}}

    validate(base({"quant_method": "fp8", "weight_block_size": [128, 128]}))
    validate(base({"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16, "with_input_scale": True}))
    for bad_q in (
        None,
        {"quant_method": "fp8", "weight_block_size": [64, 64]},
        {"quant_method": "modelopt", "quant_algo": "FP8", "group_size": 16, "with_input_scale": True},
        {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 32, "with_input_scale": True},
        {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16, "with_input_scale": False},
    ):
        with pytest.raises(err):
            validate(base(bad_q))

    cfg_stub = SimpleNamespace(has_post_decoder_layernorm=True, mm_model_config=SimpleNamespace(is_multimodal=True))
    cls._parse_mm_config({}, cfg_stub)
    cls._parse_normalization_config({}, cfg_stub)
    assert cfg_stub.mm_model_config.is_multimodal is False and cfg_stub.has_post_decoder_layernorm is False

    eng = SimpleNamespace(kv_cache_config=SimpleNamespace(seq_size_per_block=64, kernel_seq_size_per_block=64))
    cls.configure_engine_config(eng, cfg_stub)
    assert (eng.kv_cache_config.seq_size_per_block, eng.kv_cache_config.kernel_seq_size_per_block, eng.qwen4_hook_called) == (128, 128, True)

    mcfg = SimpleNamespace(attn_config=SimpleNamespace(tokens_per_block=16, kernel_tokens_per_block=0), mm_model_config=None)
    cls._post_build_model_config(mcfg)
    assert (mcfg.attn_config.tokens_per_block, mcfg.attn_config.kernel_tokens_per_block, mcfg.qwen4_post_called) == (128, 128, True)

    with pytest.raises(err, match="128-token"):
        cls.configure_engine_config(SimpleNamespace(kv_cache_config=SimpleNamespace(seq_size_per_block=256, kernel_seq_size_per_block=256)), cfg_stub)
    with pytest.raises(err, match="128-token"):
        cls._post_build_model_config(SimpleNamespace(attn_config=SimpleNamespace(tokens_per_block=32, kernel_tokens_per_block=32), mm_model_config=None))


def test_qwen38_weight_tree_nvfp4_census_failfast_and_atomic_load(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from rtp_llm.model_loader.load_config import LoadConfig
    from rtp_llm.model_loader.tensor_source import DatabaseTensorSource
    from rtp_llm.tpu.engine.models.weights import TpuQwen38Weight, TpuQwen38WeightError
    from rtp_llm.utils.database import CkptDatabase
    from rtp_llm.utils.model_weight import W

    nvfp4_keys = {
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.hyper_connection_mixer.weight",
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale",
        "mtp.layers.0.norm.weight",
    }
    w_nv = object.__new__(TpuQwen38Weight)
    w_nv._num_layers = 1
    w_nv._process_meta([{}], nvfp4_keys)
    assert w_nv._skip_census["routed_expert_nvfp4"] == 1 and w_nv._skip_census["routed_expert_scale"] == 3 and w_nv._skip_census["routed_expert_fp8"] == 0

    w_mix = object.__new__(TpuQwen38Weight)
    w_mix._num_layers = 1
    with pytest.raises(TpuQwen38WeightError, match="混用"):
        w_mix._process_meta([{}], nvfp4_keys | {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"})

    for bad_keys, n_l, match in (
        (nvfp4_keys | {"model.layers.0.input_layernorm.weight"}, 1, "平铺"),
        (nvfp4_keys - {"lm_head.weight"}, 1, r"lm_head\.weight"),
        (nvfp4_keys | {"model.language_model.norm.weight"}, 1, "final norm"),
        (nvfp4_keys, 2, "层数"),
    ):
        wb = object.__new__(TpuQwen38Weight)
        wb._num_layers = n_l
        with pytest.raises(ValueError, match=match):
            wb._process_meta({}, bad_keys)

    # Synthetic multi-shard safetensors atomic load via CkptDatabase + LoadConfig.
    tensors = {
        "model.language_model.embed_tokens.weight": torch.linspace(-1.0, 1.0, 32 * 16, dtype=torch.bfloat16).reshape(32, 16),
        "lm_head.weight": torch.linspace(0.5, -0.5, 32 * 16, dtype=torch.bfloat16).reshape(32, 16),
        "model.language_model.hyper_connection_mixer.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros((4, 4), dtype=torch.uint8),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
    }
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    names = sorted(tensors)
    wmap = {}
    for fname, subset in (("model-00001-of-00002.safetensors", names[:3]), ("model-00002-of-00002.safetensors", names[3:])):
        save_file({k: tensors[k] for k in subset}, str(ckpt_dir / fname))
        wmap.update({k: fname for k in subset})
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8")

    db = CkptDatabase(str(ckpt_dir))
    w_ld = object.__new__(TpuQwen38Weight)
    w_ld._num_layers = 1
    w_ld._process_meta([f.get_metadata() for f in db.pretrain_file_list], set(db.get_pretrain_tensor_names()))
    load_cfg = LoadConfig(
        database=db, num_layers=1, layer_range=range(1), hidden_size=16, head_num=1, head_num_kv=1, size_per_head=16,
        moe_pure_tp_mode=False, align_size=0, moe_align_size=64, moe_layer_index=[], moe_n_group=1, expert_num=1,
        enable_eplb=False, phy_exp_num=1, tp_size=1, tp_rank=0, ep_size=1, ep_rank=0, dp_size=1, dp_rank=0,
        lm_head_tp_size=1, lm_head_tp_rank=0, ffn_tp_size=1, ffn_tp_rank=0, num_nodes=1, compute_dtype=torch.bfloat16,
        exported_device=SimpleNamespace(maybe_rewrite_weight_by_key=lambda _k, tensor, use_swizzle_a=None: tensor),
    )
    loaded = {}
    for mod in w_ld._get_weight_info().weights:
        loaded.update(mod.load(DatabaseTensorSource(db), None, "cpu", load_cfg))
    assert set(loaded) == {W.embedding, W.lm_head}
    assert torch.equal(loaded[W.embedding], tensors["model.language_model.embed_tokens.weight"])
    assert torch.equal(loaded[W.lm_head], tensors["lm_head.weight"])


def test_lazy_registry_aliases_and_family_handshake_contracts() -> None:
    script = """
import importlib, importlib.abc, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1])))
mfr = importlib.import_module("rtp_llm.model_factory_register")
mod = "rtp_llm.tpu.engine.models.registry"
for k in ("qwen_3_tpu", "dsv_41_tpu", "qwen_3_5_tpu", "qwen_4_exp_tpu_mtp"):
    assert mfr.get_lazy_model_module_path(k) == mod and mod not in sys.modules
assert not any(n.startswith(("jax", "torchax", "libtpu")) for n in sys.modules)
rfr = importlib.import_module("rtp_llm.openai.renderer_factory_register")
tfr = importlib.import_module("rtp_llm.frontend.tokenizer_factory.tokenizer_factory_register")
mmr = importlib.import_module("rtp_llm.multimodal.multimodal_mixin_register")
re_mod = importlib.import_module("rtp_llm.openai.reasoning_effort")
for k, canon in {"qwen_4_exp_tpu": "qwen4_exp", "dsv_41_tpu": "deepseek_v41", "qwen_3_5_tpu": "qwen35_moe", "glm_53_tpu": "glm_5"}.items():
    assert mfr.resolve_model_family(k) == canon and mfr.supports_host_multi_rank(k) is True
class _C: pass
rfr.register_renderer("deepseek_v41", _C)
tfr.register_tokenizer("qwen4_exp", _C)
mmr.register_multimodal_mixin(["deepseek_v41"], _C)
assert rfr.get_renderer_cls("dsv_41_tpu") is _C and tfr.get_tokenizer_cls("qwen_4_exp_tpu") is _C and mmr.get_multimodal_mixin_cls("dsv_41_tpu") is _C
re_mod.validate_reasoning_effort_for_model("medium", "dsv_41_tpu")
class _Reject(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == mod:
            raise ModuleNotFoundError("missing dep", name="tpu_dep")
sys.meta_path.insert(0, _Reject())
try:
    mfr.ensure_model_registered("qwen_3_tpu")
    raise AssertionError("error swallowed")
except ModuleNotFoundError as exc:
    assert exc.name == "tpu_dep"
"""
    res = subprocess.run([sys.executable, "-I", "-c", script, str(_PUBLIC)], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stdout + res.stderr

    # Worker geometry handshake mismatch fail-closed across DSv4.1 and Qwen3.5.
    ns = load_registry_namespace(__name__="family_hs_test", TpuProxyModel=_FakeTpuProxyModel, WorkerClient=_FakeWorkerClient)
    ns["_resolved_worker_addr"] = lambda: ("127.0.0.1", 9790)
    m41 = ns["TpuDsv41Model"].__new__(ns["TpuDsv41Model"])
    m41.model_config = SimpleNamespace(num_layers=2, kv_cache_spec_descs=[[SimpleNamespace(tag="swa_kv")], [SimpleNamespace(tag="swa_kv"), SimpleNamespace(tag="csa_kv")]])
    m41.kv_cache_config = kv_cache_cfg(seq_size_per_block=128, kernel_seq_size_per_block=128, test_block_num=16)
    m41.parallelism_config = tp1_parallel_cfg()
    ok41 = {"state": {"runner": "dsv41_runner", "layers": [0, 1], "block_size": 128, "tags": ["global_kv_2", "swa_kv"], "pools_summary": {"per_tag": {"swa_kv": {"num_blocks": 32, "layers": [0, 1]}, "global_kv_2": {"num_blocks": 32, "layers": [1]}}}}}
    _FakeWorkerClient.instances.clear()
    _FakeWorkerClient.next_state = ok41
    m41._validate_worker_geometry()
    assert _FakeWorkerClient.instances[-1].closed is True
    _FakeWorkerClient.next_state = {"state": {**ok41["state"], "tp_size": 4}}
    with pytest.raises(RuntimeError, match="TP"):
        m41._validate_worker_geometry()
    _FakeWorkerClient.next_state = {"state": {**ok41["state"], "block_size": 256}}
    with pytest.raises(RuntimeError, match="KV page mismatch"):
        m41._validate_worker_geometry()


def test_qwen38_vit_separation_and_vision_ckpt_detection(tmp_path: Path) -> None:
    ns = load_registry_namespace(
        __name__="qwen38_vit_sep_test",
        Qwen4Exp=FakeQwen4ExpHost,
        Qwen4ExpMTP=type("_FakeQwen4ExpMTP", (FakeQwen4ExpHost,), {}),
    )
    cls = ns["TpuQwen38Model"]
    vis_json = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {"hidden_size": 64, "hc_count": 4, "mtp": {"num_hidden_layers": 1}},
        "vision_config": {"depth": 27, "hidden_size": 1152},
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
    }
    vis_dir, no_vis_dir = tmp_path / "vis_ckpt", tmp_path / "text_only_ckpt"
    vis_dir.mkdir()
    no_vis_dir.mkdir()
    (vis_dir / "config.json").write_text(json.dumps(vis_json), encoding="utf-8")
    (vis_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.visual.patch_embed.proj.weight": "m.safetensors"}}),
        encoding="utf-8",
    )
    (no_vis_dir / "config.json").write_text(json.dumps(vis_json), encoding="utf-8")

    cfg_vis = cls._create_config(str(vis_dir))
    assert cfg_vis._tpu_arch_is_multimodal is True and cfg_vis.mm_model_config.is_multimodal is True
    cfg_novis = cls._create_config(str(no_vis_dir))
    assert cfg_novis._tpu_arch_is_multimodal is True and cfg_novis.mm_model_config.is_multimodal is False

    for vs, exp in ((0, False), (2, True)):
        cfg_novis.attn_config = SimpleNamespace(tokens_per_block=128, kernel_tokens_per_block=128)
        cfg_novis.vit_separation = vs
        cls._post_build_model_config(cfg_novis)
        assert cfg_novis.mm_model_config.is_multimodal is exp

    cfg_novis.vit_separation = 1
    with pytest.raises(RuntimeError, match="VIT_SEPARATION_ROLE"):
        cls._post_build_model_config(cfg_novis)
