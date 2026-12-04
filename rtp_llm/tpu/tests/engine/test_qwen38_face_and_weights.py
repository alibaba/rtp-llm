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


def test_qwen38_mtp_draft_face_handshake_recipe_and_weights(tmp_path: Path) -> None:
    from rtp_llm.tpu.engine.models import weights as wmod

    class _FakeMtpHost(FakeQwen4ExpHost):
        called_with = None

        @classmethod
        def _configure_precision_recipe(cls, model_config):
            cls.called_with = str(model_config.quantization or "")

    ns = load_registry_namespace(
        __name__="qwen38_mtp_draft_test",
        Qwen4Exp=FakeQwen4ExpHost,
        Qwen4ExpMTP=_FakeMtpHost,
        TpuProxyModel=_FakeTpuProxyModel,
        WorkerClient=_FakeWorkerClient,
    )
    draft_cls = ns["TpuMtpDraftQwen38Model"]

    # Recipe normalization: --sp_quantization fp8 / fp8_per_block inherits source FP8 without ValueError.
    for quant in ("fp8", "FP8_PER_BLOCK", "fp8-per-block"):
        cfg_fp8 = SimpleNamespace(quantization=quant, ckpt_path="", _qwen4_fp8_source=True, _qwen4_nvfp4_source=False)
        draft_cls._configure_precision_recipe(cfg_fp8)
        assert cfg_fp8.quantization is None and _FakeMtpHost.called_with == ""
    cfg_recipe = SimpleNamespace(quantization="QWEN4_FP8_NVFP4", ckpt_path="", _qwen4_fp8_source=True, _qwen4_nvfp4_source=False)
    draft_cls._configure_precision_recipe(cfg_recipe)
    assert cfg_recipe.quantization == "QWEN4_FP8_NVFP4" and _FakeMtpHost.called_with == "QWEN4_FP8_NVFP4"
    cfg_nv = SimpleNamespace(quantization="nvfp4", ckpt_path="", _qwen4_fp8_source=False, _qwen4_nvfp4_source=True)
    draft_cls._configure_precision_recipe(cfg_nv)
    assert cfg_nv.quantization is None and _FakeMtpHost.called_with == ""

    # Draft geometry handshake validates mtp.num_layers == draft.num_layers, hidden_size, and hc_count.
    m = draft_cls.__new__(draft_cls)
    m.model_config = SimpleNamespace(
        num_layers=1,
        hidden_size=4096,
        qwen4_exp_config=SimpleNamespace(hyper_connection_mult=4),
        is_mtp=True,
    )
    m.kv_cache_config = kv_cache_cfg(seq_size_per_block=128, kernel_seq_size_per_block=128, test_block_num=16)
    m.parallelism_config = tp1_parallel_cfg()
    m._check_worker_runner_state({
        "pools": {"qsa_kv": {"num_blocks": 32, "page_size": 128}},
        "config": {"num_hidden_layers": 74, "hidden_size": 4096, "hyper_connection": {"hc_count": 4}, "mtp": {"num_layers": 1}},
        "tp_size": 1,
    })
    with pytest.raises(RuntimeError, match="num_layers"):
        m._check_worker_runner_state({
            "config": {"num_hidden_layers": 74, "hidden_size": 4096, "hyper_connection": {"hc_count": 4}, "mtp": {"num_layers": 2}},
            "tp_size": 1,
        })
    with pytest.raises(RuntimeError, match="hidden_size"):
        m._check_worker_runner_state({
            "config": {"num_hidden_layers": 74, "hidden_size": 2048, "hyper_connection": {"hc_count": 4}, "mtp": {"num_layers": 1}},
            "tp_size": 1,
        })

    # BUG-6 & Item 3 Blocker C: minimal manifest + TpuQwen38Weight allow is_mtp=True and hack_layer_num.
    min_dir = tmp_path / "min_ckpt"
    min_dir.mkdir()
    (min_dir / "tpu_engine_minimal.json").write_text(
        json.dumps({"format": "tpu_engine_minimal", "version": 1, "num_hidden_layers": 74}),
        encoding="utf-8",
    )

    def _mk_min(nl: int, *, is_mtp: bool = False, hack: int = 0):
        obj = object.__new__(wmod.TpuMinimalEngineWeightInfo)
        obj._num_layers = nl
        obj.ckpt_path = str(min_dir)
        obj.tie_word_embeddings = False
        obj.model_config = SimpleNamespace(ckpt_path=str(min_dir), num_layers=nl, hack_layer_num=hack, is_mtp=is_mtp, tie_word_embeddings=False)
        return obj

    assert _mk_min(1, is_mtp=True)._read_minimal_manifest(str(min_dir))["num_hidden_layers"] == 74
    assert _mk_min(2, hack=2)._read_minimal_manifest(str(min_dir))["num_hidden_layers"] == 74
    with pytest.raises(wmod.TpuMinimalEngineWeightError):
        _mk_min(2)._read_minimal_manifest(str(min_dir))

    wq_keys = {
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.hyper_connection_mixer.weight",
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.1.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.2.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv",
        "mtp.layers.0.norm.weight",
    }
    wq_mtp = object.__new__(wmod.TpuQwen38Weight)
    wq_mtp._num_layers = 1
    wq_mtp.ckpt_path = ""
    wq_mtp.tie_word_embeddings = False
    wq_mtp._skip_census = {}
    wq_mtp.model_config = SimpleNamespace(ckpt_path="", num_layers=1, is_mtp=True, hack_layer_num=0, tie_word_embeddings=False)
    wq_mtp._process_meta([{}], wq_keys)
    assert wq_mtp._skip_census["routed_expert_fp8"] == 1

    wq_hack = object.__new__(wmod.TpuQwen38Weight)
    wq_hack._num_layers = 2
    wq_hack.ckpt_path = ""
    wq_hack.tie_word_embeddings = False
    wq_hack._skip_census = {}
    wq_hack.model_config = SimpleNamespace(ckpt_path="", num_layers=2, is_mtp=False, hack_layer_num=2, tie_word_embeddings=False)
    wq_hack._process_meta([{}], wq_keys)
    assert wq_hack._skip_census["routed_expert_fp8"] == 1

    wq_bad = object.__new__(wmod.TpuQwen38Weight)
    wq_bad._num_layers = 2
    wq_bad.ckpt_path = ""
    wq_bad.tie_word_embeddings = False
    wq_bad._skip_census = {}
    wq_bad.model_config = SimpleNamespace(ckpt_path="", num_layers=2, is_mtp=False, hack_layer_num=0, tie_word_embeddings=False)
    with pytest.raises(wmod.TpuQwen38WeightError, match="层数"):
        wq_bad._process_meta([{}], wq_keys)


def test_preflight_before_worker_spawn_and_hack_layer_num_propagation(tmp_path: Path) -> None:
    from _fakes import EnvSandbox
    from rtp_llm.tpu.engine.config import tpu_config as tc

    spawn_calls = []
    ns = load_registry_namespace(
        __name__="preflight_hack_test",
        _spawn_enabled=lambda: True,
        _ensure_worker=lambda *a, **k: spawn_calls.append((a, k)) or SimpleNamespace(host="127.0.0.1", port=9001, spawned=True, pid=1),
    )
    q38_cls = ns["TpuQwen38Model"]
    m = q38_cls.__new__(q38_cls)
    m.custom_module = m.model_weights_loader = m.py_eplb = m.weight = None
    m.fmha_config = m.hw_kernel_config = m.sp_config = None
    m._init_custom_module = lambda: None
    m.create_model_loader = lambda: SimpleNamespace(_py_eplb=None)
    m._load = lambda _d: None
    m._validate_worker_geometry = lambda: None

    ckpt_dir = tmp_path / "q38_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            "text_config": {"hidden_size": 64, "hc_count": 4, "num_hidden_layers": 74, "mtp": {"num_hidden_layers": 1}},
        }),
        encoding="utf-8",
    )

    with EnvSandbox():
        tc.reset_active_tpu_config()
        m.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
        m.model_config = SimpleNamespace(model_type="qwen_4_exp_tpu", ckpt_path=str(ckpt_dir), num_layers=2, gen_num_per_cycle=1, is_mtp=False, kv_cache_spec_descs=None)
        m.kv_cache_config = kv_cache_cfg(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True, disk_cache_paths="/tmp/dcache", test_block_num=16)

        # Memory + disk cache on TP=1 PREFILL passes preflight AND propagates hack_layer_num=2.
        m.load(skip_python_model=True)
        assert len(spawn_calls) == 1
        assert spawn_calls[-1][1]["extra_init_config"]["hack_layer_num"] == 2

        # When model_config.num_layers matches ckpt num_hidden_layers, hack_layer_num is NOT propagated.
        spawn_calls.clear()
        m.model_config.num_layers = 74
        m._ensure_worker_ready()
        assert "hack_layer_num" not in (spawn_calls[-1][1]["extra_init_config"] or {})

        # Remote cache, empty disk_cache_paths, TP>1 with mem cache, OOM, DECODE segment_rs_pool=False all fail BEFORE spawn.
        spawn_calls.clear()
        m.kv_cache_config = kv_cache_cfg(enable_remote_cache=True)
        with pytest.raises(ValueError, match="enable_remote_cache"):
            m.load(skip_python_model=True)
        assert len(spawn_calls) == 0

        m.kv_cache_config = kv_cache_cfg(enable_disk_cache=True, disk_cache_paths="")
        with pytest.raises(ValueError, match="disk_cache_paths"):
            m.load(skip_python_model=True)
        assert len(spawn_calls) == 0

        m.parallelism_config = tp1_parallel_cfg(tp_size=2, world_size=2, role_type="PREFILL")
        m.kv_cache_config = kv_cache_cfg(enable_memory_cache=True)
        with pytest.raises(ValueError, match="tp_size=2"):
            m.load(skip_python_model=True)
        assert len(spawn_calls) == 0

        m.parallelism_config = tp1_parallel_cfg(role_type="PDFUSION")
        m.kv_cache_config = kv_cache_cfg(enable_memory_cache=True, memory_cache_size_mb=4096)
        orig_avail = ns["_read_mem_available_bytes"]
        ns["_read_mem_available_bytes"] = lambda: 64 * 1024 * 1024
        try:
            with pytest.raises(MemoryError, match="MemAvailable"):
                m.load(skip_python_model=True)
            assert len(spawn_calls) == 0
        finally:
            ns["_read_mem_available_bytes"] = orig_avail

        cfg_dec = tc.TPUConfig()
        cfg_dec.worker_init_config = {"segment_rs_pool": False}
        tc.set_active_tpu_config(cfg_dec)
        try:
            m.parallelism_config = tp1_parallel_cfg(role_type="DECODE")
            m.kv_cache_config = kv_cache_cfg()
            with pytest.raises(ValueError, match="segment_rs_pool"):
                m.load(skip_python_model=True)
            assert len(spawn_calls) == 0
        finally:
            tc.reset_active_tpu_config()


def test_glm53_opaque_kv_spec_block_bytes_and_native_pd_proxy_args() -> None:
    import ast
    from _ast_util import _DefaultQwen4ExpStub
    from rtp_llm import ops

    glm_cfg_src = (_PUBLIC / "rtp_llm" / "tpu" / "worker" / "models" / "glm53" / "config.py").read_text(encoding="utf-8")
    consts = {}
    for node in ast.parse(glm_cfg_src).body:
        if type(node) is ast.Assign and len(node.targets) == 1 and type(node.targets[0]) is ast.Tuple and type(node.value) is ast.Tuple:
            for tgt, val in zip(node.targets[0].elts, node.value.elts):
                if type(tgt) is ast.Name and type(val) is ast.Constant:
                    consts[tgt.id] = val.value
    mla_bpt = int(consts["MLA_NOPE_BYTES_PER_TOKEN"]) + int(consts["MLA_ROPE_BYTES_PER_TOKEN"])
    idx_bpt = int(consts["INDEXER_BYTES_PER_TOKEN"])
    page_sz = int(consts["PAGE_SIZE"])
    exp_mla_bytes, exp_idx_bytes = mla_bpt * page_sz, idx_bpt * page_sz
    assert (exp_mla_bytes, exp_idx_bytes) == (655360, 262144)

    ns = load_registry_namespace(__name__="glm53_bug3_bug4_test", Glm5=_DefaultQwen4ExpStub)
    cls = ns["TpuGlm53Model"]

    class _FakeDesc:
        pass

    need_stub = ops.KVCacheSpecDesc is None
    saved = (ops.KVCacheSpecDesc, ops.DataType, ops.KVCacheSpecType, ops.OpaqueBlockEntryCountMode)
    if need_stub:
        ops.KVCacheSpecDesc = _FakeDesc
        ops.DataType = SimpleNamespace(TYPE_UINT8="TYPE_UINT8")
        ops.KVCacheSpecType = SimpleNamespace(OPAQUE_KV="OPAQUE_KV")
        ops.OpaqueBlockEntryCountMode = SimpleNamespace(KERNEL_BLOCK_COMPRESSED="KERNEL_BLOCK_COMPRESSED")
    try:
        cfg = SimpleNamespace(
            num_layers=4,
            attn_config=SimpleNamespace(tokens_per_block=page_sz, kernel_tokens_per_block=page_sz, is_sparse=True),
            dsa_config=SimpleNamespace(index_topk=2048),
            indexer_types=None,
            indexer_full_layers=None,
            kv_cache_spec_descs=[],
        )
        cls._post_build_model_config(cfg)
    finally:
        if need_stub:
            ops.KVCacheSpecDesc, ops.DataType, ops.KVCacheSpecType, ops.OpaqueBlockEntryCountMode = saved
    assert len(cfg.kv_cache_spec_descs) == 4
    mla_desc, idx_desc = cfg.kv_cache_spec_descs[0][0], cfg.kv_cache_spec_descs[0][1]
    assert mla_desc.tag == "default" and mla_desc.entry_elems * page_sz == exp_mla_bytes
    assert idx_desc.tag == "indexer_kv" and idx_desc.entry_elems * page_sz == exp_idx_bytes

    m = cls.__new__(cls)
    m.model_config = cfg
    m.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
    m.kv_cache_config = kv_cache_cfg(reuse_cache=True, enable_memory_cache=True)
    m._last_runner_state = {"mtp_enabled": True}
    extra = m._proxy_extra_args()
    assert extra.supports_pd_prefix_cache is True and extra.capture_aux_hidden is True
    assert extra.native_pd is not None and extra.native_pd.native_pd_layout == "opaque"
    assert extra.native_pd.native_pd_tag_map == {"default": "mla_kv", "indexer_kv": "indexer_kv"}
    assert extra.native_pd.native_pd_expected_block_bytes == {"mla_kv": exp_mla_bytes, "indexer_kv": exp_idx_bytes}


def test_qwen38_mtp_draft_preflight_with_inherited_kv_cache_config(tmp_path: Path) -> None:
    from _fakes import EnvSandbox
    from rtp_llm.tpu.engine.config import tpu_config as tc

    spawn_calls = []
    ns = load_registry_namespace(
        __name__="qwen38_mtp_draft_preflight_test",
        _spawn_enabled=lambda: True,
        _ensure_worker=lambda *a, **k: spawn_calls.append((a, k)) or SimpleNamespace(host="127.0.0.1", port=9002, spawned=True, pid=2),
        Qwen4Exp=FakeQwen4ExpHost,
        Qwen4ExpMTP=type("_FakeQwen4ExpMTP", (FakeQwen4ExpHost,), {}),
    )
    ckpt_dir = tmp_path / "q38_draft_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            "text_config": {"hidden_size": 64, "hc_count": 4, "num_hidden_layers": 74, "mtp_num_hidden_layers": 1, "mtp": {"num_hidden_layers": 1}},
        }),
        encoding="utf-8",
    )

    def _mk_draft(cls_name: str, model_type: str):
        cls = ns[cls_name]
        obj = cls.__new__(cls)
        obj.custom_module = obj.model_weights_loader = obj.py_eplb = obj.weight = None
        obj.fmha_config = obj.hw_kernel_config = obj.sp_config = None
        obj._init_custom_module = lambda: None
        obj.create_model_loader = lambda: SimpleNamespace(_py_eplb=None)
        obj._load = lambda _d: None
        obj._validate_worker_geometry = lambda: None
        obj.model_config = SimpleNamespace(model_type=model_type, ckpt_path=str(ckpt_dir), num_layers=1, gen_num_per_cycle=3, is_mtp=True, kv_cache_spec_descs=None)
        return obj

    inherited_kv = kv_cache_cfg(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True, disk_cache_paths="/tmp/dcache", enable_remote_cache=False, test_block_num=16)
    with EnvSandbox(TPU_ENGINE_CONFIG='{"pd_spec_draft": true}'):
        tc.reset_active_tpu_config()
        draft = _mk_draft("TpuMtpDraftQwen38Model", "qwen_4_exp_tpu_mtp")
        assert draft._is_draft_face is True and draft._supports_draft_pd_prefix_cache is True
        assert ns["TpuMtpDraftQwen35Model"]._supports_draft_pd_prefix_cache is True
        for role in ("PREFILL", "DECODE", "PDFUSION"):
            spawn_calls.clear()
            draft.parallelism_config = tp1_parallel_cfg(role_type=role)
            draft.kv_cache_config = inherited_kv
            draft.load(skip_python_model=True)
            assert len(spawn_calls) == 1
            if role in ("PREFILL", "DECODE"):
                assert spawn_calls[-1][1]["extra_init_config"]["reuse_cache"] is True

        glm_draft = _mk_draft("TpuMtpDraftGlm53Model", "glm_53_tpu_mtp")
        assert glm_draft._supports_draft_pd_prefix_cache is True
        for role in ("PREFILL", "DECODE", "PDFUSION"):
            glm_draft.parallelism_config = tp1_parallel_cfg(role_type=role)
            glm_draft.kv_cache_config = inherited_kv
            glm_draft._preflight_before_worker_spawn()

        spawn_calls.clear()
        draft.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
        draft.kv_cache_config = kv_cache_cfg(enable_remote_cache=True)
        with pytest.raises(ValueError, match="enable_remote_cache"):
            draft.load(skip_python_model=True)
        assert len(spawn_calls) == 0

        draft.kv_cache_config = kv_cache_cfg(enable_disk_cache=True, disk_cache_paths="")
        with pytest.raises(ValueError, match="disk_cache_paths"):
            draft.load(skip_python_model=True)
        assert len(spawn_calls) == 0

        draft.parallelism_config = tp1_parallel_cfg(tp_size=2, world_size=2, role_type="PREFILL")
        draft.kv_cache_config = inherited_kv
        with pytest.raises(ValueError, match="tp_size=2"):
            draft.load(skip_python_model=True)
        assert len(spawn_calls) == 0

        draft.parallelism_config = tp1_parallel_cfg(role_type="PDFUSION")
        draft.kv_cache_config = kv_cache_cfg(enable_memory_cache=True, memory_cache_size_mb=4096)
        orig_avail = ns["_read_mem_available_bytes"]
        ns["_read_mem_available_bytes"] = lambda: 64 * 1024 * 1024
        try:
            with pytest.raises(MemoryError, match="MemAvailable"):
                draft.load(skip_python_model=True)
            assert len(spawn_calls) == 0
        finally:
            ns["_read_mem_available_bytes"] = orig_avail

        q3_draft = _mk_draft("TpuMtpDraftQwen3Model", "qwen_3_tpu_mtp")
        q3_draft.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
        q3_draft.kv_cache_config = kv_cache_cfg(enable_memory_cache=True)
        with pytest.raises(ValueError, match="not implemented"):
            q3_draft.load(skip_python_model=True)
        assert len(spawn_calls) == 0

    with EnvSandbox():
        tc.reset_active_tpu_config()
        draft.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
        draft.kv_cache_config = inherited_kv
        with pytest.raises(ns["TpuQwen38SpecConfigError"], match="conflicts with PD role engine"):
            draft.load(skip_python_model=True)
        assert len(spawn_calls) == 0


def test_mtp_draft_pd_prefix_cache_seam_and_initialize(tmp_path: Path) -> None:
    from _ast_util import load_torch_proxy_class
    from _fakes import EnvSandbox
    from rtp_llm.tpu.engine.config import tpu_config as tc
    from rtp_llm.tpu.engine.proxy.kv_sync import install_engine_pd_seam

    ns = load_registry_namespace(
        __name__="mtp_draft_pd_seam_init_test",
        _spawn_enabled=lambda: False,
        _resolved_worker_addr=lambda: ("127.0.0.1", 19790),
        TpuProxyModel=load_torch_proxy_class(),
        install_engine_pd_seam=install_engine_pd_seam,
        Qwen4Exp=FakeQwen4ExpHost,
        Qwen4ExpMTP=type("_FakeQwen4ExpMTP", (FakeQwen4ExpHost,), {}),
    )
    q38_dir = tmp_path / "q38_seam_ckpt"
    q38_dir.mkdir()
    (q38_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            "text_config": {"hidden_size": 64, "hc_count": 4, "num_hidden_layers": 74, "mtp_num_hidden_layers": 1, "mtp": {"num_hidden_layers": 1}},
        }),
        encoding="utf-8",
    )

    def _wire_draft(cls_name: str, model_config: SimpleNamespace, *, config_attr=None):
        cls = ns[cls_name]
        obj = cls.__new__(cls)
        obj.custom_module = obj.model_weights_loader = obj.py_eplb = obj.weight = None
        obj.fmha_config = obj.hw_kernel_config = obj.sp_config = None
        obj._init_custom_module = lambda: None
        obj.create_model_loader = lambda: SimpleNamespace(_py_eplb=None)
        obj._load = lambda _d: None
        obj._validate_worker_geometry = lambda: None
        obj.model_config = model_config
        if config_attr is not None:
            obj._qwen35_config_json = config_attr
        return obj

    q38_descs = [[SimpleNamespace(tag="full", cache_type="MHA"), SimpleNamespace(tag="indexer_kv", cache_type="OPAQUE_KV"), SimpleNamespace(tag="indexer_state", cache_type="OPAQUE_STATE")]]
    q38_mc = SimpleNamespace(
        model_type="qwen_4_exp_tpu_mtp", ckpt_path=str(q38_dir), num_layers=1, hidden_size=64, gen_num_per_cycle=3,
        is_mtp=True, attn_config=SimpleNamespace(size_per_head=128, tokens_per_block=128, use_mla=False), kv_cache_spec_descs=q38_descs,
    )
    q38_cache_groups = [
        SimpleNamespace(tag="full", kv_cache_base=torch.zeros((4, 2, 2, 128, 128), dtype=torch.bfloat16), kv_scale_base=None),
        SimpleNamespace(tag="indexer_kv", kv_cache_base=torch.zeros((4, 1, 256), dtype=torch.uint8), kv_scale_base=None),
        SimpleNamespace(tag="indexer_state", kv_cache_base=torch.zeros((4, 16, 128), dtype=torch.float32), kv_scale_base=None),
    ]
    q38_kv_cache = SimpleNamespace(layer_count=1, get_layer_cache_groups=lambda _lid: q38_cache_groups)

    glm_descs = [[SimpleNamespace(tag="default", cache_type="OPAQUE_KV"), SimpleNamespace(tag="indexer_kv", cache_type="OPAQUE_KV")]]
    glm_mc = SimpleNamespace(
        model_type="glm_53_tpu_mtp", ckpt_path=str(q38_dir), num_layers=1, hidden_size=64, gen_num_per_cycle=2,
        is_mtp=True, attn_config=SimpleNamespace(tokens_per_block=1024, use_mla=True), kv_cache_spec_descs=glm_descs,
    )
    glm_cache_groups = [
        SimpleNamespace(tag="default", kv_cache_base=torch.zeros((4, 655360), dtype=torch.uint8), kv_scale_base=None),
        SimpleNamespace(tag="indexer_kv", kv_cache_base=torch.zeros((4, 262144), dtype=torch.uint8), kv_scale_base=None),
    ]
    glm_kv_cache = SimpleNamespace(layer_count=1, get_layer_cache_groups=lambda _lid: glm_cache_groups)

    inherited_kv = kv_cache_cfg(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True, disk_cache_paths="/tmp/dcache", enable_remote_cache=False, test_block_num=16)
    with EnvSandbox(TPU_ENGINE_CONFIG='{"pd_spec_draft": true}'):
        tc.reset_active_tpu_config()

        q38_draft = _wire_draft("TpuMtpDraftQwen38Model", q38_mc)
        for role in ("PREFILL", "DECODE", "PDFUSION"):
            q38_draft.parallelism_config = tp1_parallel_cfg(role_type=role)
            q38_draft.kv_cache_config = inherited_kv
            q38_draft.load(skip_python_model=False)
            ex = q38_draft._draft_proxy_extra_args(q38_draft.mtp_spec)
            assert ex.supports_pd_prefix_cache is True and ex.kv_cache_tag == "full" and ex.kv_cache_head_dim == 128
            assert ex.native_pd is not None and ex.native_pd.native_pd_tags == ("full", "indexer_kv", "indexer_state")
            assert ex.native_pd.native_pd_tag_map == {"full": "draft_kv", "indexer_kv": "draft_indexer_kv", "indexer_state": "draft_indexer_state"}
            assert q38_draft.py_model.supports_pd_prefix_cache is True
            assert q38_draft.py_model._native_pd_bridge.role == role
            assert q38_draft.py_model._native_pd_bridge.enabled is (role in ("PREFILL", "DECODE"))
            assert q38_draft.py_model.initialize(SimpleNamespace(kv_cache=q38_kv_cache, is_speculative=True)) is True

        q38_no_desc = _wire_draft("TpuMtpDraftQwen38Model", SimpleNamespace(model_type="qwen_4_exp_tpu_mtp", ckpt_path=str(q38_dir), num_layers=1, hidden_size=64, gen_num_per_cycle=3, is_mtp=True, attn_config=None, kv_cache_spec_descs=None))
        q38_no_desc.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
        q38_no_desc.kv_cache_config = inherited_kv
        q38_no_desc.load(skip_python_model=False)
        assert q38_no_desc._draft_proxy_extra_args(q38_no_desc.mtp_spec).supports_pd_prefix_cache is True
        assert q38_no_desc.py_model.supports_pd_prefix_cache is True and q38_no_desc.py_model._native_pd_bridge.enabled is True

        glm_draft = _wire_draft("TpuMtpDraftGlm53Model", glm_mc)
        for role in ("PREFILL", "DECODE", "PDFUSION"):
            glm_draft.parallelism_config = tp1_parallel_cfg(role_type=role)
            glm_draft.kv_cache_config = inherited_kv
            glm_draft.load(skip_python_model=False)
            ex = glm_draft._draft_proxy_extra_args(glm_draft.mtp_spec)
            assert ex.supports_pd_prefix_cache is True and ex.kv_cache_tag == "default"
            assert ex.native_pd is not None and ex.native_pd.native_pd_layout == "opaque"
            assert ex.native_pd.native_pd_tags == ("default", "indexer_kv")
            assert ex.native_pd.native_pd_tag_map == {"default": "draft_mla_kv", "indexer_kv": "draft_indexer_kv"}
            assert ex.native_pd.native_pd_expected_block_bytes == {"draft_mla_kv": 655360, "draft_indexer_kv": 262144}
            assert glm_draft.py_model.supports_pd_prefix_cache is True
            assert glm_draft.py_model._native_pd_bridge.role == role
            assert glm_draft.py_model._native_pd_bridge.enabled is (role in ("PREFILL", "DECODE"))
            assert glm_draft.py_model.initialize(SimpleNamespace(kv_cache=glm_kv_cache, is_speculative=True)) is True

        q35_mc = SimpleNamespace(model_type="qwen_3_5_tpu_mtp", ckpt_path=str(q38_dir), num_layers=1, hidden_size=64, gen_num_per_cycle=1, is_mtp=True, attn_config=SimpleNamespace(size_per_head=128, tokens_per_block=16, use_mla=False), kv_cache_spec_descs=None)
        q35_draft = _wire_draft("TpuMtpDraftQwen35Model", q35_mc, config_attr={"text_config": {"hidden_size": 64, "mtp_num_hidden_layers": 1}})
        q35_draft.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
        q35_draft.kv_cache_config = inherited_kv
        assert ns["TpuMtpDraftQwen35Model"]._supports_draft_pd_prefix_cache is True
        ex_q35 = q35_draft._draft_proxy_extra_args(q35_draft._resolve_mtp_spec())
        assert ex_q35.supports_pd_prefix_cache is True and ex_q35.kv_cache_tag is None
        q35_draft.model_config.kv_cache_spec_descs = [[SimpleNamespace(tag="full", cache_type="MHA")]]
        ex_q35_kv = q35_draft._draft_proxy_extra_args(q35_draft._resolve_mtp_spec())
        assert ex_q35_kv.supports_pd_prefix_cache is True and ex_q35_kv.kv_cache_tag == "full"
        assert ex_q35_kv.native_pd is not None and ex_q35_kv.native_pd.native_pd_tag_map == {"full": "draft_kv", "default": "draft_kv"}
        q35_draft._create_python_model()
        assert q35_draft.py_model.supports_pd_prefix_cache is True and q35_draft.py_model.supports_draft_kv_sync is True
        install_engine_pd_seam(q35_draft)
        assert q35_draft.py_model._native_pd_bridge.enabled is True
        assert q35_draft.py_model._native_pd_bridge.role == "PREFILL"
