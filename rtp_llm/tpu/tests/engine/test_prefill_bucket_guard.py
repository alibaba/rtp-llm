# -*- coding: utf-8 -*-
"""BUG-17 bucket-aligned chunked prefill, config alignment, preflight fail-closed, and minimal manifest tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from _ast_util import load_registry_namespace
from _fakes import EnvSandbox, FakeQwen4ExpHost, kv_cache_cfg, tp1_parallel_cfg
from rtp_llm.tpu.engine.config import tpu_config as tc

_HERE = Path(__file__).resolve().parent
_PUBLIC = _HERE.parents[3]


def _extract_worker_tuple_const(rel_parts: tuple[str, ...], const_name: str) -> tuple[int, ...]:
    src = _PUBLIC.joinpath(*rel_parts).read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if type(node) is ast.Assign and len(node.targets) == 1:
            tgt, val = node.targets[0], node.value
            if type(tgt) is ast.Name and tgt.id == const_name and type(val) is ast.Tuple:
                return tuple(int(elt.value) for elt in val.elts)
            if type(tgt) is ast.Tuple and type(val) is ast.Tuple:
                for t_elt, v_elt in zip(tgt.elts, val.elts):
                    if type(t_elt) is ast.Name and t_elt.id == const_name and type(v_elt) is ast.Tuple:
                        return tuple(int(elt.value) for elt in v_elt.elts)
    raise AssertionError(f"{const_name} not found in {rel_parts}")


def test_strict_bucket_constants_match_worker_configs_via_ast() -> None:
    ns = load_registry_namespace(__name__="prefill_bucket_ast_test", Glm5=FakeQwen4ExpHost)
    glm53_buckets = _extract_worker_tuple_const(("rtp_llm", "tpu", "worker", "models", "glm53", "config.py"), "DEFAULT_PREFILL_TOKEN_BUCKETS")
    kimi_buckets = _extract_worker_tuple_const(("rtp_llm", "tpu", "worker", "models", "kimi", "config.py"), "DEFAULT_PREFILL_BUCKETS")
    q35_buckets = _extract_worker_tuple_const(("rtp_llm", "tpu", "worker", "models", "qwen35", "config.py"), "DEFAULT_PREFILL_TOKEN_BUCKETS")

    assert ns["TpuGlm53Model"]._default_prefill_token_buckets == glm53_buckets
    assert ns["TpuKimiModel"]._default_prefill_token_buckets == kimi_buckets
    assert ns["_TpuQwen35EngineMixin"]._default_prefill_token_buckets == q35_buckets
    assert ns["_TpuGlm5EngineMixin"]._default_prefill_token_buckets == (128, 256, 512, 1024, 2048, 4096)

    with EnvSandbox():
        tc.reset_active_tpu_config()
        for cls_name, exp in (("TpuGlm53Model", 8192), ("TpuKimiModel", 4096), ("TpuGlm5Model", 4096)):
            m = ns[cls_name].__new__(ns[cls_name])
            m.model_config = SimpleNamespace(
                attn_config=SimpleNamespace(kv_lora_rank=512, rope_head_dim=64),
                kv_cache_spec_descs=None,
            )
            m.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
            m.kv_cache_config = kv_cache_cfg()
            m.hw_kernel_config = None
            m._last_runner_state = {}
            assert m._proxy_extra_args().max_prefill_tokens == exp


def test_configure_engine_config_prefill_chunk_alignment_and_auto_enable() -> None:
    ns = load_registry_namespace(__name__="prefill_bucket_cfg_test", Glm5=FakeQwen4ExpHost)
    role_prefill = SimpleNamespace(name="PREFILL")
    role_decode = SimpleNamespace(name="DECODE")
    role_pdfusion = SimpleNamespace(name="PDFUSION")

    def _mk_engine(*, role=role_prefill, chunk: int = 0, use_bds: bool = False, pdf_mode: str = "", block: int = 1024, hw_buckets=None):
        fifo = SimpleNamespace(prefill_chunk_size=chunk, max_batch_tokens_size=0, max_context_batch_size=1, pdfusion_scheduler_mode=pdf_mode)
        rt = SimpleNamespace(fifo_scheduler_config=fifo, use_batch_decode_scheduler=use_bds)
        return SimpleNamespace(
            pd_sep_config=SimpleNamespace(role_type=role),
            runtime_config=rt,
            kv_cache_config=kv_cache_cfg(seq_size_per_block=block, kernel_seq_size_per_block=block, reuse_cache=False),
            hw_kernel_config=SimpleNamespace(generation_prefill_capture_token_buckets=hw_buckets),
            parallelism_config=tp1_parallel_cfg(role_type=role),
            sp_config=SimpleNamespace(type=None, model_type=None),
        )

    def _mk_model(*, max_seq: int = 32768, block: int = 1024, is_mm: bool = False, cap_layers=None):
        return SimpleNamespace(
            model_type="glm_53_tpu",
            max_seq_len=max_seq,
            attn_config=SimpleNamespace(tokens_per_block=block),
            hidden_state_capture_layer_ids=cap_layers,
            mm_model_config=SimpleNamespace(is_multimodal=is_mm),
        )

    with EnvSandbox():
        tc.reset_active_tpu_config()

        # 1. GLM-5.3 PREFILL with prefill_chunk_size=0 and max_seq_len=32768 auto-enables 8192 (exact multiple of block=1024).
        eng1, mc1 = _mk_engine(role=role_prefill, chunk=0, block=1024), _mk_model(max_seq=32768, block=1024)
        ns["TpuGlm53Model"].configure_engine_config(eng1, mc1)
        assert eng1.runtime_config.fifo_scheduler_config.prefill_chunk_size == 8192
        assert eng1.runtime_config.fifo_scheduler_config.prefill_chunk_size % 1024 == 0
        assert mc1._tpu_prefill_chunk_size == 8192 and mc1._tpu_max_prefill_tokens == 8192

        # 2. Explicit prefill_chunk_size > max bucket caps down and floor-aligns to block_sz.
        eng2, mc2 = _mk_engine(role=role_prefill, chunk=16384, block=1024, hw_buckets=[128, 5000]), _mk_model(max_seq=32768, block=1024)
        ns["TpuGlm53Model"].configure_engine_config(eng2, mc2)
        assert eng2.runtime_config.fifo_scheduler_config.prefill_chunk_size == 4096
        assert mc2._tpu_prefill_chunk_size == 4096 and mc2._tpu_max_prefill_tokens == 5000

        # 3. worker_init_fragment max_num_batched_tokens clamps cap.
        with EnvSandbox():
            cfg_mb = tc.TPUConfig()
            cfg_mb.worker_init_config = {"max_num_batched_tokens": 2048}
            tc.set_active_tpu_config(cfg_mb)
            try:
                eng3, mc3 = _mk_engine(role=role_prefill, chunk=0, block=1024), _mk_model(max_seq=32768, block=1024)
                ns["TpuGlm53Model"].configure_engine_config(eng3, mc3)
                assert eng3.runtime_config.fifo_scheduler_config.prefill_chunk_size == 2048
            finally:
                tc.reset_active_tpu_config()

        # 4. DECODE and MTP draft skip prefill chunk enabling.
        eng4, mc4 = _mk_engine(role=role_decode, chunk=0, block=1024), _mk_model(max_seq=32768, block=1024)
        ns["TpuGlm53Model"].configure_engine_config(eng4, mc4)
        assert eng4.runtime_config.fifo_scheduler_config.prefill_chunk_size == 0

        eng5, mc5 = _mk_engine(role=role_prefill, chunk=0, block=1024), _mk_model(max_seq=32768, block=1024)
        ns["TpuMtpDraftGlm53Model"].configure_engine_config(eng5, mc5)
        assert eng5.runtime_config.fifo_scheduler_config.prefill_chunk_size == 0

        # 5. Kimi auto-enables 4096.
        eng6, mc6 = _mk_engine(role=role_prefill, chunk=0, block=128), _mk_model(max_seq=16384, block=128)
        ns["TpuKimiModel"].configure_engine_config(eng6, mc6)
        assert eng6.runtime_config.fifo_scheduler_config.prefill_chunk_size == 4096

        # 6. Qwen3.5 PDFUSION keeps chunk_size=0 (so mixed scheduler default activates), but still caps > 8192 if explicitly set.
        eng7, mc7 = _mk_engine(role=role_pdfusion, chunk=0, block=16), _mk_model(max_seq=32768, block=16)
        mc7.model_type = "qwen_3_5_tpu"
        mc7.gen_num_per_cycle = 1
        ns["TpuQwen35MoeModel"].configure_engine_config(eng7, mc7)
        assert eng7.runtime_config.fifo_scheduler_config.pdfusion_scheduler_mode == "mixed"
        assert eng7.runtime_config.fifo_scheduler_config.prefill_chunk_size == 0

        eng8, mc8 = _mk_engine(role=role_prefill, chunk=16384, block=16), _mk_model(max_seq=32768, block=16)
        mc8.model_type = "qwen_3_5_tpu"
        ns["TpuQwen35MoeModel"].configure_engine_config(eng8, mc8)
        assert eng8.runtime_config.fifo_scheduler_config.prefill_chunk_size == 8192


def test_preflight_fail_closed_and_minimal_manifest_num_hidden_layers(tmp_path: Path) -> None:
    spawn_calls = []
    ns = load_registry_namespace(
        __name__="prefill_preflight_test",
        Glm5=FakeQwen4ExpHost,
        _spawn_enabled=lambda: True,
        _ensure_worker=lambda *a, **k: spawn_calls.append((a, k)) or SimpleNamespace(host="127.0.0.1", port=9001, spawned=True, pid=1),
    )

    # Reviewer minor #1: base.py _ckpt_num_hidden_layers supports both num_hidden_layers and num_layers in tpu_engine_minimal.json.
    d_nhl = tmp_path / "min_nhl"
    d_nhl.mkdir()
    (d_nhl / "tpu_engine_minimal.json").write_text(json.dumps({"num_hidden_layers": 74}), encoding="utf-8")
    assert ns["_ckpt_num_hidden_layers"](str(d_nhl)) == 74

    d_nl = tmp_path / "min_nl"
    d_nl.mkdir()
    (d_nl / "tpu_engine_minimal.json").write_text(json.dumps({"num_layers": 32}), encoding="utf-8")
    assert ns["_ckpt_num_hidden_layers"](str(d_nl)) == 32

    m = ns["TpuGlm53Model"].__new__(ns["TpuGlm53Model"])
    m.custom_module = m.model_weights_loader = m.py_eplb = m.weight = None
    m.fmha_config = m.hw_kernel_config = m.sp_config = None
    m._init_custom_module = lambda: None
    m.create_model_loader = lambda: SimpleNamespace(_py_eplb=None)
    m._load = lambda _d: None
    m._validate_worker_geometry = lambda: None

    with EnvSandbox():
        tc.reset_active_tpu_config()
        m.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
        m.kv_cache_config = kv_cache_cfg(reuse_cache=True, enable_memory_cache=True)

        # Case 1: max_seq_len=32768 with chunk_size=0 fails closed BEFORE spawn.
        m.model_config = SimpleNamespace(model_type="glm_53_tpu", ckpt_path=str(d_nhl), num_layers=74, max_seq_len=32768, gen_num_per_cycle=1, is_mtp=False, kv_cache_spec_descs=None, _tpu_prefill_chunk_size=0)
        with pytest.raises(ValueError, match="without chunked prefill"):
            m.load(skip_python_model=True)
        assert len(spawn_calls) == 0

        # Case 2: chunk_size=16384 (> max bucket 8192) fails closed BEFORE spawn.
        m.model_config._tpu_prefill_chunk_size = 16384
        with pytest.raises(ValueError, match="exceeds max"):
            m.load(skip_python_model=True)
        assert len(spawn_calls) == 0

        # Case 3: DECODE role skips prefill bucket gate even when chunk_size=0.
        m.parallelism_config = tp1_parallel_cfg(role_type="DECODE")
        m.model_config._tpu_prefill_chunk_size = 0
        m.load(skip_python_model=True)
        assert len(spawn_calls) == 1


def test_glm53_effective_default_prefill_buckets_isolated_registry_imports() -> None:
    from _ast_util import base_face_namespace, exec_nodes
    reg_p = _PUBLIC / "rtp_llm" / "tpu" / "engine" / "models" / "registry.py"
    base_ns = base_face_namespace(Glm5=FakeQwen4ExpHost)
    exec_nodes(_PUBLIC / "rtp_llm" / "tpu" / "engine" / "models" / "base.py", base_ns, skip_register_calls=True)
    imp_base = {a.name for n in ast.parse(reg_p.read_text(encoding="utf-8")).body if type(n) is ast.ImportFrom and n.module == "base" for a in n.names}
    reg_ns = {**base_face_namespace(**{k: object for k in ("DeepSeekV2", "DeepSeekV41", "KimiLinear", "QwenV3", "Qwen35Dense", "Qwen35Moe", "Qwen35MoeMTP", "Qwen4Exp", "Qwen4ExpMTP", "TpuDsparkDraftDsv41Weight", "TpuDsv32Weight", "TpuDsv41Weight", "TpuGlm53Weight", "TpuGlm5Weight", "TpuKimiWeight", "TpuQwen35Weight", "TpuQwen38Weight", "TpuQwen3Weight")}, Glm5=FakeQwen4ExpHost), **{k: base_ns[k] for k in imp_base}}
    exec_nodes(reg_p, reg_ns, skip_register_calls=True)
    fn = reg_ns["TpuGlm53Model"]._effective_default_prefill_buckets
    pc = lambda c: SimpleNamespace(prefill_cp_config=SimpleNamespace(prefill_cp_size=c), tp_size=1, dp_size=1, pp_size=1, world_size=1)
    assert fn()[-1] == 8192 and fn(pc(16), SimpleNamespace(max_seq_len=16384))[-1] == 16384 and fn(pc(32), SimpleNamespace(max_seq_len=32768))[-1] == 32768
