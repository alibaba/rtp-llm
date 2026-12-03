# -*- coding: utf-8 -*-
"""Unit tests for Qwen3.5 PD prefix cache, Memory+Disk KV, ssm_state_dtype handshake, and layer-scoped kv_copy."""

from __future__ import annotations

import ast
import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from _ast_util import load_registry_namespace, load_torch_proxy_class
from _fakes import (
    EnvSandbox,
    FakeWorkerClient,
    kv_cache_cfg,
    make_proxy_stub,
    start_loopback_worker_server,
    tp1_model_cfg,
    tp1_parallel_cfg,
)
from rtp_llm.tpu.engine.config import tpu_config as tpu_cfg_mod
from rtp_llm.tpu.engine.proxy.kv_sync import NativePdBridge, install_engine_pd_seam, rpa_packed_block_bytes
from rtp_llm.tpu.engine.proxy.parallel import configure_bridge
from rtp_llm.tpu.worker.server import RunnerBase


class _FakeQwen35Host:
    @classmethod
    def configure_engine_config(cls, engine_config, model_config):
        del engine_config, model_config

    @classmethod
    def _post_build_model_config(cls, model_config):
        del model_config


def _mk_q35_face(
    ns,
    *,
    dense: bool = False,
    draft: bool = False,
    role: str = "PREFILL",
    tp_size: int = 1,
    reuse: bool = True,
    mem: bool = True,
    disk: bool = True,
    ssm_dt: str = "TYPE_BF16",
    conv_dt: str = "TYPE_BF16",
    kv_ssm_dt: str = "auto",
    ckpt_path: str = "",
):
    cls = ns["TpuMtpDraftQwen35Model"] if draft else (ns["TpuQwen35DenseModel"] if dense else ns["TpuQwen35MoeModel"])
    obj = object.__new__(cls)
    hat = [SimpleNamespace(name="LINEAR"), SimpleNamespace(name="LINEAR"), SimpleNamespace(name="LINEAR"), SimpleNamespace(name="NONE")]
    descs = [
        [SimpleNamespace(tag="linear", cache_type="LINEAR")],
        [SimpleNamespace(tag="linear", cache_type="LINEAR")],
        [SimpleNamespace(tag="linear", cache_type="LINEAR")],
        [SimpleNamespace(tag="full", cache_type="MHA")],
    ]
    obj.model_config = SimpleNamespace(
        model_type=("qwen_3_5_tpu_mtp" if draft else ("qwen_3_5_dense_tpu" if dense else "qwen_3_5_tpu")),
        ckpt_path=ckpt_path,
        num_layers=4,
        hidden_size=64,
        vocab_size=128,
        tie_word_embeddings=False,
        gen_num_per_cycle=1,
        num_nextn_predict_layers=0,
        capture_aux_hidden_layer_ids=[],
        data_type="bfloat16",
        attn_config=SimpleNamespace(head_num=4, kv_head_num=2, size_per_head=128, tokens_per_block=16, kernel_tokens_per_block=16),
        linear_attention_config=SimpleNamespace(
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=64,
            linear_value_head_dim=64,
            linear_conv_kernel_dim=4,
            ssm_state_dtype=ssm_dt,
            conv_state_dtype=conv_dt,
        ),
        hybrid_attention_config=SimpleNamespace(hybrid_attention_types=hat),
        kv_cache_spec_descs=descs,
    )
    obj.parallelism_config = tp1_parallel_cfg(tp_size=tp_size, role_type=role)
    obj.kv_cache_config = kv_cache_cfg(
        seq_size_per_block=16,
        kernel_seq_size_per_block=16,
        test_block_num=32,
        linear_pool_blocks=16,
        memory_cache_size_mb=64 if mem else 0,
        disk_cache_paths="/tmp/q35_disk" if disk else "",
        reuse_cache=reuse,
        enable_memory_cache=mem,
        enable_disk_cache=disk,
        ssm_state_dtype=kv_ssm_dt,
    )
    obj.hw_kernel_config = None
    obj.fmha_config = None
    obj.sp_config = None
    obj.weight = None
    obj.max_generate_batch_size = 8
    obj._last_runner_state = None
    obj._qwen35_config_json = (
        {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"], "text_config": {"hidden_size": 64, "mtp_num_hidden_layers": 1}}
        if draft
        else None
    )
    return obj


def _mk_hybrid_cache(*, cap_lin: int = 8, cap_full: int = 16, n_lin: int = 3, lin_bytes: int = 39936, page: int = 16, kvh: int = 2, hd: int = 128):
    lin_t = [torch.zeros((cap_lin, lin_bytes), dtype=torch.uint8) for _ in range(n_lin)]
    full_t = torch.zeros((cap_full, 2, kvh, page, hd), dtype=torch.bfloat16)

    def _get(lid: int):
        if lid < n_lin:
            return [SimpleNamespace(tag="linear", kv_cache_base=lin_t[lid], kv_scale_base=None, index=lid)]
        return [SimpleNamespace(tag="full", kv_cache_base=full_t, kv_scale_base=None, index=lid)]

    return SimpleNamespace(
        layer_count=n_lin + 1,
        linear=lin_t,
        full=full_t,
        get_layer_cache_groups=_get,
        get_seq_size_per_block=lambda t="": 1 if t == "linear" else page,
    )


def test_qwen35_preflight_and_configure_bridge_prefix_cache() -> None:
    ns = load_registry_namespace(__name__="qwen35_preflight_test", Qwen35Moe=_FakeQwen35Host, Qwen35Dense=_FakeQwen35Host)
    exp_full = rpa_packed_block_bytes(16, 2, 128, 2)
    exp_lin_bf16 = (4 * 64 * 64) * 2 + (3 * (2 * 2 * 64 + 4 * 64)) * 2
    for dense in (False, True):
        for role in ("PREFILL", "DECODE", "PDFUSION"):
            face = _mk_q35_face(ns, dense=dense, role=role)
            face._preflight_before_worker_spawn()
            ex_args = face._proxy_extra_args()
            assert ex_args.supports_pd_prefix_cache is True and ex_args.max_prefill_tokens == 8192
            assert ex_args.native_pd is not None
            assert ex_args.native_pd.native_pd_tags == ("linear", "full")
            assert ex_args.native_pd.native_pd_expected_block_bytes == {"full": exp_full, "linear": exp_lin_bf16}
            proxy = SimpleNamespace(
                supports_pd_prefix_cache=ex_args.supports_pd_prefix_cache,
                _tp_size=1,
                _tp_rank=0,
                _tp_root_rank=0,
                _dp_size=1,
                _ep_size=1,
                _pp_size=1,
                _cp_size=1,
                _world_size=1,
                _world_rank=0,
            )
            br = NativePdBridge(("127.0.0.1", 1), client=FakeWorkerClient())
            mcfg = tp1_model_cfg(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True)
            mcfg.py_model = proxy
            configure_bridge(br, mcfg, role)
            assert br.enabled is (role in ("PREFILL", "DECODE"))

        tp2_face = _mk_q35_face(ns, dense=dense, role="PREFILL", tp_size=2)
        with pytest.raises(ValueError, match="under TP"):
            tp2_face._preflight_before_worker_spawn()

    with EnvSandbox(TPU_ENGINE_CONFIG='{"pd_spec_draft": true}'):
        tpu_cfg_mod.reset_active_tpu_config()
        for role in ("PREFILL", "DECODE", "PDFUSION"):
            draft_face = _mk_q35_face(ns, draft=True, role=role, ckpt_path="/tmp/draft")
            assert draft_face._supports_draft_pd_prefix_cache is True
            draft_face._preflight_before_worker_spawn()
            ex_d = draft_face._draft_proxy_extra_args(draft_face._resolve_mtp_spec())
            assert ex_d.supports_pd_prefix_cache is True and ex_d.kv_cache_tag == "full"
            assert ex_d.native_pd is not None and ex_d.native_pd.native_pd_tag_map == {"full": "draft_kv", "default": "draft_kv"}

    invalid_kv_dt = _mk_q35_face(ns, ssm_dt="TYPE_FP32", conv_dt="TYPE_BF16", kv_ssm_dt="TYPE_INVALID")
    assert invalid_kv_dt._qwen35_linear_dtypes() == ("float32", "bfloat16")


def test_qwen35_ssm_state_dtype_worker_init_handshake_and_byte_validation() -> None:
    captured_init = []
    ns = load_registry_namespace(
        __name__="qwen35_dtype_handshake_test",
        Qwen35Moe=_FakeQwen35Host,
        Qwen35Dense=_FakeQwen35Host,
        _spawn_enabled=lambda: True,
        _ensure_worker=lambda ckpt, **kw: captured_init.append(dict(kw.get("extra_init_config") or {})) or SimpleNamespace(host="127.0.0.1", port=9790, spawned=True, pid=1),
    )

    prev_active = tpu_cfg_mod._CONFIG_STATE.active
    prev_env = os.environ.get(tpu_cfg_mod.TPU_WORKER_INIT_CONFIG_ENV)
    try:
        tpu_cfg_mod._CONFIG_STATE.active = None
        os.environ.pop(tpu_cfg_mod.TPU_WORKER_INIT_CONFIG_ENV, None)
        face_bf16 = _mk_q35_face(ns, ssm_dt="TYPE_BF16", conv_dt="TYPE_BF16")
        face_bf16._ensure_worker_ready()
        assert captured_init[-1]["ssm_state_dtype"] == "bfloat16" and captured_init[-1]["conv_state_dtype"] == "bfloat16"
        assert tpu_cfg_mod.TPU_WORKER_INIT_CONFIG_ENV not in os.environ

        cfg_obj = tpu_cfg_mod.TPUConfig()
        tpu_cfg_mod._CONFIG_STATE.active = cfg_obj
        face_fp32 = _mk_q35_face(ns, ssm_dt="TYPE_FP32", conv_dt="TYPE_BF16")
        face_fp32._ensure_worker_ready()
        assert captured_init[-1]["ssm_state_dtype"] == "float32" and captured_init[-1]["conv_state_dtype"] == "bfloat16"
        assert cfg_obj.worker_init_config == {}
    finally:
        tpu_cfg_mod._CONFIG_STATE.active = prev_active
        if prev_env is None:
            os.environ.pop(tpu_cfg_mod.TPU_WORKER_INIT_CONFIG_ENV, None)
        else:
            os.environ[tpu_cfg_mod.TPU_WORKER_INIT_CONFIG_ENV] = prev_env

    base_state = {
        "runner": "qwen35_runner",
        "weights_ready": True,
        "mtp_enabled": False,
        "pools": {
            "gdn_state": {"slots": 16, "bytes": 1024, "ssm_state_dtype": "bf16", "conv_state_dtype": "bfloat16"},
            "full_attn_kv": {"num_blocks": 64, "page_tokens": 16},
        },
        "config": {"num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 128, "tie_word_embeddings": False, "moe": {"is_moe": True}},
    }
    face_chk = _mk_q35_face(ns, ssm_dt="TYPE_BF16", conv_dt="TYPE_BF16")
    face_chk._check_worker_runner_state(base_state)
    bad_state = {**base_state, "pools": {**base_state["pools"], "gdn_state": {"slots": 16, "bytes": 1024, "ssm_state_dtype": "float32", "conv_state_dtype": "bfloat16"}}}
    with pytest.raises(RuntimeError, match="ssm_state_dtype"):
        face_chk._check_worker_runner_state(bad_state)

    proxy_cls = load_torch_proxy_class()
    q35_proxy_cls = ns["TpuQwen35ProxyModel"]
    assert q35_proxy_cls.supports_mixed_pd_step is True and q35_proxy_cls.supports_layer_scoped_kv_copy is True
    exp_bytes = face_chk._qwen35_expected_block_bytes()
    assert exp_bytes is not None
    br = NativePdBridge(("127.0.0.1", 1), client=FakeWorkerClient())
    m_br = tp1_model_cfg(reuse_cache=True)
    m_br.py_model = SimpleNamespace(supports_pd_prefix_cache=True)
    br.configure(m_br, "PREFILL")
    px = make_proxy_stub(
        proxy_cls,
        bridge=br,
        kv_tag="full",
        _kv_cache_head_dim=128,
        _native_pd_tags=("linear", "full"),
        _native_pd_expected_block_bytes=exp_bytes,
    )
    ok_cache = _mk_hybrid_cache(lin_bytes=exp_bytes["linear"])
    assert px.initialize(SimpleNamespace(kv_cache=ok_cache, is_speculative=False)) is True
    drift_cache = _mk_hybrid_cache(lin_bytes=exp_bytes["linear"] + 16)
    with pytest.raises(RuntimeError, match="byte mismatch"):
        px.initialize(SimpleNamespace(kv_cache=drift_cache, is_speculative=False))


def test_qwen35_native_pd_hybrid_export_import_roundtrip() -> None:
    ns = load_registry_namespace(__name__="qwen35_roundtrip_test", Qwen35Moe=_FakeQwen35Host, Qwen35Dense=_FakeQwen35Host)
    face = _mk_q35_face(ns, role="PDFUSION")
    est = ns["_estimate_host_kv_bytes"](face.model_config, face.kv_cache_config, face.parallelism_config)
    # 3 linear layers * ((4*64*64*4) + (3*512*2)) * 16 linear_pool_blocks + 1 full layer * (2*16*2*128*2) * 32 test_block_num + 64 MiB
    exp_lin_b = (4 * 64 * 64 * 4) + (3 * (2 * 2 * 64 + 4 * 64) * 2)
    exp_est = 64 * 1024 * 1024 + 3 * exp_lin_b * 16 + (2 * 16 * 2 * 128 * 2) * 32
    assert est == exp_est

    lin_bytes, page = 256, 4
    full_blk_bytes = rpa_packed_block_bytes(page, 2, 128, 2)

    class _HybridWireRunner(RunnerBase):
        accepts_kv_tag = True
        supports_kv_wire = True

        def __init__(self, fill: int) -> None:
            super().__init__({})
            self.lin = {l: torch.full((8, lin_bytes), fill, dtype=torch.uint8) for l in (0, 1)}
            self.full = torch.full((16, page, 2, 2, 128), float(fill), dtype=torch.bfloat16)

        def kv_wait_ready(self, layers=None, *, tag=None) -> None:
            del layers, tag

        def kv_layers(self, tag=None):
            del tag
            return None

        def kv_read(self, blocks, layers=None, tag=None):
            if str(tag or "").startswith("linear"):
                return b"".join(bytes(self.lin[int(l)][int(b)].numpy().tobytes()) for l in (layers or [0, 1]) for b in blocks)
            raw = self.full[torch.tensor(blocks, dtype=torch.long)].permute(0, 1, 3, 2, 4).contiguous().view(torch.uint16)
            return bytes(raw.numpy().tobytes())

        def kv_write(self, blocks, layers, payload, tag=None):
            mv = memoryview(payload)
            if str(tag or "").startswith("linear"):
                pos = 0
                for l in (layers or [0, 1]):
                    for b in blocks:
                        self.lin[int(l)][int(b)] = torch.frombuffer(bytearray(mv[pos : pos + lin_bytes]), dtype=torch.uint8)
                        pos += lin_bytes
                return len(mv)
            arr = torch.frombuffer(bytearray(mv), dtype=torch.uint16).reshape(len(blocks), page, 2, 2, 128).permute(0, 1, 3, 2, 4).contiguous().view(torch.bfloat16)
            self.full[torch.tensor(blocks, dtype=torch.long)] = arr
            return len(mv)

    @contextlib.contextmanager
    def _pair():
        r1, r2 = _HybridWireRunner(fill=3), _HybridWireRunner(fill=0)
        s1, t1, p1 = start_loopback_worker_server(lambda _cfg=None: r1)
        s2, t2, p2 = start_loopback_worker_server(lambda _cfg=None: r2)
        s1._runner, s2._runner = r1, r2
        try:
            yield p1, p2, r1, r2
        finally:
            for s, t in ((s1, t1), (s2, t2)):
                s.shutdown()
                t.join(timeout=2.0)

    proxy_cls = load_torch_proxy_class()
    with _pair() as (p1, p2, r1, r2):
        for b in (1, 3):
            for l in (0, 1):
                r1.lin[l][b] = torch.arange(lin_bytes, dtype=torch.int32).add(b + l).remainder(251).to(torch.uint8)
        for b in (2, 5):
            r1.full[b] = torch.full((page, 2, 2, 128), float(b * 2 + 1), dtype=torch.bfloat16)

        for role in ("PDFUSION", "PREFILL"):
            m_ok = tp1_model_cfg(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True)
            m_ok.py_model = SimpleNamespace(supports_pd_prefix_cache=True)
            br1 = NativePdBridge(("127.0.0.1", p1))
            br1.configure(m_ok, role)
            px1 = make_proxy_stub(proxy_cls, addr=("127.0.0.1", p1), bridge=br1, page_size=page, kv_tag="full", _kv_cache_head_dim=128, _native_pd_tags=("linear", "full"))
            px1.kv_cache = _mk_hybrid_cache(cap_lin=8, cap_full=16, n_lin=2, lin_bytes=lin_bytes, page=page)
            px1.on_kv_cache_export(99, {"linear": [1, 3], "full": [2, 5]}, 10000)

            br2 = NativePdBridge(("127.0.0.1", p2))
            br2.configure(m_ok, role)
            px2 = make_proxy_stub(proxy_cls, addr=("127.0.0.1", p2), bridge=br2, page_size=page, kv_tag="full", _kv_cache_head_dim=128, _native_pd_tags=("linear", "full"))
            px2.kv_cache = _mk_hybrid_cache(cap_lin=8, cap_full=16, n_lin=2, lin_bytes=lin_bytes, page=page)
            for l in (0, 1):
                px2.kv_cache.linear[l].copy_(px1.kv_cache.linear[l])
            px2.kv_cache.full.copy_(px1.kv_cache.full)
            px2.on_kv_cache_loaded(99, {"linear": [1, 3], "full": [2, 5]}, 10000)
            for b in (1, 3):
                for l in (0, 1):
                    assert torch.equal(r2.lin[l][b], r1.lin[l][b])
            for b in (2, 5):
                assert torch.equal(r2.full[b], r1.full[b])
            # Partial-group export & load
            px1.on_kv_cache_export(100, {"full": [2]}, 10000)
            px1.on_kv_cache_export(101, {"linear": [3]}, 10000)
            px2.on_kv_cache_loaded(100, {"full": [2]}, 10000)
            px2.on_kv_cache_loaded(101, {"linear": [3]}, 10000)
            assert full_blk_bytes > 0

        # DECODE skips local-cache export (0 kv_read RPCs) while import_loaded remains active.
        m_dec = tp1_model_cfg(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True)
        m_dec.py_model = SimpleNamespace(supports_pd_prefix_cache=True)
        br_dec = NativePdBridge(("127.0.0.1", p1))
        br_dec.configure(m_dec, "DECODE")
        px_dec = make_proxy_stub(proxy_cls, addr=("127.0.0.1", p1), bridge=br_dec, page_size=page, kv_tag="full", _kv_cache_head_dim=128, _native_pd_tags=("linear", "full"))
        px_dec.kv_cache = _mk_hybrid_cache(cap_lin=8, cap_full=16, n_lin=2, lin_bytes=lin_bytes, page=page)
        assert br_dec.export_local_cache(px_dec.kv_cache, 99, {"linear": [1, 3], "full": [2, 5]}, 10000, tags=("linear", "full")) == 0
        assert torch.all(px_dec.kv_cache.full == 0)


def test_qwen35_on_kv_cache_copy_hybrid_distinct_and_partial_group() -> None:
    proxy_cls = load_torch_proxy_class()
    calls = []

    class _Client:
        def kv_copy(self, src, dst, layers=None):
            calls.append((list(src), list(dst), None if layers is None else list(layers)))
            return {"copied_blocks": len(src), "completed": True}

    def _mk_px(*, layer_scoped: bool):
        px = make_proxy_stub(proxy_cls, client=_Client(), kv_tag="full", _kv_cache_head_dim=128, _native_pd_tags=("linear", "full"))
        px.kv_cache = _mk_hybrid_cache(cap_lin=8, cap_full=16, n_lin=3, lin_bytes=128, page=4)
        px.supports_layer_scoped_kv_copy = layer_scoped
        px._kv_copy_mirror_skip_reason = None
        px._tp_group = None
        px._tp_root_rank = 0
        return px

    px35 = _mk_px(layer_scoped=True)
    # Distinct (src, dst) across linear and full -> 2 layer-scoped calls
    px35.on_kv_cache_copy(torch.tensor([[0, 1, 3], [1, 2, 7]], dtype=torch.int32), ["linear", "full"])
    assert calls == [([1], [3], [0, 1, 2]), ([2], [7], [3])]

    calls.clear()
    # Partial-group (full only) -> 1 layer-scoped call
    px35.on_kv_cache_copy(torch.tensor([[1, 4, 9]], dtype=torch.int32), ["linear", "full"])
    assert calls == [([4], [9], [3])]

    calls.clear()
    # Single-tag subset when ntags=("linear", "full") -> scoped to [3]
    px35.on_kv_cache_copy(torch.tensor([[0, 4, 9]], dtype=torch.int32), ["full"])
    assert calls == [([4], [9], [3])]

    calls.clear()
    # Identical across both groups -> exact 2-arg tagless call (layers=None)
    px35.on_kv_cache_copy(torch.tensor([[0, 1, 2], [1, 1, 2]], dtype=torch.int32), ["linear", "full"])
    assert calls == [([1], [2], None)]

    # Guards still reject bad index / OOB / duplicate dst
    for bad in (
        torch.tensor([[2, 1, 2]], dtype=torch.int32),
        torch.tensor([[0, 1, 8]], dtype=torch.int32),
        torch.tensor([[1, 1, 2], [1, 3, 2]], dtype=torch.int32),
    ):
        with pytest.raises(ValueError):
            px35.on_kv_cache_copy(bad, ["linear", "full"])

    # Non-opted-in TpuProxyModel preserves exact rejection on distinct, partial-group, and single-tag subset
    px_base = _mk_px(layer_scoped=False)
    with pytest.raises(ValueError, match="distinct"):
        px_base.on_kv_cache_copy(torch.tensor([[0, 1, 3], [1, 2, 7]], dtype=torch.int32), ["linear", "full"])
    with pytest.raises(ValueError, match="partial-group"):
        px_base.on_kv_cache_copy(torch.tensor([[1, 4, 9]], dtype=torch.int32), ["linear", "full"])
    with pytest.raises(ValueError, match="tagless"):
        px_base.on_kv_cache_copy(torch.tensor([[0, 4, 9]], dtype=torch.int32), ["full"])


def test_qwen35_unpack_wire_chunk_rejects_truncated_opaque_payload() -> None:
    from rtp_llm.tpu.engine.proxy.kv_sync import LayerViewEntry, LAYOUT_OPAQUE, unpack_wire_chunk

    buf = torch.zeros((4, 128), dtype=torch.uint8)
    entry = LayerViewEntry(0, buf, None, LAYOUT_OPAQUE, 128, 0, expected_block_bytes=128)
    with pytest.raises(RuntimeError, match="invalid byte count"):
        unpack_wire_chunk(entry, [1], b"\x01" * 96)
    unpack_wire_chunk(entry, [1], b"\x02" * 128)
    assert torch.equal(buf[1], torch.full((128,), 2, dtype=torch.uint8))

    class _TruncReader:
        def send_request(self, method, params, timeout=None):
            del params, timeout
            if method == "kv_read":
                return b"\x03" * 96
            return {}

    br = NativePdBridge(("127.0.0.1", 1), client=_TruncReader())
    m_cfg = tp1_model_cfg(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True)
    m_cfg.py_model = SimpleNamespace(supports_pd_prefix_cache=True)
    br.configure(m_cfg, "PREFILL")
    px = make_proxy_stub(
        load_torch_proxy_class(),
        bridge=br,
        kv_tag="full",
        _kv_cache_head_dim=128,
        _native_pd_tags=("linear", "full"),
        _native_pd_expected_block_bytes={"linear": 128, "full": rpa_packed_block_bytes(16, 2, 128, 2)},
    )
    px.kv_cache = _mk_hybrid_cache(cap_lin=4, cap_full=4, n_lin=1, lin_bytes=128, page=16)
    with pytest.raises(RuntimeError, match="invalid byte count"):
        px.on_kv_cache_export(77, {"linear": [1]}, 10000)


def _extract_return_dict_keys(rel_parts: tuple[str, ...], cls_name: str, method_name: str) -> set[str]:
    src = Path(__file__).resolve().parents[4].joinpath(*rel_parts).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if type(node) is ast.ClassDef and node.name == cls_name:
            for item in node.body:
                if type(item) is ast.FunctionDef and item.name == method_name:
                    for sub in ast.walk(item):
                        if type(sub) is ast.Return and type(sub.value) is ast.Dict:
                            return {k.value for k in sub.value.keys if type(k) is ast.Constant and type(k.value) is str}
    raise AssertionError(f"{cls_name}.{method_name} return dict not found in {rel_parts}")


def test_qwen35_real_worker_state_schema_handshake_target_60l_and_mtp_draft() -> None:
    ns = load_registry_namespace(__name__="qwen35_real_schema_hs_test", Qwen35Moe=_FakeQwen35Host, Qwen35Dense=_FakeQwen35Host)

    # Verify via AST against L3 worker config/pools sources (without importing L3) that our payload matches exact keys.
    cfg_summary_keys = _extract_return_dict_keys(("rtp_llm", "tpu", "worker", "models", "qwen35", "config.py"), "Qwen35Config", "summary")
    lt_keys = _extract_return_dict_keys(("rtp_llm", "tpu", "worker", "models", "qwen35", "config.py"), "Qwen35Config", "kv_layers_table")
    kv_summary_keys = _extract_return_dict_keys(("rtp_llm", "tpu", "worker", "models", "qwen35", "pools.py"), "SpmdKvPool", "state_summary")
    par_summary_keys = _extract_return_dict_keys(("rtp_llm", "tpu", "worker", "runtime", "spmd_mesh.py"), "ParallelModeConfig", "summary")
    assert {"num_hidden_layers", "hidden_size", "vocab_size", "tie_word_embeddings", "layer_table", "full_attn_geometry", "gdn_geometry", "moe", "mtp"} <= cfg_summary_keys
    assert lt_keys == {"gdn_layers", "full_attn_layers"}
    assert kv_summary_keys == {"shape", "kv_bits", "num_blocks", "page_tokens", "pages_per_rank", "kv_shards", "tp_size", "layout"}
    assert {"prefill_parallel_mode", "decode_parallel_mode", "pp_size", "pp_rank", "stage_devices_count", "cp_size", "dp_size", "tp_size", "ep_size", "kv_pool_layout"} <= par_summary_keys

    # Build 60-layer think-0522-fp8-ma09-like engine model (45 linear + 15 full_attn, head_dim=256, kvh=2, page=16).
    n_layers, gdn_idx, full_idx = 60, [i for i in range(60) if (i + 1) % 4 != 0], [i for i in range(60) if (i + 1) % 4 == 0]
    hat = [SimpleNamespace(name=("NONE" if (i + 1) % 4 == 0 else "LINEAR")) for i in range(n_layers)]
    descs = [[SimpleNamespace(tag=("full" if (i + 1) % 4 == 0 else "linear"), cache_type=("MHA" if (i + 1) % 4 == 0 else "LINEAR"))] for i in range(n_layers)]

    def _mk_60l(*, dense: bool = False, draft: bool = False, tp_size: int = 1, dp_size: int = 1, cp_size: int = 1):
        cls = ns["TpuMtpDraftQwen35Model"] if draft else (ns["TpuQwen35DenseModel"] if dense else ns["TpuQwen35MoeModel"])
        obj = object.__new__(cls)
        obj.model_config = SimpleNamespace(
            model_type=("qwen_3_5_tpu_mtp" if draft else ("qwen_3_5_dense_tpu" if dense else "qwen_3_5_tpu")),
            ckpt_path="",
            num_layers=n_layers,
            hidden_size=2048,
            vocab_size=248320,
            tie_word_embeddings=False,
            gen_num_per_cycle=(2 if draft else 1),
            num_nextn_predict_layers=(1 if draft else 0),
            capture_aux_hidden_layer_ids=[],
            data_type="bfloat16",
            attn_config=SimpleNamespace(head_num=16, kv_head_num=2, size_per_head=256, tokens_per_block=16, kernel_tokens_per_block=16),
            linear_attention_config=SimpleNamespace(
                linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
                linear_conv_kernel_dim=4, ssm_state_dtype="TYPE_BF16", conv_state_dtype="TYPE_BF16",
            ),
            hybrid_attention_config=SimpleNamespace(hybrid_attention_types=hat),
            kv_cache_spec_descs=descs,
        )
        cp_cfg = SimpleNamespace(prefill_cp_size=cp_size) if cp_size > 1 else None
        obj.parallelism_config = tp1_parallel_cfg(tp_size=tp_size, dp_size=dp_size, prefill_cp_config=cp_cfg, role_type="PREFILL")
        obj.kv_cache_config = kv_cache_cfg(seq_size_per_block=16, kernel_seq_size_per_block=16, test_block_num=32, linear_pool_blocks=16, ssm_state_dtype="bfloat16")
        obj.hw_kernel_config = obj.fmha_config = obj.sp_config = obj.weight = obj._last_runner_state = None
        obj.max_generate_batch_size = 8
        obj._qwen35_config_json = (
            {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"], "text_config": {"hidden_size": 2048, "mtp_num_hidden_layers": 1}}
            if draft else None
        )
        return obj

    def _real_worker_state(*, dense: bool = False, mtp: bool = False, kv_shards: int = 1, tp_size: int = 1, gdn_list=None, full_list=None):
        ppr = 64 // kv_shards
        nkv_loc = max(1, 2 // tp_size) if 2 >= tp_size else 1
        return {
            "runner": "qwen35_runner",
            "page_size": 16,
            "weights_ready": True,
            "layers": list(range(n_layers)),
            "stage_first": True,
            "stage_last": True,
            "pp_size": 1,
            "pp_rank": 0,
            "tp_size": tp_size,
            "cp_size": kv_shards if kv_shards > 1 else 1,
            "dp_size": 1,
            "ep_size": max(tp_size, kv_shards),
            "plan_ready": True,
            "mtp_enabled": mtp,
            "reuse_cache": True,
            "parallel": {
                "prefill_parallel_mode": ("cp_ep" if kv_shards > 1 else ("tp_ep" if tp_size > 1 else "single")),
                "decode_parallel_mode": ("tp_ep" if tp_size > 1 else "single"),
                "pp_size": 1, "pp_rank": 0, "stage_devices_count": max(tp_size, kv_shards),
                "cp_size": kv_shards if kv_shards > 1 else 1, "dp_size": 1,
                "tp_size": tp_size, "ep_size": max(tp_size, kv_shards),
                "kv_pool_layout": ("page_sharded" if kv_shards > 1 else ("head_sharded" if tp_size > 1 else "single")),
                "legacy_source": "explicit",
            },
            "pools": {
                "gdn_state": {"slots": 16, "bytes": 1024, "ssm_state_dtype": "bfloat16", "conv_state_dtype": "bfloat16"},
                "full_attn_kv": {"num_blocks": 64, "page_tokens": 16},
                **({"draft_kv": {"num_blocks": 16, "page_tokens": 16}} if mtp else {}),
            },
            "config": {
                "model_type": ("qwen3_5" if dense else "qwen3_5_moe"),
                "text_model_type": ("qwen3_5_text" if dense else "qwen3_5_moe_text"),
                "num_hidden_layers": n_layers,
                "hidden_size": 2048,
                "vocab_size": 248320,
                "tie_word_embeddings": False,
                "layer_table": {
                    "gdn_layers": (list(gdn_idx) if gdn_list is None else gdn_list),
                    "full_attn_layers": (list(full_idx) if full_list is None else full_list),
                },
                "full_attn_geometry": {"num_heads": 16, "num_kv_heads": 2, "head_dim": 256},
                "gdn_geometry": {"key_heads": 16, "value_heads": 32, "key_head_dim": 128, "value_head_dim": 128, "conv_kernel": 4},
                "moe": {"is_moe": (not dense), "num_experts": (0 if dense else 256), "topk": (0 if dense else 8), "moe_inter": (0 if dense else 512), "shared_inter": (0 if dense else 512)},
                "mtp": {"num_layers": (1 if mtp else 0)},
            },
            "kv_pool": {
                "shape": [ppr, 16, nkv_loc, 2, 256], "kv_bits": 16, "num_blocks": 64, "page_tokens": 16,
                "pages_per_rank": ppr, "kv_shards": kv_shards, "tp_size": tp_size,
                "layout": ("page_sharded" if kv_shards > 1 else ("head_sharded" if tp_size > 1 else "replicated")),
            },
        }

    # Valid real-schema handshakes: single, cp_ep/page_sharded, tp=4 head_sharded, dense, and MTP draft.
    _mk_60l()._check_worker_runner_state(_real_worker_state())
    _mk_60l(cp_size=8)._check_worker_runner_state(_real_worker_state(kv_shards=8))
    _mk_60l(tp_size=4)._check_worker_runner_state(_real_worker_state(tp_size=4))
    _mk_60l(dense=True)._check_worker_runner_state(_real_worker_state(dense=True))
    _mk_60l(draft=True)._check_worker_runner_state(_real_worker_state(mtp=True))
    # Backward compatibility with integer layer counts in legacy synthetic tests.
    _mk_60l()._check_worker_runner_state(_real_worker_state(gdn_list=45, full_list=15))

    # Fail-closed on layer_table count mismatch, overlap, duplicate, OOB, bool element, and wrong kv/ssm dtype.
    face = _mk_60l()
    with pytest.raises(RuntimeError, match="layer_table mismatch"):
        face._check_worker_runner_state(_real_worker_state(gdn_list=gdn_idx[:-1]))
    with pytest.raises(RuntimeError, match="overlap"):
        face._check_worker_runner_state(_real_worker_state(full_list=[gdn_idx[0]] + full_idx[1:]))
    with pytest.raises(RuntimeError, match="duplicate"):
        face._check_worker_runner_state(_real_worker_state(gdn_list=[gdn_idx[0]] + gdn_idx[:-1]))
    with pytest.raises(RuntimeError, match="invalid layer index"):
        face._check_worker_runner_state(_real_worker_state(full_list=full_idx[:-1] + [60]))
    with pytest.raises(RuntimeError, match="invalid layer index"):
        face._check_worker_runner_state(_real_worker_state(full_list=full_idx[:-1] + [True]))
    bad_kv = _real_worker_state()
    bad_kv["kv_pool"]["shape"] = [64, 16, 2, 2, 128]
    with pytest.raises(RuntimeError, match="kv_pool shape drift"):
        face._check_worker_runner_state(bad_kv)
    bad_mtp = _real_worker_state(mtp=True)
    bad_mtp["config"]["mtp"]["num_layers"] = 2
    with pytest.raises(RuntimeError, match="mtp mismatch"):
        _mk_60l(draft=True)._check_worker_runner_state(bad_mtp)


def test_qwen35_mtp_draft_reuse_cache_and_pd_prefix_cache() -> None:
    """Push #2: TpuMtpDraftQwen35Model inherits Qwen35MoeMTP, supports reuse_cache+MTP and draft KV sync."""
    reg_path = Path(__file__).resolve().parents[2] / "engine" / "models" / "registry.py"
    reg_src = reg_path.read_text(encoding="utf-8")
    reg_tree = ast.parse(reg_src)
    cls_def = next(n for n in reg_tree.body if type(n) is ast.ClassDef and n.name == "TpuMtpDraftQwen35Model")
    assert [ast.unparse(b) for b in cls_def.bases] == ["TpuMtpDraftModelBase", "TpuQwen35MoeModel", "Qwen35MoeMTP"]
    assert "rtp_llm.models.qwen3_next.qwen3_next_mtp" in reg_src

    mtp_host_cls = type("_FakeQwen35MoeMTP", (_FakeQwen35Host,), {})

    ns = load_registry_namespace(
        __name__="qwen35_mtp_reuse_cache_test",
        _spawn_enabled=lambda: False,
        _resolved_worker_addr=lambda: ("127.0.0.1", 19791),
        TpuProxyModel=load_torch_proxy_class(),
        install_engine_pd_seam=install_engine_pd_seam,
        Qwen35Moe=_FakeQwen35Host,
        Qwen35Dense=_FakeQwen35Host,
        Qwen35MoeMTP=mtp_host_cls,
    )
    cls = ns["TpuMtpDraftQwen35Model"]
    p_cls = ns["TpuMtpDraftQwen35ProxyModel"]
    assert mtp_host_cls in cls.__mro__
    assert cls._supports_draft_pd_prefix_cache is True
    assert p_cls.supports_draft_kv_sync is True

    with EnvSandbox(TPU_ENGINE_CONFIG='{"pd_spec_draft": true}'):
        tpu_cfg_mod.reset_active_tpu_config()
        for role in ("PREFILL", "DECODE", "PDFUSION"):
            face = _mk_q35_face(ns, draft=True, role=role, ckpt_path="/tmp/q35_mtp", reuse=True, mem=True, disk=True)
            face._init_custom_module = lambda: None
            face.create_model_loader = lambda: SimpleNamespace(_py_eplb=None)
            face._load = lambda _d: None
            face._after_weights_load = lambda: None
            face._validate_worker_geometry = lambda: None
            face.model_config.gen_num_per_cycle = 3
            face.load(skip_python_model=False)
            assert face.py_model.supports_pd_prefix_cache is True
            assert face.py_model.supports_draft_kv_sync is True
            assert face.py_model._native_pd_bridge.role == role
            assert face.py_model._native_pd_bridge.enabled is (role in ("PREFILL", "DECODE"))
            ex_d = face._draft_proxy_extra_args(face.mtp_spec)
            assert ex_d.supports_pd_prefix_cache is True and ex_d.kv_cache_tag == "full"
            assert ex_d.native_pd is not None and ex_d.native_pd.native_pd_tag_map == {"full": "draft_kv", "default": "draft_kv"}
