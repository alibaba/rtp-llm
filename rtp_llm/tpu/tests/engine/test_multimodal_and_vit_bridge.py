# -*- coding: utf-8 -*-
"""Critical 3D mRoPE, partial-batch mm_extra_input, and TpuVitRunnerClient bridge RPC/chip-pin tests."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from _fakes import FakeOutputs, bf16_wire, ensure_ops_stub, make_py_inputs, start_loopback_worker_server
from rtp_llm.tpu.engine.proxy import mixed_pd as mixed_pd_proxy, multimodal as mmi
from rtp_llm.tpu.protocol import (
    INPUT_MM_EXTRA_INPUT,
    INPUT_MM_FEATURES,
    INPUT_MM_FEATURE_LOCS,
    INPUT_MROPE_POSITIONS,
    INPUT_TEXT_TOKENS_MASK,
    INPUT_VIT_GRID_THW,
    INPUT_VIT_PIXELS,
    MODE_DECODE,
    MODE_PREFILL,
    OUTPUT_VIT_FEATURES,
    OUTPUT_VIT_POSITIONS,
    WorkerClient,
    WorkerRemoteError,
)
from rtp_llm.tpu.worker.server import RunnerBase

_REPO_ROOT = Path(__file__).resolve().parents[4]
ensure_ops_stub(_REPO_ROOT)


def _vit_cfg(*, vit_separation=1, vit_server_id=0, vit_server_count=1):
    return SimpleNamespace(vit_separation=vit_separation, vit_server_id=vit_server_id, vit_server_count=vit_server_count)


def test_mrope_positions_and_partial_batch_mm_extra_input() -> None:
    arr_t3 = [[0, 0, 0], [1, 2, 3], [1, 2, 4], [5, 5, 5]]
    exp = [[0, 1, 1, 5], [0, 2, 2, 5], [0, 3, 4, 5]]
    assert mmi.normalize_mrope_positions(arr_t3, 4) == mmi.normalize_mrope_positions(exp, 4) == mmi.normalize_mrope_positions([v for r in arr_t3 for v in r], 4) == exp
    assert mmi.normalize_mrope_positions([[0, 0, 0], [1, 2, 3], [4, 4, 4]], 3) == [[0, 1, 4], [0, 2, 4], [0, 3, 4]]
    assert mmi.normalize_mrope_positions([[0, 1, 4], [0, 2, 4], [0, 3, 4]], 3) == [[0, 1, 4], [0, 2, 4], [0, 3, 4]]
    with pytest.raises(ValueError):
        mmi.normalize_mrope_positions([[0, 0, 0, 0], [0, 0, 0, 0]], 4)

    f0 = torch.arange(16, dtype=torch.float32).reshape(4, 4) * 0.25
    f1 = torch.arange(8, dtype=torch.float32).reshape(2, 4) + 10.0
    inp_partial = SimpleNamespace(
        combo_position_ids=[[i, i + 1, i + 2] for i in range(10)],
        multimodal_inputs=SimpleNamespace(multimodal_features=[f0, f1], mm_features_locs=[1, 7], mm_extra_input=[[10, 11, 12, 13], None]),
        embedding_inputs=SimpleNamespace(text_tokens_mask=[1, 0, 0, 0, 0, 1, 1, 0, 0, 1]),
    )
    p_full = mmi.extract_multimodal_payload(inp_partial, 10)
    assert p_full[INPUT_MM_FEATURE_LOCS] == [1, 7] and p_full[INPUT_MM_EXTRA_INPUT] == [[10, 11, 12, 13], []]
    p_mid = mmi.extract_multimodal_payload(inp_partial, 10, token_offset=3, token_limit=5)
    assert p_mid[INPUT_MM_FEATURE_LOCS] == [0, 4] and p_mid[INPUT_MM_EXTRA_INPUT] == [[12, 13], []]
    assert p_mid[INPUT_MM_FEATURES][0][2] == [2, 4] and p_mid[INPUT_TEXT_TOKENS_MASK] == [0, 0, 1, 1, 0]

    inp_none = SimpleNamespace(
        combo_position_ids=[[i, i + 1, i + 2] for i in range(10)],
        multimodal_inputs=SimpleNamespace(multimodal_features=[f0, f1], mm_features_locs=[1, 7], mm_extra_input=[None, None]),
        embedding_inputs=None,
    )
    assert INPUT_MM_EXTRA_INPUT not in mmi.extract_multimodal_payload(inp_none, 10)

    # Mixed-PD split forwards sliced MM features/mRoPE to prefill and only decode mRoPE to decode.
    sent: list = []

    def _fwd(pl):
        sent.append(dict(pl))
        return {"hidden_states": bf16_wire(torch.ones((len(pl["token_ids"]), 4), dtype=torch.bfloat16))}

    model = SimpleNamespace(supports_mixed_pd_step=False, _logged_mixed_pd_mode=True, _kv_cache_tag=None, _native_pd_bridge=None, _tp_size=1, _world_size=1, _capture_aux_hidden=False, _input_hiddens_wire=lambda _i: None, _extra_payload_inputs=lambda *a: None, _client_forward=_fwd, _decode_hidden=lambda r: torch.ones((r["hidden_states"][2][0], 4), dtype=torch.bfloat16))
    attn = SimpleNamespace(is_prefill=False, is_target_verify=False, cache_store_inputs=None, kv_cache_kernel_block_id=torch.tensor([[0], [1]], dtype=torch.int32))
    py_in = make_py_inputs(
        torch.tensor([99, 10, 11, 12, 13], dtype=torch.int32),
        attn,
        combo_position_ids=torch.tensor([[5, 5, 5], [0, 0, 0], [0, 0, 1], [0, 1, 0], [2, 2, 2]], dtype=torch.int32),
        multimodal_inputs=SimpleNamespace(multimodal_features=[torch.ones((2, 4), dtype=torch.bfloat16)], mm_features_locs=[2], mm_extra_input=[[7, 8]]),
        embedding_inputs=SimpleNamespace(text_tokens_mask=torch.tensor([1, 1, 0, 0, 1], dtype=torch.int32)),
    )
    out = mixed_pd_proxy.forward_mixed_pd(model, py_in, attn, attn, [99, 10, 11, 12, 13], [0], [6], [1, 4], FakeOutputs)
    assert tuple(out.hidden_states.shape) == (5, 4) and len(sent) == 2
    pre_pl, dec_pl = sent
    assert pre_pl["mode"] == MODE_PREFILL and pre_pl[INPUT_MM_FEATURE_LOCS] == [1] and pre_pl[INPUT_MM_EXTRA_INPUT] == [[7, 8]] and pre_pl[INPUT_TEXT_TOKENS_MASK] == [1, 0, 0, 1]
    assert dec_pl["mode"] == MODE_DECODE and dec_pl[INPUT_MROPE_POSITIONS] == [[5], [5], [5]] and INPUT_MM_FEATURES not in dec_pl


def test_vit_tpu_bridge_chip_pin_port_failfast_and_spatial_merge(tmp_path: Path) -> None:
    from rtp_llm.tpu.engine.config import tpu_config as tc
    from rtp_llm.tpu.engine.proxy import vit_tpu_bridge as vtb
    from rtp_llm.tpu.engine.runtime import spawn as spawn_mod

    prev = tc._CONFIG_STATE.active
    recorded = []

    class _MockClient:
        def __init__(self, host, port, **_kw) -> None:
            self.closed = 0
            recorded.append(("client_init", host, port))

        def state(self):
            return {"state": {"runner": "qwen4_vit_runner", "weights_ready": True}}

        def forward(self, payload):
            del payload
            return {OUTPUT_VIT_FEATURES: bf16_wire(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.bfloat16)), OUTPUT_VIT_POSITIONS: [[0, 0, 0], [0, 0, 1], [0, 0, 0]]}

        def close(self) -> None:
            self.closed += 1
            recorded.append(("client_close", self.closed))

    class _MockSpawner:
        def __init__(self, spec, *, dev_lock_path="", libtpu_lockfile=None, **_kw) -> None:
            self.spec, self.stopped = spec, 0
            recorded.append(("spawner_init", list(spec.device_indices or []), dev_lock_path, libtpu_lockfile, dict(spec.extra_env), spec.build_child_env(128)))

        def ensure_worker(self, model_path, *, page_size=128, num_blocks=1, device_index=0, extra_init_config=None):
            del model_path, page_size, num_blocks
            recorded.append(("ensure", device_index, dict(extra_init_config or {})))
            return SimpleNamespace(host=self.spec.host, port=self.spec.port, pid=777, spawned=True)

        def stop(self) -> None:
            self.stopped += 1
            recorded.append(("spawner_stop", self.stopped))

    try:
        # Missing port on remote host fails fast.
        cfg_bad = tc.TPUConfig()
        cfg_bad.engine_config = {"vit_worker_host": "127.0.0.1"}
        tc._CONFIG_STATE.active = cfg_bad
        with pytest.raises(ValueError, match="requires positive port"):
            vtb.TpuVitRunnerClient("/tmp/unused")
        cfg_bad.engine_config = {}
        with pytest.raises(ValueError, match="requires positive port"):
            vtb.TpuVitRunnerClient("/tmp/unused", host="127.0.0.1")

        # Auto-read vision_config.spatial_merge_size from <ckpt_path>/config.json.
        ckpt_m3 = tmp_path / "ckpt_merge3"
        ckpt_m3.mkdir()
        (ckpt_m3 / "config.json").write_text(json.dumps({"vision_config": {"spatial_merge_size": 3}}), encoding="utf-8")
        c_m3 = vtb.TpuVitRunnerClient(str(ckpt_m3), client=_MockClient("127.0.0.1", 1))
        assert c_m3.spatial_merge_size == 3
        c_m3.close()
        ckpt_bad = tmp_path / "ckpt_bad_merge"
        ckpt_bad.mkdir()
        (ckpt_bad / "config.json").write_text(json.dumps({"vision_config": {"spatial_merge_size": 0}}), encoding="utf-8")
        with pytest.raises(ValueError, match="spatial_merge_size"):
            vtb.TpuVitRunnerClient(str(ckpt_bad), client=_MockClient("127.0.0.1", 1))

        # Chip-index pinning + lock isolation + close/GC lifecycle.
        recorded.clear()
        cfg = tc.TPUConfig()
        cfg.engine_config = {"tpu_vit": True, "tpu_vit_device_index": 2, "vit_server_count": 4, "worker_log_dir": str(tmp_path)}
        tc._CONFIG_STATE.active = cfg
        with (
            patch.object(vtb, "resolve_worker_python", lambda _p=None: sys.executable),
            patch.object(spawn_mod, "resolve_worker_python", lambda _p=None: sys.executable),
            patch.object(vtb, "TpuWorkerSpawner", _MockSpawner),
            patch.object(vtb, "WorkerClient", _MockClient),
        ):
            c2 = vtb.try_create_vit_client("/tmp/ckpt", _vit_cfg())
            assert c2 is not None and c2.device_index == 2
            sp_init = [ev for ev in recorded if ev[0] == "spawner_init"][0]
            assert sp_init[1] == [2] and "chip2" in sp_init[2] and sp_init[3] == ""
            assert sp_init[4]["TPU_VISIBLE_CHIPS"] == "2" and sp_init[5]["TPU_VISIBLE_CHIPS"] == "2"
            ens = [ev for ev in recorded if ev[0] == "ensure"][0]
            assert ens[1] == 2 and ens[2]["device_indices"] == [2] and ens[2]["local_device_index"] == 0
            res = c2.embed_batch([(torch.randn((12, 12), dtype=torch.bfloat16), torch.tensor([[1, 2, 4], [1, 2, 2]], dtype=torch.int32))])
            assert len(res) == 1 and tuple(res[0][0].shape) == (3, 2) and tuple(res[0][1].shape) == (3, 3)
            c2.close()
            c2.close()
            assert [ev for ev in recorded if ev[0] == "spawner_stop"] == [("spawner_stop", 1)]

            recorded.clear()
            c3 = vtb.TpuVitRunnerClient("/tmp/ckpt", device_index=1, vit_server_count=4)
            del c3
            gc.collect()
            assert ("spawner_stop", 1) in recorded and ("client_close", 1) in recorded
    finally:
        tc._CONFIG_STATE.active = prev


def test_vit_tpu_bridge_live_worker_server_rpc() -> None:
    from rtp_llm.tpu.engine.proxy import vit_tpu_bridge as vtb

    class _WireVitRunner(RunnerBase):
        name = "wire_vit_runner"

        def init(self) -> None:
            self._mode = str(self.config.get("mode", "both"))

        def forward(self, inputs):
            assert INPUT_VIT_PIXELS in inputs and INPUT_VIT_GRID_THW in inputs
            wire = bf16_wire(torch.tensor([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]], dtype=torch.bfloat16))
            pos = [[0, 0, 0], [0, 0, 1], [0, 0, 0]]
            if self._mode == "missing_hidden":
                return {OUTPUT_VIT_FEATURES: wire, OUTPUT_VIT_POSITIONS: pos}
            if self._mode == "hidden_only":
                return {"hidden_states": wire, OUTPUT_VIT_POSITIONS: pos}
            return {"hidden_states": wire, OUTPUT_VIT_FEATURES: wire, OUTPUT_VIT_POSITIONS: pos}

        def state(self):
            return {"runner": self.name, "weights_ready": True}

    for mode in ("both", "hidden_only", "missing_hidden"):
        srv, th, port = start_loopback_worker_server(_WireVitRunner)
        try:
            init_c = WorkerClient("127.0.0.1", port, timeout=15.0)
            init_c.connect()
            try:
                init_c.init({"model_path": "/unused", "mode": mode})
            finally:
                init_c.close()

            client = vtb.TpuVitRunnerClient("/unused", host="127.0.0.1", port=port, spatial_merge_size=2)
            try:
                assert client.state()["runner"] == "wire_vit_runner"
                batch_in = [
                    (torch.randn((8, 12), dtype=torch.bfloat16), torch.tensor([[1, 2, 4]], dtype=torch.int32)),
                    (torch.randn((4, 12), dtype=torch.bfloat16), torch.tensor([[1, 2, 2]], dtype=torch.int32)),
                ]
                if mode == "missing_hidden":
                    with pytest.raises(WorkerRemoteError, match="hidden_states"):
                        client.embed_batch(batch_in)
                else:
                    res = client.embed_batch(batch_in)
                    assert len(res) == 2 and tuple(res[0][0].shape) == (2, 2) and tuple(res[1][0].shape) == (1, 2)
                    assert torch.allclose(res[0][0].float(), torch.tensor([[1.0, 2.0], [3.0, 4.0]]), atol=1e-2)
                    assert res[1][1].tolist() == [[0, 0, 0]]
            finally:
                client.close()
        finally:
            srv.shutdown()
            th.join(timeout=5)
