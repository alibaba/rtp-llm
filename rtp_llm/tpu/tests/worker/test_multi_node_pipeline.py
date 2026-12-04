"""Unit tests for cross-machine PP coordinator, rendezvous, and stage RPCs."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from _test_helpers import HttpFixture, ServerHandle, mtp_commit_req, mtp_propose_req, wire_bf16
from rtp_llm.tpu import protocol
from rtp_llm.tpu.worker import multi_node_pipeline as mnp
from rtp_llm.tpu.worker.server import RunnerBase


class _FakeStageRunner(RunnerBase):
    init_barrier: Optional[threading.Barrier] = None

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        lr = (config["layer_range"] if "layer_range" in config else None) or [0, 2]
        self.start_layer, self.end_layer = int(lr[0]), int(lr[1])
        self.is_first = bool(config["is_first_stage"] if "is_first_stage" in config else True)
        self.is_last = bool(config["is_last_stage"] if "is_last_stage" in config else True)
        self.initialized = False
        self.closed = False

    def init(self) -> Dict[str, Any]:
        if _FakeStageRunner.init_barrier is not None:
            _FakeStageRunner.init_barrier.wait(timeout=5.0)
        self.initialized = True
        return {"stage": self.start_layer}

    def state(self) -> Dict[str, Any]:
        layers = list(range(self.start_layer, self.end_layer))
        pools = {"target": {"num_blocks": 16 if self.is_first else 12}}
        if self.is_last:
            pools["draft_kv"] = {"num_blocks": 8}
        return {
            "runner": "fake_model_runner",
            "layers": layers,
            "loaded_layers": layers,
            "num_layers": len(layers),
            "pools": pools,
            "num_blocks": {"target": 16 if self.is_first else 12},
            "weights_ready": self.initialized,
            "mtp_enabled": self.is_last,
        }

    def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self.is_first:
            n = len((inputs["token_ids"] if "token_ids" in inputs else None) or [1, 2])
            return {
                "hidden_states": wire_bf16((n, 4), b"\x00\x3f"),
                "residual": wire_bf16((n, 4), b"\x40\x3f"),
                "stage_carry": {"step": 1},
            }
        assert "hidden_states" in inputs and "residual" in inputs and (inputs["stage_carry"] if "stage_carry" in inputs else None) == {"step": 1}
        _, _, shp = inputs["hidden_states"]
        return {"hidden_states": wire_bf16((shp[0], shp[1]))}

    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        b = len(inputs[protocol.MTP_INPUT_SEED_TOKENS])
        p = int(inputs[protocol.MTP_INPUT_NUM_TOKENS])
        return {
            "draft_tokens": [[7] * p for _ in range(b)],
            "draft_hiddens": (b"", "bfloat16", [b, 0, 4]) if p == 1 else wire_bf16((b, p - 1, 4), b"\x00\x3f"),
            "kv_lens_after": [1 + p] * b,
        }

    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        acc = inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS]
        lens = [len(r) for r in acc]
        return {
            "hidden_lens": lens,
            "hiddens": wire_bf16((sum(lens), 4)),
            "first_proposal": [r[-1] for r in acc],
            "last_hidden": wire_bf16((len(acc), 4)),
        }

    def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None) -> bytes:
        sel = layers if layers is not None else range(self.start_layer, self.end_layer)
        return b"".join(bytes([l & 0xFF]) * 4 * len(blocks) for l in sel)

    def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes) -> int:
        del blocks, layers
        return len(payload)

    def close(self) -> None:
        self.closed = True


class _NoForwardStageRunner(RunnerBase):
    def init(self) -> Dict[str, Any]:
        return {}


class _FailingStage0Runner(_FakeStageRunner):
    def init(self) -> Dict[str, Any]:
        raise RuntimeError("stage0 init boom")


def test_resolve_runner_alias_and_rendezvous(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = {
        "pipeline": "rtp_llm.tpu.worker.multi_node_pipeline:PipelineCoordinatorRunner",
        "qwen3": "rtp_llm.tpu.worker.models.qwen3:Qwen3Runner",
        "qwen35": "rtp_llm.tpu.worker.models.qwen35:Qwen35Runner",
        "qwen38": "rtp_llm.tpu.worker.models.qwen38:Qwen38Runner",
        "kimi": "rtp_llm.tpu.worker.models.kimi:KimiRunner",
        "dsv32": "rtp_llm.tpu.worker.models.dsv32:Dsv32Runner",
        "dsv41": "rtp_llm.tpu.worker.models.dsv41:Dsv41Runner",
        "glm5": "rtp_llm.tpu.worker.models.glm5:Glm5Runner",
        "glm53": "rtp_llm.tpu.worker.models.glm53:Glm53Runner",
    }
    assert all(mnp.resolve_runner_alias(a) == t for a, t in expected.items())
    assert mnp.resolve_runner_alias("pkg.mod:CustomRunner") == "pkg.mod:CustomRunner"
    assert mnp.resolve_runner_alias("unknown_alias") == "unknown_alias"

    rdv = mnp.MultiNodeRendezvous(file_path=str(tmp_path / "ep.json"))
    threading.Thread(
        target=lambda: (time.sleep(0.05), rdv.publish({"host": "192.0.2.2", "port": 9901})),
        daemon=True,
    ).start()
    assert rdv.wait(timeout_s=2.0, poll_interval_s=0.03) == {"host": "192.0.2.2", "port": 9901}
    with pytest.raises(TimeoutError):
        mnp.MultiNodeRendezvous(file_path=str(tmp_path / "missing.json")).wait(timeout_s=0.1, poll_interval_s=0.03)

    fx = HttpFixture(min_gets=2)
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")
    try:
        url = f"{fx.base}/rdv?OSSAccessKeyId=SECRET_ID&Signature=SECRET_SIG"
        rdv_h = mnp.MultiNodeRendezvous(put_url=url, get_url=url)
        rdv_h.publish({"host": "127.0.0.1", "port": 12345})
        assert rdv_h.wait(timeout_s=3.0, poll_interval_s=0.03) == {"host": "127.0.0.1", "port": 12345}
        fx.payloads.clear()
        with pytest.raises(TimeoutError) as ei:
            mnp.MultiNodeRendezvous(get_url=f"{fx.base}/missing?Signature=SECRET_SIG").wait(
                timeout_s=0.1, poll_interval_s=0.03
            )
        assert "SECRET_SIG" not in str(ei.value) and "?<redacted>" in str(ei.value)
    finally:
        fx.close()


def test_pipeline_coordinator_e2e_and_error_gang_shutdown(tmp_path: Any) -> None:
    rdv_path = str(tmp_path / "stage1.json")
    h1, h0 = ServerHandle(_FakeStageRunner), ServerHandle(mnp.PipelineCoordinatorRunner)
    _FakeStageRunner.init_barrier = threading.Barrier(2)
    try:
        threading.Thread(
            target=lambda: (
                time.sleep(0.05),
                mnp.MultiNodeRendezvous(file_path=rdv_path).publish({"host": "127.0.0.1", "port": h1.port}),
            ),
            daemon=True,
        ).start()
        c0 = h0.client(timeout=10.0)
        try:
            init_ack = c0.init(
                {
                    "inner_runner": f"{__name__}:_FakeStageRunner",
                    "num_layers": 4,
                    "split_layer": 2,
                    "rendezvous_file": rdv_path,
                }
            )
            assert init_ack["state"]["pp_size"] == 2
            st = c0.state()["state"]
            assert (
                st["pp_size"],
                st["layers"],
                st["num_layers"],
                st["weights_ready"],
                st["mtp_enabled"],
                st["pools"]["target"]["num_blocks"],
                st["pools"]["draft_kv"]["num_blocks"],
            ) == (2, [0, 1, 2, 3], 4, True, True, 12, 8)
            with pytest.raises(protocol.WorkerRequestError, match="async-only"):
                c0.forward({"token_ids": [10, 11], "mode": protocol.MODE_PREFILL})
            pp_ack = c0.forward_submit({"token_ids": [10, 11], "mode": protocol.MODE_PREFILL})
            pp_res = c0.forward_fetch(pp_ack["handle"], block=True)
            payload = protocol.TensorPayload.from_wire(pp_res["hidden_states"])
            assert payload.shape == [2, 4] and payload.data == b"\x80\x3f" * 8
            assert c0.mtp_propose(mtp_propose_req([1, 2], wire_bf16((2, 4)), [[0], [1]], [0, 0], 3))["draft_tokens"] == [
                [7, 7, 7],
                [7, 7, 7],
            ]
            assert c0.mtp_commit(
                mtp_commit_req([[5, 6], [9]], wire_bf16((3, 4)), [[0], [1]], [1, 1], **{protocol.MTP_INPUT_PAIRED_HIDDEN_LENS: [2, 1]})
            )["first_proposal"] == [6, 9]
            assert c0.kv_read([0], [0, 2]) == (b"\x00" * 4) + (b"\x02" * 4)
            assert c0.kv_write([0], [0, 2], b"\xaa" * 8)["written"] == 8
            assert c0.gang_shutdown() == {"shutting_down": True}
            h1.thread.join(timeout=3.0)
            h0.thread.join(timeout=3.0)
            assert not h1.thread.is_alive() and not h0.thread.is_alive()
        finally:
            c0.close()
    finally:
        _FakeStageRunner.init_barrier = None
        h0.close()
        h1.close()

    h_nf = ServerHandle(_NoForwardStageRunner)
    try:
        c = h_nf.client(timeout=5.0)
        try:
            c.init({})
            with pytest.raises(protocol.WorkerRequestError):
                c.send_request(protocol.METHOD_FORWARD_STAGE, {"inputs": "bad"})
            with pytest.raises(protocol.WorkerRequestError):
                c.forward_stage({"hidden_states": ("not_valid", "bfloat16", [1, 2])})
            with pytest.raises(protocol.WorkerRemoteError):
                c.forward_stage({"token_ids": [1]})
        finally:
            c.close()
    finally:
        h_nf.close()

    recorded: List[List[Any]] = []

    def _make_spy(*, fail_init: bool = False, fail_shutdown: bool = False):
        ev: List[Any] = []
        recorded.append(ev)

        class _Spy:
            def __init__(self, host: str, port: int, timeout: float = 0.0) -> None:
                del host, port, timeout

            def connect(self) -> None:
                ev.append("connect")

            def health(self) -> Dict[str, Any]:
                ev.append("health")
                return {"ok": True}

            def init(self, cfg: Dict[str, Any], timeout: float = 0.0) -> Dict[str, Any]:
                del cfg, timeout
                ev.append("init")
                if fail_init:
                    raise RuntimeError("stage1 init boom")
                return {"status": "ok"}

            def gang_shutdown(self, timeout: float = 0.0) -> Dict[str, Any]:
                ev.append(("gang_shutdown", timeout))
                if fail_shutdown:
                    raise OSError("shutdown pipe closed")
                return {"shutting_down": True}

            def close(self) -> None:
                ev.append("close")

        return _Spy

    base_cfg = {"num_layers": 4, "split_layer": 2, "stage1_host": "127.0.0.1", "stage1_port": 19999}
    with patch.object(mnp.protocol, "WorkerClient", _make_spy()):
        with pytest.raises(RuntimeError, match="stage0 init boom"):
            mnp.PipelineCoordinatorRunner({**base_cfg, "inner_runner": f"{__name__}:_FailingStage0Runner"}).init()
    assert recorded[-1] == ["connect", "health", "init", ("gang_shutdown", 5.0), "close"]
    with patch.object(mnp.protocol, "WorkerClient", _make_spy(fail_init=True, fail_shutdown=True)):
        r1 = mnp.PipelineCoordinatorRunner({**base_cfg, "inner_runner": f"{__name__}:_FakeStageRunner"})
        with pytest.raises(RuntimeError, match="stage1 init boom"):
            r1.init()
    assert recorded[-1] == ["connect", "health", "init", ("gang_shutdown", 5.0), "close"] and r1.stage0_runner.initialized


def test_b7_b8_two_stage_pipeline_lt_idx_and_dspark_routing() -> None:
    from types import SimpleNamespace
    from rtp_llm.tpu.worker.runtime import async_chain, bf16_wire

    class _FullStage0:
        hidden_size = 4

        def forward_stage(self, inp: Dict[str, Any]) -> Dict[str, Any]:
            assert protocol.INPUT_LAST_TOKEN_ONLY not in inp
            n = len(inp["token_ids"])
            return {"hidden_states": wire_bf16((n, 4), b"\x00\x3f"), "residual": wire_bf16((n, 4), b"\x40\x3f")}

    class _FullStage1:
        def forward_stage(self, inp: Dict[str, Any]) -> Dict[str, Any]:
            assert protocol.INPUT_LAST_TOKEN_ONLY not in inp
            _, _, shp = inp["hidden_states"]
            return {"hidden_states": wire_bf16((shp[0], shp[1]), b"\x00\x3f"), protocol.AUX_HIDDEN_STATES_KEY: wire_bf16((shp[0], shp[1]), b"\x40\x3f")}

    pipe = mnp.TwoStageAsyncPipeline()
    try:
        with pytest.raises(async_chain.PreEnqueueError, match="dspark_phase"):
            pipe.submit(_FullStage0(), _FullStage1(), {"token_ids": [1], "dspark_phase": "propose"}, ("residual",), hidden_size=4)
        fut, meta = pipe.submit(
            _FullStage0(), _FullStage1(),
            {"token_ids": [1, 2, 3, 4], "cu_seqlens": [0, 2, 4], "seq_lens": [0, 0], protocol.INPUT_LAST_TOKEN_ONLY: True},
            ("residual",), hidden_size=4,
        )
        assert meta.total_tokens == 2 and fut.device_get().shape == (2, 4)
        aux_w = fut.aux_wire(2)
        assert aux_w is not None and bf16_wire.wire_to_bf16_u16(aux_w[0], aux_w[2]).shape == (2, 4)

        seen: List[Dict[str, Any]] = []
        coord = mnp.PipelineCoordinatorRunner({"num_layers": 4, "dspark_on_stage0": False})
        coord.stage0_runner = _FakeStageRunner({"layer_range": [0, 2]})
        coord.stage1_client = SimpleNamespace(forward=lambda d: (seen.append(d) or {"hidden_states": wire_bf16((len(d["token_ids"]), 4))}))
        coord._pp_async = pipe
        dfut, _, dmeta = coord._dispatch_step({"token_ids": [5, 6], "seq_lens": [1, 1], "dspark_phase": "propose"})
        assert dmeta.mode is None and dmeta.bucket == "dspark_propose" and dfut.device_get().shape == (2, 4) and seen[0]["dspark_phase"] == "propose"
        chain = async_chain.AsyncForwardChain(lambda inp: async_chain.DispatchResult(*coord._dispatch_step(inp)), max_in_flight=2)
        h_d = chain.submit({"token_ids": [5, 6], "seq_lens": [1, 1], "dspark_phase": "propose"})
        ack = async_chain.build_submit_ack(h_d, chain)
        assert protocol.validate_submit_ack(ack).bucket == "dspark_propose"
        chain.fetch(h_d)
    finally:
        pipe.close()
