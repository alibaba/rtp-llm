# -*- coding: utf-8 -*-
"""Engine CPU unit tests for Track B Option 1 device lm_head, sampling, and fused MTP batch RPC."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from _ast_util import load_registry_namespace, load_torch_proxy_class
from _fakes import FakeOutputs, FakeParallelismConfig, make_py_inputs
from rtp_llm.tpu import protocol as p
from rtp_llm.tpu.engine.models.draft_outputs import check_draft_write_span
from rtp_llm.tpu.engine.proxy.async_forward import AsyncForwardConsumer, _pack_fetch_result
from rtp_llm.tpu.engine.proxy.kv_sync import NativePdBridge
from rtp_llm.tpu.engine.proxy.mixed_pd import _merge_outputs
from rtp_llm.tpu.engine.proxy.parallel import decode_wire_tensor


class _FakeOutputs(FakeOutputs):
    def __init__(self, hidden_states, mtp_target_hidden_states=None):
        super().__init__(hidden_states, mtp_target_hidden_states)
        self.logits = None
        self.sampled_tokens = None
        self.sampled_probs = None


TpuProxyModel = load_torch_proxy_class(AsyncForwardConsumer=AsyncForwardConsumer, PyModelOutputs=_FakeOutputs)
_REG_NS = load_registry_namespace(TpuProxyModel=TpuProxyModel, PyModelOutputs=_FakeOutputs)
TpuDsparkDraftProxyBase = _REG_NS["TpuDsparkDraftProxyBase"]
TpuMtpDraftProxyBase = _REG_NS["TpuMtpDraftProxyBase"]
TpuMtpDraftQwen38ProxyModel = _REG_NS["TpuMtpDraftQwen38ProxyModel"]
TpuQwen38Model = _REG_NS["TpuQwen38Model"]
TpuGlm53Model = _REG_NS["TpuGlm53Model"]
TpuMtpDraftGlm53ProxyModel = _REG_NS["TpuMtpDraftGlm53ProxyModel"]


def _arr_to_wire(arr: np.ndarray, dtype_name: str):
    return (np.ascontiguousarray(arr).tobytes(), dtype_name, [int(d) for d in arr.shape])


def test_protocol_fetch_ack_logits_sampled_tokens_and_wire_skipped():
    logits_np = np.array([[0.2, 0.8], [0.9, 0.1]], dtype=np.float32)
    toks_np = np.array([1, 0], dtype=np.int32)
    probs_np = np.array([0.8, 0.9], dtype=np.float32)
    raw = {
        "ready": True,
        "handle": 7,
        "in_flight": 1,
        "unconfirmed": 0,
        p.WIRE_HIDDEN_SKIPPED_KEY: True,
        p.DEVICE_HIDDEN_HANDLE_KEY: 99,
        p.OUTPUT_LOGITS: _arr_to_wire(logits_np, "float32"),
        p.OUTPUT_SAMPLED_TOKENS: _arr_to_wire(toks_np, "int32"),
        p.OUTPUT_SAMPLED_PROBS: _arr_to_wire(probs_np, "float32"),
    }
    ack = p.validate_fetch_ack(raw)
    assert ack.ready is True
    assert ack.wire_hidden_skipped is True
    assert ack.hidden is None
    assert ack.device_hidden_handle == 99
    assert ack.logits is not None
    assert ack.sampled_tokens is not None
    assert ack.sampled_probs is not None

    packed = _pack_fetch_result(ack, raw)
    assert packed[p.WIRE_HIDDEN_SKIPPED_KEY] is True
    assert packed[p.DEVICE_HIDDEN_HANDLE_KEY] == 99
    assert packed[p.OUTPUT_LOGITS] == ack.logits
    assert packed[p.OUTPUT_SAMPLED_TOKENS] == ack.sampled_tokens
    assert packed[p.OUTPUT_SAMPLED_PROBS] == ack.sampled_probs


def test_decode_wire_tensor_dtypes_and_empty():
    i32 = decode_wire_tensor(_arr_to_wire(np.array([5, 6, 7], dtype=np.int32), "int32"), "toks", p.TensorPayload)
    assert i32.dtype == torch.int32 and i32.tolist() == [5, 6, 7]

    f32 = decode_wire_tensor(_arr_to_wire(np.array([[1.5, 2.5]], dtype=np.float32), "float32"), "lg", p.TensorPayload)
    assert f32.dtype == torch.float32 and f32.shape == (1, 2)

    empty = decode_wire_tensor((b"", "bfloat16", [0, 0]), "empty", p.TensorPayload)
    assert empty.dtype == torch.bfloat16 and empty.shape == (0, 0)


def _make_cfg():
    return SimpleNamespace(
        max_seq_len=128,
        vocab_size=32,
        hidden_size=4,
        attn_config=SimpleNamespace(tokens_per_block=16, kernel_tokens_per_block=16, head_num=1, kv_head_num=1, size_per_head=4),
        hybrid_attention_config=SimpleNamespace(hybrid_attention_types=[]),
    )


def test_proxy_forward_sets_hints_populates_handle_on_prefill_and_verify():
    cfg = _make_cfg()
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)
    target = TpuProxyModel(
        cfg, par1, weight=None, max_generate_batch_size=4, capture_aux_hidden=True,
        supports_device_lm_head=True, supports_device_sampling=True,
    )
    assert target.supports_device_lm_head is True
    assert target.supports_device_sampling is True

    # TP>1 clamps device lm_head/sampling flags to False.
    par2 = FakeParallelismConfig(tp_size=2, world_size=2)
    target_tp = TpuProxyModel(
        cfg, par2, weight=None, max_generate_batch_size=4,
        supports_device_lm_head=True, supports_device_sampling=True,
    )
    assert target_tp.supports_device_lm_head is False
    assert target_tp.supports_device_sampling is False

    class _FakeDraft:
        is_draft_model = True
        supports_draft_kv_sync = True
        _pending_target_dev_handle = None

    draft = _FakeDraft()
    target.register_draft_kv_model(draft)
    seen_payloads = []
    next_mode = {"kind": "logits"}

    class _FakeAsync:
        def forward(self, payload):
            seen_payloads.append(dict(payload))
            if next_mode["kind"] == "logits":
                return {
                    p.WIRE_HIDDEN_SKIPPED_KEY: True,
                    p.DEVICE_HIDDEN_HANDLE_KEY: 101,
                    p.OUTPUT_LOGITS: _arr_to_wire(np.array([[0.1, 0.9, 0.0]], dtype=np.float32), "float32"),
                }
            return {
                p.WIRE_HIDDEN_SKIPPED_KEY: True,
                p.DEVICE_HIDDEN_HANDLE_KEY: 202,
                p.OUTPUT_SAMPLED_TOKENS: _arr_to_wire(np.array([7, 8, 9], dtype=np.int32), "int32"),
                p.OUTPUT_SAMPLED_PROBS: _arr_to_wire(np.array([0.8, 0.9, 0.7], dtype=np.float32), "float32"),
            }

    target._async_forward = _FakeAsync()
    target._forward_transport = TpuProxyModel.TRANSPORT_ASYNC_CONSUMER

    # 1. Prefill with compute_lm_head=True -> skips hidden wire, caches device handle 101.
    attn_pre = SimpleNamespace(
        is_prefill=True, is_target_verify=False,
        input_lengths=torch.tensor([3], dtype=torch.int32),
        prefix_lengths=torch.tensor([0], dtype=torch.int32),
        sequence_lengths=torch.tensor([], dtype=torch.int32),
        kv_cache_kernel_block_id=torch.tensor([[0]], dtype=torch.int32),
        kv_cache_block_id=torch.tensor([[0]], dtype=torch.int32),
        cache_store_inputs=None, cache_store_writer=None,
    )
    in_pre = make_py_inputs(torch.tensor([10, 11, 12], dtype=torch.int32), attn_pre, compute_lm_head=True, return_sampled_tokens=False)
    out_pre = target.forward(in_pre)
    assert out_pre.hidden_states.shape == (0, 0)
    assert out_pre.logits is not None and out_pre.logits.shape == (1, 3)
    assert seen_payloads[0][p.INPUT_COMPUTE_LM_HEAD] is True
    assert p.INPUT_RETURN_SAMPLED_TOKENS not in seen_payloads[0]
    assert seen_payloads[0][p.INPUT_SKIP_WIRE_HIDDEN] is True
    assert seen_payloads[0][p.INPUT_CACHE_DEVICE_HIDDEN] is True
    assert draft._pending_target_dev_handle == 101

    # 2. Target verify with compute_lm_head=True, return_sampled_tokens=True -> caches handle 202.
    next_mode["kind"] = "sampled"
    attn_ver = SimpleNamespace(
        is_prefill=True, is_target_verify=True,
        input_lengths=torch.tensor([3], dtype=torch.int32),
        prefix_lengths=torch.tensor([3], dtype=torch.int32),
        sequence_lengths=torch.tensor([], dtype=torch.int32),
        kv_cache_kernel_block_id=torch.tensor([[0]], dtype=torch.int32),
        kv_cache_block_id=torch.tensor([[0]], dtype=torch.int32),
        cache_store_inputs=None, cache_store_writer=None,
    )
    in_ver = make_py_inputs(torch.tensor([12, 20, 21], dtype=torch.int32), attn_ver, compute_lm_head=True, return_sampled_tokens=True)
    out_ver = target.forward(in_ver)
    assert out_ver.hidden_states.shape == (0, 0)
    assert out_ver.sampled_tokens.tolist() == [7, 8, 9]
    assert seen_payloads[1][p.INPUT_COMPUTE_LM_HEAD] is True
    assert seen_payloads[1][p.INPUT_RETURN_SAMPLED_TOKENS] is True
    assert seen_payloads[1][p.INPUT_CACHE_DEVICE_HIDDEN] is True
    assert draft._pending_target_dev_handle == 202


def test_mixed_pd_merge_outputs():
    d = _FakeOutputs(torch.ones((1, 4), dtype=torch.bfloat16))
    p_o = _FakeOutputs(torch.ones((2, 4), dtype=torch.bfloat16))
    d.logits = torch.ones((1, 8), dtype=torch.float32)
    p_o.logits = torch.zeros((2, 8), dtype=torch.float32)
    d.sampled_tokens = torch.tensor([1], dtype=torch.int32)
    p_o.sampled_tokens = torch.tensor([2, 3], dtype=torch.int32)
    merged = _merge_outputs(d, p_o, _FakeOutputs)
    assert merged.logits.shape == (3, 8)
    assert merged.sampled_tokens.tolist() == [1, 2, 3]


def test_mtp_commit_and_propose_batch_and_kv_fallback_and_propose_batch():
    assert TpuDsparkDraftProxyBase.mtp_commit_and_propose_batch is None
    assert TpuDsparkDraftProxyBase.mtp_propose_batch is None

    # Verify KV write span bounds checker directly.
    assert check_draft_write_span([[0, 1]], [10], [4], 16) is True
    assert check_draft_write_span([[0]], [14], [4], 16) is False
    assert check_draft_write_span([[0, -1]], [14], [4], 16) is False

    cfg = _make_cfg()
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)
    draft = TpuMtpDraftProxyBase(cfg, par1, weight=None, max_generate_batch_size=4, gen_num_per_circle=3)

    round_calls = []
    propose_calls = []
    seed_wire = _arr_to_wire(np.ones((2, 4), dtype=np.uint16), "bfloat16")

    class _FakeClient:
        def mtp_commit_and_propose(self, payload):
            round_calls.append(dict(payload))
            if int(payload[p.MTP_INPUT_NUM_TOKENS]) == 1:
                return {"draft_tokens": [[31], [32]], "draft_hiddens": seed_wire}
            return {"draft_tokens": [[41, 42, 43], [51, 52, 53]]}

        def mtp_propose(self, payload):
            propose_calls.append(dict(payload))
            return {"draft_tokens": [[61, 62], [71, 72]]}

    draft._native_pd_bridge = None
    draft._client = _FakeClient()
    draft._pending_target_dev_handle = 555

    # Case 1: full span fits -> uses device handle 555, skips wire hiddens, returns (tokens [2, 3], False).
    acc = torch.tensor([[1, 2, 0], [3, 4, 5]], dtype=torch.int32)
    acc_len = torch.tensor([2, 3], dtype=torch.int32)
    kv_blks = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    seq_lens = torch.tensor([10, 10], dtype=torch.int32)
    toks, fb = draft.mtp_commit_and_propose_batch(acc, acc_len, torch.empty((0, 0), dtype=torch.bfloat16), kv_blks, seq_lens, 3)
    assert fb is False
    assert toks.tolist() == [[41, 42, 43], [51, 52, 53]]
    assert draft._pending_target_dev_handle is None
    assert round_calls[0][p.MTP_INPUT_PAIRED_HIDDENS_HANDLE] == 555
    assert round_calls[0][p.MTP_INPUT_SKIP_WIRE_HIDDENS] is True
    assert round_calls[0][p.MTP_INPUT_NUM_TOKENS] == 3

    # Case 2: proposal overflows 1-block budget (15 + 2 + 2 = 19 > 16) -> kv_fallback_needed=True, caches _pending_seed_hiddens.
    toks_fb, fb2 = draft.mtp_commit_and_propose_batch(
        acc, torch.tensor([1, 1], dtype=torch.int32),
        torch.ones((2, 4), dtype=torch.bfloat16),
        torch.tensor([[0, -1], [2, -1]], dtype=torch.int32),
        torch.tensor([15, 15], dtype=torch.int32),
        3,
    )
    assert fb2 is True
    assert toks_fb.tolist() == [[31], [32]]
    assert round_calls[1][p.MTP_INPUT_NUM_TOKENS] == 1
    assert round_calls[1][p.MTP_INPUT_SKIP_WIRE_HIDDENS] is False
    assert draft._pending_seed_hiddens == seed_wire

    # Case 3: mtp_propose_batch with empty seed_hiddens pops cached _pending_seed_hiddens.
    prop = draft.mtp_propose_batch(
        torch.tensor([31, 32], dtype=torch.int32),
        torch.empty((0, 0), dtype=torch.bfloat16),
        torch.tensor([[0, 4], [2, 5]], dtype=torch.int32),
        torch.tensor([16, 16], dtype=torch.int32),
        2,
    )
    assert prop.tolist() == [[61, 62], [71, 72]]
    assert draft._pending_seed_hiddens is None
    assert propose_calls[0][p.MTP_INPUT_SEED_HIDDENS] == seed_wire
    assert propose_calls[0][p.MTP_INPUT_NUM_TOKENS] == 2


def test_qwen38_model_proxy_extra_args_propagates_device_caps():
    face = SimpleNamespace(
        model_config=SimpleNamespace(attn_config=SimpleNamespace(size_per_head=128)),
        _kv_cache_tag="full",
        _last_runner_state={"mtp_enabled": True, "supports_device_lm_head": True, "supports_device_sampling": True},
        _last_runner_mtp_enabled=lambda: True,
        _native_pd_extra_options=lambda: None,
    )
    extra = TpuQwen38Model._proxy_extra_args(face)
    kw = extra.to_kwargs()
    assert kw["supports_device_lm_head"] is True
    assert kw["supports_device_sampling"] is True


def test_async_consumer_max_in_flight2_overlapping_handles_and_no_sync_v1_fallback():
    cfg = _make_cfg()
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)
    target = TpuProxyModel(
        cfg, par1, weight=None, max_generate_batch_size=4, capture_aux_hidden=True,
        supports_device_lm_head=True, supports_device_sampling=True,
    )
    draft = TpuMtpDraftQwen38ProxyModel(cfg, par1, weight=None, max_generate_batch_size=4, gen_num_per_circle=2)
    target.register_draft_kv_model(draft)

    sync_calls = []
    submit_payloads = []
    fetch_handles = []
    commit_payloads = []

    class _FakeAsyncWorkerClient:
        def __init__(self):
            self._seq = 0
            self._dev_by_handle = {}
            self._tok_by_handle = {}

        def health(self):
            return {"ok": True, "protocol_version": p.PROTOCOL_VERSION_V2}

        def forward(self, payload):
            sync_calls.append(dict(payload))
            raise AssertionError("sync v1 forward() must never be called for MODE_DECODE")

        def forward_submit(self, payload, *, client_window=2):
            assert client_window >= 2
            self._seq += 1
            h = self._seq
            dev_h = 500 + h
            self._dev_by_handle[h] = dev_h
            self._tok_by_handle[h] = np.array([10 + h], dtype=np.int32)
            submit_payloads.append(dict(payload))
            return {
                "handle": h,
                "in_flight": len(self._dev_by_handle),
                "queue_ahead": len(self._dev_by_handle) - 1,
                "shape": [1, 4],
                "dtype": "bfloat16",
                "bucket": "seq1",
                "mode": p.MODE_DECODE,
                p.DEVICE_HIDDEN_HANDLE_KEY: dev_h,
            }

        def forward_fetch(self, handle, *, block=True, timeout_ms=30000):
            del block, timeout_ms
            fetch_handles.append(int(handle))
            dev_h = self._dev_by_handle.pop(int(handle))
            tok = self._tok_by_handle.pop(int(handle))
            return {
                "ready": True,
                "handle": int(handle),
                "in_flight": len(self._dev_by_handle),
                "unconfirmed": len(self._dev_by_handle),
                p.WIRE_HIDDEN_SKIPPED_KEY: True,
                p.DEVICE_HIDDEN_HANDLE_KEY: dev_h,
                p.OUTPUT_SAMPLED_TOKENS: _arr_to_wire(tok, "int32"),
            }

        def mtp_commit_and_propose(self, payload):
            commit_payloads.append(dict(payload))
            h_idx = len(commit_payloads)
            return {"draft_tokens": [[20 + h_idx, 30 + h_idx]]}

    worker_client = _FakeAsyncWorkerClient()
    bridge = NativePdBridge(("127.0.0.1", 9790), client=worker_client)
    bridge.enabled = True
    bridge.supports_async = True
    target._native_pd_bridge = bridge
    draft._native_pd_bridge = None
    draft._client = worker_client

    with patch.dict("os.environ", {"RTP_TPU_ASYNC_FORWARD": "1"}):
        assert target._resolve_forward_transport() == TpuProxyModel.TRANSPORT_ASYNC_CONSUMER
        attn_0 = SimpleNamespace(
            is_prefill=False, is_target_verify=False,
            input_lengths=torch.tensor([], dtype=torch.int32),
            prefix_lengths=torch.tensor([3], dtype=torch.int32),
            sequence_lengths=torch.tensor([3], dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor([[0, 1]], dtype=torch.int32),
            kv_cache_block_id=torch.tensor([[0, 1]], dtype=torch.int32),
            cache_store_inputs=None, cache_store_writer=None,
        )
        attn_1 = SimpleNamespace(
            is_prefill=False, is_target_verify=False,
            input_lengths=torch.tensor([], dtype=torch.int32),
            prefix_lengths=torch.tensor([4], dtype=torch.int32),
            sequence_lengths=torch.tensor([4], dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor([[0, 1]], dtype=torch.int32),
            kv_cache_block_id=torch.tensor([[0, 1]], dtype=torch.int32),
            cache_store_inputs=None, cache_store_writer=None,
        )
        in0 = make_py_inputs(torch.tensor([101], dtype=torch.int32), attn_0, compute_lm_head=True, return_sampled_tokens=True)
        in1 = make_py_inputs(torch.tensor([102], dtype=torch.int32), attn_1, compute_lm_head=True, return_sampled_tokens=True)

        # Overlap 2 submits before fetching either.
        ack0, ctx0 = target.forward_submit(in0, client_window=2, skip_wire_hidden=True, cache_device_hidden=True)
        ack1, ctx1 = target.forward_submit(in1, client_window=2, skip_wire_hidden=True, cache_device_hidden=True)
        assert ack0.handle == 1 and ack1.handle == 2
        assert target._async_forward.in_flight_depth == 2
        assert target.device_hidden_handle_for(ack0.handle) == 501
        assert target.device_hidden_handle_for(ack1.handle) == 502

        # Fetch both before draft consume -> both handles 501, 502 preserved in FIFO order!
        out0 = target.forward_fetch(ack0.handle, ctx0)
        out1 = target.forward_fetch(ack1.handle, ctx1)
        assert out0.sampled_tokens.tolist() == [11]
        assert out1.sampled_tokens.tolist() == [12]
        assert target.device_hidden_handle_for(ack0.handle) == 501
        assert target.device_hidden_handle_for(ack1.handle) == 502
        assert sync_calls == []
        assert submit_payloads[0][p.INPUT_RETURN_SAMPLED_TOKENS] is True
        assert submit_payloads[0][p.INPUT_SKIP_WIRE_HIDDEN] is True
        assert submit_payloads[0][p.INPUT_CACHE_DEVICE_HIDDEN] is True

        # Draft consumes step_0 (501) then step_1 (502) in exact FIFO order without overwriting!
        acc = torch.tensor([[11]], dtype=torch.int32)
        acc_len = torch.tensor([1], dtype=torch.int32)
        blks = torch.tensor([[0, 1]], dtype=torch.int32)
        toks0, fb0 = draft.mtp_commit_and_propose_batch(acc, acc_len, torch.empty((0, 0), dtype=torch.bfloat16), blks, torch.tensor([4], dtype=torch.int32), 2)
        toks1, fb1 = draft.mtp_commit_and_propose_batch(acc, acc_len, torch.empty((0, 0), dtype=torch.bfloat16), blks, torch.tensor([5], dtype=torch.int32), 2)
        assert fb0 is False and fb1 is False
        assert toks0.tolist() == [[21, 31]] and toks1.tolist() == [[22, 32]]
        assert commit_payloads[0][p.MTP_INPUT_PAIRED_HIDDENS_HANDLE] == 501
        assert commit_payloads[1][p.MTP_INPUT_PAIRED_HIDDENS_HANDLE] == 502


def test_overlapping_kv_fallback_seed_hiddens_and_dspark_preserves_hidden_states_and_glm53_compat():
    cfg = _make_cfg()
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)

    # 1. DSpARK target verify does NOT strip all_hidden_states even when supports_device_lm_head=True.
    target_ds = TpuProxyModel(
        cfg, par1, weight=None, max_generate_batch_size=4, capture_aux_hidden=True,
        supports_device_lm_head=True, supports_device_sampling=True,
    )
    draft_ds = TpuDsparkDraftProxyBase(cfg, par1, weight=None, max_generate_batch_size=4, gen_num_per_circle=2)
    target_ds.register_draft_kv_model(draft_ds)
    seen_target_payloads = []
    seen_dspark_payloads = []
    h_wire = _arr_to_wire(np.ones((2, 4), dtype=np.uint16), "bfloat16")

    class _DsparkAsync:
        def forward(self, payload):
            seen_target_payloads.append(dict(payload))
            return {
                "hidden_states": h_wire,
                p.OUTPUT_SAMPLED_TOKENS: _arr_to_wire(np.array([5, 6], dtype=np.int32), "int32"),
            }

    class _DsparkDraftClient:
        def forward(self, payload):
            seen_dspark_payloads.append(dict(payload))
            return {"hidden_states": h_wire}

    target_ds._async_forward = _DsparkAsync()
    target_ds._forward_transport = TpuProxyModel.TRANSPORT_ASYNC_CONSUMER
    attn_tv = SimpleNamespace(
        is_prefill=True, is_target_verify=True,
        input_lengths=torch.tensor([2], dtype=torch.int32),
        prefix_lengths=torch.tensor([4], dtype=torch.int32),
        sequence_lengths=torch.tensor([], dtype=torch.int32),
        kv_cache_kernel_block_id=torch.tensor([[0]], dtype=torch.int32),
        kv_cache_block_id=torch.tensor([[0]], dtype=torch.int32),
        cache_store_inputs=None, cache_store_writer=None,
    )
    in_tv = make_py_inputs(torch.tensor([1, 2], dtype=torch.int32), attn_tv, compute_lm_head=True, return_sampled_tokens=True)
    out_tv = target_ds.forward(in_tv)
    assert p.INPUT_SKIP_WIRE_HIDDEN not in seen_target_payloads[0]
    assert out_tv.hidden_states.shape == (2, 4)
    assert out_tv.sampled_tokens.tolist() == [5, 6]

    # DSpARK forward_propose / forward_commit still work cleanly without handle stripping.
    draft_ds._async_forward = _DsparkDraftClient()
    draft_ds._forward_transport = TpuProxyModel.TRANSPORT_ASYNC_CONSUMER
    draft_ds._capture_aux_hidden = False
    draft_ds.forward_propose(make_py_inputs(torch.tensor([5, 0], dtype=torch.int32), attn_tv))
    assert seen_dspark_payloads[0]["dspark_phase"] == "propose"

    # 2. Overlapping KV fallback step_0 + full_span_ok step_1 does NOT wipe step_0 _pending_seed_hiddens!
    draft_q = TpuMtpDraftProxyBase(cfg, par1, weight=None, max_generate_batch_size=4, gen_num_per_circle=2)
    seed0_wire = _arr_to_wire(np.full((1, 4), 7, dtype=np.uint16), "bfloat16")
    propose_seen = []

    class _OverlapClient:
        def mtp_commit_and_propose(self, payload):
            if int(payload[p.MTP_INPUT_NUM_TOKENS]) == 1:
                return {"draft_tokens": [[81]], "draft_hiddens": seed0_wire}
            return {"draft_tokens": [[91, 92], [93, 94]]}  # bucketed s_b=2 > batch=1

        def mtp_propose(self, payload):
            propose_seen.append(dict(payload))
            return {"draft_tokens": [[82, 83], [0, 0]]}

    draft_q._native_pd_bridge = None
    draft_q._client = _OverlapClient()
    # Step 0 hits KV fallback (15 + 1 + 2 = 18 > 16)
    _, fb_a = draft_q.mtp_commit_and_propose_batch(
        torch.tensor([[1]], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
        torch.ones((1, 4), dtype=torch.bfloat16), torch.tensor([[0, -1]], dtype=torch.int32),
        torch.tensor([15], dtype=torch.int32), 2,
    )
    assert fb_a is True
    # Step 1 (different stream block=3) succeeds full_span_ok -> must NOT wipe Step 0's seed hiddens!
    toks_b, fb_b = draft_q.mtp_commit_and_propose_batch(
        torch.tensor([[2]], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
        torch.ones((1, 4), dtype=torch.bfloat16), torch.tensor([[3, 4]], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32), 2,
    )
    assert fb_b is False and toks_b.tolist() == [[91, 92]]
    # Step 0's mtp_propose_batch still recovers seed0_wire and slices bucketed [2, 2] -> [1, 2]!
    prop_a = draft_q.mtp_propose_batch(
        torch.tensor([81], dtype=torch.int32), torch.empty((0, 0), dtype=torch.bfloat16),
        torch.tensor([[0, 5]], dtype=torch.int32), torch.tensor([16], dtype=torch.int32), 2,
    )
    assert prop_a.tolist() == [[82, 83]]
    assert propose_seen[0][p.MTP_INPUT_SEED_HIDDENS] == seed0_wire

    # 3. GLM-5.3 alignment: _proxy_extra_args keeps device lm_head/sampling False, page_size=1024 + 3D multi-group blocks work.
    glm53_face = SimpleNamespace(
        model_config=SimpleNamespace(attn_config=SimpleNamespace(size_per_head=128)),
        _last_runner_mtp_enabled=lambda: True,
        _resolved_max_prefill_tokens=lambda: 8192,
        _native_pd_extra_options=lambda **_kw: None,
    )
    glm53_extra = TpuGlm53Model._proxy_extra_args(glm53_face).to_kwargs()
    assert glm53_extra.get("supports_device_lm_head", False) is False
    assert glm53_extra.get("supports_device_sampling", False) is False
    assert glm53_extra.get("capture_aux_hidden") is True

    glm53_cfg = SimpleNamespace(
        max_seq_len=4096, vocab_size=32, hidden_size=4,
        attn_config=SimpleNamespace(tokens_per_block=1024, kernel_tokens_per_block=1024, head_num=1, kv_head_num=1, size_per_head=4),
        hybrid_attention_config=SimpleNamespace(hybrid_attention_types=[]),
    )
    draft_glm = TpuMtpDraftGlm53ProxyModel(
        glm53_cfg, par1, weight=None, max_generate_batch_size=4, gen_num_per_circle=2,
        kv_cache_tag="default", native_pd_tags=("default", "indexer_kv"),
    )
    seen_glm = []

    class _GlmClient:
        def mtp_commit_and_propose(self, payload):
            seen_glm.append(dict(payload))
            return {"draft_tokens": [[1, 2], [0, 0]]}

    draft_glm._native_pd_bridge = None
    draft_glm._client = _GlmClient()
    kv_3d_glm = torch.tensor([[[7, -1]], [[99, -1]]], dtype=torch.int32)
    toks_glm, fb_glm = draft_glm.mtp_commit_and_propose_batch(
        torch.tensor([[10]], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
        torch.ones((1, 4), dtype=torch.bfloat16), kv_3d_glm,
        torch.tensor([1020], dtype=torch.int32), 2,
    )
    assert fb_glm is False  # 1020 + 1 + 2 = 1023 <= 1024 -> fits 1 block!
    assert seen_glm[0][p.MTP_INPUT_DRAFT_BLOCK_TABLES] == [[7, 0]]
    assert toks_glm.tolist() == [[1, 2]]


def test_chunked_prefill_skip_wire_and_capture_aux_hidden():
    cfg = _make_cfg()
    cfg.attn_config.tokens_per_block = 4
    cfg.attn_config.kernel_tokens_per_block = 4
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)

    for cap_aux in (False, True):
        seen_payloads = []
        target = TpuProxyModel(
            cfg, par1, weight=None, max_generate_batch_size=4,
            capture_aux_hidden=cap_aux, max_prefill_tokens=4,
            supports_device_lm_head=True, supports_device_sampling=True,
        )

        class _ChunkAsync:
            def forward(self, payload):
                seen_payloads.append(dict(payload))
                q_tot = len(payload[p.INPUT_TOKEN_IDS])
                out = {}
                if payload.get(p.INPUT_SKIP_WIRE_HIDDEN) is True:
                    out[p.WIRE_HIDDEN_SKIPPED_KEY] = True
                else:
                    out["hidden_states"] = _arr_to_wire(np.ones((q_tot, 4), dtype=np.uint16), "bfloat16")
                if payload.get(p.INPUT_CAPTURE_AUX_HIDDEN):
                    out[p.AUX_HIDDEN_STATES_KEY] = _arr_to_wire(np.full((q_tot, 8), 2, dtype=np.uint16), "bfloat16")
                if payload.get(p.INPUT_COMPUTE_LM_HEAD):
                    out[p.OUTPUT_SAMPLED_TOKENS] = _arr_to_wire(np.array([99], dtype=np.int32), "int32")
                return out

        target._async_forward = _ChunkAsync()
        target._forward_transport = TpuProxyModel.TRANSPORT_ASYNC_CONSUMER
        attn = SimpleNamespace(
            is_prefill=True, is_target_verify=False,
            input_lengths=torch.tensor([10], dtype=torch.int32),
            prefix_lengths=torch.tensor([0], dtype=torch.int32),
            sequence_lengths=torch.tensor([], dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor([[0]], dtype=torch.int32),
            kv_cache_block_id=torch.tensor([[0]], dtype=torch.int32),
            cache_store_inputs=None, cache_store_writer=None,
        )
        in_pre = make_py_inputs(
            torch.arange(10, dtype=torch.int32), attn, compute_lm_head=True, return_sampled_tokens=True,
        )
        out = target.forward(in_pre)
        assert len(seen_payloads) == 3  # 4 + 4 + 2
        assert [bool(pl.get(p.INPUT_COMPUTE_LM_HEAD, False)) for pl in seen_payloads] == [False, False, True]
        assert out.sampled_tokens.tolist() == [99]
        if cap_aux:
            assert all(p.INPUT_SKIP_WIRE_HIDDEN not in pl for pl in seen_payloads)
            assert out.hidden_states.shape == (10, 4)
            assert out.mtp_target_hidden_states.shape == (10, 8)
        else:
            assert all(pl.get(p.INPUT_SKIP_WIRE_HIDDEN) is True for pl in seen_payloads)
            assert out.hidden_states.shape == (0, 0)


def test_proxy_forward_need_all_logits_and_full_hidden_preserve_wires():
    cfg = _make_cfg()
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)
    for flag_name in ("need_all_logits", "need_all_hidden_states", "capture_hidden_states"):
        seen = []
        target = TpuProxyModel(
            cfg, par1, weight=None, max_generate_batch_size=4,
            capture_aux_hidden=True, supports_device_lm_head=True, supports_device_sampling=True,
        )

        class _FullAsync:
            def forward(self, payload):
                seen.append(dict(payload))
                return {
                    "hidden_states": _arr_to_wire(np.ones((4, 4), dtype=np.uint16), "bfloat16"),
                    p.AUX_HIDDEN_STATES_KEY: _arr_to_wire(np.ones((4, 8), dtype=np.uint16), "bfloat16"),
                    p.OUTPUT_LOGITS: _arr_to_wire(np.zeros((4, 3), dtype=np.float32), "float32"),
                }

        target._async_forward = _FullAsync()
        target._forward_transport = TpuProxyModel.TRANSPORT_ASYNC_CONSUMER
        attn = SimpleNamespace(
            is_prefill=True, is_target_verify=False,
            input_lengths=torch.tensor([4], dtype=torch.int32),
            prefix_lengths=torch.tensor([0], dtype=torch.int32),
            sequence_lengths=torch.tensor([], dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor([[0]], dtype=torch.int32),
            kv_cache_block_id=torch.tensor([[0]], dtype=torch.int32),
            cache_store_inputs=None, cache_store_writer=None,
        )
        inp = make_py_inputs(torch.tensor([1, 2, 3, 4], dtype=torch.int32), attn, compute_lm_head=True)
        if flag_name == "need_all_logits":
            inp.need_all_logits = True
        elif flag_name == "need_all_hidden_states":
            inp.need_all_hidden_states = True
        elif flag_name == "capture_hidden_states":
            inp.capture_hidden_states = True
        out = target.forward(inp)
        assert p.INPUT_SKIP_WIRE_HIDDEN not in seen[0]
        assert p.INPUT_LAST_TOKEN_ONLY not in seen[0]
        if flag_name == "need_all_logits":
            assert seen[0][p.INPUT_NEED_ALL_LOGITS] is True
        else:
            assert p.INPUT_NEED_ALL_LOGITS not in seen[0]
        assert out.hidden_states.shape == (4, 4)
        assert out.logits.shape == (4, 3)


def test_mixed_kv_fallback_and_seed_map_strict_eviction_and_glm53_3d():
    from rtp_llm.tpu.engine.models.draft_outputs import _clean_block_rows, _store_pending_seed_hiddens

    cfg = _make_cfg()
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)
    draft = TpuMtpDraftProxyBase(cfg, par1, weight=None, max_generate_batch_size=4, gen_num_per_circle=2)
    seed_b_wire = _arr_to_wire(np.full((1, 4), 5, dtype=np.uint16), "bfloat16")
    propose_seen = []

    class _MixedClient:
        def mtp_commit_and_propose(self, payload):
            if int(payload[p.MTP_INPUT_NUM_TOKENS]) == 1:
                return {"draft_tokens": [[77]], "draft_hiddens": seed_b_wire}
            return {"draft_tokens": [[11, 12]]}

        def mtp_propose(self, payload):
            propose_seen.append(dict(payload))
            return {"draft_tokens": [[78, 79] for _ in payload[p.MTP_INPUT_SEED_TOKENS]]}

    draft._native_pd_bridge = None
    draft._client = _MixedClient()

    # Stream A succeeds full_span_ok; Stream B hits kv_fallback_needed (1-row seed in map).
    toks_a, fb_a = draft.mtp_commit_and_propose_batch(
        torch.tensor([[1]], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
        torch.ones((1, 4), dtype=torch.bfloat16), torch.tensor([[1, 2]], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32), 2,
    )
    assert fb_a is False and toks_a.tolist() == [[11, 12]]
    toks_b, fb_b = draft.mtp_commit_and_propose_batch(
        torch.tensor([[2]], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
        torch.ones((1, 4), dtype=torch.bfloat16), torch.tensor([[8, -1]], dtype=torch.int32),
        torch.tensor([15], dtype=torch.int32), 2,
    )
    assert fb_b is True and toks_b.tolist() == [[77]]

    # Mixed [A, B] batch call without A's seed must fail loudly instead of falling back to B's [1, 4] tensor!
    try:
        draft.mtp_propose_batch(
            torch.tensor([11, 77], dtype=torch.int32), torch.empty((0, 0), dtype=torch.bfloat16),
            torch.tensor([[1, 2], [8, 9]], dtype=torch.int32), torch.tensor([3, 16], dtype=torch.int32), 2,
        )
        raise AssertionError("expected ValueError on partial seed_map miss")
    except ValueError:
        pass

    # Subset [B] call from C++ MtpExecutor::resolveFusedHeadProposals pops B cleanly.
    prop_b = draft.mtp_propose_batch(
        torch.tensor([77], dtype=torch.int32), torch.empty((0, 0), dtype=torch.bfloat16),
        torch.tensor([[8, 9]], dtype=torch.int32), torch.tensor([16], dtype=torch.int32), 2,
    )
    assert prop_b.tolist() == [[78, 79]]
    assert propose_seen[0][p.MTP_INPUT_SEED_HIDDENS] == seed_b_wire

    # GLM-5.3 [1, B, H] wire & bucketed [4, 4] wire for B=2 populate seed_map cleanly.
    glm_wire = _arr_to_wire(np.ones((1, 2, 4), dtype=np.uint16), "bfloat16")
    _store_pending_seed_hiddens(draft, [[10], [11]], [5, 6], [[31], [32]], glm_wire)
    assert len(draft._pending_seed_hiddens_map) == 2
    assert draft.mtp_propose_batch(
        torch.tensor([31, 32], dtype=torch.int32), torch.empty((0, 0), dtype=torch.bfloat16),
        torch.tensor([[10], [11]], dtype=torch.int32), torch.tensor([5, 6], dtype=torch.int32), 2,
    ).shape == (2, 2)

    bucket_wire = _arr_to_wire(np.ones((4, 4), dtype=np.uint16), "bfloat16")
    _store_pending_seed_hiddens(draft, [[12], [13]], [7, 8], [[41], [42]], bucket_wire)
    assert len(draft._pending_seed_hiddens_map) == 2

    # 3D empty [G, 0, W] batch_size=0 in _clean_block_rows and bounded seed_map / rpc handle eviction.
    assert _clean_block_rows(torch.empty((2, 0, 4), dtype=torch.int32), batch_size=0, proxy=draft) == []
    for i in range(300):
        _store_pending_seed_hiddens(draft, [[100 + i]], [1], [[i]], _arr_to_wire(np.ones((1, 4), dtype=np.uint16), "bfloat16"))
    assert len(draft._pending_seed_hiddens_map) <= 256

    target = TpuProxyModel(cfg, par1, weight=None, max_generate_batch_size=4)
    for h in range(300):
        target._save_dev_handle_by_rpc(h, 1000 + h)
    assert len(target._dev_handles_by_rpc) <= 256


def test_capture_aux_hidden_mixed_split_chunked_need_all_logits_and_dup_seed_map():
    from rtp_llm.tpu.engine.models.draft_outputs import _pop_pending_seed_hiddens, _store_pending_seed_hiddens

    cfg = _make_cfg()
    cfg.attn_config.tokens_per_block = 4
    cfg.attn_config.kernel_tokens_per_block = 4
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)

    def _make_worker_stub(seen_payloads):
        class _WorkerStub:
            def forward(self, payload):
                seen_payloads.append(dict(payload))
                q_lens = payload[p.INPUT_Q_LENS]
                q_tot = len(payload[p.INPUT_TOKEN_IDS])
                out = {}
                if payload.get(p.INPUT_SKIP_WIRE_HIDDEN) is True:
                    out[p.WIRE_HIDDEN_SKIPPED_KEY] = True
                else:
                    out["hidden_states"] = _arr_to_wire(np.ones((q_tot, 4), dtype=np.uint16), "bfloat16")
                if payload.get(p.INPUT_CAPTURE_AUX_HIDDEN):
                    out[p.AUX_HIDDEN_STATES_KEY] = _arr_to_wire(np.full((q_tot, 8), 2, dtype=np.uint16), "bfloat16")
                if payload.get(p.INPUT_COMPUTE_LM_HEAD):
                    # Mirror worker _select_rows_for_lm_head contract: [n_seq] unless need_all_logits or is_target_verify.
                    rows = q_tot if (payload.get(p.INPUT_NEED_ALL_LOGITS) or payload.get(p.INPUT_IS_TARGET_VERIFY)) else len(q_lens)
                    if payload.get(p.INPUT_RETURN_SAMPLED_TOKENS):
                        out[p.OUTPUT_SAMPLED_TOKENS] = _arr_to_wire(np.arange(rows, dtype=np.int32) + 10, "int32")
                    else:
                        out[p.OUTPUT_LOGITS] = _arr_to_wire(np.zeros((rows, 6), dtype=np.float32), "float32")
                return out

        return _WorkerStub()

    # 1. Mixed budget split with capture_aux_hidden=True must NOT skip_wire on decode substep (zero torch.cat crash).
    for cap_aux in (True, False):
        seen = []
        target = TpuProxyModel(
            cfg, par1, weight=None, max_generate_batch_size=4,
            capture_aux_hidden=cap_aux, max_prefill_tokens=4,
            supports_device_lm_head=True, supports_device_sampling=True,
        )
        target._async_forward = _make_worker_stub(seen)
        target._forward_transport = TpuProxyModel.TRANSPORT_ASYNC_CONSUMER
        attn_mix = SimpleNamespace(
            is_prefill=True, is_target_verify=False,
            input_lengths=torch.tensor([1, 5], dtype=torch.int32),
            prefix_lengths=torch.tensor([0], dtype=torch.int32),
            sequence_lengths=torch.tensor([3], dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
            kv_cache_block_id=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
            cache_store_inputs=None, cache_store_writer=None,
        )
        in_mix = make_py_inputs(
            torch.arange(6, dtype=torch.int32), attn_mix, compute_lm_head=True, return_sampled_tokens=True,
        )
        out_mix = target.forward(in_mix)
        assert out_mix.sampled_tokens.shape == (2,)
        if cap_aux:
            assert all(p.INPUT_SKIP_WIRE_HIDDEN not in pl for pl in seen)
            assert out_mix.hidden_states.shape == (6, 4)
            assert out_mix.mtp_target_hidden_states.shape == (6, 8)
        else:
            assert all(pl.get(p.INPUT_SKIP_WIRE_HIDDEN) is True for pl in seen)
            assert out_mix.hidden_states.shape == (0, 0)

    # 2. Multi-seq chunked prefill (q_lens=[3, 10], cap=4) & chunked need_all_logits=True -> (2,) sampled / (10, 6) logits.
    seen_ms = []
    target_ms = TpuProxyModel(
        cfg, par1, weight=None, max_generate_batch_size=4,
        capture_aux_hidden=True, max_prefill_tokens=4,
        supports_device_lm_head=True, supports_device_sampling=True,
    )
    target_ms._async_forward = _make_worker_stub(seen_ms)
    target_ms._forward_transport = TpuProxyModel.TRANSPORT_ASYNC_CONSUMER
    attn_ms = SimpleNamespace(
        is_prefill=True, is_target_verify=False,
        input_lengths=torch.tensor([3, 10], dtype=torch.int32),
        prefix_lengths=torch.tensor([0, 0], dtype=torch.int32),
        sequence_lengths=torch.tensor([], dtype=torch.int32),
        kv_cache_kernel_block_id=torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32),
        kv_cache_block_id=torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32),
        cache_store_inputs=None, cache_store_writer=None,
    )
    out_ms = target_ms.forward(make_py_inputs(torch.arange(13, dtype=torch.int32), attn_ms, compute_lm_head=True, return_sampled_tokens=True))
    assert out_ms.hidden_states.shape == (13, 4)
    assert out_ms.mtp_target_hidden_states.shape == (13, 8)
    assert out_ms.sampled_tokens.shape == (2,)
    assert all(p.INPUT_NEED_ALL_LOGITS not in pl for pl in seen_ms)

    seen_nl = []
    target_ms._async_forward = _make_worker_stub(seen_nl)
    attn_10 = SimpleNamespace(
        is_prefill=True, is_target_verify=False,
        input_lengths=torch.tensor([10], dtype=torch.int32),
        prefix_lengths=torch.tensor([0], dtype=torch.int32),
        sequence_lengths=torch.tensor([], dtype=torch.int32),
        kv_cache_kernel_block_id=torch.tensor([[0, 1, 2]], dtype=torch.int32),
        kv_cache_block_id=torch.tensor([[0, 1, 2]], dtype=torch.int32),
        cache_store_inputs=None, cache_store_writer=None,
    )
    in_nl = make_py_inputs(torch.arange(10, dtype=torch.int32), attn_10, compute_lm_head=True, return_sampled_tokens=False)
    in_nl.need_all_logits = True
    out_nl = target_ms.forward(in_nl)
    assert out_nl.logits.shape == (10, 6)
    assert all(pl.get(p.INPUT_NEED_ALL_LOGITS) is True for pl in seen_nl)

    # 3. Non-chunked capture_aux_hidden=True with drafts=[] preserves full hidden (4, 4) while emitting (1,) sampled_tokens.
    seen_nc = []
    target_nc = TpuProxyModel(
        cfg, par1, weight=None, max_generate_batch_size=4,
        capture_aux_hidden=True, supports_device_lm_head=True, supports_device_sampling=True,
    )
    target_nc._async_forward = _make_worker_stub(seen_nc)
    target_nc._forward_transport = TpuProxyModel.TRANSPORT_ASYNC_CONSUMER
    attn_nc = SimpleNamespace(
        is_prefill=True, is_target_verify=False,
        input_lengths=torch.tensor([4], dtype=torch.int32),
        prefix_lengths=torch.tensor([0], dtype=torch.int32),
        sequence_lengths=torch.tensor([], dtype=torch.int32),
        kv_cache_kernel_block_id=torch.tensor([[0]], dtype=torch.int32),
        kv_cache_block_id=torch.tensor([[0]], dtype=torch.int32),
        cache_store_inputs=None, cache_store_writer=None,
    )
    out_nc = target_nc.forward(make_py_inputs(torch.arange(4, dtype=torch.int32), attn_nc, compute_lm_head=True, return_sampled_tokens=True))
    assert out_nc.hidden_states.shape == (4, 4)
    assert out_nc.sampled_tokens.shape == (1,)
    assert p.INPUT_NEED_ALL_LOGITS not in seen_nc[0]

    # 4. _pop_pending_seed_hiddens duplicate-key multiplicity guard returns None without IndexError.
    draft_dup = TpuMtpDraftProxyBase(cfg, par1, weight=None, max_generate_batch_size=4, gen_num_per_circle=2)
    one_row_wire = _arr_to_wire(np.ones((1, 4), dtype=np.uint16), "bfloat16")
    _store_pending_seed_hiddens(draft_dup, [[7]], [5], [[99]], one_row_wire)
    assert _pop_pending_seed_hiddens(draft_dup, [[7], [7]], [5, 5], [99, 99]) is None
    assert len(draft_dup._pending_seed_hiddens_map[(7, 5, 99)]) == 1
    popped = _pop_pending_seed_hiddens(draft_dup, [[7]], [5], [99])
    assert popped is not None and popped[2] == [1, 4]


def test_mtp_draft_proxy_prefill_role_disables_commit_and_seed_shape():
    """Verify PREFILL draft proxy disables mtp_commit_and_propose_batch (preventing kickoff hang) + extract_seed_hidden_shape."""
    from rtp_llm.tpu.engine.models.base import extract_seed_hidden_shape

    cfg = _make_cfg()
    par_p = FakeParallelismConfig(tp_size=1, world_size=1, role_type="PREFILL")
    par_d = FakeParallelismConfig(tp_size=1, world_size=1, role_type="DECODE")
    d_pre = TpuMtpDraftProxyBase(cfg, par_p, weight=None, max_generate_batch_size=4, gen_num_per_circle=3)
    d_dec = TpuMtpDraftProxyBase(cfg, par_d, weight=None, max_generate_batch_size=4, gen_num_per_circle=3)
    assert d_pre.mtp_commit_and_propose_batch is None
    assert d_dec.mtp_commit_and_propose_batch is not None and "__call__" in dir(d_dec.mtp_commit_and_propose_batch)

    assert extract_seed_hidden_shape({p.MTP_INPUT_SEED_HIDDENS: (b"abcd", "bfloat16", (2, 4))}) == [2, 4]
    assert extract_seed_hidden_shape({p.MTP_INPUT_SEED_HIDDENS: np.zeros((3, 5), dtype=np.float32)}) == [3, 5]
    assert extract_seed_hidden_shape({p.MTP_INPUT_SEED_HIDDENS: b"raw"}) is None
    assert extract_seed_hidden_shape({}) is None


def test_mtp_commit_and_propose_batch_handle_populates_paired_hidden_rows():
    """Verify paired_handle != None populates MTP_INPUT_PAIRED_HIDDEN_ROWS whenever sum(acc_lens) != B * verify_width."""
    cfg = _make_cfg()
    par_d = FakeParallelismConfig(tp_size=1, world_size=1, role_type="DECODE")
    draft = TpuMtpDraftProxyBase(cfg, par_d, weight=None, max_generate_batch_size=4, gen_num_per_circle=5)
    seen_payloads = []

    class _Client:
        def mtp_commit_and_propose(self, payload):
            seen_payloads.append(dict(payload))
            b_cnt = len(payload[p.MTP_INPUT_ACCEPTED_TOKENS])
            return {"draft_tokens": [[10, 11, 12, 13, 14] for _ in range(b_cnt)]}

    draft._native_pd_bridge = None
    draft._client = _Client()

    draft._pending_target_dev_handle = 701
    toks1, fb1 = draft.mtp_commit_and_propose_batch(
        torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        torch.empty((0, 0), dtype=torch.bfloat16),
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        5,
    )
    assert fb1 is False and toks1.shape == (1, 5)
    assert seen_payloads[0][p.MTP_INPUT_PAIRED_HIDDENS_HANDLE] == 701
    assert seen_payloads[0][p.MTP_INPUT_PAIRED_HIDDEN_ROWS] == [0, 1]

    draft._pending_target_dev_handle = 702
    toks2, fb2 = draft.mtp_commit_and_propose_batch(
        torch.tensor([[1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 50, 60]], dtype=torch.int32),
        torch.tensor([2, 3], dtype=torch.int32),
        torch.empty((0, 0), dtype=torch.bfloat16),
        torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        torch.tensor([4, 5], dtype=torch.int32),
        5,
    )
    assert fb2 is False and toks2.shape == (2, 5)
    assert seen_payloads[1][p.MTP_INPUT_PAIRED_HIDDEN_ROWS] == [0, 1, 6, 7, 8]

    draft._pending_target_dev_handle = 703
    _, fb3 = draft.mtp_commit_and_propose_batch(
        torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int32),
        torch.tensor([6], dtype=torch.int32),
        torch.empty((0, 0), dtype=torch.bfloat16),
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        5,
    )
    assert fb3 is False and p.MTP_INPUT_PAIRED_HIDDEN_ROWS not in seen_payloads[2]


def test_target_verify_bypasses_chunked_prefill_and_preserves_q_lens():
    """Verify F5: target verify bypasses max_prefill_tokens chunking and preserves q_lens when is_prefill=False."""
    cfg = _make_cfg()
    par1 = FakeParallelismConfig(tp_size=1, world_size=1)
    target = TpuProxyModel(cfg, par1, weight=None, max_generate_batch_size=4, max_prefill_tokens=4)

    for is_pre in (True, False):
        attn_tv = SimpleNamespace(
            is_prefill=is_pre, is_target_verify=True,
            input_lengths=torch.tensor([6], dtype=torch.int32),
            prefix_lengths=torch.tensor([17] if is_pre else [], dtype=torch.int32),
            sequence_lengths=torch.tensor([] if is_pre else [17], dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor([[0]], dtype=torch.int32),
            kv_cache_block_id=torch.tensor([[0]], dtype=torch.int32),
            cache_store_inputs=None, cache_store_writer=None,
        )
        in_tv = make_py_inputs(torch.arange(6, dtype=torch.int32), attn_tv, compute_lm_head=True, return_sampled_tokens=True)
        pl, _, _, mode, q_lens, seq_lens = target._prepare_step_payload(in_tv, allow_mixed=True)
        assert pl is not None and pl[p.INPUT_IS_TARGET_VERIFY] is True
        assert q_lens == [6] and seq_lens == [17] and pl[p.INPUT_Q_LENS] == [6]
        assert pl[p.INPUT_POSITIONS] == [17, 18, 19, 20, 21, 22]
        assert mode == p.MODE_DECODE
