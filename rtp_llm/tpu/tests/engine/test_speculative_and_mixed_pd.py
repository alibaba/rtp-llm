# -*- coding: utf-8 -*-
"""Critical speculative proxy (fused MTP, DSpARK async handles, PD+MM draft commit) and Mixed-PD tests."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest
import torch

from _ast_util import load_registry_namespace, load_torch_proxy_class
from _fakes import (
    FakeGptBase,
    FakeOutputs,
    FakeWorkerClient,
    bf16_wire,
    make_attn_stub as _attn,
    make_proxy_stub,
    make_py_inputs,
    patch_engine_cfg,
    tp1_model_cfg,
    tp1_parallel_cfg,
)
from rtp_llm.tpu import protocol
from rtp_llm.tpu.engine.models import base as _models_base
from rtp_llm.tpu.engine.proxy import kv_sync as native_pd_bridge
from rtp_llm.tpu.engine.proxy.async_forward import AsyncForwardConsumer, resolve_enabled
from rtp_llm.tpu.engine.proxy.mixed_pd import INPUT_REQUEST_IDS, ForwardFetchContext, _merge_outputs
from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_CU_SEQLENS,
    INPUT_LAST_TOKEN_ONLY,
    INPUT_MM_FEATURES,
    INPUT_MM_FEATURE_LOCS,
    INPUT_MODE,
    INPUT_MROPE_POSITIONS,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_MIXED,
    MODE_PREFILL,
)

_HIDDEN = 8
_ProxyCls = load_torch_proxy_class(AsyncForwardConsumer=AsyncForwardConsumer, resolve_enabled=resolve_enabled)


def test_fused_mtp_commit_and_propose_async_round_and_dspark_handle_reuse() -> None:
    ns = load_registry_namespace(
        torch=torch,
        TpuProxyModel=_ProxyCls,
        QwenV3=FakeGptBase,
        WorkerClient=protocol.WorkerClient,
        install_engine_pd_seam=native_pd_bridge.install_engine_pd_seam,
        resolve_engine_role=native_pd_bridge.resolve_engine_role,
        PyModelOutputs=FakeOutputs,
        get_attention_inputs_value=lambda x: x.attention_inputs,
    )

    fc = FakeWorkerClient(max_in_flight=4, hidden_dim=_HIDDEN, device_handles=True)
    dp = make_proxy_stub(ns["TpuMtpDraftProxyModel"], client=fc, gen_num_per_circle=3)
    round_in = {
        protocol.MTP_INPUT_ACCEPTED_TOKENS: [[21, 22]],
        protocol.MTP_INPUT_PAIRED_HIDDEN_LENS: [2],
        protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: [[0, 1]],
        protocol.MTP_INPUT_DRAFT_KV_LENS: [5],
        protocol.MTP_INPUT_NUM_TOKENS: 3,
    }
    res = dp.mtp_commit_and_propose(round_in, paired_hiddens_handle=42)
    assert res["wire_hiddens_skipped"] is True and res["draft_tokens"] == [[7, 8, 9]]
    sent = fc.method_inputs(protocol.METHOD_MTP_COMMIT_AND_PROPOSE)[-1]
    assert sent[protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE] == 42 and protocol.MTP_INPUT_PAIRED_HIDDENS not in sent
    assert sent[protocol.MTP_INPUT_SKIP_WIRE_HIDDENS] is True and sent[protocol.MTP_INPUT_DEFER_ROUND_IDS] is True

    ack_a = dp.mtp_round_submit(round_in, paired_hiddens_handle=42, seed_tokens_from_future_map=True)
    ack_b = dp.mtp_round_submit(round_in, paired_hiddens_handle=43, seed_tokens_from_future_map=True)
    assert ack_a["handle"] == 1 and ack_b["handle"] == 2 and ack_b["in_flight"] == 2
    assert fc.method_inputs(protocol.METHOD_MTP_ROUND_SUBMIT)[-1][protocol.MTP_INPUT_SEED_FROM_FUTURE_MAP] is True
    f_a = dp.mtp_round_fetch(ack_a["handle"])
    assert f_a["ready"] is True and f_a["result"]["draft_tokens"] == [[11, 12, 13]]

    fc_ds = FakeWorkerClient(max_in_flight=4, hidden_dim=_HIDDEN, device_handles=True)
    ds = make_proxy_stub(ns["TpuDsparkDraftProxyModel"], client=fc_ds, _dspark_phase=None, _dspark_seed_hiddens_handle=None)
    py_in = make_py_inputs(torch.tensor([10, 11], dtype=torch.int32), _attn(False, seq=torch.tensor([4, 5]), blks=torch.tensor([[0], [1]])))
    with patch_engine_cfg({"async_forward": "1"}):
        c_ack, c_ctx = ds.forward_commit_submit(py_in, seed_hiddens_handle=77, client_window=2, skip_wire_hidden=True)
        p_ack, p_ctx = ds.forward_propose_submit(py_in, client_window=2, skip_wire_hidden=True)
        assert type(c_ctx) is ForwardFetchContext and type(p_ctx) is ForwardFetchContext
        assert c_ack.handle == 1 and p_ack.handle == 2 and ds._dspark_phase is None and ds._dspark_seed_hiddens_handle is None
        c_sub_pl, p_sub_pl = fc_ds.method_inputs(protocol.METHOD_FORWARD_SUBMIT)[:2]
        assert c_sub_pl["dspark_phase"] == "commit" and c_sub_pl[protocol.MTP_INPUT_SEED_HIDDENS_HANDLE] == 77 and protocol.MTP_INPUT_SEED_HIDDENS not in c_sub_pl
        assert p_sub_pl["dspark_phase"] == "propose"
        assert ds.forward_commit_fetch(c_ack.handle, c_ctx) is not None
        assert ds.forward_propose_fetch(p_ack.handle, p_ctx) is not None and ds._last_device_hidden_handle == 2


def test_pd_async_spec_composition_and_draft_commit_publish() -> None:
    pc = tp1_parallel_cfg(dp_size=2, ep_size=4, pp_size=2)
    hidden, aux = torch.tensor([[1.5, 2.5]], dtype=torch.bfloat16), torch.tensor([[4.0, 5.0, 6.0, 7.0]], dtype=torch.bfloat16)
    c2 = FakeWorkerClient(hidden_wire=bf16_wire(hidden), aux_wire=bf16_wire(aux), max_in_flight=4)
    with patch_engine_cfg({"async_forward": "1"}):
        p = _ProxyCls(SimpleNamespace(linear_attention_config=None, hybrid_attention_config=None, attn_config=None), pc, None, max_generate_batch_size=8, worker_addr=("127.0.0.1", 9790))
        b = native_pd_bridge.NativePdBridge(("127.0.0.1", 9790), client=c2)
        b.configure(SimpleNamespace(parallelism_config=pc, kv_cache_config=tp1_model_cfg().kv_cache_config, py_model=None), "DECODE")
        b._layers = lambda *a, **k: []
        p._native_pd_bridge = b
        assert p.initialize(SimpleNamespace(kv_cache=SimpleNamespace(layer_count=1, get_layer_cache_groups=lambda _: [], get_seq_size_per_block=lambda _t="": 0), is_speculative=True)) is True
        assert p._capture_aux_hidden is True
        res = p.forward(make_py_inputs(torch.tensor([77], dtype=torch.int32), _attn(False, seq=torch.tensor([5]), pref=torch.tensor([4]), inp=torch.tensor([1]), blks=torch.tensor([[1, 2]]))))
    assert p._forward_transport == p.TRANSPORT_ASYNC_CONSUMER and c2.submits[0][INPUT_CAPTURE_AUX_HIDDEN] is True
    assert torch.equal(res.hidden_states, hidden) and torch.equal(res.mtp_target_hidden_states, aux)

    ns = load_registry_namespace(resolve_engine_role=lambda *a, **k: "DECODE")

    class _DummyDraft(ns["TpuMtpDraftModelBase"]):
        _mtp_spec_error_cls, _draft_proxy_cls = RuntimeError, (lambda *a, **k: SimpleNamespace(ok=True))
        _resolve_mtp_spec = lambda self: SimpleNamespace(gen_num_per_circle=2, checkpoint_path="/ckpt", reserve_step=3)
        _resolved_worker_addr = lambda self: ("127.0.0.1", 9790)

    d = _DummyDraft()
    d.model_config, d.parallelism_config, d.weight, d.max_generate_batch_size, d.fmha_config, d.hw_kernel_config = SimpleNamespace(), tp1_parallel_cfg(), None, 8, None, None
    with patch_engine_cfg({"pd_spec_draft": False}), pytest.raises(RuntimeError, match="PD"):
        d._create_python_model()
    with patch_engine_cfg({"pd_spec_draft": True}):
        d._create_python_model()
    assert d.py_model.ok is True

    # Enabled native PD bridge exports draft KV before writer.write AND forwards MM features in commit payload.
    w_out = bf16_wire(torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16))
    cs_f, cs_l = SimpleNamespace(tag="f"), SimpleNamespace(tag="l")
    ev_pd: List[Any] = []
    commit_payloads: List[Dict[str, Any]] = []
    br_d = SimpleNamespace(enabled=True, export_prefill=lambda kv, blks, tms, on_layer_staged=None, **kw: ev_pd.append(("export", dict(blks), kw["tag_map"] if "tag_map" in kw else None)))
    px_pd = SimpleNamespace(
        _kv_cache_tag="full",
        _kv_cache_head_dim=128,
        _native_pd_tags=("full", "indexer_kv"),
        _native_pd_tag_map={"full": "draft_kv", "indexer_kv": "draft_indexer_kv"},
        _native_pd_layout=None,
        _page_size=4,
        config=None,
        _native_pd_bridge=br_d,
        kv_cache=SimpleNamespace(layer_count=1, get_layer_cache_groups=lambda l: [SimpleNamespace(tag="full"), SimpleNamespace(tag="indexer_kv")], get_seq_size_per_block=lambda _t="": 0),
        _input_hiddens_wire=lambda _i: w_out,
        mtp_commit=lambda p: (commit_payloads.append(dict(p)), ev_pd.append(("commit", p[INPUT_CACHE_BLOCK_TABLES])), {"hiddens": w_out})[2],
    )
    w_pd = SimpleNamespace(write=lambda cs, lkv: ev_pd.append(("write", cs, lkv.tag)))
    mm_in = SimpleNamespace(multimodal_features=[torch.ones((1, 4), dtype=torch.float32)], mm_features_locs=[1], mm_extra_input=None)
    _models_base.draft_forward_via_commit(
        px_pd,
        make_py_inputs(
            torch.tensor([61, 62], dtype=torch.int32),
            {"full": _attn(True, seq=torch.tensor([2]), pref=torch.tensor([0]), inp=torch.tensor([2]), blks=torch.tensor([[2]]), writer=w_pd, cs=cs_f), "indexer_kv": _attn(True, seq=torch.tensor([2]), pref=torch.tensor([0]), inp=torch.tensor([2]), blks=torch.tensor([[4]]), writer=w_pd, cs=cs_l)},
            combo_position_ids=torch.tensor([0, 1], dtype=torch.int32),
            multimodal_inputs=mm_in,
        ),
        outputs_cls=FakeOutputs,
        attn_getter=lambda x: x.attention_inputs,
    )
    assert ev_pd == [
        ("commit", {"indexer_kv": [[4]]}),
        ("export", {"full": [2], "indexer_kv": [4]}, {"full": "draft_kv", "indexer_kv": "draft_indexer_kv"}),
        ("write", cs_f, "full"),
        ("write", cs_l, "indexer_kv"),
    ]
    assert commit_payloads[-1][INPUT_MM_FEATURE_LOCS] == [1] and len(commit_payloads[-1][INPUT_MM_FEATURES]) == 1


def test_mixed_pd_split_native_last_token_and_cache_block_tables(caplog) -> None:
    def _make_proxy(client: FakeWorkerClient, *, supports_mixed_pd_step: Optional[bool] = None, kv_tag: Optional[str] = None, capture_aux: bool = False, extra_hook=None):
        extra = {
            **({"supports_mixed_pd_step": supports_mixed_pd_step} if supports_mixed_pd_step is not None else {}),
            **({"_extra_payload_inputs": extra_hook} if extra_hook is not None else {}),
        }
        return make_proxy_stub(_ProxyCls, client=client, async_forward=AsyncForwardConsumer(lambda: client, cfg={"async_forward": "1"}), page_size=4, kv_tag=kv_tag, capture_aux=capture_aux, **extra)

    def _mixed_inputs(*, mrope: bool = False, extra_tags: Optional[Dict[str, List[List[int]]]] = None, rids: Optional[List[int]] = None):
        primary = SimpleNamespace(
            is_prefill=False,
            is_target_verify=False,
            cache_store_inputs=SimpleNamespace(request_id=rids) if rids is not None else None,
            sequence_lengths=torch.tensor([10, 20], dtype=torch.int32),
            prefix_lengths=torch.tensor([4, 0], dtype=torch.int32),
            input_lengths=torch.tensor([50, 99, 3, 2], dtype=torch.int32),
            kv_cache_kernel_block_id=torch.tensor([[1, 2], [3, 0], [4, 5], [6, 0]], dtype=torch.int32),
        )
        attn: Any = primary if not extra_tags else {"full": primary, **{k: SimpleNamespace(kv_cache_block_id=torch.tensor(v, dtype=torch.int32), kv_cache_kernel_block_id=None) for k, v in extra_tags.items()}}
        toks = [101, 102, 201, 202, 203, 301, 302]
        return make_py_inputs(torch.tensor(toks, dtype=torch.int32), attn, combo_position_ids=torch.arange(3 * len(toks), dtype=torch.int32) if mrope else None)

    def _respond(inp):
        t, base = len(inp[INPUT_TOKEN_IDS]), (10.0 if inp[INPUT_MODE] == MODE_DECODE else 100.0)
        h = torch.arange(t * 4, dtype=torch.float32).reshape(t, 4).to(torch.bfloat16) + base
        return {"hidden_states": bf16_wire(h), AUX_HIDDEN_STATES_KEY: bf16_wire(h * 2.0)}

    client, extra_calls = FakeWorkerClient(respond_fn=_respond), []
    x_tags = {"linear": [[11, -1], [12, -1], [13, 14], [15, -1]], "ple_conv_state": [[21], [22], [23], [24]]}
    with caplog.at_level(logging.INFO):
        out = _make_proxy(client, kv_tag="full", capture_aux=True, extra_hook=lambda b, m, ns, sl: extra_calls.append((m, ns, list(sl))) or {"kda_state_slots": list(range(ns))}).forward(_mixed_inputs(mrope=True, extra_tags=x_tags, rids=[100, 101, 200, 201]))
    pre_p, dec_p = client.payloads
    assert (pre_p[INPUT_MODE], pre_p[INPUT_TOKEN_IDS], pre_p[INPUT_Q_LENS], pre_p[INPUT_SEQ_LENS], pre_p[INPUT_CU_SEQLENS], pre_p[INPUT_POSITIONS]) == (MODE_PREFILL, [201, 202, 203, 301, 302], [3, 2], [4, 0], [0, 3, 5], [4, 5, 6, 0, 1])
    assert pre_p[INPUT_MROPE_POSITIONS] == torch.arange(6, 21).reshape(5, 3).T.tolist() and pre_p[INPUT_CAPTURE_AUX_HIDDEN] is True
    assert pre_p[INPUT_CACHE_BLOCK_TABLES] == {"linear": [[13, 14], [15, -1]], "ple_conv_state": [[23], [24]]} and pre_p[INPUT_REQUEST_IDS] == [200, 201]
    assert dec_p[INPUT_CACHE_BLOCK_TABLES] == {"linear": [[11, -1], [12, -1]], "ple_conv_state": [[21], [22]]} and dec_p[INPUT_REQUEST_IDS] == [100, 101]
    assert out.hidden_states.shape == out.mtp_target_hidden_states.shape == (7, 4) and (out.hidden_states[0, 0].item(), out.hidden_states[2, 0].item()) == (pytest.approx(10.0), pytest.approx(100.0))
    assert any("[TPU-PREFIX-HIT] mode=prefill reuse_tokens=4" in r.message for r in caplog.records)

    c_nat = FakeWorkerClient(respond_fn=lambda inp: {"hidden_states": bf16_wire(torch.ones(len(inp[INPUT_TOKEN_IDS]), 4, dtype=torch.bfloat16))})
    out_n = _make_proxy(c_nat, kv_tag="full", supports_mixed_pd_step=True).forward(_mixed_inputs(extra_tags=x_tags))
    assert len(c_nat.payloads) == 1 and (c_nat.payloads[0][INPUT_MODE], c_nat.payloads[0][INPUT_Q_LENS], out_n.hidden_states.shape) == (MODE_MIXED, [1, 1, 3, 2], (7, 4))

    def _resp_lto(inp):
        assert (inp[INPUT_LAST_TOKEN_ONLY] is True if INPUT_LAST_TOKEN_ONLY in inp else False) if inp[INPUT_MODE] == MODE_PREFILL else (INPUT_LAST_TOKEN_ONLY not in inp)
        return {"hidden_states": bf16_wire(torch.full((2, 4), 7.0 if inp[INPUT_MODE] == MODE_PREFILL else 3.0, dtype=torch.bfloat16))}

    with patch_engine_cfg({"prefill_last_token_only": True}):
        out_l = _make_proxy(FakeWorkerClient(respond_fn=_resp_lto), supports_mixed_pd_step=False).forward(_mixed_inputs())
    assert (out_l.hidden_states[0, 0].item(), out_l.hidden_states[4, 0].item(), out_l.hidden_states[6, 0].item()) == (pytest.approx(3.0), pytest.approx(7.0), pytest.approx(7.0))

    op, od = FakeOutputs(torch.full((3, 4), 2.0, dtype=torch.bfloat16)), FakeOutputs(torch.full((1, 4), 5.0, dtype=torch.bfloat16))
    op.pp_intermediates, od.pp_intermediates = {"act": torch.full((3, 4), 2.0, dtype=torch.bfloat16)}, {"act": torch.full((1, 4), 5.0, dtype=torch.bfloat16)}
    mpp = _merge_outputs(od, op, FakeOutputs)
    assert mpp.pp_intermediates["act"][0, 0].item() == pytest.approx(5.0) and mpp.pp_intermediates["act"][1:, 0].tolist() == [2.0, 2.0, 2.0]


def test_proxy_chunked_prefill_split_multiseq_mixed_and_submit_guard() -> None:
    store_calls: List[str] = []
    ProxyWithStore = load_torch_proxy_class(
        AsyncForwardConsumer=AsyncForwardConsumer,
        resolve_enabled=resolve_enabled,
        proxy_forward_store_hook=lambda _m, _a, mode="": store_calls.append(mode) or True,
    )

    def _make_proxy(client: FakeWorkerClient, *, max_prefill: int = 8192, page_size: int = 1024, capture_aux: bool = False):
        px = make_proxy_stub(
            ProxyWithStore,
            client=client,
            async_forward=AsyncForwardConsumer(lambda: client, cfg={"async_forward": "1"}),
            page_size=page_size,
            kv_tag="full",
            capture_aux=capture_aux,
        )
        px._max_prefill_tokens = max_prefill
        return px

    with pytest.raises(ValueError, match="max_prefill_tokens"):
        ProxyWithStore(SimpleNamespace(attn_config=None), tp1_parallel_cfg(), None, max_generate_batch_size=4, worker_addr=("127.0.0.1", 9790), max_prefill_tokens=0)
    p_init = ProxyWithStore(SimpleNamespace(attn_config=None), tp1_parallel_cfg(), None, max_generate_batch_size=4, worker_addr=("127.0.0.1", 9790), max_prefill_tokens=8192)
    assert p_init._max_prefill_tokens == 8192

    # 1. Single 11,692-token sequence split into [8192] + [3500] (page-aligned stride=8192), store_hook called ONCE.
    def _echo_offset(inp):
        pos = (torch.tensor(inp[INPUT_POSITIONS], dtype=torch.float32) % 97.0).unsqueeze(-1).repeat(1, 4).to(torch.bfloat16)
        return {"hidden_states": bf16_wire(pos), AUX_HIDDEN_STATES_KEY: bf16_wire(pos + 100.0)}

    c1 = FakeWorkerClient(respond_fn=_echo_offset)
    p1 = _make_proxy(c1, max_prefill=8192, page_size=1024, capture_aux=True)
    toks1 = torch.arange(11692, dtype=torch.int32)
    attn1 = SimpleNamespace(
        is_prefill=True,
        is_target_verify=False,
        prefix_lengths=torch.tensor([0], dtype=torch.int32),
        sequence_lengths=torch.tensor([], dtype=torch.int32),
        input_lengths=torch.tensor([11692], dtype=torch.int32),
        kv_cache_kernel_block_id=torch.tensor([list(range(1, 13))], dtype=torch.int32),
        cache_store_inputs=SimpleNamespace(request_id=[701]),
    )
    out1 = p1.forward(make_py_inputs(toks1, {"full": attn1, "indexer_kv": SimpleNamespace(kv_cache_block_id=torch.tensor([[90, 91]], dtype=torch.int32), kv_cache_kernel_block_id=None)}))
    assert len(c1.payloads) == 2 and store_calls == [MODE_PREFILL]
    assert (c1.payloads[0][INPUT_Q_LENS], c1.payloads[0][INPUT_SEQ_LENS], c1.payloads[0][INPUT_POSITIONS][:3]) == ([8192], [0], [0, 1, 2])
    assert (c1.payloads[1][INPUT_Q_LENS], c1.payloads[1][INPUT_SEQ_LENS], c1.payloads[1][INPUT_POSITIONS][:3]) == ([3500], [8192], [8192, 8193, 8194])
    assert c1.payloads[0][INPUT_REQUEST_IDS] == [701] and c1.payloads[1][INPUT_REQUEST_IDS] == [701]
    assert c1.payloads[0][INPUT_CACHE_BLOCK_TABLES] == {"indexer_kv": [[90, 91]]} and c1.payloads[1][INPUT_CACHE_BLOCK_TABLES] == {"indexer_kv": [[90, 91]]}
    assert out1.hidden_states.shape == out1.mtp_target_hidden_states.shape == (11692, 4)
    assert out1.hidden_states[8192, 0].item() == pytest.approx(float(8192 % 97))
    assert out1.mtp_target_hidden_states[11691, 0].item() == pytest.approx(float((11691 % 97) + 100))

    # 2. Multi-seq [5000, 5000] with max_prefill=8192 splits into 2 sequential sub-batches.
    store_calls.clear()
    c2 = FakeWorkerClient(respond_fn=_echo_offset)
    p2 = _make_proxy(c2, max_prefill=8192, page_size=1024)
    attn2 = _attn(True, seq=torch.tensor([]), pref=torch.tensor([10, 20]), inp=torch.tensor([5000, 5000]), blks=torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]))
    out2 = p2.forward(make_py_inputs(torch.arange(10000, dtype=torch.int32), attn2))
    assert len(c2.payloads) == 2 and store_calls == [MODE_PREFILL]
    assert (c2.payloads[0][INPUT_Q_LENS], c2.payloads[0][INPUT_SEQ_LENS]) == ([5000], [10])
    assert (c2.payloads[1][INPUT_Q_LENS], c2.payloads[1][INPUT_SEQ_LENS]) == ([5000], [20])
    assert out2.hidden_states.shape == (10000, 4) and out2.hidden_states[5000, 0].item() == pytest.approx(20.0)

    # 3. Oversized MODE_MIXED (1 decode + 10000 prefill) splits ctx into [8192] + [1808] then dec.
    store_calls.clear()
    c3 = FakeWorkerClient(respond_fn=_echo_offset)
    p3 = _make_proxy(c3, max_prefill=8192, page_size=1024)
    attn3 = _attn(False, seq=torch.tensor([50]), pref=torch.tensor([0]), inp=torch.tensor([50, 10000]), blks=torch.tensor([[1] * 12, [2] * 12]))
    out3 = p3.forward(make_py_inputs(torch.arange(10001, dtype=torch.int32), attn3))
    assert [pl[INPUT_MODE] for pl in c3.payloads] == [MODE_PREFILL, MODE_PREFILL, MODE_DECODE]
    assert [pl[INPUT_Q_LENS] for pl in c3.payloads] == [[8192], [1808], [1]]
    assert out3.hidden_states.shape == (10001, 4) and out3.hidden_states[0, 0].item() == pytest.approx(50.0) and out3.hidden_states[1, 0].item() == pytest.approx(0.0)

    # 4. Oversized multimodal prefill and forward_submit both reject cleanly with WorkerRequestError.
    c4 = FakeWorkerClient(respond_fn=_echo_offset)
    p4 = _make_proxy(c4, max_prefill=8192, page_size=1024)
    mm_in = SimpleNamespace(multimodal_features=[torch.ones((1, 4))], mm_features_locs=[0], mm_extra_input=None)
    with pytest.raises(protocol.WorkerRequestError, match="multimodal"):
        p4.forward(make_py_inputs(torch.arange(9000, dtype=torch.int32), _attn(True, seq=torch.tensor([]), pref=torch.tensor([0]), inp=torch.tensor([9000]), blks=torch.tensor([[1] * 9])), multimodal_inputs=mm_in))
    with pytest.raises(protocol.WorkerRequestError, match="max_prefill_tokens"):
        p4.forward_submit(make_py_inputs(torch.arange(9000, dtype=torch.int32), _attn(True, seq=torch.tensor([]), pref=torch.tensor([0]), inp=torch.tensor([9000]), blks=torch.tensor([[1] * 9]))))
    assert c4.calls == []


def test_proxy_chunked_prefill_empty_mm_mixed_reject_and_tp_store_hook() -> None:
    store_calls: List[str] = []
    ProxyWithStore = load_torch_proxy_class(
        AsyncForwardConsumer=AsyncForwardConsumer,
        resolve_enabled=resolve_enabled,
        proxy_forward_store_hook=lambda _m, _a, mode="": store_calls.append(mode) or True,
    )

    def _echo_offset(inp):
        pos = (torch.tensor(inp[INPUT_POSITIONS], dtype=torch.float32) % 97.0).unsqueeze(-1).repeat(1, 4).to(torch.bfloat16)
        return {"hidden_states": bf16_wire(pos)}

    def _make_proxy(client: FakeWorkerClient, *, max_prefill: int = 8192, page_size: int = 1024, tp_size: int = 1, world_size: int = 1, tp_rank: int = 0):
        px = make_proxy_stub(
            ProxyWithStore,
            client=client,
            async_forward=AsyncForwardConsumer(lambda: client, cfg={"async_forward": "1"}),
            page_size=page_size,
            kv_tag="full",
        )
        px._max_prefill_tokens = max_prefill
        px._tp_size = tp_size
        px._world_size = world_size
        px._tp_rank = tp_rank
        px._tp_root_rank = 0
        return px

    # 1. Bug A: Non-None empty PyMultimodalInputs-like struct (text-only C++ default) splits cleanly into [8192, 3500] and succeeds in MODE_MIXED too.
    empty_mm = SimpleNamespace(
        multimodal_features=[],
        mm_features_locs=torch.empty(0, dtype=torch.int32),
        mm_extra_input=[],
        mm_features_spans=torch.empty(0, dtype=torch.int32),
    )
    c1 = FakeWorkerClient(respond_fn=_echo_offset)
    p1 = _make_proxy(c1)
    out1 = p1.forward(
        make_py_inputs(
            torch.arange(11692, dtype=torch.int32),
            _attn(True, seq=torch.tensor([]), pref=torch.tensor([0]), inp=torch.tensor([11692]), blks=torch.tensor([list(range(1, 13))])),
            multimodal_inputs=empty_mm,
        )
    )
    assert [pl[INPUT_Q_LENS] for pl in c1.payloads] == [[8192], [3500]]
    assert store_calls == [MODE_PREFILL] and out1.hidden_states.shape == (11692, 4)

    store_calls.clear()
    c_mix = FakeWorkerClient(respond_fn=_echo_offset)
    p_mix = _make_proxy(c_mix)
    out_mix = p_mix.forward(
        make_py_inputs(
            torch.arange(10001, dtype=torch.int32),
            _attn(False, seq=torch.tensor([50]), pref=torch.tensor([0]), inp=torch.tensor([50, 10000]), blks=torch.tensor([[1] * 12, [2] * 12])),
            multimodal_inputs=empty_mm,
        )
    )
    assert [pl[INPUT_Q_LENS] for pl in c_mix.payloads] == [[8192], [1808], [1]]
    assert out_mix.hidden_states.shape == (10001, 4) and store_calls == [MODE_PREFILL]

    # Optional real C++ PyModelInputs check when librtp_compute_ops is importable in the runtime environment.
    try:
        import librtp_compute_ops as _co  # type: ignore[import-not-found]
    except ImportError:
        _co = None
    if _co is not None:
        store_calls.clear()
        c_cpp = FakeWorkerClient(respond_fn=_echo_offset)
        cpp_attn = _co.PyAttentionInputs()
        cpp_attn.is_prefill = True
        cpp_attn.is_target_verify = False
        cpp_attn.prefix_lengths = torch.tensor([0], dtype=torch.int32)
        cpp_attn.sequence_lengths = torch.tensor([], dtype=torch.int32)
        cpp_attn.input_lengths = torch.tensor([11692], dtype=torch.int32)
        cpp_attn.kv_cache_kernel_block_id = torch.tensor([list(range(1, 13))], dtype=torch.int32)
        cpp_in = _co.PyModelInputs()
        cpp_in.input_ids = torch.arange(11692, dtype=torch.int32)
        cpp_in.attention_inputs = cpp_attn
        out_cpp = _make_proxy(c_cpp).forward(cpp_in)
        assert [pl[INPUT_Q_LENS] for pl in c_cpp.payloads] == [[8192], [3500]] and out_cpp.hidden_states.shape == (11692, 4)

    # 2. Reviewer minor #1 + fallback: oversized multimodal MODE_MIXED (total=8193 > 8192 even when ctx_q[0]=8192 <= 8192) and unknown mm object fail closed.
    c_rej = FakeWorkerClient(respond_fn=_echo_offset)
    p_rej = _make_proxy(c_rej)
    mm_nonempty = SimpleNamespace(multimodal_features=[torch.ones((1, 4))], mm_features_locs=[0], mm_extra_input=None)
    with pytest.raises(protocol.WorkerRequestError, match="multimodal"):
        p_rej.forward(
            make_py_inputs(
                torch.arange(8193, dtype=torch.int32),
                _attn(False, seq=torch.tensor([50]), pref=torch.tensor([0]), inp=torch.tensor([50, 8192]), blks=torch.tensor([[1] * 9, [2] * 9])),
                multimodal_inputs=mm_nonempty,
            )
        )
    with pytest.raises(protocol.WorkerRequestError, match="multimodal"):
        p_rej.forward(
            make_py_inputs(
                torch.arange(9000, dtype=torch.int32),
                _attn(True, seq=torch.tensor([]), pref=torch.tensor([0]), inp=torch.tensor([9000]), blks=torch.tensor([[1] * 9])),
                multimodal_inputs=SimpleNamespace(opaque_payload=True),
            )
        )
    assert c_rej.calls == []

    # 3. Bug B: tp_size=2, world_size=2 chunked prefill fires proxy_forward_store_hook ONCE on rank 0 (never per chunk), restores flag on normal/error exit.
    import torch.distributed as dist

    with patch.object(dist, "is_initialized", lambda: True), patch.object(dist, "broadcast", lambda *_a, **_kw: None):
        store_calls.clear()
        c_tp = FakeWorkerClient(respond_fn=_echo_offset)
        p_tp0 = _make_proxy(c_tp, tp_size=2, world_size=2, tp_rank=0)
        out_tp0 = p_tp0.forward(
            make_py_inputs(
                torch.arange(11692, dtype=torch.int32),
                _attn(True, seq=torch.tensor([]), pref=torch.tensor([0]), inp=torch.tensor([11692]), blks=torch.tensor([list(range(1, 13))])),
                multimodal_inputs=empty_mm,
            )
        )
        assert len(c_tp.payloads) == 2 and store_calls == [MODE_PREFILL]
        assert out_tp0.hidden_states.shape == (11692, 4) and p_tp0._suppress_tp_store_hook is False

        # Non-root TP rank (tp_rank=1) does not fire proxy_forward_store_hook and restores flag.
        store_calls.clear()
        c_tp1 = FakeWorkerClient(respond_fn=_echo_offset)
        p_tp1 = _make_proxy(c_tp1, tp_size=2, world_size=2, tp_rank=1)
        tp1_chunks = iter([8192, 3500])

        def _tp1_bcast(tensor, **_kw):
            if tensor.dtype == torch.int64 and tuple(tensor.shape) == (6,):
                tensor[1], tensor[2] = next(tp1_chunks), 4

        with patch.object(dist, "broadcast", _tp1_bcast):
            out_tp1 = p_tp1.forward(
                make_py_inputs(
                    torch.arange(11692, dtype=torch.int32),
                    _attn(True, seq=torch.tensor([]), pref=torch.tensor([0]), inp=torch.tensor([11692]), blks=torch.tensor([list(range(1, 13))])),
                    multimodal_inputs=empty_mm,
                )
            )
        assert store_calls == [] and out_tp1.hidden_states.shape == (11692, 4) and p_tp1._suppress_tp_store_hook is False

        # Normal non-chunked TP>1 forward still invokes store_hook once.
        store_calls.clear()
        c_tp_single = FakeWorkerClient(respond_fn=_echo_offset)
        _make_proxy(c_tp_single, tp_size=2, world_size=2, tp_rank=0).forward(
            make_py_inputs(
                torch.arange(128, dtype=torch.int32),
                _attn(True, seq=torch.tensor([]), pref=torch.tensor([0]), inp=torch.tensor([128]), blks=torch.tensor([[1]])),
            )
        )
        assert store_calls == [MODE_PREFILL]

        # Error mid-chunk still restores _suppress_tp_store_hook to False.
        p_err = _make_proxy(FakeWorkerClient(respond_fn=lambda _i: (_ for _ in ()).throw(RuntimeError("boom"))), tp_size=2, world_size=2, tp_rank=0)
        with pytest.raises(protocol.WorkerRemoteError, match="boom"):
            p_err.forward(
                make_py_inputs(
                    torch.arange(11692, dtype=torch.int32),
                    _attn(True, seq=torch.tensor([]), pref=torch.tensor([0]), inp=torch.tensor([11692]), blks=torch.tensor([list(range(1, 13))])),
                )
            )
        assert p_err._suppress_tp_store_hook is False


def test_draft_kv_sync_forwarding_filtering_timeout_and_glm53_opt_out() -> None:
    """Verify TpuProxyModel forwards filtered draft KV import/export with deadline clamping and excludes GLM-5.3."""
    import time

    ns = load_registry_namespace(torch=torch, TpuProxyModel=_ProxyCls, QwenV3=FakeGptBase, WorkerClient=protocol.WorkerClient)
    q38_draft_cls = ns["TpuMtpDraftQwen38ProxyModel"]
    glm5_draft_cls = ns["TpuMtpDraftGlm5ProxyModel"]
    glm53_draft_cls = ns["TpuMtpDraftGlm53ProxyModel"]
    assert _ProxyCls.supports_draft_kv_sync is False and glm5_draft_cls.supports_draft_kv_sync is False
    assert q38_draft_cls.supports_draft_kv_sync is True and glm53_draft_cls.supports_draft_kv_sync is True

    proxy_mc = SimpleNamespace(attn_config=SimpleNamespace(tokens_per_block=128))
    target = make_proxy_stub(_ProxyCls, kv_tag="full", _native_pd_tags=("full", "indexer_kv", "indexer_state", "linear", "ple_conv_state", "ple_ngram_ctx"))
    draft_q38 = q38_draft_cls(
        proxy_mc, tp1_parallel_cfg(), None, max_generate_batch_size=4, worker_addr=("127.0.0.1", 9791),
        kv_cache_tag="full", native_pd_tags=("full", "indexer_kv", "indexer_state"),
        native_pd_tag_map={"full": "draft_kv", "indexer_kv": "draft_indexer_kv", "indexer_state": "draft_indexer_state"},
    )
    draft_glm5 = glm5_draft_cls(
        proxy_mc, tp1_parallel_cfg(), None, max_generate_batch_size=4, worker_addr=("127.0.0.1", 9792),
        kv_cache_tag="default", native_pd_tags=("default", "indexer_kv"),
    )
    draft_glm53 = glm53_draft_cls(
        proxy_mc, tp1_parallel_cfg(), None, max_generate_batch_size=4, worker_addr=("127.0.0.1", 9793),
        kv_cache_tag="default", native_pd_tags=("default", "indexer_kv"),
        native_pd_tag_map={"default": "draft_mla_kv", "indexer_kv": "draft_indexer_kv"},
    )

    target_calls, q38_calls, glm5_calls, glm53_calls = [], [], [], []

    class _RecBridge:
        def __init__(self, sink: List[tuple], sleep_step: float = 0.0) -> None:
            self._sink = sink
            self._sleep = sleep_step

        def export_local_cache(self, _kv, rid, blocks, timeout_ms, **kw) -> None:
            self._sink.append(("export", rid, dict(blocks), timeout_ms, kw["tags"] if "tags" in kw else None))

        def import_loaded(self, _kv, rid, blocks, timeout_ms, **kw) -> None:
            if self._sleep > 0:
                time.sleep(self._sleep)
            self._sink.append(("import", rid, dict(blocks), timeout_ms, kw["tags"] if "tags" in kw else None))

    target.kv_cache = draft_q38.kv_cache = draft_glm5.kv_cache = draft_glm53.kv_cache = SimpleNamespace()
    target._native_pd_bridge = _RecBridge(target_calls)
    draft_q38._native_pd_bridge = _RecBridge(q38_calls)
    draft_glm5._native_pd_bridge = _RecBridge(glm5_calls)
    draft_glm53._native_pd_bridge = _RecBridge(glm53_calls)

    target.register_draft_kv_model(draft_q38)
    target.register_draft_kv_model(draft_q38)
    target.register_draft_kv_model(draft_glm5)
    target.register_draft_kv_model(draft_glm53)
    target.register_draft_kv_model(target)
    assert target._draft_kv_models == [draft_q38, draft_glm53]

    all_blocks = {
        "full": [1, 2], "default": [1, 2], "indexer_kv": [1, 2], "indexer_state": [1, 2],
        "linear": [1, 2], "ple_conv_state": [1, 2], "ple_ngram_ctx": [1, 2],
    }
    target.on_kv_cache_loaded(101, all_blocks, 5000)
    assert len(target_calls) == 1 and set(target_calls[0][2]) == set(all_blocks)
    assert len(q38_calls) == 1
    assert q38_calls[0][0] == "import" and q38_calls[0][1] == 101
    assert q38_calls[0][2] == {"full": [1, 2], "indexer_kv": [1, 2], "indexer_state": [1, 2]}
    assert 1 <= q38_calls[0][3] <= 5000
    assert glm5_calls == []
    assert len(glm53_calls) == 1 and glm53_calls[0][2] == {"default": [1, 2], "indexer_kv": [1, 2]}

    # Export with timeout_ms=0 must pass 0 through unchanged and filter tags.
    target.on_kv_cache_export(102, all_blocks, 0)
    assert len(q38_calls) == 2 and q38_calls[1][0] == "export" and q38_calls[1][3] == 0
    assert q38_calls[1][2] == {"full": [1, 2], "indexer_kv": [1, 2], "indexer_state": [1, 2]}

    # Elapsed > timeout_ms must clamp rem_ms to >= 1.
    mono_vals = iter([100.0, 105.0, 105.0, 105.0, 105.0, 105.0])
    with patch.object(time, "monotonic", lambda: next(mono_vals)):
        target.on_kv_cache_loaded(103, all_blocks, 50)
    assert q38_calls[2][3] == 1

    # Unfiltered extra tag passed directly to real NativePdBridge on draft must raise unknown cache group.
    from _fakes import HostKvCache

    real_br = native_pd_bridge.NativePdBridge(("127.0.0.1", 1))
    real_br.configure(tp1_model_cfg(), "DECODE")
    draft_q38.kv_cache = HostKvCache(capacity=4, layers=1, heads=2, tokens=4, dim=128, tag="full")
    draft_q38._native_pd_layout = None
    draft_q38._native_pd_tags = ("full",)
    draft_q38._native_pd_bridge = real_br
    with pytest.raises(RuntimeError, match="unknown cache group"):
        draft_q38.on_kv_cache_loaded(104, {"linear": [1]}, 1000)


def test_rtp_llm_op_and_model_factory_draft_kv_wiring_and_non_tpu_safety() -> None:
    """Verify RtpLLMOp.start and ModelFactory.get_sp_model wire TPU draft KV sync and ignore non-TPU models."""
    import importlib.util
    import sys
    from pathlib import Path

    rtp_root = Path(__file__).resolve().parents[3]
    op_path = rtp_root / "ops" / "rtp_llm" / "rtp_llm_op.py"
    mf_path = rtp_root / "model_factory.py"

    ns = load_registry_namespace(torch=torch, TpuProxyModel=_ProxyCls, QwenV3=FakeGptBase, WorkerClient=protocol.WorkerClient)
    proxy_mc = SimpleNamespace(attn_config=SimpleNamespace(tokens_per_block=128))
    real_target = _ProxyCls(proxy_mc, tp1_parallel_cfg(), None, max_generate_batch_size=4, worker_addr=("127.0.0.1", 9790), kv_cache_tag="full")
    real_q38 = ns["TpuMtpDraftQwen38ProxyModel"](proxy_mc, tp1_parallel_cfg(), None, max_generate_batch_size=4, worker_addr=("127.0.0.1", 9791), kv_cache_tag="full")
    real_glm5 = ns["TpuMtpDraftGlm5ProxyModel"](proxy_mc, tp1_parallel_cfg(), None, max_generate_batch_size=4, worker_addr=("127.0.0.1", 9792), kv_cache_tag="default")
    real_target.register_draft_kv_model(real_q38)
    real_target.register_draft_kv_model(real_glm5)
    assert real_target._draft_kv_models == [real_q38]

    if not op_path.is_file() or not mf_path.is_file():
        return

    def _load_mod(mod_name: str, path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, str(path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    init_calls: List[tuple] = []

    class _FakeCppOp:
        def init(self, *args) -> None:
            init_calls.append(args)

    class _TargetProxy:
        def __init__(self) -> None:
            self.registered: List[Any] = []

        def register_draft_kv_model(self, m: Any) -> None:
            if m not in self.registered:
                self.registered.append(m)

    fake_ops_mod = SimpleNamespace(
        ensure_engine_ops_loaded=lambda: None,
        RtpLLMOp=_FakeCppOp,
        DataType=SimpleNamespace(),
        KvCacheDataType=SimpleNamespace(),
        ProfilingDebugLoggingConfig=SimpleNamespace,
        SpeculativeType=SimpleNamespace(NONE="none", VANILLA="vanilla", MTP="mtp", EAGLE="eagle", EAGLE3="eagle3", DSPARK="dspark", DFLASH="dflash", DETERMINISTIC="det"),
        TaskType=SimpleNamespace(),
        VitSeparation=SimpleNamespace(),
    )
    fake_tel_mod = SimpleNamespace(load_trace_config=lambda *_a, **_k: None)
    with patch.dict(sys.modules, {"rtp_llm.ops": fake_ops_mod, "rtp_llm.telemetry.config": fake_tel_mod}):
        RtpLLMOp = _load_mod("_ut_rtp_llm_op", op_path).RtpLLMOp
        t_py = _TargetProxy()
        d_py_q38 = SimpleNamespace(supports_draft_kv_sync=True)
        d_py_glm = SimpleNamespace(supports_draft_kv_sync=False)
        t_face = SimpleNamespace(weight=None, vit_config=None, resident_initialize_gpu_growth_bytes=0, py_model=t_py)
        d_face_q38 = SimpleNamespace(resident_initialize_gpu_growth_bytes=0, py_model=d_py_q38)
        d_face_glm = SimpleNamespace(resident_initialize_gpu_growth_bytes=0, py_model=d_py_glm)
        eng_cfg = SimpleNamespace(
            kv_cache_config=SimpleNamespace(target_initialize_gpu_growth_bytes=0, draft_initialize_gpu_growth_bytes=0),
            parallelism_config=SimpleNamespace(tp_rank=0),
            to_string=lambda: "cfg",
        )
        RtpLLMOp(eng_cfg, t_face, SimpleNamespace(model=d_face_q38)).start()
        assert t_py.registered == [d_py_q38]

        t_py2 = _TargetProxy()
        t_face2 = SimpleNamespace(weight=None, vit_config=None, resident_initialize_gpu_growth_bytes=0, py_model=t_py2)
        RtpLLMOp(eng_cfg, t_face2, SimpleNamespace(model=d_face_glm)).start()
        assert t_py2.registered == []

        non_tpu_t = SimpleNamespace(weight=None, vit_config=None, resident_initialize_gpu_growth_bytes=0, py_model=SimpleNamespace())
        non_tpu_d = SimpleNamespace(resident_initialize_gpu_growth_bytes=0, py_model=SimpleNamespace())
        RtpLLMOp(eng_cfg, non_tpu_t, SimpleNamespace(model=non_tpu_d)).start()
        assert len(init_calls) == 3

    class _FakeProposeModel:
        def __init__(self, sp_type, gen_n, model=None) -> None:
            self.sp_type, self.gen_num_per_circle, self.model = sp_type, gen_n, model

    stub_cls = type(
        "_StubDraftCls", (),
        {
            "speculative_weight_alias_names": staticmethod(lambda *_a: ()),
            "from_config": staticmethod(lambda **kw: kw["resident_weights_config"].draft_ret),
        },
    )
    stub_mods: Dict[str, Any] = {
        "rtp_llm.ops": fake_ops_mod,
        "rtp_llm.config.engine_config": SimpleNamespace(EngineConfig=Any, finalize_scheduler_config=None),
        "rtp_llm.config.kv_cache_config": SimpleNamespace(KVCacheConfig=Any),
        "rtp_llm.config.layer_partition": SimpleNamespace(finalize_pp_partition=None, is_last_stage=lambda *_a: True),
        "rtp_llm.config.model_args": SimpleNamespace(ModelArgs=Any),
        "rtp_llm.config.model_config": SimpleNamespace(ModelConfig=Any, build_model_config=None),
        "rtp_llm.config.py_config_modules": SimpleNamespace(
            EmbeddingConfig=Any, GenerateEnvConfig=Any, LoraConfig=Any, PyEnvConfigs=Any,
            QuantizationConfig=Any, RenderConfig=Any, VitConfig=Any,
        ),
        "rtp_llm.device.device_type": SimpleNamespace(is_hip=lambda: False),
        "rtp_llm.model_factory_register": SimpleNamespace(_model_factory={}, ensure_model_registered=lambda *_a: True),
        "rtp_llm.utils.util": SimpleNamespace(check_with_info=lambda *_a: None),
        "rtp_llm.utils.warmup": SimpleNamespace(configure_warmup=lambda *_a, **_k: None),
        "rtp_llm.models.base_model": SimpleNamespace(BaseModel=Any),
        "rtp_llm.models.propose_model.propose_model": SimpleNamespace(ProposeModel=_FakeProposeModel),
    }
    with patch.dict(sys.modules, stub_mods):
        mf_mod = _load_mod("_ut_model_factory", mf_path)
        ModelFactory = mf_mod.ModelFactory
        t_py_mf = _TargetProxy()
        d_py_mf = SimpleNamespace(supports_draft_kv_sync=True)
        d_face_mf = SimpleNamespace(py_model=d_py_mf)
        t_face_mf = SimpleNamespace(weight=None, py_model=t_py_mf)
        mk_eng = lambda ret: SimpleNamespace(
            sp_config=SimpleNamespace(type="mtp", gen_num_per_cycle=2),
            parallelism_config=SimpleNamespace(pp_rank=0, pp_size=1),
            load_config=SimpleNamespace(load_method="auto", force_cpu_load_weights=False, loader_recycle_handles=False, moe_pure_tp_preshard=False, resident_weights_config=SimpleNamespace(with_role=lambda _r, _ret=ret: SimpleNamespace(draft_ret=_ret))),
            hw_kernel_config=SimpleNamespace(use_swizzleA=False), kv_cache_config=None, fmha_config=None, moe_config=None,
            runtime_config=SimpleNamespace(max_generate_batch_size=4, warm_up=False, model_warm_up=False),
        )
        with patch.object(ModelFactory, "get_model_cls", staticmethod(lambda _mt: stub_cls)):
            prop_tpu = ModelFactory.get_sp_model(SimpleNamespace(max_seq_len=128, gen_num_per_cycle=2), SimpleNamespace(model_type="qwen_4_exp_tpu_mtp"), mk_eng(d_face_mf), target_model=t_face_mf)
            assert prop_tpu.model is d_face_mf and t_py_mf.registered == [d_py_mf]

            non_tpu_target = SimpleNamespace(weight=None, py_model=SimpleNamespace())
            non_tpu_draft = SimpleNamespace(py_model=SimpleNamespace())
            prop_nontpu = ModelFactory.get_sp_model(SimpleNamespace(max_seq_len=128, gen_num_per_cycle=2), SimpleNamespace(model_type="qwen3_mtp"), mk_eng(non_tpu_draft), target_model=non_tpu_target)
            assert prop_nontpu.model is non_tpu_draft


def test_zero_d2h_prefill_aux_handle_handoff() -> None:
    """Verify Zero-D2H prefill aux handle handoff from target proxy to draft forward_via_commit."""
    # 1. Target proxy with linked draft proxy sends INPUT_CACHE_DEVICE_HIDDEN + INPUT_LAST_TOKEN_ONLY and hands handle to draft.
    h_pre = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.bfloat16)
    c_tgt = FakeWorkerClient(hidden_wire=bf16_wire(h_pre), aux_wire=None, max_in_flight=4, device_handles=True)
    draft_px = SimpleNamespace(supports_draft_kv_sync=True, _kv_cache_tag="full", _pending_target_dev_handle=None)
    with patch_engine_cfg({"async_forward": "1"}):
        tgt = _ProxyCls(SimpleNamespace(linear_attention_config=None, hybrid_attention_config=None, attn_config=None), tp1_parallel_cfg(), None, max_generate_batch_size=8, worker_addr=("127.0.0.1", 9790))
        tgt._client = c_tgt
        tgt._forward_transport = tgt.TRANSPORT_ASYNC_CONSUMER
        tgt._capture_aux_hidden = True
        tgt.register_draft_kv_model(draft_px)
        res_tgt = tgt.forward(make_py_inputs(torch.tensor([11, 12, 13], dtype=torch.int32), _attn(True, seq=torch.tensor([3]), pref=torch.tensor([0]), inp=torch.tensor([3]), blks=torch.tensor([[1]]))))
    assert c_tgt.submits[0][protocol.INPUT_CACHE_DEVICE_HIDDEN] is True
    assert c_tgt.submits[0][INPUT_LAST_TOKEN_ONLY] is True
    assert res_tgt.mtp_target_hidden_states is None and draft_px._pending_target_dev_handle == tgt._last_device_hidden_handle

    # Draft forward consumes _pending_target_dev_handle, requests skip_greedy + last_only_rows, and expands outputs.
    seen_payloads: List[Dict[str, Any]] = []
    lh_wire = bf16_wire(torch.tensor([[7.0, 8.0]], dtype=torch.bfloat16))
    lm_wire = bf16_wire(torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16))
    draft_px.kv_cache = None
    draft_px._native_pd_bridge = None
    draft_px._input_hiddens_wire = lambda _i: (_ for _ in ()).throw(AssertionError("should use paired_hiddens_handle"))
    draft_px.mtp_commit = lambda p: (seen_payloads.append(dict(p)), {"wire_hiddens_skipped": True, "last_only_rows_used": True, "last_hidden": lh_wire, "last_multi_hidden": lm_wire})[1]
    out_draft = _models_base.draft_forward_via_commit(
        draft_px,
        make_py_inputs(torch.tensor([11, 12, 13], dtype=torch.int32), _attn(True, seq=torch.tensor([3]), pref=torch.tensor([0]), inp=torch.tensor([3]), blks=torch.tensor([[2]]))),
        outputs_cls=FakeOutputs,
        attn_getter=lambda x: x.attention_inputs,
    )
    assert seen_payloads[0][protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE] == tgt._last_device_hidden_handle
    assert seen_payloads[0]["skip_greedy"] is True and seen_payloads[0]["last_only_rows"] is True
    assert draft_px._pending_target_dev_handle is None
    assert tuple(out_draft.hidden_states.shape) == (3, 2) and torch.equal(out_draft.hidden_states[2], torch.tensor([7.0, 8.0], dtype=torch.bfloat16))
    assert tuple(out_draft.mtp_target_hidden_states.shape) == (3, 4) and torch.equal(out_draft.mtp_target_hidden_states[2], torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16))
