# -*- coding: utf-8 -*-
"""Critical speculative proxy (fused MTP, DSpARK async handles, PD+MM draft commit) and Mixed-PD tests."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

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
from rtp_llm.tpu.engine.proxy.mixed_pd import INPUT_REQUEST_IDS, _merge_outputs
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
    br_d = SimpleNamespace(enabled=True, export_prefill=lambda kv, blks, tms, on_layer_staged=None, **kw: ev_pd.append(("export", dict(blks), kw.get("tag_map"))))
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
        assert (inp.get(INPUT_LAST_TOKEN_ONLY) is True) if inp[INPUT_MODE] == MODE_PREFILL else (INPUT_LAST_TOKEN_ONLY not in inp)
        return {"hidden_states": bf16_wire(torch.full((2, 4), 7.0 if inp[INPUT_MODE] == MODE_PREFILL else 3.0, dtype=torch.bfloat16))}

    with patch_engine_cfg({"prefill_last_token_only": True}):
        out_l = _make_proxy(FakeWorkerClient(respond_fn=_resp_lto), supports_mixed_pd_step=False).forward(_mixed_inputs())
    assert (out_l.hidden_states[0, 0].item(), out_l.hidden_states[4, 0].item(), out_l.hidden_states[6, 0].item()) == (pytest.approx(3.0), pytest.approx(7.0), pytest.approx(7.0))

    op, od = FakeOutputs(torch.full((3, 4), 2.0, dtype=torch.bfloat16)), FakeOutputs(torch.full((1, 4), 5.0, dtype=torch.bfloat16))
    op.pp_intermediates, od.pp_intermediates = {"act": torch.full((3, 4), 2.0, dtype=torch.bfloat16)}, {"act": torch.full((1, 4), 5.0, dtype=torch.bfloat16)}
    mpp = _merge_outputs(od, op, FakeOutputs)
    assert mpp.pp_intermediates["act"][0, 0].item() == pytest.approx(5.0) and mpp.pp_intermediates["act"][1:, 0].tolist() == [2.0, 2.0, 2.0]
