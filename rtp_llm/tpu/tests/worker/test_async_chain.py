"""CPU unit tests for AsyncForwardChain, DeviceSpecStateCache, AsyncSpecPipeline, and protocol v2 schema."""

import os
import queue as _queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from rtp_llm.tpu import protocol
from rtp_llm.tpu.worker.modules.speculative.mtp import DevicePairedHiddens
from rtp_llm.tpu.worker.runtime import async_chain as ad
from rtp_llm.tpu.worker.runtime.bf16_wire import bf16_u16_to_f32, f32_to_bf16_u16

_PAGE_SIZE, _NUM_PAGES, _HIDDEN, _VOCAB, _EPS, BLOCKS = 4, 16, 8, 32, 1e-6, [0, 1, 2]
_decode_inputs = lambda token, seq_len, blocks: {
    "token_ids": [token],
    "positions": [seq_len],
    "seq_lens": [seq_len],
    "block_tables": [blocks],
    "cu_seqlens": [0, 1],
    "q_lens": [1],
    "mode": "decode",
}


class SimFuture:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._result: Any = None
        self._error: Optional[BaseException] = None

    def _resolve(self, result: Any = None, error: Optional[BaseException] = None) -> None:
        self._result = result
        self._error = error
        self._event.set()

    def is_ready(self) -> bool:
        return self._event.is_set()

    def block_until_ready(self) -> None:
        self._event.wait()
        if self._error is not None:
            raise self._error

    def device_get(self) -> Any:
        self.block_until_ready()
        return self._result


class _TupleViewFuture:
    def __init__(self, fut: SimFuture, index: int) -> None:
        self._fut = fut
        self._index = index

    def is_ready(self) -> bool:
        return self._fut.is_ready()

    def block_until_ready(self) -> None:
        self._fut.block_until_ready()

    def device_get(self) -> Any:
        return self._fut.device_get()[self._index]


class SimDeviceQueue:
    def __init__(self, step_delay_s: float = 0.0) -> None:
        self._q: "_queue.Queue" = _queue.Queue()
        self.step_delay_s = float(step_delay_s)
        self.dispatched = 0
        self.completed = 0
        threading.Thread(target=self._worker, name="sim-device", daemon=True).start()

    def dispatch(self, fn) -> SimFuture:
        fut = SimFuture()
        self._q.put((fn, fut))
        self.dispatched += 1
        return fut

    def _worker(self) -> None:
        while (item := self._q.get()) is not None:
            fn, fut = item
            if self.step_delay_s > 0:
                time.sleep(self.step_delay_s)
            try:
                fut._resolve(result=fn())
            except BaseException as exc:  # noqa: BLE001
                fut._resolve(error=exc)
            self.completed += 1

    def close(self) -> None:
        self._q.put(None)


def _seq_kv_rows(block_table: List[int], kv_len: int, page_size: int) -> List[int]:
    rows: List[int] = []
    rem = int(kv_len)
    for page in block_table:
        take = min(page_size, rem)
        rows.extend(range(page * page_size, page * page_size + take))
        rem -= take
        if rem <= 0:
            break
    assert rem == 0
    return rows


class MiniRunner:
    def __init__(self, device: SimDeviceQueue) -> None:
        self.device = device
        self.kv_scale = np.float32(0.5)
        self.kv_handle: Any = None
        self.submitted = 0
        self.embed = np.random.default_rng(20261025).standard_normal((_VOCAB, _HIDDEN)).astype(np.float32)
        self.rebuild()

    def dispatch_fn(self, inputs: Dict[str, Any]) -> ad.DispatchResult:
        token_ids = [int(t) for t in inputs["token_ids"]]
        seq_lens = [int(s) for s in inputs["seq_lens"]]
        block_tables = inputs["block_tables"]
        q_lens = [int(q) for q in ((inputs["q_lens"] if "q_lens" in inputs else None) or [1] * len(seq_lens))]
        num_seqs, total_tokens = len(seq_lens), len(token_ids)
        if (
            any(not 0 <= t < _VOCAB for t in token_ids)
            or any(s < 0 for s in seq_lens)
            or len(q_lens) != num_seqs
            or sum(q_lens) != total_tokens
            or any((not b or any(not 0 <= p < _NUM_PAGES for p in b)) for b in block_tables)
        ):
            raise ValueError("invalid dispatch inputs")
        bucket_rows = 1
        while bucket_rows < total_tokens:
            bucket_rows *= 2
        meta = ad.make_forward_meta(
            total_tokens,
            bucket_rows,
            _HIDDEN,
            mode=inputs["mode"] if "mode" in inputs else "decode",
            num_seqs=num_seqs,
            bucket=f"seq{bucket_rows}",
        )
        prev = self.kv_handle
        fut = self.device.dispatch(lambda: self._program(token_ids, seq_lens, block_tables, q_lens, prev, bucket_rows))
        hv, kv = _TupleViewFuture(fut, 0), _TupleViewFuture(fut, 1)
        self.kv_handle = kv
        self.submitted += 1
        return ad.DispatchResult(hidden=hv, new_kv=kv, meta=meta)

    def _program(self, token_ids, seq_lens, block_tables, q_lens, prev_kv, bucket_rows: int):
        assert prev_kv.is_ready()
        kv_new, kv_lens = prev_kv.device_get().copy(), []
        for i in range(len(seq_lens)):
            bt = sum(q_lens[:i])
            for j in range(q_lens[i]):
                pos = seq_lens[i] + j
                kv_new[block_tables[i][pos // _PAGE_SIZE] * _PAGE_SIZE + pos % _PAGE_SIZE] = (
                    self.embed[token_ids[bt + j]] * self.kv_scale
                )
            kv_lens.append(seq_lens[i] + q_lens[i])
        hidden = np.zeros((bucket_rows, _HIDDEN), dtype=np.float32)
        for i in range(len(seq_lens)):
            rows, bt = _seq_kv_rows(block_tables[i], kv_lens[i], _PAGE_SIZE), sum(q_lens[:i])
            for j in range(q_lens[i]):
                hidden[bt + j] = self.embed[token_ids[bt + j]] + kv_new[rows].sum(axis=0)
        normed = (hidden * (1.0 / np.sqrt(np.mean(hidden * hidden, axis=-1, keepdims=True) + _EPS))).astype(np.float32)
        return (f32_to_bf16_u16(normed), kv_new)

    def forward_sync(self, inputs: Dict[str, Any]) -> Tuple[bytes, str, List[int]]:
        res = self.dispatch_fn(inputs)
        assert res.meta is not None
        return ad.hidden_to_wire(res.hidden.device_get(), res.meta.total_tokens)

    def rebuild(self) -> None:
        init = SimFuture()
        init._resolve(result=np.zeros((_NUM_PAGES * _PAGE_SIZE, _HIDDEN), dtype=np.float32))
        self.kv_handle = init

    def kv_materialized(self) -> np.ndarray:
        return self.kv_handle.device_get().copy()


def _call_err(fn):
    try:
        fn()
        return None
    except BaseException as exc:  # noqa: BLE001
        return exc


def test_submit_pipeline_backpressure_and_fetch_order() -> None:
    dev = SimDeviceQueue(step_delay_s=0.05)
    try:
        chain = ad.AsyncForwardChain(MiniRunner(dev).dispatch_fn, max_in_flight=2)
        h = chain.submit(_decode_inputs(7, 2, BLOCKS))
        assert not chain.try_fetch(h)["ready"]
        ack_s = ad.validate_submit_ack(ad.build_submit_ack(h, chain))
        assert ack_s.shape == [1, _HIDDEN] and ack_s.dtype == "bfloat16" and ack_s.bucket == "seq1"
        time.sleep(0.08)
        ack_f = ad.validate_fetch_ack(chain.try_fetch(h))
        assert ack_f.ready and ack_f.hidden[0] == MiniRunner(dev).forward_sync(_decode_inputs(7, 2, BLOCKS))[0]
        with pytest.raises(ad.ChainStateError):
            chain.fetch(h, timeout_s=1.0)
        c1 = ad.AsyncForwardChain(MiniRunner(dev).dispatch_fn, max_in_flight=1)
        ha = c1.submit(_decode_inputs(2, 0, BLOCKS))
        with pytest.raises(ad.InFlightLimitError):
            c1.submit(_decode_inputs(3, 1, BLOCKS))
        c1.fetch(ha, timeout_s=5.0)
        h1, h2 = chain.submit(_decode_inputs(1, 0, BLOCKS)), chain.submit(_decode_inputs(2, 1, BLOCKS))
        with pytest.raises(ad.FetchOrderError):
            chain.fetch(h2, timeout_s=5.0)
        assert chain.fetch(h1, timeout_s=5.0)["ready"] and chain.fetch(h2, timeout_s=5.0)["ready"]
    finally:
        dev.close()
    da, db = SimDeviceQueue(), SimDeviceQueue()
    try:
        sr, pr = MiniRunner(da), MiniRunner(db)
        ch, tok = ad.AsyncForwardChain(pr.dispatch_fn, max_in_flight=1), 5
        for step in range(4):
            w_s = sr.forward_sync(_decode_inputs(tok, step, BLOCKS))
            assert ch.fetch(ch.submit(_decode_inputs(tok, step, BLOCKS)), timeout_s=5.0)["hidden_states"] == w_s
            tok = int(abs(float(bf16_u16_to_f32(ad.wire_to_bf16_u16(w_s[0], w_s[2])).sum())) % _VOCAB)
        assert np.array_equal(pr.kv_materialized(), sr.kv_materialized())
    finally:
        da.close()
        db.close()


def test_poison_reset_races_wire_and_protocol_v2() -> None:
    dev = SimDeviceQueue()
    try:
        runner = MiniRunner(dev)
        chain = ad.AsyncForwardChain(runner.dispatch_fn, max_in_flight=2)
        with pytest.raises(ad.PostEnqueueError) as exc_h:
            chain.submit(_decode_inputs(_VOCAB + 5, 0, BLOCKS))
        assert type(exc_h.value.__cause__) is ValueError and chain.stats()["in_flight"] == 0
        saved, runner.embed = runner.embed, None  # type: ignore[assignment]
        ha = chain.submit(_decode_inputs(6, 0, BLOCKS))
        with pytest.raises(ad.ChainExecutionError):
            chain.fetch(ha, timeout_s=5.0)
        with pytest.raises(ad.ChainPoisonedError):
            chain.submit(_decode_inputs(6, 0, BLOCKS))
        assert chain.reset() == [ha]
        runner.embed = saved
        runner.rebuild()
        assert chain.fetch(chain.submit(_decode_inputs(6, 0, BLOCKS)), timeout_s=5.0)["ready"]
    finally:
        dev.close()

    ready = SimFuture()
    ready._resolve(result=np.zeros((1, _HIDDEN), dtype=np.uint16))
    entered, release, slow = threading.Event(), threading.Event(), [True]

    def _slow(_in):
        if slow[0]:
            entered.set()
            release.wait(5.0)
            slow[0] = False
        return ad.DispatchResult(hidden=ready, meta=ad.make_forward_meta(1, 1, _HIDDEN))

    c2, out = ad.AsyncForwardChain(_slow, max_in_flight=2), {}
    th = threading.Thread(target=lambda: out.setdefault("err", _call_err(lambda: c2.submit({}))), daemon=True)
    th.start()
    assert entered.wait(5.0) and c2.reset() == []
    release.set()
    th.join(timeout=5.0)
    assert type(out["err"] if "err" in out else None) is ad.ChainStateError and c2.stats()["reserved"] == 0

    host = np.arange(8 * _HIDDEN, dtype=np.uint16).reshape(8, _HIDDEN)
    data, dt, shp = ad.hidden_to_wire(host, 3)
    assert shp == [3, _HIDDEN] and dt == "bfloat16" and np.array_equal(ad.wire_to_bf16_u16(data, shp), host[:3])
    req_s = protocol.Request(
        id=101,
        method=ad.METHOD_FORWARD_SUBMIT,
        params=protocol.make_forward_submit_params(_decode_inputs(3, 0, BLOCKS), client_window=2),
    )
    assert protocol.decode_request(protocol.encode_request(req_s)).params["inputs"][ad.INPUT_CLIENT_WINDOW] == 2
    payload = os.urandom(_HIDDEN * 2)
    ready_res = {
        "ready": True,
        "handle": 7,
        "hidden_states": (payload, "bfloat16", [1, _HIDDEN]),
        "in_flight": 1,
        "unconfirmed": 1,
        "timings_us": {"enqueue_to_ready_us": 12, "d2h_to_wire_us": 3},
    }
    resp = protocol.Response(id=102, ok=True, result=ready_res, error=None)
    assert ad.validate_fetch_ack(protocol.decode_response(protocol.encode_response(resp)).result).hidden[0] == payload
    for bad_m in (
        {ad.META_TOTAL_TOKENS: 3, ad.META_BUCKET_ROWS: 8, ad.META_HIDDEN_SIZE: 8},
        ad.make_forward_meta(9, 8, _HIDDEN),
        ad.make_forward_meta(3, 8, _HIDDEN, dtype="float16"),
    ):
        with pytest.raises((ValueError, TypeError)):
            ad.normalize_meta(bad_m)


def test_device_spec_cache_async_spec_pipeline_and_skip_wire_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ad.ASYNC_SUBST_ENV_KEY, raising=False)
    assert ad.async_token_subst_enabled({}).value is True
    assert ad.async_token_subst_enabled({ad.ASYNC_SUBST_CONFIG_KEY: False}).value is False
    cache = ad.DeviceSpecStateCache(max_entries=2)
    h1_arr = np.arange(24, dtype=np.float32).reshape(3, 8)
    a1_arr = np.arange(48, dtype=np.float32).reshape(3, 16)
    cache.put(10, hidden=h1_arr, aux=a1_arr, slots=[1, 2])
    cache.put(11, hidden=h1_arr + 1.0, slots=[3])
    assert len(cache) == 2 and cache.get_by_slot(2).handle == 10
    res_in = cache.resolve_spec_inputs(
        {
            protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE: 10,
            protocol.MTP_INPUT_PAIRED_HIDDEN_ROWS: [0, 2],
            protocol.MTP_INPUT_SEED_HIDDENS_HANDLE: 11,
        }
    )
    assert type(res_in[protocol.MTP_INPUT_PAIRED_HIDDENS]) is DevicePairedHiddens
    assert np.array_equal(res_in[protocol.MTP_INPUT_PAIRED_HIDDENS].tensor, a1_arr)
    assert res_in[protocol.MTP_INPUT_PAIRED_HIDDENS].rows == [0, 2]
    assert np.array_equal(res_in[protocol.MTP_INPUT_SEED_HIDDENS], (h1_arr + 1.0)[[0, 2]])
    cache.put(12, hidden=h1_arr + 2.0)
    assert cache.stats()["evictions"] == 1

    dget_calls = {"n": 0}

    class _NoSyncFuture:
        def __init__(self, arr):
            self._arr = arr

        def is_ready(self):
            return True

        def block_until_ready(self):
            return None

        def device_get(self):
            dget_calls["n"] += 1
            return self._arr

    ch = ad.AsyncForwardChain(
        lambda _in: ad.DispatchResult(hidden=_NoSyncFuture(h1_arr), meta=ad.make_forward_meta(3, 3, 8)),
        max_in_flight=2,
    )
    sh = ch.submit({protocol.INPUT_SKIP_WIRE_HIDDEN: True})
    assert dget_calls["n"] == 0 and ch.spec_cache.get(sh) is not None
    ack = ch.fetch(sh, timeout_s=5.0)
    assert ack["ready"] and ack[protocol.WIRE_HIDDEN_SKIPPED_KEY] is True
    assert ack[protocol.DEVICE_HIDDEN_HANDLE_KEY] == sh and dget_calls["n"] == 0

    gates, seen_handles = [threading.Event(), threading.Event()], []

    def _spec_dispatch(inp: Dict[str, Any]) -> ad.SpecDispatchResult:
        idx = len(seen_handles)
        seen_handles.append(inp["round_id"] if "round_id" in inp else None)
        return ad.SpecDispatchResult(
            round_future=ad.SpecRoundFuture(
                draft_tokens=[[11 + idx, 12 + idx]],
                kv_lens_after=[5 + idx],
                hidden_lens=[1],
                skip_wire_hiddens=True,
                ready_probe_fn=gates[idx].is_set,
            ),
            batch=1,
            num_tokens=2,
            device_hidden=h1_arr,
        )

    pipe = ad.AsyncSpecPipeline(_spec_dispatch, max_in_flight=2)
    r1, r2 = pipe.submit({"round_id": 1}), pipe.submit({"round_id": 2})
    assert pipe.stats()["in_flight"] == 2 and pipe.stats()["max_observed_in_flight"] == 2
    assert pipe.stats()["host_sync_count"] == 0 and pipe.try_fetch(r1)["ready"] is False
    with pytest.raises(ad.InFlightLimitError):
        pipe.submit({"round_id": 3})
    with pytest.raises(ad.FetchOrderError):
        pipe.fetch(r2, timeout_s=1.0)
    gates[0].set()
    gates[1].set()
    f1, f2 = pipe.fetch(r1, timeout_s=5.0), pipe.fetch(r2, timeout_s=5.0)
    assert f1["ready"] and f1["result"]["draft_tokens"] == [[11, 12]] and f1["result"]["wire_hiddens_skipped"] is True
    assert f2["ready"] and f2["result"]["draft_tokens"] == [[12, 13]] and pipe.stats()["host_sync_count"] == 0


def test_forward_meta_and_spec_step_meta_typed_contracts() -> None:
    from types import MappingProxyType

    fm = ad.make_forward_meta(2, 4, _HIDDEN, mode="prefill", num_seqs=1, prefix_hit_tokens=[4, 8])
    assert type(fm) is ad.ForwardMeta and fm.prefix_hit_tokens == (4, 8) and ad.wire_shape(fm) == [2, _HIDDEN]
    assert ad.normalize_meta(fm) is fm
    mapped = ad.normalize_meta(
        MappingProxyType(
            {
                ad.META_TOTAL_TOKENS: 2,
                ad.META_BUCKET_ROWS: 4,
                ad.META_HIDDEN_SIZE: _HIDDEN,
                ad.META_DTYPE: "bfloat16",
                ad.RESULT_PREFIX_HIT_TOKENS: [3, 5],
            }
        )
    )
    assert type(mapped) is ad.ForwardMeta and mapped.prefix_hit_tokens == (3, 5)

    cache = ad.DeviceSpecStateCache(max_entries=4)
    h4 = np.arange(4 * _HIDDEN, dtype=np.float32).reshape(4, _HIDDEN)
    cache.put(1, hidden=h4, meta=fm)
    assert np.array_equal(cache.get_device_tensor(1, prefer_aux=False), h4[:2])

    spec_meta = ad.SpecStepMeta(first_dev="tok0", total_tokens=1)
    pipe = ad.AsyncSpecPipeline(
        lambda _inp: ad.SpecDispatchResult(
            round_future=ad.SpecRoundFuture(draft_tokens=[[1]], kv_lens_after=[2], hidden_lens=[1], skip_wire_hiddens=True),
            batch=1,
            num_tokens=1,
            device_hidden=h4,
            meta=spec_meta,
        ),
        spec_cache=cache,
        max_in_flight=2,
    )
    sh = pipe.submit({"round_id": 9})
    entry = cache.get(sh)
    assert entry is not None and entry.meta == spec_meta
    assert np.array_equal(cache.get_device_tensor(sh, prefer_aux=False), h4[:1])
    assert pipe.fetch(sh, timeout_s=5.0)["ready"] is True


def test_chunked_tensor_future_flattening_and_zero_compile() -> None:
    import jax
    import jax.numpy as jnp
    from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
    from rtp_llm.tpu.worker.runtime import bf16_wire

    c0 = jax.device_put(jnp.arange(24, dtype=jnp.bfloat16).reshape(6, 4))
    c1 = jax.device_put(jnp.arange(100, 124, dtype=jnp.bfloat16).reshape(6, 4))
    a0 = jax.device_put(jnp.arange(48, dtype=jnp.bfloat16).reshape(6, 8))
    a1 = jax.device_put(jnp.arange(100, 148, dtype=jnp.bfloat16).reshape(6, 8))
    jax.block_until_ready((c0, c1, a0, a1))

    with ZeroRecompileGuard(jax, strict=True, label="chunked_future_test") as guard:
        inner = ad.ChunkedTensorFuture([(c0, (0, 3)), (c1, (0, 2))], hidden_size=4)
        outer = ad.ChunkedTensorFuture(
            [(inner, (1, 5))],
            aux_parts=[(a0, (1, 3)), (a1, (0, 2))],
            hidden_size=4,
            aux_size=8,
        )
        assert outer.shape == (4, 4) and outer.ndim == 2 and outer.has_aux_or_extra is True
        outer.block_until_ready()
        got_h = bf16_wire.bf16_u16_to_f32(outer.device_get())
        aw = outer.aux_wire(4)
        assert aw is not None
        got_a = bf16_wire.bf16_u16_to_f32(bf16_wire.wire_to_bf16_u16(aw[0], aw[2]))
    assert guard.report is not None and guard.report.passed is True
    exp_h = np.concatenate([np.arange(4, 12, dtype=np.float32).reshape(2, 4), np.arange(100, 108, dtype=np.float32).reshape(2, 4)], axis=0)
    exp_a = np.concatenate([np.arange(8, 24, dtype=np.float32).reshape(2, 8), np.arange(100, 116, dtype=np.float32).reshape(2, 8)], axis=0)
    np.testing.assert_allclose(got_h, exp_h, atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(got_a, exp_a, atol=1e-2, rtol=1e-2)
