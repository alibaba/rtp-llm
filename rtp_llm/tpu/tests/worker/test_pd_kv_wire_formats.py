# -*- coding: utf-8 -*-
"""Pure-L3 worker PD KV wire format tests: tag grammar, LINEAR/OPAQUE codecs, BF16/FP8+scale, and zero-copy donate scatter."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from _test_helpers import ServerHandle, cos_sim, require_jax
from rtp_llm.tpu.protocol import INPUT_CACHE_BLOCK_TABLES, INPUT_MODE, INPUT_SEQ_LENS, MODE_PREFILL
from rtp_llm.tpu.worker.models.qwen35 import parse_qwen35_wire_tag
from rtp_llm.tpu.worker.runtime import batch_meta as bm, kv_pools, pd_wire as pw
from rtp_llm.tpu.worker.server import RunnerBase


def test_wire_tag_grammar_codecs_and_cached_donate_scatter() -> None:
    assert pw.parse_wire_tag(None, ("default",), default_tag="default") == pw.WireTag("default", 0, 1, 0, True)
    assert pw.parse_wire_tag("default@tp=2/4@scale=128", ("default",)) == pw.WireTag("default", 2, 4, 128, False)
    assert pw.parse_wire_tag("full@tp=1/4", ("full_kv",), aliases={"full": "full_kv"}) == pw.WireTag("full_kv", 1, 4, 0, True)
    for bad in ("bogus", "default@tp=4/4", "default@scale=-1", "default@foo=1"):
        with pytest.raises(ValueError):
            pw.parse_wire_tag(bad, ("default",))

    assert parse_qwen35_wire_tag("full@tp=3/4") == ("full", 3, 4, 0)
    assert parse_qwen35_wire_tag("gdn_state@tp=1/2") == ("linear", 1, 2, 0)
    with pytest.raises(NotImplementedError):
        parse_qwen35_wire_tag("bogus_tag")

    rng = np.random.default_rng(19)
    ssm = rng.standard_normal((4, 8, 8)).astype(np.float32)
    conv = rng.standard_normal((3, 24)).astype(np.float32)
    raw_f32 = pw.pack_linear_block(ssm, conv, ssm_dtype="float32", conv_dtype="float32", block_bytes=2048)
    assert len(raw_f32) == 2048
    u_ssm, u_conv = pw.unpack_linear_block(raw_f32, ssm_shape=ssm.shape, conv_shape=conv.shape, ssm_dtype="float32", conv_dtype="float32")
    np.testing.assert_allclose(u_ssm, ssm, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(u_conv, conv, rtol=1e-5, atol=1e-6)

    ring = rng.standard_normal((2, 16, 8)).astype(np.float32)
    r_raw = pw.pack_opaque_blocks(ring, dtype="float32", block_bytes=1024)
    assert len(r_raw) == 2048
    np.testing.assert_allclose(pw.unpack_opaque_blocks(r_raw, count=2, elem_shape=(16, 8), dtype="float32"), ring, rtol=1e-5, atol=1e-6)

    inp = {
        INPUT_MODE: MODE_PREFILL,
        INPUT_SEQ_LENS: [0, 5],
        bm.INPUT_REQUEST_IDS: [101, None],
        INPUT_CACHE_BLOCK_TABLES: {"linear": [[4, 9, -1], [-1, 7]], "ple_ngram_ctx": [[3], []]},
    }
    assert (bm.cache_block_tail(inp, "linear", 0), bm.cache_block_tail(inp, "linear", 1)) == (9, 7)

    # Cached donate_argnums=(0,) zero-copy scatter + MHA pair RPA roundtrip.
    jax, jnp, devs = require_jax(1)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    sh_1 = NamedSharding(Mesh(np.array(devs[:1]), ("x",)), P())
    src = jax.device_put(
        jnp.asarray(np.random.default_rng(9).integers(1, 0x7F00, size=(4, 4, 2, 2, 128), dtype=np.uint16)),
        sh_1,
    )
    dst0 = jax.device_put(jnp.zeros_like(src), sh_1)
    payload = pw.read_device_blocks(src, np.array([1, 3], np.int32))
    dst1 = pw.write_device_blocks(dst0, np.array([0, 2], np.int32), payload)
    assert dst0.is_deleted()
    np.testing.assert_array_equal(np.asarray(dst1)[[0, 2]], np.asarray(src)[[1, 3]])

    k_u16 = (np.arange(4 * 4 * 4 * 128, dtype=np.uint16) % 0x3F00 + 0x3F80).reshape(4, 4, 4, 128)
    v_u16 = (np.arange(4 * 4 * 4 * 128, dtype=np.uint16) % 0x3F00 + 0x4000).reshape(4, 4, 4, 128)
    k = jax.lax.bitcast_convert_type(jnp.asarray(k_u16), jnp.bfloat16)
    v = jax.lax.bitcast_convert_type(jnp.asarray(v_u16), jnp.bfloat16)
    dk, dv = jnp.zeros_like(k), jnp.zeros_like(v)
    for rk in range(2):
        dk, dv = pw.write_mha_pair_rpa_bf16(
            dk,
            dv,
            np.array([0, 3], np.int32),
            pw.read_mha_pair_rpa_bf16(k, v, np.array([1, 2], np.int32), tp_rank=rk, tp_size=2),
            tp_rank=rk,
            tp_size=2,
        )
    np.testing.assert_array_equal(np.asarray(jax.lax.bitcast_convert_type(dk, jnp.uint16))[[0, 3]], k_u16[[1, 2]])
    np.testing.assert_array_equal(np.asarray(jax.lax.bitcast_convert_type(dv, jnp.uint16))[[0, 3]], v_u16[[1, 2]])
    assert cos_sim(np.asarray(u_conv, np.float32), conv) >= 0.9999


@pytest.mark.parametrize("tp_size", [1, 4])
@pytest.mark.parametrize("scale_tail", [None, (2, 8)])
def test_rpa_kv_bf16_fp8_scale_planes_over_worker_server_loopback(
    tp_size: int, scale_tail: Optional[Tuple[int, ...]]
) -> None:
    num_layers, num_blocks, page_size, kvh, hd = 2, 6, 4, 4, 128
    is_fp8 = scale_tail is not None
    packing, dtype = (4, np.uint8) if is_fp8 else (2, np.uint16)
    shape = (num_blocks, page_size, (2 * kvh) // packing, packing, hd)

    class _Pool:
        def __init__(self, fill: bool) -> None:
            rng = np.random.default_rng(17 + tp_size)
            self.num_layers = num_layers
            self.num_pages = num_blocks
            self.page_size = page_size
            self.num_kv_heads = kvh
            self.head_dim = hd
            self.kv_bits = 8 if is_fp8 else 16
            self.layers = [
                (rng.integers(1, 200, size=shape, dtype=dtype) if fill else np.zeros(shape, dtype=dtype))
                for _ in range(num_layers)
            ]
            self.scale_layers = (
                [
                    (
                        rng.uniform(0.25, 2.0, size=(num_blocks,) + scale_tail).astype(np.float32)
                        if fill
                        else np.zeros((num_blocks,) + scale_tail, dtype=np.float32)
                    )
                    for _ in range(num_layers)
                ]
                if scale_tail
                else None
            )

        def block_shape(self) -> Tuple[int, ...]:
            return shape[1:]

        def block_nbytes(self) -> int:
            return int(np.prod(shape[1:])) * int(np.dtype(dtype).itemsize)

        def read_blocks(self, blocks: List[int], layers: Optional[List[int]] = None) -> bytes:
            sel = range(self.num_layers) if layers is None else layers
            return b"".join(np.ascontiguousarray(self.layers[l][blocks]).tobytes() for l in sel)

        def write_blocks(self, blocks: List[int], layers: Optional[List[int]], payload: bytes) -> int:
            seg = len(blocks) * self.block_nbytes()
            for i, l in enumerate(range(self.num_layers) if layers is None else layers):
                self.layers[l][blocks] = np.frombuffer(payload[i * seg : (i + 1) * seg], dtype=dtype).reshape(
                    (len(blocks),) + shape[1:]
                )
            return len(payload)

    class _WireRunner(RunnerBase):
        name = "rpa_wire_runner"
        accepts_kv_tag = True

        def init(self) -> None:
            self.kv = _Pool(fill=bool(self.config["fill"] if "fill" in self.config else False))

        def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
            wt = pw.parse_wire_tag(tag, ("default",), default_tag="default")
            sel = pw.validate_layer_indices(layers, range(self.kv.num_layers))
            b_ids = pw.validate_block_ids(blocks, self.kv.num_pages)
            return b"".join(
                (
                    pw.read_rpa_head_shard(self.kv, b_ids, l, wt.tp_rank, wt.tp_size)
                    if wt.tp_size > 1
                    else self.kv.read_blocks(b_ids, [l])
                )
                + (pw.read_scale_layer(self.kv, b_ids, l, wt.scale_bytes) if wt.scale_bytes > 0 else b"")
                for l in sel
            )

        def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
            wt = pw.parse_wire_tag(tag, ("default",), default_tag="default")
            sel = pw.validate_layer_indices(layers, range(self.kv.num_layers))
            b_ids = pw.validate_block_ids(blocks, self.kv.num_pages)
            item, _, t_sz, _, _, d_al, _, h2_al = pw._rpa_shard_geom(self.kv, wt.tp_size)
            seg_kv = len(b_ids) * (t_sz * h2_al * d_al * item if wt.tp_size > 1 else self.kv.block_nbytes())
            seg_sc, pos = len(b_ids) * wt.scale_bytes, 0
            for l in sel:
                chunk = payload[pos : pos + seg_kv]
                pos += seg_kv
                if wt.tp_size > 1:
                    pw.write_rpa_head_shard(self.kv, b_ids, l, chunk, wt.tp_rank, wt.tp_size)
                else:
                    self.kv.write_blocks(b_ids, [l], chunk)
                if seg_sc > 0:
                    pw.write_scale_layer(self.kv, b_ids, l, payload[pos : pos + seg_sc], wt.scale_bytes)
                    pos += seg_sc
            return pos

        def kv_layers(self, tag: Optional[str] = None) -> Dict[int, kv_pools.LayerReadyGroup]:
            pw.parse_wire_tag(tag, ("default",), default_tag="default")
            return pw.layer_ready_groups({i: [self.kv.layers[i]] for i in range(self.kv.num_layers)})

    p_srv, d_srv = ServerHandle(_WireRunner), ServerHandle(_WireRunner)
    pw.bind_server_kv_wire(p_srv.server)
    pw.bind_server_kv_wire(d_srv.server)
    try:
        pc, dc = p_srv.client(), d_srv.client()
        pc.init({"fill": True})
        dc.init({"fill": False})
        sc_b = int(np.prod(scale_tail)) * 4 if scale_tail else 0
        src_b, dst_b = [1, 4], [2, 5]
        for rk in range(tp_size):
            tag = "default" + (f"@tp={rk}/{tp_size}" if tp_size > 1 else "") + (f"@scale={sc_b}" if sc_b else "")
            wire = pc.send_request("kv_read", {"blocks": src_b, "layers": [0, 1], "tag": tag})
            ack = dc.send_request(
                "kv_write",
                {"blocks": dst_b, "layers": [0, 1], "payload": wire, "tag": tag, "wait_for_completion": True},
            )
            assert ack["written"] == len(wire) and ack["completed"] is True
        for l in range(num_layers):
            np.testing.assert_array_equal(d_srv.runner().kv.layers[l][dst_b], p_srv.runner().kv.layers[l][src_b])
            if scale_tail is not None:
                np.testing.assert_array_equal(
                    d_srv.runner().kv.scale_layers[l][dst_b], p_srv.runner().kv.scale_layers[l][src_b]
                )
        pc.close()
        dc.close()
    finally:
        p_srv.close()
        d_srv.close()


def test_spmd_wire_geom_head_slicing_and_validation() -> None:
    from types import SimpleNamespace
    from rtp_llm.tpu.worker.runtime import spmd_mesh

    pool = SimpleNamespace(num_pages=4, num_layers=2, num_kv_heads=1, head_dim=128, block_shape=lambda: (16, 1, 2, 128))
    assert pw._spmd_wire_geom(pool, [0], [0], 0, 2, True)[7:] == (1, 0, 2)
    assert pw._spmd_wire_geom(pool, [0], [0], 1, 2, True)[7:] == (1, 1, 2)
    with pytest.raises(ValueError, match="invalid TP slice"):
        pw._spmd_wire_geom(pool, [0], [0], 0, 4, True)
    with pytest.raises(spmd_mesh.ParallelConfigError, match="matching tp_size"):
        spmd_mesh.validate_kv_transition("cp", "dp_tp", 1, 2)
    assert spmd_mesh.validate_kv_transition("single", "dp_tp", 1, 2) == spmd_mesh.KV_LAYOUT_PAGE_SHARDED
    assert spmd_mesh.validate_kv_transition("cp_ep", "dp_tp_ep", 2, 2) == spmd_mesh.KV_LAYOUT_PAGE_SHARDED


def test_pd_wire_read_lock_and_sync_kv_write_completion_kv_wait_ready() -> None:
    """Verify TagWireDesc.read_lock guards pre_read+kv_read and _sync_kv_write_completion dispatches kv_wait_ready."""
    import contextlib
    from rtp_llm.tpu.worker import server_helpers as sh

    events: List[str] = []

    @contextlib.contextmanager
    def _rlock():
        events.append("enter_read_lock")
        try:
            yield
        finally:
            events.append("exit_read_lock")

    arr = np.arange(4 * 2 * 4, dtype=np.float32).reshape(4, 2, 4)
    desc = pw.TagWireDesc(
        "full", lambda: 4, lambda: (0, 1), lambda l: (arr,), lambda l, a: None,
        pre_read=lambda ls: events.append(f"pre_read:{list(ls)}"), read_lock=_rlock,
    )
    adp = pw.PdKvWireAdapter((desc,), default_tag="full")
    raw = adp.kv_read([1, 2], [0], tag="full")
    assert len(raw) == 2 * 2 * 4 * 4
    assert events == ["enter_read_lock", "pre_read:[0]", "exit_read_lock", "enter_read_lock", "exit_read_lock"]

    wait_calls: List[Tuple[Optional[List[int]], Optional[str]]] = []

    class _WaitTagRunner(RunnerBase):
        accepts_kv_tag = True

        def kv_wait_ready(self, layers: Optional[List[int]] = None, *, tag: Optional[str] = None) -> None:
            wait_calls.append((layers, tag))

    class _WaitNoTagRunner(RunnerBase):
        accepts_kv_tag = False

        def kv_wait_ready(self, layers: Optional[List[int]] = None, *, tag: Optional[str] = None) -> None:
            wait_calls.append((layers, tag))

    sh._sync_kv_write_completion(_WaitTagRunner({}), [0, 1], "full")
    sh._sync_kv_write_completion(_WaitNoTagRunner({}), [0], "full")
    assert wait_calls == [([0, 1], "full"), ([0], None)]

    class _WriteAndWaitRunner(_WaitTagRunner):
        def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
            return len(payload)

    srv = ServerHandle(_WriteAndWaitRunner)
    pw.bind_server_kv_wire(srv.server)
    try:
        cli = srv.client()
        cli.init({})
        ack = cli.send_request("kv_write", {"blocks": [0], "layers": [1], "payload": b"abcd", "tag": "full", "wait_for_completion": True})
        assert ack["written"] == 4 and ack["completed"] is True
        assert wait_calls[-1] == ([1], "full")
        cli.close()
    finally:
        srv.close()


def test_pd_wire_pre_write_blocks_receives_blocks_and_layers() -> None:
    """Verify TagWireDesc.pre_write_blocks receives (blocks, layers) before set_arrays and supersedes pre_write."""
    seen: List[Tuple[str, List[int], List[int]]] = []
    arr = np.zeros((4, 2, 4), dtype=np.float32)

    def _set_arr(lyr: int, arrs: Tuple[np.ndarray, ...]) -> None:
        seen.append(("set", [lyr], [int(arrs[0].shape[0])]))

    desc = pw.TagWireDesc(
        "full", lambda: 4, lambda: (0, 1), lambda l: (arr,), _set_arr,
        pre_write=lambda ls: seen.append(("pre_write", [], list(ls))),
        pre_write_blocks=lambda bs, ls: seen.append(("pre_write_blocks", list(bs), list(ls))),
        post_write=lambda bs, ls: seen.append(("post_write", list(bs), list(ls))),
        write_lock=lambda: __import__("contextlib").nullcontext(),
    )
    adp = pw.PdKvWireAdapter((desc,), default_tag="full")
    raw = np.ones((2, 2, 4), dtype=np.float32).tobytes() * 2
    adp.kv_write([1, 3], [0, 1], raw, tag="full")
    assert seen == [
        ("pre_write_blocks", [1, 3], [0]), ("set", [0], [4]), ("post_write", [1, 3], [0]),
        ("pre_write_blocks", [1, 3], [1]), ("set", [1], [4]), ("post_write", [1, 3], [1]),
    ]


def test_pd_kv_wire_row_slice_jit_bucketing_and_cache_cap() -> None:
    """Assert power-of-2 bucketing (len=3,15 -> 4,16), 0 runtime compiles post-prewarm, and OrderedDict LRU >256 without lambda."""
    from unittest.mock import patch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, SingleDeviceSharding
    from rtp_llm.tpu.worker.models.qwen38 import pd_kv_wire

    jax, jnp, devs = require_jax(4)
    pd_kv_wire._ROW_SLICE_JITS.clear()
    arr_single = jax.device_put(jnp.arange(32 * 4, dtype=jnp.float32).reshape(32, 4), SingleDeviceSharding(devs[0]))
    arr_sharded = jax.device_put(
        jnp.arange(32 * 4, dtype=jnp.bfloat16).reshape(32, 4),
        NamedSharding(Mesh(np.asarray(devs[:4], dtype=object), ("cp",)), P("cp", None)),
    )
    warmed = pd_kv_wire.prewarm_row_slice_jits([(arr_single, True), (arr_sharded, False)], caps=(1, 2, 4, 8, 16))
    assert warmed > 0

    exp_single = np.asarray(jax.device_get(arr_single))
    exp_sharded = np.asarray(jax.device_get(jax.lax.bitcast_convert_type(arr_sharded, jnp.uint16)))
    events, dur_events, listening = [], [], [True]
    jax.monitoring.register_event_listener(lambda n, *_a, **_kw: events.append(str(n)) if (listening[0] and "compile" in str(n).lower()) else None)
    jax.monitoring.register_event_duration_secs_listener(lambda n, _s, **kw: dur_events.append((str(n), str(kw["fun_name"] if "fun_name" in kw else ""))) if (listening[0] and "compile" in str(n).lower()) else None)
    try:
        for idx_list in ([0, 1, 2], list(range(15))):
            idx_np = np.asarray(idx_list, dtype=np.int32)
            s_one, dt_one = pd_kv_wire._snapshot_rows_device(arr_single, idx_np, cast_bf16=True)
            h_one = pd_kv_wire._snapshot_to_host_np(s_one, dt_one)
            assert h_one.shape == (len(idx_list), 4) and h_one.dtype == np.uint16
            np.testing.assert_array_equal(h_one, pw.f32_to_bf16_u16(exp_single[idx_np]))

            s_sh, dt_sh = pd_kv_wire._snapshot_rows_device(arr_sharded, idx_np, cast_bf16=False)
            h_sh = pd_kv_wire._snapshot_to_host_np(s_sh, dt_sh)
            assert h_sh.shape == (len(idx_list), 4) and h_sh.dtype == np.uint16
            np.testing.assert_array_equal(h_sh, exp_sharded[idx_np])
    finally:
        listening[0] = False
    assert events == [] and dur_events == [], f"unexpected compiles on len=3,15: {events} {dur_events}"
    loc_caps = {k[4] for k in pd_kv_wire._ROW_SLICE_JITS if type(k) is tuple and k[0] == "local_sh"}
    assert loc_caps.issubset({1, 2, 4, 8, 16}) and {4, 8, 16}.issubset(loc_caps)

    pd_kv_wire._ROW_SLICE_JITS.clear()
    jit_calls: List[str] = []
    orig_jit = jax.jit

    def _spy_jit(fn, *args, **kwargs):
        jit_calls.append(fn.__name__)
        return orig_jit(fn, *args, **kwargs)

    with patch.object(jax, "jit", _spy_jit):
        for i in range(300):
            pd_kv_wire._get_row_slice_jit(("cap_test", i), jax, "raw", dev=devs[0])
        assert len(pd_kv_wire._ROW_SLICE_JITS) == 300 and len(jit_calls) == 300
        assert set(jit_calls) == {"_slice_raw"} and "<lambda>" not in jit_calls
        for i in range(300):
            pd_kv_wire._get_row_slice_jit(("cap_test", i), jax, "raw", dev=devs[0])
        assert len(jit_calls) == 300

        pd_kv_wire._ROW_SLICE_JITS.clear()
        with patch.object(pd_kv_wire, "_ROW_SLICE_JITS_MAX", 4):
            for i in range(4):
                pd_kv_wire._get_row_slice_jit(("lru", i), jax, "raw", dev=devs[0])
            pd_kv_wire._get_row_slice_jit(("lru", 0), jax, "raw", dev=devs[0])
            pd_kv_wire._get_row_slice_jit(("lru", 4), jax, "raw", dev=devs[0])
            assert list(pd_kv_wire._ROW_SLICE_JITS.keys()) == [("lru", 2), ("lru", 3), ("lru", 0), ("lru", 4)]
    pd_kv_wire._ROW_SLICE_JITS.clear()


def test_pd_wire_kv_read_releases_read_lock_before_d2h() -> None:
    """Assert prewarm_kv_gather covers unseen len=15->16 with 0 compiles and kv_read releases read_lock before D2H."""
    import contextlib
    import threading
    from unittest.mock import patch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    jax, jnp, devs = require_jax(2)
    sh = NamedSharding(Mesh(np.asarray(devs[:1], dtype=object), ("x",)), P())
    rng = np.random.default_rng(71)
    k_np = (rng.integers(1, 0x3F00, size=(20, 2, 2, 128), dtype=np.uint16) + 0x3F80)
    v_np = (rng.integers(1, 0x3F00, size=(20, 2, 2, 128), dtype=np.uint16) + 0x4000)
    k_arr = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(k_np), jnp.bfloat16), sh)
    v_arr = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(v_np), jnp.bfloat16), sh)
    idx_arr = jax.device_put(jnp.asarray(rng.integers(0, 200, size=(20, 2, 8), dtype=np.uint8)), sh)

    pw._GATHER_JIT_CACHE.clear()
    warmed_cnt = pw.prewarm_kv_gather([k_arr, v_arr, idx_arr], caps=(1, 2, 4, 8, 16))
    assert warmed_cnt == 10
    got_raw = np.asarray(jax.device_get(pw._gather_arr_raw(idx_arr, jnp.array([2, 5, 7], jnp.int32), jax, jnp)))
    assert got_raw.shape == (3, 2, 8) and np.array_equal(got_raw[1], np.asarray(idx_arr)[5])

    events, dur_events, listening = [], [], [True]
    jax.monitoring.register_event_listener(lambda n, *_a, **_kw: events.append(str(n)) if (listening[0] and "compile" in str(n).lower()) else None)
    jax.monitoring.register_event_duration_secs_listener(lambda n, _s, **kw: dur_events.append((str(n), str(kw["fun_name"] if "fun_name" in kw else ""))) if (listening[0] and "compile" in str(n).lower()) else None)
    try:
        batched = pw.read_device_blocks_batch([k_arr, v_arr, idx_arr], np.arange(15, dtype=np.int32))
    finally:
        listening[0] = False
    assert events == [] and dur_events == [], f"unexpected compiles on unseen len=15: {events} {dur_events}"
    assert [a.shape for a in batched] == [(15, 2, 2, 128), (15, 2, 2, 128), (15, 2, 8)]
    np.testing.assert_array_equal(batched[0], k_np[:15])
    np.testing.assert_array_equal(batched[1], v_np[:15])

    for use_mha, tag_name in ((False, "idx"), (True, "full")):
        tls = threading.local()
        orig_gather = pw._gather_arr_raw
        orig_finish = pw._finish_device_blocks_host
        barrier = threading.Barrier(4, timeout=5.0)
        lock_state_inside_gather: List[bool] = []
        lock_state_inside_d2h: List[bool] = []
        state_mu = threading.Lock()

        @contextlib.contextmanager
        def _tracked_rlock():
            tls.held = True
            try:
                yield
            finally:
                tls.held = False

        def _gather_spy(*a, **kw):
            with state_mu:
                lock_state_inside_gather.append(bool(tls.held if "held" in dir(tls) else False))
            return orig_gather(*a, **kw)

        def _d2h_spy(*a, **kw):
            with state_mu:
                lock_state_inside_d2h.append(bool(tls.held if "held" in dir(tls) else False))
            barrier.wait()
            return orig_finish(*a, **kw)

        if use_mha:
            desc = pw.TagWireDesc("qsa_kv", lambda: 20, lambda: (0, 1, 2, 3), lambda l: (k_arr, v_arr), lambda l, a: None, mha_pair_wire=True, read_lock=_tracked_rlock)
            adp = pw.PdKvWireAdapter((desc,), aliases={"full": "qsa_kv"}, default_tag="qsa_kv")
        else:
            desc = pw.TagWireDesc("idx", lambda: 20, lambda: (0, 1, 2, 3), lambda l: (idx_arr,), lambda l, a: None, read_lock=_tracked_rlock)
            adp = pw.PdKvWireAdapter((desc,), default_tag="idx")

        results: List[bytes] = []
        errs: List[BaseException] = []
        with patch.object(pw, "_gather_arr_raw", _gather_spy), patch.object(pw, "_finish_device_blocks_host", _d2h_spy):
            def _worker(lyr_id: int):
                try:
                    results.append(adp.kv_read([1, 3, 5], [lyr_id], tag=tag_name))
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            threads = [threading.Thread(target=_worker, args=(li,)) for li in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
        assert not errs, f"concurrent kv_read raised: {errs}"
        assert lock_state_inside_gather and all(lock_state_inside_gather)
        assert lock_state_inside_d2h == [False, False, False, False]
        assert len(results) == 4 and all(r == results[0] and len(r) > 0 for r in results)

    from types import SimpleNamespace
    from rtp_llm.tpu.worker.models.qwen38 import pd_kv_wire

    held_q38: Dict[str, bool] = {"staged": False, "rs": False}
    seen_snap_locks: List[Tuple[str, bool, bool]] = []

    class _TrackLock:
        def __init__(self, name: str) -> None:
            self._name = name
        def __enter__(self):
            held_q38[self._name] = True
            return self
        def __exit__(self, *_a):
            held_q38[self._name] = False

    fake_cfg = SimpleNamespace(
        full_attn_layers=(0,), gdn_layers=(1,), ple_layers=(), indexer_compress_ratio=16, indexer_head_dim=8,
        linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=4, linear_value_head_dim=4,
        linear_conv_kernel_dim=2, gdn_conv_dim=12,
    )
    fake_store = SimpleNamespace(
        indexer={0: idx_arr},
        gdn_recurrent={1: jax.device_put(jnp.ones((4, 1, 4, 4), jnp.float32), sh)},
        gdn_conv={1: jax.device_put(jnp.ones((4, 12, 1), jnp.float32), sh)},
    )
    fake_runner = SimpleNamespace(
        qwen38_config=fake_cfg, config={}, _store=fake_store, pools=SimpleNamespace(kv_num_blocks=20),
        _staged={"linear": {}}, _blk_to_slot={("linear", 1): 1},
        _staged_lock=_TrackLock("staged"), _rs_pool_lock=_TrackLock("rs"),
        _sync_store_to_pools=lambda **_kw: None, _pd_kv_wire_adapter=lambda: None,
    )
    orig_snap = pd_kv_wire._snapshot_rows_device
    orig_host = pd_kv_wire._snapshot_to_host_np

    def _spy_snap(*a, **kw):
        seen_snap_locks.append(("snap", held_q38["staged"], held_q38["rs"]))
        return orig_snap(*a, **kw)

    def _spy_host(*a, **kw):
        seen_snap_locks.append(("host", held_q38["staged"], held_q38["rs"]))
        return orig_host(*a, **kw)

    with patch.object(pd_kv_wire, "_snapshot_rows_device", _spy_snap), patch.object(pd_kv_wire, "_snapshot_to_host_np", _spy_host):
        assert len(pd_kv_wire.kv_wire_read(fake_runner, [1, 2, 3], [0], "indexer_kv")) > 0
        assert len(pd_kv_wire.kv_wire_read(fake_runner, [1], [1], "linear")) > 0
    assert seen_snap_locks == [
        ("snap", False, True), ("host", False, False),
        ("snap", True, True), ("snap", True, True), ("host", False, False), ("host", False, False),
    ]


def test_pd_kv_wire_linear_roundtrip_len1_and_len4() -> None:
    """Assert kv_wire_read('linear') -> kv_wire_write('linear') -> materialize_staged exact parity for len=1 & len=4."""
    import threading
    from types import SimpleNamespace
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import _qwen_test_ckpt as qck
    from rtp_llm.tpu.worker.models.qwen38 import pd_kv_wire, pools_store, slot_lifecycle
    from rtp_llm.tpu.worker.runtime import bf16_wire

    jax, jnp, devs = require_jax(8)
    mesh = Mesh(np.asarray(devs, dtype=object).reshape(8, 1), ("cp", "tp"))
    cfg = qck.q38_config(_text={"linear_num_value_heads": 8, "num_attention_heads": 8, "indexer_compress_ratio": 4})
    slots_n, kv_n, pt_n = 16, 32, 128

    def _mk_r() -> SimpleNamespace:
        pl = pools_store.Qwen38DevicePools(cfg, state_slots=slots_n, ple_conv_slots=slots_n, kv_num_blocks=kv_n, page_tokens=pt_n, devices=devs, mesh=mesh, pool_axis="cp")
        r = SimpleNamespace(
            qwen38_config=cfg, config={"ssm_state_dtype": "float32", "conv_state_dtype": "bfloat16"},
            pools=pl, kv_page_tokens=pt_n, state_slots=slots_n,
            _staged_lock=threading.RLock(), _rs_pool_lock=threading.RLock(), _decode_rs=None, _ple_history={},
            _staged={t: {} for t in pd_kv_wire._STATE_TAGS}, _slot_book=slot_lifecycle.make_slot_book_state(),
            _sync_store_to_pools=lambda **_kw: None, _sync_pools_to_store=lambda *_a, **_kw: None,
        )
        r._blk_to_slot, r._slot_blks, r._rec_rid_to_slot = r._slot_book.blk_to_slot, r._slot_book.slot_blks, r._slot_book.rec_rid_to_slot
        r._store = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=slots_n, ple_slots=slots_n, kv_num_blocks=kv_n, page_tokens=pt_n,
            arrays=pools_store.adopt_device_pools(pl, cfg, jax.device_put, lambda _: devs[0], jax_mod=jax),
            put=jax.device_put, device_of=lambda _: devs[0], jax_mod=jax, mesh=mesh, pool_axis="cp",
        )
        return r

    src_r, dst_r = _mk_r(), _mk_r()
    rng, sh_cp, exp_rec, exp_conv = np.random.default_rng(142), NamedSharding(mesh, P("cp")), {}, {}
    for l in cfg.gdn_layers:
        r_np = rng.standard_normal((slots_n, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim)).astype(np.float32)
        c_np = rng.standard_normal((slots_n, cfg.gdn_conv_dim, cfg.linear_conv_kernel_dim - 1)).astype(np.float32)
        exp_rec[l], exp_conv[l] = r_np, c_np
        src_r._store.gdn_recurrent[l] = jax.device_put(jnp.asarray(r_np), sh_cp)
        src_r._store.gdn_conv[l] = jax.device_put(jnp.asarray(c_np), sh_cp)
    pd_kv_wire._ROW_SLICE_JITS.clear()
    assert pd_kv_wire.prewarm_row_slice_jits(
        [(src_r._store.gdn_recurrent[l], False) for l in cfg.gdn_layers] + [(src_r._store.gdn_conv[l], True) for l in cfg.gdn_layers]
    ) > 0
    src_slots, blk_ids = [1, 3, 7, 15], [100, 101, 102, 103]
    for sl, blk in zip(src_slots, blk_ids):
        src_r._blk_to_slot[("linear", blk)] = sl

    for sub_blks, sub_slots, dst_sl in (([103], [15], 5), ([100], [1], 6), (blk_ids, src_slots, 9)):
        payload = pd_kv_wire.kv_wire_read(src_r, sub_blks, list(cfg.gdn_layers), "linear")
        for idx_t, (tgt_blk, src_sl) in enumerate(zip(sub_blks, sub_slots)):
            assert pd_kv_wire.kv_wire_write(dst_r, sub_blks, list(cfg.gdn_layers), payload, "linear") == len(payload)
            dst_r._store.open_blk_pos0[dst_sl] = np.array([11, 22, 33], dtype=np.int32)
            assert pd_kv_wire.materialize_staged(dst_r, dst_sl, {"linear": tgt_blk}, {INPUT_CACHE_BLOCK_TABLES: {"linear": [sub_blks]}}, 0, preserve_unstaged=(idx_t == 0)) is True
            assert (dst_r._store.open_blk_pos0[dst_sl].tolist() == [11, 22, 33]) if idx_t == 0 else (dst_r._store.open_blk_pos0[dst_sl].tolist() == [0, 0, 0])
            for l in cfg.gdn_layers:
                np.testing.assert_array_equal(np.asarray(jax.device_get(dst_r._store.gdn_recurrent[l]))[dst_sl], exp_rec[l][src_sl])
                exp_c_bf16 = bf16_wire.bf16_u16_to_f32(bf16_wire.f32_to_bf16_u16(exp_conv[l][src_sl]))
                np.testing.assert_array_equal(np.asarray(jax.device_get(dst_r._store.gdn_conv[l]))[dst_sl], exp_c_bf16)


def test_pd_wire_kv_read_safe_against_concurrent_donate_and_qwen38_ready_groups() -> None:
    """kv_read holds read_lock across gather + copy_to_host_async, survives concurrent donate_argnums=(0,), and releases before D2H wait."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.models.qwen38 import pd_kv_wire

    jax, jnp, devs = require_jax(2)
    sh = NamedSharding(Mesh(np.asarray(devs[:1], dtype=object), ("x",)), P())
    donate_fn = jax.jit(lambda x: x + 1, donate_argnums=(0,), out_shardings=sh)
    rs_lock = threading.RLock()
    orig_gather = pw._gather_device_blocks_async
    orig_finish = pw._finish_device_blocks_host

    for use_mha, use_fp8 in ((False, False), (True, False), (True, True)):
        if use_fp8:
            k_arr = jax.device_put(jnp.full((8, 2, 2, 128), 1.5, jnp.float8_e4m3fn), sh)
            v_arr = jax.device_put(jnp.full((8, 2, 2, 128), -0.5, jnp.float8_e4m3fn), sh)
            arrs_box = [k_arr, v_arr]
        else:
            k_np = (np.arange(8 * 2 * 2 * 128, dtype=np.uint16).reshape(8, 2, 2, 128) % 0x3F00) + 0x3F80
            v_np = k_np + 1
            k_arr = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(k_np), jnp.bfloat16), sh)
            v_arr = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(v_np), jnp.bfloat16), sh)
            arrs_box = [k_arr, v_arr] if use_mha else [k_arr]

        desc = pw.TagWireDesc(
            "qsa_kv" if use_mha else "idx", lambda: 8, lambda: (0,),
            (lambda _l: tuple(arrs_box)), (lambda _l, _a: None),
            mha_pair_wire=use_mha, read_lock=lambda: rs_lock,
        )
        adp = pw.PdKvWireAdapter((desc,), aliases={"full": "qsa_kv"} if use_mha else {}, default_tag=("qsa_kv" if use_mha else "idx"))
        expected = adp.kv_read([1, 3], [0], tag=("full" if use_mha else "idx"))

        gather_locks: List[bool] = []
        finish_locks: List[bool] = []
        entered_finish, release_finish = threading.Event(), threading.Event()
        async_calls: List[int] = []

        def _gather_probe(arrs, idx_np, **kw):
            got_other = [False]
            def _probe():
                acq = rs_lock.acquire(blocking=False)
                if acq:
                    rs_lock.release()
                got_other[0] = not acq
            th = threading.Thread(target=_probe)
            th.start()
            th.join(timeout=3.0)
            gather_locks.append(got_other[0])
            res = orig_gather(arrs, idx_np, **kw)
            for fut in res[3]:
                orig_c2h = fut.copy_to_host_async
                def _c2h_spy(_fn=orig_c2h):
                    async_calls.append(1)
                    return _fn()
                with patch.object(fut, "copy_to_host_async", _c2h_spy):
                    fut.copy_to_host_async()
            return res

        def _finish_probe(*a, **kw):
            acq = rs_lock.acquire(blocking=False)
            if acq:
                rs_lock.release()
            finish_locks.append(acq)
            entered_finish.set()
            assert release_finish.wait(timeout=5.0)
            return orig_finish(*a, **kw)

        out_box: List[bytes] = []
        err_box: List[BaseException] = []
        with patch.object(pw, "_gather_device_blocks_async", _gather_probe), patch.object(pw, "_finish_device_blocks_host", _finish_probe):
            def _reader():
                try:
                    out_box.append(adp.kv_read([1, 3], [0], tag=("full" if use_mha else "idx")))
                except BaseException as exc:  # noqa: BLE001
                    err_box.append(exc)

            rt = threading.Thread(target=_reader)
            rt.start()
            assert entered_finish.wait(timeout=5.0)
            with rs_lock:
                old_buf = arrs_box[0]
                arrs_box[0] = donate_fn(old_buf)
                assert old_buf.is_deleted()
            release_finish.set()
            rt.join(timeout=5.0)
        assert not err_box, f"kv_read failed across concurrent donate: {err_box}"
        assert gather_locks == [True] and finish_locks == [True]
        assert len(async_calls) >= len(arrs_box)
        assert out_box == [expected]

    live_gdn = jax.device_put(jnp.ones((2, 2), jnp.float32), sh)
    live_conv = jax.device_put(jnp.ones((2, 2), jnp.float32), sh)
    live_ple = jax.device_put(jnp.ones((2, 2), jnp.float32), sh)
    stale_gdn = donate_fn(jax.device_put(jnp.ones((2, 2), jnp.float32), sh))
    fake_store = SimpleNamespace(gdn_recurrent={0: live_gdn}, gdn_conv={0: live_conv}, ple_conv={1: live_ple})
    fake_runner = SimpleNamespace(
        qwen38_config=SimpleNamespace(gdn_layers=(0,), ple_layers=(1,), full_attn_layers=()),
        _store=fake_store, pools=SimpleNamespace(), _rs_pool_lock=rs_lock, _pd_kv_wire_adapter=lambda: None,
    )
    lin_grps = pd_kv_wire.kv_wire_layers(fake_runner, "linear")
    ple_grps = pd_kv_wire.kv_wire_layers(fake_runner, "ple_conv_state")
    assert type(lin_grps[0]) is pd_kv_wire._SafeLayerReadyGroup and lin_grps[0]._lock is rs_lock
    assert type(ple_grps[1]) is pd_kv_wire._SafeLayerReadyGroup and ple_grps[1]._lock is rs_lock
    del stale_gdn
    old_gdn = fake_store.gdn_recurrent[0]
    fake_store.gdn_recurrent[0] = donate_fn(old_gdn)
    assert old_gdn.is_deleted()
    lin_grps[0].arrays = [old_gdn, live_conv]
    lin_grps[0].block_until_ready()


def test_qwen38_mtp_enter_resets_kv_len_and_mtp_commit_timeout() -> None:
    """Qwen38MtpFace._enter resets st.kv_len when dkl_i < st.kv_len and WorkerClient.mtp_commit forwards timeout."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    from rtp_llm.tpu import protocol
    from rtp_llm.tpu.worker.models.qwen38 import mtp_exec

    face = object.__new__(mtp_exec.Qwen38MtpFace)
    face._pool_lock = threading.RLock()
    face.num_pages = 8
    face.page_tokens = 128
    face._pools = [None, None, None, SimpleNamespace(shape=(8, 16, 4))]
    face._pending_idx_state_tails = None
    face._seqs = {0: mtp_exec.DraftDevSeq(64, np.ones((2, 4), np.float32))}
    face._page_cov = {0: 64, 1: 32, 3: 16}
    face._imported_pages = {0, 1}
    face._tables = {0: [0, 1]}
    face._jit_owned = set()
    face._cow_pages, face._cow_targets, face._req_tls = {}, set(), threading.local()

    seqs_part = face._enter([[0, 1]], [16])
    assert seqs_part[0].kv_len == 16 and face._page_cov[0] == 64

    seqs_zero = face._enter([[0]], [0])
    assert seqs_zero[0].kv_len == 0
    assert 0 not in face._page_cov and 1 not in face._page_cov and face._page_cov[3] == 16
    assert seqs_zero[0].idx_state.shape == (0, 4)

    assert protocol.METHOD_TIMEOUT_S[protocol.METHOD_MTP_COMMIT] == 300.0
    cli = protocol.WorkerClient("127.0.0.1", 1)
    sent: List[Tuple[str, Dict[str, object], Optional[float]]] = []
    with patch.object(cli, "send_request", side_effect=lambda m, p=None, timeout=None: sent.append((m, dict(p or {}), timeout)) or {"ok": True}):
        cli.mtp_commit({"k": 1}, timeout=42.5, omit_outputs=True)
    assert sent == [(protocol.METHOD_MTP_COMMIT, {"inputs": {"k": 1}, "omit_outputs": True}, 42.5)]
