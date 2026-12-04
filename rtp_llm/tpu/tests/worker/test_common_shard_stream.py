# -*- coding: utf-8 -*-
"""CPU + CPU-JAX unit tests for ``worker.weights.{remote_cache,safetensors_io,pp_stage_slice,spec_bind}``."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict
import urllib.error
from unittest.mock import patch

import numpy as np
import pytest

from _test_helpers import HttpFixture, encode_st, require_jax
from rtp_llm.tpu.worker.weights import pp_stage_slice as pps, remote_cache as rc, safetensors_io as ckpt, spec_bind as sb


def _write_remote_stage(stage_dir: Path, shard: str, base_url: str, weight_map: Dict[str, str] | None = None) -> Path:
    eng = stage_dir / "eng"
    eng.mkdir(parents=True, exist_ok=True)
    if weight_map is not None:
        (eng / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (stage_dir / "manifest.json").write_text(
        json.dumps({"worker_layout_url": f"{base_url}/layout.json", "files": {shard: f"{base_url}/shard0.safetensors"}})
    )
    return eng


def test_stage_resolution_local_manifest_and_dequant(tmp_path: Path):
    st0 = pps.resolve_stage_config({"layer_range": [0, 30], "is_first_stage": True, "is_last_stage": False}, 60)
    assert st0.loaded_layers() == list(range(30)) and st0.includes_tensor("model.embed_tokens.weight")
    assert not st0.includes_tensor("lm_head.weight")
    st1 = pps.resolve_stage_config({"layer_range": [30, 60], "is_first_stage": False, "is_last_stage": True}, 60)
    assert st1.includes_tensor("model.embed_tokens.weight", keep_embed_for_tied=True) and st1.includes_tensor("mtp.layers.0.weight")
    with pytest.raises(ValueError, match="out of bounds"):
        pps.resolve_stage_config({"layer_range": [30, 61]}, 60)

    w0 = np.arange(8, dtype=np.uint16).reshape(2, 4)
    w1 = np.arange(16, dtype=np.uint8).reshape(4, 4)
    s0 = np.ones((1, 1), dtype=np.float32)
    b0, base0, t0 = encode_st({"model.embed_tokens.weight": ("BF16", w0), "model.layers.0.w": ("F8_E4M3", w1)})
    b1, base1, t1 = encode_st({"model.layers.1.s": ("F32", s0), "lm_head.weight": ("BF16", w0)})
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    (local_dir / "model-00001-of-00002.safetensors").write_bytes(b0)
    (local_dir / "model-00002-of-00002.safetensors").write_bytes(b1)
    (local_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "model.layers.0.w": "model-00001-of-00002.safetensors",
                    "model.layers.1.s": "model-00002-of-00002.safetensors",
                    "lm_head.weight": "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    np.testing.assert_array_equal(rc.TensorSource.from_config({"model_path": str(local_dir)}).read_tensor("model.layers.0.w"), w1)

    layout = {
        "model_id": "test",
        "files": [
            {"filename": "s0.safetensors", "size_bytes": len(b0), "data_base": base0, "tensors": t0},
            {"filename": "s1.safetensors", "size_bytes": len(b1), "data_base": base1, "tensors": t1},
        ],
    }
    fx = HttpFixture({"/s0.safetensors": b0, "/s1.safetensors": b1, "/layout.json": json.dumps(layout).encode()})
    try:
        mp = tmp_path / "manifest.json"
        mp.write_text(
            json.dumps(
                {
                    "worker_layout_url": f"{fx.base}/layout.json",
                    "shard_urls": {"s0.safetensors": f"{fx.base}/s0.safetensors", "s1.safetensors": f"{fx.base}/s1.safetensors"},
                }
            )
        )
        src = rc.TensorSource.from_config(
            {"shard_manifest_path": str(mp), "shard_cache_dir": str(tmp_path / "lru"), "shard_cache_bytes": len(b0) + 10}
        )
        assert set(
            src.select_names(pps.resolve_stage_config({"layer_range": [1, 2], "is_first_stage": False, "is_last_stage": True}, 2))
        ) == {"model.layers.1.s", "lm_head.weight"}
        prefetched = list(rc.iter_layer_buffers(src, [(1, ["model.layers.1.s"]), (0, ["model.layers.0.w"])], lookahead=1))
        assert [lid for lid, _ in prefetched] == [1, 0] and np.array_equal(prefetched[1][1]["model.layers.0.w"], w1)
        assert src._lru.total_bytes <= len(b0) + 10
    finally:
        fx.close()

    jax, jnp, devs = require_jax(1)
    rng = np.random.default_rng(7)
    w_fp8 = jnp.asarray(rng.uniform(-2.0, 2.0, size=(130, 260)).astype(np.float32), jnp.float8_e4m3fn)
    scales = rng.uniform(0.1, 0.5, size=(2, 3)).astype(np.float32)
    out = sb.blockwise_dequant_fp8_to_bf16_jax(
        np.asarray(jax.lax.bitcast_convert_type(w_fp8, jnp.uint8)), scales, (128, 128), devs[0], out_dtype="float32"
    )
    want = np.asarray(w_fp8.astype(jnp.float32) * np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:130, :260])
    np.testing.assert_allclose(np.asarray(out), want, atol=1e-6, rtol=1e-6)


def test_remote_scan_allow_lru_false_coalescing_and_http200_guard(tmp_path: Path):
    w_emb = np.arange(8, dtype=np.uint16).reshape(2, 4)
    w_q = np.arange(16, dtype=np.uint8).reshape(4, 4)
    gap = b"\x5a" * (70 * 1024)
    w_v = np.array([1.5, -2.25, 3.0, 0.5], dtype=np.float32)
    blob, base, tmeta = encode_st(
        {
            "model.embed_tokens.weight": ("BF16", w_emb),
            "model.layers.0.gap.weight": ("U8", [len(gap)], gap),
            "model.layers.0.q_proj.weight": ("F8_E4M3", w_q),
            "model.layers.0.v_proj.weight": ("F32", [1, 4], w_v.tobytes()),
        }
    )
    shard = "model-00001-of-00001.safetensors"
    fx = HttpFixture(
        {
            "/shard0.safetensors": blob,
            "/layout.json": json.dumps(
                {"files": [{"filename": shard, "size_bytes": len(blob), "data_base": base, "tensors": tmeta}]}
            ).encode(),
        }
    )
    try:
        with patch.object(rc, "_CACHE_CFG", dict(rc._CACHE_CFG)):
            rc.configure_shard_cache(cache_dir=tmp_path / "shard_lru", min_free_bytes=0)
            min_dir = _write_remote_stage(tmp_path / "stage", shard, fx.base, {k: shard for k in tmeta})
            entries, shards, h_bytes, f_bytes = rc.scan_from_manifest(str(min_dir))
            assert rc.has_remote_manifest(str(min_dir)) and set(entries) == set(tmeta)
            assert shards == (shard,) and (h_bytes, f_bytes) == (base, len(blob))
            assert set(ckpt.scan_indexed(str(min_dir)).refs) == set(ckpt.scan_indexless(str(min_dir)).refs) == set(tmeta)
            e_emb = entries["model.embed_tokens.weight"]
            e_q = entries["model.layers.0.q_proj.weight"]
            e_v = entries["model.layers.0.v_proj.weight"]

            s0 = len(fx.requests)
            assert rc.read_remote_span(str(min_dir), shard, e_v.data_base + e_v.data_begin, e_v.data_end - e_v.data_begin, allow_lru=True) == w_v.tobytes()
            assert rc.read_remote_span(str(min_dir), shard, e_emb.data_base + e_emb.data_begin, e_emb.data_end - e_emb.data_begin, allow_lru=True) == w_emb.tobytes()
            assert [r for r in fx.requests[s0:] if r[0] == "/shard0.safetensors"] == [("/shard0.safetensors", "")]

            s1 = len(fx.requests)
            assert rc.read_remote_span(str(min_dir), shard, e_q.data_base + e_q.data_begin, e_q.data_end - e_q.data_begin, allow_lru=False) == w_q.tobytes()
            assert len([r for r in fx.requests[s1:] if r[0] == "/shard0.safetensors" and r[1].startswith("bytes=")]) == 1
            s2 = len(fx.requests)
            chunks = rc.read_remote_ranges(
                str(min_dir),
                shard,
                [
                    (e_v.data_base + e_v.data_begin, e_v.data_end - e_v.data_begin),
                    (e_emb.data_base + e_emb.data_begin, e_emb.data_end - e_emb.data_begin),
                    (base, 0),
                    (e_q.data_base + e_q.data_begin, e_q.data_end - e_q.data_begin),
                ],
                allow_lru=False,
            )
            assert chunks == [w_v.tobytes(), w_emb.tobytes(), b"", w_q.tobytes()]
            assert len([r for r in fx.requests[s2:] if r[0] == "/shard0.safetensors"]) == 2
            with patch.object(rc, "_COALESCE_MAX", 1024):
                assert rc.read_remote_batch(str(min_dir), {shard: [(0, 2500), (10, 32)]}, allow_lru=False) == {
                    shard: [blob[:2500], blob[10:42]]
                }
    finally:
        fx.close()

    read_calls = {"n": 0}

    class _Resp200:
        status, reason, version, headers = 200, "OK", 11, {"Content-Length": "6442450944"}

        def read(self, _n=-1):
            read_calls["n"] += 1
            raise AssertionError("body must NOT be read")

        def getheader(self, _k, default=None):
            return default

        def close(self):
            pass

    class _Conn200:
        sock = None

        def __init__(self, *a, **kw):
            del a, kw

        def request(self, *a, **kw):
            del a, kw

        def getresponse(self):
            return _Resp200()

        def close(self):
            pass

    with patch.object(rc.http.client, "HTTPConnection", _Conn200):
        rc._TLS.conns = {}
        with pytest.raises(urllib.error.HTTPError) as exc:
            rc._ka_stream("http://127.0.0.1:19999/shard.safetensors?Signature=DUMMY_SIG_999", (0, 15))
        assert exc.value.code == 200 and "DUMMY_SIG_999" not in str(exc.value.filename) and read_calls["n"] == 0


def test_weight_io_flattened_io_pool_chunked_zero_copy(tmp_path: Path):
    import threading
    import time
    from rtp_llm.tpu.worker.weights import ple_device

    assert rc._DEFAULT_IO_WORKERS == 64 and rc._MAX_IO_WORKERS == 96 and rc._DEFAULT_LOOKAHEAD == 3
    assert ple_device._MAX_PREFETCH_WORKERS == 16

    rng = np.random.default_rng(7)
    w_big = rng.normal(0.0, 0.5, (64, 512)).astype(np.float32)  # 64 KiB in bf16
    w_big_u16 = (w_big.view(np.uint32) >> 16).astype(np.uint16)
    w_s0 = rng.normal(0.0, 0.5, (16, 32)).astype(np.float32)
    w_s0_u16 = (w_s0.view(np.uint32) >> 16).astype(np.uint16)
    w_fp8_u8 = (np.arange(32 * 64, dtype=np.uint32) % 120).astype(np.uint8).reshape(32, 64)

    b0, base0, tmeta0 = encode_st({"w_big": ("BF16", w_big_u16), "w_s0": ("BF16", w_s0_u16)})
    b1, base1, tmeta1 = encode_st({"w_fp8": ("F8_E4M3", w_fp8_u8)})
    fx = HttpFixture({
        "/s0.safetensors": b0, "/s1.safetensors": b1,
        "/layout.json": json.dumps({"files": [
            {"filename": "s0.safetensors", "size_bytes": len(b0), "data_base": base0, "tensors": tmeta0},
            {"filename": "s1.safetensors", "size_bytes": len(b1), "data_base": base1, "tensors": tmeta1},
        ]}).encode(),
    })
    try:
        stage_dir = tmp_path / "stage_multi"
        eng = stage_dir / "eng"
        eng.mkdir(parents=True, exist_ok=True)
        (eng / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w_big": "s0.safetensors", "w_s0": "s0.safetensors", "w_fp8": "s1.safetensors"}}))
        (stage_dir / "manifest.json").write_text(json.dumps({"worker_layout_url": f"{fx.base}/layout.json", "files": {"s0.safetensors": f"{fx.base}/s0.safetensors", "s1.safetensors": f"{fx.base}/s1.safetensors"}}))
        refs = ckpt.scan_indexed(str(eng)).refs
        r_big, r_s0, r_fp8 = refs["w_big"], refs["w_s0"], refs["w_fp8"]
        spans = {"s0.safetensors": [(r_big.abs_start, r_big.num_bytes), (r_s0.abs_start, r_s0.num_bytes)], "s1.safetensors": [(r_fp8.abs_start, r_fp8.num_bytes)]}

        orig_get = rc._http_get
        lock, active, peak = threading.Lock(), [0], [0]

        def _tracked_get(*args, **kwargs):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            try:
                time.sleep(0.03)
                return orig_get(*args, **kwargs)
            finally:
                with lock:
                    active[0] -= 1

        with patch.object(rc, "_http_get", _tracked_get), patch.object(rc, "_PARALLEL_SHARD_MIN", 4096), patch.object(rc, "_SPLIT_THRESH", 8192), patch.object(rc, "_COALESCE_MAX", 8192):
            raw_default = rc.read_remote_batch(str(eng), spans, allow_lru=False)
            assert peak[0] >= 2
            assert type(raw_default["s0.safetensors"][0]) is bytes and type(raw_default["s0.safetensors"][1]) is bytes
            assert type(raw_default["s1.safetensors"][0]) is bytes

            raw_zcopy = rc.read_remote_batch(str(eng), spans, allow_lru=False, copy_bytes=False)
            assert type(raw_zcopy["s0.safetensors"][0]) is bytearray
            assert type(raw_zcopy["s0.safetensors"][1]) is memoryview
            assert bytes(raw_zcopy["s0.safetensors"][0]) == raw_default["s0.safetensors"][0]
            assert bytes(raw_zcopy["s0.safetensors"][1]) == raw_default["s0.safetensors"][1]
            assert bytes(raw_zcopy["s1.safetensors"][0]) == raw_default["s1.safetensors"][0]

            dec_default = ckpt.read_tensors_batch(str(eng), [r_big, r_s0, r_fp8], bf16_as_u16=True, allow_lru=False)
            dec_copy = ckpt.read_tensors_batch(str(eng), [r_big, r_s0, r_fp8], bf16_as_u16=True, allow_lru=False, copy_bytes=True)
            assert np.array_equal(dec_default["w_big"], w_big_u16) and np.array_equal(dec_default["w_big"], dec_copy["w_big"])
            assert np.array_equal(dec_default["w_s0"], w_s0_u16) and np.array_equal(dec_default["w_s0"], dec_copy["w_s0"])
            assert np.array_equal(dec_default["w_fp8"], w_fp8_u8) and np.array_equal(dec_default["w_fp8"], dec_copy["w_fp8"])
    finally:
        fx.close()


def test_remote_batch_big_tensor_error_waits_for_inflight_slices_no_buffer_error(tmp_path: Path) -> None:
    import threading
    import time

    entered_chunk1 = threading.Event()
    finish_chunk1 = threading.Event()
    raw_blob = bytes(range(256)) * 64  # 16 KiB
    b0, base0, tmeta0 = encode_st({"w_big": ("U8", [len(raw_blob)], raw_blob)})
    stage_dir = tmp_path / "stage_err"
    eng = stage_dir / "eng"
    eng.mkdir(parents=True, exist_ok=True)
    (eng / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w_big": "s0.safetensors"}}))
    layout = {"files": [{"filename": "s0.safetensors", "size_bytes": len(b0), "data_base": base0, "tensors": tmeta0}]}
    (eng / "worker_layout.json").write_text(json.dumps(layout))
    (stage_dir / "manifest.json").write_text(json.dumps({"worker_layout_path": str(eng / "worker_layout.json"), "files": {"s0.safetensors": "http://127.0.0.1:1/s0.safetensors"}}))

    refs = ckpt.scan_indexed(str(eng)).refs
    r_big = refs["w_big"]

    def _failing_get(url, br, copy_b=True, out_mv=None):
        del url, copy_b
        assert out_mv is not None
        if br[0] == r_big.abs_start:
            assert entered_chunk1.wait(timeout=3.0)
            raise OSError("primary HTTP range error")
        held = out_mv[:8]
        entered_chunk1.set()
        time.sleep(0.05)
        held[:] = b"\x01" * 8
        held.release()
        finish_chunk1.set()
        return out_mv

    with patch.object(rc, "_http_get", _failing_get), patch.object(rc, "_COALESCE_MAX", 4096), patch.object(rc, "_PARALLEL_SHARD_MIN", 1024), patch.object(rc, "_SPLIT_THRESH", 4096):
        with pytest.raises(OSError, match="primary HTTP range error"):
            rc.read_remote_batch(str(eng), {"s0.safetensors": [(r_big.abs_start, r_big.num_bytes)]}, allow_lru=False)
    assert finish_chunk1.is_set()


def test_local_coalesced_pread_fd_lru_and_iter_tensors_parity(tmp_path: Path, monkeypatch) -> None:
    import os as _os

    ckpt.clear_fd_cache()
    rng = np.random.default_rng(19)
    t_a = rng.integers(0, 65535, size=(16, 32), dtype=np.uint16)
    gap_small = np.full((1024,), 0x3A, dtype=np.uint8)
    t_b = rng.standard_normal((8, 16)).astype(np.float32)
    gap_large = np.full((80 * 1024,), 0x7E, dtype=np.uint8)
    t_c = (rng.integers(0, 120, size=(32, 64), dtype=np.uint32)).astype(np.uint8)
    t_big = rng.integers(0, 250, size=(20 * 1024,), dtype=np.uint8)

    b0, _, _ = encode_st({
        "a": ("BF16", t_a),
        "gap_s": ("U8", gap_small),
        "b": ("F32", t_b),
        "gap_l": ("U8", gap_large),
        "c": ("F8_E4M3", t_c),
    })
    b1, _, _ = encode_st({"big": ("U8", t_big)})
    b2, _, _ = encode_st({"s2_x": ("U8", np.arange(32, dtype=np.uint8))})
    b3, _, _ = encode_st({"s3_y": ("U8", np.arange(48, dtype=np.uint8))})

    mdir = tmp_path / "local_pread"
    mdir.mkdir()
    names = [
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    ]
    for sh, blob in zip(names, (b0, b1, b2, b3)):
        (mdir / sh).write_bytes(blob)
    wmap = {
        "a": names[0], "gap_s": names[0], "b": names[0], "gap_l": names[0], "c": names[0],
        "big": names[1], "s2_x": names[2], "s3_y": names[3],
    }
    (mdir / ckpt.INDEX_FILE).write_text(json.dumps({"weight_map": wmap}))

    scan = ckpt.scan_indexed(str(mdir))
    refs = scan.refs
    pread_calls = []
    orig_pread = _os.pread

    def _spy_pread(fd: int, n: int, off: int) -> bytes:
        pread_calls.append((fd, n, off))
        return orig_pread(fd, n, off)

    open_calls = []
    orig_open = _os.open

    def _spy_open(p, flags, *a, **kw):
        open_calls.append(str(p))
        return orig_open(p, flags, *a, **kw)

    with (
        patch.object(ckpt.os, "pread", side_effect=_spy_pread),
        patch.object(ckpt.os, "open", side_effect=_spy_open),
        patch.object(ckpt, "_LOCAL_COALESCE_MAX", 8192),
        patch.object(ckpt, "_LOCAL_SPLIT_THRESH", 4096),
        patch.object(ckpt, "_LOCAL_PARALLEL_SHARD_MIN", 1024),
        patch.object(ckpt, "_FD_CACHE_DEFAULT_MAX", 2),
        patch.object(ckpt, "_max_fd_cache_entries", return_value=2),
    ):
        pick = [refs["c"], refs["a"], refs["b"], refs["big"], refs["s2_x"], refs["s3_y"]]
        raw_spans = ckpt.read_local_spans_batch(
            {n: str(mdir / n) for n in names},
            {
                names[0]: [(refs["c"].abs_start, refs["c"].num_bytes), (refs["a"].abs_start, refs["a"].num_bytes), (refs["b"].abs_start, refs["b"].num_bytes)],
                names[1]: [(refs["big"].abs_start, refs["big"].num_bytes)],
            },
            max_coalesce=8192,
            copy_bytes=False,
        )
        # a + b coalesce into 1 span (gap 1024 <= 64 KiB), c splits (gap 80 KiB > 64 KiB) -> 2 preads for shard0
        assert type(raw_spans[names[0]][1]) is memoryview
        assert type(raw_spans[names[1]][0]) is bytearray
        assert bytes(raw_spans[names[1]][0]) == t_big.tobytes()

        got_batch = ckpt.read_tensors_batch(str(mdir), pick, bf16_as_u16=True, copy_bytes=False)
        for r in pick:
            np.testing.assert_array_equal(got_batch[r.name], ckpt.read_tensor(str(mdir), r, bf16_as_u16=True))
        assert len(ckpt._FD_CACHE) <= 2

        # Re-read shard0/shard1 when still in FD cache: zero extra os.open if cached, and exact parity via TensorSource.iter_tensors
        src = rc.TensorSource.from_local_dir(str(mdir))
        open_before = len(open_calls)
        batch_spy = []
        orig_rtb = ckpt.read_tensors_batch

        def _spy_rtb(*a, **kw):
            batch_spy.append(len(a[1]))
            return orig_rtb(*a, **kw)

        with patch.object(ckpt, "read_tensors_batch", side_effect=_spy_rtb):
            streamed = dict(src.iter_tensors(["c", "a", "big", "b"]))
        assert batch_spy == [4]
        assert list(streamed.keys()) == ["c", "a", "big", "b"]
        np.testing.assert_array_equal(streamed["a"], t_a)
        np.testing.assert_array_equal(streamed["b"], t_b)
        np.testing.assert_array_equal(streamed["c"], t_c)
        np.testing.assert_array_equal(streamed["big"], t_big)
        assert len(pread_calls) >= 4 and len(open_calls) >= open_before

        # Lookahead depth=2 for 1.5 GiB < est <= 8 GiB when MemAvailable >= max(32 GiB, 3 * est)
        est_3g = 3 * 1024**3
        fake_src = type(
            "_FakeSrc",
            (),
            {
                "__contains__": staticmethod(lambda k: k == "w"),
                "tensor_spec": staticmethod(lambda _k: rc.TensorMeta("w", "U8", (1,), est_3g)),
                "iter_tensors": staticmethod(lambda keys, **_kw: [(k, k) for k in keys]),
            },
        )()
        pool_workers = []
        orig_tpe = rc.concurrent.futures.ThreadPoolExecutor

        def _spy_tpe(*a, **kw):
            pool_workers.append(kw.get("max_workers"))
            return orig_tpe(*a, **kw)

        with patch.object(rc.concurrent.futures, "ThreadPoolExecutor", side_effect=_spy_tpe):
            with patch.object(rc, "_proc_mem_available_bytes", return_value=48 * 1024**3):
                out_hi = list(rc.iter_layer_buffers(fake_src, [(0, ["w"]), (1, ["w"]), (2, ["w"])], lookahead=3))
                assert len(out_hi) == 3
            with patch.object(rc, "_proc_mem_available_bytes", return_value=8 * 1024**3):
                out_lo = list(rc.iter_layer_buffers(fake_src, [(0, ["w"]), (1, ["w"])], lookahead=3))
                assert len(out_lo) == 2
        assert pool_workers == [2, 1]
    ckpt.clear_fd_cache()


def test_bounded_shard_lru_256g_headroom_writable_shm_and_peer_relay(tmp_path: Path, monkeypatch) -> None:
    assert rc.DEFAULT_LRU_MAX_BYTES == 256 * 1024**3
    assert rc.DEFAULT_MAX_CACHE_BYTES == 256 * 1024**3
    assert rc.MIN_FREE_HEADROOM_BYTES == 200 * 1024**3

    prev_cfg = rc.configure_shard_cache(cache_dir=None, shared=False, max_bytes=None, min_free_bytes=None, peer_base_urls=None)
    monkeypatch.delenv("RTP_TPU_ALLOW_SHM_SHARD_CACHE", raising=False)
    monkeypatch.delenv("RTP_TPU_SHARD_CACHE_MIN_FREE_BYTES", raising=False)
    monkeypatch.delenv("RTP_TPU_PEER_SHARD_BASE_URLS", raising=False)
    try:
        # 1. Strict /dev/shm guard + explicit opt-in with MemAvailable check
        assert rc.resolve_shard_cache_dir("/dev/shm/ut_cache") == Path(rc.DEFAULT_SHARD_CACHE_DIR)
        monkeypatch.setenv("RTP_TPU_ALLOW_SHM_SHARD_CACHE", "1")
        with patch.object(rc, "_proc_mem_available_bytes", return_value=8 * 1024**3):
            assert rc.resolve_shard_cache_dir("/dev/shm/ut_cache") == Path(rc.DEFAULT_SHARD_CACHE_DIR)
        with patch.object(rc, "_proc_mem_available_bytes", return_value=64 * 1024**3):
            assert rc.resolve_shard_cache_dir("/dev/shm/ut_cache") == Path("/dev/shm/ut_cache")
        monkeypatch.delenv("RTP_TPU_ALLOW_SHM_SHARD_CACHE", raising=False)

        # 2. Writable-dir guard
        ro_dir = tmp_path / "ro_cache"
        ro_dir.mkdir()
        with patch.object(rc.os, "access", return_value=False):
            ro_lru = rc.BoundedShardLRU(ro_dir, max_bytes=1024 * 1024, min_free_bytes=0)
            assert ro_lru.writable is False
            with ro_lru.lease_file("s0.safetensors", 8, "http://127.0.0.1:1/s0.safetensors", allow_skip=True) as got:
                assert got is None
            with pytest.raises(PermissionError):
                with ro_lru.lease_file("s0.safetensors", 8, "http://127.0.0.1:1/s0.safetensors", allow_skip=False):
                    pass

        # 3. Strict max(200 GiB, 20% total) floor & cross-model rotation + UT env override
        nvme_dir = tmp_path / "nvme_lru"
        nvme_dir.mkdir()
        fake_du = type("_DU", (), {"total": 1000 * 1024**3, "used": 790 * 1024**3, "free": 210 * 1024**3})()
        with patch.object(rc.shutil, "disk_usage", return_value=fake_du):
            assert rc.resolve_min_free_headroom(nvme_dir) == 200 * 1024**3
        fake_du_2t = type("_DU2", (), {"total": 2000 * 1024**3, "used": 1600 * 1024**3, "free": 400 * 1024**3})()
        with patch.object(rc.shutil, "disk_usage", return_value=fake_du_2t):
            assert rc.resolve_min_free_headroom(nvme_dir) == 400 * 1024**3
            lru_strict = rc.BoundedShardLRU(nvme_dir, max_bytes=256 * 1024**3)
            # Only 400 GiB free and floor is 400 GiB -> cannot cache 1024B without breaching floor
            with lru_strict.lease_file("s.safetensors", 1024, "http://127.0.0.1:1/s", download_fn=lambda u, d, s: d.write_bytes(b"x" * s), allow_skip=True) as got_s:
                assert got_s is None

        # Cross-model rotation (qwen38 -> glm53 -> dsv41) under min_free_bytes override
        lru_qwen = rc.BoundedShardLRU(nvme_dir, max_bytes=2500, namespace="qwen38", min_free_bytes=0)
        lru_qwen.ensure_file("a.safetensors", 1000, "local", download_fn=lambda _u, d, s: d.write_bytes(b"a" * s))
        lru_qwen.ensure_file("b.safetensors", 1000, "local", download_fn=lambda _u, d, s: d.write_bytes(b"b" * s))
        lru_glm = rc.BoundedShardLRU(nvme_dir, max_bytes=2500, namespace="glm53", min_free_bytes=0)
        lru_glm.ensure_file("c.safetensors", 1000, "local", download_fn=lambda _u, d, s: d.write_bytes(b"c" * s))
        assert not lru_qwen.entry_path("a.safetensors").exists()
        assert lru_glm.total_bytes <= 2500

        # 4. 200 GbE peer-relay + local shard-LRU HTTP server hit & instant fallback on 404/dead peer
        peer_root = tmp_path / "peer_cache"
        (peer_root / "ns_test").mkdir(parents=True)
        w0 = np.arange(16, dtype=np.uint16).reshape(4, 4)
        b0, base0, tmeta0 = encode_st({"w0": ("BF16", w0)})
        b1, base1, tmeta1 = encode_st({"w1": ("BF16", w0 + 1)})
        (peer_root / "ns_test" / "s0.safetensors").write_bytes(b0)  # s1 intentionally absent on peer (404 miss)
        srv, _, peer_url = rc.start_shard_lru_server(peer_root, host="127.0.0.1", port=0)
        fx = HttpFixture({"/s0.safetensors": b0, "/s1.safetensors": b1})
        try:
            src = rc.TensorSource.from_layout_dict(
                {
                    "model_id": "peer_m",
                    "files": [
                        {"filename": "s0.safetensors", "size_bytes": len(b0), "data_base": base0, "tensors": tmeta0},
                        {"filename": "s1.safetensors", "size_bytes": len(b1), "data_base": base1, "tensors": tmeta1},
                    ],
                },
                shard_urls={"s0.safetensors": f"{fx.base}/s0.safetensors", "s1.safetensors": f"{fx.base}/s1.safetensors"},
                cache_dir=str(tmp_path / "cli_lru"),
                peer_base_urls=[peer_url, "http://127.0.0.1:1"],
            )
            # Adjust peer shard into computed namespace so peer serves s0 directly
            (peer_root / src.namespace).mkdir(parents=True, exist_ok=True)
            (peer_root / src.namespace / "s0.safetensors").write_bytes(b0)
            req_before = len(fx.requests)
            got = dict(src.iter_tensors(["w0", "w1"]))
            np.testing.assert_array_equal(got["w0"], w0)
            np.testing.assert_array_equal(got["w1"], w0 + 1)
            oss_paths = [p for p, _ in fx.requests[req_before:]]
            assert "/s0.safetensors" not in oss_paths and "/s1.safetensors" in oss_paths
        finally:
            fx.close()
            srv.shutdown()
            srv.server_close()
    finally:
        rc.configure_shard_cache(**prev_cfg)


def test_spmd_runner_bucketed_future_map_zero_recompile(monkeypatch) -> None:
    from rtp_llm.tpu.worker.modules.base import sampling
    from rtp_llm.tpu.worker.runtime import async_spec_pipeline as asp, spmd_runner

    jax, jnp, devs = require_jax(8)
    sampling.reset_sampling_compile_cache()
    spmd_runner._PAD_1D_JIT_CACHE.clear()
    asp._make_update_future_map_jit.cache_clear()
    asp._make_resolve_future_ids_jit.cache_clear()

    rng = np.random.default_rng(31)
    vocab, hidden = 32, 8
    lm_np = rng.standard_normal((vocab, hidden)).astype(np.float32)
    lm_dev = jax.device_put(jnp.asarray(lm_np), devs[0])
    cfg = {"decode_buckets": [4, 8], "async_token_subst": True}
    runner = spmd_runner.TpuSpmdRunner(cfg)
    runner.decode_buckets = (4, 8)
    runner._init_async_runner(cfg, capacity=16, row_width=1)

    # Pre-warm buckets (4, 8) -> future_token_ids_map remains clean all-zero due to -1 sentinel
    warmed = runner.prewarm_sampling_and_future_map(
        (4, 8), lm_head=lm_dev, sharding_or_device=devs[0], chunk_rows=16
    )
    assert warmed == (4, 8)
    np.testing.assert_array_equal(np.asarray(runner.ensure_future_token_map(devs[0])), np.zeros((17,), dtype=np.int32))

    upd_jit = asp._make_update_future_map_jit(False)
    res_jit = asp._make_resolve_future_ids_jit()
    assert upd_jit._cache_size() == 2 and res_jit._cache_size() == 2
    sam_caches_before = {k: fn._cache_size() for k, fn in sampling._COMPILED_CACHE.items()}
    aux_before = len(sampling._AUX_JIT_CACHE)
    pad_before = len(spmd_runner._PAD_1D_JIT_CACHE)

    # Run n_seq = 1, 2, 3, 4 on bucketed (4, H) hidden buffer -> ZERO extra compiles!
    for n_seq in (1, 2, 3, 4):
        h_np = rng.standard_normal((4, hidden)).astype(np.float32)
        h_dev = jax.device_put(jnp.asarray(h_np), devs[0])
        slots = [10 - i for i in range(n_seq)]
        fmap = runner.update_future_map_greedy(
            h_dev, lm_dev, {"slot_indices": slots}, n_seq,
            sharding_or_device=devs[0], chunk_rows=16, align_hidden=False,
        )
        assert upd_jit._cache_size() == 2 and res_jit._cache_size() == 2
        assert {k: fn._cache_size() for k, fn in sampling._COMPILED_CACHE.items()} == sam_caches_before
        assert len(sampling._AUX_JIT_CACHE) == aux_before and len(spmd_runner._PAD_1D_JIT_CACHE) == pad_before
        want = np.argmax(h_np[:n_seq] @ lm_np.T, axis=-1).astype(np.int32)
        ph = jnp.asarray([runner.token_substitutor.layout.placeholder(s) for s in slots] + [0] * (4 - n_seq), jnp.int32)
        resolved = runner.resolve_device_input_ids(jax.device_put(ph, devs[0]))
        np.testing.assert_array_equal(np.asarray(resolved)[:n_seq], want)
        assert upd_jit._cache_size() == 2 and res_jit._cache_size() == 2
        # Unassigned slot 12 remains untouched (0)
        assert int(np.asarray(fmap)[1 + 12]) == 0

    # Also verify host next_token_ids across n_seq = 1..4 produces 0 extra compiles
    for n_seq in (1, 2, 3, 4):
        toks = [100 + i for i in range(n_seq)]
        slots = [i for i in range(n_seq)]
        runner.update_future_map_greedy(
            None, None, {"slot_indices": slots}, n_seq,
            sharding_or_device=devs[0], next_token_ids=toks,
        )
    assert upd_jit._cache_size() == 2 and res_jit._cache_size() == 2
    assert len(spmd_runner._PAD_1D_JIT_CACHE) == pad_before


def test_shard_lru_server_path_injection_and_range_guards(tmp_path: Path) -> None:
    import http.client

    peer_root = tmp_path / "peer_root"
    ns_dir = peer_root / "ns_sec"
    ns_dir.mkdir(parents=True)
    payload = b"0123456789abcdef"
    (ns_dir / "s0.safetensors").write_bytes(payload)
    (ns_dir / ".hidden").write_bytes(b"secret")
    (ns_dir / "s0.safetensors.lock").write_bytes(b"lock")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    (ns_dir / "escape.safetensors").symlink_to(outside)

    srv, _, peer_url = rc.start_shard_lru_server(peer_root, host="127.0.0.1", port=0)
    host_port = peer_url.split("://", 1)[1]
    try:
        def _req(method: str, req_path: str, headers: Dict[str, str] | None = None) -> tuple[int, bytes, str | None]:
            conn = http.client.HTTPConnection(host_port, timeout=5.0)
            try:
                conn.request(method, req_path, headers=headers or {})
                resp = conn.getresponse()
                body = resp.read()
                return resp.status, body, resp.getheader("Content-Range")
            finally:
                conn.close()

        assert _req("GET", "/ns_sec/s0.safetensors")[:2] == (200, payload)
        assert _req("GET", "/ns_sec/s0.safetensors?token=ok", {"Range": "bytes=4-9"}) == (206, payload[4:10], "bytes 4-9/16")
        assert _req("HEAD", "/ns_sec/s0.safetensors", {"Range": "bytes=0-3"}) == (206, b"", "bytes 0-3/16")

        for bad_path in (
            "/../etc/passwd",
            "/%2e%2e/etc/passwd",
            "/ns_sec/s0.safetensors%00.bin",
            "/ns_sec/.hidden",
            "/ns_sec/s0.safetensors.lock",
            "/ns_sec\\..\\outside.bin",
            "/%5c..%5coutside.bin",
            "/ns_sec/escape.safetensors",
            "/ns_sec/s0.safetensors/",
            "/ns_sec/s0.safetensors/sub",
        ):
            status, _, _ = _req("GET", bad_path)
            assert status == 404, f"expected 404 for {bad_path!r}, got {status}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_aot_prewarm_tokamax_concurrent_import_and_server_ple_prefetch(tmp_path: Path, monkeypatch) -> None:
    """Verify eager tokamax prewarm prevents parallel _DeadlockError + peer PLE prefetch + server LRU hook."""
    import concurrent.futures
    import importlib
    import sys
    import types
    import _qwen_test_ckpt as qck
    from rtp_llm.tpu.worker import server as worker_server
    from rtp_llm.tpu.worker.models.qwen38 import weights_pools
    from rtp_llm.tpu.worker.runtime import aot_compile
    from rtp_llm.tpu.worker.weights import ple_device

    req = {
        "tokamax._src.ops.router_topk.reference",
        "tokamax._src.ops.router_topk.pallas_mosaic_tpu_kernel",
        "tokamax._src.ops.lightning_indexer",
    }
    assert req <= set(aot_compile._TPU_WHEEL_TOKAMAX_SUBMODULES)
    assert any("gmm_v2" in m for m in aot_compile._TPU_WHEEL_TOKAMAX_SUBMODULES)
    assert any("fused_moe_decode" in m for m in aot_compile._TPU_WHEEL_TOKAMAX_SUBMODULES)
    assert any("ragged_gather_reduce" in m for m in aot_compile._TPU_WHEEL_TOKAMAX_SUBMODULES)

    fake_tok = types.ModuleType("tokamax")
    fake_tok.ok = True  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tokamax", fake_tok)
    aot_compile._WHEEL_PREWARM_STATE[0] = False
    imp_calls = []
    orig_imp = importlib.import_module

    class _FakeLowered:
        def compile(self) -> str:
            return "compiled"

    class _FakeFn:
        def lower(self, *_a):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as _p:
                assert _p.submit(importlib.import_module, "tokamax._src.ops.lightning_indexer").result() is fake_tok
            return _FakeLowered()

    with patch.object(importlib, "import_module", side_effect=lambda name, *a, **kw: imp_calls.append(name) or fake_tok if name.startswith("tokamax.") else orig_imp(name, *a, **kw)):
        res = aot_compile._lower_entries_parallel([(0, "k0", _FakeFn(), (1,)), (1, "k1", _FakeFn(), (2,))], 2, "ut")
    assert len(res) == 2 and all(item[4] is not None for item in res)
    assert req <= set(imp_calls)

    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_ple_peer"), cfg, seed=191)
    monkeypatch.setenv("RTP_TPU_PEER_SHARD_BASE_URLS", "http://127.0.0.1:9999")
    pref_calls = []
    with patch.object(ple_device, "resolve_ple_allow_lru", return_value=False), \
         patch.object(ple_device, "prefetch_ple_shards", side_effect=lambda *a, **kw: pref_calls.append(kw)), \
         patch.object(weights_pools, "Qwen38DeviceWeights", side_effect=RuntimeError("stop_after_prefetch")):
        with pytest.raises(RuntimeError, match="stop_after_prefetch"):
            weights_pools.load_qwen38_device_weights(ckpt, cfg, ple_placement="tpu", defer_tpu_ple=True, verify=False)
    assert pref_calls and pref_calls[0]["keep_in_memory"] is True and pref_calls[0]["allow_lru"] is False
    assert "maybe_start_shard_lru_server" in worker_server.main.__code__.co_names or "remote_cache" in worker_server.main.__code__.co_names


def test_shard_lru_pinning_eviction_and_bidirectional_peer_config_wiring(tmp_path: Path, monkeypatch) -> None:
    """Verify PLE pinning, allow_lru_write=False, bidirectional peer 404->OSS, and worker config wiring."""
    from rtp_llm.tpu.worker import server_helpers
    from rtp_llm.tpu.worker.weights import ple_device

    for env_k in ("RTP_TPU_ALLOW_SHM_SHARD_CACHE", "RTP_TPU_SHARD_CACHE_MIN_FREE_BYTES", "RTP_TPU_PEER_SHARD_BASE_URLS", "RTP_TPU_PLE_ALLOW_LRU"):
        monkeypatch.delenv(env_k, raising=False)
    prev_cfg = rc.configure_shard_cache(
        cache_dir=None, shared=False, max_bytes=None, min_free_bytes=None, peer_base_urls=None,
        allow_shm=None, serve_port=None, ple_allow_lru=None, ple_pin=None, trunk_allow_lru=None, trunk_allow_lru_write=True,
    )
    try:
        lru_dir = tmp_path / "pin_lru"
        lru = rc.BoundedShardLRU(lru_dir, max_bytes=2500, namespace="q38", min_free_bytes=0)
        lru.ensure_file("ple0.safetensors", 1000, "loc", download_fn=lambda _u, d, s: d.write_bytes(b"p0" * (s // 2)), pin=True)
        lru.ensure_file("ple1.safetensors", 1000, "loc", download_fn=lambda _u, d, s: d.write_bytes(b"p1" * (s // 2)), pin=True)
        lru.ensure_file("trunk0.safetensors", 500, "loc", download_fn=lambda _u, d, s: d.write_bytes(b"t0" * (s // 2)))
        assert rc._pin_path(lru.entry_path("ple0.safetensors")).is_file()
        with lru.lease_file("trunk1.safetensors", 1000, "loc", download_fn=lambda _u, d, s: d.write_bytes(b"t1" * (s // 2)), allow_skip=True) as got_skip:
            assert got_skip is None
        lru_tight = rc.BoundedShardLRU(lru_dir, max_bytes=2200, namespace="q38", min_free_bytes=0)
        assert not lru_tight.entry_path("trunk0.safetensors").exists()
        assert lru_tight.entry_path("ple0.safetensors").is_file() and lru_tight.entry_path("ple1.safetensors").is_file()

        lru2 = rc.BoundedShardLRU(tmp_path / "pin_evict", max_bytes=2500, namespace="q38", min_free_bytes=0)
        lru2.ensure_file("old_t0.safetensors", 1200, "loc", download_fn=lambda _u, d, s: d.write_bytes(b"a" * s))
        lru2.ensure_file("old_t1.safetensors", 1200, "loc", download_fn=lambda _u, d, s: d.write_bytes(b"b" * s))
        lru2.ensure_file("ple_new.safetensors", 1000, "loc", download_fn=lambda _u, d, s: d.write_bytes(b"c" * s), allow_skip=True, pin=True)
        assert lru2.entry_path("ple_new.safetensors").is_file() and rc._pin_path(lru2.entry_path("ple_new.safetensors")).is_file()
        assert not lru2.entry_path("old_t0.safetensors").exists()
        with lru2.lease_file("miss_ro.safetensors", 500, "loc", download_fn=lambda _u, d, s: d.write_bytes(b"x" * s), allow_skip=True, allow_write=False) as ro_miss:
            assert ro_miss is None
        lru_other = rc.BoundedShardLRU(tmp_path / "pin_evict", max_bytes=2500, namespace="glm53", min_free_bytes=0)
        lru_other.ensure_file("g0.safetensors", 1600, "loc", download_fn=lambda _u, d, s: d.write_bytes(b"g" * s))
        assert not lru2.entry_path("ple_new.safetensors").exists() and not rc._pin_path(lru2.entry_path("ple_new.safetensors")).exists()

        w_ple = np.arange(16, dtype=np.uint8).reshape(4, 4)
        w_trk = np.arange(16, dtype=np.uint16).reshape(4, 4)
        w_mis = np.arange(16, dtype=np.uint16).reshape(4, 4) + 100
        b_ple, base_p, tm_p = encode_st({"ple.w": ("F8_E4M3", w_ple)})
        b_trk, base_t, tm_t = encode_st({"trk.w": ("BF16", w_trk)})
        b_mis, base_m, tm_m = encode_st({"mis.w": ("BF16", w_mis)})
        fx = HttpFixture({"/ple.safetensors": b_ple, "/trk.safetensors": b_trk, "/mis.safetensors": b_mis})
        layout = {
            "model_id": "bidir_m",
            "files": [
                {"filename": "ple.safetensors", "size_bytes": len(b_ple), "data_base": base_p, "tensors": tm_p},
                {"filename": "trk.safetensors", "size_bytes": len(b_trk), "data_base": base_t, "tensors": tm_t},
                {"filename": "mis.safetensors", "size_bytes": len(b_mis), "data_base": base_m, "tensors": tm_m},
            ],
        }
        urls = {"ple.safetensors": f"{fx.base}/ple.safetensors", "trk.safetensors": f"{fx.base}/trk.safetensors", "mis.safetensors": f"{fx.base}/mis.safetensors"}
        peer_a_dir, peer_b_dir = tmp_path / "peer_a", tmp_path / "peer_b"
        peer_a_dir.mkdir()
        peer_b_dir.mkdir()
        srv_a, _, url_a = rc.start_shard_lru_server(peer_a_dir, host="127.0.0.1", port=0)
        srv_b, _, url_b = rc.start_shard_lru_server(peer_b_dir, host="127.0.0.1", port=0)
        try:
            src_a = rc.TensorSource.from_layout_dict(layout, urls, cache_dir=str(peer_a_dir), max_cache_bytes=64 * 1024, peer_base_urls=[url_b])
            src_b = rc.TensorSource.from_layout_dict(layout, urls, cache_dir=str(peer_b_dir), max_cache_bytes=64 * 1024, peer_base_urls=[url_a])
            (peer_a_dir / src_a.namespace).mkdir(parents=True, exist_ok=True)
            (peer_b_dir / src_b.namespace).mkdir(parents=True, exist_ok=True)
            (peer_a_dir / src_a.namespace / "ple.safetensors").write_bytes(b_ple)
            (peer_b_dir / src_b.namespace / "trk.safetensors").write_bytes(b_trk)

            req0 = len(fx.requests)
            res_a = rc._fetch_batch(
                src_a._lru,
                [("trk.safetensors", len(b_trk), urls["trk.safetensors"], [(base_t, w_trk.nbytes)]),
                 ("mis.safetensors", len(b_mis), urls["mis.safetensors"], [(base_m, w_mis.nbytes)])],
                allow_lru=True, allow_lru_write=False, peer_base_urls=[url_b],
            )
            assert np.frombuffer(res_a["trk.safetensors"][0], dtype=np.uint16).reshape(4, 4).tolist() == w_trk.tolist()
            assert np.frombuffer(res_a["mis.safetensors"][0], dtype=np.uint16).reshape(4, 4).tolist() == w_mis.tolist()
            assert not src_a._lru.entry_path("trk.safetensors").exists() and not src_a._lru.entry_path("mis.safetensors").exists()
            oss_a = [p for p, _ in fx.requests[req0:]]
            assert "/trk.safetensors" not in oss_a and "/mis.safetensors" in oss_a

            req1 = len(fx.requests)
            res_b = rc._fetch_batch(
                src_b._lru, [("ple.safetensors", len(b_ple), urls["ple.safetensors"], [(base_p, w_ple.nbytes)])],
                allow_lru=False, peer_base_urls=[url_a],
            )
            assert np.frombuffer(res_b["ple.safetensors"][0], dtype=np.uint8).reshape(4, 4).tolist() == w_ple.tolist()
            assert not src_b._lru.entry_path("ple.safetensors").exists()
            assert [p for p, _ in fx.requests[req1:]] == []
        finally:
            fx.close()
            for s in (srv_a, srv_b):
                s.shutdown()
                s.server_close()

        server_helpers._publish_kernel_gate_config({
            "shard_cache_dir": str(tmp_path / "wired_lru"),
            "allow_shm_shard_cache": True,
            "ple_allow_lru": False,
            "ple_pin_lru": False,
            "trunk_allow_lru": True,
            "trunk_allow_lru_write": False,
            "peer_shard_base_urls": "http://192.0.2.118:19850",
        })
        assert rc.resolve_peer_base_urls() == ("http://192.0.2.118:19850",)
        assert ple_device.resolve_ple_allow_lru() is False and ple_device.resolve_ple_pin_lru() is False
        assert rc.resolve_trunk_lru_policy(ple_allow_lru=False) == (True, False)
    finally:
        rc.configure_shard_cache(**prev_cfg)


def test_shard_lru_coalesced_reads_backlog_404_non_blacklist_and_disjoint_peer(tmp_path: Path, capsys) -> None:
    """Verify coalesced read_slices, request_queue_size>=128, 404 non-blacklist, disjoint peer fetch, and post-trim RSS."""
    prev_cfg = rc.configure_shard_cache(cache_dir=None, shared=False, max_bytes=None, min_free_bytes=0, peer_base_urls=None)
    try:
        w0 = np.arange(16, dtype=np.uint16).reshape(4, 4)
        w1 = np.arange(16, dtype=np.uint16).reshape(4, 4) + 100
        w2 = np.arange(16, dtype=np.uint16).reshape(4, 4) + 200
        b0, base0, t0 = encode_st({"w0": ("BF16", w0), "w1": ("BF16", w1)})
        b2, base2, t2 = encode_st({"w2": ("BF16", w2)})
        s0_spans = [(base0 + t0["w0"][2][0], t0["w0"][2][1] - t0["w0"][2][0]), (base0 + t0["w1"][2][0], t0["w1"][2][1] - t0["w1"][2][0])]
        s2_spans = [(base2 + t2["w2"][2][0], t2["w2"][2][1] - t2["w2"][2][0])]

        lru_coal = rc.BoundedShardLRU(tmp_path / "coal_lru", max_bytes=64 * 1024, namespace="coal", min_free_bytes=0)
        lru_coal.ensure_file("s0.safetensors", len(b0), "loc", download_fn=lambda _u, d, _s: d.write_bytes(b0))
        pread_calls: list[int] = []
        orig_pread = ckpt.pread_exact
        with patch.object(ckpt, "pread_exact", side_effect=lambda *a, **kw: pread_calls.append(1) or orig_pread(*a, **kw)):
            got_slices = lru_coal.read_slices("s0.safetensors", len(b0), "loc", s0_spans, allow_write=False, copy_bytes=False)
        assert got_slices is not None and len(pread_calls) == 1
        assert type(got_slices[0]) is memoryview and type(got_slices[1]) is memoryview
        assert np.frombuffer(got_slices[0], dtype=np.uint16).reshape(4, 4).tolist() == w0.tolist()
        assert np.frombuffer(got_slices[1], dtype=np.uint16).reshape(4, 4).tolist() == w1.tolist()

        peer_dir, loc_dir = tmp_path / "peer_srv", tmp_path / "local_lru"
        peer_dir.mkdir()
        loc_dir.mkdir()
        srv, _, peer_url = rc.start_shard_lru_server(peer_dir, host="127.0.0.1", port=0)
        fx = HttpFixture({"/s0.safetensors": b0, "/s2.safetensors": b2})
        try:
            assert srv.request_queue_size >= 128
            layout = {
                "model_id": "disjoint_m",
                "files": [
                    {"filename": "s0.safetensors", "size_bytes": len(b0), "data_base": base0, "tensors": t0},
                    {"filename": "s2.safetensors", "size_bytes": len(b2), "data_base": base2, "tensors": t2},
                ],
            }
            urls = {"s0.safetensors": f"{fx.base}/s0.safetensors", "s2.safetensors": f"{fx.base}/s2.safetensors"}
            src_loc = rc.TensorSource.from_layout_dict(layout, urls, cache_dir=str(loc_dir), max_cache_bytes=64 * 1024, peer_base_urls=[peer_url])
            (peer_dir / src_loc.namespace).mkdir(parents=True, exist_ok=True)
            (peer_dir / src_loc.namespace / "s0.safetensors").write_bytes(b0)
            rc._PEER_DOWN_UNTIL.pop(peer_url, None)

            req0 = len(fx.requests)
            res = rc._fetch_batch(
                src_loc._lru,
                [("s0.safetensors", len(b0), urls["s0.safetensors"], s0_spans), ("s2.safetensors", len(b2), urls["s2.safetensors"], s2_spans)],
                allow_lru=True, allow_lru_write=True, copy_bytes=False, peer_base_urls=[peer_url],
            )
            assert np.frombuffer(res["s0.safetensors"][0], dtype=np.uint16).reshape(4, 4).tolist() == w0.tolist()
            assert np.frombuffer(res["s2.safetensors"][0], dtype=np.uint16).reshape(4, 4).tolist() == w2.tolist()
            assert not src_loc._lru.entry_path("s0.safetensors").exists()
            assert src_loc._lru.entry_path("s2.safetensors").is_file()
            oss_paths = [p for p, _ in fx.requests[req0:]]
            assert "/s0.safetensors" not in oss_paths and "/s2.safetensors" in oss_paths
            assert rc._peer_is_up(peer_url) is True
        finally:
            fx.close()
            srv.shutdown()
            srv.server_close()

        rss_seq = iter([2 * 1024 * 1024, 1024 * 1024])
        with patch.object(ckpt, "read_proc_rss_kb", side_effect=lambda: next(rss_seq)):
            post_kb = ckpt.trim_host_memory("ut_post", force=True, log_prefix="mem")
        assert post_kb == 1024 * 1024
        out = capsys.readouterr().out
        assert "rss_gib=1.00" in out and "pre_rss_gib=2.00" in out
    finally:
        rc.configure_shard_cache(**prev_cfg)


def test_spmd_prewarm_zero_h2d_and_zero_recompile_cp_dp_rep() -> None:
    from unittest import mock
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
    from rtp_llm.tpu.worker.modules.base import sampling
    from rtp_llm.tpu.worker.runtime import runner_base, spmd_mesh, spmd_runner

    jax, jnp, devs = require_jax(8)
    sampling.reset_sampling_compile_cache()
    runner_base._SAMPLE_ROW_SELECT_CACHE.clear()
    pre_m, dec_m = Mesh(np.array(devs[:8]).reshape(8, 1), ("cp", "tp")), Mesh(np.array(devs[:8]).reshape(8, 1), ("dp", "tp"))
    rep_cp, tok_cp = NamedSharding(pre_m, P()), NamedSharding(pre_m, P("cp", None))
    rep_dp, tok_dp = NamedSharding(dec_m, P()), NamedSharding(dec_m, P("dp", None))
    lm_np = np.random.default_rng(41).standard_normal((32, 8)).astype(np.float32)
    lm_cp, lm_dp = jax.device_put(jnp.asarray(lm_np, jnp.bfloat16), rep_cp), jax.device_put(jnp.asarray(lm_np, jnp.bfloat16), rep_dp)
    r_dec = spmd_runner.TpuSpmdRunner({"decode_buckets": [4, 8, 16], "async_token_subst": True})
    r_dec.decode_buckets = (4, 8, 16)
    r_dec._init_async_runner({"async_token_subst": True}, capacity=16, row_width=4)
    r_dec.ensure_future_token_map(rep_dp)
    put_calls, orig_put = [0], spmd_mesh.put_to_target
    with mock.patch.object(spmd_mesh, "put_to_target", side_effect=lambda *a, **k: (put_calls.__setitem__(0, put_calls[0] + 1), orig_put(*a, **k))[1]):
        r_dec.prewarm_sampling_and_future_map((4, 8, 16), lm_head=lm_cp, sharding_or_device=rep_cp, hidden_sharding=rep_cp, gather_buckets=(16, 32), slice_sources=(16, 32), prewarm_pad_rows=True)
        r_dec.prewarm_sampling_and_future_map((4, 8, 16), lm_head=lm_dp, sharding_or_device=rep_dp, hidden_sharding=rep_dp, warm_rows=True, prewarm_pad_rows=True, slice_sources=(4, 8, 16))
    assert put_calls[0] == 0
    h_cp, h_dp = jax.device_put(jnp.ones((32, 8), jnp.bfloat16), tok_cp), jax.device_put(jnp.ones((16, 8), jnp.bfloat16), tok_dp)
    sl_d, rw3_dp, rw4_dp = jax.device_put(jnp.arange(8, dtype=jnp.int32), rep_dp), jax.device_put(jnp.ones((8, 3), jnp.int32), tok_dp), jax.device_put(jnp.ones((8, 4), jnp.int32), tok_dp)
    with ZeroRecompileGuard(jax, assert_no_runtime_compile=True, label="cp_dp_rep") as guard:
        assert sampling.compiled_gather_rows_bucketed(h_cp, [0, 3, 15], out_sharding=rep_cp).sharding == rep_cp
        assert sampling.compiled_gather_rows_bucketed(h_dp, [0, 2], out_sharding=rep_dp).sharding == rep_dp
        assert runner_base.build_sampled_step_output(h_cp, None, {"return_sampled_tokens": True}, lm_cp, n_seq=3, total_toks=32, cu_q=[0, 10, 22, 32], mode="prefill", out_sharding=rep_cp)[1].sharding == rep_cp
        assert runner_base.build_sampled_step_output(h_dp, None, {"return_sampled_tokens": True}, lm_dp, n_seq=3, total_toks=3, cu_q=[0, 1, 2, 3], mode="decode", out_sharding=rep_dp, last_only_rows=3)[1].sharding == rep_dp
        assert runner_base.build_sampled_step_output(h_dp, None, {"return_sampled_tokens": True}, lm_dp, n_seq=8, total_toks=8, cu_q=list(range(9)), mode="decode", out_sharding=rep_dp, last_only_rows=8)[1].sharding == rep_dp
        assert runner_base.build_sampled_step_output(h_dp, None, {"return_sampled_tokens": True}, lm_dp, n_seq=16, total_toks=16, cu_q=list(range(17)), mode="decode", out_sharding=rep_dp)[1].sharding == rep_dp
        r_dec.update_device_future_map(sl_d, rw3_dp, sharding_or_device=rep_dp)
        r_dec.update_device_future_map(sl_d, rw4_dp, sharding_or_device=rep_dp)
        assert spmd_mesh.zero_copy_mesh_alias(h_cp, pre_m, ()).sharding == rep_cp and spmd_mesh.zero_copy_mesh_alias(h_dp, dec_m, ()).sharding == rep_dp
    assert guard.report is not None and guard.report.passed and not guard.report.compile_events and not guard.report.compile_durations


@pytest.mark.parametrize("shape", [(16, 8), (16,)])
def test_prefill_to_decode_zero_copy_alias_and_replicated_to_host_zero_compile(shape) -> None:
    from unittest import mock
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
    from rtp_llm.tpu.worker.runtime import spmd_mesh

    jax, jnp, devs = require_jax(8)
    pre_m, dec_m = Mesh(np.array(devs).reshape(8, 1), ("cp", "tp")), Mesh(np.array(devs).reshape(8, 1), ("dp", "tp"))
    arr = jax.device_put(jnp.ones(shape, jnp.float32), NamedSharding(pre_m, P()))
    with ZeroRecompileGuard(jax, assert_no_runtime_compile=True, label="pf_to_dc_alias") as g, mock.patch.object(jax, "device_put", side_effect=AssertionError("device_put forbidden")):
        aliased = spmd_mesh.zero_copy_mesh_alias(arr, dec_m, ())
    assert g.report is not None and g.report.passed and not g.report.compile_events and not g.report.compile_durations and aliased.sharding == NamedSharding(dec_m, P())
    fake_arr = type("_RepArr", (), {"sharding": NamedSharding(dec_m, P()), "addressable_shards": [1], "addressable_data": staticmethod(lambda _i: np.ones(shape, np.float32)), "is_fully_addressable": False})()
    with mock.patch.object(jax.experimental.multihost_utils, "process_allgather", side_effect=AssertionError("process_allgather forbidden")):
        assert spmd_mesh.to_host_np(None, fake_arr).shape == shape


def test_spmd_prewarm_greedy_buckets_chunked_flush_and_1d_slice_zero_recompile() -> None:
    from unittest import mock
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
    from rtp_llm.tpu.worker.modules.base import sampling
    from rtp_llm.tpu.worker.runtime import spmd_runner

    jax, jnp, devs = require_jax(8)
    sampling.reset_sampling_compile_cache()
    dec_m = Mesh(np.array(devs[:8]).reshape(8, 1), ("dp", "tp"))
    rep_dp = NamedSharding(dec_m, P())
    lm_dp = jax.device_put(jnp.ones((32, 8), jnp.bfloat16), rep_dp)
    r = spmd_runner.TpuSpmdRunner({"decode_buckets": [32, 64], "async_token_subst": True})
    r.decode_buckets = (32, 64)
    r._init_async_runner({"async_token_subst": True}, capacity=256, row_width=4)
    r.ensure_future_token_map(rep_dp)
    warm_b, flush_sizes, greedy_rows = (1, 2, 4, 8, 16, 24, 32, 40, 64, 80, 96, 128, 256), [], []
    orig_bur, orig_greedy = jax.block_until_ready, sampling.compiled_greedy_sample_chunked
    _spy_bur = lambda x, *a, **kw: (flush_sizes.append(len(x)) if type(x) is list else None, orig_bur(x, *a, **kw))[1]
    _spy_greedy = lambda h, w, *a, **kw: (greedy_rows.append(int(h.shape[0])), orig_greedy(h, w, *a, **kw))[1]
    with mock.patch.object(jax, "block_until_ready", side_effect=_spy_bur), mock.patch.object(sampling, "compiled_greedy_sample_chunked", side_effect=_spy_greedy):
        r.prewarm_sampling_and_future_map(warm_b, lm_head=lm_dp, sharding_or_device=rep_dp, hidden_sharding=rep_dp, hidden_dtypes=(jnp.bfloat16,), warm_rows=True, warm_future_map=True, future_map_buckets=(1, 4, 16, 32, 64), gather_buckets=(32, 64), slice_sources=(32, 40, 64, 80, 96, 128, 256), greedy_buckets=(1, 4, 32, 64))
    assert greedy_rows == [1, 4, 32, 64, 32, 64] and flush_sizes and max(flush_sizes) <= 8
    greedy_rows.clear()
    with mock.patch.object(sampling, "compiled_greedy_sample_chunked", side_effect=_spy_greedy):
        r.prewarm_sampling_and_future_map(warm_b, lm_head=lm_dp, sharding_or_device=rep_dp, hidden_sharding=rep_dp, warm_future_map=False, greedy_buckets=())
    assert greedy_rows == []
    arrs = {src: jax.device_put(jnp.arange(src, dtype=jnp.int32), rep_dp) for src in (32, 40, 64, 80, 96, 128, 256)}
    with ZeroRecompileGuard(jax, assert_no_runtime_compile=True, label="slice_1d_prewarm") as g:
        for src, arr in arrs.items():
            for tgt in warm_b:
                if src > tgt:
                    assert tuple(int(d) for d in sampling._slice_rows(jax, arr, tgt, out_sharding=rep_dp).shape) == (tgt,)
    assert g.report is not None and g.report.passed and not g.report.compile_events and not g.report.compile_durations
