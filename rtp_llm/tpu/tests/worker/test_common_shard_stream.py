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
    fx = HttpFixture(
        {
            "/s0.safetensors": b0,
            "/s1.safetensors": b1,
            "/layout.json": json.dumps(
                {
                    "files": [
                        {"filename": "s0.safetensors", "size_bytes": len(b0), "data_base": base0, "tensors": tmeta0},
                        {"filename": "s1.safetensors", "size_bytes": len(b1), "data_base": base1, "tensors": tmeta1},
                    ]
                }
            ).encode(),
        }
    )
    try:
        stage_dir = tmp_path / "stage_multi"
        eng = stage_dir / "eng"
        eng.mkdir(parents=True, exist_ok=True)
        (eng / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w_big": "s0.safetensors", "w_s0": "s0.safetensors", "w_fp8": "s1.safetensors"}})
        )
        (stage_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "worker_layout_url": f"{fx.base}/layout.json",
                    "files": {"s0.safetensors": f"{fx.base}/s0.safetensors", "s1.safetensors": f"{fx.base}/s1.safetensors"},
                }
            )
        )
        refs = ckpt.scan_indexed(str(eng)).refs
        r_big, r_s0, r_fp8 = refs["w_big"], refs["w_s0"], refs["w_fp8"]
        spans = {
            "s0.safetensors": [(r_big.abs_start, r_big.num_bytes), (r_s0.abs_start, r_s0.num_bytes)],
            "s1.safetensors": [(r_fp8.abs_start, r_fp8.num_bytes)],
        }

        orig_get = rc._http_get
        lock, active, peak = threading.Lock(), [0], [0]

        def _tracked_get(*args, **kwargs):
            with lock:
                active[0] += 1
                if active[0] > peak[0]:
                    peak[0] = active[0]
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
