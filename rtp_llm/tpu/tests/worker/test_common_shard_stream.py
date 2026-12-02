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
