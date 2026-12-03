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
