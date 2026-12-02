"""AOT execute_sharded dispatch unit tests (capture/fallback + real 1-dev & 8-dev SPMD JAX)."""
import pytest

from _test_helpers import require_jax, run_py_snippet
from rtp_llm.tpu.worker.runtime import aot_compile as aot


class _Arr:
    def __init__(self, shape, buf=None):
        self.shape = tuple(shape)
        self.dtype = "bf16"
        self.sharding = "shard0"
        self.buf = buf if buf is not None else object()


class _Exe:
    def __init__(self, n_out):
        self.calls = 0
        self.inputs = []
        self.last_out = None
        self._n_out = n_out

    def execute_sharded(self, bufs):
        self.calls += 1
        self.inputs.append(list(bufs))
        self.last_out = [object() for _ in range(self._n_out)]
        return list(self.last_out)


class _Jitted:
    def __init__(self, n_layers):
        self.calls = 0
        self.lowers = 0
        self.n_layers = n_layers

    def __call__(self, meta, jw, *kv_layers):
        self.calls += 1
        return (_Arr((2, 4)), *(_Arr(l.shape) for l in kv_layers))


class _Bridge:
    def __init__(self, exe):
        self.exe = exe
        self.buffer_gets = 0
        self.wraps = 0

    def shape_of(self, arr):
        return tuple(arr.shape)

    def spec_of(self, arr):
        return (tuple(arr.shape), arr.dtype, arr.sharding)

    def buffer_of(self, arr):
        self.buffer_gets += 1
        return arr.buf

    def wrap_buffer(self, buf, spec):
        self.wraps += 1
        return _Arr(spec[0], buf=buf)

    def executable_of(self, fn, full_args):
        del full_args
        fn.lowers += 1
        return self.exe

    def flatten(self, tree):
        leaves = []

        def walk(node):
            if type(node) is _Arr:
                leaves.append(node)
                return "L"
            if type(node) is dict:
                return ("D", tuple((k, walk(node[k])) for k in sorted(node)))
            if type(node) in (tuple, list):
                return ("T", tuple(walk(x) for x in node))
            raise TypeError(node)

        return leaves, walk(tree)

    def unflatten(self, td, leaves):
        it = iter(leaves)

        def build(node):
            if node == "L":
                return next(it)
            if node[0] == "D":
                return {k: build(v) for k, v in node[1]}
            return tuple(build(x) for x in node[1])

        return build(td)


def _world(n_layers=3):
    w = {
        "embed": _Arr((100, 8)),
        "layers": {i: {"qkv": _Arr((4, 4)), "o": _Arr((4, 4))} for i in range(n_layers)},
        "final_norm": _Arr((4,)),
    }
    return w, tuple(_Arr((8, 2)) for _ in range(n_layers)), _Arr((16,))


def _run_spmd_aot_check(devs, mesh_shape, key):
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.array(devs).reshape(mesh_shape), ("cp", "tp"))
    step = jax.jit(lambda x, w, b: (x + 1.0, (x @ w) + b), donate_argnums=(0,))
    x0 = np.arange(16, dtype=np.float32).reshape(4, 4)
    w_np = np.eye(4, dtype=np.float32) * 2.0
    b_np = np.array([0.25, -0.5, 1.0, 2.0], dtype=np.float32)
    x, w, b = (
        jax.device_put(a, NamedSharding(mesh, p))
        for a, p in ((x0, P("cp", None)), (w_np, P(None, "tp")), (b_np, P("tp")))
    )
    disp = aot.AotDispatcher()
    for _ in range(4):
        x, y = disp.call(key, step, (x,), w, (b,))
    s = disp.stats()
    assert s["jit_calls"] == 1 and s["aot_calls"] == 3 and len(y.addressable_shards) == len(devs)
    assert np.allclose(np.asarray(y), ((x0 + 3.0) @ w_np) + b_np)


def test_aot_capture_fallback_and_real_spmd_jax(capsys) -> None:
    weights, kv, meta = _world()
    fn, exe = _Jitted(3), _Exe(4)
    bridge = _Bridge(exe)
    disp = aot.AotDispatcher(bridge=bridge)
    outs1 = disp.call(("decode", 4), fn, (meta,), weights, kv)
    assert fn.calls == 1 and exe.calls == 0 and fn.lowers == 1 and len(outs1) == 4
    kv2, meta2 = tuple(_Arr((8, 2)) for _ in range(3)), _Arr((16,))
    outs2 = disp.call(("decode", 4), fn, (meta2,), weights, kv2)
    assert exe.inputs[-1] == [meta2.buf] + [l.buf for l in bridge.flatten(weights)[0]] + [l.buf for l in kv2]
    assert [o.buf for o in bridge.flatten(outs2)[0]] == exe.last_out
    disp.call(("decode", 4), fn, (_Arr((32,)),), weights, kv)
    disp.call(("decode", 4), fn, (meta2,), weights, kv2)
    st = disp.stats()
    entry = st["plans"]["('decode', 4)"]
    assert (st["jit_calls"], st["aot_calls"], entry["state"], entry["shape_misses"]) == (2, 2, "active", 1)
    disp.call(("decode", 4), fn, (meta,), _world()[0], kv)
    assert disp._plans[("decode", 4)].state == "fallback" and fn.calls == 3

    class _BadBridge(_Bridge):
        def executable_of(self, fn, full_args):
            raise RuntimeError("jax internal drift")

    fn_b, d_bad = _Jitted(3), aot.AotDispatcher(bridge=_BadBridge(_Exe(4)))
    d_bad.call(("decode", 4), fn_b, (meta,), weights, kv)
    d_bad.call(("decode", 4), fn_b, (meta,), weights, kv)
    assert d_bad.capture_failures == 1 and capsys.readouterr().out.count("capture failed, permanent fallback") == 1

    _, _, devs = require_jax(1)
    _run_spmd_aot_check(devs[:1], (1, 1), "single")
    if len(devs) >= 8:
        _run_spmd_aot_check(devs[:8], (4, 2), "spmd8")
        _run_spmd_aot_check(devs[4:8], (2, 2), "sub4")
        return
    run_py_snippet(
        "import jax; from rtp_llm.tpu.tests.worker.test_aot_dispatch import _run_spmd_aot_check; "
        "d = jax.devices(); _run_spmd_aot_check(d[:8], (4, 2), 'spmd8'); _run_spmd_aot_check(d[4:8], (2, 2), 'sub4')",
        env_extra={"XLA_FLAGS": "--xla_force_host_platform_device_count=8"},
    )
