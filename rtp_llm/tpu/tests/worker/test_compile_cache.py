"""Persistent compilation cache (CompileCacheManager) CPU tests."""
import json
import os
from pathlib import Path
import sys
import time
import types
from unittest.mock import patch

import pytest

from rtp_llm.tpu.worker.runtime import compile_cache as cc_mod
from rtp_llm.tpu.worker.runtime.compile_cache import CacheSnapshot, CompileCacheManager, weight_fingerprint

_ENV_KEYS = (
    "JAX_COMPILATION_CACHE_DIR",
    "JAX_ENABLE_COMPILATION_CACHE",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
    "JAX_COMPILATION_CACHE_SIZE_THRESHOLD",
)


def _make_model_dir(root: Path, name: str = "qwen3-4b") -> str:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text('{"hidden_size":2560,"num_hidden_layers":36}')
    (d / "model-00001-of-00002.safetensors").write_bytes(b"\x00" * 4096)
    (d / "model-00002-of-00002.safetensors").write_bytes(b"\x00" * 8192)
    (d / "model.safetensors.index.json").write_text("{}")
    return str(d)


def _make_mgr(tmp: Path, model_dir: str, buckets=(1, 2), **kw) -> CompileCacheManager:
    defaults = dict(pages_per_seq=64, num_layers=36, page_size=128, num_pages=1024, root=str(tmp / "jax_cache"))
    return CompileCacheManager(model_dir=model_dir, buckets=list(buckets), **{**defaults, **kw})


def _fake_entries(scope_dir: str, count: int, size: int = 4096) -> None:
    plat = Path(scope_dir) / "tpu"
    plat.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (plat / f"entry_{i}").write_bytes(b"\x5a" * size)


class _FakeJaxConfig:
    def __init__(self) -> None:
        self.jax_compilation_cache_dir = "/tmp/root"
        self.updates: dict[str, object] = {}

    def update(self, name: str, value: object) -> None:
        self.updates[name] = value
        if name == "jax_compilation_cache_dir":
            self.jax_compilation_cache_dir = str(value)


def test_compile_cache_scope_lifecycle_prune_and_jax_reset(monkeypatch, tmp_path: Path) -> None:
    for k in _ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    model = _make_model_dir(tmp_path)
    m1, m2 = _make_mgr(tmp_path, model), _make_mgr(tmp_path, model)
    assert m1.scope_key() == m2.scope_key() and Path(m1.scope_dir()).name.startswith("qwen3-4b__b1x2__")
    assert all(
        _make_mgr(tmp_path, model, **kw).scope_key() != m1.scope_key()
        for kw in ({"buckets": (1,)}, {"pages_per_seq": 32}, {"jax_version": "0.11.3"}, {"platform": "gpu"})
    )
    assert m1.setup() and json.loads((Path(m1.scope_dir()) / cc_mod._META_FILE).read_text())["scope_key"] == m1.scope_key()
    assert os.environ["JAX_COMPILATION_CACHE_DIR"] == m1.scope_dir()

    d1, d2 = _make_model_dir(tmp_path, "m-a"), _make_model_dir(tmp_path, "m-b")
    assert weight_fingerprint(d1) == weight_fingerprint(d2)
    with (Path(d1) / "model-00001-of-00002.safetensors").open("ab") as fh:
        fh.write(b"\x00" * 16)
    assert weight_fingerprint(d1) != weight_fingerprint(d2)

    root = str(tmp_path / "lc_cache")
    c1 = _make_mgr(tmp_path, model, root=root)
    assert c1.setup() and c1.stats()["phase"] == "cold" and c1.observe_warmup(1, seconds=886.5)["hit"] is False
    _fake_entries(c1.scope_dir(), 2, size=2048)
    c2 = _make_mgr(tmp_path, model, root=root)
    assert c2.setup() and c2.stats()["phase"] == "warm" and c2.snapshot() == CacheSnapshot(2, 4096)
    assert c2.observe_warmup(1, seconds=6.0)["hit"] is True and c2.clear() > 0

    pr_root = str(tmp_path / "prune_root")
    cur = _make_mgr(tmp_path, model, root=pr_root, buckets=(1,))
    old_a = _make_mgr(tmp_path, model, root=pr_root, buckets=(16,))
    old_b = _make_mgr(tmp_path, model, root=pr_root, buckets=(32,))
    for m_i, sz in ((cur, 1024), (old_a, 2048), (old_b, 4096)):
        m_i.setup()
        _fake_entries(m_i.scope_dir(), 4, size=sz)
    past = time.time() - 86400
    for p in Path(old_a.scope_dir()).rglob("*"):
        if p.is_file():
            os.utime(p, (past, past))
    dbytes = lambda d: sum(p.stat().st_size for p in Path(d).rglob("*") if p.is_file())
    assert cur.prune(max_bytes=dbytes(cur.scope_dir()) + dbytes(old_b.scope_dir()) + 1024) >= 8192
    assert Path(cur.scope_dir()).is_dir() and not Path(old_a.scope_dir()).is_dir() and Path(old_b.scope_dir()).is_dir()

    reset_calls = [0]
    cfg_obj = _FakeJaxConfig()
    fake_cc_mod = types.ModuleType("jax.experimental.compilation_cache.compilation_cache")
    fake_cc_mod.reset_cache = lambda: reset_calls.__setitem__(0, reset_calls[0] + 1)
    fake_cc_pkg = types.ModuleType("jax.experimental.compilation_cache")
    fake_exp_pkg = types.ModuleType("jax.experimental")
    fake_jax = types.ModuleType("jax")
    fake_cc_pkg.compilation_cache = fake_cc_mod
    fake_exp_pkg.compilation_cache = fake_cc_pkg
    fake_jax.config = cfg_obj
    fake_jax.experimental = fake_exp_pkg
    with patch.object(cc_mod, "_HAS_JAX", True), patch.object(cc_mod, "jax", fake_jax):
        for k, v in (
            ("jax", fake_jax),
            ("jax.experimental", fake_exp_pkg),
            ("jax.experimental.compilation_cache", fake_cc_pkg),
            ("jax.experimental.compilation_cache.compilation_cache", fake_cc_mod),
        ):
            monkeypatch.setitem(sys.modules, k, v)
        cc_mod._apply_process_jax("/tmp/root/scope_a", -1.0, -1.0)
        cc_mod._apply_process_jax("/tmp/root/scope_a", -1.0, -1.0)
        assert reset_calls[0] == 1
        cc_mod._apply_process_jax("/tmp/root/scope_b", -1.0, -1.0)
        assert reset_calls[0] == 2

    with pytest.raises(ValueError):
        CompileCacheManager(model_dir=model, buckets=[1], pages_per_seq=64, num_layers=36, root=None).scope_dir()
