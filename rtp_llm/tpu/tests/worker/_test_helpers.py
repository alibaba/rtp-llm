"""Shared lightweight utilities for TPU worker CPU and device tests."""
from __future__ import annotations

import contextlib, dataclasses, json, os, re, socket, struct, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple
import numpy as np
import pytest

from rtp_llm.tpu import protocol
from rtp_llm.tpu.worker import server as worker_server
from rtp_llm.tpu.worker.quant.fp8 import quantize_blockwise_fp8
from rtp_llm.tpu.worker.runtime.bf16_wire import bf16_u16_to_f32, f32_to_bf16_u16
from rtp_llm.tpu.worker.runtime.kv_pools import LayerReadyGroup

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
_RANGE_RE = re.compile(r"^bytes=(\d+)-(\d+)$")

def tpu_ready() -> Tuple[bool, str]:
    if os.environ.get("RTP_TPU_NODE", "").strip() != "1":
        return False, "RTP_TPU_NODE!=1"
    try:
        import jax
        devs = jax.devices("tpu")
        return (True, f"{len(devs)} TPU device(s)") if devs else (False, "no TPU devices")
    except Exception as exc:  # noqa: BLE001
        return False, f"TPU unavailable: {exc}"

def require_tpu(min_devices: int = 1) -> Tuple[Any, Any, list[Any]]:
    ok, why = tpu_ready()
    if not ok:
        pytest.skip(f"ENV-SKIP: {why}")
    import jax, jax.numpy as jnp
    devs = list(jax.devices("tpu"))
    if len(devs) < min_devices:
        pytest.skip(f"ENV-SKIP: need >={min_devices} TPU devices, found {len(devs)}")
    return jax, jnp, devs

def jax_device_count() -> int:
    try:
        import jax
        return len(jax.devices())
    except Exception:  # noqa: BLE001
        return 0

def require_jax(min_devices: int = 1) -> Tuple[Any, Any, list[Any]]:
    jax = pytest.importorskip("jax", reason="ENV-SKIP: jax unavailable")
    import jax.numpy as jnp
    devs: list[Any] = []
    for attempt in range(5):
        try:
            devs = list(jax.devices())
            break
        except Exception as exc:  # noqa: BLE001
            if attempt == 4 or "busy" not in str(exc).lower():
                raise
            time.sleep(0.2)
    if len(devs) < min_devices:
        pytest.skip(f"ENV-SKIP: requires >= {min_devices} JAX devices (got {len(devs)})")
    return jax, jnp, devs

def cos_sim(a: Any, b: Any) -> float:
    fa, fb = np.asarray(wire_f32(a), np.float64).ravel(), np.asarray(wire_f32(b), np.float64).ravel()
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    return (1.0 if float(np.linalg.norm(fa - fb)) == 0.0 else 0.0) if denom == 0.0 else float(np.dot(fa, fb) / denom)

def cos_rel(a: Any, b: Any) -> Tuple[float, float]:
    xa, xb = np.asarray(wire_f32(a), np.float32).ravel(), np.asarray(wire_f32(b), np.float32).ravel()
    return float(np.dot(xa, xb) / (np.linalg.norm(xa) * np.linalg.norm(xb) + 1e-30)), float(np.max(np.abs(xa - xb)) / (np.max(np.abs(xb)) + 1e-30))

def rel_l2(actual: Any, ref: Any) -> float:
    a, r = np.asarray(actual, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(a - r) / (np.linalg.norm(r) + 1e-12))

def silu_mul_np(gate_up: np.ndarray, clamp: Optional[float] = None) -> np.ndarray:
    half = gate_up.shape[-1] // 2
    g, u = gate_up[..., :half].astype(np.float32), gate_up[..., half:].astype(np.float32)
    if clamp is not None:
        g, u = np.minimum(g, np.float32(clamp)), np.clip(u, -np.float32(clamp), np.float32(clamp))
    return ((g / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))) * u).astype(np.float32)

wire_bf16 = lambda shape, fill=b"\x80\x3f": (fill * int(np.prod([int(d) for d in shape])), "bfloat16", [int(d) for d in shape])
encode_bf16_wire = lambda arr: (f32_to_bf16_u16(a := np.asarray(arr, np.float32)).tobytes(), "bfloat16", [int(d) for d in a.shape])

def decode_bf16_wire(entry: Any) -> np.ndarray:
    raw, dt, shape = entry.to_wire() if type(entry) is protocol.TensorPayload else entry
    assert dt == "bfloat16"
    return bf16_u16_to_f32(np.frombuffer(bytes(raw), np.uint16).reshape(tuple(int(d) for d in shape)))

def wire_f32(val: Any) -> np.ndarray:
    if type(val) is protocol.TensorPayload:
        val = val.to_wire()
    if type(val) in (tuple, list) and len(val) == 3 and type(val[0]) in (bytes, bytearray, memoryview):
        raw, dt, shp = val
        shape = tuple(int(d) for d in shp)
        return bf16_u16_to_f32(np.frombuffer(bytes(raw), np.uint16).reshape(shape)) if dt == "bfloat16" else np.frombuffer(bytes(raw), np.float32).reshape(shape).copy()
    if type(val) is np.ndarray:
        return val.astype(np.float32, copy=False)
    if type(val).__module__.startswith(("jax", "jaxlib")):
        import jax
        return np.asarray(jax.device_get(val), np.float32)
    return np.asarray(val, np.float32)

def dev_ids_of(obj: Any) -> set[int]:
    import jax
    ids: set[int] = set()
    for leaf in jax.tree_util.tree_leaves(obj):
        for arr in (leaf.arrays if type(leaf) is LayerReadyGroup else (leaf,)):
            if jax.Array in type(arr).__mro__:
                sh = arr.addressable_shards
                ids.update(int(s.device.id) for s in sh) if sh else ids.add(int(arr.device.id))
    return ids

mtp_propose_req = lambda seeds, hiddens, tables, kv_lens, num_tokens=3: {protocol.MTP_INPUT_SEED_TOKENS: seeds, protocol.MTP_INPUT_SEED_HIDDENS: hiddens, protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: tables, protocol.MTP_INPUT_DRAFT_KV_LENS: kv_lens, protocol.MTP_INPUT_NUM_TOKENS: num_tokens}
mtp_commit_req = lambda accepted, paired, tables, kv_lens, **extra: {protocol.MTP_INPUT_ACCEPTED_TOKENS: accepted, protocol.MTP_INPUT_PAIRED_HIDDENS: paired, protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: tables, protocol.MTP_INPUT_DRAFT_KV_LENS: kv_lens, **extra}

def quant_fp8_block128(arr: np.ndarray, *, bf16_scale: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    q_u8, scale_f32 = quantize_blockwise_fp8(np.asarray(arr, np.float32), block=128)
    return q_u8, (f32_to_bf16_u16(scale_f32) if bf16_scale else scale_f32)

def encode_st(tensors: Mapping[str, Tuple[Any, ...]]) -> Tuple[bytes, int, Dict[str, list[Any]]]:
    header, chunks, offset = {}, [], 0
    for name in sorted(tensors):
        spec = tensors[name]
        dt, shp, raw = (spec[0], list(spec[1].shape), np.ascontiguousarray(spec[1]).tobytes()) if len(spec) == 2 else (spec[0], list(spec[1]), bytes(spec[2]))
        header[name], offset = {"dtype": dt, "shape": shp, "data_offsets": [offset, offset + len(raw)]}, offset + len(raw)
        chunks.append(raw)
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr += b" " * ((-len(hdr)) % 8)
    return struct.pack("<Q", len(hdr)) + hdr + b"".join(chunks), 8 + len(hdr), {k: [v["dtype"], v["shape"], v["data_offsets"]] for k, v in header.items()}

def write_st(path: Path | str, tensors: Mapping[str, Tuple[Any, ...]]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_st(tensors)[0])
    return out

def write_ckpt_shards(out_dir: Path | str, cfg_dict: Mapping[str, Any], raw: Mapping[str, Tuple[str, np.ndarray]], *, shards: int = 1, pattern: Optional[str] = None, write_index: bool = True) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    names, per, wmap, total = sorted(raw), max(1, -(-len(raw) // shards)), {}, 0
    for s in range(shards):
        fname = pattern.format(idx=s + 1, total=shards) if pattern else ("model.safetensors" if shards == 1 else f"model.safetensors-{s + 1:05d}-of-{shards:05d}.safetensors")
        chunk = {k: raw[k] for k in names[s * per : (s + 1) * per]}
        write_st(out / fname, chunk)
        for k, (_, arr) in chunk.items():
            wmap[k], total = fname, total + arr.nbytes
    if write_index:
        (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wmap}, indent=2), encoding="utf-8")
    return out

def cfg_as_json(
    cfg: Any,
    keys: Sequence[str],
    *,
    renames: Optional[Mapping[str, str]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    raw, ren, ext, out = dataclasses.asdict(cfg), renames or {}, extra or {}, {}
    for k in keys:
        a = ren.get(k, k)
        v = ext[k] if k in ext else raw[a]
        out[k] = list(v) if type(v) is tuple else (dict(v) if type(v) is dict else v)
    return out

def fill_mla_dsa_layer(t: Any, lyr: int, *, hidden: int, q_lora: int, kv_lora: int, n_heads: int, nope: int, rope: int, v_head: int, idx_heads: int, idx_dim: int, dense_inter: int, moe_inter: int, n_experts: int, is_moe: bool, has_idx: bool, add_norm: Callable[[str, int], None], add_mat: Callable[[str, int, int], None], add_idx_extra: Callable[[str, int, int, int], None], add_gate: Callable[[str, int, int], None], add_expert: Optional[Callable[[str, int, int], None]] = None) -> None:
    del t
    lp, ap, ip, mp = f"model.layers.{lyr}", f"model.layers.{lyr}.self_attn", f"model.layers.{lyr}.self_attn.indexer", f"model.layers.{lyr}.mlp"
    for nm, dim in ((f"{lp}.input_layernorm.weight", hidden), (f"{lp}.post_attention_layernorm.weight", hidden), (f"{ap}.q_a_layernorm.weight", q_lora), (f"{ap}.kv_a_layernorm.weight", kv_lora)):
        add_norm(nm, dim)
    for nm, r, c in (("q_a_proj", q_lora, hidden), ("q_b_proj", n_heads * (nope + rope), q_lora), ("kv_a_proj_with_mqa", kv_lora + rope, hidden), ("kv_b_proj", n_heads * (nope + v_head), kv_lora), ("o_proj", hidden, n_heads * v_head)):
        add_mat(f"{ap}.{nm}.weight", r, c)
    if has_idx:
        add_mat(f"{ip}.wq_b.weight", idx_heads * idx_dim, q_lora)
        add_mat(f"{ip}.wk.weight", idx_dim, hidden)
        add_idx_extra(ip, idx_heads, idx_dim, hidden)
    groups = (("", dense_inter, add_mat),) if not is_moe else (("shared_experts.", moe_inter, add_mat), *((f"experts.{e}.", moe_inter, add_expert or add_mat) for e in range(n_experts)))
    if is_moe:
        add_gate(mp, n_experts, hidden)
    for sub, inter, fn in groups:
        for p, r, c in (("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)):
            fn(f"{mp}.{sub}{p}.weight", r, c)

class TinyQwen3Config(NamedTuple):
    hidden_size: int = 64
    num_heads: int = 16
    num_kv_heads: int = 8
    head_dim: int = 4
    intermediate_size: int = 128
    vocab_size: int = 97
    num_layers: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 256

def make_qwen3_tiny(*, num_layers: int = 4, num_heads: int = 16, num_kv_heads: int = 8, head_dim: int = 4, intermediate_size: int = 128, vocab_size: int = 97, max_position_embeddings: int = 256, seed: int = 7, embed_scale: float = 0.25) -> Tuple[TinyQwen3Config, Dict[str, Any]]:
    cfg = TinyQwen3Config(num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, intermediate_size=intermediate_size, vocab_size=vocab_size, num_layers=num_layers, max_position_embeddings=max_position_embeddings)
    rng, q_out, kv_out = np.random.default_rng(seed), cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim
    wf, ones = (lambda *s, sc=0.08: (rng.standard_normal(s) * sc).astype(np.float32)), (lambda d: np.ones((d,), np.float32))
    layers = [{"qkv": wf(q_out + 2 * kv_out, cfg.hidden_size), "o": wf(cfg.hidden_size, q_out), "q_norm": ones(cfg.head_dim), "k_norm": ones(cfg.head_dim), "gate_up": wf(2 * cfg.intermediate_size, cfg.hidden_size), "down": wf(cfg.hidden_size, cfg.intermediate_size), "ln1": ones(cfg.hidden_size), "ln2": ones(cfg.hidden_size)} for _ in range(cfg.num_layers)]
    return cfg, {"embed": wf(cfg.vocab_size, cfg.hidden_size, sc=embed_scale), "final_norm": ones(cfg.hidden_size), "layers": layers}

def run_py_snippet(code: str, *, env_extra: Optional[Mapping[str, str]] = None, timeout: int = 120) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([_REPO_ROOT, *(p for p in sys.path if p)]), **(dict(env_extra) if env_extra else {})}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout, check=False)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    return res

def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])

def wait_connect(port: int, timeout: float = 10.0) -> socket.socket:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=1.0)
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"worker server on port {port} never listened")

class HttpFixture:
    def __init__(self, payloads: Optional[Mapping[str, bytes]] = None, *, min_gets: int = 1) -> None:
        self.payloads, self.requests, self.gets = dict(payloads or {}), [], 0
        parent = self
        class _H(BaseHTTPRequestHandler):
            log_message = lambda self, *a: None
            def do_PUT(self) -> None:
                parent.payloads[self.path.split("?", 1)[0]] = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.end_headers()
            def do_GET(self) -> None:
                path, rng = self.path.split("?", 1)[0], self.headers.get("Range", "")
                parent.requests.append((path, rng))
                parent.gets += 1
                if path not in parent.payloads or parent.gets < min_gets:
                    self.send_response(404)
                    self.end_headers()
                    return
                body, m = parent.payloads[path], (_RANGE_RE.match(rng.strip()) if rng else None)
                chunk = body[int(m.group(1)) : int(m.group(2)) + 1] if m else body
                self.send_response(206 if m else 200)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
    base = property(lambda self: f"http://{self.srv.server_address[0]}:{self.srv.server_address[1]}")
    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()

class ServerHandle:
    def __init__(
        self,
        runner_factory: Callable[..., Any],
        max_connections: int = 4,
        *,
        distributed_cli: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.port = free_port()
        self.server = worker_server.WorkerServer(
            host="127.0.0.1",
            port=self.port,
            runner_factory=runner_factory,
            max_connections=max_connections,
            distributed_cli=distributed_cli,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        wait_connect(self.port).close()

    @property
    def addr(self) -> Tuple[str, int]:
        return ("127.0.0.1", self.port)

    def client(self, timeout: float = 30.0) -> protocol.WorkerClient:
        cli = protocol.WorkerClient("127.0.0.1", self.port, timeout=timeout)
        cli.connect()
        return cli

    def runner(self) -> Any:
        assert self.server._runner is not None
        return self.server._runner

    def close(self) -> None:
        if self.server._runner is not None:
            self.server._runner.close()
        self.server.shutdown()
        self.thread.join(timeout=5.0)

def assert_layer_exec_and_alias(layer_exec: Any, *, min_donated: int = 1, require_hlo_alias: bool = False, require_launches: bool = True) -> None:
    assert layer_exec is not None and layer_exec.stats()["unique_executables"] >= 1
    donated = [k for k, d in layer_exec._donated_keys.items() if d]
    assert len(donated) >= min_donated and (not require_launches or (layer_exec.stats()["total_launches"] >= 1 and any(layer_exec._launch_counts.get(k, 0) >= 1 for k in donated)))
    checked = sum(1 for k in donated if (c := layer_exec._compiled.get(k)) is not None and ("input_output_alias" in c.as_text() or (_ for _ in ()).throw(AssertionError(f"missing XLA input_output_alias for {k}"))))
    assert not require_hlo_alias or checked >= min_donated

@contextlib.contextmanager
def assert_zero_host_sync(jax_mod: Any):
    calls, orig_get, orig_bur = [], jax_mod.device_get, jax_mod.block_until_ready
    jax_mod.device_get = lambda x: (calls.append("device_get"), orig_get(x))[1]
    jax_mod.block_until_ready = lambda x: (calls.append("block_until_ready"), orig_bur(x))[1]
    try:
        yield calls
        assert calls == [], f"unexpected host syncs on submit: {calls}"
    finally:
        jax_mod.device_get, jax_mod.block_until_ready = orig_get, orig_bur
