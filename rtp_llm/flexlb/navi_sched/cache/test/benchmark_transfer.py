"""Isolated loopback goodput benchmark. Includes validation, never NIC line rate."""

from dataclasses import asdict
from contextlib import closing
import json
import multiprocessing
import os
from pathlib import Path
import platform
import statistics
import time
from unittest.mock import patch

import torch

from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig, NaviSchedCacheKey
from navi_sched.cache.checkpoint import NaviSchedCacheCheckpointBackend
from whitemodel.checkpoint.spi import WriteMode

MIB = 1024 * 1024


def server(pipe):
    from navi_sched.cache.server import NaviSchedCacheServer, NaviSchedCacheServerConfig
    with patch("navi_sched.cache.server.container_memory_bytes", return_value=768 * MIB):
        instance = NaviSchedCacheServer(NaviSchedCacheServerConfig(
            execution_reserve_bytes=256 * MIB))
    pipe.send(instance.port)
    try:
        pipe.recv()
    finally:
        instance.close()


def ready(client, count):
    deadline = time.monotonic() + 15
    while True:
        nodes = client._nodes()
        if len(nodes) == count and all(n.available_bytes >= 0 for n in nodes):
            return
        assert time.monotonic() < deadline, "persistent graphs not ready"
        time.sleep(0.01)


def summary(seconds, size):
    ordered = sorted(seconds)
    median = statistics.median(ordered)
    return {"seconds": seconds, "median_ms": median * 1000,
        "min_ms": ordered[0] * 1000, "max_ms": ordered[-1] * 1000,
        "median_MiB_s": size / MIB / median}


def raw_case(nodes, size, repeats=5, replicas=1):
    config = NaviSchedCacheClientConfig(diagnostic_nodes=nodes, replicas=replicas,
        timeout_ms=60000, block_bytes=MIB, max_nodes_per_key=3)
    payload = os.urandom(size)
    writes, reads, samples = [], [], []
    with NaviSchedCacheClient(config) as writer, NaviSchedCacheClient(config) as reader:
        ready(writer, len(nodes))
        ready(reader, len(nodes))
        phases = {}
        original = writer._call
        def timed_call(targets, requests, deadline):
            start = time.perf_counter()
            result = original(targets, requests, deadline)
            label = str(requests[0].action) if requests else "empty"
            phases[label] = phases.get(label, 0.0) + time.perf_counter() - start
            return result
        with patch.object(writer, "_call", side_effect=timed_call):
            for trial in range(repeats + 1):
                key = NaviSchedCacheKey()
                key.tenant_id, key.namespace_name = "benchmark", "transfer"
                key.key = f"nodes-{len(nodes)}-bytes-{size}-trial-{trial}"
                phases.clear()
                start = time.perf_counter()
                assert writer.append(key, payload) == size
                write = time.perf_counter() - start
                start = time.perf_counter()
                restored = reader.get(key)
                read = time.perf_counter() - start
                assert restored == payload, "invalid data or unexpected eviction"
                if trial:
                    writes.append(write)
                    reads.append(read)
                    samples.append(dict(phases))
                writer.delete(key)
        return {"kind": "raw_append_get", "servers": len(nodes), "bytes": size, "replicas": replicas,
            "warmup_rounds": 1, "measured_rounds": repeats,
            "write": summary(writes, size), "read": summary(reads, size),
            "write_rpc_phase_seconds": samples}


def tensor_case(nodes, history, repeats=3):
    config = NaviSchedCacheClientConfig(diagnostic_nodes=nodes, replicas=1,
        timeout_ms=120000, block_bytes=MIB, max_nodes_per_key=3)
    size = 42 * MIB
    state = torch.arange(size // 4, dtype=torch.float32, device="cuda").remainder_(256).div_(256)
    host = torch.empty_like(state, device="cpu", pin_memory=True)
    timings = {name: [] for name in ["d2h", "put", "get", "h2d", "save_total", "restore_total"]}
    with closing(NaviSchedCacheCheckpointBackend("navicache://benchmark/tensor-speed",
            single_writer=True, client_config=asdict(config))) as backend:
        ready(backend._client, len(nodes))
        for trial in range(repeats + 1):
            prefix = f"history-{history}-nodes-{len(nodes)}/trial-{trial}"
            for step in range(history):
                name = f"{prefix}/step-{step}"
                torch.cuda.synchronize()
                begin = time.perf_counter()
                host.copy_(state, non_blocking=True)
                torch.cuda.synchronize()
                staged = time.perf_counter()
                meta, info = backend.put_tensors(name, {"state": host}, header={"step": step},
                    write_mode=WriteMode.OVERWRITE)
                saved = time.perf_counter()
            start = time.perf_counter()
            tensors, header = backend.get_tensors(name, expected_sha256=info["sha256"],
                expected_bytes=info["bytes"])
            fetched = time.perf_counter()
            recovered = tensors["state"].to("cuda", non_blocking=True)
            torch.cuda.synchronize()
            restored = time.perf_counter()
            assert header["step"] == history - 1 and torch.equal(state, recovered)
            if trial:
                for label, elapsed in {"d2h": staged - begin, "put": saved - staged,
                        "get": fetched - start, "h2d": restored - fetched,
                        "save_total": saved - begin, "restore_total": restored - start}.items():
                    timings[label].append(elapsed)
            backend.on_session_complete(prefix)
        return {"kind": "native_tensor_gpu", "servers": len(nodes), "bytes": size, "replicas": 1,
            "history_checkpoints": history, "history_payload_bytes": history * size,
            "warmup_rounds": 1, "measured_rounds": repeats,
            **{label: summary(values, size) for label, values in timings.items()}}


def main():
    assert torch.cuda.is_available(), "requires real CUDA for checkpoint measurements"
    context = multiprocessing.get_context("spawn")
    servers, nodes = [], []
    output = Path("transfer_benchmark.json")
    result = {"host": platform.node(), "python": platform.python_version(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "transport": "Navi/GIG persistent bidirectional graphs over TCP loopback on one host",
        "replicas": "per case", "block_bytes": MIB, "max_fanout": 64,
        "server_cache_budget_bytes_each": 512 * MIB,
        "server_memory_spec": "isolated bounded fixture; development container has unlimited cgroup",
        "metric": "useful payload MiB / API wall seconds; includes quota/hash/copies; excludes startup and correctness assertion",
        "cases": []}
    try:
        for _ in range(3):
            parent, child = context.Pipe()
            process = context.Process(target=server, args=(child,))
            process.start()
            child.close()
            servers.append((process, parent))
            assert parent.poll(30), "server not ready"
            nodes.append(("127.0.0.1", parent.recv()))
        baseline = os.environ.get("NAVI_CACHE_BENCH_BASELINE")
        if baseline:
            previous = json.loads(Path(baseline).read_text())
            assert len(previous["cases"]) == 8
            result["cases"] = previous["cases"]
            result["raw_baseline_report"] = baseline
        else:
            for count in [1, 3]:
                for size in [1, 16, 42, 128]:
                    case = raw_case(nodes[:count], size * MIB)
                    result["cases"].append(case)
                    output.write_text(json.dumps(result, indent=2))
                    print(json.dumps(case), flush=True)
        for size in [42, 128]:
            case = raw_case(nodes, size * MIB, replicas=2)
            result["cases"].append(case)
            output.write_text(json.dumps(result, indent=2))
            print(json.dumps(case), flush=True)
        for count, history in [(1, 1), (3, 1), (3, 4)]:
            case = tensor_case(nodes[:count], history)
            result["cases"].append(case)
            output.write_text(json.dumps(result, indent=2))
            print(json.dumps(case), flush=True)
        result["result"] = "PASS"
        output.write_text(json.dumps(result, indent=2))
    finally:
        for process, parent in servers:
            if process.is_alive():
                parent.send("stop")
                process.join(15)
            if process.is_alive():
                process.kill()
                process.join(15)
            parent.close()


if __name__ == "__main__":
    main()
