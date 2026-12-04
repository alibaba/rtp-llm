#!/usr/bin/env python3
"""Launch a local GLM5.4 P4/D4 service with a separate ViT and frontend.

Run inside a prepared RTP-LLM CUDA13 environment. The ViT has its own process
and RPC port and shares the last Decode GPU by default. With a shared GPU,
ViT starts after Decode is healthy to avoid overlapping weight loading. The
launcher assumes the requested GPUs are already allocated to this job.

P uses resident packed MLA with sharded KV and device/L2 prefix reuse.
CP Pass 2 requires resident KV, so the separate layer-wise host MLA mode is
disabled. Decode enables native GLM5.4 projection multistream scheduling
through CMP while retaining the checkpoint's residual and cache operators.
"""

import argparse
import ipaddress
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path

ROLES = ("prefill", "decode", "vit", "frontend")
BACKENDS = ("prefill", "decode")
PREFILL_CP = 4
DECODE_DP = 4
DECODE_BATCH = 8
MTP_STEPS = 5
PAGE_TOKENS = 64
PORTS_PER_RANK = 9
DECODE_BUCKETS = tuple(range(1, DECODE_BATCH + 1))


@dataclass(frozen=True)
class RoleConfig:
    args: tuple
    env: dict
    processes: int


def flags(values):
    return tuple(
        token for key, value in values.items() for token in ("--" + key, str(value))
    )


def role_configs(
    checkpoint,
    *,
    tokenizer=None,
    draft=None,
    max_seq_len=262144,
    prefill_chunk_size=8192,
    gpu_kv_mb=16384,
    prefill_l2_mb=8192,
    frontend_concurrency=DECODE_BATCH,
    source_fp32_linear=False,
    mm_transport_mode="grpc",
):
    """Build the serving policy with the existing DeepGEMM linear by default."""
    if mm_transport_mode not in ("grpc", "rdma"):
        raise ValueError("mm_transport_mode must be grpc or rdma")
    if not 1 <= frontend_concurrency <= DECODE_BATCH:
        raise ValueError(
            "frontend concurrency must be between 1 and the Decode capacity"
        )
    if (
        gpu_kv_mb <= 0
        or prefill_l2_mb <= 0
        or not PAGE_TOKENS * PREFILL_CP <= prefill_chunk_size <= max_seq_len
        or prefill_chunk_size % (PAGE_TOKENS * PREFILL_CP)
    ):
        raise ValueError(
            "use positive KV pools and a prefill chunk aligned to one CP stripe"
        )
    checkpoint = os.fspath(checkpoint)
    common = {
        "model_type": "glm_5",
        "mm_transport_mode": mm_transport_mode,
        "checkpoint_path": checkpoint,
        "tokenizer_path": os.fspath(tokenizer) if tokenizer is not None else checkpoint,
        "act_type": "BF16",
        "use_local": 1,
        "warm_up": 0,
        "frontend_server_count": 1,
        "max_seq_len": max_seq_len,
        "worker_info_port_num": PORTS_PER_RANK,
        "startup_health_check_timeout": 10800,
    }
    env = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,large_segment_size_mb:1024",
        "OMP_NUM_THREADS": "8",
        "DG_JIT_CPP_STANDARD": "20",
        "CUDA_LAUNCH_BLOCKING": "0",
        "GRPC_CLIENT_CHANNEL_BACKUP_POLL_INTERVAL_MS": "500",
        "GLM54_MLA_PACKED_SPARSE": "1",
        "GLM54_MLA_V32_CACHE": "0",
        "GLM54_MLA_UNIT_FP8": "0",
        "GLM54_SOURCE_FP32_LINEAR": str(int(source_fp32_linear)),
        "RTP_LLM_GLM5_CMP": "0",
        "RTP_LLM_STREAM_ASYNC": "0",
        "RTP_LLM_MTP_ASYNC_PREPARE": "0",
        "RTP_LLM_DROP_BROAD_SYNC": "0",
        "RTP_LLM_DEVICE_INPUT": "0",
    }
    cache = {
        "vit_separation": 2,
        "seq_size_per_block": PAGE_TOKENS,
        "kernel_seq_size_per_block": PAGE_TOKENS,
        "fp8_kv_cache": 1,
    }
    backend = {
        **cache,
        "grpc_keepalive_time_ms": 40000,
        "grpc_keepalive_timeout_ms": 20000,
        "constrained_json_disable_any_whitespace": 0,
        "prefill_chunk_size": prefill_chunk_size,
        "max_context_batch_size": 1,
        "concurrency_limit": DECODE_BATCH,
        "kv_cache_mem_mb": gpu_kv_mb,
        "enable_device_cache": 1,
        "enable_fuse_kernels": 1,
        "indexer_fused_topk": 1,
        "enable_fp32_lm_head": 0,
        "load_method": "fastsafetensors",
        "quantization": "FP8_PER_BLOCK",
        "moe_strategy": "mega_moe_fp8",
        "max_generate_batch_size": DECODE_BATCH,
        "gen_num_per_cycle": MTP_STEPS,
        "sp_type": "mtp",
        "sp_model_type": "glm_5_mtp",
        "sp_checkpoint_path": os.fspath(draft) if draft is not None else checkpoint,
        "sp_act_type": "BF16",
        "sp_quantization": "FP8_PER_BLOCK",
        "prefill_cp_size": PREFILL_CP,
        "prefill_cp_kv_cache_sharded": 1,
        "use_all_gather": 0,
        "use_deepep_moe": 0,
        "use_deepep_low_latency": 0,
        "cache_store_rdma_mode": 0,
        "load_cache_timeout_ms": 900000,
    }
    role_values = {
        "prefill": {
            **backend,
            "world_size": PREFILL_CP,
            "ep_size": PREFILL_CP,
            "tp_size": PREFILL_CP,
            "dp_size": 1,
            "cp_rotate_method": "ALL_GATHER",
            "enable_cuda_graph": 0,
            "reuse_cache": 1,
            "glm5_cp_opt": 1,
            "cp_force_single_prefill": 0,
            "enable_memory_cache": 1,
            "memory_cache_size_mb": prefill_l2_mb,
            "dsa_prefill_layout": 0,
            "max_inited_kv_cache_streams": DECODE_BATCH,
            "max_batch_tokens_size": 131072,
            "max_batch_kv_len": 3145728,
        },
        "decode": {
            **backend,
            "world_size": DECODE_DP,
            "ep_size": DECODE_DP,
            "tp_size": 1,
            "dp_size": DECODE_DP,
            "cp_rotate_method": "PREFILL_CP",
            "enable_cuda_graph": 1,
            "decode_capture_config": ",".join(map(str, DECODE_BUCKETS)),
            "reuse_cache": 0,
            "reserve_block_ratio": 8,
        },
        "vit": {
            "tp_size": 1,
            "world_size": 1,
            "use_local_preprocess": 0,
            "mm_preprocess_max_workers": 2,
            "load_method": "safetensors",
        },
        "frontend": {
            **cache,
            "tp_size": 1,
            "world_size": 1,
            "dp_size": 1,
            "ep_size": 1,
            "concurrency_limit": frontend_concurrency,
            "reuse_cache": 0,
        },
    }
    role_env = {
        "prefill": {
            "ENABLE_PREFILL_REQUEST_LOG": "1",
            "DG_MEGA_MOE_NVLINK_BARRIER_TIMEOUT_SECS": "300",
        },
        "decode": {
            "RTP_LLM_GLM5_CMP": "1",
            "RTP_LLM_STREAM_ASYNC": "1",
            "RTP_LLM_MTP_ASYNC_PREPARE": "1",
            "RTP_LLM_DROP_BROAD_SYNC": "1",
            "RTP_LLM_DEVICE_INPUT": "1",
            "DG_MEGA_MOE_NVLINK_BARRIER_TIMEOUT_SECS": "30",
        },
        "vit": {},
        "frontend": {},
    }
    return {
        role: RoleConfig(
            flags({**common, **values, "role_type": role.upper()}),
            {**env, **role_env[role]},
            values["world_size"],
        )
        for role, values in role_values.items()
    }


def devices_for_roles(prefill, decode, vit=None):
    prefill = tuple(prefill)
    decode = tuple(decode)
    if len(prefill) != PREFILL_CP or len(decode) != DECODE_DP:
        raise ValueError("select four Prefill and four Decode GPUs")
    if vit is None:
        vit = decode[-1]
    all_devices = (*prefill, *decode, vit)
    if all(gpu.isascii() and gpu.isdecimal() for gpu in all_devices):
        normalized = tuple(str(int(gpu)) for gpu in all_devices)
    elif all(gpu.startswith("GPU-") for gpu in all_devices):
        normalized = tuple("GPU-" + str(uuid.UUID(gpu[4:])) for gpu in all_devices)
    else:
        raise ValueError("use only CUDA ordinals or only complete GPU UUIDs")
    prefill = normalized[:PREFILL_CP]
    decode = normalized[PREFILL_CP:-1]
    vit = normalized[-1]
    if len(set(prefill + decode)) != len(prefill + decode) or vit in prefill:
        raise ValueError("P/D GPUs must be disjoint and ViT may only share with Decode")
    return {"prefill": prefill, "decode": decode, "vit": (vit,), "frontend": ()}


def reserved_ports(configs, ports):
    used = {}
    for role, config in configs.items():
        start = ports[role]
        if start < 1024 or start + PORTS_PER_RANK * config.processes - 1 > 65535:
            raise ValueError(f"invalid {role} listener range")
        for port in range(start, start + PORTS_PER_RANK * config.processes):
            if port in used:
                raise ValueError(f"{role} listener range overlaps {used[port]}")
            used[port] = role
    return used


def service_route(host, ports, decode_dp=DECODE_DP):
    address = ipaddress.IPv4Address(host)
    if address.is_unspecified:
        raise ValueError("advertise a reachable IPv4 address instead of 0.0.0.0")
    group = {"group": "glm54-local"}
    for role in ("prefill", "decode", "vit"):
        group[role + "_endpoint"] = {
            "type": "IP_PORT_LIST",
            "address": ",".join(
                f"{address}:{ports[role] + rank * PORTS_PER_RANK}"
                for rank in range(decode_dp if role == "decode" else 1)
            ),
            "protocol": "http",
            "path": "/",
        }
    return {
        "service_id": "glm54-local-pdv",
        "use_local": True,
        "role_endpoints": [group],
    }


def plan(configs, devices, ports, python, host):
    reserved_ports(configs, ports)
    route = service_route(host, ports, configs["decode"].processes)
    return {
        "route": route,
        "roles": {
            role: {
                "command": [
                    python,
                    "-m",
                    "rtp_llm.start_server",
                    *config.args,
                    "--start_port",
                    str(ports[role]),
                ],
                "env": {**config.env, "CUDA_VISIBLE_DEVICES": ",".join(devices[role])},
            }
            for role, config in configs.items()
        },
    }


def decode_healthy(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def run(job_dir, deployment, roles, unused_ports):
    job_dir = Path(job_dir).resolve()
    for port in unused_ports:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("0.0.0.0", port))
    job_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    route = json.dumps(deployment["route"], indent=2)
    (job_dir / "model-service-config.json").write_text(route + "\n")
    (job_dir / "launch-plan.json").write_text(json.dumps(deployment, indent=2) + "\n")
    processes = {}
    requested_stop = None
    role_plans = deployment["roles"]
    device_key = "CUDA_VISIBLE_DEVICES"
    defer_vit = (
        "decode" in roles
        and "vit" in roles
        and role_plans["vit"]["env"][device_key]
        in role_plans["decode"]["env"][device_key].split(",")
    )
    if defer_vit:
        decode_args = role_plans["decode"]["command"]
        decode_port = int(decode_args[decode_args.index("--start_port") + 1])
        startup_timeout = int(
            decode_args[decode_args.index("--startup_health_check_timeout") + 1]
        )
        vit_deadline = time.monotonic() + startup_timeout
        print("waiting for Decode health before starting shared-GPU ViT", flush=True)

    def start_role(role):
        cfg = role_plans[role]
        role_dir = job_dir / role
        role_dir.mkdir(mode=0o700)
        env = {**os.environ, **cfg["env"], "MODEL_SERVICE_CONFIG": route}
        with (role_dir / "server.log").open("wb") as log:
            processes[role] = subprocess.Popen(
                cfg["command"],
                cwd=role_dir,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(f"started {role} PID {processes[role].pid}; logs {role_dir}", flush=True)

    def stop(signum, _frame):
        nonlocal requested_stop
        requested_stop = signum

    previous = {
        signum: signal.signal(signum, stop)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        for role in roles:
            if requested_stop:
                break
            if role != "vit" or not defer_vit:
                start_role(role)
        while requested_stop is None:
            for role, process in processes.items():
                if (status := process.poll()) is not None:
                    print(f"{role} exited with {status}", file=sys.stderr)
                    return status if status > 0 else 1
            if defer_vit:
                if time.monotonic() >= vit_deadline:
                    print(
                        "Decode readiness timed out before ViT startup", file=sys.stderr
                    )
                    return 1
                if decode_healthy(decode_port) and requested_stop is None:
                    start_role("vit")
                    defer_vit = False
            time.sleep(0.5)
        return 128 + requested_stop
    finally:

        def stop_groups(signum):
            for process in processes.values():
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass

        stop_groups(signal.SIGTERM)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and any(
            process.poll() is None for process in processes.values()
        ):
            time.sleep(0.1)
        stop_groups(signal.SIGKILL)
        for process in processes.values():
            process.wait()
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument(
        "--prefill-devices", required=True, help="four comma-separated GPU IDs"
    )
    parser.add_argument(
        "--decode-devices", required=True, help="four other comma-separated GPU IDs"
    )
    parser.add_argument("--vit-device", help="defaults to the final Decode GPU")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="IPv4 address advertised for internal P/D/ViT endpoints",
    )
    for role, default_port in zip(ROLES, (19080, 19480, 19680, 21280)):
        parser.add_argument(f"--{role}-port", default=default_port, type=int)
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python from the prepared RTP-LLM runtime",
    )
    parser.add_argument(
        "--frontend-concurrency",
        default=DECODE_BATCH,
        type=int,
        help="frontend admission limit (default 8, use 1 for serial verification)",
    )
    parser.add_argument("--max-seq-len", default=262144, type=int)
    parser.add_argument("--prefill-chunk-size", default=8192, type=int)
    parser.add_argument("--gpu-kv-mb", default=16384, type=int)
    parser.add_argument("--prefill-l2-mb", default=8192, type=int)
    parser.add_argument(
        "--source-fp32-linear",
        action="store_true",
        help="use the source-FP32-scale reference linear instead of DeepGEMM",
    )
    parser.add_argument(
        "--bf16-onload",
        action="store_true",
        help="declare a BF16 mock; incompatible with --source-fp32-linear",
    )
    parser.add_argument(
        "--role",
        action="append",
        choices=ROLES,
        help="launch only named roles using the full route",
    )
    parser.add_argument(
        "--job-dir", type=Path, help="new directory for plan and role logs"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the effective plan without starting processes",
    )
    parser.add_argument(
        "--mm-transport-mode",
        choices=("grpc", "rdma"),
        default="grpc",
        help="ViT embedding transport for all roles; independent of P/D KV transfer",
    )
    args = parser.parse_args()
    try:
        if args.source_fp32_linear and args.bf16_onload:
            raise ValueError("--source-fp32-linear requires an offline FP8 checkpoint")
        configs = role_configs(
            args.checkpoint.resolve(),
            tokenizer=args.tokenizer.resolve() if args.tokenizer else None,
            draft=args.draft.resolve() if args.draft else None,
            max_seq_len=args.max_seq_len,
            prefill_chunk_size=args.prefill_chunk_size,
            gpu_kv_mb=args.gpu_kv_mb,
            prefill_l2_mb=args.prefill_l2_mb,
            frontend_concurrency=args.frontend_concurrency,
            source_fp32_linear=args.source_fp32_linear,
            mm_transport_mode=args.mm_transport_mode,
        )
        devices = devices_for_roles(
            args.prefill_devices.split(","),
            args.decode_devices.split(","),
            args.vit_device,
        )
        ports = {role: getattr(args, role + "_port") for role in ROLES}
        deployment = plan(configs, devices, ports, args.python, args.host)
        roles = list(dict.fromkeys(args.role)) if args.role else ROLES
        if args.dry_run:
            print(json.dumps(deployment, indent=2))
            return 0
        if args.job_dir is None:
            parser.error("--job-dir is required when launching")
        for role in roles:
            for key in ("checkpoint_path", "tokenizer_path", "sp_checkpoint_path"):
                arg = "--" + key
                cmd = deployment["roles"][role]["command"]
                if arg in cmd and not Path(cmd[cmd.index(arg) + 1]).is_dir():
                    raise ValueError(f"{role} {key} is not an accessible directory")
        unused_ports = [
            port
            for port, role in reserved_ports(configs, ports).items()
            if role in roles
        ]
        return run(args.job_dir, deployment, roles, unused_ports)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
