"""Run Decode and a two-worker ViT zone on the same visible GPUs."""

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s [options] --decode-args [decode options] --vit-args [ViT options]",
        allow_abbrev=False,
    )
    parser.add_argument("--decode-port", type=positive_int, required=True)
    parser.add_argument("--vit-port", type=positive_int, required=True)
    parser.add_argument(
        "--health-port", type=positive_int, required=True, help="Combined /health port"
    )
    parser.add_argument("--startup-timeout", type=positive_int, default=3600)
    parser.add_argument(
        "--shutdown-timeout",
        type=positive_int,
        default=600,
        help="Graceful shutdown budget in seconds per server",
    )
    parser.add_argument("--decode-args", nargs=argparse.REMAINDER, required=True)
    args = parser.parse_args(argv)
    if args.decode_args.count("--vit-args") != 1:
        parser.error("--decode-args must be followed by one --vit-args group")
    separator = args.decode_args.index("--vit-args")
    args.vit_args = args.decode_args[separator + 1 :]
    args.decode_args = args.decode_args[:separator]
    if args.decode_port >= 65535 or args.vit_port + 5 > 65535:
        parser.error("a service port range exceeds 65535")
    if args.health_port > 65535:
        parser.error("--health-port exceeds 65535")
    decode_ports = {args.decode_port, args.decode_port + 1}
    vit_ports = set(range(args.vit_port, args.vit_port + 6))
    if decode_ports & vit_ports or args.health_port in decode_ports | vit_ports:
        parser.error("the Decode, ViT, and health port ranges overlap")
    return args


def _start_server(role, port, args):
    env = os.environ.copy()
    env["ROLE_TYPE"] = role
    common = ["--role_type", role, "--start_port", str(port)]
    if role == "VIT":
        env.update(WORLD_SIZE="1", LOCAL_WORLD_SIZE="1", WORLD_RANK="0")
        env["LOG_PATH"] = os.path.join(env.get("LOG_PATH") or "logs", "vit")
        if env.get("HIPPO_ROLE_SHORT_NAME"):
            env["HIPPO_ROLE_SHORT_NAME"] += "_vit"
        env["RTP_VIT_CPP_PROXY_BIN"] = env.get("RTP_VIT_CPP_PROXY_BIN") or str(
            Path(__file__).with_name("multimodal") / "native_vit" / "vit_rpc_proxy"
        )
        env.setdefault("VIT_PROXY_LOAD_BALANCE_STRATEGY", "split_idle")
        # The two ViT processes use local device indices. The ViT server itself
        # is outside Decode's distributed world.
        common += [
            "--world_size", "1",
            "--local_world_size", "1",
            "--world_rank", "0",
            "--tp_size", "1",
            "--ep_size", "1",
            "--dp_size", "1",
            "--pp_size", "1",
            "--vit_separation", "1",
            "--mm_transport_mode", "grpc",
            "--vit_server_count", "2",
            "--vit_proxy_min_healthy_workers", "2",
        ]
    else:
        common += ["--vit_separation", "2", "--mm_transport_mode", "grpc"]

    process = subprocess.Popen(
        [sys.executable, "-m", "rtp_llm.start_server", *args, *common],
        env=env,
        start_new_session=True,
    )
    logging.info("Started %s on port %d (PID %d)", role, port, process.pid)
    return process


def _stop_server(role, process, timeout):
    if process.poll() is None:
        logging.info("Stopping %s (PID %d)", role, process.pid)
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            logging.warning("%s exceeded the shutdown budget", role)

    # A crashed or timed-out parent can leave GPU workers in its process group.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _check_children(children):
    for role, process in children.items():
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"{role} exited with status {code}")


def _wait_for_role(role, check, children, is_stopping, timeout):
    deadline = time.monotonic() + timeout
    while not is_stopping():
        _check_children(children)
        if check():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"{role} did not become ready within {timeout}s")
        time.sleep(min(1, remaining))
    return False


def supervise(args, decode_ready, vit_ready, ready, is_stopping):
    children = {}
    try:
        if is_stopping():
            return
        children["DECODE"] = _start_server("DECODE", args.decode_port, args.decode_args)
        if not _wait_for_role(
            "DECODE", decode_ready, children, is_stopping, args.startup_timeout
        ) or is_stopping():
            return

        children["VIT"] = _start_server("VIT", args.vit_port, args.vit_args)
        if not _wait_for_role(
            "VIT", vit_ready, children, is_stopping, args.startup_timeout
        ):
            return

        while not is_stopping():
            _check_children(children)
            if decode_ready() and vit_ready():
                if not ready.is_set():
                    logging.info("Decode and ViT are ready")
                ready.set()
            else:
                ready.clear()
            time.sleep(1)
    finally:
        ready.clear()
        # Let Decode drain while ViT can still serve in-flight requests.
        for role, process in children.items():
            _stop_server(role, process, args.shutdown_timeout)


def _health_handler(ready, is_stopping):
    class HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            healthy = ready.is_set() and not is_stopping()
            body = b"ok\n" if healthy else b"not ready\n"
            self.send_response(200 if healthy else 503)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    return HealthHandler


def _make_probe(channel, service, role):
    import grpc

    from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import WorkerStatusPB

    status = channel.unary_unary(
        f"/{service}/GetWorkerStatus", response_deserializer=WorkerStatusPB.FromString
    )

    def probe():
        try:
            reply = status(b"", timeout=1)
            return reply.alive and role in reply.role
        except grpc.RpcError:
            return False

    return probe


def main():
    args = parse_args()
    import grpc

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ready = threading.Event()
    stopping = False

    def is_stopping():
        return stopping

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    channel_options = [
        ("grpc.initial_reconnect_backoff_ms", 200),
        ("grpc.max_reconnect_backoff_ms", 2000),
    ]

    try:
        with (
            ThreadingHTTPServer(
                ("0.0.0.0", args.health_port), _health_handler(ready, is_stopping)
            ) as health,
            grpc.insecure_channel(
                f"127.0.0.1:{args.decode_port + 1}", options=channel_options
            ) as decode,
            grpc.insecure_channel(
                f"127.0.0.1:{args.vit_port + 1}", options=channel_options
            ) as vit,
        ):
            thread = threading.Thread(target=health.serve_forever, daemon=True)
            thread.start()
            try:
                supervise(
                    args,
                    _make_probe(decode, "RpcService", "DECODE"),
                    _make_probe(vit, "MultimodalRpcService", "VIT"),
                    ready,
                    is_stopping,
                )
            finally:
                health.shutdown()
                thread.join()
    except (OSError, RuntimeError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
