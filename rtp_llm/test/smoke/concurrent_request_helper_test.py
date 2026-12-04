"""Unit tests for rtp_llm.test.smoke.concurrent_request_helper."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from rtp_llm.server.request_headers import QOS_PRIORITY_HEADER
from rtp_llm.test.smoke.concurrent_request_helper import (
    PRIORITY_PREEMPTED_ERROR_CODE,
    assert_priority_preemption,
    is_preempted_result,
    parse_stream_line,
    run_concurrent_requests,
)


class _FakeManager:
    def __init__(self, log_file_path: Path):
        self.log_file_path = str(log_file_path)


class ConcurrentRequestHelperTest(unittest.TestCase):
    def test_parse_and_preemption_detection(self):
        self.assertIsNone(parse_stream_line("data: [DONE]"))
        self.assertEqual(
            parse_stream_line('data:{"error_code": 8429, "message": "PRIORITY_PREEMPTED"}'),
            {"error_code": 8429, "message": "PRIORITY_PREEMPTED"},
        )
        self.assertTrue(is_preempted_result({"error_code": PRIORITY_PREEMPTED_ERROR_CODE}))
        self.assertFalse(is_preempted_result({"error_code": 602, "error_message": "KV shortage for request 8429"}))
        self.assertFalse(is_preempted_result({"error_code": None, "finished": True}))
        self.assertFalse(
            is_preempted_result(
                {"error_code": None, "error_message": None, "raw_tail": "the answer is 8429", "finished": True}
            )
        )

    def test_concurrent_requests_and_priority_preemption_mock_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            log_dir.mkdir()
            engine_log = log_dir / "engine.log"
            engine_log.write_text("create priority scheduler done\n", encoding="utf-8")
            server_log = log_dir / "server.log"
            server_log.write_text("existing server output\n" * 20, encoding="utf-8")
            manager = _FakeManager(server_log)

            lock = threading.Lock()
            active = []
            slots = 2

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode())
                    prio = int(self.headers[QOS_PRIORITY_HEADER]) if QOS_PRIORITY_HEADER in self.headers else 50
                    max_tokens = body["generate_config"]["max_new_tokens"]
                    entry = {"prio": prio, "preempted": threading.Event()}

                    with lock:
                        if len(active) >= slots:
                            victims = [s for s in active if s["prio"] < prio]
                            if victims:
                                victims[0]["preempted"].set()
                                active.remove(victims[0])
                                with engine_log.open("a", encoding="utf-8") as fh:
                                    fh.write(f"PriorityScheduler marked victim stream [1] (code={PRIORITY_PREEMPTED_ERROR_CODE})\n")
                        active.append(entry)

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    try:
                        self.wfile.write(b'data:{"response":"tok0","finished":false}\n\n')
                        self.wfile.flush()
                        if max_tokens >= 32:
                            deadline = time.monotonic() + (1.5 if max_tokens >= 128 else 0.25)
                            while time.monotonic() < deadline:
                                if entry["preempted"].is_set():
                                    self.wfile.write(
                                        f'data:{{"error_code":{PRIORITY_PREEMPTED_ERROR_CODE},"message":"PRIORITY_PREEMPTED"}}\n\n'.encode()
                                    )
                                    self.wfile.flush()
                                    return
                                time.sleep(0.01)
                        self.wfile.write(b'data:{"response":"done","finished":true}\n\ndata:[done]\n\n')
                        self.wfile.flush()
                    finally:
                        with lock:
                            if entry in active:
                                active.remove(entry)

            server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                init_res, follow_res = run_concurrent_requests(
                    port,
                    [{"label": "b0", "prompt": "hi 0", "max_new_tokens": 8},
                     {"label": "b1", "prompt": "hi 1", "max_new_tokens": 8}],
                    start_timeout_s=10.0,
                    request_timeout_s=15.0,
                )
                self.assertEqual((len(init_res), len(follow_res)), (2, 0))
                self.assertTrue(all(r["finished"] for r in init_res))

                assert_priority_preemption(
                    self,
                    port=port,
                    target_manager=manager,
                    total_slots=slots,
                    all_role_managers={"prefill": manager, "decode": manager},
                    output_dir=Path(tmp) / "out",
                    start_timeout_s=10.0,
                    request_timeout_s=15.0,
                )
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
