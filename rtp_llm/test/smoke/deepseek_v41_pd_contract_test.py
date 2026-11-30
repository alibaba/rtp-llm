"""CED bounded replay over main P/D routing with CP2 prefill and TP2 decode."""

import json
import logging
import re
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rtp_llm.server.host_service import EndPoint, GroupEndPoint, ServiceRoute
from rtp_llm.test.smoke import deepseek_v41_contract_test as contract
from rtp_llm.test.smoke.cache_timing_checks import (
    check_cache_timing,
    check_pd_cache_timing_stream,
    check_prefill_batch,
)
from rtp_llm.test.utils.device_resource import get_gpu_ids
from rtp_llm.test.utils.maga_server_manager import MagaServerManager


class DeepSeekV41PDContractTest(contract.DeepSeekV41ContractTest):
    pd_separation = True
    compare_generation_logits = True
    prefill_cp_size = 2
    decode_dp_size = 1
    # Decode reuse includes the freshly transferred prefill cache. Only the
    # prefill's initial reuse measures a hit from an earlier request.
    reuse_field = "prefill_total_reuse_len"
    decode_env = {}

    def start_servers(self):
        gpu_ids = list(get_gpu_ids())
        role_size = self.prefill_cp_size
        self.assertGreaterEqual(len(gpu_ids), 2 * role_size)
        prefill_port = MagaServerManager.get_free_port()
        decode_port = MagaServerManager.get_free_port()
        route = ServiceRoute(
            service_id="v41_contract",
            use_local=True,
            role_endpoints=[
                GroupEndPoint(
                    group="default",
                    prefill_endpoint=EndPoint(
                        type="Vipserver",
                        address=f"127.0.0.1:{prefill_port}",
                        protocol="http",
                        path="/",
                    ),
                    decode_endpoint=EndPoint(
                        type="Vipserver",
                        address=f"127.0.0.1:{decode_port}",
                        protocol="http",
                        path="/",
                    ),
                )
            ],
        )
        common_env = {
            "LOAD_PYTHON_MODEL": "1",
            "LOG_LEVEL": "DEBUG",
            "FT_SERVER_TEST": "1",
            "DSV4_MOE_STRATEGY": "mega",
            "DSV4_USE_MEGA_MOE_SE": "0",
            "DSV41_CED": "1",
            "DSV41_SWA_BOUNDED_REPLAY": "1",
            "WORLD_SIZE": str(role_size),
            "REMOTE_RPC_SERVER_IP": "localhost",
        }
        # Each role owns half of the cards reserved by the smoke macro.
        common_args = self.server_args().replace(
            f"--world_size {2 * role_size}", f"--world_size {role_size}"
        )
        for role, port, peer, devices, args in (
            (
                "prefill",
                prefill_port,
                decode_port,
                gpu_ids[:role_size],
                "--role_type PREFILL --enable_cuda_graph 0 --cp_rotate_method ALL_GATHER",
            ),
            (
                "decode",
                decode_port,
                prefill_port,
                gpu_ids[role_size : 2 * role_size],
                "--role_type DECODE --enable_cuda_graph 1 --decode_capture_config 1,2,4 --cp_rotate_method PREFILL_CP"
                f" --tp_size {role_size // self.decode_dp_size} --dp_size {self.decode_dp_size}",
            ),
        ):
            manager = MagaServerManager(
                env_args={
                    **common_env,
                    **(self.decode_env if role == "decode" else {}),
                    "REMOTE_SERVER_PORT": peer,
                    "MODEL_SERVICE_CONFIG": route.model_dump_json(),
                },
                device_ids=devices,
                port=port,
                role_name=f"deepseek_v41_{role}_contract",
                smoke_args_str=f"{common_args} {args}",
            )
            self.addCleanup(manager.stop_server)
            if role == "prefill":
                self.server = manager
            else:
                self.graph_server = manager
        # Use the same independent server lifecycle and endpoint routing as
        # PdSeperationCaseRunner. Register cleanup before parallel startup so
        # failures and assertion errors always stop both processes.
        with ThreadPoolExecutor(max_workers=2) as executor:
            starts = [
                executor.submit(
                    manager.start_server,
                    model_path=self.model_path,
                    model_type="deepseek_v41",
                    timeout=3600,
                )
                for manager in (self.server, self.graph_server)
            ]
            for result in starts:
                self.assertTrue(result.result())

    def _long_prefix_reuse_checks(self, prompt):
        # Fresh SWA uses BF16 while a reused prefix uses MXFP8-dequantized KV.
        # Independent cache-format/attention references validate those values;
        # bounded replay does not promise cross-path token equality. Each path
        # must reproduce its complete output and observed generation logits.
        baseline = self.request("long_uncached", prompt, False)
        self.assertEqual(baseline["aux_info"][self.reuse_field], 0)
        cold = self.request("long_cache_fill", prompt, True)
        self.assert_same(baseline, cold)
        self.assertEqual(cold["aux_info"][self.reuse_field], 0)
        repeated = self.request("long_cache_hit", prompt, True)
        second = self.request("long_second_cache_hit", prompt, True)
        self.assertGreaterEqual(repeated["aux_info"][self.reuse_field], 256)
        self.assertEqual(
            repeated["aux_info"][self.reuse_field],
            second["aux_info"][self.reuse_field],
        )
        self.assert_same(repeated, second)
        bypass = self.request("populated_cache_bypass", prompt, False)
        self.assert_same(baseline, bypass)
        self.assertEqual(bypass["aux_info"][self.reuse_field], 0)
        self.assert_decode_graph_replayed_and_record_coverage()

    def test_graph_engram_and_prefix_reuse(self):
        super().test_graph_engram_and_prefix_reuse()
        prefill_log = Path(self.server.log_file_path).read_text(errors="replace")
        compactions = re.findall(
            rf"V4.1 CED compacted: bounded=True cp={self.prefill_cp_size} rows=(\d+)->(\d+)",
            prefill_log,
        )
        self.assertTrue(
            any(int(before) > int(after) for before, after in compactions),
            f"No actual bounded CED row reduction observed on CP{self.prefill_cp_size} prefill",
        )
        # This request enters at prefill, so only decode is selected by the router.
        self.assert_streaming_cache_timing(required_roles=("DECODE",))

    def assert_streaming_cache_timing(self, *, required_roles=("PREFILL", "DECODE")):
        query = {
            "prompt": self.short_prompt,
            "yield_generator": True,
            "generate_config": {
                "can_use_pd_separation": True,
                "reuse_cache": False,
                "min_new_tokens": 8,
                "max_new_tokens": 8,
                "top_k": 1,
            },
        }

        def collect_frames(artifact):
            response = self.session.post(
                f"http://127.0.0.1:{self.server.port}/", json=query, timeout=600
            )
            (self.output_dir / artifact).write_text(response.text)
            response.raise_for_status()
            frames = []
            for line in response.text.splitlines():
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data.lower() == "[done]":
                        break
                    frames.append(json.loads(data))
            return frames

        # Omitting aux_info exercises the existing full-response default.
        frames = collect_frames("cache_timing.sse")
        check_pd_cache_timing_stream(frames)
        prefill = frames[0]["aux_info"]
        self.assertEqual(prefill["prefill_batch"]["batch_size"], 1)
        self.assertEqual(prefill["prefill_batch"]["input_tokens"], prefill["input_len"])
        aux = frames[-1]["aux_info"]
        required_fields = {
            "cost_time",
            "iter_count",
            "prefix_len",
            "input_len",
            "output_len",
            "pd_sep",
            "role_addrs",
            "aux_string",
            "cache_timing",
            "decode_cache_timing",
            "pd_cache_load_time_us",
        }
        self.assertEqual(
            required_fields - aux.keys(), set(), "Missing final aux_info fields"
        )
        self.assertEqual(aux["output_len"], query["generate_config"]["max_new_tokens"])
        self.assertIsInstance(aux["aux_string"], str)
        self.assertLessEqual(
            set(required_roles), {addr["role"] for addr in aux["role_addrs"]}
        )

        query["generate_config"]["aux_info"] = False
        basic = collect_frames("basic_aux_info.sse")
        self.assertGreaterEqual(len(basic), 2)
        self.assertTrue(basic[-1]["finished"])
        previous_len = 0
        for i, frame in enumerate(basic):
            row = frame["aux_info"]
            fields = {
                "input_len",
                "output_len",
                "step_output_len",
                "reuse_len",
                "cache_timing",
            }
            if i == 0:
                fields.add("prefill_batch")
                check_prefill_batch(row, single_request=True)
            self.assertEqual(set(row), fields)
            check_cache_timing(row, expect_decode=False)
            self.assertEqual(row["cache_timing"], basic[0]["aux_info"]["cache_timing"])
            self.assertEqual(row["input_len"], prefill["input_len"])
            self.assertEqual(row["reuse_len"], 0)
            self.assertEqual(row["output_len"] - previous_len, row["step_output_len"])
            previous_len = row["output_len"]
        self.assertEqual(previous_len, query["generate_config"]["max_new_tokens"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
