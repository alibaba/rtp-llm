"""Exercise DSV4 registration through production P/D services."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rtp_llm.ops import cpp_get_block_cache_keys
from rtp_llm.server.host_service import EndPoint, GroupEndPoint, ServiceRoute
from rtp_llm.test.smoke import registration_lifecycle
from rtp_llm.test.smoke.registration_inputs import (
    create_view,
    make_inputs,
    required_writers,
)
from rtp_llm.test.smoke.registration_tree_capture import DeviceTreeCapture
from rtp_llm.test.utils.device_resource import get_gpu_ids
from rtp_llm.test.utils.maga_server_manager import MagaServerManager
from transformers import AutoTokenizer


def service_tool_path():
    ninja = shutil.which("ninja")
    if ninja is None:
        for key in ("TEST_SRCDIR", "RUNFILES_DIR"):
            if root := os.environ.get(key):
                ninja = next(
                    (
                        str(path)
                        for path in Path(root).glob("*ninja*/bin/ninja")
                        if path.is_file() and os.access(path, os.X_OK)
                    ),
                    None,
                )
                if ninja:
                    break
    if ninja is None:
        raise FileNotFoundError("Ninja unavailable in the smoke test toolchain")
    # The service changes its working directory before FlashInfer starts Ninja.
    return str(Path(ninja).absolute().parent) + os.pathsep + os.environ["PATH"]


class RegistrationService(unittest.TestCase):
    probe_file = "registration_writer_probe.py"
    local_prefill = False

    def configure_hooks(self, hooks):
        if self.settings.case == "normal" and self.settings.mask == "111":
            for hook in hooks:
                if (
                    "fp8._swa_kv_insert_triton.quantize_and_insert_k_cache"
                    in hook["target"]
                ):
                    hook["before"] = "runtime_slots"
        return hooks

    def setUp(self):
        self.out = Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = create_view(
            self.settings.model_root, self.settings.mode, Path(tmp.name) / "model"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            self.model, trust_remote_code=True, local_files_only=True
        )
        self.encode = tokenizer.encode
        self.prompts, rules, segments = make_inputs(
            self.encode, self.settings.case == "overlap"
        )
        tail, fork, segment = (i == "1" for i in self.settings.mask)
        self.extra = set(
            ([1555] if tail else [])
            + ([800] if fork else [])
            + (list(segments) if segment else [])
        )
        model = json.loads((self.model / "config.json").read_text())
        self.required = required_writers(
            self.settings.mode,
            model["compress_ratios"],
            model["num_hidden_layers"],
            self.settings.cp,
        )
        self.tags = {row[2] for row in self.required}
        self.page_ids = {}
        self.rules = self.out / "rules.json"
        self.rules.write_text(json.dumps(rules))
        self.capture = None
        self.expected_trees = {}
        (self.out / "variant.json").write_text(
            json.dumps(
                {
                    "mode": self.settings.mode,
                    "cp": self.settings.cp,
                    "mask": self.settings.mask,
                    "case": self.settings.case,
                    "fork": 800,
                    "segments": segments,
                    "tail": 1555,
                    "expected_branch_exact_endpoints": sorted(self.extra),
                }
            )
        )
        self.start_servers()

    def start_servers(self):
        cp = self.settings.cp
        cards = list(get_gpu_ids())
        self.assertGreaterEqual(len(cards), cp + int(not self.local_prefill))
        ports = [MagaServerManager.get_free_port() for _ in range(2)]

        def endpoint(port):
            return EndPoint(
                type="Vipserver", address=f"127.0.0.1:{port}", protocol="http", path="/"
            )

        route = ServiceRoute(
            service_id="v4_registration",
            use_local=True,
            role_endpoints=[
                GroupEndPoint(
                    group="default",
                    prefill_endpoint=endpoint(ports[0]),
                    decode_endpoint=endpoint(ports[1]),
                )
            ],
        )
        env = {
            "PATH": service_tool_path(),
            "LOAD_PYTHON_MODEL": "1",
            "FT_SERVER_TEST": "1",
            "LOG_LEVEL": "INFO",
            "DSV4_CHUNK_TOKENS": "2048",
            "DSV4_USE_MEGA_MOE_SE": "0",
            "DSV4_USE_MEGA_MOE_FUSED": "0",
            "MODEL_SERVICE_CONFIG": route.model_dump_json(),
            "REMOTE_RPC_SERVER_IP": "localhost",
        }
        if self.settings.mode == "dspark":
            env["DSV4_MOE_STRATEGY"] = "mega"
        common = (
            " --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 256 --kernel_seq_size_per_block 128"
            " --max_seq_len 2048 --max_context_batch_size 1 --concurrency_limit 1 --reuse_cache 1"
            " --load_method fastsafetensors --kv_cache_mem_mb 4096 --reserver_runtime_mem_mb 12288"
            " --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --warm_up 0"
            " --enable_device_cache 1 --enable_memory_cache 0 --enable_disk_cache 0 --enable_remote_cache 0"
            " --enable_cuda_graph 0"
        )
        if self.settings.mode != "ordinary":
            common += (
                f" --sp_type {self.settings.mode} --sp_model_type deepseek_v4_{self.settings.mode}"
                f" --sp_act_type BF16 --gen_num_per_cycle 3 --sp_checkpoint_path {self.model}"
            )
        if cp > 1:
            common += f" --prefill_cp_kv_cache_sharded 1 --prefill_cp_size {cp}"
        t, f, s = self.settings.mask
        controls = f" --enable_prefill_partial_tail_reuse {t} --enable_prefill_common_prefix_recovery {f}"
        controls += " --prefill_segment_rules_file=" + (
            str(self.rules) if s == "1" else ""
        )
        fp8 = "rtp_llm.models_py.modules.dsv4.fp8."
        dspark = "rtp_llm.models_py.model_desc.deepseek_v4_dspark_model."
        hooks = []
        if self.settings.mode == "dspark":
            hooks.extend(
                [
                    {
                        "target": dspark + "iter_sparse_save_slots",
                        "replace": "observe_slots",
                    },
                    {
                        "target": dspark + "DeepSeekV4DSparkModel.forward_commit",
                        "before": "commit_started",
                        "after": "commit_finished",
                    },
                    {
                        "target": fp8 + "decode.write_swa.quantize_and_insert_k_cache",
                        "after": "writer_returned",
                    },
                ]
            )
        hooks.extend(
            [
                {
                    "target": "rtp_llm.models_py.modules.dsv4.prefill.forward.forward_layers",
                    "before": "forward_started",
                    "after": "forward_finished",
                },
                {
                    "target": fp8 + "sparse_save.iter_sparse_save_slots",
                    "replace": "observe_slots",
                },
                {
                    "target": fp8 + "sparse_save.iter_sparse_full_kv_slots",
                    "replace": "observe_slots",
                },
                {
                    "target": fp8 + "compressor.run_fused_compress_kv_write",
                    "after": "writer_returned",
                },
                {
                    "target": fp8 + "compressor.run_save_partial_states",
                    "after": "writer_returned",
                },
                {
                    "target": fp8 + "_swa_kv_insert_triton.quantize_and_insert_k_cache",
                    "after": "writer_returned",
                },
                {
                    "target": fp8
                    + "_swa_kv_insert_triton.quantize_and_insert_k_cache_cp_byte_sliced",
                    "after": "writer_returned",
                },
            ]
        )
        cfg = self.out / "hook.json"
        cfg.write_text(
            json.dumps(
                dict(
                    hook_file=str(Path(__file__).with_name(self.probe_file)),
                    evidence=str(self.out),
                    function_hooks=self.configure_hooks(hooks),
                    cp=cp,
                )
            )
        )
        (self.out / "active_request").write_text("startup")
        self.prefill = MagaServerManager(
            env_args={
                **env,
                "WORLD_SIZE": str(cp),
                "REMOTE_SERVER_PORT": ports[1],
                "MOE_STRATEGY": "mega_moe" if cp > 1 else "auto",
                "RTP_HOT_HOOK": "1",
                "RTP_HOT_HOOK_CONFIG": str(cfg),
                "RTP_HOT_HOOK_FILE": str(
                    Path(__file__).with_name(self.probe_file).resolve()
                ),
            },
            port=ports[0],
            role_name="registration_prefill",
            device_ids=cards[:cp],
            smoke_args_str=(
                f"--world_size {cp} --tp_size {cp} --ep_size {cp} --dp_size 1 --role_type PREFILL"
                + (" --cp_rotate_method ALL_GATHER" if cp > 1 else "")
                + common
                + controls
            ),
        )
        roles = [self.prefill]
        if not self.local_prefill:
            self.decode = MagaServerManager(
                env_args={
                    **env,
                    "WORLD_SIZE": "1",
                    "REMOTE_SERVER_PORT": ports[0],
                    "MOE_STRATEGY": "auto",
                },
                port=ports[1],
                role_name="registration_decode",
                device_ids=cards[cp : cp + 1],
                smoke_args_str=(
                    "--world_size 1 --tp_size 1 --ep_size 1 --dp_size 1 --role_type DECODE"
                    + (" --cp_rotate_method PREFILL_CP" if cp > 1 else "")
                    + common
                ),
            )
            roles.append(self.decode)
        for role in roles:
            self.addCleanup(role.stop_server)
        with ThreadPoolExecutor(2) as pool:
            startup = [
                pool.submit(
                    role.start_server,
                    model_type="deepseek_v4",
                    model_path=str(self.model),
                    timeout=1500,
                )
                for role in roles
            ]
            self.assertTrue(all(result.result() for result in startup))

    def post(self, name, path, data):
        url = f"http://127.0.0.1:{self.prefill.port}/{path}"
        argv = [
            "curl",
            "-i",
            "-sS",
            "--noproxy",
            "*",
            "--max-time",
            "900",
            "-H",
            "Content-Type: application/json",
            "-H",
            "Expect:",
            "--data-binary",
            "@-",
            url,
        ]
        (self.out / f"{name}.json").write_text(
            json.dumps({"argv": argv, "request": data})
        )
        response = subprocess.run(
            argv, input=json.dumps(data).encode(), capture_output=True, check=True
        )
        (self.out / f"{name}.http").write_bytes(response.stdout)
        head, body = response.stdout.split(b"\r\n\r\n", 1)
        return int(head.split()[1]), json.loads(body)

    def snapshot(self, name):
        if self.capture and not self.capture.error:
            self.capture.select(name)
        code, status = self.post(
            name + "-tree",
            "cache_status",
            {"latest_cache_version": -2, "need_cache_keys": True},
        )
        self.assertEqual(code, 200, status)
        self.assertEqual(len(status["results"]), 1, status)
        keys = [int(k) for k in status["results"][0]["cache_key_list"]]
        self.assertEqual(
            len(keys), len(set(keys)), "The service returned duplicate tree keys"
        )
        return set(keys)

    def generate(self, name, prompt, *, reuse=True, single_local=False):
        (self.out / "active_request").write_text(name)
        options_for_request = {
            "max_new_tokens": (
                1
                if self.local_prefill or single_local
                else (8 if self.settings.mode != "ordinary" else 2)
            ),
            "ignore_eos": True,
            "top_k": 1,
            "top_p": 1.0,
            "random_seed": 42,
            "reuse_cache": reuse,
            "can_use_pd_separation": True,
            "enable_device_cache": True,
            "enable_memory_cache": False,
            "enable_disk_cache": False,
            "enable_remote_cache": False,
            "return_input_ids": True,
            "return_output_ids": True,
            "aux_info": True,
        }
        code, actual = self.post(
            name, "", {"prompt": prompt, "generate_config": options_for_request}
        )
        self.assertEqual(code, 200, actual)
        self.assertIs(actual["finished"], True)
        self.assertEqual(actual["input_ids"][0], self.encode(prompt))
        self.assertIs(
            actual["aux_info"]["pd_sep"], not (self.local_prefill or single_local)
        )
        self.assertEqual(
            len(actual["output_ids"][0]), options_for_request["max_new_tokens"]
        )
        if self.settings.mode != "ordinary" and not single_local:
            self.assertGreater(actual["aux_info"]["speculative_draft_rounds"], 0)
        return actual

    def records(self, name, rank):
        return [
            json.loads(line)
            for line in (self.out / f"{name}.rank{rank}.jsonl").read_text().splitlines()
        ]

    def prepared_pages(self, name, endpoints):
        events = [
            row
            for row in self.records(name, 0)
            if row["event"] == "forward" and row["producer"] == "target"
        ]
        self.assertEqual(len(events), 1, name)
        pages = {}
        physical = set()
        for row in events[0]["prepared"]:
            pair = row["endpoint"], row["tag"]
            self.assertNotIn(pair, pages)
            address = row["tag"], row["id"]
            self.assertNotIn(
                address,
                physical,
                "different endpoints must own different physical pages",
            )
            physical.add(address)
            pages[pair] = row["id"]
        self.assertEqual(
            set(pages), {(end, tag) for end in endpoints for tag in self.tags}
        )
        return pages

    def check_writers(self, name, endpoints):
        prepared = self.prepared_pages(name, endpoints)
        for rank in range(self.settings.cp):
            rows = self.records(name, rank)
            self.assertTrue(
                any(
                    row["event"] == "forward_returned" and row["producer"] == "target"
                    for row in rows
                )
            )
            observed = Counter()
            for row in rows:
                if row["event"] != "cuda_writer_completed":
                    continue
                identity = row["producer"], row["layer"], row["tag"], row["writer"]
                endpoint = row["endpoint"]
                observed[(endpoint, identity)] += 1
                page = prepared[(endpoint, row["tag"])]
                self.assertEqual(row["block_id"], page, row)
                self.assertEqual(row["count"], row["expected_rows"], row)
                self.assertEqual(
                    row["actual_block_ids"], [page] if row["count"] else [], row
                )
            expected = Counter(
                (end, writer) for end in endpoints for writer in self.required
            )
            self.assertEqual(observed, expected, (rank, name))
        return prepared

    def bind_pages(self, name, actual, endpoints):
        prepared = self.check_writers(name, endpoints)
        for key, end in self.endpoint_keys(actual["input_ids"][0], endpoints).items():
            self.page_ids[key] = {tag: prepared[(end, tag)] for tag in self.tags}

    def expected_keys(self, actual, extras):
        tokens = actual["input_ids"][0]
        stride = 256 * self.settings.cp
        endpoints = set(range(stride, len(tokens) + 1, stride)) | extras
        return set(self.endpoint_keys(tokens, endpoints))

    @staticmethod
    def endpoint_keys(tokens, endpoints):
        hashes = cpp_get_block_cache_keys([[token] for token in tokens], 0)
        return {hashes[point - 1]: point for point in endpoints}

    def check_native_trees(self):
        self.assertIsNone(self.capture.error, self.capture.error)
        for name, expected in self.expected_trees.items():
            path = self.out / f"{name}-device-tree.json"
            self.assertTrue(
                path.is_file(),
                f"missing locked device tree: {name}, see native-debugger.log",
            )
            tree = json.loads(path.read_text())
            self.assertNotIn("error", tree, tree)
            observed = {}
            for node in tree["nodes"]:
                key = node["key"]
                self.assertNotIn(key, observed, node)
                self.assertEqual(node["checkpoint_key"], key, node)
                self.assertTrue(node["edge"] and node["pages"], node)
                by_tag = {page["tag"]: page["id"] for page in node["pages"]}
                self.assertEqual(len(by_tag), len(node["pages"]), node)
                self.assertEqual(by_tag, self.page_ids[key], node)
                for page in node["pages"]:
                    self.assertTrue(
                        page["pool"]
                        and page["in_tree"]
                        and page["id"] >= 0
                        and page["tag"],
                        node,
                    )
                observed[key] = node["endpoint"]
            self.assertEqual(observed, expected, name)

    def test_registration(self):
        source, branch, extension, other_branch = self.prompts
        initial = self.snapshot("initial")
        a = self.generate("source", source)
        source_extras = {1300} if self.settings.mask[0] == "1" else set()
        rows = (self.out / "source.rank0.jsonl").read_text().splitlines()
        writer_pid = next(
            json.loads(line)["pid"]
            for line in rows
            if json.loads(line)["event"] == "forward"
        )
        self.capture = DeviceTreeCapture(self.out, self.prefill.server_pid, writer_pid)
        self.addCleanup(self.capture.close)
        after_a = self.snapshot("source")
        self.assertEqual(after_a, initial | self.expected_keys(a, set()))
        exact_a = self.endpoint_keys(a["input_ids"][0], source_extras)
        self.expected_trees["source"] = exact_a
        self.bind_pages("source", a, source_extras)
        stride = 256 * self.settings.cp
        if self.settings.case == "normal" and self.settings.mask == "111":
            registration_lifecycle.prefill_only(self, branch, after_a, exact_a)
            if self.settings.mode == "dspark":
                # max_new_tokens=1 runs the final DSpARK commit locally on P,
                # without a PD status exchange. The original endpoint is 1300.
                local_prompt = source + " record" * 20
                local_ids = self.encode(local_prompt)
                self.assertEqual(
                    (len(local_ids), local_ids[:1300]), (1320, a["input_ids"][0])
                )
                local = self.generate("local-commit", local_prompt, single_local=True)
                self.assertEqual(local["aux_info"]["local_reuse_len"], 1300)
                self.bind_pages("local-commit", local, {1320})
                self.assertEqual(self.snapshot("local-commit"), after_a)
                exact_a = {**exact_a, **self.endpoint_keys(local_ids, {1320})}
                self.expected_trees["local-commit"] = exact_a
        if self.settings.case == "cancel":
            registration_lifecycle.canceled_writer(self, branch, after_a, exact_a)
        # The canceled source left no branch checkpoint; the verified parent remains usable.
        b = self.generate("branch", branch)
        self.assertEqual(
            b["aux_info"]["prefill_total_reuse_len"], 800 // stride * stride
        )
        self.assertEqual(
            self.snapshot("branch"), after_a | self.expected_keys(b, set())
        )
        self.expected_trees["branch"] = {
            **exact_a,
            **self.endpoint_keys(b["input_ids"][0], self.extra),
        }
        self.bind_pages("branch", b, self.extra)
        c = self.generate("extension", extension)
        self.assertEqual(
            c["aux_info"]["prefill_total_reuse_len"],
            1555 if self.settings.mask[0] == "1" else 1555 // stride * stride,
        )

        self.check_native_trees()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cp", type=int, choices=(1, 2), required=True)
    parser.add_argument("--mode", choices=("ordinary", "mtp", "dspark"), required=True)
    parser.add_argument("--mask", choices=[f"{i:03b}" for i in range(8)], required=True)
    parser.add_argument(
        "--case", choices=("normal", "overlap", "cancel"), default="normal"
    )
    parser.add_argument("--model-root", type=Path, default=Path("/mnt/nas1/hf"))
    RegistrationService.settings = parser.parse_args()
    unittest.main(argv=[__file__])
