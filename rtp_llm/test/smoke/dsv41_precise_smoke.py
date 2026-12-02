"""Verify V4.1 exact reuse via the CED P/D service, native tree and model inputs."""

import argparse
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from rtp_llm.ops import cpp_get_block_cache_keys
from rtp_llm.test.smoke import deepseek_v41_pd_contract_test as pd
from rtp_llm.test.smoke.registration_inputs import make_inputs
from rtp_llm.test.smoke.registration_tree_capture import DeviceTreeCapture


class PreciseV41Contract(pd.DeepSeekV41PDContractTest):
    def start_servers(self):
        self.capture = None
        self.disk_mounts = []
        self.stems = {
            "fork": "Ferns",
            "before": "Cobalt",
            "after": "Amber",
            "tail": "Rivers",
        }
        self.inputs = {}
        for label, stem in self.stems.items():
            prompts, rules, _ = make_inputs(self.tokenizer.encode, stem=stem)
            self.inputs[label] = prompts[:2]
            if label == "fork":
                self.rules = rules
            else:
                self.assertEqual(self.rules, rules)
        rules_path = self.output_dir / "rules.json"
        rules_path.write_text(json.dumps(self.rules))
        hook = Path(__file__).with_name("dsv41_precise_probe.py")
        config = self.output_dir / "prefill-hook.json"
        config.write_text(
            json.dumps(
                {
                    "hook_file": str(hook),
                    "evidence": str(self.output_dir),
                    "function_hooks": [
                        {
                            "target": "rtp_llm.models_py.model_desc.deepseek_v41_model.DeepSeekV41Model.forward",
                            "before": "cache_namespace",
                        },
                        {
                            "target": "rtp_llm.models_py.model_desc.deepseek_v41_base_model.forward_prefill",
                            "before": "prefill",
                        },
                        {
                            "target": "rtp_llm.models_py.modules.dsv4.fp8.sparse_save.SparseSaveTargets.finish_layer",
                            "after": "finished_layer",
                        },
                    ],
                }
            )
        )
        (self.output_dir / "active_request").write_text("startup")
        tail, fork, segment = self.args.mask
        controls = (
            f" --enable_prefill_partial_tail_reuse {tail}"
            f" --enable_prefill_common_prefix_recovery {fork}"
            f" --prefill_segment_rules_file={rules_path if segment == '1' else ''}"
            " --enable_device_cache 1 --enable_remote_cache 0"
        )
        if self.args.tier != "device":
            controls += (
                " --enable_memory_cache 1 --memory_cache_size_mb 4096"
                " --block_tree_device_evict_low_watermark_ratio 0.0000001"
                " --block_tree_device_evict_high_watermark_ratio 0.0000002"
            )
        if self.args.tier == "disk":
            for _ in range(self.prefill_cp_size):
                mount = Path(self.enter_temp_dir())
                self.disk_mounts.append(mount)
            controls += (
                " --enable_disk_cache 1 --disk_cache_size_mb 8192"
                " --block_tree_memory_evict_low_watermark_ratio 0.0000001"
                " --block_tree_memory_evict_high_watermark_ratio 0.0000002"
                f" --disk_cache_paths {','.join(map(str, self.disk_mounts))}"
            )

        class Manager(pd.MagaServerManager):
            def __init__(self, **kwargs):
                if kwargs["role_name"] == "deepseek_v41_prefill_contract":
                    kwargs["env_args"].update(
                        RTP_HOT_HOOK="1",
                        RTP_HOT_HOOK_CONFIG=str(config),
                        RTP_HOT_HOOK_FILE=str(hook),
                    )
                    kwargs["smoke_args_str"] += controls
                super().__init__(**kwargs)

            def start_server(self, **kwargs):
                return super().start_server(
                    tokenizer_path=kwargs["model_path"], **kwargs
                )

        with patch.object(pd, "MagaServerManager", Manager):
            super().start_servers()

    def enter_temp_dir(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return temp.name

    def request(self, label, prompt, reuse):
        (self.output_dir / "active_request").write_text(label)
        return super().request(label, prompt, reuse)

    def observed_prefix(self, label, response, expected):
        aux = response["aux_info"]
        self.assertEqual(aux[self.reuse_field], expected, (label, aux))
        self.assertEqual(aux["prefill_remote_reuse_len"], 0, label)
        tokens = response["input_ids"][0]
        suffix_size = len(tokens) - expected
        observed = []
        for rank in range(self.prefill_cp_size):
            trace = self.output_dir / f"{label}.v41.rank{rank}.jsonl"
            row = json.loads(trace.read_text().splitlines()[0])
            self.assertEqual(row["prefixes"], [expected], (label, rank))
            self.assertEqual(len(row["shuffle"]), len(row["input_ids"]))
            if row["positions"]:
                self.assertEqual(len(row["shuffle"]), len(row["positions"]))
            # Zigzag indices address the uncached suffix. Padded rows do not
            # correspond to any request token.
            for local, offset in enumerate(row["shuffle"]):
                if 0 <= offset < suffix_size:
                    position = expected + offset
                    self.assertEqual(
                        row["input_ids"][local], tokens[position], (label, rank, local)
                    )
                    if row["positions"]:
                        self.assertEqual(
                            row["positions"][local], position, (label, rank, local)
                        )
                    observed.append(position)
        self.assertEqual(sorted(observed), list(range(expected, len(tokens))), label)

    def snapshot(self, label):
        self.capture.select(label)
        reply = self.session.post(
            f"http://127.0.0.1:{self.server.port}/cache_status",
            json={"latest_cache_version": -2, "need_cache_keys": True},
            timeout=30,
        )
        reply.raise_for_status()
        snapshot = json.loads(
            (self.output_dir / f"{label}-device-tree.json").read_text()
        )
        self.assertNotIn("error", snapshot, snapshot)
        return snapshot["nodes"]

    def checkpoint(self, label, key, expected, active):
        deadline = time.monotonic() + 45
        attempt = 0
        while True:
            nodes = [
                n
                for n in self.snapshot(f"{label}-{attempt}")
                if n["checkpoint_key"] == key
            ]
            if not active:
                self.assertEqual(nodes, [])
                return None
            self.assertEqual(len(nodes), 1, (label, nodes))
            node = nodes[0]
            self.assertEqual(node["endpoint"], expected)
            pages = node["pages"] + node["history"]
            self.assertTrue(pages and all(p["in_tree"] for p in pages))
            if all(p["tier"] == self.args.tier for p in pages):
                return node
            if time.monotonic() >= deadline:
                self.fail(f"checkpoint {key} did not reach {self.args.tier}: {pages}")
            time.sleep(0.25)
            attempt += 1

    def test_precise_reuse(self):
        self.request("cache-config", self.short_prompt, False)
        configs = [
            json.loads(
                (self.output_dir / f"cache-namespace.rank{rank}.json").read_text()
            )
            for rank in range(self.prefill_cp_size)
        ]
        self.assertTrue(all(config == configs[0] for config in configs))
        self.seed = configs[0]["seed"]
        self.min_replay_tokens = configs[0]["min_replay_tokens"]
        self.assertGreater(self.min_replay_tokens, 0)
        tail, fork, segment = (int(bit) for bit in self.args.mask)
        cases = (
            ("fork", 800, fork),
            ("before", 1091, segment),
            ("after", 1092, segment),
            ("tail", 1300, tail),
        )
        for label, endpoint, active in cases:
            if self.args.tier != "device" and label != "tail":
                continue
            with self.subTest(case=label):
                self.exercise(label, endpoint, active)

    def reader_prompt(self, prefix, tokens, divergent_word):
        encode = self.tokenizer.encode
        head = prefix + divergent_word
        target_size = len(tokens) + self.min_replay_tokens
        # Bounded replay must leave the full SWA window for recomputation.
        # Keep the next canonical CP block out of both reader requests.
        stride = 256 * self.prefill_cp_size
        self.assertLess(target_size, (len(tokens) // stride + 1) * stride)
        room = target_size - len(encode(head))
        self.assertGreaterEqual(room, 0)
        reader = head + " book" * room
        reader_ids = encode(reader)
        self.assertEqual(reader_ids[: len(tokens)], tokens)
        self.assertEqual(len(reader_ids) - self.min_replay_tokens, len(tokens))
        return reader

    def exercise(self, label, endpoint, active):
        source, branch = self.inputs[label]
        donor = source if label == "tail" else branch
        prefix = {
            "fork": branch.split(" blue", 1)[0],
            "before": branch.split(" violet", 1)[0],
            "after": branch.split(" violet", 1)[0] + " violet",
            "tail": source,
        }[label]
        encode = self.tokenizer.encode
        tokens = encode(prefix)
        self.assertEqual(len(tokens), endpoint)
        self.assertEqual(encode(donor)[:endpoint], tokens)
        reader = self.reader_prompt(prefix, tokens, " ochre")
        if len(encode(donor)) > endpoint:
            self.assertNotEqual(encode(reader)[endpoint], encode(donor)[endpoint])
        base = endpoint // (256 * self.prefill_cp_size) * (256 * self.prefill_cp_size)
        cold = self.request(label + "-cold", reader, False)
        self.observed_prefix(label + "-cold", cold, 0)
        published = self.request(label + "-source", source, True)
        if self.capture is None:
            trace = self.output_dir / f"{label}-source.v41.rank0.jsonl"
            pid = json.loads(trace.read_text().splitlines()[0])["pid"]
            self.capture = DeviceTreeCapture(
                self.output_dir, self.server.server_pid, pid
            )
            self.addCleanup(self.capture.close)
            self.assertIsNone(self.capture.error, self.capture.error)
        if donor != source:
            published = self.request(label + "-branch", branch, True)
        source_prefix = published["input_ids"][0][:endpoint]
        self.assertEqual(source_prefix, tokens)
        key = cpp_get_block_cache_keys([[token] for token in source_prefix], self.seed)[
            -1
        ]
        origin = self.checkpoint(label + "-published", key, endpoint, active)
        writer = label + ("-source" if donor == source else "-branch")
        for rank in range(self.prefill_cp_size):
            trace = self.output_dir / f"{writer}.v41.rank{rank}.jsonl"
            writes = [json.loads(line) for line in trace.read_text().splitlines()]
            at_endpoint = {
                row["tag"]
                for row in writes
                if row["event"] == "written"
                and any(end == endpoint for _, end, _ in row["rows"])
            }
            self.assertEqual(
                at_endpoint, {p["tag"] for p in origin["pages"]} if active else set()
            )
            if self.args.mask == "000":
                self.assertFalse(any(row["event"] == "written" for row in writes))
        previous = None
        for repeat in range(2 if active else 1):
            name = f"{label}-reader-{repeat}"
            response = self.request(name, reader, True)
            self.observed_prefix(name, response, endpoint if active else base)
            if active:
                aux = response["aux_info"]
                stride = 256 * self.prefill_cp_size
                for tier, field in (
                    ("host", "prefill_memory_reuse_len"),
                    ("disk", "prefill_disk_reuse_len"),
                ):
                    self.assertEqual(
                        aux[field] % stride,
                        endpoint - base if self.args.tier == tier else 0,
                    )
                self.assertEqual(self.checkpoint(name, key, endpoint, True), origin)
                if previous is not None:
                    self.assert_same(previous, response)
                previous = response
        bypass = self.request(label + "-bypass", reader, False)
        self.observed_prefix(label + "-bypass", bypass, 0)
        self.assert_same(cold, bypass)
        if self.args.tier == "disk":
            files = [
                p
                for mount in self.disk_mounts
                for p in mount.rglob("disk_block_pool_block_tree_disk_checkpoint_*.bin")
            ]
            self.assertTrue(
                files, "expected private checkpoint backing files in test-owned mounts"
            )
            for path in files:
                with path.open("r+b") as backing:
                    backing.truncate(0)
            fallback_reader = self.reader_prompt(prefix, tokens, " gold")
            self.assertNotEqual(
                encode(fallback_reader)[endpoint], encode(reader)[endpoint]
            )
            fallback = self.request(label + "-fallback", fallback_reader, True)
            self.observed_prefix(label + "-fallback", fallback, base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask", required=True, choices=[f"{i:03b}" for i in range(8)])
    parser.add_argument("--tier", choices=["device", "host", "disk"], default="device")
    PreciseV41Contract.args = parser.parse_args()
    unittest.main(argv=[__file__, "PreciseV41Contract.test_precise_reuse"])
