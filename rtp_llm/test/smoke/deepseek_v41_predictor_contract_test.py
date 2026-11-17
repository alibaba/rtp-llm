"""DSV4.1-Flash norm-predictor top-p pruning contract over P/D separation.

Prefill owns four SM103 x86 cards at TP4/EP4 with ALL_GATHER context parallel
(prefill CP follows TP = 4); decode owns the other four at TP1/DP4/EP4. Both
roles run with ``DSV4_NORM_TOPP=0.75`` and the full contract's feature switches
(``DSV41_CED=1``, ``DSV41_SWA_BOUNDED_REPLAY=1``). Decode also runs DSpARK
speculative decoding with ``gen_num_per_cycle=3``: the draft weights live in
the same release checkpoint (``mtp.*``) and the DSpARK flags ride in
``SMOKE_ARGS`` with the checkpoint path appended here, so both roles share one
draft config. That matters because the KV cache spec folds
``gen_num_per_cycle`` into its state rings: a decode-only draft would load
blocks whose lengths differ from the ones prefill stored.

Decode runs with CUDA graphs enabled: the predictor forks a side stream and
the fused prune(+EPLB map) kernel is captured, so both the DSpARK
target-verify graphs and the replay path prune every batch. The draft model
keeps ``norm_pruning_enabled=False``, so the audit only reflects target
layers. Keep-rate audit only records eager forwards (``.item()`` is illegal
under capture), so decode's audit reflects its graph-warmup batches while
prefill keeps the strict eager audit. Requests enter the prefill frontend and
are routed to decode, so the contract covers pruning determinism over
twenty-one short / long / batched queries, the full contract's prefix-cache
reuse sequence (fill, hit, second hit, bypass), DSpARK acceptance counters,
bounded CED compaction, and the per-layer keep audit. The KD release can
legitimately stop at the first EOS token, so an empty reply is accepted only
for that single-token stop, and such a stop verifies no draft round.
"""

import json
import logging
import math
import os
import re
import shlex
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from transformers import AutoTokenizer

from rtp_llm.server.host_service import EndPoint, GroupEndPoint, ServiceRoute
from rtp_llm.test.utils.device_resource import get_gpu_ids
from rtp_llm.test.utils.maga_server_manager import MagaServerManager

AUDIT_PREFIX = "[DSV4 norm-pruning] calls="
CALLS_RE = re.compile(r"calls=(\d+)")
CUMULATIVE_RE = re.compile(r"cumulative_avg_keep=([0-9.]+)")
PER_LAYER_RE = re.compile(r"L(\d+)=([0-9.]+)")


class DeepSeekV41PredictorContractTest(unittest.TestCase):
    short_prompts = [
        "The capital of France is",
        "The largest planet in the solar system is",
        "Water boils at a temperature of",
        "The author of Hamlet was",
    ]
    batch_prompts = [
        "Give one word for a person who studies stars.",
        "Name a mammal that lives in the ocean and breathes air.",
        "What is the boiling point of water in Celsius at sea level?",
        "Write a single sentence about autumn leaves.",
        "What instrument is used to measure atmospheric pressure?",
        "Name the process by which plants make food from sunlight.",
        "How many sides does a regular hexagon have?",
        "Suggest a title for a story about a lost compass.",
    ]
    prefill_cp_size = 4
    decode_dp_size = 4
    # DSpARK drafts three tokens per decode round (``--gen_num_per_cycle 3``
    # in ``SMOKE_ARGS``); the target then verifies four rows per request, which
    # is why decode captures graph batch sizes 1, 2, 4 and 8.
    # DSpARK verify streams publish acceptance counters instead of cumulative
    # sampling scores, so generation scores are not part of this contract.
    require_generation_scores = False
    # Decode reuse includes the freshly transferred prefill cache; only the
    # prefill's initial reuse measures a hit from an earlier request.
    reuse_field = "prefill_total_reuse_len"

    def setUp(self):
        self.model_path = os.environ.get(
            "CHECKPOINT_PATH", "/mnt/nas1/hf/DeepSeek-V4.1-Flash"
        )
        self.predictor_dir = str(Path(self.model_path).resolve().parent / "predictors")
        self.assertTrue(
            Path(self.predictor_dir, "predictor_config.json").is_file(),
            f"missing predictor_config.json under {self.predictor_dir}",
        )
        raw = json.loads((Path(self.model_path) / "config.json").read_text())
        text = raw.get("text_config", raw)
        self.assertTrue(
            text.get("engram_layer_ids"),
            "This contract must run the V4.1-Flash release",
        )
        self.vocab_size = int(text["vocab_size"])
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True, local_files_only=True
        )
        self.eos_token_id = int(self.tokenizer.eos_token_id)
        self.non_empty = 0
        self.sp_rounds = []
        self.sp_accepted = []
        self.output_dir = Path(os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", "."))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.labels = []
        # Diagnostic override: 0 runs the same contract against the unpruned
        # model so pruning-induced output changes can be told apart from model
        # behavior.
        self.pruning_topp = float(os.environ.get("SMOKE_PRUNING_TOPP", "0.75"))
        self.start_servers()
        # Main initializes alog after the environment level; set the live
        # engine level after readiness so DEBUG lines are emitted.
        for manager in (self.server, self.decode_server):
            level = requests.post(
                f"http://127.0.0.1:{manager.port}/set_log_level",
                json={"log_level": "DEBUG"},
                timeout=10,
            )
            level.raise_for_status()
            self.assertEqual(level.json(), {"status": "ok"})
        self.log_offset = Path(self.server.log_file_path).stat().st_size
        startup = Path(self.server.log_file_path).read_text(errors="replace")
        self.assertIn("DeepSeek V4.1 Engram initialized on layers", startup)
        decode_startup = Path(self.decode_server.log_file_path).read_text(
            errors="replace"
        )
        self.assertIn("DeepSeek V4.1 Engram initialized on layers", decode_startup)
        if self.pruning_topp > 0:
            for role, log in (("prefill", startup), ("decode", decode_startup)):
                self.assertIn(
                    f"[DSV4 norm-pruning] enabled top_p={self.pruning_topp:.3f}",
                    log,
                    f"{role} pruning did not start",
                )
        self.assertIn(
            "capture success for batch size",
            decode_startup,
            "decode must capture CUDA graphs with pruning active",
        )

    def start_servers(self):
        gpu_ids = list(get_gpu_ids())
        role_size = self.prefill_cp_size
        self.assertGreaterEqual(
            len(gpu_ids), 2 * role_size, f"P/D separation needs {2 * role_size} GPUs"
        )
        prefill_port = MagaServerManager.get_free_port()
        decode_port = MagaServerManager.get_free_port()
        route = ServiceRoute(
            service_id="v41_predictor",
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
            "DSV41_SWA_BOUNDED_REPLAY": "1",
            "DSV41_CED": "1",
            "WORLD_SIZE": str(role_size),
            "REMOTE_RPC_SERVER_IP": "localhost",
            "PREFILL_CP_SIZE": str(role_size),
            "PREFILL_CP_KV_CACHE_SHARDED": "1",
        }
        if self.pruning_topp > 0:
            common_env.update(
                {
                    "DSV4_NORM_TOPP": f"{self.pruning_topp}",
                    "DSV4_NORM_PREDICTOR_DIR": self.predictor_dir,
                    "DSV4_NORM_TOPP_AUDIT": "1",
                    # One full 40-layer pass per audit line on either role.
                    "DSV4_NORM_TOPP_AUDIT_INTERVAL": "40",
                }
            )
        # Each role owns half of the cards reserved by the smoke macro.
        common_args = self.server_args().replace(
            f"--world_size {2 * role_size}", f"--world_size {role_size}"
        )
        for role, port, peer, devices, env, args in (
            (
                "prefill",
                prefill_port,
                decode_port,
                gpu_ids[:role_size],
                common_env,
                "--role_type PREFILL --enable_cuda_graph 0 --cp_rotate_method ALL_GATHER",
            ),
            (
                "decode",
                decode_port,
                prefill_port,
                gpu_ids[role_size : 2 * role_size],
                common_env,
                "--role_type DECODE --enable_cuda_graph 1"
                " --cp_rotate_method PREFILL_CP"
                " --decode_capture_config 1,2,4,8"
                f" --tp_size {role_size // self.decode_dp_size}"
                f" --dp_size {self.decode_dp_size}",
            ),
        ):
            manager = MagaServerManager(
                env_args={
                    **env,
                    "REMOTE_SERVER_PORT": peer,
                    "MODEL_SERVICE_CONFIG": route.model_dump_json(),
                },
                device_ids=devices,
                port=port,
                role_name=f"deepseek_v41_{role}_predictor",
                smoke_args_str=f"{common_args} {args}",
            )
            self.addCleanup(manager.stop_server)
            if role == "prefill":
                self.server = manager
            else:
                self.decode_server = manager
        # Register cleanup before parallel startup so failures and assertion
        # errors always stop both processes.
        with ThreadPoolExecutor(max_workers=2) as executor:
            starts = [
                executor.submit(
                    manager.start_server,
                    model_path=self.model_path,
                    model_type="deepseek_v41",
                    timeout=3600,
                )
                for manager in (self.server, self.decode_server)
            ]
            for result in starts:
                self.assertTrue(result.result())

    def server_args(self):
        # The DSpARK flags ride in SMOKE_ARGS, so both roles build the same
        # draft config; only the checkpoint path is resolved here.
        return (
            os.environ["SMOKE_ARGS"]
            + " --sp_checkpoint_path "
            + shlex.quote(self.model_path)
        )

    def request(self, label, prompt, reuse):
        query = {
            "prompt": prompt,
            "generate_config": {
                "max_new_tokens": 24,
                "top_k": 1,
                "top_p": 1.0,
                "random_seed": 42,
                "reuse_cache": reuse,
                "can_use_pd_separation": True,
                "return_input_ids": True,
                "return_output_ids": True,
                "return_cum_log_probs": self.require_generation_scores,
                "aux_info": True,
            },
        }
        # A per-call session keeps concurrent batch requests thread-safe.
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(
                f"http://127.0.0.1:{self.server.port}/", json=query, timeout=1200
            )
        (self.output_dir / (label + ".http.txt")).write_text(response.text)
        response.raise_for_status()
        actual = response.json()
        (self.output_dir / (label + ".json")).write_text(
            json.dumps({"query": query, "actual": actual}, ensure_ascii=False, indent=2)
        )
        self.assertNotIn("error_code", actual)
        self.assertIs(actual.get("finished"), True)
        self.assertIsInstance(actual.get("response"), str)
        tokens = actual["output_ids"]
        self.assertEqual(len(tokens), 1)
        self.assertLessEqual(len(tokens[0]), 24)
        if actual["response"].strip():
            self.assertGreaterEqual(len(tokens[0]), 1)
            self.non_empty += 1
        else:
            # The KD release ends the document at token 1 on some prompts
            # even without pruning; the empty reply is only valid for that
            # single-token EOS stop.
            self.assertEqual(tokens[0], [self.eos_token_id], label)
        self.assertTrue(
            all(type(t) is int and 0 <= t < self.vocab_size for t in tokens[0])
        )
        aux = actual["aux_info"]
        self.assertEqual(len(actual["input_ids"][0]), aux["input_len"])
        self.assertIs(aux.get("pd_sep"), True, f"{label} was not routed P->D")
        self.assertIn(self.reuse_field, aux)
        if self.require_generation_scores:
            probabilities = aux.get("cum_log_probs")
            self.assertTrue(
                probabilities, "Sampler must expose finite generation scores"
            )
            self.assertTrue(
                all(
                    isinstance(x, (int, float)) and math.isfinite(x)
                    for x in probabilities
                )
            )
        self.assert_dspark_progress(label, aux, tokens[0])
        self.labels.append(label)
        return actual

    def assert_dspark_progress(self, label, aux, tokens):
        rounds = aux.get("speculative_draft_rounds")
        accepted = aux.get("speculative_accepted_tokens_per_pos")
        self.assertIsInstance(rounds, int, f"{label}: missing DSpark draft rounds")
        if tokens == [self.eos_token_id] and rounds == 0:
            # The target stopped at its first sampled EOS, so decode never
            # reached a draft/verify round.
            self.assertEqual(accepted, [], f"{label}: stray acceptance counters")
            self.sp_rounds.append(0)
            self.sp_accepted.append(0)
            return
        self.assertGreater(rounds, 0, f"{label}: no DSpark draft/verify round")
        self.assertTrue(accepted, f"{label}: missing DSpark acceptance counters")
        self.assertTrue(
            all(0 <= count <= rounds for count in accepted),
            f"{label}: acceptance counters {accepted} exceed {rounds} rounds",
        )
        self.sp_rounds.append(rounds)
        self.sp_accepted.append(sum(accepted))

    def assert_dspark_contract(self, decode_offset):
        self.assertTrue(
            any(rounds > 1 for rounds in self.sp_rounds),
            "no request exercised repeated DSpark draft/verify rounds",
        )
        self.assertGreater(sum(self.sp_accepted), 0, "DSpark accepted no draft token")
        with open(self.decode_server.log_file_path, "rb") as reader:
            reader.seek(decode_offset)
            runtime = reader.read().decode(errors="replace")
        self.assertRegex(
            runtime,
            r"\[PyWrappedModel\] using CUDA graph forward, is_target_verify=1",
            "DSpARK speculative rounds did not replay a captured CUDA graph",
        )

    def assert_same(self, reference, actual):
        for name in ("input_ids", "output_ids", "response"):
            self.assertEqual(reference[name], actual[name], name)

    def _long_prompt(self):
        # Sharded prefill CP round-robins FULL pages across ranks, so one
        # reusable cache unit is seq_size_per_block * prefill_cp_size = 1024
        # tokens here; a shorter prompt can never match a prefix block.
        records = []
        while True:
            records.append(
                f"Notebook entry {len(records)}: the archive stores books, maps, and letters.\n"
            )
            prefix = "The following notebook records a journey.\n" + "".join(records)
            if len(self.tokenizer.encode(prefix)) >= 1400:
                break
        prompt = prefix + "\nIn a few words, the journey was"
        self.assertLess(len(self.tokenizer.encode(prompt)) + 24, 4096)
        return prompt

    def test_pruning_both_roles_with_batches_and_reuse(self):
        # Only graph replays during the request phase count as DSpARK
        # evidence; capture warmup has already replayed graphs before this.
        decode_offset = Path(self.decode_server.log_file_path).stat().st_size
        for index, prompt in enumerate(self.short_prompts):
            first = self.request(f"short_a_{index}", prompt, False)
            self.assert_same(first, self.request(f"short_b_{index}", prompt, False))
        self.assertEqual(len(self._run_batch()), len(self.batch_prompts))
        prompt = self._long_prompt()
        # Same reuse sequence as the full contract under bounded CED replay:
        # a cold fill stores, the first hit loads, the second hit must
        # reproduce it, and bypassing a populated cache must match the fresh
        # run token-exactly.
        baseline = self.request("long_uncached", prompt, False)
        self.assertEqual(baseline["aux_info"][self.reuse_field], 0)
        filled = self.request("long_cache_fill", prompt, True)
        self.assert_same(baseline, filled)
        self.assertEqual(filled["aux_info"][self.reuse_field], 0)
        hit = self.request("long_cache_hit", prompt, True)
        self.assertGreaterEqual(hit["aux_info"][self.reuse_field], 256)
        second = self.request("long_second_cache_hit", prompt, True)
        self.assertEqual(
            second["aux_info"][self.reuse_field], hit["aux_info"][self.reuse_field]
        )
        self.assert_same(hit, second)
        bypass = self.request("populated_cache_bypass", prompt, False)
        self.assert_same(baseline, bypass)
        self.assertEqual(bypass["aux_info"][self.reuse_field], 0)
        # Cross-geometry token identity is not asserted: top-p pruning drops
        # ~1/3 of the routed contribution at a per-token threshold, and the
        # reused prefix travels as MXFP8-dequantized KV while a fresh SWA
        # prefix is BF16, so ulp-level differences can flip a keep decision
        # and the trajectory.
        self.assertEqual(len(self.labels), 21, self.labels)
        self.assertEqual(len(set(self.labels)), 21)
        # Pruning may flip some prompts to an EOS stop, but it must not
        # collapse generation across the board.
        self.assertGreaterEqual(self.non_empty, 12, "generation collapsed to EOS")
        self.assert_dspark_contract(decode_offset)
        self.assert_pruning_audit()
        self.assert_ced_compaction()

    def _run_batch(self):
        with ThreadPoolExecutor(max_workers=len(self.batch_prompts)) as executor:
            futures = [
                executor.submit(self.request, f"batch_{index}", prompt, False)
                for index, prompt in enumerate(self.batch_prompts)
            ]
            return [future.result() for future in futures]

    def assert_ced_compaction(self):
        prefill_log = Path(self.server.log_file_path).read_text(errors="replace")
        compactions = re.findall(
            rf"V4.1 CED compacted: bounded=True cp={self.prefill_cp_size} rows=(\d+)->(\d+)",
            prefill_log,
        )
        self.assertTrue(
            any(int(before) > int(after) for before, after in compactions),
            f"No actual bounded CED row reduction observed on CP{self.prefill_cp_size} prefill",
        )

    def assert_pruning_audit(self):
        if self.pruning_topp <= 0:
            (self.output_dir / "norm_pruning_audit.json").write_text(
                json.dumps(
                    {
                        "pruning": "disabled",
                        "requests": self.labels,
                        "decode_cuda_graph": True,
                    },
                    indent=2,
                )
            )
            return
        prefill = self._read_audit(
            self.server.log_file_path, self.log_offset, "prefill"
        )
        # 21 queries: 8 sequential short singles, at least one batched forward
        # for the 8 concurrent prompts, and 5 long requests, x 40 layers.
        self.assertGreaterEqual(prefill["calls"], 520, prefill["last"])
        self.assertGreaterEqual(prefill["avg_keep"], 3.5, prefill["last"])
        self.assertLessEqual(prefill["avg_keep"], 5.5, prefill["last"])
        self.assertLess(prefill["avg_keep"], 6.0, prefill["last"])
        self.assertEqual(len(prefill["per_layer"]), 40, prefill["last"])
        for layer_id, value in prefill["per_layer"].items():
            self.assertGreaterEqual(value, 2.0, (layer_id, prefill["last"]))
            self.assertLessEqual(value, 6.0, (layer_id, prefill["last"]))
        # Decode emits its audit lines during graph warmup, before the
        # post-startup offset; captured replays add none, and the role log is
        # truncated per server start, so scan it whole.
        decode = self._read_audit(self.decode_server.log_file_path, 0, "decode")
        # Decode replays captured graphs; the audit only sees the eager graph
        # warmup batches, each covering all 40 layers at least once.
        self.assertGreaterEqual(decode["calls"], 40, decode["last"])
        self.assertGreaterEqual(decode["avg_keep"], 1.0, decode["last"])
        self.assertLessEqual(decode["avg_keep"], 5.5, decode["last"])
        self.assertLess(decode["avg_keep"], 6.0, decode["last"])
        self.assertEqual(len(decode["per_layer"]), 40, decode["last"])
        for layer_id, value in decode["per_layer"].items():
            self.assertGreaterEqual(value, 1.0, (layer_id, decode["last"]))
            self.assertLessEqual(value, 6.0, (layer_id, decode["last"]))
        (self.output_dir / "norm_pruning_audit.json").write_text(
            json.dumps(
                {
                    "prefill": {
                        "audit_lines": prefill["lines"],
                        "calls": prefill["calls"],
                        "cumulative_avg_keep": prefill["avg_keep"],
                        "per_layer_avg_keep": prefill["per_layer"],
                    },
                    "decode": {
                        "audit_lines": decode["lines"],
                        "calls": decode["calls"],
                        "cumulative_avg_keep": decode["avg_keep"],
                        "per_layer_avg_keep": decode["per_layer"],
                    },
                    "requests": self.labels,
                    "decode_cuda_graph": True,
                },
                indent=2,
            )
        )

    def _read_audit(self, log_path, offset, role):
        with open(log_path, "rb") as reader:
            reader.seek(offset)
            runtime = reader.read().decode(errors="replace")
        lines = [line for line in runtime.splitlines() if AUDIT_PREFIX in line]
        self.assertTrue(lines, f"no norm-pruning audit line on the {role} role")
        last = lines[-1]
        calls = CALLS_RE.search(last)
        cumulative = CUMULATIVE_RE.search(last)
        self.assertIsNotNone(calls, last)
        self.assertIsNotNone(cumulative, last)
        return {
            "lines": len(lines),
            "calls": int(calls.group(1)),
            "avg_keep": float(cumulative.group(1)),
            "per_layer": {
                int(layer_id): float(value)
                for layer_id, value in PER_LAYER_RE.findall(last)
            },
            "last": last,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
