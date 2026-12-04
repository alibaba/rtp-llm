"""GB200 CP2/DP2 P/D smoke with CED, DSpark, Engram, verify graph and resident weights."""

import json
import logging
import math
import os
import re
import unittest
import uuid
from pathlib import Path

from rtp_llm.resident_weights import store
from rtp_llm.test.smoke import deepseek_v41_dspark_contract_test as dspark
from rtp_llm.test.smoke import deepseek_v41_pd_contract_test as pd
from rtp_llm.test.smoke.resident_checkpoint_logs import cold_checkpoint_owners

EXPECTED_SLOTS = 8  # 4 GPUs (2 prefill + 2 decode) x 2 roles (target + draft)


class DeepSeekV41FullContractTest(
    dspark.DeepSeekV41DSparkContractTest, pd.DeepSeekV41PDContractTest
):
    prefill_cp_size = 2
    decode_dp_size = 2
    short_prompt = (
        "Write the numbers from one to twenty, separated by commas: one, two,"
    )
    # Main's speculative output reports acceptance, not generation scores.
    # Keep the PD token/text repeatability and CED checks, and the DSpark
    # acceptance and verify-graph checks inherited from the two runners.
    compare_generation_logits = False
    golden_filename = "full_feature_cp2_dp2.json"

    def setUp(self):
        self.store_name = f"ci_dsv41_{uuid.uuid4().hex}"
        previous = os.environ.get("RTP_LLM_RESIDENT_STORE")
        os.environ["RTP_LLM_RESIDENT_STORE"] = self.store_name

        def restore_store_name():
            if previous is None:
                os.environ.pop("RTP_LLM_RESIDENT_STORE", None)
            else:
                os.environ["RTP_LLM_RESIDENT_STORE"] = previous

        self.addCleanup(restore_store_name)
        # Keep the store outside both server process trees. It outlives server restarts,
        # but its owner PID bounds its lifetime if the test is killed before cleanup.
        self.addCleanup(self._stop_store)
        store.ensure_running(self.store_name, owner_pid=os.getpid())
        super().setUp()

    def _stop_store(self):
        try:
            store.stop_store(self.store_name)
        except (OSError, store.StoreError):
            pass

    def _all_role_logs(self) -> str:
        chunks = []
        for manager in (self.server, self.graph_server):
            log_dir = Path(manager.log_file_path).parent
            chunks.extend(
                path.read_text(errors="replace")
                for path in sorted(log_dir.glob("*.log"))
            )
        return "\n".join(chunks)

    def _assert_resident_weights_restart(self, cold_short: dict) -> None:
        # A positive control keeps a missing/renamed load message from silently
        # disabling the warm-start check for either resident owner.
        cold_owners = cold_checkpoint_owners(self._all_role_logs())
        self.assertTrue({"deepseek_v41", "deepseek_v41_dspark"} <= cold_owners, cold_owners)
        slots = dict(store.list_store(self.store_name).slots or {})
        self.assertEqual(len(slots), EXPECTED_SLOTS, sorted(slots))
        for key, summary in slots.items():
            self.assertGreater(summary.total_bytes, 0, key)
            self.assertGreater(summary.allocations, 0, key)

        self.server.stop_server()
        self.graph_server.stop_server()
        self.assertEqual(set(store.list_store(self.store_name).slots or {}), set(slots))

        self.start_servers(role_suffix="_warm")
        for manager in (self.server, self.graph_server):
            level = self.session.post(
                f"http://127.0.0.1:{manager.port}/set_log_level",
                json={"log_level": "DEBUG"},
                timeout=10,
            )
            level.raise_for_status()
        warm_log_offset = Path(self.graph_server.log_file_path).stat().st_size

        warm_logs = self._all_role_logs()
        attached = set(re.findall(r"attached resident weights (\S+):", warm_logs))
        self.assertEqual(
            attached, set(slots), "Not every rank/role attached from store"
        )
        self.assertNotIn("load weights took", warm_logs)
        # The standalone vision tower is not stored in a target/draft slot.
        # Only its own checkpoint reads are allowed on a warm restart.
        unexpected = cold_checkpoint_owners(warm_logs) - {"deepseek_v41_vision"}
        self.assertFalse(unexpected, f"Warm restart read non-vision checkpoints: {unexpected}")
        self.assertIn("DeepSeek V4.1 Engram initialized on layers", warm_logs)
        self.assertIn("capture success for batch size", warm_logs)

        warm_short = self.request("warm_short_uncached", self.short_prompt, False)
        self.assertEqual(warm_short["output_ids"], cold_short["output_ids"])
        self.assertEqual(warm_short["response"], cold_short["response"])
        with Path(self.graph_server.log_file_path).open("rb") as reader:
            reader.seek(warm_log_offset)
            runtime = reader.read().decode(errors="replace")
        self.assertRegex(
            runtime,
            r"\[PyWrappedModel\] using CUDA graph forward, is_target_verify=1, is_prefill=1, graph_bs=1",
        )

        self.server.stop_server()
        self.graph_server.stop_server()
        store.stop_store(self.store_name)
        with self.assertRaises((OSError, store.StoreError)):
            store.list_store(self.store_name)

    def test_graph_engram_and_prefix_reuse(self):
        super().test_graph_engram_and_prefix_reuse()
        actual = {}
        for record in self.observed:
            label = record["label"]
            result = json.loads((self.output_dir / f"{label}.json").read_text())
            actual[label] = {
                "query": result["query"],
                "output_ids": result["actual"]["output_ids"],
                "response": result["actual"]["response"],
                "input_len": record["input_len"],
                "prefill_reuse_len": record["measured_reuse_len"],
            }
        (self.output_dir / "full_feature_golden_actual.json").write_text(
            json.dumps(actual, ensure_ascii=False, indent=2) + "\n"
        )
        if os.environ.get("SAVE_RESPONSE", "False") != "True":
            golden = (
                Path(__file__).parent / "data/model/deepseek_v41" / self.golden_filename
            )
            self.assertEqual(actual, json.loads(golden.read_text()))
        self.assert_openai_logprobs()
        self._assert_resident_weights_restart(actual["short_uncached"])

    def assert_openai_logprobs(self):
        """Exercise token-aligned target logprobs through CP2/DP2 and DSpARK."""
        query = {
            "messages": [
                {"role": "user", "content": "Count from one to ten in English."}
            ],
            "max_tokens": 24,
            "temperature": 0,
            "enable_thinking": False,
            "logprobs": True,
            "top_logprobs": 2,
            "extra_configs": {
                "top_k": 1,
                "random_seed": 42,
                "reuse_cache": False,
                "can_use_pd_separation": True,
            },
        }
        for streaming in (False, True):
            query["stream"] = streaming
            response = self.session.post(
                f"http://127.0.0.1:{self.server.port}/v1/chat/completions",
                json=query,
                stream=streaming,
                timeout=600,
            )
            self.assertEqual(
                response.status_code,
                200,
                response.text if not streaming else response.reason,
            )
            if streaming:
                chunks = []
                for line in response.iter_lines():
                    if not line.startswith(b"data: "):
                        continue
                    payload = line[6:]
                    if payload == b"[DONE]":
                        break
                    chunks.append(json.loads(payload))
                choices = [
                    chunk["choices"][0] for chunk in chunks if chunk.get("choices")
                ]
                content = "".join(
                    choice.get("delta", {}).get("content") or "" for choice in choices
                )
                actual = chunks
            else:
                actual = response.json()
                choices = actual["choices"]
                self.assertEqual(len(choices), 1)
                self.assertTrue(choices[0]["finish_reason"])
                content = choices[0]["message"]["content"]
            records = [
                record
                for choice in choices
                for record in (choice.get("logprobs") or {}).get("content", [])
            ]
            (self.output_dir / f"openai_logprobs_stream_{streaming}.json").write_text(
                json.dumps(
                    {"query": query, "actual": actual}, ensure_ascii=False, indent=2
                )
                + "\n"
            )
            # The frontend terminates OpenAI streams with finish_reason and EOF.
            self.assertTrue(choices)
            self.assertTrue(choices[-1].get("finish_reason"))
            self.assertTrue(content.strip())
            self.assertGreater(
                len(records), 1, "must cover prefill and speculative decode"
            )
            self.assertEqual(
                b"".join(bytes(record["bytes"]) for record in records).decode("utf-8"),
                content,
                "every emitted content token must have exactly one logprob",
            )
            for record in records:
                self.assertTrue(math.isfinite(record["logprob"]))
                self.assertLessEqual(record["logprob"], 1e-5)
                top = record["top_logprobs"]
                self.assertEqual(len(top), query["top_logprobs"])
                scores = [item["logprob"] for item in top]
                self.assertTrue(
                    all(math.isfinite(value) and value <= 1e-5 for value in scores)
                )
                self.assertEqual(scores, sorted(scores, reverse=True))
                self.assertLessEqual(sum(math.exp(value) for value in scores), 1.00001)
                # Equal-score tokens may use different top-k tie ordering.
                self.assertAlmostEqual(record["logprob"], scores[0], places=4)
                self.assertLessEqual(record["logprob"], scores[0] + 1e-5)
                for candidate in top:
                    if candidate["bytes"] == record["bytes"]:
                        self.assertAlmostEqual(
                            candidate["logprob"], record["logprob"], places=4
                        )
            response.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
