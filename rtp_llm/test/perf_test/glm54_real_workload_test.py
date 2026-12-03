"""CPU contracts for auditable real-request performance inputs."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rtp_llm.test.perf_test.glm54_real_workload import normalize_prompt, prepare, sha256


class ByteTokenizer:
    # Byte tokens deliberately expose boundaries inside UTF-8 characters.
    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))

    def decode(self, tokens, **kwargs):
        return bytes(tokens).decode("utf-8", errors="replace")


class RealWorkloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tokenizer = ByteTokenizer()

    def source(self, name, prompts):
        path = self.root / name
        rows = [
            {
                "prompt": p,
                "input_ids": self.tokenizer.encode(p),
                "source_request": {
                    "messages": [
                        {"role": "user", "content": "中文语境"},
                        {"role": "user", "content": "保留最后的问题"},
                    ]
                },
            }
            for p in prompts
        ]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return path

    def test_normalization_preserves_original_task_and_exact_length(self):
        prompt = "<user>\n原始上下文\n<assistant>\n最终问题"
        text, ids = normalize_prompt(prompt, "中文语境", self.tokenizer, 2048, "test")
        self.assertEqual(len(ids), 2048)
        self.assertEqual(ids, self.tokenizer.encode(text))
        self.assertTrue(text.endswith("\n" + prompt.partition("\n")[2]))

    def test_never_truncates_oversized_original_request(self):
        with self.assertRaisesRegex(ValueError, "does not truncate"):
            normalize_prompt(
                "user\n" + "x" * 3000, "context", self.tokenizer, 2048, "test"
            )

    def test_unique_requests_keep_provenance_and_integrity(self):
        first = self.source("a.jsonl", ["user\nquestion one", "user\nquestion two"])
        second = self.source("b.jsonl", ["user\nquestion one"])
        output = self.root / "result"
        manifest = prepare([first, second], self.tokenizer, 2048, 1536, output)
        rows = [
            json.loads(line)
            for line in (output / "requests.jsonl").read_text().splitlines()
        ]
        self.assertEqual(manifest["count"], 2)
        self.assertEqual(manifest["requests_sha256"], sha256(output / "requests.jsonl"))
        self.assertEqual([r["source_line"] for r in rows], [1, 2])
        self.assertTrue(all(r["source_file_sha256"] == sha256(first) for r in rows))
        self.assertTrue(all(r["original_suffix_preserved"] for r in rows))
        self.assertTrue(manifest["cache_hit_ratio_requires_runtime_verification"])
        with self.assertRaises(FileExistsError):
            prepare([first], self.tokenizer, 2048, 1536, output)

    def test_source_change_cannot_mislabel_new_rows_with_old_digest(self):
        source = self.source("changing.jsonl", ["user\noriginal"])
        replacement = self.source("new.jsonl", ["user\noriginal", "user\nnew"])
        original = source.read_bytes()
        changed = replacement.read_bytes()
        read_bytes = Path.read_bytes

        def read_then_replace(path):
            data = read_bytes(path)
            if path == source:
                path.write_bytes(changed)
            return data

        output = self.root / "snapshot"
        with patch.object(Path, "read_bytes", read_then_replace):
            manifest = prepare([source], self.tokenizer, 2048, 1536, output)
        self.assertEqual(manifest["count"], 1)
        expected = hashlib.sha256(original).hexdigest()
        self.assertEqual(manifest["sources"][0]["sha256"], expected)
        rows = [
            json.loads(line)
            for line in (output / "requests.jsonl").read_text().splitlines()
        ]
        self.assertEqual(rows[0]["source_file_sha256"], expected)
        self.assertNotEqual(sha256(source), expected)

    def test_utf8_warmup_stays_in_same_reusable_page(self):
        source = self.source(
            "utf8.jsonl", ["u" * n + "\n原始问题" for n in range(1, 5)]
        )
        output = self.root / "utf8"
        prepare([source], self.tokenizer, 2048, 1536, output)
        rows = [
            json.loads(line)
            for line in (output / "requests.jsonl").read_text().splitlines()
        ]
        self.assertTrue(any(r["warmup_input_tokens"] > 1536 for r in rows))
        for row in rows:
            full = self.tokenizer.encode(row["prompt"])
            warm = self.tokenizer.encode(row["prefix"])
            self.assertEqual(warm, full[: row["warmup_input_tokens"]])
            self.assertEqual((len(warm) + 1) // 64 * 64, 1536)

    def test_rejects_unaligned_and_invalid_prefix(self):
        for prefix in (0, -512, 64, 2048, 2560):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                prepare([], self.tokenizer, 2048, prefix, self.root / str(prefix))

    def test_empty_dataset_is_not_a_valid_benchmark(self):
        with self.assertRaisesRegex(ValueError, "no usable real requests"):
            prepare([], self.tokenizer, 2048, 1536, self.root / "empty")


if __name__ == "__main__":
    unittest.main()
