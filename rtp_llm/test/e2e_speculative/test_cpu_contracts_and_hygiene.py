"""Pure-CPU contracts, synthetic checkpoint schema, and R4/F13 hygiene tests.

Runs strictly on CPU workers (env GPU_COUNT="0", zero compute_ops imports,
zero silent skipTest).
"""

from __future__ import annotations

import ast
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List

import rtp_llm
from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_args import ModelArgs
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import PyEnvConfigs, SpeculativeExecutionConfig
from rtp_llm.ops import RoleType, SpeculativeType
from rtp_llm.test.e2e_speculative import synth_checkpoints as sc
from safetensors import safe_open
from safetensors.torch import save_file


def _find_runfiles_so(name_substr: str) -> Path:
    rtp_root = Path(rtp_llm.__file__).resolve().parent
    candidates = sorted(
        p for p in rtp_root.rglob("*.so*") if name_substr in p.name and p.is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f"Expected compiled library matching {name_substr!r} under {rtp_root}"
        )
    return candidates[0]


class CpuContractsAndHygieneTest(unittest.TestCase):
    def test_no_cuda_compute_ops_imported_on_cpu(self) -> None:
        self.assertNotIn("rtp_llm.ops.compute_ops", sys.modules)
        self.assertNotIn("librtp_compute_ops", sys.modules)

    def test_speculative_and_role_enums_cpu_accessible(self) -> None:
        expected_sp = {
            "SP_TYPE_NONE": SpeculativeType.NONE,
            "SP_TYPE_MTP": SpeculativeType.MTP,
            "SP_TYPE_EAGLE": SpeculativeType.EAGLE,
            "SP_TYPE_EAGLE3": SpeculativeType.EAGLE3,
            "SP_TYPE_DSPARK": SpeculativeType.DSPARK,
            "SP_TYPE_DFLASH": SpeculativeType.DFLASH,
        }
        self.assertEqual(len(set(expected_sp.values())), len(expected_sp))
        self.assertNotEqual(RoleType.PDFUSION, RoleType.PREFILL)
        self.assertNotEqual(RoleType.PREFILL, RoleType.DECODE)

        sp_cfg = SpeculativeExecutionConfig()
        sp_cfg.type = SpeculativeType.MTP
        sp_cfg.gen_num_per_cycle = 3
        self.assertEqual(sp_cfg.gen_num_per_cycle, 3)

        mc = ModelConfig()
        mc.vocab_size = 128
        mc.hidden_size = 64
        mc.is_mtp = True
        self.assertTrue(mc.is_mtp)

    def test_synthetic_safetensors_roundtrip_and_preexisting_builders_schema(
        self,
    ) -> None:
        import torch

        with tempfile.TemporaryDirectory(prefix="e2e_cpu_ckpt_") as tmpdir:
            root = Path(tmpdir)
            cfg = {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "hidden_size": 64,
                "vocab_size": 128,
                "num_hidden_layers": 2,
                "torch_dtype": "bfloat16",
            }
            (root / "config.json").write_text(json.dumps(cfg))
            tensors = {
                "model.embed_tokens.weight": torch.zeros(
                    (128, 64), dtype=torch.bfloat16
                ),
                "lm_head.weight": torch.zeros((128, 64), dtype=torch.bfloat16),
            }
            save_file(tensors, str(root / "model.safetensors"))

            loaded_cfg = json.loads((root / "config.json").read_text())
            self.assertEqual(loaded_cfg["hidden_size"], 64)
            with safe_open(
                str(root / "model.safetensors"), framework="pt", device="cpu"
            ) as f:
                self.assertEqual(set(f.keys()), set(tensors.keys()))
                self.assertEqual(tuple(f.get_tensor("lm_head.weight").shape), (128, 64))

        builders = [
            ("qwen2_mtp", lambda: sc.build_toy_qwen2_mtp_pair()),
            (
                "qwen3_dspark",
                lambda: sc.build_qwen3_dspark_or_dflash_pair(variant="qwen3_dspark"),
            ),
            (
                "qwen3_dflash",
                lambda: sc.build_qwen3_dspark_or_dflash_pair(variant="qwen3_dflash"),
            ),
            ("dsv4_mtp", lambda: sc.build_deepseek_v4_pair(variant="mtp")),
            ("dsv4_dspark", lambda: sc.build_deepseek_v4_pair(variant="dspark")),
            ("dsv41_dspark", lambda: sc.build_deepseek_v4_pair(variant="v41_dspark")),
            ("dsv3_mtp", lambda: sc.build_deepseek_v3_mtp_pair()),
            ("qwen_2-mtp", lambda: sc.build_qwen2_mtp_pair(vocab_prune=True)),
            (
                "qwen3_next_mtp",
                lambda: sc.build_qwen3_next_or_qwen35_mtp_pair(
                    variant="qwen3_next_mtp"
                ),
            ),
            (
                "qwen35_moe_mtp",
                lambda: sc.build_qwen3_next_or_qwen35_mtp_pair(
                    variant="qwen35_moe_mtp"
                ),
            ),
            (
                "qwen35_dense_mtp",
                lambda: sc.build_qwen3_next_or_qwen35_mtp_pair(
                    variant="qwen35_dense_mtp"
                ),
            ),
            ("qwen4_exp_mtp", lambda: sc.build_qwen4_exp_mtp_pair()),
            ("glm_5_mtp_A", lambda: sc.build_glm5_mtp_pair(layout="A")),
            ("glm_5_mtp_B", lambda: sc.build_glm5_mtp_pair(layout="B")),
            ("qwen_3_moe_eagle3", lambda: sc.build_qwen3_moe_eagle3_pair()),
        ]
        for label, fn in builders:
            with self.subTest(builder=label):
                pair = fn()
                try:
                    t_cfg = json.loads(
                        (Path(pair.target_dir) / "config.json").read_text()
                    )
                    d_cfg = json.loads(
                        (Path(pair.draft_dir) / "config.json").read_text()
                    )
                    self.assertIsInstance(t_cfg, dict)
                    self.assertIsInstance(d_cfg, dict)
                    self.assertTrue(
                        (Path(pair.target_dir) / "model.safetensors").is_file()
                    )
                    sf_name = (
                        "mtp.safetensors"
                        if (Path(pair.draft_dir) / "mtp.safetensors").is_file()
                        else "model.safetensors"
                    )
                    draft_sf = Path(pair.draft_dir) / sf_name
                    self.assertTrue(draft_sf.is_file(), f"Missing {draft_sf}")
                    with safe_open(str(draft_sf), framework="pt", device="cpu") as f:
                        self.assertGreater(len(list(f.keys())), 3)
                finally:
                    pair.cleanup()

    def test_e2e_speculative_dir_has_zero_os_environ_or_internal_leaks(self) -> None:
        e2e_dir = Path(__file__).resolve().parent
        self.assertTrue(e2e_dir.is_dir())
        py_files = sorted(e2e_dir.glob("*.py"))
        self.assertGreaterEqual(
            len(py_files),
            10,
            f"Expected >= 10 Python files in e2e_speculative runfiles, found {len(py_files)}",
        )
        banned_internal = "internal" + "_source"
        banned_py_env = re.compile(r"\bos\." + r"environ\b|\bos\." + r"getenv\b")
        banned_cc_env = re.compile(r"\bstd::" + r"getenv\b|\bgetenv\(")
        for py_file in py_files:
            text = py_file.read_text(encoding="utf-8")
            ast.parse(text, filename=str(py_file))
            self.assertNotIn(
                banned_internal,
                text,
                f"internal reference found in {py_file.name}",
            )
            self.assertIsNone(
                banned_py_env.search(text),
                f"naked env read found in {py_file.name}",
            )
        cc_file = e2e_dir / "e2e_speculative_harness.cc"
        self.assertTrue(
            cc_file.is_file(),
            f"Expected {cc_file.name} in CPU test runfiles data",
        )
        cc_text = cc_file.read_text(encoding="utf-8")
        self.assertNotIn(banned_internal, cc_text)
        self.assertIsNone(banned_cc_env.search(cc_text))

    def test_cpu_runfiles_config_utils_and_ops_hygiene(self) -> None:
        rtp_root = Path(rtp_llm.__file__).resolve().parent
        checked: List[Path] = []
        allowed_plugin_loaders = {
            "utils/import_util.py",
            "utils/backend_registry.py",
        }
        banned_import_re = re.compile(
            r"(?:^|\s)(?:from|import)\s+internal" + r"_source\b"
        )
        for subdir in ("config", "utils", "ops"):
            sub_path = rtp_root / subdir
            self.assertTrue(sub_path.is_dir(), f"Missing {sub_path} in CPU runfiles")
            for py_file in sorted(sub_path.rglob("*.py")):
                text = py_file.read_text(encoding="utf-8")
                ast.parse(text, filename=str(py_file))
                rel = str(py_file.relative_to(rtp_root))
                self.assertIsNone(
                    banned_import_re.search(text),
                    f"direct internal import leak in {rel}",
                )
                if rel not in allowed_plugin_loaders:
                    self.assertNotIn(
                        "internal" + "_source",
                        text,
                        f"internal leak in {rel}",
                    )
                checked.append(py_file)
        self.assertGreaterEqual(len(checked), 15)

    def test_cpu_config_defaults_and_suite_hygiene(self) -> None:
        # 1. Verify zero-arg ModelArgs and PyEnvConfigs/EngineConfig CPU propagation
        args = ModelArgs()
        args.model_type = "deepseek_v4"
        args.ckpt_path = "nonexistent_schema_check"
        self.assertEqual(args.model_type, "deepseek_v4")

        py_env = PyEnvConfigs()
        self.assertEqual(py_env.sp_config.type, SpeculativeType.NONE)
        self.assertEqual(py_env.sp_config.gen_num_per_cycle, 1)
        self.assertEqual(py_env.sp_config.model_type, "")
        py_env.sp_config.type = SpeculativeType.DSPARK
        py_env.sp_config.model_type = "deepseek_v4_dspark"
        py_env.sp_config.gen_num_per_cycle = 3
        py_env.sp_config.sp_dspark_mask_token_id = 100
        py_env.kv_cache_config = KVCacheConfig()
        py_env.kv_cache_config.test_block_num = 16
        ec = EngineConfig.create(py_env)
        self.assertEqual(ec.sp_config.type, SpeculativeType.DSPARK)
        self.assertEqual(ec.sp_config.gen_num_per_cycle, 3)
        self.assertEqual(ec.sp_config.sp_dspark_mask_token_id, 100)

        # 2. Verify e2e_speculative suite has 0 skipTest calls and 0 ModelArgs with args/kwargs
        e2e_dir = Path(__file__).resolve().parent
        for py_file in sorted(e2e_dir.glob("test_*.py")):
            text = py_file.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(py_file))
            for node in ast.walk(tree):
                if type(node) is ast.Call:
                    func = node.func
                    if (
                        type(func) is ast.Name
                        and func.id == "ModelArgs"
                        and (node.args or node.keywords)
                    ):
                        self.fail(
                            f"Invalid ModelArgs call with args in {py_file.name}:{node.lineno}"
                        )
                    if type(func) is ast.Attribute and func.attr in (
                        "skipTest",
                        "skip",
                        "skipIf",
                        "skipUnless",
                    ):
                        self.fail(
                            f"Forbidden test skip call {func.attr!r} in {py_file.name}:{node.lineno}"
                        )

    def test_cpu_config_modules_and_mtp_defaults(self) -> None:
        mc = ModelConfig()
        _ = (
            mc.is_mtp,
            mc.hc_mult,
            mc.mtp_layer_offset,
            mc.reverse_e_h_norm,
            mc.dspark_noise_token_id,
            mc.dspark_target_layer_ids,
            mc.dspark_markov_rank,
            mc.dspark_sample_from_anchor,
        )

        sp = SpeculativeExecutionConfig()
        _ = (
            sp.type,
            sp.gen_num_per_cycle,
            sp.sp_dspark_mask_token_id,
            sp.model_type,
        )

    def test_e2e_speculative_has_no_vendored_oss_kernels_or_load_inline(self) -> None:
        e2e_dir = Path(__file__).resolve().parent
        for py_file in sorted(e2e_dir.glob("*.py")):
            if py_file.name == Path(__file__).name:
                continue
            text = py_file.read_text(encoding="utf-8")
            self.assertNotIn(
                "triton.jit", text, f"vendored triton kernel in {py_file.name}"
            )
            self.assertNotIn(
                "load_inline", text, f"inline JIT kernel in {py_file.name}"
            )
        cc_text = (e2e_dir / "e2e_speculative_harness.cc").read_text(encoding="utf-8")
        self.assertNotIn("__global__", cc_text, "vendored CUDA kernel in harness")


if __name__ == "__main__":
    unittest.main()
