"""Contracts for the actual instance-bound PPU construction providers."""

import ast
import functools
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).parents[1]
PREFIX = "rtp_llm.models_py.modules.dsv4.ppu"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PlatformProviderTest(unittest.TestCase):
    def setUp(self):
        # Keep hardware/math leaves out of the construction-contract test.
        self.stub = patch.dict(sys.modules, {
            "torch": SimpleNamespace(bfloat16=object(), float32=object()),
            "rtp_llm.models_py.kernels.ppu.runtime": SimpleNamespace(PpuStreamPool=Mock()),
            PREFIX + ".attention.attention_contract": SimpleNamespace(
                scheduler_key=Mock(), validate_dual_pool=Mock(), validate_swa_pool=Mock()),
        })
        self.stub.start()
        self.addCleanup(self.stub.stop)
        self.module = load("ppu_contract_provider", ROOT / "ppu_module_provider.py")
        self.manifest = load("ppu_contract_manifest", ROOT / "manifest.py")
        self.mods = patch.dict(sys.modules, {
            PREFIX + ".ppu_module_provider": self.module,
            PREFIX + ".manifest": self.manifest,
        })
        self.mods.start()
        self.addCleanup(self.mods.stop)
        self.decode = load("ppu_contract_decode", ROOT / "ppu_decode_provider.py")

    def test_options_are_owned_and_boolean_parsing_is_strict(self):
        options = {"flag": "yes"}
        provider = self.module.PpuModuleProvider(options)
        options["flag"] = "no"
        self.assertTrue(provider._bool("flag"))
        self.assertFalse(provider._bool("missing"))
        with self.assertRaises(TypeError):
            provider.execution_options["flag"] = "off"
        for value in ("1", "true", "on", "yes", " TRUE "):
            self.assertTrue(self.module.PpuModuleProvider({"flag": value})._bool("flag"))
        for value in ("0", "false", "off", "no"):
            self.assertFalse(self.module.PpuModuleProvider({"flag": value})._bool("flag"))
        with self.assertRaises(ValueError):
            self.module.PpuModuleProvider({"flag": "maybe"})._bool("flag")

    def test_attention_binds_identity_and_rejects_another_instance(self):
        provider = self.module.PpuModuleProvider({})
        ctor = Mock()
        with patch.dict(sys.modules, {PREFIX + ".attention.ppu_fp4_indexer": SimpleNamespace(PpuFP4Attention=ctor)}):
            self.assertIs(provider.build_attention(None, 7), ctor.return_value)
            ctor.assert_called_once_with(7, platform_provider=provider)
            with self.assertRaises(TypeError):
                provider.build_attention(None, platform_provider=object())

    def test_prefill_and_decode_keep_metadata_and_optional_fusion_contracts(self):
        prefill = self.module.PpuModuleProvider({})
        decode = self.decode.PpuDecodeProvider(self.manifest.DECODE_EXECUTION_OPTIONS)
        factory = Mock()
        for provider in (prefill, decode):
            self.assertIs(provider.build_decode_metadata(factory, 3, value=4), factory.return_value)
            factory.assert_called_with(3, value=4)
        self.assertIsNone(prefill.build_mtp_input_fusion(None, None, None, None))
        decode._decode_fusions = False
        self.assertIsNone(decode.build_mtp_input_fusion(None, None, None, None))
        ctor = Mock()
        decode._decode_fusions = True
        with patch.dict(sys.modules, {PREFIX + ".mtp.ppu_mtp_input": SimpleNamespace(PpuMtpInputFusion=ctor)}):
            self.assertIs(decode.build_mtp_input_fusion(1, 2, 3, 4), ctor.return_value)
            ctor.assert_called_once_with(1, 2, 3, 4)

    def test_build_moe_keeps_moe_workspace_out_of_ppu_constructors(self):
        prefill = self.module.PpuModuleProvider({})
        decode = self.decode.PpuDecodeProvider(self.manifest.DECODE_EXECUTION_OPTIONS)
        recorded = {}

        def tp_stub(**kw):
            recorded["tp"] = dict(kw)
            return "ok"

        def ep_stub(**kw):
            recorded.setdefault("ep", []).append(dict(kw))
            return "ok"

        baseline_factory = Mock(return_value="baseline")
        default_factory = functools.partial(baseline_factory, moe_workspace="ws")
        base_kwargs = {"tp_rank": 0, "tp_size": 1, "ep_size": 1, "is_decode_role": False}
        self.assertEqual(default_factory(**base_kwargs), "baseline")
        self.assertEqual(baseline_factory.call_args.kwargs["moe_workspace"], "ws")
        baseline_factory.reset_mock()

        with patch.dict(
            sys.modules,
            {
                PREFIX + ".moe.ppu_tp_moe": SimpleNamespace(PpuTPMoE=tp_stub),
                PREFIX + ".moe.ppu_ep_moe": SimpleNamespace(PpuEPMoE=ep_stub),
                PREFIX + ".moe.ppu_legacy_deepep": SimpleNamespace(PpuLegacyDeepEPStrategy=object),
                PREFIX + ".moe.ppu_deepep_fp4": SimpleNamespace(PpuDeepEPFP4Strategy=object),
            },
        ):
            self.assertEqual(prefill.build_moe(default_factory, **base_kwargs), "ok")
            self.assertNotIn("moe_workspace", recorded["tp"])
            ep_kwargs = dict(base_kwargs, ep_size=8)
            self.assertEqual(prefill.build_moe(default_factory, **ep_kwargs), "ok")
            self.assertEqual(
                decode.build_moe(default_factory, **dict(ep_kwargs, is_decode_role=True)),
                "ok",
            )
            self.assertEqual(len(recorded["ep"]), 2)
            for kw in recorded["ep"]:
                self.assertNotIn("moe_workspace", kw)
            baseline_factory.assert_not_called()

    def test_real_ppu_moe_constructors_reject_moe_workspace_and_match_forwarded_kwargs(self):
        def init_params(rel_path: str, class_name: str) -> tuple[set[str], set[str], bool]:
            tree = ast.parse((ROOT / rel_path).read_text())
            cls_node = next(
                n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
            )
            init_node = next(
                n
                for n in cls_node.body
                if isinstance(n, ast.FunctionDef) and n.name == "__init__"
            )
            pos_args = [a.arg for a in init_node.args.args[1:]]
            kw_args = [a.arg for a in init_node.args.kwonlyargs]
            pos_req_count = len(pos_args) - len(init_node.args.defaults)
            required = set(pos_args[:pos_req_count]) | {
                a.arg
                for a, default in zip(init_node.args.kwonlyargs, init_node.args.kw_defaults)
                if default is None
            }
            return set(pos_args) | set(kw_args), required, init_node.args.kwarg is not None

        def extract_block_moe_kwargs() -> set[str]:
            block_tree = ast.parse((ROOT / "block.py").read_text())
            block_cls = next(
                n for n in block_tree.body if isinstance(n, ast.ClassDef) and n.name == "Block"
            )
            block_init = next(
                n
                for n in block_cls.body
                if isinstance(n, ast.FunctionDef) and n.name == "__init__"
            )
            moe_dict_call = None
            build_moe_call = None
            for node in ast.walk(block_init):
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "moe_kwargs"
                    and isinstance(node.value, ast.Call)
                ):
                    moe_dict_call = node.value
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "build_moe"
                ):
                    build_moe_call = node
            self.assertIsNotNone(moe_dict_call)
            self.assertIsNotNone(build_moe_call)
            unpacked = [
                kw.value.id
                for kw in build_moe_call.keywords
                if kw.arg is None and isinstance(kw.value, ast.Name)
            ]
            self.assertIn("moe_kwargs", unpacked)
            forwarded = {
                kw.arg for kw in moe_dict_call.keywords if kw.arg is not None
            } | {
                kw.arg for kw in build_moe_call.keywords if kw.arg is not None
            }
            return forwarded

        block_moe_kwargs = extract_block_moe_kwargs()
        self.assertIn("tp_rank", block_moe_kwargs)
        self.assertNotIn("moe_workspace", block_moe_kwargs)
        tp_all, tp_req, tp_has_varkw = init_params("moe/ppu_tp_moe.py", "PpuTPMoE")
        ep_all, ep_req, ep_has_varkw = init_params("moe/ppu_ep_moe.py", "PpuEPMoE")
        self.assertFalse(tp_has_varkw)
        self.assertFalse(ep_has_varkw)
        self.assertNotIn("moe_workspace", tp_all)
        self.assertNotIn("moe_workspace", ep_all)

        tp_passed = block_moe_kwargs | {"platform_provider"}
        ep_passed = block_moe_kwargs | {
            "platform_provider",
            "strategy_type",
            "strategy_kwargs",
        }
        self.assertTrue(tp_passed.issubset(tp_all), tp_passed - tp_all)
        self.assertTrue(tp_req.issubset(tp_passed), tp_req - tp_passed)
        self.assertTrue(ep_passed.issubset(ep_all), ep_passed - ep_all)
        self.assertTrue(ep_req.issubset(ep_passed), ep_req - ep_passed)


if __name__ == "__main__":
    unittest.main()
