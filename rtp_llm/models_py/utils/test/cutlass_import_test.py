import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

# Load this pure helper without importing the model or GPU dependency closure.
spec = importlib.util.spec_from_file_location(
    "cutlass_import_helper", Path(__file__).resolve().parents[1] / "cutlass.py"
)
helper = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, torch=types.SimpleNamespace(version=types.SimpleNamespace(cuda="13.2"))):
    spec.loader.exec_module(helper)


class CutlassImportTest(unittest.TestCase):
    def setUp(self):
        helper._cutlass_dsl_package_paths.cache_clear()
        self.addCleanup(helper._cutlass_dsl_package_paths.cache_clear)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / "base" / "nvidia_cutlass_dsl"
        self.cu13 = Path(self.tmp.name) / "cu13" / "nvidia_cutlass_dsl"
        for root in (self.base, self.cu13):
            (root / "python_packages").mkdir(parents=True)
        package = types.ModuleType("nvidia_cutlass_dsl")
        package.__path__ = [str(self.base), str(self.cu13)]
        modules_patch = patch.dict(sys.modules, nvidia_cutlass_dsl=package)
        modules_patch.start()
        self.addCleanup(modules_patch.stop)
        path_patch = patch.object(sys, "path", sys.path.copy())
        path_patch.start()
        self.addCleanup(path_patch.stop)

    def test_cu13_preferred_over_base_namespace(self):
        dist = Mock()
        dist.locate_file.return_value = self.cu13 / "python_packages"
        with patch.object(helper.metadata, "distribution", return_value=dist) as lookup:
            helper.setup_cutlass_import_path()
        lookup.assert_any_call("nvidia-cutlass-dsl-libs-cu13")
        self.assertEqual(lookup.call_args_list[-1].args, ("nvidia-cutlass-dsl-libs-cu13",))
        self.assertEqual(sys.path[0], str(self.cu13 / "python_packages"))
        self.assertNotIn(str(self.base / "python_packages"), sys.path)

    def test_cu13_dsl_packages_layout_preferred_when_present(self):
        distributions = {}
        for part in ("cu13", "base", "core"):
            pkg = Path(self.tmp.name) / "dsl" / part / "nvidia_cutlass_dsl"
            (pkg / "dsl_packages").mkdir(parents=True)
            distributions[f"nvidia-cutlass-dsl-libs-{part}"] = Mock(
                locate_file=Mock(return_value=pkg)
            )
        overlay = None
        try:
            with patch.object(
                helper.metadata,
                "distribution",
                side_effect=distributions.__getitem__,
            ):
                helper.setup_cutlass_import_path()
                paths, overlay = helper._cutlass_dsl_package_paths("13")
            self.assertEqual(len(paths), 2)
            self.assertIsNotNone(overlay)
            self.assertIn(paths[0], sys.path)
            self.assertNotIn(str(self.base / "python_packages"), sys.path)
        finally:
            helper._cutlass_dsl_package_paths.cache_clear()
            if overlay is not None:
                overlay.cleanup()

    def test_missing_cu13_keeps_base(self):
        with patch.object(
            helper.metadata, "distribution", side_effect=helper.metadata.PackageNotFoundError
        ):
            helper.setup_cutlass_import_path()
        self.assertEqual(sys.path[0], str(self.base / "python_packages"))

    def test_repeated_setup_does_not_duplicate_path(self):
        dist = Mock()
        dist.locate_file.return_value = self.cu13 / "python_packages"
        with patch.object(helper.metadata, "distribution", return_value=dist):
            helper.setup_cutlass_import_path()
            original = sys.path.copy()
            helper.setup_cutlass_import_path()
        self.assertEqual(sys.path, original)
        self.assertEqual(sys.path.count(str(self.cu13 / "python_packages")), 1)


if __name__ == "__main__":
    unittest.main()
