"""Reject stale or unpatched native binaries before producing a release wheel."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("cache_build_wheel", ROOT / "packaging/build_wheel.py")
BUILD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD)


class NativeProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.native = Path(self.directory.name) / "_navi_sched_cache_core.so"
        self.native.write_bytes(b"distinct native build fixture")
        self.manifest = self.native.with_name("_native_build.json")
        required = json.loads((ROOT / "packaging/patches/kmonitor-graceful-shutdown-20261203.json").read_text())
        self.info = dict(format_version=1, native_core=self.native.name,
                         native_core_sha256=hashlib.sha256(self.native.read_bytes()).hexdigest(),
                         generic_sdk_revision=required["upstream_revision"],
                         generic_sdk_patched_files=required["files"],
                         kmonitor_shutdown_patch_sha256=required["patch_sha256"],
                         cache_native_sources=BUILD.native_sources(ROOT))

    def validate(self):
        self.manifest.write_text(json.dumps(self.info))
        return BUILD.validate_native_build(self.native, self.manifest, ROOT)

    def test_matching_build_is_accepted(self):
        self.assertEqual(self.info, self.validate())

    def test_missing_provenance_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "provenance is required"):
            BUILD.validate_native_build(self.native, self.manifest, ROOT)

    def test_different_binary_is_rejected(self):
        self.native.write_bytes(b"older unpatched binary")
        with self.assertRaisesRegex(ValueError, "core does not match"):
            self.validate()

    def test_unpatched_dependency_is_rejected(self):
        self.info.pop("kmonitor_shutdown_patch_sha256")
        with self.assertRaisesRegex(ValueError, "required KMonitor"):
            self.validate()

    def test_other_dependency_revision_is_rejected(self):
        self.info["generic_sdk_revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "required KMonitor"):
            self.validate()

    def test_missing_source_inventory_is_rejected(self):
        self.info.pop("cache_native_sources")
        with self.assertRaisesRegex(ValueError, "sources differ"):
            self.validate()

    def test_native_source_change_is_rejected(self):
        path = next(iter(self.info["cache_native_sources"]))
        self.info["cache_native_sources"][path] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sources differ"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
