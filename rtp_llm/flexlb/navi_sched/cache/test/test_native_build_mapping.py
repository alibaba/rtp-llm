"""Filesystem-only regressions for the canonical native build mapping transaction."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


PACKAGING = Path(__file__).resolve().parents[1] / "packaging"
sys.path.insert(0, str(PACKAGING))
try:
    SPEC = importlib.util.spec_from_file_location("cache_native_build_mapping", PACKAGING / "build_native.py")
    BUILD = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(BUILD)
finally:
    sys.path.pop(0)


class NativeBuildMappingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.module = self.root / "captured-cache"
        self.module.mkdir()
        self.mapping = self.root / "cache"

    def assert_no_backup(self):
        self.assertEqual(list(self.root.glob(".cache-mapping-backup-*")), [])

    def test_absent_mapping_is_removed_after_build(self):
        with BUILD.cache_mapping(self.mapping, self.module):
            self.assertTrue(self.mapping.is_symlink())
            self.assertEqual(self.mapping.resolve(), self.module)
        self.assertFalse(self.mapping.is_symlink())
        self.assert_no_backup()

    def test_different_directory_requires_explicit_replacement(self):
        self.mapping.mkdir()
        marker = self.mapping / "original"
        marker.write_bytes(b"original directory")
        with self.assertRaises(ValueError):
            with BUILD.cache_mapping(self.mapping, self.module):
                self.fail("different mapping must not enter build")
        self.assertEqual(marker.read_bytes(), b"original directory")
        self.assert_no_backup()

    def test_directory_is_restored_after_success(self):
        self.mapping.mkdir()
        (self.mapping / "marker").write_bytes(b"untouched")
        identity = self.mapping.stat().st_ino
        with BUILD.cache_mapping(self.mapping, self.module, replace=True):
            self.assertEqual(self.mapping.resolve(), self.module)
        self.assertFalse(self.mapping.is_symlink())
        self.assertEqual(self.mapping.stat().st_ino, identity)
        self.assertEqual((self.mapping / "marker").read_bytes(), b"untouched")
        self.assert_no_backup()

    def test_symlink_is_restored_after_build_exception(self):
        other = self.root / "other-cache"
        other.mkdir()
        self.mapping.symlink_to("other-cache", target_is_directory=True)
        identity = self.mapping.lstat().st_ino
        with self.assertRaisesRegex(RuntimeError, "controlled build failure"):
            with BUILD.cache_mapping(self.mapping, self.module, replace=True):
                raise RuntimeError("controlled build failure")
        self.assertEqual(self.mapping.readlink(), Path("other-cache"))
        self.assertEqual(self.mapping.lstat().st_ino, identity)
        self.assert_no_backup()

    def test_broken_symlink_is_not_treated_as_absent(self):
        self.mapping.symlink_to("missing-cache")
        with self.assertRaises(ValueError):
            with BUILD.cache_mapping(self.mapping, self.module):
                self.fail("broken mapping requires explicit replacement")
        with BUILD.cache_mapping(self.mapping, self.module, replace=True):
            self.assertEqual(self.mapping.resolve(), self.module)
        self.assertEqual(self.mapping.readlink(), Path("missing-cache"))
        self.assert_no_backup()

    def test_existing_correct_mapping_is_not_replaced(self):
        self.mapping.symlink_to(self.module, target_is_directory=True)
        identity = self.mapping.lstat().st_ino
        with BUILD.cache_mapping(self.mapping, self.module, replace=True):
            self.assertEqual(self.mapping.lstat().st_ino, identity)
        self.assertEqual(self.mapping.lstat().st_ino, identity)
        self.assert_no_backup()

    def test_original_directory_is_restored_if_install_fails(self):
        self.mapping.mkdir()
        (self.mapping / "marker").write_bytes(b"original")
        with mock.patch.object(Path, "symlink_to", side_effect=OSError("controlled install failure")):
            with self.assertRaisesRegex(OSError, "controlled install failure"):
                with BUILD.cache_mapping(self.mapping, self.module, replace=True):
                    self.fail("failed installation must not enter build")
        self.assertEqual((self.mapping / "marker").read_bytes(), b"original")
        self.assert_no_backup()

    def test_unexpected_mapping_is_preserved_instead_of_overwritten(self):
        self.mapping.mkdir()
        (self.mapping / "original").write_bytes(b"preserve for recovery")
        with self.assertRaisesRegex(RuntimeError, "mapping changed"):
            with BUILD.cache_mapping(self.mapping, self.module, replace=True):
                self.mapping.unlink()
                self.mapping.mkdir()
                (self.mapping / "concurrent").write_bytes(b"do not overwrite")
        self.assertEqual((self.mapping / "concurrent").read_bytes(), b"do not overwrite")
        backups = list(self.root.glob(".cache-mapping-backup-*/original/original"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), b"preserve for recovery")


if __name__ == "__main__":
    unittest.main()
