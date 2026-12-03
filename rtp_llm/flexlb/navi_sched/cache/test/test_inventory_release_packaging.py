"""Guard the reviewed native source boundary before a release can be built."""
import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'packaging/build_incremental_inventory_release.py'
spec = importlib.util.spec_from_file_location('inventory_release', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class InventoryReleaseBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.baseline = {name: 'old' for name in [
            'common/Metrics.cpp', 'common/Metrics.h', 'graph/Runtime.cpp',
            'common/Protocol.cpp', 'storage/MemoryStore.cpp', 'BUILD']}
        self.candidate = dict(self.baseline)
        for name in ['common/Metrics.cpp', 'common/Metrics.h', 'graph/Runtime.cpp']:
            self.candidate[name] = 'new'

    def test_accepts_reviewed_complete_native_patch(self):
        self.assertEqual(['common/Metrics.cpp', 'common/Metrics.h', 'graph/Runtime.cpp'],
                         module.reviewed_inventory_changes(self.candidate, self.baseline))

    def test_rejects_missing_runtime_or_header_rebuild_input(self):
        for name in ['common/Metrics.h', 'graph/Runtime.cpp']:
            with self.subTest(name=name):
                incomplete = dict(self.candidate, **{name: 'old'})
                with self.assertRaises(AssertionError):
                    module.reviewed_inventory_changes(incomplete, self.baseline)

    def test_rejects_unreviewed_wire_storage_and_build_changes(self):
        for name in ['common/Protocol.cpp', 'storage/MemoryStore.cpp', 'BUILD']:
            with self.subTest(name=name):
                extra = dict(self.candidate, **{name: 'new'})
                with self.assertRaises(AssertionError):
                    module.reviewed_inventory_changes(extra, self.baseline)

    def test_rejects_added_or_removed_native_source(self):
        for candidate in [dict(self.candidate, extra='new'),
                          {k: v for k, v in self.candidate.items() if k != 'BUILD'}]:
            with self.assertRaises(AssertionError):
                module.reviewed_inventory_changes(candidate, self.baseline)


if __name__ == '__main__':
    unittest.main()
