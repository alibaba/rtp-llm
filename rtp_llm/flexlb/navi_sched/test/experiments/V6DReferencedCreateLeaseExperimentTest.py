# SPDX-License-Identifier: Apache-2.0
import ast
import hashlib
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from V6DReferencedCreateLeaseExperiment import DISCARD_SOURCE, patch_source

BASE_METHOD = 'async def discard(self, lease_id: str, request_id: str = None) -> List[str]:\n    """Discard unreferenced keys and return the keys physically removed."""\n    lease = self._get_lease(lease_id)\n    if not lease:\n        return []\n\n    request_id = lease.request_id\n    logger.debug(lambda: f"[VineyardPeer.discard] lease_id={lease_id}, request_id={request_id}")\n    self._del_lease(lease_id, request_id)\n\n    if lease.scope == Scope.READ: raise ValueError("Cannot discard read lease")\n\n    all_keys = lease.object_key\n    keys_to_drop = self._filter_safe_keys_for_discard(all_keys)\n\n    if not keys_to_drop:\n        return []\n\n    # Build index mapping for safe keys\n    safe_set = set(keys_to_drop)\n    safe_indices = [i for i, k in enumerate(all_keys) if k in safe_set]\n\n    start = time.time()\n    self.vineyard_server.drop_names(keys_to_drop, request_id)\n    end = time.time()\n    logger.debug(f"[_discard] drop_names cost time: {(end - start) * 1000:.2f} ms, keys nums={len(keys_to_drop)}, request_id={request_id}")\n\n    with self._creating_obj_lock:\n         for key in keys_to_drop:\n             if key in self._local_creating_obj:\n                 del self._local_creating_obj[key]\n             if key in self._remote_creating_obj:\n                 self._remote_creating_obj[key].pop(lease_id, None)\n                 if len(self._remote_creating_obj[key]) == 0:\n                     del self._remote_creating_obj[key]\n\n    # For valid object IDs (if any)\n    start = time.time()\n    ids_to_del = [lease.object_ids[i] for i in safe_indices\n                  if lease.object_ids[i] and hasattr(lease.object_ids[i], "id") and lease.object_ids[i].id != -1]\n    if ids_to_del:\n        self.vineyard_server.del_metadata(ids=ids_to_del, request_id=request_id)\n    end = time.time()\n    logger.debug(f"[_discard] del_metadata cost time: {(end - start) * 1000:.2f} ms, ids nums={len(ids_to_del)}, request_id={request_id}")\n\n    # Delete blobs to free vineyard memory\n    start = time.time()\n    blob_ids_to_del = []\n    for i in safe_indices:\n        if i >= len(lease.blob_ids):\n            continue\n        for blob_id in lease.blob_ids[i]:\n            if blob_id and hasattr(blob_id, "id") and blob_id.id != -1:\n                blob_ids_to_del.append(blob_id)\n    if blob_ids_to_del:\n        logger.debug(lambda: f"[VineyardPeer.discard] Deleting blobs: {blob_ids_to_del}, request_id={request_id}")\n        self.vineyard_server.del_blob(ids=blob_ids_to_del, request_id=request_id)\n    self.record_evictions(len(ids_to_del))\n    end = time.time()\n    logger.debug(f"[_discard] del_blob cost time: {(end - start) * 1000:.2f} ms, blob_ids nums={len(blob_ids_to_del)}, request_id={request_id}")\n    return keys_to_drop'


class PatchSourceTest(unittest.TestCase):
    def fixture(self):
        import textwrap
        return "class VineyardPeer:\n" + textwrap.indent(BASE_METHOD, "    ") + "\n    def untouched(self):\n        return 123\n"

    def test_changes_only_discard(self):
        source = self.fixture()
        result = patch_source(source)
        self.assertIn("return 123", result)
        cls = ast.parse(result).body[0]
        discard = next(n for n in cls.body if n.name == "discard")
        import textwrap
        actual = textwrap.dedent("\n".join(result.splitlines()[discard.lineno-1:discard.end_lineno]))
        self.assertEqual(DISCARD_SOURCE.strip(), actual.strip())

    def test_rejects_unknown_dependency(self):
        with self.assertRaisesRegex(ValueError, "differs from the qualified"):
            patch_source(self.fixture().replace("Discard unreferenced", "Changed unreferenced"))

    def test_rejects_double_application(self):
        with self.assertRaisesRegex(ValueError, "differs from the qualified"):
            patch_source(patch_source(self.fixture()))

    def test_requires_one_target_method(self):
        with self.assertRaisesRegex(ValueError, "Expected one"):
            patch_source("class Other: pass")


if __name__ == "__main__":
    unittest.main()
