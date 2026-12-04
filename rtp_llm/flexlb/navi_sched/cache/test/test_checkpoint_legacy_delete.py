"""Legacy v2 compatibility must not undo an acknowledged object deletion."""
import unittest
from unittest.mock import patch

import test_checkpoint as fixture
from navi_sched.cache import _navi_sched_cache_core as core
from whitemodel.checkpoint.spi import CheckpointNotFoundError, CheckpointStorageError


class LegacyObjectDeleteTest(unittest.TestCase):
    setUpClass = classmethod(fixture.CheckpointTest.setUpClass.__func__)
    tearDownClass = classmethod(fixture.CheckpointTest.tearDownClass.__func__)
    backend = fixture.CheckpointTest.backend

    def test_deleted_legacy_object_stays_missing_after_metadata_index_eviction(self):
        backend = self.backend()
        removed, kept = "legacy-delete/session/removed", "legacy-delete/session/kept"
        root = backend._key(removed)
        frames = backend._frames(removed, b"legacy removed")[1] + backend._frames(kept, b"legacy kept")[1]
        backend._client._append_blocks(root, frames)
        self.assertEqual(b"legacy removed", backend.get(removed))
        self.assertEqual(b"legacy kept", backend.get(kept))
        self.assertEqual(1, backend.delete([removed]))
        with self.assertRaises(CheckpointNotFoundError):
            backend.get(removed)
        # Lose the volatile object index while retaining the legacy flat root.
        # This does not remove the independent leaf-generation deletion fence.
        backend._client._delete(backend._key(removed, metadata=True))
        with self.assertRaises(CheckpointNotFoundError):
            backend.get(removed)
        self.assertEqual(b"legacy kept", backend.get(kept))

    def test_cold_repeated_delete_preserves_siblings_without_legacy_payload_get(self):
        writer = self.backend()
        removed, kept = "legacy-cold/session/removed", "legacy-cold/session/kept"
        root = writer._key(removed)
        frames = writer._frames(removed, b"removed")[1] + writer._frames(kept, b"kept")[1]
        writer._client._append_blocks(root, frames)
        for _ in range(2):
            cold = self.backend()
            original = cold._client._call
            legacy_lists = []

            def call(nodes, requests, timeout):
                for request in requests:
                    if request.key_hash == root.hash():
                        self.assertNotEqual(core._Action.GET, request.action,
                                            "delete downloaded the legacy session")
                        if request.action == core._Action.LIST:
                            legacy_lists.append(request)
                return original(nodes, requests, timeout)

            with patch.object(cold._client, "_call", side_effect=call):
                self.assertEqual(1, cold.delete([removed]))
            self.assertTrue(legacy_lists, "cold delete did not discover the legacy stream")
            cold._client._delete(cold._key(removed, metadata=True))
            reader = self.backend()
            with self.assertRaises(CheckpointNotFoundError):
                reader.get(removed)
            self.assertEqual(b"kept", reader.get(kept))

    def test_v3_delete_does_not_create_or_read_a_legacy_stream(self):
        writer = self.backend()
        removed, kept = "modern-delete/session/removed", "modern-delete/session/kept"
        writer.put(removed, b"modern removed")
        writer.put(kept, b"modern kept")
        cold = self.backend()
        root = cold._key(removed)
        original = cold._client._call

        def call(nodes, requests, timeout):
            for request in requests:
                if request.key_hash == root.hash():
                    # Root-scoped LIST_FILES/DELETE_FILES are the normal v3
                    # directory protocol; only flat payload reads/writes fail.
                    self.assertNotIn(request.action, (core._Action.GET, core._Action.PUT),
                                     "v3 delete read or wrote a legacy flat stream")
            return original(nodes, requests, timeout)

        with patch.object(cold._client, "_call", side_effect=call):
            self.assertEqual(1, cold.delete([removed]))
        self.assertIsNone(cold._client._prime_append_position(root))
        with self.assertRaises(CheckpointNotFoundError):
            cold.get(removed)
        self.assertEqual(b"modern kept", cold.get(kept))

    def test_legacy_tombstone_failure_is_retryable_and_not_acknowledged(self):
        writer = self.backend()
        removed, kept = "legacy-retry/session/removed", "legacy-retry/session/kept"
        root = writer._key(removed)
        writer._client._append_blocks(
            root, writer._frames(removed, b"removed")[1] + writer._frames(kept, b"kept")[1])
        cold = self.backend()
        original = cold._client._append_payloads_impl
        attempts = []

        def append(key, data, payloads):
            if key.hash() == root.hash():
                attempts.append(key.hash())
                raise ConnectionError("isolated legacy append failure")
            return original(key, data, payloads)

        with patch.object(cold._client, "_append_payloads_impl", side_effect=append):
            with self.assertRaises(CheckpointStorageError) as raised:
                cold.delete([removed])
        self.assertTrue(raised.exception.retryable)
        self.assertEqual(2, len(attempts))
        self.assertEqual(b"removed", cold.get(removed))
        self.assertEqual(b"kept", cold.get(kept))
        self.assertEqual(1, cold.delete([removed]))
        cold._client._delete(cold._key(removed, metadata=True))
        with self.assertRaises(CheckpointNotFoundError):
            cold.get(removed)
        self.assertEqual(b"kept", cold.get(kept))


if __name__ == "__main__":
    unittest.main(verbosity=2)
