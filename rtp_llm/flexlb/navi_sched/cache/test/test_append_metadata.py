"""Metadata append positioning must preserve the native verified-prefix rules."""
import random
import time
import unittest
from unittest.mock import patch

import test_python as cluster_fixture
from navi_sched.cache import NaviSchedCacheClient
from navi_sched.cache import _navi_sched_cache_core as core


def chain(key, generation, payloads, attempt="writer"):
    result, offset = [], 0
    previous = core._prefix_root(key.hash(), generation)
    for index, payload in enumerate(payloads):
        chunk = core._Chunk()
        chunk.key_hash, chunk.generation, chunk.attempt_id = key.hash(), generation, attempt
        chunk.index, chunk.offset, chunk.length = index, offset, len(payload)
        chunk.previous_hash, chunk.content_hash = previous, core._sha256(payload)
        chunk.chain_hash = chunk.calculate_hash()
        record = core._ChunkData()
        record.chunk, record.data = chunk, payload
        result.append(record)
        offset, previous = offset + len(payload), chunk.chain_hash
    return result


def position(key, records):
    replicas = {(r.chunk.generation, r.chunk.chain_hash): [(None, r.chunk)] for r in records}
    return NaviSchedCacheClient._metadata_position(key.hash(), replicas)


class MetadataChainParityTest(unittest.TestCase):
    def test_native_tip_parity_for_forks_generations_equal_lengths_and_missing_links(self):
        key = cluster_fixture._key("metadata-prefix-parity")
        # Equal final byte length with different chunk counts catches index-first
        # tie-breaking; different attempts/generations exercise canonical hash ties.
        records = (chain(key, "a", [b"abcdef"], "one")
                   + chain(key, "a", [b"abc", b"def"], "two")
                   + chain(key, "b", [b"ab", b"cd", b"ef"], "three"))
        rng = random.Random(1963)
        for trial in range(100):
            subset = [r for r in records if trial < 10 or rng.randrange(3)]
            rng.shuffle(subset)
            native = core._assemble_prefix(key, subset)
            selected = position(key, subset)
            if native.chunk_count:
                self.assertEqual((native.generation, native.last_hash, native.chunk_count, len(native.data)),
                                 (selected.generation, selected.last_hash, selected.count, selected.length))
            else:
                self.assertIsNone(selected)

    def test_metadata_is_not_a_payload_integrity_certificate(self):
        key = cluster_fixture._key("metadata-corruption-parity")
        records = chain(key, "generation", [b"abc", b"def", b"ghi"])
        records[1].data = b"BAD"
        self.assertEqual(9, position(key, records).length)
        # The unchanged native payload collector rejects the corrupted middle and
        # its unreachable tail, even though LIST can describe their headers.
        self.assertEqual(b"abc", core._assemble_prefix(key, records).data)


class AppendMetadataClusterTest(unittest.TestCase):
    setUpClass = classmethod(cluster_fixture.NativeClusterTest.setUpClass.__func__)
    tearDownClass = classmethod(cluster_fixture.NativeClusterTest.tearDownClass.__func__)
    config = cluster_fixture.NativeClusterTest.config

    def observe(self, client):
        calls = []
        original = client._call
        def call(nodes, requests, deadline):
            calls.extend((request.action, node.host, node.port) for node, request in zip(nodes, requests))
            return original(nodes, requests, deadline)
        return calls, patch.object(client, "_call", side_effect=call)

    def assert_metadata_only(self, calls):
        self.assertFalse(any(action == core._Action.GET for action, _, _ in calls))
        self.assertEqual(set(self.nodes), {(host, port) for action, host, port in calls
                                         if action == core._Action.LIST})

    def test_cold_and_hot_flat_append_never_fetch_existing_payload(self):
        key = cluster_fixture._key("metadata-cold-flat")
        with NaviSchedCacheClient(self.config()) as first:
            first.append(key, b"abcdefghi")
        with NaviSchedCacheClient(self.config()) as cold:
            calls, observe = self.observe(cold)
            with observe:
                self.assertEqual(12, cold.append(key, b"jkl"))
                self.assertEqual(15, cold.append(key, b"mno"))
            self.assert_metadata_only(calls)
            self.assertEqual(b"abcdefghijklmno", cold.get(key))
            cold.delete(key)

    def test_cold_file_append_and_root_generation_refresh_preserve_siblings(self):
        root = cluster_fixture._key("metadata-cold-files")
        with NaviSchedCacheClient(self.config()) as owner, NaviSchedCacheClient(self.config()) as cold:
            owner.append_file(root, "a", b"old")
            owner.append_file(root, "b", b"keep")
            old = owner.head_file(root, "a").generation
            calls, observe = self.observe(cold)
            with observe:
                self.assertEqual(6, cold.append_file(root, "a", b"end"))
            self.assert_metadata_only(calls)
            owner.delete_files(root, ["a"])
            owner.append_file(root, "a", b"new")
            # list_files refreshes the known group, so cached old leaf positions
            # must be discarded before the following append.
            cold.list_files(root)
            calls, observe = self.observe(cold)
            with observe:
                self.assertEqual(6, cold.append_file(root, "a", b"end"))
            self.assert_metadata_only(calls)
            self.assertNotEqual(old, cold.head_file(root, "a").generation)
            self.assertEqual({"a": b"newend", "b": b"keep"}, cold.get_files(root))
            cold.delete_files(root)

    def test_delete_after_metadata_discovery_still_fences_stale_append(self):
        key = cluster_fixture._key("metadata-delete-fence")
        with NaviSchedCacheClient(self.config()) as owner, NaviSchedCacheClient(self.config()) as stale:
            owner.append(key, b"old")
            stale._prime_append_position(key)
            generation = stale._positions[key.hash()].generation
            owner.delete(key)
            with self.assertRaises(ConnectionError):
                stale.append(key, b"bad")
            self.assertEqual(generation, stale._pending[key.hash()][3].generation)
            self.assertIsNone(owner.get(key))
        with NaviSchedCacheClient(self.config()) as fresh:
            self.assertEqual(3, fresh.append(key, b"new"))
            self.assertNotEqual(generation, fresh._positions[key.hash()].generation)
            self.assertEqual(b"new", fresh.get(key))
            fresh.delete(key)

    def test_missing_middle_metadata_matches_only_the_verified_prefix(self):
        key = cluster_fixture._key("metadata-missing-middle")
        with NaviSchedCacheClient(self.config()) as owner, NaviSchedCacheClient(self.config()) as cold:
            owner.append(key, b"abcdefghi")
            original = cold._listed_replicas
            def no_middle(*args):
                return {identity: copies for identity, copies in original(*args).items()
                        if copies[0][1].index != 1}
            with patch.object(cold, "_listed_replicas", side_effect=no_middle):
                self.assertEqual(3, cold._prime_append_position(key).length)
                self.assertEqual(b"abc", cold.get(key))
            self.assertEqual(b"abcdefghi", cold.get(key))
            cold.delete(key)

    def test_lost_ack_pending_identity_survives_metadata_refresh_and_identical_retry(self):
        key = cluster_fixture._key("metadata-pending")
        with NaviSchedCacheClient(self.config()) as client:
            original = client._call
            drop = [True]
            def lose_ack(nodes, requests, deadline):
                replies = original(nodes, requests, deadline)
                if drop[0] and any(r.action == core._Action.PUT for r in requests):
                    drop[0] = False
                    return [None] * len(replies)
                return replies
            with patch.object(client, "_call", side_effect=lose_ack):
                with self.assertRaises(ConnectionError):
                    client.append(key, b"abcdef")
            pending = client._pending[key.hash()]
            before = client._positions[key.hash()]
            self.assertIs(before, client._prime_append_position(key))
            self.assertIs(pending, client._pending[key.hash()])
            with self.assertRaises(RuntimeError):
                client.append(key, b"different")
            self.assertEqual(6, client.append(key, b"abcdef"))
            self.assertEqual(b"abcdef", client.get(key))
            client.delete(key)

    def test_corrupt_payload_after_metadata_append_never_reaches_the_reader(self):
        key = cluster_fixture._key("metadata-append-corrupt")
        with NaviSchedCacheClient(self.config()) as first:
            first.append(key, b"abcdef")
        with NaviSchedCacheClient(self.config()) as cold:
            calls, observe = self.observe(cold)
            with observe:
                self.assertEqual(9, cold.append(key, b"ghi"))
            self.assert_metadata_only(calls)
            original = cold._call
            def corrupt(nodes, requests, deadline):
                replies = original(nodes, requests, deadline)
                for request, reply in zip(requests, replies):
                    if request.action == core._Action.GET and reply is not None and reply.chunk.index == 1:
                        reply.data = b"BAD"
                return replies
            with patch.object(cold, "_call", side_effect=corrupt):
                self.assertEqual(b"abc", cold.get(key))
            self.assertEqual(b"abcdefghi", cold.get(key))
            cold.delete(key)

    def test_unavailable_metadata_fails_without_submitting_any_payload(self):
        key = cluster_fixture._key("metadata-unavailable")
        with NaviSchedCacheClient(self.config()) as client:
            actions = []
            def unavailable(nodes, requests, deadline):
                actions.extend(r.action for r in requests)
                return [None] * len(requests)
            with patch.object(client, "_call", side_effect=unavailable):
                with self.assertRaises(ConnectionError):
                    client.append(key, b"unsafe")
            self.assertTrue(actions)
            self.assertFalse(any(action == core._Action.PUT for action in actions))


if __name__ == "__main__":
    unittest.main()
