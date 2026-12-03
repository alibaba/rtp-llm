"""Bounded append-deadline regressions using the existing native server/ACK fixture.

Virtual time controls only caller budgeting. Real loopback Navi servers commit
small test blocks; lost ACK injection is the same wrapper used in test_python.
These are mechanism tests, not a wall-clock bandwidth benchmark.
"""
import json
import os
from dataclasses import asdict
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_python as cluster_fixture
from test_python import _key
from navi_sched.cache import NaviSchedCacheClient, NaviSchedCacheClientConfig
from navi_sched.cache import _navi_sched_cache_core as core


class VirtualClock:
    def __init__(self):
        self.us = 1_000_000_000

    def monotonic(self):
        return self.us / 1_000_000

    def advance(self, microseconds):
        self.us += microseconds


class AppendDeadlineTest(unittest.TestCase):
    setUpClass = classmethod(cluster_fixture.NativeClusterTest.setUpClass.__func__)
    tearDownClass = classmethod(cluster_fixture.NativeClusterTest.tearDownClass.__func__)
    config = cluster_fixture.NativeClusterTest.config

    def _append_with_ack_budget(self, timeout_ms):
        config = NaviSchedCacheClientConfig(diagnostic_nodes=self.nodes, timeout_ms=timeout_ms)
        config.max_fanout = 64
        config.block_bytes = 32
        config.replicas = 2
        payload = b"z" * (388 * config.block_bytes)  # 776 replica writes.
        key = _key("bounded-append-budget-" + str(timeout_ms))
        clock = VirtualClock()
        with NaviSchedCacheClient(config) as writer:
            delegate = writer._runtime
            calls, accepted, dropped = [], [], []
            metadata_charged = False

            class BudgetedAck:
                def nodes(self, biz):
                    return delegate.nodes(biz)

                def close(self):
                    delegate.close()

                def call(self, nodes, requests, remaining_ms):
                    nonlocal metadata_charged
                    replies = delegate.call(nodes, requests, remaining_ms)
                    action = requests[0].action
                    calls.append((action, len(requests), remaining_ms))
                    if action in (core._Action.PUT, core._Action.RESERVE):
                        # The real servers have already acknowledged success.
                        self_test.assertTrue(all(r is not None and r.status == 0 for r in replies))
                        accepted.extend((action, r.status) for r in replies)
                    if action == core._Action.LIST and not metadata_charged:
                        metadata_charged = True
                        clock.advance(702_000)  # Pre-reservation metadata/hash work.
                    elif action == core._Action.RESERVE:
                        clock.advance(4_000)
                    elif action == core._Action.PUT:
                        if remaining_ms < 614:
                            clock.advance(remaining_ms * 1000 + 1000)
                            # Fifty successful native ACKs reach the caller too
                            # late. Store rejection is deliberately not injected.
                            self_test.assertEqual(64, len(replies))
                            replies[-50:] = [None] * 50
                            dropped.append(remaining_ms)
                        else:
                            clock.advance(613_375)
                    return replies

            self_test = self
            writer._runtime = BudgetedAck()
            before = clock.us
            with patch("navi_sched.cache.client.time.monotonic", clock.monotonic):
                if timeout_ms == 5000:
                    with self.assertRaisesRegex(ConnectionError, "append incomplete"):
                        writer.append(key, payload)
                else:
                    self.assertEqual(len(payload), writer.append(key, payload))
            elapsed_ms = (clock.us - before) / 1000
            put_calls = [c for c in calls if c[0] == core._Action.PUT]
            self.assertTrue(all(status == 0 for _, status in accepted))
            if timeout_ms == 5000:
                self.assertEqual(1, len(dropped))
                self.assertIn(dropped[0], (40, 41))  # int(ms) truncation is bounded.
                self.assertLess(elapsed_ms, 5704)
                self.assertGreaterEqual(elapsed_ms, 5701)
                self.assertEqual(9, len(put_calls))
                self.assertTrue(writer._pending)
                # Real protocol recovery returns the committed prefix, including
                # chunks whose ACK was hidden, never an incorrect full value.
                with NaviSchedCacheClient(config) as reader:
                    prefix = reader.get(key)
                    self.assertEqual(payload[:288 * config.block_bytes], prefix)
                writer._runtime = delegate
                self.assertEqual(len(payload), writer.append(key, payload))
                self.assertFalse(writer._pending)
                self.assertEqual(payload, writer.get(key))
            else:
                self.assertFalse(dropped)
                self.assertEqual(13, len(put_calls))
                self.assertLess(elapsed_ms, config.write_timeout_ms + 702)
                self.assertEqual(payload, writer.get(key))
            writer.delete(key)
            result = {"budget_ms": config.write_timeout_ms, "control_timeout_ms": config.timeout_ms,
                      "discovery_timeout_ms": config.discovery_timeout_ms, "elapsed_virtual_ms": elapsed_ms,
                      "put_batches_submitted": len(put_calls),
                      "last_put_remaining_ms": put_calls[-1][2],
                      "hidden_successful_ack_count": 50 if dropped else 0,
                      "server_rejections": sum(status != 0 for _, status in accepted),
                      "retry_restores_exact_bytes": True}
            print("APPEND_DEADLINE_RESULT=" + json.dumps(result), flush=True)
            return result

    def test_shared_five_second_budget_can_expire_after_successful_reservations(self):
        short = self._append_with_ack_budget(5000)
        long = self._append_with_ack_budget(15000)
        self.assertEqual(0, short["server_rejections"])
        self.assertEqual(0, long["server_rejections"])
        self.assertGreater(long["elapsed_virtual_ms"], 5000)

    def test_new_default_has_a_single_bounded_write_budget_without_extending_control(self):
        observed = self._append_with_ack_budget(None)
        self.assertEqual(25000, observed["budget_ms"])
        self.assertEqual(5000, observed["control_timeout_ms"])
        self.assertEqual(15000, observed["discovery_timeout_ms"])
        self.assertEqual(13, observed["put_batches_submitted"])
        self.assertEqual(0, observed["hidden_successful_ack_count"])

    def test_call_never_renews_the_whole_budget_for_each_batch(self):
        config = self.config()
        config.max_fanout = 64
        clock = VirtualClock()
        calls = []
        client = NaviSchedCacheClient.__new__(NaviSchedCacheClient)
        client._config = config

        def call(nodes, requests, remaining_ms):
            calls.append(remaining_ms)
            clock.advance(min(1_000_000, remaining_ms * 1000))
            return [SimpleNamespace(status=0)] * len(requests)

        client._runtime = SimpleNamespace(call=call)
        nodes = [None] * 1000
        requests = [SimpleNamespace(action=core._Action.PUT)] * 1000
        started = clock.us
        with patch("navi_sched.cache.client.time.monotonic", clock.monotonic):
            replies = client._call(nodes, requests, clock.monotonic() + 5)
        self.assertLessEqual((clock.us - started) / 1000, 5000)
        self.assertLessEqual(len(calls), 6)
        self.assertTrue(all(a > b for a, b in zip(calls, calls[1:])))
        self.assertTrue(any(r is None for r in replies))
        self.assertEqual(1000, len(replies))
        print("CALL_DEADLINE_RESULT=" + json.dumps({"remaining_ms": calls,
              "elapsed_virtual_ms": (clock.us - started) / 1000,
              "unsubmitted_returned_none": sum(r is None for r in replies)}), flush=True)


class WriteBudgetConfigurationTest(unittest.TestCase):
    def test_environment_options_and_checkpoint_mapping_round_trip(self):
        cases = [({}, 5000, 25000),
                 ({"NAVI_SCHED_CACHE_WRITE_TIMEOUT_MS": "15000"}, 5000, 15000),
                 ({"NAVI_SCHED_CACHE_TIMEOUT_MS": "5000"}, 5000, 5000),
                 ({"NAVI_SCHED_CACHE_TIMEOUT_MS": "3000", "NAVI_SCHED_CACHE_WRITE_TIMEOUT_MS": "20000"}, 3000, 3000),
                 ({"NAVI_SCHED_CACHE_TIMEOUT_MS": "60000"}, 60000, 25000)]
        for env, control, write in cases:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                value = NaviSchedCacheClientConfig.from_env()
                self.assertEqual(control, value.timeout_ms)
                self.assertEqual(write, value.write_timeout_ms)
                self.assertEqual(15000, value.discovery_timeout_ms)
                # Exact path used by checkpoint._environment_config, plus the
                # supported dataclasses mapping used by embedding benchmarks.
                for mapping in (vars(value), asdict(value)):
                    copied = NaviSchedCacheClientConfig(**mapping)
                    self.assertEqual(control, copied.timeout_ms)
                    self.assertEqual(write, copied.write_timeout_ms)

    def test_constructor_legacy_timeout_and_explicit_write_choice(self):
        self.assertEqual(5000, NaviSchedCacheClientConfig(timeout_ms=5000).write_timeout_ms)
        self.assertEqual(3000, NaviSchedCacheClientConfig(timeout_ms=3000).write_timeout_ms)
        value = NaviSchedCacheClientConfig(timeout_ms=60000, write_timeout_ms=15000)
        self.assertEqual(60000, value.timeout_ms)
        self.assertEqual(15000, value.write_timeout_ms)
        # A historical long control/read timeout no longer outlives quota on a
        # write. The resolved effective value is explicit and serializable.
        self.assertEqual(25000, NaviSchedCacheClientConfig(timeout_ms=60000).write_timeout_ms)

    def test_invalid_write_budgets_are_rejected_before_starting_navi(self):
        for value in (0, -1, 25001, 30000):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "write_timeout_ms"):
                NaviSchedCacheClientConfig(diagnostic_nodes=[("127.0.0.1", 1)],
                                          write_timeout_ms=value).validate()


if __name__ == "__main__":
    unittest.main()
