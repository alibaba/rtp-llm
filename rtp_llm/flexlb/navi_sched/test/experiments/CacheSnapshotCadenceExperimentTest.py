"""Exercise the actual polling method with controllable clocks and futures."""
import argparse
import ast
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from CacheSnapshotCadenceExperiment import build_overlay
R = Path(tempfile.gettempdir())
baseline = r"""_CACHE_SNAPSHOT_INTERVAL_NS = 100_000_000

class Observer:
    def _poll_v6d_cache_source(self) -> None:
        self._drain_v6d_cache_touches()
        if self._forward_stop.is_set() or self._v6d_scheduler is None:
            return
        future = self._v6d_snapshot_future
        if future is not None:
            if not future.done():
                return
            self._v6d_snapshot_future = None
            try:
                self.on_v6d_cache_snapshots(future.result())
            except Exception:
                # Observation failure is not an upstream circuit-state update.
                logger.exception("failed to read V6D resident cache snapshot")
        now = time.monotonic_ns()
        if now >= self._next_v6d_snapshot_poll_ns:
            self._next_v6d_snapshot_poll_ns = now + _CACHE_SNAPSHOT_INTERVAL_NS
            try:
                if self._v6d_snapshot_source is None:
                    self._v6d_snapshot_source = V6DCacheSnapshotSource(self._bridge)
                self._v6d_snapshot_future = self._v6d_snapshot_source.submit(self._v6d_scheduler)
            except Exception:
                # Keep the last state explicitly supplied by the upstream cache.
                logger.exception("failed to submit V6D resident cache snapshot")
"""
candidate = build_overlay(baseline)

class Future:

    def __init__(self, done=True, error=False):
        self.ready = done
        self.error = error

    def done(self):
        return self.ready

    def result(self):
        if self.error:
            raise RuntimeError('snapshot failure')
        return ['snapshot']

class Source:

    def __init__(self):
        self.calls = 0
        self.error = False

    def submit(self, scheduler):
        self.calls += 1
        if self.error:
            raise RuntimeError('submit failure')
        return Future()

class CadenceTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=R)
        self.control = Path(self.tmp.name) / 'cadence'
        self.now = 0
        self.source = Source()
        self.logs = []
        self.ns = {'_CACHE_SNAPSHOT_INTERVAL_NS': 100000000, '_CACHE_SNAPSHOT_CONTROL_PATH_FOR_TEST': str(self.control), 'time': types.SimpleNamespace(monotonic_ns=lambda: self.now), 'logger': types.SimpleNamespace(exception=lambda *a: self.logs.append(a)), 'V6DCacheSnapshotSource': lambda bridge: self.source}
        tree = ast.parse(candidate)
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in ['_cache_snapshot_interval_ns_for_test', '_poll_v6d_cache_source']]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'actual-runtime-poll', 'exec'), self.ns)
        self.applied = []
        self.stopped = False
        self.observer = types.SimpleNamespace(_drain_v6d_cache_touches=lambda: None, _forward_stop=types.SimpleNamespace(is_set=lambda: self.stopped), _v6d_scheduler=object(), _v6d_snapshot_future=None, _v6d_snapshot_source=None, _bridge=object(), _next_v6d_snapshot_poll_ns=0, on_v6d_cache_snapshots=self.applied.append)

    def tearDown(self):
        self.tmp.cleanup()

    def poll(self, at):
        self.now = at
        self.ns['_poll_v6d_cache_source'](self.observer)

    def test_rejects_unexpected_polling_source(self):
        with self.assertRaises(ValueError):
            build_overlay('unrelated source')
        with self.assertRaises(ValueError):
            build_overlay(baseline + baseline)

    def test_default_100ms(self):
        self.poll(0)
        self.poll(99000000)
        self.assertEqual(self.source.calls, 1)
        self.poll(100000000)
        self.assertEqual(self.source.calls, 2)

    def test_500ms(self):
        self.control.write_bytes(b'500\n')
        self.poll(0)
        self.poll(100000000)
        self.assertEqual(self.source.calls, 1)
        self.poll(500000000)
        self.assertEqual(self.source.calls, 2)

    def test_restore_default_without_restart(self):
        self.control.write_bytes(b'500\n')
        self.poll(0)
        self.control.unlink()
        self.poll(500000000)
        self.assertEqual(self.observer._next_v6d_snapshot_poll_ns, 600000000)
        self.poll(600000000)
        self.assertEqual(self.source.calls, 3)

    def test_explicit_100ms(self):
        self.control.write_bytes(b'100\n')
        self.assertEqual(self.ns['_cache_snapshot_interval_ns_for_test'](), 100000000)

    def test_invalid_control_cannot_disable_poll(self):
        for value in [b'', b'0\n', b'-1\n', b'500', b'1000\n', b'500\nextra', b'x' * 100000]:
            self.control.write_bytes(value)
            self.assertEqual(self.ns['_cache_snapshot_interval_ns_for_test'](), 100000000)

    def test_unreadable_control_defaults(self):
        with patch('builtins.open', side_effect=PermissionError):
            self.assertEqual(self.ns['_cache_snapshot_interval_ns_for_test'](), 100000000)

    def test_no_v6d_does_not_read_control_or_submit(self):
        self.observer._v6d_scheduler = None
        with patch('builtins.open', side_effect=AssertionError):
            self.poll(0)
        self.assertEqual(self.source.calls, 0)

    def test_stopped_does_not_submit(self):
        self.stopped = True
        with patch('builtins.open', side_effect=AssertionError):
            self.poll(0)
        self.assertEqual(self.source.calls, 0)

    def test_pending_query_keeps_single_outstanding(self):
        pending = Future(done=False)
        self.observer._v6d_snapshot_future = pending
        with patch('builtins.open', side_effect=AssertionError):
            self.poll(1000000000)
        self.assertIs(self.observer._v6d_snapshot_future, pending)
        self.assertEqual(self.source.calls, 0)

    def test_read_failure_keeps_previous_snapshot(self):
        self.observer._v6d_snapshot_future = Future(error=True)
        self.applied.append(['previous'])
        self.poll(0)
        self.assertEqual(self.applied, [['previous']])
        self.assertEqual(self.source.calls, 1)
        self.assertEqual(len(self.logs), 1)

    def test_submit_failure_retries_on_next_interval(self):
        self.source.error = True
        self.poll(0)
        self.poll(99000000)
        self.assertEqual(self.source.calls, 1)
        self.source.error = False
        self.poll(100000000)
        self.assertEqual(self.source.calls, 2)
        self.assertIsNotNone(self.observer._v6d_snapshot_future)

    def test_snapshot_consumed_even_before_next_submit(self):
        self.control.write_bytes(b'500\n')
        self.poll(0)
        self.poll(1)
        self.assertEqual(self.applied, [['snapshot']])
        self.assertEqual(self.source.calls, 1)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--observer-source', type=Path)
    args, remaining = parser.parse_known_args()
    if args.observer_source is not None:
        baseline = args.observer_source.read_text()
        candidate = build_overlay(baseline)
    unittest.main(argv=[__file__, *remaining])
