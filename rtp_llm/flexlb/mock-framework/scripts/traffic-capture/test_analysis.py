import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from analysis.metrics import hottest, summarize
from analysis.reader import unpack
from mckidx_writer import write


class TrafficAnalysisTest(unittest.TestCase):
    def test_nested_prefixes_and_recency(self):
        # Two 256K branches share the first 128K. A later request to
        # the other branch satisfies 25% but cannot supply the deepest match.
        middle = 131072
        chains = [
            (1, 0, middle),
            (middle + 1, middle, middle),
            (2 * middle + 1, middle, middle),
        ]
        rows = [
            (ms, leaf, None, 0, 32, [])
            for ms, leaf in [
                (0, 2 * middle),
                (1000, 3 * middle),
                (2000, 2 * middle),
                (2000, 3 * middle),
            ]
        ]
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            path = work / "sample.mckidx"
            write(path, rows, chains, [])
            unpack(path, work)
            worker = Path(__file__).parent / "analysis/PrefixHistory.java"
            subprocess.run(
                ["java", str(worker), str(work / "input"), str(work / "history")],
                check=True,
            )
            records = np.fromfile(work / "history", dtype="<i4").reshape(-1, 10)
            self.assertEqual(
                records[:, 2].tolist(), [0, middle, 2 * middle, 2 * middle]
            )
            self.assertEqual(records[-1, [3, 7, 9]].tolist(), [1000, 0, 1000])
            metrics = summarize(work, False)
            self.assertEqual(
                [entry["count"] for entry in metrics["trees"]][-2:], [1, 2]
            )
            self.assertEqual([entry["mean"] for entry in metrics["trees"]][-2:], [4, 2])
            self.assertIsNone(metrics["burst"])

    def test_prefix_gain_uses_preceding_minute(self):
        groups = np.array([3] * 6 + [3] * 8 + [4] * 3)
        times = np.array(list(range(0, 60000, 10000)) + [60000] * 11)
        event = hottest(groups, times, 70)
        self.assertEqual(
            (event["second"], event["requests"], event["baseline_requests"]), (60, 8, 6)
        )
