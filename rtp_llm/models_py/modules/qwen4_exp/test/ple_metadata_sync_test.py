"""PLE pinned int64 host upload must stage without pageable HtoD copies."""

import json
import os
import tempfile
import unittest

import torch


def _pageable_htod_count(trace_events):
    return sum(
        1
        for e in trace_events
        if "cat" in e
        and e["cat"] == "gpu_memcpy"
        and "name" in e
        and e["name"]
        and "HtoD (Pageable" in e["name"]
    )


class PleMetadataSyncTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_pinned_int64_upload_has_no_pageable_htod(self):
        from torch.profiler import ProfilerActivity, profile

        from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_execution import (
            PLEExecution,
        )

        values = [3, 1, 4, 1, 5, 9, 2, 6]
        got = PLEExecution._upload_int64(values, torch.device("cuda"))
        self.assertEqual(got.tolist(), values)
        self.assertEqual(got.dtype, torch.long)
        self.assertTrue(got.is_cuda)
        empty = PLEExecution._upload_int64([], torch.device("cuda"))
        self.assertEqual(empty.numel(), 0)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            PLEExecution._upload_int64(values, torch.device("cuda"))
            torch.cuda.synchronize()
        path = os.path.join(tempfile.mkdtemp(prefix="ple_up_"), "t.json")
        prof.export_chrome_trace(path)
        with open(path) as handle:
            evs = json.load(handle)["traceEvents"]
        self.assertEqual(
            _pageable_htod_count(evs),
            0,
            "host-built int64 uploads must stage through pinned memory, saw "
            f"{_pageable_htod_count(evs)} pageable HtoD",
        )


if __name__ == "__main__":
    unittest.main()
