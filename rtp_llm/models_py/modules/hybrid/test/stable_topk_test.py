import unittest
from unittest.mock import patch

import torch

from rtp_llm.ops.compute_ops import rtp_llm_ops


class StableTopkTest(unittest.TestCase):
    def check_case(self, scores, starts, ends, k, replay=False):
        width = scores.shape[1]
        expected = torch.full((scores.shape[0], k), -1, dtype=torch.int32)
        # The public contract orders IEEE float keys (including signed zero and
        # NaN payloads), then breaks equal-score ties by the smaller column.
        for row, (start, end) in enumerate(zip(starts, ends)):
            start = max(0, min(start, width))
            end = max(start, min(end, width))
            bits = scores[row, start:end].cpu().view(torch.int32).tolist()
            keys = [
                (~(b & 0xFFFFFFFF) & 0xFFFFFFFF) if b < 0 else b ^ 0x80000000
                for b in bits
            ]
            selected = sorted(range(len(bits)), key=lambda i: (-keys[i], i))[:k]
            expected[row, : len(selected)] = torch.tensor(selected, dtype=torch.int32)
        starts_d = torch.tensor(starts, device="cuda", dtype=torch.int32)
        ends_d = torch.tensor(ends, device="cuda", dtype=torch.int32)
        output = torch.empty_like(expected, device="cuda")

        def run():
            rtp_llm_ops.topk_v3_tie_break(scores, starts_d, ends_d, output, k, width)

        run()
        # Output order is unspecified; the chosen set and padding are exact.
        torch.testing.assert_close(output.cpu().sort().values, expected.sort().values)
        if replay:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            for _ in range(3):
                output.fill_(-99)
                graph.replay()
                torch.testing.assert_close(
                    output.cpu().sort().values, expected.sort().values
                )

    def check_cluster_case(self, scores, starts, ends, k, graph=None, output=None):
        width = scores.shape[1]
        if output is None:
            output = torch.empty(scores.size(0), k, dtype=torch.int32, device="cuda")
        start = starts.clamp(0, width).to(torch.int64)
        end = torch.maximum(ends.clamp(0, width).to(torch.int64), start)
        bits = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        keys = torch.where((bits & 0x80000000) != 0, (~bits) & 0xFFFFFFFF, bits ^ 0x80000000)
        columns = torch.arange(width, device="cuda").unsqueeze(0)
        valid = (columns >= start[:, None]) & (columns < end[:, None])
        indices = torch.argsort(keys.masked_fill(~valid, -1), dim=1, descending=True, stable=True)[:, :k]
        expected = torch.where((indices >= start[:, None]) & (indices < end[:, None]), indices - start[:, None], -1).to(torch.int32)
        if graph is None:
            rtp_llm_ops.topk_v3_tie_break(scores, starts, ends, output, k, width)
        else:
            graph.replay()
        torch.testing.assert_close(output.sort().values, expected.sort().values, rtol=0, atol=0)
        return output

    def test_long_repeated_boundary_exact_pivot_and_replay(self):
        for rows in (72, 96, 192):
            width = 145003
            scores = torch.zeros(rows, width, device="cuda")
            starts = torch.arange(rows, device="cuda", dtype=torch.int32) % 3
            ends = torch.full_like(starts, width)
            output = torch.empty(rows, 2048, device="cuda", dtype=torch.int32)
            # A long equal boundary plus a few strictly greater/lower keys.
            scores[:, -100:] = 1.0
            scores[:, 12000:16000] = -1.0
            self.check_cluster_case(scores, starts, ends, 2048, output=output)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                rtp_llm_ops.topk_v3_tie_break(scores, starts, ends, output, 2048, width)
            # Sampled keys agree but are NOT the Kth score: exact rank proof
            # must reject this pivot and fall back to score radix selection.
            scores.fill_(1.0)
            for row in range(rows):
                start = row % 3
                length = width - start
                for sample in range(4):
                    scores[row, start + length * sample // 4] = 1.0000001192092896
            self.check_cluster_case(scores, starts, ends, 2048, graph=graph, output=output)
            # Boundary membership starts far into the row; prefix traversal
            # must retain the lowest relative indices across many chunks.
            scores.zero_()
            scores[:, 70000:] = 1.0
            self.check_cluster_case(scores, starts, ends, 2048, graph=graph, output=output)

    def test_cluster_dispatch_boundaries_and_ragged_start(self):
        for rows, width in ((1, 65536), (16, 65537), (17, 65537), (36, 65537),
                            (37, 65537), (72, 65537), (73, 65537), (84, 100000), (128, 65537), (129, 65537),
                            (1, 262144), (1, 262145), (96, 131073), (144, 131073),
                            (145, 131073), (37, 262145), (17, 524289)):
            with self.subTest(rows=rows, width=width):
                scores = torch.randn(rows, width + 7, device="cuda")[:, :width]
                starts = torch.arange(rows, device="cuda", dtype=torch.int32) % 4
                ends = torch.full_like(starts, width)
                if rows > 2:
                    ends[0] = 0; ends[1] = 127
                self.check_cluster_case(scores, starts, ends, 2048)

    def test_cluster_nonprimary_candidate_overflow_and_nonfinite(self):
        for rows in (14, 28, 60, 84):
            for k in (512, 1024, 2048):
                with self.subTest(rows=rows, k=k):
                    width = 100003
                    scores = torch.zeros(rows, width + 3, device="cuda")[:, :width]
                    scores[:, -10000:] = 1.0
                    starts = torch.arange(rows, device="cuda", dtype=torch.int32) % 4
                    ends = torch.full_like(starts, width)
                    self.check_cluster_case(scores, starts, ends, k)
                    pattern = torch.tensor([0, -2147483648, 2139095040, -8388608,
                                            2143289344, -4194304, 2143289345, -4194303],
                                           dtype=torch.int32, device="cuda").view(torch.float32)
                    scores.copy_(pattern.repeat((width + 7) // 8)[:width].expand(rows, -1))
                    self.check_cluster_case(scores, starts, ends, k)

    def test_glm53_ragged_96_row_cluster_replay(self):
        lengths = [50243,154008,514077,18481,37276,134189,3280,149115,
                   34242,5631,113525,284695,21512,129466,234475,165892]
        width, k = 514112, 2048
        scores = torch.randn(96, width, device="cuda")
        ends = torch.tensor(lengths, device="cuda", dtype=torch.int32).repeat_interleave(6)
        starts = torch.zeros_like(ends)
        output = self.check_cluster_case(scores, starts, ends, k)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rtp_llm_ops.topk_v3_tie_break(scores, starts, ends, output, k, width)
        scores.round_()
        self.check_cluster_case(scores, starts, ends, k, graph, output)

    def test_streaming_uniform_score_keys_and_same_bin_distinct_values(self):
        rows, width = 84, 100003
        starts = torch.arange(rows, device="cuda", dtype=torch.int32) % 4
        ends = torch.full_like(starts, width)
        scores = torch.empty(rows, width, device="cuda")
        for value in (0.0, -0.0, 1.0, float("inf"), -float("inf"), float("nan"), -float("nan")):
            with self.subTest(value=value):
                scores.fill_(value)
                self.check_cluster_case(scores, starts, ends, 2048)
        # These FP32 scores round into one coarse FP16 bin but must NOT
        # take the uniform-key early return.
        pattern = torch.tensor([1.0, 1.0000001192092896, 1.000000238418579], device="cuda")
        scores.copy_(pattern.repeat((width + 2) // 3)[:width].expand(rows, -1))
        self.check_cluster_case(scores, starts, ends, 2048)

    def test_long_prefill_streaming_same_stable_selection(self):
        width, topk = 614400, 2048
        starts = torch.tensor([0, 1, 3, 5], device="cuda", dtype=torch.int32)
        ends = torch.tensor([width, width - 1, topk, 5], device="cuda", dtype=torch.int32)
        scores = torch.zeros((4, width), device="cuda", dtype=torch.float32)
        scores[:, -topk + 10 :] = 1
        bits = scores.view(torch.int32)
        bits[:, 4] = 0x7FC00002
        bits[:, 5] = 0x7FC00001
        bits[:, 6] = -0x003FFFFF
        bits[:, 7] = -0x80000000
        expected = self.check_cluster_case(scores, starts, ends, topk)
        actual = torch.empty_like(expected)
        rtp_llm_ops.topk_v3_tie_break(
            scores, starts, ends, actual, topk, width, prefer_streaming=True
        )
        torch.testing.assert_close(
            actual.sort().values, expected.sort().values, rtol=0, atol=0
        )

    def test_cluster_graph_replays_new_scores_and_ragged_metadata(self):
        width, k = 100003, 2048
        for rows in (14, 28, 60, 84):
            scores = torch.randn(rows, width + 3, device="cuda")[:, :width]
            starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
            ends = torch.full_like(starts, width)
            output = self.check_cluster_case(scores, starts, ends, k)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                rtp_llm_ops.topk_v3_tie_break(scores, starts, ends, output, k, width)
            for step in range(3):
                scores.normal_()
                if step == 1:
                    scores.round_()
                starts.copy_(torch.arange(rows, device="cuda", dtype=torch.int32) % 7)
                ends.fill_(width - step)
                ends[0] = 0; ends[1] = k - 1; ends[2] = k
                self.check_cluster_case(scores, starts, ends, k, graph, output)

    def test_dispatch_boundaries_and_strided_rows(self):
        for k in (512, 1024, 2048):
            for width in (4096, 4097, 8192, 8193, 16384, 16385):
                with self.subTest(k=k, width=width):
                    scores = (
                        torch.arange(width + 7, device="cuda", dtype=torch.float32)
                        .remainder(37)
                        .repeat(4, 1)[:, :width]
                    )
                    self.check_case(scores, [0, 1, 3, 0], [0, 129, width, width], k)

    def test_cp8_scheduled_mqa_matches_original_topk(self):
        if torch.cuda.get_device_capability() != (10, 3):
            self.skipTest("The GLM-5.4 CP8 schedule targets SM103")
        from rtp_llm.models_py.modules.base.cuda import indexer_op

        op = indexer_op.IndexerOp(32, 128, 2048, 64, stable_topk=True)
        generator = torch.Generator(device="cuda").manual_seed(54)
        rows, width = 40, 8192
        q = torch.randn(rows, 32, 128, device="cuda", generator=generator).to(
            torch.float8_e4m3fn
        )
        k = torch.randn(width, 128, device="cuda", generator=generator).to(q.dtype)
        weights = torch.ones(rows, 32, device="cuda")
        scales = torch.ones(width, 1, device="cuda")
        ids = torch.arange(rows, dtype=torch.int32, device="cuda")
        starts = (ids >= 20).int() * 4096
        ends = starts + 4000 + ids
        args = dict(
            q_fp8=q,
            weights=weights,
            kv_cache=None,
            fmha_params=None,
            attention_inputs=None,
            total_local_ids=ids,
            cu_kv_seqlens_global=None,
            num_kv_tokens=width,
            precomputed_ks=starts,
            precomputed_ke=ends,
            precomputed_lengths=ends - starts,
            precomputed_topk_off=starts,
            kv_cache_sharded=True,
            cp_size=8,
            total_local_ids_is_identity=True,
            prepared_keys=(k, scales.view(torch.uint8)),
        )
        dg = indexer_op.deep_gemm
        with patch.object(indexer_op, "_fp8_mqa_logits_chunk_rows", return_value=12):
            expected = op._get_topk_ragged_cp(**args)
            op.schedule_cp_logits = True
            with patch.object(
                dg, "get_mqa_logits_metadata", wraps=dg.get_mqa_logits_metadata
            ) as schedule:
                actual = op._get_topk_ragged_cp(**args)
                self.assertEqual(schedule.call_count, 4)
                args["cp_size"] = 1
                single = op._get_topk_ragged_cp(**args)
                self.assertEqual(schedule.call_count, 4)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(single, expected))

    def test_equal_scores_overflow_and_graph_replay(self):
        for k in (512, 1024, 2048):
            self.check_case(
                torch.ones(2, 32771, device="cuda"),
                [1, 0],
                [32771, 32771],
                k,
                replay=True,
            )

    def test_negative_midpoints_signed_zero_and_nonfinite(self):
        patterns = (
            torch.tensor([-1.00390625, -1.00390637, -1.00390613, -1.0]),
            torch.tensor(
                [-0.0, 0.0, float("inf"), -float("inf"), float("nan"), -float("nan")]
            ),
        )
        for pattern in patterns:
            for k in (512, 1024, 2048):
                with self.subTest(k=k, pattern=pattern):
                    scores = pattern.repeat(4097)[:16385].repeat(2, 1).cuda()
                    self.check_case(scores, [0, 1], [16385, 16384], k)

    def test_signed_nan_bins_preserve_exact_score_order(self):
        # Exercise every dispatcher and both sides of the 2048-candidate limit.
        # A NaN bin above the threshold must not emit negative NaNs either.
        for width in (4096, 8192, 16384, 16385):
            for positive_count, negative_count in (
                (0, 128),
                (128, 512),
                (128, 1920),
                (128, 1921),
            ):
                scores = torch.ones((2, width + 3), device="cuda")[:, :width]
                scores[:, :positive_count] = float("nan")
                scores[:, positive_count : positive_count + negative_count] = -float(
                    "nan"
                )
                for k in (512, 1024, 2048):
                    with self.subTest(
                        width=width,
                        positive=positive_count,
                        negative=negative_count,
                        k=k,
                    ):
                        self.check_case(
                            scores,
                            [0, 1],
                            [width, width],
                            k,
                            replay=width == 16385
                            and negative_count == 512
                            and k == 512,
                        )


if __name__ == "__main__":
    unittest.main()
