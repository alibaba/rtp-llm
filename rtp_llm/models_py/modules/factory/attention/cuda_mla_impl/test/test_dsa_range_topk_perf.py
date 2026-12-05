"""Exact 0-ULP adversarial accuracy & multi-distribution perf benchmark for dsa_select_topk_candidates."""

import statistics
import unittest

import torch

from rtp_llm.ops.compute_ops import rtp_llm_ops


def _cpu_exact_reference(scores_row: torch.Tensor, pos_row: torch.Tensor, start: int, end: int, topk: int):
    """Exact bit-level reference matching TopKProblem::normalize + tie_position + emit."""
    s = scores_row[start:end].cpu()
    p = pos_row[start:end].cpu()
    n = int(s.numel())
    out_scores = []
    out_pos = []
    if n <= topk:
        for i in range(n):
            v = float(s[i].item())
            pos = int(p[i].item())
            bits = int(s[i].view(torch.int32).item()) & 0xFFFFFFFF
            valid = (bits & 0x7FFFFFFF) < 0x7F800000 and pos >= 0
            out_scores.append(v if valid else float("-inf"))
            out_pos.append(pos if valid else -1)
        while len(out_scores) < topk:
            out_scores.append(float("-inf"))
            out_pos.append(-1)
        return out_scores, out_pos

    items = []
    for idx in range(n):
        raw_t = s[idx]
        bits = int(raw_t.view(torch.int32).item()) & 0xFFFFFFFF
        pos = int(p[idx].item())
        valid = (bits & 0x7FFFFFFF) < 0x7F800000 and pos >= 0
        norm_v = (0.0 if float(raw_t.item()) == 0.0 else float(raw_t.item())) if valid else float("-inf")
        norm_bits = int(torch.tensor(norm_v, dtype=torch.float32).view(torch.int32).item()) & 0xFFFFFFFF
        score_key = (~norm_bits & 0xFFFFFFFF) if (norm_bits & 0x80000000) else (norm_bits ^ 0x80000000)
        tie_pos = (pos & 0xFFFFFFFF) if valid else idx
        index_key = 0xFFFFFFFF - tie_pos
        emit_bits = bits if valid else 0xFF800000
        emit_pos = pos if valid else -1
        items.append((score_key, index_key, emit_bits, emit_pos))
    items.sort(key=lambda x: (x[0], x[1]), reverse=True)
    top = items[:topk]
    return [x[2] for x in top], [x[3] for x in top]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDsaRangeTopKPerf(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(
            f"[DEVICE] name={props.name} sm={props.major}.{props.minor} "
            f"sms={props.multi_processor_count}"
        )

    def test_adversarial_0ulp_exact(self):
        # Exercises TopKStreaming (width > 16384) + short causal rows (<= 2048, <= 8192, <= 16384)
        # + unaligned starts + -0.0/+0.0/NaN/+-inf + negative position holes + clustered ties > 2048!
        width = 24576
        topk = 2048
        rows = 12
        scores = torch.randn((rows, width), dtype=torch.float32, device=self.device)
        positions_1d = torch.arange(width, dtype=torch.int32, device=self.device)
        positions_2d = positions_1d.unsqueeze(0).expand(rows, width).contiguous()

        # Row 0: all zeros with alternating -0.0 and +0.0 (massive ties > 2048!)
        scores[0].zero_()
        scores[0, 1::2] = -0.0
        # Row 1: 95% zeros + 5% positive spikes
        scores[1] = torch.where(scores[1] > 1.65, scores[1], torch.zeros_like(scores[1]))
        # Row 2: NaN, +inf, -inf, and negative positions mixed in
        scores[2, ::17] = float("nan")
        scores[2, 1::23] = float("inf")
        scores[2, 2::29] = float("-inf")
        positions_2d[2, 3::19] = -1
        # Row 3: all identical constant value 1.25f
        scores[3].fill_(1.25)
        # Row 4: exact FP16 coarse bin ties (> 2048 values in same coarse bin with distinct FP32 LSBs)
        base_bits = 0x3F800000
        scores[4] = torch.arange(width, dtype=torch.int32, device=self.device).bitwise_and(0xFF).add(base_bits).view(torch.float32)
        # Row 5: short causal row (seq_len < topk)
        # Row 6: seq_len == topk
        # Row 7: seq_len == 4097 (TopKRegister<2> range, unaligned start=3!)
        # Row 8: seq_len == 8192 (exact TopKRegister<2> boundary)
        # Row 9: seq_len == 16384 (TopKRegister<4> boundary)
        # Row 10: seq_len == 0 (empty!)
        # Row 11: unaligned start=1, end=24575, full streaming with negative & positive values
        starts = torch.tensor([0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 100, 1], dtype=torch.int32, device=self.device)
        ends = torch.tensor([width, width, width, width, width, 513, 2048, 4100, 8192, 16384, 100, width - 1], dtype=torch.int32, device=self.device)

        positions_1d_off = positions_1d + 123
        for pos_mode, pos_tensor, fp in (("1d", positions_1d, None), ("1d_mono0", positions_1d, 0), ("1d_mono123", positions_1d_off, 123), ("2d", positions_2d, None)):
            out_s = torch.full((rows, topk), 777.0, dtype=torch.float32, device=self.device)
            out_p = torch.full((rows, topk), 777, dtype=torch.int32, device=self.device)
            rtp_llm_ops.dsa_select_topk_candidates(
                scores, pos_tensor, starts, ends, out_s, out_p, topk, fp
            )
            torch.cuda.synchronize()
            out_s_cpu = out_s.cpu()
            out_p_cpu = out_p.cpu()
            for r in range(rows):
                st = int(starts[r].item())
                en = int(ends[r].item())
                p_row = pos_tensor if pos_tensor.ndim == 1 else pos_tensor[r]
                ref_bits_or_f, ref_pos = _cpu_exact_reference(scores[r], p_row, st, en, topk)
                act_bits = [int(x) & 0xFFFFFFFF for x in out_s_cpu[r].view(torch.int32).tolist()]
                act_pos = out_p_cpu[r].tolist()
                if en - st <= topk:
                    ref_bits = [
                        int(torch.tensor(v, dtype=torch.float32).view(torch.int32).item()) & 0xFFFFFFFF
                        for v in ref_bits_or_f
                    ]
                    self.assertEqual(
                        sorted(zip(act_bits, act_pos)),
                        sorted(zip(ref_bits, ref_pos)),
                        f"pos_mode={pos_mode} short row {r} mismatch",
                    )
                else:
                    # Unordered multiset exact 0-ULP (bit-exact float32 including -0.0 sign bit + exact position!)
                    self.assertEqual(
                        sorted(zip(act_bits, act_pos)),
                        sorted(zip(ref_bits_or_f, ref_pos)),
                        f"pos_mode={pos_mode} row {r} 0-ULP mismatch",
                    )
        print("[PASS] All 12 adversarial rows x 2 position modes 100% 0-ULP bit-exact!")

    def test_multi_distribution_perf_k31_70k(self):
        rows = 8960
        width = 71680
        topk = 2048
        positions = torch.arange(width, dtype=torch.int32, device=self.device)
        starts = torch.zeros(rows, dtype=torch.int32, device=self.device)
        # Exact Zigzag CP8 rank 0 causal ends: first 4480 rows [1..4480], second 4480 rows [67201..71680]
        ends_zz_r0 = torch.cat([
            torch.arange(1, 4481, dtype=torch.int32, device=self.device),
            torch.arange(67201, 71681, dtype=torch.int32, device=self.device),
        ])
        # Exact Zigzag CP8 rank 7 causal ends: [31361..40320] (middle lengths, all > 16384!)
        ends_zz_r7 = torch.arange(31361, 40321, dtype=torch.int32, device=self.device)
        ends_full = torch.full((rows,), width, dtype=torch.int32, device=self.device)

        out_s = torch.empty((rows, topk), dtype=torch.float32, device=self.device)
        out_p = torch.empty((rows, topk), dtype=torch.int32, device=self.device)

        def bench(scores, ends_t, first_pos=None):
            for _ in range(5):
                rtp_llm_ops.dsa_select_topk_candidates(
                    scores, positions, starts, ends_t, out_s, out_p, topk, first_pos
                )
            torch.cuda.synchronize()
            times = []
            for _ in range(15):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                rtp_llm_ops.dsa_select_topk_candidates(
                    scores, positions, starts, ends_t, out_s, out_p, topk, first_pos
                )
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e) * 1000.0)
            return statistics.median(times)

        base = torch.randn((rows, width), dtype=torch.float32, device=self.device)
        dists = [
            ("gaussian_zz_r0", base, ends_zz_r0),
            ("gaussian_zz_r7", base, ends_zz_r7),
            ("gaussian_full", base, ends_full),
        ]
        for name, sc, en in dists:
            us = bench(sc, en, None)
            us_m = bench(sc, en, 0)
            print(f"[BENCH {name:20s}] dense={us:7.1f} us ({us * 24 / 1000:.2f}ms) | mono={us_m:7.1f} us ({us_m * 24 / 1000:.2f}ms)")

        # ReLU-sparse 50%, 80%, 95% zeros (realistic MQA indexer logits!)
        for zero_pct, thresh in ((50, 0.0), (80, 0.8416), (95, 1.6449)):
            sp = torch.where(base > thresh, base - thresh, torch.zeros_like(base))
            for tag, en in (("zz_r0", ends_zz_r0), ("zz_r7", ends_zz_r7)):
                us = bench(sp, en, None)
                us_m = bench(sp, en, 0)
                print(f"[BENCH relu_{zero_pct}z_{tag:10s}] dense={us:7.1f} us ({us * 24 / 1000:.2f}ms) | mono={us_m:7.1f} us ({us_m * 24 / 1000:.2f}ms)")
            del sp

        # Attention sink + recency (non-stationary!)
        sink = torch.where(base > 0.5, base * 0.5, torch.zeros_like(base))
        sink[:, :64] += 10.0
        sink[:, -256:] += 8.0
        us_r0, us_r0m = bench(sink, ends_zz_r0, None), bench(sink, ends_zz_r0, 0)
        us_r7, us_r7m = bench(sink, ends_zz_r7, None), bench(sink, ends_zz_r7, 0)
        print(f"[BENCH sink_recency_zz_r0 ] dense={us_r0:7.1f} us ({us_r0 * 24 / 1000:.2f}ms) | mono={us_r0m:7.1f} us ({us_r0m * 24 / 1000:.2f}ms)")
        print(f"[BENCH sink_recency_zz_r7 ] dense={us_r7:7.1f} us ({us_r7 * 24 / 1000:.2f}ms) | mono={us_r7m:7.1f} us ({us_r7m * 24 / 1000:.2f}ms)")
        del sink

        # Clustered ties (> 2048 ties at boundary -> forces boundary scan)
        tied = (base.clamp(min=0.0) * 4.0).round() * 0.25
        us_tie = bench(tied, ends_zz_r0)
        print(f"[BENCH clustered_tie_r0   ] {us_tie:7.1f} us  ({us_tie * 24 / 1000:.2f} ms/24L)")
        del tied

        # Adversarial strictly ascending scores (worst-case non-stationary!)
        asc = torch.arange(width, dtype=torch.float32, device=self.device).unsqueeze(0).expand(rows, width).contiguous()
        us_asc = bench(asc, ends_zz_r0)
        print(f"[BENCH ascending_zz_r0    ] {us_asc:7.1f} us  ({us_asc * 24 / 1000:.2f} ms/24L)")
        del asc


if __name__ == "__main__":
    unittest.main()
