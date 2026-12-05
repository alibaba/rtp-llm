import threading
import unittest

import torch

import torch.nn.functional as F

from rtp_llm.models_py.modules.qwen4_exp.gdn_accepted_replay import (
    prepare_gdn_verdict,
    reduce_gdn_row_verdict,
    replay_accepted_gdn,
    stage_gdn_verification,
)


class GdnAcceptedReplayTest(unittest.TestCase):
    def test_full_partial_reject_and_verify_error(self):
        generator = torch.Generator().manual_seed(12)
        batch, queries, h, hv, kdim, vdim = 4, 4, 1, 2, 4, 4
        k = torch.randn(batch, queries, h, kdim, generator=generator)
        v = torch.randn(batch, queries, hv, vdim, generator=generator)
        g = -torch.rand(batch, queries, hv, generator=generator)
        beta = torch.rand(batch, queries, hv, generator=generator)
        raw = torch.randn(batch, queries, 5, generator=generator)
        ssm = torch.randn(10, hv, vdim, kdim, generator=generator)
        conv = torch.randn(10, 3, 5, generator=generator)
        banks = torch.tensor([[1, 5], [2, 6], [3, 7], [4, 8]], dtype=torch.int32)
        accepted = torch.tensor([4, 2, 0, 3], dtype=torch.int32)
        errors = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
        expect_ssm, expect_conv = ssm.clone(), conv.clone()
        for row, n in enumerate(accepted.tolist()):
            if errors[row] or not n:
                continue
            read, write = banks[row].tolist()
            s = ssm[read].double()
            for token in range(n):
                x = k[row, token, 0].double()
                x /= torch.sqrt(x.dot(x) + 1e-6)
                for head in range(hv):
                    y = v[row, token, head].double()
                    previous = s[head] * torch.exp(g[row, token, head].double())
                    update = (y - previous.mv(x)) * beta[row, token, head].double()
                    s[head] = previous + torch.outer(update, x)
            expect_ssm[write].copy_(s.float())
            expect_conv[write].copy_(torch.cat((conv[read], raw[row, :n]))[-3:])
        replay_accepted_gdn(k, v, g, beta, raw, ssm, conv, banks, accepted, errors)
        torch.testing.assert_close(ssm, expect_ssm, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(conv, expect_conv, atol=0, rtol=0)
        self.assertEqual(errors.tolist(), [0, 0, 0, 1])
        snapshot_ssm, snapshot_conv = ssm.clone(), conv.clone()
        bad = torch.tensor([5, -1, 1, 3], dtype=torch.int32)
        banks[2] = torch.tensor([3, 3], dtype=torch.int32)
        replay_accepted_gdn(k, v, g, beta, raw, ssm, conv, banks, bad, errors)
        self.assertEqual(errors.tolist(), [1, 1, 1, 1])
        self.assertTrue(torch.equal(ssm, snapshot_ssm) and torch.equal(conv, snapshot_conv))


    def test_verify_is_read_only_then_replays_a_live_prefix(self):
        generator = torch.Generator().manual_seed(23)
        raw = torch.randn(2, 4, 16, generator=generator)
        decay = -torch.rand(2, 4, 2, generator=generator)
        beta = torch.rand(2, 4, 2, generator=generator)
        weights = torch.randn(16, 4, generator=generator)
        conv = torch.randn(6, 3, 16, generator=generator)
        ssm = torch.randn(6, 2, 4, 4, generator=generator)
        original_conv, original_ssm = conv.clone(), ssm.clone()
        banks = torch.tensor([[1, 3], [999, 0]], dtype=torch.int32)
        live = torch.tensor([4, 4], dtype=torch.int32)
        errors = torch.zeros_like(live)
        output, operands = stage_gdn_verification(
            raw, decay, beta, weights, ssm, conv, banks, live, errors, key_heads=1
        )
        self.assertEqual(errors.tolist(), [0, 1])
        torch.testing.assert_close(conv, original_conv, atol=0, rtol=0)
        torch.testing.assert_close(ssm, original_ssm, atol=0, rtol=0)
        torch.testing.assert_close(output[1], torch.zeros_like(output[1]), atol=0, rtol=0)
        full_conv = torch.cat((conv[1], raw[0]))
        projected = F.silu(
            F.conv1d(full_conv.T.unsqueeze(0), weights.unsqueeze(1), groups=16)
        ).squeeze(0).T
        q, k, v = projected.reshape(4, 4, 4).split((1, 1, 2), dim=1)
        torch.testing.assert_close(operands.key[0], k, atol=3e-6, rtol=3e-6)
        state = ssm[1].double()
        expected_output = []
        for i in range(4):
            key = k[i, 0].double()
            key = key / (key.dot(key) + 1e-6).sqrt()
            query = q[i, 0].double()
            query = query / (query.dot(query) + 1e-6).sqrt() / 2
            state = state * decay[0, i].double().exp()[:, None, None]
            delta = (v[i].double() - state @ key) * beta[0, i, :, None]
            state = state + delta[:, :, None] * key
            expected_output.append(state @ query)
            if i == 1:
                expected_partial = state.float()
        torch.testing.assert_close(output[0], torch.stack(expected_output).float(), atol=3e-6, rtol=3e-6)
        operands.replay(torch.tensor([2], dtype=torch.int32), torch.zeros(1, dtype=torch.int32))
        original_ssm[3].copy_(expected_partial)
        original_conv[3].copy_(full_conv[2:5])
        torch.testing.assert_close(ssm, original_ssm, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(conv, original_conv, atol=0, rtol=0)


    def test_host_directory_error_masks_current_writer(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader import (
            suppress_live_writes,
            validate_host_directory,
        )
        from types import SimpleNamespace

        errors = torch.zeros(2, dtype=torch.int32)
        offsets = torch.tensor([[[[6, 8], [7, 9]]], [[[10, 12], [11, 13]]]], dtype=torch.int32)
        records = torch.tensor(
            [[[1, 4, 4096, 5], [0, 0, 0, 0]], [[2, 8, 4096, 9], [0, 0, 0, 0]]],
            dtype=torch.int64,
        )
        inputs = SimpleNamespace(
            qsa_host_pages=records.view(torch.uint8),
            qsa_host_row_generations=torch.tensor([6, 9], dtype=torch.int64),
            qsa_host_row_errors=errors,
        )
        validate_host_directory(inputs)
        self.assertEqual(errors.tolist(), [2, 0])
        actual = suppress_live_writes(offsets, errors)
        self.assertEqual(actual[0].flatten().tolist(), [0, 0, 1, 1])
        self.assertTrue(torch.equal(actual[1], offsets[1]))
        # A fresh replay resets verdicts and binds new directory identities
        # while reusing the same writer inputs and buffer addresses.
        errors.zero_()
        inputs.qsa_host_row_generations.copy_(torch.tensor([5, 9]))
        validate_host_directory(inputs)
        self.assertTrue(torch.equal(suppress_live_writes(offsets, errors), offsets))


    def test_gdn_verdict_is_per_request_not_batch_wide(self):
        """A bad row must not abort its siblings, nor its whole rank.

        Reducing the stage errors to a scalar and raising broke two cases: a
        valid sibling in the same batch lost its commit, and an EP rank whose
        every local row failed skipped the collectives its peers still enter.
        """
        rows = 2
        # Same rank, one bad row and one good row: the verdict names only the
        # bad row, so the good row still commits.
        mixed = [
            (None, torch.tensor([0, 1, 0, 0], dtype=torch.int32)),
            (None, torch.tensor([0, 0, 0, 0], dtype=torch.int32)),
        ]
        verdict = reduce_gdn_row_verdict(mixed, rows)
        self.assertEqual(verdict.tolist(), [0, 1])
        self.assertEqual(verdict.dtype, torch.int32)

        # Rank A: every local row failed. The verdict is still per row, so the
        # caller settles each request and keeps running the remaining phases;
        # nothing here raises or returns a batch-wide abort signal.
        rank_a = [(None, torch.tensor([1, 1, 0, 0], dtype=torch.int32))]
        verdict_a = reduce_gdn_row_verdict(rank_a, rows)
        self.assertEqual(verdict_a.tolist(), [1, 1])

        # Rank B of the same step: all good. Both ranks produced a verdict of
        # the same shape from the same code path, so neither can diverge on
        # whether to enter the next collective.
        rank_b = [(None, torch.tensor([0, 0, 0, 0], dtype=torch.int32))]
        verdict_b = reduce_gdn_row_verdict(rank_b, rows)
        self.assertEqual(verdict_b.tolist(), [0, 0])
        self.assertEqual(verdict_a.shape, verdict_b.shape)

        # Stages fold with Max: a row is bad if any verify stage rejected it.
        stacked = [
            (None, torch.tensor([0, 1, 0, 0], dtype=torch.int32)),
            (None, torch.tensor([1, 0, 0, 0], dtype=torch.int32)),
        ]
        self.assertEqual(reduce_gdn_row_verdict(stacked, rows).tolist(), [1, 1])
        # No verify stage at all means nothing row-attributable.
        self.assertIsNone(reduce_gdn_row_verdict([], rows))


    def test_gdn_verdict_crosses_tp_ranks_at_the_accept_len_width(self):
        """A replay error on TP rank 1 must reach rank 0's settlement.

        Every rank replays its own private banks, and only rank 0 owns a stream
        list, so rank 1 has no other channel to report a rejected row. The
        reduction is an elementwise Max at the accept_len width, which
        torch.distributed gives us; model as the same fold here so the width
        and the per-row semantics are pinned without needing two processes.
        """
        rows = 2  # accept_len.numel(): identical on both ranks after broadcast
        # Rank 0 saw nothing wrong. Rank 1 rejected row 1 only.
        rank0 = reduce_gdn_row_verdict(
            [(None, torch.tensor([0, 0, 0, 0], dtype=torch.int32))], rows)
        rank1 = reduce_gdn_row_verdict(
            [(None, torch.tensor([0, 1, 0, 0], dtype=torch.int32))], rows)
        self.assertEqual(rank0.tolist(), [0, 0])
        self.assertEqual(rank1.tolist(), [0, 1])
        self.assertEqual(rank0.numel(), rows)
        self.assertEqual(rank1.numel(), rows)

        agreed = torch.maximum(rank0, rank1)
        # Without the reduce, rank 0 would have settled row 1 as clean.
        self.assertNotEqual(rank0.tolist(), agreed.tolist())
        self.assertEqual(agreed.tolist(), [0, 1])
        self.assertEqual(agreed.dtype, torch.int32)

        # The same mask gates PLE prepare and rank 0's settlement: exactly the
        # valid sibling row stays live.
        healthy = agreed == 0
        self.assertEqual(healthy.tolist(), [True, False])
        self.assertEqual(healthy.nonzero().reshape(-1).tolist(), [0])

        # A rank with no verify stage still reduces at the common width, so it
        # cannot drop out of the collective or hide a peer's rejection.
        empty = reduce_gdn_row_verdict([], rows)
        self.assertIsNone(empty)
        zeros = torch.zeros(rows, dtype=torch.int32)
        self.assertEqual(torch.maximum(zeros, rank1).tolist(), [0, 1])

    def test_prepare_gdn_verdict_rank1_exception_does_not_hang_tp_max(self):
        """A pre-MAX exception on TP rank 1 must abort both ranks symmetrically.

        Both ranks enter agree() unconditionally before reduce_max(), so rank 0
        never blocks inside the GPU verdict MAX while rank 1 jumps to the C++
        prepare-status reduction.
        """
        for inject_at in ("replay", "allocate"):
            with self.subTest(inject_at=inject_at):
                barrier = threading.Barrier(2, timeout=5.0)
                flags = [None, None]
                max_calls = [0, 0]
                outcomes = [None, None]

                class _OkOperands:
                    def replay(self, accepted, errors):
                        return None

                class _BoomOperands:
                    def replay(self, accepted, errors):
                        raise RuntimeError("injected rank 1 replay failure")

                def run_rank(rank: int):
                    def agree(local_ok: bool) -> bool:
                        flags[rank] = bool(local_ok)
                        barrier.wait()
                        return bool(flags[0] and flags[1])

                    def allocate(count: int):
                        if rank == 1 and inject_at == "allocate":
                            raise RuntimeError("injected rank 1 allocate failure")
                        return torch.zeros(count, dtype=torch.int32)

                    def reduce_max(verdict):
                        max_calls[rank] += 1
                        return verdict

                    if inject_at == "replay":
                        stages = [
                            (
                                _BoomOperands() if rank == 1 else _OkOperands(),
                                torch.tensor([0, 0], dtype=torch.int32),
                            )
                        ]
                    else:
                        stages = []

                    try:
                        outcomes[rank] = prepare_gdn_verdict(
                            stages,
                            torch.tensor([1, 1], dtype=torch.int32),
                            2,
                            allocate=allocate,
                            agree=agree,
                            reduce_max=reduce_max,
                        )
                    except BaseException as exc:
                        outcomes[rank] = exc

                threads = [
                    threading.Thread(target=run_rank, args=(r,))
                    for r in (0, 1)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5.0)
                    self.assertFalse(t.is_alive(), "TP rank deadlocked")

                self.assertEqual(max_calls, [0, 0])
                self.assertIsInstance(outcomes[0], RuntimeError)
                self.assertIsInstance(outcomes[1], RuntimeError)
                self.assertIn("peer TP rank", str(outcomes[0]))
                self.assertIn("injected rank 1", str(outcomes[1]))

    def test_prepare_gdn_verdict_tp2_happy_path_runs_agree_then_max(self):
        barrier = threading.Barrier(2, timeout=5.0)
        flags = [None, None]
        payloads = [None, None]
        results = [None, None]

        class _OkOperands:
            def replay(self, accepted, errors):
                return None

        def run_rank(rank: int):
            def agree(local_ok: bool) -> bool:
                flags[rank] = bool(local_ok)
                barrier.wait()
                return bool(flags[0] and flags[1])

            def reduce_max(verdict):
                payloads[rank] = verdict
                barrier.wait()
                return torch.maximum(payloads[0], payloads[1])

            stages = [
                (
                    _OkOperands(),
                    torch.tensor([0, 1] if rank == 1 else [0, 0], dtype=torch.int32),
                )
            ]
            results[rank] = prepare_gdn_verdict(
                stages,
                torch.tensor([1, 1], dtype=torch.int32),
                2,
                allocate=lambda n: torch.zeros(n, dtype=torch.int32),
                agree=agree,
                reduce_max=reduce_max,
            )

        threads = [threading.Thread(target=run_rank, args=(r,)) for r in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive(), "TP rank deadlocked")

        self.assertEqual(results[0].tolist(), [0, 1])
        self.assertEqual(results[1].tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
