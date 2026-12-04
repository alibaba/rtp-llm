import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.cpp.normal_engine.test.libagreed_dp_decode_coordinator_test_bindings import (
    Coordinator,
    Mode,
    Phase,
    Round,
)


def check_execution(test, execution, mode, phase, bucket, token_width):
    test.assertEqual(
        (execution.mode, execution.phase, execution.bucket, execution.token_width),
        (mode, phase, bucket, token_width),
    )


def schedule_round(coordinator, requests):
    assert coordinator.begin_round(False, False) == Round.EXECUTE
    return coordinator.agree_scheduled_requests(requests)


def run_protocol(coordinator, rank):
    test = unittest.TestCase()

    # Startup catalog digest agreement rejects skewed capture catalogs across ranks.
    coordinator.verify_captured_catalog(0x123456789ABCDEF0)

    # Empty, uneven, invalid, paused, and resumed rounds.
    test.assertEqual(schedule_round(coordinator, 0), Round.IDLE)
    requests = (3, 0, 1, 0)[rank]
    test.assertEqual(schedule_round(coordinator, requests), Round.EXECUTE)
    exec_target = coordinator.resolve_execution(Phase.TARGET, 1, requests)
    check_execution(test, exec_target, Mode.GRAPH, Phase.TARGET, 4, 1)

    # Local count mismatch and outside-round resolution fail locally without Gloo calls.
    with test.assertRaisesRegex(RuntimeError, "diverged from frozen round count"):
        coordinator.resolve_execution(Phase.TARGET, 1, requests + 1)
    test.assertEqual(schedule_round(coordinator, 0), Round.IDLE)
    with test.assertRaisesRegex(RuntimeError, "outside an active agreed round"):
        coordinator.resolve_execution(Phase.TARGET, 1, 0)

    # Oversized batch falls back to EAGER deterministically across all ranks.
    oversized = 5 if rank == 0 else 0
    test.assertEqual(schedule_round(coordinator, oversized), Round.EXECUTE)
    check_execution(
        test,
        coordinator.resolve_execution(Phase.TARGET, 1, oversized),
        Mode.EAGER,
        Phase.TARGET,
        0,
        1,
    )

    # Speculative multi-phase resolution agrees deterministically.
    test.assertEqual(schedule_round(coordinator, requests), Round.EXECUTE)
    check_execution(
        test,
        coordinator.resolve_execution(Phase.MTP_DRAFT, 1, requests),
        Mode.GRAPH,
        Phase.MTP_DRAFT,
        4,
        1,
    )
    check_execution(
        test,
        coordinator.resolve_execution(Phase.TARGET_VERIFY, 3, requests),
        Mode.GRAPH,
        Phase.TARGET_VERIFY,
        4,
        3,
    )
    check_execution(
        test,
        coordinator.resolve_execution(Phase.MTP_COMMIT, 3, requests),
        Mode.GRAPH,
        Phase.MTP_COMMIT,
        4,
        3,
    )

    # Speculative sampling status vote agrees globally across all ranks.
    test.assertTrue(coordinator.agree_speculative_status(True))
    test.assertFalse(coordinator.agree_speculative_status(rank != 1))

    # Invalid local requests return INVALID and pause votes override RUN.
    test.assertEqual(schedule_round(coordinator, -1 if rank == 1 else 0), Round.INVALID)
    for paused_rank in (1, 3):
        test.assertEqual(
            coordinator.begin_round(rank == paused_rank, False), Round.PAUSED
        )

    # Cross-rank control op mismatch is caught on header exchange.
    with test.assertRaisesRegex(RuntimeError, "control mismatch"):
        if rank == 2:
            coordinator.agree_scheduled_requests(requests)
        else:
            coordinator.begin_round(False, False)


def worker(rank, world_size, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        # Check stop round with a clean fresh coordinator, then test full protocol + op check.
        stop_coord = Coordinator(world_size, [1, 2, 4])
        try:
            unittest.TestCase().assertEqual(
                stop_coord.begin_round(rank == 3, rank == 1), Round.STOP
            )
        finally:
            del stop_coord

        coord = Coordinator(world_size, [1, 2, 4])
        try:
            run_protocol(coord, rank)
        finally:
            del coord

        mismatch_coord = Coordinator(world_size, [1, 2, 4])
        try:
            with unittest.TestCase().assertRaisesRegex(
                RuntimeError, "captured CUDA graph catalog mismatch"
            ):
                mismatch_coord.verify_captured_catalog(0x1111 + (1 if rank == 2 else 0))
        finally:
            del mismatch_coord

        # Negative explicit timeout must be rejected before Gloo group initialization.
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "non-negative"):
            Coordinator(world_size, [1, 2, 4], timeout_seconds=-1)

        # Coordinator instances must tear down their Gloo subgroups without destroying WORLD.
        dist.barrier()
    finally:
        dist.destroy_process_group()


class AgreedDpDecodeCoordinatorTest(unittest.TestCase):
    def test_gloo_control_protocol(self):
        with TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "store").as_uri()
            mp.spawn(worker, args=(4, rendezvous), nprocs=4)

    def test_gloo_constructor_failure_without_gil_unwinds_cleanly(self):
        destroyed = []
        fake_group = SimpleNamespace(size=lambda: 2)

        with (
            patch.object(dist, "new_group", side_effect=RuntimeError("new_group boom")),
            patch.object(dist, "destroy_process_group", side_effect=destroyed.append),
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "all_gather"),
        ):
            with self.assertRaisesRegex(RuntimeError, "new_group boom"):
                Coordinator(4, [1, 2, 4])
        self.assertEqual(destroyed, [])

        with (
            patch.object(dist, "new_group", return_value=fake_group),
            patch.object(dist, "destroy_process_group", side_effect=destroyed.append),
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "all_gather"),
        ):
            with self.assertRaisesRegex(RuntimeError, "group size must match"):
                Coordinator(4, [1, 2, 4])
        self.assertEqual(destroyed, [fake_group])


if __name__ == "__main__":
    unittest.main()
