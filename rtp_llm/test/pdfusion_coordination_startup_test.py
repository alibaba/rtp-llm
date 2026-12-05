import multiprocessing
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from rtp_llm.config.pdfusion_coordination import (
    initialize_pdfusion_control_group,
    initialize_pdfusion_coordination,
)
from rtp_llm.config.py_config_modules import PyEnvConfigs


def report_identity(config, writer):
    try:
        fifo = config.runtime_config.fifo_scheduler_config
        writer.send(
            (
                fifo.pdfusion_coord_group_id,
                fifo.pdfusion_schedule_trace,
                fifo.pdfusion_trace_run_id,
            )
        )
    finally:
        writer.close()


def report_distributed_identity(path, rank, writer):
    import torch.distributed as dist

    config = PyEnvConfigs()
    config.parallelism_config.world_size = 2
    config.parallelism_config.local_world_size = 1
    config.parallelism_config.world_rank = rank
    fifo = config.runtime_config.fifo_scheduler_config
    fifo.pdfusion_coord_mode = "cadence"
    initialize_pdfusion_coordination(config)
    before = fifo.pdfusion_coord_group_id
    dist.init_process_group("gloo", init_method=path, rank=rank, world_size=2)
    try:
        initialize_pdfusion_control_group(config)
        writer.send((before, fifo.pdfusion_coord_group_id))
    finally:
        writer.close()
        dist.destroy_process_group()


class PDFusionCoordinationStartupTest(unittest.TestCase):
    def setUp(self):
        scope = patch.dict(os.environ, {"PDFUSION_CADENCE_ADAPTIVE": "0"})
        scope.start()
        self.addCleanup(scope.stop)
        os.environ.pop("PDFUSION_SCHEDULE_TRACE", None)
        os.environ.pop("PDFUSION_TRACE_RUN_ID", None)
        os.environ.pop("PDFUSION_COORD_BACKEND", None)

    def test_disabled_mode_does_not_create_group(self):
        config = PyEnvConfigs()
        initialize_pdfusion_coordination(config)
        self.assertEqual(
            config.runtime_config.fifo_scheduler_config.pdfusion_coord_group_id, ""
        )

    def test_restart_and_trace_labels_do_not_reuse_group(self):
        config = PyEnvConfigs()
        fifo = config.runtime_config.fifo_scheduler_config
        fifo.pdfusion_coord_mode = "cadence"
        fifo.pdfusion_trace_run_id = "same-trace-label"
        initialize_pdfusion_coordination(config)
        first = fifo.pdfusion_coord_group_id
        initialize_pdfusion_coordination(config)
        self.assertNotEqual(first, fifo.pdfusion_coord_group_id)
        self.assertEqual(fifo.pdfusion_trace_run_id, "same-trace-label")
        self.assertFalse(fifo.pdfusion_schedule_trace)

    def test_adaptive_validation_matches_native_configuration(self):
        config = PyEnvConfigs()
        for value in ("", "-1", "2", "true"):
            with self.subTest(value=value), patch.dict(
                os.environ, PDFUSION_CADENCE_ADAPTIVE=value
            ):
                with self.assertRaises(ValueError):
                    initialize_pdfusion_coordination(config)
        with patch.dict(os.environ, PDFUSION_CADENCE_ADAPTIVE="01"):
            initialize_pdfusion_coordination(config)
        self.assertRegex(
            config.runtime_config.fifo_scheduler_config.pdfusion_coord_group_id,
            r"^[0-9a-f]{32}$",
        )

    def test_spawned_dp2_dp4_share_internal_identity_without_trace_env(self):
        ctx = multiprocessing.get_context("spawn")
        previous = set()
        for adaptive in (False, True):
            os.environ["PDFUSION_CADENCE_ADAPTIVE"] = "1" if adaptive else "0"
            for ranks in (2, 4):
                with self.subTest(adaptive=adaptive, ranks=ranks):
                    config = PyEnvConfigs()
                    fifo = config.runtime_config.fifo_scheduler_config
                    fifo.pdfusion_coord_mode = "off" if adaptive else "cadence"
                    initialize_pdfusion_coordination(config)
                    group_id = fifo.pdfusion_coord_group_id
                    self.assertRegex(group_id, r"^[0-9a-f]{32}$")
                    self.assertNotIn(group_id, previous)
                    previous.add(group_id)
                    children = []
                    deadline = time.monotonic() + 60
                    try:
                        for _ in range(ranks):
                            reader, writer = ctx.Pipe(duplex=False)
                            process = ctx.Process(
                                target=report_identity, args=(config, writer)
                            )
                            process.start()
                            writer.close()
                            children.append((process, reader))
                        for process, reader in children:
                            self.assertTrue(
                                reader.poll(max(0, deadline - time.monotonic()))
                            )
                            self.assertEqual(reader.recv(), (group_id, False, "unset"))
                            process.join(max(0, deadline - time.monotonic()))
                            self.assertEqual(process.exitcode, 0)
                    finally:
                        for process, reader in children:
                            reader.close()
                            if process.is_alive():
                                process.kill()
                            process.join()

    def test_multihost_ranks_adopt_leaders_identity(self):
        import torch.distributed as dist

        if not dist.is_gloo_available():
            self.skipTest("PyTorch Gloo is unavailable")
        ctx = multiprocessing.get_context("spawn")
        children = []
        with tempfile.TemporaryDirectory() as directory:
            uri = (Path(directory) / "store").as_uri()
            try:
                for rank in range(2):
                    reader, writer = ctx.Pipe(duplex=False)
                    proc = ctx.Process(
                        target=report_distributed_identity, args=(uri, rank, writer)
                    )
                    proc.start()
                    writer.close()
                    children.append((proc, reader))
                identities = []
                for proc, reader in children:
                    self.assertTrue(reader.poll(60))
                    identities.append(reader.recv())
                    proc.join(10)
                    self.assertEqual(proc.exitcode, 0)
                (leader, shared_leader), (peer, shared_peer) = identities
                self.assertNotEqual(leader, peer)
                self.assertEqual(leader, shared_leader)
                self.assertEqual(leader, shared_peer)
            finally:
                for proc, reader in children:
                    reader.close()
                    if proc.is_alive():
                        proc.kill()
                    proc.join()

    def _multihost_config(self, world_rank: int, group_id: str) -> PyEnvConfigs:
        config = PyEnvConfigs()
        config.parallelism_config.world_size = 4
        config.parallelism_config.local_world_size = 2
        config.parallelism_config.world_rank = world_rank
        config.runtime_config.fifo_scheduler_config.pdfusion_coord_mode = "cadence"
        config.runtime_config.fifo_scheduler_config.pdfusion_coord_group_id = group_id
        return config

    def test_coord_backend_invalid_value_raises(self):
        for value in ("", "mpi", "NCCL", "invalid"):
            with self.subTest(value=value), patch.dict(
                os.environ, PDFUSION_COORD_BACKEND=value
            ):
                config = self._multihost_config(0, "0123456789abcdef0123456789abcdef")
                with self.assertRaises(ValueError):
                    initialize_pdfusion_control_group(config)

    def test_coord_backend_explicit_gloo_overrides_nccl_default(self):
        import torch

        group_id = "0123456789abcdef0123456789abcdef"
        config = self._multihost_config(0, group_id)
        fake_group = object()
        with (
            patch.dict(os.environ, PDFUSION_COORD_BACKEND="gloo"),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_backend", return_value="nccl"),
            patch("torch.distributed.new_group", return_value=fake_group) as new_group,
            patch("torch.distributed.broadcast") as broadcast,
            patch(
                "torch._C._distributed_c10d._register_process_group"
            ) as register_pg,
            self.assertLogs(level="INFO") as logs,
        ):
            initialize_pdfusion_control_group(config)

        self.assertEqual(new_group.call_args.kwargs["backend"], "gloo")
        self.assertEqual(broadcast.call_args.args[0].device, torch.device("cpu"))
        register_pg.assert_called_once_with(group_id, fake_group)
        self.assertTrue(
            any(
                f"PDFUSION_COORD_BOOTSTRAP group={group_id} backend=gloo" in msg
                for msg in logs.output
            )
        )

    def test_coord_backend_nccl_default_and_explicit(self):
        import torch

        leader_id = "fedcba9876543210fedcba9876543210"
        peer_id = "00112233445566778899aabbccddeeff"

        real_tensor = torch.tensor

        class _FakeCudaByteTensor:
            def __init__(self, data, device):
                self._data = list(data)
                self.device = device

            def cpu(self):
                return real_tensor(self._data, dtype=torch.uint8, device="cpu")

        for env_override, rank, initial_id in (
            ({}, 0, leader_id),
            ({"PDFUSION_COORD_BACKEND": "nccl"}, 1, peer_id),
        ):
            with self.subTest(env_override=env_override, rank=rank):
                config = self._multihost_config(rank, initial_id)
                fake_group = object()
                created_devices = []

                def _fake_tensor(data, *, dtype=None, device=None):
                    created_devices.append(device)
                    return _FakeCudaByteTensor(data, device)

                def _fake_empty(size, *, dtype=None, device=None):
                    created_devices.append(device)
                    return _FakeCudaByteTensor([0] * size, device)

                def _fake_broadcast(tensor, src=0, group=None):
                    self.assertEqual(src, 0)
                    self.assertIs(group, fake_group)
                    self.assertEqual(tensor.device, torch.device("cuda", 3))
                    tensor._data[:] = list(bytes.fromhex(leader_id))

                with (
                    patch.dict(os.environ, env_override),
                    patch("torch.cuda.is_available", return_value=True),
                    patch("torch.cuda.current_device", return_value=3),
                    patch("torch.distributed.is_initialized", return_value=True),
                    patch("torch.distributed.get_backend", return_value="nccl"),
                    patch(
                        "torch.distributed.new_group", return_value=fake_group
                    ) as new_group,
                    patch("torch.tensor", side_effect=_fake_tensor),
                    patch("torch.empty", side_effect=_fake_empty),
                    patch(
                        "torch.distributed.broadcast", side_effect=_fake_broadcast
                    ) as broadcast,
                    patch(
                        "torch._C._distributed_c10d._register_process_group"
                    ) as register_pg,
                    patch("logging.info") as log_info,
                ):
                    initialize_pdfusion_control_group(config)

                self.assertEqual(new_group.call_args.kwargs["backend"], "nccl")
                self.assertEqual(created_devices, [torch.device("cuda", 3)])
                broadcast.assert_called_once()
                self.assertEqual(
                    config.runtime_config.fifo_scheduler_config.pdfusion_coord_group_id,
                    leader_id,
                )
                register_pg.assert_called_once_with(leader_id, fake_group)
                if rank == 0:
                    log_info.assert_called_once_with(
                        "PDFUSION_COORD_BOOTSTRAP group=%s backend=%s",
                        leader_id,
                        "nccl",
                    )
                else:
                    log_info.assert_not_called()

    def test_coord_backend_nccl_without_cuda_raises(self):
        config = self._multihost_config(0, "0123456789abcdef0123456789abcdef")
        with (
            patch.dict(os.environ, PDFUSION_COORD_BACKEND="nccl"),
            patch("torch.cuda.is_available", return_value=False),
        ):
            with self.assertRaises(RuntimeError):
                initialize_pdfusion_control_group(config)


if __name__ == "__main__":
    unittest.main()
