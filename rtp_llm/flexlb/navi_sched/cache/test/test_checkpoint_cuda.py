"""Real CUDA/D2H/SPI recovery smoke; synthetic state, no H3 model weights.

Run with a CUDA PyTorch and the installed cache wheel, plus H3 on PYTHONPATH.
Unavailable CUDA is a skip, never evidence of GPU acceptance.
"""

from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing
import unittest

import torch

from navi_sched.cache import NaviSchedCacheClientConfig
from test_checkpoint import _backend, _lineage, _server
from whitemodel.checkpoint.protocol import DenoiseCheckpointRepository
from whitemodel.checkpoint.staging import AsyncCheckpointCoordinator, LayerwiseSafeAsyncStager


SHAPE = (114688, 96)  # 42 MiB FP32, matching H3's checkpoint state scale.
URI = "navicache://cuda-smoke/h3/recovery"


def lineage():
    return replace(_lineage("cuda-kill-resume"), num_sigma_points=9)


def initial_state():
    return torch.arange(SHAPE[0] * SHAPE[1], device="cuda", dtype=torch.float32).reshape(SHAPE).remainder_(256).div_(256)


def advance(state, step):
    state.mul_(0.875).add_(step / 1024)


def digest(state):
    return hashlib.sha256(state.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def save_base(coordinator):
    coordinator.submit_base(conditioning={"condition": torch.arange(12).reshape(3, 4)},
        delivery_plan={"frames": 8}, source_sha256="a" * 64, target_shape=SHAPE)


def writer(config, pipe):
    backend = _backend(config, URI)
    repo = DenoiseCheckpointRepository(backend, lineage())
    stager = LayerwiseSafeAsyncStager("cuda")
    coordinator = AsyncCheckpointCoordinator(repo, stager)
    save_base(coordinator)
    state = initial_state()
    for step in range(1, 4):
        advance(state, step)
    assert coordinator.submit_step(3, state, step_durations_ms=[1.0] * 3)
    # Exercise the real compute-stream/D2H event ordering before an in-place
    # next step overwrites the live GPU tensor used by the async snapshot.
    stager.wait_pending_d2h_on_compute_stream()
    expected = digest(state)
    advance(state, 4)
    assert coordinator.flush(timeout_s=60), coordinator.statistics()
    stats = coordinator.statistics()
    assert stats["saved_step"] == 3 and stats["upload_error"] is None, stats
    pipe.send({"hash": expected, "statistics": stats,
               "gpu_peak_bytes": torch.cuda.max_memory_allocated()})
    pipe.recv()  # Parent SIGKILLs the writer; no close or delete is executed.


class CudaCheckpointSmokeTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires a real CUDA GPU")
    def test_real_d2h_sigkill_restore_and_continue_bitwise(self):
        context = multiprocessing.get_context("spawn")
        servers = []
        process = None
        channel = None
        try:
            nodes = []
            for _ in range(3):
                parent, child = context.Pipe()
                server = context.Process(target=_server, args=(child,))
                server.start()
                child.close()
                servers.append((server, parent))
                self.assertTrue(parent.poll(30), "cache server startup timeout")
                nodes.append(("127.0.0.1", parent.recv()))
            config = asdict(NaviSchedCacheClientConfig(diagnostic_nodes=nodes, replicas=1,
                block_bytes=1024 * 1024, timeout_ms=30000, max_nodes_per_key=3))
            channel, child = context.Pipe()
            process = context.Process(target=writer, args=(config, child))
            process.start()
            child.close()
            self.assertTrue(channel.poll(120), "GPU writer did not publish checkpoint")
            saved = channel.recv()
            self.assertEqual("pinned", saved["statistics"]["staging_mode"])
            self.assertEqual(2, saved["statistics"]["pin_allocations"])
            process.kill()
            process.join(15)
            self.assertEqual(-9, process.exitcode)

            reference = initial_state()
            for step in range(1, 9):
                advance(reference, step)
            backend = _backend(config, URI)
            try:
                repo = DenoiseCheckpointRepository(backend, lineage())
                loaded = repo.load_latest_state()
                self.assertIsNotNone(loaded)
                self.assertEqual(3, loaded.completed_steps)
                self.assertEqual(saved["hash"], digest(loaded.video_target_rows))
                state = loaded.video_target_rows.to("cuda")
                for step in range(4, 7):
                    advance(state, step)
                stager = LayerwiseSafeAsyncStager("cuda")
                coordinator = AsyncCheckpointCoordinator(repo, stager)
                try:
                    self.assertTrue(coordinator.submit_step(6, state, step_durations_ms=[1.0] * 6))
                    stager.wait_pending_d2h_on_compute_stream()
                    self.assertTrue(coordinator.flush(timeout_s=60), coordinator.statistics())
                    self.assertIsNone(coordinator.upload_error)
                finally:
                    coordinator.close(wait=True, timeout_s=60)
            finally:
                backend.close()
            fresh = _backend(config, URI)
            try:
                repo = DenoiseCheckpointRepository(fresh, lineage())
                loaded_again = repo.load_latest_state()
                self.assertEqual(6, loaded_again.completed_steps)
                resumed = loaded_again.video_target_rows.to("cuda")
                for step in range(7, 9):
                    advance(resumed, step)
                self.assertTrue(torch.equal(reference, resumed), "resumed GPU result differs from uninterrupted execution")
                fresh.on_session_complete(repo.prefix)
                self.assertIsNone(repo.load_latest_state())
                print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                    "state_bytes": SHAPE[0] * SHAPE[1] * 4, "server_count": len(nodes),
                    "writer_exit_code": process.exitcode, "restored_steps": [3, 6],
                    "final_step": 8, "bitwise_equal": True, "success_cleanup": True,
                    "initial_save": saved, "final_sha256": digest(resumed),
                    "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
                    "real_model_inference": False}), flush=True)
            finally:
                fresh.close()
        finally:
            if process is not None and process.is_alive():
                process.kill()
                process.join(15)
            if channel is not None:
                channel.close()
            for server, parent in servers:
                if server.is_alive():
                    parent.send("stop")
                    server.join(15)
                if server.is_alive():
                    server.kill()
                    server.join(15)
                parent.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
