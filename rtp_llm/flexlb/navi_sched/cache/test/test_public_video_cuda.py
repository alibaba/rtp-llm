"""Public tiny CogVideoX pipeline + native tensor SPI crash/restart smoke.

Uses tiny test weights, not a video-quality benchmark or H3 model integration.
The test deliberately uses a first-order, eta=0 DDIM scheduler: latents,
conditioning, RNG state and the full schedule suffice for exact restoration.
"""

from dataclasses import asdict
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import unittest

import torch

from navi_sched.cache import NaviSchedCacheClientConfig
from test_checkpoint import _backend, _server
from whitemodel.checkpoint.spi import WriteMode


URI = "navicache://public-video/cogvideox/smoke"
OBJECT = "request/run/checkpoint"
STEPS, SAVED = 6, 2


def pipeline():
    from diffusers import CogVideoXDDIMScheduler, CogVideoXPipeline
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe = CogVideoXPipeline.from_pretrained(os.environ["NAVI_CACHE_TEST_VIDEO_MODEL"],
        torch_dtype=torch.float32, local_files_only=True).to("cuda")
    pipe.scheduler = CogVideoXDDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def arguments(embeds, generator):
    return dict(prompt_embeds=embeds, height=16, width=16, num_frames=9,
        max_sequence_length=16, num_inference_steps=STEPS, guidance_scale=1.0,
        generator=generator, eta=0.0, output_type="pt")


def encode(pipe):
    with torch.no_grad():
        return pipe.encode_prompt("A small bird flying", do_classifier_free_guidance=False,
            max_sequence_length=16, device="cuda")[0]


def interrupted_writer(config, channel):
    pipe = pipeline()
    embeds = encode(pipe)
    generator = torch.Generator(device="cuda").manual_seed(2026)
    backend = _backend(config, URI)
    timesteps = []
    def snapshot(current, index, timestep, values):
        timesteps.append(int(timestep))
        if index + 1 == SAVED:
            backend.put_tensors(OBJECT, {
                "latents": values["latents"].detach().cpu().contiguous(),
                "prompt_embeds": embeds.detach().cpu().contiguous(),
                "rng_state": generator.get_state().contiguous(),
                "timesteps": current.scheduler.timesteps.cpu().contiguous(),
            }, header={"completed_steps": SAVED, "total_steps": STEPS,
                       "scheduler": "CogVideoXDDIMScheduler", "eta": 0.0}, write_mode=WriteMode.OVERWRITE)
            channel.send({"completed_steps": SAVED, "timesteps": timesteps})
            channel.recv()  # Parent kills this real inference process here.
        return values
    pipe(**arguments(embeds, generator), callback_on_step_end=snapshot)


class PublicVideoCudaTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires real CUDA GPU")
    def test_public_pipeline_restores_after_sigkill_and_decodes_identical_video(self):
        context = multiprocessing.get_context("spawn")
        servers = []
        process = channel = None
        try:
            nodes = []
            for _ in range(3):
                parent, child = context.Pipe()
                server = context.Process(target=_server, args=(child,))
                server.start()
                child.close()
                servers.append((server, parent))
                self.assertTrue(parent.poll(30))
                nodes.append(("127.0.0.1", parent.recv()))
            config = asdict(NaviSchedCacheClientConfig(diagnostic_nodes=nodes,
                replicas=1, timeout_ms=30000, block_bytes=1024 * 1024))
            channel, child = context.Pipe()
            process = context.Process(target=interrupted_writer, args=(config, child))
            process.start()
            child.close()
            self.assertTrue(channel.poll(120), "video worker failed to save checkpoint")
            saved = channel.recv()
            self.assertEqual(SAVED, saved["completed_steps"])
            process.kill()
            process.join(15)
            self.assertEqual(-9, process.exitcode)

            pipe = pipeline()
            baseline_steps = []
            def record_full(current, index, timestep, values):
                baseline_steps.append(int(timestep))
                return values
            reference = pipe(**arguments(encode(pipe), torch.Generator("cuda").manual_seed(2026)),
                callback_on_step_end=record_full).frames
            backend = _backend(config, URI)
            try:
                tensors, header = backend.get_tensors(OBJECT)
                self.assertEqual(SAVED, header["completed_steps"])
                self.assertEqual(baseline_steps, tensors["timesteps"].tolist())
                self.assertEqual(baseline_steps[:SAVED], saved["timesteps"])
                # Keep the original full schedule spacing/num_inference_steps;
                # run only its suffix. A fresh shorter schedule is incorrect.
                original = pipe.scheduler.set_timesteps
                def remaining(num_inference_steps, device=None):
                    original(num_inference_steps, device=device)
                    self.assertEqual(baseline_steps, pipe.scheduler.timesteps.tolist())
                    pipe.scheduler.timesteps = pipe.scheduler.timesteps[SAVED:]
                pipe.scheduler.set_timesteps = remaining
                resumed_steps = []
                def record_resumed(current, index, timestep, values):
                    resumed_steps.append(int(timestep))
                    return values
                generator = torch.Generator("cuda")
                generator.set_state(tensors["rng_state"])
                frames = pipe(**arguments(tensors["prompt_embeds"].to("cuda"), generator),
                    latents=tensors["latents"].to("cuda"), callback_on_step_end=record_resumed).frames
                self.assertEqual(baseline_steps[SAVED:], resumed_steps)
                self.assertTrue(torch.equal(reference, frames), "decoded restored video differs from full inference")
                self.assertTrue(torch.isfinite(frames).all())
                import imageio.v2 as imageio
                pixels = frames[0].permute(0, 2, 3, 1).clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
                output = Path("tiny-cogvideox-resumed.mp4")
                imageio.mimwrite(output, pixels, fps=4, codec="libx264", macro_block_size=1)
                self.assertGreater(output.stat().st_size, 0)
                backend.on_session_complete("request/run")
                print(json.dumps({"public_video_model": "hf-internal-testing/tiny-cogvideox-pipe",
                    "model_revision": os.environ["NAVI_CACHE_TEST_VIDEO_REVISION"],
                    "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                    "saved_steps": SAVED, "resumed_steps": len(resumed_steps), "total_steps": STEPS,
                    "writer_exit_code": process.exitcode, "frames_shape": list(frames.shape),
                    "decoded_video_bitwise_equal": True, "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
                    "video": str(output.resolve()), "video_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    "tiny_test_weights": True, "h3_model_inference": False}), flush=True)
            finally:
                backend.close()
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
