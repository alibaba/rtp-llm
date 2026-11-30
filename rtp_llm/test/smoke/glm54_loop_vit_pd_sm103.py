"""Five-minute disaggregated GLM5.3/5.4 smoke with synthetic vision weights."""

import base64
import concurrent.futures
import io
import json
import logging
import math
import os
import shlex
import tempfile
import time
from pathlib import Path

import requests
import torch
from PIL import Image

from smoke.glm54_fake_checkpoint import build_checkpoint
from smoke.multi_inst_case_runner import DpSeperationCaseRunner
from smoke.task_info import TaskInfo, TaskStates


DONORS = [
    "/mnt/nas1/hf/GLM-5.3-FP4Moe-FP8ue8m0/GLM-5.3-FP4Moe-FP8ue8m0",
    "/mnt/hf3fs/3fs/models/GLM-5.3-FP4Moe-FP8ue8m0",
    "/mnt/nas1/hf/GLM-5.3-FP4Moe-FP8ue8m0",
]


def image_part(size, serial):
    image = Image.new("RGB", (size, size), (86, 140, 190))
    image.putpixel((10, 10), (serial & 255, (serial >> 8) & 255, (serial >> 16) & 255))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": uri}}


def request_image(port, serial, *, timeout_s=180):
    # The mixed request can reuse its larger image and must encode its small
    # image identically whether it is a cache miss alone or with another image.
    images = [image_part(224, serial - serial % 2)]
    if serial % 2:
        images.append(image_part(112, serial))
    expected_image_tokens = 80 if len(images) == 2 else 64
    body = {
        "model": "glm_5",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Sample {serial}. "},
                    *images,
                    {
                        "type": "text",
                        "text": "Describe the image. " + " green red" * 1100,
                    },
                ],
            }
        ],
        "max_tokens": 64,
        "extra_configs": {"min_new_tokens": 16, "timeout_ms": timeout_s * 1000},
        "temperature": 0.0,
        "enable_thinking": False,
        "aux_info": True,
        "stream": False,
    }
    begin = time.monotonic()
    response = requests.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json=body,
        timeout=(10, timeout_s + 10),
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"chat returned HTTP {response.status_code}: {response.text[:900]}"
        )
    result = response.json()
    usage = result["usage"]
    aux = result["aux_info"]
    details = usage["prompt_tokens_details"]
    if not (
        len(result["choices"]) == 1
        and aux["pd_sep"] is True
        and details["image_tokens"] == expected_image_tokens
    ):
        raise RuntimeError(
            f"Expected PD and {expected_image_tokens} image tokens, "
            f"got pd_sep={aux['pd_sep']}, details={details}"
        )
    if usage["prompt_tokens"] <= 2048 or usage["completion_tokens"] < 1:
        raise RuntimeError(
            f"Expected a generated token and a prompt above index_topk=2048, got {usage}"
        )
    return {
        "elapsed_s": time.monotonic() - begin,
        "output_tokens": usage["completion_tokens"],
        "prompt_tokens": usage["prompt_tokens"],
        "image_count": len(images),
        "image_tokens": details["image_tokens"],
        "iter_count": aux["iter_count"],
        "speculative_draft_rounds": aux["speculative_draft_rounds"],
    }


class Glm54PDSmoke(DpSeperationCaseRunner):
    def curl_server(self, server_manager):
        port = int(server_manager.port)
        # Compile the single-image and mixed-image prompt shapes before timing.
        warmup = [request_image(port, serial, timeout_s=600) for serial in (0, 1)]
        output_dir = Path(os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", "."))
        marker = b"GLM5 loop layer range [26, 54), passes=2, logical_layers=106"
        quantization = {}
        for role in ("prefill", "decode"):
            logs = output_dir / f"{role}_logs"
            candidates = [logs / "process.log", *sorted(logs.glob("main_*.log*"))]
            loop_found = False
            recipe = None
            for log in candidates:
                if log.is_file():
                    with log.open("rb") as handle:
                        for line in handle:
                            if marker in line:
                                loop_found = True
                            _, found, payload = line.partition(
                                b"Offline FP4 MoE load recipe "
                            )
                            if found:
                                observed = json.loads(payload)
                                if observed["model_type"] == "glm_5":
                                    recipe = observed
                    if loop_found and recipe is not None:
                        break
            if not loop_found:
                raise RuntimeError(f"No runtime loop plan found in {logs}")
            if recipe != {
                "model_type": "glm_5",
                "moe_strategy": "mega_moe",
                "dense_quantization": "FP8_PER_BLOCK",
                "prequantized": True,
                "skip_moe": False,
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            }:
                raise RuntimeError(
                    f"Unexpected {role} worker quantization in {logs}: {recipe}"
                )
            role_env = dict(item.split("=", 1) for item in self.env_args[role])
            quantization[role] = {
                "requested": role_env["QUANTIZATION"],
                "effective": recipe,
            }
            print(f"Observed 106 logical layers and {role} weight recipe {recipe}", flush=True)
        print(f"Unmeasured warmup {warmup}", flush=True)
        duration = 300
        concurrency = 8
        started = time.monotonic()
        deadline = started + duration
        samples = []
        errors = []
        serial = 2
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            active = set()
            while time.monotonic() < deadline or active:
                while (
                    not errors
                    and len(active) < concurrency
                    and time.monotonic() < deadline
                ):
                    active.add(pool.submit(request_image, port, serial))
                    serial += 1
                if not active:
                    break
                done, active = concurrent.futures.wait(
                    active, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    try:
                        samples.append(
                            dict(
                                completed_s=time.monotonic() - started,
                                **future.result(),
                            )
                        )
                    except Exception as exc:
                        errors.append(str(exc))
                        logging.error("Image request failed: %s", exc)
        elapsed = time.monotonic() - started
        windows = []
        for end in range(60, duration + 1, 60):
            rows = [s for s in samples if end - 60 <= s["completed_s"] < end]
            latencies = sorted(s["elapsed_s"] for s in rows)
            windows.append(
                {
                    "end_s": end,
                    "requests": len(rows),
                    "output_tok_per_s": sum(s["output_tokens"] for s in rows) / 60,
                    "p95_e2e_s": (
                        latencies[math.ceil(0.95 * len(rows)) - 1] if rows else None
                    ),
                }
            )
        report = {
            "gpu": torch.cuda.get_device_name(0),
            "quantization": quantization,
            "duration_s_with_drain": elapsed,
            "concurrency": concurrency,
            "successful_requests": len(samples),
            "errors": errors,
            "windows": windows,
            "request_samples": samples,
        }
        dest = (
            Path(os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", "."))
            / "glm54_stress.json"
        )
        dest.write_text(json.dumps(report, indent=2))
        print({k: v for k, v in report.items() if k != "request_samples"}, flush=True)
        if not any(row["speculative_draft_rounds"] > 0 for row in samples):
            raise RuntimeError(f"No speculative decode rounds observed; see {dest}")
        if errors or elapsed < duration or any(not w["requests"] for w in windows):
            raise RuntimeError(f"Failed five-minute sustained inference; see {dest}")
        return TaskStates(ret=True, total_count=len(samples))


def main():
    if (
        torch.version.cuda is None
        or not torch.version.cuda.startswith("13.")
        or torch.cuda.device_count() != 8
    ):
        raise RuntimeError("This test requires exactly eight CUDA 13 GPUs")
    if any(torch.cuda.get_device_capability(rank) != (10, 3) for rank in range(8)):
        raise RuntimeError("This test requires SM103")
    candidates = (
        [os.environ["GLM53_TEXT_DONOR"]] if "GLM53_TEXT_DONOR" in os.environ else DONORS
    )
    donor = next(
        (Path(p) for p in candidates if (Path(p) / "config.json").is_file()), None
    )
    if donor is None:
        raise FileNotFoundError(f"No GLM5.3 text donor at {candidates}")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TEST_TMPDIR")) as tmp:
        mock_path = Path(tmp) / "mock"
        build_checkpoint(donor, mock_path)
        env = json.loads(
            Path(__file__).with_name("glm54_loop_vit_roles.json").read_text()
        )
        env["prefill"]["DISK_CACHE_PATHS"] = ",".join(
            str(Path(tmp) / f"prefill-disk-{rank}")
            for rank in range(int(env["prefill"]["WORLD_SIZE"]))
        )
        for role in env:
            if not os.access(env[role]["CUDAHOSTCXX"], os.X_OK):
                # Use the compiler and matching nvcc flags from --config=cuda13.
                for key in ("CC", "CXX", "CUDAHOSTCXX", "NVCC_PREPEND_FLAGS", "PATH"):
                    env[role][key] = os.environ[key]
                if not os.access(env[role]["CUDAHOSTCXX"], os.X_OK):
                    raise RuntimeError(
                        f"Missing CUDA host compiler {env[role]['CUDAHOSTCXX']}"
                    )
            # The Bazel launcher supplies CUDA libraries from its runfiles.
            library_paths = (
                os.environ.get("LD_LIBRARY_PATH", ""),
                env[role]["LD_LIBRARY_PATH"],
            )
            env[role]["LD_LIBRARY_PATH"] = os.pathsep.join(
                dict.fromkeys(
                    path
                    for value in library_paths
                    for path in value.split(os.pathsep)
                    if path
                )
            )
            env[role]["CUDA_COREDUMP_FILE"] = f"{tmp}/{role}.%h.%p.%t"
            if not Path(env[role]["TRITON_PTXAS_PATH"]).is_file():
                env[role]["TRITON_PTXAS_PATH"] = "/usr/local/cuda/bin/ptxas"
        common = (
            "--act_type BF16 --use_local 1 --use_local_preprocess 1 "
            "--cache_store_rdma_mode 1 --world_size 8 --ep_size 8 "
            "--load_method fastsafetensors --use_all_gather 0 --use_deepep_moe 0 "
            "--sp_model_type glm_5_mtp --gen_num_per_cycle 3 --sp_type eagle --sp_act_type bf16 "
            f"--sp_checkpoint_path {shlex.quote(str(donor))} "
        )
        runner = Glm54PDSmoke(
            task_info=TaskInfo(
                model_type="glm_5", model_path=str(mock_path), query_result=[]
            ),
            env_args={
                role: [f"{k}={v}" for k, v in values.items()]
                for role, values in env.items()
            },
            gpu_card="SM103_CU13",
            smoke_args={
                "prefill": common
                + "--role_type PREFILL --tp_size 8 --dp_size 1 --enable_cuda_graph 0",
                "decode": common + "--role_type DECODE --tp_size 1 --dp_size 8",
            },
        )
        state = runner.run()
        if not state.ret:
            raise RuntimeError(str(state))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
