"""Production URL -> preprocessing IPC -> scheduler -> ready embedding benchmark."""

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from rtp_llm.config.py_config_modules import ProfilingDebugLoggingConfig, VitConfig
from rtp_llm.multimodal.mm_process_engine import MMProcessEngine
from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm54_vit import (
    Glm54ImageEmbedding,
    configure_glm54_vit,
)
from rtp_llm.ops import MMPreprocessConfig, MultimodalInput
from rtp_llm.utils.base_model_datatypes import MMUrlType, VitParameters


def load(checkpoint):
    torch.set_num_threads(8)
    p = Path(checkpoint)
    hf = json.loads((p / "config.json").read_text())
    cfg = SimpleNamespace(
        hidden_size=hf.get("text_config", hf)["hidden_size"],
        mm_model_config=SimpleNamespace(),
        mm_related_params=VitParameters(),
    )
    configure_glm54_vit(cfg, hf, str(p))
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        m = Glm54ImageEmbedding(cfg.mm_related_params)
    finally:
        torch.set_default_dtype(dtype)
    index = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.visual."
    files = {v for k, v in index.items() if k.startswith(prefix)}
    state = {}
    for name in sorted(files):
        with safe_open(str(p / name), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    state[k[len(prefix) :]] = f.get_tensor(k)
    m.visual.load_state_dict(state, strict=True)
    m.visual.eval().cuda()
    del state
    print(
        "loaded real ViT",
        sum(p.numel() for p in m.visual.parameters()),
        torch.cuda.get_device_capability(),
        flush=True,
    )
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--inference-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--accuracy", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--count", type=int, default=96)
    ap.add_argument("--concurrencies", default="1,4,8,16,32")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    checkpoint = Path(a.checkpoint).resolve()
    root = Path(a.inference_dir).resolve()
    job = Path(a.output_dir).resolve()
    job.mkdir(parents=True, exist_ok=True)
    os.chdir(job)
    if (
        a.count <= 0
        or a.repeats <= 0
        or any(int(c) <= 0 for c in a.concurrencies.split(","))
    ):
        ap.error("counts and concurrencies must be positive")
    cases = [json.loads(x) for x in (root / "cases.jsonl").read_text().splitlines()]
    if not cases or (a.accuracy and a.count > len(cases)):
        ap.error("accuracy count must not exceed the nonempty dataset")
    picks = [
        cases[i]
        for i in [
            0,
            7,
            51,
            75,
            103,
            129,
            160,
            195,
            210,
            245,
            273,
            299,
            312,
            348,
            401,
            477,
            500,
            513,
            542,
            553,
            601,
            650,
            689,
            699,
            700,
            741,
            782,
            812,
            880,
            899,
            905,
            947,
        ]
        if i < len(cases)
    ]
    shuffled = list(cases)
    random.Random(1778).shuffle(shuffled)
    selected = []
    seen = set()
    for case in picks + shuffled:
        if case["sha256"] in seen:
            continue
        seen.add(case["sha256"])
        selected.append(case)
        if len(selected) >= max(a.count, 32):
            break
    if a.accuracy:
        selected = cases[: a.count]
    urls = [
        "data:"
        + x["mime"]
        + ";base64,"
        + base64.b64encode((root / "images" / x["image"]).read_bytes()).decode()
        for x in selected
    ]
    model = load(checkpoint)
    cfg = SimpleNamespace(
        mm_model_config=SimpleNamespace(mm_position_ids_style=2),
        mm_related_params=VitParameters(),
    )
    cfg.mm_related_params.preprocess_batch_size = 1
    vc = VitConfig()
    vc.use_local_preprocess = False
    vc.mm_preprocess_max_workers = 4
    vc.vit_concurrency = 32
    vc.vit_max_queue_size = 64
    vc.gpu_max_batch_size = 8
    vc.gpu_batch_wait_ms = 2
    vc.gpu_prefetch_batches = 1
    vc.mm_cache_gpu_max_bytes = 0
    vc.mm_cache_cpu_max_bytes = 0
    vc.mm_hash_key_cache_max_bytes = 0
    vc.url_cache_item_num = 0
    vc.disable_access_log = True
    vc.mm_timeout_ms = 180000
    engine = MMProcessEngine(
        model, cfg, vc, ProfilingDebugLoggingConfig(), device="cuda:0"
    )
    batch_rows = []
    original = model.batched_embedding
    profiled = False

    def record(data, types, **kwargs):
        nonlocal profiled
        batch_rows.append(
            {
                "media": len(data),
                "patches": sum(x[0].shape[0] for x in data),
                "grids": [x[1].tolist() for x in data],
            }
        )
        if a.profile and not profiled and len(data) > 1:
            profiled = True
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                with_stack=True,
            ) as prof:
                with torch.profiler.record_function("GLM54.batched_embedding"):
                    result = original(data, types, **kwargs)
            prof.export_chrome_trace(str(job / (a.arm + "-trace.json")))
            return result
        return original(data, types, **kwargs)

    model.batched_embedding = record
    output = job / (a.arm + "-engine.json")
    runs = []

    def request(i, tag):
        case = selected[i % len(selected)]
        media = MultimodalInput(
            urls[i % len(selected)],
            MMUrlType.IMAGE,
            torch.empty(0),
            MMPreprocessConfig(),
        )
        start = time.perf_counter()
        results = engine.get_embedding_result(
            [media], timeout_ms=180000, request_id=i, input_inspection_enabled=False
        )
        assert len(results) == 1
        # get_embedding_result synchronizes the producer before returning.
        elapsed = time.perf_counter() - start
        if a.accuracy:

            def signature(value):
                if isinstance(value, torch.Tensor):
                    t = value.detach().contiguous().cpu()
                    return dict(
                        shape=list(t.shape),
                        dtype=str(t.dtype),
                        sha256=hashlib.sha256(
                            t.reshape(-1).view(torch.uint8).numpy().tobytes()
                        ).hexdigest(),
                    )
                if isinstance(value, (list, tuple)):
                    return [signature(x) for x in value]
                if isinstance(value, dict):
                    return {str(k): signature(v) for k, v in value.items()}
                return value

            r = results[0]
            return dict(
                id=case["id"],
                embeddings=signature(r.embeddings),
                position_ids=signature(r.position_ids),
                extra_input=signature(r.extra_input),
                feature_hashes=signature(r.feature_hashes),
            )
        return elapsed, sum(x.shape[0] for x in results[0].embeddings)

    try:
        if a.accuracy:
            for concurrency in map(int, a.concurrencies.split(",")):
                batch_rows.clear()
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=concurrency
                ) as pool:
                    values = []
                    for value in pool.map(
                        lambda i: request(i, "accuracy"), range(a.count)
                    ):
                        values.append(value)
                        if len(values) % 100 == 0:
                            print("accuracy", concurrency, len(values), flush=True)
                (job / (a.arm + "-accuracy-c" + str(concurrency) + ".json")).write_text(
                    json.dumps(
                        dict(
                            arm=a.arm,
                            concurrency=concurrency,
                            results=values,
                            batches=list(batch_rows),
                        ),
                        indent=2,
                    )
                )
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: request(i, "warmup"), range(len(selected))))
        for concurrency in map(int, a.concurrencies.split(",")):
            for repeat in range(a.repeats):
                batch_rows.clear()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=concurrency
                ) as pool:
                    values = list(
                        pool.map(
                            lambda i: request(i, f"{concurrency}-{repeat}"),
                            range(a.count),
                        )
                    )
                elapsed = time.perf_counter() - start
                latencies = sorted(v[0] for v in values)
                n = len(latencies)
                row = dict(
                    concurrency=concurrency,
                    repeat=repeat,
                    requests=n,
                    elapsed_s=elapsed,
                    qps=n / elapsed,
                    p50_ms=latencies[n // 2] * 1000,
                    p99_ms=latencies[min(n - 1, int(n * 0.99))] * 1000,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    output_tokens=sum(v[1] for v in values),
                    batches=list(batch_rows),
                )
                runs.append(row)
                print(
                    json.dumps({k: v for k, v in row.items() if k != "batches"}),
                    flush=True,
                )
                output.write_text(
                    json.dumps(
                        dict(
                            arm=a.arm,
                            config=vars(vc),
                            runs=runs,
                            input_ids=[x["id"] for x in selected],
                        ),
                        indent=2,
                        default=str,
                    )
                )
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
