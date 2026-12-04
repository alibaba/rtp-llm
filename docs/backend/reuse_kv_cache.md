### ReuseCache
In multi-turn conversation scenarios, multiple prompts often share common prefixes. The KV cache corresponding to these prefix tokens is identical, and reusing KV cache can reduce computation time for these repeated parts, lowering First Token Latency. Enable KV cache reuse by setting the environment variable `REUSE_CACHE=1`. The startup logs will show "reuse_cache: True" when enabled.
The environment variable `SEQ_SIZE_PER_BLOCK` specifies the number of sequences corresponding to each KV cache block.
**Note: ReuseCache cannot currently use flash attention due to mismatched lengths between Q and KV, requiring `--reuse_cache true` to be added in the CMD**

``` python
import os
from rtp_llm.pipeline import Pipeline
from rtp_llm.model_factory import ModelFactory, ModelConfig

model_name = "Qwen/Qwen-7B-Chat"
model_config = ModelConfig()
model = ModelFactory.from_huggingface(model_name, model_config)
pipeline = Pipeline(model, model.tokenizer)

generate_config = {
    "top_k": 1,
    "max_new_tokens": 100,
}

for res in pipeline("hello, what's your name", generate_config = generate_config):
    print(res.batch_response)

# This query can reuse the KV cache corresponding to the previous query.
# The 'reuse len' in the response's aux info indicates how much KV cache was reused. The reuse length is always an integer multiple of SEQ_SIZE_PER_BLOCK.
for res in pipeline("hello, what's your name? how old are you?", generate_config = generate_config):
    print(res.batch_response)

pipeline.stop()

```

## Reuse length by block origin

RTP attributes each complete logical block to the stage that finished computing it.
For example, with 16 tokens per block and a Prefill handoff at token count 20,
the first block is Prefill and a second block completed by Decode is Decode.
Copying or writing back a block preserves its known origin.

The metrics `rtp_llm_stream_cache_prefill_origin_reuse_length`,
`rtp_llm_stream_cache_decode_origin_reuse_length`, and
`rtp_llm_stream_cache_unknown_origin_reuse_length` count tokens in the prefix
actually reused by a request. Their sum gives its total reuse length. Historical
entries, unsupported metadata, and ambiguous sources contribute to unknown.

Remote attribution requires a KVCM server that stores `cache_key_metas` and an
RTP build linked against its matching client RPM (`KVCM_HAS_CACHE_KEY_META`).
RTP writes the one-byte tags `P` and `D` alongside the existing cache keys.

## Cache Tiers (L1 / L2 / L3)

Reused KV cache can live in three local tiers, each controlled by its own independent switch:

| Tier | Location | Switch | Required companion settings |
|------|----------|--------|-----------------------------|
| L1 | GPU device memory | `ENABLE_DEVICE_CACHE` (default on) | — |
| L2 | Pinned host memory | `ENABLE_MEMORY_CACHE` (default off) | `MEMORY_CACHE_SIZE_MB` |
| L3 | Local disk | `ENABLE_DISK_CACHE` (default off) | `DISK_CACHE_SIZE_MB`, `DISK_CACHE_PATHS` |

Device free-block headroom is managed by `BLOCK_TREE_DEVICE_EVICT_HIGH_WATERMARK_RATIO` (default 0.90)
and `BLOCK_TREE_DEVICE_EVICT_LOW_WATERMARK_RATIO` (default 0.82). Reaching the high occupancy watermark
triggers eviction toward the low watermark. Allocations can consume this headroom and reclaim cached
blocks on demand; blocks still referenced by requests or transfers may delay physical reclamation.
Scheduler admission separately uses `RESERVE_BLOCK_RATIO` (default 5%) to preserve headroom for
running requests to grow. This admission reserve is independent of the cache eviction watermarks.

FULL cache groups can override the shared watermarks independently in each tier:

| Tier | FULL low occupancy override | FULL high occupancy override |
|------|-----------------------------|------------------------------|
| Device | `BLOCK_TREE_FULL_DEVICE_EVICT_LOW_WATERMARK_RATIO` | `BLOCK_TREE_FULL_DEVICE_EVICT_HIGH_WATERMARK_RATIO` |
| Memory | `BLOCK_TREE_FULL_MEMORY_EVICT_LOW_WATERMARK_RATIO` | `BLOCK_TREE_FULL_MEMORY_EVICT_HIGH_WATERMARK_RATIO` |
| Disk | `BLOCK_TREE_FULL_DISK_EVICT_LOW_WATERMARK_RATIO` | `BLOCK_TREE_FULL_DISK_EVICT_HIGH_WATERMARK_RATIO` |

Both values default to `-1`, which inherits that tier's shared watermarks. To
override a tier, set both values with `0 < low < high <= 1`; setting both to `0`
disables watermark eviction only for FULL in that tier. SWA and LINEAR continue
using the shared watermarks. Partial pairs and invalid ratios are startup errors
for enabled tiers. On-demand reclamation and cross-group eviction dependencies
are unchanged. CLI flags use the corresponding lowercase names.

All eight combinations are valid, including L2-only and L3-only deployments. Enabling a tier
without its capacity or path settings is a startup error rather than a silent downgrade, so a
misconfiguration never degrades quietly into a smaller cache than intended.

When MULTI_TASK_PROMPT is configured, the server automatically enables `REUSE_CACHE` and L1 to
preserve the existing static system-prompt behavior. Disable MULTI_TASK_PROMPT when testing a pure
L2-only or L3-only configuration.

`REUSE_CACHE` remains the deployment master switch: with it off, no tier is consulted or written.
By default, a request must also set `reuse_cache=true` (the default) to use prefix-cache lookup
or store its KV for later reuse.

### Lookup and store targets

The deployment switches select the local tiers used for lookup and storage. The per-request
`enable_device_cache`, `enable_memory_cache` and `enable_disk_cache` fields remain accepted for
protocol compatibility, but do not change this local-tier policy.

- **Lookup** may use any enabled local tier, plus the configured remote backend.
- **Storage after successful completion** selects one local target: L1 (DEVICE), then L2
  (HOST), then L3 (DISK). Lower-tier demotion is a separate operation.

With cache reuse enabled, the local-tier rules are:

| Enabled local tiers (deployment) | Lookup may use | Request-completion store target |
|---------------------------------|----------------|---------------------------------|
| None | None locally | None |
| L1 | L1 | L1 |
| L2 | L2 | L2 |
| L3 | L3 | L3 |
| L1, L2 | L1, L2 | L1 |
| L1, L3 | L1, L3 | L1 |
| L2, L3 | L2, L3 | L2 |
| L1, L2, L3 | L1, L2, L3 | L1 |

Remote caching requires a backend enabled and initialized by the deployment configuration.
Every DEVICE insert also prepares a remote upload when that backend exists, including
resident inserts and duplicate keys. HOST/DISK inserts do not upload. Remote writes are
asynchronous, submitted outside the tree lock, and do not delay insert until I/O completes;
a failed upload does not roll back the DEVICE cache entry.

The request's `enable_remote_cache` field remains accepted but does not control this DEVICE
upload path or remote lookup admission. A remote-only deployment can still look up remote
entries, but has no request-completion store target. Direct REMOTE inserts are unsupported.
Backend availability does not bypass successful completion, `reuse_cache`, or allocator
resource eligibility checks required to reach a DEVICE insert.

### KVCM remote cache

KVCM remote caching requires compatible SDK/Manager dependencies and a build with remote-cache support.
Enable it with `--enable_remote_cache 1` and configure the Manager with `--kvcm_server_address`.
For PACE, set `--kvcm_model_sdk_config '[{"type":"pace"}]'` (`RECO_MODEL_SDK_CONFIG`).

The following arguments have equivalent upper-case environment variables:

| Argument | Default | Meaning |
|---|---:|---|
| `--kvcm_read_backend_type` | 0 | 0=regular query; 1=3fs, 2=mooncake, 3=PACE, 4=NFS, 5=VCNS 3fs |
| `--kvcm_min_replica_count` | 0 | Minimum readable replicas for StartWrite; the server treats 0 as 1 |

See [KV cache event publisher](kv_cache_event_publisher.md) for HBM reporting.

#### Remote cache metrics

KVCM reuses the Remote KV Cache dashboard's `rtp_llm_remote_*` metrics.

- **TP rank 0:** match/read/write QPS, failures, latency and counts; writes also time StartWrite, broadcast and FinishWrite.
- **SDK failures:** TP rank 0 counts each failed read/write task with a confirmed SDK failure once, tagged `mode=read/write`, even when multiple ranks fail. Workers return an SDK failure flag in the existing RPC response. Missing flags are unknown; RPC failures and pre-SDK rejection are not counted as confirmed SDK failures.
- **SDK latency/block counts:** retain the existing TP rank 0 local samples and `mode=read/write` tags.
- Read tokens include CP via the canonical key stride. Committed write blocks count logical keys once, without TP/group duplication.
- Write QPS includes replica-sufficient skips; these report zero blocks and broadcast time.
- Latency is in microseconds, includes failures/timeouts and excludes executor queueing. FinishWrite includes session cleanup.
- `remote_valid_hit_ratio` includes the local prefix and is sampled only when remote matching adds reusable blocks.

### Ignoring request cache switches

Setting `RTP_LLM_IGNORE_REQUEST_CACHE_SWITCHES=1` (default off) ignores the request's
`reuse_cache` switch for lookup and storage. Local tiers and DEVICE uploads already follow
deployment policy regardless of this setting. It does not enable a tier disabled by the
deployment, and deployment-level `REUSE_CACHE=0` still disables reuse entirely.

# MultiTaskPrompt
Create static cache for long-text System Prompts, directly reading KV cache from static cache in each request instead of recomputing. This method can significantly reduce the model's First Token Latency.

## Usage
### MultiTaskPrompt
rtp-llm specifies the system prompt information file that needs static caching through the `--multi_task_prompt` parameter. The format is similar to the following:
``` json
[
    {"task_id": 1, "prompt": " <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>"},
    {"task_id": 2, "prompt": "你是一个严谨的程序员，你接下来需要非常谨慎的思考并回答以下问题:"}
]
```
You can also pass the above JSON through the `multi_task_prompt_str` environment variable.

After startup, the model will run the above system prompts and cache the KV cache in GPU memory. During subsequent runs, if a task_id is specified, this prefix can be used. Demo is as follows:
**Note: MultiTaskPrompt cannot currently use flash attention due to mismatched lengths between Q and KV, requiring the environment variable `export ENABLE_FMHA=OFF` to be configured before running the code**

``` python
import os
from rtp_llm.pipeline import Pipeline
from rtp_llm.model_factory import ModelFactory, ModelConfig

os.environ["MULTI_TASK_PROMPT"] = "/path/to/file"
# os.environ["MULTI_TASK_PROMPT_STR"] = "{json str}"
model_name = "Qwen/Qwen-7B-Chat"
model_config = ModelConfig()
model = ModelFactory.from_huggingface(model_name, model_config)
pipeline = Pipeline(model, model.tokenizer)

# Using system prompt with task_id=1 to concatenate the request
generate_config = {
    "top_k": 1,
    "max_new_tokens": 100,
    "task_id": "1"
}

for res in pipeline("hello, what's your name", generate_config = generate_config):
    print(res.batch_response)

# Not using system prompt
generate_config = {
    "top_k": 1,
    "max_new_tokens": 100,
}

for res in pipeline("hello, what's your name", generate_config = generate_config):
    print(res.batch_response)

pipeline.stop()

```

### Note:
MULTI_TASK_PROMPT is served out of L1. When configured, it automatically enables `REUSE_CACHE`
and `ENABLE_DEVICE_CACHE`, preserving the existing behavior.
When a task ID is specified, the system prompt of the task_id is used to concatenate the request, and the longest matching historical request is found in the KV cache to reuse the KV cache.
When no task ID is specified, the user's prompt is used to find the longest matching historical request in the KV cache to reuse the KV cache.

### Local BTC device transfers on CUDA 13

Select the copy implementation at startup with `BTC_DEVICE_COPY_BACKEND` (CLI `--btc_device_copy_backend`). The default `auto` preserves the branch's existing routing. Explicit backends use the configured transfer workers and CRC workspace slots in both directions.

| BTC_DEVICE_COPY_BACKEND | ENABLE_CRC | Payload transfer | HOST/DISK record |
|---|---|---|---|
| `3d` | `1` | Batched 3D DMA | Payload, alignment padding and CRC32C footer |
| `3d` | `0` | Batched 3D DMA | Payload only |
| `staged` | `1` | Existing gather/scatter and staging copy | Payload, alignment padding and CRC32C footer |
| `staged` | `0` | Same staged payload route with checksum disabled | Payload only |

With 3D + CRC the GPU checks the device source on eviction and the device destination on load. A successful completion covers the payload transfer and the checksum. For persistent cache reuse, use the same checksum setting that wrote the records.
