# Flash DSpark CRC memory-cache smoke

Target: `//rtp_llm/test/smoke:smoke_v4_flash_pd_cp2ep2_dp2ep2_dspark_cprr_crc_memory_sm103`.

This CUDA13 x86 test uses four GPUs for CP2/EP2 prefill and DP2/EP2 decode. Both roles use CP page-RR (`seq_size_per_block=256`, `kernel_seq_size_per_block=128`). Prefill enables DEVICE and HOST caching. Decode receives the P/D transfer and runs DSpark with CUDA graphs.

The prefill block tree first inserts reusable blocks into DEVICE. The DEVICE eviction watermarks are `low=1e-12` and `high=2e-12`. For each nonempty 32-bit block pool, the high watermark rounds up to one block and the low watermark rounds down to zero. Eviction moves eligible DEVICE cache entries into HOST between requests. The deployment disables DISK and remote caching, so the repeated request exercises a HOST-to-DEVICE CRC transfer. The `reuse_cache` request option enables lookup and publication.

The test uses the CI checkpoint `/mnt/nas1/hf/DeepSeek-V4-Flash-DSpark` for both target and draft, matching the existing DSpark smoke. It must include DSpark `mtp.*.markov_head` and confidence-head weights; the ordinary MTP-only checkpoint is not equivalent. Verify that this directory, all indexed weight shards, and the tokenizer are available in the test container before running.

The standard fixture sends four requests in sequence.

1. Send the one-token seed request to publish a reusable prefix on DEVICE.
2. Send a one-token request with a different first block. Publishing that block triggers a watermark check after the seed request has released its blocks. The seed blocks are now eligible to move to HOST. The runner waits 10 seconds between requests for asynchronous transfers to settle.
3. Repeat the seed request. Require `reuse_len=local_reuse_len=memory_reuse_len=512`, `disk_reuse_len=0`, and positive `memory_cache_load_us` and `memory_cache_load_blocks` in `cache_timing`. Remote caching is disabled, so `remote_cache_load_blocks` must be zero. Both counters count device destination blocks across KV groups for transfers completed by this request. A remote match alone or a transfer owned by another request contributes zero.
4. Send the DashSc counting request and check that it generates at least 16 tokens and includes both number endpoints. Match its request ID to the frontend `rpc_completed` log. The top-level `cache_timing` and `prefill_batch` retain the first available prefill measurements. Each is null if the request ends before the engine provides it. The nested `aux_info` describes the last decode frame and includes the prefill and decode cache timings and `pd_cache_load_time_us`.

The native one-token requests finish on prefill. Each fixture's `compare_config.required_aux_info` gives the expected fields in the client's `aux_info`. The warm short-prefix response must report 512 hit tokens, 42 compute tokens and a positive HOST load time. The warm long-prefix response must report 8,192 hit tokens and 157 compute tokens. The comparer also checks all seven microsecond counters, the batch ID, token totals and, when supplied, `gap_ms = actual_ms - predicted_ms`. Decode timing and P/D transfer duration must be absent or null on these responses. Requests run sequentially, so the measured warm request owns its HOST-to-DEVICE transfer.

The companion target `//rtp_llm/test/smoke:smoke_v4_flash_pd_cp2ep2_dp2ep2_dspark_cprr_large_batch_crc_memory_sm103` publishes both short and long prefixes before the independent request. It then reads both prefixes, requiring 512 and 8,192 HOST reuse tokens respectively and a positive memory load time for each.

The HOST-cache hit must exercise the default CRC path on this CUDA13 build. Retain the `BlockTree CRC32C enabled:` startup records and the HOST-cache reuse assertions below to confirm that the test stores and reloads cache with CRC enabled. Require no unexpected checksum/compute failures and DSpark initialization in the server logs. Do not bypass CRC or replace DSpark with MTP to obtain a pass.

## Evidence from the server logs and responses

Keep `SAVE_RESPONSE=False`, `SAVE_LOGITS=False`, and `SAVE_HIDDEN_STATES=False` in the test environment. Each of these, when `True`, makes the comparers skip assertions; do not use `rewrite_smoke` for this regression.

The final DashSc request checks `min_generated_ids >= 16` and the required `content_contains` strings through `DashScGrpcComparer`. Those output checks do not by themselves prove speculative proposal execution. This target enables `LOG_LEVEL=DEBUG` on decode: within the counting request's execution interval, require both `decode dspark propose model model_input:` and a subsequent `[MTP decode] target model verify forward end`. Match the `trace_ids` / `request_id` in the model-input record to the live request where available. Exclude server startup, CUDA-graph capture, and warmup records; the initialization message `[DeepSeekV4DSparkModel] fixed gamma=3` alone is insufficient.

Open the native `smoke_actual/...query_*.json` artifacts to see the returned `aux_info.cache_timing` and `aux_info.prefill_batch` alongside `aux_info.cost_time`. The test log records the same object with the case name. Keep the test log and the `prefill_logs/` and `decode_logs/` directories. For a one-token prefill response, the top-level fields report reuse while the phase-specific reuse fields can be zero because the remote-generate response merge has not run. Look for CRC-enabled startup records on the prefill workers alongside the HOST reuse assertions.

## Execution

Use a CUDA13 build with four SM103 GPUs and the checkpoint described above. From the repository root, run:

```bash
bazel test //rtp_llm/test/smoke:smoke_v4_flash_pd_cp2ep2_dp2ep2_dspark_cprr_crc_memory_sm103 \
  --config=cuda13 \
  --run_under=//rtp_llm/test/utils:gpu_lock \
  --nocache_test_results \
  --test_env=SMOKE_KEEP_SERVER_ALIVE=False \
  --test_timeout=3600
```

The target is also registered in `//rtp_llm/test/smoke:smoke_cuda13_x86`. Keep golden comparisons enabled and avoid running the smoke alongside a GPU benchmark.

CRC failure dumps are written under `${LOG_PATH:-logs}/kv_cache_crc/rank_<rank>/`. Retain that directory, the test log, server logs, and response artifacts when investigating a failure. After the test, confirm that its server processes have stopped and released their GPUs.

## Checking the prefill latency formula

The native HTTP endpoint defaults to full diagnostics. With `generate_config.aux_info=false`, each measured frame includes `input_len`, `output_len`, `step_output_len`, and `reuse_len`. It also includes `cache_timing` when measured and `prefill_batch` on the prefill frame. The V4.1 PD smoke saves both streams as `cache_timing.sse` and `basic_aux_info.sse`.

Set `RTP_LLM_PREFILL_FORMULA` in the prefill process environment before startup to the master's `router.roles.prefill.executionTimeEstimator.expression`. Enable `kmonitorEnableLogFileSink=true` on prefill for the report. Send a native request with `yield_generator: true` and read `aux_info.prefill_batch` from the first prefill frame. Both the default response and explicit `generate_config.aux_info: false` include the measured batch. For `0.00855*sum(computeTokens) + 0.000000189*sum(computeTokens)*sum(computeTokens)`, evaluate the expression once using the batch's `compute_tokens` total. Compare it with `predicted_ms` and verify that `gap_ms` equals `actual_ms - predicted_ms`.

For aggregate error, use an isolated traffic window. Set `START_MS` before sending requests and `END_MS` after the last metric flush, both in Unix epoch milliseconds. Pass the prefill engine logs for that window. The report counts each measured batch once, including batches shared by several requests.

```bash
python3 rtp_llm/flexlb/tools/online_eval/prefill_formula_report.py \
  --start-ms "$START_MS" --end-ms "$END_MS" "$PREFILL_LOG_DIR"/engine-*.log
```
