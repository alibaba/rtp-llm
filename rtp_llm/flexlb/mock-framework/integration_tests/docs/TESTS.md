# Master Python 集成测试清单

## 调度与派发

### [BATCH 派发](../tests/test_batch_dispatch.py)

- `test_batch_request_is_enqueued_and_fetches_a_complete_stream` Master 代发入队，Prefill 返回完整生成流，Master 记录请求完成。
- `test_prefill_dispatches_fourth_batch_after_capacity_is_released` 每批 6 条、最多 3 批在途。前三批无论是否已回 ACK，第四批都等容量释放再派发。每条只派发并执行一次。

### [NON_BATCH 派发](../tests/test_non_batch.py)

- `test_non_batch_route_only_executes_after_client_starts_engine_rpc` DIRECT 和 QUEUE 模式下，Worker 都等客户端发起生成请求才执行。

### [凑批窗口](../tests/test_batch_collection_window.py)

- `test_fixed_window_dispatches_when_full_or_when_window_expires` 凑满 3 条时在 1500 ms 内派发，只有 1 条时等窗口到期再派发（允许 1 ms 误差）。

### [准入和 ACK](../tests/test_enqueue_rpc.py)

- `test_prefill_backlog_dispatches_in_configured_order` FIFO 按入队顺序派发。PRIORITY 先派发高优请求，同优先级按入队顺序。每条只执行一次。
- `test_slow_admission_keeps_schedule_pending_until_engine_accepts` Engine 准入前，调度请求保持等待。准入后，请求可以完成。
- `test_late_ack_preserves_the_original_terminal_state` 请求取消或超时后，迟到的 ACK 不改变原终态。
- `test_healthy_worker_completes_while_other_worker_has_an_unanswered_enqueue` 一个 Worker 迟迟不回 ACK，另一个 Worker 仍能完成请求。
- `test_execution_failure_is_reported_once_and_not_retried` 执行失败只产生一次失败终态，不重试。后续请求仍能完成。

### [突发和积压](../tests/test_load_baselines.py)

- `test_cold_start_burst_drains_without_losing_requests` 冷启动就绪后立即发出的 12 条请求全部成功，且各执行一次。
- `test_predicted_execution_cap_splits_queued_work_and_all_batches_finish` 预测执行时间上限会拆分批次，所有请求仍能完成。
- `test_prefill_keeps_dispatching_until_its_backlog_drains` 容量释放后排空 20 条积压请求，每批最多 4 条，每条只执行一次。

## 请求与容量

### [请求生命周期](../tests/test_request_lifecycle.py)

- `test_client_deadline_cancels_a_queued_request` 客户端超时会取消排队中的请求，且该请求不会执行。后续请求仍能完成。
- `test_duplicate_request_id_does_not_take_original_request_ownership` 重复 ID 返回 `8406`。原请求继续在原批次中完成，且只执行一次。

### [Frontend Fetch](../tests/test_frontend_fetch.py)

- `test_frontend_records_a_single_terminal_per_fetch` Frontend 正常 Fetch 成功，超期 Fetch 返回 `NOT_FOUND`。每条请求只有一个终态、只执行一次，在途归零后新请求仍能拿到完整生成流。
- [`test_frontend_fetch_completes_before_enqueue_ack_with_worker_status`](../tests/test_frontend_ack.py) ACK 未回时，Master 凭 Worker 状态推进调度，Frontend 仍能完成 Fetch。迟到 ACK 不重复派发、执行或结束请求，最终在途归零。

### [Decode 抢占](../tests/test_preemption.py)

- `test_reserved_decode_capacity_serves_high_priority_then_original_request` Decode 预留容量只有一个时，高优请求使原低优请求重新排队。两条请求按高优、低优的顺序派发，各派发一次并完整结束。
- `test_decode_preemption_waits_for_actual_cancel_effect` Cancel 未送达或尚未释放 Decode 容量时，高优请求均返回 `8431`。前一种情况下原请求可以完成，后一种情况下原请求的 Fetch 返回 `8429`。容量释放后恢复接流。

### [Decode 容量](../tests/test_decode_capacity.py)

- `test_decode_capacity_rejects_only_excess_requests_and_recovers` Decode 请求槽或 KV 预算耗尽时，仅超额请求返回 `8431`。容量释放后恢复接流。

### [扩缩容恢复](../tests/test_scale_recovery.py)

- `test_light_scale_in_keeps_capacity_heavy_scale_in_rejects_and_scale_out_recovers` Prefill 从 3 台缩到 2 台时，并发 2 条都成功。缩到 1 台时，一条执行、另一条排队超时。改发单条或扩回 2 台后恢复。

## 集群与指标

### [Worker 发现和清退](../tests/test_prefill_discovery_and_retirement.py)

- `test_unresponsive_discovered_prefills_cannot_receive_requests` 发现 1 台或 2 台不回状态的 Worker 时，请求仍只派发给健康节点。
- `test_killed_prefill_keeps_discovery_entry_but_master_routes_to_survivor` 被杀 Worker 的地址仍在发现列表时，Master 只向存活节点派发。
- `test_two_previously_healthy_prefills_missing_status_are_retired` 两台原本健康的 Worker 停止回状态后均被清退，存活节点继续接流。
- `test_replacement_prefill_serves_after_original_is_removed` 旧 Worker 退役后，由新加入的健康节点接流。
- `test_prefill_scale_to_zero_rejects_requests_until_worker_is_restored` Prefill 缩到零并清退旧 Worker 后，DIRECT 请求返回 `8402` 且无路由。补回 Worker 后恢复。

### [缓存索引和亲和](../tests/test_cache.py)

- `test_master_indexes_warm_prefix_and_removes_retired_worker_index` 全局索引记录热 Worker 的缓存 key。该 Worker 退役后 key 消失，冷 Worker 可以接流。
- `test_affinity_controls_routing_when_cached_worker_is_busier` 热 Worker 更忙时，额外成本在上限内就选它并复用 16 个 token，超过 5 ms 上限时改选冷 Worker。
- `test_retiring_prefill_keeps_shared_cache_key_on_surviving_worker` 两台 Worker 共享同一个缓存 key，退役一台后只移除该 Worker 的映射。

### [KVCM 选址](../tests/test_kvcm_routing.py)

- `test_kvcm_match_changes_the_prefill_selected_by_master` 同一前缀在 KVCM 无匹配、匹配热 Worker、移除匹配后，Master 依次选冷、热、冷 Worker。

### [Master 切换](../tests/test_master_ha.py)

- `test_election_and_takeover_have_separate_request_success_rates` 从故障发生到首次观测到新主，成功率须为 100%。观测到新主后的 15 秒内，成功率须 ≥90%。
- `test_standby_routes_then_takes_over_and_keeps_leadership` 主节点优雅停机时，备机接管，在途生成流完整结束。旧主恢复后不抢主。
- `test_standby_reuses_warm_prefill_in_local_fallback_before_election` 主机不可达且备机尚未当选时，备机可以本地派发，完整生成并复用 16 个 token。
- `test_master_takeover_preserves_warm_prefill_and_unique_execution` 强杀主节点并接管后，热前缀仍可复用，每条请求只执行一次。

### [Prometheus 指标](../tests/test_metrics.py)

- `test_prometheus_scrapes_exact_worker_queue_depth` 核对 Prometheus 的队列深度、批大小、派发次数和在途数量与实际请求一致。请求完成后，在途指标归零。
