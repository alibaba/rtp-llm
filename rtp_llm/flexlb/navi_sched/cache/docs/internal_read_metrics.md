# SPI 内部读取归因

`cache.client_operation_*` 保留原有 SDK 调用指标；操作码 16、17 专用于 SPI 内部读取，不是网络协议 `Action`。对外 GET 仍为 2，读取成功 Key/Chunk/大小指标不混入这两种内部读取。代码库现有操作码未占用 16、17。

| operation | purpose | 实际调用 |
| --- | --- | --- |
| 16 | metadata_index_read | `_load_objects(metadata=True)` 对该 case/lineage 的内部索引流执行 `_client._get` |
| 17 | legacy_fallback_read | 新版文件读取返回 None 后，对旧版整 session/root 执行 `_client._get` |

每次实际内部 `_get` 在 finally 中汇报一次：返回 bytes 对象为 status0，None 为 MISS/status1，异常为 status100。空 bytes 对象仍为成功、大小0，与原 `_get` 返回语义一致。错误原样交给原有 SPI 错误包装，不改变回退顺序；指标或日志失败不影响结果。`read_snapshot` 复用已读取索引时不重复产生读取事件。

复用指标为 `client_operation_qps`、`client_payload_bytes_per_second`、`client_operation_latency_ms`，原有 app/host/deployment 标签不变。字节是这次 `_get` 返回的已校验连续前缀流大小，包含 NSC2 记录 framing，不是解码后的 Tensor 净大小，也不是物理 RPC 传输总量。RPC 重试、被丢弃块和读取失败前已传输的数据仍以原 `cache.payload_bytes_per_second` / `cache.operation_qps` 查看。不能直接要求每个小时间窗口两者相等。

内部读取可能由 HEAD、GET、PUT、put_tensors 的索引查询触发。每次 `_publish_metadata` 先读内部索引；watermark 与 previous 不一致时还可能读取对象重建索引。没有请求用途或 key 证据时，不能仅凭物理吞吐归因为模型恢复、其他 App 或某条回退路径。

客户端 native `refreshIdleRates` 单独预置 16/17 的 status0/1/100 QPS0和成功吞吐0，不调用一次假的业务操作造零，不产生延迟、大小、SUMMARY 或服务端16/17样本。该零值预置需要重编 native；旧2bb二进制不能声称包含此能力。

返回流至少32MiB时，输出受控事件 `navi_sched_cache_large_internal_read`，只有 purpose、key_hash、bytes、elapsed_ms。key_hash 必须为64位小写十六进制，不输出 URI、路径、租户、对象名、数据或异常正文。整个 Python 进程最多每60秒8条，所有 backend 实例共享限额；丢弃多余诊断日志不会丢弃指标。限额用短临界区锁，无新线程、网络请求、数据下载或校验哈希。当前不额外汇报 parent operation；不能将一条内部事件直接等同于完整父 SPI 调用。

大盘生成器新增各自的 QPS、吞吐、内部 `_get` 端到端延迟六图，使用原有 App/Deployment/唯一 Host 选择器。QPS/延迟按 status 区分，吞吐只计 status0。计时含 `_get` 的发现、LIST、分块请求、校验与重组，不含后续 SPI 记录解析，不称纯网络延迟。容器资源及网络面板结构不变。新指标实际线上采集、变量联动和发布回读须在新 SDK 上线后验收，不能以旧 op2 数据冒充16/17真实事件。
