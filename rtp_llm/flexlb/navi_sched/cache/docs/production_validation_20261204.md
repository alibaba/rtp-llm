# 2026-12-04 部署与业务验证记录（验收进行中）

本记录区分当前生产版本、下一轮候选版本和独立诊断。它不表示整项目验收完成。

## 当前缓存集群

用户后续明确将规格改为每节点 16 CPU / 120 GiB；这覆盖最初目标中的 96 GiB。当前为 NA61 的 10 个纯 CPU 节点，每节点预留 5 GiB、缓存预算 115 GiB。Whale/Carbon 发布服务，应用不自注册 VIP；客户端通过 GIG 订阅并连接全部节点。

10 台实际镜像均为 `sha256:90550025f47524fcde05b6a006f343fadd06c204d3980928712a9c4e731cbd91`，包内 native SHA256 为 `2bbf8f85b433a87d627cabe88c552db52a2f7235ffb1fff40c80807ece4fa65b`。2026-12-04 07:39 北京时间复查全部健康。安装文件身份与运行进程内存身份有不同证据强度；未使用进程内存读取来冒充更强证明。

## 持续业务观测

当前主任务为 Omega workflow 6281570 / child 6281601。07:40 左右实际 212 个 worker 在运行、210 个就绪；1500 是目标，尚未证明实际达到。主任务日志持续出现生成、交付验证和提交完成。没有为诊断停止主任务。

全量 905 节点就绪后的 5269 秒连续窗口（半开区间 `[1796332661000, 1796337930000)` 毫秒）记录如下：

| 范围 | 实际观测 | 口径 |
| --- | --- | --- |
| 主任务客户端 | 48304 次成功写入，828731313892 字节 | 写入操作与逻辑字节，不是完成推理请求数 |
| 主任务客户端 | 34 次成功读，52637 字节 | 不能当作模型张量恢复证据 |
| 主任务客户端 | 13928 次删除成功、1741 次未命中 | 未命中不算传输失败 |
| 共享服务端 | 1889343 次 Chunk 写入，1660100396674 字节 | 包含副本及同集群其他客户端 |
| 主任务客户端与共享服务端 | 被查询的读写失败、GET/LIST 无回复序列均为 0 | 32 条 rate 序列每秒完整；不扩展为所有系统错误均不存在 |

07:34:20–07:39:20 的独立 300 秒窗口又记录客户端写入 1842 次、31021264858 字节，读写失败与 GET/LIST 无回复为 0。10 台服务端同窗口 RSS 利用率采样峰值约 37.54%，cgroup 内存利用率采样峰值约 37.79%。这些是采样峰值，不是真正瞬时高水位。

## 数据与恢复正确性

当前主任务中已观察到真实正步模型恢复。两个请求的同 case/lineage 事件链和不可变交付凭据独立核验：加载第 3 步状态，恢复 3 步，仅执行 1 次模型计算，最终交付视频。两个视频 HEAD 长度分别为 8345567 和 8757528 字节。只读元数据检查没有把视频或张量全文再下载作为恢复流量。

这些已证事件发生在 905 全量发布之前，不能用它们解释之后 87 分钟窗口的 52 KB 成功读取。日志检索存在返回旧时间包及分页不一致的覆盖缺口，不能断言后续从未恢复。

独立真实 GPU 冷恢复还证明恢复后的第 4 步 tensor 与不中断基准 SHA256 一致；该诊断使用旧业务版本，不能冒充下一轮新 SDK 的 GPU 业务验收。初次 checker 失败及后续独立 finalizer 成功均保留在证据中。

## 内存和会话观测的边界

同 PID/UID 的 80 分钟观察中 FD/socket 未持续增长；这不证明任意负载下都不泄漏。Store charge 与进程 RSS 不等价：前者包含缓存计费及预约，后者还包含分配器、RPC 等内存。

隔离实验用生产 native 经 Navi RPC 重现删除后低 charge、高 RSS；仅对自有实验进程执行的 libc trim 释放了部分空闲页，不能据此把生产全部差额归因于 libc。生产未执行 trim、调试器附加或诊断重启。

既有 `navi_sched.memory_pool.*` 指标在 10 台上均有真实数据：poolCacheSizeLimit 为 500，Navi quota 合计 592 MiB 且窗口内平坦。它们不是进程全部存活字节；Graph pool count 无序列时保留未知，未填零。

## 指标与后续门槛

在线面板版本为 v143。该次发布只修正七个标题/说明字段，精确读回证明变量、查询、布局和面板数量不变。正常及异常会话结束都会释放未提交 Quota，故将“失败会话 Quota 回收 QPS”更正为“会话结束 Quota 回收 QPS”。

仍需完成：

- 新 SDK 的 metadata-only HEAD、内部读取归因在实际主业务采用后验证，并发布对应六个详细面板；当前主任务没有热升级。
- 客户端库存 STATUS wire 身份冲突修复。真实 native collector 已证明多个实例/进程可发出相同全标签而数值不同的库存样本；后端如何处理冲突未实测，不宣称已经解释全部库存差额。
- 短生命周期 App 的原生变量枚举与 All 联动仍有已记录缺口，不能用显式数值查询成功冒充下拉框验收通过。
- 实际 1500 worker 和新一轮完整 50000 条业务验证。自动续跑仅在前一主任务权威状态终止、确认没有其他全量任务后执行，不并行启动第二个全量任务。
- 继续核对 worker 减少的实际调度/退出原因、业务错误、回收与内存观测；不以单一高内存采样推断 OOM。

## 可追溯证据

本工作区 `outputs/` 保存安全摘要，原始含敏感平台响应另存私有文件，不随代码提交。下列名称用于对照交付材料；每个结论以对应窗口和版本为限：

- `h3_post905_whole_interval_acceptance.json`
- `h3_full_6281601_load_window_1796341160000_1796341195739298000.json`
- `h3_full_6281601_tensor_resource_metrics_1796341160000_1796341364058529000.json`
- `h3_main6281601_real_model_recovery_summary.json`
- `h3_main6281601_restored_canonical_delivery.json`
- `h3_real_gpu_cold_recovery_acceptance.json`
- `cache_post905_long_run_memory_audit.json`
- `cache_existing_memory_pool_metrics.json`
- `cache_client_inventory_status_collision.json`
- `dashboard_accounting_text_publication.json`
- `h3_read_attribution_v3_release_and_continuation.json`

## 不完整传输与会话释放的隔离回归

`//aios/navi_sched/cache/test/upstream_gig:partial_frame_test` 的两项原生回归已通过。
测试在最终 `93fb7ba19700` 的完整 native 源码快照上构建；25 个生产源码文件逐个匹配
`_native_build.json`，只新增测试文件与 Bazel 目标。构建结束后恢复原源码映射，未更新线上二进制。

- `TruncatedByteBufferNeverDeliversAnOperation` 用生产 GIG 编解码器先验证完整消息可交付，再测试
  五处 `grpc::ByteBuffer` 截断及实际 `receiveCallback(false)` 入口：均未交付消息，结束回调只取消一次。
- `ClosingRealNaviStreamReleasesQuotaAndPreservesCommittedPrefix` 启动真实 Navi server/client：先提交
  4 KiB 前缀，再预约但不提交下一块 64 KiB；关闭客户端真实常驻图后，5 秒内可用容量精确恢复，
  远小于 30 秒预约有效期。未提交块 GET 不命中，LIST 只有原前缀，原数据内容 hash 正确。
  未手工调用 `StoreR::endSession` 或 `MemoryStore::releaseSession`。

这是解码边界与真实图生命周期的分层回归，未宣称做过真实 TCP 半包故障端到端注入，也不要求
分配器 RSS 立即归零。工作区安全验收为 `outputs/cache_partial_frame_acceptance.json`；完整本轮
测试日志 SHA256 为 `70bdae2a4aec52b2b30ee0115a22b5565ef1807f6966adf07f1f769420374edf`。
