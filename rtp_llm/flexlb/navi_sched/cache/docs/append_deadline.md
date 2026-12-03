# Append 数据阶段预算

`NAVI_SCHED_CACHE_WRITE_TIMEOUT_MS` 为一次 append 的数据阶段总预算，默认和最大值均为 25,000ms。它覆盖该次 append 的全部 RESERVE、容量不足时换节点申请、所有 PUT 批次和 ACK 等待。所有批次共用一个绝对 monotonic deadline；每次 Navi call 只传剩余时间，不能为每批重新续 25 秒。

初始目录/前缀定位仍使用原有控制、读取预算；chunk 构造和 hash 在数据阶段 deadline 建立前完成。因此这个设置不等同于整个 Python 调用端到端耗时上限；指标中的端到端耗时还包含初始定位和客户端处理。默认控制和读取仍为 5,000ms，订阅等待仍为 15,000ms，不因大 append 延长。没有新增线程池、连接或后台续租。

## 配置和兼容

一个环境变量只配置一个值。`NAVI_SCHED_CACHE_TIMEOUT_MS` 是已有控制/读取预算：

| 配置 | 控制/读取 | append 数据阶段 |
| --- | ---: | ---: |
| 两者均未设置 | 5s | 25s |
| 只设置 WRITE_TIMEOUT_MS=15000 | 5s | 15s |
| 旧 TIMEOUT_MS=5000 | 5s | 5s |
| 旧 TIMEOUT_MS=3000，同时新 WRITE_TIMEOUT_MS=20000 | 3s | 3s，旧显式环境配置优先 |
| 旧 TIMEOUT_MS=60000 | 60s，保留原值 | 25s，写预算受 quota 安全上限约束 |

新 WRITE_TIMEOUT_MS 必须在 1..25000ms 之内。直接构造配置时，只传旧 `timeout_ms` 保留旧选择（写预算最多 25s）；明确同时传 `write_timeout_ms` 可独立选择写预算。两个字段初始化后都是有效数值，`vars`/`asdict` 再构造保持结果，不通过隐含私有状态区分来源。客户端初始化仍冻结配置。

H3 仅提供 checkpoint SPI URI。cache 的 `_environment_config()` 从各环境变量构造 Config，再把 `vars(config)` 传回 Config；新字段由此进入 SDK 的 `_config.write_timeout_ms`，最终用于 `_append_payloads_impl` 的共享 deadline。默认值经过这次映射不能重新退回旧 5s。无需在 H3 业务配置中增加超时细节。

服务端当前 quota lease 为 `min(TTL, 30s)`。生产 TTL 不短于 30s，25s 写上限给 lease 留 5s 余量。不能直接把写预算改成 60/120s：已申请的 quota 可能先过期。若将来按数据量/带宽自适应增加预算，需先明确协商或验证 lease、TTL 与操作上限；当前不引入这项协议变更。

## 失败证据与验证边界

正式 job6279023 的 2026-12-03 23:11:38，Host215.91.93.95 报告一次 append 失败（status100），端到端 5702.188ms。同秒有 50 个 PUT 无 Reply，批次等待 41.056ms；之前的 RESERVE 只有成功，没有 FULL/CONFLICT 拒绝。该证据把阶段缩小到 PUT 等待，不能单凭时长断言是网络超时：旧 closure 把 deadline 未交付与 stream closed 的空回调都变成 None/100。原因观测另见 `call_failure_observability.md`。

`test/test_append_deadline.py` 复用现有三节点 Navi fixture 和丢 ACK 包装器，用受控调用方时钟验证机制。真实原生服务端提交小测试块；包装器在成功提交后隐藏 ACK，不伪造服务端拒绝。5s 预算案例前置定位 702ms、末批仅剩 41ms、隐藏 50 个 ACK 后失败；最长正确 288/388 块前缀可恢复，同数据重试得到完整正确值。相同轨迹在独立 25s 预算下完成 13 批，虚拟耗时 8.728s。另验证 5s 共享预算的剩余时间依次为 5000/4000/3000/2000/1000ms，后续 680 项不再提交。

这是预算与故障恢复机制测试，不是网络性能基准，也不证明线上那次失败只有 deadline 一种原因。没有修改正在运行的任务、镜像或平台配置；实际部署后仍需使用独立 failure reason 和真实负载验证。
