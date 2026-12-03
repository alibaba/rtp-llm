# 实例延迟分布

保留原有 GAUGE 指标，同时用官方 KMonitor `MetricsGroup` 注册以下独立 `SUMMARY`，单位都是毫秒：

| 指标基名（service 前缀为 navi_sched） | 计时范围 |
| --- | --- |
| `cache.client_operation_latency_distribution_ms` | 客户端一次 append、get、delete 的端到端耗时 |
| `cache.operation_latency_distribution_ms` | `role=cache_server` 的一次请求执行耗时，不含客户端网络等待 |

`operation=0/2/3` 分别对应写入、读取、删除；状态、应用、Host、Deployment、容器角色等标签与原 GAUGE 完全相同。DELETE_FILES 映射到 DELETE。一次删除请求可能回收多个 chunk，因此服务端删除图应标“Key 回收请求执行”，不解释为单个 chunk 的释放耗时。被动 TTL/LRU 淘汰没有包含在这项计时内，客户端 RPC batch 也不会混入服务端分布。

注册 flags 为 `DEFAULT | PERCENTILE_95 | PERCENTILE_99`（99），级别 FATAL。每个实际有样本的采样周期输出：

- 原基名的 `avg_sum_max_min_count`，以及 `<基名>.p95`、`<基名>.p99` 数字指标。
- `<基名>.summary` 的 DDSketch 数据，使用官方 `format=ddsketch` header。

空闲时不伪造零延迟或零分位。P95/P99 是单个实例、单个标签组、单个采样周期的分布：面板跨 Host 和时间取 max 时，名称必须为“实例 P95/P99 最大值”。对多个实例的 p99 求平均或最大值，都不能称为全部请求合并后的全局 p99。全局分位需要实际验证的 sketch 合并链路或原始样本。

SDK 在小于 100 个样本时缓存并排序原始 double，以自身插值算法求分位；达到 100 个样本后使用 1% 相对精度 DDSketch。每个标签组原始缓存约 800B，另有摘要哈希表和随数值跨度增长的桶数组；使用原有 SDK 采样和 sink，没有新线程、连接或依赖。当前 Druid 的普通 count/sum/min/max 聚合不能当作 wire 中的观察数和 min/max 字段使用。

2026-12-03 的单机、有界 reporting 热路径比较使用 GCC/release/new_abi、3 轮各 100,000 次：原 GAUGE 路径中位数 2,898.66ns/次，增加 SUMMARY 后 3,498.25ns/次，增加约 0.60µs（20.7%）。这不是 RPC 端到端性能，也不是 1500 worker 压测的尾延迟结果。
