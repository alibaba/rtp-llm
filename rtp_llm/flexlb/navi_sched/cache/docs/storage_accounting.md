# 缓存容量、回收字节与内存的口径

历史 `reason=session_failed` 也用于正常会话结束时释放尚未提交的预约。大盘称为“会话结束 Quota 回收”，不能仅凭该 reason 推断客户端崩溃、抢占或业务失败；既有 reason 值保留兼容性。

`MemoryStore::usedBytes()` 返回 autil Cache 的 `GetUsage()`；`remainingBytes()` 为 `max(capacity-usage, 0)`。服务端 `budget_bytes` 是配置缓存预算，`used_bytes`、`remaining_bytes` 和 `utilization_pct` 使用这一 LRU charge 口径。charge 包含已提交 payload、目录/删除标记等控制元数据和估计开销，以及尚未提交的 quota reservation，不是纯 Tensor 字节、进程 RSS 或容器物理内存用量。

reserve 将请求字节及 lease/catalog 的估计开销计入 charge，并用 pinned handle 保留准入容量。put 的 charge 包含 Entry、字符串 capacity、所有权/过期索引估计等；被 erase 的记录仍持有引用时，charge 要到最后一个 handle 释放才消失。不能从现有 used/remaining 指标拆出准确的 payload、metadata、quota 分项；当前没有独立 quota 字节 gauge，不得画出或推算一个不存在的指标。

客户端 `client_written_bytes` 是本 SDK 实例观察并确认、尚未由本实例删除的 Key 前缀长度，不含副本。远端淘汰或其他进程删除不会反向更新本地值。服务端共享所有客户端、历史任务和多个副本，还计入元数据及 quota；两者不能直接相减解释为清理失败或泄漏。

`MemoryStore::destroy` 通知回收观察器的字节为 `Entry.bytes.size()`。`reclaimed_bytes_per_second` 统计相应记录实际释放的数据字节，不包含该记录全部 charge 或分配器开销。quota reservation 的 Entry.bytes 为空，因此回收字节为 0，即使释放了非零 reservation charge。回收 QPS、回收字节吞吐与 used 下降不是相同量，不能用回收字节闭合缓存 charge 库存，也不能据此要求 RSS 同步下降。仍有控制元数据或引用时，也不能用某个 Key 的 payload 删除证明物理 allocator 恰为零。

原始 QPS/字节速率使用 SDK FATAL 的 1 秒采样周期：严格在 `[start,end)` 内每个原始点乘 1 秒后累加，不用相邻时间戳间隔补量，不把已下采样平均或 Gauge 大小当累计。宣称完整区间失败为 0 前，须证明正确 App/Host/版本范围、活跃时段采样覆盖及序列无截断；没有数据不等于零。

比较缓存 charge、进程 RSS 与容器内存时，按同 Host 和相同时间 bucket 对齐，同时记录聚合方法、采样覆盖及窗口。charge、在途网络/执行缓冲、线程栈、allocator 保留页和容器其他进程口径不同。单看 RSS 上涨不能断言 allocator 问题或内存泄漏，需要同口径时间序列及进一步证据。

筛选、分组和验收遵循 NaviSched [监控配置约定](../../docs/monitoring_configuration.md)。这些说明不改变任何指标、聚合函数、变量、单位或容器资源面板结构。
