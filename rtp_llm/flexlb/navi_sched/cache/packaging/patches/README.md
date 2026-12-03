# KMonitor 正常退出补丁

`kmonitor-graceful-shutdown-20261203.patch` 修复通用 SDK 的 `MetricsSystem::Stop`：停止原有采样和发送线程，取出全部已采样发布队列，再采集尚未采样的数据，通过原有 sink 发布并 Flush，最后才由正常的 `KMonitorFactory::Shutdown` 释放 source。析构和重复 Stop 幂等，尾部样本采用实际当前秒的下一整秒边界，偏移最多一秒，避免 agent 按秒存储时覆盖已发送样本。此约定不保证同一实际秒反复 Stop/Init/Stop 的多个退出区间均被保留。SDK 不引用 cache。

原实现只停止线程并删除 source，发布队列及末次未采样事件均会丢失。`ManuallySnapshot` 每次仅发送一个排队样本，不能完整修复此问题。

补丁及源码基线 SHA 固定在同名 JSON。`../apply_kmonitor_shutdown_patch.py` 用已有 `git apply` 应用补丁，拒绝未知源码；标准构建由 `../build_native.py` 自动调用，并在共享锁内恢复依赖源码。

这修复的是正常退出路径的采样与发送遗漏。仍使用官方 sink 的超时和失败策略；SIGKILL、解释器硬退出、进程崩溃、sink 不可达或平台强制结束时不能保证送达。补丁不增加后台线程、网络连接、轮询或业务等待。
