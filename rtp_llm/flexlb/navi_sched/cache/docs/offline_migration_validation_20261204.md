# 2026-12-04 退出迁移隔离验收

当前状态：源码与隔离测试通过，正式 wheel、镜像、部署及线上指标验收尚未完成，不能称为已上线。生产集群保持原镜像，最近只读核验 10 台 / 10 个物理节点均就绪。

## 实现边界

复用既有 GIG 订阅、ChannelR、Navi 常驻图和 AsyncPipe；迁移出站使用不加载存储 biz、不监听端口的 Navi 客户端实例。没有修改 Navi/GIG，也没有新增自建线程池或网络连接。退出前通过 StoreR 关闭标记及原有会话 pipe 中止应用入站图，再正常停止 Navi/GIG。迁移没有总预算，保留单次 RPC 超时和全局、单目标及接收端的并发/在途字节限制。

只导出已提交且未过期的完整 chunk。目标申请空间、内容校验、提交成功后才记为迁移完成；源不先删除。已有同 chunk 的节点及 draining 节点不作为新增备份目标。删除请求需经过已有迁移接收方的传播屏障。

## 已验证

- 原生 77 项：存储 21、操作与接收限流 41、协议 6、真实多节点迁移 7、截断帧及会话释放 2，全部通过。
- Python 配置与信号生命周期 12 项、打包映射事务 8 项通过。Java 21 完整 Spotless 检查通过。
- 同一原生扩展 SHA256：435cc3be2f845e2dc619c34a1bc1ce360105e1a0f9e3882f5b1d1fcd6053eecc。
- 真实 SIGUSR1 / SIGTERM：各迁移 7 chunk、204222 bytes，约 81 ms 退出，退出码 0；独立冷读进程验证 3 个文件的全部内容 SHA 后删除，根目录为空。
- 真实 SIGKILL：实际观察到 4 个文件中已有 1 个到达后终止源；冷读仅命中 1 个完整 8 MiB 文件，其余 miss，校验及删除通过。这不是精确 TCP 半帧切断测量；该边界由原生 PartialFrame 测试独立覆盖。
- 三源同时向同一目标迁移：每源 8 chunk / 16 MiB，均退出 0、RPC 失败 0；约 0.214 秒全部退出。独立冷读进程验证 24 文件 / 48 MiB 的全部内容 SHA 后删除，目标进程仍存活。

信号测试全部在独立测试进程、静态 GIG 测试地址运行；128 MiB 是测试注入的内存规格，不能冒充真实生产 cgroup 压测。生产配置仍为每台 16 CPU / 120 GiB，至少预留 5 GiB 执行内存。

原始证据索引：cache_migration_native_test_acceptance.json、cache_migration_frozen_core_build.json、cache_migration_signal_process_native435cc3be-attempt1_cases.json、cache_migration_signal_process_native435cc3be-multisource1_cases.json、cache_native_mapping_transaction_tests.json、cache_migration_spotless.json（本任务 outputs 目录）。正式打包还须通过既有 provenance 检查，记录 strip 后 hash，并对安装产物重新验证。
