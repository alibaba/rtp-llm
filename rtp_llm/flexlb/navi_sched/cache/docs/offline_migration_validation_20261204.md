# 2026-12-04 退出迁移隔离验收

当前状态：源码、正式 wheel、OCI 镜像及 DADI 转换已通过检查；灰度部署及线上指标验收尚未完成，不能称为已上线。生产集群保持原镜像，最近只读核验 10 台 / 10 个物理节点均就绪。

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

## 正式安装包及 VIP 补充验收

正式 wheel SHA256 为 8c37e07cc0aa84786c5bb3164edc955cd82b26c2e58fe70daf5e55aba5e8eca2，strip 后 native 为 17843eae34d8ca075f5d7b1f21cb4f71158f29e985f3ad90f804ebe1cf332362。正式安装目录重跑 4 项进程信号测试通过，21 个子进程全部加载该 packaged native。

H3 CPU SPI 实际运行 51 项（checkpoint 38、legacy delete 4、read metrics 8、VIP 1），零跳过、零失败。使用用户指定基线的已适配后继分支，祖先及 conformance 文件身份另有证据。首轮测试启动器遗漏 spawn 入口保护导致的失败保留，不以覆盖原失败报告的方式宣称通过。

VIP 退出迁移专项通过：测试 harness 模拟平台发布 3 节点；源未设置 diagnostic_nodes，通过 VIP/GIG 实测发现 3 节点，真实 SIGUSR1 后约 100 ms 退出；7 chunk / 204222 bytes 迁移成功。撤除源后，全新客户端仅通过相同 VIP 发现 2 个目标，3 文件完整 SHA 校验及删除成功。内部 rpc_failures=2，最终 complete=1、skip=0；不把内部探测失败藏成零。5 个子进程均加载正式 packaged native，未操作生产 VIP。

原 OCI 注册表末层 20 个 wheel 文件、6 个运行库和 exec 启动入口逐文件通过校验；DADI run 97935606 官方输入为 b76c066a…，输出为 e9ec2f3b…，状态 SUCCESS。转换层没有原层 hash 回指，不声称转换前后层字节相等；后续仍须对实际部署镜像身份和功能验收。

新增证据：cache_migration_canonical_release.json、cache_migration_canonical_wheel_h3_cpu_spi_spawnfix1.json、cache_migration_signal_process_canonical-wheel17843eae-all4_cases.json、cache_migration_vip_signal_acceptance.json、cache_migration_cpu_oci_identity.json、cache_migration_cpu_dadi_verified.json。
