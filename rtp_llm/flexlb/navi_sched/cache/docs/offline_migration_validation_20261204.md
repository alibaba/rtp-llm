# 2026-12-04 退出迁移隔离验收

当前状态：退出迁移已完成生产全量上线，10 台全部为目标镜像且就绪。正式 wheel、OCI/DADI、实际 native、生产读写与指标验收均有独立证据；本文末尾记录发布后验证及观测边界。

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

## 生产全量上线及发布后检查

生产目标为 `hub.docker.alibaba-inc.com/isearch/navi_sched_cache@sha256:e9ec2f3ba6c2824ae58ae9e9b4aca31073a4f0cd370a087bb8d7da92ffc28b80`，生产源码为 `3c0c2352c99634bb01e2daa9a42999176632b7b0`。后续测试/文档提交不改变该生产二进制。部署仍为 NA61 原有单部署、10 台、16 CPU / 120 GiB，运行预留 5 GiB、缓存预算 115 GiB；本次仅变更镜像。

灰度实际 1 新 / 9 旧，正常 ASI 逐 Pod UID 实读确认新 native 17843eae…，旧 native 2bbf8f85…；新旧 SDK 均通过真实生产 VIP，分别完成 10 副本写入、逐节点 chunk SHA、head 零 payload GET、文件完整读取、全节点删除及 MISS。开启指标的独立小请求验证 68 个连续秒样本，逻辑调用和字节与实际操作逐项匹配。没有把初始 KMon 关闭的功能测试当作指标证明。

正式灰度记录为 `6b128b970b21416297c61afe`，全量记录为 `6b128f6dcd5b015e3428d50f`。全量后实际为 10 新 / 0 旧 / 0 未知；10 个 UID 分别通过真实文件 SHA、manifest、资源及 native 配置验证。全量后新请求完成 10 次写入 / 1298376 bytes、5 次成功读取 / 1842382 bytes、2 次删除与 4 次预期 MISS，并逐节点验证 chunk 内容及目录清理。客户端保留 65 秒，真实指标覆盖 67 秒；服务端同窗覆盖全 10 节点、85 秒，相关硬失败为零。18 项指标检查通过后，主线程复核严格 FULL proof，发布 ledger 转为 complete 并更新 current release pointer。

再间隔约 21.8 分钟的正常元数据快照确认：10 台同 UID、同镜像、相同重启次数与资源配置，全部目标版本就绪。该结论仅覆盖两次快照之间的计数对比，不冒充连续监控或内存峰值测试；该元数据 API 未提供 RSS/usage。

最终证据：cache_migration_full_identity_1796378721629591000.json、cache_migration_full_vip_canary_full178.json、cache_migration_full_enabled_metrics_acceptance.json、cache_migration_v1_staged_publication.json、cache_migration_postrelease_steady_1796380216390283000.json。

缓存大盘只读验收使用专用会话 v190 的实际转换请求，不改公共行或用户选择。5 项此前缺少样本的 gauge 在真实请求窗口均出现样本；panel320 的两条历史 App/角色星号空响应，完整 body 原样回放及限定 PID 对照现均有数据，chunks/bytes 的时间和实际标签一致。只能确认历史响应可见性发生变化，不能据此宣称已定位 KMon 后台缓存、索引或汇总原因；原失败证据保留。没有为不可复现的空响应修改 C++ 或公共大盘。

最后补验收使用保存的 v191 原 targets 与原生变量转换器，5 指标 × 4 选择器（App、Host、Deployment、Hippo 角色）× 单选/多选/不存在值，共 60 次真实查询全部通过；20 组单选与多选对应子集的实际采样值一致。App、Deployment、角色各验证两个真实有样本的值；Host 的第二个真实候选在该窗口无读取样本，未宣称双 Host 都有数据。用户模板与大盘未修改，无新业务请求。其它缓存面板沿用专用会话已完成的实际筛选矩阵，不将本次 60 查询冒充全盘重跑。证据为 cache_five_gauges_native_selection_1796381616710064000.json。
