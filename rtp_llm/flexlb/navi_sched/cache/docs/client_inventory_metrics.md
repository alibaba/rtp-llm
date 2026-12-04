# 客户端本地库存指标的 Runtime 和进程范围

本修复只改变 `client_written_keys`、`client_written_bytes` 两个 inventory STATUS 的归属。每个 Python SDK 仍独立记录自己的已确认、尚未由本实例删除的 Key/字节；native 按完整指标 context 汇总本进程多个 Runtime 的绝对贡献。reader 初始化或 close 的零值只影响它自身，不能覆盖同 context writer 的贡献。同一个 Key 被两个 Runtime 跟踪时可计两次；这不是全局去重 Key 数，也不是远端驻留缓存库存。远端淘汰或其他客户端删除不反向更新本地记录。

context 包含 service、固定 inventory 指标 namespace 和全部现有 wire tags，包括 App、Host、Deployment、角色、物理机及 KMonitor 公共标签。每个 context 使用同一个 factory-owned inventory reporter；这两项 STATUS 及客户端 events reporter 使用真实 `getpid()` 的 `process_id` 标签。这是为多进程身份明确增加的受控维度，不是原 NaviSched 默认已有标签。客户端 QPS/吞吐、单 Key 字节样本、读取成功、延迟/SUMMARY 等 events 共用该标签；同进程多 Runtime 仍共享一个 factory source，真实调用只计一次。服务端和 live reporter（包括 role.alive）的原标签不变。不加入 client UUID 或独立 UI 变量，仍只有一个 Host。缓存总体面板按既有 App 分组，用 sum 聚合所选 Host 和不同 process_id；Host 筛选始终生效，活跃主机表仍可展开，发布前必须用实际新版本数据验证单选、多选、All、* 和无匹配值，不以当前旧版本数据冒充验收。

Runtime 持有固定生命周期的 RAII token，登记和更新的是该 Runtime 的绝对贡献。`Runtime::stop` 显式、幂等注销；不等待 Python 对象被 GC。并发 stop/update 通过 token active 状态与 context 锁协调，停止后的晚到报告不能复活贡献，也不重放事件。聚合更新只发布两个 STATUS，不能重复上报 new-key QPS 或单 Key GAUGE。最后贡献归零后，factory source 保留零样本供正常采样/退出 flush；最近最多 64 个空 context 保留 reporter，活跃 context 不被驱逐。旧空 context 被清理后按相同 factory metric/tag 身份重建仍只有一个 wire 样本，没有永久 Runtime UUID 序列。

registry 是进程生命周期的小 singleton，避免静态 token 比 registry 更晚析构时访问已析构 mutex。顺序 `KMonitorFactory::Shutdown→Start` 后，旧 token 用 interned factory epoch 检查失效，不能再调用旧 reporter 或其 events；remove 只清理旧本地贡献。上游没有并发 factory Shutdown 与报告的安全契约，本修复不扩大该契约；原有 private reporter 必须在其 factory 仍有效时释放。

fork 后继承的 token 拒绝更新、跳过父贡献注销和 registry 锁；新建 context 使用真实子进程 PID。这仅防止错误 PID/父贡献操作，不承诺继承 Navi 图或整个 KMonitor factory 的 fork 安全。H3 使用 spawn。异常进程死亡可能没有最后零样本，建议值和历史绘图窗口也可能保留旧进程序列；PID 隔离不能把该指标变成精确、即时、崩溃安全的全局库存。

验证使用隔离 C++ fixture 编译候选 Metrics.cpp 并链接真实 KMonitor 库，覆盖多个 owner、close/重建唯一 wire、最终零、并发绝对更新/重复 stop、context 隔离、不同独立进程 PID、旧 token/factory restart、fork 继承拒绝和静态 token 退出。该小 fixture 不构造旧 DSO 的 Runtime，不能替代结构变化后的完整 native 重编及 Runtime::stop 集成单测。发布须沿用完整构建、功能/镜像/指标同任务验收流程，不修改当前冻结产物。

## 原 events 的跨进程失败证据与后续修复

030b 库存版本的首个正式 CPU canary 中，两个 PID 的库存和 Host SUM 在四个完整阶段均正确，但原 events 没有 PID，实际三次成功写入 458752B 在原始后端只见两次/196608B，缺少子进程的 262144B；fail 后30秒和显式 Host 复查仍一致。该任务因 checker 删除返回值断言失败，不冒充整体成功；也不从这份证据断言后端具体采用 last/avg 哪种内部机制。

后续最小修复仅给客户端 events 增加真实 process_id，避免不同进程生成相同 metric/tags 身份。同 PID 内 source 共享、QPS累加及 Gauge真实采样不重放。必须以新的正常 CPU canary 核对跨 PID raw1s QPS/吞吐和原 Host 聚合；进程内 collector 通过不能代替后端闭合。Gauge均值/行数仍不代表 SDK 更新次数。旧83ad wheel、DADI镜像及首轮失败记录保留，不将它们改名为修复版本。

## 周期种零与外部 Resource 绑定

`MetricsReporterR` 是 Navi `RS_EXTERNAL`，业务 kernel 从已注入 root/biz resource 解析；仅给 runLocalGraphAsync 传另一个同名 reporter 不能替代已存 root 实例。客户端 root 必须注入与真实 events 相同的 PID-tagged factory reporter，周期 idle refresh 才不会在无 PID 的 live source 另建全零曲线。`Navi::initMetrics` 继续使用原 live reporter，server 的 events==live 保持原语义，不新增 Resource 或线程。

9a CPU canary 已恢复 Host QPS3/448KiB 和全部库存阶段，但诊断仍看见空 PID 全零序列；该轮保留为未完成验收，不能在 verifier 丢弃它后称全部通过。后续 Runtime 绑定测试通过实际 createResource 校验 reporter 身份，并回收真实 KMonitor QPS tag 后等待 Navi timer 恢复 PID 零，同时断言 live 从未注册 cache rate。线上必须使用包含该绑定修复的新包另跑同任务验证。
