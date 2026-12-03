# 客户端本地库存指标的 Runtime 和进程范围

本修复只改变 `client_written_keys`、`client_written_bytes` 两个 inventory STATUS 的归属。每个 Python SDK 仍独立记录自己的已确认、尚未由本实例删除的 Key/字节；native 按完整指标 context 汇总本进程多个 Runtime 的绝对贡献。reader 初始化或 close 的零值只影响它自身，不能覆盖同 context writer 的贡献。同一个 Key 被两个 Runtime 跟踪时可计两次；这不是全局去重 Key 数，也不是远端驻留缓存库存。远端淘汰或其他客户端删除不反向更新本地记录。

context 包含 service、固定 inventory 指标 namespace 和全部现有 wire tags，包括 App、Host、Deployment、角色、物理机及 KMonitor 公共标签。每个 context 使用同一个 factory-owned inventory reporter；只有这两项 STATUS 添加真实 `getpid()` 的 `process_id` 标签。这是为多进程库存明确增加的受控维度，不是原 NaviSched 默认已有标签；QPS、单 Key 字节样本、读取成功、role.alive 及其他指标的标签和计次不变。不加入 client UUID 或独立 UI 变量，仍只有一个 Host。面板按既有 App/Host 分组及 sum 聚合不同 process_id，发布前必须用实际新版本数据验证单选、多选、All、* 和无匹配值，不以当前旧版本数据冒充验收。

Runtime 持有固定生命周期的 RAII token，登记和更新的是该 Runtime 的绝对贡献。`Runtime::stop` 显式、幂等注销；不等待 Python 对象被 GC。并发 stop/update 通过 token active 状态与 context 锁协调，停止后的晚到报告不能复活贡献，也不重放事件。聚合更新只发布两个 STATUS，不能重复上报 new-key QPS 或单 Key GAUGE。最后贡献归零后，factory source 保留零样本供正常采样/退出 flush；最近最多 64 个空 context 保留 reporter，活跃 context 不被驱逐。旧空 context 被清理后按相同 factory metric/tag 身份重建仍只有一个 wire 样本，没有永久 Runtime UUID 序列。

registry 是进程生命周期的小 singleton，避免静态 token 比 registry 更晚析构时访问已析构 mutex。顺序 `KMonitorFactory::Shutdown→Start` 后，旧 token 用 interned factory epoch 检查失效，不能再调用旧 reporter 或其 events；remove 只清理旧本地贡献。上游没有并发 factory Shutdown 与报告的安全契约，本修复不扩大该契约；原有 private reporter 必须在其 factory 仍有效时释放。

fork 后继承的 token 拒绝更新、跳过父贡献注销和 registry 锁；新建 context 使用真实子进程 PID。这仅防止错误 PID/父贡献操作，不承诺继承 Navi 图或整个 KMonitor factory 的 fork 安全。H3 使用 spawn。异常进程死亡可能没有最后零样本，建议值和历史绘图窗口也可能保留旧进程序列；PID 隔离不能把该指标变成精确、即时、崩溃安全的全局库存。

验证使用隔离 C++ fixture 编译候选 Metrics.cpp 并链接真实 KMonitor 库，覆盖多个 owner、close/重建唯一 wire、最终零、并发绝对更新/重复 stop、context 隔离、不同独立进程 PID、旧 token/factory restart、fork 继承拒绝和静态 token 退出。该小 fixture 不构造旧 DSO 的 Runtime，不能替代结构变化后的完整 native 重编及 Runtime::stop 集成单测。发布须沿用完整构建、功能/镜像/指标同任务验收流程，不修改当前冻结产物。
