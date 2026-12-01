# FlexLB Mock Framework

用真实 FlexLB Master 和 Java Mock Worker 回放流量、验证调度与故障恢复，并查看门禁和指标。

## 功能导航

| 功能 | 从这里开始 |
| --- | --- |
| 本地运行 Case | 从配置编译到执行和查看结果。见 [Case 运行指南](docs/run-case.md)。 |
| 在 CI 运行 Case | 选择 Case、构建运行包和下载报告。见 [AoneCI Case 指南](docs/ci-case.md)。 |
| 编写 Case | 定义拓扑、回放流量和门禁，或扩展 Case 接口。见 [Case 编写指南](docs/case-guide.md)和[组件配置参考](docs/component-config.md)。 |
| 查看实验报告 | 回看门禁、事件线和曲线。见 [View 指南](docs/view-guide.md)、[默认大盘](views/README.md)和[指标覆盖](views/coverage.md)。 |
| 运行 Master 集成测试 | 检查逐请求调度、派发、缓存和选主。见 [集成测试运行指南](integration_tests/README.md)。 |
| 运行 Mock Framework 自身测试 | 检查 Mock 实现、Case 编排和结果采集。见 [框架测试指南](docs/framework-tests.md)。 |
| 运行组件对接检查 | 检查 Mock 组件之间的接口约定。见 [对接检查运行方式](docs/framework-tests.md#组件对接检查)。 |
| 了解框架实现 | 查看 Runner、Frontend、Mock Engine 和 P/D/V 的职责。见 [架构说明](docs/architecture.md)。 |
| 在 Whale 启动 Mock Engine | 查看镜像构建、环境变量和平台接线。见 [Whale Engine 指南](docs/whale-engine.md)。 |

## 测试怎么选

| 测试 | 适用场景 | 启动范围 |
| --- | --- | --- |
| Java UT | 改了单个调度、容量、缓存或 Engine 规则，要快速验证分支和边界。 | 通常在 Maven 测试 JVM 内运行，按需使用替身。 |
| Mock Framework 自身测试 | 改了 Case 解析、进程编排、回放输入、指标采集或 View。 | 从纯 Python 到本地组件，按用例启动 Java 进程或 Prometheus。 |
| 组件对接检查 | 改了发现、路由或 Frontend 与 Master、Engine 的接口。 | 按用例启动相关组件，部分场景启动两台 Master。 |
| Master Python 集成测试 | 验证真实 Master 对具体请求的调度、派发、终态或切换行为。 | 小规模 Master、ZooKeeper 和 Mock Engine，按需加入 Frontend、RPC 代理或 Prometheus。 |
| 完整 Case | 验证持续流量下的性能、扩缩容和滚动切换，以及场景级门禁。 | 按 Case YAML 启动整套拓扑、Frontend 回放和 Prometheus，可在本地或 AoneCI 运行。 |
