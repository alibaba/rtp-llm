# 运行 Mock Framework 测试

从 `rtp_llm/flexlb/mock-framework/` 目录执行。准备 Java 21（设置 `JAVA_HOME`）、Python 3.11 或更高版本和 uv。

## 框架自身测试

```sh
./scripts/run-framework-tests.sh
```

脚本先执行 Maven `verify`，运行 Mock Java 模块及所依赖的 FlexLB 模块测试，再运行 `python/mock_framework/` 下的 pytest。Python 用例覆盖 Case 配置、执行编排、回放输入、指标采集和 View。部分用例会启动本地 Java 组件或 Prometheus。

已有 Java 构建产物时，可选跑 Python 框架测试。用 `-k` 筛选用例。

```sh
uv run --locked pytest python/mock_framework
```

## 组件对接检查

```sh
./scripts/run-framework-tests.sh python/tests/interface_checks
```

这个命令仍会运行 Maven `verify`，随后只收集指定目录的 Python 用例。对接检查按场景启动 Mock Frontend、Engine、Master 等组件，验证发现、路由和故障切换时的接口行为。已有构建产物时可直接执行 pytest。

```sh
uv run --locked pytest python/tests/interface_checks
```

涉及真实指标采集的用例需要 Prometheus。可将 `PROMETHEUS_BIN` 指向可执行文件。双 Master 用例需要两个可绑定的回环地址，Linux 默认支持，macOS 需配置回环别名。环境不满足时，相关用例会报告跳过。

[返回项目导航](../README.md)
