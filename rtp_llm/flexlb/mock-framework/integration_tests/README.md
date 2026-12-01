# Master Python 集成测试

pytest 直接启动真实 Master、ZooKeeper 和 Mock Engine，通过 gRPC 验证逐请求行为。

## 运行

在 Mock Framework 目录执行。需要 Java 21（设置 `JAVA_HOME`）和 uv。

```sh
./scripts/run-master-integration-tests.sh
```

已有 Java 构建产物时，可直接运行 pytest。用 `-k` 选跑指定测试。

```sh
uv run --locked --group master-integration pytest integration_tests
uv run --locked --group master-integration pytest integration_tests -k late_ack
```

真实指标采集需要 `PROMETHEUS_BIN` 或 PATH 中的 `prometheus`。多 Master 测试需要支持多个回环地址的环境，可在 Linux 上运行。

凑批窗口的功能门禁使用真实 RPC 计时。查看 Master 侧等待时间时，运行下列用例，执行输出中的 PV 诊断命令。它按本次请求和批次读取日志，退出码 0 表示达到下限，1 表示等待不足，2 表示证据缺失或格式不兼容。

```sh
uv run --locked --group master-integration pytest -qs integration_tests/tests/test_batch_collection_window.py
```

## 测试分类

- 调度与派发，包括 BATCH、NON_BATCH、凑批、在途限制和慢 ACK。
- 请求与容量，包括生命周期、抢占、Decode 容量和扩缩容。
- 集群与指标，包括 Worker 发现、缓存亲和、Master 切换和 Prometheus。

客户端、Master、Engine 和测试代理的关系见 [架构说明](docs/ARCHITECTURE.md)。各场景和门槛见 [测试清单](docs/TESTS.md)。
