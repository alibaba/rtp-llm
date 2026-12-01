# 运行 Case

## 准备环境

在 `rtp_llm/flexlb/mock-framework/` 目录运行命令。外层内部仓库的对应目录在 `github-opensource/` 下。

- 安装 Java 21、Python 3.11 或更高版本、uv 和 Prometheus。使用仓库的 Maven Wrapper 构建 Java 组件。
- 确认所选 Case 的配置与流量文件可读，执行机器的 CPU、内存、磁盘和端口可用。双 Master 需要能绑定两个回环地址，Linux 默认支持，macOS 需提前配置回环别名。

```sh
export JAVA_HOME="<Java 21 安装目录>"
export PROMETHEUS_BIN="<Prometheus 可执行文件>"
export PATH="$JAVA_HOME/bin:$PATH"

uv sync --locked
./scripts/build-mock-java-runtime.sh
```

## 跑第一个 Case

[Basic Case](../cases/basic/case.yaml) 使用一台 Master、一台 Prefill、一台 Decode 和一个 Frontend，以总 QPS 2、并发 2 回放 20 条请求，检查选主、发送速率和请求成功率。

```sh
CASE_FILE=cases/basic/case.yaml
RUN_ROOT="$(mktemp -d /tmp/mock-basic.XXXXXX)"

uv run --locked mock-case compile "$CASE_FILE" \
  --output "$RUN_ROOT/compiled.json"

uv run --locked mock-case launch "$CASE_FILE" \
  --java "$JAVA_HOME/bin/java" \
  --prometheus "$PROMETHEUS_BIN" \
  --output "$RUN_ROOT/launch.yaml"

uv run --locked mock-case run "$CASE_FILE" \
  --launch "$RUN_ROOT/launch.yaml" \
  --output "$RUN_ROOT/result"
```

`compile` 检查 Case 的结构和引用。`launch` 根据本机产物生成启动配方，记录可执行文件路径和 JVM 参数。`run` 按配方启动组件、执行步骤和门禁，并在结束或取消时清理组件。按 Ctrl+C 取消本次运行。

运行其他 Case 时，把 `CASE_FILE` 换成目标文件，并重新生成本轮的 `RUN_ROOT` 和配方。先确认目标 Case 的拓扑、输入和运行时长。[Case 编写指南](case-guide.md)

## 检查运行结果

- `result.json` 记录最终状态和清理错误。状态为 `PASS`、`FAIL`、`ERROR` 或 `CANCELLED`。
- `gates.jsonl` 记录每道门禁的预期、实际值和查询窗口。查看组件日志和生效配置时，进入 `components/`。
- 排查请求时，查看 `components/<frontend>/playback/requests.jsonl`。核对已发请求是否收齐终态。Case 提前停止时，未发出的输入不计为请求失败。[Frontend 逐请求记录](architecture.md#frontend-逐请求记录)

回看图表时保留完整结果目录，特别是 `view.json` 和 `prometheus/`。[View 指南](view-guide.md)
