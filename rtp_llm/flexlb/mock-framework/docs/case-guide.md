# 编写 Case 与扩展接口

启动已有 Case 见 [Case 运行指南](run-case.md#跑第一个-case)。本指南用于新增或评审 Case，以及在现有动作不足时扩展接口。

## 新增 Case

1. 在 `cases/<case_id>/` 添加 `case.yaml`。基础收发参考 [Basic](../cases/basic/case.yaml)，故障恢复参考 [Master 滚动重启](../cases/master_rolling/case.yaml)，吞吐和延迟门禁参考 [性能回归](../cases/performance_regression/case.yaml)。
2. 把本 Case 的角色配置放在 `configs/`，用 `config: configs/master.yaml` 等本地相对路径引用。借用其他 Case 的配置时先复制到本目录。少量参数可内联，空配置用 `config: {}`。提交检查和编译都会拒绝绝对路径及解析后落在 Case 目录外的配置引用。流量数据可继续引用共享目录。
3. 在 `frontend/start/playback.args.requests_file` 引用 `.mckidx`，按实验目标选数据、安排预热和基线窗口。[流量数据与预热](#流量数据与预热)
4. 按实验目的划分 Phase。用已有接口描述操作和可观测的通过条件。使用默认大盘时省略 `view`，自定义大盘才显式声明路径。[默认大盘](../views/README.md)
5. 提交前在框架目录运行 `uv run --locked mock-case compile cases/<case_id>/case.yaml`。编译检查 YAML、组件配置、接口参数和引用。再按 [Case 运行指南](run-case.md)运行完整 Case，核对门禁和请求证据。

## 流量数据与预热

共享流量数据放在 `data/traffic/`。以 `data/` 开头的路径按共享根解析，默认是框架目录，可用 `--shared-root` 指定。其他相对路径从 Case 目录解析。Frontend 共用同一份文件，各自按索引读取。[回放格式](architecture.md#共享索引回放输入)

1. **分析原始流量。** 从文件开头按到达顺序累计已见前缀。假设缓存全局共享、容量无限，按实验的缓存块大小估算每个窗口的理论命中率，即可复用前缀 token 总量除以输入 token 总量。
2. **估计流量的收敛位置。** 当前缀命中率结束持续爬升，连续几个窗口保持在相近水平时，记录该位置在文件里的时刻。选数据时给基线、伸缩和恢复留足后续流量。
3. **安排 Case 的预热阶段。** 从一次顺序回放开始，`initial_rate` 可设置起步倍率和持续时间。切到原速后继续回放，把测量窗口安排在流量收敛位置之后。例如 `replay_speed: 1.0`、`initial_rate.duration: 120s`、`initial_rate.rate_scale: 0.25` 时，前 120 秒墙钟消费文件前 30 秒，切速后的文件时刻换算为墙钟时刻要加 90 秒。性能回归 Case 将预热、测量和排空写成独立阶段，共用一次回放。

## YAML 规范

### Case、Phase 和 Step

| 层次  | 必填字段                                  | 可选字段                                                |
| ----- | ----------------------------------------- | ------------------------------------------------------- |
| Case  | `id`、`describe`、`environment`、`phases` | `name`、`view`                                          |
| Phase | `id`、`describe`、`steps`                 |                                                         |
| Step  | `id`、`describe`、`interface`             | `args`、`expect`、`timeout`、`wait_after`、`background` |

`environment` 按角色声明 `master`、`prefill`、`decode`、`vit`、`frontend`。P/D 必须写 `engine: rtp`。`deployment.replicas` 默认 1，表示独立 JVM 数。Frontend 的 `qps`、`total_concurrency` 是所有副本的合计，由 `frontend/start/playback` 的参数指定。本地启动器会拒绝当前无法落实的 `resources` 和 `heap` 限制。

`config` 文件的内容就是角色配置 mapping。Master 的 `FLEXLB_CONFIG` 和 `MODEL_SERVICE_CONFIG` 使用原生 JSON 字符串。Mock 点分键由编译器展开。重复键、YAML merge 和点分路径冲突会报错。[组件参数](component-config.md#engine-配置规则)

ID 使用小写 `snake_case`，Case、Phase 和 Step 的 ID 在同一个 Case 中全局唯一。Case ID 与目录同名，Phase ID 描述阶段。Step ID 写成“动作 + 对象”，例如 `start_frontend`、`get_master_a`、`check_prefill_tps`、`check_frontend_success_rate_after_drain`。阈值放进 `expect`，场景意图放进 `describe`。改名时同步修改引用。

每个 Step 从 `id` 开始，按 `id`、`describe`、`interface`、`args`、`expect`、`timeout`、`wait_after`、`background` 的顺序书写。可选字段按需填写。`mock-cases` 提交钩子检查本次暂存的 `case.yaml` 中 Step 的一级字段顺序。

### `targets`

`args.targets` 指定当前 Step 要操作或查询的实例。它是非空且无重复的 RPC 地址列表，可以直接写地址，也可以引用返回值或实时拓扑。Step 在执行时检查地址是否属于对应角色，以及实例状态是否符合操作要求。

| 接口                  | 目标规则                                                                                                                           |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `master/stop`         | 必须传 `targets`，地址须属于在线 Master。                                                                                          |
| `master/restart`      | 必须传 `targets`，地址须属于已停止的 Master。可以引用停止步骤返回的地址。                                                          |
| `engine/scale` 缩容   | 至少传 `targets` 或 `count`。有 `targets` 时按列表顺序选择，两者都传时取前 `count` 个。只传 `count` 时从对应角色的在线实例中选择。 |
| `engine/scale` 扩容   | 用 `role` 和 `count` 指定新增实例，`count` 默认 1。                                                                                |
| 支持 `targets` 的查询 | 省略时查询该接口对应角色的全部在线实例。                                                                                           |

`{ref: globals.masters}`、`globals.prefill`、`globals.decode` 和 `globals.vit` 提供当前 Step 取到的在线实例地址。引用前置 Step 的返回值时，取的是当时保存的地址。

### 引用 Step 返回值

`{ref: steps.<id>}` 取前置 Step 的完整返回值，`{ref: steps.<id>.<field>}` 取对象中的已声明字段。编译时检查字段是否存在，以及引用的值能否传给该参数。以下示例把主 Master 查询返回的整个地址列表传给下一步。

```yaml
phases:
  - id: startup
    describe: 确认主 Master 并记录它发现的 Prefill
    steps:
      - id: check_master_leader
        describe: 确认唯一主节点，等待发现传播
        interface: master/list/addresses
        args: { is_leader: true }
        expect: { count: 1 }
        wait_after: 2s
      - id: get_leader_prefill_engines
        describe: 读取主 Master 看到的 Prefill 地址
        interface: master/list/engines
        args:
          targets: { ref: steps.check_master_leader }
          role: prefill
```

假设前置 Step `inspect_engines` 返回一个对象，其中 `prefill_addresses` 和 `decode_addresses` 都是地址列表。缩容步骤只引用 Decode 地址。

```yaml
- id: shrink_decode
  describe: 缩掉前一步选中的 Decode 实例
  interface: engine/scale
  args:
    direction: in
    role: decode
    targets: { ref: steps.inspect_engines.decode_addresses }
```

### 断言与时间预算

`expect.eq` 比较结构和值，列表顺序参与比较。`count` 检查列表长度。`gte` 和 `lte` 检查数值，可组合成上下限。省略 `expect` 时只执行接口并保存返回值。

- 每个 Step 开始时独立计算 `timeout`，默认 `30s`。需要为排空、等待回放或其他长动作覆盖默认值时，填写正的带单位时长，例如 `190s`。
- `wait_after` 在接口返回且断言通过后开始，默认 `0s`，独立于 `timeout`。等完才启动下一条串行 Step。要验证等待后的状态，另写一个读取 Step。
- Step 默认按顺序执行。`background: true` 允许与同 Phase 的其他 Step 并行，Phase 结束前会收齐或取消这些任务。后台 Step 的结果不可用于 `ref`。

## 用现有接口写场景

先从同类 Case 复用步骤。基础收发在回放结束后检查逐请求结果。性能回归在预热后检查绝对阈值。故障恢复先保存实际选举出的主备地址，再按地址执行故障步骤。操作回执之后，用独立的读取 Step 验证发现、选举和流量是否恢复。[Basic](../cases/basic/case.yaml) · [性能回归](../cases/performance_regression/case.yaml) · [Master 滚动重启](../cases/master_rolling/case.yaml)

### 指标门禁

Case 门禁检查场景成立所需的运行状态和实验结果，例如主 Master 选举、回放排空和伸缩后流量恢复。避免重复校验配置，例如将启动配置中的副本数或单实例 KV 总容量抄成指标等值门禁。配置加载和参数换算由框架测试覆盖。若场景本身要验证容量变更或上报行为，再把相应的运行结果设为门禁。

优先选择有明确单位和聚合方式的指标动作，用 `expect` 写绝对阈值。查询范围相对当前 Step 的固定查询时刻。比如 `range: [-60s, 0s]` 表示截至该时刻的最近 60 秒。安排预热和等待时，把所选窗口放在需要观察的阶段。

支持 `mode` 的指标动作默认汇总整个区间。比例类指标分别汇总分子和分母，再相除。需要每个采样点都达标时，使用 `mode: series`，数值上下限会逐点检查。缺少样本或分母为零按查询错误处理。具体接口支持的参数和单位查动作源码，指标采样边界见 [指标覆盖](../views/coverage.md#指标口径)。

计数器和直方图查询可在 `mode: series` 下用 `window` 指定每点的回看时长，用 `step` 指定采样间隔。显式设置 `step` 时从所选区间起点取第一点，只取区间内的采样点。用 `case/get/time` 记录故障动作前后的时间，指标查询可用 `start_at` 和 `end_at` 覆盖 `range` 的对应边界。两者接受 `timestamp` 和可选的带单位 `offset`。见 [Decode 缩容](../cases/decode_scale_in/case.yaml)。

## Step 函数规范

用现有接口组合完成的场景留在 YAML。只有缺少可独立复用的操作或查询时，才在 `python/mock_framework/execution/step/` 新增动作。

### 命名与注册

接口名用 `角色/动词[/对象]`，例如 `frontend/query/qps`。对应的独立 Python 文件和函数用 `角色_动词[_对象]`。指标查询在 `execution/step/metrics/` 按角色放在一起。将函数加入 [`standard_actions()`](../python/mock_framework/execution/step/__init__.py)，使 Case 能通过接口名调用。

### 参数与执行

1. 在动作文件定义带类型注解的参数 dataclass 和异步函数。参数默认值写在 dataclass，跨字段约束写在 `__post_init__`。用 `@register_step` 声明稳定的接口名、`effect="read"` 或 `effect="write"`，数值接口声明单位。
2. `Step` 负责解析引用、校验参数和结果、执行断言与等待。动作通过 `StepContext` 使用共享查询、角色管理和剩余预算。
3. 在动作或角色管理层处理目标选择和业务状态。Runner 负责时间预算及整场收尾，Java 端点提供实例能力。写操作发出后未取得有效回执，Step 记录 `outcome_unknown`，禁止自动重放。

### 返回值

用函数的返回类型注解声明结果。只有一个值时直接返回，例如单值指标用 `float`，逐点指标用 `list[float]`，地址列表用 `list[str]`。有多个固定字段时，在产出结果的 Step 文件中定义 dataclass。接收方只声明自己需要的参数类型，YAML 用 `ref` 指定取整个结果还是单个字段。门禁记录在 `gates.jsonl` 中保存当次检查的单位。

用测试验证参数、返回值和失败语义，用实际 Case 验证接线。

[现有动作示例 `master/list/addresses`](../python/mock_framework/execution/step/master.py) · [Step 注册和类型校验](../python/mock_framework/execution/step/step_registry.py) · [Case 执行架构](architecture.md#case-如何执行)
