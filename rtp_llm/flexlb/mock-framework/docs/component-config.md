# 组件配置参考

[返回使用说明](../README.md)

本页记录 Mock 组件的配置、默认值和接线约束。Case 的目录和 YAML 约定见 [Case 指南](case-guide.md)，执行流程见 [架构说明](architecture.md)，指标名称、单位和采样边界见 [指标覆盖](../views/coverage.md)。

## Master 配置

在 `environment.master.config` 中用 YAML 的 `|-` 填写 JSON 字符串。可参考 [Basic Case 的 Master 配置](../cases/basic/configs/master.yaml)。

| 参数                   | 来源 | 用法                                                                                        |
| ---------------------- | ---- | ------------------------------------------------------------------------------------------- |
| `FLEXLB_CONFIG`        | real | 配置 Master 的调度和交付行为。                                                              |
| `MODEL_SERVICE_CONFIG` | real | 配置模型服务和路由。本地 Case 只支持一个 endpoint 组，组内按 P/D/V 分别配置 gRPC endpoint。 |

保留路由配置里的服务 ID、组和角色。每个 endpoint 的 `address` 填发现名称，Runner 会把它映射到本次实验的 Engine 实例。主备配置和部署身份也由 Runner 设置。 [本地 Master 启动与发现](architecture.md#本地-master-启动与发现)

### 与 Prefill 的交付模式对齐

Prefill 使用 `mock.scheduler.mode: fifo` 时，Master 须使用 `NON_BATCH` 交付。Master 使用 `EnqueueBatch` 或 `EnqueueGroup` 时，Prefill 须设为 `group`。原生批量入口只支持 DP rank 0。

## Engine 配置规则

本地运行 Case 时，把 Engine 参数写在组件的 `config` 中，可内联 YAML，也可引用相对 Case 目录的配置文件。通过 Whale 部署时，按 [Whale 部署指南](whale-engine.md#4-mock-engine-配置参考) 设置进程环境变量。

- **沿用 real 配置时**，已支持的字段沿用原名。Mock 会忽略未支持的字段（例如 `enable_disk_cache`）和无法识别的原生字段名。启动后可在实例目录的 `effective-config.json` 核对实际生效的值。
- **填写 Mock 专用参数时**，可用小写点号键（如 `mock.compute.forward.expression`），也可写成嵌套 YAML。未知字段、大小写错误、空对象、`null`、路径冲突和重复定义都会报错。

## Prefill 配置

在 Case 的 `environment.prefill` 下设置 `engine: rtp`，参数放在 `config` 中。

| 参数                              | 来源 | 默认值和约束                                      | 用法                                                                                                                      |
| --------------------------------- | ---- | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `seq_size_per_block`              | real | 64，填 0 时用默认值                               | 每个基础 KV 块的 token 数。                                                                                               |
| `max_seq_len`                     | real | 8192，填 0 时用默认值                             | 单请求序列上限。                                                                                                          |
| `test_block_num`                  | real | 必填，至少 2                                      | 每个 rank 的 Device 物理块数，包含 null block。                                                                           |
| `reserve_block_ratio`             | real | 5，0–100                                          | 首次分配预留的 Device 块比例。                                                                                            |
| `reuse_cache`                     | real | false                                             | 开启请求的前缀 KV 复用。                                                                                                  |
| `enable_device_cache`             | real | true                                              | 启用 Device 前缀缓存索引。                                                                                                |
| `cache_key_hash_seed`             | real | 0，有符号 int64                                   | 基础 KV 块的哈希种子，与 Frontend 对齐。                                                                                  |
| `image_token_id`                  | real | 多模态场景与 Frontend 对齐                        | 标记 prompt 中的图片位置。                                                                                                |
| `prefill_cp_size`                 | real | 1，填 0 时用默认值                                | 每个逻辑块包含的基础块数。CP 大于 1 时，未命中 token 的准入预算按 2 × CP size 对齐。                                      |
| `cp_force_single_prefill`         | real | true                                              | CP 大于 1 时限制同轮只接纳一条请求。设为 false 可接纳多条。                                                               |
| `concurrency_limit`               | real | 32，正整数                                        | 每轮请求数上限。                                                                                                          |
| `max_batch_tokens_size`           | real | 0 时取 `max_context_batch_size × max_seq_len`     | batch token 预算，符合条件的单请求可以超过该预算。                                                                        |
| `max_context_batch_size`          | real | 1，正整数                                         | 只用于推导缺省的 batch token 预算。                                                                                       |
| `max_batch_tokens_without_cache`  | real | 0 表示不限制                                      | 普通 FIFO 组批时，累计未命中前缀缓存的 token 数。达到阈值后停止加入后续请求，最后一个已加入的请求可以让本轮总数超过阈值。 |
| `max_inited_kv_cache_streams`     | real | 0 表示不限制                                      | 限制同时持有 KV 分配的活跃 Prefill 请求数。达到上限后，已经持有 KV 的请求仍可参加调度，新请求须等有空位再分配。           |
| `max_rpc_timeout_ms`              | real | 7200000 毫秒，≤ 0 时关闭该上限                    | P→D 的 `RemoteGenerate` 期限，取此上限和请求剩余时间中较短的一项。                                                        |
| `mock.cache.total.blocks`         | Mock | 默认 `test_block_num - 1`，至少为 Device 可用块数 | KV 统一池总块数，不含 null block。                                                                                        |
| `mock.scheduler.mode`             | Mock | `fifo`                                            | `fifo` 按单请求入队并自行组批。使用批量交付时填 `group`。                                                                 |
| `mock.engine.prefill.overhead.ms` | Mock | 0，非负整数                                       | 一轮输出提交后到允许下一轮组批前的额外等待，单位毫秒。见 [Prefill 轮间开销](whale-engine.md#prefill-轮间开销)。           |
| `mock.compute.forward.expression` | Mock | 必填                                              | 每个 Forward batch 的耗时公式，单位毫秒。公式变量和可选噪声见 [Forward 耗时公式](#forward-耗时公式)。                     |

### Prefill CP

本地回放时，让 Frontend 和 Prefill 的 `seq_size_per_block`、`prefill_cp_size`、`cache_key_hash_seed` 保持一致。Frontend 缺省基础块大小时不生成路由键。真实 Frontend 的配置见 [Whale 部署指南](whale-engine.md#cp-与-block-size)。

基础块为 128 token、CP 为 4 时，每四个基础键取末尾的 K4、K8，路由跨度和 Prefill 的逻辑块大小均为 512 token。媒体身份按基础块边界参与哈希。KVCM 注册使用基础块大小。各角色的 token 容量按各自的逻辑块大小换算。

Prefill 和 Decode 的缓存容量换算和 KVCM 设置见 [Prefill 与 Decode 共用配置](#prefill-与-decode-共用配置)。

### 直连 Prefill 时的生成请求

直接通过 gRPC 调用 Mock Prefill 时，在每条请求的 `generate_config` 中填写以下字段。

- `max_new_tokens: 1` 时，Prefill 生成一个 token 后就返回，`role_addrs` 可以留空。
- `max_new_tokens > 1` 时，将 `can_use_pd_separation` 设为 `true`，并在 `role_addrs` 中填写一条 Decode 地址，包含 `role: DECODE`、`ip` 和 `grpc_port`。Prefill 负责首个 token，后续 token 由指定的 Decode 生成。

通过 Mock Frontend 回放 Case 时，Frontend 会自动设置分离开关，并为需要 Decode 的请求填入 Master 选出的地址。

## Decode 配置

在 Case 的 `environment.decode` 下设置 `engine: rtp`，参数放在 `config` 中。Decode 固定使用 CP1、本地 FULL KV 基础块和普通调度。`max_batch_tokens_size` 在 Decode 中仅用于 WorkerStatus 上报。缓存容量换算和 KVCM 设置见 [Prefill 与 Decode 共用配置](#prefill-与-decode-共用配置)。

| 参数                                  | 来源 | 默认值和约束                                      | 用法                                                                                                  |
| ------------------------------------- | ---- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `seq_size_per_block`                  | real | 64，填 0 时用默认值                               | Decode 本地 FULL KV 的块大小，单位 token。                                                            |
| `max_seq_len`                         | real | 8192，填 0 时用默认值                             | 单请求序列上限。                                                                                      |
| `test_block_num`                      | real | 必填，至少 2                                      | 每个 rank 的 Device 物理块数，包含 null block。                                                       |
| `reserve_block_ratio`                 | real | 5，0–100                                          | 首次分配预留的 Device 块比例。                                                                        |
| `reuse_cache`                         | real | false                                             | 开启请求的前缀 KV 复用。                                                                              |
| `enable_device_cache`                 | real | true                                              | 启用 Device 前缀缓存索引。                                                                            |
| `cache_key_hash_seed`                 | real | 0，有符号 int64                                   | Decode 本地 KV 块的哈希种子。                                                                         |
| `image_token_id`                      | real | 多模态场景与 Frontend 对齐                        | 标记 prompt 中的图片位置。                                                                            |
| `concurrency_limit`                   | real | 32，正整数                                        | 每轮请求数上限。                                                                                      |
| `mock.cache.total.blocks`             | Mock | 默认 `test_block_num - 1`，至少为 Device 可用块数 | KV 统一池总块数，不含 null block。                                                                    |
| `mock.compute.forward.expression`     | Mock | 必填                                              | 每个 Forward batch 的耗时公式，单位毫秒。公式变量和可选噪声见 [Forward 耗时公式](#forward-耗时公式)。 |
| `mock.compute.decode.tokens.per.step` | Mock | 1                                                 | 每请求每轮平均生成 token 数。                                                                         |
| `mock.compute.output.mean.tokens`     | Mock | 缺省时使用请求和上下文上限                        | 采样输出总长的高斯均值。                                                                              |
| `mock.compute.output.stddev.percent`  | Mock | 0                                                 | 输出总长的标准差，占均值的百分比。                                                                    |
| `mock.compute.output.seed`            | Mock | 0                                                 | 采样输出总长使用的随机种子。                                                                          |

### Decode 生成量与输出长度

```yaml
mock.compute.forward.expression: "19.5 + 0.175 * batchSize"
mock.compute.decode.tokens.per.step: 2.6
mock.compute.output.mean.tokens: 1000
mock.compute.output.stddev.percent: 10
mock.compute.output.seed: 20260922
```

Decode 的 `tokens.per.step` 默认 1，设为 2.6 时每轮每请求产出 2 或 3 个 token。Decode 按请求采样一次输出总长，计入 Prefill 已生成的首 token。标准差百分比是相对均值的比例，均值 1000、百分比 10 对应标准差 100 token。采样四舍五入后至少取 1 和 `min_new_tokens` 中的较大值，再按 `max_new_tokens` 和剩余上下文容量截断。标准差百分比和种子默认 0。未配置均值或请求启用 `ignore_eos` 时，按请求和上下文上限生成。

## ViT 配置

在 Case 的 `environment.vit.config` 下填写五个模型参数和 Forward 耗时公式。`environment.vit` 无需填写 `engine`。下面是 DSV4.1 的最小配置。

```yaml
environment:
  vit:
    config:
      patch_size: 14
      downsample_ratio: 3
      hidden_size: 4096
      min_pixels: 295936
      max_image_tokens: 1024
      mock.compute.forward.expression: "2 + 0.00001 * totalImagePixels"
```

| 参数                              | 来源 | 默认值和约束   | 用法                                                                                                  |
| --------------------------------- | ---- | -------------- | ----------------------------------------------------------------------------------------------------- |
| `patch_size`                      | real | 必填，正整数   | 图像 patch 的边长。                                                                                   |
| `downsample_ratio`                | real | 必填，正整数   | 图像特征的下采样比例。                                                                                |
| `hidden_size`                     | real | 必填，正整数   | 每个特征向量的维度。                                                                                  |
| `min_pixels`                      | real | 必填，非负整数 | 图像缩放的最小像素数。                                                                                |
| `max_image_tokens`                | real | 必填，至少 4   | 单张图片的 token 预算。                                                                               |
| `gpu_max_batch_size`              | real | 1              | 为 1 时逐请求执行。大于 1 时同时限制每轮 Forward 的工作块数和媒体数，较大图片组分轮执行。             |
| `gpu_batch_wait_ms`               | real | 10 毫秒        | 合批等待时间。`gpu_max_batch_size` 为 1 时，实际等待为 0。                                            |
| `vit_concurrency`                 | real | 64             | 异步工作线程上限。与 `vit_max_queue_size` 相加得到总准入额度和 GPU 就绪队列容量。                     |
| `vit_max_queue_size`              | real | 64             | 工作线程占满后的额外等待额度。                                                                        |
| `mock.compute.forward.expression` | Mock | 必填           | 每个 Forward batch 的耗时公式，单位毫秒。公式变量和可选噪声见 [Forward 耗时公式](#forward-耗时公式)。 |

### 缓存预算

需要对齐 real ViT 的缓存容量或测试淘汰时，再覆盖这些预算。配置值填字节数，Mock 用它们做逻辑容量记账。

| 参数                          | 来源 | 默认值  | 用法                     |
| ----------------------------- | ---- | ------- | ------------------------ |
| `mm_cache_gpu_max_bytes`      | real | 2 GiB   | GPU embedding 缓存预算。 |
| `mm_cache_cpu_max_bytes`      | real | 2 GiB   | CPU embedding 缓存预算。 |
| `mm_hash_key_cache_max_bytes` | real | 256 MiB | hash 缓存预算。          |

### 真实 URL 下载

默认从 HTTP(S) URL 下载图片并读取原始尺寸。每张图片的下载上限固定为 10 MiB。支持 ImageIO 可读格式，也支持从 WebP 文件头读取尺寸。

| 参数               | 来源 | 默认值         | 用法                                                                                                 |
| ------------------ | ---- | -------------- | ---------------------------------------------------------------------------------------------------- |
| `download_headers` | real | 使用默认请求头 | 需要自定义 HTTP 请求头时，填 JSON 对象字符串。                                                       |
| `mm_timeout_ms`    | real | 120000 毫秒    | 当请求和媒体都未指定正的超时时，用作图片处理超时。下载还受请求剩余期限和每张图 60 秒的下载上限约束。 |

### 匿名图片回放

数据集只有假 URL 和记录的宽高时，在 `environment.vit.config` 下加 `mock.vit.skip.download: true`。Mock 跳过下载，用记录的宽高继续处理图片并合批。这个开关默认是 `false`。

### 多模态接线

Frontend 和 P/D 对齐 `image_token_id`。接入真实 Frontend 时，使用该 Frontend 生效的标记。Mock Frontend 和 Prefill 从 ViT 获取每张图的 seed 和 split size，按需展开行 hash。真实 Frontend 通过原生 RPC 获取逐行 hash。

## Prefill 与 Decode 共用配置

### KV 容量

`test_block_num - 1` 是每实例可用的 Device 块数，`mock.cache.total.blocks` 是统一索引可保留的总块数。首次分配的预留比例按 Device 计算。`device_blocks` 和 `reserve_blocks` 是 `effective-config.json` 中的计算结果。WorkerStatus 和 CacheStatus 报告 Device 容量，统一索引的有效 key 数可以超过 Device 块数。

前缀复用要求 Engine 和请求都启用 `reuse_cache`，且 Engine 的 `enable_device_cache` 为 true。缓存淘汰使用固定的 LRU 策略。将 `enable_memory_cache` 或 `enable_remote_cache` 设为 true 会导致启动失败。

### KVCM 接线

在需要向 KVCM 发布缓存事件的 Prefill 或 Decode 的 `config` 中填写以下参数。

```yaml
kv_cache_event_publisher_type: kvcm
kv_cache_event_manager_endpoint: http://<meta-http-host>:<port>
kv_cache_event_instance_group: mock-experiment
kv_cache_event_instance_id: deployment_128
kv_cache_event_snapshot_interval_ms: 600000
```

显式 `kv_cache_event_manager_endpoint` 优先使用。省略时通过 `kvcm_enable_vipserver`、`kvcm_vipserver_domain` 或 `kvcm_server_address` 发现 Meta HTTP leader。实例 ID 显式指定共享查询空间，模型名和实例组需与消费端匹配，快照间隔必须为正。

Reporter 注册一个 Full spec，发布统一池的有效块事件、快照和心跳。HBM 命名空间表示本实例可恢复的逻辑 key 集合。KVCM 能力标记为 `payload_io=false`，原生 READ/WRITE 在提交数据 I/O 前返回 `FAILED`。

## Forward 耗时公式

Prefill、Decode 和 ViT 都必须在各自的 `config` 中填写 `mock.compute.forward.expression`。公式计算一轮 Forward batch 的耗时，单位为毫秒。

```yaml
mock.compute.forward.expression: "param(baseMs, 2) + 0.01 * sum(computeTokens)"
```

这个 Prefill 示例用 `param(name, value)` 定义基础耗时 2 毫秒，再用 `sum(...)` 加总批内每条请求需要计算的 token 数，每个 token 加 0.01 毫秒。

| 使用位置                           | 可用变量                                                                                        |
| ---------------------------------- | ----------------------------------------------------------------------------------------------- |
| 公式中直接使用                     | `batchSize`，以及批内总量 `total*` 和最大值 `max*`，如 `totalComputeTokens`、`maxInputTokens`。 |
| RTP 公式中直接使用                 | `cpSize`、`cpEnabled`。                                                                         |
| 只在 `sum(...)` 中使用，输入与缓存 | `inputTokens`、`hitCacheTokens`、`computeTokens`、`hasHitCache`。                               |
| 只在 `sum(...)` 中使用，生成与调度 | `outputTokens`、`generatedTokens`、`contextTokens`、`stepTokens`、`priority`。                  |
| 只在 `sum(...)` 中使用，图片       | `imageCount`、`imagePixels`。                                                                   |

ViT 的 `imagePixels` 和 `totalImagePixels` 按缩放、补边后的视觉编码器输入尺寸计算。

### Forward 耗时噪声

Prefill、Decode 和 ViT 共用下表，按角色填在各自的 `config` 中。两个标准差参数均为 0 时关闭噪声。任一标准差参数为正时，须同时填写随机种子和正的最大偏差。

| 参数                                          | 来源 | 默认值和约束                 | 用法                                                 |
| --------------------------------------------- | ---- | ---------------------------- | ---------------------------------------------------- |
| `mock.compute.forward.noise.stddev.ms`        | Mock | 0 毫秒                       | Forward 耗时噪声的固定标准差分量。                   |
| `mock.compute.forward.noise.stddev.ratio`     | Mock | 0                            | Forward 耗时噪声随公式结果缩放的标准差分量，填比例。 |
| `mock.compute.forward.noise.max.deviation.ms` | Mock | 0 毫秒，启用噪声时须为正     | Forward 耗时相对公式结果的最大偏差。                 |
| `mock.compute.forward.noise.seed`             | Mock | 关闭噪声时默认 0，启用时必填 | Forward 耗时噪声的随机种子。                         |
