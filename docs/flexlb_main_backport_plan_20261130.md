# DSV4.1 分支的 FlexLB 主线同步计划（Prefill 入口）

目标分支为 `feature/dsv41-dev-main-202161013`（`be07a3388e`），来源为 `origin/main`（`256c3a84a0`），共同基点为 `bcd02fdb05`。本文记录 2026-11-30 核对的差异、实施步骤和容器验收结果。

**本轮移植两个直接修改 FlexLB 的 PR：#1502 和 #1780。** #1515 的 frontend 现状和可独立修复的计数缺口见下文；本轮不以新增指标为交付条件。#1438、#1453 和 #1674 已从实施与验收依赖中移出。

**完整排除 [#1703](https://github.com/alibaba/rtp-llm/pull/1703/files)（`535ab85f9f`）。** 当前分支默认 `decode_entrance=false`，`RequestRegistry.cancelTarget()` 把抢占取消发往选中的 Prefill。沿用当前投递与取消路径，包括多模态、V4.1 和 beam 请求的 batch 行为。此次也排除该 PR 中 Python 与 Java 对 `selected_vit.engine_index` 的往返传递、请求 ID 分配器修改和 Decode 转发取消。验收环境采用现有 Prefill 入口配置。

## 实施与验收结果

| 主线来源 | 分支提交包含的改动 |
|---|---|
| #1502 · `842ef92511` | 调度与 worker 状态协议、数字和字符串请求 ID 兼容、KVCM 缓存匹配、逻辑 worker 和独立状态端口。沿用 main 的 `block_size = 23`，feature 的 ViT 负载迁至 28，FlexLB 和 ViT proxy 兼容旧上报。 |
| #1780 · `4069960d00` | 旧 VipServer 配置、显式 discovery 优先级、ViT 单物理地址校验及测试。旧 frontend 的 ViT 两次调度沿用 feature 的物理地址和 generation 校验。 |

- **Java 全量回归**在 `luoli_gpu` 使用 Corretto 21 和仓库 Maven Wrapper，覆盖六个测试模块，开启 `-Dflexlb.forwarding.capacity.benchmark=true`。修订字段后的全量复跑共 2,579 个用例，2,577 个通过、2 个等待队列状态超时，跳过 0 个。性能专项 Maven profile 不计入 UT。
- **Python 工具**在同一容器执行 `online_eval/tests` 185 个、`test_resolve_decode.py` 16 个、`docker-config/tests` 3 个，共 204 个通过。Python mock 为 feature 已有的两种 PD 写租约 RPC 返回 UNIMPLEMENTED，使生成的 gRPC 服务能注册。生产端租约行为沿用原实现。
- **新旧协议**用移植前后的两套真实 Protobuf 描述符做双向序列化。验证了 Schedule、Cancel、GetRequestState 与 lifecycle 的 int64 ID，选中索引缺省、0 和非零值，以及普通生成消息的多模态哈希、beam、logprobs 和 profiling 字段。另用旧 feature、当前 main 和修订后的 feature 三套真实描述符验证块大小 0、16、128、256 及 ViT 负载缺省、0、7 的交叉读写。新 worker 上报的字段 23 可由 main 直接读取。容器中另用仓库的 protoc 和 C++ protobuf 库编译本次的消息定义，生成的字段 23、28 二进制样本与 Java、Python 一致。
- **ViT 回归**在 `luoli_gpu` 用更新后的 Python protobuf 和开源运行时依赖执行了 control 的 6 个用例和 proxy 的 73 个用例，全部通过。覆盖新旧子 worker 混合汇总、缺失或损坏上报、新字段显式 0 优先，以及 proxy 转发时保留块大小和无关未知字段。Java 轮询器用例也覆盖读取旧 ViT 上报。
- **frontend 补充回归**在同一容器使用现有 Bazel 测试启动器、依赖和当前工作区 Python 源码。Master 客户端 28 个、调度 tracing 11 个、recent cache key window 5 个，共 44 个通过。Bazel 从头解析外部依赖时拉取 `@rules_python` 遇到 SSH host key 校验失败。该补充回归未覆盖重编 C++ 引擎或真实 GPU 推理。
- **启动冒烟**使用开源 profile 打出的 JAR，分别以 `LOCAL_SYNC`、`KVCM` 配置启动 Spring 并检查实际生效模式。KVCM 的选机、超时、备用索引与恢复由 UT 验证；启动冒烟使用本地空发现，未连接线上 KVCM，也未测量真实推理延迟。
- 全量复跑中，`TransientCapacityQueueContractTest.lowerPriorityMiddleDoesNotHideEligibleSuccessor` 和 `decodeRecoveryRechecksBypassedKvWait` 等待 Prefill 队列长度达到 2 时超时。两项均在移植前的 `be07a3388e` 复现过。单独重跑整个测试类仍复现，进一步只跑这两个方法时 10 个参数组合中有 1 个超时。首轮另有两个 Mock Engine 缓存淘汰用例在复跑重新生成 gRPC 类期间报缺类。最终复跑时该类的 5 个用例全部通过。

**部署约束**

本分支的引擎 gRPC keepalive 配置默认 2,000 毫秒，grpc-java 实际最小间隔为 10 秒。生产 frontend、Python 发现策略和默认 Prefill 投递链路均沿用 feature 实现。启用非 ViT 多引擎前，应确认所有控制端口可达，且实际收件端能使用调度响应里的 `engine_index`；忽略该字段的客户端只能定位共享物理地址。KVCM 关闭时沿用本地缓存同步。

ViT 滚动升级顺序为 **FlexLB → ViT proxy → ViT worker**，回退时顺序相反。新版 FlexLB 和 proxy 会读取旧 feature 在 23 上报的嵌套负载。新版 worker 和 proxy 都只在 28 发布负载，旧版读端看不到这个值。如果已经部署过移植过程中的中间版本（块大小上报在 29），升级对应引擎后才会通过字段 23 上报块大小。

普通选机允许 worker 缺省 `block_size`。KVCM 优先采用请求的 `cache_key_block_size`，否则采用候选 worker 上报的一致正值。如果都没有有效值或候选值冲突，此次跳过缓存匹配，继续按其他调度因素选机。

## 实施计划：两个来源，三步交付

1. **#1502 — 先接通协议。** 对照 `842ef92511^` 到 `842ef92511` 的增量合并调度协议和必要的 worker 状态字段。Schedule、Cancel、GetRequestState 都优先读取非空字符串 ID，否则读取旧数字 ID；调用仅接受 int64 的引擎接口时校验表示是否规范。worker 状态沿用 main 已发布的块大小编号 23，feature 专有的 ViT 在途负载迁至 28。验收覆盖新旧客户端交叉读写、字符串与数字同时出现，以及索引缺省和索引 0。[来源 PR](https://github.com/alibaba/rtp-llm/pull/1502/files)
2. **#1502 — 接入 KVCM 与非 ViT 多引擎。** 让发现、状态轮询、缓存匹配和选机使用同一个逻辑 worker 标识；通过 `worker_status_port + engine_index` 轮询。关闭 KVCM 时复用 feature 的本地缓存同步；开启后按主线接入 leader 查询、本地备用匹配和超时恢复。用同一物理地址下两个不同 engine 的状态与缓存快照验证隔离；检查 KVCM 失败时请求仍能在预算内降级。继续使用当前 Prefill batch 投递和抢占取消。
3. **#1780 — 在上述发现模型上补兼容。** 仅采用 `4069960d00` 的 FlexLB 修复。兼容旧 `type: VipServer`，显式 `discovery` 优先且与字段顺序无关。ViT 每个物理地址允许一个 worker，缓存登记、二次选机按物理地址查找；复用 feature 的端口、group、generation 校验。覆盖旧 frontend 不传索引、worker 换代、非法多 ViT 配置和普通直连请求。沿用可配置的 keepalive 及现有 10 秒默认值。[来源 PR](https://github.com/alibaba/rtp-llm/pull/1780/files)

## 已有能力与实际缺口

以下按 feature 的实现和调用路径核对。提交号不同也可能已经实现相同行为。

| 来源 | feature 已有的实现 | 本轮实际缺口或处置 |
|---|---|---|
| #1502 | 数字请求 ID、worker 状态中的 `kv_cache_group_mode`、本地 KV 缓存索引和 ViT 在途负载均已存在。 | feature 的 `flexlb_schedule_service.proto` 与 #1502 的父版本逐字节相同，缺主线加入的字符串 ID、调度角色和引擎索引。当前 Java `Endpoint` 只有 address/protocol/path，缺非 ViT 多引擎端口与发现配置。只移植这里的协议增量、KVCM 匹配和依赖它的调度路径。 |
| #1780 | `VitCacheSelector` 已按物理地址定位并校验 gRPC 端口、group、generation；`d39ca8cc02` 已让 gRPC keepalive 可配，默认 10 秒。 | #1502 引入显式 discovery 和逻辑 worker 之后，补旧 VipServer 配置兼容、字段顺序无关、单物理地址单 ViT 的校验，并验证缓存索引与 worker 注册使用相同的键。跳过重复的选机逻辑和 30 秒常量。 |
| [#1438](https://github.com/alibaba/rtp-llm/pull/1438/files) · 跳过 | 14 个文件均在 FlexLB 目录外。feature 已有 FetchResponse 末帧标记、避免在已见末帧后主动 Cancel，以及 visitor 关闭底层流的逻辑。 | 独有差异是交付末帧前先启动 EOF 读取，以及普通 HTTP batch tracing。两项都不作为本轮补丁。保留既有 Prefill enqueue / FetchResponse 用例验证兼容性。 |
| [#1453](https://github.com/alibaba/rtp-llm/pull/1453/files) · 跳过 | `VitProxyRpcServer.GetWorkerStatus` 和现有测试已覆盖任一 worker 存活时可用、全部不可用、并行探测和迟到回调。 | 可配置健康门限和版本化的探测结果属于共享 ViT proxy 策略。此次保留当前分支的健康行为。 |
| [#1674](https://github.com/alibaba/rtp-llm/pull/1674/files) · 可选，暂缓 | 现有 `flexlb-mock-engine` 和 `tools/online_eval` 可用于 Prefill 投递和调度回归。 | 新 `mock-framework` 是工具迁移。此次使用现有工具；保留旧 CI、压测和回放入口。 |

### #1515 的 frontend 修复逐项核对

[#1515 的完整差异](https://github.com/alibaba/rtp-llm/pull/1515/files) 包含 4 个提交、336 个文件。以下仅核对与 FlexLB 调用链有关的部分，以该 PR 合入时的 `029ceb3781` 和 feature 的 `be07a3388e` 对照。

| 行为 | 当前分支证据 | 结论 |
|---|---|---|
| 外层流关闭时释放底层 RPC | feature 提交 `ec0082989d` 已在 visitor 的 `finally` 中调用并等待底层 `aclose()`，另有关闭失败时释放请求引用的测试。 | **已有，跳过。** 这是 visitor 的清理行为；#1438 在 RPC client 内部启动 EOF 读取是另一件事。 |
| Master 错误码及连接失败后的回退 | `route_ips` 保留 Master 的业务错误码；主从连接都失败时允许 domain fallback。现有测试 `test_route_ips_preserves_master_route_error_code_on_route_error`、`test_route_ips_falls_back_on_master_connection_failure` 覆盖这两种语义。 | **已有，跳过。** 指标的漏计不代表请求回退功能缺失。 |
| Master 路由错误 QPS | `master_client.py` 对一般业务拒绝先上报再抛错，外层 visitor 对调度调用抛出的异常也上报，同一次拒绝可能计两次。另一方面，两端连接失败返回 `connection_failed_response()`；可直接返回的早期 ViT 失败也绕过该异常计数点。 | **部分已有。** 若单列指标修复，统一 Master 尝试最终失败的计数位置；成功为 0，一次失败为 1，domain 成功回退时也能区分 Master 失败和最终请求成功。保持错误码及回退行为，增加上报次数断言。 |
| 路由缓存命中指标 | visitor 用本次实际路由的 block keys 调用 `RecentCacheKeyWindow.record()`，已上报请求数、空请求、命中数、总数、命中率。 | **已有，跳过。** 这些是路由窗口指标。 |
| 逐 prompt 的 frontend 指标 | #1515 另加 `FRONTEND_RECENT_CACHE_KEY_*`、请求标签（如 priority/source）、独立窗口，以及跨 retry / native batch 的逐 prompt 统计。feature 的既有路由窗口不提供这套口径。 | **新增观测功能，暂缓。** 不为此次同步引入 frontend observer、额外哈希或 GLM5 运行时。 |

核对时在当前 Python 环境运行了 `python -m unittest rtp_llm.server.test.recent_cache_key_window_test`，5 个测试通过。visitor 的回退用例因环境缺少 `pydantic` 未能导入；对错误计数、回退和流清理的判断来自代码及测试断言，未做运行时复现。

## 非 FlexLB 文件与上线影响

| 路径（相对仓库根目录） | 计划和副作用 |
|---|---|
| `rtp_llm/cpp/model_rpc/proto/{flexlb_schedule_service,model_rpc_service}.proto` | #1502 按 message 和字段移植。调度协议可以增加可选字段；共享引擎协议需先解决下表的字段号冲突。Java、Python 和 C++ 都从目标分支的协议生成代码。 |
| `rtp_llm/cpp/model_rpc/LocalRpcServer.cc` 及 worker 状态生产端 | 按 KVCM 匹配实际使用的字段核对来源、单位与缺省值。若现有引擎未上报所需数据，取最小的上报改动并测试旧 worker 的降级行为。避免仅增加 proto 字段就将默认零值当成有效状态。 |
| `rtp_llm/vipserver/host_reactor.py` | **共享默认策略暂缓。** #1502 中 Python 发现连续收到空列表时保留旧地址；feature 连续 60 次为空后清空。整段移植会让普通 frontend 的 `host_service.py`、Dash 代理和多模态 KVCM 继续选中已下线的地址。#1780 的 Java 旧配置解析可独立完成。若后续确需改变 Python 策略，单列提交和灰度。 |
| `rtp_llm/server/master_client.py`、`rtp_llm/frontend/frontend_server.py`、`rtp_llm/utils/concurrency_controller.py` | 不移植 #1703 的选中索引透传、HTTP 断连行为或全局请求 ID 分配器。现有 frontend 作为兼容测试客户端；#1502 的数字请求 ID 仍可用于 Schedule、Cancel 和状态查询。 |

共享协议至少有以下已知冲突。以下对照按各自分支的消息定义读取，不能根据字段名相近就替换整份文件。

| 消息与编号 | feature | main | 处理 |
|---|---|---|---|
| `WorkerStatusPB.23` | 旧版 `mm_inflight_inputs`（嵌套消息） | `int64 block_size`（varint） | 采用 main 定义。ViT 读端可区分两种 wire type，只有旧的嵌套消息会被解释成负载。 |
| `WorkerStatusPB.28` | 移植前空闲 | 空闲 | 新版 feature 只在此处写 `Int64Value mm_inflight_inputs`。显式 0 表示空闲，缺省表示未知。新旧负载都存在时优先使用 28。 |
| `GenerateInputPB.13` | `prefill_image_hashes` | `enqueued_by_master` | 保留 feature 的多模态载荷和现有 Master 入队标志传递路径，禁止引入 Decode 投递标志覆盖该字段。 |
| `GenerateConfigPB.77–79` | `return_logprobs / top_logprobs / profile_light` | `frontend_metric_streaming / logits_index / top_logprobs` | 保留 feature 编号，普通生成请求也使用这份协议。 |
| `RemoteOperationResponsePB.4/5` | `hosts / backend_locations` | `backend_locations / hosts` | 保留当前缓存 RPC 的字段顺序。若需与原版 main 缓存服务混部，应单列兼容设计。 |

## 已核对、暂不移植的其他 PR

除明确排除的 #1703 外，以下 6 个 PR 也改过主线 FlexLB 目录。

| 来源 | 处置依据 |
|---|---|
| [#1536](https://github.com/alibaba/rtp-llm/pull/1536/files) | FlexLB 改动集中在 `PrefillEndpointTest`。feature 已在注册前设置 spy；另一个差异仍存在：测试 helper `reportRejectedBatchMember` 丢弃了 `EndpointTestSupport.applyStatus` 返回的 Runnable，主线会调用 `.run()`。若移植后的回归用例依赖该投影，单取这行测试修正。GPU CI 调整另行处理。 |
| [#1557](https://github.com/alibaba/rtp-llm/pull/1557/files) | FlexLB 侧增加预算测试，实际预算由 FIFO 调度器和 `GetWorkerStatus` 产生。feature 没有主线 `max_batch_kv_len`；本次保留现有引擎预算语义。 |
| [#1576](https://github.com/alibaba/rtp-llm/pull/1576/files) | 全量格式化和 pre-commit 会扩大冲突面，并改变仓库级提交检查。 |
| [#1656](https://github.com/alibaba/rtp-llm/pull/1656/files)、[#1667](https://github.com/alibaba/rtp-llm/pull/1667/files)、[#1712](https://github.com/alibaba/rtp-llm/pull/1712/files) | 开发规范、术语和 hook 独立于运行时。后续若同步规范，可直接核对三者的最终版本。 |

## 执行和验收

从上述 feature 基线建临时集成分支。逐个对照来源提交与其父提交的 diff，在 feature 的实现上移植；混合 PR 按表中行为取改动，每笔提交记录来源 SHA。先完成 #1502 的协议和服务端适配，再合 #1780 的配置和 ViT 兼容补丁。在该分支现有的 mock 和回放入口上验证。先前整分支合并预演仅 FlexLB 目录就有 169 个冲突文件，整树覆盖会丢失 feature 已有行为。

| 验收场景 | 通过条件 |
|---|---|
| 升级与回退 | 对旧 frontend + 新 FlexLB、新 frontend 构建 + 旧 FlexLB、新 FlexLB + 当前 engine 做真实序列化往返。数字 ID、缺字段的 worker、ViT 在途负载、普通生成的 logprobs 均与预期一致。KVCM 关闭、开启、超时三种情况分别验证选机和降级。 |
| Prefill 入口与取消 | 在 `decode_entrance=false` 下跑 batch / non-batch，记录实际投递端和抢占 Cancel 的目标，确认仍为现有 Prefill 链路。覆盖排队、投递后取消、超时和已有 FetchResponse 回归用例，对照 feature 基线检查请求容量回收。 |
| ViT 选机 | 旧 frontend 不传索引时，预选和二次 Schedule 命中同一物理 worker；worker generation 变化时拒绝陈旧选择。一个 ViT 地址配置多个 worker 时启动失败。非 ViT 多引擎分别轮询各自的状态端口。 |
| 不经过 FlexLB 的业务 | 普通直连流式和 batch、多模态、V4.1 和 beam 分别与 feature 基线比对结果和投递方式。验证客户端断开、超时和重试；对比错误计数、状态探测和延迟。 |
| 发布与回退 | 先验证协议兼容，再灰度 FlexLB。以现有 frontend、ViT proxy 和 mock 验证两笔生产变更，按依赖逆序回退。若新旧读写端的交叉验证失败，停止混部，先修复协议适配。 |
