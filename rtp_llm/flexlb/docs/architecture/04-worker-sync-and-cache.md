# Worker Sync and KV Cache

worker 健康与容量信息由后台线程高频异步同步；KV cache 元数据用于 cache 感知路由。
本分支（feature/flexlb-kvcm）支持三种 cache 匹配源：LOCAL_SYNC（本地全量索引）、
KVCM（外部 KV Cache Manager）、LOCAL_STANDBY（KVCM 的本地兜底）。

主要代码：`flexlb-worker/src/main/java/org/flexlb/worker/status/`，
`flexlb-cache/src/main/java/org/flexlb/cache/`、`cache/kvcm/KvcmGrpcClient.java`。

## Worker 状态同步

ViT 图片与 embedding 缓存信息由 `VitWorkerCacheManager` 管理：保存各 Worker 的
缓存快照、查询命中情况并记录待完成请求的缓存预留；Worker 替换和快照过期时使旧数据失效。
`VitWorkerCacheSynchronizer` 负责定时拉取，通过 `MasterStatusView` 判断本机是否应执行同步：
独立部署正常拉取，开启一致性时仅 Master 拉取，观察到本机重新成为 Master 后立即刷新。
同步器每 5 秒检查一次，单个 Worker 的拉取间隔为 30 秒，RPC 超时 2 秒、并发上限 4；
失败不覆盖已有快照，快照在 60 秒后失效。Manager 在响应写入时再次校验 Worker 身份，
拒绝替换前实例的晚到响应；它不依赖选主服务、RPC 客户端或定时线程。

每份有效响应统一通过 Endpoint 的 `applyWorkerStatus` 完整校准请求和资源，随后发布
Worker 快照及游标；同版本响应也执行完整更新，版本倒退仍被拒绝。
`WorkerEndpoint` 统一负责代际检查、Endpoint 加锁、异常时停止接纳和快照发布；
各角色只在 `updateStatusLocked` 中更新本地请求与容量事实。请求事件通过父类统一构造和发送，
各角色保留自己的请求身份检查、事件类型及容量通知条件；发送仍由 Runner 在锁外触发。
Decode 的 RequestRegistration 只保存登记身份，通知接收器由 Endpoint 的 RequestRecord 持有。
状态更新在锁内同时捕获登记和接收器，锁外发送使用这份通知；关闭通知使用已移出的资源记录，
不按 requestId 重新查找接收器，因此同 ID 的新登记不会接收旧登记的反馈。
Runner 统一调用 Registry 的 `updateEndpoint`：查找 Endpoint，不存在则创建，随后统一更新；
新建 Endpoint 更新成功后再注册为可路由节点。返回的请求通知在 WorkerStatus 锁外发布。
完成任务按本地请求记录去重，`latestFinishedTaskVersion` 保留为后续 RPC 获取增量完成记录的游标。
请求通知和指标在锁外执行。Prefill 在一次持锁更新中处理完成请求和未知运行工作量，
按请求释放 compute tokens；不保存批次阶段、执行时间预测或学习样本。

### 请求 ID 协议

Worker Status 的共享 PB 协议使用 `int64 TaskInfoPB.request_id = 1` 与
`string TaskInfoPB.request_id_str = 34`。Engine 在 `request_id` 中发送数字请求 ID，
Java、C++ 和 Python 使用同一字段定义生成代码。`RequestId.parse` 优先读取非空白的
`request_id_str`；该字段为空时将 `request_id` 转为字符串。proto3 的 int64
默认值为 0，因此两个字段均未提供时解析得到字符串 `"0"`。
Running 和 Finished 任务表均以解析后的 ID 为键，缓存反馈与调度请求使用同一 ID 关联。
Master 的请求模型、调度、取消、状态查询、资源预留和 tracing 接口均只接收字符串 ID。
Schedule、Cancel、GetRequestState 请求 PB 均使用编号 1 的 int64 `request_id`，
并提供 `request_id_str` 传输字符串 ID。当前前端的 Schedule 和 Cancel 只填写 int64 字段；
FlexLB 收到请求后优先读取非空白的 `request_id_str`，否则读取 int64 字段。
生命周期记录保存 Schedule 请求中的 int64 字段值；字段未填写时该值为 0。生命周期响应
填写解析后的 `request_id_str` 和原始 int64 `request_id`。
例如请求带 `request_id=7, request_id_str="007"` 时，响应分别返回 `7` 和 `"007"`；
只带 `request_id_str="007"` 时，响应填写字符串字段，int64 字段保持默认值 0。
HTTP JSON 的数字 ID 在反序列化请求模型时转换成字符串。
Engine 的生成、取消、结果拉取和 KV 传输协议仍使用现有 int64 字段；
相关转换仅发生在对接这些 Engine RPC 的边界，不用于 Master 内部请求标识。
`GenerateInputPB`、`EnqueueBatchSuccessPB` 和 `EnqueueBatchErrorPB` 的 ID 仍是 int64，
对应的读取重载直接转换该字段；字段未设置时按 PB 默认值返回字符串 `"0"`。
对当前 Engine 的取消 RPC 单独要求规范 int64 字符串，拒绝 `"007"` 被归一化后误取消 ID `"7"`。

### 调度拓扑

- `MasterEngineSynchronizer`：`ScheduledThreadPoolExecutor(5)` 每 **20ms**
  （`SYNC_STATUS_INTERVAL`）触发一轮，单次 gRPC 超时 200ms。每轮按 模型×角色 提交
  `EngineSyncRunner` 到共享线程池。
- `AbstractEngineStatusSynchronizer`：两个静态线程池（core 500 / max 1000 / 队列 15000 /
  AbortPolicy）——`engine-sync-executor`（状态同步）与 `status-checker-executor`。
- `EngineSyncRunner`：从服务发现拉 worker 列表（陈旧条目要过 `max(3×同步间隔, 1s)` 宽限期
  才移除），然后对每个 worker：
  - 提交 `GrpcWorkerStatusRunner`，用 `statusCheckInProgress` CAS 保证**每 worker 同时至多
    一个在途状态检查**；
  - **仅当 `!kvcmEnabled`** 时提交 `GrpcCacheStatusCheckRunner`（`cacheCheckInProgress` CAS）。

`RoutingServiceDiscovery` 只选择 Provider 并返回原始 `DiscoveredHost`，不推导 Worker 端口。
`WorkerAddressService.expandWorkerHosts` 按 `WorkerDiscoveryEndpoint` 推导 HTTP/gRPC、状态端口和多 Engine 地址，
产生 `WorkerHost`；Worker 状态拉取和 `EngineAddressResolver` 的初始查询、轮询、订阅均复用这处转换。
KVCM 使用原始发现地址，不经过 Worker 展开。

`WorkerAddressService` 按 Endpoint 保存最近一次成功的非空发现快照。查询异常、超过 500ms、
线程池拒绝任务或返回空列表时保留该快照，已有 worker 继续接受状态探测；首次发现尚无缓存时
返回空列表。发现线程池使用 AbortPolicy，饱和时不在同步线程执行网络查询。超时查询即使稍后
完成，也不会更新快照。成功的非空结果替换快照，允许正常的部分缩容与节点更换。

`EngineAddressResolver` 在构造阶段同步查询所有 Endpoint。每个查询必须成功且返回非空机器列表，
全部检查通过后才发布初始地址并注册地址监听；任一查询失败或返回空/null 时抛出异常，阻止 Master 启动。
定期查询和订阅回调同样忽略空列表，保留该 Endpoint 的地址，
避免关闭现有 channel 或清除已有 worker cache。无论空列表持续多久，都不把它作为撤销通知；
真实 worker 失效由健康探测处理。

Python VIPServer 同样保留最近一次非空域名缓存，持续空结果不覆盖旧地址。

当前调度链路不发送 optimizer trace，也不启动 optimizer 地址发现任务。

一个服务发现 frontend 会按 Endpoint `multi_engine_num` 展开为 N 个逻辑 worker，map key
为 `ip:httpPort@index`（N=1 也是 `@0`）。ViT 每个地址登记一个 worker，登记、缓存索引和选路复核
都用 `ip:httpPort`。frontend HTTP/gRPC 地址保持共享；第 i 个
`GrpcWorkerStatusRunner` 连接显式配置的 `worker_status_port + i`，N=1 时同样接受该覆盖；
未配置时使用发现归一化后的 gRPC port。N>1 必须显式配置 status base，配置加载时同时校验 count、base 和
`base + N - 1 <= 65535`。

`EngineAddressResolver` 向唯一的 pooled `EngineGrpcClient` 发布结构化 `WorkerHost`，保留业务
gRPC 端口和 worker status 端口。客户端按 `ip:实际RPC端口:serviceType` 复用 channel：
`GetWorkerStatus` / `GetCacheStatus` 使用 `worker_status_port + i`，`Cancel`
使用共享 frontend gRPC 端口。多引擎的业务 channel 去重，状态 channel 按 engine 端口独立创建。
KVCM 开启时不创建 `GetCacheStatus` channel。该规则对所有 discovery provider 一致；worker IP
完全退出发现集合后关闭其 channel。endpoint 配置不热更新，端口变更依赖进程重启。

worker 地址表示由不可变 `WorkerIdentity` 一次性预计算并保存，调用方不再解析或临时拼接：

| 表示             | 格式                                     | 用途                                                    |
| ---------------- | ---------------------------------------- | ------------------------------------------------------- |
| raw IP           | `ip`                                     | 网络连接与服务发现                                      |
| raw port         | `port`                                   | 共享 frontend 端口                                      |
| raw engine index | `engineIndex`                            | 逻辑引擎序号                                            |
| physical IP-port | `ip:port`                                | 共享 frontend 身份、发现侧 cache 退役匹配               |
| logical IP-port  | `ip:port@index`                          | 路由、rollback、KVCM 与 cache key                       |
| metric IP-port   | N=1 为 `ip:port`；N>1 为 `ip:port@index` | Encoder、step、阶段耗时与缓存预测对照的 `engineIp` 标签 |

`WorkerHost` 在服务发现展开时持有该 identity；N=1 的内部 logical identity 仍保留 `@0`。仅在
metrics 边界通过 `WorkerStatus.getMetricIpPort()`（或 `ServerStatus` 对应方法）选择兼容地址，
不会改变路由、cache 或 rollback 的 identity。

### GrpcWorkerStatusRunner

gRPC `getWorkerStatus`（VIT 走 multimodal 变体）携带 `latest_finished_version` 做增量拉取。
Encoder 使用常规 `GetWorkerStatus`，角色字符串为 `ENCODER`，`RoleTypePB` 枚举值为
`ROLE_TYPE_ENCODER = 5`。`EncoderEndpoint` 将
`running_task_info` 和 `finished_task_list` 投影到 Encoder 阶段的请求记录；运行中的
任务使本地待观察并发与引擎并发对账，完成任务中的错误码决定完成或失败。当前
PAI-vLLM 端的 Encoder 状态上报不属于 FlexLB 实现范围。
`WorkerStatusPB` 由 `EngineStatusConverter.convertToStatusObservation` 转成不可变的
`WorkerStatus.StatusObservation`。其中 `activeTasks` 对应引擎的 `running_task_info`，
保存所有尚未完成的任务，包括 `PENDING`、`RECEIVED`、`KV_ALLOCATED` 和 `RUNNING` 阶段；
`finishedTasks` 单独保存完成上报。任务按字符串 request ID 索引，并保留各自的 `phase`。
纯运行任务需按 `phase == RUNNING` 筛选，不能用 `activeTasks.size()` 代替；
`runningQueryLen` 与 `waitingQueryLen` 则直接保留引擎上报的数量。
`TaskTelemetry` 保留可选的 `completed_prefill_tokens`、`remaining_prefill_tokens` 和
`last_completed_prefill_step_id`；未上报时为 `null`，与明确上报的 `0` 区分。
其余字段包括 `alive`、`available_concurrency`、`status_version`、`step_latency_ms`、
`iterate_count`、dp/tp size、KV cache 容量、`block_size`、`block_hash_lookahead_tokens`、
`cache_match_rollback_blocks`、`kv_cache_group_mode` 等。没有显式 TTFT 字段——负载估计由 `stepLatencyMs` 与本地
`runningQueueTime` 组成。

处理逻辑：版本号新才全量更新（并发/任务表/队列时间）；版本号旧也更新 alive、时间戳并做任务
对账；`cache_status` 总量恒更新（used = total − available）。带 `CacheHitFeedback` 的完成
任务会异步送 `CacheAwareService.buildCacheHitComparison`（预测 vs 实际命中对比，出指标 + pv 日志）。
连续 3 次状态探测失败（RPC 失败或响应转换失败）会把该逻辑 worker 标为不健康并移除其 endpoint；
同一 frontend 的其他已发布 logical worker 不受影响。任务既没有有效字符串 ID，也没有可兼容读取的
旧 int64 编码时，整份状态观测被拒收，不发布部分任务状态，并按上述连续失败规则处理。
新发现的 worker 在首次接受有效状态前不可路由。空响应标为不健康；未初始化状态
（`status_version=0`）与响应处理异常跳过本轮更新。

### WorkerStatus 的本地预测与对账

`WorkerStatus` 将引擎字段与已确认的两个版本游标保存在不可变的
`CommittedWorkerStatus` 中，状态事务完成后一次发布。读取同一快照不会混用不同轮次的任务表和游标。

本地预留由 `PrefillState` / `DecodeState` 管理，与引擎快照分开：路由先登记请求与预留资源，
派发后等待引擎确认；有效 WorkerStatus 把同一请求预留转换为引擎已接收状态，避免重复计入容量。
完成上报按请求与 endpoint generation 归属交给调度器清理。Decode RETURN 抢占的 incoming
在引擎确认或首次 Finished 上报后清除本地可回滚记录，victim 的声明与 KV hold 继续等待其完成证据。

`ServiceMetricsReporter` 使用任务里的引擎时间戳上报 received→waiting、waiting→running
及执行时间；时间戳 `0` 表示未知并跳过，但合法耗时 `0` 可以上报。
阶段耗时取 WorkerStatus 携带的引擎时间戳，不使用 Master 首次探测到状态的时间。
即使轮询跳过中间阶段，完成任务包含完整时间戳时仍能计算该阶段耗时。
请求超时与清理由请求生命周期和 endpoint 状态管理，见 [请求生命周期](02-queue-scheduling.md)。

## Cache 状态同步（LOCAL_SYNC 路径，仅 KVCM 关闭时）

`GrpcCacheStatusCheckRunner`：挂在 20ms 同步 tick 上，但 PREFILL/PDFUSION 按
`DynamicCacheIntervalService.getCurrentIntervalMs()` 降频（跳 tick 实现）。请求携带当前
cache 版本做增量。Decode 只拉元数据，初始化后按至少 1000ms 的 tick 周期拉取；是否到期在执行器交接前决定。
响应恒更新 KV token 总量，版本更新时把 `cached_keys`（block hash 集合）
经 `CacheAwareService.updateFromWorkerStatus()` 喂给本地索引（仅 PREFILL/PDFUSION）。
索引成功后在缓存锁外通知当前 Endpoint 代际的容量等待者；失败或旧代际不能发布可用通知。
WorkerStatus 的 running/waiting 数分别取 Engine 汇总与有效任务明细计数的较大值，排除纯取消覆盖条目。

**动态间隔**：`DefaultDynamicCacheIntervalService` 维护 30 样本滚动平均 diff 大小，目标
`CACHE_STATUS_DIFF_SIZE(30)`；偏差 >10% 时按 ±30% 调整间隔，钳制在
[`CACHE_STATUS_MIN_INTERVAL_MS(50)`, `CACHE_STATUS_MAX_INTERVAL_MS(3000)`]——diff 大则加快
同步，diff 小则放慢。

## flexlb-cache：三种匹配源

### LOCAL_SYNC 两级索引

- **大表** `GlobalCacheIndex`：`ConcurrentHashMap<Long blockHash, Set<String engineIpPort>>`，
  变更加单把 `ReentrantLock`。`batchCalculatePrefixMatchLength`：按序遍历请求 block 链，
  用候选集过滤 + 首个未命中即淘汰该引擎（早停），返回每引擎的前缀匹配块数。
- **小表** `EngineLocalView`：`ConcurrentHashMap<String engineIpPort, Set<Long>>`。
  `calculateDiff` 在专用 ForkJoinPool 上并行算 added/removed，diff 大小回馈动态间隔服务。
- `KvCacheManager`：门面——`findMatchingEngines`（候选来自 `WorkerStatusProvider`）、
  `updateEngineCache`（diff 后双表应用）、`removeStaleEngineCaches`、`clear`。
- `LocalSyncCacheMatchProvider` 仅在 LOCAL_SYNC 模式订阅 `EngineAddressResolver`，按最新
  `WorkerHost` 集合清理已下线 frontend 的本地 cache；KVCM 模式不注册该 listener。

上述 LOCAL_SYNC key、KVCM `host_ip_port`、LOCAL_STANDBY 映射与 cache-hit comparison 均使用
逻辑 `ip:httpPort@index`。KVCM 对 N=1 worker 兼容旧 physical `ip:httpPort` key：logical key
未命中时才回退查询 physical key；N>1 或非 KVCM source 仍要求 exact match，无法匹配时按零命中忽略。

### KVCM（外部 KV Cache Manager）

- 开关：`FLEXLB_CONFIG.cacheMatching.type=KVCM`；`MODEL_SERVICE_CONFIG.kvcm` 只提供
  KVCM address/namespace/port/discovery 定位信息；
  `CacheMatchConfiguration` 推导不变量 **`localSyncEnabled = !kvcmEnabled`、
  `localStandbyEnabled = kvcmEnabled`**。
- `KvcmGrpcClient`（flexlb-cache）：向 KVCM **leader** 发 `GetHostCacheState`
  （namespace = `deploymentName_blockSize`，QueryType 按 worker `kvCacheGroupMode` 映射
  QT_PREFIX_MATCH / QT_PREFIX_MATCH_WITH_MAMBA），响应 `HostCacheMatch{host_ip_port, local,
global}`；`global` 是 local、P2P 与远端 pool 来源联合后的前缀命中块数，已包含 `local`。
  请求侧 `medium` 默认空列表（空表示匹配全部介质，取值原样透传给 KVCM）；
  `globalKvsHostCount` 默认 3，映射到 PB 的 `global_kvs_host_count = 7`（int32），按 local
  降序取前 N 个逻辑引擎计算远端命中，0 表示只算本地；`enableP2p` 默认 `false`，
  映射到 PB 的 `enable_p2p = 8`（bool）。PB 与已部署 KVCM 的
  `alibaba/tair-kvcache@f9196aaff4f0dad3520b9523ae55721eb4955b2f` 保持一致。
  PB 不再声明 `p2p_host_count`、`p2p_1_fetch`、`p2p_1_total_match`；返回结果只消费 `local/global`。
  查询失败重试至 `maxQueryRetryCount`。一次主查询及其所有重试共享同一个绝对 gRPC Deadline，
  总等待预算为 `requestTimeoutMs`（默认 500ms），重试不重新增加完整超时；预算耗尽后直接进入
  查询失败/本地兜底路径。主查询仍同步等待应答，异步改造不包含在这一预算限制中。
  `KvcmGrpcClient` 与 `KvcmMetaServiceClient` 各自关闭自己的后台任务和通道，前者不负责关闭注入的后者。
- 健康管理：daemon 线程每 `leaderRefreshIntervalMs(10s)` 刷 leader（`GetClusterInfo`）与
  worker 元数据；心跳/查询失败计数对 `heartbeatFailureThreshold(3)` /
  `queryFailureThreshold(10)` 判不健康。连续 `recoverySuccessThreshold(3)` 次心跳成功或查询
  成功均可恢复，两种成功计数独立，不混合累加；失败会重置恢复成功计数。
  心跳与查询并发更新使用原子计数和状态 CAS，不做串行化；并发完成时允许计数和健康判断
  短暂偏差，后续查询或心跳继续更新，周期心跳持续通知最新健康状态。
  降级后没有查询流量时仍依赖心跳恢复。预热期（warmup）失败忽略。健康变化通知监听者。
- 参数热更新：`CacheMatchConfiguration` 注册 `ConfigService` 更新监听器，用 volatile 字段发布
  最新的 `KvcmCacheMatchingConfig`；`KvcmGrpcClient` 与 `KvcmLeaderResolver` 不再缓存构造期快照，
  因此 `requestTimeoutMs`、`maxQueryRetryCount`、健康阈值与三个查询参数在更新后即时生效。
  单次查询开始时读取一次快照，同一查询的所有重试复用该快照。`leaderRefreshIntervalMs`、
  `localStandby.*` 与 `cacheMatching.type` 仍在启动时固定，修改需重启。

### LOCAL_STANDBY（兜底索引）

- 近似索引，**只由已路由请求写入**（write-on-route）：PREFILL/PDFUSION 路由成功后
  `RequestRoutingService` 在本地调度成功后调 `updateFromRoutedRequest`，由独立线程池异步落库，
  不等待索引写入完成；更新失败不影响调度响应。转发成功的 follower 不写入，
  follower 在本地兜底调度成功时写入自己的索引。master/follower 之间不复制。
- `LocalStandbyCacheIndex`：`ConcurrentHashMap<Long blockHash, ConcurrentHashMap<worker,
lastUpdatedNanos>>`，TTL 过期（用量超 `ttlReductionStartRatio(0.8)` 后 TTL 从
  `ttlMs(300s)` 线性降至 `minimumTtlMs(100s)`），容量上限
  `min(存活 worker HBM 估算块数 × capacityMultiplier(10), maximumEntries(200万))`，
  达到上限拒绝新映射。启动时要求 `0 < minimumTtlMs <= ttlMs`，压力比例为 `[0, 1]`
  内的有限值；比例为 1 时，仅在达到容量上限后使用最小 TTL。
  daemon 清理线程每 10s 检查用量并分批清理，用量达到 90% 时改为全量扫描；请求写入
  也可异步触发高水位扫描，但两次全量扫描至少间隔 10s。关闭索引时中断清理线程，
  扫描循环检测关闭和中断状态。
- 匹配时对每个 worker 的命中块数**减去其 `cacheMatchRollbackBlocks`**（下限 0）。
- 主路由和故障降级直接查内存索引；KVCM 影子对照使用异步查询，不让主路由等待影子任务的队列。
- `LocalStandbyComparisonService`：KVCM 为主时持续影子预测，与引擎实际命中
  （`CacheHitFeedback`）对比出 delta 指标——failover 前即可评估兜底质量。

### 查询编排与 failover

`CacheMatchQueryOrchestrator.findMatchingEngines()`：

1. KVCM 关闭 → LOCAL_SYNC。
2. KVCM 开启：`CacheMatchFailoverManager.activeSource()` 为 LOCAL_STANDBY → 查兜底
   （指标 `standby_fallback{active_source}`）。
3. 否则查 KVCM；成功时异步做 standby 影子预测；**内部重试耗尽后查询抛异常时当前请求同步降级
   查 standby，但 active source 保持 KVCM**（`standby_fallback{kvcm_query_failure}`）。KVCM gRPC client 同时报告
   `app.cache.kvcm.query.failure.qps`。
   Local Standby 的结果登记为预测；预测结果与选定 Worker 齐备时由 Local Standby 组件上报该 Worker 的预测命中值。有效的 engine feedback
   可进一步生成 cache-hit comparison 指标和 PV。预测登记异常不触发 KVCM 降级或 Local Standby 路由失败。

`CacheMatchFailoverManager`：监听 KVCM 健康——不健康且 `autoSwitch` 开 → 切 LOCAL_STANDBY；恢复健康 →
切回 KVCM；手动 `ACTIVATE_FALLBACK` 覆盖一切，
`RECOVER_PRIMARY` 要求 KVCM 已健康
（HTTP 入口 `POST /flexlb/cache_match/failover`，非 master 会转发给 master；状态查询
`GET /flexlb/cache_match/status`）。

`CacheMatchResult` 携带**应答源自己的 blockSize**（KVCM/standby 的块大小可能与请求主
hash 不同）和 `querySucceeded`。空匹配是成功结果，查询失败的结果不产生预测指标。
路由侧统一用 `blockSize × 匹配块数` 折算 token，并以请求 token 数作为上限。

## 客户端 block cache keys

- 客户端按目标引擎的哈希算法、block size 和 lookahead 规则计算有序 `block_cache_keys`，
  通过 Schedule 的 `cache_key_block_size` 提供对应块大小。非空 keys 必须携带正数块大小。
- Master 不接收原始 `input_ids`，不计算或重算 block hash，也不从 worker 推导请求块大小。
  未提供 keys 时按零 cache block 路由，支持不足一个完整 block 的请求。
- `BlockHashStrategy` 接口和 `VllmBlockHashStrategy`、`SglangBlockHashStrategy` 实现作为独立
  算法代码保留，包括所需的 `TokenIds`、vLLM CBOR 计算工具和测试；调度链路没有调用这些策略。
- LOCAL_SYNC、Local Standby 与 KVCM 复用同一组客户端 keys 和块大小，按请求顺序连续匹配，
  在首个 miss 停止。Local Standby 索引在路由成功后异步写入这些 keys。
