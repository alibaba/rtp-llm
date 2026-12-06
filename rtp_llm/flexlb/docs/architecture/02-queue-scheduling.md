# Scheduling and Request Lifecycle

FlexLB 逐条选择机器并返回路由，由调用方向引擎发送推理请求（SINGLE 返回模式，没有组批决策、收集窗口或 EnqueueBatch 批次发送）。
在 QUEUE 模式下，包含 PREFILL 或 PDFUSION 的请求按单向流水线调度：主队列（`OrderedRequestQueue`）在 Stage-1 经 `RequestRouteSelector.choosePrefill` 先做只读 Decode 分组可用性检查（指定分组遇首台可用 Decode 即 `O(1)` 短路，全组不可用直接返回 `REJECTED` 或 `BLOCKED` 抢占目标），再选出目标 `PrefillSelectionStrategy.Assignment`（记录单调时间戳 `chosenAtNanos` 并跳过已达硬上限 `maxInflightRequests` / `maxPendingComputeTokens` 的 Prefill；当全部 Prefill 硬满时请求留在主队列原位等待，容量释放后被唤醒的等待者**必须重新经 `choosePrefill` 按 cost（含缓存亲和与 Prefill 计划负载）选机**，不会直接绑定到刚释放容量的节点）。成功得到的不可变 `Assignment` 统一进入 `RouteDispatcher.admitAssignment` 单入口，在调度锁内决定 1-hop 直通（`IMMEDIATE`）还是按精确 Prefill 代际排队（`QUEUED`；仅挂 `PrefillEndpoint.PlannedLoad`，Decode 零软负载），放行时统一走 `RequestRouteSelector.selectRoute` 先锁定 `P1` 再直选 Decode 与可选 VIT。

## 调度入口

同一个业务 request_id 按 RequestPhase 分为 ENCODER 与 GENERATION 两条生命周期。
请求托管围绕 `commitRoute` 边界拆分为三个正交组件：

- `RequestLifecycle`：负责提交前准入登记（`register`）、调度截止时间（`REQUEST`，由 `onDeadline` 直接完成提交前超时结算，不借用 `RouteExecutionTracker` 的提交后工作线程池）、选址尝试门控（`tryBeginSelection`/`endSelection`）、共享选路提交与回滚事务（`executeSelection`/`endSelectionOnExit`）、原子路由提交与回滚（`commitRoute`）及提交前取消；提交前取消一步归档，零清理开销。`RequestLifecycle` 不反向持有 `RequestScheduler`，不承担请求投递或选路执行；等待队列摘除通过 `addPendingEndListener` 监听事件通知。
- `RouteExecutionTracker`：在 `commitRoute` 后单向接管已提交路由的执行状态（`ActiveExecution`），处理 Worker 状态事件、`VISIBILITY`/`INACTIVITY` 期限、远端 `EngineRequestCanceller` 取消以及幂等的本地端点释放与归档。
- `ResponseDispatcher`：通过 `dispatchResponse` 在回包线程池完成调度结果。调用方主动完成或取消 `RequestFuture` 时，由 `RequestLifecycle` 在调用线程决定是否接受，关停会等待已接纳的回调结束。
  具体调度器（`DirectRequestScheduler`、`QueuedRequestScheduler`）直接实现 `RequestScheduler` 并单向组合 `RequestLifecycle`（注册待调度结束监听并在 `stop()` 移除），负责启动选址以及容量不足时的拒绝、等待或抢占策略，不再继承基类；`RequestRoutingService` 组合 `RequestLifecycle` 与 `RequestScheduler`，先调 `lifecycle.register(ctx, scheduler.schedulingTimeoutError(), onRegistered)` 登记，再触发 `scheduler.scheduleRequest(ctx)`；`ApplicationLifecycle` 直接注入并关停 `RequestScheduler` 与 `RequestLifecycle`，不再需要 `RequestLifecycle.bindScheduler` 或 Spring `BeanPostProcessor` 反向绑定。

- DIRECT 立即进行一次选址，成功后返回路由；无法接纳时返回对应拒绝。
- QUEUE 独立组合 priority.enabled 与 policy.type（FIFO），对需要 PREFILL/PDFUSION 的请求执行 DSV4 风格单向流水线控制：
  1. **全局队列选择 planner、按组跨队列优先级门控、单一等待索引与轻量槽位预算闭环（`ScopeThrottleTable`）。** 启用优先级时先选高优请求，同优先级按入队顺序分配 planner。所有因容量阻塞停泊的等待者均统一归属 `OrderedRequestQueue` 的按 `WaitScope` 停泊索引（单一等待事实源，`RouteDispatcher` 不保存任何容量阻塞项）。并行选路时，跨两级队列统一按组维持优先级门控：按组放行下限 `dispatchGroupBarrier(group)` 合并该组 `decodeBarrier(group)`（`orderedQueue` 该组 DECODE 停泊最高优与覆盖该组的抢占挂起最高优）、同组在途任务最高优、本轮同组扫描候选最高优以及当规划批满或该组/未分组处于 Stage-1 背压时 `orderedQueue` 中同组最高可调度优先级，禁止 A 组背压冻住健康 B 组派发。在 `admitAssignment` 入口（若 `priority < decodeBarrier(group)` 则不进 `RouteDispatcher` 直接停泊主队列并登记对应范围，且 `allowImmediate` 仅对比同组优先级）与 `pollReady` 放行处（合并每组 `readyQueues` 最高可派发优先级 `readyPriority` 及按组缓存的 `dispatchGroupBarrier(group)`，确保同组同批绝不混发不同优先级）两处强制执行，彻底杜绝低优跨级超车与跨组假死。
     `OrderedRequestQueue` 保持纯粹的优先级队列与按 `WaitScope` 分组的停泊索引（`park` / `unpark` / `remove` / `highestParkedPriority` / `pollHighestParked` 均为 O(1)），不维护任何 permits、KV 余量或周期探测状态。容量反馈与控流收口于包内纯锁内状态协作类 `ScopeThrottleTable`（不持有锁、线程、生命周期或 `RouteDispatcher` 引用），不再向 `RouteDispatcher` 跨类托管任何令牌：
     - **锁外准确槽提示、解耦预算与下线快败**：`onEndpointCapacityChanged` 在调度锁外调用 `ScopeThrottleTable.freeSlotsHint` 根据既有快照计算整型槽提示（Decode 先查 `maxEngineRequests` / `maxRunningStreamSize` 剩余槽位为 `0` 时直接返回 `0`，槽位有余但 `hasKvLimit` 硬/预期 KV 余量 `<= 0` 时仅返回 `1` 单探针防 KV 满载惊群，无请求数上限返回 `1`；Prefill 若 `!acceptingRequests()` 或 `admissionBlocked()`（含 `maxPendingComputeTokens` 满）返回 `0`，否则返回 `maxInflightRequests - outstandingRequests`；其他接受请求的角色返回 `1`）；`freeSlotsHint > 0` 时递增容量序号并更新 `latestScopeCapacitySeq` / `latestUnscopedCapacitySeq`，向所有匹配 `(role, group)` 的条目累加总预算 `min(max(wakeCap, queuedDepth), budget + freeSlotsHint)`；节点关闭（`!acceptsNewRequests()`）时若匹配范围仍有阻塞等待者且 `budget == 0`，补 `budget = 1` 触发单探针快速失败或切组。
     - **按 `wakeCap` 分拍并发泵送、遇满急刹与单探针续充/退款**：`ScopeThrottleTable.pumpReadyScopes` 在优先级模式下按最高优降序遍历 `budget > 0` 的范围，单范围同时在途探测数（由 `executing` 中 `wokenScope` 派生，零额外可变计数）封顶 `wakeCap = min(plannerCount, 8)`，使大突发释放（如 16 槽 > `wakeCap`）即便经 `RouteDispatcher(QUEUED)` 也能分拍自动消化；每条从 `OrderedRequestQueue` 弹出前重新校验 `scopeBarrierLocked` 与 Stage-1 按组背压；遇 `BLOCKED` 且 `attemptSeq >= openSeq` 时立即经 `brakeOnBlocked` 急刹（`budget = 0`），旧尝试遇更新事件则保留 `budget >= 1` 防漏唤醒；当由该范围放出的请求（`SchedulingTask.wokenScope`）提交 `SUCCESS`、或在真正消耗资源前以 `CLOSED` / `REJECTED` / `RETRY` / `TARGET_UNAVAILABLE` 离开，或 `RouteDispatcher` 中排队条目被取消离开且对应范围 `budget == 0` 仍有等待者时，仅补 `1`（单探针级联或退还预算），绝不因普通新请求成功误唤已停泊等待者。
     - **快路径停泊、按组轻量缓冲背压与优先级绕过**：存在对应范围节流条目时，新到达的低优先级或同优先级请求（`priority <= decodeBarrierLocked`）直接快路径停泊跳过无效 Stage-1，更高优先级新请求绕过并尝试抢占；高优请求经 `SUCCESS`、取消、`REJECTED` 或抢占离开时统一调用 `ScopeThrottleTable.releaseBarrierForDeparted`（含跨组未固定请求释放组内屏障）为被挡范围补 `budget = 1`。同时，Stage-1 投往 `RouteDispatcher` 的候选（含普通扫描与主队列停泊唤醒）受按组缓冲背压约束（`RouteDispatcher.queuedCount(group)` 上限 `prefillBufferCap = dispatchMaxConcurrency + decisionBatchSize`，优先级模式下允许 `priority > highestPriority(group)` 的更高优请求绕过；拒绝时仅将对应 `group` 记入 `backpressuredGroups`，仅当被背压组的排队数真正降到 `< prefillBufferCap` 或其最高排队优先级下降时才触发 `orderedQueue.beginScan()` 回卷，健康对等组派发绝不触发回卷）。
     - **周期单次兜底**：每 `capacityCheckIntervalMs` 通过 `ScopeThrottleTable.preparePeriodicProbes` 对 `budget == 0`、无在途探测且未被屏障挡住的范围置 `budget = 1` 并按轮次 `lastProbeRound` 轮转探测（跨归还主队列不丢失，确保同级小请求不被超大队首饿死），在每次 `chooseTasks` 扫描与发车前优先通过 `RouteDispatcher.drainExpired` 精确清理过 `assignmentTtlMs` 的条目，确保过期高优项先回到主队列再参与优先级仲裁，严格遵守高优优先、零跨级反转与零惊群。
       当 Decode 发生容量阻塞时，Stage-1（`choosePrefill`）与 Stage-2（`selectRoute`）统一经 `QueuedRequestScheduler.handleBlocked` 处理：若目标 Decode 未被更高优先级 `ResourceWait` 保护且允许抢占，则直接基于真实占用（`DecodeEndpoint.resourceSnapshot()`，零软负载干扰）发起抢占，不修改 `RequestPreemption` 公开接口。抢占恢复（`resumeSelection`）中，若 `acquired != null`，作为单入口的显式例外直接走 `selectAndRegister(ctx, policyGroup, acquired)` 锁定其余角色并提交，避免已持有的 Decode 硬预留在 `RouteDispatcher` 内长时间挂起；若 `acquired == null` 且请求走两级流水线（`router.usesDispatcher(request)`），则经 `restoreUnparkedLocked` 保留原 `placementSequence` 退回主队列重新经 `choosePrefill` 按最新 Prefill 负载与缓存亲和选机；若该抢占请求已超时或取消离开，立即调用 `ScopeThrottleTable.releaseBarrierForDeparted` 唤醒被其屏障挡住的低优先级等待者。
  2. **统一放行入口与单维度控速（RouteDispatcher）**：`RouteDispatcher` 与 `DecodeEndpoint` / `DecodeResources`、流控闸机及容量停泊索引彻底解耦，不承载容量通知、探测策略、阻塞索引或跨类令牌；在同一调度锁下仅管理按 Prefill 代际组织的纯下发队列、1-hop 共享并发直通（`activeDispatches < dispatchMaxConcurrency = min(plannerCount, max(16, decisionBatchSize * 2))`）、按组缓冲指标（`queuedCount(group)` 与 O(W) `highestPriority(group)`）、`PrefillEndpoint.PlannedLoad` 单向软负载凭据、基于 `TreeSet` 精确增删的 `assignmentTtlMs` 索引（`AssignmentExpiryTracker` + `drainExpired`，默认 `-1` 永不过期）、`RemovedEntry(request, group)` 及 `SMOOTH` 定时唤醒时刻；`QueuedRequestScheduler` 收口为事件循环、执行名额、按组背压/优先级门控与归属仲裁（并由 `ScopeThrottleTable` 承载纯锁内槽位预算状态机）。
     Stage-1 规划线程拿到不可变 `PrefillSelectionStrategy.Assignment` 后在调度锁外采样 Prefill 快照，再在调度锁内调用 `RouteDispatcher.admitAssignment`（仅 `TARGET_UNAVAILABLE` / `IMMEDIATE` / `QUEUED` 三态，同时校验目标 Prefill 仍 `acceptsNewRequests()` 且代际匹配）——当共享并发未达上限、目标 Prefill 本地队列为空且下发策略允许立即放行时，直接预扣共享并发与在途计数并领取 `PrefillEndpoint.PlannedLoad` 凭据，在同一规划线程上执行 `selectRoute → commitRoute`，`PrefillEndpoint` 在 `stateLock()` 内完成硬登记的瞬间自动消费对应 `PlannedLoad`，零额外排队与线程切换。
     否则将 `(request, Assignment, PrefillEndpoint.PlannedLoad)` 放入 `RouteDispatcher` 按精确 `PrefillEndpoint` 代际排队（仅 `READY` / `TIMED` / `BLOCKED` 三态）；同优先级内支持可配置出队顺序 `scheduler.prefillDispatch.queueOrder`（默认 `FIFO`，可选 `MIN_COMPUTE`：按本机 computeTokens 升序、cacheHitTokens 降序、FIFO 兜底）。
     每台 Prefill 由可插拔 `PrefillDispatchPolicy` 控制下发节奏，所有策略共同遵守 `maxInflightRequests` 与可选 `maxPendingComputeTokens` 硬上限（引擎空闲或无待算请求时允许跨线放行 1 条防巨型请求死锁），并在 `selectNext` / `evaluateQueueState` 中直接按有序队列评估可派发状态：
     - `IMMEDIATE`（默认）：满足硬上限即立即放行。
     - `SMOOTH`：在硬上限与 `maxWaitingRequests` 内，结合引擎上报的 `maxBatchTokensSize`（或显式 `batchTokens`）、当前 running batch 进度及实测耗时 EWMA 按线性水位平滑释放额度，已有待算请求时禁止跨线突增；同优先级内允许最多 64 条窗口中更小可满足请求跳过超额队首，仅在队首即使在满水位下也不可调度（`pending + head > target`）时允许不低于 `minPriority` 的更小请求填充剩余批空间，并在 `evaluateQueueState` 中按窗口最小 `computeTokens` 计算精确 `TIMED` 唤醒时刻。
  3. **统一发车选址与回主队列边界。** 放行时统一走 `RequestRouteSelector.selectRoute(ctx, policyGroup, null, assignment)`：先对已分配的 `P1` 原子硬登记（`prefillStrategy.registerAssigned`），再直跑标准 `decodeStrategy.selectAndRegister(ctx, group)` 与可选 `vitStrategy.selectAndRegister(ctx, group)`。单台 `D1` 满、下线或被高优抢占保护时当场跳过选同组 `D2` 一次成功，不回滚 `P1`、不回主队列。Stage-2 仅在首次选址或存在旧缓存选择时递增 `routingAttempts`，避免 Stage-1 + Stage-2 双重计数。
     各角色未提交的 `rollbackSelection` 在移除真实预留后于锁外触发容量通知；`runTask finally` 先调用 `dispatcher.finishDispatch` 释放下发并发、在途计数与旧 `PrefillEndpoint.PlannedLoad`（通过 `prefill.releasePlannedLoad(token)`）并刷新 Prefill 快照，再执行 `applySelectionResultLocked`。发车未提交时，请求按统一单一等待索引语义回到主队列 `OrderedRequestQueue`（始终保留原 `placementSequence` 与排队顺序）：
     - 瞬时单机竞争或切组重试（`P1` 物理下线/切代际、`P1` 瞬时硬满竞争失败 `BLOCKED(PREFILL/PDFUSION)`、`RETRY` 含多组跨组切组、`assignmentTtlMs > 0` 过期或抢占未获槽 `acquired == null`）：经 `restoreUnparkedLocked` 不停泊回到主队列，立即按最新 Prefill 负载与缓存亲和重选；
     - 组内 Decode（或 VIT）全满且未进入抢占（`BLOCKED(DECODE/VIT)`）：立即释放旧 `PrefillEndpoint.PlannedLoad`（避免阻塞期间虚占 Prefill 软规划预算），经 `addOrRestoreLocked` + `orderedQueue.park(request, waitScope)` 停泊在主队列对应 `WaitScope` 下并经 `ScopeThrottleTable.brakeOnBlocked` 急刹；待容量释放唤醒后重新经 `choosePrefill` 按当时最优 Prefill 与最新 KV Cache 亲和选机，彻底消除双等待索引与长期滞留 `PlannedLoad` 偏移。
  4. **单事实归属、单向锁序与故障清理**：未提交请求在主队列（`OrderedRequestQueue`）、`RouteDispatcher` 与抢占等待之间保持单一归属，**全局调度锁永不嵌套 Endpoint 锁或请求锁**（所有 Endpoint 快照均在调度锁外采样后传入）。
     取消、超时或停机时在任意阶段 O(1) 摘除并重算 `SMOOTH` 定时唤醒（`stop()` 在调度锁内置 `stopped = true` 并汇总 `orderedQueue`、`dispatcher`、`executing` 与 `preemption.pendingWork()` 统一完成待调度停机收尾；优先级模式下对主队列与 `RouteDispatcher` 对称处理，仅当被移除请求优先级严格高于剩余同范围阻塞等待者、确实解除优先级屏障时触发唤醒，非优先级模式不发伪容量事件）；Prefill 下线或切代际时，其 `RouteDispatcher` 队列中的未提交请求按原 `placementSequence` 排空退回主队列重选。
  - 不含 PREFILL/PDFUSION 或包含 ENCODER 的请求（`router.usesDispatcher(context) == false`）直接走单阶段 `selectAndRegister`，不进入 RouteDispatcher。

SINGLE 是固定行为，无须配置决策策略或交付模式。
自定义调度器、排序与选址策略仍通过各自入口扩展。
SchedulingQueue 直接保存 RequestContext；OrderedRequestQueue 的节点、成员索引与扫描游标不对外暴露。
Scheduler 用 executing 记录尚未结束的任务，队列成员和任务各有一个负责位置。
取消移除队列成员，但执行记录保留到选址或抢占结果清理结束，期间不会重复选路。
容量变化按角色通知。调度器在派发 planner 时记录通知序号，选路期间发生的变化也能触发重试。周期检查作为兜底。
CapacityKey 只标识角色、分组和可选端点。实际容量由 Endpoint 在登记时原子核对。
plannerCount 限制并行调度任务，executing 统计已安排但未结束的选路和抢占恢复任务。
FIFO（含优先级排序）按 `ceil(remaining × scanBudgetMultiplier)` 检查全局队列条目，默认倍率为 2。
等待中的请求重新参与全局队列的有序扫描。
planner 处理完选路结果后释放执行名额并通知调度线程。调度线程按当时可用的名额补派任务。
抢占结果回调先使结果可读，再通知调度线程。调度线程在调度锁内检查是否有空闲名额和就绪动作，
有空闲才读取抢占就绪列表，准备派发普通请求时才读取抢占等待集合。恢复选路与普通选路共用 plannerCount 个执行名额。
关闭先停止接纳并结束排队请求，保留规划线程处理晚到结果，待任务清理完成后关闭线程池。

## 选址与路由响应

RequestRouteSelector 选择所需角色并登记资源，部分角色失败时撤销已取得的登记。
完整路由构造后由 Scheduler 交给 `RequestLifecycle.commitRoute` 统一确认端点登记并原子提交或回滚；未进入提交阶段就中止的路由由 `RequestRoute.rollbackSelections` 释放，并经 `RequestLifecycle.endSelection` 结束尝试。Selector 和路由发布入口不重复关联 Context。
PrefillEndpoint 在登记时检查当前代际、工作量和请求数上限；
DecodeEndpoint 独立检查 KV 和请求容量。

选址成功后，Scheduler 在请求锁内再次核对期限、取消和精确选址身份，
核对 Decode 预留仍存在并记录路由发布。
提交成功后，同一次选址收尾直接准备路由响应；没有独立发送阶段、发送状态枚举或二次发布回报。
选址尚未收尾时，取消与 Worker 反馈先记录事实，资源回滚完成后再执行结束动作。
网络取消、容量通知和用户响应回调在请求锁外执行。
返回路由不表示引擎已经完成请求，也不立即删除资源记录。

路由失效或提交失败时，先完成本次尝试的资源回滚。
QUEUE 依据失败原因等待或重新选址，旧尝试不能修改新请求的记录。

## Prefill 工作量

PrefillTimePredictor 只计算 computeTokens：

    computeTokens = max(0, inputTokens - effectiveCacheHitTokens)

Endpoint 按请求保存已登记的 compute tokens，并在状态对账时区分运行中与待算（pending）请求及实测耗时 EWMA，供 RouteDispatcher 下发策略采样。
选址的评分与准入分别处理：COST_BASED 支持可选 cacheAffinity；在 DIRECT 与 QUEUE 规划阶段均跳过硬满节点并回退其他可接纳节点，在 QUEUE 规划时合并计入 RouteDispatcher 排队/在途 computeTokens 以自然分流。
统一请求数上限默认 128，Engine 已有但本地未知的请求也计入；可选 `router.roles.prefill.admission.maxPendingComputeTokens` 限制单机待算 computeTokens 上限（默认不限）。

OrderedRequestQueue 保存唯一成员索引并提供 FIFO 或按优先级分桶的 FIFO 顺序。

requestLifecycle 位于顶层：dispatchTimeoutMs 默认 60000，DIRECT/QUEUE 都从入口计到路由提交；
inactivityTimeoutMs 默认 60000，从提交开始，仅匹配该路由的 Engine 请求反馈续期。
engineVisibilityMultiplier 默认 2.0。可见性使用单请求估计毫秒数
computeTokens + 0.02 × reusedTokens。PrefillEndpoint 估计此前工作与当前请求的剩余时长，
`RequestLifecycle` 乘系数、加 10000ms 观察余量并生成绝对期限。
缺少可靠工作量/耗时则不预测；排序分数与时间估计不混用，墙上时间不扣减 token 工作量。
ExpirationTimer 继续管理 REQUEST、INACTIVITY、VISIBILITY；VISIBILITY 仅诊断，不结束或释放请求。

## 请求状态与结束

RequestRepository 保存活动请求（`ActiveRequest(RequestContext, RequestLifecycle)`）及最近结束的 RequestState。归档存储在 Repository 内将摘要与所属 `RequestLifecycle` 关联，查询只返回纯数据摘要；摘要不持有路由或调度器引用。`RequestContext` 仅通过布尔标志记录已登记状态，不再反向持有 `RequestLifecycle`；`RequestRoute` 仅保存冻结的 `requestId`、优先级、配置及 `RoleSelection` 列表，不再反向持有 `RequestContext`。`RequestRoutingService` 位于调度入口层 `balance.schedule`，使 `balance.request` 仅保留纯请求/响应数据。
RequestContext 持有输入、配置、优先级、Future 和单一互斥的 `Stage` 字段（`Pending` → `ActiveExecution` → `Archived`，或 `Pending` → `Archived`），非生命周期的计时、追踪、缓存命中、抢占统计与调度诊断数据剥离到独立的 `RequestTelemetry`，不竞争请求生命周期锁。
对外状态查询通过 `RequestContext.toRequestState()` 直接从当前 `Stage` 投影，不再维护多字段 `Snapshot` 快照对象。

- **提交前（`Pending`，由 `RequestLifecycle` 拥有）**：
  - 未提交选址取得的临时路由仅保存在调度器局部调用栈中；未进入 `commitRoute` 前中止时由 `RequestRoute.rollbackSelections()` 回滚端点登记，进入 `commitRoute` 后失败或取消时由 `commitRoute` 的 `finally` 同步调用 `rollbackSelectedRouteResources` 回滚端点登记并收尾尝试，不挂入 `RequestContext`；仅在 `confirmSelection` 至 `tryCommitRoute` 的极短发布窗口内通过 `Pending.beginRoutePublication` 缓存匹配该路由的早到 `WorkerRequestEvent`，并在 `tryCommitRoute` 内原子回放。
  - 提交前取消或调度超时若不在选址中，直接通过 `endPending` 写入终态、触发 `pendingEndListeners` 摘除调度队列、归档并派发错误响应，不进入提交后清理流程；若正在选址（含 Decode 抢占等待），先记录取消意图并立即通知 `pendingEndListeners` 唤醒抢占/队列清理，对外查询呈现 `CANCEL_REQUESTED`，待选址退出回滚后由 `endSelection` 归档并派发响应。
  - 提交时 `commitRoute` 先标记发布中、校验端点并独立确认所含角色登记（`DECODE`、`ENCODER`、`PREFILL`/`PDFUSION` 互不互斥，多角色组合如 `ENCODER + PREFILL` 独立确认全部角色），随后在请求锁内调用 `tryCommitRoute` 原子核对选址身份、取消与截止时间，一次切换为 `ActiveExecution` 并回放早到 Worker 事件；随后由 `ResponseDispatcher.dispatchResponse` 在锁外派发成功响应并标记 `responseDispatched`，再交由 `RouteExecutionTracker.onRouteCommitted` 同步执行期定时器（若早到事件已推进结束则同步触发 `reconcileEndingExecution`）。响应派发前失败时由 `finally` 回滚未提交登记；响应派发后若 `onRouteCommitted` 抛异常仅记录失败，绝不重复完成响应或回滚已派发路由；若响应派发本身失败，立即转入 `RouteExecutionTracker.failCommittedRoute` 取消并清理远端执行。
  - 调度截止时间直接读取不可替换的 `SchedulingMetadata`，超时错误码在 `RequestLifecycle.register` 时按调度器声明写入 `Pending`，全提交前阶段统一复用。
- **提交后（`ActiveExecution`，由 `RouteExecutionTracker` 拥有）**：
  - `ActiveExecution` 独立保存已提交路由、各角色远端释放确认（`prefillWorkerReleased`/`decodeWorkerReleased`）、本地释放确认（`encoderLocalReleased`/`prefillLocalReleased`/`decodeLocalReleased`）、`VISIBILITY` 与 `INACTIVITY` 期限以及终态。
  - Worker 上报与 Endpoint 关闭通过 `WorkerRequestEvent` 传递精确登记、角色、Endpoint 和事件事实，`RouteExecutionTracker.onWorkerRequestEvent` 在请求锁内校验路由与登记身份并更新 `ActiveExecution`（尚未提交且处于发布窗口时交由 `Pending.recordEarlyWorkerEvent` 缓存）；`prefillCompleted` 仅对 `PREFILL` 置位，终结角色按 `DECODE -> true`、`PREFILL/PDFUSION -> decode == null`、`ENCODER -> prefill == null && decode == null` 独立判定，避免 `ENCODER + PREFILL` 中 Encoder 先完成即提前归档。
  - 提交后取消记录取消原因与终态，不改写已派发的首次成功响应；`reconcileEndingExecution` 在请求锁外按需触发 `EngineRequestCanceller` 远端取消（发送给选定 Decode 并携带 Prefill 地址）和幂等本地端点释放，两端本地释放均完成后调用 `archiveExecution` 切换为 `Archived`、移除取消任务、归档到 Repository 并清理定时器。
  - 无反馈超时（`INACTIVITY`）走统一取消与清理路径，不直接删除在途资源；正常完成但另一角色迟迟未释放时，也由 `INACTIVITY` 触发远端取消并保留原成功终态。
  - 远端取消回复经 `RouteExecutionTracker.onEngineCancelReply` 确认后再次推进 `reconcileEndingExecution`，已归档请求的晚到回复被忽略。

RequestTelemetry.Timing 统一保存观测时间：AtMs 是 Unix 毫秒时间点，Nanos 是单调时钟时间点，ElapsedUs/DelayMs 是耗时。
登记时间同时用于队列观测和生命周期查询；没有第二份 enqueueTime。
RequestTelemetry.PreemptionStatistics 一次保存已提交抢占的诊断成本和请求数量，成本不解释为毫秒。
请求与选址尝试通过请求对象和选址编号（`SelectionAttempt`）匹配，Endpoint 仍按精确资源记录和代际校验；不额外维护请求 incarnation 计数。

## Decode 抢占与取消

Decode 抢占由具体 DecodePreemptionPlanner 选择请求，DefaultRequestPreemption 执行普通取消并等待 Endpoint 的容量变化。`DefaultRequestPreemption.start` 通过 `installed` 标志保证启动中途抛异常时原子移除 `decodePreemptionWaits`，不在 `pendingWork()` 遗留幽灵任务。
DefaultRequestPreemption 报告等待结果是否就绪，并在登记新的抢占等待或收到相关 Endpoint 的容量通知时递增版本。
QueuedRequestScheduler 在版本变化或定时检查到期时重新检查当前等待，并在有空闲规划线程时派发本轮剩余的检查。
RequestContext 不保留独立抢占事务、取消阶段或恢复交付协议。
EngineRequestCanceller 向原引擎发送单请求 Cancel，处理有界重试和晚到回复；一轮耗尽后仍保留精确路由，
由定时恢复入口继续下一轮。关闭时停止恢复并等待已提交回调。
Scheduler.cancel 记录本地取消并提交清理后返回，不等待引擎回复，也不表示容量已经释放。
EngineRequestCanceller 通过 `RouteExecutionTracker.onEngineCancelReply` 回报结果，由 `RouteExecutionTracker` 校验原请求与精确路由后推进资源释放；已归档请求的晚到回复被忽略，
取消任务持有的 Context 引用不依赖请求仍在活跃索引中。
取消确认和资源释放使用精确路由、预留及请求身份。
RequestRoute 不携带抢占资源或 continuation。`RequestContext.Pending` 内部持有当前精确等待（`resourceWait`），
DecodeEndpoint 保存同一对象；取消、结束或选路退出清除 Context 引用后，残留索引立即失去优先级约束作用。
多个等待者取有效等待中的最高优先级；更高优先级请求仍可接纳。
等待的 Future 只在 Endpoint 锁外完成，晚到登记由结果接收方精确回滚；等待本身不占规划线程。

## 关闭

停止接纳后，停止调度来源并推进已有请求结束。
等待已接纳的选址、取消、清理和响应工作，再关闭相关执行器。
DIRECT 通过固定大小的守护平台线程池执行选路与提交，并在同一线程内连续排空等待队列以复用选路 `ThreadLocal` 缓存、避免虚拟线程 pinning；并发上限取 JVM 可见 CPU 数，最少 2、最多 8。
等待名额的请求留在 DIRECT 调度器。提交前 `REQUEST` 超时由 `RequestLifecycle.onDeadline` 直接结算，提交后的 `INACTIVITY`/`VISIBILITY` 期限处理与异步清理共用 `RouteExecutionTracker` 的独立虚拟线程执行器。
`RouteExecutionTracker` 跟踪已接纳的执行期超时和清理工作供停机分阶段等待，由应用最终关闭该执行器。
计时线程由 JDK ScheduledThreadPoolExecutor 管理，TaskTimer 只保留可替换的单次定时入口。
没有批次发送执行器、在途 payload 字节预算或批次回调排空流程。
