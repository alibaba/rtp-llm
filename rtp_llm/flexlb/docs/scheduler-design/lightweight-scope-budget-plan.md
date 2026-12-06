# 轻量级 Scope Budget + 缓冲背压重构方案

> **适用范围**：`flexlb-balance` 模块下的 `RouteDispatcher` 与 `QueuedRequestScheduler`
> **文档用途**：供方案评审（Feasibility Review）与后续开发落地直接依据；正文均基于当前工作区源码核对。
> **演进注记**：Phase 1（ScopeThrottle + 轻量背压）落地后，已在 **Phase 2（方案 A：单一等待索引）** 进一步移除 `RouteDispatcher.BlockedIndex`，将全部容量阻塞等待收口至 `OrderedRequestQueue`；详见文末第 8 节与稳态架构文档 [`docs/architecture/02-queue-scheduling.md`](../architecture/02-queue-scheduling.md)。

---

## 1. 背景与问题

当前两级调度主链路集中在两个大类：

- `flexlb-balance/src/main/java/org/flexlb/balance/queue/RouteDispatcher.java`（1202 行）
- `flexlb-balance/src/main/java/org/flexlb/balance/schedule/QueuedRequestScheduler.java`（1760 行）

现行 `ScopeGate`（严格单飞 `inFlight <= 1`）+ `probeScope` 跨类令牌托管机制带来两类突出问题：

1. **Master 突发派发速度慢**：
   - `ScopeGate` 强制 `inFlight <= 1`，当 Decode 一次释放多个槽位（或新节点上线）时，本可并行的多个请求被串行化为逐个往返（Stage-1 → `RouteDispatcher` → Stage-2 → 归还 `inFlight` → 下一拍）。
   - 当探路请求命中 Prefill `SMOOTH` 爬坡期进入 `TIMED` 排队时，会继续攥着 `probeScope` 卡住整扇闸机。
2. **跨边界复杂度与死锁面大**：
   - 为了支持 `probeScope` 在排队期间继续持有，`RouteDispatcher` 被迫引入：`probeHoldersByScope`、`clearProbeScope`、`releaseQueuedProbeHoldersBelowPriority`、`untrackProbeHolder`、`DispatchCandidate.probeScope`（可变字段）、`RemovedEntry.probeScope`、`Admission.queuedUnscheduled`。
   - `QueuedRequestScheduler` 随之引入：`ScopeGate.inFlight`、`unscheduledBypassed`、`releaseProbeScopeLocked`、`releaseDeferredProbeHoldersLocked`、3 张容量序号表（`latestGroupCapacitySeq` / `latestAnyGroupCapacitySeq` / `latestRoleCapacitySeq`）及 6–7 处重复的令牌回收分支，且一旦漏还 `inFlight` 就会造成该 scope 永久卡死。

---

## 2. 目标与不可破坏红线

### 2.1 目标

1. **按槽并行派发，提速 Master**：资源释放多个槽位时，单拍并行放出最多 `wakeCap` 个请求，不再单飞串行。
2. **轻量防惊群**：通过 `wakeCap` 硬封顶 + 撞墙 `budget = 0` 急刹 + `RouteDispatcher` 一行轻量缓冲背压，控制试探规模，不把全队列唤醒或提前算爆 Stage-1。
3. **大幅简化代码与职责边界**：彻底删除 `probeScope` 跨类令牌传递、`inFlight` 单飞锁死与 AB-BA 抢回补丁；`RouteDispatcher` 对流控闸机零感知。

### 2.2 不可破坏红线

- **原地等待不回主队列**：Stage-2 遇 Decode/VIT 饱和时，请求仍原地留在 `RouteDispatcher`（保留 Prefill KV Cache 亲和与原排位，不回主队列破坏优先级）。
- **严格优先级语义不变**：高优先级阻塞项（无论在 `OrderedRequestQueue`、`RouteDispatcher` 还是在途抢占中）仍挡住同组低优先级；满载时低优先级新到达仍 fast-park，更高优先级仍绕过以触发 Decode 抢占。
- **周期巡检轮转防饥饿保留**：保留 `RequestContext.lastProbeRound` 及 `probeRound` 参数在高优桶内轮转。
- **锁顺序不变**：所有 `WorkerEndpoint` 快照与槽位读取必须在 `QueuedRequestScheduler.lock` **锁外**执行，严禁持调度锁调用 `endpoint.selectionSnapshot()`。
- **工程规范**：改动后须通过 `tools/order_java_members.py --check`、全仓库 `./mvnw spotless:check -Pspotless-check` 及 `flexlb-balance` 全量单元测试。

---

## 3. 核心设计规格

### 3.1 各角色“只看槽”容量提示（锁外计算，不看 KV Cache）

在 `QueuedRequestScheduler.onEndpointCapacityChanged(WorkerEndpoint endpoint)` **获取 `lock` 之前**，直接根据现有快照计算整型 `int freeSlotsHint`（**无需修改 `flexlb-worker` 公共接口**）：

| 角色                   | 依据对象                                                                        | 计算公式                                                                                                                                                                                                                                                                                                                                                                           | 说明                                                                         |
| ---------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| **Decode**             | `DecodeEndpoint.selectionSnapshot()` 中的 `AdmissionCapacity` + `CapacityUsage` | 若 `!decode.acceptsNewRequests()` 返回 `0`。<br>`freeReqs = cap.hasRequestLimit() ? max(0, cap.maxEngineRequests() - usage.occupiedRequests()) : ∞`<br>`freeRunning = cap.hasRunningStreamLimit() ? max(0, cap.maxRunningStreamSize() - usage.occupiedRunningRequests()) : ∞`<br>若两者均为 `∞`（纯 KV 限流配置）返回 `1`；否则返回 `min(freeReqs, freeRunning)`（截断到 `int`）。 | **明确不看 KV Cache 余量**；KV 满时靠 `wakeCap` 封顶 + `BLOCKED` 急刹兜底。  |
| **Prefill / PDFUSION** | 锁外已采集的 `PrefillEndpoint.SelectionSnapshot`                                | 若 `snapshot == null \|\| !snapshot.acceptingRequests()` 返回 `0`；否则返回 `max(0, snapshot.maxInflightRequests() - snapshot.outstandingRequests())`。                                                                                                                                                                                                                            | `SMOOTH` 节流由 `RouteDispatcher` 自身策略与 3.3 轻量背压保护。              |
| **Encoder / 其他**     | `WorkerEndpoint`                                                                | 若 `!endpoint.acceptsNewRequests()` 返回 `0`；否则返回 `1`（事件累加）。                                                                                                                                                                                                                                                                                                           | 如后续暴露 `requestLimit` 可直接改为 `max(0, requestLimit - currentCount)`。 |

### 3.2 轻量 `ScopeThrottle`（替代 `ScopeGate + probeScope`）

在 `QueuedRequestScheduler` 中用 `ScopeThrottle` 替代 `ScopeGate`：

```java
private static final class ScopeThrottle {
    private int budget;                  // 允许释放的请求数，0 = 关闸，上限 wakeCap
    private long openSeq;                // 最近一次充值序号，防旧尝试 BLOCKED 误关闸
    private boolean periodicProbe;       // 当前是否为周期轮转探测批次
    private long activeProbeRound;       // 周期轮转轮次（配合 RequestContext.lastProbeRound）
    private int periodicProbePriority = -1;
}
```

**彻底移除**：`inFlight`、`open`（由 `budget > 0` 表示）、`unscheduledBypassed`、`probeScope` 全链条。

参数推导（复用已有配置，不新增配置项）：

- `wakeCap = Math.min(plannerCount, 8)`（或 `Math.min(plannerCount, Math.max(1, Math.min(8, decisionBatchSize)))`；单拍并行上限，且不超过 planner 线程数）。
- `prefillBufferCap = Math.max(1, decisionBatchSize)`（`RouteDispatcher` 非阻塞排队的轻量缓冲上限）。

#### 四条闭环规则（全在 `QueuedRequestScheduler.lock` 内）

1. **容量事件充值**（`creditMatchingThrottlesLocked(role, group, freeSlotsHint)`）：
   - `freeSlotsHint <= 0`：跳过充值（Prefill 仍照常执行 `dispatcher.updateSnapshot(snapshot)`）。
   - `freeSlotsHint > 0`：递增 `seq = ++capacityChangeSequence`，记录容量序号，并对所有匹配 `(role, group)` 的 `ScopeThrottle`：
     ```java
     throttle.budget = Math.min(wakeCap, throttle.budget + freeSlotsHint);
     throttle.openSeq = seq;
     throttle.periodicProbe = false;
     ```
2. **消耗释放**（`pumpThrottledScopesLocked` 替代 `pumpOpenScopeGatesLocked`）：
   - 扫描 `scopeThrottles`：若 `!hasBlockedWaitersLocked(scope)` 直接剪枝移除；收集所有 `throttle.budget > 0` 的活跃 scope，在优先级模式下按 `globalTop = max(dispTop, ordTop)` 降序排序。
   - 对每个活跃 scope：
     - 优先级模式下先过 `scopeBarrierLocked(scope, preemptionWork, nowMs)` 校验（低于 barrier 则跳过）；
     - 循环 `while (throttle.budget > 0 && tasks.size() < slots)`：
       - 若 `RouteDispatcher` 有阻塞项、未达并发上限且优先级不低于主队列：尝试 `dispatcher.pollOneBlockedReady(...)`；取到即加入 `tasks` 并 `throttle.budget--`；
       - 否则若主队列有合格 parked 项、`planExecuting < decisionBatchSize` **且满足 3.3 背压条件**：尝试 `orderedQueue.pollHighestParked(...)`；取到即加入 `tasks`、`planExecuting++` 并 `throttle.budget--`；
       - 两边都取不到则 `break`（若 `throttle.periodicProbe` 且无未探测项，归零 `throttle.budget = 0; throttle.periodicProbe = false;`）。
     - **放出请求时不附带任何 `probeScope`**，`SchedulingTask` 无需关心归还令牌。
3. **选路反馈修正**：
   - **`BLOCKED(scope)`**：在 `throttleOnBlockedLocked(scope, attemptSeq)` 中，若 `attemptSeq >= latestCapacitySeqForLocked(scope)` 且 `attemptSeq >= throttle.openSeq`，执行 **`throttle.budget = 0; throttle.periodicProbe = false;`**（急刹防惊群）；否则说明阻塞发生在更新的容量事件之前，保留 `throttle.budget = Math.max(throttle.budget, 1)` 防漏唤醒。
   - **`SUCCESS`**：若请求对应的相关 scope（如请求使用的 `DECODE` / `VIT` / `PREFILL` 角色及其 group）仍有等待者且当前 `throttle.budget == 0`，续充一小批 `throttle.budget = Math.min(wakeCap, 4)`、`throttle.periodicProbe = false`，防止大批量空位被 `wakeCap` 截断后断流。
   - **高优离场释放屏障**（`releaseBarrierIfNeededLocked`）：若高优请求离场解除低优屏障，对被解除的 scope 若 `throttle.budget == 0`，补 `throttle.budget = 1`、`throttle.openSeq = ++capacityChangeSequence`、`throttle.periodicProbe = false`。
4. **周期巡检兜底**（`runPeriodicCheckLocked`）：
   - 清理 `!hasBlockedWaitersLocked(scope)` 的空 throttle；
   - 对 `throttle.budget == 0`、有等待者且未被 `scopeBarrierLocked` 挡住的 scope：按原逻辑推进 `activeProbeRound` / `periodicProbePriority`，置 `throttle.budget = 1; throttle.openSeq = periodicSeq; throttle.periodicProbe = true;`。

### 3.3 `RouteDispatcher` 一行轻量背压（替代 `probeScope` 跨队列托管）

- 在 `RouteDispatcher` 新增 O(1) 只读查询：
  ```java
  public int unblockedQueuedCount() {
      return queuedEntriesByRequest.size() - blockedIndex.totalBlocked;
  }
  ```
  以及（用于优先级模式下允许高优绕过背压）：
  ```java
  public int highestUnblockedPriority()
  ```
- 在 `QueuedRequestScheduler` 准备把 `router.usesDispatcher(request) == true` 的主队列请求送往 Stage-1（包括 `chooseTasks` 普通扫描和 `pumpThrottledScopesLocked` 唤醒主队列 parked 请求）时：
  - 若 `dispatcher.unblockedQueuedCount() < prefillBufferCap` → 正常放行；
  - 否则仅允许 `priorityOrdering && candidatePriority > dispatcher.highestUnblockedPriority()` 的更高优先级请求绕过，普通/同优先级请求暂留主队列，待 `RouteDispatcher` 消化后再投放。
  - 对 `!router.usesDispatcher(request)` 的直连请求不受此背压限制。

---

## 4. 逐文件改动清单

### 4.1 `flexlb-balance/src/main/java/org/flexlb/balance/queue/RouteDispatcher.java`

- **删除字段**：`probeHoldersByScope`（L70）
- **删除公开方法**：
  - `clearProbeScope(RequestContext)`（L191）
  - `releaseQueuedProbeHoldersBelowPriority(WaitScope, int, ToIntFunction<String>)`（L201）
- **删除私有方法**：`untrackProbeHolder(Entry, boolean)`（L724）
- **简化方法签名与内部逻辑**：
  - `admitAssignment(...)`、`enqueue(...)`、`attachEntry(...)`、`DispatchCandidate.attached(...)` 移除 `WaitScope probeScope` 参数
  - `pollOneBlockedReady(...)` 移除 `entry.candidate.probeScope = scope`（L399）
  - `drain()` 移除 `probeHoldersByScope.clear()`
- **简化嵌套类型**：
  - `DispatchCandidate` 移除可变字段 `probeScope` 及 `probeScope()` getter，恢复纯不可变
  - `RemovedEntry` 精简为 `public record RemovedEntry(RequestContext request, WaitScope blockedScope) {}`（保留 `blockedScope` 供高优离场唤醒同组等待者）
  - `Admission` 精简为 `public record Admission(Status status, DispatchCandidate immediateDispatch)`（移除 `queuedUnscheduled` 与 `QUEUED_UNSCHEDULED`）
- **新增方法**：
  - `public int unblockedQueuedCount()`
  - `public int highestUnblockedPriority()`

### 4.2 `flexlb-balance/src/main/java/org/flexlb/balance/schedule/QueuedRequestScheduler.java`

- **替换核心状态**：
  - `scopeGates` → `scopeThrottles`（`Map<WaitScope, ScopeThrottle>`）
  - 新增构造期推导字段 `wakeCap`、`prefillBufferCap`
- **删除整套 `probeScope` 与 `inFlight` 逻辑**：
  - 删方法：`releaseProbeScopeLocked`、`releaseDeferredProbeHoldersLocked`、`openGateForBarrierReleaseLocked`（合并进统一充值助手）
  - 删字段/参数：`SchedulingTask.probeScope`、`runTask` 中 `activeProbeScope`、`PrefillAdmissionOutcome.handedOffProbeScope`
  - 删调用点：`handleRemovedDispatchEntriesLocked`、`removeQueuedRequestLocked`、`handleBlocked`、`applySelectionResultLocked` 中全部 6–7 处 `removed.probeScope()` / `releaseProbeScopeLocked` 分支
- **更新核心流程**：
  - `onEndpointCapacityChanged`：锁外算 `freeSlotsHint`（按 3.1 只看槽），锁内按 `freeSlotsHint` 充值 `scopeThrottles`
  - `pumpOpenScopeGatesLocked` → `pumpThrottledScopesLocked`：按 3.2 规则消耗 `budget` 释放，接入 3.3 轻量背压
  - `chooseTasks`：对主队列普通扫描候选接入 3.3 轻量背压；`pollReady` 构造 `SchedulingTask` 不再读取 `candidate.probeScope()`
  - `fastParkClosedDecodeGroupLocked`：保留原语义（`throttle != null && throttle.budget == 0` 或存在 decode 阻塞屏障时，优先级 `<= decodeBarrierLocked` 直接 fast-park，更高优绕过以触发抢占）
  - `admitAssignment`：去掉 `probeScope` 参数及 `queuedUnscheduled` / `unscheduledBypassed` / `clearProbeScope` 分支
  - `applySelectionResultLocked` / `resumeSelection` / `handleBlocked`：按 3.2 规则执行 `BLOCKED` 急刹与 `SUCCESS` 续充
- **收拢重复辅助逻辑**：
  - 将 `scopeBarrierLocked` 与 `decodeBarrierLocked` 中重复的 `preemptionWork` 组内最高优先级扫描抽为单一私有助手 `highestPreemptionPriorityLocked(...)`。

---

## 5. 给 Review Agent 的重点核查清单（Feasibility Review Checklist）

请评审方重点围绕以下 6 个潜在风险点做源码级推演并给出明确结论：

1. **有槽无 KV 场景的空转风险**：
   - Decode 仅因 KV 满而阻塞（空槽仍剩 30 个），若有频繁的无关状态上报触发 `onEndpointCapacityChanged`，是否会在每次上报时都放出 `wakeCap`（如 8）个请求撞墙？
   - _请核查_：`CapacityNotifier.notifyChanged(decode)` 是在什么条件下触发的（只在真实释放/扩容时触发，还是每次心跳都触发）？若心跳也会触发，是否需要在 `DecodeEndpoint` 确认“仅在容量指标变好时通知”，或在 `freeSlotsHint` 上对 `freeHardKv == 0 || freeExpectedKv == 0` 做一个简单的 0/非0 门控？
2. **`SUCCESS` 续充的 scope 归属判定**：
   - 删掉 `probeScope` 后，请求选路 `SUCCESS` 回来时如何确定要给哪些 `ScopeThrottle` 续充？
   - _建议核查_：直接检查请求实际经过的角色/组（`PREFILL` + `DECODE`（若 `router.requiresDecode`）+ `VIT`（若有）对应的 `exact` 和 `unpinned(group=null)` scope），若存在活跃等待者且 `budget == 0` 则续充——这样会不会在 `DECODE` 满但 `PREFILL` 刚成功时误充？需要确认 `SUCCESS` 是指**整条路由选路提交成功**（即 Prefill + Decode + VIT 全部成功），因此此时这些角色确实都刚成功放进了一个请求，续充逻辑是否自洽？
3. **`SMOOTH` 背压与现有测试契约**：
   - `TwoLevelQueueBadCaseTest.java#L580-L620` 原测试断言 `dispatcherSize() == 1`（原为单飞 `probeScope` 副产品），在 `prefillBufferCap = Math.max(1, decisionBatchSize)` 下，如果 `decisionBatchSize > 1`（如默认 4 或 8），`s2` 和 `s3` 都可能进入 `RouteDispatcher` 排队（虽然 `doneCount` 仍严格等于 `1`，不会突破 SMOOTH floor）。
   - _请评审确认_：允许 `RouteDispatcher` 在 `SMOOTH` 期间最多预排 `prefillBufferCap` 个请求（而不是硬卡死 1 个），在业务上是否可接受、是否会影响 `PlannedLoad` 对 Prefill 选路均衡的影响？
4. **高优绕过背压的边界**：
   - 当 `RouteDispatcher` 达到 `prefillBufferCap` 时，若允许高优请求绕过背压进入 Stage-1，高优请求在 `admitAssignment` 中若无法 `IMMEDIATE` 而入队，可能导致 `unblockedQueuedCount` 短暂高于 `prefillBufferCap`（有界，不超过同时在途高优数）。请核查是否存在高优持续到达导致无界膨胀的极端场景。
5. **高优 `fastParkClosedDecodeGroupLocked` 与 Decode 抢占交互**：
   - 当 `ScopeThrottle(DECODE, group)` 刚被充值 `budget > 0`（尚未全部消耗完）时，新到达的低优先级请求是否仍应被 `decodeBarrierLocked` 拦住 fast-park，避免抢在同组更高优先级等待者之前跑 Stage-1？请对照 `UnifiedRedesignRegressionTest#L336-L342` 核查判断条件（应看“存在更高/同优先级阻塞者”而不仅仅看 `budget == 0`）。
6. **`latest*CapacitySeq` 竞态防线**：
   - 3 张容量序号表（`latestGroupCapacitySeq`、`latestAnyGroupCapacitySeq`、`latestRoleCapacitySeq`）能否精简，还是必须保留用于防止“某 scope 的 throttle 尚未创建时，并发容量事件与正在执行的 `BLOCKED` 尝试交错导致误关闸”？请核对 `attemptSeq` 竞态路径。

---

## 6. 测试影响与验证策略

### 6.1 需同步更新旧契约断言的 4 个测试文件

1. `flexlb-balance/src/test/java/org/flexlb/balance/queue/RouteDispatcherTest.java`
   - 适配 `admitAssignment` 去掉 `probeScope` 参数；
   - 移除 L532、L726、L733 对 `candidate.probeScope()` 的断言；
   - 补充 `unblockedQueuedCount()` 与 `highestUnblockedPriority()` 单测。
2. `flexlb-balance/src/test/java/org/flexlb/balance/schedule/UnifiedRedesignRegressionTest.java`
   - L262：原 `periodic ScopeGate probes must stay strictly single-flight (inFlight <= 1)` 更新为验证周期探测仅放出 `budget = 1` 且常规释放受 `wakeCap` 限制；
   - L755–L960：保留完整 AB-BA 防死锁回归场景与最终成功断言，验证新方案天然无死锁。
3. `flexlb-balance/src/test/java/org/flexlb/balance/schedule/TwoLevelQueueBadCaseTest.java`
   - L450、L614–L619：原断言硬锁死单飞 `dispatcherSize == 1`，按新背压契约调整为验证 `doneCount == 1`（SMOOTH floor 不被击穿）且 `dispatcherSize <= prefillBufferCap`。
4. `flexlb-balance/src/test/java/org/flexlb/balance/schedule/RequestSchedulerTest.java`
   - L423：核对释放槽位数；单槽释放时 `budget == 1` 仍只放 1 个，若多槽释放则按 `<= wakeCap` 更新。

### 6.2 必须新增的 3 个新契约单测

1. **多槽并发派发提速测试**：Decode 一次释放 8 槽且有 20 个等待请求，验证单拍并发派发数 `> 1` 且 `<= wakeCap`。
2. **有槽无 KV 的有界急刹测试**：Decode 剩 20 槽但 KV 余量为 0，大批量请求等待，触发一次容量事件后验证撞墙尝试数 `<= wakeCap` 且随后 `budget == 0` 停发。
3. **高优绕过背压测试**：`RouteDispatcher` 已达 `prefillBufferCap`（全为低优 p10），新来高优 p90 仍可进入 Stage-1 且不被低优背压饿死。

### 6.3 必须零修改全绿通过的核心回归集

`QueuedRequestSchedulerTest`、`Block5SchedulerReviewRedTest`、`PeerReviewConcurrencyRedTest`、`QueueAndDispatcherReviewRedTest`、`TwoLevelQueueReviewRedTest`、`TwoLevelQueueSchedulingTest`、`DirectAdmissionContractTest` 及 `flexlb-balance` 全模块单测。

---

## 7. 执行步骤与验收命令

1. **Step 1**：改造 `RouteDispatcher.java` 并更新 `RouteDispatcherTest.java`，先跑通 `RouteDispatcherTest`。
2. **Step 2**：改造 `QueuedRequestScheduler.java`（`freeSlotsHint`、`ScopeThrottle`、轻量背压、删除全部 `probeScope`/`inFlight` 逻辑与重复扫描收拢）。
3. **Step 3**：按 6.1 更新 4 个测试文件中的旧单飞断言，按 6.2 补齐 3 个新契约单测。
4. **Step 4**：在 `rtp_llm/flexlb` 目录运行成员排序与全仓格式检查：
   ```bash
   python3 tools/order_java_members.py --apply \
     flexlb-balance/src/main/java/org/flexlb/balance/queue/RouteDispatcher.java \
     flexlb-balance/src/main/java/org/flexlb/balance/schedule/QueuedRequestScheduler.java
   python3 tools/order_java_members.py --check
   ./mvnw spotless:apply -Pspotless-check
   ./mvnw spotless:check -Pspotless-check
   ```
5. **Step 5**：全量回归验收：
   ```bash
   ./mvnw test -pl flexlb-balance -am -DfailIfNoTests=false
   ```
   **验收门槛**：`flexlb-balance` 全部测试（含性能回归）0 失败 0 错误；全仓 Spotless 8/8 模块 PASS；成员排序 0 文件待排；`RouteDispatcher` + `QueuedRequestScheduler` 合计预计净减 **550–700 行**。

---

## 8. Phase 2 演进（方案 A：单一等待索引，已落地）

Phase 1 评审通过后，进一步实施了用户批准的 **Phase 2（方案 A：单一等待索引）**，彻底消除 `OrderedRequestQueue.parkedByScope` 与 `RouteDispatcher.BlockedIndex` 两套等待索引并存带来的维护成本与长期 `PlannedLoad` 偏移：

1. **单一等待事实源**：全部容量阻塞等待（包含 Stage-2 `BLOCKED(DECODE/VIT)`）统一退回 `OrderedRequestQueue`（保留原 `placementSequence` 与入队序），立即释放旧 `PrefillEndpoint.PlannedLoad`，并按 `WaitScope` 停泊于 `OrderedRequestQueue`；待容量释放唤醒后重新经 `choosePrefill` 按当时最优 Prefill 负载与最新 KV Cache 亲和选机。
2. **`RouteDispatcher` 彻底纯化**：删除 `BlockedIndex`、`requeueBlocked`、`pollOneBlockedReady`、`hasBlocked`、`highestBlockedPriority`、`hasUnprobedBlocked`、`blockedScopes`、`Entry.blockedScope`、`Entry.dispatchable()`、`WorkerQueue.unblockedCount` 及 `AssignmentExpiryTracker.isExpired`；`RemovedEntry` 精简为 `RemovedEntry(RequestContext request, String group)`；缓冲查询收口为 `queuedCount(String group)` 与 O(W) `highestPriority(String group)`；`pollReady` 去掉多余跨组 `minPriority` 参数。
3. **`PrefillDispatchPolicy` 同步精简**：删除 `Candidate.dispatchable()`、`firstDispatchable(...)` 与公开 `nextDispatchCheckNanos(...)`（`Smooth` 在 `evaluateQueueState` 内部直接计算 `TIMED` 唤醒时刻）。
4. **`QueuedRequestScheduler` 同步精简**：删除 `requeueOrRestoreLocked`、`hasBlockedWaitersLocked`、`exactScopeTopPriorityLocked`、`hasUnprobedInScopeLocked`、`highestBlockedInRoleGroupLocked` 及全部 `originAssignment` 透传；`pumpThrottledScopesLocked` 仅从 `OrderedRequestQueue` 泵送；`resumeSelection` 在 `acquired == null` 时经 `restoreUnparkedLocked` 归还主队列；`applySelectionResultLocked` 统一处理瞬时单 Prefill 竞争（`restoreUnparkedLocked`）与其他容量阻塞（释放 `PlannedLoad` + 停泊主队列 + `ScopeThrottle` 急刹）。
