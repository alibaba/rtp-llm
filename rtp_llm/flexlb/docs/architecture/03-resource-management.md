# Resource Management

## 请求记录和容量

WorkerStatus 保存远端实例的身份、代际和状态；Endpoint 保存这一代实例的本地请求记录和容量。`WorkerStatusProvider` 位于 `worker.endpoint`（由 `EndpointRegistry` 实现），`WorkerHost` 位于 `worker.rpc`，保持 `status → endpoint` 与 `status → rpc` 单向依赖。
EndpointRegistry 按角色和地址管理实例。RoleSelection 保存单个角色的选择和精确登记，
RequestRoute 组合本次选择的全部角色。旧代际回调不能修改同地址新实例的请求。

请求清理由 Scheduler 集中决定：Context 只保存提交、结束、远端释放确认和清理进度；
RoleSelection 仅通过 `rollback()` 转发到 `SelectionRollback.rollbackSelection` 供选址失败与抢占回滚使用。尚未交接的选择失败由选址流程回滚，交接后的请求由
Scheduler 统一清理。已提交的 Prefill/Decode 等待远端释放确认；长期无活动进入取消流程，
不提前释放容量。应用层定时触发 Endpoint TTL 清理，使用 RequestRepository 判断请求身份是否仍保留。
Endpoint 仅淘汰已过期且身份不再保留的记录。
DecodeEndpoint 在同一次持锁操作中核对精确登记身份、确认执行状态并修改账本：
严格回滚拒绝已确认执行的登记；仅清理未确认登记时，返回仍需等待或已清理（含登记已不存在）。
容量变化通知在锁外执行，部分角色清理失败不抹去其他角色的已完成进度。

Registry 按角色缓存不可变、按地址排序的 Endpoint 列表。节点发布和撤出统一更新对应角色的列表，
选址读取现成列表，不在每个请求上复制或排序。Prefill 策略直接使用 PrefillEndpoint，
不再包装额外的路由目录项；旧列表只用于候选遍历，登记时仍校验当前节点和代际。
Endpoint 查询统一为 `endpoints(role, group)` 和 `getEndpoint(role, address)`：前者按角色返回类型化列表，
group 为 null 时包含全部分组；后者只查当前地址映射。角色策略负责读取容量快照，并在登记前检查接纳状态及代际。
监控直接遍历同一列表，不再构造统计专用的节点 Map。

PrefillEndpoint.SelectionSnapshot 包含 generationId、resourceVersion、computeTokens、outstandingRequests 和 maxInflightRequests。
快照按现有资源版本和代际复用，资源未变时不重复创建。策略读取快照比较工作量，
tryRegisterSelection 在 Endpoint 状态锁内检查代际、当前工作量和剩余容量，
登记后立即计入工作量。冲突时重新选择，容量不足时尝试其他候选；没有候选则等待容量变化。

Decode 拒绝原因在 Endpoint 锁内直接按请求优先级统计，不为解释拒绝复制完整请求账本。
请求拒绝诊断记录候选数量和首个拒绝示例，错误分类仍检查全部候选，不逐节点构造诊断列表。
抢占需要逐个检查请求及资源登记时，才读取完整 ResourceSnapshot。

选择过程中取得的各角色资源由同一次尝试负责。完整路由提交前仍需检查取消和节点可用性；
失败时回滚全部已取得资源。完整路由与返回状态一起提交，不保留等待派发的路由。
回滚失败的记录留给异步清理，避免资源失去清理入口。

P/D/E 共用 WorkerEndpoint 的 RegistrationStatus、Registration<T> 和 RequestRegistration 契约，
各角色保留自己的具体登记与 SelectionSnapshot。P/E 共用本地 REGISTERED/COMMITTED 阶段；
Decode 的 UNCONFIRMED/CONFIRMED 表示 Worker 是否已确认执行，与本地提交阶段不同。
RoleSelection 通过 SelectionRollback 调用统一的 rollbackSelection，各 Endpoint 自行核对身份和阶段，
旧登记或重复回滚不能影响同 ID 的新记录。正常完成或远端清理后的释放使用 releaseRequest，各角色均接收精确登记对象；重复释放不能影响同 ID 的新登记。

## 状态更新和关闭

每个 Endpoint 使用一把 ReentrantLock 保护本地请求和容量。
WorkerEndpoint 统一检查代际、加锁和发布状态；角色实现 updateStatusLocked。
请求事件、容量通知和网络操作在锁外执行。

Registry 对所有已登记 Endpoint 调用统一的 `evictExpiredRequests`，不按角色分派或转换类型。
Prefill、Decode 和 Encoder 各自负责其本地记录的 TTL 与精确身份复核，统一返回实际删除的记录数；Decode 删除已确认记录不扣除 Worker 上报占用。没有请求登记的 VIT 默认不做清理。
EncoderStrategy 直接读取 router.roles.encoder.maxRequests，筛选候选和 Endpoint 登记使用同一上限。
DIRECT 和 QUEUE 都遵守此上限；Scheduler 只根据容量不足结果决定拒绝或等待，不持有 Encoder 容量参数。
只有调度器已不再保留的记录才可清理：先在锁内捕获候选，锁外查询保留状态，再持锁复核后移除。
Encoder 在接纳和每次 ACTIVE 上报时更新记录时间；清理查询期间发生替换或新上报时，旧候选不能删除新记录。

WorkerEndpoint.acceptsNewRequests() 同时检查节点健康和本地接纳状态。
stopAcceptingRequests() 停止新增登记；closeAsync() 清理这一代记录并返回共享的完成结果。
Registry 等待精确代际关闭后清理注册与缓存。已有请求的状态反馈、回滚和释放仍可执行。
单节点下线统一调用 Registry.closeWorker，Registry 自动启动清理并返回只读完成结果，
调用方不再携带清理对象或另行启动后续操作。WorkerStatus 锁内停止接纳并撤出路由，
异步任务等待原状态事务解锁后，依次等待 Endpoint 关闭、清理缓存并删除精确状态。
等待节点接纳锁和执行清理时不持有 Registry 全局锁，其他节点仍可发现、发布和接纳请求。
定期扫描先关闭不可用节点的接纳，再启动清理；状态锁或接纳锁忙碌的节点留待后续扫描，
不阻塞同一轮对其他节点的处理。
整体关闭通过发布读写锁等待已接纳的发布/撤出事务退出，再停止所有节点接纳并等待关闭 Future。
下线任务的 Future 是其完成依据，不再维护发布计数、清理计数及手工加减协议。
失败任务保留在目录中，清理失败通过任务 Future 及整体关闭报告。
Decode 关闭先清除本地请求记录，再逐个通知请求和容量变化。普通通知异常记录日志并继续，
不阻止 Registry 收尾；本地资源清理失败仍通过关闭 Future 报告，Registry 不将其视为清理完成。

## Prefill

PrefillEndpoint.RequestRegistration 保存 requestId、computeTokens、事件接收入口和 REGISTERED/COMMITTED 状态；另保留请求顺序号，用于 Endpoint 关闭后的重试通知排序。
登记时预留 compute tokens，confirmSelection 同时关联该登记的事件接收入口并提交；完成、回滚或清理时移除精确记录并扣减工作量，未提交 `rollbackSelection` 移除预留后同样在锁外触发容量通知。
`addPlannedLoad` 要求非空 `requestId` 并在 `!acceptsNewRequests()` 时返回 `PlannedLoad.NONE`；返回的 `PrefillEndpoint.PlannedLoad` 为单向凭据（仅携带 `endpointGenerationId` 身份约束，不反向持有 Endpoint 引用），由调用方通过 `prefill.releasePlannedLoad(token)` 校验代际后幂等释放或在 `tryRegisterLocked` 内自动软转硬，节点关闭（`removeRequestsOnClose`）时统一清空全部 `plannedLoads`。
本地请求按登记值计数，不根据经过时间衰减，也不学习执行耗时。running batch 经过时间出现非连续回退时仅失效 `selectionSnapshotCache`，不发送多余容量通知。

上报的未知运行请求按 inputLength 减有效 prefixLength 统计 compute tokens。
缺少输入长度或任务明细时以 Long.MAX_VALUE 表示未知工作量，不伪造 token 容量。
请求数取本地登记与未被本地记录覆盖的 Engine 请求数之和；相同身份不会重复计数。
已提交记录只有本轮 Engine 观察匹配时才抵消未观察登记的水位占用，旧观察不能永久提供准入额度。
可用容量增加后通知全局等待队列；Endpoint 内不保存等待派发队列或批次记录。

## Decode

DecodeEndpoint 保存本地请求记录，并按完整 worker 上报统计引擎真实占用（`committed + unconfirmed`，不维护软规划负载），是 Decode 多维准入上限（`AdmissionCapacity(maxEngineRequests, maxKvUsagePercent, maxRunningStreamSize)`，任一维度设为 `-1` 即归一化为 `0` 关闭该维检查；通过 `admissionCapacity()` 与缓存的 `SelectionSnapshot.admissionCapacity()` 暴露，不再在 `SchedulerConfiguration` 重复声明 Bean 或经由 `DecodeStrategy`/`DefaultRequestPreemption` 透传）及真实容量判断的唯一事实源（提供 `resourceSnapshot()`、`selectionSnapshot()` 与原子硬登记 `tryRegisterSelection`）。
`CapacityUsage` 同时记录总占用请求数（`occupiedRequests`）与运行中/本地未确认预留请求数（`occupiedRunningRequests`）；当 `maxRunningStreamSize > 0` 发生缺口时，`DecodePreemptionPlanner` 仅选取 `runningRequests() > 0`（`RUNNING`/`LOCAL_RESERVED`）的请求，跳过 `ACCEPTED_NOT_RUNNING`。
Decode 各路径口径完全统一：选址评分（`DecodeStrategy.chooseBest`）、只读分组检查（`DecodeStrategy.checkAvailableGroups`）、抢占规划（`DefaultRequestPreemption` 读取 `resourceSnapshot()`）、抢占等待接管（`tryAcquire`）与硬登记（`tryRegisterSelection`）均直接评估真实 `CapacityUsage`，无软负载双口径冲突。
`DecodeEndpoint` 在心跳更新时分离状态变更与容量放宽：任意观测字段变化即递增 `admissionVersion` 保持 `selectionSnapshot()` 新鲜（快照不再冗余携带 `workerStatus`），仅在本地记录释放或已启用维度出现真实容量放宽（已启用 `maxEngineRequests` 请求数下降、已启用 `maxRunningStreamSize` 运行数下降、或已启用 `maxKvUsagePercent` 时可用/总 KV 增加）时才通知 `capacityNotifier`，KV 持续收紧或已禁用维度波动均不触发误唤醒。`EncoderEndpoint` 同样仅在本地记录变更或上报请求数下降时通知容量变化，忽略请求数增加及纯 `uncachedTokens` 波动。未提交 `rollbackSelection` 移除有效预留后在锁外通知容量变化；`tryAcquire` 在将新预留交付给已失效等待时立即回滚并只通知一次容量变化。
tryRegisterSelection 在同一次持锁期间核对选址快照、请求名额和 KV 容量，成功即预留；
后续路由提交不再领取临时派发许可。调用方持有原始 DecodeEndpoint.RequestRegistration 对象，
释放时比较对象身份，旧回调不能释放同 ID 的新记录，不再维护预留编号。

本地请求只维护一个 confirmed 标志。未确认时，同时预留请求名额和 KV；
首次出现在 worker 活跃请求上报中即确认分配，两项本地预留同时移除，由 worker 容量上报负责。
运行阶段直接取自 worker，不在本地重复维护。未知引擎请求计入容量，不创建本地记录。
选址与接纳共用一份 CapacityUsage；监控直接统计计数，不复制请求表。
只有抢占和容量不足归因读取请求明细，优先级归因直接遍历明细，不另建优先级数组快照。
确认未发送或远端已清理后，调用统一的 releaseRequest；仅发出取消不能释放。
未确认请求释放时扣除本地请求名额及 KV 预留，并在锁外通知调度。
已确认请求清理时只删除本地关联，请求数和 KV 容量均等待 worker 上报更新，不另存已释放 ID 或提前修正上报。
引擎实际可用 KV 以 worker 上报为准，不把 inputLength 当作取消释放的物理 KV。

Endpoint 的 ResourceWait 保存等待优先级、截止时间及撤销标志，不查询请求内部状态。
等待记录只保存端点身份标识和创建时的拓扑，不反向持有 Endpoint；有效性由 Endpoint 检查。`DecodeEndpoint` 同步维护不可变 `activeResourceWaits` 易失快照并暴露无锁 `allowsPriority(priority, nowMs)`，供 `DecodeStrategy`（`selectAndRegister` / `checkAvailableGroups` / `hasOtherAvailableGroup`）及 `QueuedRequestScheduler.handleBlocked` 无锁跳过被高优抢占保护的 Decode；取消或结束移除等待时在锁外触发容量通知唤醒被优先级保护挡住的低优等待者。
Endpoint 在锁外交付等待结果；结果已结束而无法交付的新登记，由该 Endpoint 立即回滚。
请求放弃等待、取消或结束时，RequestContext 立即撤销保护；抢占组件随后移除登记并处理等待结果。
撤销不在 Context 锁内完成 Future，已取得但未被接收的登记仍由抢占结果处理路径回滚。
保护有效时，低优先级请求不能使用该 Endpoint 的容量，更高优先级请求仍可竞争。

请求 Context 中的结清标志保存准确 route 的清理观察，供结束和归档使用；它不参与 Endpoint 容量记账。
远端允许释放的证据与本地记录已经移除是不同事实。Endpoint 中查不到 requestId，不能单独证明某次旧尝试已经结清。
结束流程先处理停止、deadline 和已就绪的完成通知，再释放资源。
成功路径不再回到清理循环顶部推进通知，也不推迟已经具备条件的本地完成。
单次清理推进按当前远端证据释放可释放的本地登记；若尚未具备归档条件或释放出现瞬态异常，则记录错误、刷新 deadline 并等待后续事件或关闭流程再次推进。准确资源身份保证重复释放不重复改变容量或发布通知。

## Encoder 与监控

EncoderEndpoint 在选址时通过 tryRegisterSelection 记录精确 RequestRegistration，立即计入并发和未命中工作量。
confirmSelection 将事件接收入口关联到同一登记，不再次扣减容量；是否已关联反馈决定 REGISTERED/COMMITTED 阶段。
提交和下线使用同一把状态锁，完成、取消或下线后清除对应记录。
登记接收请求侧计算好的未命中 token 数，不从请求 Context 读取输入长度与缓存命中参数。

调度读取不可变快照。监控只在 Endpoint 空闲时捕获一致快照，忙时跳过采样，
通过 tryLock 避免等待。预测、指标格式化和通知在请求记录变更之外执行。
