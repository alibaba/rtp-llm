# NaviSched 监控配置约定

指标按 NaviSched 大盘已有的变量和数据源接入。修改面板时同时修改生成配置，并在保存后的大盘上查询验证。

## 变量和筛选

- 全页只保留一个 Host 选择器，名称为 host。业务指标的 host_ip、container_ip，以及 ASI 容器资源的 ip 使用同一个选择值。应用、角色、Deployment、bucket 等维度使用既有变量，不新增缓存专用变量或独立 IP 选择器。
- Host 的 All 内部值为正则 .*，界面选择 All 即表示通配 *。使用 Grafana 的 ${host:regex} 格式替换，单值和多值均自动转义。数据请求采用 regexp 类型 filter，表达式为 ^${host:regex}$。是否按 Host 分曲线取决于面板语义：总体视图聚合所选 Host，明确标注“单机”的明细和活跃主机表才按 Host 展开。
- 业务 host_ip 与 container_ip 在缓存中都取容器地址，物理机地址另报 physical_host_ip。跨数据源映射前，必须验证应用 host_ip 与 ASI ip 的真实对应关系，不能把物理机地址当作容器地址。
- 其他选择器的单值、多值和通配通过数据源支持的 filters 替换。可变的通配条件不得使用 literal_or 类型。对于沿用 All=None 的变量，先保留一个分组 wildcard，再放具体选择条件，避免空条件移除后丢失图例维度。
- 同一个 tag 的重复 filters 在 KMon 中以后项覆盖前项，不表示逻辑求交。不得用它组合两个独立 IP 选择器。
- suggest_tagv 变量查询限定应用及适用的角色或 Deployment。共享 master_deployment/client_deployment 使用 role.alive 的 App 有界、无 role 候选查询，覆盖原 master/client 及 cache_server/cache_client；具体面板仍保留自己的 role 筛选。该插件不能解析嵌套 regexp 括号，变量候选查询使用简单标签范围，面板请求负责 Host 的精确筛选。
- 每个变量须测试 All、单选、多选和无匹配值。每次查看返回的 app、host、角色和其他相关标签，不能仅凭请求成功或序列非空判断联动正确。

## 分组和图例

- 容器资源与网络指标归入同一容器资源分组；“容器资源与健康”汇总组默认聚合所选 Host，保留各 target 原有 sum/avg/max 和时间下采样。缓存总体图例显示真实应用及适用的 status/reason 等分组，不引用已聚合的 Host；单机详情中的 Host 只写一次。
- KMon 旧前端不能将 regexp tags 正确映射回 target，因此使用正式 regexp filters。它对 filters 按 metric 映射，同一个 metric 的平均值、峰值或分位数须拆成独立图，避免多条查询被错标为首个 target。
- 图例不能包含未解析的模板、缺失标签或完全相同的多条序列名称。API 响应的标签、映射后的 target 和最终图例都要验收。

## 指标口径

- 客户端读取成功大小是每次对外读取成功的字节样本，同一个 key 再读会再记一次。append 内部定位读取不计作成功用户读取。
- 读取吞吐包括恢复探测和加载产生的数据传输。LIST 元数据、payload GET、副本重试和业务恢复成功分别展示。
- 客户端本地 key 和字节计数只覆盖该实例观察并确认的写入，不含副本；其他客户端删除或远端淘汰不会反向更新本地计数。服务端 used/remaining/utilization 是 autil LRU charge 口径，包含共享 payload、多副本、目录/删除标记等元数据估计开销及 quota reservation，不是 RSS 或纯 Tensor 大小，两端不能直接对账。`reclaimed_bytes_per_second` 仅统计释放 Entry.bytes.size()，不含全部 charge；quota 的 bytes 为空，回收字节为 0。不能用回收字节与 used 变化闭合库存，也不虚构独立 quota gauge。详见 [缓存存储记账](../cache/docs/storage_accounting.md)。
- 清理请求、清理失败、服务端实际回收和淘汰分别统计。失败日志记录阶段和请求身份，指标标签不加入 key 或 lineage 等高基数字段。
- QPS 和吞吐在空闲时报告零。延迟、大小等样本指标没有操作时不伪造零。标题区分端到端耗时、RPC 批次耗时和服务端处理耗时，统一单位。
- 原有延迟 GAUGE 是 SDK 采样均值；不能对这些均值再次求 P95/P99 并称为请求尾延迟。真实请求分布使用官方 SUMMARY：客户端 `navi_sched.cache.client_operation_latency_distribution_ms.p95/.p99`，服务端 `navi_sched.cache.operation_latency_distribution_ms.p95/.p99`，保留原有标签和毫秒单位。
- 尾延迟面板标题为“实例 P95/P99 最大值”，查询聚合和时间下采样均使用 max，图例显示所选 Host 范围内的最大值，不平均分位数，也不称为全局 P95/P99。每个点是实例 SDK 采样窗口内的分位数在所选 Host 和绘图时间桶上的最大值；按应用、Deployment 和角色维度分组。Host 仍使用全页唯一选择器，但这些图对所选 Host 取 max，不逐 Host 展开；容器资源汇总图同样聚合所选 Host；原有明确标注单机的明细图继续按 Host 展开。
- SUMMARY 的 PUT/GET 尾延迟仅展示成功请求；DELETE 沿用 Key 回收请求口径，不限定返回状态。服务端 DELETE 表示一次 Key 回收请求执行耗时，可能删除多个 Chunk，不表示每个 Chunk 的回收耗时或后台 TTL/LRU 淘汰耗时。
- 客户端尾延迟的边界是 client._report_operation 对 append/append_file、get/get_file、delete/delete_files 单次 SDK 调用的端到端计时，不是整次视频或整 Key 所有文件的耗时，也不是纯网络耗时。一次 SPI put_tensors 可能对应多次 append。服务端统计单次 RPC 请求执行阶段，不包含序列化和网络传输。SUMMARY 少于 100 个样本时使用精确样本分位数，至少 100 个样本时使用 DDSketch，约 1% 相对精度。
- SDK FATAL 指标采样周期为 1 秒；QPS/吞吐严格在 `[start,end)` 内将每个原始点乘 1 秒后积分，不按相邻时间戳间隔推算，不用下采样均值冒充原始累计。宣称全段为 0 须证明正确 App/Host/版本范围、活跃采样覆盖和无序列截断；缺数据不等于零。GAUGE 和 QPS 各自持锁，采样可能穿过一次报告过程；不能把同秒大小均值乘同秒 QPS 强行当成精确总量。Druid count 是存储采样行数，不是 SDK 更新次数。共享服务端窗口没有请求方应用/请求身份标签时，额外流量须保留未归因，不能凭时间窗归给某个客户端。
- 缓存 charge、进程 RSS 与容器内存必须按同 Host、同时间 bucket 对齐比较，并记录采样覆盖及聚合方式。线程栈、在途网络/执行缓冲、allocator 保留页及其他容器进程不属于同一口径；不能仅凭 RSS 上涨断言 allocator 问题或内存泄漏。

## 发布和链接

- 保存前读取当前版本，提交时保留版本检查。保存后重新读取，核对线上配置与生成器输出一致。
- 查询使用每个面板真实 aggregateMethod、aggregateNumber 和 getLinesLimit，不能统一硬编码 top:2000。活跃主机表可使用自己的 2,000 条上限。
- 隔离查询应复制数据源和 templateSrv 模型，初始化完整变量，再使用空 scopedVars 走正常格式化。自定义 All 只在变量处于 All 状态时跳过 regex 转义，不能把 scopedVars.value 人工设成 .* 代替 All。查询完成后不得改变用户当前页面选择。
- 大盘链接使用 Grafana 正式 queryparam 格式。实测 All 输出 var-host=All，多选输出重复的 var-host 参数。旧链接中的 var-host=* 表示字面星号，须删除参数或改为 All，不能把内部正则值手工写进 URL。

## 客户端 RPC 无回复原因

`navi_sched.cache.call_failure_qps` 使用原有 App、客户端 Deployment、容器角色和唯一 Host 变量；不引入第二套变量。按 PUT、元数据查询、GET、Key 回收、RESERVE、容量查询分别展示，固定 status=100，failure_reason/navi_ec 都保留分组及图例，单位 ops。6/7 目录查询/文件删除按 SDK 规则归入 operation1/3。已有 operation_qps 不增加这两个标签。

计数是无回复 RPC 槽位，不是最终读写失败：一个操作可能在重试或另一副本上成功。deadline、stream_closed、unknown 是客户端结束观察，navi_ec 是受控原生错误码，不能当网络根因；没有事件时不填零。新诊断面板发布前必须用实际新 SDK 指标验证 App/Host/Deployment 和 reason/ec 标签，不能以旧 status100 推断新 reason，也不能把没有自然失败当作汇报功能已经通过。

## 缓存查询分组和可选标签

缓存总体曲线保留真实 App，默认聚合所选 Host：QPS、字节和数量使用 sum；普通耗时和单次大小保留 global_avg；实例 P95/P99 使用 max。容量使用 sum；利用率为所选节点利用率的算术平均，节点预算不等时不等于总 used/总 budget。Host selector 始终保留精确过滤，不增加 client_host 或展开变量。活跃主机表、明确单机详情和无关的原 Agent 单机行维持展开。

All=None 的可选选择器会被当前数据源移除。图例不得引用此时未返回的 deployment_name/hippo_role；缓存视图将这些维度 groupBy=false，保留具体值筛选，选择多个 Deployment 时聚合到所选 App；明确单机详情才同时保留 Host。App 使用仅缓存查询必要的固定 wildcard 分组 anchor，后续具体 App 约束仍必须保留并实测单选、多选及不存在的 App，防止 anchor 覆盖选择。不要把所有页面恢复一套固定 filters。

`repair_cache_query_grouping` 可对既有面板执行这一范围明确的修复，不改变量或其他业务面板，不添加尚未验证的新指标；仅已纳入维护范围的“Master - 容器资源与健康”汇总组同步聚合所选 Host，保持其原聚合函数。变更后逐项检查所有非固定 groupBy 维度都有真实图例字段、无占位符/同名曲线，并回读实际生效 query。发布使用当前 version 和所有 targets 的 hash 双重检查，防止覆盖并发修改。v140 的实际 filters 变更已证明只看生成器源码不能证明线上配置仍相同；此处不推断是谁或哪个进程发布。

## 公共可选选择器分组修复

公共工具为 `scripts/monitoring_dashboard.py`，不依赖 cache 或其他应用；`--input saved-dashboard.json --output candidate.json` 只生成候选，不发布。它只处理图例已经引用、groupBy=true 且自定义 All=None 会删除原筛选的维度：插入必要的 `wildcard(*)` 分组 anchor，原具体选择器保持在后方。不要替换原选择器，也不要给图例未引用的维度增加分组。

原 Agent/Master 的 Deployment、预测 bucket_id 和 residual_bucket 是需要区分的曲线维度，All 时仍须返回真实标签，不能把不同 bucket 平均成一条曲线。与之不同，实例分位最大值等明确聚合的视图只命名所选 App，不命名已聚合的 Host/Deployment，公共修复不得改变它们。

验证必须按每个代表 metric 实际出现的 Host/Deployment 选择正例，不能拿 Agent 的 Host 去验证 Master 后把空结果视为成功。对 bucket/residual 验证 All 下独立标签及单/多选在同 Host 下的原始数值子集一致；单选、集合与不存在值都要排除串选。覆盖结构审计中的全部 targets；历史窗口没有指标或仅一个真实 Host/Deployment 时明确记录边界，不冒充两真实实例测试。保留面板原采样、聚合函数、线数上限和图例文本。

### App 的 All 范围与未初始化边界

App 候选源保持 `suggest_tagv(navi_sched.role.alive,hippo_app)(1h-ago)(default)`，包含原调度应用及 cache 客户端/服务端。App 的自定义 All 值使用 null，让 Grafana 原生展开实际 options；All 表示这些 NaviSched 候选，不表示全公司 ASI 应用。索引可包含当前原始查询窗口没有心跳的历史应用，验证应要求真实活跃应用不遗漏、All 展开恰等完整候选，不能强令索引集合等于原始活跃序列集合。

App selector 统一为正式 regexp `^${app:regex}$`，tags 和 filters 同步。空 options 原生展开 `()`，查询保留 `^()$` 并返回空；不得因空 options 删除 App 限制、退回全公司扫描。固定缓存 App 分组 anchor 可以保留，但必须以实际单/多选、不存在与空候选证明后续 regexp 约束仍生效。容器 All App/All Host 查询也须实际验证，不得只通过单 App 或有限 Host 推断全选可用。

只读审计脚本在隔离 templateSrv 中按同一查询窗口执行已有 App query，填入正常 options 后再测原生 All；不能硬编码候选应用或更改用户 UI 模型。枚举失败应停止该轮查询，不能使用空值撤销筛选。公共 CLI 同时修复该范围和必要图例分组，Bazel 工具/单测为 `navi_sched_monitoring_dashboard` / `navi_sched_monitoring_dashboard_test`。

### 秒级客户端发现性回归

除长驻实例外，必须包含不加等待、立即正常退出的秒级客户端回归。原始 `role.alive` 和事件指标有数据，不代表长窗口建议值一定包含它：已观察到同一后端 `suggesttagv` 在绝对一小时范围遗漏秒级 App/Host/Deployment，而五分钟或六秒范围能返回；多个既有事件指标也有相同差异。先用原始 1s 数据及同参数短/长范围对照定位，不能直接归因为 SDK 未上报或 STATUS 丢失。

建议值 API 的完整性和显式 App/Host/Deployment 数据查询分别验收。未经正式 UI 支持和实际验证，不得用本地 helper 窗口 union、硬编码候选、延长测试等待或假 alive 掩盖缺口；数值查询的 `queries[].granularity` 不是元数据接口支持相同参数的证明。后端实现若明确拒绝读取，应保存不含授权数据的最小成功请求/响应差异，停止于该权限边界；不得换镜像、搜索摘录或其他端点绕读同一受限实现。

### SPI 内部索引与旧版回退读取

缓存 `client_operation_*` 中 operation16=`metadata_index_read`、17=`legacy_fallback_read` 为独立内部读取，不是 wire Action，不并入 operation2 或 `client_read_success_*`。16读取 case/lineage 索引流；17读取新版文件 miss 后的旧版 root/session 流。QPS/延迟按 status0成功、1未命中、100异常分开，成功吞吐统计返回的校验前缀流字节（含 framing），不能解释成物理 RPC 总字节或 Tensor 净大小。App、Deployment 和唯一 Host 沿用原变量，key/hash 不放进指标标签。

native客户端预置这两种操作的空闲QPS和成功吞吐为0，不造 latency/size/SUMMARY；服务端不预置这些客户端内部操作。返回流≥32MiB的日志只含受控purpose、64位key hash、字节数、耗时，进程级每60秒最多8条，不打印路径/URI/数据/异常正文。完整口径见 cache/docs/internal_read_metrics.md。新增六图须用实际16/17事件验收后发布；旧数据无该操作值不能视为新汇报已通过。

### 客户端 inventory 的 Runtime 与进程范围

新版 `client_written_keys/client_written_bytes` 按完整 service/namespace/wire-tags context 汇总本进程各 Runtime 的本地绝对贡献，stop/析构注销自己的贡献。相同 Key 被多个实例跟踪可以重复计数，不能称全局去重库存或远端驻留量。这两个 STATUS 及客户端 events reporter 使用真实 `getpid()` 的 `process_id` 标签；这是新增的受控范围，不是原标准默认已有标签。客户端 QPS/吞吐、单 Key 样本、读取成功和延迟等 events 以进程区分，同进程多个 Runtime 仍共享一次计数源，不重放事件。服务端、live reporter 和 role.alive 标签保持原样。

全页仍只用既有 Host，按 App 分组，对所选 Host 及 process_id 做 sum，不新增 PID/UUID 选择器或同名曲线。需要用新 SDK 的实际多进程数据验证筛选和聚合；源码/本地 collector 通过不能代替线上同任务指标验收。异常退出可能无最终零且历史窗口保留旧序列，不能据此宣称即时全局库存。生命周期、factory restart 和 fork 边界见 [客户端库存指标](../cache/docs/client_inventory_metrics.md)。

客户端 events 跨进程验收须同时检查实际调用日志、逐 PID wire/原始序列及原 App 及所选 Host 范围内聚合。只看单进程 collector 或只有一个活跃 PID 的桶不能证明后端不会合并丢失。原始 QPS/字节严格按1秒积分闭合；单 Key GAUGE不从 Druid 行数或均值臆造更新次数。若不同 PID 的共享原标签事件确实缺失，保存原失败镜像/App/窗口证据后才增加受控身份，不通过新变量、改变真实事件数或调整采样来掩盖。


共享 Deployment 候选的接口边界：不得把 `role=client|cache_client` 当成已支持的联合过滤；真实建议接口已将它作为无命中的值处理。单 App 下去掉 role 约束可正确枚举该 App 的 Deployment，保持一小时窗口和原变量、选择值及面板筛选。多 App / App All 的原生格式化与建议接口联动须另行验证；只证明数字面板支持 App 正则，不代表候选接口支持多值。已观察到多 App 候选为空时必须保留 OPEN 边界，不能用本地 helper 合并候选或全局扫描冒充界面修复。
