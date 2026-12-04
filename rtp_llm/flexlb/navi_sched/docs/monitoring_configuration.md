# NaviSched 监控配置约定

指标按 NaviSched 大盘已有的变量和数据源接入。修改面板时同时修改生成配置，并在保存后的大盘上查询验证。

## 变量和筛选

- 全页只保留一个 Host 选择器，名称为 host。业务指标的 host_ip、container_ip，以及 ASI 容器资源的 ip 使用同一个选择值。应用、角色、Deployment、bucket 等维度使用既有变量，不新增缓存专用变量或独立 IP 选择器。
- Host 沿用已经实测的 All=None、wildcard 类型与 `[[host]]`。插件替换后删除 None，因此 All 不限制节点；原生 `*` 仍须作为通配符实测，不得在验收 helper 中将它偷偷改成 All。单值与多值限制节点集合，不能只因变量可筛选就设置 groupBy=true。
- 业务 host_ip 与 container_ip 在缓存中都取容器地址，物理机地址另报 physical_host_ip。跨数据源映射前，必须验证应用 host_ip 与 ASI ip 的真实对应关系，不能把物理机地址当作容器地址。
- 全页所有适用变量只筛选：App、Deployment、Host、Execution Bucket、Residual Bucket 和容器角色在 All、单选和多选时均汇总所选范围，不自动拆成多条曲线。对应 filter 的 groupBy=false，并删除能够覆盖它的 groupByVariable。移除与具体选择器重复的 wildcard 分组锚点；聚合后图例不引用这些标签。变量不适用的指标记录实际 schema 和原因，不添加不存在的 tag。
- 业务指标也可能报告与 ASI 同值的 hippo_role，不能因业务 role 已固定就判定容器角色不适用。必须查询实际非空角色值，比较单 App 与 App All 的完整范围下新增 All 过滤前后数值，再验证真实角色单选、多选和不存在值；通过后用 `bind_verified_container_roles` 复用现有 master_pod_role。只有标签键、空角色值或单个 Host 子集不足以证明适用，原聚合函数和固定业务 role 保持不变。
- 非空 filters 优先于 tags，二者不是叠加关系。修改 tags 不能证明 filters 已跟随变量；必须核对真实插件转换并发出的请求。可变的通配条件不得使用 literal_or 类型，App 保留下文已验证的有界枚举规则。
- 同一个 tag 的重复 filters 在 KMon 中以后项覆盖前项，不表示逻辑求交。不得用它组合两个独立 IP 选择器。
- 全页只保留一个 deployment 和一个 host，不增加 master_deployment、client_deployment、client_host 或隐式别名变量。suggest_tagv 候选查询的 App/Deployment 联动另行实测；数字查询支持多选不能证明建议接口也支持。具体面板保留指标所需的固定 role。
- 每个变量须测试 All、单选、多选和无匹配值。每次查看返回的 app、host、角色和其他相关标签，不能仅凭请求成功或序列非空判断联动正确。

## 分组和图例

- 容器资源与网络指标归入同一容器资源分组，汇总所选范围，保留各 target 原有 sum/avg/max 和时间下采样。业务 status/reason/operation/parameter_index 等有意义的维度按指标语义保留，选择器维度不再进入图例。活跃实例表显示所选范围内的实例数，不能引用已聚合的 Host。
- KMon 旧前端不能将 regexp tags 正确映射回 target，因此使用正式 regexp filters。它对 filters 按 metric 映射，同一个 metric 的平均值、峰值或分位数须拆成独立图，避免多条查询被错标为首个 target。
- 图例不能包含未解析的模板、缺失标签或完全相同的多条序列名称。API 响应的标签、映射后的 target 和最终图例都要验收。
- 心跳汇总表对 role.alive 求 sum，显示所选范围在绘图时间桶内的心跳实例数，不把 max=1 当作实例总数；数值列必须可见，汇总标签不再链接为 Host。它不表示进程或历史 Host 的全局去重数。
- 批量验收复用公共 `scripts/monitoring_query_batch.py`：只合并相同 tenant、时间窗口和真实 limit 的请求，按响应 query id 归属到用例；同 metric 的不同筛选不能按 metric 名混配。遇到 507 或无法归属的响应自动拆批，不改筛选、采样窗口或 topN，不把 HTTP 错误或无样本算通过。
- 改变 App 的验收用例必须保留其他变量的明确选择；需要证明完整 Host 范围时单独编译原生 All 请求，不能把有限 Host 的诊断查询标记为默认全选。发布前后用实际插件转换器核对目标模型与用例请求，比较对象语义并保留 filter 数组顺序，不因 JSON 对象键顺序不同误报差异。未查询到 Host/Deployment 标签时记录未知，不把缺失标签算成一个真实实例。

## 指标口径

- 客户端读取成功大小是每次对外读取成功的字节样本，同一个 key 再读会再记一次。append 内部定位读取不计作成功用户读取。
- 读取吞吐包括恢复探测和加载产生的数据传输。LIST 元数据、payload GET、副本重试和业务恢复成功分别展示。
- 客户端本地 key 和字节计数只覆盖该实例观察并确认的写入，不含副本；其他客户端删除或远端淘汰不会反向更新本地计数。服务端 used/remaining/utilization 是 autil LRU charge 口径，包含共享 payload、多副本、目录/删除标记等元数据估计开销及 quota reservation，不是 RSS 或纯 Tensor 大小，两端不能直接对账。`reclaimed_bytes_per_second` 仅统计释放 Entry.bytes.size()，不含全部 charge；quota 的 bytes 为空，回收字节为 0。不能用回收字节与 used 变化闭合库存，也不虚构独立 quota gauge。详见 [缓存存储记账](../cache/docs/storage_accounting.md)。
- 清理请求、清理失败、服务端实际回收和淘汰分别统计。失败日志记录阶段和请求身份，指标标签不加入 key 或 lineage 等高基数字段。
- QPS 和吞吐在空闲时报告零。延迟、大小等样本指标没有操作时不伪造零。标题区分端到端耗时、RPC 批次耗时和服务端处理耗时，统一单位。
- 原有延迟 GAUGE 是 SDK 采样均值；不能对这些均值再次求 P95/P99 并称为请求尾延迟。真实请求分布使用官方 SUMMARY：客户端 `navi_sched.cache.client_operation_latency_distribution_ms.p95/.p99`，服务端 `navi_sched.cache.operation_latency_distribution_ms.p95/.p99`，保留原有标签和毫秒单位。
- 尾延迟面板标题为“实例 P95/P99 最大值”，查询聚合和时间下采样均使用 max。每个点是实例 SDK 采样窗口内的分位数在所选 App、Deployment、Host、角色范围及绘图时间桶上的最大值，不平均分位数，不称全局 P95/P99，也不按选择器维度展开。
- SUMMARY 的 PUT/GET 尾延迟仅展示成功请求；DELETE 沿用 Key 回收请求口径，不限定返回状态。服务端 DELETE 表示一次 Key 回收请求执行耗时，可能删除多个 Chunk，不表示每个 Chunk 的回收耗时或后台 TTL/LRU 淘汰耗时。
- 客户端尾延迟的边界是 client._report_operation 对 append/append_file、get/get_file、delete/delete_files 单次 SDK 调用的端到端计时，不是整次视频或整 Key 所有文件的耗时，也不是纯网络耗时。一次 SPI put_tensors 可能对应多次 append。服务端统计单次 RPC 请求执行阶段，不包含序列化和网络传输。SUMMARY 少于 100 个样本时使用精确样本分位数，至少 100 个样本时使用 DDSketch，约 1% 相对精度。
- SDK FATAL 指标采样周期为 1 秒；QPS/吞吐严格在 `[start,end)` 内将每个原始点乘 1 秒后积分，不按相邻时间戳间隔推算，不用下采样均值冒充原始累计。宣称全段为 0 须证明正确 App/Host/版本范围、活跃采样覆盖和无序列截断；缺数据不等于零。GAUGE 和 QPS 各自持锁，采样可能穿过一次报告过程；不能把同秒大小均值乘同秒 QPS 强行当成精确总量。Druid count 是存储采样行数，不是 SDK 更新次数。共享服务端窗口没有请求方应用/请求身份标签时，额外流量须保留未归因，不能凭时间窗归给某个客户端。
- 缓存 charge、进程 RSS 与容器内存必须按同 Host、同时间 bucket 对齐比较，并记录采样覆盖及聚合方式。线程栈、在途网络/执行缓冲、allocator 保留页及其他容器进程不属于同一口径；不能仅凭 RSS 上涨断言 allocator 问题或内存泄漏。

## 发布和链接

- 保存前读取当前版本，提交时保留版本检查。保存后重新读取，核对线上配置与生成器输出一致。
- 查询使用每个面板真实 aggregateMethod、aggregateNumber 和 getLinesLimit，不能统一硬编码 top:2000。活跃主机表可使用自己的 2,000 条上限。
- 隔离查询应复制数据源和 templateSrv 模型，初始化完整变量，再使用空 scopedVars 走正常格式化。自定义 All 只在变量处于 All 状态时跳过 regex 转义，不能把 scopedVars.value 人工设成 .* 代替 All。查询完成后不得改变用户当前页面选择。
- 大盘链接使用 Grafana 正式 queryparam 格式，All 输出 var-host=All，多选输出重复的 var-host 参数。兼容旧链接中的 var-host=* 必须按原生通配路径验收，不能用改写测试输入或重置用户选择掩盖缺陷。

## 客户端 RPC 无回复原因

`navi_sched.cache.call_failure_qps` 使用原有 App、客户端 Deployment、容器角色和唯一 Host 变量；不引入第二套变量。按 PUT、元数据查询、GET、Key 回收、RESERVE、容量查询分别展示，固定 status=100，failure_reason/navi_ec 都保留分组及图例，单位 ops。6/7 目录查询/文件删除按 SDK 规则归入 operation1/3。已有 operation_qps 不增加这两个标签。

计数是无回复 RPC 槽位，不是最终读写失败：一个操作可能在重试或另一副本上成功。deadline、stream_closed、unknown 是客户端结束观察，navi_ec 是受控原生错误码，不能当网络根因；没有事件时不填零。新诊断面板发布前必须用实际新 SDK 指标验证 App/Host/Deployment 和 reason/ec 标签，不能以旧 status100 推断新 reason，也不能把没有自然失败当作汇报功能已经通过。

## 缓存查询分组和可选标签

缓存总体曲线汇总所选 App、Deployment、Host：QPS、字节和数量使用 sum；普通耗时和单次大小保留 global_avg；实例 P95/P99 使用 max。容量使用 sum；利用率为所选节点利用率的算术平均，节点预算不等时不等于总 used/总 budget。Host selector 始终保留精确过滤，不增加 client_host 或展开变量。此规则同样适用于原 Agent/Master 面板，标题中的“单机”须与实际汇总范围一致。

All=None 的可选选择器会被当前数据源移除。图例不得引用已聚合的 deployment_name/hippo_role/hippo_app/host_ip 等标签。保留具体值筛选，选择多个值时仍按原统计口径汇总；不以图例缺标签为由添加 wildcard 分组 anchor。不能将所有页面重写为一套固定 filters。

`repair_cache_query_grouping` 可对既有面板执行这一范围明确的修复，不改变量或其他业务面板，不添加尚未验证的新指标；仅已纳入维护范围的“Master - 容器资源与健康”汇总组同步聚合所选 Host，保持其原聚合函数。变更后逐项检查所有非固定 groupBy 维度都有真实图例字段、无占位符/同名曲线，并回读实际生效 query。发布使用当前 version 和所有 targets 的 hash 双重检查，防止覆盖并发修改。v140 的实际 filters 变更已证明只看生成器源码不能证明线上配置仍相同；此处不推断是谁或哪个进程发布。

## 公共选择器汇总与验收

公共工具为 `scripts/monitoring_dashboard.py`，不依赖 cache 或其他应用；`--input saved-dashboard.json --output candidate.json` 只生成候选，不发布。`aggregate_selected_scope` 关闭选择器标签分组、清理冗余 anchor 与图例，保留原筛选、聚合、采样和业务维度。缓存生成器不得重写公共面板；公共标准也不得反向依赖缓存。

原 Agent/Master 的 Deployment、预测 bucket_id 和 residual_bucket 同样只筛选，不因 All 自动展开。保留原 sum/avg/global_avg 的含义，不为满足汇总而替换统计函数。Master 控制输入为能力加权占空比，不能解释成普通节点均值；窗口 token 数不是累计计数，QPS 不重复求 rate。

验证必须按每个 metric 实际出现的 App/Host/Deployment 选择正例，不能拿 Agent 的 Host 验证 Master 后把空结果视为成功。逐查询验证 All、原生 *、单选、多选、不存在值及依赖联动，记录 HTTP、序列数、返回标签、窗口和数值。bucket/residual 同样验证所选集合的汇总与排除串选。无数据区分未上报、不活跃、版本、窗口和错误过滤，不当 0，不冒充通过；仅一个真实实例时明确多实例测试边界。保留面板原采样、聚合函数和线数上限，不统一硬编码 topN。分组均值不能直接平均成全局均值，Druid count 也不能未经实测当成 SDK 样本权重。

### App 的 All 范围与未初始化边界

App 候选源保持 `suggest_tagv(navi_sched.role.alive,hippo_app)(1h-ago)(default)`，包含原调度应用及 cache 客户端/服务端。App 的自定义 All 值使用 null，让 Grafana 原生展开实际 options；All 表示这些 NaviSched 候选，不表示全公司 ASI 应用。索引可包含当前原始查询窗口没有心跳的历史应用，验证应要求真实活跃应用不遗漏、All 展开恰等完整候选，不能强令索引集合等于原始活跃序列集合。

App selector 统一为正式 regexp `^${app:regex}$`，tags 和 filters 同步。空 options 原生展开 `()`，查询保留 `^()$` 并返回空；不得因空 options 删除 App 限制、退回全公司扫描。移除固定缓存 App 分组 anchor，保留单一实际选择条件；必须实测单/多选、不存在与空候选。容器 All App/All Host 查询也须实际验证，不得只通过单 App 或有限 Host 推断全选可用。原生 App 星号与 regex 转义的兼容性单独记录，不能把 Host 星号成功推断为 App 星号也成功。

只读审计脚本在隔离 templateSrv 中按同一查询窗口执行已有 App query，填入正常 options 后再测原生 All；不能硬编码候选应用或更改用户 UI 模型。枚举失败应停止该轮查询，不能使用空值撤销筛选。公共 CLI 同时修复该范围和必要图例分组，Bazel 工具/单测为 `navi_sched_monitoring_dashboard` / `navi_sched_monitoring_dashboard_test`。

### 秒级客户端发现性回归

除长驻实例外，必须包含不加等待、立即正常退出的秒级客户端回归。原始 `role.alive` 和事件指标有数据，不代表长窗口建议值一定包含它：已观察到同一后端 `suggesttagv` 在绝对一小时范围遗漏秒级 App/Host/Deployment，而五分钟或六秒范围能返回；多个既有事件指标也有相同差异。先用原始 1s 数据及同参数短/长范围对照定位，不能直接归因为 SDK 未上报或 STATUS 丢失。

建议值 API 的完整性和显式 App/Host/Deployment 数据查询分别验收。未经正式 UI 支持和实际验证，不得用本地 helper 窗口 union、硬编码候选、延长测试等待或假 alive 掩盖缺口；数值查询的 `queries[].granularity` 不是元数据接口支持相同参数的证明。后端实现若明确拒绝读取，应保存不含授权数据的最小成功请求/响应差异，停止于该权限边界；不得换镜像、搜索摘录或其他端点绕读同一受限实现。

### SPI 内部索引与旧版回退读取

缓存 `client_operation_*` 中 operation16=`metadata_index_read`、17=`legacy_fallback_read` 为独立内部读取，不是 wire Action，不并入 operation2 或 `client_read_success_*`。16读取 case/lineage 索引流；17读取新版文件 miss 后的旧版 root/session 流。QPS/延迟按 status0成功、1未命中、100异常分开，成功吞吐统计返回的校验前缀流字节（含 framing），不能解释成物理 RPC 总字节或 Tensor 净大小。App、Deployment 和唯一 Host 沿用原变量，key/hash 不放进指标标签。

native客户端预置这两种操作的空闲QPS和成功吞吐为0，不造 latency/size/SUMMARY；服务端不预置这些客户端内部操作。返回流≥32MiB的日志只含受控purpose、64位key hash、字节数、耗时，进程级每60秒最多8条，不打印路径/URI/数据/异常正文。完整口径见 cache/docs/internal_read_metrics.md。新增六图须用实际16/17事件验收后发布；旧数据无该操作值不能视为新汇报已通过。

### 客户端 inventory 的 Runtime 与进程范围

新版 `client_written_keys/client_written_bytes` 按完整 service/namespace/wire-tags context 汇总本进程各 Runtime 的本地绝对贡献，stop/析构注销自己的贡献。相同 Key 被多个实例跟踪可以重复计数，不能称全局去重库存或远端驻留量。这两个 STATUS 及客户端 events reporter 使用真实 `getpid()` 的 `process_id` 标签；这是新增的受控范围，不是原标准默认已有标签。客户端 QPS/吞吐、单 Key 样本、读取成功和延迟等 events 以进程区分，同进程多个 Runtime 仍共享一次计数源，不重放事件。服务端、live reporter 和 role.alive 标签保持原样。

全页仍只用既有 Host，对所选 App、Deployment、Host 及 process_id 做 sum，不新增 PID/UUID 选择器或同名曲线。需要用新 SDK 的实际多进程数据验证筛选和聚合；源码/本地 collector 通过不能代替线上同任务指标验收。异常退出可能无最终零且历史窗口保留旧序列，不能据此宣称即时全局库存。生命周期、factory restart 和 fork 边界见 [客户端库存指标](../cache/docs/client_inventory_metrics.md)。

客户端 events 跨进程验收须同时检查实际调用日志、逐 PID wire/原始序列及原 App 及所选 Host 范围内聚合。只看单进程 collector 或只有一个活跃 PID 的桶不能证明后端不会合并丢失。原始 QPS/字节严格按1秒积分闭合；单 Key GAUGE不从 Druid 行数或均值臆造更新次数。若不同 PID 的共享原标签事件确实缺失，保存原失败镜像/App/窗口证据后才增加受控身份，不通过新变量、改变真实事件数或调整采样来掩盖。


共享 Deployment 候选的接口边界：不得把 `role=client|cache_client` 当成已支持的联合过滤；真实建议接口已将它作为无命中的值处理。单 App 下去掉 role 约束可正确枚举该 App 的 Deployment，保持一小时窗口和原变量、选择值及面板筛选。多 App / App All 的原生格式化与建议接口联动须另行验证；只证明数字面板支持 App 正则，不代表候选接口支持多值。已观察到多 App 候选为空时必须保留 OPEN 边界，不能用本地 helper 合并候选或全局扫描冒充界面修复。
