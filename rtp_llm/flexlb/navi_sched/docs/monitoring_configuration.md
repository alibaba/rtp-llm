# NaviSched 监控配置约定

指标按 NaviSched 大盘已有的变量和数据源接入。修改面板时同时修改生成配置，并在保存后的大盘上查询验证。

## 变量和筛选

- 全页只保留一个 Host 选择器，名称为 host。业务指标的 host_ip、container_ip，以及 ASI 容器资源的 ip 使用同一个选择值。应用、角色、Deployment、bucket 等维度使用既有变量，不新增缓存专用变量或独立 IP 选择器。
- Host 的 All 内部值为正则 .*，界面选择 All 即表示通配 *。使用 Grafana 的 ${host:regex} 格式替换，单值和多值均自动转义。数据请求采用 regexp 类型 filter，表达式为 ^${host:regex}$，按 host 维度展开。
- 业务 host_ip 与 container_ip 在缓存中都取容器地址，物理机地址另报 physical_host_ip。跨数据源映射前，必须验证应用 host_ip 与 ASI ip 的真实对应关系，不能把物理机地址当作容器地址。
- 其他选择器的单值、多值和通配通过数据源支持的 filters 替换。可变的通配条件不得使用 literal_or 类型。对于沿用 All=None 的变量，先保留一个分组 wildcard，再放具体选择条件，避免空条件移除后丢失图例维度。
- 同一个 tag 的重复 filters 在 KMon 中以后项覆盖前项，不表示逻辑求交。不得用它组合两个独立 IP 选择器。
- suggest_tagv 变量查询限定应用及适用的角色或 Deployment。该插件不能解析嵌套 regexp 括号，变量候选查询使用简单标签范围，面板请求负责 Host 的精确筛选。
- 每个变量须测试 All、单选、多选和无匹配值。每次查看返回的 app、host、角色和其他相关标签，不能仅凭请求成功或序列非空判断联动正确。

## 分组和图例

- 容器资源与网络指标归入同一容器资源分组，按 Host 展开。缓存图例包含应用、Host 和适用角色，一个 Host 只写一次。
- KMon 旧前端不能将 regexp tags 正确映射回 target，因此使用正式 regexp filters。它对 filters 按 metric 映射，同一个 metric 的平均值、峰值或分位数须拆成独立图，避免多条查询被错标为首个 target。
- 图例不能包含未解析的模板、缺失标签或完全相同的多条序列名称。API 响应的标签、映射后的 target 和最终图例都要验收。

## 指标口径

- 客户端读取成功大小是每次对外读取成功的字节样本，同一个 key 再读会再记一次。append 内部定位读取不计作成功用户读取。
- 读取吞吐包括恢复探测和加载产生的数据传输。LIST 元数据、payload GET、副本重试和业务恢复成功分别展示。
- 客户端本地 key 和字节计数只覆盖该实例记录的写入。服务端容量覆盖所有实例、历史任务和副本，两者不能直接相减解释为泄漏。
- 清理请求、清理失败、服务端实际回收和淘汰分别统计。失败日志记录阶段和请求身份，指标标签不加入 key 或 lineage 等高基数字段。
- QPS 和吞吐在空闲时报告零。延迟、大小等样本指标没有操作时不伪造零。标题区分端到端耗时、RPC 批次耗时和服务端处理耗时，统一单位。

## 发布和链接

- 保存前读取当前版本，提交时保留版本检查。保存后重新读取，核对线上配置与生成器输出一致。
- 查询使用每个面板真实 aggregateMethod、aggregateNumber 和 getLinesLimit，不能统一硬编码 top:2000。活跃主机表可使用自己的 2,000 条上限。
- 隔离查询应复制数据源和 templateSrv 模型，初始化完整变量，再使用空 scopedVars 走正常格式化。自定义 All 只在变量处于 All 状态时跳过 regex 转义，不能把 scopedVars.value 人工设成 .* 代替 All。查询完成后不得改变用户当前页面选择。
- 大盘链接使用 Grafana 正式 queryparam 格式。实测 All 输出 var-host=All，多选输出重复的 var-host 参数。旧链接中的 var-host=* 表示字面星号，须删除参数或改为 All，不能把内部正则值手工写进 URL。
